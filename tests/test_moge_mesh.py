"""Known-geometry tests for full-view MoGe-3 fusion without trained Gaussians."""

import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_moge_mesh as mesh
from nht_moge_fusion import View, camera_rays, project_scan, refine, scale_estimate
from prepare_nht_plane_evidence import select_inputs


class FusionTest(unittest.TestCase):
    def plane(self, x=0., depth=2., normal=(0., 0., -1.)):
        pose = np.eye(4)
        pose[0, 3] = x
        K = np.array([[77., 0., 30.], [0., 82., 21.], [0., 0., 1.]])
        z = torch.full((48, 64), float(depth))
        n = torch.tensor(normal).float()
        n = (n / n.norm()).expand(48, 64, 3)
        return View(pose, K, z, n, depth)

    def test_normals_control_subpixel_tangent_correction(self):
        # Two different cameras seeing the same sloping plane x + 2z = 4.
        a, b = self.plane(), self.plane(.071)
        for v in (a, b):
            rays = camera_rays(v.K, *v.z.shape, "cpu")
            v.z = (4. - v.pose[0, 3]) / (rays[..., 0] + 2.)
            v.normal = torch.tensor([1., 0., 2.]).expand_as(rays) / np.sqrt(5.)
        b.normal = -b.normal
        result, stats = refine(a, [b], .02)
        self.assertGreater(stats["integrated"], 2500)
        keep = result > 0
        np.testing.assert_allclose(result[keep], a.z.numpy()[keep], atol=1e-6)
        a.z += .035
        corrected, _ = refine(a, [b], .02)
        self.assertLess(abs(corrected[20, 30] - result[20, 30]), .035)
        b.normal = self.plane(normal=(0., 1., 0.)).normal
        self.assertEqual(refine(a, [b], .02)[1]["integrated"], 0)

    def test_occlusions_conflicts_missing_and_insufficient_votes(self):
        anchor, peer = self.plane(), self.plane(.1)
        closer, farther = self.plane(-.1, 1.), self.plane(-.1, 3.)
        anchor.z[20, 30] = 0
        z, _ = refine(anchor, [closer, peer], .02)
        self.assertEqual(z[20, 30], 0)
        self.assertAlmostEqual(z[20, 31], 2., places=5)
        self.assertEqual(refine(anchor, [farther, peer], .02)[0][20, 31], 0)
        self.assertEqual(refine(anchor, [closer, peer], .02, min_support=2)[0][20, 31], 0)
        self.assertEqual(refine(anchor, [self.plane(1000.)], .02)[1]["integrated"], 0)

    def test_rotated_view_compares_normals_in_the_same_frame(self):
        anchor, peer = self.plane(), self.plane(-.1)
        c, s = np.cos(.25), np.sin(.25)
        peer.pose[:3, :3] = [[c, 0., s], [0., 1., 0.], [-s, 0., c]]
        rays = camera_rays(peer.K, *peer.z.shape, "cpu")
        # World plane z = 2, observed at a different yaw.
        n = torch.tensor(peer.pose[2, :3], dtype=torch.float32)
        peer.z = 2. / (rays @ n)
        peer.normal = -n.expand_as(rays)
        z, stats = refine(anchor, [peer], .02, normal_degrees=5.)
        self.assertGreater(stats["integrated"], 1800)
        np.testing.assert_allclose(z[z > 0], 2., atol=1.e-6)
        peer.normal = anchor.normal
        self.assertEqual(refine(anchor, [peer], .02, normal_degrees=5.)[1]["integrated"], 0)

    def test_lidar_is_a_robust_scale_only(self):
        view = self.plane()
        points = torch.tensor([[0., 0., 3.], [0., 0., 2.], [0., 0., -.1]])
        z = project_scan(points, view.pose, view.K, view.z.shape, 10.)
        self.assertEqual(z[21, 30], 2.)
        self.assertEqual(np.isfinite(z).sum(), 1)
        valid = np.ones_like(z, dtype=bool)
        self.assertIsNone(scale_estimate(view.z.numpy(), valid, z))
        z[:] = 3.
        z[:8, :] = .8
        self.assertAlmostEqual(scale_estimate(view.z.numpy(), valid, z), 1.5, places=6)


class DirectMeshTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "capture"
        self.model = self.raw / "sparse/0"
        self.model.mkdir(parents=True)
        (self.raw / "images").mkdir()
        self.cache = self.root / "orange4f/3dgs_finetuning/a100_nht_native120k/priors/planargs_all/moge3"
        self.cache.mkdir(parents=True)
        self.output = self.root / "orange4f/nht/meshes"
        self.args = SimpleNamespace(scene="orange4f", root=self.root, output=None, source=None, cache=None,
                                    scale_mode="metric", cpu=True, prepare_missing=False, max_side=96,
                                    max_depth=10., voxel_size=.035, min_component_area=.01,
                                    min_support=1, neighbors=6, normal_degrees=30., depth_tolerance=.05)
        self.origin = np.array([421006.255, 3696210.55, 466.718])
        (self.model / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 96, 72, 86., 86., 47., 36.))
        with (self.model / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", 9))
            for i in range(9):
                center = self.origin + [i * .047, 0, 0]
                f.write(struct.pack("<i7di", i + 1, 1., 0., 0., 0., *(-center), 1))
                f.write(f"{i}.png".encode() + b"\0" + struct.pack("<Q", 0))
                if i % 8:
                    Image.new("RGB", (96, 72), (25, 175, 50)).save(self.raw / "images" / f"{i}.png")
        inputs, digest = select_inputs(self.raw, 0)
        self.spec = dict(version=1, source_scene=str(self.raw), model="synthetic", backend="moge3",
                         test_every=8, depth_convention="camera_z_metres", camera_convention="opencv",
                         max_side=96, num_tokens=2500, images=[i[0] for i in inputs], inputs_sha256=digest)
        (self.cache / "manifest.json").write_text(json.dumps(self.spec))
        self.maps(2.)

    def maps(self, depth):
        valid = np.ones((72, 96), dtype=bool)
        normals = np.zeros((72, 96, 3), np.float16)
        normals[..., 2] = -1.
        for name in self.spec["images"]:
            np.savez_compressed(self.cache / (name + ".npz"), depth=np.full(valid.shape, depth, np.float32),
                                valid=valid, normal=normals)

    def test_reject_wrong_views_or_fingerprint(self):
        for changed in (dict(inputs_sha256="stale"), dict(images=self.spec["images"][:-1]),
                        dict(depth_convention="range"), dict(camera_convention="opengl")):
            with self.assertRaises(ValueError):
                mesh.read_cameras(self.raw, self.cache, dict(self.spec, **changed))

    def test_reuse_complete_export_and_resume_missing_map_with_original_settings(self):
        self.args.prepare_missing = True
        parent = self.root / self.args.scene
        with patch.object(mesh.subprocess, "run") as run:
            self.assertEqual(mesh.input_paths(self.args, parent), (self.raw, self.cache, self.spec))
            run.assert_not_called()
            (self.cache / "1.png.npz").unlink()
            mesh.input_paths(self.args, parent)
            run.assert_called_once()
            cmd = run.call_args.args[0]
            for flag, value in {"--model": "synthetic", "--views": "0", "--output": str(self.cache),
                                "--max-side": "96", "--num-tokens": "2500", "--backend": "moge3"}.items():
                self.assertEqual(cmd[cmd.index(flag) + 1], value)

    @unittest.skipUnless(importlib.util.find_spec("open3d"), "mesh extraction needs Open3D")
    def test_pure_and_lidar_scaled_mesh_share_world_and_keep_both_outputs(self):
        import open3d as o3d
        # There are no Gaussian checkpoints, LiDAR file, masks, surface targets or test photographs.
        result = mesh.extract(self.args)
        self.assertEqual((result["training_cameras"], result["held_out_cameras"], result["integrated_cameras"]),
                         (7, 2, 7))
        self.assertIsNone(result["lidar_calibration"])
        with self.assertRaises(FileExistsError):
            mesh.extract(self.args)
        self.maps(1.6)
        self.args.scale_mode = "lidar"
        # The irregularity in the scan must not be inserted into the smooth MoGe mesh.
        with (self.model / "points3D.bin").open("wb") as f:
            f.write(struct.pack("<Q", 96 * 72))
            for i in range(96 * 72):
                y, x = divmod(i, 96)
                xyz = self.origin + [(x + .5 - 47.) * 2 / 86, (y + .5 - 36.) * 2 / 86, 1.3 if x < 10 else 2.]
                f.write(struct.pack("<Q3d3BdQ", i, *xyz, 0, 0, 0, 0., 0))
        scaled = mesh.extract(self.args)
        self.assertAlmostEqual(scaled["lidar_calibration"]["median_scale"], 1.25, places=5)
        for name in ("moge3_direct", "moge3_direct_lidar"):
            folder = self.output / name
            geometry = o3d.io.read_triangle_mesh(str(folder / "mesh.ply"))
            world = np.asarray(geometry.vertices)
            self.assertGreater(len(geometry.triangles), 1000)
            self.assertLess(np.max(np.abs(world[:, 2] - self.origin[2] - 2)), .01)
            self.assertLess(abs(np.median(world[:, 0]) - self.origin[0] - .19), .1)
            self.assertGreater(np.mean(np.asarray(geometry.vertex_colors)[:, 1]), .6)
            rows = [json.loads(line) for line in (folder / "views.jsonl").read_text().splitlines()]
            self.assertTrue(all(r["index"] % 8 and all(p % 8 for p in r["peers"]) for r in rows))


if __name__ == "__main__":
    unittest.main()
