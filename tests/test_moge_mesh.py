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
from nht_moge_hybrid import hybrid_depth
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

    def test_paired_lidar_score_excludes_scale_pixels_and_missing_data(self):
        from compare_nht_geometry import masks, paired
        z = np.full((96, 128), 2., np.float32)
        z[:, 53:] = 4.
        fit = masks(z.shape)
        first, second = z * .5, z * 3.
        first[~fit] += .125
        second[~fit & (np.indices(z.shape)[0] < 5)] = 0.
        score = paired(z, (first, second))
        self.assertLess(score["common_rays"], score["scan_rays"])
        self.assertEqual(score["moge3"]["scale"], 2.)
        self.assertEqual(score["moge3"]["median_cm"], 25.)
        self.assertEqual(score["moge3"]["edge_median_cm"], 25.)
        self.assertLess(score["worldmirror"]["p90_cm"], .001)
        self.assertLess(score["worldmirror"]["coverage_pct"], 100.)
        self.assertIsNone(paired(z, (first, np.zeros_like(z))))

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

    def test_direct_scan_and_visibility_vetoes(self):
        v = self.plane()
        scan = torch.full_like(v.z, torch.inf)
        scan[5:13, 8:17] = 1.3  # measured object entirely missed by the model
        scan[9, 11] = 2.  # wall leaking through its sparse foreground
        scan[22:26, 21:25] = 3.  # behind the multiview surface
        scan[18, 43] = .8  # uncorroborated isolated hit
        scan[21, 5] = float("nan")
        z, stats = hybrid_depth(v, v.z, scan, .02, 10.)
        self.assertAlmostEqual(z[7, 9], 1.3, places=6)
        self.assertEqual(z[9, 11], 0.)
        self.assertAlmostEqual(z[24, 24], 2., places=5)
        self.assertEqual(z[18, 43], 0.)
        self.assertTrue(np.isfinite(z).all())
        self.assertEqual(stats["lidar_behind_foreground"], 17)
        self.assertEqual(stats["lidar_anchors"] + stats["moge_fills"], stats["integrated"])
        self.assertEqual(stats["integrated"], np.count_nonzero(z))
        # With no learned evidence at all, a supported scan patch still integrates.
        empty = self.plane(depth=0.)
        z, stats = hybrid_depth(empty, empty.z, scan, .02, 10.)
        self.assertEqual(stats["moge_fills"], 0)
        self.assertEqual(stats["lidar_without_moge_support"], np.count_nonzero(z))
        self.assertAlmostEqual(z[10, 12], 1.3, places=6)
        self.assertEqual(z[9, 11], 0.)
        self.assertEqual(z[0, 0], 0.)

    def test_dense_fill_obeys_sloping_normals_and_keeps_measured_z(self):
        v = self.plane(normal=(.4, 0., 1.))
        rays = camera_rays(v.K, *v.z.shape, "cpu")
        expected = 2. / (1 + .4 * rays[..., 0])
        scan = torch.full_like(v.z, torch.inf)
        scan[:, 30] = expected[:, 30]
        # A locally flat prediction conflicts with the observed tilt.
        z, stats = hybrid_depth(v, v.z, scan, .02, 10.)
        np.testing.assert_array_equal(z[:, 30], scan[:, 30].numpy())
        self.assertGreater(stats["fills_adjusted_over_1mm"], 0)
        self.assertGreater(z[20, 29], z[20, 30])
        self.assertLess(z[20, 31], z[20, 30])
        self.assertLess(abs(z[20, 31] - expected[20, 31].item()),
                        abs(2. - expected[20, 31].item()))
        # A normal change alone should disconnect the two sides.
        wall = self.plane()
        wall.normal = wall.normal.clone()
        wall.normal[:, 31:] = torch.tensor([.8, 0., -.6])
        scan[:, 30] = 1.94
        with_scan, _ = hybrid_depth(wall, wall.z, scan, .02, 10.)
        without, _ = hybrid_depth(wall, wall.z, torch.zeros_like(scan), .02, 10.)
        self.assertLess(with_scan[20, 29], 1.99)
        np.testing.assert_allclose(with_scan[:, 31:], without[:, 31:], atol=1.e-6)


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

    def test_joint_groups_metric_alignment_split_and_resume(self):
        import prepare_worldmirror as wm

        with (self.model / "points3D.bin").open("wb") as f:
            f.write(struct.pack("<Q", 96 * 72))
            for j in range(96 * 72):
                y, x = divmod(j, 96)
                xyz = self.origin + [(x + .5 - 47.) * 2 / 86, (y + .5 - 36.) * 2 / 86, 2.]
                f.write(struct.pack("<Q3d3BdQ", j, *xyz, 0, 0, 0, 0., 0))
        group_calls = []

        def predict(rgb, K, c2w):
            num, h, w = rgb.shape[:3]
            self.assertGreaterEqual(num, 2)
            self.assertEqual(h % 14, 0)
            self.assertEqual(w % 14, 0)
            self.assertEqual(K.shape, (num, 3, 3))
            self.assertEqual(c2w.shape, (num, 4, 4))
            self.assertGreater(float(np.ptp(c2w[:, 0, 3])), .025)
            group_calls.append(num)
            d = np.full((num, h, w), 1.6, np.float32)
            normal = np.zeros((*d.shape, 3), np.float32)
            normal[..., 2] = -1.
            return dict(depth=d, normal=normal, confidence=np.ones_like(d))

        self.args.source = self.raw
        self.args.device = "cpu"
        self.args.model = "worldmirror"
        self.args.checkpoint = None
        self.args.group_size = 4
        wm.export(self.args, lambda *_: predict)
        first = len(group_calls)
        self.assertGreater(first, 1)
        self.assertLess(first, 7)
        source, out, spec = mesh.input_paths(self.args, self.root / self.args.scene)
        cams, _, count = mesh.read_cameras(source, out, spec)
        self.assertEqual((len(cams), count), (7, 9))
        for i, cam in cams.items():
            with np.load(cam["path"]) as data:
                self.assertIn(i, data["joint_camera_indices"])
                self.assertFalse(set(data["joint_camera_indices"]) & {0, 8})
                self.assertEqual(data["depth"].shape, (72, 96))
                np.testing.assert_allclose(data["depth"], 2., atol=1.e-5)
                self.assertAlmostEqual(float(data["group_scale"]), 1.25, places=5)
        wm.export(self.args, lambda *_: self.fail("A complete export must not load the network"))
        cams[2]["path"].unlink()
        wm.export(self.args, lambda *_: predict)
        self.assertEqual(len(group_calls), first + 1)
        with self.assertRaises(ValueError):
            mesh.read_cameras(source, out, dict(spec, poses_sha256="stale"))
        with self.assertRaisesRegex(ValueError, "LiDAR changed"):
            mesh.read_cameras(source, out, dict(spec, scan_sha256="stale"))
        self.assertEqual(spec["revision"], wm.MODEL_REVISION)
        from compare_nht_geometry import compare
        report = compare(self.args)
        self.assertEqual(report["views"], 7)
        self.assertEqual(report["edge_views"], 0)
        for stats in report["summary"].values():
            self.assertLess(stats["median_cm"], .001)
        self.assertTrue((self.root / "orange4f/nht/geometry_comparison.json").is_file())
        if importlib.util.find_spec("open3d") and importlib.util.find_spec("pybind11"):
            self.args.fusion = "adaptive"
            self.args.target_ratio = .25
            self.args.simplify_tolerance = .0025
            self.args.voxel_size = .005
            result = mesh.extract(self.args)
            self.assertEqual(result["method"], "worldmirror_direct")
            self.assertFalse(result["lidar_calibration"]["per_view_refit"])
            self.assertEqual(result["adaptive"]["cell_sizes_m"], [.005, .01, .02])
            self.assertGreater(result["simplification"]["input_triangles"], result["triangles"])
            self.assertLess(result["lidar_first_hit_consistency"]["median_abs_z"], .005)
            self.assertTrue((self.output / "worldmirror_direct_adaptive/mesh.ply").is_file())

        # Export a distinct plan and check preflight, resume and metrics end to end.
        from copy import copy
        trial = copy(self.args)
        trial.grouping = "covis"
        trial.group_size = 32
        trial.output = None
        trial.cache = self.root / "orange4f/nht/priors/worldmirror_covis32"
        trial.explicit_groups = True
        trial.plan_only = True
        wm.export(trial, lambda *_: self.fail("Plan-only must not load weights"))
        self.assertTrue((trial.cache / "groups.json").exists())
        self.assertFalse((trial.cache / "manifest.json").exists())
        trial.plan_only = False
        with patch("nht_view_groups.visibility", side_effect=AssertionError("Resume lost the plan")):
            wm.export(trial, lambda *_: predict)
        new_source, new_out, new_spec = mesh.input_paths(trial, self.root / trial.scene)
        self.assertNotEqual(out, new_out)
        self.assertEqual(new_spec["grouping"], "lidar-interleave-v1")
        self.assertEqual(new_spec["group_size"], 32)
        self.assertEqual(source, new_source)
        with np.load(new_out / "1.png.npz") as data:
            self.assertEqual(set(data["joint_camera_indices"]), set(range(1, 8)))
        comparison = copy(self.args)
        comparison.compare_groups = True
        self.assertEqual(compare(comparison)["views"], 7)
        if importlib.util.find_spec("open3d") and importlib.util.find_spec("pybind11"):
            self.assertEqual(mesh.extract(trial)["grouping"], "lidar-interleave-v1")
            self.assertTrue((self.output / "worldmirror_direct_adaptive_covis32/mesh.ply").is_file())
        trial.group_size = 16
        with self.assertRaisesRegex(ValueError, "grouping mismatch"):
            mesh.input_paths(trial, self.root / trial.scene)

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
    def test_hybrid_keeps_a_lidar_object_and_completes_a_scan_gap(self):
        import open3d as o3d
        self.maps(1.6)
        self.args.fusion = "hybrid"
        self.args.voxel_size = .02
        # The MoGe prediction only contains a wall. The scanner sees a
        # foreground panel too, but has no observations on part of the wall.
        points = []
        for y in range(72):
            for x in range(96):
                if not (33 < x < 56 and 12 < y < 65):
                    points.append(self.origin + [(x + .5 - 47.) * 2 / 86, (y + .5 - 36.) * 2 / 86, 2.])
                if 19 <= x < 39 and 19 <= y < 54:
                    points.append(self.origin + [(x + .5 - 47.) * 1.3 / 86, (y + .5 - 36.) * 1.3 / 86, 1.3])
        with (self.model / "points3D.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(points)))
            for i, xyz in enumerate(points):
                f.write(struct.pack("<Q3d3BdQ", i, *xyz, 0, 0, 0, 0., 0))
        report = mesh.extract(self.args)
        self.assertEqual(report["fusion"], "hybrid")
        self.assertEqual(report["scale_mode"], "lidar")
        self.assertAlmostEqual(report["lidar_calibration"]["median_scale"], 1.25, places=5)
        self.assertGreater(report["pixels"]["lidar_anchors"], 1000)
        self.assertGreater(report["pixels"]["moge_fills"], 1000)
        self.assertGreater(report["lidar_first_hit_consistency"]["hit_fraction"], .8)
        self.assertLess(report["lidar_first_hit_consistency"]["median_abs_z"], .01)
        geom = o3d.io.read_triangle_mesh(str(self.output / "moge3_direct_hybrid/mesh.ply"))
        x, y, z = (np.asarray(geom.vertices) - self.origin).T
        self.assertGreater(np.sum(np.abs(z - 1.3) < .01), 100)
        gap = (np.abs(x) < .08) & (np.abs(y) < .3)
        self.assertGreater(np.sum(gap & (np.abs(z - 2.) < .01)), 50)
        # Check that the projected scan still contributes where MoGe-3
        # has no valid estimates or usable neighbors, even in every view.
        self.maps(0.)
        self.args.output = self.output / "moge3_direct_hybrid_missing"
        scan_only = mesh.extract(self.args)
        self.assertEqual(scan_only["lidar_calibration"]["directly_scaled"], 0)
        self.assertEqual(scan_only["pixels"]["moge_fills"], 0)
        self.assertEqual(scan_only["integrated_cameras"], 7)
        self.assertGreater(scan_only["pixels"]["lidar_anchors"], 1000)
        geom = o3d.io.read_triangle_mesh(str(self.args.output / "mesh.ply"))
        x, y, z = (np.asarray(geom.vertices) - self.origin).T
        self.assertFalse(((np.abs(x) < .08) & (np.abs(y) < .3) & (np.abs(z - 2.) < .01)).any())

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
