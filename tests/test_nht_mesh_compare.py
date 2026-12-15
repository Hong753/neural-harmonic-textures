"""Regression tests for mesh pairing, depth-only fusion and matched camera videos."""
import contextlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_nht_surface_mesh as fusion
import nht_mesh_compare as compare


class MeshComparisonTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs = [self.root / arm for arm in ("continuous_retry1", "planar-moge_all")]
        self.transform = np.array([[0., -.4, 0., 0.3], [.4, 0., 0., -.2],
                                   [0., 0., .4, .1], [0., 0., 0., 1.]])
        for run in self.runs:
            run.mkdir()
            (run / "probe.json").write_text(json.dumps(dict(
                source_scene=str(self.root), lidar=dict(colmap_to_training=self.transform.tolist()))))

    def make_report(self, run, voxel=.02):
        d = run / "meshes/update_120000"
        d.mkdir(parents=True)
        (d / "mesh.ply").write_bytes(b"ply")
        (d / "report.json").write_text(json.dumps(dict(
            update=120000, checkpoint=str(run / "ckpts/ckpt_119999_rank0.pt"),
            coordinate_frame="original COLMAP world", source_scene=str(self.root),
            voxel_size_source_units=voxel)))
        return d

    def test_existing_pair_and_extraction_parity(self):
        first, second = map(self.make_report, self.runs)
        self.assertEqual(compare.prepare_meshes(self.runs, "auto", "cpu"), [first, second])
        info = json.loads((second / "report.json").read_text())
        info["voxel_size_source_units"] = .04
        (second / "report.json").write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "voxel_size"):
            compare.check_pair(self.runs, [first, second])
        with self.assertRaisesRegex(ValueError, "Unexpected checkpoint"):
            compare.report_for(self.runs[0], second)

    def test_missing_mesh_never_reuses_an_unrelated_run_or_partial_checkpoint(self):
        self.make_report(self.runs[0])
        with patch.object(compare.subprocess, "run") as start:
            with self.assertRaisesRegex(ValueError, "No compatible"):
                compare.prepare_meshes(self.runs, "existing", "cuda:0")
            with self.assertRaisesRegex(ValueError, "120000"):
                compare.prepare_meshes(self.runs, "auto", "cuda:0")
            start.assert_not_called()

    def cameras(self):
        n, w, h = 6, 96, 72
        poses = np.repeat(np.eye(4)[None], n, axis=0)
        poses[:, :3, :3] = self.transform[:3, :3] / .4
        poses[:, :3, 3] = self.transform[:3, 3]
        poses[:, 1, 3] += .4 * .09 * np.arange(n)
        intrinsics = np.array([[85., 0., 45.], [0., 85., 34.], [0., 0., 1.]])
        names = [str(i) + ".png" for i in range(n)]
        return SimpleNamespace(names=names, camtoworlds=poses, camera_ids=np.ones(n, int),
                               paths=[self.root / name for name in names], sizes=np.tile([w, h], (n, 1)),
                               Ks=np.repeat(intrinsics[None], n, axis=0))

    @unittest.skipUnless(importlib.util.find_spec("open3d"), "Open3D required")
    def test_render_only_fuses_training_cameras_in_scan_units(self):
        import open3d as o3d

        run = self.runs[0]
        (run / "ckpts").mkdir()
        with zipfile.ZipFile(run / "ckpts/ckpt_119999_rank0.pt", "w") as f:
            f.writestr("stub", "test")
        (run / "cfg.yml").write_text("test_every: 3\n")
        cam = self.cameras()
        # Synthetic camera-z equals .8 in training space and 2 in source space.
        # Exercise the real camera selection, support tests, Open3D TSDF and PLY round trip.
        class Tensor(np.ndarray):
            def float(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return np.asarray(self)

        def render_z(splats, pose, K, *, width, height, **kwargs):
            z = np.full((height, width), .8, np.float32).view(Tensor)
            return z, np.ones_like(z)

        def rgb(pose, K, w, h):
            return np.full((h, w, 3), 152, np.uint8), None

        @contextlib.contextmanager
        def no_grad():
            yield

        modules = {
            "torch": SimpleNamespace(no_grad=no_grad, as_tensor=lambda a, **kw: a),
            "nht_checkpoint_renderer": SimpleNamespace(CheckpointRenderer=lambda *a: SimpleNamespace(
                step=119999, device="cpu", splats={}, render=rgb)),
            "nht_prior_depth_render": SimpleNamespace(render_prior_depth=render_z),
            "nht_trajectory_dataset": SimpleNamespace(load_recorded_cameras=lambda r: cam),
            "nht_mesh_lidar": None, "nht_surface_targets": None,
        }
        argv = ["extract", "--run", str(run), "--update", "120000", "--render-only"]
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv):
            fusion.main()
        d = run / "meshes/rendered_depth/update_120000"
        info = compare.report_for(run, d)
        self.assertEqual(info["lidar_source"], "none")
        self.assertIsNone(info["targets"])
        self.assertEqual(info["training_cameras"], 4)
        self.assertEqual(info["integrated_cameras"], 4)
        self.assertEqual([json.loads(x)["index"] for x in (d / "views.jsonl").read_text().splitlines()],
                         [1, 2, 4, 5])
        points = np.asarray(o3d.io.read_triangle_mesh(str(d / "mesh.ply")).vertices)
        self.assertGreater(len(points), 100)
        np.testing.assert_allclose(points[:, 2], 2., atol=.025)

    @unittest.skipUnless(importlib.util.find_spec("warp") and importlib.util.find_spec("open3d")
                         and shutil.which("ffmpeg") and shutil.which("ffprobe"), "Video extras required")
    def test_headless_movies_use_same_poses_and_correct_panel_order(self):
        import open3d as o3d
        from nht_mesh_render import MeshRenderer

        cam = self.cameras()
        for path in cam.paths:
            Image.new("RGB", (96, 72), "red").save(path)
        renderers = []
        for run, color in zip(self.runs, [[0., 1., 0.], [0., 0., 1.]]):
            path = run / "mesh.ply"
            plane = o3d.geometry.TriangleMesh.create_box(4., 4., .05).translate((-2., -2., 2.))
            plane.paint_uniform_color(color)
            o3d.io.write_triangle_mesh(str(path), plane)
            renderers.append(MeshRenderer(path, self.transform, .4, "color", "cpu"))
        for kind, channels in (("recorded", [0, 1, 2]), ("novel", [1, 2])):
            compare.render_path(self.root, "scene", self.runs, cam, kind, renderers, False)
            path = self.root / f"scene_mesh_{kind}.mp4"
            self.assertEqual(compare.inspect_video(path, 6), (96 * len(channels), 100))
            with Image.open(self.root / "previews" / path.with_suffix(".png").name) as im:
                rgb = np.asarray(im)
                self.assertEqual(rgb[64, 48::96].argmax(1).tolist(), channels)
        # Exercise both additional shading modes and confirm the two-sided face orientation.
        for style in ("clay", "normals"):
            r = MeshRenderer(path=self.runs[0] / "mesh.ply", transform=self.transform, scale=.4,
                             style=style, device="cpu")
            frame = r.render(cam.camtoworlds[0], cam.Ks[0], 96, 72)
            self.assertTrue(np.all(frame[34, 45] > 80))
            if style == "normals":
                self.assertGreater(frame[34, 45, 2], 245)


if __name__ == "__main__":
    unittest.main()
