"""Small read-only preview integration tests without CUDA or training data."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import live_preview as live
from nht_live_models import LiveScene, draw, load_sh


class PreviewTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "raw"
        sparse = self.raw / "sparse/0"
        sparse.mkdir(parents=True)
        (self.raw / "images").mkdir()
        (sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 256, 192, 180., 180., 125., 93.))
        self.rows = []
        with (sparse / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", 9))
            for i in range(9):
                f.write(struct.pack("<i7di", i + 1, 1., 0., 0., 0., -i, 0., 0., 1))
                f.write(f"{i}.jpg".encode() + b"\0" + struct.pack("<Q", 0))
                self.rows.append(dict(img_name=str(i), position=[i, 0., 0.], rotation=np.eye(3).tolist()))
                Image.new("RGB", (256, 192), (40, 90, 160)).save(self.raw / "images" / f"{i}.jpg")
        self.parent = self.root / "orange4f"
        self.ref = self.parent / "nht/continuous_retry1"
        self.planar = self.parent / "3dgs_finetuning/a100_nht_native120k/planar-moge_all"
        T = np.diag([.25, .25, .25, 1.])
        T[0, 3] = -1.
        self.meta = dict(source_scene=str(self.raw), dataset_view=str(self.raw),
                         lidar=dict(colmap_to_training=T.tolist()), validation_all_images=["0.jpg", "8.jpg"])
        for run in (self.ref, self.planar):
            (run / "ckpts").mkdir(parents=True)
            (run / "cfg.yml").write_text("deferred_opt_feature_dim: 48\nwith_ut: true\nwith_eval3d: true\n")
            (run / "probe.json").write_text(json.dumps(self.meta))
            torch.save({"step": 119999, "test": torch.zeros(1)}, run / "ckpts/ckpt_119999_rank0.pt")
        self.scene = LiveScene("orange4f", self.root)
        self.view = live.Preview(self.scene, gpu=3)

    def test_inventory_hides_partial_files_and_isolates_invalid_runs(self):
        partial = self.ref / "ckpts/ckpt_6999_rank0.pt"
        partial.write_bytes(b"PK")
        mesh = self.ref / "meshes/update_120000"
        mesh.mkdir(parents=True)
        (mesh / "mesh.ply").write_bytes(b"ply")
        (mesh / "report.json").write_text("{}")
        bad = self.parent / "incomplete"
        (bad / "ckpts").mkdir(parents=True)
        (bad / "cfg.yml").write_text("foo: [")
        data = self.view.catalog()
        self.assertEqual([m["name"] for m in data["models"]], ["NHT", "NHT + Planes"])
        self.assertEqual(len(data["notices"]), 2)
        self.assertNotIn(str(self.root), json.dumps(data["models"]))
        torch.save(dict(test=torch.ones(2)), partial)
        self.view.next_scan = 0
        self.assertEqual([m["step"] for m in self.view.catalog()["models"]], [120000, 7000, 120000])

    def moge_mesh(self, suffix="", **overrides):
        directory = self.parent / "nht/meshes" / ("moge3_direct" + suffix)
        directory.mkdir(parents=True)
        info = dict(scene="orange4f", method="moge3_direct", scale_mode="metric",
                    source_scene=str(self.raw), coordinate_frame="original COLMAP world")
        info.update(overrides)
        (directory / "report.json").write_text(json.dumps(info))
        (directory / "mesh.ply").write_bytes(b"ply")
        return directory

    def test_moge_meshes_without_checkpoints_share_normalized_camera(self):
        for run in (self.ref, self.planar):
            (run / "ckpts/ckpt_119999_rank0.pt").unlink()
            (run / "ckpts").rmdir()
        self.assertFalse(self.view.catalog()["models"])
        default = self.moge_mesh()
        self.moge_mesh("_lidar", scale_mode="lidar")
        self.moge_mesh("_manual_2x", scale_mode="manual")
        (default.parent / "moge3_direct_alias").symlink_to(default, target_is_directory=True)
        self.view.next_scan = 0
        public = self.view.catalog()
        self.assertEqual(public["notices"], [])
        self.assertEqual([m["name"] for m in public["models"]],
                         ["MoGe-3 · Mesh", "MoGe-3 · Mesh · lidar", "MoGe-3 · Mesh · manual 2x"])
        view = live.camera(self.scene, 3, [.1, .2, .3], .3, .1, 128)
        renderer = type("Fake", (), {"render": lambda self, pose, *_: pose})()
        for model in self.view.models.values():
            self.assertEqual((model.kind, model.update), ("mesh", 0))
            np.testing.assert_allclose(model.transform, self.scene.transform)
            np.testing.assert_allclose(draw(model, renderer, *view), view[0])

    def test_moge_report_isolation_and_partial_publication(self):
        self.moge_mesh()
        self.moge_mesh("_bad_scene", scene="orange_office")
        self.moge_mesh("_bad_source", source_scene=str(self.root / "another_scene"))
        self.moge_mesh("_bad_frame", coordinate_frame="normalized")
        self.moge_mesh("_bad_method", method="nht")
        self.moge_mesh("_bad_scale", scale_mode="unknown")
        (self.moge_mesh("_bad_json") / "report.json").write_text("{")
        (self.moge_mesh("_partial") / "report.json").unlink()
        (self.moge_mesh("_empty") / "mesh.ply").write_bytes(b"")
        self.moge_mesh("other")
        data = self.view.catalog()
        self.assertEqual([m["name"] for m in data["models"]], ["NHT", "NHT + Planes", "MoGe-3 · Mesh"])
        self.assertEqual(len(data["notices"]), 6)

    def test_hybrid_mesh_uses_report_and_shares_pose_with_scale_only_mesh(self):
        self.moge_mesh(fusion="moge")
        self.moge_mesh("_lidar", scale_mode="lidar")
        hybrid = self.moge_mesh("_hybrid", scale_mode="lidar", fusion="hybrid")
        self.moge_mesh("_hybrid_fine", scale_mode="lidar", fusion="hybrid")
        self.moge_mesh("_hybrid_legacy", scale_mode="lidar")
        self.moge_mesh("_wrong_scale", scale_mode="metric", fusion="hybrid")
        self.moge_mesh("_unknown", scale_mode="lidar", fusion="other")
        data = self.view.catalog()
        meshes = {m["name"]: self.view.models[m["id"]] for m in data["models"] if m["kind"] == "mesh"}
        self.assertEqual(set(meshes), {"MoGe-3 · Mesh", "MoGe-3 · Mesh · lidar", "MoGe-3 · Mesh · hybrid legacy",
                                       "MoGe-3 + LiDAR · Mesh", "MoGe-3 + LiDAR · Mesh · fine"})
        fused = meshes["MoGe-3 + LiDAR · Mesh"]
        self.assertEqual(fused.path, hybrid / "mesh.ply")
        np.testing.assert_allclose(fused.transform, meshes["MoGe-3 · Mesh · lidar"].transform)
        self.assertEqual(len(data["notices"]), 2)
        self.assertTrue(all("fusion" in note for note in data["notices"]))

    def test_adaptive_models_have_distinct_labels_and_share_camera_frame(self):
        self.moge_mesh("_adaptive", scale_mode="lidar", fusion="adaptive")
        path = self.moge_mesh("_wm", scale_mode="lidar", fusion="adaptive", method="worldmirror_direct")
        joint = path.rename(path.parent / "worldmirror_direct_adaptive")
        data = self.view.catalog()
        meshes = {m["name"]: self.view.models[m["id"]] for m in data["models"] if m["kind"] == "mesh"}
        self.assertEqual(set(meshes), {"MoGe-3 + LiDAR · Adaptive mesh", "WorldMirror 2.0 + LiDAR · Adaptive mesh"})
        first, second = meshes["MoGe-3 + LiDAR · Adaptive mesh"], meshes["WorldMirror 2.0 + LiDAR · Adaptive mesh"]
        self.assertEqual(second.path, joint / "mesh.ply")
        np.testing.assert_allclose(first.transform, second.transform)
        self.assertFalse(data["notices"])

    def test_render_identical_pose_and_gt_restriction(self):
        ids = [m["id"] for m in self.view.catalog()["models"]]
        req = dict(ids=ids, index=1, yaw=.1, pitch=-.2, offset=[1., 0., 0.], width=128, lossless=True)
        poses = []

        def render(pose, K, width, height):
            poses.append(pose)
            np.testing.assert_allclose(K[0], [90., 0., 62.5])
            return np.full((height, width, 3), 5 + len(poses), dtype=np.uint8), None

        with patch("live_preview.load_model", return_value=type("Fake", (), {"render": staticmethod(render)})()) as loader:
            mime, body, info = self.view.render(req)
            self.assertEqual((mime, info["X-Camera"]), ("image/png", "1.jpg"))
            pixels = np.array(Image.open(io.BytesIO(body)))
            self.assertEqual(pixels.shape, (96, 256, 3))
            self.assertEqual([pixels[40, x, 0] for x in (30, 170)], [6, 7])
            np.testing.assert_allclose(poses[0], poses[1])
            self.assertAlmostEqual(np.linalg.det(poses[0][:3, :3]), 1)
            self.view.render(req)
            self.assertEqual(loader.call_count, 2)
            req["ids"] = [ids[0], "gt"]
            with self.assertRaisesRegex(ValueError, "recorded pose"):
                self.view.render(req)
            req.update(offset=[0, 0, 0], pitch=0, yaw=0)
            pixels = np.asarray(Image.open(io.BytesIO(self.view.render(req)[1])))
            np.testing.assert_allclose(pixels[40, 160], [40, 90, 160], atol=2)
            self.view.release()
            self.assertFalse(self.view.cache)

    def test_legacy_3dgs_alignment_and_gut_identification(self):
        gs = self.parent / "3dgs_finetuning/stride3/3dgs"
        ply = gs / "point_cloud/iteration_30000/point_cloud.ply"
        ply.parent.mkdir(parents=True)
        fields = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
        values = [0.] * len(fields)
        values[fields.index("rot_0")] = 1.
        ply.write_bytes(("ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                         + "".join(f"property float {k}\n" for k in fields)
                         + "end_header\n").encode() + struct.pack("<14f", *values))
        (gs / "cameras.json").write_text(json.dumps(self.rows[::2]))
        gut = self.parent / "gsplat/run"
        (gut / "ckpts").mkdir(parents=True)
        (gut / "cfg.yml").write_text(f"with_ut: true\nwith_eval3d: true\nnormalize_world_space: true\ndata_dir: {self.raw}\n")
        splats = dict(means=torch.zeros(2, 3), quats=torch.ones(2, 4), scales=torch.zeros(2, 3),
                      opacities=torch.zeros(2), sh0=torch.zeros(2, 1, 3), shN=torch.zeros(2, 15, 3))
        torch.save({"step": 6999, "splats": splats}, gut / "ckpts/ckpt_6999_rank0.pt")
        data = self.view.catalog()
        self.assertEqual([m["kind"] for m in data["models"]], ["nht", "nht", "3dgs", "3dgut"])
        view = live.camera(self.scene, 4, [0, 0, 0], 0, 0, 128)
        model = self.view.models[data["models"][2]["id"]]
        legacy = load_sh(model, device="cpu")
        self.assertFalse(legacy.settings["with_ut"])
        self.assertEqual(legacy.coeffs.shape, (1, 1, 3))
        baseline = load_sh(self.view.models[data["models"][3]["id"]], device="cpu")
        self.assertTrue(baseline.settings["with_ut"] and baseline.settings["with_eval3d"])
        self.assertEqual(baseline.coeffs.shape, (2, 16, 3))
        renderer = type("Fake", (), {"render": lambda self, pose, *_: pose})()
        pose = draw(model, renderer, *view)
        np.testing.assert_allclose(pose[:3, 3], [4, 0, 0], atol=1e-8)
        np.testing.assert_allclose(pose[:3, :3], np.eye(3))
        (gs / "cameras.json").unlink()
        default, notes = self.scene.scan()
        self.assertEqual(len(default), 3)
        self.assertIn("Unknown frame", notes[0])
        explicit = LiveScene("orange4f", self.root, extra=[("3dgs", ply, "colmap")])
        self.assertEqual(len(explicit.scan()[0]), 4)

    def test_endpoint_requires_key_and_known_ids(self):
        with ThreadPoolExecutor(max_workers=1) as worker, live.ThreadingHTTPServer(("127.0.0.1", 0), live.Handler) as server:
            server.worker, server.preview, server.auth = worker, self.view, b"Bearer local"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                client.request("GET", "/catalog")
                r = client.getresponse()
                self.assertEqual(r.status, 401)
                r.read()
                headers = {"Authorization": "Bearer local", "Content-Type": "application/json"}
                client.request("GET", "/catalog", headers=headers)
                self.assertEqual(len(json.loads(client.getresponse().read())["models"]), 2)
                client.request("POST", "/frame", json.dumps({"ids": ["/tmp/other.pt"]}), headers)
                self.assertEqual(client.getresponse().status, 400)
                self.assertFalse(self.view.cache)
            finally:
                client.close()
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
