"""Run the surface-target CLI against a calibrated wall with a LiDAR gap and foreground board."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_nht_plane_evidence as evidence

WIDTH, HEIGHT, FOCAL = 112, 84, 96.
WALL, BOARD = 4.5, 2.7


def write_scene(scene):
    """Nine rectified views, a foreground board, and a wall with no central LiDAR returns."""
    model = scene / "sparse/0"
    model.mkdir(parents=True)
    photos = scene / "images"
    photos.mkdir()
    centers = np.linspace(-.56, .56, 9)
    x, y = np.meshgrid(np.linspace(-3.2, 3.2, 55), np.linspace(-2.2, 2.2, 37))
    measured = (np.abs(x) > .75) | (np.abs(y) > .65)
    wall = np.column_stack((x[measured], y[measured], np.full(measured.sum(), WALL)))
    x, y = np.meshgrid(np.linspace(-.99, -.51, 12), np.linspace(-.45, .45, 16))
    board = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, BOARD)))
    points = np.vstack((wall, board))
    with (model / "points3D.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(points)))
        for i, xyz in enumerate(points):
            stream.write(struct.pack("<QdddBBBdQ", i + 1, *xyz, 90, 110, 130, 0., 0))

    (model / "cameras.bin").write_bytes(
        struct.pack("<QiiQQ4d", 1, 1, 1, WIDTH, HEIGHT, FOCAL, FOCAL, WIDTH / 2, HEIGHT / 2)
    )
    v, u = np.mgrid[:HEIGHT, :WIDTH]
    with (model / "images.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(centers)))
        for i, cx in enumerate(centers):
            name = f"{i:02d}.png"
            stream.write(struct.pack("<i7di", i + 1, 1., 0., 0., 0., -cx, 0., 0., 1))
            stream.write(name.encode("utf8") + b"\0" + struct.pack("<Q", 0))
            bx = cx + (u + .5 - WIDTH / 2) * BOARD / FOCAL
            by = (v + .5 - HEIGHT / 2) * BOARD / FOCAL
            front = (bx > -1) & (bx < -.5) & (np.abs(by) < .46)
            rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            rgb[:] = [i, 90, 130]
            rgb[front, 1] = 200
            Image.fromarray(rgb).save(photos / name)


def export_fixture(scene, cache):
    """Use the production serializer/split; only the three network outputs are synthetic."""
    def geometry(backend):
        def predict(rgb, _fov, _tokens):
            front = rgb[..., 1] > 150
            # Deliberate scale ambiguity in the learned depth.
            depth = (np.where(front, BOARD, WALL) * 1.7).astype(np.float32)
            normals = np.zeros((*front.shape, 3), np.float16)
            normals[..., 2] = -1.
            arrays = {"depth": depth, "normal": normals, "valid": np.ones_like(front)}
            if backend == "pixelwise-planarity":
                arrays["segments"] = np.where(front, 2, 1).astype(np.int32)
            return arrays
        return predict

    def semantic(rgb, _fov, _tokens):
        # A merged proposal deliberately includes both the board and the wall.
        return {"segments": np.ones(rgb.shape[:2], np.int32),
                "segment_scores": np.array([0., .95], np.float32),
                "segment_prompt_ids": np.array([0, 1], np.int32)}

    for backend, folder in (("sam3", "sam3"), ("pixelwise-planarity", "pixelwise"), ("moge3", "moge3")):
        with patch.object(evidence, "load_backend", return_value=geometry(backend)), \
                patch.object(evidence, "load_sam3_backend", return_value=semantic):
            evidence.export(scene, cache / folder, backend, evidence.MODELS[backend], 0, WIDTH, 1600, "cpu")


class SurfaceIntegration(unittest.TestCase):
    def prepare_targets(self, scene, cache):
        write_scene(scene)
        export_fixture(scene, cache)
        output = cache / "surface_targets"
        command = [sys.executable, str(ROOT / "scripts/nht_surface_targets.py"), "--source", str(scene),
                   "--cache", str(cache), "--output", str(output), "--max-side", str(WIDTH)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return output

    def test_full_region_with_native_gap_and_foreground(self):
        from nht_surface_targets import SurfaceTargets
        sys.path.insert(0, str(ROOT / "gsplat/examples"))
        from datasets.colmap import Parser

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene, cache = root / "scene", root / "priors"
            output = self.prepare_targets(scene, cache)
            parser = Parser(str(scene), factor=1, normalize=True, test_every=8,
                            native_images_factor=True, load_exposure=False)
            indices = [i for i in range(len(parser.image_names)) if i % 8]
            dataset = SurfaceTargets(output, parser, np.array(indices))
            self.assertEqual(set(dataset.views), set(indices))
            view = dataset.views[4]  # The central camera also has an ambiguous merged SAM mask.
            self.assertEqual(view.name, "04.png")
            self.assertEqual(view.depth.shape, (HEIGHT, WIDTH))
            world_scale = np.linalg.norm(parser.transform[:3, 0])
            center = np.s_[HEIGHT//2-4:HEIGHT//2+4, WIDTH//2-4:WIDTH//2+4]
            self.assertFalse(np.any(view.lidar_depth[center]))
            self.assertGreater(np.mean((view.plane_id[center] > 0) & (view.weight[center] > 0)), .9)
            np.testing.assert_allclose(np.median(view.depth[center]), world_scale * WALL, rtol=.025)
            # A shared 2D mask must never extend the back wall through the nearer board.
            u = round(WIDTH / 2 - .75 * FOCAL / BOARD)
            board_center = np.s_[HEIGHT//2-3:HEIGHT//2+3, u-2:u+2]
            accepted = view.weight[board_center] > 0
            overshot = accepted & (view.depth[board_center] > world_scale * (BOARD + .15))
            self.assertFalse(overshot.any())

    def test_metric_targets_to_original_world_mesh(self):
        try:
            import open3d
        except ImportError:
            self.skipTest("Open3D mesh extra is unavailable")
        import torch
        from extract_nht_surface_mesh import main as extract_mesh
        from nht_surface_targets import SurfaceTargets
        from nht_trajectory_dataset import load_recorded_cameras

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene, cache, run = root / "scene", root / "priors", root / "surface_all"
            targets = self.prepare_targets(scene, cache)
            meta = SurfaceTargets(targets).metadata
            scale = np.linalg.norm(np.asarray(meta["colmap_to_training"])[:3, 0])
            (run / "ckpts").mkdir(parents=True)
            torch.save({"step": 6}, run / "ckpts/ckpt_6_rank0.pt")
            (run / "cfg.yml").write_text("test_every: 8\n")
            (run / "probe.json").write_text(json.dumps({
                "source_scene": str(scene), "dataset_view": str(scene), "surface_targets": str(targets),
                "lidar": {"colmap_to_training": meta["colmap_to_training"]},
            }))
            cameras = load_recorded_cameras(run)
            calls = set()

            # Only replace the CUDA shader and depth pass. Feed correct depth on
            # opaque pixels and a hole in each render, keeping the real TSDF pipeline.
            class FixtureRenderer:
                def __init__(self, path, _cfg):
                    self.step = torch.load(path, weights_only=True)["step"]
                    self.splats, self.device = {}, "cpu"

                def render(self, _pose, _K, width, height):
                    return np.full((height, width, 3), 90, np.uint8), np.ones((height, width))

            def fixture_depth(_splats, pose, _K, *, width, height, **_kwargs):
                camera = int(np.linalg.norm(cameras.camtoworlds - pose.numpy(), axis=(1, 2)).argmin())
                calls.add(camera)
                with Image.open(cameras.paths[camera]) as image:
                    foreground = np.asarray(image.resize((width, height), Image.Resampling.NEAREST))[..., 1] > 150
                z = np.where(foreground, BOARD, WALL).astype(np.float32) * np.float32(scale)
                alpha = np.ones_like(z)
                alpha[height//3:2*height//3, width//2:2*width//3] = 0
                return torch.from_numpy(z), torch.from_numpy(alpha)

            out = run / "meshes/update_7"
            argv = ["extract_nht_surface_mesh.py", "--run", str(run), "--targets", str(targets),
                    "--voxel-size", ".05", "--max-depth", "8", "--max-side", str(WIDTH)]
            with patch("nht_checkpoint_renderer.CheckpointRenderer", FixtureRenderer), \
                    patch("nht_prior_depth_render.render_prior_depth", fixture_depth), patch.object(sys, "argv", argv):
                extract_mesh()
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["update"], 7)
            self.assertEqual(report["integrated_cameras"], 7)
            self.assertEqual(calls, set(range(1, 8)))
            self.assertGreater(report["totals"]["prior_only"], 0)
            self.assertGreater(report["totals"]["projected_scan_pixels"], 0)
            qc = report["lidar_first_hit_consistency"]
            self.assertGreater(qc["mesh_hits"], 0)
            self.assertLess(qc["median_abs_z"], .1)
            mesh = open3d.io.read_triangle_mesh(str(out / "mesh.ply"))
            vertices = np.asarray(mesh.vertices)
            wall_center = vertices[(abs(vertices[:, 0]) < .3) & (abs(vertices[:, 1]) < .3)]
            self.assertGreater(len(wall_center), 12)
            np.testing.assert_allclose(np.median(wall_center[:, 2]), WALL, atol=.07)


if __name__ == "__main__":
    unittest.main()
