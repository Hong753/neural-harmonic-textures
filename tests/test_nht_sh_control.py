"""CPU tests for the Continuous SH controls, scheduling and RGB comparisons."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nht_compare as compare
from nht_discrete_lidar import LidarSplitGrowth
from nht_sh_control import C0, SHCheckpointRenderer, SHControl
import run_rgb_controls as launch


def control(method="3dgs"):
    return SHControl(method, SimpleNamespace(
        camera_model="pinhole", disable_video=True, disable_viewer=True, save_ply=False,
        pose_opt=False, packed=False, visible_adam=False, sparse_grad=False,
        antialiased=False, depth_loss=False, normal_loss=False, post_processing=None,
        deferred_opt_feature_dim=48, sh_degree_interval=1000, sh0_lr=.0025,
        shN_lr=.000125, near_plane=.01, far_plane=1e10, tile_size=16))


def make_splats(c, rgb):
    params = []
    c.init_features(params, rgb)
    return torch.nn.ParameterDict({**{k: v for k, v, _ in params},
        "means": rgb.clone(), "quats": torch.tensor([[1., 0., 0., 0.]]).repeat(len(rgb), 1),
        "scales": torch.zeros_like(rgb), "opacities": torch.zeros(len(rgb))})


class TestSHControl(unittest.TestCase):
    def test_rgb_init_degree_and_shuffle_generator(self):
        rgb = torch.rand(65537, 3)
        torch.manual_seed(42)
        torch.rand(len(rgb), 48)
        expected = torch.randperm(40)
        torch.manual_seed(42)
        c = control()
        s = make_splats(c, rgb)
        torch.testing.assert_close(torch.randperm(40), expected)
        self.assertNotIn("features", s)
        torch.testing.assert_close(s["sh0"][:, 0] * C0 + .5, rgb)
        self.assertEqual(s["shN"].shape, (len(rgb), 15, 3))
        self.assertFalse(s["shN"].any())
        self.assertFalse(c.cfg.nht_fused or c.cfg.deferred_mlp_ema)
        for step, level in [(0, 0), (999, 0), (1000, 1), (2000, 2), (3000, 3), (119999, 3)]:
            c.set_step(step)
            self.assertEqual(c.active_degree, level)

    def test_adaptive_pruning_and_cloning_keep_sh_and_optimizer_in_sync(self):
        s = make_splats(control(), torch.rand(20, 3))
        opts = {k: torch.optim.Adam([v], lr=0.) for k, v in s.items()}
        for k, p in s.items():
            p.grad = torch.ones_like(p)
            opts[k].step()
            opts[k].zero_grad(set_to_none=True)
        runner = SimpleNamespace(splats=s, optimizers=opts)
        growth = LidarSplitGrowth(s["means"].detach().numpy(), mode="continuous")
        with torch.no_grad():
            s["opacities"][0] = -20.
            s["shN"][:, 0] = s["sh0"][:, 0]
        before = {k: s[k].detach().clone() for k in ("sh0", "shN")}
        self.assertEqual(growth.grow(runner, step=9000), 0)
        self.assertEqual(len(s["means"]), 19)
        self.assertEqual(growth.grow(runner, step=11000), 1)
        for k in before:
            torch.testing.assert_close(s[k], before[k][growth.active_ids.astype(np.int64)])
            self.assertIs(s[k], opts[k].param_groups[0]["params"][0])
            self.assertFalse(opts[k].state[s[k]]["exp_avg"][-1].any())

    def test_training_check_and_export_share_flags_and_coefficients(self):
        calls = []

        def rasterization(**kw):
            calls.append(kw)
            self.assertEqual(kw["colors"].shape, (len(kw["means"]), 16, 3))
            val = sum(kw[k].mean() for k in ("means", "quats", "scales", "opacities", "colors")).sigmoid()
            return (val.expand(1, kw["height"], kw["width"], 3),
                    val.expand(1, kw["height"], kw["width"], 1), {})

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "gsplat.rendering": SimpleNamespace(rasterization=rasterization)}):
            for method, gut in [("3dgs", False), ("3dgut", True)]:
                calls.clear()
                c = control(method)
                c.check_cuda(device="cpu")
                self.assertEqual(c.active_degree, 0)
                c.set_step(119999)
                s = make_splats(c, torch.rand(12, 3))
                pose = torch.eye(4)
                pose[0, 3] = 1
                K = torch.eye(3)
                image, _, _ = c.render(s, pose[None], K[None], 16, 8)
                path = Path(tmp) / "test.pt"
                torch.save(dict(splats=s.state_dict(), step=119999, sh_control=c.metadata()), path)
                renderer = SHCheckpointRenderer(path, method, 120000, device="cpu")
                actual = renderer.render(pose, K, 16, 8)
                np.testing.assert_array_equal(actual, (image[0].detach().numpy() * 255).astype(np.uint8))
                self.assertEqual([k["sh_degree"] for k in calls], [0, 3, 3, 3])
                for k in calls:
                    self.assertEqual((k["with_ut"], k["with_eval3d"], k["packed"]), (gut, gut, False))
                self.assertEqual(calls[-1]["viewmats"][0, 0, 3], -1.)
                with self.assertRaises(ValueError):
                    SHCheckpointRenderer(path, "3dgs" if gut else "3dgut", 120000, device="cpu")
                with self.assertRaises(ValueError):
                    SHCheckpointRenderer(path, method, 7000, device="cpu")

    def test_only_matched_completed_controls_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ref = run / "ref"
            ref.mkdir()
            meta = dict(initial_point_cap=None, mcmc_cap=None, initial_points=200,
                        lidar=dict(source_vertex_count=200, colmap_to_training=np.eye(4).tolist()),
                        scene_profile="large50", position_policy="warmup-split", opacity_reg=0.,
                        stop_step=120000, schedule_max_steps=120000, color_refine_updates=12000,
                        position_schedule=dict(freeze_updates=7000, ramp_updates=2000),
                        lidar_split_growth=dict(mode="continuous"), refine_every=2000,
                        refine_stop_local=73000, validation_all_images=["1.jpg"], train_views=7,
                        original_train_views=7, final_validation_views=1, final_health={})
            (ref / "probe.json").write_text(json.dumps(meta))
            c = control()
            c.set_step(119999)
            (run / "probe.json").write_text(json.dumps(dict(meta, sh_control=c.metadata())))
            with self.assertRaises(ValueError):
                compare.check_control(run, "3dgs", ref)
            (run / "stats").mkdir()
            (run / "stats/val_step119999.json").write_text("{}")
            compare.check_control(run, "3dgs", ref)
            with self.assertRaises(ValueError):
                compare.check_control(run, "3dgut", ref)
            (ref / "probe.json").write_text(json.dumps(dict(meta, validation_all_images=["2.jpg"])))
            with self.assertRaisesRegex(ValueError, "validation_all_images"):
                compare.check_control(run, "3dgs", ref)

    def test_same_gpu_runs_serially_and_keeps_primary_comparison(self):
        events = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "argv", [
                "launch", "orange_office", "--gpu", "4", "--gut-gpu", "4", "--root", tmp]), \
                patch.object(launch, "raw_scene", return_value=Path(tmp)), \
                patch.object(launch, "train", side_effect=lambda m, g, *_: events.append((m, g))), \
                patch.object(launch, "export", side_effect=lambda _, m: events.append(m)):
            launch.main()
        self.assertEqual(events, [("3dgs", 4), ["3dgs"], ("3dgut", 4), ["3dgs", "3dgut"]])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_recorded_and_novel_panel_order(self):
        def clip(root, name, colors):
            frame = np.concatenate([np.full((48, 64, 3), c, dtype=np.uint8) for c in colors], axis=1)
            path = root / (name + ".mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{frame.shape[1]}x48", "-r", "10", "-i", "-", "-threads", "1",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                           input=frame.tobytes() * 3, check=True)
            return path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt, gs, gut, nht, planar = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)
            extras = [("3dgs", clip(root, "gs", [gs])), ("3dgut", clip(root, "gut", [gut]))]
            for rec in (True, False):
                first = [gt] if rec else []
                sources = [clip(root, f"{rec}_{i}", first + [color]) for i, color in enumerate((nht, planar))]
                for count in (1, 2):
                    expected = first + [gs, gut][:count] + [nht, planar]
                    out = root / f"out{rec}_{count}.mp4"
                    compare.compose(sources, out, 3, rec, 1, controls=extras[:count])
                    w, h = compare.inspect_video(out, 3)
                    self.assertEqual((w, h), (64 * len(expected), 76))
                    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(out),
                                                   "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
                    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(3, h, w, 3)
                    for frame in pixels:
                        np.testing.assert_allclose(frame[52, 32::64], expected, atol=8)


if __name__ == "__main__":
    unittest.main()
