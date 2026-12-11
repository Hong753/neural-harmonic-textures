"""Full mask extent, independent camera support and completed-cache identity."""

import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_surface_targets import _rays, fit_camera_planes, prepare, SurfaceTargets, verify_view
from prepare_nht_plane_evidence import select_inputs


class SurfaceTargetTests(unittest.TestCase):
    def test_one_semantic_mask_is_split_at_corner_and_does_not_fill_occluder(self):
        shape = (50, 100)
        K = np.array([[80., 0, 50.], [0, 80., 25.], [0, 0, 1]], np.float32)
        rays = _rays(K, shape)
        normal = np.empty((*shape, 3), np.float32)
        normal[:, :50] = [0., 0., -1.]
        normal[:, 50:] = [.8, 0., -.6]
        offset = np.where(np.indices(shape)[1] < 50, -3., -1.8)
        depth = (offset / (rays * normal).sum(-1)).astype(np.float32)
        depth[10:15, 20:30] = 0
        sem = np.ones(shape, np.int32)
        px = np.zeros_like(sem)
        valid = depth > 0
        ids, z, n = fit_camera_planes(depth, normal, valid, px, sem, K)
        self.assertNotEqual(ids[25, 25], ids[25, 70])
        self.assertGreater(min(ids[25, 25], ids[25, 70]), 0)
        np.testing.assert_allclose(z[valid], depth[valid], rtol=.001)
        self.assertFalse(np.any(ids[10:15, 20:30]))
        np.testing.assert_allclose(n[25, 25], normal[25, 25], atol=1e-4)

    def test_an_occluding_neighbor_casts_no_vote(self):
        shape = (32, 48)
        K = [[40, 0, 24], [0, 40, 16], [0, 0, 1]]
        pose = np.eye(4)
        cam = dict(index=0, K=K, c2w=pose)
        other = dict(index=1, K=K, c2w=pose.copy())
        other["c2w"][0, 3] = .1
        depth = np.full(shape, 3., np.float32)
        n = np.zeros((*shape, 3), np.float32)
        n[..., 2] = -1
        source = dict(depth=depth, normal=n, raw_depth=depth, raw_normal=n, valid=depth > 0,
                      plane_id=np.ones(shape, np.int32), lidar_depth=np.zeros(shape, np.float32))
        peer = dict(source, raw_depth=depth.copy())
        peer["raw_depth"][:, :24] = 1.  # foreground in peer only
        out = verify_view(cam, source, [(other, peer)])
        self.assertEqual(out["weight"][16, 10], 0)
        self.assertGreater(out["weight"][16, 41], 0)
        self.assertEqual(out["plane_id"][16, 10], 0)
        self.assertEqual(out["plane_id"][16, 41], 1)
        self.assertFalse(np.any(verify_view(cam, source, [])["weight"]))

    def test_real_cache_input_full_plane_without_local_lidar(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene = root / "scene"
            model = scene / "sparse/0"
            model.mkdir(parents=True)
            images = scene / "images"
            images.mkdir()
            w, h = 80, 64
            K = np.array([[64., 0, 40.], [0, 64., 32.], [0, 0, 1.]])
            (model / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, w, h, 64., 64., 40., 32.))
            (model / "points3D.bin").write_bytes(struct.pack("<Q", 0))  # external Parser supplied below
            names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
            cams = np.repeat(np.eye(4)[None], 4, axis=0)
            cams[:, 0, 3] = np.arange(4) * .12
            with (model / "images.bin").open("wb") as stream:
                stream.write(struct.pack("<Q", 4))
                for i, name in enumerate(names):
                    Image.new("RGB", (w, h), "gray").save(images / name)
                    stream.write(struct.pack("<i7di", i+1, 1., 0., 0., 0., -cams[i, 0, 3], 0., 0., 1))
                    stream.write(name.encode() + b"\0" + struct.pack("<Q", 0))
            # A broad central gap in LiDAR still has a measured scale at the sides.
            rays = _rays(K, (h, w))
            keep = np.abs(rays[:, :, 0]) > .21
            points = rays[keep] * 3.
            parser = SimpleNamespace(data_dir=scene, transform=np.eye(4), points=points, image_names=names,
                                     test_every=8, camera_ids=[1] * 4, Ks_dict={1: K}, params_dict={1: []},
                                     imsize_dict={1: (w, h)}, camtoworlds=cams)
            _, digest = select_inputs(scene, 0)
            cache = root / "evidence"
            for folder, backend in (("sam3", "sam3"), ("pixelwise", "pixelwise-planarity"), ("moge3", "moge3")):
                dest = cache / folder
                dest.mkdir(parents=True)
                spec = dict(version=1, max_side=80, test_every=8, backend=backend, model=backend,
                            images=names[1:], inputs_sha256=digest, source_scene=str(scene), camera_convention="opencv",
                            depth_convention="camera_z_metres")
                (dest / "manifest.json").write_text(json.dumps(spec))
                for name in names[1:]:
                    d = np.full((h, w), 6., np.float32)
                    normal = np.zeros((h, w, 3), np.float16)
                    normal[..., 2] = -1.
                    np.savez_compressed(dest / (name + ".npz"), depth=d, normal=normal, valid=d > 0,
                                        segments=np.ones((h, w), np.int32))
            out = root / "surface"
            targets = prepare(out, parser, [1, 2, 3], cache, max_side=80)
            self.assertEqual(set(targets.views), {1,2,3})
            view = targets.views[2]
            self.assertEqual(view.lidar_depth[32, 40], 0)
            self.assertGreater(view.weight[32, 40], 0)
            self.assertGreater(view.plane_id[32, 40], 0)
            self.assertAlmostEqual(view.depth[32, 40], 3., places=3)
            self.assertEqual(SurfaceTargets(out, parser, [1,2,3]).views[2].name, "c.jpg")
            self.assertEqual(prepare(out, parser, [1,2,3], cache, 80).metadata["accepted"], [1,2,3])
            parser.camtoworlds[2, 0, 3] += .4
            with self.assertRaisesRegex(ValueError, "normalized training"):
                SurfaceTargets(out, parser, [1,2,3])
            with self.assertRaisesRegex(ValueError, "training split"):
                SurfaceTargets(out, parser, [0,1,2,3])
