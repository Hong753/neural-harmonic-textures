"""Raw map, camera alignment, diagnostic accounting and authorization checks."""

import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import struct
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_moge as inspect
import test_moge_mesh as fixture


class InspectorTest(unittest.TestCase):
    def setUp(self):
        self.t = fixture.DirectMeshTest()
        self.t.setUp()
        self.addCleanup(self.t.doCleanups)
        self.t.args.neighbors = 3
        self.t.args.no_lidar = False
        self.preview = inspect.Inspector(self.t.args)

    def scan(self):
        with (self.t.model / "points3D.bin").open("wb") as stream:
            stream.write(struct.pack("<Q", 96 * 72))
            for i in range(96 * 72):
                y, x = divmod(i, 96)
                xyz = self.t.origin + [.047 + (x + .5 - 47.) * 2 / 86, (y + .5 - 36.) * 2 / 86, 2.]
                stream.write(struct.pack("<Q3d3BdQ", i, *xyz, 0, 0, 0, 0., 0))

    def test_raw_edges_and_scale_fit(self):
        self.scan()
        self.t.maps(1.6)
        path = self.t.cache / "1.png.npz"
        with np.load(path) as frame:
            arrays = dict(frame)
        arrays["depth"][5:7, :5] = .8
        arrays["valid"][2, 8] = False
        np.savez(path, **arrays)
        self.preview.load()
        frame = self.preview.frame(0)
        z = np.frombuffer(base64.b64decode(frame["depth"]), "<f4").reshape(72, 96)
        self.assertEqual(z[2, 8], 0)
        self.assertAlmostEqual(z[5, 4], .8, places=6)
        self.assertAlmostEqual(z[5, 5], 1.6, places=6)
        self.assertAlmostEqual(frame["stats"]["scale"], 1.25, places=5)
        self.assertAlmostEqual(frame["stats"]["raw"]["median"], .4, places=5)
        self.assertLess(frame["stats"]["adjusted"]["median"], 1.e-5)
        self.assertEqual(frame["stats"]["overlap"], 96 * 72 - 1)
        self.assertEqual(len(frame["peers"]), 3)
        self.assertGreater(frame["stats"]["confirmed"], 5000)
        self.assertNotIn("0.png", self.preview.catalog()["names"])
        self.assertEqual(self.preview.catalog()["backend"], "moge3")
        self.assertFalse(self.preview.catalog()["follow"])

    def world_cache(self):
        self.t.args.model = "worldmirror"
        cache = self.t.root / "orange4f/nht/priors/worldmirror_all"
        cache.mkdir(parents=True)
        digest = hashlib.sha256((self.t.model / "images.bin").read_bytes()).hexdigest()
        spec = dict(self.t.spec, backend="worldmirror", model="joint", poses_sha256=digest, group_size=4)
        (cache / ".config.json").write_text(json.dumps(spec))
        self.preview = inspect.Inspector(self.t.args)
        return cache

    def test_worldmirror_live_out_of_order_export(self):
        cache = self.world_cache()
        self.preview.load()
        self.assertIn("loading", self.preview.catalog())
        self.assertTrue(self.preview.catalog()["follow"])
        self.assertEqual(self.preview.catalog()["group_size"], 4)
        self.assertEqual(self.preview.catalog()["total"], 7)
        for path in sorted(self.t.cache.glob("*.npz"))[:4]:
            with np.load(path) as frame:
                arrays = dict(frame)
            np.savez(path, **arrays, joint_camera_indices=[1, 2, 3, 4], group_scale=2.,
                     scale_strict_views=2, scale_fallback_views=1)
        for name, expected in (("4.png", ["4.png"]), ("1.png", ["1.png", "4.png"])):
            (self.t.cache / (name + ".npz")).rename(cache / (name + ".npz"))
            self.preview.next_refresh = 0
            self.assertEqual(self.preview.catalog()["names"], expected)
            # Stable key 3 stays the fourth training camera even though
            # its position in the navigation menu has changed.
            payload = self.preview.render({"index": 3})[1]
            data = json.loads(gzip.decompress(payload))
            self.assertEqual(data["name"], "4.png")
            self.assertEqual(data["peers"], expected[:-1])
            self.assertEqual(data["joint"]["names"], self.t.spec["images"][:4])
            self.assertEqual(data["joint"]["indices"], [0, 1, 2, 3])
            self.assertEqual(data["joint"]["capture_offsets"], [-3, -2, -1, 0])
            np.testing.assert_allclose(data["joint"]["baselines_m"], [.141, .094, .047, 0.], atol=1.e-8)
            self.assertEqual(data["joint"]["scale"], 2.)
        with self.assertRaises(ValueError):
            self.preview.render({"index": 1})
        for remaining in self.t.cache.glob("*.npz"):
            remaining.rename(cache / remaining.name)
        (cache / ".config.json").rename(cache / "manifest.json")
        self.preview.next_refresh = 0
        self.assertFalse(self.preview.catalog()["follow"])
        self.assertEqual(self.preview.catalog()["names"], self.t.spec["images"])
        self.assertEqual(self.preview.catalog()["backend"], "worldmirror")

    def test_group_indices_preserve_network_order_and_exclude_invalid_ids(self):
        cache = self.world_cache()
        with np.load(self.t.cache / "3.png.npz") as frame:
            arrays = dict(frame)
        self.preview.load()
        for ids in ([7, 1, 3], [0, 1, 3], [3, 3], [[1, 3]], [2, 1], [1., 3.]):
            np.savez(cache / "3.png.npz", **arrays, joint_camera_indices=ids, group_scale=1.,
                     scale_strict_views=2, scale_fallback_views=0)
            self.preview.refresh()
            if ids == [7, 1, 3]:
                data = self.preview.frame(2)
                self.assertEqual(data["joint"]["indices"], [6, 0, 2])
                self.assertEqual(data["joint"]["capture_offsets"], [4, -2, 0])
                self.assertEqual(data["joint"]["names"], ["7.png", "1.png", "3.png"])
                self.assertEqual(data["peers"], [])
            else:
                with self.assertRaisesRegex(ValueError, "Invalid"):
                    self.preview.frame(2)

    def test_worldmirror_checks_pose_and_rejects_replaced_config(self):
        cache = self.world_cache()
        self.preview.load()
        path = cache / ".config.json"
        stale = dict(json.loads(path.read_text()), poses_sha256="stale")
        path.write_text(json.dumps(stale))
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.preview.refresh()
        with self.assertRaisesRegex(ValueError, "poses changed"):
            inspect.Inspector(self.t.args).load()

    def test_missing_scan_and_empty_frame(self):
        self.t.maps(0.)
        self.preview.load()
        frame = self.preview.frame(0)
        self.assertIsNone(frame["scan"])
        self.assertIsNone(frame["stats"]["raw"])
        self.assertEqual(frame["stats"]["valid"], 0)
        self.assertEqual(frame["peers"], [])
        for index in (-1, 7, True, "1", None):
            with self.assertRaises(ValueError):
                self.preview.render({"index": index})

    def test_protected_frame(self):
        self.preview.load()
        with ThreadPoolExecutor(max_workers=1) as worker, ThreadingHTTPServer(("127.0.0.1", 0), inspect.Handler) as server:
            server.auth, server.worker, server.preview = b"Bearer test", worker, self.preview
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for token, code in [("wrong", 401), ("test", 200)]:
                    conn = HTTPConnection(*server.server_address, timeout=10)
                    conn.request("POST", "/frame", '{"index": 2}',
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + token})
                    response = conn.getresponse()
                    raw = response.read()
                    conn.close()
                    self.assertEqual(response.status, code)
                    if code == 200:
                        self.assertEqual(json.loads(gzip.decompress(raw))["name"], "3.png")
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
