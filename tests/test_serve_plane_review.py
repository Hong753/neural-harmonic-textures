import json
import sys
import tempfile
import unittest
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from serve_plane_review import GalleryProgress, ReviewHandler


class TestLiveReview(unittest.TestCase):
    def test_export_and_publication_markers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            review = root / "review"
            self.assertIsNone(GalleryProgress(review).snapshot()["total_views"])
            model = root / "sam3"
            (model / "rig").mkdir(parents=True)
            config = model / ".config.json"
            config.write_text(json.dumps({"images": ["rig/a.jpg", "b.jpg"]}))
            (model / "rig/a.jpg.npz").touch()
            (model / "stray.npz").touch()
            state = GalleryProgress(review).snapshot()
            self.assertEqual(state["stages"]["sam3"], {"count": 1, "complete": False})
            self.assertEqual(state["total_views"], 2)
            (model / "b.jpg.npz").touch()
            config.rename(model / "manifest.json")
            (root / "prior").mkdir()
            (root / "prior/prior_manifest.json").touch()
            state = GalleryProgress(review).snapshot()
            self.assertTrue(state["stages"]["sam3"]["complete"])
            self.assertTrue(state["stages"]["prior"]["complete"])
            self.assertFalse(state["camera_ready"] or state["cloud_ready"])

    def test_same_urls_before_and_after_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "review"
            progress = GalleryProgress(directory)
            handler = partial(ReviewHandler, progress=progress)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
                worker.start()
                self.addCleanup(worker.join)
                try:
                    def fetch(path):
                        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                        try:
                            conn.request("GET", path)
                            resp = conn.getresponse()
                            self.assertEqual(resp.status, 200)
                            self.assertEqual(resp.getheader("Cache-Control"), "no-store")
                            return resp.read()
                        finally:
                            conn.close()

                    dashboard = fetch("/")
                    self.assertEqual(dashboard, fetch("/index.html"))
                    for layer in ("sam3", "pixelwise", "depth", "normals", "lidar"):
                        self.assertIn(f'href="/prior/{layer}/"'.encode(), dashboard)
                        self.assertTrue(fetch(f"/prior/{layer}/"))
                        self.assertEqual(json.loads(fetch(f"/api/prior/{layer}/views"))["items"], [])
                    self.assertIn(b"Preparing plane priors", fetch("/camera/"))
                    self.assertIn(b"Preparing plane priors", fetch("/cloud.html"))
                    self.assertFalse(json.loads(fetch("/_status.json"))["cloud_ready"])
                    self.assertFalse(directory.exists())
                    directory.mkdir()
                    (directory / "index.html").write_text("First published page")
                    self.assertEqual(fetch("/camera/"), b"First published page")
                    self.assertEqual(fetch("/"), dashboard)
                    self.assertIn(b"Preparing plane priors", fetch("/cloud.html"))
                    (directory / "cloud.html").write_text("Published 3D cloud")
                    self.assertEqual(fetch("/cloud.html"), b"Published 3D cloud")
                finally:
                    server.shutdown()
