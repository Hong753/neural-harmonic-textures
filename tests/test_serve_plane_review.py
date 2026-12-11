import json
import sys
import tempfile
import unittest
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import Mock
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from serve_plane_review import GalleryProgress, ReviewHandler, SceneRuns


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
            self.assertTrue(state["camera_ready"])
            self.assertFalse(state["gallery_export_ready"] or state["cloud_ready"])

    def test_same_urls_before_and_after_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "review"
            progress = GalleryProgress(directory)
            renderer = Mock()
            renderer.status.return_value = {"state": "idle"}
            runs = SceneRuns("orange_office", Path(temp), renderer)
            handler = partial(ReviewHandler, progress=progress, runs=runs)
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
                    self.assertIn(b'href="/reconstruction/"', dashboard)
                    self.assertIn(b'href="/renders/"', dashboard)
                    self.assertIn(b"Checkpoint", fetch("/reconstruction/"))
                    self.assertIn(b"<html", fetch("/renders/"))
                    inventory = json.loads(fetch("/api/reconstruction"))
                    self.assertEqual(inventory, {"scene": "orange_office", "checkpoints": [],
                                                 "renderer": {"state": "idle"}})
                    self.assertEqual(json.loads(fetch("/api/renders"))["renders"], [])
                    for layer in ("sam3", "pixelwise", "depth", "normals", "lidar"):
                        self.assertIn(f'href="/prior/{layer}/"'.encode(), dashboard)
                        self.assertTrue(fetch(f"/prior/{layer}/"))
                        self.assertEqual(json.loads(fetch(f"/api/prior/{layer}/views"))["items"], [])
                    self.assertIn(b"/api/prior/", fetch("/camera/"))
                    self.assertIn(b"/api/cloud/status", fetch("/cloud.html"))
                    self.assertIn(b"/api/pixelwise-3d/views", fetch("/pixelwise-3d/"))
                    self.assertEqual(json.loads(fetch("/api/pixelwise-3d/views"))["items"], [])
                    self.assertFalse(json.loads(fetch("/_status.json"))["cloud_ready"])
                    self.assertFalse(directory.exists())
                    directory.mkdir()
                    (directory / "index.html").write_text("First published page")
                    self.assertEqual(fetch("/camera/export/"), b"First published page")
                    self.assertIn(b"/api/prior/", fetch("/camera/"))
                    self.assertEqual(fetch("/"), dashboard)
                    (directory / "cloud.html").write_text("Published 3D cloud")
                    self.assertEqual(json.loads(fetch("/api/cloud/status"))["stage"], "gallery")
                    self.assertEqual(fetch("/api/cloud/view"), b"Published 3D cloud")
                finally:
                    server.shutdown()

    def test_control_only_loads_listed_scene_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "planar-moge_all/ckpts/ckpt_6999_rank0.pt"
            checkpoint.parent.mkdir(parents=True)
            with ZipFile(checkpoint, "w") as archive:
                for record in ("data.pkl", "version", "data/0"):
                    archive.writestr("checkpoint/" + record, b"fixture")
            renderer = Mock()
            renderer.select.return_value = {"state": "loading"}
            renderer.stop.return_value = {"state": "idle"}
            runs = SceneRuns("orange_office", root, renderer)
            identifier = runs.checkpoints.list()[0]["id"]
            handler = partial(ReviewHandler, progress=GalleryProgress(root / "review"), runs=runs)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
                worker.start()
                try:
                    def post(action, payload, origin=""):
                        headers = {"Content-Type": "application/json"}
                        if origin:
                            headers["Origin"] = origin
                        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                        try:
                            conn.request("POST", "/api/reconstruction/" + action, json.dumps(payload), headers)
                            resp = conn.getresponse()
                            return resp.status, json.loads(resp.read())
                        finally:
                            conn.close()

                    self.assertEqual(post("load", {"checkpoint": str(checkpoint)})[0], 404)
                    self.assertEqual(post("load", {"checkpoint": identifier}, "http://another-host")[0], 403)
                    renderer.select.assert_not_called()
                    self.assertEqual(post("load", {"checkpoint": identifier}), (200, {"state": "loading"}))
                    renderer.select.assert_called_once_with(identifier, checkpoint)
                    self.assertEqual(post("stop", {}), (200, {"state": "idle"}))
                    renderer.stop.assert_called_once_with()
                finally:
                    server.shutdown()
                    worker.join()
