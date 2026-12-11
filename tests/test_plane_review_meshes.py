import json
from contextlib import contextmanager
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plane_review_meshes import SceneMeshes
from serve_plane_review import GalleryProgress, ReviewHandler, SceneRuns


class MeshDownloads(unittest.TestCase):
    def test_complete_only_and_safe_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "office"
            store = SceneMeshes(root)
            self.assertEqual(store.list(), [])
            output = root / "surface_all/meshes"
            stage = output / ".nht-mesh-example"
            stage.mkdir(parents=True)
            mesh = stage / "mesh.ply"
            mesh.write_bytes(b"ply fixture")
            report = dict(update=2000, triangles=5)
            (stage / "report.json").write_text(json.dumps(report))
            self.assertEqual(store.list(), [])
            final = output / "update_2000"
            stage.rename(final)
            self.assertEqual(store.list(), [dict(update=2000, bytes=11, triangles=5)])
            with store.open("2000", "mesh.ply") as stream:
                self.assertEqual(stream.read(3), b"ply")
            (final / "report.json").unlink()
            self.assertEqual(store.list(), [])
            (final / "report.json").write_text(json.dumps(dict(update=2001)))
            self.assertEqual(store.list(), [])
            (final / "report.json").write_text(json.dumps(report))
            (final / "mesh.ply").unlink()
            (final / "mesh.ply").symlink_to(Path(__file__).resolve())
            self.assertEqual(store.list(), [])
            for update, name in [("2000", "mesh.ply"), ("2000", "report.json"),
                                 ("2000", "../../private"), ("../other-scene", "mesh.ply")]:
                with self.assertRaises(FileNotFoundError):
                    store.open(update, name)
            (final / "mesh.ply").unlink()
            (final / "mesh.ply").write_bytes(b"ply")
            external = Path(tmp) / "external"
            output.rename(external)
            output.symlink_to(external, target_is_directory=True)
            self.assertEqual(store.list(), [])
            with self.assertRaises(FileNotFoundError):
                store.open("2000", "mesh.ply")

    def test_http_stream_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "office"
            folder = root / "surface_all/meshes/update_120000"
            folder.mkdir(parents=True)
            report = dict(update=120000, triangles=35)
            (folder / "report.json").write_text(json.dumps(report))
            ply = b"ply\n" + bytes(256000)
            (folder / "mesh.ply").write_bytes(ply)
            runs = SceneRuns("orange_office", root, Mock())
            handler = partial(ReviewHandler, progress=GalleryProgress(root / "review"), runs=runs)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
                worker.start()
                @contextmanager
                def get(path, method="GET"):
                    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                    try:
                        connection.request(method, "/api/surface/meshes" + path)
                        yield connection.getresponse()
                    finally:
                        connection.close()
                try:
                    with get("") as response:
                        self.assertEqual(json.load(response)[0]["update"], 120000)
                    for method in ("HEAD", "GET"):
                        with get("/120000/mesh.ply", method) as response:
                            self.assertEqual(response.status, 200)
                            self.assertEqual(int(response.getheader("content-length")), len(ply))
                            self.assertIn("orange_office-update_120000.ply", response.getheader("content-disposition"))
                            self.assertEqual(response.read(), ply if method == "GET" else b"")
                    with get("/120000/report.json") as response:
                        self.assertEqual(json.load(response), report)
                    for bad in ("/120000/unknown", "/2000/report.json", "/%2E%2E/mesh.ply"):
                        with get(bad) as response:
                            self.assertEqual(response.status, 404)
                finally:
                    server.shutdown()
                    worker.join()
