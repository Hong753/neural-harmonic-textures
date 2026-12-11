from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plane_review_renderer import RendererManager


# This stand-in emits the real Viser messages and holds a listening socket.
FAKE_VIEWER = """#!/bin/bash
exec python - "$@" <<'WORKER'
import argparse, socket, time
from pathlib import Path

args = argparse.ArgumentParser()
for option in ("--ckpt", "--public-host", "--port", "--gpu", "--output_dir"):
    args.add_argument(option)
opts = args.parse_args()
model = Path(opts.ckpt)
model.with_suffix(".gpu").write_text(opts.gpu)
if model.name == "fail.pt":
    raise RuntimeError("out of GPU memory")
if model.name == "redirect.pt":
    port = int(opts.port) + 1
else:
    port = int(opts.port)
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port if model.name != "redirect.pt" else 0))
    s.listen()
    print(f"Open http://{opts.public_host}:{port}/", flush=True)
    while not model.with_suffix(".init").exists():
        time.sleep(.01)
    print("Viewer running... Ctrl+C to exit.", flush=True)
    while True:
        client, _ = s.accept()
        with client:
            client.sendall(model.name.encode())
WORKER
"""


class TestPlaneReviewRenderer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        launcher = self.directory / "viewer.sh"
        launcher.write_text(FAKE_VIEWER)
        replacement = patch("plane_review_renderer.VIEW_SCRIPT", launcher)
        replacement.start()
        self.addCleanup(replacement.stop)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.manager = RendererManager(7, port)
        self.addCleanup(self.manager.close)

    def until(self, predicate):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.01)
        self.fail(f"Timed out: {self.manager.status()}")

    def test_switch_and_stop(self):
        for name in ("7k", "30k"):
            model = self.directory / f"{name}.pt"
            self.assertEqual(self.manager.select(name, model)["state"], "loading")
            self.until(model.with_suffix(".gpu").exists)
            self.assertEqual(model.with_suffix(".gpu").read_text(), "7")
            self.assertEqual(self.manager.status()["state"], "loading")
            model.with_suffix(".init").touch()
            self.until(lambda: self.manager.status()["state"] == "ready")
            self.assertEqual(self.manager.select(name, model)["state"], "ready")
            with socket.create_connection(("127.0.0.1", self.manager.port), 1) as client:
                self.assertEqual(client.recv(100).decode(), model.name)
        self.assertEqual(self.manager.stop()["state"], "idle")
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", self.manager.port), .2)
        self.manager.close()
        with self.assertRaises(RuntimeError):
            self.manager.select("new", model)

    def test_occupied_or_redirected_port_never_reported_ready(self):
        with socket.socket() as foreign:
            foreign.bind(("127.0.0.1", self.manager.port))
            foreign.listen()
            result = self.manager.select("a", self.directory / "a.pt")
            self.assertEqual(result["state"], "error")
            self.assertIn(str(self.manager.port), result["error"])
        self.manager.select("redirect", self.directory / "redirect.pt")
        self.until(lambda: self.manager.status()["state"] == "error")
        self.assertIn("Viser tried port", self.manager.status()["error"])

    def test_startup_failure_can_retry(self):
        model = self.directory / "fail.pt"
        self.manager.select("one", model)
        self.until(lambda: self.manager.status()["state"] == "error")
        self.assertIn("out of GPU memory", self.manager.status()["error"])
        good = self.directory / "valid.pt"
        good.with_suffix(".init").touch()
        self.manager.select("one", good)
        self.until(lambda: self.manager.status()["state"] == "ready")


if __name__ == "__main__":
    unittest.main()
