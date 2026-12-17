#!/usr/bin/env python3
"""Explore saved Orange reconstructions on the server GPU from one browser tab."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import secrets
import socket
import threading
import time
import traceback
from urllib.parse import quote

import numpy as np
from PIL import Image

from nht_live_models import LiveScene, draw, load_model


PORTS = {"orange4f": 8110, "orange_office": 8111}
HTML = Path(__file__).with_suffix(".html")


def camera(scene, index, offset, yaw, pitch, width):
    """Express navigation relative to the recorded OpenCV camera (right, down, forward)."""
    if type(index) is not int or not 0 <= index < scene.count:
        raise ValueError("Unknown camera")
    if type(width) is not int or not 128 <= width <= 2560:
        raise ValueError("Invalid render resolution")
    offset = np.asarray(offset, dtype=float)
    if (offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > 100
            or not math.isfinite(yaw) or not -math.pi / 2 <= pitch <= math.pi / 2):
        raise ValueError("Invalid camera motion")
    c, s, u, v = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    delta = np.eye(4)
    delta[:3, :3] = [[c, -s*v, s*u], [0, u, v], [-s, -c*v, c*u]]
    delta[:3, 3] = offset
    w, h = scene.cameras.sizes[index]
    width = min(width, int(w))
    height = round(width * int(h) / int(w))
    if not 1 <= height <= 2560:
        raise ValueError("Unsupported camera aspect ratio")
    K = np.diag([width / w, height / h, 1]) @ scene.cameras.Ks[index]
    return scene.cameras.camtoworlds[index] @ delta, K, width, height


class Preview:
    def __init__(self, scene, gpu, capacity=2):
        self.scene, self.gpu, self.capacity = scene, gpu, capacity
        self.models = {}
        self.notices = []
        self.next_scan = 0
        self.lock = threading.Lock()
        self.cache = OrderedDict()

    def catalog(self):
        with self.lock:
            if time.monotonic() >= self.next_scan:
                self.models, self.notices = self.scene.scan()
                self.next_scan = time.monotonic() + 8
            return dict(scene=self.scene.scene, appearance=getattr(self.scene, "appearance", False),
                        gpu=str(self.gpu), count=self.scene.count,
                        stride=self.scene.stride, capacity=self.capacity,
                        models=[m.public() for m in self.models.values()], notices=self.notices)

    def release(self):
        self.cache.clear()
        self.collect()

    @staticmethod
    def collect():
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def renderer(self, model):
        if model.key not in self.cache:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
                self.collect()
            self.cache[model.key] = load_model(model)
        self.cache.move_to_end(model.key)
        return self.cache[model.key]

    def render(self, req):
        keys = req["ids"]
        if (not isinstance(keys, list) or not 1 <= len(keys) <= 2 or any(type(k) is not str for k in keys)
                or len(set(keys)) != len(keys) or keys[0] == "gt" or len(set(keys) - {"gt"}) > self.capacity):
            raise ValueError("Choose one or two different models")
        models = self.models
        if any(key != "gt" and key not in models for key in keys):
            raise ValueError("Checkpoint changed. Refresh the model list.")
        i = req["index"]
        pose, K, width, height = camera(self.scene, i, req["offset"], req["yaw"], req["pitch"], req["width"])
        if "gt" in keys and (any(req["offset"]) or req["yaw"] or req["pitch"]):
            raise ValueError("Return to a recorded pose to compare with the photograph")
        start = time.perf_counter()
        images = []
        for key in keys:
            if key == "gt":
                path = self.scene.cameras.paths[i].resolve()
                if not path.is_relative_to((self.scene.raw / "images").resolve()):
                    raise ValueError("Image outside the scene")
                with Image.open(path) as image:
                    images.append(np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)))
            else:
                model = models[key]
                images.append(draw(model, self.renderer(model), pose, K, width, height))
        elapsed = round((time.perf_counter() - start) * 1000, 1)
        out = io.BytesIO()
        frame = Image.fromarray(np.concatenate(images, axis=1) if len(keys) > 1 else images[0])
        if req.get("lossless") is True:
            frame.save(out, "PNG", compress_level=1)
            mime = "image/png"
        else:
            frame.save(out, "JPEG", quality=83 if req.get("moving") else 96,
                       subsampling=2 if req.get("moving") else 0)
            mime = "image/jpeg"
        return mime, out.getvalue(), {"X-Camera": quote(self.scene.cameras.names[i]), "X-Render-Ms": str(elapsed)}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, mime, body, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.reply(status, "application/json", json.dumps(payload).encode())

    def authorized(self):
        if secrets.compare_digest(self.headers.get("Authorization", "").encode(), self.server.auth):
            return True
        self.close_connection = True
        self.send_json(401, {"error": "Open the full access link printed by the viewer."})
        return False

    def do_GET(self):
        if self.path == "/":
            self.reply(200, "text/html; charset=utf-8", HTML.read_bytes())
        elif self.path == "/catalog":
            if self.authorized():
                self.send_json(200, self.server.preview.catalog())
        else:
            self.send_json(404, {})

    def do_POST(self):
        if not self.authorized():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (self.path not in ("/frame", "/release") or not 0 < length <= 2048
                    or self.headers.get_content_type() != "application/json"):
                self.close_connection = True
                self.send_json(400, {"error": "Invalid preview request"})
                return
            req = json.loads(self.rfile.read(length))
            if not isinstance(req, dict):
                raise ValueError("Invalid message")
            if self.path == "/release":
                self.server.worker.submit(self.server.preview.release).result()
                self.send_json(200, {})
            else:
                response = self.server.worker.submit(self.server.preview.render, req).result()
                self.reply(200, *response)
        except (ConnectionResetError, BrokenPipeError):
            return
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            self.send_json(400, {"error": str(exc)[:320]})
        except Exception as exc:
            traceback.print_exc()
            self.send_json(500, {"error": f"{type(exc).__name__}: {str(exc)[:250]}"})


def public_host():
    ssh = os.environ.get("SSH_CONNECTION", "").split()
    if len(ssh) == 4:
        return ssh[2]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            return sock.getsockname()[0]
    except OSError:
        return socket.getfqdn()


def serve(preview, bind, port, host, token):
    with ThreadPoolExecutor(max_workers=1) as worker, ThreadingHTTPServer((bind, port), Handler) as server:
        # Keep CUDA allocations and Warp's device context on a single render thread.
        server.worker, server.preview = worker, preview
        server.auth = ("Bearer " + token).encode()
        if ":" in host:
            host = "[" + host.strip("[]") + "]"
        print(f"Open http://{host}:{server.server_port}/#key={token}", flush=True)
        print("Keep the link private. Ctrl+C stops the viewer.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=PORTS)
    ap.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    ap.add_argument("--source", type=Path, help="Raw COLMAP capture if it has moved")
    ap.add_argument("--appearance", action="store_true",
                    help="Compare the initial and fitted appearance checkpoints with their exact source PLY")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--public-host", help="IP or hostname to print in the access link")
    ap.add_argument("--cache", type=int, choices=(1, 2, 3, 4), default=2, help="Maximum models resident on GPU")
    ap.add_argument("--list", action="store_true", help="List available snapshots and exit without CUDA")
    for flag, label in [("gs", "3DGS"), ("gut", "3DGUT")]:
        ap.add_argument("--" + flag, type=Path, help=f"Existing {label} model directory, Gaussian PLY or gsplat SH .pt")
        ap.add_argument("--" + flag + "-frame", choices=("auto", "colmap", "nht"), default="auto",
                        help=f"Coordinate frame of the supplied {label} model")
    args = ap.parse_args()
    if args.gpu < 0 or (args.port is not None and not 1 <= args.port <= 65535):
        ap.error("Choose a nonnegative GPU ID and a port from 1 to 65535")
    if args.appearance and (args.gs or args.gut):
        ap.error("--appearance already uses the source PLY recorded by the trainer. Omit --gs and --gut.")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    extra = [(m, p, f) for m, p, f in [("3dgs", args.gs, args.gs_frame), ("3dgut", args.gut, args.gut_frame)] if p]
    scene = LiveScene(args.scene, args.root.expanduser().resolve(), args.source, extra, appearance=args.appearance)
    preview = Preview(scene, args.gpu, args.cache)
    data = preview.catalog()
    print(f"{args.scene} · {scene.count:,} cameras · GPU {args.gpu}")
    for model in preview.models.values():
        print(f"  {model.label} | {model.update:,} | {model.path}")
    for notice in data["notices"]:
        print("Skipped:", notice)
    if not data["models"]:
        print("Waiting for a complete checkpoint…")
    elif args.appearance and not any(m.kind == "nht" for m in preview.models.values()):
        print("Showing the source 3DGS and photo until the first NHT checkpoint is saved.")
    if args.list:
        return
    import torch
    if not torch.cuda.is_available():
        ap.error(f"CUDA unavailable on GPU {args.gpu}. Activate nht-a100 and check the selected device.")
    host = args.public_host or (public_host() if args.bind == "0.0.0.0" else args.bind)
    serve(preview, args.bind, args.port or PORTS[args.scene], host, secrets.token_urlsafe(18))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"Preview stopped: {exc}")
