#!/usr/bin/env python3
"""Browse MoGe-3 or joint WorldMirror predictions, scan residuals and cross-view support."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import gzip
import hashlib
from http.server import ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import secrets
import threading
import time
import traceback

import numpy as np
from PIL import Image
import torch

from extract_moge_mesh import input_paths, read_cameras
from live_preview import Handler as PreviewHandler, public_host
from nht_mesh_lidar import _read_xyz
from nht_moge_fusion import View, project_scan, refine, scale_estimate
from nht_surface_targets import _CameraNeighbors


PORTS = {"orange4f": 8120, "orange_office": 8121}
WORLD_PORTS = {"orange4f": 8130, "orange_office": 8131}
HTML = Path(__file__).with_suffix(".html")


def raw_view(cam, max_side, device):
    """Read native prediction pixels before mesh edge, incidence or distance filters."""
    width, height = cam["size"]
    ratio = min(1., max_side / max(width, height))
    h, w = max(1, round(height * ratio)), max(1, round(width * ratio))
    with np.load(cam["path"], allow_pickle=False) as data:
        z, n, good = data["depth"], data["normal"], data["valid"]
    if (z.shape != (h, w) or n.shape != (h, w, 3) or good.shape != z.shape or
            good.dtype != np.bool_ or z.dtype.kind != "f" or n.dtype.kind != "f"):
        raise ValueError(f"Invalid prediction for {cam['name']}")
    z, n = z.astype(np.float32), n.astype(np.float32)
    length = np.linalg.norm(n, axis=-1)
    good &= np.isfinite(z) & (z > 0) & np.isfinite(length) & (length > 1.e-5)
    z[~good], n[~good], length[~good] = 0., 0., 1.
    n /= length[..., None]
    K = np.diag([w / width, h / height, 1.]) @ cam["K"]
    median = float(np.median(z[good])) if good.any() else 0.
    return View(cam["c2w"], K, torch.as_tensor(z, device=device), torch.as_tensor(n, device=device), median)


def compare(z, scan):
    """Residuals use the same co-visible samples in both modes, including outliers."""
    valid = z > 0
    hit = np.isfinite(scan) & (scan > 0)
    common = hit & valid
    scale = scale_estimate(z, valid, scan)
    stats = dict(valid=int(valid.sum()), hits=int(hit.sum()), overlap=int(common.sum()),
                 scale=scale, raw=None, adjusted=None)
    if common.any():
        def errors(factor):
            delta = z[common].astype(np.float64) * factor - scan[common]
            absolute = np.abs(delta)
            return dict(median=float(np.median(absolute)), p90=float(np.quantile(absolute, .9)),
                        bias=float(np.median(delta)), within5=float(np.mean(absolute <= .05)))
        stats["raw"] = errors(1.)
        if scale is not None:
            stats["adjusted"] = errors(scale)
    return stats


def encode(data):
    return base64.b64encode(data).decode("ascii")


class Inspector:
    def __init__(self, args):
        self.args = args
        self.device = "cpu" if args.cpu else "cuda:0"
        self.parent = args.root.expanduser().resolve() / args.scene
        self.world = getattr(args, "model", "moge3") == "worldmirror"
        self.status = dict(loading="Checking geometry export…")
        self.points = None
        self.last = None
        self.follow = False
        self.refresh_lock = threading.Lock()
        self.stop = threading.Event()
        self.producer = None

    def load(self):
        args = self.args
        settings = copy(args)
        if self.world:
            # The optional producer owns export. Reading predictions never
            # takes its prepare lock or waits for the final manifest.
            settings.prepare_missing = False
        source, cache, spec = input_paths(settings, self.parent, allow_partial=self.world)
        self.status = dict(loading="Verifying training photos and intrinsics…")
        self.cams, inverse, _ = read_cameras(source, cache, spec, allow_missing=self.world)
        self.ids = list(self.cams)
        self.train_index = {key: i for i, key in enumerate(self.ids)}
        self.side = spec["max_side"]
        self.spec, self.cache = spec, cache
        scan = source / "sparse/0/points3D.bin"
        if not scan.exists():
            scan = source / "sparse/points3D.bin"
        if scan.is_file() and not args.no_lidar:
            self.status = dict(loading="Reading native LiDAR coordinates…")
            if self.world and spec.get("scan_sha256"):
                with scan.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != spec["scan_sha256"]:
                        raise ValueError("LiDAR changed since group calibration. Use the original scan or --no-lidar.")
            xyz = _read_xyz(scan, None)
            points = torch.empty((len(xyz), 3), dtype=torch.float32, device=self.device)
            for start in range(0, len(xyz), 500_000):
                ids = slice(start, start + 500_000)
                points[ids] = torch.as_tensor(xyz[ids] - inverse[:3, 3], dtype=points.dtype, device=self.device)
            self.points = points
        self.metadata = dict(scene=args.scene, total=len(self.ids), backend=spec["backend"],
                             group_size=spec.get("group_size"), grouping=spec.get("grouping"),
                             model=Path(spec["model"]).name,
                             lidar=self.points is not None, max_depth=args.max_depth, neighbors=args.neighbors)
        self.refresh()
        print(f"Indexed {len(self.ids):,} training cameras · {cache}", flush=True)

    def refresh(self):
        """Publish only completed maps. Camera IDs stay stable as exports arrive out of order."""
        if self.world:
            if not self.metadata.get("groups"):
                from nht_prior_cloud import group_plan
                self.metadata["groups"] = group_plan(self)
            manifest = self.cache / "manifest.json"
            config = manifest if manifest.is_file() else self.cache / ".config.json"
            if json.loads(config.read_text()) != self.spec:
                raise ValueError("WorldMirror export settings changed. Restart the inspector.")
        available = [i for i, key in enumerate(self.ids) if not self.world or self.cams[key]["path"].is_file()]
        self.next_refresh = time.monotonic() + 4
        follow = self.world and (len(available) != len(self.ids) or not (self.cache / "manifest.json").is_file())
        if available != self.status.get("available"):
            ready = {self.ids[i]: self.cams[self.ids[i]] for i in available}
            self.neighbors = _CameraNeighbors(ready) if ready else None
            self.last = None
        self.status = dict(**self.metadata, available=available, follow=follow,
                           names=[self.cams[self.ids[i]]["name"] for i in available])
        if not available:
            self.status["loading"] = f"Waiting for the first of {len(self.ids):,} training predictions…"
        self.follow = follow

    def start(self):
        try:
            if self.world:
                cache = (self.args.cache or self.parent / "nht/priors/worldmirror_all").expanduser()
                self.status = dict(loading="Waiting for WorldMirror export settings…")
                print(f"Watching {cache} for WorldMirror training views", flush=True)
                while not any((cache / name).is_file() for name in (".config.json", "manifest.json")):
                    if self.producer is not None and self.producer.done():
                        self.producer.result()
                    if self.stop.wait(1):
                        return
            self.load()
        except Exception as exc:
            traceback.print_exc()
            self.status = dict(error=f"{type(exc).__name__}: {str(exc)[:300]}. Check the server log.")

    def catalog(self):
        if self.follow and time.monotonic() >= self.next_refresh and self.refresh_lock.acquire(False):
            try:
                self.refresh()
                if self.producer is not None and self.producer.done():
                    self.producer.result()
            except Exception as exc:
                traceback.print_exc()
                self.follow = False
                self.status = dict(error=f"{type(exc).__name__}: {str(exc)[:300]}. Check the server log.")
            finally:
                self.refresh_lock.release()
        return self.status

    def frame(self, index):
        key = self.ids[index]
        cam = self.cams[key]
        view = raw_view(cam, self.side, self.device)
        h, w = view.z.shape
        z = view.z.cpu().numpy()
        with Image.open(cam["photo"]) as image:
            rgb = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            photo = io.BytesIO()
            rgb.save(photo, format="JPEG", quality=94, subsampling=0)
        scan = np.zeros_like(z)
        if self.points is not None:
            scan = project_scan(self.points, view.pose, view.K, (h, w), self.args.max_depth)
            scan[~np.isfinite(scan)] = 0.
        stats = compare(z, scan)
        joint = None
        confidence = None
        if self.world:
            with np.load(cam["path"], allow_pickle=False) as data:
                if "depth_confidence" in data:
                    from nht_prior_cloud import confidence_u8
                    confidence = encode(confidence_u8(data["depth_confidence"], z > 0).tobytes())
                if "joint_camera_indices" in data:
                    indices = data["joint_camera_indices"]
                    if indices.ndim != 1 or indices.dtype.kind not in "iu":
                        raise ValueError(f"Invalid joint camera indices for {cam['name']}")
                    ids = indices.tolist()
                    scale = float(data["group_scale"])
                    if (key not in ids or len(set(ids)) != len(ids) or any(i not in self.cams for i in ids)
                            or not np.isfinite(scale) or scale <= 0):
                        raise ValueError(f"Invalid training group for {cam['name']}")
                    # Capture indices include the held-out positions. Stable training
                    # indices, rather than offsets into a live file list, drive jumps.
                    origin = cam["c2w"][:3, 3]
                    joint = dict(names=[self.cams[i]["name"] for i in ids], scale=scale,
                                 indices=[self.train_index[i] for i in ids],
                                 capture_offsets=[i - key for i in ids],
                                 baselines_m=[float(np.linalg.norm(self.cams[i]["c2w"][:3, 3] - origin))
                                              for i in ids],
                                 strict=int(data["scale_strict_views"]), fallback=int(data["scale_fallback_views"]))
        # Keep the cached normal and depth untouched. Cross-view support gets
        # a separate byte beside the three encoded camera-normal components.
        normal = np.zeros((h, w, 4), np.uint8)
        normal[..., :3] = np.rint((view.normal.cpu().numpy() + 1) * 127.5).clip(0, 255)
        peers = []
        if view.typical_z > 0 and self.args.neighbors and self.neighbors is not None:
            peers = self.neighbors.choose(cam, view.typical_z, self.args.neighbors)
        if peers:
            others = (raw_view(self.cams[i], self.side, self.device) for i in peers)
            confirmed, support = refine(view, others, .02, min_support=1, relative=.05, normal_degrees=30.)
            normal[..., 3] = confirmed > 0
            stats["confirmed"] = support["integrated"]
        return dict(index=index, name=cam["name"], w=w, h=h, stats=stats, joint=joint,
                    K=view.K.tolist(), confidence=confidence,
                    peers=[self.cams[i]["name"] for i in peers], rgb=encode(photo.getvalue()),
                    depth=encode(z.astype("<f4", copy=False).tobytes()),
                    scan=encode(scan.astype("<f4", copy=False).tobytes()) if stats["hits"] else None,
                    normal=encode(normal.tobytes()))

    def render(self, request):
        index = request.get("index")
        if type(index) is not int or index not in self.status.get("available", ()):
            raise ValueError("Select a training view after initialization.")
        if "cloud" in request:
            scope = request["cloud"]
            if not self.world or scope not in ("neighbors", "group", "pass", "scene", "all", "detail", "scan"):
                raise ValueError("Select a WorldMirror cloud scope.")
            if scope == "all":
                from nht_prior_stream import overview
                response = overview(self, index, request.get("indices"))
            elif scope == "detail":
                from nht_prior_detail import detail
                response = detail(self, index, request.get("indices"), request.get("center"), request.get("radius"))
            elif scope == "scan":
                from nht_prior_cloud import scan_overview
                response = scan_overview(self, index)
            else:
                from nht_prior_cloud import cloud
                response = cloud(self, index, scope)
            payload = json.dumps(response, allow_nan=False, separators=(",", ":")).encode()
            return "application/json", gzip.compress(payload, compresslevel=1), {"Content-Encoding": "gzip"}
        if self.last is None or self.last[0] != index:
            payload = json.dumps(self.frame(index), allow_nan=False, separators=(",", ":")).encode()
            self.last = index, gzip.compress(payload, compresslevel=1)
        return "application/json", self.last[1], {"Content-Encoding": "gzip"}


class Handler(PreviewHandler):
    def do_GET(self):
        if self.path == "/prior_cloud.js":
            self.reply(200, "text/javascript; charset=utf-8", HTML.with_name("prior_cloud.js").read_bytes())
        elif self.path == "/":
            html = HTML.read_bytes()
            if self.server.preview.world:
                html = html.replace(b"MoGe-3", b"WorldMirror").replace(b"Single-image predictions", b"Joint predictions")
            self.reply(200, "text/html; charset=utf-8", html)
        else:
            super().do_GET()

    def do_POST(self):
        if self.path != "/frame":
            self.close_connection = True
            self.send_json(404, {})
        elif "names" not in self.server.preview.catalog():
            self.close_connection = True
            self.send_json(503, {"error": "Camera index unavailable"})
        else:
            super().do_POST()


def main():
    from nht_view_groups import add_group_options, configure_groups

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=tuple(PORTS))
    ap.add_argument("--model", choices=("moge3", "worldmirror"), default="moge3")
    add_group_options(ap)
    ap.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    ap.add_argument("--source", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--prepare-missing", action="store_true", help="Run the selected model for missing predictions")
    device = ap.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, default=0)
    device.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-lidar", action="store_true", help="Inspect predictions without points3D.bin")
    ap.add_argument("--neighbors", type=int, default=3, help="Cross-view comparisons per frame (0 to disable)")
    ap.add_argument("--max-depth", type=float, default=20., help="LiDAR projection range in metres")
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--public-host")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()
    configure_groups(args, ap)
    if (not 0 <= args.neighbors <= 8 or args.gpu < 0 or not np.isfinite(args.max_depth)
            or args.max_depth <= 0 or (args.port is not None and not 0 <= args.port <= 65535)):
        ap.error("Invalid port, GPU, neighbor count or projection range")
    if not args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        if not torch.cuda.is_available():
            ap.error("GPU unavailable. Choose another --gpu or use --cpu.")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    host = args.public_host or (public_host() if args.bind == "0.0.0.0" else args.bind)
    if ":" in host:
        host = "[" + host.strip("[]") + "]"
    ports = WORLD_PORTS if args.model == "worldmirror" else PORTS
    port = args.port if args.port is not None else ports[args.scene]
    token = secrets.token_urlsafe(24)
    with (ThreadPoolExecutor(max_workers=1) as worker, ThreadPoolExecutor(max_workers=1) as exporter,
          ThreadingHTTPServer((args.bind, port), Handler) as server):
        server.worker, server.preview = worker, Inspector(args)
        server.auth = ("Bearer " + token).encode()
        print(f"Open http://{host}:{server.server_port}/#key={token}", flush=True)
        print("Private link over plain HTTP. Ctrl+C to exit.", flush=True)
        if server.preview.world and args.prepare_missing:
            server.preview.producer = exporter.submit(input_paths, args, server.preview.parent)
        worker.submit(server.preview.start)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.preview.stop.set()


if __name__ == "__main__":
    main()
