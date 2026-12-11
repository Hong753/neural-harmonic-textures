"""Serve the live prior dashboard, individual camera layers and fitted 3D planes."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import ipaddress
import json
import os
from pathlib import Path
import socket
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from plane_review_layers import LayerStore, SOURCES


SCENE_PORTS = {"orange4f": 8097, "orange_office": 8098}
OUTPUTS = Path("/data/3dgs_outputs")
TEMPLATES = Path(__file__).resolve().parent


def model_progress(folder):
    for filename in ("manifest.json", ".config.json"):
        try:
            names = json.loads((folder / filename).read_bytes())["images"]
        except (FileNotFoundError, KeyError, ValueError):
            continue
        total = len(names)
        if filename == "manifest.json":
            return {"count": total, "complete": True}, total
        expected = {str(folder / (name + ".npz")) for name in names}
        count = sum(os.path.join(root, name) in expected for root, _, files in os.walk(folder)
                    for name in files if name.endswith(".npz"))
        return {"count": count, "complete": False}, total
    return {"count": 0, "complete": False}, None


class GalleryProgress:
    def __init__(self, directory):
        self.directory = directory
        self.layers = LayerStore(directory.parent, directory)
        self.lock = Lock()
        self.next_scan = 0.0
        self.data = None

    def snapshot(self):
        # Share one scan among open camera/cloud tabs while thousands of maps arrive.
        with self.lock:
            if self.data is None or monotonic() >= self.next_scan:
                stages = {}
                total = None
                root = self.directory.parent
                for backend in ("sam3", "pixelwise", "moge3"):
                    stages[backend], expected = model_progress(root / backend)
                    if total is None:
                        total = expected
                camera = (self.directory / "index.html").is_file()
                cloud = (self.directory / "cloud.html").is_file()
                stages.update(prior={"complete": (root / "prior/prior_manifest.json").is_file()},
                              gallery={"complete": camera}, cloud={"complete": cloud})
                self.data = {"total_views": total, "stages": stages, "camera_ready": camera, "cloud_ready": cloud}
                self.next_scan = monotonic() + 2
            return self.data


class ReviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, progress, **kwargs):
        self.progress = progress
        super().__init__(*args, directory=str(progress.directory), **kwargs)

    def reply(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return BytesIO(body)

    def log_request(self, code="-", size="-"):
        path = urlsplit(self.path).path
        if code != 200 or (path != "/_status.json" and not path.endswith("/views")):
            super().log_request(code, size)

    def end_headers(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html", "/camera", "/camera/", "/cloud.html", "/review-data.js", "/_status.json") or path.startswith(("/prior/", "/api/prior/")):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def layer_api(self, parts):
        if len(parts) >= 2 and parts[0] in SOURCES:
            try:
                if parts[1:] == ["views"]:
                    data = self.progress.layers.inventory(parts[0])
                    return self.reply(json.dumps(data).encode(), "application/json")
                if (len(parts) == 3 and parts[2] in ("rgb", "prior") and len(parts[1]) == 64
                        and all(c in "0123456789abcdef" for c in parts[1])):
                    body, mime = self.progress.layers.asset(*parts)
                    return self.reply(body, mime)
            except FileNotFoundError:
                pass
            except (ValueError, KeyError, OSError) as exc:
                self.log_error("Could not read prior: %s", exc)
                return self.reply(b'{"error":"Could not read this prior."}', "application/json", 422)
        return self.reply(b'{"error":"View unavailable."}', "application/json", 404)

    def send_head(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            return self.reply((TEMPLATES / "plane_review_home.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/_status.json":
            return self.reply(json.dumps(self.progress.snapshot()).encode(), "application/json")
        parts = path.strip("/").split("/")
        if parts[:2] == ["api", "prior"]:
            return self.layer_api(parts[2:])
        if len(parts) == 2 and parts[0] == "prior" and parts[1] in SOURCES:
            return self.reply((TEMPLATES / "plane_review_layer.html").read_bytes(), "text/html; charset=utf-8")
        if path in ("/camera", "/camera/", "/cloud.html"):
            directory = self.progress.directory
            page = "cloud.html" if path == "/cloud.html" else "index.html"
            if not (directory / page).is_file():
                return self.reply((TEMPLATES / "plane_review_wait.html").read_bytes(), "text/html; charset=utf-8")
            if page == "index.html":
                template = (TEMPLATES / "plane_review.html" if (directory / ".nht-plane-review").is_file()
                            else directory / page)
                html = template.read_bytes().replace(b"<head>", b'<head><base href="/">', 1)
                return self.reply(html, "text/html; charset=utf-8")
        if path in ("/cloud.html", "/review-data.js"):
            del self.headers["If-Modified-Since"]
        return super().send_head()


def server_ip():
    connection = os.environ.get("SSH_CONNECTION", "").split()
    if len(connection) == 4:
        try:
            return str(ipaddress.ip_address(connection[2]))
        except ValueError:
            pass
    # A UDP connect selects the outbound interface without sending any data.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))
            return sock.getsockname()[0]
        except OSError:
            return socket.gethostbyname(socket.gethostname())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENE_PORTS, default="orange4f")
    parser.add_argument("--directory", type=Path, help="Override the scene review directory")
    parser.add_argument("--port", type=int, help="Override the scene dashboard port")
    parser.add_argument("--public-host", help="Address your browser uses to reach the server, e.g. behind NAT")
    args = parser.parse_args()
    host = args.public_host or server_ip()
    port = SCENE_PORTS[args.scene] if args.port is None else args.port
    scene_run = OUTPUTS / args.scene / "3dgs_finetuning/a100_nht_native120k"
    directory = (args.directory or scene_run / "priors/planargs_all/review").expanduser().resolve()
    handler = partial(ReviewHandler, progress=GalleryProgress(directory))
    if ":" in host:
        class IPv6Server(ThreadingHTTPServer):
            address_family = socket.AF_INET6

        listener = IPv6Server(("::", port), handler)
        host = "[" + host.strip("[]").replace("%", "%25") + "]"
    else:
        listener = ThreadingHTTPServer(("0.0.0.0", port), handler)
    with listener:
        url = f"http://{host}:{listener.server_port}"
        print(f"Open prior dashboard: {url}/", flush=True)
        print(f"Serving {directory}", flush=True)
        try:
            listener.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
