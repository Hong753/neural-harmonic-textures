"""Serve the fitted plane gallery and print the URLs to open on the SSH client."""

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


DEFAULT_DIRECTORY = Path("/data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k/priors/planargs_all/review")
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

    def reply(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return BytesIO(body)

    def log_request(self, code="-", size="-"):
        if code != 200 or urlsplit(self.path).path != "/_status.json":
            super().log_request(code, size)

    def end_headers(self):
        if urlsplit(self.path).path in ("/", "/index.html", "/cloud.html", "/review-data.js", "/_status.json"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_head(self):
        path = urlsplit(self.path).path
        if path == "/_status.json":
            return self.reply(json.dumps(self.progress.snapshot()).encode(), "application/json")
        if path in ("/", "/index.html", "/cloud.html"):
            directory = self.progress.directory
            page = "cloud.html" if path == "/cloud.html" else "index.html"
            if not (directory / page).is_file():
                return self.reply((TEMPLATES / "plane_review_wait.html").read_bytes(), "text/html; charset=utf-8")
            if page == "index.html" and (directory / ".nht-plane-review").is_file():
                # Earlier generated galleries have the same data but lack the live refresh script.
                return self.reply((TEMPLATES / "plane_review.html").read_bytes(), "text/html; charset=utf-8")
        if path in ("/index.html", "/cloud.html", "/review-data.js"):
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
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--public-host", help="Address your browser uses to reach the server, e.g. behind NAT")
    args = parser.parse_args()
    host = args.public_host or server_ip()
    directory = args.directory.expanduser().resolve()
    handler = partial(ReviewHandler, progress=GalleryProgress(directory))
    if ":" in host:
        class IPv6Server(ThreadingHTTPServer):
            address_family = socket.AF_INET6

        listener = IPv6Server(("::", args.port), handler)
        host = "[" + host.strip("[]").replace("%", "%25") + "]"
    else:
        listener = ThreadingHTTPServer(("0.0.0.0", args.port), handler)
    with listener:
        url = f"http://{host}:{listener.server_port}"
        print(f"Camera priors: {url}/", flush=True)
        print(f"3D planes: {url}/cloud.html", flush=True)
        print(f"Serving {directory}", flush=True)
        try:
            listener.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
