"""Browse scene priors, saved evaluations and interactive NHT checkpoints."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import ipaddress
import json
import os
from pathlib import Path
import signal
import socket
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from plane_review_checkpoints import CheckpointInventory
from plane_review_camera3d import camera_cloud, camera_inventory
from plane_review_cloud import LiveCloud, live_page
from plane_review_layers import LayerStore, SOURCES
from plane_review_meshes import ASSETS as MESH_ASSETS, SceneMeshes
from plane_review_renderer import RendererManager
from plane_review_renders import RenderInventory
from plane_review_surface import SurfaceReview


SCENE_PORTS = {"orange4f": 8097, "orange_office": 8098}
VIEWER_PORTS = {"orange4f": 8107, "orange_office": 8108}
VIEWER_GPUS = {"orange4f": "0", "orange_office": "1"}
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
        self.cloud = LiveCloud(directory.parent, directory)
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
                exported = (self.directory / "index.html").is_file()
                has_images = any(stage["count"] > 0 for stage in stages.values())
                cloud = self.cloud.status()
                try:
                    projections = self.layers.inventory("lidar")
                    projection_status = {"count": len(projections["items"]), "complete": projections["complete"],
                                         "stage": projections.get("stage"), "available": bool(projections["items"])}
                except (ValueError, KeyError, OSError) as exc:
                    projection_status = {"count": 0, "complete": False, "available": False,
                                         "error": f"Could not read plane projections: {exc}"}
                has_projections = projection_status["available"]
                camera_ready = has_images or has_projections or exported
                stages.update(prior={"complete": (root / "prior/prior_manifest.json").is_file()},
                              gallery={"available": camera_ready, "complete": exported},
                              projections=projection_status,
                              cloud={"available": cloud["ready"], "stage": cloud["stage"],
                                     "complete": cloud["stage"] in ("final", "gallery")})
                self.data = {"total_views": total, "stages": stages, "camera_ready": camera_ready,
                             "cloud_ready": cloud["ready"], "gallery_export_ready": exported}
                self.next_scan = monotonic() + 2
            return self.data


class SceneRuns:
    def __init__(self, scene, root, renderer):
        self.scene = scene
        self.checkpoints = CheckpointInventory(root)
        self.renders = RenderInventory(root)
        self.meshes = SceneMeshes(root)
        self.surface = SurfaceReview(root / "priors/planargs_all/surface_targets")
        self.renderer = renderer


class ReviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, progress, runs, **kwargs):
        self.progress = progress
        self.runs = runs
        super().__init__(*args, directory=str(progress.directory), **kwargs)

    def reply(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return BytesIO(body)

    def log_request(self, code="-", size="-"):
        path = urlsplit(self.path).path
        poll = path in ("/_status.json", "/api/reconstruction", "/api/renders", "/api/cloud/status", "/api/surface/meshes") or path.endswith("/views")
        if code != 200 or not poll:
            super().log_request(code, size)

    def end_headers(self):
        path = urlsplit(self.path).path
        if (path in ("/", "/index.html", "/camera", "/camera/", "/cloud.html", "/review-data.js", "/_status.json")
                or path.startswith(("/prior/", "/api/", "/reconstruction", "/renders", "/camera/", "/pixelwise-3d", "/surface"))):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def layer_api(self, parts):
        if len(parts) >= 2 and parts[0] in SOURCES:
            try:
                if parts[1:] == ["views"]:
                    data = self.progress.layers.inventory(parts[0])
                    return self.reply(json.dumps(data).encode(), "application/json")
                if len(parts) == 3 and parts[0] == "pixelwise" and parts[2] == "cloud":
                    if len(parts[1]) == 64 and all(c in "0123456789abcdef" for c in parts[1]):
                        return self.reply(camera_cloud(self.progress.layers, parts[1]), "text/html; charset=utf-8")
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
        pages = {"/reconstruction": "plane_review_reconstruction.html", "/renders": "plane_review_renders.html",
                 "/camera": "plane_review_camera_live.html", "/pixelwise-3d": "plane_review_camera3d.html",
                 "/surface": "plane_review_surface.html"}
        page = pages.get(path.rstrip("/"))
        if page:
            return self.reply((TEMPLATES / page).read_bytes(), "text/html; charset=utf-8")
        if path.startswith("/api/surface/"):
            parts = path.strip("/").split("/")
            try:
                if parts[2:] == ["meshes"]:
                    return self.reply(json.dumps(self.runs.meshes.list()).encode(), "application/json")
                if len(parts) == 5 and parts[2] == "meshes":
                    update, name = parts[3:]
                    stream = self.runs.meshes.open(update, name)
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", MESH_ASSETS[name])
                        self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                        if name == "mesh.ply":
                            filename = f"{self.runs.scene}-update_{update}.ply"
                            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                        self.end_headers()
                    except BaseException:
                        stream.close()
                        raise
                    return stream
                if parts[2:] == ["views"]:
                    return self.reply(json.dumps(self.runs.surface.inventory()).encode(), "application/json")
                if len(parts) == 4:
                    body, mime = self.runs.surface.asset(parts[2], parts[3])
                    return self.reply(body, mime)
            except FileNotFoundError:
                pass
            except (ValueError, OSError, KeyError) as exc:
                self.log_error("Could not read dense surface target: %s", exc)
                return self.reply(b'{"error":"Could not read surface target."}', "application/json", 422)
            return self.reply(b'{"error":"Surface target unavailable."}', "application/json", 404)
        if path == "/api/pixelwise-3d/views":
            return self.reply(json.dumps(camera_inventory(self.progress.layers)).encode(), "application/json")
        if path == "/api/reconstruction":
            data = {"scene": self.runs.scene, "checkpoints": self.runs.checkpoints.list(),
                    "renderer": self.runs.renderer.status()}
            return self.reply(json.dumps(data).encode(), "application/json")
        if path == "/api/renders":
            data = {"scene": self.runs.scene, "renders": self.runs.renders.list()}
            return self.reply(json.dumps(data).encode(), "application/json")
        if path.startswith("/api/renders/") and path.endswith(".png"):
            image_id = path[len("/api/renders/"):-4]
            try:
                image = self.runs.renders.resolve(image_id).open("rb")
            except FileNotFoundError:
                return self.reply(b'{"error":"Render unavailable."}', "application/json", 404)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(os.fstat(image.fileno()).st_size))
            self.end_headers()
            return image
        if path in ("/", "/index.html"):
            return self.reply((TEMPLATES / "plane_review_home.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/_status.json":
            return self.reply(json.dumps(self.progress.snapshot()).encode(), "application/json")
        parts = path.strip("/").split("/")
        if parts[:2] == ["api", "prior"]:
            return self.layer_api(parts[2:])
        if len(parts) == 2 and parts[0] == "prior" and parts[1] in SOURCES:
            return self.reply((TEMPLATES / "plane_review_layer.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/cloud.html":
            return self.reply(live_page(), "text/html; charset=utf-8")
        if path == "/api/cloud/status":
            return self.reply(json.dumps(self.progress.cloud.status()).encode(), "application/json")
        if path == "/api/cloud/view":
            try:
                return self.reply(self.progress.cloud.page(), "text/html; charset=utf-8")
            except FileNotFoundError:
                return self.reply(b"Waiting for the first fitted point cloud.", "text/plain", 404)
            except (ValueError, OSError) as exc:
                self.log_error("Could not read fitted plane cloud: %s", exc)
                return self.reply(b"Could not read the fitted point cloud.", "text/plain", 422)
        if path.rstrip("/") == "/camera/export":
            directory = self.progress.directory
            if not (directory / "index.html").is_file():
                return self.reply(b"The static camera export is unavailable.", "text/plain", 404)
            template = (TEMPLATES / "plane_review.html" if (directory / ".nht-plane-review").is_file()
                        else directory / "index.html")
            html = template.read_bytes().replace(b"<head>", b'<head><base href="/">', 1)
            return self.reply(html, "text/html; charset=utf-8")
        if path == "/review-data.js":
            del self.headers["If-Modified-Since"]
        return super().send_head()

    def do_POST(self):
        path = urlsplit(self.path).path

        def respond(status, data):
            with self.reply(json.dumps(data).encode(), "application/json", status) as response:
                self.wfile.write(response.read())

        if path not in ("/api/reconstruction/load", "/api/reconstruction/stop"):
            return respond(404, {"error": "Unknown action."})
        origin, host = self.headers.get("Origin"), self.headers.get("Host")
        if (self.headers.get("Sec-Fetch-Site") == "cross-site"
                or origin not in (None, f"http://{host}", f"https://{host}")):
            return respond(403, {"error": "Open the controls on this scene's dashboard."})
        if self.headers.get_content_type() != "application/json":
            return respond(415, {"error": "Expected an application/json request."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024:
                return respond(400, {"error": "Expected a small JSON object."})
            payload = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError):
            return respond(400, {"error": "Invalid JSON request."})
        if not isinstance(payload, dict):
            return respond(400, {"error": "Expected a JSON object."})
        if path.endswith("/stop"):
            if payload:
                return respond(400, {"error": "Stop expects an empty object."})
            return respond(200, self.runs.renderer.stop())
        checkpoint_id = payload.get("checkpoint")
        if not isinstance(checkpoint_id, str) or set(payload) != {"checkpoint"}:
            return respond(400, {"error": "Select one checkpoint from this scene."})
        try:
            checkpoint = self.runs.checkpoints.resolve(checkpoint_id)
        except FileNotFoundError:
            return respond(404, {"error": "This checkpoint is unavailable. Refresh the list."})
        return respond(200, self.runs.renderer.select(checkpoint_id, checkpoint))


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
    parser.add_argument("--scene", choices=SCENE_PORTS, help="Scene to browse (default: orange4f)")
    parser.add_argument("--run-root", type=Path, help="Scene directory containing the training runs")
    parser.add_argument("--directory", type=Path, help="Override the scene review directory")
    parser.add_argument("--port", type=int, help="Override the scene dashboard port")
    parser.add_argument("--viewer-port", type=int, help="Port for the interactive NHT renderer")
    parser.add_argument("--viewer-gpu", help="Physical GPU ID for interactive rendering (Orange4F: 0, Orange Office: 1)")
    parser.add_argument("--public-host", help="Address your browser uses to reach the server, e.g. behind NAT")
    args = parser.parse_args()
    host = args.public_host or server_ip()
    directory = args.directory.expanduser().resolve() if args.directory else None
    run_root = args.run_root.expanduser().resolve() if args.run_root else None
    if not run_root and directory and directory.parent.parent.name == "priors":
        run_root = directory.parent.parent.parent
    inferred_scene = run_root.parent.parent.name if run_root else None
    scene = args.scene or (inferred_scene if inferred_scene in SCENE_PORTS else "orange4f")
    run_root = run_root or OUTPUTS / scene / "3dgs_finetuning/a100_nht_native120k"
    directory = directory or run_root / "priors/planargs_all/review"
    port = SCENE_PORTS[scene] if args.port is None else args.port
    viewer_port = VIEWER_PORTS[scene] if args.viewer_port is None else args.viewer_port
    if viewer_port == port:
        parser.error("--viewer-port and --port must be distinct")
    try:
        renderer = RendererManager(gpu=args.viewer_gpu or VIEWER_GPUS[scene], port=viewer_port)
    except ValueError as exc:
        parser.error(str(exc))
    handler = partial(ReviewHandler, progress=GalleryProgress(directory), runs=SceneRuns(scene, run_root, renderer))
    if ":" in host:
        class IPv6Server(ThreadingHTTPServer):
            address_family = socket.AF_INET6

        listener = IPv6Server(("::", port), handler)
        host = "[" + host.strip("[]").replace("%", "%25") + "]"
    else:
        listener = ThreadingHTTPServer(("0.0.0.0", port), handler)
    with listener:
        url = f"http://{host}:{listener.server_port}"
        print(f"Open scene dashboard: {url}/", flush=True)
        print(f"Serving {directory}", flush=True)
        print(f"Camera comparison: {url}/camera/  |  Camera planes in 3D: {url}/pixelwise-3d/", flush=True)
        print(f"Scene-wide LiDAR planes: {url}/cloud.html  |  Camera projections: {url}/prior/lidar/", flush=True)
        print(f"Dense surface targets and mesh downloads: {url}/surface/", flush=True)
        print(f"Reconstruction: {url}/reconstruction/  |  Saved renders: {url}/renders/", flush=True)
        print(f"Interactive renderer uses GPU {renderer.gpu} and port {viewer_port} when a checkpoint is loaded.", flush=True)

        def terminate(signum, _frame):
            raise SystemExit(128 + signum)

        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, terminate)
        try:
            listener.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            renderer.close()


if __name__ == "__main__":
    main()
