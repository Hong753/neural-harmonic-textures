"""Browse saved Orange4F PNGs across runs without loading a GPU checkpoint."""

import argparse
from functools import partial
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import socket
from urllib.parse import quote, unquote, urlsplit


DEFAULT_ROOT = Path("/data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k")


class RenderHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, root, **kwargs):
        self.root = root
        super().__init__(*args, **kwargs)

    def listing(self, title, entries):
        links = "".join(f'<li><a href="{escape(url)}">{escape(name)}</a></li>'
                        for name, url in entries)
        title = escape(title)
        body = (f'<!doctype html><meta charset="utf-8"><title>{title}</title>'
                f'<h1>{title}</h1><ul>{links}</ul>').encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)

    def do_GET(self):
        parts = unquote(urlsplit(self.path).path).strip("/").split("/")
        if parts == [""]:
            runs = (run for run in sorted(self.root.iterdir())
                    if not run.is_symlink() and (run / "renders").is_dir()
                    and not (run / "renders").is_symlink())
            self.listing("Orange4F renders", ((r.name, f"/{quote(r.name)}/") for r in runs))
            return
        if len(parts) > 2 or any(p in ("", ".", "..") or "\x00" in p for p in parts):
            self.send_error(404)
            return
        run = self.root / parts[0]
        renders = run / "renders"
        if run.is_symlink() or renders.is_symlink() or not renders.is_dir():
            self.send_error(404)
            return
        if len(parts) == 1:
            entries = ((p.name, f"/{quote(run.name)}/{quote(p.name)}")
                       for p in sorted(renders.glob("*.png")) if p.is_file() and not p.is_symlink())
            self.listing(f"{run.name} renders", entries)
            return
        path = renders / parts[1]
        if path.suffix != ".png" or path.is_symlink() or not path.is_file():
            self.send_error(404)
            return
        with path.open("rb") as image:
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(os.fstat(image.fileno()).st_size))
            self.end_headers()
            if self.command == "GET":
                shutil.copyfileobj(image, self.wfile)

    do_HEAD = do_GET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--public-host", help="Server address to print in the browser link")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"Missing runs directory: {args.root}")
    connection = os.environ.get("SSH_CONNECTION", "").split()
    host = args.public_host or (connection[2] if len(connection) == 4 else socket.getfqdn())
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    handler = partial(RenderHandler, root=args.root.resolve())
    with ThreadingHTTPServer(("0.0.0.0", args.port), handler) as server:
        print(f"Open http://{host}:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
