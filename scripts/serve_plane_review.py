"""Serve the fitted plane gallery and print the URLs to open on the SSH client."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import os
from pathlib import Path
import socket


DEFAULT_DIRECTORY = Path("/data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k/priors/planargs_all/review")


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
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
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
        print(f"3D planes (after geometry): {url}/cloud.html", flush=True)
        print(f"Serving {directory}", flush=True)
        try:
            listener.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
