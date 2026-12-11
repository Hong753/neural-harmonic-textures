"""Manage one interactive NHT checkpoint renderer for a scene dashboard."""

from collections import deque
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading


VIEW_SCRIPT = Path(__file__).with_name("view.sh").resolve()
# view.sh asks Viser to advertise this address in its log. The dashboard
# constructs the public URL from the browser's hostname and the confirmed port.
VIEW_ADDRESS = re.compile(r"Open http://127\.0\.0\.1:(\d+)/")


class RendererManager:
    def __init__(self, gpu, port):
        if not 1 <= port <= 65535:
            raise ValueError("The interactive viewer requires a port between 1 and 65535.")
        self.gpu = str(gpu)
        if not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[a-zA-Z0-9/-]+", self.gpu):
            raise ValueError("Choose one GPU index or UUID for the interactive viewer.")
        self.port = port
        self._lock = threading.Lock()
        self._process = None
        self._checkpoint = None
        self._state = "idle"
        self._error = None
        self._closed = False

    def _snapshot(self):
        return {"state": self._state, "checkpoint": self._checkpoint,
                "port": self.port, "gpu": self.gpu, "error": self._error}

    def status(self):
        with self._lock:
            return self._snapshot()

    def _terminate(self):
        # Kill the process group, since the launcher runs both Bash and Python.
        process = self._process
        self._process = None
        if process is None:
            return True
        try:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            # The shell may exit before the GPU worker finishes shutting down.
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._process = process
            self._state = "error"
            self._error = "The previous GPU renderer is still shutting down. Retry in a moment."
            return False
        return True

    def _read_output(self, process):
        lines = deque(maxlen=5)
        correct_port = False
        with process.stdout as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                lines.append(line[-600:])
                with self._lock:
                    if self._process is not process:
                        return
                    match = VIEW_ADDRESS.fullmatch(line)
                    if match:
                        actual = int(match[1])
                        if actual != self.port:
                            self._error = (f"Viewer port {self.port} is occupied. "
                                           f"Viser tried port {actual}.")
                            self._state = "error"
                            self._terminate()
                            return
                        correct_port = True
                    if correct_port and line == "Viewer running... Ctrl+C to exit.":
                        self._state = "ready"
        code = process.wait()
        with self._lock:
            if self._process is process:
                self._process = None
                self._state = "error"
                self._error = f"Viewer exited with code {code}. " + "\n".join(lines)

    def select(self, checkpoint_id, path):
        """Load a checkpoint path already validated by the scene's inventory."""
        with self._lock:
            if self._closed:
                raise RuntimeError("The dashboard is shutting down.")
            if self._state in ("ready", "loading") and checkpoint_id == self._checkpoint:
                return self._snapshot()
            if not self._terminate():
                return self._snapshot()
            self._checkpoint = checkpoint_id
            self._error = None
            self._state = "loading"
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("0.0.0.0", self.port))
            except OSError as exc:
                self._state = "error"
                self._error = f"Cannot use viewer port {self.port}: {exc.strerror}."
                return self._snapshot()
            try:
                # The dashboard runs under nht-a100. Use its Python for view.sh
                # even if a different Python is first on the parent shell PATH.
                env = dict(os.environ, PYTHONUNBUFFERED="1")
                env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
                process = subprocess.Popen(
                    ["bash", str(VIEW_SCRIPT), "--ckpt", str(path), "--gpu", self.gpu,
                     "--port", str(self.port), "--public-host", "127.0.0.1",
                     "--output_dir", str(Path(path).parent.parent / "viewer")],
                    env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True,
                )
            except OSError as exc:
                self._state = "error"
                self._error = str(exc)
                return self._snapshot()
            self._process = process
            threading.Thread(target=self._read_output, args=(process,), daemon=True).start()
            return self._snapshot()

    def stop(self):
        with self._lock:
            if not self._terminate():
                return self._snapshot()
            self._state = "idle"
            self._error = None
            self._checkpoint = None
            return self._snapshot()

    def close(self):
        with self._lock:
            self._closed = True
            self._terminate()
