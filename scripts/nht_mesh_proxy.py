"""Create a small, disposable colored triangle mesh for the GPU viewer."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def _binary() -> Path:
    src = Path(__file__).resolve().with_suffix(".cpp")
    header = src.with_name("nht_preview_ply.h")
    digest = hashlib.sha256(src.read_bytes() + header.read_bytes()).hexdigest()[:20]
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nht" / "extensions" / digest
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    executable = folder / "nht_mesh_proxy"
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not executable.is_file():
            compiler = shutil.which(os.environ.get("CXX") or "g++")
            if not compiler:
                raise RuntimeError("Set CXX to a C++17 compiler such as /usr/bin/g++")
            print(f"Compiling mesh preview tool with {compiler}", flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                output = Path(tmp) / executable.name
                subprocess.run([compiler, "-O3", "-std=c++17", "-D_FILE_OFFSET_BITS=64",
                                str(src), "-o", str(output)], check=True)
                os.replace(output, executable)
    return executable


def build_proxy(source: Path, dest: Path, max_faces: int = 2_000_000) -> dict:
    """Stream an Open3D binary triangle PLY. Use 4 temporary bytes per source vertex.

    Cell width doubles when the vertex or triangle budget is reached. All
    positions are clustered in metric COLMAP world space. This approximation
    can merge nearby surfaces and is intended only for interactive navigation.
    """
    source = Path(source).expanduser().resolve(strict=True)
    dest = Path(dest).expanduser().absolute()
    if not source.is_file():
        raise ValueError(f"Expected a PLY file: {source}")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Preserving existing file: {dest}")
    if type(max_faces) is not int or not 1 <= max_faces <= 20_000_000:
        raise ValueError("Choose a preview budget between 1 and 20,000,000 triangles")
    dest.parent.mkdir(parents=True, exist_ok=True)
    before = source.stat()
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".mesh-proxy-") as tmp:
        output, scratch = Path(tmp) / "preview.ply", Path(tmp) / "vertex-map.bin"
        proc = subprocess.run([str(_binary()), str(source), str(output), str(scratch), str(max_faces)],
                              text=True, stdout=subprocess.PIPE)
        if proc.returncode:
            raise RuntimeError(f"Mesh preview failed with code {proc.returncode}. See the terminal for details.")
        result = json.loads(proc.stdout)
        after = source.stat()
        if not os.path.samestat(before, after) or (before.st_size, before.st_mtime_ns) != (
                after.st_size, after.st_mtime_ns):
            raise RuntimeError("Source mesh changed during preview generation. Retry after extraction finishes.")
        # Publish a complete file and never replace an existing destination.
        os.link(output, dest)
    print(f"Preview: {result['triangles']:,} triangles, {result['vertices']:,} vertices, "
          f"{result['cell_size_m'] * 1000:g} mm cells", flush=True)
    return result
