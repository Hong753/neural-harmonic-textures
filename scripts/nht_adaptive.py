"""Build and load the CPU adaptive surface extractor for the active Conda interpreter."""

from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile


@lru_cache(maxsize=1)
def native():
    """Compile once per source/ABI, including when two scenes start together."""
    import fcntl
    try:
        import pybind11
    except ImportError as e:
        raise RuntimeError("Install pybind11 in this environment: python -m pip install pybind11==2.13.6") from e
    source = Path(__file__).with_name("nht_adaptive.cpp").resolve()
    header = source.with_name("nht_mesh_simplify.h")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    tag = hashlib.sha256(source.read_bytes() + header.read_bytes() +
                         (suffix + sys.version + pybind11.__version__).encode()).hexdigest()[:20]
    # Only the compiled binary is cached here. Scene data stays with the run.
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nht" / "extensions" / tag
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    dest = folder / ("_nht_adaptive" + suffix)
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.is_file():
            compiler = shutil.which(os.environ.get("CXX") or "g++")
            if not compiler:
                raise RuntimeError("Set CXX to your C++17 compiler, e.g. /usr/bin/g++")
            print("Building adaptive mesh module with", compiler, flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                out = Path(tmp) / dest.name
                cmd = [compiler, "-O3", "-std=c++17", "-fPIC", "-shared", "-fvisibility=hidden",
                       "-I" + pybind11.get_include(), "-I" + sysconfig.get_path("include"),
                       "-o", str(out), str(source)]
                subprocess.run(cmd, check=True)
                os.replace(out, dest)
    spec = importlib.util.spec_from_file_location("_nht_adaptive", dest)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AdaptiveVolume:
    """Stream oriented sample records to a temporary file and extract shared dual vertices."""

    def __init__(self, work, pitch):
        self.path = Path(work) / "samples.bin"
        self.volume = native().Volume(str(self.path), pitch, 2.)
        self.pitch = pitch
        self.report = None

    def integrate(self, z, normals, color, anchors, K, pose):
        self.volume.integrate(z, normals, color, anchors, K, pose)

    def extract_triangle_mesh(self):
        import open3d as o3d
        from tqdm import trange

        tiles = self.volume.seal()
        print(f"Oriented samples on disk: {self.path.stat().st_size / 2**30:.2f} GiB", flush=True)
        for _ in trange(tiles, desc="Adaptive directional TSDF", unit="tile"):
            self.volume.process()
        self.report = self.volume.stats()
        self.report.update(cell_sizes_m=[self.pitch * k for k in (1, 2, 4)],
                           support_radii_m=[self.pitch * k for k in (2, 4, 8)],
                           block_side_m=self.pitch * 8, tile_side_m=self.pitch * 128,
                           extraction="dual surface nets with shared transition vertices")
        xyz, color, faces = self.volume.finish()
        self.path.unlink()
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(xyz)
        mesh.vertex_colors = o3d.utility.Vector3dVector(color)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        return mesh
