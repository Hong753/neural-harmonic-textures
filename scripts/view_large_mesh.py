#!/usr/bin/env python3
"""Render the full Orange mesh to PNGs or serve a separate, bounded triangle preview."""

import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw


def stills_tool():
    sources = [Path(__file__).with_name(name) for name in ("nht_mesh_stills.cpp", "nht_preview_ply.h")]
    key = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()[:20]
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nht" / "stills" / key
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    binary = folder / "render"
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            compiler = shutil.which(os.environ.get("CXX") or "g++")
            if not compiler:
                raise ValueError("A C++17 compiler is needed. Set CXX to the g++ executable.")
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                dest = Path(temp) / "render"
                cmd = [compiler, "-O3", "-std=c++17", str(sources[0]), "-o", str(dest)]
                omp = subprocess.run(cmd + ["-fopenmp"], stderr=subprocess.PIPE)
                if omp.returncode:
                    subprocess.run(cmd, check=True)
                os.replace(dest, binary)
    return binary


def mesh_info(mesh):
    values = subprocess.check_output([str(stills_tool()), str(mesh)], text=True)
    verts, faces, stride, colored = map(int, values.split())
    return dict(vertices=verts, triangles=faces, stride=stride, has_colors=bool(colored))


def pick_mesh(parent, explicit):
    if explicit:
        mesh = explicit.expanduser().resolve()
        if mesh.is_dir():
            mesh /= "mesh.ply"
    else:
        root = parent / "nht/meshes"
        # Prefer the latest experiment in this conversation. Fall back to the
        # largest finished direct mesh. Never consider a generated preview.
        mesh = root / "worldmirror_direct_adaptive_covis32/mesh.ply"
        if not mesh.is_file():
            candidates = [p for p in root.glob("*_direct*/mesh.ply") if p.is_file()]
            if not candidates:
                raise ValueError(f"No direct mesh under {root}. Pass --mesh /absolute/path/to/mesh.ply")
            mesh = max(candidates, key=lambda p: p.stat().st_size)
    if not mesh.is_file():
        raise ValueError(f"Missing mesh: {mesh}")
    return mesh.resolve()


def get_cameras(scene, mesh, override):
    from nht_trajectory_dataset import RecordedCameras, _cameras, _registered_images

    report = mesh.with_name("report.json")
    meta = json.loads(report.read_text()) if report.is_file() else {}
    if meta.get("scene", scene) != scene:
        raise ValueError(f"The mesh report is for {meta['scene']}. Choose the matching scene.")
    if meta.get("coordinate_frame", "original COLMAP world") != "original COLMAP world":
        raise ValueError("This mesh uses a different coordinate frame. Supply a COLMAP-world mesh.")
    sources = [Path("/data/colmap_scenes") / scene]
    if scene == "orange4f":
        sources.append(Path("/data/gh_workspace/data/orange_4F_first_gs_input"))
    if meta.get("source_scene"):
        sources.insert(0, Path(meta["source_scene"]))
    if override:
        sources = [override.expanduser()]
    for source in sources:
        for sub in ("sparse/0", "sparse"):
            model = source / sub
            if (model / "images.bin").is_file() and (model / "cameras.bin").is_file():
                break
        else:
            continue
        break
    else:
        raise ValueError("Missing registered camera files. Pass --source /path/to/colmap_capture")
    cameras = _cameras(model / "cameras.bin")
    names, cids, w2c = zip(*_registered_images(model / "images.bin"))
    K, size = zip(*(cameras[c] for c in cids))
    poses = np.linalg.inv(np.stack(w2c))
    paths = [source / "images" / name for name in names]
    print(f"Using {len(names):,} registered cameras from {model}", flush=True)
    return source.resolve(), RecordedCameras(list(names), poses, np.stack(K), np.array(size), paths, np.array(cids))


def source_id(mesh):
    st = mesh.stat()
    return [str(mesh), st.st_size, st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns]


def camera_input(cameras, ids, width):
    lines = [str(len(ids))]
    for i in ids:
        if i < 0 or i >= len(cameras.names):
            raise ValueError(f"Camera {i} is outside 0..{len(cameras.names)-1}")
        w, h = cameras.sizes[i]
        out_w = min(width, int(w))
        out_h = round(h*out_w/w)
        k = np.diag([out_w/w, out_h/h, 1.]) @ cameras.Ks[i]
        pose = cameras.camtoworlds[i]
        params = [out_w, out_h, k[0, 0], k[1, 1], k[0, 2], k[1, 2],
                  *pose[:3, 3], *pose[:3, :3].T.reshape(-1)]
        lines.append(" ".join(map(str, params)))
    return "\n".join(lines) + "\n"


def render_stills(mesh, cameras, out, args, info):
    ids = args.views or np.linspace(0, len(cameras.names)-1, min(4, len(cameras.names)), dtype=int).tolist()
    if len(set(ids)) != len(ids) or len(ids) > 16:
        raise ValueError("Choose 1 to 16 distinct zero-based registered camera indices")
    params = camera_input(cameras, ids, args.width)
    identity = source_id(mesh)
    print("Rendering original triangles at " + ", ".join(f"{i} ({cameras.names[i]})" for i in ids), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        scratch = Path(temp)
        subprocess.run([str(stills_tool()), str(mesh), temp], text=True, input=params, check=True)
        if source_id(mesh) != identity:
            raise ValueError("Mesh changed while rendering. Retry with the complete PLY.")
        styles = ("color", "clay") if info["has_colors"] else ("clay",)
        columns = len(styles)
        cell = min(args.width, 960)
        # Bound the overview dimensions even for many high resolution views.
        row = min(720, 6400 // len(ids))
        board = Image.new("RGB", (columns*cell, (row+30)*len(ids)), (18, 24, 32))
        draw = ImageDraw.Draw(board)
        for j, i in enumerate(ids):
            for col, style in enumerate(styles):
                x, y = col*cell, j*(row+30)
                with Image.open(scratch / f"{j}-{style}.ppm") as image:
                    name = f"camera_{i:06d}_{style}.png"
                    image.save(scratch / name)
                    os.replace(scratch / name, out / name)
                    image.thumbnail((cell, row), Image.Resampling.LANCZOS)
                    board.paste(image, (x + (cell-image.width)//2, y+30))
                draw.text((x+10, y+6), f"Camera {i}    {style.capitalize()}    {cameras.names[i]}",
                          fill=(220, 227, 236))
        board.save(scratch / "preview.png")
        os.replace(scratch / "preview.png", out / "preview.png")
    print(f"Full mesh preview: {out / 'preview.png'}", flush=True)
    return out / "preview.png"


def get_proxy(mesh, out, cap):
    from nht_mesh_proxy import build_proxy
    identity = source_id(mesh)
    key = hashlib.sha256(json.dumps([identity, cap, 1]).encode()).hexdigest()[:16]
    folder = out / f"proxy_{cap}_{key}"
    dest = folder / "preview.ply"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".preview.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.is_file():
            stats = json.loads((folder / "preview.json").read_text())
            if stats["source"] != identity or stats["bytes"] != dest.stat().st_size:
                raise ValueError(f"Invalid proxy in {folder}. Select a fresh --output directory.")
            print(f"Reusing {dest}", flush=True)
        else:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                stage = Path(tmp) / "build"
                stage.mkdir()
                ply = stage / dest.name
                stats = build_proxy(mesh, ply, cap)
                if source_id(mesh) != identity:
                    raise ValueError("Mesh changed during preview generation. Retry after the write finishes.")
                stats.update(source=identity, max_faces=cap, bytes=ply.stat().st_size)
                (stage / "preview.json").write_text(json.dumps(stats, indent=2)+"\n")
                stage.rename(folder)
    print(f"Preview copy: {stats['triangles']:,} triangles, {stats['bytes']/1e6:.1f} MB · {dest}", flush=True)
    return dest, stats


def interactive(scene, raw, cameras, path, stats, gpu, device):
    from live_preview import Preview
    from nht_mesh_render import MeshRenderer

    # The original mesh must never enter this catalog or the GPU's BVH.
    origin = np.median(cameras.camtoworlds[:, :3, 3], axis=0)
    cameras.camtoworlds[:, :3, 3] -= origin
    transform = np.eye(4)
    transform[:3, 3] = -origin
    delta = np.linalg.norm(np.diff(cameras.camtoworlds[:, :3, 3], axis=0), axis=1)
    stride = np.clip(np.median(delta[delta > 1e-6]), .005, .20) if (delta > 1e-6).any() else .03
    styles = ["clay", "color", "normals"] if stats["has_colors"] else ["clay", "normals"]
    models = {}
    for style in styles:
        public = dict(id=style, name=f"Preview · {style.capitalize()}", step=0, kind="mesh")
        models[style] = SimpleNamespace(key=style, kind="mesh", path=path, public=lambda p=public: p)
    meta = SimpleNamespace(scene=scene, raw=raw, cameras=cameras, count=len(cameras.names),
                           stride=float(stride), scan=lambda: (models, []))

    class MeshPreview(Preview):
        @staticmethod
        def collect():
            gc.collect()

        def renderer(self, model):
            # Keep only one BVH and regenerate on a change of shading style.
            if model.key not in self.cache:
                self.release()
                self.cache[model.key] = MeshRenderer(path, transform, 1., model.key, device)
            return self.cache[model.key]

    return MeshPreview(meta, gpu, capacity=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("orange4f", "orange_office"))
    parser.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    parser.add_argument("--mesh", type=Path, help="Explicit original mesh.ply or its directory")
    parser.add_argument("--source", type=Path, help="Raw COLMAP capture")
    parser.add_argument("--output", type=Path, help="Preview directory (separate from the original mesh)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--info", action="store_true", help="Show header statistics, then exit")
    modes.add_argument("--serve", action="store_true", help="Build or reuse a small triangle mesh and serve it")
    modes.add_argument("--proxy-only", action="store_true", help="Write the smaller triangle mesh and exit")
    parser.add_argument("--views", type=int, nargs="+", help="Zero-based cameras for full-mesh PNGs")
    parser.add_argument("--width", type=int, default=1200, help="Width of individual PNGs")
    parser.add_argument("--max-faces", type=int, default=2_000_000, help="Proxy triangle budget")
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--public-host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if (args.gpu<0 or not 64<=args.width<=8192 or not 1<=args.max_faces<=20_000_000 or
            args.port is not None and not 1<=args.port<=65535):
        parser.error("Check GPU, image width, face budget and port")
    if args.views and (args.serve or args.proxy_only or args.info):
        parser.error("--views applies to full mesh PNG rendering only")
    parent = (args.root.expanduser() / args.scene).resolve()
    mesh = pick_mesh(parent, args.mesh)
    print(f"Source: {mesh} ({mesh.stat().st_size/1e9:.2f} GB)", flush=True)
    info = mesh_info(mesh)
    print(f"{info['vertices']:,} vertices · {info['triangles']:,} triangles · "
          f"{info['stride']} bytes/vertex · 13 bytes/face", flush=True)
    if args.serve or args.proxy_only or args.info:
        print(f"Temporary index for a new interactive copy: {info['vertices']*4/1e9:.2f} GB on disk", flush=True)
    if args.info:
        return
    out = (args.output or parent / "nht/mesh_previews" / mesh.parent.name).expanduser().resolve()
    if out == mesh.parent:
        raise ValueError("Choose an output directory separate from the original mesh")
    if args.serve or args.proxy_only:
        if args.serve:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            from live_preview import public_host, serve
            import open3d
            import warp as wp
            wp.init()
            if not wp.is_cuda_available():
                raise ValueError(f"GPU {args.gpu} unavailable. Omit --serve for headless CPU rendering.")
            raw, cameras = get_cameras(args.scene, mesh, args.source)
        path, stats = get_proxy(mesh, out, args.max_faces)
        if args.serve:
            viewer = interactive(args.scene, raw, cameras, path, stats, args.gpu, "cuda:0")
            host = args.public_host or (public_host() if args.bind=="0.0.0.0" else args.bind)
            port = args.port or (8140 if args.scene=="orange4f" else 8141)
            serve(viewer, args.bind, port, host, secrets.token_urlsafe(18))
    else:
        _, cameras = get_cameras(args.scene, mesh, args.source)
        render_stills(mesh, cameras, out, args, info)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Preview stopped: {exc}")
