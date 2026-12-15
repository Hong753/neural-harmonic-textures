#!/usr/bin/env python3
"""Train fresh 3DGS and optional 3DGUT controls and export aligned 120k RGB comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from nht_checkpoints import select_checkpoint
from nht_compare import SCENES, UPDATE, check_control, run_dir
from probe_local_training import validate_scene_paths

HERE = Path(__file__).resolve().parent


def raw_scene(scene, parent, explicit):
    if explicit:
        source = explicit.expanduser().resolve()
    else:
        source = Path("/data/colmap_scenes") / scene
        if scene == "orange4f" and not (source / "images").is_dir():
            source = Path("/data/gh_workspace/data/orange_4F_first_gs_input")
    # An existing reference can identify an alternate mount of the raw capture.
    # Training itself only reads raw COLMAP and does not require an NHT run.
    try:
        ref = run_dir(parent, SCENES[scene][0])
        expected = Path(json.loads((ref / "probe.json").read_text())["source_scene"])
    except FileNotFoundError:
        pass
    else:
        if expected.is_dir():
            if explicit and not expected.samefile(source):
                raise ValueError(f"Raw input differs from the Continuous capture: {expected}")
            source = expected
    validate_scene_paths(source)
    return source.resolve()


def train(method, gpu, parent, source, background=False):
    dest = parent / "nht" / (method + "_continuous")
    if dest.exists():
        try:
            check_control(dest, method)
            select_checkpoint(dest, UPDATE)
        except (ValueError, KeyError, OSError) as exc:
            raise ValueError(f"Preserving incomplete or incompatible run {dest}: {exc}") from exc
        print(f"Reusing completed control: {dest}", flush=True)
    else:
        env = dict(os.environ, SOURCE=str(source), CUDA_VISIBLE_DEVICES=str(gpu),
                   OUTPUT_ROOT=str(dest.parent), RESULT_DIR=str(dest), NHT_LOG_ROOT=str(dest.parent),
                   STOP_STEP=str(UPDATE), PYTHONUNBUFFERED="1")
        cmd = ["bash", str(HERE / "train_a100_orange4f.sh"), method, str(gpu)]
        if background:
            with tempfile.NamedTemporaryFile(mode="w", prefix=method + "-", suffix=".log",
                                             dir=dest.parent, delete=False) as log:
                print(f"{method} on GPU {gpu}. Follow progress: tail -f {log.name}", flush=True)
                try:
                    subprocess.run(cmd, cwd=HERE.parent, env=env, check=True,
                                   stdout=log, stderr=subprocess.STDOUT)
                except subprocess.CalledProcessError:
                    print(f"{method} failed. Inspect {log.name}", file=sys.stderr, flush=True)
                    raise
            if (dest / "training.log").is_file():
                Path(log.name).unlink()
        else:
            subprocess.run(cmd, cwd=HERE.parent, env=env, check=True)
        check_control(dest, method)
        select_checkpoint(dest, UPDATE)
    stats = (dest / "stats" / f"val_step{UPDATE - 1}.json").read_text()
    print(f"{parent.name} | {method} | final validation | {stats}", flush=True)


def export(args, methods):
    subprocess.run([sys.executable, "-u", str(HERE / "nht_compare.py"), args.scene,
                    "--root", str(args.root), "--repo", str(HERE.parent), "--gpu", str(args.gpu),
                    "--controls", *methods], cwd=HERE.parent, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=list(SCENES))
    ap.add_argument("--gpu", required=True, type=int, help="3DGS and comparison GPU")
    ap.add_argument("--gut-gpu", type=int, help="Also train 3DGUT. The same GPU runs both sequentially.")
    ap.add_argument("--skip-video", action="store_true", help="Train and evaluate without exporting comparisons")
    ap.add_argument("--source", type=Path, help="Raw COLMAP scene override")
    ap.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    args = ap.parse_args()
    if args.gpu < 0 or (args.gut_gpu is not None and args.gut_gpu < 0):
        ap.error("GPU IDs must be nonnegative")
    args.root = args.root.expanduser().resolve()
    parent = args.root / args.scene
    source = raw_scene(args.scene, parent, args.source)
    (parent / "nht").mkdir(parents=True, exist_ok=True)
    print(f"{args.scene} | Native input: {source} | Full {UPDATE:,}-step Continuous controls", flush=True)
    # Export the primary comparison as soon as its checkpoint is ready. An
    # optional run on another GPU can continue during rendering and encoding.
    parallel = args.gut_gpu is not None and args.gut_gpu != args.gpu
    with ThreadPoolExecutor(max_workers=1) as pool:
        gut = pool.submit(train, "3dgut", args.gut_gpu, parent, source, True) if parallel else None
        train("3dgs", args.gpu, parent, source)
        if not args.skip_video:
            export(args, ["3dgs"])
        if args.gut_gpu is None:
            return
        if gut is None:
            train("3dgut", args.gut_gpu, parent, source)
        else:
            gut.result()
        if not args.skip_video:
            export(args, ["3dgs", "3dgut"])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"RGB controls stopped: {exc}")
