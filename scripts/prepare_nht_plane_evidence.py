"""Export calibrated monocular evidence on a deterministic subset of NHT training images."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from tqdm import tqdm

from nht_trajectory_dataset import _cameras, _registered_images


MODELS = {
    "moge3": "microsoft/moge-3-vitg",
    "pixelwise-planarity": "alpayozkan/pxwplanar-moge2-planarity",
}


def select_inputs(source, views):
    """Match the trainer's filename order and 1-in-8 held-out split."""
    model = source / "sparse" / "0"
    if not model.is_dir():
        model = source / "sparse"
    cams = _cameras(model / "cameras.bin")
    registered = _registered_images(model / "images.bin")
    train = [row for i, row in enumerate(registered) if i % 8 != 0]
    if not train:
        raise ValueError("No registered training cameras after the filename-sorted split")
    sample = np.linspace(0, len(train) - 1, min(views, len(train)), dtype=int)
    inputs = []
    input_hash = hashlib.sha256()
    for i in sample:
        name, cid, _ = train[i]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Expected relative COLMAP image path, got {name!r}")
        path = source / "images" / name
        K, size = cams[cid]
        with Image.open(path) as image:
            if image.size != size:
                raise ValueError(f"Camera {cid} expects {size}, got {image.size} in {path}")
        # Tie a reusable export to its actual input photos and native calibration.
        input_hash.update(json.dumps([name, cid, size, K.tolist()]).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                input_hash.update(block)
        inputs.append((name, path, K))
    return inputs, input_hash.hexdigest()


def load_backend(backend, model_name, device):
    import torch

    if backend == "moge3":
        from moge.model.v3 import MoGeModel
        model = MoGeModel.from_pretrained(model_name).to(device).eval()
        segment = None
    else:
        from pxwplanar.inference.planarity.moge_inference import MoGePlanarityInference
        from pxwplanar.shared.segmentation import compute_planar_segments

        model = MoGePlanarityInference.from_pretrained(model_name, device=device).model.eval()
        segment = compute_planar_segments

    @torch.inference_mode()
    def predict(rgb, fov_x, tokens):
        image = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.
        # The public planarity wrapper resizes to a fixed aspect ratio. Its
        # underlying four-head model accepts calibrated FOV and arbitrary RGB size.
        out = model.infer(image, fov_x=fov_x, num_tokens=tokens, apply_mask=True,
                          force_projection=True, use_fp16=torch.device(device).type == "cuda")
        depth = out["depth"].float().cpu().numpy()
        normals = out["normal"].float().cpu().numpy()
        valid = out["mask"].bool().cpu().numpy()
        h, w = rgb.shape[:2]
        if depth.shape != (h, w) or normals.shape != (h, w, 3) or valid.shape != (h, w):
            raise ValueError("The model returned maps that do not match the input camera grid")
        length = np.linalg.norm(normals, axis=-1)
        valid = valid & np.isfinite(depth) & (depth > 0) & np.isfinite(length) & (length > 1e-5)
        depth = np.where(valid, depth, 0.)
        unit = np.zeros_like(normals)
        np.divide(normals, length[..., None], out=unit, where=valid[..., None])
        result = {"depth": depth, "normal": unit.astype(np.float16), "valid": valid}
        if segment is not None:
            planar = (out["planarity"].float().cpu().numpy() > .3) & valid
            labels, _ = segment(planar.astype(np.int16), unit, depth, np.deg2rad(5.), .025,
                                neighbor_match_count_thresh=8, device=device)
            result["segments"] = np.where(planar, labels, 0).astype(np.int32)
        return result

    return predict


def write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def export(source, output, backend, model, views, max_side, tokens, device):
    source, output = source.expanduser().resolve(), output.expanduser().resolve()
    if output.is_relative_to(source):
        raise ValueError("Choose an output directory outside the input scene")
    inputs, digest = select_inputs(source, views)
    spec = {"version": 1, "source_scene": str(source), "camera_convention": "opencv",
            "depth_convention": "camera_z_metres", "backend": backend, "model": model,
            "test_every": 8, "num_tokens": tokens, "max_side": max_side, "inputs_sha256": digest,
            "images": [name for name, _, _ in inputs]}
    encoded = (json.dumps(spec, indent=2) + "\n").encode()
    output.mkdir(parents=True, exist_ok=True)
    # Protect the manifest and cache identity if another export targets this directory.
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = output / ".config.json"
        manifest = output / "manifest.json"
        for previous in (config, manifest):
            if previous.exists() and json.loads(previous.read_bytes()) != spec:
                raise ValueError(f"Different inputs or settings in {previous}. Choose another --output.")
        if not config.exists():
            # An interrupted first run always leaves .config.json before any maps.
            if any(output.rglob("*.npz")) and not manifest.exists():
                raise ValueError(f"Found untracked evidence files in {output}. Choose another --output.")
            write_atomic(config, lambda f: f.write(encoded))
        predict = None
        for name, path, K in tqdm(inputs, desc=backend, unit="view"):
            target = output / (name + ".npz")
            if target.is_file():
                continue
            if predict is None:
                predict = load_backend(backend, model, device)
            with Image.open(path) as raw:
                rgb = raw.convert("RGB")
                width, height = rgb.size
                ratio = min(1., max_side / max(width, height))
                size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
                if size != rgb.size:
                    rgb = rgb.resize(size, Image.Resampling.LANCZOS)
                image = np.array(rgb, dtype=np.uint8)
            fov_x = float(np.rad2deg(2 * np.arctan(width / (2 * K[0, 0]))))
            arrays = predict(image, fov_x, tokens)
            write_atomic(target, lambda f: np.savez_compressed(f, **arrays))
        write_atomic(manifest, lambda f: f.write(encoded))
    print(f"Evidence: {manifest} ({len(inputs)} training views)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="Native pinhole COLMAP scene (binary model)")
    ap.add_argument("--output", type=Path, required=True, help="Separate cache directory for this backend")
    ap.add_argument("--backend", choices=MODELS, required=True)
    ap.add_argument("--model", help="HF model ID or a local checkpoint")
    ap.add_argument("--views", type=int, default=64)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--num-tokens", type=int, help="Default: 2500 for MoGe-3, 1600 for PixelwisePlanarity")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tokens = args.num_tokens if args.num_tokens is not None else (2500 if args.backend == "moge3" else 1600)
    if min(args.views, args.max_side, tokens) <= 0:
        ap.error("--views, --max-side and --num-tokens must be positive")
    export(args.source, args.output, args.backend, args.model or MODELS[args.backend],
           args.views, args.max_side, tokens, args.device)


if __name__ == "__main__":
    main()
