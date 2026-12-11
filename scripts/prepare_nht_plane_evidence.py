"""Export calibrated monocular evidence on all or a selected number of NHT training images."""

import argparse
import colorsys
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from nht_trajectory_dataset import _cameras, _registered_images


MODELS = {
    "moge3": "microsoft/moge-3-vitg",
    "pixelwise-planarity": "alpayozkan/pxwplanar-moge2-planarity",
    "sam3": "facebook/sam3",
}
# PlanarGS §4, Implementation Details: https://arxiv.org/html/2510.23930v1#S4
PLANARGS_PROMPTS = ("wall", "floor", "door", "screen", "window", "ceiling", "table")
LAYOUT_PROMPTS = ("wall", "floor", "ceiling")
PROMPT_SETS = {
    "planargs": PLANARGS_PROMPTS,
    "mushroom": PLANARGS_PROMPTS + ("blackboard", "sofa"),
    "layout": LAYOUT_PROMPTS,
}


def select_inputs(source, views):
    """Match the trainer's filename order and 1-in-8 held-out split."""
    if views < 0:
        raise ValueError("views must be nonnegative (0 selects all training images)")
    model = source / "sparse" / "0"
    if not model.is_dir():
        model = source / "sparse"
    cams = _cameras(model / "cameras.bin")
    registered = _registered_images(model / "images.bin")
    train = [row for i, row in enumerate(registered) if i % 8 != 0]
    if not train:
        raise ValueError("No registered training cameras after the filename-sorted split")
    count = len(train) if views == 0 else min(views, len(train))
    sample = np.linspace(0, len(train) - 1, count, dtype=int)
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


def sam3_segments(processor, rgb, prompts):
    """Resolve overlaps using detection scores while streaming masks one at a time."""
    state = processor.set_image(Image.fromarray(rgb))
    labels = np.zeros(rgb.shape[:2], dtype=np.int32)
    best = np.full(labels.shape, -1., dtype=np.float32)
    prompt_ids, scores = [0], [0.]
    for prompt_id, prompt in enumerate(prompts, start=1):
        result = processor.set_text_prompt(prompt=prompt, state=state)
        masks = result["masks"]
        det_scores = result["scores"].detach().float().cpu().numpy().reshape(-1)
        if tuple(masks.shape) != (len(det_scores), 1, *labels.shape) or not np.isfinite(det_scores).all():
            raise ValueError("SAM 3 returned unexpected mask dimensions or invalid scores")
        for i, score in enumerate(det_scores):
            occupied = masks[i, 0].detach().cpu().numpy().astype(bool, copy=False)
            use = occupied & (score > best)
            if np.any(use):
                labels[use] = len(scores)
                best[use] = score
                prompt_ids.append(prompt_id)
                scores.append(score)
        del masks
        processor.reset_all_prompts(state)

    # A later, higher-scoring mask can fully occlude an earlier proposal.
    active = np.flatnonzero(np.bincount(labels.ravel(), minlength=len(scores))[1:]) + 1
    kept = np.r_[0, active]
    remap = np.zeros(len(scores), np.int32)
    remap[kept] = np.arange(len(kept))
    return {"segments": remap[labels], "segment_scores": np.asarray(scores, np.float32)[kept],
            "segment_prompt_ids": np.asarray(prompt_ids, np.int32)[kept]}


def load_sam3_backend(model_name, device, prompts, threshold):
    import torch
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    checkpoint = None if model_name == MODELS["sam3"] else str(Path(model_name).expanduser().resolve(strict=True))
    target = torch.device(device)
    if target.type not in ("cuda", "cpu"):
        raise ValueError("SAM 3 requires a CUDA or CPU device")
    if target.type == "cuda" and target.index is not None:
        torch.cuda.set_device(target)
    model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=checkpoint is None, device=target.type)
    processor = Sam3Processor(model, device=str(target), confidence_threshold=threshold)

    @torch.inference_mode()
    def predict(rgb, _fov_x, _tokens):
        with torch.autocast(target.type, dtype=torch.bfloat16,
                            enabled=target.type == "cuda" and torch.cuda.is_bf16_supported()):
            return sam3_segments(processor, rgb, prompts)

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


def save_previews(output):
    """Render RGB overlays from a completed mask cache without importing a model."""
    spec = json.loads((output / "manifest.json").read_text())
    if spec["backend"] not in ("pixelwise-planarity", "sam3"):
        raise ValueError("Previews require a cache containing plane or layout segments")
    source = Path(spec["source_scene"]) / "images"
    prompts = spec.get("prompts", [])
    for name in tqdm(spec["images"], desc="Mask previews", unit="view"):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid relative path in manifest: {name!r}")
        with Image.open(source / name) as image, np.load(output / (name + ".npz"), allow_pickle=False) as frame:
            rgb = image.convert("RGB")
            rgb.thumbnail((900, 900))
            segments = frame["segments"]
            if segments.ndim != 2 or segments.dtype.kind not in "iu" or np.any(segments < 0):
                raise ValueError(f"Expected nonnegative HxW integer segments for {name}")
            labels = np.asarray(Image.fromarray(segments.astype(np.int32)).resize(rgb.size, Image.Resampling.NEAREST))
            ids, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
            colors = np.array([colorsys.hsv_to_rgb((int(i) * .618034) % 1, .8, 1)
                               for i in ids], dtype=np.float32) * 255
            base = np.array(rgb, dtype=np.uint8)
            mask = labels > 0
            base[mask] = .55 * base[mask] + .45 * colors[inv.reshape(labels.shape)[mask]]
            boundary = np.zeros_like(mask)
            boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
            boundary[1:] |= labels[1:] != labels[:-1]
            base[boundary & mask] = 255
            overlay = Image.fromarray(base)
            if "segment_prompt_ids" in frame:
                prompt_ids = frame["segment_prompt_ids"]
                draw = ImageDraw.Draw(overlay)
                for j in np.argsort(-counts)[:12]:
                    if ids[j] == 0 or counts[j] < 64:
                        continue
                    y, x = np.nonzero(labels == ids[j])
                    k = len(y) // 2
                    title = prompts[int(prompt_ids[ids[j]]) - 1]
                    draw.text((int(x[k]), int(y[k])), title, fill="white", stroke_width=2, stroke_fill="black")
            target = output / "previews" / (name + ".jpg")
            write_atomic(target, lambda f: overlay.save(f, format="JPEG", quality=85))
    print(f"RGB mask overlays: {output / 'previews'}", flush=True)


def export(source, output, backend, model, views, max_side, tokens, device, *,
           prompts=PLANARGS_PROMPTS, threshold=.5, previews=False):
    source, output = source.expanduser().resolve(), output.expanduser().resolve()
    if output.is_relative_to(source):
        raise ValueError("Choose an output directory outside the input scene")
    inputs, digest = select_inputs(source, views)
    spec = {"version": 1, "source_scene": str(source), "camera_convention": "opencv",
            "depth_convention": "camera_z_metres", "backend": backend, "model": model,
            "test_every": 8, "num_tokens": tokens, "max_side": max_side, "inputs_sha256": digest,
            "images": [name for name, _, _ in inputs]}
    if backend == "sam3":
        spec.pop("depth_convention")
        spec.pop("num_tokens")
        spec.update(prompts=list(prompts), score_threshold=threshold)
        if model != MODELS["sam3"]:
            checkpoint = Path(model).expanduser().resolve(strict=True)
            with checkpoint.open("rb") as stream:
                spec["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            model = spec["model"] = str(checkpoint)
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
                if backend == "sam3":
                    predict = load_sam3_backend(model, device, prompts, threshold)
                else:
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
    if previews:
        save_previews(output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, help="Native pinhole COLMAP scene (binary model)")
    ap.add_argument("--output", type=Path, required=True, help="Separate cache directory for this backend")
    ap.add_argument("--backend", choices=MODELS)
    ap.add_argument("--model", help="HF model ID or local checkpoint; SAM 3 uses facebook/sam3 or a local sam3.pt")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--prompt-set", choices=PROMPT_SETS,
                       help="SAM 3 prompt set: planargs (default, Replica/ScanNet++), mushroom or legacy layout")
    group.add_argument("--prompt", action="append", help="Repeat for each concept in a custom SAM 3 prompt list")
    ap.add_argument("--score-threshold", type=float, help="SAM 3 minimum detection confidence (default: 0.5)")
    ap.add_argument("--previews", action="store_true", help="Write RGB overlays to OUTPUT/previews after mask export")
    ap.add_argument("--preview-only", action="store_true", help="Generate overlays from an existing OUTPUT cache")
    ap.add_argument("--views", type=int, default=0, help="Number of training images (default: 0 uses all)")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--num-tokens", type=int, help="Default: 2500 for MoGe-3, 1600 for PixelwisePlanarity")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.preview_only:
        if args.prompt_set is not None or args.prompt is not None:
            ap.error("Preview colors and labels use the prompts recorded in the existing cache")
        save_previews(args.output.expanduser().resolve())
        return
    if args.source is None or args.backend is None:
        ap.error("Export requires --source and --backend")
    if args.backend != "sam3" and any(x is not None for x in (args.prompt, args.prompt_set, args.score_threshold)):
        ap.error("--prompt, --prompt-set and --score-threshold apply only to --backend sam3")
    if args.backend == "sam3" and args.num_tokens is not None:
        ap.error("--backend sam3 uses its own tokenization; omit --num-tokens")
    if args.backend == "moge3" and args.previews:
        ap.error("MoGe-3 produces depth and normals. Mask previews require sam3 or pixelwise-planarity.")
    threshold = args.score_threshold if args.score_threshold is not None else .5
    if not 0 < threshold < 1:
        ap.error("--score-threshold must be between zero and one")
    prompts = [p.strip() for p in (args.prompt or PROMPT_SETS[args.prompt_set or "planargs"])]
    if any(not p for p in prompts) or len(prompts) != len(set(prompts)):
        ap.error("Supply distinct, nonempty prompts")
    tokens = args.num_tokens if args.num_tokens is not None else (2500 if args.backend == "moge3" else 1600)
    if args.views < 0 or min(args.max_side, tokens) <= 0:
        ap.error("--views must be nonnegative; --max-side and --num-tokens must be positive")
    export(args.source, args.output, args.backend, args.model or MODELS[args.backend],
           args.views, args.max_side, tokens, args.device, prompts=prompts, threshold=threshold, previews=args.previews)


if __name__ == "__main__":
    main()
