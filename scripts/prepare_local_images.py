#!/usr/bin/env python3
"""Prepare a resumable COLMAP dataset view with lossless downsampled PNGs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from PIL import Image
from tqdm import tqdm


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_link(link: Path, target: Path) -> None:
    if not target.exists():
        raise FileNotFoundError(f"Cannot link to missing source: {target}")
    if link.is_symlink() and link.resolve() == target.resolve():
        return
    if link.exists() or link.is_symlink():
        raise ValueError(f"Refusing to replace existing path: {link}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def source_fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def prepare(source: Path, output: Path, factor: int, workers: int) -> None:
    if factor < 2 or workers < 1:
        raise ValueError("--factor must be at least 2 and --workers must be positive.")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate, non-nested directories.")
    original_images = source / "images"
    if not original_images.is_dir() or not (source / "sparse").is_dir():
        raise ValueError("Source must contain images/ and sparse/.")
    metadata = source / "ext_metadata.json"
    if metadata.is_file() and json.loads(metadata.read_text()).get("no_factor_suffix", False):
        raise ValueError("Source ext_metadata.json sets no_factor_suffix=true; this view requires images_N.")

    names = sorted(
        path.relative_to(original_images).as_posix()
        for path in original_images.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        and not any(part.startswith(".") for part in path.relative_to(original_images).parts)
    )
    if not names:
        raise ValueError(f"No supported images found under {original_images}")
    resized_names = [Path(name).with_suffix(".png").as_posix() for name in names]
    if len(set(resized_names)) != len(names) or resized_names != sorted(resized_names):
        raise ValueError("PNG filenames collide or change sorted order; cannot preserve upstream image mapping.")
    manifest = {
        "version": 1, "source": str(source), "factor": factor,
        "resize": "Pillow BICUBIC, floor(width/factor), floor(height/factor)",
        "format": "PNG", "native_images_factor": True,
        "files": dict(zip(names, resized_names)),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another image preparation is using {output}") from exc
        manifest_path = output / "nht_images_manifest.json"
        if manifest_path.is_file():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Existing view uses different input filenames/settings. Choose a fresh --output.")
        else:
            if any(path.name != ".prepare.lock" for path in output.iterdir()):
                raise ValueError(f"Output is not an empty or previously prepared view: {output}")
            atomic_json(manifest_path, manifest)
        ensure_link(output / "sparse", source / "sparse")
        for name in ("poses_bounds.npy", "ext_metadata.json"):
            if (source / name).is_file():
                ensure_link(output / name, source / name)
        records = output / ".resize_records"
        records.mkdir(exist_ok=True)
        for name in names:
            ensure_link(output / "images" / name, original_images / name)

        def resize_one(pair: tuple[str, str]) -> bool:
            name, resized_name = pair
            original = original_images / name
            destination = output / f"images_{factor}" / resized_name
            record_path = records / (hashlib.sha256(name.encode()).hexdigest() + ".json")
            fingerprint = source_fingerprint(original)
            with Image.open(original) as image:
                size = (max(1, image.width // factor), max(1, image.height // factor))
                expected = {"source": fingerprint, "size": list(size), "factor": factor}
                if record_path.is_file() and destination.is_file():
                    try:
                        record = json.loads(record_path.read_text())
                        with Image.open(destination) as cached:
                            valid = cached.format == "PNG" and cached.size == size
                        cache_stat = destination.stat()
                        if (valid and record.get("input") == expected
                                and record.get("cache_size") == cache_stat.st_size
                                and record.get("cache_mtime_ns") == cache_stat.st_mtime_ns):
                            return False
                    except (OSError, ValueError):
                        pass
                pixels = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Keep partial files outside image folders: the upstream loader
            # enumerates every file there when pairing original and resized names.
            with tempfile.NamedTemporaryFile(dir=records, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                pixels.save(temporary, format="PNG")
                if source_fingerprint(original) != fingerprint:
                    raise ValueError(f"Source changed during preparation: {original}; rerun when stable.")
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            cache_stat = destination.stat()
            atomic_json(record_path, {
                "input": expected, "cache_size": cache_stat.st_size,
                "cache_mtime_ns": cache_stat.st_mtime_ns,
            })
            return True

        with ThreadPoolExecutor(max_workers=workers) as executor:
            changed = sum(tqdm(
                executor.map(resize_one, zip(names, resized_names)), total=len(names),
                desc=f"Preparing images_{factor}", unit="image",
            ))
    print(f"Prepared view: {output}")
    print(f"Images: {len(names):,}; resized: {changed:,}; reused: {len(names) - changed:,}")
    print(f"Train with --data_dir {output} --data_factor {factor} --native_images_factor")
    print("Original images, COLMAP model, and source files were not modified.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/data/colmap_scenes/orange4f"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        prepare(args.source.expanduser().resolve(), args.output.expanduser().resolve(), args.factor, args.workers)
    except (ValueError, OSError) as exc:
        print(f"Image preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
