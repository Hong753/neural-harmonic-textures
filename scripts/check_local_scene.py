#!/usr/bin/env python3
"""Read-only preflight for full-resolution COLMAP input to the NHT trainer."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path


def camera_model_name(camera) -> str:
    name = getattr(camera, "model_name", "")
    if name:
        return str(name).replace("CameraModelId.", "")
    model = getattr(camera, "model", "")
    return str(getattr(model, "name", model)).replace("CameraModelId.", "")


def ply_note(source: Path) -> str:
    paths = sorted(
        {path for name in ("input.ply", "points3D.ply") for path in source.rglob(name)}
    )
    found = "\n".join(f"  {path}" for path in paths) or "  (none found)"
    return (
        "Raw PLY files are not used by the upstream COLMAP initializer.\n"
        f"Discovered input.ply / points3D.ply files:\n{found}"
    )


def validate_scene(source: Path, test_every: int, cap_max: int) -> None:
    if test_every < 2:
        raise ValueError("--test-every must be at least 2 for nonempty train/test splits.")
    if cap_max < 4:
        raise ValueError("--cap-max must be at least 4 for nearest-neighbor initialization.")
    if not source.is_dir():
        raise ValueError(f"Scene directory does not exist: {source}")
    image_root = source / "images"
    if not image_root.is_dir():
        raise ValueError(f"Missing image directory: {image_root}")

    model_dir = source / "sparse" / "0"
    if not model_dir.exists():
        model_dir = source / "sparse"
    if not model_dir.is_dir():
        raise ValueError(f"No COLMAP model at sparse/0 or sparse under {source}.")
    complete_model = any(
        all((model_dir / f"{name}.{extension}").is_file()
            for name in ("cameras", "images", "points3D"))
        for extension in ("bin", "txt")
    )
    if not complete_model:
        raise ValueError(
            f"{model_dir} needs cameras, images, and points3D in COLMAP .bin or .txt format.\n"
            "NHT initializes from COLMAP points, not a raw PLY point cloud.\n"
            + ply_note(source)
        )

    try:
        import pycolmap
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Activate the NHT environment and install pycolmap and Pillow first.") from exc

    try:
        reconstruction = pycolmap.Reconstruction(str(model_dir))
    except Exception as exc:
        raise ValueError(f"Cannot read COLMAP model {model_dir}: {exc}") from exc

    registered = [reconstruction.images[int(i)] for i in reconstruction.reg_image_ids()]
    registered.sort(key=lambda image: image.name)
    names = [image.name for image in registered]
    if not names:
        raise ValueError("The COLMAP model has no registered images.")
    if len(set(names)) != len(names):
        raise ValueError("Registered COLMAP image names contain duplicates.")
    missing = [name for name in names if not (image_root / name).is_file()]
    if missing:
        raise ValueError(
            f"{len(missing)} registered images are missing under {image_root}; first examples:\n"
            + "\n".join(f"  {name}" for name in missing[:8])
        )

    train = [name for index, name in enumerate(names) if index % test_every != 0]
    test = [name for index, name in enumerate(names) if index % test_every == 0]
    if not train or not test:
        raise ValueError(f"Empty split: {len(train)} train, {len(test)} test images.")

    representatives = {}
    for image in registered:
        camera_id = int(image.camera_id)
        if camera_id not in reconstruction.cameras:
            raise ValueError(f"Image {image.name} references missing camera {camera_id}.")
        representatives.setdefault(camera_id, image.name)
        transform = image.cam_from_world
        if callable(transform):
            transform = transform()
        if not all(math.isfinite(float(value)) for value in transform.matrix().flat):
            raise ValueError(f"Image {image.name} has a nonfinite camera pose.")

    camera_rows = []
    for camera_id, name in sorted(representatives.items()):
        camera = reconstruction.cameras[camera_id]
        model = camera_model_name(camera)
        if model not in {"PINHOLE", "SIMPLE_PINHOLE"}:
            raise ValueError(
                f"Camera {camera_id} uses {model}. This first fused run requires undistorted "
                "PINHOLE/SIMPLE_PINHOLE images and matching COLMAP intrinsics. "
                "Prepare an undistorted copy before training."
            )
        intrinsics = camera.calibration_matrix()
        if (not all(math.isfinite(float(value)) for value in intrinsics.flat)
                or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0):
            raise ValueError(f"Camera {camera_id} has invalid intrinsics.")
        expected = (int(camera.width), int(camera.height))
        try:
            with Image.open(image_root / name) as image:
                actual = image.size
        except Exception as exc:
            raise ValueError(f"Cannot read representative image {name}: {exc}") from exc
        if actual != expected:
            raise ValueError(
                f"Camera {camera_id}: {name} is {actual[0]}x{actual[1]}, but COLMAP expects "
                f"{expected[0]}x{expected[1]}. This check uses data_factor=1. "
                "Use matching original images/intrinsics; upstream rescales all cameras "
                "using the first image's size ratio."
            )
        camera_rows.append(f"  camera {camera_id}: {model}, {actual[0]}x{actual[1]} ({name})")

    points = reconstruction.points3D
    finite_points = sum(
        all(math.isfinite(float(value)) for value in point.xyz)
        for point in points.values()
    )
    if finite_points < 4 or finite_points != len(points):
        raise ValueError(
            f"COLMAP has {len(points):,} points, of which {finite_points:,} are finite. "
            "Initialization requires at least 4 points and no nonfinite coordinates.\n"
            "A raw PLY initialization is not automatically loaded.\n" + ply_note(source)
        )

    print(f"Scene: {source}")
    print(f"COLMAP model: {model_dir}")
    print(f"Registered images: {len(names):,}; cameras used: {len(representatives):,}; "
          f"COLMAP points: {len(points):,}")
    print(f"Sorted filename split: {len(train):,} train / {len(test):,} test "
          f"(every {test_every}th image, starting at index 0)")
    print("Train examples: " + ", ".join(train[:3]))
    print("Test examples: " + ", ".join(test[:3]))
    print("Source resolution, data_factor=1 (one representative checked per camera):")
    print("\n".join(camera_rows))
    print(f"Initial Gaussians: {min(len(points), cap_max):,}; cap: {cap_max:,}")
    if len(points) < 100:
        print("WARNING: Very few initialization points for a whole scene. Check whether "
              "this export contains placeholder points instead of the intended cloud.")
    if len(points) > cap_max:
        print("Upstream randomly samples COLMAP points down to the cap for initialization.")
    print("Raw PLY files are not used; initialization reads the COLMAP points3D model.")
    print("Preflight passed. No input files were modified. CUDA and peak training memory are not tested.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/data/colmap_scenes/orange4f"))
    parser.add_argument("--test-every", type=int, default=8)
    parser.add_argument("--cap-max", type=int, default=1_000_000)
    args = parser.parse_args()
    try:
        validate_scene(args.source.expanduser().resolve(), args.test_every, args.cap_max)
    except ValueError as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
