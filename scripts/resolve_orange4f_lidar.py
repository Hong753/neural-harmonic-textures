"""Find the raw Orange4F LiDAR PLY used by the indexed 3DGS experiments."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def resolve_lidar(source, explicit=None):
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file() or explicit.suffix.lower() != ".ply":
            raise ValueError(f"LIDAR_PLY must name an existing raw, aligned PLY: {path}")
        return path, "explicit LiDAR input"

    source = source.expanduser().resolve()
    sparse = source / "sparse"
    folders = (sparse / "0", sparse, source)
    candidates = (folders[0] / "points3D.ply", sparse / "points3D.ply", source / "input.ply")
    hint = ("Set LIDAR_PLY to the raw PLY in the original COLMAP world frame. "
            f"Scene PLY paths checked: {', '.join(map(str, candidates))}")
    manifests = {}
    for folder in folders:
        manifest = folder / "lidar_observations.json"
        if manifest.is_file():
            meta = json.loads(manifest.read_text())
            if isinstance(meta, dict) and meta.get("format") == "lidar_rows_v1":
                digest = meta.get("point_cloud_sha256", "")
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                    raise ValueError(f"Missing or invalid point_cloud_sha256 in {manifest}. {hint}")
                manifests[digest.lower()] = manifest
    existing = list(dict.fromkeys(p.resolve() for p in candidates if p.is_file()))
    if len(manifests) > 1:
        paths = ", ".join(map(str, manifests.values()))
        raise ValueError(f"Different indexed LiDAR clouds are recorded in {paths}. {hint}")
    if manifests:
        digest, manifest = next(iter(manifests.items()))
        for path in existing:
            print(f"Checking LiDAR SHA-256 of {path}", file=sys.stderr, flush=True)
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                    return path, f"matched {manifest}"
        raise ValueError(f"No scene PLY matches the cloud recorded in {manifest}. {hint}")
    conventional = source / "input.ply"
    if conventional.is_file() and existing == [conventional.resolve()]:
        return existing[0], "scene input.ply convention (no indexed LiDAR digest)"
    raise ValueError(f"Could not identify one raw LiDAR input by provenance. {hint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ply", type=Path, help="Explicit raw PLY in the original COLMAP frame")
    args = parser.parse_args()
    try:
        path, reason = resolve_lidar(args.source, args.ply)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"LiDAR source: {path} ({reason})", file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
