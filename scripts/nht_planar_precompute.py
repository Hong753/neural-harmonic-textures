"""Fit and inspect a continuous NHT planar prior before allocating the training GPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from nht_lidar_planes import fit_lidar_planes
from nht_plane_image_evidence import refine_with_images
from nht_plane_preview import save_plane_preview
from probe_local_training import validate_scene_paths


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _train_indices(parser, indices):
    ids = np.asarray(indices)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu" or
            ids.min() < 0 or ids.max() >= len(parser.image_names) or
            np.any(ids % parser.test_every == 0) or len(np.unique(ids)) != len(ids)):
        raise ValueError("Expected unique indices from the parser's training split")
    return ids


def _native_reference(parser):
    count = len(parser.points)
    rows = np.linspace(0, count - 1, min(1024, count), dtype=np.int64)
    return np.asarray(parser.points[rows], dtype=np.float64)


def _source_identity(parser, ids):
    root = Path(parser.data_dir).resolve()
    model = validate_scene_paths(root)
    calibration = [[int(cid), list(map(int, parser.imsize_dict[cid])),
                    np.asarray(parser.Ks_dict[cid]).tolist(),
                    np.asarray(parser.params_dict[cid]).tolist()] for cid in sorted(parser.Ks_dict)]
    raw = [model.with_name(name + model.suffix) for name in ("points3D", "images", "cameras")]
    # Recent rig-based COLMAP uses these optional tables to derive camera poses.
    raw.extend(p for name in ("frames", "rigs") if (p := model.with_name(name + model.suffix)).is_file())
    return {
        "source_scene": str(root), "model_files_sha256": {p.name: _file_hash(p) for p in raw},
        "native_count": len(parser.points), "effective_calibration": calibration,
        "test_every": int(parser.test_every),
        "training_views_sha256": hashlib.sha256(json.dumps(
            [parser.image_names[i] for i in ids], ensure_ascii=False).encode()).hexdigest(),
    }


def _cache_inputs(directories, parser, train_ids, *, all_evidence_views=False):
    train = {parser.image_names[i] for i in train_ids}
    caches, geometry_dirs, has_masks = [], [], False
    for root in dict.fromkeys(Path(d).resolve() for d in directories):
        manifest = root / "manifest.json"
        spec = json.loads(manifest.read_text())
        names = sorted(train.intersection(spec["images"]))
        if all_evidence_views and len(names) != len(train):
            raise ValueError(f"Full-view fitting needs evidence for all {len(train)} training images; "
                             f"found {len(names)} in {root}")
        if not names:
            raise ValueError(f"No selected training views have evidence in {root}")
        if any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
            raise ValueError(f"Invalid image paths in {manifest}")
        with np.load(root / (names[0] + ".npz"), allow_pickle=False) as maps:
            geometry = {"depth", "normal"} <= set(maps.files)
            masks = "segments" in maps.files
        if not (masks or geometry):
            raise ValueError(f"Expected segments or depth and normals in {root}")
        if geometry:
            geometry_dirs.append(root)
        has_masks |= masks
        caches.append({"directory": str(root), "backend": spec.get("backend"), "model": spec.get("model"),
                       "manifest_sha256": _file_hash(manifest),
                       "training_images": names, "has_geometry": geometry, "has_segments": masks})
    return caches, geometry_dirs, has_masks


def _hash_evidence_maps(caches):
    # The native LiDAR fit is independent of the per-view files. Fingerprint
    # them before fitting image evidence, once its first LiDAR preview is visible.
    for cache in caches:
        root = Path(cache["directory"])
        digest = hashlib.sha256()
        for name in cache["training_images"]:
            digest.update(json.dumps([name, _file_hash(root / (name + ".npz"))]).encode())
        cache["maps_sha256"] = digest.hexdigest()


def _evidence_rgb_hash(parser, caches):
    root = Path(parser.data_dir) / "images"
    names = sorted({name for c in caches for name in c["training_images"]})
    if any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
        raise ValueError("Cached prior contains an invalid evidence image path")
    digest = hashlib.sha256()
    for name in names:
        digest.update(json.dumps([name, _file_hash(root / name)]).encode())
    return digest.hexdigest()


def build_prior(parser, train_indices, scene_scale, *, voxel_fraction, tolerance_fraction,
                evidence_dirs, discover, all_evidence_views=False, preview=None):
    """Fit native geometry, optionally add multi-view mask proposals, then verify depth/normals."""
    ids = _train_indices(parser, train_indices)
    caches, geometry_dirs, has_masks = _cache_inputs(evidence_dirs, parser, ids, all_evidence_views=all_evidence_views)
    if discover and not has_masks:
        raise ValueError("Plane discovery needs a cache containing per-image segments")
    if not discover and any(not c["has_geometry"] for c in caches):
        raise ValueError("Use --discover to use a masks-only plane cache")
    print(f"Fitting planar patches to {len(parser.points):,} native LiDAR rows.", flush=True)
    prior = fit_lidar_planes(parser.points, scene_scale=float(scene_scale), seed=42,
                             voxel_fraction=voxel_fraction, tolerance_fraction=tolerance_fraction)
    if preview:
        preview("lidar", prior)
    _hash_evidence_maps(caches)
    if discover:
        from nht_plane_discovery import discover_from_images
        prior = discover_from_images(prior, parser, ids, evidence_dir=[Path(c["directory"]) for c in caches],
                                     all_evidence_views=all_evidence_views)
        if preview:
            preview("discovered", prior)
    if geometry_dirs:
        prior = refine_with_images(prior, parser, ids, evidence_dir=geometry_dirs,
                                   all_evidence_views=all_evidence_views)
        if preview:
            preview("verified", prior)
    prior["evidence_provenance"] = caches
    return prior


def precompute(directory, parser, train_indices, scene_scale, *, voxel_fraction, tolerance_fraction,
               evidence_dirs, discover, reuse=False, all_evidence_views=False):
    directory = Path(directory).resolve()
    if directory.is_relative_to(Path(parser.data_dir).resolve()):
        raise ValueError("Choose a prior output outside the input scene")
    if directory.exists() and not reuse:
        raise FileExistsError(f"Prior output already exists; choose a new path: {directory}")
    ids = _train_indices(parser, train_indices)
    if directory.exists():
        prior = load_precomputed(directory, parser, ids, scene_scale, voxel_fraction=voxel_fraction,
                                 tolerance_fraction=tolerance_fraction)
        if bool(prior["image_discovery"]) != discover:
            raise ValueError(f"Existing prior has a different plane discovery setting: {directory}")
        if prior["all_evidence_views"] != all_evidence_views:
            raise ValueError(f"Existing prior used a different evidence view selection: {directory}")
        preview = directory / "plane_preview.ply"
        if not preview.is_file() or not preview.stat().st_size:
            raise ValueError(f"Existing prior is missing its plane preview: {preview}")
        caches, _, _ = _cache_inputs(evidence_dirs, parser, ids, all_evidence_views=all_evidence_views)
        _hash_evidence_maps(caches)
        # A migration can leave the recorded absolute path as a symlink to the new export.
        recorded = [{**c, "directory": str(Path(c["directory"]).resolve())}
                    for c in prior["evidence_provenance"]]
        if caches != recorded:
            raise ValueError(f"Existing prior used different evidence. Choose a fresh output for this fit: {directory}")
        print(f"Reusing validated LiDAR plane prior: {directory}", flush=True)
        return
    def preview(fit_stage, fitted):
        # Keep inspectable snapshots separate from the verified directory consumed by training.
        snapshot = directory.with_name(directory.name + ".live") / "plane_preview.ply"
        try:
            if snapshot.parent.is_symlink():
                raise OSError(f"Refusing to write a plane preview through a symlink: {snapshot.parent}")
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            save_plane_preview(snapshot, parser.points, fitted, parser.transform, fit_stage=fit_stage,
                               source_scene=parser.data_dir)
        except OSError as exc:
            print(f"Unable to save {fit_stage} viewer snapshot: {exc}", file=sys.stderr, flush=True)
            return
        print(f"Plane preview ({fit_stage}): {snapshot}", flush=True)

    prior = build_prior(parser, ids, scene_scale, voxel_fraction=voxel_fraction,
                        tolerance_fraction=tolerance_fraction, evidence_dirs=evidence_dirs, discover=discover,
                        all_evidence_views=all_evidence_views, preview=preview)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".nht-plane-fit-") as temporary:
        stage = Path(temporary) / "prior"
        stage.mkdir()
        annotations = stage / "lidar_planes.npz"
        np.savez(annotations, labels=prior["labels"], planes=prior["planes"], confidence=prior["confidence"],
                 tolerance=prior["tolerance"], voxel_size=prior["voxel_size"], colmap_to_training=parser.transform,
                 native_xyz_reference=_native_reference(parser))
        save_plane_preview(stage / "plane_preview.ply", parser.points, prior, parser.transform)
        # Avoid casting the entire native label array to int64 for a 17M-row scan.
        counts = np.zeros(len(prior["planes"]), dtype=np.int64)
        for start in range(0, len(parser.points), 262144):
            patch = prior["labels"][start:start + 262144]
            counts += np.bincount(patch[patch >= 0], minlength=len(counts))
        summary = {
            "all_evidence_views": all_evidence_views,
            "plane_count": len(counts), "point_counts_by_plane_id": counts.tolist(),
            "native_points": len(parser.points), "labeled_points": int(counts.sum()),
            "effective_points": int(np.count_nonzero(prior["confidence"] > 0)),
            "coordinate_frame": "normalized_training_world", "row_order": "native_colmap_point_id_sorted",
            "source_points": str(validate_scene_paths(Path(parser.data_dir)).resolve()),
            "voxel_size": float(prior["voxel_size"]), "tolerance_training_units": float(prior["tolerance"]),
            "fit_voxel_fraction": voxel_fraction, "fit_tolerance_fraction": tolerance_fraction,
            "fit_diagnostics": prior.get("fit_diagnostics", {}), "image_evidence": prior.get("image_evidence", []),
            "image_discovery": prior.get("image_discovery", {}), "evidence_provenance": prior["evidence_provenance"],
        }
        summary_file = stage / "planar_summary.json"
        summary_file.write_text(json.dumps(summary, indent=2) + "\n")
        manifest = {"version": 1, "source": _source_identity(parser, ids), "scene_scale": float(scene_scale),
                    "evidence_rgb_sha256": _evidence_rgb_hash(parser, prior["evidence_provenance"]),
                    "annotations_sha256": _file_hash(annotations), "summary_sha256": _file_hash(summary_file)}
        (stage / "prior_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        # A competing producer can only publish a complete, nonempty directory.
        if directory.exists():
            raise FileExistsError(f"Prior output appeared during fitting: {directory}")
        stage.rename(directory)
    print(f"{summary['plane_count']:,} plane patches, {summary['labeled_points']:,} of "
          f"{summary['native_points']:,} native points labeled. Preview: {directory / 'plane_preview.ply'}",
          flush=True)


def load_precomputed(directory, parser, train_indices, scene_scale, *, voxel_fraction, tolerance_fraction):
    """Validate the previewed prior against this training dataset without recomputing the fit."""
    root = Path(directory).resolve()
    ids = _train_indices(parser, train_indices)
    manifest = json.loads((root / "prior_manifest.json").read_text())
    if manifest.get("version") != 1 or manifest.get("source") != _source_identity(parser, ids):
        raise ValueError(f"Cached plane prior does not match this COLMAP model, calibration, or split: {root}")
    summary_file, arrays_file = root / "planar_summary.json", root / "lidar_planes.npz"
    if _file_hash(summary_file) != manifest["summary_sha256"] or _file_hash(arrays_file) != manifest["annotations_sha256"]:
        raise ValueError(f"Cached plane prior files have changed: {root}")
    meta = json.loads(summary_file.read_text())
    if (not np.isclose(manifest["scene_scale"], scene_scale, rtol=1e-7, atol=0) or
            meta["fit_voxel_fraction"] != voxel_fraction or meta["fit_tolerance_fraction"] != tolerance_fraction):
        raise ValueError(f"Cached plane prior has a different scale or fit settings: {root}")
    if manifest["evidence_rgb_sha256"] != _evidence_rgb_hash(parser, meta["evidence_provenance"]):
        raise ValueError(f"Training images used as plane evidence have changed: {root}")
    with np.load(arrays_file, allow_pickle=False) as f:
        if not np.allclose(f["colmap_to_training"], parser.transform, rtol=1e-7, atol=1e-8):
            raise ValueError(f"Cached plane prior uses a different coordinate transform: {root}")
        if not np.allclose(f["native_xyz_reference"], _native_reference(parser), rtol=1e-7, atol=1e-8):
            raise ValueError(f"Cached plane prior has a different native point ordering: {root}")
        prior = {k: f[k] for k in ("labels", "confidence", "planes")}
        prior.update(tolerance=float(f["tolerance"]), voxel_size=float(f["voxel_size"]))
    for key in ("fit_diagnostics", "image_evidence", "image_discovery", "evidence_provenance"):
        prior[key] = meta[key]
    prior["all_evidence_views"] = meta.get("all_evidence_views", False)
    return prior


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="Directory for preview and reusable prior")
    ap.add_argument("--reuse", action="store_true", help="Reuse a completed fit after validating its inputs and settings")
    ap.add_argument("--evidence", type=Path, action="append", default=[], help="Repeat once per model cache")
    ap.add_argument("--discover", action="store_true", help="Discover additional planes from training-view masks")
    ap.add_argument("--all-evidence-views", action="store_true",
                    help="Require every selected training view in each cache and use them all for discovery and verification")
    ap.add_argument("--voxel-fraction", type=float, default=.006)
    ap.add_argument("--tolerance-fraction", type=float, default=.0012)
    args = ap.parse_args()
    source, output = args.source.expanduser().resolve(), args.output.expanduser().resolve()
    if (output.exists() and not args.reuse) or output.is_relative_to(source):
        ap.error(f"Choose a fresh output path outside the input scene: {output}")
    validate_scene_paths(source)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gsplat" / "examples"))
    from datasets.colmap import Dataset, Parser
    # Match the A100 launcher's native-resolution, normalized, all-training-view recipe.
    parser = Parser(str(source), factor=1, normalize=True, test_every=8,
                    load_exposure=False, native_images_factor=True)
    precompute(output, parser, Dataset(parser, split="train").indices, parser.scene_scale * 1.1,
               evidence_dirs=args.evidence, discover=args.discover, reuse=args.reuse,
               all_evidence_views=args.all_evidence_views,
               voxel_fraction=args.voxel_fraction, tolerance_fraction=args.tolerance_fraction)


if __name__ == "__main__":
    main()
