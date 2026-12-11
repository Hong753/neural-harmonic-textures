"""Compare matched held-out renders from two continuous A100 NHT runs (CPU)."""

import argparse
import json
import math
from pathlib import Path
import re

from diagnose_local_run import load_config


METRICS = ("psnr", "ssim", "lpips")


def read_json(path):
    return json.loads(path.read_text())


def summaries(run):
    rows = {}
    for path in (run / "stats").glob("val*_step*.json"):
        match = re.fullmatch(r"(val_subset|val)_step(\d+)\.json", path.name)
        if match:
            rows[int(match[2]) + 1, match[1]] = path
    return rows


def full_view_names(probe, test_every):
    names = probe.get("validation_all_images")
    if names is None:
        # Historical probes saved only subset filenames. The trainer orders the
        # registered names lexically and takes every test_every-th one for val.
        model = Path(probe["source_scene"]) / "sparse"
        if (model / "0").is_dir():
            model = model / "0"
        if (model / "images.bin").is_file():
            from nht_trajectory_dataset import _registered_images
            registered = [row[0] for row in _registered_images(model / "images.bin")]
        elif (model / "images.txt").is_file():
            from colmap_txt_to_bin import read_images_text
            registered = sorted(im.name for im in read_images_text(model / "images.txt").values())
        else:
            raise ValueError(f"Legacy run needs its source COLMAP model to verify full validation order: {model}")
        print(f"Reconstructed legacy full-validation image order from {model}")
        names = registered[::test_every]
    if len(names) != probe["final_validation_views"] or len(set(names)) != len(names):
        raise ValueError("Full validation view count or names disagree with the run manifest")
    if [names[i] for i in probe["validation_indices"]] != probe["validation_images"]:
        raise ValueError("Full validation order disagrees with the saved subset filenames")
    return names


def check_pair(runs, probes, check_full):
    base, planar = probes
    if runs[0].resolve() == runs[1].resolve():
        raise ValueError("Choose two separate runs")
    if Path(base["source_scene"]).resolve() != Path(planar["source_scene"]).resolve():
        raise ValueError("Runs refer to different source scenes")
    if any(p["evaluation_is_subset"] for p in probes):
        raise ValueError("Expected full-schedule A100 runs with val_subset and val stages")
    for field in ("validation_images", "validation_indices", "final_validation_views",
                  "original_train_views", "train_views", "schedule_max_steps", "seed"):
        if base[field] != planar[field]:
            raise ValueError(f"Mismatched {field} in probe.json")
    idx = base["validation_indices"]
    if (not idx or idx != sorted(set(idx)) or min(idx) < 0 or max(idx) >= base["final_validation_views"]
            or len(idx) != len(base["validation_images"]) or len(set(base["validation_images"])) != len(idx)):
        raise ValueError("Invalid validation subset names or indices")
    if base["train_views"] != base["original_train_views"]:
        train = [read_json(run / "training_subset.json")["image_names"] for run in runs]
        if train[0] != train[1] or len(train[0]) != base["train_views"]:
            raise ValueError("Training subset filenames or counts differ")
    cfg = [load_config(run / "cfg.yml") for run in runs]
    for key in ("data_factor", "test_every", "lpips_net"):
        if cfg[0][key] != cfg[1][key]:
            raise ValueError(f"Mismatched {key} in cfg.yml")
    if check_full:
        names = [full_view_names(p, cfg[0]["test_every"]) for p in probes]
        if names[0] != names[1]:
            raise ValueError("Full validation filenames/order differ between runs")


def read_scores(path, subset, probe):
    aggregate = read_json(path)
    full_count = probe["final_validation_views"]
    count = len(probe["validation_indices"]) if subset else full_count
    per_path = path.with_name(path.stem + "_per_image.json")
    select = None
    if subset and not per_path.exists():
        # At the final evaluation, val_subset is aggregated from the full val dump.
        per_path = path.with_name(per_path.name.replace("val_subset_", "val_", 1))
        select = probe["validation_indices"]
    per_image = read_json(per_path)
    if aggregate.get("num_views", count) != count:
        raise ValueError(f"Unexpected num_views in {path}")
    scores = []
    for metric in METRICS:
        values = per_image[metric]
        if len(values) != (count if select is None else full_count):
            raise ValueError(f"Mismatched {metric} view count in {per_path}")
        selected = values if select is None else [values[i] for i in select]
        if not all(math.isfinite(x) for x in selected):
            raise ValueError(f"Nonfinite {metric} in {per_path}")
        mean = math.fsum(selected) / count
        if not math.isclose(mean, aggregate[metric], rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError(f"{metric} mean disagrees with {path}")
        scores.append(mean)
    return scores


def compare(runs):
    probes = [read_json(run / "probe.json") for run in runs]
    saved = [summaries(run) for run in runs]
    common = sorted(saved[0].keys() & saved[1].keys())
    if not common:
        raise ValueError("No held-out evaluations saved at a common update")
    check_pair(runs, probes, any(stage == "val" for _, stage in common))
    print("Each metric shows baseline / planar (planar minus baseline). "
          "Higher PSNR and SSIM, lower LPIPS are better.")
    print("Update     Split    Views   PSNR (dB)                 SSIM                        LPIPS")
    for key in common:
        update, stage = key
        subset = stage == "val_subset"
        count = len(probes[0]["validation_indices"]) if subset else probes[0]["final_validation_views"]
        scores = [read_scores(paths[key], subset, p) for paths, p in zip(saved, probes)]
        cells = [f"{b:.4f} / {p:.4f} ({p - b:+.4f})" for b, p in zip(*scores)]
        print(f"{update:>6}  {('subset' if subset else 'full'):>8}  {count:>5}   " + "   ".join(cells))
    path = runs[1] / "planar_summary.json"
    if path.is_file():
        summary = read_json(path)
        print("LiDAR plane-fit diagnostics from the planar run")
        for key in ("plane_count", "native_points", "labeled_points", "effective_points", "tolerance_training_units"):
            if key in summary:
                print(f"  {key} = {summary[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("planar", type=Path)
    args = parser.parse_args()
    try:
        compare((args.baseline, args.planar))
    except (OSError, KeyError, IndexError, ValueError) as exc:
        parser.exit(1, f"Cannot compare runs: {exc}\n")


if __name__ == "__main__":
    main()
