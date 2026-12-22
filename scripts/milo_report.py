"""Compare held-out LiDAR consistency and RGB quality with the 12k MILo mesh."""

import argparse
import json
from pathlib import Path


def _latest(directory):
    records = []
    for path in (directory/"stats").glob("val*.json"):
        if path.stem.endswith("_cameras"):
            continue
        cameras = path.with_name(path.stem+"_cameras.json")
        if cameras.is_file():
            stats = json.loads(path.read_text())
            records.append((stats["step"], stats, cameras))
    if not records:
        return None
    _, stats, path = max(records, key=lambda record: record[0])
    rows = json.loads(path.read_text())
    cameras = {row["filename"]: row for row in rows}
    if len(cameras) != stats["views"]:
        raise ValueError(f"Camera list disagrees with {path}")
    return stats, cameras


def _percent(rows, kind, metric):
    n = sum(r[kind]["projected_returns"] for r in rows)
    if not n:
        return "n/a"
    hits = sum(r[kind]["projected_returns"] * (r[kind][metric] or 0.) for r in rows)
    return f"{hits/n:.2%}"


def compare(root, scene):
    runs = {}
    for label, name in (("12k", "milo_lidar_12k"), ("Dense", "milo_dense_24k"),
                        ("Joint", "joint_milo_layout_128k"), ("WM", "joint_milo_wm_spawn_128k"),
                        ("LiDAR", "joint_milo_lidar_pairs_128k")):
        result = _latest(root/scene/"nht"/name)
        if result:
            runs[label] = result
    if not runs:
        print(f"{scene} · waiting for camera statistics")
        return
    names = sorted(set.intersection(*(set(cameras) for _, cameras in runs.values())))
    if not names:
        raise ValueError(f"{scene} has no matching cameras")
    print(f"{scene} · {len(names):,} matching held-out cameras")
    print("Run       Step        Faces   PSNR dB    Mesh gap    GS gap    Mesh ≤3cm    Front >10cm")
    for label, (stats, cameras) in runs.items():
        rows = [cameras[name] for name in names]
        psnr = sum(r["psnr"] for r in rows)/len(rows)
        print(f"{label:<6} {stats['step']:7,} {stats['triangles']:12,} {psnr:9.3f} "
              f"{_percent(rows, 'mesh_scan', 'gap_fraction'):>11} "
              f"{_percent(rows, 'gs_scan', 'gap_fraction'):>9} "
              f"{_percent(rows, 'mesh_scan', 'within_3cm'):>12} "
              f"{_percent(rows, 'mesh_scan', 'in_front_over_10cm'):>14}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    args = p.parse_args()
    for scene in ("orange4f", "orange_office"):
        compare(args.root, scene)
