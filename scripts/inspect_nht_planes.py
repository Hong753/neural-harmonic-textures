"""Count measured plane support and project the saved LiDAR preview onto training photos."""

import argparse
import json
from pathlib import Path
import zipfile

import numpy as np


def _header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(stream)
    raise ValueError(f"Unsupported NPY version {version} in plane archive")


def count_support(archive):
    """Stream aligned label/confidence rows from the NPZ; memory scales with plane count."""
    with zipfile.ZipFile(archive) as z, z.open('planes.npy') as planes, \
            z.open('labels.npy') as labels, z.open('confidence.npy') as confidence:
        pshape, _, _ = _header(planes)
        lshape, _, label_dtype = _header(labels)
        cshape, _, confidence_dtype = _header(confidence)
        if (len(pshape) != 2 or pshape[1] != 4 or len(lshape) != 1 or lshape != cshape
                or label_dtype.kind != 'i' or confidence_dtype.kind != 'f'):
            raise ValueError('Expected plane equations [P,4] and aligned signed IDs and floating confidence [N]')
        counts = np.zeros(pshape[0], np.int64)
        strong = np.zeros_like(counts)
        zero = 0
        for start in range(0, lshape[0], 131072):
            size = min(131072, lshape[0] - start)
            ids = np.frombuffer(labels.read(size * label_dtype.itemsize), label_dtype, size)
            w = np.frombuffer(confidence.read(size * confidence_dtype.itemsize), confidence_dtype, size)
            if ids.min() < -1 or ids.max() >= pshape[0] or not np.isfinite(w).all() or w.min() < 0 or w.max() > 1:
                raise ValueError('Invalid plane label or confidence in archive')
            if np.any((ids < 0) & (w != 0)):
                raise ValueError('Unassigned LiDAR row has positive plane confidence')
            valid = ids >= 0
            counts += np.bincount(ids[valid], minlength=len(counts))
            strong += np.bincount(ids[valid & (w >= 0.7)], minlength=len(counts))
            zero += int(np.count_nonzero(valid & (w == 0)))
    return lshape[0], counts, strong, zero


def describe_evidence(run):
    """Use the saved run metadata; older runs only recorded evidence cache paths."""
    path = run / 'planar_summary.json'
    if not path.is_file():
        return ['Image evidence unknown (planar_summary.json is missing).']
    summary = json.loads(path.read_text())
    discovery = summary.get('image_discovery') or {}
    geometry = summary.get('image_evidence') or {}
    caches = list(summary.get('evidence_provenance') or [])
    if not caches:
        for folder in dict.fromkeys(discovery.get('cache_dirs', []) + geometry.get('cache_dirs', [])):
            manifest = Path(folder) / 'manifest.json'
            try:
                metadata = json.loads(manifest.read_text())
            except (OSError, ValueError):
                metadata = {}
            caches.append({'directory': folder, 'backend': metadata.get('backend'), 'model': metadata.get('model')})
    lines = []
    for cache in caches:
        backend = cache.get('backend') or 'backend unrecorded'
        model = cache.get('model')
        label = f'{backend} ({model})' if model else backend
        lines.append(f'Image evidence supplied: {label} | {cache.get("directory", "directory unrecorded")}')
    if not lines:
        if 'image_evidence' in summary and not discovery and not geometry:
            lines.append('Image evidence supplied: none (LiDAR only).')
        else:
            lines.append('Image evidence sources unrecorded.')
    if discovery:
        lines.append(f'Mask-driven discovery: {discovery.get("camera_stations", "?")} camera stations, '
                     f'{discovery.get("new_planes", "?")} new planes, '
                     f'{discovery.get("extended_planes", "?")} existing planes extended.')
    else:
        lines.append('Mask-driven discovery: no discovery pass recorded.')
    if geometry:
        lines.append(f'Depth/normal verification: {geometry.get("voting_views", "?")}/'
                     f'{geometry.get("selected_train_views", "?")} training views cast a vote across the supplied geometry caches.')
    else:
        lines.append('Depth/normal verification: no pass recorded.')
    return lines


def _load_preview(path):
    from nht_lidar_init import _vertex_header

    with path.open('rb') as stream:
        fmt, count, dtype = _vertex_header(stream, min_vertices=0)
        fields = {'x', 'y', 'z', 'red', 'green', 'blue', 'plane_id', 'confidence'}
        if fmt != 'binary_little_endian' or count > 400000 or not fields.issubset(dtype.names):
            raise ValueError(f'Expected the NHT sampled plane_preview.ply under {path.parent}')
        data = np.fromfile(stream, dtype=dtype, count=count)
    if len(data) != count:
        raise ValueError(f'Truncated preview point cloud in {path}')
    return (np.column_stack([data[s] for s in 'xyz']),
            np.column_stack([data[s] for s in ('red', 'green', 'blue')]))


def project_samples(image, xyz, rgb, w2c, K, camera_size):
    """Display the nearest preview sample in each 3-pixel tile, including unassigned foreground hits."""
    h, w = image.shape[:2]
    cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    visible = np.flatnonzero(np.isfinite(cam).all(axis=1) & (cam[:, 2] > 1e-7))
    uvz = cam[visible] @ K.T
    uv = (uvz[:, :2] / uvz[:, 2:3]) * ([w, h] / np.asarray(camera_size))
    inside = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w) & (uv[:, 1] < h)
    visible, xy = visible[inside], uv[inside].astype(int) // 3
    result = image.copy()
    if len(visible):
        cell = xy[:, 1] * ((w + 2) // 3) + xy[:, 0]
        order = np.lexsort((cam[visible, 2], cell))
        first = order[np.r_[True, np.diff(cell[order]) != 0]]
        x0, y0 = (3 * xy[first]).T
        colors = rgb[visible[first]]
        for dx in range(3):
            for dy in range(3):
                x, y = x0 + dx, y0 + dy
                ok = (x < w) & (y < h)
                x, y = x[ok], y[ok]
                result[y, x] = np.round(0.25 * image[y, x] + 0.75 * colors[ok]).astype(np.uint8)
    return result


def make_overlays(run, source, destination, num_views):
    from PIL import Image
    from nht_trajectory_dataset import _cameras, _registered_images

    source = source.resolve()
    if destination.resolve().is_relative_to(source):
        raise ValueError('Choose an overlay directory outside the input scene')
    model = source / 'sparse' / '0'
    if not model.is_dir():
        model = source / 'sparse'
    summary_path = run / 'planar_summary.json'
    if summary_path.is_file():
        recorded = json.loads(summary_path.read_text()).get('source_points')
        if recorded and Path(recorded).resolve() != (model / Path(recorded).name).resolve():
            raise ValueError(f'Plane prior was built from {recorded}, which differs from {model}')
    cams = _cameras(model / 'cameras.bin')
    rows = [row for i, row in enumerate(_registered_images(model / 'images.bin')) if i % 8]
    if not rows:
        raise ValueError('No registered training views')
    xyz, rgb = _load_preview(run / 'plane_preview.ply')
    indices = np.linspace(0, len(rows) - 1, min(num_views, len(rows)), dtype=int)
    destination.mkdir(parents=True, exist_ok=True)
    for index in indices:
        name, cid, w2c = rows[index]
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError(f'Invalid relative COLMAP image name: {name!r}')
        path = source / 'images' / name
        K, camera_size = cams[cid]
        with Image.open(path) as original:
            if original.size != camera_size:
                raise ValueError(f'{path}: expected native size {camera_size}, got {original.size}')
            small = original.convert('RGB')
            small.thumbnail((768, 768), Image.Resampling.LANCZOS)
            image = np.array(small)
        overlay = project_samples(image, xyz, rgb, w2c, K, camera_size)
        target = destination / (name + '.plane-overlay.jpg')
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.hstack((image, overlay))).save(target, quality=92)
        print(target)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True, help='Planar training output or prior-only export directory')
    ap.add_argument('--top', type=int, default=15, help='Number of largest supported planes to print')
    ap.add_argument('--source', type=Path, help='Native pinhole COLMAP scene for optional camera overlays')
    ap.add_argument('--output', type=Path, help='Destination for original/overlay image pairs')
    ap.add_argument('--views', type=int, default=6, help='Evenly spaced registered training views for overlays')
    args = ap.parse_args()
    if args.top < 1 or args.views < 1 or bool(args.source) != bool(args.output):
        ap.error('Use positive --top/--views and supply --source and --output together for overlays')
    total, counts, strong, zero = count_support(args.run / 'lidar_planes.npz')
    for line in describe_evidence(args.run):
        print(line)
    labeled = int(counts.sum())
    pct = 100 / max(total, 1)
    print(f'Fitted planes: {len(counts):,}. Plane IDs with assigned rows: {np.count_nonzero(counts):,}.')
    print(f'Assigned: {labeled:,}/{total:,} ({pct*labeled:.2f}%). Unknown (ID -1): {total-labeled:,}.')
    print(f'Assigned confidence >= 0.7: {strong.sum():,}. Below 0.7: {labeled-strong.sum():,} (including {zero:,} zero).')
    print('plane_id   native_rows   % of all rows   confidence >= 0.7')
    for i in np.argsort(-counts, kind='stable')[:args.top]:
        if counts[i]:
            print(f'{i:8}   {counts[i]:11,}   {pct*counts[i]:13.2f}   {strong[i]:17,}')
    print(f'3D preview: {args.run / "plane_preview.ply"} (gray = weak or unassigned)')
    if args.source:
        print('Each pair shows the photo and projected samples. Gray marks weak/unknown hits; untouched pixels have no preview hit.')
        make_overlays(args.run, args.source, args.output, args.views)


if __name__ == '__main__':
    main()
