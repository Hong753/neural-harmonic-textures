# LiDAR-guided planar geometry for continuous NHT

The `planar` arm trains a fresh model with the continuous A100 recipe. It
uses the registered COLMAP `points3D` table as the LiDAR scan, keeps every
native point at initialization, and writes a separate run. Full-resolution
RGB supervises the original fused NHT shader. The baseline and planar arms
use the same train/validation split, update budget, and population schedule.

### Train on Orange Office

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
SOURCE=/data/colmap_scenes/orange_office \
RESULT_DIR=/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/planar \
bash scripts/train_a100_orange4f.sh planar 4
```

Change the final GPU ID to an available A100. For Orange4F, substitute
`orange4f` in both paths. The default requires only the existing NHT
environment. The launcher refuses to overwrite an existing run.

### How the geometry changes

1. Voxelized LiDAR neighborhoods provide unsigned normals and planarity
   scores. Adjacent neighborhoods must agree on orientation and surface
   offset. Each connected patch must pass a second plane fit, have support
   in two dimensions, and pass residual checks. Ambiguous edges receive
   low confidence or an unknown label. Fitting samples up to 1M points,
   then transfers the finite patch supports back to **all** native rows.
2. On high-confidence rows, initialize one principal axis along the fitted
   normal and modestly reduce its width. The input XYZ stays measured.
   Centers stay fixed for the initial 7k updates. From update 1,001 a
   ramped loss favors a thinner normal axis aligned with the plane. When
   XYZ is released, a robust distance loss allows a dead band around the
   plane. Ordinary NHT geometry remains available outside reliable support.
3. Each continuous split retains its native ancestor. High confidence
   suppresses the normal component of the proposed child displacement.
   Children that drift away from local measured support lose the constraint.
   Pruning still follows opacity. During the final 12k color-only updates,
   the planar loss is off.

The fitter's voxel width and residual tolerance default to 0.006 and 0.0012
times the normalized camera scene scale. Set `PLANE_VOXEL_FRACTION` and
`PLANE_TOLERANCE_FRACTION` on the launcher to test different scan spacing
or measurement noise. The target normal-to-tangent
width ratio on supported splats is 0.35. These are experiment defaults.

### Optional image verification

Use this ablation to test whether RGB geometry improves the measured
plane assignments. MoGe-3 supplies depth and camera-space normals.
PixelwisePlanarity supplies per-image geometric plane instances using
its own four-head model. Run each exporter in its dedicated environment.
The MoGe-3 publisher lists the weights under CC BY-NC-SA 4.0. The
LiDAR-only experiment uses neither external model.
[MoGe model notice](https://huggingface.co/Ruicheng/moge-3-vitg) ·
[PixelwisePlanarity](https://github.com/alpayozkan/PixelwisePlanarity)

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
cd ~/neural-harmonic-textures &&
SCENE=/data/colmap_scenes/orange_office &&
CACHE=/data/nht_cache/orange_office/plane_evidence &&
CUDA_VISIBLE_DEVICES=4 bash scripts/setup_nht_plane_model.sh moge3 &&
conda activate nht-moge3 &&
CUDA_VISIBLE_DEVICES=4 python scripts/prepare_nht_plane_evidence.py \
  --backend moge3 --source "$SCENE" --output "$CACHE/moge3" --views 64 &&
CUDA_VISIBLE_DEVICES=4 bash scripts/setup_nht_plane_model.sh pixelwise &&
conda activate nht-pixelwise &&
CUDA_VISIBLE_DEVICES=4 python scripts/prepare_nht_plane_evidence.py \
  --backend pixelwise-planarity --source "$SCENE" --output "$CACHE/pixelwise" --views 64 &&
conda activate nht-a100 &&
SOURCE="$SCENE" PLANE_EVIDENCE_DIRS="$CACHE/moge3:$CACHE/pixelwise" \
RESULT_DIR=/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/planar_verified \
bash scripts/train_a100_orange4f.sh planar 4
```

These exporters expect native-resolution, undistorted pinhole images and
binary COLMAP cameras. They use only the filename-sorted **training** split.
For each selected image, the verifier estimates the depth scale from
visible LiDAR, checks depth consistency, compares normals, and inspects
mask interiors and boundaries. Repeated disagreement from distinct camera
locations weakens local plane confidence. A second network on one frame
does not count as a second viewpoint. Missing support supplies no
synthetic geometry. You can use either cache on its own.

### Inspect and compare

At startup, `plane_preview.ply` shows sampled points in original COLMAP
coordinates, colored by plane ID and confidence. Gray denotes weak or
unknown support. Look at wall corners, thin shelves, window frames and
chairs. `lidar_planes.npz` stores the native-row annotations, normalized
plane equations and the coordinate transform. `planar_summary.json`
contains coverage, the actual tolerance, and any image votes.

At each evaluation, `stats/planar_step*.json` measures the sampled active
Gaussians' deviation from their fitted LiDAR planes. These statistics
measure adherence to the prior. Use independent held-out photographs to
judge rendering quality, including detail around object boundaries.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
RUN_ROOT=/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k &&
python scripts/compare_nht_planar_runs.py "$RUN_ROOT/continuous" "$RUN_ROOT/planar"
```

Replace the second directory with `"$RUN_ROOT/planar_verified"` for the
image-verified variant. Use `scripts/view.sh --latest-run "$RUN_ROOT/planar"`
or `scripts/render_a100_trajectories.py --run "$RUN_ROOT/planar"` with the
same viewer settings or trajectory seed as the baseline.
