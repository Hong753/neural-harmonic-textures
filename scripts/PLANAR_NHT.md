# LiDAR-guided planar geometry for continuous NHT

The `planar` arm trains a fresh model with the continuous A100 recipe. It
uses the registered COLMAP `points3D` table as the LiDAR scan, keeps every
native point at initialization, and writes a separate run. Full-resolution
RGB supervises the original fused NHT shader. The baseline and planar arms
use the same train/validation split, update budget, and population schedule.

### Inspect an existing Orange Office run

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
python scripts/inspect_nht_planes.py \
  --run /data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/planar
```

Read both the number of distinct plane IDs assigned to native rows and their
share of the scan. The PLY preview samples up to 400,000 native points and
blends the plane color toward gray as confidence falls. Use the RGB color
channel or the integer `plane_id` property when viewing the PLY.

### Discover missing planes from RGB and LiDAR

For an office, `wall`, `floor`, and `ceiling` are the default SAM 3 text
prompts. Each image contributes view-local mask proposals. The discovery
stage fits planes to visible measured LiDAR inside these masks, checks
agreement in overlapping 3D support across distinct training camera
positions, and labels native rows within supported patches. A wall mask
can contain a corner. Multiple geometric planes can come from one mask.
MoGe-3 then checks depth and surface normals against the proposed geometry.
Its predictions influence confidence. The NHT shader still learns from
the full-resolution training photographs.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
SOURCE=/data/colmap_scenes/orange_office VIEWS=96 \
  bash scripts/prepare_office_planes.sh 4
```

The script sets up the model environments if needed and exports evidence
for the same 96 training images. It uses `/data/checkpoints/sam3.pt` when
present. Supply `SAM3_CHECKPOINT` to choose another local checkpoint.
Without a local checkpoint, the SAM 3 exporter needs Hugging Face access
to the official weights. `MOGE_CHECKPOINT` can point to local MoGe-3
weights. Set `WITH_PIXELWISE=1` in the same command to add class-agnostic
plane masks for surfaces beyond the three layout prompts. Each backend
writes its own per-image maps and manifest under
`/data/nht_cache/orange_office/layout_96/`. The SAM 3 overlays are in
`layout_96/sam3/previews/`. Six training photos alongside the projected
3D labels are in `layout_96/projections/`. The fitted 3D segmentation, colored PLY, assignment counts
and rejection diagnostics are under `layout_96/prior/`.

To reuse existing model exports instead, run the following in `nht-a100`.
Each evidence cache must correspond to the same calibrated source scene.
Choose a fresh prior output directory. A masks-only SAM 3 cache is
sufficient for discovery. PixelwisePlanarity maps also supply proposals.
Passing only MoGe-3 maps supplies no instance masks for discovery.

```bash
python scripts/nht_planar_precompute.py --source /data/colmap_scenes/orange_office \
  --evidence "$SAM3_CACHE" --evidence "$MOGE_CACHE" --discover --output "$NEW_PRIOR"
```

Inspect the accepted planes before starting the 120k run. Select a fresh
training result directory and pass the prior explicitly.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
SOURCE=/data/colmap_scenes/orange_office \
PLANE_PRIOR_DIR=/data/nht_cache/orange_office/layout_96/prior \
RESULT_DIR=/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/planar_layout \
bash scripts/train_a100_orange4f.sh planar 4
```

The cache must match the training scan, camera geometry, native point order,
training split and fit settings. The original `continuous` checkpoint has
only the geometry learned by that run. A fresh `planar` run reads the new
prior at initialization.

### Train a LiDAR-only comparison on Orange Office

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
   Parent selection uses opacity-gradient statistics. The method has no rule that allocates extra children to under-covered planar pixels. Pruning follows opacity. During the final 12k color-only updates,
   the planar loss is off.

The fitter adapts neighborhood radius to the local sample spacing, up to four times the base spacing. `fit_diagnostics` records local and component rejection counts. The fitter's voxel width and residual tolerance default to 0.006 and 0.0012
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
