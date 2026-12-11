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

The default SAM 3 prompts are `wall`, `floor`, `door`, `screen`, `window`,
`ceiling`, and `table`. These are the seven categories used by PlanarGS on
Replica and ScanNet++. Its MuSHRoom experiment added `blackboard` and `sofa`.
SAM 3 processes each noun phrase separately. [Paper, §4](https://arxiv.org/html/2510.23930v1#S4)

Set `PLANE_PROMPT_SET=mushroom` for all nine, or `PLANE_PROMPT_SET=layout`
for the earlier wall/floor/ceiling experiment. The standalone exporter
also accepts repeated `--prompt` options for custom surfaces. Each image contributes view-local mask proposals. The discovery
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
SOURCE=/data/colmap_scenes/orange_office VIEWS=96 WITH_PIXELWISE=1 \
  bash scripts/prepare_office_planes.sh 4
```

The script sets up the model environments if needed and exports evidence
for the same 96 training images. It uses `/data/checkpoints/sam3.pt` when
present. Supply `SAM3_CHECKPOINT` to choose another local checkpoint.
Without a local checkpoint, the SAM 3 exporter needs Hugging Face access
to the official weights. `MOGE_CHECKPOINT` can point to local MoGe-3
weights. `WITH_PIXELWISE=1` adds geometric plane masks for surfaces such
as a desk's front panel that may receive no text-prompt mask. The output
directory defaults to `/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/priors/planargs_96`. The
launcher can reuse compatible MoGe and PixelwisePlanarity exports from
the earlier `layout_96` run. `MOGE_CACHE` and `PIXELWISE_CACHE` select
explicit geometry cache paths.

### View individual prompts and accepted geometry

The preparation command builds a browser gallery under `review/` after
the SAM 3 export and updates it after the LiDAR fit. Serve that directory
on the A100 in a separate terminal. Once the server is running, open its
address and port 8096 in your browser.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
python -m http.server 8096 --bind 0.0.0.0 \
  --directory /data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/priors/planargs_96/review
```

Select `table` and filter to matching views to inspect desks. Compare the
photograph and SAM 3 mask against the class-agnostic PixelwisePlanarity
overlay and the fitted LiDAR planes projected into the same camera.
The MoGe-3 panels show its original predicted metric camera depth and
OpenCV camera-space normals. Depth brightness uses the displayed per-image
range. Black marks invalid pixels. The gallery can recover a shared
geometry cache from the fitted prior, or accept its path through `--moge`.
The SAM 3 colors identify text prompts. The projected and 3D colors
identify geometric plane IDs. One table mask can cover several planes.
Gray 3D samples have weak or unknown support. The cloud viewer supports
rotation and zoom. The PLY is in `prior/plane_preview.ply`.

For an existing export, generate a gallery directly from its recorded
prompts. This needs no model inference or retraining.

```bash
python scripts/build_plane_review.py --cache /data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/priors/layout_96
```

Add `--pixelwise /path/to/pixelwise` for a cache held outside the export
directory. Run the server command with the matching `review/` directory
to browse the old results. Only newly computed masks can add categories
absent from an old export.

To reuse existing model exports instead, run the following in `nht-a100`.
Each evidence cache must correspond to the same calibrated source scene.
Choose a fresh prior output directory. A masks-only SAM 3 cache is
sufficient for discovery. PixelwisePlanarity maps also supply proposals.
Passing only MoGe-3 maps supplies no instance masks for discovery.

```bash
python scripts/nht_planar_precompute.py --source /data/colmap_scenes/orange_office \
  --evidence "$SAM3_CACHE" --evidence "$MOGE_CACHE" --discover --output "$NEW_PRIOR"
```

### Train with MoGe-3 as a geometry prior

Once the inspected prior exists, use the `planar-moge` arm to supervise
Gaussian geometry with rendered depth and surface normals. It reads the
MoGe-3 cache recorded in the prior, including a compatible cache reused
from an earlier layout run.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
SOURCE=/data/colmap_scenes/orange_office \
bash scripts/train_a100_orange4f.sh planar-moge 4
```

The default Orange Office prior is `/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/priors/planargs_96/prior`.
`PLANE_PRIOR_DIR` selects another prepared prior and `MOGE_CACHE` can
supply a separately exported geometry cache. The new run writes to
`/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/planar-moge`.
For a comparison with only the fitted-plane constraints, pass the same
`PLANE_PRIOR_DIR` and a fresh `RESULT_DIR` to the `planar` arm.

* Each selected training camera's predicted optical-axis depths are scaled
  to normalized world units using visible native LiDAR. The target mask
  keeps pixels near measured, agreeing surfaces and removes local conflicts
  and silhouettes. The same recipe covers supported nonplanar surfaces.
* Starting at update 1,001, every eighth RGB update gets an additional
  geometry backward pass for one calibrated training camera. The loss
  ramps over 2,000 updates. Geometry supervision stops at the 12k-update
  color-only phase. Fixed centers during the initial 7k still permit
  shape and opacity updates. Auxiliary cameras are shuffled independently.
* The fused NHT shader supplies the usual RGB loss. The auxiliary gsplat
  pass renders expected ray-hit distance and converts it to camera-z
  on a grid up to 384 pixels on the long side. Gradients pass through a
  robust log-depth loss (weight 0.02) and the angle agreement of surface
  normals derived from the rendered depth (weight 0.01). Both use
  well-covered pixels. The normal stencil excludes depth boundaries.
  `MOGE_EVERY`, `MOGE_MAX_SIDE`, `MOGE_DEPTH_WEIGHT`, and
  `MOGE_NORMAL_WEIGHT` configure these experimental defaults.
* `moge_geometry.json` records accepted and rejected target cameras and
  their LiDAR scale and support. `stats/moge_updates.jsonl` records the
  image, valid depth/normal pixels and losses on each scheduled update.
  A progress line containing `MoGe=` indicates an applied geometry loss.

To rebuild an already prepared gallery with the MoGe panels before training,
run `python scripts/build_plane_review.py --cache /data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/priors/planargs_96`.
To check the installed CUDA kernel's depth backward pass on the selected
A100, run `CUDA_VISIBLE_DEVICES=4 python tests/test_nht_prior_depth_render.py -v`.

### Prepare and inspect Orange4F priors on GPU 0

Use the registered scene as input. Prior exports and the gallery go into
`priors/planargs_96/` alongside the `continuous/` and `planar-moge/` runs
under the Orange4F Gaussian output directory.
If an earlier export is still writing to the old location, stop it or let it
finish before running the move below. Existing exports move with their
saved frames. A symlink keeps recorded evidence paths usable.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
export SOURCE=/data/colmap_scenes/orange4f &&
if [[ ! -d "$SOURCE/images" ]]; then
    export SOURCE=/data/gh_workspace/data/orange_4F_first_gs_input
fi &&
export OUTPUT_ROOT=/data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k &&
export PLANE_CACHE="$OUTPUT_ROOT/priors/planargs_96" &&
bash scripts/move_nht_prior_outputs.sh /data/nht_cache/orange4f "$OUTPUT_ROOT/priors" layout_96 planargs_96 &&
if [[ -s "$PLANE_CACHE/prior/prior_manifest.json" ]]; then
    python scripts/build_plane_review.py --cache "$PLANE_CACHE"
else
    PLANE_PROMPT_SET=planargs VIEWS=96 WITH_PIXELWISE=1 bash scripts/prepare_office_planes.sh 0
fi
```

Once the first `Plane review` line appears, serve the gallery from a
second terminal. Refresh it after the LiDAR fit to inspect the final
overlays and the interactive 3D planes.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
python -m http.server 8097 --bind 0.0.0.0 \
  --directory /data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k/priors/planargs_96/review
```

### First Orange4F training comparison

After inspecting the priors, use the original preparation terminal to
start a 15,000-update test. This matches an existing validation milestone
for the `continuous` run, passes the fixed-center warmup at 7,000, the
prune-only event at 9,000, and the first opportunity to clone at 11,000.
The learning rates and geometry schedules follow the full 120,000-update recipe.

```bash
STOP_STEP=15000 bash scripts/train_a100_orange4f.sh planar-moge 0
```

Under `$OUTPUT_ROOT`, compare `planar-moge_probe15000/stats/val_step14999.json`
with `continuous/stats/val_subset_step14999.json` on the same 16 held-out
images. The short run's `renders/` contains the corresponding image
comparisons. Run `bash scripts/train_a100_orange4f.sh planar-moge 0` for a
fresh full run in `planar-moge/`, reusing the prepared prior.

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
CACHE=/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/priors/plane_evidence &&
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
