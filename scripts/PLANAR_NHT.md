# LiDAR-guided planar geometry for continuous NHT

## Train and mesh the full visible surfaces

Use the `surface` arm for Orange4F and Orange Office. It starts from the
registered native `points3D` cloud and trains the continuous NHT renderer on
all training photographs at native resolution. The geometry targets cover
the visible interiors of walls, floors, desks and other accepted planes.
Every eighth registered image in filename order is held out. The geometry
preparation, Gaussian birth proposals and mesh fusion use training cameras.

### Set up once on the A100 server

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git switch experiment/orange4f-local &&
git pull --ff-only &&
(python -c 'import open3d' || python -m pip install 'open3d-cpu==0.19.0')
```

Run the following in two separate terminals. Each command reuses completed
SAM 3, PixelwisePlanarity and MoGe-3 exports in the scene's output directory,
prepares the full-view geometry targets, trains for 120,000 updates and
extracts the final colored triangle mesh.

**Orange4F on GPU 0**

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/run_orange4f_stage.sh surface 0
```

**Orange Office on GPU 1**

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/run_orange_office_stage.sh surface 1
```

To inspect each stage before proceeding, use these three commands in the
activated environment. Substitute `run_orange_office_stage.sh` and GPU
`1` for Orange Office. The training stage creates a fresh `surface_all`
run and requires a new output directory. To extract a mesh from a completed
training run, use `surface-mesh` directly. Set `MESH_UPDATE=30000`, for
example, to choose a saved checkpoint. Mesh export also accepts
`MESH_VOXEL_SIZE` and `MESH_MAX_DEPTH`, measured in original COLMAP units.

```bash
bash scripts/run_orange4f_stage.sh surface-targets 0
bash scripts/run_orange4f_stage.sh surface-train 0
bash scripts/run_orange4f_stage.sh surface-mesh 0
```

### What the surface arm optimizes

1. **Estimate geometry across the visible mask.** PixelwisePlanarity and SAM 3
   propose image regions. MoGe-3 supplies camera depth and normals. Robust
   plane fits inside each region can separate surfaces with different normals
   or offsets, even within one mask. Native LiDAR returns projected into the
   camera provide scale and reject local depth conflicts. Preparation samples
   up to 500,000 native rows for this projection. Every native point still
   initializes a Gaussian. Independent training cameras must corroborate the
   inferred geometry, including extensions between returns. The target stores
   a depth, normal, confidence and view-local plane ID per accepted pixel.
   Nonplanar pixels can also receive verified depth and normals.
2. **Train appearance and surface geometry together.** Full-resolution RGB
   retains the fused NHT appearance loss. On an additional camera every four
   updates during geometry supervision, the renderer produces depth and opacity
   at up to 512 pixels on the long side. The auxiliary loss combines calibrated
   depth (0.08), normals (0.02), per-region coplanarity (0.04) and a sparse
   measured-depth term (0.025). At measured pixels the two depth sources must
   agree. The auxiliary loss ramps over 3,000 updates from update 1,000.
   The last 12,000 updates refine appearance.
3. **Place new geometry in holes.** An initial coverage pass compares the
   rendered depth and opacity to the verified target planes. Confirmed gaps
   can receive new, tangent-aligned Gaussians at the backprojected depth,
   including places with no LiDAR parent. During optimization, the policy
   collects new coverage observations and rechecks candidates before insertion.
   After warmup it can also fill nonplanar regions with consistent local normals
   and depth when at least two neighboring cameras corroborate the surface.
   The continuous arm's existing detail-driven refinement still runs. The
   initial sweep can add up to 131,072 Gaussians. Later events can add up to
   16,384 coverage-driven Gaussians apiece. These limits control insertion
   rate. The model has no preset maximum population.
4. **Extract surface geometry.** The extractor renders the checkpoint from the
   training cameras and fuses depth into a sparse TSDF. It combines rendered
   and prior depth where they agree, admits verified prior depth in holes,
   and checks render-only geometry against neighboring views. The default
   extractor projects the full native `points3D` scan at mesh render resolution.
   Visible, consistent LiDAR returns supply depth at measured pixels. Occluding or
   conflicting layers and sharp depth transitions are filtered before fusion.
   Default mesh settings are a 1,024-pixel maximum render side and 0.02-unit
   voxels. The far limit starts at 12 source units and extends for longer
   sightlines supported by the verified cameras. Metric LiDAR makes the voxel
   spacing 2 cm. The PLY uses the original COLMAP world frame.

### Inspect the outputs

All paths below are relative to
`/data/3dgs_outputs/<scene>/3dgs_finetuning/a100_nht_native120k/`.

| Output | Location |
| --- | --- |
| Per-view targets and completed manifest | `priors/planargs_all/surface_targets/` |
| Photographs and held-out evaluation renders | `surface_all/renders/` |
| Covered, occluded and undercovered plane pixels | `surface_all/stats/surface_updates.jsonl` |
| Refinement events, proposed and inserted Gaussians | `surface_all/stats/surface_growth.jsonl` |
| Saved checkpoints | `surface_all/ckpts/` |
| Colored triangle mesh, fusion statistics and per-camera counts | `surface_all/meshes/update_120000/` |

Start or restart the review servers from this checkout with
`python scripts/serve_plane_review.py --scene orange4f` and
`python scripts/serve_plane_review.py --scene orange_office` in separate
activated terminals. Open **Dense surface targets** on each dashboard to inspect
the accepted planes, confidence, LiDAR returns and camera-registered 3D
geometry while targets are published. Use **Interactive reconstruction** to
inspect completed checkpoints. The surface page lists the completed meshes
with PLY and report downloads. The report includes sampled mesh-ray hit
coverage and camera-depth errors against the training scan in source units.
Compare the final held-out RGB metrics with
the existing `continuous` and `planar-moge_all` runs. Mesh support against
training inputs measures consistency. Accuracy on unobserved surfaces needs
independent geometry.

## Earlier point-based planar experiments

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

The generic preparation script defaults to every training camera (`VIEWS=0`).
The Office example explicitly selects 96 training images for each model.
The script sets up the model environments if needed and uses `/data/checkpoints/sam3.pt` when
present. Supply `SAM3_CHECKPOINT` to choose another local checkpoint.
Without a local checkpoint, the SAM 3 exporter needs Hugging Face access
to the official weights. `MOGE_CHECKPOINT` can point to local MoGe-3
weights. `WITH_PIXELWISE=1` adds geometric plane masks for surfaces such
as a desk's front panel that may receive no text-prompt mask. This Office
example writes to `/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/priors/planargs_96`.
The full-view directory is `priors/planargs_all`. The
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
cd ~/neural-harmonic-textures &&
python scripts/serve_plane_review.py --port 8096 \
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
SOURCE=/data/colmap_scenes/orange_office VIEWS=96 \
bash scripts/train_a100_orange4f.sh planar-moge 4
```

This command reads the Office example's 96-view prior from
`/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/priors/planargs_96/prior`.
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

### Orange4F on A100 GPU 0

Run the following three stages in order. Each command block can run in a
fresh terminal. The launcher reads `/data/colmap_scenes/orange4f`, with the
original A100 scene path as a fallback. It writes all prior maps, fitted
planes, the review gallery, and NHT results under
`/data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k/`.
The final argument selects the physical GPU. For the 3,539 registered
Orange4F images, the filename-sorted split gives 3,096 training images
and 443 held-out validation images.

#### 1. Prepare plane masks

SAM 3 and PixelwisePlanarity process all 3,096 training photographs.
SAM 3 proposes masks for the PlanarGS prompts, including `window` and
`table`. PixelwisePlanarity supplies geometric plane instances that can
cover other surfaces. Inspect both overlays in the camera gallery under
`priors/planargs_all/review/`.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
bash scripts/run_orange4f_stage.sh masks 0
```

#### 2. Prepare the geometry prior and fit the LiDAR planes

MoGe-3 exports camera-space depth and normals for every training view.
For each SAM 3 or PixelwisePlanarity region, discovery fits candidate planes
to the visible native LiDAR samples inside it. Agreement from different
camera positions corroborates a patch. Both models observing it from the
same camera contribute one vote. The fitted plane IDs and normals come from
these measured surfaces. Image geometry helps check the fits. This stage updates the gallery with
the MoGe predictions, projected plane IDs, and the orbitable 3D preview.
The reusable prior lives in `priors/planargs_all/prior/` under the run root.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/run_orange4f_stage.sh geometry 0
```

#### 3. Train continuous NHT with the prepared priors

The `planar-moge` arm starts with all 17,461,276 native LiDAR points.
Full-resolution RGB from all 3,096 training cameras supervises NHT.
Supported plane assignments constrain splat geometry, and LiDAR-calibrated
MoGe depth and normals supervise rendered geometry on reliable pixels.
Training runs for 120,000 updates and writes to
`/data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k/planar-moge_all/`.
The final validation pass covers all 443 held-out cameras.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/run_orange4f_stage.sh train 0
```

#### View the priors

Start the viewer in a separate A100 terminal at any time, even before starting
the masks stage. Open the dashboard URL printed by the server. Select a single
prior to browse the completed camera views as the exporter writes each map.
The live camera comparison at `/camera/` displays each completed SAM 3,
PixelwisePlanarity or MoGe-3 map for the selected photograph. At
`/pixelwise-3d/`, select a camera to orbit its segment IDs back-projected
from that camera's PixelwisePlanarity depth. This works from the first
completed PixelwisePlanarity map.

For scene-wide fitted geometry, open `/cloud.html` to orbit and filter the
LiDAR plane IDs, or `/prior/lidar/` to project the current fitted sample onto
a registered training photograph. New fits write samples after the initial
LiDAR fit, multiview discovery and depth/normal verification. Both viewers
refresh when the fit advances. A fit started with older code first becomes
visible when it writes its sampled `plane_preview.ply`. The server also
reads existing galleries and saved projection images.

The URL uses the server address from the SSH session. Use `--public-host` if your browser
reaches the A100 through a different address.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python scripts/serve_plane_review.py
```

### Orange Office on A100 GPU 1

Run this in a second A100 terminal alongside Orange4F on GPU 0. SAM 3,
PixelwisePlanarity, and MoGe-3 process every training view from
`/data/colmap_scenes/orange_office`. NHT starts from every native LiDAR
point in the office COLMAP model and runs for 120,000 updates.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
export CUDA_VISIBLE_DEVICES=1 &&
bash scripts/run_orange_office_stage.sh masks 1 &&
bash scripts/run_orange_office_stage.sh geometry 1 &&
bash scripts/run_orange_office_stage.sh train 1
```

The Office output root is
`/data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/`.
The priors and gallery are in `priors/planargs_all/`. Checkpoints, renders,
and training logs are in `planar-moge_all/`.

Start the Office dashboard in another terminal at any time. It prints the
Office URL on port 8098. The Orange4F dashboard uses port 8097.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python scripts/serve_plane_review.py --scene orange_office
```

### Explore a reconstruction during training

Both dashboards have an **Interactive reconstruction** button. Select a run
and update, then click **Load checkpoint** to navigate its NHT rendering.
For the current 120k recipe, model saves are scheduled at 7k, 30k, 60k and
120k. The list refreshes while training runs. Select another completed save
and click **Switch checkpoint** to load it. **Stop viewer** releases the
renderer's GPU memory. Each scene has one active model shared by its open tabs.

**Saved evaluation renders** shows the photograph and prediction side by
side. Choose the run, update, split and camera. The first sample evaluation
is scheduled at 1k. This page reads completed PNGs and can be used with the
GPU viewer stopped.

| Scene | Dashboard | Interactive renderer | Default viewer GPU |
| --- | ---: | ---: | ---: |
| Orange4F | 8097 | 8107 | 0 |
| Orange Office | 8098 | 8108 | 1 |

Restart each dashboard process after pulling this update. Keep training
running in its own terminal. To use a spare GPU, pass its physical index
with `--viewer-gpu` on the dashboard command. The browser connects to the
dashboard port for the controls and directly to the renderer port for the
interactive view. Use `--viewer-port` to choose a different renderer port.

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
