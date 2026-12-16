# Orange4F on three 80 GB A100s

For a separate trainer that optimizes an explicit triangle mesh and its
surface-bound texture disks together, see [Mesh NHT](MESH_NHT.md).

For the continuous arm with local LiDAR plane constraints, see
[LiDAR-guided planar NHT](PLANAR_NHT.md).

These independent runs use all native LiDAR rows in the registered COLMAP model
at `/data/colmap_scenes/orange4f`. All start from the same 17,461,276 points
reported for this scene, with seed 42 and GPU Adam. Initialization reads the raw
scene directly. There is no configured maximum Gaussian count.

## Set up the server

```bash
cd ~
if [ ! -d neural-harmonic-textures/.git ]; then
    git clone --branch experiment/orange4f-local \
      https://github.com/Hong753/neural-harmonic-textures.git
fi
cd ~/neural-harmonic-textures
git fetch origin
git switch experiment/orange4f-local && git pull --ff-only
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nht-a100 || { conda create -y -n nht-a100 python=3.11 pip && conda activate nht-a100; }
NHT_CUDA_VERSION=12.6 bash scripts/setup_a100.sh
```

With the server's CUDA 12.6 toolkit, setup installs PyTorch 2.9.1+cu126 and
torchvision 0.24.1+cu126, then builds fused-ssim, tiny-cuda-nn and gsplat for
the visible A100. Run setup once for all three GPUs. Use the full command above
when switching an existing `nht-a100` environment from cu128 to cu126. For a
server with a CUDA 12.8 toolkit, set `NHT_CUDA_VERSION=12.8`.

Setup finishes by running fused forward, backward and inference on a small
synthetic scene and writes `$CONDA_PREFIX/nht_cuda_check.json` on success.
Training uses the installed extensions. If the cu126 setup stopped during an
extension build after installing its Python dependencies, resume it with

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
NHT_CUDA_VERSION=12.6 bash scripts/setup_a100.sh --resume-extensions
```

If tinycudann installed successfully and the build stopped at gsplat, use
`--gsplat-only` to rebuild the renderer and run the forward, backward and
inference check. This picks up the fork's CUDA 12.6 patches.

Setup tests the active host compilers with `nvcc` and tries installed GCC/G++
pairs if that test fails. This lets a CUDA 12.6 build use the system compilers
when Conda has activated GCC 14. Look for `Host compilers` to see the selected
pair. The retry builds the native extensions and runs the CUDA check. To choose
the GPU for this check, prefix the setup command with `CUDA_VISIBLE_DEVICES=4`,
substituting an available A100 ID.

## Train

Run each command in a separate terminal on the same server. Replace the final
argument with the GPU ID you want. These examples use GPUs 4, 5 and 6.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/train_a100_orange4f.sh fixed 4
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/train_a100_orange4f.sh discrete 5
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/train_a100_orange4f.sh continuous 6
```

You can also set `GPU=4` before the command. The positional argument takes
precedence. With neither override, the arms select GPUs 0, 1 and 2 by default.
If `CUDA_VISIBLE_DEVICES` is set, use an ID from that list. The defaults then
use the first, second and third entries, or the sole entry for any arm.

| Experiment | Center and population updates |
| --- | --- |
| fixed | Keep one Gaussian at each original LiDAR position for all updates. |
| discrete | Prune, then clone appearance and shape onto vacant measured LiDAR rows near selected parents. Each row supports at most one active Gaussian. Surviving centers stay fixed. |
| continuous | Begin with fixed centers. After warmup, optimize XYZ and allow clones at continuous positions around selected parents. Use the same refinement clock and pruning criterion as the discrete arm. |

All three use the full 2048×1536 RGB images and the existing filename-sorted
split (3,096 train / 443 held out). The 120,000 one-view updates give about
38.8 passes through training. NHT uses 48 harmonic features, a 3-layer
128-wide RGB decoder, and GPU Adam. Feature and decoder learning rates start
at 0.015 and 0.00068 and decay by cosine to 10% of those values. The scale,
rotation and opacity learning rates are 0.005, 0.001 and 0.05. Opacity
regularization is zero, following the Orange4F ablation, and the initial
scale regularizer is 0.005. The last 12,000 updates train appearance only.

In the continuous arm, XYZ stays fixed through 7,000 updates. Updates 7,001 through
9,000 ramp the position learning rate to `3.2e-6 × scene_scale` (1/50 of
the NHT base rate). It then decays exponentially until the global color-only
phase. On both adaptive runs the 9,000-update event only prunes. Later
opportunities to prune and clone occur every 2,000 updates through 79,000.
Pruning removes rows at opacity ≤0.005, retaining one survivor if all rows
qualify. Cloning ranks sampled surviving parents using Adam's running mean
of squared opacity gradients and budgets up to 1% of surviving points per event.
The discrete arm searches nearby vacancies freed at earlier events, accepting a child
within three times the parent's largest Gaussian scale. The continuous arm places a
child half a scale along the parent's longest principal axis, then trains
its position. These two policies use fewer clones if eligible parents or
vacancies are scarce. They replace upstream MCMC relocation and position noise.

## Inspect results

The default root is
`/data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k`, with
subdirectories `fixed/`, `discrete/` and `continuous/`. To place all runs
on another volume, set the same `OUTPUT_ROOT` in each terminal. Logs include
actual population changes. In the discrete arm, `lidar_row_indices.npy` maps the final
checkpoint rows back to zero-based LiDAR rows sorted by COLMAP point ID.

Each run renders the same 16 training and held-out views at 1k, 3k, 7k,
15k, 30k, 60k and 90k. At 120k it evaluates all held-out views and reports
the same subset too. Compare `renders/val_subset_step14999_0000.png` across
the three directories after refinement begins. PNGs place the photograph on
the left and the prediction on the right. The final aggregate metrics are in
`stats/val_step119999.json`. Model checkpoints are saved at 7k, 30k, 60k and
120k in `ckpts/`.

From the activated `nht-a100` environment, start the saved-render gallery with
`python scripts/view_a100_renders.py --port 8090`. Open the URL printed by the
server and select the run. For an interactive 3D view of a saved model, run
`bash scripts/view.sh --ckpt /path/to/ckpt_6999_rank0.pt --gpu 7 --port 8084`.
Both listeners bind to `0.0.0.0`. When connecting through a different address,
pass `--public-host SERVER_IP` to either command to set the printed link.

To navigate the latest saved Orange Office model during training, open a
second shell on the A100 host and choose a GPU with room for the viewer.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
bash scripts/view.sh \
  --latest-run /data/3dgs_outputs/orange_office/3dgs_finetuning/a100_nht_native120k/continuous \
  --gpu 7 --port 8086
```

The viewer selects the highest completed rank-0 save at startup, including
the first save at 7k. To pick up a later save, restart this viewer command.

### Export the continuous camera paths

Run this on the A100 host, choosing an available GPU. The command selects the
highest saved update past the 7k position warmup across `continuous*` runs.
It prints the checkpoint and the destination before rendering.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
CUDA_VISIBLE_DEVICES=4 python scripts/render_a100_trajectories.py \
  --continuous-root /data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k \
  --seed 42 --serve-port 8091
```

`recorded_gt_nht.mp4` shows the photograph on the left and the NHT render
on the right for every registered pose in filename order, including train and
held-out views. The novel path follows a seeded segment of the capture with a
small smooth offset. `random_rgb.mp4` and `random_alpha.mp4` show identical
poses for eight seconds at 30 fps. In the alpha video, dark pixels indicate
low accumulated opacity along the ray.

The MP4s are saved under the selected run in
`trajectory_videos/update<update>_seed42_frames240_fps30/`. The server binds
to `0.0.0.0` after encoding and prints direct links. Use `--public-host`
when the address in the SSH session differs from the browser address.
To compare fixed centers at identical novel poses, replace `--continuous-root ROOT`
with `--run ROOT/fixed --path random` and select the same update with
`--update`. Keep the same seed and frame count.

### Render novel views across the capture

`--path coverage` follows the registered camera tracks with smooth, seeded
changes to camera position and viewing direction. It samples along the distance
traveled and the camera rotation, and cuts when there is a gap in the capture.
The default 1,800 frames play for one minute at 30 fps. Increase
`--random-frames` for a slower traversal at the same frame rate.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
SCENE=orange_office &&
CUDA_VISIBLE_DEVICES=4 python scripts/render_a100_trajectories.py \
  --continuous-root "/data/3dgs_outputs/$SCENE/3dgs_finetuning/a100_nht_native120k" \
  --path coverage --seed 42 --serve-port 8093
```

Set `SCENE=orange4f` for the other capture. Both runs save the first
post-warmup checkpoint at 30k. The exporter writes `coverage_rgb.mp4` and
`coverage_alpha.mp4` for the same poses and prints their browser links.

For a ten-minute Orange4F tour, use five passes of 3,600 frames each. The
passes alternate forward and backward along the capture. Each gets a new seed
for the local offsets and yaw, with the camera easing into each turnaround.
`--random-frames` specifies the total for all passes.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
CUDA_VISIBLE_DEVICES=4 python scripts/render_a100_trajectories.py \
  --continuous-root /data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k \
  --path coverage --coverage-passes 5 --random-frames 18000 --fps 30 \
  --seed 42 --serve-port 8094
```

### Explore Orange4F and replay the recorded trajectory at 3 fps

To render a single more exploratory trajectory, choose `--path explore`.
The seed controls the route and the camera offsets. `--explore-offset-scale`
controls displacement from the capture and `--explore-angle-deg` controls
how far the camera can turn. The terminal reports the realized deviations.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
CUDA_VISIBLE_DEVICES=4 python scripts/render_a100_trajectories.py \
  --continuous-root /data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k \
  --path explore --include-recorded --seed 42 \
  --explore-offset-scale 1.25 --explore-angle-deg 35 --fps 3 --serve-port 8096
```

Explore defaults to one output frame per registered camera. Orange4F has
3,539 cameras, so each video runs for 19 minutes 39.7 seconds at 3 fps.
`explore_rgb.mp4` and `explore_alpha.mp4` use the same novel poses.
`recorded_gt_nht.mp4` shows the photographs and NHT renders side by side
in filename order. All three files use the checkpoint printed at launch.

## Direct MoGe-3 meshes

This comparison produces one standalone colored mesh per scene from the
raw MoGe-3 depth and normal predictions. It uses the original registered
camera poses and RGB images. It needs no Gaussian checkpoint, plane masks,
plane fitting or surface targets. The default assumes that both the camera
translations and the predicted camera-Z maps are in metres.

Run this setup once on the experiment branch. Warp is only needed to view
meshes in the live preview.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
(python -c 'import open3d' || python -m pip install 'open3d-cpu==0.19.0') &&
(python -c 'import warp' || python -m pip install 'warp-lang==1.9.1')
```

Run each scene in its own terminal. Use the physical GPU ID for each.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/extract_moge_mesh.py orange4f --gpu 0 --prepare-missing
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/extract_moge_mesh.py orange_office --gpu 1 --prepare-missing
```

The script searches for the existing all-view `priors/planargs_all/moge3`
and `priors/layout_all/moge3` exports in the NHT and original training
directories. It checks the full training split, RGB fingerprint and
intrinsics. It excludes every eighth registered filename starting at index
zero, including from neighbor selection. Use `--cache PATH` to select an
export directory or `--source PATH` to point to a moved COLMAP capture.

`--prepare-missing` uses the existing `nht-moge3` Conda environment only
when maps need to be generated. A fresh export goes under
`/data/3dgs_outputs/<scene>/nht/priors/moge3_all/`. If the model environment
is absent, install it once with `bash scripts/setup_nht_plane_model.sh moge3`.

The GPU checks each depth sample against up to six other training cameras.
It compares the normals in a common frame, and uses their local tangent
planes to refine the source depth. A closer surface in another camera can
occlude a valid point. A farther surface counts against the point. At
least one other camera must agree, and agreements must outnumber conflicts.
Open3D then fuses the accepted maps with the registered RGB on the CPU.
Defaults use a 1024-pixel maximum side, 2 cm voxels, 8 cm truncation and a
20 m depth limit. Use `--min-support 2` for stricter filtering with a
possible loss of coverage. Use `--output` for any repeat experiment.

Find `mesh.ply`, `report.json` and `views.jsonl` under
`/data/3dgs_outputs/<scene>/nht/meshes/moge3_direct/`. The report gives the
number of integrated views and rejected cameras by reason. The mesh is in
the original COLMAP world frame. Existing outputs are preserved.

To test depth-scale drift, repeat the commands with `--scale-mode lidar`.
This writes a separate `moge3_direct_lidar/` result. It uses nearest
projected returns from the original `points3D.bin` to estimate one robust
multiplier per view. Weakly supported views use the median reliable scale.
All surface samples still come from the predicted maps. A scalar cannot
correct local shape errors or pose errors.

Restart the live preview below once after updating the repository.
It automatically discovers completed `moge3_direct*` meshes under
`nht/meshes`. Select **MoGe-3 · Mesh** and use **Compare** to inspect the
surface against an NHT mesh or the LiDAR-scaled variant in the same pose.
The live viewer uses an existing NHT camera manifest and clay shading.
The exported PLY retains vertex colors.

## Joint LiDAR and MoGe-3 reconstruction

Use `--fusion hybrid` to include measured surfaces from the native
`sparse/0/points3D.bin` LiDAR cloud. This assumes a metric scan registered to
the training images. It does not require a PLY, plane masks or a trained run.
Use the Open3D setup above and run these commands in separate terminals
after pulling the experiment branch.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/extract_moge_mesh.py orange4f --gpu 0 --fusion hybrid --prepare-missing
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/extract_moge_mesh.py orange_office --gpu 1 --fusion hybrid --prepare-missing
```

All three modes preserve separate results inside `/data/3dgs_outputs/<scene>/nht/meshes/`.

| Option | Role of LiDAR | Directory |
| --- | --- | --- |
| Default | None | `moge3_direct/` |
| `--scale-mode lidar` | Per-view depth scale | `moge3_direct_lidar/` |
| `--fusion hybrid` | Depth scale and measured surface positions | `moge3_direct_hybrid/` |

The hybrid procedure works in the original COLMAP frame.

1. Estimate a robust depth multiplier per view from the nearest projected
   returns. Use the median reliable scale when coverage is weak. If no
   camera has a reliable fit, keep the model's metric depths and print a warning.
2. Project all native points again at the fusion resolution. Keep the
   nearest positive camera-Z in each pixel. Accept a return supported by two
   neighboring measurements on its layer or by multiview-confirmed depth.
   Reject likely background leaks through a closer object. The aggregated
   scan cannot provide exact visibility from every RGB camera.
3. Hold trusted scan depths fixed in each image. Use multiview-confirmed
   MoGe-3 estimates at the remaining supported pixels. Leave unsupported
   gaps empty. A camera with no MoGe-3 support can still contribute LiDAR.
4. Refine inferred depths with 32 Jacobi iterations on log camera-Z. A
   tangent plane with normal `n` implies `Zq / Zp = (n · rp) / (n · rq)`
   for adjacent camera rays with unit Z. Average the two predicted
   log-ratios. Penalize departures from that slope and from the verified
   depth, giving tangent constraints adjacent to measurements extra weight.
   Disconnect edges at incompatible surface normals or depth jumps.
5. Integrate a single completed depth map and its registered photograph
   per training camera with Open3D TSDF. Extract a colored mesh with
   marching cubes. TSDF averaging and voxel resolution still affect the
   final vertex positions.

Open `mesh.ply` or restart the live preview after updating and select
**MoGe-3 + LiDAR · Mesh**. For a stricter check, use the same viewpoint
in **Compare** with **MoGe-3 · Mesh · lidar**. Thin edges, tabletops and
surface gaps are useful places to inspect.

`views.jsonl` and `report.json` count integrated LiDAR observations and
MoGe-3 fills. The same point can contribute to several cameras. The
`lidar_first_hit_consistency` section compares the mesh against up to 64
sampled projected scan rays per training camera, including the fraction
with a mesh hit and median and P90 absolute Z error in metres on hits.
These are training-scan consistency checks. Independent accuracy evaluation
would require separate measurements.

## Joint multiview geometry and adaptive meshes

[WorldMirror 2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0/blob/main/DOCUMENTATION.md)
predicts camera Z, normals and confidence jointly from overlapping RGB
views. The exporter passes known OpenCV camera-to-world poses and resized
intrinsics. The recommended experiment uses up to 32 images with
shared LiDAR surfaces in each forward pass. Each training camera is saved once and may contribute context
to other groups. The default 784 pixel long side gives 784 × 588 for 4:3
captures. Inference covers all 3,096 Orange 4F and 2,782 Office training
cameras for the current captures. Every eighth registered photo in sorted
order stays out of both targets and context.

The network normalizes translations. After inference, one robust scale
per group aligns all predicted depths with projected LiDAR from the native
`points3D.bin`. The exporter records which contributing cameras provided a
strict or fallback scale vote as counts. Groups without a usable scale stop
the export and identify the cameras. Run the same command to resume missing
maps after resolving the cause. The model never sees the LiDAR or an NHT
checkpoint as an input. The existing [MoGe-3](https://microsoft.github.io/MoGe-3/)
exports were inferred independently per image with the known field of view.

### Set up once on the CUDA 12.6 server

Run this from the experiment branch. The setup script creates a separate
`nht-worldmirror` environment with a pinned model runtime and PyTorch cu126,
then runs a BF16 attention check on the specified GPU. It stages a copy of
the selected upstream code with a lazy renderer import and PyTorch SDPA.
The first inference downloads the pinned model weights from Hugging Face.
The existing `nht-a100` environment runs the viewers, comparison and meshing.
The adaptive CPU extension needs a C++17 compiler. Warp is for mesh preview.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
python -m pip install 'pybind11==2.13.6' &&
(python -c 'import open3d' || python -m pip install 'open3d-cpu==0.19.0') &&
(python -c 'import warp' || python -m pip install 'warp-lang==1.9.1') &&
bash scripts/setup_nht_worldmirror.sh 0
```

### Select views for high-FPS, multi-room captures

Use `--model worldmirror --grouping covis` for the Orange experiments. The flag applies to
the extractor and live inspector. The standalone exporter only needs `--grouping covis`.
The selection methods below all use WorldMirror for inference. Each target is written
once. Context may be reused by other groups.

| Flag | Default cap | Selection | Priors directory under `nht/priors/` |
| --- | ---: | --- | --- |
| `--grouping covis` | 32 | Interleave within LiDAR-visible neighborhoods across all passes | `worldmirror_covis32` |
| `--grouping local` or omitted | 8 | Original 128-camera shortlist and frustum overlap | `worldmirror_all` |
| `--grouping planargs` | 40 | Whole-capture round-robin interleaving | `worldmirror_planargs40` |

The [PlanarGS sampler](https://github.com/SJTU-ViSYS-team/PlanarGS/blob/main/run_geomprior.py)
assigns successive images to groups modulo the group count. Applying that rule
to our training split takes every 78th training image on Orange 4F and every
70th on Office. This mode copies the grouping rule only. WorldMirror still
uses the registered cameras and one LiDAR scale per group. For a large floor,
some globally spaced views may have little overlap with any other group member.
The [WorldMirror paper](https://arxiv.org/html/2604.14268v1) evaluates sparse
8-view and dense 32-view inputs. The 32-view choice here is experimental.
The paper's memory figures use other hardware and resolutions.

The `covis` sampler projects the native scan into each camera on a 160 × 120
selection grid and chooses up to 192 spatially spread first-hit samples. It
tests every pair of training cameras, including later revisits, using projected
depth agreement within 4 cm plus 2% of depth. An empty lookup pixel may use
the closest foreground return within one pixel. It combines both directions
by geometric mean. The parallax score counts shared samples with triangulation
angles between 2° and 70°. These thresholds affect camera selection only.

Up to half the group is assigned to targets chosen by shared surface coverage,
motion and frame spacing. The remaining slots favor context for targets with
little parallax, requiring shared surfaces with at least one target. The
sampler can stop below the cap. If a camera has no peer with 7.5% shared
support, its strongest weak match or closest pose is used as a fallback.
`weak_context_indices` lists these registered camera indices. Held-out
photos never participate. The first pass over LiDAR can take time before
the first predictions appear.

The full command automatically saves `groups.json` with the exact input
and target indices for resuming. The terminal also compares selection
statistics for the original groups, local groups at the new cap, global
interleaving and the selected groups. This comparison runs before model
inference and requires no other predictions. It reports the median number
of peers with at least 7.5% parallax support and the percentage of targets
with at least three such peers. A large count alone does not establish
depth accuracy. To inspect the plan separately without loading weights, use

```bash
conda run --no-capture-output -n nht-worldmirror python -u scripts/prepare_worldmirror.py orange4f --gpu 0 --grouping covis --plan-only
```

Use `--group-size 24` with `--grouping covis` if a smaller GPU budget is
needed. It selects a separate `worldmirror_covis24` directory. Use matching
flags for the viewer. The exporter keeps the chosen cap during inference.

### Predict and extract all views

Use separate terminals for the two scenes. Both commands launch the
isolated model environment for any missing predictions. A complete export
is reused. A finished mesh directory is protected against replacement.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/extract_moge_mesh.py orange4f --gpu 0 --model worldmirror --grouping covis --fusion adaptive --prepare-missing
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/extract_moge_mesh.py orange_office --gpu 1 --model worldmirror --grouping covis --fusion adaptive --prepare-missing
```

To prepare predictions alone, run `conda run --no-capture-output -n nht-worldmirror python -u scripts/prepare_worldmirror.py orange4f --gpu 0 --grouping covis`.
For a custom export use `--output` there and pass the same path as `--cache`
to the inspector and extractor. Use a fresh folder for changes to camera
groups, model, scale reference or resolution. `--checkpoint` accepts a local
folder containing `config.json` and `model.safetensors`.

Under `/data/3dgs_outputs/<scene>/nht/` the exporter writes
`priors/worldmirror_covis32/<image>.npz` as each frame becomes available.
The fields are depth in metres, camera normals, validity, depth confidence,
joint camera indices, the group multiplier and scale-vote counts.
Divide valid depth by `group_scale` to recover the original model scale.
A final `manifest.json` identifies the image, pose, scan and model versions.
The new mesh is `meshes/worldmirror_direct_adaptive_covis32/mesh.ply` with
`report.json` and `views.jsonl` alongside it.

### Inspect predictions before fusion

Use one command per server from the repository in `nht-a100`. The
WorldMirror inspector can start before the first map appears. It polls
for new files while inference runs. The default bind is `0.0.0.0`. Open
the private URL printed in the terminal. Use `--public-host HOST` to override
the advertised address. The default ports are 8120 and 8121 for MoGe-3 and
8130 and 8131 for WorldMirror, respectively.

```bash
python -u scripts/inspect_moge.py orange4f --gpu 0
python -u scripts/inspect_moge.py orange4f --gpu 0 --model worldmirror --grouping covis
python -u scripts/inspect_moge.py orange_office --gpu 1
python -u scripts/inspect_moge.py orange_office --gpu 1 --model worldmirror --grouping covis
```

Compare RGB, predicted Z, normals, projected scanner Z, Z residuals and
neighbor agreement at the same pixel. Check the sides of shelves, the
top and underside of desks, and glass. The initial WorldMirror view
includes its group scale. An optional per-image fit is for inspection only.
Expand the network input list to see each camera's capture index offset and
baseline in metres. A ready camera opens its own prediction. The consistency
diagnostic has a separate list of neighbors. The MoGe-3 inspector uses the existing all-view exports.

### Inspect WorldMirror in 2D and 3D

Use the WorldMirror commands above. The same private page has **2D maps**
and **3D cloud** tabs. It reads predictions directly from the selected
export. It can run during inference or during training, without any mesh
or checkpoint. Use `--cpu` in place of `--gpu 0` or `--gpu 1` to keep the
training GPUs free. The browser draws 3D points using WebGL.

**3D cloud** opens **Inference group**. Use **Prev group**, **Next group**
or the numbered selector to move through the original `groups.json` plan.
Each group displays all input camera frustums and up to 500,000 points
from its saved target maps. The camera list can isolate a single target.
Choose **By camera**, turn on **LiDAR** and rotate to inspect surface alignment.
In a covis32 group there can be up to 32 inputs and up to 16 target cameras.
The exporter saves predictions for targets only. **Include context maps
from other groups** adds each context camera's own saved prediction when
available. These optional maps may have a different group multiplier.
Without a group plan, select a camera by filename to browse its group.

**All views** is optional. The progress bar counts training maps.
Each batch spans the capture so you can start inspecting the room before
the last batch arrives. The inspector picks up new maps as they finish.
The first load reads the RGB and prediction files. Samples are cached
in server RAM while the viewer is running. No mesh or extra files are written.

1. Drag to orbit, Shift-drag to pan and scroll to zoom. Use **Cut front**
   to move through a ceiling or wall along the current viewing direction.
   The slice reaches the orbit center at 50%. **Fit** resets the cut.
2. Double-click a visible prediction to inspect a sphere with a radius
   of 25 cm to 4 m. The viewer searches the loaded samples for overlapping
   cameras and selects up to 24 by coverage and angular diversity.
   It crops the original depth maps before sampling up to 500,000 points.
3. Choose **By camera** and **Side**, then enable **LiDAR**. Isolate one
   camera by filename to see which views disagree. **← All views** returns
   to the previous orbit and resumes any unfinished batches.
4. In 2D, **Show confidence** switches the support panel to per-image
   confidence percentiles. Hover to see a pixel's rank.

| 3D selection | Content |
|---|---|
| All views | Every ready training camera, up to 3.2 million unfused points per scene. Colors repeat after 255 camera IDs |
| Selected view | Every valid depth pixel from the chosen image |
| Nearby views | Selected image plus up to five available training neighbors |
| Inference group | The selected camera's group, limited by default to saved targets with matching input order and group scale |
| Quick overview | Selected image plus up to 96 other ready views sampled along the training sequence |

**All views** overlays up to 500,000 raw scan points sampled from the
whole scene. The detail view loads up to 100,000 raw returns inside the
same sphere. Other modes overlay the selected camera's projected LiDAR.
The 3D view always uses the saved group scale
and poses, independent of the optional 2D per-view fit. Camera rotations
transform all normals into the selected camera's coordinate system.
Separate colored layers on a flat wall can indicate disagreement across
views. Check the 2D residuals and camera alignment before blaming fusion.

### Compare WorldMirror grouping strategies

If the old and new exports are both complete, use the following from
`nht-a100` to compare the 8-view run with the new 32-view run at matching
model revision and resolution. Each command writes
`nht/geometry_groups_comparison.json` for its scene.

```bash
python -u scripts/compare_nht_geometry.py orange4f --gpu 0 --compare-groups
python -u scripts/compare_nht_geometry.py orange_office --gpu 1 --compare-groups
```

Use `--baseline-cache` or `--joint-cache` for a different pair. For example,
compare `local32` and `covis32` to isolate selection at the same cap.
The report includes depth near edges, prediction coverage and unoriented
normal error on reliable local LiDAR plane fits. Depth is evaluated both
with a fresh per-view scale on separate pixels and with the saved group
scale. The latter is a scan-consistency check since group scaling used the
scan. It can expose scale errors hidden by a fresh per-view alignment.

### Compare MoGe-3 and WorldMirror

Run after both prediction sets are complete. These commands can run before
the meshes finish. Each produces `nht/geometry_comparison.json` in the scene
output folder with aggregate and per-image results.

```bash
python -u scripts/compare_nht_geometry.py orange4f --gpu 0 --joint-cache /data/3dgs_outputs/orange4f/nht/priors/worldmirror_covis32
python -u scripts/compare_nht_geometry.py orange_office --gpu 1 --joint-cache /data/3dgs_outputs/orange_office/nht/priors/worldmirror_covis32
```

The comparison undoes WorldMirror's group multiplier, samples both maps at
the lower resolution, fits one scale per model per view on alternating
32-pixel tiles, and scores matching LiDAR returns on the complementary
tiles. Lower median, P90 and edge median absolute Z errors are better.
Higher fractions within 5 cm and higher coverage are better. Each included
camera gets equal weight. Edges use a measured depth jump exceeding both
10 cm and 5% of the nearest depth in a 5 × 5 window. The report lists
skipped views and the number with at least 32 scored edge pixels. This
measures unfused depth shape. The scan is a shared reference and can
contain registration errors, occlusion artifacts or missing returns.

### What changes in adaptive fusion

The pipeline keeps measured front surfaces, checks learned pixels against
neighbor views and uses predicted normals to complete depth. It preserves
the joint model's group scale throughout fusion. A tiled directional
point-to-plane TSDF separates opposing normals so observations on the two
sides of a panel can contribute distinct surfaces. Cells use 5, 10 or
20 mm spacing by default, with local refinement driven by pixel footprint,
depth edges and changes of orientation. The support radius is twice the
local spacing. These are sampling distances. No method here guarantees
millimetre accuracy or recovers unobserved faces.

The CPU extractor shares vertices at tile and resolution boundaries.
Cleanup removes detached components below 4 cm². The simplifier protects
boundaries and sharp features, and targets 25% of the input triangles with
a 2.5 mm local plane tolerance. Set `--target-ratio 1` to skip simplification
or `--min-component-area 0` to keep all components. The `report.json` file
records actual triangle counts and the final mesh's scan-ray consistency.
Temporary samples can occupy up to about 19 GiB for the 3,096 default
784 × 588 views, plus prediction files and mesh storage. The final mesh,
cleanup and simplification also use host RAM. Only prediction export
resumes automatically after interruption.

For a matched fusion comparison run the commands below on existing MoGe-3
predictions. The resulting `meshes/moge3_direct_adaptive` folder stays
separate. Restart the live GPU preview after updating and select the two
**Adaptive mesh** entries for a synchronized camera comparison.

```bash
python -u scripts/extract_moge_mesh.py orange4f --gpu 0 --model moge3 --fusion adaptive
python -u scripts/extract_moge_mesh.py orange_office --gpu 1 --model moge3 --fusion adaptive
```

## Preview very large meshes from the terminal

Run `scripts/view_large_mesh.py` on the server that stores the mesh.
It defaults to the `worldmirror_direct_adaptive_covis32/mesh.ply` export
under the scene's `nht/meshes`. If absent it uses the largest direct mesh
there. Check the printed source path, or specify `--mesh /path/to/mesh.ply`
for an exact file. Use `--info` for vertex and triangle counts without
loading the geometry. For the Open3D binary export, double XYZ and normals
with RGB occupy 51 bytes per vertex. Each indexed face adds 13 bytes.

### Full-detail PNGs with no display or CUDA

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
python -u scripts/view_large_mesh.py orange4f
```

Replace `orange4f` with `orange_office` for the other capture. The default
produces a contact sheet and color and shaded PNGs for four recorded
cameras. Use `--views 0 500 1500 2500 --width 2048` to choose specific
zero-based camera indices in sorted COLMAP order. At most 16 cameras and
32 million pixels can be rendered together. A single pass reads the
original triangles for all requested views, with a bounded vertex cache,
face batches and one depth buffer per view. Storage speed and face order
affect runtime. No mesh-sized temporary files are needed for PNGs.

The terminal prints the path of `preview.png`. The images go to
`/data/3dgs_outputs/<scene>/nht/mesh_previews/<mesh-directory>/`.
Re-running updates the preview images. Set `--output` to keep separate
sets. The original PLY stays untouched. The supported input is a binary
little-endian triangle PLY in original COLMAP coordinates with XYZ, optional
normals and optional uchar RGB. Both preview modes compile small C++17
helpers on first use. Set `CXX=/usr/bin/g++` if needed.

### Interactive navigation on a smaller copy

Use the same environment with Warp and Open3D installed. Run one command
per terminal.

```bash
python -u scripts/view_large_mesh.py orange4f --serve --gpu 0 --port 8140
python -u scripts/view_large_mesh.py orange_office --serve --gpu 1 --port 8141
```

The first run streams the file to make a separate copy with up to
2,000,000 triangles. The temporary vertex map needs 4 bytes of disk space
per original vertex in the output filesystem. Use `--max-faces 5000000`
for more detail or `--proxy-only` to create just the copy. Subsequent
launches with the same source and triangle budget reuse that copy.

Open the private URL printed once the copy is ready. The default listener
binds to `0.0.0.0`. Use `--public-host HOST` to choose the advertised address.
The viewer only loads the copy, with one GPU ray tracing index at a time.
Select clay, color or normals and compare with a recorded photo at a
registered camera. Clustering may merge close surfaces, remove small
objects or introduce holes. Check questionable areas with full-detail PNGs
before attributing these effects to the reconstruction.

## Live GPU previews of saved models

Run `git pull --ff-only` once from the experiment branch. Then start one
viewer in each terminal. Each process renders new camera poses on its
selected GPU. It never trains, extracts meshes or writes to a run.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/live_preview.py orange4f --gpu 0 --port 8110
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/live_preview.py orange_office --gpu 1 --port 8111
```

Open the complete URL printed in the terminal. The link contains a fresh
access key for this process. Keep it private. The default listener binds
to `0.0.0.0` and serves plain HTTP. Use `--public-host HOST` to override
the printed address. For access over SSH, use `--bind 127.0.0.1` and forward
the selected port. A single port carries controls and RGB frames.

- Select a checkpoint in **A** and press **Compare** for a synchronized
  second render. Drag the divider. **GT photo** returns to the corresponding
  recorded camera. Moving away hides the photo.
- Drag to look around, right-drag to pan, scroll to move or use WASD.
  Q/E move down/up. Shift increases speed. R resets the pose.
  The timeline visits every registered image and shows the NHT split.
- The settings menu controls motion resolution, still resolution, lossless
  PNG, speed and GPU release. **Follow latest saved updates** advances the
  selected runs when new complete checkpoints appear. The viewer polls
  every 10 seconds. It cannot display unsaved training steps.
- Two models stay resident by default. With limited VRAM, use `--cache 1`
  for a single model and GT. Close the server with Ctrl+C.

### Existing baseline files

The viewer reads the Continuous or Planar camera manifest and searches the
scene directory under `/data/3dgs_outputs` for complete NHT or gsplat SH
checkpoints and binary Graphdeco `point_cloud/iteration_*/point_cloud.ply`
files. If the original images have moved, supply `--source /path/to/capture`.
Use `python scripts/live_preview.py orange4f --list` to inspect detection and
skipped runs without loading GPU tensors.

For a model outside the scene directory, append `--gs /path/to/3dgs-run`
or `--gut /path/to/3dgut-run`. A specific Gaussian PLY or compatible
gsplat SH checkpoint can also be supplied. A PLY stores Gaussian parameters
without the training rasterizer. Use `--gut` to explicitly identify a 3DGUT
export. The viewer uses the gsplat implementation and shared intrinsics.
External exposure tables and custom shaders are outside this preview.

For Graphdeco runs the viewer matches camera names and estimates a similarity
from `cameras.json`, checking positions and orientations before rendering.
The camera moves into the model's coordinate frame so its SH basis stays
unchanged. If metadata is absent, a known frame can be declared explicitly
with `--gs-frame colmap` or `--gut-frame colmap` for the original raw world,
or `nht` for the reference NHT normalization. Only use an override after
confirming the coordinate frame. Unaligned conversions can look plausible
while showing the wrong viewpoint.

Completed 120k NHT mesh exports with matching reports appear as clay
previews if present. They require the optional Warp and Open3D dependencies
from the mesh instructions below.

## Train matched 3DGS and 3DGUT controls

Use the existing `nht-a100` environment. From the experiment branch, run
`git pull --ff-only` once. Run these commands in separate terminals.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/run_rgb_controls.py orange4f --gpu 0 --gut-gpu 2
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/run_rgb_controls.py orange_office --gpu 1 --gut-gpu 3
```

Use the physical IDs of the GPUs allocated to you. Each process sees only
its selected device. Omit `--gut-gpu` for 3DGS alone or give it the same
ID as `--gpu` for sequential runs. For parallel runs the terminal displays
3DGS progress and prints a command to follow the 3DGUT log.

Both controls train from scratch using the Continuous geometry schedule
above, the same seed, native images, all COLMAP LiDAR rows and no plane losses.
The launcher uses the raw capture recorded by the Continuous run when available,
otherwise `/data/colmap_scenes/<scene>`. Use `--source` to specify the raw
capture on a different mount. Existing NHT weights are used only for video
export if the NHT clips are missing.

| Control | Projection and splatting | Color |
| --- | --- | --- |
| 3DGS | Standard gsplat EWA projection and 2D Gaussian evaluation | Spherical harmonics |
| 3DGUT | Unscented transform and 3D Gaussian evaluation | Spherical harmonics |

Both initialize the constant SH term from the COLMAP RGB values and higher
terms to zero. The degree rises from 0 to 3 every 1,000 updates, with learning
rates 0.0025 for the constant and 0.000125 for higher terms. The two controls
differ only in the renderer flags. Comparing 3DGUT against Continuous NHT
helps separate the effect of learned appearance from the choice of projection
and Gaussian evaluation. Adaptive updates can yield different final populations.

The launcher checks CUDA forward and backward at SH degrees 0 and 3 before
loading the scene. Outputs go under `/data/3dgs_outputs/<scene>/nht/` in
`3dgs_continuous/` and `3dgut_continuous/`. Each stores its own training log,
`probe.json`, checkpoints and renders. Compare `stats/val_step119999.json`
on all held-out views (443 for Orange4F, 398 for Orange Office).
Repeated launches reuse completed runs and preserve partial runs. Move a
partial directory aside before starting that control again.

### RGB comparisons at 120k

The default launch also exports 10 fps videos using FFmpeg and ffprobe.
It uses the original Continuous and `planar-moge_all` results in either
the moved or original output folders. The camera split, normalization,
frame count and timing are checked before combining panels. Recorded videos
include all registered poses. Novel videos use the shared seed-42 explore path,
offset 1.25 and angle 35 degrees, with one frame per registered image.

Under `nht/comparisons/120k_10fps/`, `plus_3dgs/` contains GT, 3DGS,
NHT and NHT + Planes. The optional `plus_3dgs_3dgut/` version inserts
3DGUT after 3DGS. Both novel versions omit GT. Original exports stay intact.

For training only, add `--skip-video`. To export later from the checkout
with `nht-a100` active, run the desired commands below. Replace `both` with
either scene name to process a single scene.

```bash
python -u scripts/nht_compare.py both --gpu 0 --controls 3dgs
python -u scripts/nht_compare.py both --gpu 0 --controls 3dgs 3dgut
```

## Compare the four 120k meshes

Run this setup once on the A100 host from the experiment branch.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
python -m pip install 'warp-lang==1.9.1' &&
(python -c 'import open3d' || python -m pip install 'open3d-cpu==0.19.0')
```

With `nht-a100` active, run each command in a separate terminal from the checkout.
Both commands use the same camera paths and frame rate as `scripts/nht_compare.py`.

```bash
python -u scripts/nht_mesh_compare.py orange4f --gpu 0
python -u scripts/nht_mesh_compare.py orange_office --gpu 1
```

| Scene | NHT | NHT + Planes | Frames per path |
| --- | --- | --- | ---: |
| Orange 4F | `continuous_retry1` | `planar-moge_all` | 3,539 |
| Orange Office | `continuous` | `planar-moge_all` | 3,180 |

The script looks in both the moved `nht` tree and the original
`3dgs_finetuning/a100_nht_native120k` tree. It never launches training.

- The default reuses paired exports from `meshes/update_120000/` if their
  reports agree on the extraction settings. These exports can include direct
  scan and surface-prior fusion. The report in each mesh directory records
  which inputs were used.
- When a compatible pair is missing, the script extracts the two meshes from
  checkpoint depths into each run's `meshes/rendered_depth/update_120000/`.
  It reuses completed depth-only meshes. Pass `--source rendered` for both
  scenes to isolate the learned geometry even when assisted meshes exist.
  Pass `--source existing` to forbid extraction.
- Depth-only extraction uses training views, alpha of at least 0.8, agreement
  with an independent training camera, and a depth discontinuity filter.
  The TSDF grid uses 0.02 source units per voxel, a maximum depth of 20
  source units and a maximum render side of 1,024 pixels. It adds no sensor
  or predicted depth during fusion. Both models retain their original
  LiDAR initialization and training supervision.

The headless renderer traces the original triangles with four subpixel rays,
matching camera intrinsics and lighting, and dark background on a miss.
The recorded video shows the source photo, NHT mesh and NHT + Planes mesh.
The novel video shows both meshes on the same seeded exploration path
(seed 42, offset scale 1.25, angle 35 degrees). Both are H.264 at 10 FPS,
medium preset and CRF 22.

Outputs go under
`/data/3dgs_outputs/<scene>/nht/comparisons/120k_10fps/meshes/`.
The two MP4s end in `_mesh_recorded.mp4` and `_mesh_novel.mp4`.
The `previews/` folder contains individual first-frame PNGs and the labeled
comparisons. Use `--preview-only` for the PNGs alone, `--path recorded` or
`--path novel` for one trajectory, and `--style normals` or `--style color`
for camera-space normals or fused vertex colors in a separate subfolder.
After changing input meshes, use `--out PATH` to keep exports separate.
