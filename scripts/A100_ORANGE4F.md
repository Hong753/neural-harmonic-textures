# Orange4F on three 80 GB A100s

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
