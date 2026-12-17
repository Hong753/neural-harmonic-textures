# Fit NHT appearance to a trained 3DGS

This standalone experiment reads a binary Graphdeco Gaussian PLY and the original RGB photos. The Gaussian count, ordering, means, log scales, quaternions and opacity logits stay fixed. The optimizer owns only the 48 features per Gaussian and the shared 128 × 3 decoder. It never runs a growth strategy, moves cameras or loads LiDAR, masks or depth priors.

## Run Orange Office

Use the existing `nht-a100` environment and the pinned gsplat build. Choose an available GPU.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git switch experiment/orange4f-local &&
git pull --ff-only &&
CUDA_VISIBLE_DEVICES=2 python -u scripts/train_nht_appearance.py orange_office
```

The default search picks the largest numeric iteration with a complete binary Gaussian header and payload under `/data/colmap_scenes/orange_office/point_cloud/iteration_*/point_cloud.ply`. Incomplete files are skipped. The loader checks the actual tensor values when it reads the selected file. Use `--iteration 12800` to require that exact iteration or `--ply /path/to/point_cloud.ply` for another model. An explicit selection never falls back.

The capture needs native images under `images/` and registered pinhole cameras in `sparse/0/{images,cameras}.bin` or `sparse/{images,cameras}.bin`. If Graphdeco's `cameras.json` is present, the trainer matches image names and camera poses and moves the cameras into the PLY frame. Otherwise it assumes the original COLMAP coordinates. Use `--colmap-frame` to bypass alignment only for a verified raw-frame export. Use `--check` for a read-only input check without CUDA. The actual run also tests the fused CUDA decoder and gradients before allocating the scene.

Results go to `/data/3dgs_outputs/orange_office/nht/appearance_3dgs`. Use `--output` for a separate trial. An interrupted run accepts the same command with `--resume`. It pins the original PLY even if a newer iteration appears, checks the data and settings, then continues from the latest saved Adam state. Interruptions before the first training snapshot restart from initialization. The single rolling `resume.pt` is removed after successful completion.

If a run stopped during the initial 3DGUT comparison, keep the existing directory. The following command skips that optional comparison and still evaluates the original 3DGS and NHT. The trainer prints the first RGB target path as it begins optimization.

```bash
CUDA_VISIBLE_DEVICES=7 python -u scripts/train_nht_appearance.py orange_office --resume --skip-3dgut --renderer auto
```

## Recover an empty first view

An empty NHT image at update zero means the appearance optimizer has no contributing Gaussians for that view. The one-splat CUDA check only tests a synthetic camera. The optional 3DGUT control and native NHT both use unscented transform (UT) projection, so disabling the control alone can leave NHT empty.

The default `--renderer auto` checks the first real validation camera against standard 3DGS before fitting. It tries the following modes in order, moving on if mean alpha is below 1% of the standard 3DGS value. It never selects by photo similarity. Pass a mode explicitly to require that renderer.

| Mode | How splats are selected | How opacity and texture are evaluated |
| --- | --- | --- |
| `native` | Native UT | Original fused NHT 3D ray evaluation |
| `ewa-bins` | Projected 3DGS ellipses | Same fused NHT 3D ray evaluation, with the world origin translated to the eye for numerical precision |
| `ewa` | Projected 3DGS ellipses | Standard 3DGS opacity and a spatial NHT texture evaluated under the linearized pinhole projection |

The last mode is a **3DGS visibility + NHT appearance experiment**. It uses the same 48 phases, tetrahedral interpolation, sine and cosine channels, view directions and shared decoder. A Triton kernel composites the features using 3DGS pixel weights. It checks the first alpha map against the 3DGS control with a maximum mean absolute error of 0.002. Use `--renderer native` for an experiment that requires the unmodified NHT renderer. Each run uses one mode throughout, including validation, optimizer resume and pinhole RGB/alpha in both repository viewers. A saved optimizer state requires its original mode.

Check `renderer.json` for first-view coverage. If native NHT fails, `ut_tile_entries` counts the Gaussian–tile pairs that survived projection. Zero means the native rasterizer had nothing to draw. A positive count with zero opacity points to the ray evaluation stage. `below_ut_scale_epsilon` counts splats in the whole cloud with an axis below the UT precision cutoff. No path inflates or optimizes the original scales. Empty training views stop before the optimizer step.

## Read the results

The initial render uses the view-independent SH coefficient. The four vertices of each Gaussian share the same initial RGB phase triplet, computed as `asin(0.9 * clamp(0.5 + C0 * SH_DC, 0, 1))`. After interpolation and sine encoding these channels composite as scaled RGB on black. The initial ReLU network approximates the inverse of the final sigmoid with a linear spline. The remaining phase channels start random and initially have no effect on RGB. Higher-order SH view dependence must be learned from photos.

The run saves the initial NHT checkpoint and validation images before optimization. To stop there, use `--steps 0 --output /data/3dgs_outputs/orange_office/nht/appearance_zero`. The default 5,000-update run uses native RGB, 0.9 L1 plus 0.1 D-SSIM, cosine learning-rate decay, a short decoder ramp, and EMA decoder weights for evaluation. One update uses one photo. The progress bar reports training PSNR for that photo.

| Output in the run directory | Contents |
| --- | --- |
| `probe.json` | Selected PLY, alignment, data signature and exact validation filenames |
| `renderer.json` | First camera, reference alpha, attempted renderers, coverage and selection |
| `metrics.json` | Mean and per-image PSNR, SSIM and mean alpha for each method and update |
| `3dgut_status.json` | Optional comparison status, retried filenames and diagnostic messages |
| `renders/view_*/` | Matched full-resolution PNGs for three sampled cameras |
| `ckpts/initial.pt` | Unoptimized DC initialization with the selected renderer |
| `ckpts/ckpt_{update-1}_rank0.pt` | Snapshots after 250, 1,000, 3,000, 5,000 and the requested final update |

Validation reserves every eighth registered image in filename order. All methods use the same 16 evenly spaced validation images by default. Use `--eval-views 0` for every reserved image. The PLY alone cannot establish which photos its original trainer saw.

By default an invalid 3DGUT view is retried with separate SH evaluation and 8 × 8 tiles. If any retry still fails, the trainer omits the entire 3DGUT score and continues. Only use 3DGUT previews when the status is `ok`. Invalid 3DGS and NHT renders still stop the run with a filename and the failed check.

Compare `3dgs_sh` with `3dgut_sh` to assess changing the renderer with the same SH coefficients. Use `3dgut_sh` as the closest control for `native` and `3dgs_sh` for `ewa`. The `ewa-bins` mode changes the candidate list, which can change coverage. Compare `nht_00000` with the later NHT results to measure the gain from fitting under one renderer. The controls use gsplat, the registered intrinsics and a black background. They do not reproduce external per-image exposure tables or custom shaders. The 3DGS control reads the antialiasing flag from `cfg_args` when available.

## Measure PSNR on all training photos

On a free GPU, run the read-only comparison from the same checkout and environment.

```bash
python -u scripts/probe_appearance_psnr.py orange_office --gpu 6
```

This scores the original PLY, the final checkpoint recorded in `appearance_3dgs/complete.json` and the independent Continuous NHT checkpoint. A separate `appearance_3dgs_30k` run is outside the search. Add `--check` to verify the input paths and split without rendering, or `--scratch-run RUN_DIR` to select a particular Continuous run.

Each model renders all 2,782 Orange Office training cameras at native resolution. The 398 validation photos are excluded. The probe compares floating-point RGB clamped to [0, 1] with the same decoded photo for all three models. It computes PSNR over all RGB samples in each image, then averages the per-image dB values. The original 3DGS training split is unknown, so the common split is defined by the NHT runs. These are scores for saved checkpoints, with EMA weights when present. The training progress bar scores a single view during optimization.

The terminal prints the means and differences from 3DGS. A versioned folder under `/data/3dgs_outputs/orange_office/nht/comparisons/train_psnr/` contains `summary.json` and `per_view.csv`. A missing photo, inconsistent split, empty render or nonfinite prediction stops the probe.

## Export the two comparison videos

Once the appearance fit has a numbered checkpoint, run this on a free A100 in the same environment.

```bash
python -u scripts/render_appearance_comparison.py orange_office --gpu 6
```

For the separate 30k fit, select its run directory and final update together. This repeats the same two camera paths in a new `transfer30000` output folder and preserves the 5k videos.

```bash
python -u scripts/render_appearance_comparison.py orange_office --gpu 6 \
  --transfer-run appearance_3dgs_30k --transfer-update 30000
```

`--transfer-run` accepts a run name under the scene's `nht` folder or an absolute directory. Its own manifest selects the source PLY and camera alignment. A missing run or incomplete requested checkpoint stops the export.

| Video | Upper left | Upper right | Lower left | Lower right |
| --- | --- | --- | --- | --- |
| `recorded.mp4` | Recorded RGB photo | Original 3DGS | NHT from 3DGS | NHT from scratch |
| `random.mp4` | Top-down map with camera heading and trail | Original 3DGS | NHT from 3DGS | NHT from scratch |

The exporter uses the exact PLY from the fit, the latest complete fitted appearance snapshot, and the latest complete independent Continuous NHT snapshot. Continuous starts from registered scene points. Each method receives the same camera pose and intrinsics after accounting for the saved coordinate transforms. All three renders use sensor resolution before downsampling to at most 1,280 pixels wide per panel.

The recorded path visits every registered photo in filename order, including training views. The random path uses the existing seeded exploration path with one frame per photo. The overhead map projects original Gaussian centers below camera height and marks the novel camera in amber. It is only for orientation. For three renders across on the random path, add `--random-layout row`. Both videos play at 10 fps, or 5 min 18 s each for 3,180 frames.

The command prints a versioned folder under `/data/3dgs_outputs/orange_office/nht/comparisons/appearance_3dgs/` with both MP4s, first-frame PNGs and `comparison.json`. It checks frame count, size, duration and frame rate before publishing each movie. Repeat the command with unchanged inputs to reuse finished movies.

Use `--check` to list inputs without CUDA, `--preview-only` to render just the PNGs, or `--path random` to export only that path. Override automatic selection with `--scratch-run RUN_DIR` or `--transfer-update 5000`. Use `--transfer-update 0` only to inspect the unoptimized initialization.

## Inspect saved renders interactively

Start the comparison viewer in a second terminal. Choose an available GPU. This example leaves GPU 7 for the trainer.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
python -u scripts/live_preview.py orange_office --appearance --gpu 6 --port 8113
```

Open the complete private link printed by the server. The viewer reads the camera transform and exact PLY from `nht/appearance_3dgs/probe.json`. It works independently of Continuous and Planar runs. Until the first checkpoint arrives it shows the source 3DGS and the recorded photo. It then puts the newest complete NHT checkpoint on the left and the source 3DGS on the right. It checks for new saves every ten seconds.

Drag the divider to inspect matching details. Choose **Initial** in B to compare the fitted appearance with update zero, or click **GT photo** for the original image. Drag the view and use WASD to explore. Press R to return to the recorded pose. Disable **Follow latest saved updates** under settings to keep A on a specific checkpoint.

From the same checkout and environment, open the initial NHT model with the viewer script below. Its Python patch uses the saved appearance renderer for pinhole RGB and alpha with the default viewer settings. Unpatched upstream viewers always use their own projection. Depth, normals and non-pinhole views still use the upstream path.

```bash
bash scripts/view.sh --gpu 3 --port 8114 \
  --ckpt /data/3dgs_outputs/orange_office/nht/appearance_3dgs/ckpts/initial.pt
```

After the first numbered checkpoint, use `bash scripts/view.sh --gpu 3 --port 8114 --latest-run /data/3dgs_outputs/orange_office/nht/appearance_3dgs` to open the latest snapshot in the standalone viewer.
