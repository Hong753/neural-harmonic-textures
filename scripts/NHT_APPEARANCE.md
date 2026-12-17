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
CUDA_VISIBLE_DEVICES=7 python -u scripts/train_nht_appearance.py orange_office --resume --skip-3dgut
```

## Read the results

The initial render uses the view-independent SH coefficient. The four vertices of each Gaussian share the same initial RGB phase triplet, computed as `asin(0.9 * clamp(0.5 + C0 * SH_DC, 0, 1))`. After interpolation and sine encoding these channels composite as scaled RGB on black. The initial ReLU network approximates the inverse of the final sigmoid with a linear spline. The remaining phase channels start random and initially have no effect on RGB. Higher-order SH view dependence must be learned from photos.

The run saves the initial NHT checkpoint and validation images before optimization. To stop there, use `--steps 0 --output /data/3dgs_outputs/orange_office/nht/appearance_zero`. The default 5,000-update run uses native RGB, 0.9 L1 plus 0.1 D-SSIM, cosine learning-rate decay, a short decoder ramp, and EMA decoder weights for evaluation. One update uses one photo. The progress bar reports training PSNR for that photo.

| Output in the run directory | Contents |
| --- | --- |
| `probe.json` | Selected PLY, alignment, data signature and exact validation filenames |
| `metrics.json` | Mean and per-image PSNR, SSIM and mean alpha for each method and update |
| `3dgut_status.json` | Optional comparison status, retried filenames and diagnostic messages |
| `renders/view_*/` | Matched full-resolution PNGs for three sampled cameras |
| `ckpts/initial.pt` | Native unoptimized DC initialization |
| `ckpts/ckpt_{update-1}_rank0.pt` | Native snapshots after 250, 1,000, 3,000, 5,000 and the requested final update |

Validation reserves every eighth registered image in filename order. All methods use the same 16 evenly spaced validation images by default. Use `--eval-views 0` for every reserved image. The PLY alone cannot establish which photos its original trainer saw.

By default an invalid 3DGUT view is retried with separate SH evaluation and 8 × 8 tiles. If any retry still fails, the trainer omits the entire 3DGUT score and continues. Only use 3DGUT previews when the status is `ok`. Invalid 3DGS and NHT renders still stop the run with a filename and the failed check.

Compare `3dgs_sh` with `3dgut_sh` to assess changing the renderer with the same SH coefficients. Compare `3dgut_sh` with `nht_00000` and the later NHT results to assess appearance on the 3D ray evaluation path. The controls use gsplat, the registered intrinsics and a black background. They do not reproduce external per-image exposure tables or custom shaders. The 3DGS control reads the antialiasing flag from `cfg_args` when available.

## Inspect saved renders interactively

From the same checkout and environment, open the initial NHT model with the native viewer.

```bash
bash scripts/view.sh --gpu 3 --port 8114 \
  --ckpt /data/3dgs_outputs/orange_office/nht/appearance_3dgs/ckpts/initial.pt
```

For the existing Orange Office comparison viewer, keep the Continuous or Planar camera manifest in place. Supply the source PLY in its original frame. The following command uses the raw COLMAP frame when there is no Graphdeco camera file.

```bash
scene=/data/colmap_scenes/orange_office
frame=colmap
if [[ -f "$scene/cameras.json" ]]; then frame=auto; fi
python -u scripts/live_preview.py orange_office --gpu 3 --port 8113 \
  --gs "$scene" --gs-frame "$frame"
```

Choose the exact 3DGS iteration printed by the trainer and compare with **NHT · nht/appearance_3dgs**. The first numbered snapshot appears at update 250. **Follow latest saved updates** follows subsequent checkpoints. A standalone alternative after training is `bash scripts/view.sh --gpu 3 --port 8114 --latest-run /data/3dgs_outputs/orange_office/nht/appearance_3dgs`.
