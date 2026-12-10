# Orange4F on a 16 GB GPU

This workflow uses the existing CUDA 12.8 toolkit and a separate Anaconda
environment. It runs the pinned upstream NHT model and renderer, with 48
features, fused training, a 4,000,000-Gaussian cap, half-resolution images,
and the upstream MCMC strategy. It is the current release's practical
configuration, not a reproduction of the paper's higher-capacity 64-feature benchmark.

## Install

```bash
git clone --recursive --branch experiment/orange4f-local https://github.com/Hong753/neural-harmonic-textures.git
cd neural-harmonic-textures
conda create -n nht python=3.11 pip -y
conda activate nht
bash scripts/setup_local_cuda128.sh
```

The setup uses PyTorch 2.9.1 / torchvision 0.24.1 with cu128 wheels and your
existing nvcc. It neither installs a new CUDA toolkit nor modifies another
conda environment. The renderer stays at the recorded submodule revision;
tiny-cuda-nn, fused-ssim, and nerfview also have pinned Git revisions.
Compilation uses two jobs by default (`MAX_JOBS=4` can override this).

The setup applies a tracked compatibility patch in `scripts/patches/` so that
ordinary C++ files can include the renderer's camera header: it uses
`std::isfinite` on the host and retains CUDA's `::isfinite` in device code.
Applying the patch again is safe. The submodule commit stays pinned, with this
documented local source patch; model and rendering calculations are unchanged.

If dependencies installed successfully but the gsplat build failed, retry only
that extension in the existing `nht` environment:

```bash
git pull --ff-only
bash scripts/setup_local_cuda128.sh --gsplat-only
```

Do not run the upstream `setup.sh` for this workflow: it creates a different
environment and advances the renderer submodule. The local installer omits
the optional root AOV package and optional NCore/PPISP packages, avoiding the
root/submodule NumPy requirement conflict. RGB training and viewing still use
the released code.

## Check input

```bash
python scripts/check_local_scene.py --source /data/colmap_scenes/orange4f
```

Input must contain `images/` and a COLMAP `sparse/0/` or `sparse/` model,
including cameras, registered images and at least four valid `points3D` rows.
This first run expects undistorted PINHOLE/SIMPLE_PINHOLE cameras and matching
full-resolution images. The preflight changes no inputs.

The initial points come from COLMAP `points3D.bin` or `points3D.txt`; a separate
`input.ply` or LiDAR PLY is **not** loaded. The trainer samples initialization
down to the requested cap if necessary. If the checker reports missing or
placeholder points, stop and adapt the raw cloud before training.

Orange4F has 17,461,276 COLMAP points, so this configuration starts with four
million sampled Gaussians. The cap is explicit and preserves the upstream
MCMC policy. Image resizing reduces rendering memory, not Gaussian/Adam state
storage. Fitting this new configuration in 16 GB still needs local validation.

Training uses filename-sorted images, holding out indices 0, 8, 16, ... . This
differs from the earlier sharp stride-3 Orange4F suite. Comparing against that
suite requires matching its saved split and initialization in a subsequent
adapter. This initial run tests whether upstream NHT works well on the scene.

## Smoke test and full training

```bash
bash scripts/train_local_orange4f.sh smoke
```

The smoke test runs 700 steps, including the first MCMC population update and
held-out evaluation. It uses half resolution, 48 features and the same cap as
the full run. Its last save is `ckpt_699_rank0.pt`. Actual peak memory also
depends on the views and primitive footprints encountered during training.

```bash
CAP_MAX=4000000 DATA_FACTOR=2 bash scripts/train_local_orange4f.sh train
```

The full run starts fresh for 30,000 steps, with evaluation and saves at
7k/15k/30k. It retains the upstream final 3,000-step color-only refinement.
For the 2048x1536 Orange4F images, factor 2 produces 1024x768 inputs. The
launcher creates a reusable lossless PNG image cache outside the source scene,
with an overall resizing progress bar, and passes `--native_images_factor` to
the upstream loader. Original images, intrinsics and camera poses stay intact;
the loader scales the intrinsics for the resized images. Cache preparation is
resumable, and another run can reuse the completed cache.

The embedded viewer listens on port 8080: open http://localhost:8080 .
The upstream trainer keeps the viewer alive after training; Ctrl+C then exits
the viewer. Outputs and logs are outside the dataset:

```text
/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_4000000_factor2_smoke/
/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_4000000_factor2_train/
```

The earlier 1M/full-resolution smoke run remains at
`/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_1000000_smoke/`.
Its final checkpoint is `ckpts/ckpt_699_rank0.pt`; rendered GT/prediction pairs
are in `renders/`, JSON metrics in `stats/`, and console output in `training.log`.
The new full run has the same directory structure and final checkpoint
`ckpts/ckpt_29999_rank0.pt`.

No existing run is overwritten. Use `RESULT_DIR=/new/path` for another attempt.
The upstream `--ckpt` option means evaluation, not optimizer-state resume.
Use `GPU=0`, `PORT=8080`, `CAP_MAX=4000000`, or `DATA_FACTOR=2` as explicit
environment overrides. `DATA_CACHE=/path/to/cache` overrides the generated
dataset view. Changing the cap or resolution changes the experiment; use the
same values for a matched smoke/train pair. Reducing resolution alone does not
make uncapped MCMC growth fit in a finite GPU.

## Reopen the trained model

```bash
conda activate nht
cd ~/neural-harmonic-textures
source scripts/local_cuda128_env.sh
bash scripts/view.sh --gpu 0 --port 8080 \
  --ckpt /data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_4000000_factor2_train/ckpts/ckpt_29999_rank0.pt
```

The checkpoint contains the neural appearance model. Use the NHT viewer;
an ordinary Gaussian SH PLY viewer cannot display it faithfully.

Development validation covers shell syntax, launcher arguments and synthetic
scene checks. Actual compilation, the scene preflight and CUDA training must
run on the local PC.

## Diagnose a poor run before retraining

The first 4M/factor-2 run finished at PSNR 14.122, SSIM 0.6010 and LPIPS 0.709.
Its late relocation counts were around 98% of all primitives. In MCMCStrategy,
"relocated" means opacity <= 0.005 before relocation; the displayed total GS
count does not show how many primitives remain above that threshold.

Run these checks in the existing `nht` environment:

```bash
source scripts/local_cuda128_env.sh
python scripts/check_nht_cuda.py --output /tmp/nht_cuda_check.json
python scripts/diagnose_local_run.py --render
```

The first compares fused CUDA rendering and gradients with the unfused
rasterizer plus the installed tinycudann network on a small synthetic scene.
It reports numerical agreement; finite gradients alone do not establish
correctness. It also compares the training and inference forward paths.

The second summarizes the saved config, early/late relocation counts,
validation scores and opacity/scale distributions at each saved checkpoint.
With `--render`, it renders two training and two validation views from the
last checkpoint through both render paths and compares raw/EMA decoder
weights. Loading the COLMAP normalization can take time; it does not run KNN,
initialize a new cloud, allocate optimizer states or train. Omit `--render`
for the CPU-only report. Override `--run /path` for another experiment.
Reports and PNG comparisons go to a fresh `diagnostics_*` subdirectory under
the existing run. PNG panels are GT | fused EMA | unfused EMA | alpha.

One hypothesis is opacity decay before sufficient supervision: the default
opacity penalty applies to the entire cloud each step. An isolated Gaussian
with no image gradient crosses opacity 0.005 after about 383 Adam updates
under this run's settings, before the first relocation at step 600. Actual
image gradients can counteract this; the simulation does not establish the
cause of this run. Check renderer parity and saved-model coverage before
changing the training policy. The diagnostics do not change that policy.

### Bounded opacity ablation

The first report showed 92.92%, 96.00%, and 99.03% of primitives at/below
the relocation threshold at 7k/15k/30k. Fused/unfused render MAE was below
0.00019 on four sampled views; training/inference forward outputs matched
exactly. Both sampled training views were blurred, and alpha was near one.
Forward agreement does not verify backward gradients.

After reviewing `check_nht_cuda.py` gradient agreement, compare these two
fresh runs sequentially on the local GPU:

```bash
bash scripts/probe_local_training.sh baseline
```

```bash
bash scripts/probe_local_training.sh no-opacity-reg
```

They start directly from `SOURCE=/data/colmap_scenes/orange4f` with fresh
SfM initialization, a 4M cap, factor-2 RGB, upstream MCMC policy, and a
30k learning-rate schedule. They do not read a previous run's configuration
or checkpoint. Both stop after 3,000 updates via the trainer's
evaluation callback. Only the second changes the opacity penalty to zero.
This tests a hypothesis; it is not a claim that the final reconstruction is
fixed. Save/evaluation/viewer settings change equally in both variants.

Checkpoints are saved at 600/1500/3000. Final metrics use the same 16 evenly
spaced held-out views, with their filenames recorded in `probe.json`. These
subset metrics are not directly comparable to the original 443-view mean.
The initial/final `probe.json` also records opacity survival and counts below
the rasterizer's 1/255 cutoff. Output names begin
`nht_fused48_4000000_factor2_probe_baseline_3000` or the corresponding
`no-opacity-reg` variant under `/data/3dgs_outputs/orange4f/3dgs_finetuning/`.
The progress bar retains the 30k total and stops at 10% by design. As upstream,
the last checkpoint is saved just before update 3,000; final evaluation and
health statistics are measured just after that update.
Existing outputs are never overwritten. `SOURCE`, `DATA_FACTOR`, `CAP_MAX`,
`DATA_CACHE`, `STOP_STEP`, `EVAL_VIEWS`, `RESULT_DIR`, and `GPU` are optional overrides.

The launcher validates the raw scene's `images/` and COLMAP model files
before GPU initialization or run-directory creation. For factor 2 it builds
or validates lossless resized inputs in `/data/nht_cache/orange4f/factor2`.
The COLMAP link in this cache points directly to the raw scene; the image
cache is a derived input and is independent of all previous training outputs.
Missing cache files/links are regenerated from the raw source. A missing raw
scene fails with its source path, rather than falling back to another run.

No renderer rebuild is needed. The upstream training implementation is used
directly; checkpoint resume is not used, and its saved files still do not
contain optimizer states for resuming the probe as a full run.

### Fewer training images, same reconstruction and held-out split

The CUDA gradient probe on the RTX 4080 SUPER showed close agreement for
geometry, opacity and MLP gradients. Feature-gradient relative L2 differed by
4.6%, with cosine 0.99895 and maximum absolute difference 3.45e-8, consistent
with half-precision quantization in the reference path. This is evidence
against a major fused-path error in that synthetic test, not proof that all
shared renderer operations or training behavior are correct.

Test fewer images independently of changing opacity regularization:

```bash
SOURCE=/data/colmap_scenes/orange4f TRAIN_VIEWS=300 bash scripts/probe_local_training.sh baseline
```

This selects 300 evenly spaced views from the original filename-ordered
training split. It retains the complete COLMAP model, original normalization,
initial 4M Gaussian cloud, opacity penalty, MCMC settings, factor-2 images,
and original held-out split. No source images or poses are removed or
re-estimated. Selection happens after model initialization and is recorded
in `training_subset.json`. Even spacing spreads views through the capture;
it does not guarantee visibility of every surface.

At 3,000 updates this is 10 passes over 300 images, versus about 0.97 passes
over all 3,096. The full 30k schedule would give 100 versus 9.69 passes, but
each Gaussian can be supervised by several overlapping images. More passes
per image alone do not establish that opacity collapse is solved.

Compare with `bash scripts/probe_local_training.sh baseline` for the matching
3k full-view control. Both evaluate the same 16 original held-out views.
`no-opacity-reg` remains a separate experiment; keep `baseline` when testing
only the number of images. Output for the default subset probe is:

```text
/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_4000000_factor2_probe_baseline_3000_views300/
```

Inspect `probe.json`, `stats/val_step2999.json` and `renders/` for opacity
survival and held-out quality. `TRAIN_VIEWS=0` retains the original full set.

### Full schedule with the opacity penalty disabled

At 3k updates on 300 training images, disabling the opacity penalty raised
PSNR from 13.000 to 16.664 dB on the same 16 held-out views. Run the full
schedule from a fresh SfM initialization with

```bash
SOURCE=/data/colmap_scenes/orange4f TRAIN_VIEWS=300 DATA_FACTOR=2 CAP_MAX=4000000 \
STOP_STEP=30000 bash scripts/probe_local_training.sh no-opacity-reg
```

The full schedule saves checkpoints at 3k, 7k, 15k and 30k. At each step
`stats/train_sample_step*.json` and `stats/val_subset_step*.json` measure
the same 16 training and 16 held-out views, respectively. At 30k,
`stats/val_step29999.json` reports all 443 held-out views. The final
subset score comes from those same per-image results. The selected filenames
are recorded in `probe.json`, and the GT/prediction pairs are in `renders/`.

### Gaussian capacity, LiDAR centers and the Orange4F position schedule

`INIT_CAP` limits sampling for initialization. `CAP_MAX` sets the upstream
MCMC growth ceiling. To isolate growth from initialization, reuse the 4M
starting sample in the previous 300-view probe and allow growth to 8M:

```bash
SOURCE=/data/colmap_scenes/orange4f TRAIN_VIEWS=300 DATA_FACTOR=2 \
INIT_CAP=4000000 CAP_MAX=8000000 STOP_STEP=3000 \
bash scripts/probe_local_training.sh no-opacity-reg
```

Compare the 16 held-out views to the 4M run's 16.664 dB at 3k. With this
initial count, the upstream growth rule reaches 8M at trainer step 2,000
when centers are free. Peak GPU memory at 8M depends on the projected sizes
and the temporary allocations during growth.

For an external **raw LiDAR point PLY aligned to the original COLMAP world
frame**, set `LIDAR_PLY` to its path. The loader uses XYZ, applies the same
normalization as the cameras and records provenance in `probe.json`.
With `LIDAR_PLY` unset, the initializer uses the scene's COLMAP `points3D`
as before. A cloud already imported into that model can use this route.
For the earlier stride-3 suite, check `cloud.original` and `cloud.cached`
in its `suite.json` to identify the source on the local machine.

The two commands below assume `LIDAR_PLY` has been exported to the verified
aligned PLY, or that the COLMAP points themselves are the intended anchors.
Both initialize from the raw scene and use the same 4M point limit and 300
training views. A 30k schedule reaches the release and ramp phases.

```bash
SOURCE=/data/colmap_scenes/orange4f TRAIN_VIEWS=300 DATA_FACTOR=2 \
INIT_CAP=4000000 CAP_MAX=4000000 STOP_STEP=30000 \
POSITION_POLICY=fixed SCENE_PROFILE=large50 bash scripts/probe_local_training.sh no-opacity-reg
```

```bash
SOURCE=/data/colmap_scenes/orange4f TRAIN_VIEWS=300 DATA_FACTOR=2 \
INIT_CAP=4000000 CAP_MAX=4000000 STOP_STEP=30000 \
POSITION_POLICY=warmup SCENE_PROFILE=large50 bash scripts/probe_local_training.sh no-opacity-reg
```

* `fixed` holds every XYZ and disables MCMC relocation, growth and position
  noise for the entire run. Scale, rotation, opacity and appearance follow the
  NHT training schedule.
* `warmup` holds the same variables through update 7,000. Center updates
  7,001–9,000 ramp linearly to the configured peak. MCMC restarts its
  refinement clock at release, with the first scheduled relocation/growth at
  trainer step 7,600. After release, relocation can move an entire Gaussian to
  another parent. The reduced center LR controls the Adam and noise step sizes.
  NHT's final color phase freezes geometry from trainer step 27,000.
* `large50` uses the earlier Orange4F position multiplier of 0.02. Peak XYZ LR
  is `3.2e-6 × NHT scene_scale`. In warmup mode the exponential decay starts
  at the end of the ramp. `POSITION_POLICY=free SCENE_PROFILE=large50` tests
  this smaller position LR immediately, including with standard COLMAP
  initialization. `large100` adapts the separate old 100k preset's two LRs
  to this 30k schedule: XYZ multiplier 0.01, scale LR 0.001.

These experiments use the original NHT fused RGB renderer and MCMC strategy.
They use RGB supervision with LiDAR as initialization or fixed centers.
Native 3DGS cloning, opacity resets, occlusion losses and LiDAR depth supervision
are separate from the positional schedule. CPU tests cover the schedule and
LiDAR coordinate conversion. Alignment of an external scan and GPU memory
at a higher cap must be measured on the training machine.

### Fixed LiDAR at up to 20M points on Jarvis

```bash
conda activate nht &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
bash scripts/train_fixed_lidar20m.sh
```

The launcher reads `/data/colmap_scenes/orange4f`. If the prior indexed-LiDAR
manifest exists, it checks candidate PLY files against its SHA-256. Without a
manifest it accepts a lone scene `input.ply` by convention. To select a known
aligned scan explicitly, set `LIDAR_PLY` to its absolute path. The PLY must
use the same world coordinates as the raw COLMAP cameras. The training log
reports the selected input and the actual number of anchors.

Both caps are 20,000,000. Every input vertex is used up to that limit. Larger
clouds are sampled once without replacement. Centers stay fixed for all
30,000 updates. Fixed mode disables relocation, growth and position noise. Rotation,
scale, opacity and appearance follow the no-opacity-penalty NHT schedule.
The large50 position rate has no effect while XYZ is frozen. The run uses
the same 300 training views at factor 2, evaluates the matched 16-view subset
at 3k, 7k and 15k, and evaluates the entire held-out split at 30k.

The fused CUDA renderer trains all 48 features per Gaussian. The launcher
runs dense FP32 Adam for those features on CPU. At 20M points, host feature
weights and the two Adam moments occupy 10.73 GiB of system RAM, in addition
to scene data, checkpoints and temporary storage. This transfers a full
feature gradient and updated weights each step. Throughput and GPU memory
depend on the machine and on the visible geometry.

The default output is
`/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fixed_lidar20m_factor2_views300`.
`probe.json` records the PLY, count and fixed-position schedule. Checkpoints
are under `ckpts/`, validation metrics under `stats/`, and rendered
comparisons under `renders/`.
