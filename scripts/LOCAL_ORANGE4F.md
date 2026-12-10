# Orange4F on a 16 GB GPU

This workflow uses the existing CUDA 12.8 toolkit and a separate Anaconda
environment. It runs the pinned upstream NHT model and renderer, with 48
features, fused training, a 1,000,000-Gaussian cap, full-resolution images,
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

Training uses filename-sorted images, holding out indices 0, 8, 16, ... . This
differs from the earlier sharp stride-3 Orange4F suite. Comparing against that
suite requires matching its saved split and initialization in a subsequent
adapter. This initial run tests whether upstream NHT works well on the scene.

## Smoke test and full training

```bash
bash scripts/train_local_orange4f.sh smoke
```

The smoke test runs 700 steps, including the first MCMC population update and
held-out evaluation. It uses full resolution, 48 features and the same cap as
the full run. Its last save is `ckpt_699_rank0.pt`. A successful smoke test
does not guarantee final peak memory if the population has not reached its cap.

```bash
bash scripts/train_local_orange4f.sh train
```

The full run starts fresh for 30,000 steps, with evaluation and saves at
7k/15k/30k. It retains the upstream final 3,000-step color-only refinement.
The embedded viewer listens on port 8080: open http://localhost:8080 .
The upstream trainer keeps the viewer alive after training; Ctrl+C then exits
the viewer. Outputs and logs are outside the dataset:

```text
/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_1000000_smoke/
/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_1000000_train/
```

No existing run is overwritten. Use `RESULT_DIR=/new/path` for another attempt.
The upstream `--ckpt` option means evaluation, not optimizer-state resume.
Use `GPU=0`, `PORT=8080`, or `CAP_MAX=500000` as explicit environment overrides.
Reducing the cap changes the experiment; use the same value for smoke/train.

## Reopen the trained model

```bash
conda activate nht
cd ~/neural-harmonic-textures
source scripts/local_cuda128_env.sh
bash scripts/view.sh --gpu 0 --port 8080 \
  --ckpt /data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_1000000_train/ckpts/ckpt_29999_rank0.pt
```

The checkpoint contains the neural appearance model. Use the NHT viewer;
an ordinary Gaussian SH PLY viewer cannot display it faithfully.

Development validation covers shell syntax, launcher arguments and synthetic
scene checks. Actual compilation, the scene preflight and CUDA training must
run on the local PC.
