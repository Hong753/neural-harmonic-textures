# Mesh NHT on the Orange captures

This experimental trainer jointly optimizes a triangle mesh and learned surface textures. The mesh supplies first-hit depth and normals. Face-bound Gaussian disks supply the RGB image. Each disk follows the triangle as the mesh deforms. The existing Continuous, Planar and direct fusion pipelines are unchanged.

The design draws on [OMeGa](https://hao7un.github.io/papers/omega/index.html) for mesh-bound splats and [Neural Harmonic Textures](https://arxiv.org/abs/2604.01204) for per-intersection harmonic appearance. This is an independent implementation with its own renderer, decoder, loss weights and refinement rules. It starts from raw LiDAR and requires new training. Existing Continuous checkpoints cannot initialize this representation.

## A100 launch

Use the fork's `experiment/orange4f-local` branch, existing `nht-a100` environment, CUDA PyTorch with Triton, SciPy, Pillow, tqdm, Open3D and torchmetrics. This path uses Triton kernels and a PyTorch decoder. It requires no gsplat or tiny-cuda-nn rebuild. The gsplat submodule supplies camera utilities. Set up the existing [WorldMirror environment](A100_ORANGE4F.md) once if the joint training priors still need inference.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
(python -c 'import open3d' || python -m pip install 'open3d-cpu==0.19.0') &&
python -c 'import torch, triton, torchmetrics, scipy, open3d; print(torch.__version__, triton.__version__)'
```

If the joint priors need inference and `nht-worldmirror` is absent, run `bash scripts/setup_nht_worldmirror.sh 0` from that shell first.

Run each scene in a separate terminal. The commands select one physical GPU and use its visible ordinal 0. For an existing scheduler allocation, retain its CUDA visibility and select a visible ordinal with `--gpu`.

### Orange4F on GPU 0

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
CUDA_VISIBLE_DEVICES=0 python -u scripts/train_disk_nht.py orange4f --prepare-missing --resume
```

### Orange Office on GPU 1

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
CUDA_VISIBLE_DEVICES=1 python -u scripts/train_disk_nht.py orange_office --prepare-missing --resume
```

* Each scene reads metric, undistorted pinhole COLMAP inputs from `/data/colmap_scenes/<scene>`. Orange4F falls back to `/data/gh_workspace/data/orange_4F_first_gs_input`. Use `--source` to override.
* The default prior directory is `/data/3dgs_outputs/<scene>/nht/priors/worldmirror_covis32`. With `--prepare-missing`, an absent manifest triggers resumable joint inference in `nht-worldmirror`. To use another completed export, replace that flag with `--joint /path/to/export`. Only training cameras are allowed in joint groups.
* The loader auto-discovers complete SAM3 and PixelwisePlanarity masks under `priors/planargs_all` and `priors/layout_all` in the current and legacy run trees. Logs name the actual mask sources. Without masks, planar loss is inactive. Specify `--plane-dir /path/to/planargs_all` to require an explicit mask directory.
* The default starts directly from `sparse/0/points3D.bin` or `sparse/points3D.bin`. No TSDF or giant intermediate mesh is required. Optional `--mesh /path/to/mesh.ply` streams a pre-existing binary COLMAP-world PLY through the bounded proxy builder and needs a C++17 compiler.
* Prior maps are prepared per camera on first use. Budget up to about 34 GB for the Orange4F training map cache at native RGB and 784 px joint priors, plus room for inputs, checkpoints, renders and meshes. Startup verifies a tiny forward and backward pass on the selected GPU. The first epoch also includes preprocessing.
* Repeat the same launch command after interruption. Resume validates the saved configuration and restores the topology, optimizer, random state and partial refinement evidence. After completion it reruns export and evaluation. Use a new `--output` when changing data or training settings.

## View the current checkpoint

Run after the pull, including while initialization is still in progress. Use one terminal per viewer. Each listens on `0.0.0.0` and prints its own tokenized URL. Keep that URL private. Change `--public-host` if the server address changes. The viewer can use another GPU to avoid competing with training.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
CUDA_VISIBLE_DEVICES=0 python scripts/view_disk_nht.py orange4f --port 8090 --public-host 211.172.247.108
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
CUDA_VISIBLE_DEVICES=1 python scripts/view_disk_nht.py orange_office --port 8091 --public-host 211.172.247.108
```

Choose NHT RGB and shaded mesh at the same pose to see whether image detail corresponds to real surfaces. Use mesh normals to inspect bending or discontinuities, and disk opacity to find gaps. The viewer reads atomic snapshots, with selection of the latest training snapshot and final model once available. For non-default runs, pass the same `--output` to training and viewing.

## Model and schedule

The initializer groups all scan returns into local grid centroids, estimates oriented normals, builds a tiled ball-pivoting mesh and rejects poorly supported faces. It starts with an 18 mm grid and coarsens to the initial budget. See `initial_mesh.json` for the actual pitch. The entire scan remains available for first-return depth supervision. The A100 defaults are experimental limits of 1.6M initial triangles, 4M total triangles and 8M disks. Adjust with `--init-faces`, `--max-faces`, `--max-disks` and `--voxel`. Thin geometry can be lost during coarsening. Peak VRAM, wall time and accuracy on these scenes require a real GPU run.

A disk has barycentric center logits, two tangent scales, an in-plane angle, opacity and a signed offset bounded to 4 mm. Each pixel ray intersects the disk plane. The renderer interpolates three learned eight-channel phase vectors at the hit, composites sine and cosine features, then decodes RGB from the resulting 16 channels, opacity and degree-two view encoding. Disk ordering is approximate by center depth. Footprints can extend outside triangles. Triangle supervision uses a separate exact first-hit depth test with differentiable intersections for the winning faces. Visibility changes and topology edits are discrete.

| Completed updates | Optimization |
|---|---|
| 1–7,000 | Hold vertices fixed while fitting disk parameters, phases and decoder |
| 7,001–96,000 | Train vertices with a 3,000-step learning-rate ramp and adapt topology every 400 updates after warmup |
| 96,001–108,000 | Continue joint optimization with topology fixed |
| 108,001–120,000 | Freeze vertices, disk placement, shape and opacity. Refine phases and decoder. Collect visible training colors for PLY vertices |

The objective combines L1 and DSSIM, robust LiDAR depth, confidence-filtered multiview depth and normals, fitted plane distance and normal alignment, opacity coverage, agreement of disk and mesh geometry, bounded offsets, edge deformation, vertex anchoring and crease-aware normal smoothing. The geometry targets use a 20 m cutoff. Joint evidence and per-face geometry error are independent of the RGB residual.

* Subdivide supported high-error faces at their centroids, preserving neighbor edges and remapping attached disks. Prune only after repeated free-space contradictions.
* Add local grid patches in gaps when scan or training-neighbor evidence agrees. Reject depth edges and front-surface conflicts. Added patches can remain disconnected. There is no watertightness guarantee.
* Add disks on reliable faces with high RGB residual or low coverage. Transport the affine phases and retain opacity in low-coverage regions. Keep at least one disk per surviving triangle. Unchanged optimizer rows keep their moments.

## Outputs and checks

Each run writes to `/data/3dgs_outputs/<scene>/nht/mesh_nht120k/` by default.

| Output | Meaning |
|---|---|
| `config.json`, `training.jsonl` | Input fingerprints, settings, optimization and refinement events. Training `scan3cm` counts scan pixels with mesh Z within 3 cm, including holes as misses |
| `initial_mesh.ply`, `mesh.ply`, `report.json` | Initial and final surfaces in original COLMAP coordinates. PLY vertex colors use visible training photos with a seed-color fallback. Neural view dependence requires the checkpoint |
| `checkpoint.pt`, `final.pt` | Rolling training state after 1,000 steps and each 3,000 steps, then a separate final snapshot before evaluation |
| `renders/<step>/` | Eight held-out examples showing GT, NHT, mesh normals and disk opacity, left to right |
| `stats/val_step119999.json` | Final mean PSNR, SSIM, VGG LPIPS, mesh pixel coverage and mean disk alpha on **all** held-out views |
| `stats/mesh_step119999.json` | Initial and final depth agreement with the same LiDAR scan projected into held-out cameras. This measures scan consistency. It is not independent ground truth |

The filename-sorted split holds out every eighth view from index 0. The defaults train on all remaining images at native resolution. Intermediate `val_subset` metrics cover only the eight rendered examples. Final LPIPS may need cached VGG weights. Use `--resume --no-lpips` if those are unavailable. New runs can set `--max-side` to limit RGB memory.

For a development check with pytest and the training dependencies installed, run

```bash
python -m pytest -q tests/test_disk*.py
```

On a CPU host, set `TRITON_INTERPRET=1` to exercise the kernel tests in the interpreter. Only small synthetic inputs use the dense CPU reference.
