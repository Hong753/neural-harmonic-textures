# Mesh NHT on the Orange captures

This experimental trainer jointly optimizes a triangle mesh and learned surface textures. The mesh supplies first-hit depth and normals. Face-bound Gaussian disks supply the RGB image. Each disk follows the triangle as the mesh deforms. The existing Continuous, Planar and direct fusion pipelines are unchanged.

The design draws on [OMeGa](https://hao7un.github.io/papers/omega/index.html) for mesh-bound splats and [Neural Harmonic Textures](https://arxiv.org/abs/2604.01204) for per-intersection harmonic appearance. This is an independent implementation with its own renderer, decoder, loss weights and refinement rules. It starts from raw LiDAR and requires new training. Existing Continuous checkpoints cannot initialize this representation.

## WorldMirror 20 mm runs with surface repair

Run these commands from the repository root in the existing `nht-a100` environment, one terminal per process. Pass an available physical GPU as the third argument.

```bash
bash scripts/mesh_repair.sh train-v2 orange4f 0
bash scripts/mesh_repair.sh train-v2 orange_office 1
bash scripts/mesh_repair.sh view-v2 orange4f 2 8096
bash scripts/mesh_repair.sh view-v2 orange_office 3 8097
```

The viewer listens on `0.0.0.0`. Supply the public host as a fifth argument if the SSH-reported address is unreachable. Open the full private link printed at launch. Select **Follow latest saved updates** in Settings. The viewer can wait for the first complete checkpoint. Use a different port if one is occupied.

Under `/data/3dgs_outputs/<scene>/nht/`, `train-v2` starts at step zero in `mesh_nht_wm20_repair_v2_120k` with per-ray depth correction for oblique surfaces. It refuses to load or replace an existing v2 checkpoint. After an interruption, use `resume-v2` with the same scene and GPU to restore the latest v2 checkpoint. The original `train` and `view` actions still target `mesh_nht_wm20_repair120k`.

The launcher looks for the original fused PLY recorded in the repair or baseline config, falling back to `meshes/wm32_lidar_20mm/mesh.ply`. It copies only the untrained initial mesh and its metadata when available. The trainer verifies the source, settings and mesh checksum before reuse. It reads existing WorldMirror covis32 priors, complete plane masks where available and matching training maps. Missing maps are computed in the new run. The 20 mm fusion spacing can change during import to the 12M triangle budget.

To compare proposals for a recorded training camera, use its one-based viewer number and the v2 output path. For example, run `CUDA_VISIBLE_DEVICES=2 python scripts/check_tabletop.py orange4f 2 --run /data/3dgs_outputs/orange4f/nht/mesh_nht_wm20_repair_v2_120k`.

* During warmup the trainer collects geometric deficits from every sampled training camera. A high disk opacity or a low RGB error cannot veto a missing surface. A ray missing a measured foreground layer also counts when it hits a more distant triangle. These rays do not drag background triangles toward the missing object.
* Starting at update 7,400, every 400 updates through the refinement window, the trainer revisits up to 16 training cameras. It prioritizes unvisited cameras, larger observed gaps and diverse poses. It reprojects proposed triangles into later cameras in the batch to reduce duplicate surfaces. Patches require corroboration from local LiDAR or a separated training camera. Depth edges and free-space conflicts veto candidates. Coherent local scan surfaces may fill areas with missing WorldMirror predictions.
* Each round can add up to 65,536 patch triangles, subject to the 20M face and 30M disk limits. Patch insertion precedes splitting and cloning. Up to 10% of the face capacity and a matching disk allowance are reserved for later repairs, then released near the end. Compatible open edges can share vertices. High-error faces with long enough edges can bisect a shared edge together with its neighboring face. Thin or ambiguous regions can remain incomplete. Patches are not guaranteed to form a watertight surface.
* A soft opacity and depth penalty ramps up over four refinement intervals. RGB is still rendered by the neural disks. A triangle is never inserted solely because a disk has high opacity.
* The checkpoint at 6,000 shows warmup geometry. The first saved geometry after repair is 9,000. In `training.jsonl`, inspect `gap_faces`, `repair_views`, `contributing_views`, `seam_vertices`, `removed_faces` and `split_faces`. In repair mode each split parent produces two children.

Compare **NHT RGB** with **Surface support**. Magenta means opacity at least 0.5 without a triangle. Black marks other mesh misses. Amber and cyan mean opacity-weighted disk depth in front of or behind the first mesh hit by more than the larger of 3 cm or 2% of mesh depth. Compare **Mesh depth** with **Disk depth** at the same pose. Mixed layers can also cause a mismatch.

Compare `scan_gap_fraction` (lower is better) and `scan_within_3cm` (higher is better) at matching validation subsets alongside PSNR and `spill_fraction`. The former counts projected scan returns with no mesh hit or a mesh farther than the measurement by over 5 cm plus 3% of measured depth. These checks use the training scan projected into held-out cameras. They measure scan consistency, not independent geometric accuracy. Interim evaluation uses eight held-out cameras and final evaluation uses all held-out cameras.

## A100 launch (original baseline)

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
