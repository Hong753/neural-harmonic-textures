# OMeGa with LiDAR and Continuous NHT

This experiment starts a new mesh optimization using a finished Continuous run for appearance. It keeps the native RGB resolution, cameras and sorted filename split. Every eighth view starting at zero is reserved for validation. The inputs are the capture, its metric LiDAR in `sparse/0/points3D.bin` (also supports `sparse/points3D.bin`), and a full 120k Continuous checkpoint and its `probe.json`. No WorldMirror, MoGe, SAM, planar labels or prior depth maps are read.

## Run

Use the existing A100 environment with the fork's editable gsplat, tiny-cuda-nn, PyTorch with Triton, Open3D and SciPy. Run this in each shell, pulling once before starting the jobs.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures
```

Each command below runs in a separate shell. The two viewers can start before training. Each prints its own private URL with a random key. The viewer binds all interfaces and uses HTTP. Restrict access to trusted clients.

```bash
bash scripts/omega_lidar.sh train orange4f 0
bash scripts/omega_lidar.sh train orange_office 1
bash scripts/omega_lidar.sh view orange4f 2 8098 211.172.247.108
bash scripts/omega_lidar.sh view orange_office 3 8099 211.172.247.108
```

The positional GPU number selects the physical GPU via CUDA_VISIBLE_DEVICES. The capture defaults to `/data/colmap_scenes/<scene>`. Discovery prefers `continuous_retry1` on orange4f and `continuous` on orange_office, checking `nht/`, `nht/a100_nht_native120k/` and the old `3dgs_finetuning/a100_nht_native120k/`. Set `SOURCE`, `CONTINUOUS` (run directory or final rank-0 checkpoint), or `OUTPUT` before the command to override a path. Use the same OUTPUT for the viewer.

Use `resume` in place of `train` to recover the same experiment. Keep the same scan, camera files, training photos, schedule and limits. An existing OMeGa snapshot includes the shader, mesh, disks, optimizer, random generator state and refinement history, so the source Continuous checkpoint is only required on first initialization. Resuming final.pt repeats export and evaluation if these were interrupted.

## Method and differences

The [OMeGa paper](https://arxiv.org/abs/2509.24308) and [reference trainer](https://github.com/Hao7un/OMeGa/blob/d5f6d726ee92c9901b1708289dc590994e6c5df6/examples/simple_trainer_meshgs.py) motivate the triangle binding, optimization and refinement schedule. This is an independent adaptation using this fork's perspective-correct tangent disk renderer.

1. Build a tiled ball-pivot mesh from the raw scan. The requested minimum voxel pitch is 10 mm. The grid grows as needed to stay within the seed budget of 8M occupied cells and 16M triangles. Actual pitch and face count are printed and saved in `initial_mesh.json`. Keep ample CPU memory free for the neighbor graph.
2. Initialize one disk per triangle. Its center stays in barycentric coordinates on the face. Angle and anisotropic scales are learned in the tangent plane with scale tied to the inradius. The only way to move the supporting surface is through its mesh vertices.
3. Load the Continuous NHT decoder with EMA weights when available. Map the disk center and its two unit-sigma tangent anchors into the original training coordinates. Evaluate the tetrahedral phases from a nearby supported Gaussian at those three locations. Use its opacity and keep the original ray encoding. Unmatched disks start with random trainable phases and 0.01 opacity. This is an approximation because ray intersections, opacity coverage and the primitives have changed. Inspect `transfer.json` for the actual match fraction.
4. Use all original scan returns for supervision, including points removed by the seed grid. For each training pose, project the nearest return in camera Z and compare against the visible triangle. Mask large depth disagreements. Fit normals by local PCA and reject poorly constrained, grazing or mixed-depth observations. RGB uses 0.8 L1 and 0.2 × (1 − SSIM) on the disk renderer. The mesh uses robust depth, focal normal error, sampled interior Laplacian and adjacent-face consistency. RGB also updates the vertices through the bound disks. There is no independent free 3D Gaussian layer.
5. Scale the reference 30k schedule to 120k additional updates. Start with 4k updates of fixed mesh vertices, then allow motion with the Continuous large-scene rate multiplier of 1/50. Each vertex stays within 3 cm of its seed or interpolated reference. Normal supervision starts at 12k. Disk edits start at 2,400 and repeat every 400 through 59,600. Mesh rounds replace disk edits every 2k from 14k through 58k. Rank faces by vertex gradients along their normals, subdivide the top 2% where edges exceed 1 cm and transfer nearby phases. Split shared edges on incident faces together. Cap opacity at 0.1 every 12k during refinement. From 20k onward remove weak faces only with repeated scan conflicts and no supporting returns in the interval. Preserve at least one disk per surviving face.

The high-resolution limits are 24M total faces and 32M disks. These are upper bounds, and neither peak memory nor quality on the two captures has been measured. A fresh run can set `--init-faces`, `--max-faces`, `--max-disks` and `--voxel`. Use a separate OUTPUT for changed settings. Check free storage before launching both scenes. A single full Adam checkpoint can approach 20 GB at the maximum population. Atomic replacement temporarily keeps both versions.

## Inspect

Outputs stay under `/data/3dgs_outputs/<scene>/nht/omega_lidar_120k/`.

- Compare **Initial · Shaded mesh** and **Shaded mesh** at a camera with a tabletop. A surface absent from the initial mesh cannot be created by subdividing existing triangles. Check the depth and surface support modes as well as RGB.
- `initial.pt` is preserved at step zero. `checkpoint.pt` is replaced at 1,000 and every 3,000 updates. `final.pt` holds the finished neural appearance and mesh. The viewer reads complete snapshots and uses EMA decoder weights.
- `renders/` contains held-out photo, predicted RGB, mesh normals and opacity in that order. Eight fixed cameras are evaluated at initialization, 1k, 3k, 7k and every 12k. The final evaluation covers all held-out images.
- `stats/val_step119999.json` reports final PSNR, SSIM and VGG LPIPS by default. `stats/mesh_step119999.json` compares initial and final depth agreement including missing hits. Reprojected LiDAR measures fit to the input scan. Independent surface accuracy requires a separate reference.
- `mesh.ply` stores the optimized triangles in original COLMAP coordinates with training-photo vertex colors and seed fallback. The view-dependent NHT appearance lives in the checkpoint.
