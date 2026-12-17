# Continuous NHT + MILo + LiDAR

This experiment refines the **native 120k Continuous** checkpoint. It reads the original camera poses, images and metric LiDAR returns in `sparse/0/points3D.bin`. OMeGa, planar runs and WorldMirror are independent. The output directory is `/data/3dgs_outputs/<scene>/nht/milo_lidar_12k`.

## Launch on the A100 server

Use the existing `nht-a100` environment and the fork's editable gsplat build. Run this setup once. The optional TetGen wheel accelerates CPU Delaunay triangulation. SciPy is the fallback and can use substantially more RAM and time at full resolution.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
python -m pip install --no-deps --only-binary=:all: tetgenpy==0.2.0
```

Choose free GPUs and ports. The GPU argument is the physical CUDA ordinal. Use one terminal for each command block. Both trainers need host memory for triangulation. Stagger initialization if RAM is tight.

### Orange 4F training

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/milo_lidar.sh train orange4f 4
```

### Orange Office training

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/milo_lidar.sh train orange_office 5
```

### Orange 4F viewer

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/milo_lidar.sh view orange4f 6 8100
```

### Orange Office viewer

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/milo_lidar.sh view orange_office 6 8101
```

Each viewer binds to `0.0.0.0` and prints a private URL. Append the server's reachable hostname or IP after the port to override detection. Use a trusted network and keep the key private. Both viewers may start before initialization finishes. **Latest** updates on complete snapshots. Use **Compare** to put **Shaded mesh** next to **NHT RGB** or the initial geometry. **Surface support** highlights opaque Gaussian regions without a mesh hit in magenta. Amber indicates the Gaussian depth lies in front of the mesh, which can flag a missing tabletop even when the wall behind it is intact.

## What changes

This is an independent adaptation of [MILo](https://arxiv.org/abs/2506.24096) for the native NHT renderer. See also the [authors' implementation](https://github.com/Anttwo/MILo).

- Retain all 3D Gaussians, their opacities, 48-channel features and the saved NHT decoder, preferring the EMA weights when present. Render RGB with the original fused gsplat kernels. Geometry can change the images even though appearance stays frozen.
- Select up to 600,000 Gaussians for the mesh. Spatial coverage of LiDAR-supported surfaces gets up to 75% of the slots. Sampling also uses opacity, size, local LiDAR normals and visibility estimated from 32 training poses. This set stays fixed.
- Attach eight box corners and a center to each selection for up to 5.4 million signed values. Initialize them by fusing projected LiDAR and Gaussian depth over **every training camera**. The nearest measured return has priority, and rendered depth receives a quarter weight where used. Fit normals from local LiDAR neighborhoods. No learned depth or normal prior is needed.
- Compute Delaunay tetrahedra on CPU. Extract the current zero surface with differentiable marching tetrahedra on GPU each update. Crossing signs can change connectivity. Long unsupported edges are rejected. The final face count depends on the field and the sampling density.
- Fit the signed field alone for 1,000 updates. Then optimize the field and selected Gaussian positions, scales and rotations through update 12,000. Center displacement is bounded to 2 cm. The losses combine NHT photometric error, mesh and Gaussian depth/normal agreement, robust scan constraints, and confidence-weighted occupancy and signed-distance terms. Rebuild tetrahedra every 2,000 updates and refresh the field from 256 training cameras at 4,000 and 8,000.
- Every eighth sorted camera is held out from the start. RGB metrics evaluate the neural Gaussian renderer. The mesh has separate geometry diagnostics. Agreement with the input scan measures consistency with training evidence, not independent reconstruction accuracy.

## Files and restart

- `fused_seed.pt` preserves the initial field and selected rows before triangulation. `initial_mesh.json` records the actual vertex and face counts. The first viewable checkpoint is `initial.pt`.
- `checkpoint.pt` is replaced atomically every 1,000 updates. `final.pt` stores the final neural scene. Allow space for several multi-GB snapshots and a temporary write per scene.
- `renders/000000/` and later step directories show the photo, NHT RGB, mesh normals and a red gap overlay from left to right. A gap is a missing mesh hit or a hit farther than the scan by more than 5 cm plus 3% of the measured depth.
- `stats/val_initial.json` and `stats/val_subset_step*.json` track the same 16 held-out cameras initially, after warmup and every 2,000 updates. `stats/val_step11999.json` covers all held-out views with PSNR, SSIM, VGG LPIPS, `mesh_scan.gap_fraction` and `gs_scan.gap_fraction`. Lower gap fractions mean fewer missing or recessed surfaces.
- `mesh.ply` is in the original COLMAP world. Vertex colors come from 256 training photos. Unseen vertices are gray. Use the viewer for view-dependent NHT appearance.
- After interruption use the same launch command with `resume` replacing `train`. It uses the latest complete snapshot or the fused seed. Before a seed exists, repeat `train`. Resuming a completed run repeats export and evaluation. Use a new `OUTPUT` to change the pivot budget or schedule. The trainer accepts `SOURCE` and `CONTINUOUS` overrides and forwards extra arguments such as `--pivot-gaussians 800000`. Set the same `OUTPUT` for the viewer.
