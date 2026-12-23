# Adaptive LiDAR refinement for joint NHT and MILo

This experiment trains from raw COLMAP `points3D.bin` for 128,000 updates. It keeps the [WorldMirror and plane setup](JOINT_WM.md) and adds samples to the tetrahedral field wherever reliable laser measurements expose mesh defects. A broad, opaque Gaussian can cover a tabletop even when the mesh has no triangles there. The structural Gaussian spawning test would give it no new splats. Promoting existing Gaussian centers also fails if there are no suitable centers left.

## Launch both scenes

Use separate terminals on the A100 server. Choose the GPU by changing the number after the scene. Run the first block through the pull before starting the others. The viewers print the complete keyed URL and can wait for the initial checkpoint. Keep the links private.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git switch experiment/orange4f-local &&
git pull --ff-only &&
bash scripts/joint_lidar.sh train orange4f 4
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/joint_lidar.sh train orange_office 5
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/joint_lidar.sh view orange4f 6 8108 211.172.247.108
```

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/joint_lidar.sh view orange_office 7 8109 211.172.247.108
```

The new directory is `/data/3dgs_outputs/<scene>/nht/joint_milo_lidar_pairs_128k`. Existing model weights are never used as initialization. Full training-view SAM 3, PixelwisePlanarity and WorldMirror priors can be reused. The launcher inherits the original source selection and the `SOURCE`, `PLANE_CACHE` and `WORLD_MIRROR_CACHE` overrides. Specify `LIDAR_RUN_DIR` for a separate repeat experiment in both train and view commands. The default ignores older `OUTPUT` and `WM_RUN_DIR` settings. To recover an interrupted new run, replace `train` with `resume` using the same settings.

## Training

| Completed updates | Action |
| --- | --- |
| 0–7k | Start one Gaussian per LiDAR point with fresh harmonic features and decoder. Keep centers fixed. |
| 7–15k | Ramp the center learning rate. Prune and split Gaussians. |
| 15–45k | Add LiDAR and structural constraints, including WorldMirror normals on verified walls, floors and ceilings. Retain the original plane Gaussian spawning passes. |
| 45k | Construct the first mesh using up to 2M Gaussian owners and fuse all training cameras. |
| 49, 53, 61, 65, 73, 77, 85, 89, 97, 101, 105, 109k | Add independent LiDAR pairs before scheduled grid rebuilds. The 12 interleaved sets cover the entire training split once if memory permits. |
| 57, 69, 81, 93k | Keep the existing structural Gaussian spawning and adaptive Gaussian owner growth up to 4M owners. |
| 120–128k | Freeze geometry, field and opacity. Refine appearance and evaluate all held-out cameras. |

## What is optimized

1. Project native LiDAR rows into training views with a nearest-depth test. Check for missing triangles, significant depth residuals, tilted faces or edges longer than 10 cm. Favor holes and fine detail. Reject occluded returns, unreliable PCA normals, grazing incidence, opposite viewing sides and the far side of depth edges. Require at least two defect votes with at least 1 cm of camera separation and agreement in at least 25% of eligible observations. These are multiple views of the same scan. The new check applies to measured furniture as well as the layout.
2. Suppress repeat proposals near installed measurements. Use 10 mm spacing near detail and 14 mm elsewhere. For a measured point x with camera-facing unit normal n, insert two fixed metric sites x ± εn. The one-sided offset ε is 3 mm near fine detail and 6 mm elsewhere. Their support radii are 18 mm and 35 mm respectively. No Gaussian, feature, opacity or appearance optimizer state is added by this pass.
3. For each pair learn one scalar b, initially zero. Set δ = 0.5 ε tanh(b) and signed values d± = (±ε − δ) / τ, with the same radius-based truncation band τ as the Gaussian field. The endpoints retain opposite signs. When connected by a Delaunay edge the zero crossing lies at x + δn. The bound on δ applies to that edge, not to the whole recovered mesh.
4. Rebuild Delaunay over the union of the Gaussian sites and the new sites. The two endpoints may belong to different cells. Search incident cells for tetrahedra containing x, reject slivers and long edges, and retain up to two valid cells per measurement. Recheck containment as Gaussian sites move. On a rotating batch of up to 16,384 links, barycentrically evaluate the signed field at x and compute its spatial gradient. Additional terms are 0.02 times smooth L1 on the field value, 0.01 times outward normal disagreement and 0.001 times mean tanh²(b). Direct terms train scalar values with site coordinates detached. Rendered mesh losses still train the shared Gaussian geometry.
5. Keep the original nine-site Gaussian field, its refreshes and Adam moments separate from the signed pairs. The number of sites is 9M + 2P for M selected Gaussians and P pairs. Up to 196,608 pairs per pass can add 4,718,592 sites across the run. The host RAM, GPU and index estimates can reduce growth. They cannot guarantee peak memory. Use `--lidar-pair-limit 65536` on a fresh training command to reduce this budget.

## Inspect results

Choose **Latest · Shaded mesh** after 45k. **Latest · LiDAR refinement** appears after the first successful insertion, at 49k or later. Green marks the latest batch and violet marks earlier measurements. These are the original measurement centers. **Surface support** shows opaque Gaussian regions missing mesh in magenta. **Plane activity** shows the separate structural splat pass. The previous WM final checkpoint is a comparison option when available.

```bash
for scene in orange4f orange_office; do
  run="/data/3dgs_outputs/$scene/nht/joint_milo_lidar_pairs_128k"
  echo "$scene"
  grep '"lidar_refinement"' "$run/training.jsonl" | tail -3
done
python scripts/milo_report.py
```

The mesh and neural model are saved as `mesh.ply` and `final.pt`. In `stats/val_step127999.json`, check RGB PSNR, `mesh_scan.gap_fraction`, `mesh_scan.within_3cm` and `mesh_scan.in_front_over_10cm` together. The new `mesh_gap_on_covered_gs.gap_fraction` measures missing or distant mesh hits specifically where Gaussian opacity is at least 0.65 and Gaussian depth is within 3 cm of LiDAR. A distant hit is more than 5 cm plus 3% of scan depth behind the return. These are consistency measures against the input scan projected into held-out poses. For interim comparisons use matching cameras from the 16-view validation files. The algorithm cannot supply measured support where the scan has no usable returns.

## Compare the two finished joint runs and 3DGS in one video

Run this in the A100 checkout. The two GPUs render separate scenes in parallel. Pass just one GPU ID to render them sequentially.

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
python -u scripts/compare_joint_trajectories.py both --gpus 4 5
```

The final file is `/data/3dgs_outputs/nht_comparisons/joint_128k/orange_comparison.mp4`. The four chapters follow the recorded and novel trajectories for Orange 4F, then the recorded and novel trajectories for Orange Office. At 10 fps the 13,438 frames last 22 minutes and 23.8 seconds. Each section also has a standalone MP4, a first-frame PNG and a JSON manifest. Each frame uses the same camera pose and intrinsics across all three columns. Every registered view is included in the recorded tour, including held-out photographs.

| Panel | Reference | No WM normals | WM normals + adaptive LiDAR |
| --- | --- | --- | --- |
| Upper | Original 3DGS RGB | NHT RGB | NHT RGB |
| Lower | Recorded GT or novel camera map | Shaded MILo | Shaded MILo |

The default comparison reads the 128k `final.pt` from each scene's `nht/joint_milo_layout_128k` and `nht/joint_milo_lidar_pairs_128k` directories. Both use LiDAR and layout normals. The second adds WorldMirror (WM) normal supervision, plane spawning, an earlier geometry schedule and adaptive LiDAR samples for the mesh. The difference between these columns measures the combined changes.

- The default skips `joint_milo_wm_spawn_128k` entirely. To add this intermediate column after it reaches 128k in both scenes, use `--include-wm-spawn`. This requires a valid final checkpoint for every selected run. The four-column export uses a separate `joint_128k_with_wm_spawn` output folder and 960 × 720 panels.
- Add `--check` to print the checkpoint choices and validate camera inputs without using GPU memory. The exporter looks for the latest complete trained Gaussian PLY in the source capture, then the saved appearance-transfer input, a unique legacy PLY with camera metadata, or the 120k Continuous 3DGS control. It prints the 3DGS path and update. Its SH coefficients stay in their training frame.
- To choose the baselines yourself, add `--gs /path/to/4f/point_cloud.ply /path/to/office/point_cloud.ply`. A run directory or SH checkpoint also works. Only specify `--gs-frame colmap` for baselines known to use the original raw COLMAP frame.
- Each GPU holds the selected NHT models, their extracted meshes and the 3DGS baseline. The tetrahedral grids are released after extraction. Use a free 80 GB A100 per scene. All panels render at camera resolution and are resized to fit 1280 × 960 without cropping in the three-column layout. The default MP4 is 3840 × 2160 at CRF 20.
- Run the same command again after an interruption. Completed matching sections are reused and the incomplete section starts over. Joining copies the encoded video streams without re-encoding. Choose a new `--out` directory for different settings. A single scene name in place of `both` produces just its two sections.
