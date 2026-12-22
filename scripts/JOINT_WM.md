# Fresh NHT and MILo with WorldMirror normals and LiDAR plane coverage

This variant of [joint training](JOINT_NHT.md) starts one Gaussian at every native LiDAR return in COLMAP `points3D.bin`. It initializes the harmonic features and decoder from scratch. Both scenes use native images and every training camera. Every eighth sorted image starting at index zero stays out of training, prior inference, mask generation, spawning and field fusion.

## Run on four GPUs

Use the existing CUDA build and TetGen in `nht-a100`. In each shell, run

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures
```

On branch `experiment/orange4f-local`, run `git pull --ff-only` once before launching. Run one command per terminal. Change the GPU, port or server address if needed.

```bash
bash scripts/joint_wm.sh train orange4f 4
bash scripts/joint_wm.sh train orange_office 5
bash scripts/joint_wm.sh view orange4f 6 8106 211.172.247.108
bash scripts/joint_wm.sh view orange_office 7 8107 211.172.247.108
```

The viewers bind to `0.0.0.0` and print a private URL with a random key. Use a trusted network. **Latest** follows complete snapshots. The viewer can wait during prior preparation. NHT, alpha and Gaussian depth appear after initialization. Mesh modes appear when the 45k build has finished. If present, the previous joint layout final checkpoint is available as a viewer comparison.

### Inspect undercoverage and births

The viewer reads existing WM runs. After updating the checkout, restart only the viewer processes and open their newly printed links. Click **Plane activity** or press **P** to toggle the overlay on panel A. The dropdown also offers **Undercovered planes** and **Spawn locations** separately. **Compare** lets you inspect any of these against the RGB or mesh from the same pose.

| Color | Interpretation |
| --- | --- |
| Red-orange | Eligible wall, floor or ceiling pixels with insufficient coverage in this checkpoint. The color gets stronger with the deficit score. |
| Yellow | Saved insertion positions from the last completed spawning check. The first check is at 18,000 updates. |
| Cyan | Earlier insertion positions. If the latest count cannot be verified, all saved births appear in cyan. |

The last check can add zero points. The legend reports scene-wide totals, while the dots show visible points at their original positions even if optimization subsequently moved them. The displayed gaps use the current coverage test before candidate sampling, proximity filtering and insertion limits. A successful insertion can close its own gap. Historical pre-insertion masks are unavailable in these snapshots.

For a direct comparison, choose a **Train** camera and reset the pose. The viewer uses the cached verified layout and the trainer's coverage rule at the original probe resolution. In **Free camera** and **Held out**, **Estimated gaps** reprojects up to three nearby training views. No red in an area beyond their coverage is inconclusive. LiDAR, Gaussian depth and the mesh when available suppress occluded sites.

### Inputs and outputs

- Outputs go to `/data/3dgs_outputs/<scene>/nht/joint_milo_wm_spawn_128k`. The wrapper ignores inherited `OUTPUT`. To run another experiment, set the same `WM_RUN_DIR` for training and viewing.
- The default raw capture is `/data/colmap_scenes/<scene>`, with the original Orange 4F path as a fallback. Override with `SOURCE`.
- The trainer reuses published WorldMirror groups in `/data/3dgs_outputs/<scene>/nht/priors/worldmirror_covis32` and the existing full SAM 3 and PixelwisePlanarity exports under `priors/planargs_all`. A missing default export triggers preparation using the existing separate inference environments. Use `WORLD_MIRROR_CACHE` or `PLANE_CACHE` for completed exports elsewhere.
- Legacy WorldMirror maps use their validity flags and local normal agreement. New exports can also provide native normal confidence. The trainer checks camera groups and calibration and uses no predicted depth or depth-confidence target. LiDAR supplies distances in metres.
- Replace `train` with `resume` for an interrupted run. Complete checkpoints retain optimizer state and the metric anchors of appended rows. Use the same inputs, masks, priors and model settings. A fresh trainer refuses to overwrite a previous run.

## What changes during the 128,000 updates

| Completed updates | Training behavior |
| --- | --- |
| 0–7k | Fix centers. Learn NHT appearance, rotations, scales and opacity. |
| 7k–15k | Ramp position updates over 2k steps. Prune at 9k, then prune and split at 11k and 13k. |
| 15k–45k | Ramp in LiDAR and structural supervision. Compare camera-facing normals from rendered Gaussian depth against verified WorldMirror directions. Check gaps at 18k, 24k, 30k, 36k and 42k. These interleaved checks visit the whole training split once. |
| 45k–120k | Build the MILo field from live Gaussians, then train appearance and geometry jointly. Apply the same normal targets to visible triangles. Check gaps again at 57k, 69k, 81k and 93k using up to 256 training poses per check, before adaptive mesh growth. |
| 120k–128k | Freeze geometry and opacity for appearance refinement. Evaluate on the full held-out split and export the mesh. |

Structural supervision uses walls, floors and ceilings. New Gaussians require two training cameras to agree on a connected LiDAR patch, class and normal direction. Across a wider scan gap, the patch must have measured support on opposite sides. Candidate rays require low Gaussian opacity or a rendered surface too far behind the plane. Foreground hits, boundaries, nearby live centers and duplicate proposals suppress insertion. Broad unobserved regions can remain open.

New centers come from analytic ray intersections with the metric plane. Thin disks lie along the plane and inherit nearby coplanar NHT features when available. Early passes allow at most 131,072 births each and later passes allow 65,536 each, subject to actual coverage and available memory. These are per-pass limits. There is no global cap on the number of RGB Gaussians.

The mesh starts with up to 2M owners and can grow to 4M. Up to a fifth of the initial selections and a third of each growth selection prioritize credible spawned rows. A local signed plane estimate with weight 0.10 can initialize missing field samples near the anchor. Conflicting observations veto that fill. Existing mesh rows and their optimizer state survive new births.

## Checking coverage

`layout/manifest.json` reports verified pixels per class, including additional gap support. The training log reports the number of new Gaussians per class at each check, including zero and any memory-related skip. Mesh rebuild events report how many spawned Gaussians own mesh pivots. For example, inspect Orange 4F with

```bash
grep -E '"plane_spawn"|"spawned_owners"' /data/3dgs_outputs/orange4f/nht/joint_milo_wm_spawn_128k/training.jsonl
```

In the viewer use the same camera pose to compare Gaussian opacity, RGB and shaded mesh. A filled RGB region may still lack mesh support. Check the held-out metrics alongside visual coverage. The new thresholds and budgets are experimental.
