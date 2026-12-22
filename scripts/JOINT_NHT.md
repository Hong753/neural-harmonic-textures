# Joint NHT and MILo from raw LiDAR

This 128,000-update experiment trains one scene per GPU. Each native LiDAR return in COLMAP `points3D.bin` initializes one Gaussian. The 48 appearance features, orientations and NHT decoder start from fresh initialization. The fused NHT renderer uses native camera resolution and the full training split. Every eighth sorted image, starting at zero, is held out. Old Continuous, planar and MILo snapshots are unnecessary for training.

## Launch

Use the existing `nht-a100` environment with the fork's CUDA gsplat build and TetGen. To install the CPU triangulator if missing, run `python -m pip install --no-deps --only-binary=:all: tetgenpy==0.2.0` in that environment. The trainer checks NHT feature, shader and geometry gradients, scan projection, depth fusion and surface gradients before preparing the scene.

Run each block in its own terminal. Change the GPU ordinals, viewer ports and public address for your host.

### Orange 4F

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
git pull --ff-only &&
bash scripts/joint_nht.sh train orange4f 4
```

### Orange Office

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/joint_nht.sh train orange_office 5
```

### Orange 4F viewer

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/joint_nht.sh view orange4f 6 8104
```

### Orange Office viewer

```bash
source /opt/anaconda3/etc/profile.d/conda.sh &&
conda activate nht-a100 &&
cd ~/neural-harmonic-textures &&
bash scripts/joint_nht.sh view orange_office 7 8105
```

The viewers bind to `0.0.0.0` and print keyed URLs. To specify the address shown in the link, append the server IP after the port. Use a trusted network and keep the URL private. You can start them during preparation. **Latest** follows complete snapshots. RGB, opacity and Gaussian depth are available from initialization. Shaded mesh, surface normals, mesh depth and support appear after the 45k build. **Compare** includes the 24k and 12k baselines when present.

## Schedule

| Completed updates at start | Next stage |
| --- | --- |
| 0 | Keep LiDAR centers fixed. Learn rotations, scales, opacity, NHT features and the shader. |
| 7,000 | Ramp center LR for 2k steps using the Continuous large-scene rate. Prune at 9k, then prune and split every 2k through 29k. |
| 30,000 | Stabilize Gaussian row IDs. Ramp in LiDAR depth, normals and layout constraints over 2k. Gaussian parameters keep learning. |
| 45,000 | Initialize a signed field using all training cameras. Ramp in joint MILo losses over 2k. Mesh and NHT share the same live Gaussian geometry. |
| 120,000 | Freeze geometry, opacity and the signed field. Optimize harmonic features and the decoder through 128k. |

There is no fixed RGB Gaussian cap or opacity regularizer. Each selected mesh Gaussian contributes eight box corners and its center. Up to 2M owners initialize the field. At 57k, 69k, 81k and 93k, 256 training cameras identify holes, depth discontinuities and surface errors. Verified layout gaps and rough patches receive additional priority. Each round can add up to 500k owners subject to visibility, depth support and memory, up to 4M owners overall. Newly selected boxes are fused over the full training split. The 36M-site upper bound is independent of the number of triangles. Delaunay connectivity is rebuilt every 4k joint updates, after growth and at geometry freeze.

## Layout supervision

This adaptation of PlanarGS uses SAM 3 labels, PixelwisePlanarity boundaries and connected planes fitted to the scan. It checks each accepted pixel against another training pose. **Only wall, floor and ceiling labels receive plane losses.** The other prompts help isolate windows, doors, screens and tables. A semantic mask can contain multiple fitted surfaces. Low-confidence interiors can receive reduced supervision. Conflicting foreground returns and nearer rendered geometry veto plane constraints. The loss supervises Gaussian and mesh point-to-plane distance, normal alignment and the signed field. Ordinary RGB, scan and mesh losses apply throughout the scene. No WorldMirror or MoGe depth maps are required.

The launcher looks for both full training-view mask exports under the scene's NHT and original `3dgs_finetuning/a100_nht_native120k/priors/planargs_all` trees. It verifies the split, prompt mapping and input photos. Set `PLANE_CACHE` to the directory containing `sam3/` and `pixelwise/` to select a specific pair. Missing default exports trigger mask preparation in the new run's `masks/` directory. That path requires access to the SAM 3 and PixelwisePlanarity models. Incompatible exports raise an error. Check `layout/manifest.json` for verified views and per-class pixel counts.

## Results and recovery

All new files live under `/data/3dgs_outputs/<scene>/nht/joint_milo_layout_128k`. Set `SOURCE` to override the raw capture. Set `OUTPUT` consistently for training and viewing to run an independent variant.

- `initial.pt`, rolling `checkpoint.pt` every 2k and at transitions, and `final.pt`. There is a recovery checkpoint at 44,999 before the expensive mesh build. Replace `train` with `resume` to continue from this run's latest complete snapshot. Preserve the capture and masks. Fresh launches refuse to overwrite a saved run.
- `training.jsonl` records losses, phase, Gaussian counts, visible faces, plane support and memory. `initial_mesh.json` records full counts after the first triangulation.
- `renders/` and `stats/` contain a fixed 16-view held-out sample at milestones and every 4k updates. Final `stats/val_step127999.json` evaluates all held-out cameras. PSNR, SSIM and VGG LPIPS measure the NHT image. LiDAR agreement measures consistency with the input scan. Run `python scripts/milo_report.py` to compare shared validation views across available MILo runs.
- `mesh.ply` uses original COLMAP coordinates and vertex colors from visible training photos. View-dependent neural appearance stays in `final.pt`.

An 80 GB A100 per trainer is the target. Full-scale memory and timing have not been verified. TetGen runs on the host, and large builds share a lock in the same checkout. Allow space for the initial snapshot, a rolling Adam checkpoint, its atomic replacement and the final mesh. If necessary, lower both `--pivot-gaussians` and `--max-pivot-gaussians` in a fresh output directory and repeat those settings on resume.

## Final trajectory videos

Use one terminal per scene in the server checkout with `nht-a100` activated. Choose a free GPU for each command. FFmpeg with libx264 and ffprobe must be on the path.

```bash
python -u scripts/render_joint_trajectories.py orange4f --gpu 4
python -u scripts/render_joint_trajectories.py orange_office --gpu 5
```

Each command reads only the joint run's completed 128k `final.pt` for the model. The exporter extracts the full MILo surface once and uses the viewer's clay shading. It verifies the camera files against the training hashes and passes identical camera poses and intrinsics to NHT and the mesh. All panels render at native camera resolution before downsampling to a maximum width of 1280 pixels each.

The default output directory is `/data/3dgs_outputs/<scene>/nht/joint_milo_layout_128k/trajectory_videos/`.

- `<scene>_recorded.mp4` shows GT, NHT and the shaded mesh across all registered photos, including held-out views. Add `--no-gt` for two panels.
- `<scene>_novel.mp4` shows NHT and the shaded mesh along the seeded explore tour, with the same frame count as the recorded path. The exporter uses the old Continuous camera transform from `probe.json` if present. Otherwise it generates a new path in centered metric coordinates using the same seed 42, offset multiplier 1.25 and 35° angle limit. Off-track paths can pass through obstacles.
- Each movie has a first-frame PNG and a JSON record. Videos use 10 fps, so Orange 4F runs for 353.9 seconds and Orange Office for 318 seconds. A completed movie is published after checking its dimensions, frame count and timing.

To export a single path, use `--path recorded` or `--path novel`. Rerunning skips completed matching movies. Use `--out` to keep a separate version, for example when changing `--panel-width` or `--crf`. A moved capture can be supplied with `--source`, and a different run directory with `--run`.
