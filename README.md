# Long-Sequence Streaming 3D Reconstruction with a Frozen Backbone

Covisibility window, revisit verification, and rotation correction.

Given a stream of images from a moving camera, the system estimates the camera path and a 3D point cloud frame by frame.
The large pretrained models stay frozen; the only trained part is a small rotation correction module (about 0.9 M parameters).

| | Before | Full system |
|---|---|---|
| KITTI odometry 00–10, ATE | 22.9 m | **7.58 m** |
| VBR campus (2 sequences), ATE | 54.0 m | **2.95 m** |
| Time per frame | | 97 ms |

"Before" is the starting point of this project: sliding window and scale fusion, no revisits.
ATE is the absolute trajectory error after Sim(3) alignment (lower is better).

![Reconstructed point clouds](assets/pointcloud.png)

## Background

Streaming methods predict one short window at a time and chain the results, so errors grow with the length of the sequence.
Methods built for long sequences usually retrain the backbone, which takes many GPUs.
This project keeps everything frozen instead and starts from a baseline that fixes the *scale* of each window by fusing two cues with a Kalman filter:
the scale carried over from the previous window, and a single-image metric depth of the current frame.
That scale fusion is the baseline, not a contribution of this project.

Two things were still open after the scale was fixed: there was no rule for which frames should go into the window, and the error was still large.

## Key finding

Before changing anything, the predicted rotation was replaced by the ground truth one part at a time (no revisits):

![Yaw diagnosis](assets/yaw_diagnosis.png)

Replacing only the yaw (left–right turning) lowers the error on KITTI from 22.9 m to 8.0 m and on VBR from 54.0 m to 7.2 m.
Without revisits, most of the error left after the scale fix is yaw.

## Method

![System overview](assets/pipeline.png)

Gray boxes are frozen pretrained models (VGGT-Ω, DA3-Metric), blue is the scale-fusion baseline and the pose graph, orange boxes are the three improvements of this project.
The upper part runs on every frame; the lower part runs once after the sequence ends.

### 1. Covisibility window

A sliding window holds nearly identical views when the camera moves slowly, so there is little parallax.
Here a past frame becomes a candidate whenever the camera has moved 2 m or turned 5°.
Only the latest 140 frames are considered. The overlap of a candidate is the share of the current view's 3D points that project inside the candidate image at a comparable depth (ratio below 2.5).
Candidates with an overlap of at least 30% go into the window (up to 8, nearest first), next to the previous frame and the current one.
The window then holds 6–7 older frames on average, instead of about 1 with the earlier keyframe-based window.

![Covisibility window](assets/window.png)

### 2. Revisit verification and voting

Revisits (coming back to a place seen before) are found by appearance matching first (SALAD descriptor of every keyframe, similarity above 0.65, at least 150 frames apart).
When appearance finds nothing, older keyframes near the estimated position are searched, within 10 m plus 3% of the distance travelled; this catches a road driven in the opposite direction.
The revisited frame is put into the window, so the backbone itself predicts its pose relative to the current frame.
About 98% of the appearance matches are correct. Only about 10% of the position matches are at the same place, but they often see the same scene, so they constrain rotation only (their translation uncertainty is enlarged 50 times).
A revisit whose frame demonstrably overlaps the current view (at least 30% of the current frame's points land in it and agree with its depth within 10%) is kept directly; the rest are decided by a rotation-only vote (graduated non-convexity).
The vote looks at rotation only because, once the trajectory has drifted by tens of metres, correct revisits would be rejected for their translation.
All kept edges are then solved in a pose graph with a Huber kernel.

![Revisits](assets/revisit.png)

### 3. Rotation correction module

A small causal module reads the backbone features of three frames (oldest window frame, previous, current) with cross attention, together with motion features, and outputs a yaw correction for every step.
The correction is limited to 20% of the predicted turn of that step. The backbone is not touched.
The loss compares the yaw error accumulated over 8, 32 and 128 steps and penalises unnecessary corrections.
Training takes about 6 minutes per fold on one GPU (AdamW, 3000 steps, batch 16, clips of 160 steps, learning rate 1e-3 with a one-cycle schedule, weight decay 0.05).

![Rotation correction](assets/refiner.png)

## Results

Datasets: KITTI odometry 00–10 (11 sequences, 0.4–5.1 km), VBR campus (2 sequences, 2.7–2.9 km), TartanAir (96 synthetic sequences, used only to train the rotation module).
The rotation module is cross-validated in two folds on KITTI, so every sequence is corrected by a model that never saw it. VBR is never used for training or tuning.

![Ablation](assets/ablation.png)

| Step | KITTI ATE (m) | VBR ATE (m) |
|---|---|---|
| Chain scale only | 37.1 | 61.0 |
| + metric observation, Kalman fusion (baseline) | 22.9 | 54.0 |
| + covisibility window, revisits, pose graph | 9.21 | 3.63 |
| + rotation correction (full system) | **7.58** | **2.95** |

Effect of each improvement:

| Improvement | Setting | Result |
|---|---|---|
| Covisibility window | KITTI, without revisits | 22.38 → 19.83 m (10 of 11 sequences improve) |
| Revisit check and voting | KITTI 09 | 29.30 → 6.60 m |
| | KITTI, mean of the 7 sequences with revisits | 12.04 → 8.79 m |
| | without the position fallback, VBR | 3.55 → 17.31 m (worse) |
| Rotation correction | KITTI, full system | 9.21 → 7.58 m (all three random seeds improve) |
| | point cloud Chamfer distance, KITTI | 2.35 → 1.92 m |

Window settings (ATE in m, without revisits, after the pose graph):

| | Earlier window | Overlap ≥ 30% | Overlap ≥ 40% | 30% + fall back to sliding window |
|---|---|---|---|---|
| KITTI | 22.38 | **19.83** | 20.52 | 19.88 |
| VBR | 53.47 | 55.20 | 56.03 | 55.64 |

Revisit sources (an edge is correct if the two frames are really within 15 m):

| Source | KITTI (7 sequences with revisits) | VBR (2 sequences) |
|---|---|---|
| Appearance matching | 1534 / 1570 (98%) | 3923 / 4023 (98%) |
| Position fallback | 347 / 3179 (11%) | 324 / 3116 (10%) |

Revisit handling (ATE in m, with revisits, no rotation correction):

| | Vote on all | No position fallback | Verified only | Keep verified, vote on the rest | Only revisits confirmed by ground truth (reference) |
|---|---|---|---|---|---|
| KITTI 09 | 29.30 | 29.30 | 6.64 | **6.60** | 6.62 |
| KITTI, mean of 7 sequences | 12.04 | 15.65 | 12.21 | **8.79** | 12.35 |
| VBR, mean of 2 sequences | 3.55 | 17.31 | 3.56 | 3.63 | 3.77 |

Rotation correction (ATE in m; "without revisits" is the online trajectory):

| Version | KITTI, without revisits | VBR, without revisits | KITTI, full system | VBR, full system |
|---|---|---|---|---|
| No correction | 20.35 | 55.68 | 9.21 | 3.63 |
| Cross attention, seed 0 (adopted) | 14.51 | 46.09 | 7.58 | 2.95 |
| Cross attention, seed 1 | 14.24 | 44.13 | 7.55 | 2.79 |
| Cross attention, seed 2 | 13.84 | 38.92 | 6.99 | 2.82 |
| Ground-truth yaw (upper limit) | 7.71 | 6.75 | — | — |

Revisits also correct heading drift, so the two overlap: the gain of the rotation correction on KITTI shrinks from about 29% without revisits to about 18% with them.
They are also complementary: the rotation correction acts on every frame as it arrives, so on sequences without revisits it is the only correction available.

![Per-sequence results](assets/per_sequence.png)

![Trajectories](assets/trajectories.png)

Depth and point cloud (evaluated on pixels with LiDAR depth, every 5th frame):

| | KITTI | VBR |
|---|---|---|
| Depth AbsRel, one scale per sequence (single window → fused over windows) | 0.077 → 0.073 | 0.108 → 0.106 |
| Depth AbsRel, one scale per frame (single window → fused) | 0.058 → 0.054 | 0.099 → 0.098 |
| Point cloud Chamfer (m), without → with rotation correction | 2.35 → 1.92 | 1.12 → 1.05 |
| Point cloud F-score at 1 m, without → with rotation correction | 0.553 → 0.590 | 0.610 → 0.632 |

The point cloud error is decided almost entirely by the trajectory; fusing the depth over windows does not change the Chamfer distance.

Directions that were tested and not adopted:

| Direction | Result |
|---|---|
| Learned uncertainty for the scale filter (a small GRU) | Fails on unseen handheld data |
| A different scale for each image region | Regions differ from the whole frame by only 1–2% |
| Overlap threshold 40% | Worse than 30% in every item |
| Fall back to a sliding window when older frames deviate | No difference on KITTI, much worse on VBR |
| Weighting the pose graph by overlap | No help |
| No position fallback | KITTI 12.0 → 15.7 m, VBR 3.6 → 17.3 m |

## Limitations

- Accuracy depends heavily on revisits: the online trajectory without them is still at 14.5 m on KITTI and 46.1 m on VBR (the yaw upper limit is 7.7 m and 6.8 m), and the highway sequence KITTI 01, which has no revisits, stays at 27.8 m.
- Revisit verification, voting and the pose graph run only after the sequence ends, so the poses output during streaming do not get these corrections.
- Revisits from the opposite direction rely on the position fallback (KITTI 08 stays at 12 m).
- The rotation module corrects yaw only, needs ground-truth trajectories for training, and has been tested on driving data only.
- Scale fusion removes the drift of the scale, not the fixed bias of the metric depth model (about 13–14% too small on KITTI).
- The numbers above were produced with the original research scripts. The files in `src/` are the same code reorganised and renamed; they have been checked for syntax and imports but not re-run end to end.
- Trained weights of the rotation module are not included.

## Code

```
src/
  run_streaming.py      streaming inference of one sequence (GPU): windows, scale cues, revisits, tokens, depth
  place_recognition.py  appearance descriptors for revisit detection (DINOv2 + SALAD)
  scale_fusion.py       Kalman scale fusion (baseline) and trajectory error
  pose_graph.py         causal trajectory and pose graph (gtsam)
  revisit.py            revisit verification and rotation vote
  rotation_common.py    rotation residuals, features, loss, cross-validation folds
  diagnose_rotation.py  the yaw diagnosis
  train_rotation.py     rotation correction module (training + per-step corrections for held-out sequences)
  eval_window.py        trajectory error without the rotation correction; window statistics
  eval_system.py        trajectory error of the full system, with and without the rotation correction
  eval_depth.py         depth and point-cloud evaluation
  export_cloud.py       coloured point cloud (.ply) and top-down picture
  prepare_vbr.py, prepare_depth.py   dataset preparation
scripts/run_all.sh      the whole pipeline with the settings used for the results
```

### Requirements

- Python 3.10+, PyTorch with CUDA (about 7.9 GB of GPU memory at 416 px, independent of the sequence length), and the packages in `requirements.txt`
- VGGT-Ω code and checkpoint (the multi-view backbone; pass its folder and checkpoint with `--omega_repo` / `--omega_ckpt`)
- Depth Anything 3 code (`--da3_repo`); the metric model `depth-anything/DA3METRIC-LARGE` is downloaded from Hugging Face
- VGGT-Long with its SALAD and DINOv2 weights in `<repo>/weights` (set `VGGT_LONG_ROOT`), used only for place recognition

These models and the datasets have their own licenses; none of them is redistributed here.

### Sequence layout

One folder per sequence:

```
<seq>/00000_rgb.jpg        image
<seq>/00000_cam.npz        camera_pose: 4x4 camera-to-world (ground truth, used for evaluation only)
<seq>/00000_depth          ground-truth depth (optional; format described by depth_meta.json)
<seq>/depth_meta.json      {"kind": "kitti_lidar" | "npy" | "tum16" | "ta2png", ...}
```

`prepare_vbr.py` converts VBR bags to this layout; `prepare_depth.py` attaches the depth files.

### Usage

```bash
# 1. streaming inference (GPU), one sequence
python src/run_streaming.py --seq data/kitti/00 --out cache/kitti/00.npz \
    --omega_repo repos/omega --omega_ckpt ckpt/vggt_omega.pt --da3_repo repos/da3 \
    --res 416 --window 10 --recent 1 --kf_store 30 \
    --map --map_dist 2.0 --map_deg 5 --map_cov 0.3 --map_range 140 \
    --loop --loop_pos --loop_pos_fallback \
    --tok --tok_ref --tok_grid 8 16 --depth

# 2. yaw diagnosis (CPU)
python src/diagnose_rotation.py "cache/kitti/*.npz"

# 3. rotation correction module (GPU; needs the kitti, vbr, tartanair_v2, tartanair_heldout caches)
python src/train_rotation.py --root cache --out rot --runs full:cross:0

# 4. full system (CPU)
python src/eval_system.py --root cache --rot_dir rot/full --out results/system.json --sets kitti vbr

# 5. depth, point cloud, export
python src/eval_depth.py cache results/depth.json --rot_dir rot/full kitti vbr
python src/export_cloud.py cache kitti 07 clouds --rot_dir rot/full
```

## References

- J. Wang et al., "VGGT: Visual Geometry Grounded Transformer," CVPR 2025.
- H. Lin et al., "Depth Anything 3: Recovering the Visual Space from Any Views," ICLR 2026.
- S. Izquierdo and J. Civera, "Optimal Transport Aggregation for Visual Place Recognition," CVPR 2024.
- F. Dellaert, "Factor Graphs and GTSAM: A Hands-on Introduction," 2012.
- H. Yang et al., "Graduated Non-Convexity for Robust Spatial Perception," IEEE RA-L, 2020.
- W. Wang et al., "TartanAir: A Dataset to Push the Limits of Visual SLAM," IROS 2020.
- A. Geiger et al., "Vision meets Robotics: The KITTI Dataset," IJRR 2013.
- L. Brizi et al., "VBR: A Vision Benchmark in Rome," ICRA 2024.
