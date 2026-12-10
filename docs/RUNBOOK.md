# Runbook

How to bring the demo up, what “working” looks like, what breaks, and what this repository is not.

## Bring it up

On Ubuntu 24.04 with ROS 2 Jazzy:

```bash
python3 scripts/download_assets.py
source /opt/ros/jazzy/setup.bash
cd /path/to/parent && mkdir -p ws/src && ln -s /path/to/ros2-perception-target ws/src/ros2_perception_target
cd ws
colcon build --packages-select ros2_perception_target
source install/setup.bash
ros2 launch ros2_perception_target perception_demo.launch.py
```

If this tree is already the colcon workspace’s only package, `colcon build` from the parent of `src/` is enough.

## Check

In another terminal, sourced the same overlay:

```bash
ros2 topic echo /perception/target --once
ros2 run tf2_ros tf2_echo base_link target
```

RViz fixed frame is `base_link`. You should see:

- an orange sphere on `/perception/target_marker`
- TF frames `base_link`, `camera_link`, `camera_optical_frame`, `target`, `ee_link`
- the debug image with a box on class **cup**

`ee_link` eases toward the target and back. That interpolation is scripted. No policy is loaded.

Latency table (10 trials) and detector precision/recall:

```bash
python3 scripts/evaluate.py
ros2 run ros2_perception_target measure_latency
```

`measure_latency` needs the launch file already running (`use_rviz:=false` is fine).

## What breaks

| Symptom | Likely cause |
| --- | --- |
| `YOLOv8n weights not found` | `python3 scripts/download_assets.py` was not run |
| `No images in ...` | same; samples are copied from the eval cups |
| Detector never loads | CPU PyTorch / Ultralytics missing (`pip install --user torch torchvision ultralytics` with the CPU wheel) |
| Target TF missing, debug image says `no cup` | frame has no cup, or score `< 0.35`. Replay is cup-only; eval includes negatives |
| `TF base_link <- camera_optical_frame` warn | launch file not used; static optical TF and URDF are required |
| RViz empty | `use_rviz:=false`, or `Fixed Frame` not `base_link` |
| Pose jumps in depth | depth is `0.10 m * fy / bbox_height`, not a depth camera |

## What this will not be shipped as

- Not a cell that was commissioned.
- Not a real arm. `ee_link` is a TF.
- Not a trained robot policy. Motion is a cosine interpolation.
- Not Isaac Sim, Gazebo, or MoveIt.
- Not a fine-tuned detector. Weights are official YOLOv8n, class **cup** only.
- Not a calibrated camera. Intrinsics are a 60° pinhole from image size.
- Not production software. One object class, replayed stills, CPU.

Do not point a recruiter at this repository as evidence of field robotics. It is evidence that a ROS 2 node can turn a detection into a point in the robot frame.

## Numbers from the machine that built this tree

10 December 2026, 17:45 Asia/Almaty, Ubuntu 24.04, ROS 2 Jazzy, Intel Xeon 4 cores, CPU only.

- Warm image → `/perception/target`: mean **31.5 ms** over 10 trials.
- YOLOv8n inference: mean **28.9 ms**.
- 30 stills, class cup, not fine-tuned: precision **1.00**, recall **0.87**.

See the README table. Re-run `measure_latency` and `scripts/evaluate.py` on your machine; do not copy these milliseconds onto a different CPU.
