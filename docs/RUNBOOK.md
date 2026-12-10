# Runbook

How to bring the pick cell up, what “working” looks like, what breaks, and what this repository is not.

## Bring it up

On Ubuntu 24.04 with ROS 2 Jazzy:

```bash
python3 scripts/download_assets.py
source /opt/ros/jazzy/setup.bash
cd /path/to/parent && mkdir -p ws/src && ln -s /path/to/ros2-perception-target ws/src/ros2_perception_target
cd ws
colcon build --symlink-install --packages-select ros2_perception_target
source install/setup.bash
ros2 launch ros2_perception_target perception_demo.launch.py
```

If this tree is already the colcon workspace’s only package, `colcon build` from the parent of `src/` is enough.

Headless: `use_rviz:=false`. Own JPEGs: `image_dir:=/path`. Other COCO class: `class_id:=39` (bottle). Copy-paste examples: [`EXAMPLES.md`](EXAMPLES.md).

## Check

In another terminal, sourced the same overlay:

```bash
ros2 topic echo /perception/target --once
ros2 topic echo /cell/state --once
ros2 run tf2_ros tf2_echo base_link target
python3 -m pytest /path/to/ros2-perception-target/test -q
```

RViz fixed frame is `base_link`. You should see:

- debug image with a box on class **cup**
- a 6-axis URDF over the table and a two-finger gripper
- green **PICK** sphere on the table, orange **PLACE** pad
- orange perception marker at the raw 3D estimate (z from the size prior, not the table)

The arm walks approach → grasp → lift → place. That path is joint-space cosine interpolation after closed-form IK. No policy is loaded.

Latency table (10 trials) and detector precision/recall:

```bash
python3 scripts/evaluate.py
ros2 run ros2_perception_target measure_latency
```

Pick-cycle times (launch must already be running):

```bash
ros2 run ros2_perception_target measure_cycles
```

`measure_latency` / `measure_cycles` need the launch file already running (`use_rviz:=false` is fine).

## What breaks

| Symptom | Likely cause |
| --- | --- |
| `YOLOv8n weights not found` | `python3 scripts/download_assets.py` was not run |
| `No images in ...` | same; samples are copied from the eval cups |
| Detector never loads | CPU PyTorch / Ultralytics missing (`pip install --user torch torchvision ultralytics` with the CPU wheel) |
| Target TF missing, debug image says `no cup` | frame has no cup, or score `< 0.35`. Replay is cup-only; eval includes negatives |
| `/cell/state` stays `HOME` | no `/perception/target`, or x,y outside `x_range`/`y_range` |
| `IK miss at pick=...` | target xy is outside the 2-link reach at `table_z` / approach height |
| `TF base_link <- camera_optical_frame` warn | launch file not used; static optical TF and URDF are required |
| RViz empty / arm is a stick at the origin | `use_rviz:=false`, Fixed Frame not `base_link`, or `/joint_states` not publishing (`pick_place` died) |
| Arm looks like a column through the camera post | stale RViz config; this package’s `rviz/pick_cell.rviz` looks from the +X/+Y side |
| Pose jumps in depth | depth is `0.10 m * fy / bbox_height`, not a depth camera |

## What this will not be shipped as

- Not a cell that was commissioned.
- Not a real arm. The 6-axis URDF is a visual stand-in; joints are interpolated in joint space.
- Not a trained robot policy. Motion is scripted. No MoveIt, no Isaac Sim, no RL.
- Not a fine-tuned detector. Weights are official YOLOv8n, class **cup** only unless you pass `class_id`.
- Not a calibrated camera. Intrinsics are a 60° pinhole from image size.
- Not production software. One object class, replayed stills, CPU.

Do not point a recruiter at this repository as evidence of field robotics. It is evidence that a ROS 2 node can turn a detection into a point in the robot frame and that a scripted IK loop can follow that point.

## Numbers from the machine that built this tree

10 December 2026, Ubuntu 24.04, ROS 2 Jazzy, Intel Xeon 4 cores, CPU only.

- Warm image → `/perception/target`: mean **31.5 ms** over 10 trials (17:45 Asia/Almaty).
- YOLOv8n inference: mean **28.9 ms**.
- 30 stills, class cup, not fine-tuned: precision **1.00**, recall **0.87**.
- Pick cycles, 13:12 UTC: **10 / 10**, mean **7800 ms**. See [`pick_cycles.json`](pick_cycles.json).

See the README tables. Re-run `measure_latency`, `measure_cycles`, and `scripts/evaluate.py` on your machine; do not copy these milliseconds onto a different CPU.
