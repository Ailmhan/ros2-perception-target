# ros2-perception-target

ROS 2 **Jazzy** vision-guided pick cell: detector → pose in the robot frame → **classical pick policy**.

A node runs **off-the-shelf YOLOv8n** on a replayed camera stream, keeps only **cup**, estimates a 3D point with a pinhole model, and publishes that point as **TF `target`** in **`base_link`**. `PickPolicy` (`observe` / `act`) snaps z to the table plane, gates the workspace, retries IK with XY jitter, interpolates joints, and can abort to home. Same interface a learned policy would have. **No weights. No RL.** Details: [`docs/POLICY.md`](docs/POLICY.md).

Author: **Alimhan Nurekenov** (Astana).

![RViz: 6-axis tabletop arm, green PICK, orange PLACE, cup box on the debug image](docs/pick-cell.jpg)

## One-screen loop

```
JPEG replay  →  YOLOv8n (cup)  →  PoseStamped /perception/target in base_link
                                         ↓
                              snap z to the table plane
                                         ↓
                         PickPolicy: workspace gate + IK (+ jitter) + abort
                                         ↓
                 approach → grasp → lift → place → home
```

Live topics: `/camera/image_raw`, `/perception/debug_image`, `/perception/target`, `/joint_states`, `/cell/state`, `/cell/cycle_ms`, `/diagnostics`. Abort: `ros2 service call /cell/abort std_srvs/srv/Trigger`.

Copy-paste: [`docs/EXAMPLES.md`](docs/EXAMPLES.md). Failure modes: [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## What this is not

- Not a real arm. The URDF is a visual stand-in. There is no controller, no force, no commissioned cell.
- Not a **trained** robot policy. `PickPolicy` is an FSM + IK (`docs/POLICY.md`). There is no PPO, no BC, no checkpoint.
- Not Isaac Sim, Gazebo, or MoveIt.
- Not a fine-tuned detector. Weights are official Ultralytics **YOLOv8n** (`yolov8n.pt`, COCO). Runtime class filter: **cup** (index 41).
- Not a depth camera and not a calibrated lens. Depth is `0.10 m × fy / bbox_height` (assumed mug height). Intrinsics are a 60° pinhole from image size.
- Not field commissioning. Do not cite this as proof you have shipped a cell.

## Graph

```
image_replay  →  /camera/image_raw + /camera/camera_info
detector      →  /perception/detections  (vision_msgs/Detection2DArray, cup only)
              →  /perception/debug_image
target_tf     →  /perception/target      (geometry_msgs/PoseStamped, frame base_link)
              →  /perception/target_marker
              →  TF base_link → target
pick_place    →  PickPolicy.act()        (classical; not learned)
              →  /joint_states           (6-axis + gripper)
              →  /cell/state  /cell/cycle_ms  /cell/abort  /diagnostics
              →  /cell/pick_marker (green)  /cell/place_marker (orange)
```

Fixed frames from the URDF / static publisher: `world` → `base_link`, `camera_link` → `camera_optical_frame`. Camera extrinsics are unchanged from the first demo so cup projections land on the table.

## How to run (Ubuntu 24.04, ROS 2 Jazzy)

```bash
# 1. ROS 2 Jazzy: https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html
# 2. Detector (CPU PyTorch)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Weights + 30 eval stills + replay folder
python3 scripts/download_assets.py

# 4. Build
mkdir -p ~/ros2_ws/src
ln -s "$PWD" ~/ros2_ws/src/ros2_perception_target
source /opt/ros/jazzy/setup.bash
cd ~/ros2_ws
colcon build --symlink-install --packages-select ros2_perception_target
source install/setup.bash

# 5. RViz pick cell
ros2 launch ros2_perception_target perception_demo.launch.py
```

Headless:

```bash
ros2 launch ros2_perception_target perception_demo.launch.py use_rviz:=false
```

Check:

```bash
ros2 topic echo /perception/target --once
ros2 topic echo /cell/state --once
python3 -m pytest test -q
```

## Measurements (this machine)

Recorded **10 December 2026** on the machine that built this repo. Ubuntu 24.04.5 LTS, ROS 2 Jazzy, Intel Xeon 4 cores, no GPU. Detector: YOLOv8n, Ultralytics 8.4.232, PyTorch 2.15.0+cpu, **not fine-tuned**, class cup only.

### Image → target (warm, 10 trials)

Recorded 17:45 Asia/Almaty (UTC+5). Trial 1 has no inference sample (the `/perception/inference_ms` topic had not been read yet); e2e is still valid.

| trial | e2e_ms | inference_ms | x (m) | y (m) | z (m) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 30.8 | — | 0.370 | −0.013 | 0.265 |
| 2 | 30.1 | 29.9 | 0.330 | 0.009 | 0.259 |
| 3 | 37.5 | 29.9 | 0.330 | 0.026 | 0.289 |
| 4 | 30.4 | 29.9 | 0.344 | 0.049 | 0.264 |
| 5 | 32.0 | 29.9 | 0.267 | −0.009 | 0.325 |
| 6 | 26.4 | 29.9 | 0.295 | −0.004 | 0.303 |
| 7 | 27.1 | 29.9 | 0.316 | 0.002 | 0.290 |
| 8 | 30.9 | 27.1 | 0.370 | −0.013 | 0.265 |
| 9 | 30.4 | 27.1 | 0.330 | 0.009 | 0.259 |
| 10 | 39.9 | 27.1 | 0.330 | 0.026 | 0.289 |

- Mean **image → PoseStamped**: **31.5 ms** (min 26.4, max 39.9).
- Mean **YOLOv8n inference** (n=9): **28.9 ms**.

The first 10-trial pass on a cold graph (RViz still starting) queued four frames at 0.26–2.3 s. Quote the warm table. Raw JSON: [`docs/measurements.json`](docs/measurements.json).

```bash
ros2 run ros2_perception_target measure_latency
```

### Pick cycles

Recorded 13:12 UTC, 10 December 2026, same machine. Approach → grasp → lift → place → home. **10 / 10** cycles completed. Motion is scripted; the 7800 ms is joint-space interpolation time (six 1.2 s moves + two 0.2 s gripper dwells, plus a couple of ticks), not contact.

| trial | cycle_ms |
| ---: | ---: |
| 1 | 7800 |
| 2 | 7800 |
| 3 | 7800 |
| 4 | 7800 |
| 5 | 7800 |
| 6 | 7800 |
| 7 | 7800 |
| 8 | 7800 |
| 9 | 7800 |
| 10 | 7800 |

Mean **7800 ms**. Raw JSON: [`docs/pick_cycles.json`](docs/pick_cycles.json). Clip: [`docs/pick-cell.mp4`](docs/pick-cell.mp4).

```bash
ros2 run ros2_perception_target measure_cycles
```

## Held-out stills (30 frames)

Image-level cup / no-cup on 30 Wikimedia Commons stills (plus one COCO val replacement). **None of these frames were used to train or fine-tune the weights** — we did not train. Labels: [`data/eval/labels.json`](data/eval/labels.json).

| | |
| --- | --- |
| N | 30 (15 cup, 15 no-cup) |
| TP / FP / FN / TN | 13 / 0 / 2 / 15 |
| Precision | **1.00** |
| Recall | **0.87** |

Misses: a cappuccino still and a logo mug (`02_Cappuccino.jpg`, `14_IBM_merchandising_coffee_mug_with_company_logo.jpg`). Full rows: [`docs/eval.json`](docs/eval.json).

```bash
python3 scripts/evaluate.py
```

## Honest gaps

1. Camera is a JPEG replay, not a driver on a robot.
2. Depth is a size prior, not RGB-D or stereo. The pick node then snaps z to a table plane.
3. One class. Anything that is not a cup is ignored (`class_id:=39` switches the filter to bottle; it does not train).
4. The 6-axis URDF is not a real mechanism. No mesh collision, no grasp contact, no joint controller. The policy retries IK and can abort; that is not contact.
5. Eval is image-level presence, not bbox IoU against a COCO-style annotation file.

## GitHub

Public: [https://github.com/Ailmhan/ros2-perception-target](https://github.com/Ailmhan/ros2-perception-target)

This is a new repository. It is not a dump of other GitHub history.

## License

MIT. See [LICENSE](LICENSE). Sample stills are Wikimedia Commons / COCO val; they are downloaded, not re-licensed here. YOLOv8n weights are Ultralytics’ (AGPL). This repository’s own code is MIT.
