# ros2-perception-target

ROS 2 **Jazzy** demo: one detector, one class, a point in the robot frame.

A node runs **off-the-shelf YOLOv8n** on a replayed camera stream, keeps only **cup**, estimates a 3D point with a pinhole model, and publishes that point as **TF `target`** in **`base_link`**. RViz shows the debug image, the orange marker, and a scripted `ee_link` that eases toward the target. Motion is **not** a learned policy.

Author: **Alimhan Nurekenov** (Astana).

![RViz: cup box, TF frames, orange target marker in base_link](docs/rviz.jpg)

## What this is not

- Not a real arm. `ee_link` is a TF. There is no gripper, no robot, no cell.
- Not a trained robot policy. The end-effector path is a cosine interpolation.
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
scripted_motion → TF base_link → ee_link   (scripted, no policy)
```

Fixed frames from the URDF / static publisher: `world` → `base_link` → `camera_link` → `camera_optical_frame`.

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

# 5. RViz
ros2 launch ros2_perception_target perception_demo.launch.py
```

Headless:

```bash
ros2 launch ros2_perception_target perception_demo.launch.py use_rviz:=false
```

Check:

```bash
ros2 topic echo /perception/target --once
ros2 run tf2_ros tf2_echo base_link target
```

More failure modes: [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Measurements (this machine)

Recorded **10 December 2026, 17:45 Asia/Almaty (UTC+5)** on the machine that built this repo.

| | |
| --- | --- |
| OS | Ubuntu 24.04.5 LTS |
| ROS | ROS 2 Jazzy |
| CPU | Intel Xeon, 4 cores, no GPU |
| Detector | YOLOv8n, Ultralytics 8.4.232, PyTorch 2.15.0+cpu, **not fine-tuned** |
| Class | cup only |

Warm graph, 10 consecutive image→`/perception/target` matches (header stamp). Trial 1 has no inference sample (the `/perception/inference_ms` topic had not been read yet); e2e is still valid.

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

Repeat on a running launch:

```bash
ros2 run ros2_perception_target measure_latency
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
2. Depth is a size prior, not RGB-D or stereo.
3. One class. Anything that is not a cup is ignored.
4. `ee_link` does not track a real mechanism.
5. No controller, no collision checking, no grasp.
6. Eval is image-level presence, not bbox IoU against a COCO-style annotation file.

## Publish to GitHub (not done from this machine)

This tree is a complete git repo on `main`. It is **not** on GitHub until you push. Intended name: `Ailmhan/ros2-perception-target`.

```bash
cd /agent/ros2-perception-target   # or your clone of this folder
gh auth login
# if the empty repo does not exist yet:
gh repo create Ailmhan/ros2-perception-target --public --source=. --remote=origin --push
# if you already created the empty repo on github.com/Ailmhan:
git remote add origin https://github.com/Ailmhan/ros2-perception-target.git
git push -u origin main
```

Do not force-push over other projects. This is a new repo, not a dump of existing GitHub history.

## License

MIT. See [LICENSE](LICENSE). Sample stills are Wikimedia Commons / COCO val; they are downloaded, not re-licensed here. YOLOv8n weights are Ultralytics’ (AGPL). This repository’s own code is MIT.
