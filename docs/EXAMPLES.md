# Examples

Copy-paste. Source the overlay first:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash   # or /agent/ros2_ws/install/setup.bash
```

## (a) Run the cell

```bash
ros2 launch ros2_perception_target perception_demo.launch.py
```

Headless:

```bash
ros2 launch ros2_perception_target perception_demo.launch.py use_rviz:=false
```

RViz: debug image with a **cup** box, 6-axis arm over the table, green **PICK**, orange **PLACE**. The arm is a URDF. Motion is scripted.

## (b) Echo the live topics

```bash
ros2 topic echo /perception/target --once
ros2 topic echo /cell/state
```

`/perception/target` is `geometry_msgs/PoseStamped` in `base_link`. `/cell/state` walks `HOME → WAIT_TARGET → TO_APPROACH → TO_GRASP → CLOSE → LIFT → TO_PLACE_APP → TO_PLACE → OPEN → TO_HOME`.

```bash
ros2 topic echo /cell/cycle_ms
ros2 topic hz /perception/debug_image
```

## (c) Change class cup → bottle (YOLO id 39)

Same weights. Runtime filter only. Not a new model.

```bash
ros2 launch ros2_perception_target perception_demo.launch.py class_id:=39
```

Cup stills will print `no bottle` on the debug image and `/perception/target` will stay quiet. Use your own bottle JPEGs with `image_dir` (next).

## (d) Point `image_dir` at your own JPEGs

```bash
ros2 launch ros2_perception_target perception_demo.launch.py image_dir:=/path/to/your/jpegs
```

Folder of `.jpg` / `.png`. Intrinsics stay a 60° pinhole from image size. Depth is still `0.10 m × fy / bbox_height`.

## (e) What a miss looks like (no cup → no pick)

Eval stills include empty rooms and chairs. Point replay at that folder, or at a directory with no cups:

```bash
# from the package root after download_assets.py
ros2 launch ros2_perception_target perception_demo.launch.py \
  image_dir:=$PWD/data/eval/images
```

On a no-cup frame: debug image says `no cup`, `/perception/target` does not publish, `/cell/state` stays `HOME`. The arm does not pick.

## (f) Consume the `PoseStamped` from another node

```bash
python3 - <<'PY'
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped

class PrintTarget(Node):
    def __init__(self):
        super().__init__('print_target')
        self.create_subscription(PoseStamped, '/perception/target', self.cb, 10)
    def cb(self, msg: PoseStamped):
        p = msg.pose.position
        self.get_logger().info(f'{msg.header.frame_id}  {p.x:.3f} {p.y:.3f} {p.z:.3f}')

rclpy.init()
rclpy.spin(PrintTarget())
PY
```

Frame is `base_link`. Treat z as a size-prior estimate, not a depth camera. The pick node snaps z to the table plane before IK.

## (g) Classical pick policy: abort and diagnostics

Not a learned policy. See [`POLICY.md`](POLICY.md).

```bash
ros2 service call /cell/abort std_srvs/srv/Trigger
ros2 topic echo /diagnostics --once
```

`/diagnostics` reports `state`, `cycles`, `ik_fails`, `aborts`, and `learned=false`. Cycle rows append to `~/.cache/ros2_perception_target/cycles.jsonl`.
