"""ROS wrapper around the classical PickPolicy.

The graph stays: PoseStamped in → JointState out. Abort via /cell/abort.
Diagnostics on /diagnostics. Cycle traces under docs/traces when possible.
"""

from __future__ import annotations

import json
from pathlib import Path

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker

from ros2_perception_target.pick_policy import CellConfig, PickPolicy

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
    "gripper_left",
    "gripper_right",
]

PICK_RGB = (0.12, 0.78, 0.22)
PLACE_RGB = (0.95, 0.45, 0.08)


class PickPlaceNode(Node):
    def __init__(self) -> None:
        super().__init__("pick_place")
        self.declare_parameter("pose_topic", "/perception/target")
        self.declare_parameter("table_z", 0.09)
        self.declare_parameter("approach_z", 0.12)
        self.declare_parameter("place", [0.42, 0.16, 0.09])
        self.declare_parameter("x_range", [0.24, 0.50])
        self.declare_parameter("y_range", [-0.16, 0.16])
        self.declare_parameter("move_seconds", 1.2)
        self.declare_parameter("dwell_seconds", 0.2)
        self.declare_parameter("rate_hz", 40.0)
        self.declare_parameter("stable_frames", 2)
        self.declare_parameter("lost_target_s", 2.0)
        self.declare_parameter("min_score", 0.35)
        self.declare_parameter("trace_jsonl", "")

        place = list(self.get_parameter("place").value)
        xr = list(self.get_parameter("x_range").value)
        yr = list(self.get_parameter("y_range").value)
        cfg = CellConfig(
            table_z=float(self.get_parameter("table_z").value),
            approach_z=float(self.get_parameter("approach_z").value),
            place=(float(place[0]), float(place[1]), float(place[2])),
            x_range=(float(xr[0]), float(xr[1])),
            y_range=(float(yr[0]), float(yr[1])),
            move_seconds=float(self.get_parameter("move_seconds").value),
            dwell_seconds=float(self.get_parameter("dwell_seconds").value),
            stable_frames=int(self.get_parameter("stable_frames").value),
            lost_target_s=float(self.get_parameter("lost_target_s").value),
            min_score=float(self.get_parameter("min_score").value),
        )
        self._policy = PickPolicy(cfg)
        trace = self.get_parameter("trace_jsonl").get_parameter_value().string_value
        self._trace_path = Path(trace) if trace else Path.home() / ".cache" / "ros2_perception_target" / "cycles.jsonl"
        self._trace_path.parent.mkdir(parents=True, exist_ok=True)

        self._pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self._pub_state = self.create_publisher(String, "/cell/state", 10)
        self._pub_cycle = self.create_publisher(Float32, "/cell/cycle_ms", 10)
        self._pub_pick = self.create_publisher(Marker, "/cell/pick_marker", 10)
        self._pub_place = self.create_publisher(Marker, "/cell/place_marker", 10)
        self._pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_subscription(PoseStamped, self.get_parameter("pose_topic").value, self._on_target, 10)
        self.create_service(Trigger, "/cell/abort", self._on_abort)
        rate = float(self.get_parameter("rate_hz").value)
        self._dt = 1.0 / max(rate, 1.0)
        self.create_timer(self._dt, self._tick)
        self.get_logger().info(
            "pick_place: classical PickPolicy (FSM + IK). Not learned. Abort: rosservice /cell/abort"
        )
        self._publish_place_marker()

    def _on_target(self, msg: PoseStamped) -> None:
        self._policy.observe_target(float(msg.pose.position.x), float(msg.pose.position.y), score=1.0)

    def _on_abort(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        self._policy.abort()
        resp.success = True
        resp.message = "abort requested; returning home"
        return resp

    def _tick(self) -> None:
        action = self._policy.act(self._dt)
        if action.event == "ik_fail":
            self.get_logger().warn("policy: IK fail after jitter retries")
        elif action.event == "lost_target":
            self.get_logger().warn("policy: lost target, stay home")
        elif action.event == "abort":
            self.get_logger().info("policy: abort → home")
        elif action.event == "cycle_done" and action.cycle_ms is not None:
            n = len(self._policy.trace.cycles)
            self._pub_cycle.publish(Float32(data=float(action.cycle_ms)))
            self.get_logger().info(f"cycle {n}: {action.cycle_ms:.0f} ms")
            self._append_trace(action.cycle_ms)
            if self._policy.pick_xy:
                pass
            if self._policy.q_pick:
                tcp_hint = self._policy.cfg.place
                self._publish_pick_marker(
                    (
                        self._policy.last_xy[0] if self._policy.last_xy else tcp_hint[0],
                        self._policy.last_xy[1] if self._policy.last_xy else tcp_hint[1],
                        self._policy.cfg.table_z,
                    )
                )

        if self._policy.pick_xy and action.state == "TO_APPROACH":
            x, y = self._policy.pick_xy
            self._publish_pick_marker((x, y, self._policy.cfg.table_z))

        self._publish_js(action)
        self._pub_state.publish(String(data=action.state))
        self._publish_diag(action)

    def _append_trace(self, cycle_ms: float) -> None:
        row = {
            "cycle_ms": round(cycle_ms, 1),
            "n": len(self._policy.trace.cycles),
            "ik_fails": self._policy.trace.ik_fails,
            "aborts": self._policy.trace.aborts,
        }
        with self._trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def _publish_js(self, action) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        v = action.joints.vector().tolist()
        msg.position = v + [action.gripper, -action.gripper]
        self._pub_js.publish(msg)

    def _publish_diag(self, action) -> None:
        st = DiagnosticStatus()
        st.name = "pick_policy"
        st.hardware_id = "demo_cell"
        st.level = DiagnosticStatus.OK if action.event not in ("ik_fail", "lost_target") else DiagnosticStatus.WARN
        st.message = action.state
        st.values = [
            KeyValue(key="state", value=action.state),
            KeyValue(key="cycles", value=str(len(self._policy.trace.cycles))),
            KeyValue(key="ik_fails", value=str(self._policy.trace.ik_fails)),
            KeyValue(key="aborts", value=str(self._policy.trace.aborts)),
            KeyValue(key="learned", value="false"),
        ]
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.status.append(st)
        self._pub_diag.publish(arr)

    def _publish_pick_marker(self, xyz: tuple[float, float, float]) -> None:
        self._pub_pick.publish(_sphere("pick", 0, xyz, PICK_RGB, 0.05))
        self._pub_pick.publish(_label("pick", 1, (xyz[0], xyz[1], xyz[2] + 0.06), "PICK", PICK_RGB))

    def _publish_place_marker(self) -> None:
        xyz = self._policy.cfg.place
        self._pub_place.publish(_pad("place", 0, xyz, PLACE_RGB))
        self._pub_place.publish(_label("place", 1, (xyz[0], xyz[1], xyz[2] + 0.06), "PLACE", PLACE_RGB))


def _sphere(ns, mid, xyz, rgb, scale):
    m = Marker()
    m.header.frame_id = "base_link"
    m.ns = ns
    m.id = mid
    m.type = Marker.SPHERE
    m.action = Marker.ADD
    m.pose.position.x, m.pose.position.y, m.pose.position.z = xyz
    m.pose.orientation.w = 1.0
    m.scale.x = m.scale.y = m.scale.z = scale
    m.color.r, m.color.g, m.color.b, m.color.a = (*rgb, 0.95)
    return m


def _pad(ns, mid, xyz, rgb):
    m = Marker()
    m.header.frame_id = "base_link"
    m.ns = ns
    m.id = mid
    m.type = Marker.CYLINDER
    m.action = Marker.ADD
    m.pose.position.x, m.pose.position.y, m.pose.position.z = xyz
    m.pose.orientation.w = 1.0
    m.scale.x = m.scale.y = 0.09
    m.scale.z = 0.012
    m.color.r, m.color.g, m.color.b, m.color.a = (*rgb, 0.95)
    return m


def _label(ns, mid, xyz, text, rgb):
    m = Marker()
    m.header.frame_id = "base_link"
    m.ns = ns
    m.id = mid
    m.type = Marker.TEXT_VIEW_FACING
    m.action = Marker.ADD
    m.pose.position.x, m.pose.position.y, m.pose.position.z = xyz
    m.pose.orientation.w = 1.0
    m.scale.z = 0.045
    m.color.r, m.color.g, m.color.b, m.color.a = (*rgb, 1.0)
    m.text = text
    return m


def main() -> None:
    rclpy.init()
    node = PickPlaceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
