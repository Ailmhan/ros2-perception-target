"""Vision-guided pick-and-place. Scripted. No policy, no MoveIt.

Everyday cell loop:
  wait for a cup pose in base_link → snap to the table plane → IK tool-down
  → approach → grasp → close → lift → place → open → home.

The arm is a URDF. Joints are interpolated in joint space after closed-form IK.
"""

from __future__ import annotations

import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, String
from visualization_msgs.msg import Marker

from ros2_perception_target.kinematics import HOME, ArmJoints, ik_tool_down, interpolate_joints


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

GRIP_OPEN = 0.038
GRIP_CLOSED = 0.012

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
        self.declare_parameter("move_seconds", 1.4)
        self.declare_parameter("dwell_seconds", 0.25)
        self.declare_parameter("rate_hz", 40.0)
        self.declare_parameter("stable_frames", 3)

        place = list(self.get_parameter("place").value)
        self._place_xyz = (float(place[0]), float(place[1]), float(place[2]))
        self._table_z = float(self.get_parameter("table_z").value)
        self._approach_z = float(self.get_parameter("approach_z").value)
        xr = list(self.get_parameter("x_range").value)
        yr = list(self.get_parameter("y_range").value)
        self._x_range = (float(xr[0]), float(xr[1]))
        self._y_range = (float(yr[0]), float(yr[1]))
        self._move_s = float(self.get_parameter("move_seconds").value)
        self._dwell_s = float(self.get_parameter("dwell_seconds").value)
        self._need_stable = int(self.get_parameter("stable_frames").value)

        self._q = HOME
        self._grip = GRIP_OPEN
        self._state = "HOME"
        self._t = 0.0
        self._start = HOME
        self._goal = HOME
        self._pick_xy: tuple[float, float] | None = None
        self._stable = 0
        self._last_xy: tuple[float, float] | None = None
        self._cycle_t0 = 0.0
        self._cycles: list[float] = []
        self._q_app = HOME
        self._q_pick = HOME
        self._q_place_app = HOME
        self._q_place = HOME

        self._pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self._pub_state = self.create_publisher(String, "/cell/state", 10)
        self._pub_cycle = self.create_publisher(Float32, "/cell/cycle_ms", 10)
        self._pub_pick = self.create_publisher(Marker, "/cell/pick_marker", 10)
        self._pub_place = self.create_publisher(Marker, "/cell/place_marker", 10)

        self.create_subscription(PoseStamped, self.get_parameter("pose_topic").value, self._on_target, 10)
        rate = float(self.get_parameter("rate_hz").value)
        self._dt = 1.0 / max(rate, 1.0)
        self.create_timer(self._dt, self._tick)
        self.get_logger().info(
            "pick_place: vision → table plane → IK tool-down → grasp/place. Scripted, no policy."
        )
        self._publish_place_marker()

    def _on_target(self, msg: PoseStamped) -> None:
        if self._state not in ("HOME", "WAIT_TARGET"):
            return
        x, y = float(msg.pose.position.x), float(msg.pose.position.y)
        if not (self._x_range[0] <= x <= self._x_range[1] and self._y_range[0] <= y <= self._y_range[1]):
            self._stable = 0
            return
        if self._last_xy is not None and hypot_ok(self._last_xy, (x, y), 0.03):
            self._stable += 1
        else:
            self._stable = 1
        self._last_xy = (x, y)
        if self._stable >= self._need_stable:
            self._pick_xy = (x, y)
            if self._state == "HOME":
                self._state = "WAIT_TARGET"

    def _begin_move(self, goal: ArmJoints, next_state: str) -> None:
        self._start = self._q
        self._goal = goal
        self._t = 0.0
        self._state = next_state

    def _tick(self) -> None:
        if self._state == "WAIT_TARGET" and self._pick_xy is not None:
            pick = (self._pick_xy[0], self._pick_xy[1], self._table_z)
            approach = (pick[0], pick[1], pick[2] + self._approach_z)
            q_app = ik_tool_down(*approach)
            q_pick = ik_tool_down(*pick)
            q_place_app = ik_tool_down(
                self._place_xyz[0], self._place_xyz[1], self._place_xyz[2] + self._approach_z
            )
            q_place = ik_tool_down(*self._place_xyz)
            if None in (q_app, q_pick, q_place_app, q_place):
                self.get_logger().warn(f"IK miss at pick={pick}")
                self._pick_xy = None
                self._stable = 0
                self._state = "HOME"
            else:
                self._q_app, self._q_pick = q_app, q_pick
                self._q_place_app, self._q_place = q_place_app, q_place
                self._cycle_t0 = time.monotonic()
                self._publish_pick_marker(pick)
                self._begin_move(self._q_app, "TO_APPROACH")

        elif self._state in ("TO_APPROACH", "TO_GRASP", "LIFT", "TO_PLACE_APP", "TO_PLACE", "TO_HOME"):
            self._t += self._dt
            alpha = min(self._t / self._move_s, 1.0)
            self._q = interpolate_joints(self._start, self._goal, alpha)
            if alpha >= 1.0:
                if self._state == "TO_APPROACH":
                    self._begin_move(self._q_pick, "TO_GRASP")
                elif self._state == "TO_GRASP":
                    self._state = "CLOSE"
                    self._t = 0.0
                elif self._state == "LIFT":
                    self._begin_move(self._q_place_app, "TO_PLACE_APP")
                elif self._state == "TO_PLACE_APP":
                    self._begin_move(self._q_place, "TO_PLACE")
                elif self._state == "TO_PLACE":
                    self._state = "OPEN"
                    self._t = 0.0
                elif self._state == "TO_HOME":
                    self._finish_cycle()

        elif self._state == "CLOSE":
            self._t += self._dt
            self._grip = _lerp(GRIP_OPEN, GRIP_CLOSED, min(self._t / self._dwell_s, 1.0))
            if self._t >= self._dwell_s:
                lift = (self._pick_xy[0], self._pick_xy[1], self._table_z + self._approach_z)
                q_lift = ik_tool_down(*lift) or self._q_app
                self._begin_move(q_lift, "LIFT")

        elif self._state == "OPEN":
            self._t += self._dt
            self._grip = _lerp(GRIP_CLOSED, GRIP_OPEN, min(self._t / self._dwell_s, 1.0))
            if self._t >= self._dwell_s:
                self._begin_move(HOME, "TO_HOME")

        self._publish_js()
        self._pub_state.publish(String(data=self._state))

    def _finish_cycle(self) -> None:
        ms = (time.monotonic() - self._cycle_t0) * 1000.0
        self._cycles.append(ms)
        self._pub_cycle.publish(Float32(data=float(ms)))
        self.get_logger().info(f"cycle {len(self._cycles)}: {ms:.0f} ms  state→HOME")
        self._pick_xy = None
        self._stable = 0
        self._last_xy = None
        self._state = "HOME"
        self._q = HOME
        self._grip = GRIP_OPEN

    def _publish_js(self) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        v = self._q.vector().tolist()
        msg.position = v + [self._grip, -self._grip]
        self._pub_js.publish(msg)

    def _publish_pick_marker(self, xyz: tuple[float, float, float]) -> None:
        self._pub_pick.publish(_sphere("pick", 0, xyz, PICK_RGB, 0.05))
        self._pub_pick.publish(_label("pick", 1, (xyz[0], xyz[1], xyz[2] + 0.06), "PICK", PICK_RGB))

    def _publish_place_marker(self) -> None:
        xyz = self._place_xyz
        self._pub_place.publish(_pad("place", 0, xyz, PLACE_RGB))
        self._pub_place.publish(_label("place", 1, (xyz[0], xyz[1], xyz[2] + 0.06), "PLACE", PLACE_RGB))


def hypot_ok(a: tuple[float, float], b: tuple[float, float], tol: float) -> bool:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= tol * tol


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _sphere(
    ns: str, mid: int, xyz: tuple[float, float, float], rgb: tuple[float, float, float], scale: float
) -> Marker:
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


def _pad(ns: str, mid: int, xyz: tuple[float, float, float], rgb: tuple[float, float, float]) -> Marker:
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


def _label(
    ns: str, mid: int, xyz: tuple[float, float, float], text: str, rgb: tuple[float, float, float]
) -> Marker:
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
