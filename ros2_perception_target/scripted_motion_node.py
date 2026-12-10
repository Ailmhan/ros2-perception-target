"""Scripted Cartesian interpolation of ee_link toward the perception target.

This is not a policy, not MoveIt, and not a controller on a real arm.
"""

from __future__ import annotations

import math
from typing import Optional

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


class ScriptedMotionNode(Node):
    def __init__(self) -> None:
        super().__init__("scripted_motion")
        self.declare_parameter("robot_frame", "base_link")
        self.declare_parameter("ee_frame", "ee_link")
        self.declare_parameter("target_frame", "target")
        self.declare_parameter("pose_topic", "/perception/target")
        self.declare_parameter("home", [0.12, 0.00, 0.22])
        self.declare_parameter("approach_offset", [0.0, 0.0, 0.08])
        self.declare_parameter("rate_hz", 30.0)
        self.declare_parameter("move_seconds", 2.0)
        self.declare_parameter("hold_seconds", 1.0)

        self._robot = self.get_parameter("robot_frame").value
        self._ee = self.get_parameter("ee_frame").value
        home = list(self.get_parameter("home").value)
        self._home = (float(home[0]), float(home[1]), float(home[2]))
        offset = list(self.get_parameter("approach_offset").value)
        self._offset = (float(offset[0]), float(offset[1]), float(offset[2]))
        self._move_s = float(self.get_parameter("move_seconds").value)
        self._hold_s = float(self.get_parameter("hold_seconds").value)

        self._goal: Optional[tuple[float, float, float]] = None
        self._phase = "home"  # home | to_goal | hold | to_home
        self._t = 0.0
        self._start = self._home
        self._xyz = self._home
        self._broadcaster = TransformBroadcaster(self)
        self.create_subscription(PoseStamped, self.get_parameter("pose_topic").value, self._on_target, 10)
        rate = float(self.get_parameter("rate_hz").value)
        self._dt = 1.0 / max(rate, 1.0)
        self.create_timer(self._dt, self._tick)
        self.get_logger().info("scripted_motion: interpolating ee_link. No policy was trained.")

    def _on_target(self, msg: PoseStamped) -> None:
        self._goal = (
            msg.pose.position.x + self._offset[0],
            msg.pose.position.y + self._offset[1],
            msg.pose.position.z + self._offset[2],
        )
        if self._phase == "home":
            self._start = self._xyz
            self._t = 0.0
            self._phase = "to_goal"

    def _tick(self) -> None:
        if self._phase == "to_goal" and self._goal is not None:
            self._t += self._dt
            alpha = min(self._t / self._move_s, 1.0)
            s = 0.5 - 0.5 * math.cos(math.pi * alpha)
            self._xyz = (
                _lerp(self._start[0], self._goal[0], s),
                _lerp(self._start[1], self._goal[1], s),
                _lerp(self._start[2], self._goal[2], s),
            )
            if alpha >= 1.0:
                self._phase = "hold"
                self._t = 0.0
        elif self._phase == "hold":
            self._t += self._dt
            if self._t >= self._hold_s:
                self._start = self._xyz
                self._t = 0.0
                self._phase = "to_home"
        elif self._phase == "to_home":
            self._t += self._dt
            alpha = min(self._t / self._move_s, 1.0)
            s = 0.5 - 0.5 * math.cos(math.pi * alpha)
            self._xyz = (
                _lerp(self._start[0], self._home[0], s),
                _lerp(self._start[1], self._home[1], s),
                _lerp(self._start[2], self._home[2], s),
            )
            if alpha >= 1.0:
                self._phase = "home"
                self._goal = None
                self._xyz = self._home

        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self._robot
        t.child_frame_id = self._ee
        t.transform.translation.x = self._xyz[0]
        t.transform.translation.y = self._xyz[1]
        t.transform.translation.z = self._xyz[2]
        t.transform.rotation.w = 1.0
        self._broadcaster.sendTransform(t)


def main() -> None:
    rclpy.init()
    node = ScriptedMotionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
