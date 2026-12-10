"""Detection2D → PoseStamped + TF + Marker in the robot frame (base_link)."""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import Marker
from vision_msgs.msg import Detection2DArray

from ros2_perception_target.geometry import (
    DEFAULT_CUP_HEIGHT_M,
    BBox,
    CameraIntrinsics,
    bbox_to_optical_xyz,
)


class TargetTfNode(Node):
    def __init__(self) -> None:
        super().__init__("target_tf")
        self.declare_parameter("detections_topic", "/perception/detections")
        self.declare_parameter("camera_info_topic", "/camera/camera_info")
        self.declare_parameter("pose_topic", "/perception/target")
        self.declare_parameter("marker_topic", "/perception/target_marker")
        self.declare_parameter("target_frame", "target")
        self.declare_parameter("robot_frame", "base_link")
        self.declare_parameter("optical_frame", "camera_optical_frame")
        self.declare_parameter("object_height_m", DEFAULT_CUP_HEIGHT_M)
        self.declare_parameter("cup_class_id", 41)
        self.declare_parameter("min_score", 0.35)

        self._robot_frame = self.get_parameter("robot_frame").value
        self._target_frame = self.get_parameter("target_frame").value
        self._optical_frame = self.get_parameter("optical_frame").value
        self._object_height_m = float(self.get_parameter("object_height_m").value)
        self._cup_class_id = str(int(self.get_parameter("cup_class_id").value))
        self._min_score = float(self.get_parameter("min_score").value)

        self._intrinsics: CameraIntrinsics | None = None
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._tf_broadcaster = TransformBroadcaster(self)
        self._pub_pose = self.create_publisher(PoseStamped, self.get_parameter("pose_topic").value, 10)
        self._pub_marker = self.create_publisher(Marker, self.get_parameter("marker_topic").value, 10)

        self.create_subscription(
            CameraInfo, self.get_parameter("camera_info_topic").value, self._on_info, 10
        )
        self.create_subscription(
            Detection2DArray, self.get_parameter("detections_topic").value, self._on_dets, 10
        )
        self.get_logger().info(
            "target_tf: cup bbox → pinhole + 0.10 m height → TF in base_link"
        )

    def _on_info(self, msg: CameraInfo) -> None:
        self._intrinsics = CameraIntrinsics(
            fx=float(msg.k[0]),
            fy=float(msg.k[4]),
            cx=float(msg.k[2]),
            cy=float(msg.k[5]),
            width=int(msg.width),
            height=int(msg.height),
        )

    def _on_dets(self, msg: Detection2DArray) -> None:
        if self._intrinsics is None:
            return
        chosen = None
        best_score = -1.0
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0].hypothesis
            if hyp.class_id not in (self._cup_class_id, "cup"):
                continue
            if hyp.score < self._min_score:
                continue
            if hyp.score > best_score:
                best_score = hyp.score
                chosen = det
        if chosen is None:
            self._publish_clear(msg.header.stamp)
            return

        bbox = BBox(
            x1=chosen.bbox.center.position.x - chosen.bbox.size_x / 2.0,
            y1=chosen.bbox.center.position.y - chosen.bbox.size_y / 2.0,
            x2=chosen.bbox.center.position.x + chosen.bbox.size_x / 2.0,
            y2=chosen.bbox.center.position.y + chosen.bbox.size_y / 2.0,
        )
        x, y, z = bbox_to_optical_xyz(bbox, self._intrinsics, self._object_height_m)
        optical = PointStamped()
        optical.header.stamp = msg.header.stamp
        optical.header.frame_id = msg.header.frame_id or self._optical_frame
        optical.point.x = x
        optical.point.y = y
        optical.point.z = z
        if not self._tf_buffer.can_transform(
            self._robot_frame,
            optical.header.frame_id,
            rclpy.time.Time(),
            timeout=Duration(seconds=0.2),
        ):
            return
        try:
            tf = self._tf_buffer.lookup_transform(
                self._robot_frame,
                optical.header.frame_id,
                rclpy.time.Time(),
            )
            robot_pt = do_transform_point(optical, tf)
        except TransformException as exc:
            self.get_logger().warn(f"TF {self._robot_frame} <- {optical.header.frame_id}: {exc}")
            return

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = self._robot_frame
        pose.pose.position.x = robot_pt.point.x
        pose.pose.position.y = robot_pt.point.y
        pose.pose.position.z = robot_pt.point.z
        pose.pose.orientation.w = 1.0
        self._pub_pose.publish(pose)

        t = TransformStamped()
        t.header = pose.header
        t.child_frame_id = self._target_frame
        t.transform.translation.x = pose.pose.position.x
        t.transform.translation.y = pose.pose.position.y
        t.transform.translation.z = pose.pose.position.z
        t.transform.rotation.w = 1.0
        self._tf_broadcaster.sendTransform(t)

        marker = Marker()
        marker.header = pose.header
        marker.ns = "perception"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose = pose.pose
        marker.scale.x = 0.06
        marker.scale.y = 0.06
        marker.scale.z = 0.06
        marker.color.r = 1.0
        marker.color.g = 0.55
        marker.color.b = 0.0
        marker.color.a = 0.95
        self._pub_marker.publish(marker)

    def _publish_clear(self, stamp) -> None:
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = self._robot_frame
        marker.ns = "perception"
        marker.id = 0
        marker.action = Marker.DELETE
        self._pub_marker.publish(marker)


def main() -> None:
    rclpy.init()
    node = TargetTfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
