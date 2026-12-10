"""Publish a folder of JPEG/PNG files as sensor_msgs/Image + CameraInfo."""

from __future__ import annotations

from pathlib import Path

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from ros2_perception_target.geometry import CameraIntrinsics
from ros2_perception_target.images import bgr_to_imgmsg
from ros2_perception_target.paths import resolve_image_dir


class ImageReplayNode(Node):
    def __init__(self) -> None:
        super().__init__("image_replay")
        self.declare_parameter("image_dir", "")
        self.declare_parameter("frame_id", "camera_optical_frame")
        self.declare_parameter("rate_hz", 2.0)
        self.declare_parameter("loop", True)

        image_dir = resolve_image_dir(
            self.get_parameter("image_dir").get_parameter_value().string_value
        )
        extensions = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
        self._files = sorted(p for p in image_dir.iterdir() if p.suffix in extensions)
        if not self._files:
            raise FileNotFoundError(f"No images in {image_dir}")

        self._frame_id = self.get_parameter("frame_id").get_parameter_value().string_value
        self._loop = self.get_parameter("loop").get_parameter_value().bool_value
        self._index = 0
        self._pub_img = self.create_publisher(Image, "/camera/image_raw", 10)
        self._pub_info = self.create_publisher(CameraInfo, "/camera/camera_info", 10)

        rate = float(self.get_parameter("rate_hz").value)
        self.create_timer(1.0 / max(rate, 0.1), self._tick)
        self.get_logger().info(f"Replaying {len(self._files)} images from {image_dir} at {rate} Hz")

    def _tick(self) -> None:
        if self._index >= len(self._files):
            if not self._loop:
                return
            self._index = 0
        path = self._files[self._index]
        self._index += 1
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            self.get_logger().warn(f"Failed to read {path}")
            return
        now = self.get_clock().now().to_msg()
        img = bgr_to_imgmsg(bgr)
        img.header.stamp = now
        img.header.frame_id = self._frame_id
        h, w = bgr.shape[:2]
        K = CameraIntrinsics.from_image_size(w, h)
        info = CameraInfo()
        info.header = img.header
        info.width = w
        info.height = h
        info.distortion_model = "plumb_bob"
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.k = [K.fx, 0.0, K.cx, 0.0, K.fy, K.cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [K.fx, 0.0, K.cx, 0.0, 0.0, K.fy, K.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self._pub_img.publish(img)
        self._pub_info.publish(info)


def main() -> None:
    rclpy.init()
    node = ImageReplayNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
