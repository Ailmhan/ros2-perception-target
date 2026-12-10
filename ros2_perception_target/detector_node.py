"""ROS 2 node: Image → vision_msgs/Detection2DArray for class cup only."""

from __future__ import annotations

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from vision_msgs.msg import BoundingBox2D, Detection2D, Detection2DArray, ObjectHypothesisWithPose

from ros2_perception_target.detector import CupDetector
from ros2_perception_target.images import bgr_to_imgmsg, imgmsg_to_bgr
from ros2_perception_target.paths import resolve_model_path


class DetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("detector")
        self.declare_parameter("model_path", "")
        self.declare_parameter("conf", 0.35)
        self.declare_parameter("device", "cpu")
        self.declare_parameter("class_id", 41)
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("detections_topic", "/perception/detections")
        self.declare_parameter("debug_image_topic", "/perception/debug_image")
        self.declare_parameter("inference_ms_topic", "/perception/inference_ms")

        model_path = str(
            resolve_model_path(self.get_parameter("model_path").get_parameter_value().string_value)
        )
        conf = float(self.get_parameter("conf").value)
        device = self.get_parameter("device").get_parameter_value().string_value
        class_id = int(self.get_parameter("class_id").value)
        self._detector = CupDetector(model_path, conf=conf, device=device, class_id=class_id)
        self._class_name = self._detector.class_name
        self.get_logger().info(
            f"Loading off-the-shelf YOLOv8n from {model_path} "
            f"(class={self._class_name} id={class_id}, not fine-tuned)"
        )
        self._pub_det = self.create_publisher(
            Detection2DArray, self.get_parameter("detections_topic").value, 10
        )
        self._pub_dbg = self.create_publisher(
            Image, self.get_parameter("debug_image_topic").value, 10
        )
        self._pub_ms = self.create_publisher(
            Float32, self.get_parameter("inference_ms_topic").value, 10
        )
        self.create_subscription(
            Image, self.get_parameter("image_topic").value, self._on_image, 10
        )

    def _on_image(self, msg: Image) -> None:
        bgr = imgmsg_to_bgr(msg)
        det = self._detector.detect(bgr)
        out = Detection2DArray()
        out.header = msg.header
        debug = bgr.copy()
        infer_ms = 0.0
        if det is not None:
            infer_ms = det.inference_ms
            d = Detection2D()
            d.header = msg.header
            d.bbox = BoundingBox2D()
            d.bbox.center.position.x = det.bbox.center_u
            d.bbox.center.position.y = det.bbox.center_v
            d.bbox.size_x = det.bbox.width
            d.bbox.size_y = det.bbox.height
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(det.class_id)
            hyp.hypothesis.score = det.score
            d.results.append(hyp)
            d.id = det.class_name
            out.detections.append(d)
            p1 = (int(det.bbox.x1), int(det.bbox.y1))
            p2 = (int(det.bbox.x2), int(det.bbox.y2))
            cv2.rectangle(debug, p1, p2, (0, 180, 255), 2)
            cv2.putText(
                debug,
                f"{det.class_name} {det.score:.2f}  {det.inference_ms:.0f} ms",
                (p1[0], max(p1[1] - 8, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                debug,
                f"no {self._class_name}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (40, 40, 220),
                2,
                cv2.LINE_AA,
            )
        self._pub_det.publish(out)
        self._pub_ms.publish(Float32(data=float(infer_ms)))
        dbg_msg = bgr_to_imgmsg(debug, header=msg.header)
        self._pub_dbg.publish(dbg_msg)


def main() -> None:
    rclpy.init()
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
