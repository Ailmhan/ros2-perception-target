"""Record 10 image→target trials and print a Markdown table.

Subscribes to /camera/image_raw and /perception/target. Matches by header stamp.
Writes docs/measurements.json next to the repo root when possible.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32


def _stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class MeasureLatencyNode(Node):
    def __init__(self) -> None:
        super().__init__("measure_latency")
        self.declare_parameter("trials", 10)
        self.declare_parameter("timeout_s", 60.0)
        self.declare_parameter("output_json", "")
        self._n = int(self.get_parameter("trials").value)
        self._timeout_s = float(self.get_parameter("timeout_s").value)
        self._pending: dict[int, dict] = {}
        self._done: list[dict] = []
        self._t0 = time.monotonic()
        self.create_subscription(Image, "/camera/image_raw", self._on_image, 50)
        self.create_subscription(PoseStamped, "/perception/target", self._on_pose, 50)
        self.create_subscription(Float32, "/perception/inference_ms", self._on_ms, 50)
        self._last_infer_ms = 0.0
        self.create_timer(0.2, self._check_done)
        self.get_logger().info(f"Collecting {self._n} image→target trials")

    def _on_ms(self, msg: Float32) -> None:
        self._last_infer_ms = float(msg.data)

    def _on_image(self, msg: Image) -> None:
        if len(self._done) >= self._n:
            return
        key = _stamp_ns(msg.header.stamp)
        self._pending[key] = {
            "image_mono_ns": time.monotonic_ns(),
            "stamp_ns": key,
            "inference_ms_at_image": self._last_infer_ms,
        }

    def _on_pose(self, msg: PoseStamped) -> None:
        if len(self._done) >= self._n:
            return
        key = _stamp_ns(msg.header.stamp)
        rec = self._pending.pop(key, None)
        now = time.monotonic_ns()
        if rec is None:
            return
        e2e_ms = (now - rec["image_mono_ns"]) / 1e6
        self._done.append(
            {
                "trial": len(self._done) + 1,
                "e2e_ms": round(e2e_ms, 2),
                "inference_ms": round(self._last_infer_ms, 2),
                "x": round(msg.pose.position.x, 4),
                "y": round(msg.pose.position.y, 4),
                "z": round(msg.pose.position.z, 4),
            }
        )
        self.get_logger().info(
            f"trial {self._done[-1]['trial']}/{self._n}: e2e={e2e_ms:.1f} ms "
            f"infer={self._last_infer_ms:.1f} ms"
        )

    def _check_done(self) -> None:
        if len(self._done) >= self._n or (time.monotonic() - self._t0) > self._timeout_s:
            self._write()
            rclpy.shutdown()

    def _write(self) -> None:
        e2e = [r["e2e_ms"] for r in self._done]
        inf = [r["inference_ms"] for r in self._done if r["inference_ms"] > 0]
        summary = {
            "machine": {
                "os": "Ubuntu 24.04",
                "ros": "ROS 2 Jazzy",
                "cpu": os.popen("lscpu | sed -n 's/Model name: *//p'").read().strip(),
                "gpu": "none (CPU only)",
            },
            "n_success": len(self._done),
            "n_requested": self._n,
            "e2e_ms_mean": round(sum(e2e) / len(e2e), 2) if e2e else None,
            "e2e_ms_min": min(e2e) if e2e else None,
            "e2e_ms_max": max(e2e) if e2e else None,
            "inference_ms_mean": round(sum(inf) / len(inf), 2) if inf else None,
            "trials": self._done,
        }
        text = json.dumps(summary, indent=2)
        out = self.get_parameter("output_json").get_parameter_value().string_value
        if not out:
            out = str(Path(__file__).resolve().parent.parent / "docs" / "measurements.json")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n", encoding="utf-8")
        print("\n## Latency trials\n")
        print("| trial | e2e_ms | inference_ms | x | y | z |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for r in self._done:
            print(
                f"| {r['trial']} | {r['e2e_ms']:.1f} | {r['inference_ms']:.1f} "
                f"| {r['x']:.3f} | {r['y']:.3f} | {r['z']:.3f} |"
            )
        if e2e:
            print(
                f"\nmean e2e {summary['e2e_ms_mean']} ms, "
                f"mean inference {summary['inference_ms_mean']} ms, "
                f"n={len(self._done)}/{self._n}"
            )
        print(f"\nWrote {out}")


def main() -> None:
    rclpy.init()
    node = MeasureLatencyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
