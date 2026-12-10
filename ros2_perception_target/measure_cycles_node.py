"""Record 10 pick-and-place cycle times from /cell/cycle_ms."""

from __future__ import annotations

import json
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String


class MeasureCyclesNode(Node):
    def __init__(self) -> None:
        super().__init__("measure_cycles")
        self.declare_parameter("trials", 10)
        self.declare_parameter("timeout_s", 180.0)
        self.declare_parameter("output_json", "")
        self._n = int(self.get_parameter("trials").value)
        self._timeout_s = float(self.get_parameter("timeout_s").value)
        self._t0 = time.monotonic()
        self._rows: list[dict] = []
        self.create_subscription(Float32, "/cell/cycle_ms", self._on_cycle, 10)
        self.create_subscription(String, "/cell/state", self._on_state, 10)
        self._last_state = ""
        self.create_timer(0.5, self._check)
        self.get_logger().info(f"Waiting for {self._n} pick-and-place cycles")

    def _on_state(self, msg: String) -> None:
        self._last_state = msg.data

    def _on_cycle(self, msg: Float32) -> None:
        if len(self._rows) >= self._n:
            return
        self._rows.append({"trial": len(self._rows) + 1, "cycle_ms": round(float(msg.data), 1)})
        self.get_logger().info(f"cycle {self._rows[-1]['trial']}/{self._n}: {msg.data:.0f} ms")

    def _check(self) -> None:
        if len(self._rows) >= self._n or (time.monotonic() - self._t0) > self._timeout_s:
            self._write()
            rclpy.shutdown()

    def _write(self) -> None:
        ms = [r["cycle_ms"] for r in self._rows]
        summary = {
            "n": len(self._rows),
            "cycle_ms_mean": round(sum(ms) / len(ms), 1) if ms else None,
            "cycle_ms_min": min(ms) if ms else None,
            "cycle_ms_max": max(ms) if ms else None,
            "trials": self._rows,
        }
        out = self.get_parameter("output_json").get_parameter_value().string_value
        if not out:
            out = str(Path(__file__).resolve().parent.parent / "docs" / "pick_cycles.json")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("\n## Pick-and-place cycles\n")
        print("| trial | cycle_ms |")
        print("| --- | ---: |")
        for r in self._rows:
            print(f"| {r['trial']} | {r['cycle_ms']:.0f} |")
        if ms:
            print(f"\nmean {summary['cycle_ms_mean']} ms, n={len(ms)}")
        print(f"wrote {out}")


def main() -> None:
    rclpy.init()
    node = MeasureCyclesNode()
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
