"""Off-the-shelf YOLOv8n cup detector. Not fine-tuned.

Class: COCO ``cup`` (Ultralytics index 41). Weights: official ``yolov8n.pt``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ros2_perception_target.geometry import BBox

CUP_CLASS_ID = 41
CUP_CLASS_NAME = "cup"
DEFAULT_MODEL_NAME = "yolov8n.pt"


@dataclass(frozen=True)
class Detection:
    bbox: BBox
    score: float
    class_id: int
    class_name: str
    inference_ms: float


class CupDetector:
    """Thin wrapper around Ultralytics YOLOv8n, CPU, single class."""

    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.35,
        device: str = "cpu",
    ) -> None:
        from ultralytics import YOLO

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"YOLO weights not found: {self.model_path}. "
                "Run: python3 scripts/download_assets.py"
            )
        self.conf = conf
        self.device = device
        self.model = YOLO(str(self.model_path))

    def detect(self, bgr: np.ndarray) -> Optional[Detection]:
        """Return the highest-scoring cup, or None."""
        t0 = time.perf_counter()
        results = self.model.predict(
            bgr,
            conf=self.conf,
            classes=[CUP_CLASS_ID],
            verbose=False,
            device=self.device,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0
        if not results:
            return None
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None
        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        best = int(np.argmax(scores))
        x1, y1, x2, y2 = [float(v) for v in xyxy[best]]
        return Detection(
            bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
            score=float(scores[best]),
            class_id=CUP_CLASS_ID,
            class_name=CUP_CLASS_NAME,
            inference_ms=inference_ms,
        )
