#!/usr/bin/env python3
"""Image-level precision/recall for class cup on the 30-frame held-out set.

The detector is official YOLOv8n (COCO). These frames were not used to train
or fine-tune it. Ground truth is image-level has_cup, from labels.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ros2_perception_target.detector import CupDetector  # noqa: E402
from ros2_perception_target.paths import default_eval_dir, resolve_model_path  # noqa: E402


def main() -> None:
    eval_dir = default_eval_dir()
    labels_path = eval_dir / "labels.json"
    image_dir = eval_dir / "images"
    if not labels_path.is_file():
        raise SystemExit(f"missing {labels_path}; run python3 scripts/download_assets.py")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    detector = CupDetector(resolve_model_path(), conf=0.35, device="cpu")

    rows = []
    tp = fp = fn = tn = 0
    infer = []
    for row in labels:
        path = image_dir / row["file"]
        if not path.is_file():
            print(f"missing image {path}")
            continue
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"failed to read {path}")
            continue
        det = detector.detect(bgr)
        pred = det is not None
        gold = bool(row["has_cup"])
        if pred and gold:
            tp += 1
            outcome = "TP"
        elif pred and not gold:
            fp += 1
            outcome = "FP"
        elif (not pred) and gold:
            fn += 1
            outcome = "FN"
        else:
            tn += 1
            outcome = "TN"
        ms = det.inference_ms if det else None
        if det:
            infer.append(det.inference_ms)
        rows.append(
            {
                "file": row["file"],
                "has_cup": gold,
                "predicted": pred,
                "score": None if det is None else round(det.score, 3),
                "inference_ms": None if ms is None else round(ms, 1),
                "outcome": outcome,
            }
        )
        print(f"{outcome:2s}  cup={gold} pred={pred}  {row['file']}")

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    summary = {
        "detector": "YOLOv8n off-the-shelf (Ultralytics, COCO, not fine-tuned)",
        "class": "cup",
        "n": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "inference_ms_mean": round(sum(infer) / len(infer), 1) if infer else None,
        "rows": rows,
    }
    out = ROOT / "docs" / "eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nN={len(rows)}  TP={tp} FP={fp} FN={fn} TN={tn}  "
        f"precision={precision:.3f} recall={recall:.3f}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
