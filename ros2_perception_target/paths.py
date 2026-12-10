"""Resolve model and image paths in source, install, and cache layouts."""

from __future__ import annotations

from pathlib import Path


CACHE_DIR = Path.home() / ".cache" / "ros2_perception_target"


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _first_existing(candidates: list[Path], what: str) -> Path:
    for path in candidates:
        if path.is_file() or path.is_dir():
            return path
    joined = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"{what} not found. Run: python3 scripts/download_assets.py\n  tried:\n  {joined}"
    )


def resolve_model_path(param: str = "") -> Path:
    candidates: list[Path] = []
    if param:
        candidates.append(Path(param).expanduser())
    candidates.extend(
        [
            CACHE_DIR / "yolov8n.pt",
            Path.cwd() / "models" / "yolov8n.pt",
            repo_root() / "models" / "yolov8n.pt",
        ]
    )
    return _first_existing(candidates, "YOLOv8n weights")


def resolve_image_dir(param: str = "") -> Path:
    candidates: list[Path] = []
    if param:
        candidates.append(Path(param).expanduser())
    candidates.extend(
        [
            CACHE_DIR / "samples",
            Path.cwd() / "data" / "samples",
            repo_root() / "data" / "samples",
        ]
    )
    return _first_existing(candidates, "sample image directory")


def default_eval_dir() -> Path:
    cached = CACHE_DIR / "eval"
    if cached.is_dir():
        return cached
    return repo_root() / "data" / "eval"
