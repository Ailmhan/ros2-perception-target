"""Monocular bbox → 3D point in the camera optical frame.

Depth is estimated from a known object height and the pinhole model.
This is not a depth camera and not a learned pose estimator.
"""

from __future__ import annotations

from dataclasses import dataclass


# Typical ceramic mug, documented assumption (not measured per image).
DEFAULT_CUP_HEIGHT_M = 0.10


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_image_size(cls, width: int, height: int, fov_deg: float = 60.0) -> "CameraIntrinsics":
        """Synthetic pinhole from image size. Not a calibrated camera."""
        import math

        fov = math.radians(fov_deg)
        fx = (width / 2.0) / math.tan(fov / 2.0)
        fy = fx
        return cls(fx=fx, fy=fy, cx=width / 2.0, cy=height / 2.0, width=width, height=height)


@dataclass(frozen=True)
class BBox:
    """Axis-aligned box in pixel coordinates. origin: top-left."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(self.x2 - self.x1, 1.0)

    @property
    def height(self) -> float:
        return max(self.y2 - self.y1, 1.0)

    @property
    def center_u(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def center_v(self) -> float:
        return 0.5 * (self.y1 + self.y2)


def bbox_to_optical_xyz(
    bbox: BBox,
    intrinsics: CameraIntrinsics,
    object_height_m: float = DEFAULT_CUP_HEIGHT_M,
) -> tuple[float, float, float]:
    """Return (x, y, z) metres in the ROS optical frame (x right, y down, z forward).

    z = (H * fy) / bbox_height_px
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    """
    z = (object_height_m * intrinsics.fy) / bbox.height
    x = (bbox.center_u - intrinsics.cx) * z / intrinsics.fx
    y = (bbox.center_v - intrinsics.cy) * z / intrinsics.fy
    return (float(x), float(y), float(z))
