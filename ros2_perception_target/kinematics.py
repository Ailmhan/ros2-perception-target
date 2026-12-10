"""Closed-form pick IK for a 6-axis tabletop arm, tool pointing down.

Everyday cell mode: vertical grasp, no redundancy search, no MoveIt.
Joints 5 and 6 stay at zero. Joint 4 holds the flange so tool +X is world −Z.
Lengths must match urdf/pick_cell.urdf.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Metres. Must match urdf/pick_cell.urdf.
# Pitch joints in the URDF rotate about −Y so these angles lift the arm.
D1 = 0.140  # shoulder height (shoulder_pan origin z)
A2 = 0.280  # upper arm
A3 = 0.250  # forearm
D_TCP = 0.120  # wrist_1 origin → TCP along the last link +X


@dataclass(frozen=True)
class ArmJoints:
    shoulder_pan: float
    shoulder_lift: float
    elbow: float
    wrist_1: float
    wrist_2: float = 0.0
    wrist_3: float = 0.0

    def vector(self) -> np.ndarray:
        return np.array(
            [
                self.shoulder_pan,
                self.shoulder_lift,
                self.elbow,
                self.wrist_1,
                self.wrist_2,
                self.wrist_3,
            ],
            dtype=float,
        )


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def forward_tcp(q: ArmJoints) -> np.ndarray:
    """TCP position in base_link, metres."""
    q1, q2, q3, q4 = q.shoulder_pan, q.shoulder_lift, q.elbow, q.wrist_1
    r = A2 * np.cos(q2) + A3 * np.cos(q2 + q3) + D_TCP * np.cos(q2 + q3 + q4)
    z = D1 + A2 * np.sin(q2) + A3 * np.sin(q2 + q3) + D_TCP * np.sin(q2 + q3 + q4)
    x = r * np.cos(q1)
    y = r * np.sin(q1)
    return np.array([x, y, z], dtype=float)


def ik_tool_down(x: float, y: float, z: float) -> ArmJoints | None:
    """IK with tool +X along the chain and tool pointing down (chain pitch = −π/2).

    Wrist pitch is locked: q2 + q3 + q4 = −π/2, so the gripper approaches −Z.
    Returns None if the point is outside the planar 2-link workspace.
    """
    q1 = float(np.arctan2(y, x))
    r = float(np.hypot(x, y))
    # With q2+q3+q4 = -pi/2, TCP offset in (r, z) is (0, -D_TCP).
    r_w = r
    z_w = z + D_TCP
    dr = r_w
    dz = z_w - D1
    d2 = dr * dr + dz * dz
    d = float(np.sqrt(d2))
    reach = A2 + A3
    if d > reach - 1e-6 or d < abs(A2 - A3) + 1e-6 or d < 1e-6:
        return None
    cos_elbow = (A2 * A2 + A3 * A3 - d2) / (2.0 * A2 * A3)
    cos_elbow = float(np.clip(cos_elbow, -1.0, 1.0))
    # Elbow-up (negative elbow): typical tabletop fold.
    q3 = -(np.pi - float(np.arccos(cos_elbow)))
    alpha = float(np.arctan2(dz, dr))
    q2 = alpha - float(np.arctan2(A3 * np.sin(q3), A2 + A3 * np.cos(q3)))
    q4 = -np.pi / 2.0 - q2 - q3
    return ArmJoints(
        shoulder_pan=_wrap(q1),
        shoulder_lift=_wrap(q2),
        elbow=_wrap(q3),
        wrist_1=_wrap(q4),
    )


def interpolate_joints(start: ArmJoints, goal: ArmJoints, alpha: float) -> ArmJoints:
    a = float(np.clip(alpha, 0.0, 1.0))
    s = 0.5 - 0.5 * np.cos(np.pi * a)
    v0, v1 = start.vector(), goal.vector()
    delta = (v1 - v0 + np.pi) % (2 * np.pi) - np.pi
    v = v0 + s * delta
    return ArmJoints(*v.tolist())


def _ready_or_fold() -> ArmJoints:
    """Park over the table, not folded into a vertical column."""
    q = ik_tool_down(0.30, 0.0, 0.22)
    if q is not None:
        return q
    return ArmJoints(shoulder_pan=0.0, shoulder_lift=0.70, elbow=-1.40, wrist_1=-0.87)


HOME = _ready_or_fold()
