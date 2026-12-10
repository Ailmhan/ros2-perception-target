"""Classical pick policy: observation → action.

This is a finite-state pick policy with table-plane snap, closed-form IK,
workspace gating, IK jitter retries, and abort. It is **not** a learned
policy: no weights, no RL, no imitation. Same interface a learned policy
would have (observe / act), so the ROS node stays a thin I/O shell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ros2_perception_target.kinematics import HOME, ArmJoints, ik_tool_down, interpolate_joints

GRIP_OPEN = 0.038
GRIP_CLOSED = 0.012

# Small XY offsets tried when the first IK call misses (table edge / reach).
IK_JITTER = ((0.0, 0.0), (0.02, 0.0), (-0.02, 0.0), (0.0, 0.02), (0.0, -0.02), (0.015, 0.015))


@dataclass(frozen=True)
class CellConfig:
    table_z: float = 0.09
    approach_z: float = 0.12
    place: tuple[float, float, float] = (0.42, 0.16, 0.09)
    x_range: tuple[float, float] = (0.24, 0.50)
    y_range: tuple[float, float] = (-0.16, 0.16)
    move_seconds: float = 1.2
    dwell_seconds: float = 0.2
    stable_frames: int = 2
    lost_target_s: float = 2.0
    min_score: float = 0.35


@dataclass
class PolicyAction:
    joints: ArmJoints
    gripper: float
    state: str
    cycle_ms: float | None = None
    event: str | None = None  # ik_fail | abort | cycle_done | lost_target


@dataclass
class PolicyTrace:
    events: list[str] = field(default_factory=list)
    cycles: list[float] = field(default_factory=list)
    ik_fails: int = 0
    aborts: int = 0


def _ik_with_jitter(x: float, y: float, z: float) -> ArmJoints | None:
    for dx, dy in IK_JITTER:
        q = ik_tool_down(x + dx, y + dy, z)
        if q is not None:
            return q
    return None


def in_workspace(x: float, y: float, cfg: CellConfig) -> bool:
    return cfg.x_range[0] <= x <= cfg.x_range[1] and cfg.y_range[0] <= y <= cfg.y_range[1]


class PickPolicy:
    """π(obs) → (joints, gripper). Classical. Not trained."""

    def __init__(self, cfg: CellConfig | None = None) -> None:
        self.cfg = cfg or CellConfig()
        self.reset()

    def reset(self) -> None:
        self.state = "HOME"
        self.q = HOME
        self.grip = GRIP_OPEN
        self.t = 0.0
        self.start = HOME
        self.goal = HOME
        self.pick_xy: tuple[float, float] | None = None
        self.last_xy: tuple[float, float] | None = None
        self.stable = 0
        self.cycle_t = 0.0
        self.time_since_target = 0.0
        self.q_app = HOME
        self.q_pick = HOME
        self.q_place_app = HOME
        self.q_place = HOME
        self.trace = PolicyTrace()
        self._aborting = False

    def observe_target(self, x: float, y: float, score: float = 1.0) -> None:
        if self.state not in ("HOME", "WAIT_TARGET"):
            return
        if score < self.cfg.min_score or not in_workspace(x, y, self.cfg):
            self.stable = 0
            return
        self.time_since_target = 0.0
        if self.last_xy is not None and _near(self.last_xy, (x, y), 0.03):
            self.stable += 1
        else:
            self.stable = 1
        self.last_xy = (x, y)
        if self.stable >= self.cfg.stable_frames:
            self.pick_xy = (x, y)
            if self.state == "HOME":
                self.state = "WAIT_TARGET"

    def abort(self) -> None:
        self._aborting = True
        self.trace.aborts += 1
        self.trace.events.append("abort")

    def act(self, dt: float) -> PolicyAction:
        event: str | None = None
        cycle_ms: float | None = None

        if self._aborting and self.state not in ("TO_HOME", "HOME"):
            self._begin(HOME, "TO_HOME")
            self._aborting = False
            event = "abort"

        if self.state == "WAIT_TARGET":
            self.time_since_target += dt
            if self.pick_xy is None or self.time_since_target > self.cfg.lost_target_s:
                self.state = "HOME"
                self.pick_xy = None
                self.stable = 0
                event = "lost_target"
            else:
                planned = self._plan(self.pick_xy)
                if planned is None:
                    self.trace.ik_fails += 1
                    self.trace.events.append("ik_fail")
                    self.pick_xy = None
                    self.stable = 0
                    self.state = "HOME"
                    event = "ik_fail"
                else:
                    self.q_app, self.q_pick, self.q_place_app, self.q_place = planned
                    self.cycle_t = 0.0
                    self._begin(self.q_app, "TO_APPROACH")

        elif self.state in ("TO_APPROACH", "TO_GRASP", "LIFT", "TO_PLACE_APP", "TO_PLACE", "TO_HOME"):
            self.t += dt
            self.cycle_t += dt
            alpha = min(self.t / self.cfg.move_seconds, 1.0)
            self.q = interpolate_joints(self.start, self.goal, alpha)
            if alpha >= 1.0:
                if self.state == "TO_APPROACH":
                    self._begin(self.q_pick, "TO_GRASP")
                elif self.state == "TO_GRASP":
                    self.state = "CLOSE"
                    self.t = 0.0
                elif self.state == "LIFT":
                    self._begin(self.q_place_app, "TO_PLACE_APP")
                elif self.state == "TO_PLACE_APP":
                    self._begin(self.q_place, "TO_PLACE")
                elif self.state == "TO_PLACE":
                    self.state = "OPEN"
                    self.t = 0.0
                elif self.state == "TO_HOME":
                    cycle_ms = self.cycle_t * 1000.0
                    if cycle_ms > 1.0 and not event:
                        self.trace.cycles.append(cycle_ms)
                        event = "cycle_done"
                    self.pick_xy = None
                    self.stable = 0
                    self.last_xy = None
                    self.state = "HOME"
                    self.q = HOME
                    self.grip = GRIP_OPEN
                    self.cycle_t = 0.0

        elif self.state == "CLOSE":
            self.t += dt
            self.cycle_t += dt
            self.grip = _lerp(GRIP_OPEN, GRIP_CLOSED, min(self.t / self.cfg.dwell_seconds, 1.0))
            if self.t >= self.cfg.dwell_seconds:
                assert self.pick_xy is not None
                lift = (
                    self.pick_xy[0],
                    self.pick_xy[1],
                    self.cfg.table_z + self.cfg.approach_z,
                )
                q_lift = _ik_with_jitter(*lift) or self.q_app
                self._begin(q_lift, "LIFT")

        elif self.state == "OPEN":
            self.t += dt
            self.cycle_t += dt
            self.grip = _lerp(GRIP_CLOSED, GRIP_OPEN, min(self.t / self.cfg.dwell_seconds, 1.0))
            if self.t >= self.cfg.dwell_seconds:
                self._begin(HOME, "TO_HOME")

        elif self.state == "HOME":
            self.q = HOME
            self.grip = GRIP_OPEN

        return PolicyAction(
            joints=self.q, gripper=self.grip, state=self.state, cycle_ms=cycle_ms, event=event
        )

    def _plan(
        self, xy: tuple[float, float]
    ) -> tuple[ArmJoints, ArmJoints, ArmJoints, ArmJoints] | None:
        pick = (xy[0], xy[1], self.cfg.table_z)
        approach = (pick[0], pick[1], pick[2] + self.cfg.approach_z)
        place = self.cfg.place
        place_app = (place[0], place[1], place[2] + self.cfg.approach_z)
        q_app = _ik_with_jitter(*approach)
        q_pick = _ik_with_jitter(*pick)
        q_place_app = _ik_with_jitter(*place_app)
        q_place = _ik_with_jitter(*place)
        if None in (q_app, q_pick, q_place_app, q_place):
            return None
        return q_app, q_pick, q_place_app, q_place  # type: ignore[return-value]

    def _begin(self, goal: ArmJoints, state: str) -> None:
        self.start = self.q
        self.goal = goal
        self.t = 0.0
        self.state = state


def _near(a: tuple[float, float], b: tuple[float, float], tol: float) -> bool:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= tol * tol


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * min(max(t, 0.0), 1.0)


def cosine_alpha(t: float, duration: float) -> float:
    a = min(max(t / duration, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * a)
