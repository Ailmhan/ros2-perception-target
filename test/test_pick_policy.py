from ros2_perception_target.kinematics import HOME
from ros2_perception_target.pick_policy import CellConfig, PickPolicy


def _run_until(policy: PickPolicy, pred, max_s: float = 20.0, dt: float = 0.05) -> str:
    t = 0.0
    last = policy.act(dt)
    while t < max_s:
        last = policy.act(dt)
        t += dt
        if pred(last):
            return last.state
    return last.state


def test_in_workspace_target_starts_wait():
    p = PickPolicy(CellConfig(stable_frames=2))
    p.observe_target(0.36, 0.02)
    p.observe_target(0.36, 0.02)
    assert p.state == "WAIT_TARGET"


def test_out_of_workspace_stays_home():
    p = PickPolicy()
    p.observe_target(1.2, 0.0)
    p.observe_target(1.2, 0.0)
    assert p.state == "HOME"


def test_low_score_ignored():
    p = PickPolicy(CellConfig(min_score=0.5, stable_frames=1))
    p.observe_target(0.36, 0.02, score=0.1)
    assert p.state == "HOME"


def test_full_cycle_returns_home():
    p = PickPolicy(CellConfig(move_seconds=0.15, dwell_seconds=0.05, stable_frames=1))
    p.observe_target(0.36, 0.04)
    end = _run_until(p, lambda a: a.event == "cycle_done")
    assert end == "HOME"
    assert len(p.trace.cycles) == 1
    assert p.q.shoulder_pan == HOME.shoulder_pan


def test_ik_fail_counts():
    p = PickPolicy(CellConfig(stable_frames=1, table_z=2.5))  # unreachable height
    p.observe_target(0.36, 0.04)
    p.act(0.05)
    assert p.trace.ik_fails == 1
    assert p.state == "HOME"


def test_abort_returns_home():
    p = PickPolicy(CellConfig(move_seconds=2.0, stable_frames=1))
    p.observe_target(0.36, 0.04)
    p.act(0.05)  # WAIT → TO_APPROACH
    p.abort()
    end = _run_until(p, lambda a: a.state == "HOME", max_s=8.0)
    assert end == "HOME"
    assert p.trace.aborts == 1
