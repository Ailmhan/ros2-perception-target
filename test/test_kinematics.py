import numpy as np

from ros2_perception_target.kinematics import (
    HOME,
    forward_tcp,
    ik_tool_down,
    interpolate_joints,
)


def test_home_fk_is_finite():
    p = forward_tcp(HOME)
    assert p.shape == (3,)
    assert np.all(np.isfinite(p))
    # Parked over the table, not a vertical fold at the origin.
    assert p[0] > 0.20
    assert p[2] > 0.12


def test_home_is_tool_down():
    s = HOME.shoulder_lift + HOME.elbow + HOME.wrist_1
    assert abs(s + np.pi / 2) < 1e-5


def test_ik_roundtrip_table_center():
    target = np.array([0.38, 0.05, 0.10])
    q = ik_tool_down(*target)
    assert q is not None
    p = forward_tcp(q)
    assert np.linalg.norm(p - target) < 0.01


def test_ik_roundtrip_place():
    target = np.array([0.42, 0.16, 0.09])
    q = ik_tool_down(*target)
    assert q is not None
    assert np.linalg.norm(forward_tcp(q) - target) < 0.01


def test_ik_roundtrip_approach():
    target = np.array([0.30, 0.0, 0.21])
    q = ik_tool_down(*target)
    assert q is not None
    assert np.linalg.norm(forward_tcp(q) - target) < 0.01


def test_ik_rejects_too_far():
    assert ik_tool_down(1.5, 0.0, 0.1) is None


def test_ik_rejects_too_close():
    assert ik_tool_down(0.01, 0.0, 0.02) is None


def test_ik_symmetric_y():
    q = ik_tool_down(0.36, -0.08, 0.12)
    assert q is not None
    p = forward_tcp(q)
    assert abs(p[1] + 0.08) < 0.01


def test_workspace_grid_roundtrip():
    # Points the cell actually uses: table grasps and +0.12 m approaches.
    for x in (0.26, 0.32, 0.38, 0.42):
        for y in (-0.10, 0.0, 0.12, 0.16):
            for z in (0.09, 0.21):
                q = ik_tool_down(x, y, z)
                assert q is not None, f"IK miss at {(x, y, z)}"
                err = np.linalg.norm(forward_tcp(q) - np.array([x, y, z]))
                assert err < 0.012, f"FK err {err:.4f} at {(x, y, z)}"


def test_measured_cup_xy_is_reachable():
    # From docs/measurements.json (warm image→target x,y), snapped to table_z.
    for x, y in (
        (0.370, -0.013),
        (0.330, 0.009),
        (0.330, 0.026),
        (0.344, 0.049),
        (0.267, -0.009),
        (0.295, -0.004),
        (0.316, 0.002),
    ):
        for z in (0.09, 0.21):
            q = ik_tool_down(x, y, z)
            assert q is not None, f"IK miss at {(x, y, z)}"


def test_interpolate_endpoints():
    a = ik_tool_down(0.30, 0.0, 0.21)
    b = ik_tool_down(0.42, 0.16, 0.09)
    assert a is not None and b is not None
    p0 = interpolate_joints(a, b, 0.0)
    p1 = interpolate_joints(a, b, 1.0)
    assert np.allclose(p0.vector(), a.vector())
    assert np.allclose(p1.vector(), b.vector())
