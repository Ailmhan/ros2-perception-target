from ros2_perception_target.geometry import BBox, CameraIntrinsics, bbox_to_optical_xyz


def test_centered_bbox_has_xy_near_zero():
    K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
    # 100 px tall cup, 0.10 m high → z = 0.10 * 500 / 100 = 0.5 m
    bbox = BBox(x1=270, y1=190, x2=370, y2=290)
    x, y, z = bbox_to_optical_xyz(bbox, K, object_height_m=0.10)
    assert abs(x) < 1e-6
    assert abs(y) < 1e-6
    assert abs(z - 0.5) < 1e-9


def test_right_of_center_is_positive_x():
    K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
    bbox = BBox(x1=370, y1=190, x2=470, y2=290)
    x, y, z = bbox_to_optical_xyz(bbox, K, object_height_m=0.10)
    assert x > 0
    assert abs(y) < 1e-6
    assert z > 0
