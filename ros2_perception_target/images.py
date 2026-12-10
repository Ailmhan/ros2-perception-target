"""BGR numpy arrays ↔ sensor_msgs/Image without cv_bridge.

cv_bridge on Jazzy is built against NumPy 1.x. Ultralytics pulls NumPy 2.x.
Manual conversion keeps the node running on this mix.
"""

from __future__ import annotations

import numpy as np
from sensor_msgs.msg import Image
from std_msgs.msg import Header


def bgr_to_imgmsg(bgr: np.ndarray, header: Header | None = None) -> Image:
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 BGR, got {bgr.shape}")
    msg = Image()
    if header is not None:
        msg.header = header
    msg.height = int(bgr.shape[0])
    msg.width = int(bgr.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = bgr.tobytes()
    return msg


def imgmsg_to_bgr(msg: Image) -> np.ndarray:
    if msg.encoding not in ("bgr8", "rgb8", "8UC3"):
        raise ValueError(f"unsupported encoding {msg.encoding}")
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    image = arr.reshape((msg.height, msg.width, 3))
    if msg.encoding == "rgb8":
        return image[:, :, ::-1].copy()
    return image
