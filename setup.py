from glob import glob
import os

from setuptools import find_packages, setup

package_name = "ros2_perception_target"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
        (os.path.join("share", package_name, "models"), glob("models/README.md")),
        (os.path.join("share", package_name, "data/eval"), glob("data/eval/*.json")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Alimhan Nurekenov",
    maintainer_email="alimhannurekenov@gmail.com",
    description="ROS 2 Jazzy: cup detection to a TF target in the robot frame",
    license="MIT",
    entry_points={
        "console_scripts": [
            "image_replay = ros2_perception_target.image_replay_node:main",
            "detector = ros2_perception_target.detector_node:main",
            "target_tf = ros2_perception_target.target_tf_node:main",
            "scripted_motion = ros2_perception_target.scripted_motion_node:main",
            "pick_place = ros2_perception_target.pick_place_node:main",
            "measure_latency = ros2_perception_target.measure_latency_node:main",
            "measure_cycles = ros2_perception_target.measure_cycles_node:main",
        ],
    },
)
