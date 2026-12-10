"""Vision-guided pick cell: detect cup → TF target → scripted pick-and-place."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _setup(context, *args, **kwargs):
    pkg = FindPackageShare("ros2_perception_target")
    rviz_cfg = PathJoinSubstitution([pkg, "rviz", "pick_cell.rviz"])
    urdf_file = PathJoinSubstitution([pkg, "urdf", "pick_cell.urdf"]).perform(context)
    params = PathJoinSubstitution([pkg, "config", "params.yaml"])

    with open(urdf_file, encoding="utf-8") as handle:
        robot_description = handle.read()

    image_dir = LaunchConfiguration("image_dir").perform(context)
    model_path = LaunchConfiguration("model_path").perform(context)
    class_id = int(LaunchConfiguration("class_id").perform(context))

    replay_params = [params]
    detector_params = [params, {"class_id": class_id}]
    target_params = [params, {"cup_class_id": class_id}]
    if image_dir:
        replay_params = [params, {"image_dir": image_dir}]
    if model_path:
        detector_params = [params, {"model_path": model_path, "class_id": class_id}]

    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            parameters=[{"robot_description": robot_description}],
        ),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="camera_optical_tf",
            arguments=[
                "--x", "0", "--y", "0", "--z", "0",
                "--roll", "-1.5707963", "--pitch", "0", "--yaw", "-1.5707963",
                "--frame-id", "camera_link",
                "--child-frame-id", "camera_optical_frame",
            ],
        ),
        Node(
            package="ros2_perception_target",
            executable="image_replay",
            name="image_replay",
            parameters=replay_params,
        ),
        Node(
            package="ros2_perception_target",
            executable="detector",
            name="detector",
            parameters=detector_params,
        ),
        Node(
            package="ros2_perception_target",
            executable="target_tf",
            name="target_tf",
            parameters=target_params,
        ),
        Node(
            package="ros2_perception_target",
            executable="pick_place",
            name="pick_place",
            parameters=[params],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_cfg],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument("image_dir", default_value=""),
            DeclareLaunchArgument("model_path", default_value=""),
            DeclareLaunchArgument(
                "class_id",
                default_value="41",
                description="COCO class id for YOLOv8n (41=cup, 39=bottle)",
            ),
            OpaqueFunction(function=_setup),
        ]
    )
