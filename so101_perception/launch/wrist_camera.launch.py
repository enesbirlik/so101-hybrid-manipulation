"""Wrist camera image + the hand-eye transform gripper_link -> wrist_camera_optical_frame
(+ a cube detector: cubes:=true / aruco for the ArUco cubes, cubes:=tags for stickered wooden cubes, cubes:=wood for plain ones)."""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import EqualsSubstitution, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(get_package_share_directory("so101_perception"), "config")
    with open(os.path.join(config, "wrist_camera_hand_eye.yaml")) as f:
        hand_eye = yaml.safe_load(f)
    t, r = hand_eye["translation"], hand_eye["rotation"]

    return LaunchDescription([
        DeclareLaunchArgument("scale", default_value="0.5", description="published image size relative to 1280x720"),
        DeclareLaunchArgument("fps", default_value="15.0",
                              description="publish rate; the camera delivers 30 fps in good light, ~25 in dim light"),
        DeclareLaunchArgument("camera", default_value="true",
                              description="start the camera node; false when another source publishes the images "
                                          "(the MuJoCo world, so101_sim/so101_sim/world_node.py)"),
        DeclareLaunchArgument("cubes", default_value="false",
                              description="cube detector: false, true/aruco (paper ArUco cubes), tags (wooden cubes with ArUco stickers, "
                                          "config/cubes_wood_tags.yaml) or wood (plain wooden cubes, marker-less); "
                                          "both publish cubes/detections, cubes/tracked, wrist_camera/cubes/compressed"),
        Node(
            package="so101_perception",
            executable="wrist_camera_node.py",
            condition=IfCondition(LaunchConfiguration("camera")),
            parameters=[{
                "calibration_file": os.path.join(config, "wrist_camera_fisheye.yaml"),
                "scale": ParameterValue(LaunchConfiguration("scale"), value_type=float),
                "fps": ParameterValue(LaunchConfiguration("fps"), value_type=float),   # "30" would be an int
            }],
        ),
        Node(
            package="so101_perception",
            executable="cube_detector_node.py",
            condition=IfCondition(PythonExpression(
                ["'", LaunchConfiguration("cubes"), "'.lower() in ('true', '1', 'aruco')"])),
            parameters=[{"secondary_topic": "top_camera/cubes/detections"}],
        ),
        Node(
            package="so101_perception",
            executable="cube_detector_node.py",
            condition=IfCondition(EqualsSubstitution(LaunchConfiguration("cubes"), "tags")),
            parameters=[{"cubes_file": os.path.join(config, "cubes_wood_tags.yaml"),
                         "secondary_topic": "top_camera/cubes/detections"}],
        ),
        Node(
            package="so101_perception",
            executable="wood_cube_detector_node.py",
            condition=IfCondition(EqualsSubstitution(LaunchConfiguration("cubes"), "wood")),
        ),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            arguments=[
                "--x", str(t["x"]), "--y", str(t["y"]), "--z", str(t["z"]),
                "--qx", str(r["x"]), "--qy", str(r["y"]), "--qz", str(r["z"]), "--qw", str(r["w"]),
                "--frame-id", hand_eye["parent_frame"], "--child-frame-id", hand_eye["child_frame"],
            ],
        ),
    ])
