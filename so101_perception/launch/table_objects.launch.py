"""Socks and tag cubes from the fixed top camera -> /table_objects (scripts/table_objects_node.py).

Next to demo.launch.py top_camera:=true, which runs the camera; camera:=true starts the camera here instead.
A new reference of the empty table: ros2 service call /capture_table_reference std_srvs/srv/Trigger"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("so101_perception")
    return LaunchDescription([
        DeclareLaunchArgument("camera", default_value="false", description="also start the top camera"),
        DeclareLaunchArgument("calibration_file", default_value=os.path.join(share, "config", "top_camera.yaml"),
                              description="pose and focal length of the top camera"),
        DeclareLaunchArgument("reference_image", default_value="~/.ros/so101_table_reference.png",
                              description="picture of the empty table (capture_table_reference writes it)"),
        DeclareLaunchArgument("image_topic", default_value="top_camera/image_full/compressed"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, "launch", "top_camera.launch.py")),
            condition=IfCondition(LaunchConfiguration("camera"))),
        Node(
            package="so101_perception",
            executable="table_objects_node.py",
            name="table_objects",
            parameters=[{"calibration_file": LaunchConfiguration("calibration_file"),
                         "reference_image": LaunchConfiguration("reference_image"),
                         "image_topic": LaunchConfiguration("image_topic")}],
            output="screen",
        ),
    ])
