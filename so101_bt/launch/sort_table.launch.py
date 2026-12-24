"""The whole sorting stack: control, move_group, top camera and /table_objects (real arm) or a FAKE table (mock), the
table_sort node, and (run:=true) the tree that uses it.

Mock arm, FAKE table and objects: on a ROS domain of its own (refused on domain 0)
  ROS_DOMAIN_ID=53 ros2 launch so101_bt sort_table.launch.py run:=true
REAL ARM: on the default domain
  ROS_DOMAIN_ID=0 ros2 launch so101_bt sort_table.launch.py mock:=false               # dry: 4 cm up, jaws stay open
  ROS_DOMAIN_ID=0 ros2 launch so101_bt sort_table.launch.py mock:=false dry:=false    # for good
  ... control:=false      demo.launch.py runs already (control, move_group, top_camera:=true): not started again
  ... perception:=false   table_objects.launch.py runs already

Without run:=true nothing moves until the tree is started:
  install/so101_bt/lib/so101_bt/so101_bt_run <share of so101_bt>/trees/sort_table.xml
Stop the arm at any time with `so101_sort stop`."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def check_domain(context):
    mock = LaunchConfiguration("mock").perform(context).lower() in ("true", "1")
    if mock and os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
        raise RuntimeError("a mock run on ROS domain 0, where the real arm lives: export ROS_DOMAIN_ID=53, or say mock:=false")


def generate_launch_description():
    arg = LaunchConfiguration
    mock = PythonExpression(["'", arg("mock"), "'.lower() in ('true', '1')"])
    real = PythonExpression(["'", arg("mock"), "'.lower() not in ('true', '1')"])
    return LaunchDescription([
        DeclareLaunchArgument("mock", default_value="true", description="simulated servos and a FAKE table; false: the REAL ARM"),
        DeclareLaunchArgument("dry", default_value=real,
                              description="every motion a few cm up, jaws never close (default: true on the real arm)"),
        DeclareLaunchArgument("control", default_value="true", description="start control and move_group (demo.launch.py)"),
        DeclareLaunchArgument("start_top_camera", default_value=arg("control"), description="real arm: start the top camera"),
        DeclareLaunchArgument("perception", default_value="true", description="real arm: start the /table_objects node"),
        DeclareLaunchArgument("run", default_value="false", description="start sorting once everything is up"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("scenario", default_value="", description="mock: JSON list of objects (fake_sort_world.py)"),
        DeclareLaunchArgument("params_file", default_value=PathJoinSubstitution(
            [FindPackageShare("so101_manipulation"), "config", "sort_table.yaml"])),
        OpaqueFunction(function=check_domain),
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare("so101_moveit_config"), "launch", "demo.launch.py"]),
            launch_arguments={"use_mock_hardware": arg("mock"), "sim_servo": arg("mock"), "rviz": arg("rviz"),
                              "camera": "false", "top_camera": "false"}.items(),       # camera = the one on the wrist
            condition=IfCondition(arg("control")),
        ),
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare("so101_perception"), "launch", "table_objects.launch.py"]),
            launch_arguments={"camera": arg("start_top_camera")}.items(),
            condition=IfCondition(PythonExpression([real, " and '", arg("perception"), "'.lower() in ('true', '1')"])),
        ),
        Node(package="so101_manipulation", executable="fake_sort_world", output="screen", condition=IfCondition(mock),
             parameters=[{"scenario": ParameterValue(arg("scenario"), value_type=str)}]),
        Node(package="so101_manipulation", executable="table_sort", name="table_sort", output="screen",
             parameters=[arg("params_file"), {"dry": ParameterValue(arg("dry"), value_type=bool),
                                              "expect_mock": ParameterValue(mock, value_type=bool)},
                         {"held_current_ma": ParameterValue(PythonExpression(["100.0 if ", mock, " else 12.0"]), value_type=float)}]),
        TimerAction(period=12.0, condition=IfCondition(arg("run")), actions=[
            Node(package="so101_bt", executable="so101_bt_run", output="screen",
                 arguments=[PathJoinSubstitution([FindPackageShare("so101_bt"), "trees", "sort_table.xml"])])]),
    ])
