"""Fixed scene camera (a USB webcam beside the arm, Logitech C270 now): the wrist camera node with its
topics renamed to top_camera/*. No calibration yet, so no camera_info and no TF frame: the image is for
viewing (dashboard TOP CAMERA panel) and for recording demos (so101_record_demos --cameras
"wrist,top=/top_camera/image_raw")."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

C270 = "/dev/v4l/by-id/usb-046d_C270_HD_WEBCAM_200901010001-video-index0"


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("device", default_value=C270, description="V4L2 device (MJPG 1280x720)"),
        DeclareLaunchArgument("scale", default_value="0.5", description="published image size relative to 1280x720"),
        DeclareLaunchArgument("fps", default_value="15.0", description="publish rate"),
        Node(
            package="so101_perception",
            executable="wrist_camera_node.py",
            name="top_camera",
            parameters=[{"device": LaunchConfiguration("device"), "scale": LaunchConfiguration("scale"),
                         "fps": LaunchConfiguration("fps"), "frame_id": "top_camera_optical_frame",
                         "rotate_180": False}],
            remappings=[("wrist_camera/image_raw", "top_camera/image_raw"),
                        ("wrist_camera/image_raw/compressed", "top_camera/image_raw/compressed"),
                        ("wrist_camera/camera_info", "top_camera/camera_info"),
                        ("wrist_camera/fov", "top_camera/fov")],
            output="screen",
        ),
    ])
