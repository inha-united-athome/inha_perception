from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition

def generate_launch_description():

    handup_detector = Node(
        package="human_utils",
        executable="human_state_detector_git_node",
        name="human_state_detector",
        output="screen",
        parameters=[{
            "image_topic": "/camera/camera_head/color/image_raw/compressed",
            "camera_info_topic": "/camera/camera_head/color/camera_info",
            "depth_topic": "/camera/camera_head/aligned_depth_to_color/image_raw",
            "camera_frame": "camera_head_color_optical_frame",

        }],
    )

    goal_publisher = Node(
        package="human_utils",
        executable="hand_up_publisher",
        name="handup_goal_publisher",
        output="screen",
        parameters=[{
            "image_topic": "/camera/camera_head/color/image_raw/compressed",
        }],
    )

    sampling_node = Node(
        package="human_utils",
        executable="hand_up_pose_sampler_node",
        name="handup_sampler",
        output="screen",
        parameters=[{
            
        }],
    )

    visual_align_node = Node(
        package="human_utils",
        executable="visual_align_node",
        name="visual_align_node",
        output="screen",
        parameters=[{
            "camera_topic": "/camera/camera_head/color/image_raw/compressed",

        }],        
    )

    return LaunchDescription([
        handup_detector,
        goal_publisher,
        sampling_node,
        visual_align_node,

    ])
