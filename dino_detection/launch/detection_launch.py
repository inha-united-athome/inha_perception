# launch/detection_launch.py
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        # Empty Seat Detector
        Node(
            package='grounded_dino_ros',
            executable='empty_seat',
            name='empty_seat_detector',
            output='screen'
        ),
        # Bag Detector
        Node(
            package='grounded_dino_ros',
            executable='carrying_bag',
            name='bag_detector',
            output='screen'
        ),
        # Sprite Detector
        Node(
            package='grounded_dino_ros',
            executable='sprite',
            name='sprite_detector',
            output='screen'
        ),
    ])