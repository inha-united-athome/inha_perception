from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'human_utils'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nvidia',
    maintainer_email='nvidia@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'human_state_detector_git_node = human_utils.human_state_detector2:main',
            'hand_up_publisher = human_utils.hand_up_publisher:main',
            'hand_up_pose_sampler_node = human_utils.handup_sampler:main',
            'human_following_node = human_utils.human_following_node:main',
            'visual_align_node = human_utils.visual_align:main',
        ],
    },
)
