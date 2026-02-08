from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'grounded_dino_ros'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # 🔥 Launch 파일 추가
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'dino_node = grounded_dino_ros.dino_node:main',
            'sam_node = grounded_dino_ros.sam_node:main',
            'grounded_sam_node = grounded_dino_ros.grounded_sam_node:main',
            'grounded_sam_node_gh = grounded_dino_ros.grounded_sam_node_gh:main',
            'grounded_sam_jh = grounded_dino_ros.grounded_sam_jh:main',
            'empty_seat = grounded_dino_ros.empty_seat_test:main',
            'carrying_bag = grounded_dino_ros.carrying_bag:main',
            'sprite = grounded_dino_ros.sprite:main',
        ],
    },
)