import os
from glob import glob
from setuptools import setup

package_name = "humanoid_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="pagarao",
    maintainer_email="pagarao@humanoid.local",
    description="ROS 2 TCP Bridge for Humanoid Robot",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "humanoid_tcp_bridge = humanoid_ros2.humanoid_tcp_bridge:main",
        ],
    },
)
