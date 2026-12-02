import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg_dir = get_package_share_directory("humanoid_ros2")
    default_params_file = os.path.join(pkg_dir, "config", "bridge_params.yaml")

    robot_ip_arg = DeclareLaunchArgument(
        "robot_ip",
        default_value="192.168.1.100",
        description="IP address of Raspberry Pi"
    )

    robot_port_arg = DeclareLaunchArgument(
        "robot_port",
        default_value="5000",
        description="TCP port on Raspberry Pi"
    )

    use_degrees_arg = DeclareLaunchArgument(
        "use_degrees",
        default_value="true",
        description="True for degrees, False for radians"
    )

    node = Node(
        package="humanoid_ros2",
        executable="humanoid_tcp_bridge",
        name="humanoid_tcp_bridge",
        output="screen",
        parameters=[
            default_params_file,
            {
                "robot_ip": LaunchConfiguration("robot_ip"),
                "robot_port": LaunchConfiguration("robot_port"),
                "use_degrees": LaunchConfiguration("use_degrees"),
            }
        ]
    )

    return LaunchDescription([
        robot_ip_arg,
        robot_port_arg,
        use_degrees_arg,
        node,
    ])
