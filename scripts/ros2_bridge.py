#!/usr/bin/env python3
"""
Direct Runner for Humanoid ROS 2 TCP Bridge
==========================================
Usage:
  source /opt/ros/lyrical/setup.bash
  python3 scripts/ros2_bridge.py --robot-ip 192.168.1.100 --port 5000
"""

import sys
import os
import argparse

# Add package root to Python path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "humanoid_ros2"))

import rclpy
from humanoid_ros2.humanoid_tcp_bridge import HumanoidTcpBridge

def main():
    parser = argparse.ArgumentParser(description="Humanoid ROS 2 TCP Bridge")
    parser.add_argument("--robot-ip", default="127.0.0.1", help="Raspberry Pi IP address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Raspberry Pi TCP port (default: 5000)")
    parser.add_argument("--radians", action="store_true", help="Set joint angles in radians instead of degrees")
    args, unknown = parser.parse_known_args()

    # Pass remaining args to ROS 2
    ros_args = [sys.argv[0]] + unknown
    ros_args.extend([
        "--ros-args",
        "-p", f"robot_ip:={args.robot_ip}",
        "-p", f"robot_port:={args.port}",
        "-p", f"use_degrees:={'false' if args.radians else 'true'}",
    ])

    rclpy.init(args=ros_args)
    node = HumanoidTcpBridge()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
