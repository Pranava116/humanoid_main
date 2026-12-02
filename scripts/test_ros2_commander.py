#!/usr/bin/env python3
"""
Test Commander for Humanoid ROS 2 Bridge
=======================================
Sends joint commands or motion commands to test the ROS 2 <-> TCP bridge.

Usage:
  # Send stand command
  python3 scripts/test_ros2_commander.py --stand

  # Send release command
  python3 scripts/test_ros2_commander.py --release

  # Bend both knees to 25 degrees
  python3 scripts/test_ros2_commander.py --joints R_knee=25.0 L_knee=25.0

  # Move single joint
  python3 scripts/test_ros2_commander.py --joint R_hip_pitch --angle 15.0
"""

import sys
import time
import argparse
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String


class CommanderNode(Node):
    def __init__(self):
        super().__init__("humanoid_test_commander")
        self.joint_pub = self.create_publisher(JointState, "/joint_commands", 10)
        self.cmd_pub = self.create_publisher(String, "/humanoid/command", 10)

    def send_command(self, cmd_text: str):
        msg = String()
        msg.data = cmd_text
        self.cmd_pub.publish(msg)
        self.get_logger().info(f"Published command: '{cmd_text}'")

    def send_joints(self, joint_dict: dict):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        for name, angle in joint_dict.items():
            msg.name.append(name)
            msg.position.append(float(angle))
        self.joint_pub.publish(msg)
        self.get_logger().info(f"Published joints: {joint_dict}")


def main():
    parser = argparse.ArgumentParser(description="Humanoid ROS 2 Test Commander")
    parser.add_argument("--stand", action="store_true", help="Send stand command")
    parser.add_argument("--release", action="store_true", help="Send release command")
    parser.add_argument("--ping", action="store_true", help="Send ping command")
    parser.add_argument("--joint", help="Joint name (e.g., R_knee)")
    parser.add_argument("--angle", type=float, help="Angle in degrees")
    parser.add_argument("--joints", nargs="*", help="Key=value pairs, e.g. R_knee=20 L_knee=20")
    args = parser.parse_args()

    rclpy.init()
    node = CommanderNode()

    # Allow publisher connection to establish
    time.sleep(0.5)

    if args.stand:
        node.send_command("stand")
    elif args.release:
        node.send_command("release")
    elif args.ping:
        node.send_command("ping")
    elif args.joint and args.angle is not None:
        node.send_joints({args.joint: args.angle})
    elif args.joints:
        targets = {}
        for item in args.joints:
            k, v = item.split("=")
            targets[k.strip()] = float(v.strip())
        node.send_joints(targets)
    else:
        print("No command specified. Use --stand, --release, --joint <name> --angle <deg>, or --joints k=v")

    time.sleep(0.5)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
