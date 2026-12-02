#!/usr/bin/env python3
"""
Humanoid Robot - ROS 2 TCP Bridge Node
======================================
Runs on laptop. Bridges ROS 2 topics and services to Raspberry Pi over TCP.

Subscribed Topics:
  - /joint_commands (sensor_msgs/msg/JointState)
    Joint names and target angles.
  - /humanoid/command (std_msgs/msg/String)
    Commands like "stand", "home", "release", "ping", or raw JSON strings.

Published Topics:
  - /humanoid/connected (std_msgs/msg/Bool)
    True if connected to Raspberry Pi TCP server.
  - /humanoid/feedback (std_msgs/msg/String)
    JSON responses received from the Raspberry Pi.
  - /joint_states (sensor_msgs/msg/JointState)
    Current joint positions of the humanoid.

Services:
  - /humanoid/stand (std_srvs/srv/Trigger)
  - /humanoid/release (std_srvs/srv/Trigger)
  - /humanoid/ping (std_srvs/srv/Trigger)
"""

import math
import json
import time
import socket
import select
import threading
import queue
from typing import Dict, Any, Optional

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String, Bool
from std_srvs.srv import Trigger


class HumanoidTcpBridge(Node):
    def __init__(self, node_name: str = "humanoid_tcp_bridge"):
        super().__init__(node_name)

        # Declare ROS 2 Parameters
        self.declare_parameter("robot_ip", "127.0.0.1")
        self.declare_parameter("robot_port", 5000)
        self.declare_parameter("use_degrees", True)
        self.declare_parameter("reconnect_interval", 2.0)
        self.declare_parameter("socket_timeout", 2.0)
        self.declare_parameter("publish_rate", 20.0)

        # Read Parameters
        self.robot_ip = self.get_parameter("robot_ip").get_parameter_value().string_value
        self.robot_port = self.get_parameter("robot_port").get_parameter_value().integer_value
        self.use_degrees = self.get_parameter("use_degrees").get_parameter_value().bool_value
        self.reconnect_interval = self.get_parameter("reconnect_interval").get_parameter_value().double_value
        self.socket_timeout = self.get_parameter("socket_timeout").get_parameter_value().double_value
        self.publish_rate = self.get_parameter("publish_rate").get_parameter_value().double_value

        self.get_logger().info(f"Humanoid TCP Bridge starting. Target: {self.robot_ip}:{self.robot_port}")
        self.get_logger().info(f"Input angles interpreted as: {'Degrees' if self.use_degrees else 'Radians'}")

        # State tracking
        self.is_connected = False
        self.sock: Optional[socket.socket] = None
        self.send_queue = queue.Queue(maxsize=100)
        self.joint_positions: Dict[str, float] = {}

        # ROS 2 Subscriptions
        self.joint_sub = self.create_subscription(
            JointState,
            "/joint_commands",
            self._joint_commands_callback,
            10
        )
        self.command_sub = self.create_subscription(
            String,
            "/humanoid/command",
            self._command_callback,
            10
        )

        # ROS 2 Publishers
        self.conn_pub = self.create_publisher(Bool, "/humanoid/connected", 10)
        self.feedback_pub = self.create_publisher(String, "/humanoid/feedback", 10)
        self.joint_state_pub = self.create_publisher(JointState, "/joint_states", 10)

        # ROS 2 Services
        self.stand_srv = self.create_service(Trigger, "/humanoid/stand", self._stand_service_callback)
        self.release_srv = self.create_service(Trigger, "/humanoid/release", self._release_service_callback)
        self.ping_srv = self.create_service(Trigger, "/humanoid/ping", self._ping_service_callback)

        # Timers
        self.timer = self.create_timer(1.0 / max(1.0, self.publish_rate), self._publish_status_callback)

        # Background Network Worker Thread
        self.worker_running = True
        self.network_thread = threading.Thread(target=self._network_worker, daemon=True)
        self.network_thread.start()

    # ---------------- Network Worker ----------------

    def _network_worker(self):
        """Dedicated thread for non-blocking TCP socket communication and auto-reconnection."""
        recv_buffer = b""

        while self.worker_running:
            if not self.is_connected:
                # Attempt connection
                try:
                    self.get_logger().info(f"Connecting to humanoid at {self.robot_ip}:{self.robot_port}...")
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.settimeout(self.socket_timeout)
                    s.connect((self.robot_ip, self.robot_port))
                    s.setblocking(False)
                    self.sock = s
                    self.is_connected = True
                    recv_buffer = b""
                    self.get_logger().info("Connected successfully to humanoid robot!")
                except Exception as e:
                    self.is_connected = False
                    self.sock = None
                    self.get_logger().warn(f"Connection failed ({e}). Retrying in {self.reconnect_interval:.1f}s...")
                    time.sleep(self.reconnect_interval)
                    continue

            # Connected - Handle I/O
            try:
                # 1. Send pending messages from queue
                while not self.send_queue.empty():
                    try:
                        msg_data = self.send_queue.get_nowait()
                    except queue.Empty:
                        break

                    payload = (json.dumps(msg_data) + "\n").encode("utf-8")
                    self.sock.sendall(payload)

                # 2. Check for incoming responses
                rlist, _, _ = select.select([self.sock], [], [], 0.05)
                if rlist:
                    data = self.sock.recv(4096)
                    if not data:
                        raise ConnectionResetError("Server closed connection.")
                    recv_buffer += data

                    while b"\n" in recv_buffer:
                        line, recv_buffer = recv_buffer.split(b"\n", 1)
                        line = line.strip()
                        if line:
                            self._handle_server_response(line.decode("utf-8", errors="ignore"))

            except (socket.error, ConnectionResetError, BrokenPipeError) as e:
                self.get_logger().warn(f"TCP socket error: {e}. Reconnecting...")
                self._disconnect()
                time.sleep(self.reconnect_interval)
            except Exception as e:
                self.get_logger().error(f"Unexpected error in network worker: {e}")
                time.sleep(0.1)

    def _disconnect(self):
        self.is_connected = False
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def _handle_server_response(self, text: str):
        """Processes server responses and publishes feedback."""
        try:
            resp = json.loads(text)
            msg = String()
            msg.data = text
            self.feedback_pub.publish(msg)

            if resp.get("status") == "error":
                self.get_logger().error(f"Robot Server Error: {resp.get('message')}")
        except Exception as e:
            self.get_logger().warn(f"Failed to parse server response '{text}': {e}")

    # ---------------- Command Senders ----------------

    def send_tcp_command(self, cmd_dict: Dict[str, Any]) -> bool:
        """Pushes a command dictionary onto the send queue."""
        if not self.is_connected:
            self.get_logger().warn("Cannot send command: not connected to humanoid robot.")
            return False

        try:
            self.send_queue.put_nowait(cmd_dict)
            return True
        except queue.Full:
            self.get_logger().warn("Command send queue is full! Dropping packet.")
            return False

    # ---------------- ROS 2 Callbacks ----------------

    def _joint_commands_callback(self, msg: JointState):
        """Handles incoming joint angles from /joint_commands."""
        if not msg.name or not msg.position:
            return

        targets = {}
        for name, pos in zip(msg.name, msg.position):
            # Convert radians to degrees if configured
            angle_deg = pos if self.use_degrees else math.degrees(pos)
            targets[name] = float(angle_deg)
            self.joint_positions[name] = angle_deg

        self.send_tcp_command({"cmd": "joints", "joints": targets})

    def _command_callback(self, msg: String):
        """Handles string commands from /humanoid/command."""
        raw = msg.data.strip()
        if not raw:
            return

        # Check if raw JSON was sent
        if raw.startswith("{") and raw.endswith("}"):
            try:
                cmd_dict = json.loads(raw)
                self.send_tcp_command(cmd_dict)
                return
            except json.JSONDecodeError:
                pass

        # Text shortcuts
        low = raw.lower()
        if low in ("stand", "home"):
            self.send_tcp_command({"cmd": "stand"})
        elif low == "release":
            self.send_tcp_command({"cmd": "release"})
        elif low == "ping":
            self.send_tcp_command({"cmd": "ping"})
        else:
            self.get_logger().warn(f"Unrecognized command: '{raw}'. Supported: 'stand', 'release', 'ping', or JSON.")

    def _publish_status_callback(self):
        """Periodically publishes connection status and joint states."""
        # 1. Connection status
        conn_msg = Bool()
        conn_msg.data = self.is_connected
        self.conn_pub.publish(conn_msg)

        # 2. Joint states
        if self.joint_positions:
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            for name, angle_deg in self.joint_positions.items():
                js.name.append(name)
                # In JointState, convention is radians
                js.position.append(angle_deg if self.use_degrees else math.radians(angle_deg))
            self.joint_state_pub.publish(js)

    # ---------------- ROS 2 Services ----------------

    def _stand_service_callback(self, request, response):
        success = self.send_tcp_command({"cmd": "stand"})
        response.success = success
        response.message = "Stand command sent." if success else "Not connected to robot."
        return response

    def _release_service_callback(self, request, response):
        success = self.send_tcp_command({"cmd": "release"})
        response.success = success
        response.message = "Release command sent." if success else "Not connected to robot."
        return response

    def _ping_service_callback(self, request, response):
        success = self.send_tcp_command({"cmd": "ping"})
        response.success = success
        response.message = "Ping sent." if success else "Not connected to robot."
        return response

    def destroy_node(self):
        self.worker_running = False
        self._disconnect()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    bridge_node = HumanoidTcpBridge()

    try:
        rclpy.spin(bridge_node)
    except KeyboardInterrupt:
        pass
    finally:
        bridge_node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
