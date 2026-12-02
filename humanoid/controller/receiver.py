#!/usr/bin/env python3
"""
Humanoid Robot - TCP Command Receiver (Raspberry Pi end)
=========================================================
Listens for JSON commands from the ROS 2 laptop over TCP and drives PCA9685 servos.
Supports:
  - Single joint move:   {"cmd": "joint", "joint": "R_knee", "angle": 20.0}
  - Multi-joint move:    {"cmd": "joints", "joints": {"R_knee": 20.0, "L_knee": 20.0}}
  - Direct channel move: {"cmd": "channels", "channels": {"8": 20.0}}
  - Stand / Home pose:   {"cmd": "stand"} or {"cmd": "home"}
  - Release servos:      {"cmd": "release"}
  - State inquiry:       {"cmd": "get_state"}
  - Ping / Heartbeat:    {"cmd": "ping"}
  - Legacy format:       {"joint": "R_knee", "angle": 20.0}
"""

import sys
import os
import json
import socket
import argparse
import logging
from typing import Dict, Any, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("HumanoidReceiver")

# Default Network configuration
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5000

# PCA9685 I2C bus (software I2C overlay: dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=23,i2c_gpio_scl=24)
DEFAULT_I2C_BUS = 3

# Servo default center
SERVO_CENTER = 90.0

# Base joint definitions: (board, channel, default_offset, invert, min_angle, max_angle)
DEFAULT_JOINTS = {
    # Head / Neck
    "head":             {"board": 0, "channel": 0,  "offset": 0.0,   "invert": False, "min": -90.0,  "max": 90.0},
    # Arms
    "L_shoulder_pitch": {"board": 0, "channel": 1,  "offset": 0.0,   "invert": False, "min": -90.0,  "max": 90.0},
    "R_shoulder_pitch": {"board": 0, "channel": 3,  "offset": 0.0,   "invert": False, "min": -90.0,  "max": 90.0},
    "L_arm_roll":       {"board": 0, "channel": 4,  "offset": 0.0,   "invert": False, "min": -11.46, "max": 90.0},
    "R_arm_roll":       {"board": 1, "channel": 0,  "offset": 0.0,   "invert": False, "min": -11.46, "max": 90.0},
    # Right Leg
    "R_hip_roll":       {"board": 0, "channel": 6,  "offset": -3.0,  "invert": False, "min": -34.38, "max": 34.38},
    "R_hip_pitch":      {"board": 0, "channel": 7,  "offset": -16.0, "invert": False, "min": -85.94, "max": 85.94},
    "R_knee":           {"board": 0, "channel": 8,  "offset": -14.0, "invert": False, "min": -90.0,  "max": 90.0},
    "R_ankle_pitch":    {"board": 0, "channel": 9,  "offset": -19.0, "invert": False, "min": -57.30, "max": 57.30},
    "R_foot_roll":      {"board": 0, "channel": 10, "offset": -3.0,  "invert": False, "min": -34.38, "max": 34.38},
    # Left Leg
    "L_hip_roll":       {"board": 0, "channel": 11, "offset": -39.0, "invert": False, "min": -34.38, "max": 34.38},
    "L_hip_pitch":      {"board": 0, "channel": 12, "offset": -21.0, "invert": False, "min": -85.94, "max": 85.94},
    "L_knee":           {"board": 0, "channel": 13, "offset": -39.0, "invert": False, "min": -90.0,  "max": 90.0},
    "L_ankle_pitch":    {"board": 0, "channel": 14, "offset": 1.0,   "invert": False, "min": -57.30, "max": 57.30},
    "L_foot_roll":      {"board": 0, "channel": 15, "offset": -14.0, "invert": False, "min": -34.38, "max": 34.38},
}


class HumanoidHardware:
    """Controls physical PCA9685 boards or falls back to mock hardware."""

    def __init__(self, mock: bool = False, config_dir: Optional[str] = None, i2c_bus: int = DEFAULT_I2C_BUS):
        self.mock = mock
        self.i2c_bus = i2c_bus
        self.boards = {}
        self.joints = json.loads(json.dumps(DEFAULT_JOINTS))
        self.current_angles = {j: 0.0 for j in self.joints}

        self._load_configs(config_dir)

        if not self.mock:
            self._init_hardware()
        else:
            logger.info("Running in MOCK mode (no I2C servo hardware).")

    def _load_configs(self, config_dir: Optional[str]):
        """Attempts to load calibrated offsets from files if present."""
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        offsets_path = os.path.join(root, "data", "calibration", "offsets.json")
        servos_yaml_path = os.path.join(root, "config", "servos.yaml")

        if os.path.exists(offsets_path):
            try:
                with open(offsets_path, "r") as f:
                    calib_offsets = json.load(f)
                for ch_str, offset_val in calib_offsets.items():
                    ch = int(ch_str)
                    for j_name, j_info in self.joints.items():
                        if j_info["board"] == 0 and j_info["channel"] == ch:
                            j_info["offset"] = float(offset_val)
                logger.info(f"Loaded calibration offsets from {offsets_path}")
            except Exception as e:
                logger.warning(f"Could not parse offsets.json: {e}")

        if os.path.exists(servos_yaml_path):
            try:
                import yaml
                with open(servos_yaml_path, "r") as f:
                    yaml_cfg = yaml.safe_load(f)
                if isinstance(yaml_cfg, dict):
                    for j_name, cfg in yaml_cfg.items():
                        if j_name in self.joints and isinstance(cfg, dict):
                            if cfg.get("offset") is not None:
                                self.joints[j_name]["offset"] = float(cfg["offset"])
                            if "invert" in cfg:
                                self.joints[j_name]["invert"] = bool(cfg["invert"])
                            if "min_angle" in cfg:
                                self.joints[j_name]["min"] = float(cfg["min_angle"])
                            if "max_angle" in cfg:
                                self.joints[j_name]["max"] = float(cfg["max_angle"])
                logger.info(f"Loaded servo config from {servos_yaml_path}")
            except Exception as e:
                logger.warning(f"Could not parse servos.yaml: {e}")

    def _init_hardware(self):
        """Initializes Adafruit ServoKit boards."""
        try:
            from adafruit_servokit import ServoKit
            from adafruit_extended_bus import ExtendedI2C
        except ImportError as e:
            logger.warning(f"{e}. Run: pip install adafruit-circuitpython-servokit adafruit-extended-bus")
            logger.warning("Falling back to MOCK mode.")
            self.mock = True
            return

        try:
            i2c = ExtendedI2C(self.i2c_bus)
        except Exception as e:
            logger.error(f"Could not open I2C bus {self.i2c_bus} (/dev/i2c-{self.i2c_bus}): {e}")
            logger.warning("Falling back to MOCK mode.")
            self.mock = True
            return

        # Board 0 (0x40 - main board for legs & left arm)
        try:
            b0 = ServoKit(channels=16, i2c=i2c, address=0x40)
            # _Servo has no __iter__; iterating b0.servo raises
            # "servo must be 0-15!" at index 16, so index explicitly.
            for ch in range(16):
                b0.servo[ch].set_pulse_width_range(500, 2500)
            self.boards[0] = b0
            logger.info("Initialized PCA9685 Board 0 at 0x40.")
        except Exception as e:
            logger.error(f"Failed to initialize PCA9685 Board 0 (0x40): {e}")
            logger.warning("Falling back to MOCK mode.")
            self.mock = True
            return

        # Board 1 (0x41 - optional right arm board)
        try:
            b1 = ServoKit(channels=16, i2c=i2c, address=0x41)
            # _Servo has no __iter__; iterating b1.servo raises
            # "servo must be 0-15!" at index 16, so index explicitly.
            for ch in range(16):
                b1.servo[ch].set_pulse_width_range(500, 2500)
            self.boards[1] = b1
            logger.info("Initialized PCA9685 Board 1 at 0x41.")
        except Exception as e:
            logger.warning(f"PCA9685 Board 1 (0x41) not found or not connected ({e}). Continuing with Board 0 only.")

    def _resolve_joint(self, joint_identifier: Any):
        """Return (joint_name, cfg) for a joint name or board-0 channel number."""
        cfg = None
        joint_name = None

        if isinstance(joint_identifier, str) and joint_identifier in self.joints:
            joint_name = joint_identifier
            cfg = self.joints[joint_name]
        else:
            # Check by channel number
            try:
                ch = int(joint_identifier)
                for name, info in self.joints.items():
                    if info["board"] == 0 and info["channel"] == ch:
                        joint_name = name
                        cfg = info
                        break
            except ValueError:
                pass

        if cfg is None or joint_name is None:
            raise ValueError(f"Unknown joint: {joint_identifier}. Valid: {list(self.joints.keys())}")

        if not self.mock and cfg["board"] not in self.boards:
            raise RuntimeError(f"Board {cfg['board']} is not available on hardware.")

        return joint_name, cfg

    def move_joint(self, joint_identifier: Any, logical_angle: float) -> Dict[str, Any]:
        """Move a single joint by name or channel number."""
        joint_name, cfg = self._resolve_joint(joint_identifier)
        logical_angle = float(logical_angle)

        # Clamp to joint logical min/max limits
        min_lim = cfg["min"]
        max_lim = cfg["max"]
        clamped_angle = max(min_lim, min(max_lim, logical_angle))

        offset = cfg["offset"] if cfg["offset"] is not None else 0.0
        direction = -1.0 if cfg["invert"] else 1.0

        # Calculate raw physical servo angle
        hardware_angle = SERVO_CENTER + (direction * clamped_angle) + offset

        # Clamp to hardware 0 - 180 degrees
        hardware_angle = max(0.0, min(180.0, hardware_angle))

        board_idx = cfg["board"]
        channel = cfg["channel"]

        if not self.mock:
            if board_idx in self.boards:
                self.boards[board_idx].servo[channel].angle = hardware_angle
            else:
                raise RuntimeError(f"Board {board_idx} is not available on hardware.")
        else:
            logger.debug(f"[MOCK] {joint_name}: logical={clamped_angle:.2f} -> hw={hardware_angle:.2f}")

        self.current_angles[joint_name] = clamped_angle
        return {
            "joint": joint_name,
            "logical_angle": clamped_angle,
            "hardware_angle": hardware_angle,
            "board": board_idx,
            "channel": channel
        }

    def move_joints(self, joint_dict: Dict[str, float]) -> Dict[str, Any]:
        """Move multiple joints simultaneously."""
        # Validate every joint and angle first so a bad entry moves nothing.
        # Joints on a board that is not connected (e.g. optional 0x41) are
        # skipped with a warning instead of rejecting the whole command.
        to_move = {}
        skipped = []
        for joint, angle in joint_dict.items():
            try:
                self._resolve_joint(joint)
            except RuntimeError:
                skipped.append(joint)
                continue
            float(angle)
            to_move[joint] = angle

        if skipped:
            logger.warning(f"Skipping joints on unavailable board: {skipped}")

        results = {}
        for joint, angle in to_move.items():
            results[joint] = self.move_joint(joint, angle)
        return results

    def stand(self) -> Dict[str, Any]:
        """Sets all joints to 0.0 (calibrated zero stand position)."""
        logger.info("Moving robot to stand/home pose (all logical angles 0.0)")
        return self.move_joints({name: 0.0 for name in self.joints})

    def release(self):
        """Disables PWM on all servo channels so joints go limp."""
        logger.info("Releasing all servos.")
        if not self.mock:
            for board_idx, board in self.boards.items():
                for ch in range(16):
                    try:
                        board.servo[ch].angle = None
                    except Exception:
                        pass
        for j in self.current_angles:
            self.current_angles[j] = None


class HumanoidServer:
    """TCP Server that receives JSON commands and dispatches to HumanoidHardware."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, mock: bool = False,
                 i2c_bus: int = DEFAULT_I2C_BUS):
        self.host = host
        self.port = port
        self.hardware = HumanoidHardware(mock=mock, i2c_bus=i2c_bus)
        self.running = False

    def handle_command(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """Processes a single command dictionary and returns a response."""
        command_type = cmd.get("cmd")

        # 1. Stand / Home command
        if command_type in ("stand", "home"):
            res = self.hardware.stand()
            return {"status": "ok", "action": "stand", "joints_moved": len(res)}

        # 2. Release command
        elif command_type == "release":
            self.hardware.release()
            return {"status": "ok", "action": "release"}

        # 3. Ping command
        elif command_type == "ping":
            return {"status": "ok", "action": "pong"}

        # 4. Get current state
        elif command_type == "get_state":
            return {
                "status": "ok",
                "current_angles": self.hardware.current_angles,
                "joints": list(self.hardware.joints.keys())
            }

        # 5. Multi-joint move: {"cmd": "joints", "joints": {"R_knee": 15.0, ...}}
        elif command_type == "joints" or "joints" in cmd:
            joint_map = cmd.get("joints", {})
            if not isinstance(joint_map, dict):
                raise ValueError("'joints' parameter must be a dictionary of {joint_name: angle}")
            res = self.hardware.move_joints(joint_map)
            return {"status": "ok", "action": "joints", "count": len(res), "details": res}

        # 6. Direct channel move: {"cmd": "channels", "channels": {"8": 15.0, ...}}
        elif command_type == "channels" or "channels" in cmd:
            ch_map = cmd.get("channels", {})
            if not isinstance(ch_map, dict):
                raise ValueError("'channels' parameter must be a dictionary of {channel: angle}")
            res = {str(ch): r for ch, r in self.hardware.move_joints(ch_map).items()}
            return {"status": "ok", "action": "channels", "count": len(res), "details": res}

        # 7. Single joint move: {"cmd": "joint", "joint": "...", "angle": ...} or legacy {"joint": ..., "angle": ...}
        elif command_type == "joint" or "joint" in cmd:
            joint = cmd["joint"]
            angle = cmd["angle"]
            res = self.hardware.move_joint(joint, angle)
            return {"status": "ok", "action": "joint", "result": res}

        else:
            raise ValueError(f"Unknown command: '{command_type}'. Full payload: {cmd}")

    def run(self):
        """Starts the TCP listening loop."""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            server.bind((self.host, self.port))
            server.listen(5)
            self.running = True
            logger.info(f"Humanoid TCP Server listening on {self.host}:{self.port}")
            logger.info("Ready for connections from ROS 2 laptop.")

            while self.running:
                conn, client_addr = server.accept()
                logger.info(f"Client connected from {client_addr}")
                self._enable_keepalive(conn)
                self._handle_client(conn, client_addr)

        except KeyboardInterrupt:
            logger.info("\nShutting down server.")
        finally:
            server.close()
            self.hardware.release()

    @staticmethod
    def _enable_keepalive(conn: socket.socket):
        """Detect silently dropped clients (e.g. laptop leaves Wi-Fi) in ~11 s.

        Without this, recv() blocks forever on a dead peer and the single-client
        loop never accepts the bridge's reconnect. Keepalive probes do not drop
        a healthy idle connection, unlike a recv() timeout.
        """
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        if hasattr(socket, "TCP_KEEPIDLE"):  # Linux (Raspberry Pi OS)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 5)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 2)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)

    def _handle_client(self, conn: socket.socket, client_addr):
        """Handles communication with an open TCP client connection."""
        buffer = b""
        with conn:
            while self.running:
                try:
                    data = conn.recv(4096)
                    if not data:
                        logger.info(f"Client {client_addr} disconnected.")
                        break

                    buffer += data
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        line = line.strip()
                        if not line:
                            continue

                        try:
                            cmd_dict = json.loads(line.decode("utf-8"))
                            response = self.handle_command(cmd_dict)
                        except Exception as e:
                            logger.error(f"Error handling message '{line.decode('utf-8', errors='ignore')}': {e}")
                            response = {"status": "error", "message": str(e)}

                        resp_bytes = (json.dumps(response) + "\n").encode("utf-8")
                        conn.sendall(resp_bytes)

                except (ConnectionResetError, BrokenPipeError):
                    logger.warning(f"Connection reset by client {client_addr}.")
                    break
                except Exception as e:
                    logger.error(f"Unexpected error in client handler: {e}")
                    break


def main():
    parser = argparse.ArgumentParser(description="Humanoid Robot TCP Command Receiver (RPi end)")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Host interface to bind (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port number (default: {DEFAULT_PORT})")
    parser.add_argument("--i2c-bus", type=int, default=DEFAULT_I2C_BUS, help=f"I2C bus number of the PCA9685 boards (default: {DEFAULT_I2C_BUS})")
    parser.add_argument("--mock", action="store_true", help="Force mock hardware mode (no physical I2C PCA9685)")
    args = parser.parse_args()

    server = HumanoidServer(host=args.host, port=args.port, mock=args.mock, i2c_bus=args.i2c_bus)
    server.run()


if __name__ == "__main__":
    main()
