# Humanoid ROS 2 & TCP Communication

## Architecture
- **Raspberry Pi**: Runs `humanoid/controller/receiver.py` (TCP server on port `5000`). Drives PCA9685 servos using calibrated offsets.
- **Laptop**: Runs `humanoid_ros2` node (`HumanoidTcpBridge`). Subscribes to ROS 2 topics and bridges commands to Raspberry Pi over TCP.

---

## 1. Raspberry Pi Setup (Receiver)

Run receiver on Raspberry Pi:
```bash
python3 humanoid/controller/receiver.py
```
Options:
- `--port 5000`: Set listening TCP port.
- `--mock`: Test without PCA9685 hardware connected.

---

## 2. Laptop Setup (ROS 2 Bridge)

### Option A: Direct Run (No build required)
```bash
source /opt/ros/lyrical/setup.bash
python3 scripts/ros2_bridge.py --robot-ip <RPI_IP_ADDRESS>
```

### Option B: Colcon Build & Run
```bash
source /opt/ros/lyrical/setup.bash
colcon build --packages-select humanoid_ros2
source install/setup.bash
ros2 run humanoid_ros2 humanoid_tcp_bridge --ros-args -p robot_ip:=<RPI_IP_ADDRESS>
```

Or using launch file:
```bash
ros2 launch humanoid_ros2 bridge.launch.py robot_ip:=<RPI_IP_ADDRESS>
```

---

## 3. ROS 2 Interface

### Subscribed Topics:
- `/joint_commands` (`sensor_msgs/msg/JointState`)
  - Target joint names (`msg.name`) and angles (`msg.position`).
  - Interpreted in degrees by default (set parameter `use_degrees: false` for radians).
- `/humanoid/command` (`std_msgs/msg/String`)
  - Supported text commands: `"stand"`, `"home"`, `"release"`, `"ping"`.
  - Also accepts raw JSON strings.

### Published Topics:
- `/humanoid/connected` (`std_msgs/msg/Bool`): Connection status.
- `/humanoid/feedback` (`std_msgs/msg/String`): JSON feedback from RPi.
- `/joint_states` (`sensor_msgs/msg/JointState`): Current joint states.

### Services:
- `/humanoid/stand` (`std_srvs/srv/Trigger`)
- `/humanoid/release` (`std_srvs/srv/Trigger`)
- `/humanoid/ping` (`std_srvs/srv/Trigger`)

---

## 4. Quick Testing

### Test Stand / Release:
```bash
python3 scripts/test_ros2_commander.py --stand
python3 scripts/test_ros2_commander.py --release
```

### Test Joint Move:
```bash
python3 scripts/test_ros2_commander.py --joints R_knee=20.0 L_knee=20.0
```

### Direct TCP Test (no ROS 2):
```bash
python3 scripts/test_tcp_client.py --host <RPI_IP_ADDRESS> --port 5000
```
