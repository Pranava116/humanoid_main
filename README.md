# 16-DoF Humanoid Robot

A physical 16-DoF humanoid built from scratch: custom CAD, servo calibration, keyframe gait authoring, IMU-based balance control, and real-time teleoperation over a network, all running on a Raspberry Pi 4B.

> **Status:** active development, 2.997 kg, 80 ms end-to-end teleoperation latency.

<p align="center">
  <img src="media/humanoid_front.jpeg" width="420" alt="16-DoF Humanoid Robot">
  <br>
  <em>Physical 16-DoF humanoid robot — <a href="media/Teleop.mp4">watch teleoperation demo</a> · <a href="media/Walk.mp4">walking gait</a> · <a href="media/squat-30fps.mp4">squat</a> · <a href="media/RL_Walk.mp4">MuJoCo RL walk</a></em>
</p>

---

## Highlights

| | |
|---|---|
| **Degrees of freedom** | 16 |
| **Mass** | 2.997 kg |
| **Teleoperation latency** | 80 ms end-to-end |
| **Compute** | Raspberry Pi 4B (Python 3.9) |
| **Actuation** | Hobby servos driven by PCA9685 16-channel, 12-bit PWM drivers over I2C, 50 Hz |
| **Sensing** | MPU9250 IMU (gyro + accelerometer) with Madgwick AHRS, 50 Hz |
| **Balance control** | Two PID loops (pitch and roll) with correction caps and a fall cut-off |
| **Control interface** | JSON-over-TCP server for remote joint commands |

---

## Media

<!-- ========== PHOTOS ========== -->
| Front view | Side view | Back view |
|:---:|:---:|:---:|
| ![front](media/humanoid_front.jpeg) | ![side](media/humanoid_side.jpeg) | ![back](media/humanoid_back.jpeg) |

<!-- ========== CAD / ELECTRONICS ========== -->
| CAD model | Power & control wiring |
|:---:|:---:|
| ![cad](media/Full_Assembly_CAD.png) | ![wiring](media/The%20Circuit%20of%20the%20Humanoid.jpg) |

<!-- ========== VIDEOS ========== -->
### Demos

| Demo | Description | Video |
|---|---|---|
| Teleoperation (80 ms latency) | Real-time webcam pose tracking on the operator laptop driving the physical humanoid over TCP | [Teleop.mp4](media/Teleop.mp4) |
| Squat | Bench squat sequence executed at 30 fps | [squat-30fps.mp4](media/squat-30fps.mp4) |
| Gait / walking | Physical walking gait test | [Walk.mp4](media/Walk.mp4) |
| RL walking simulation (MuJoCo) | Reinforcement-learning walking policy simulated in MuJoCo (`humanoid_v3`) | [RL_Walk.mp4](media/RL_Walk.mp4) |

> *Note: On GitHub, click any `.mp4` link above and choose **View raw** to play or download the video.*

---

## System Architecture

```
┌──────────────────────┐        TCP / JSON         ┌─────────────────────────────┐
│  Operator laptop     │  ───────────────────────► │  Raspberry Pi 4B            │
│  ROS 2 · RViz        │      joint commands       │  humanoid/controller/server │
│  teleoperation input │  ◄───────────────────────  │                             │
└──────────────────────┘        status replies     │  ┌───────────────────────┐  │
                                                   │  │ Servo layer           │  │
                                                   │  │ logical angle →       │  │
                                                   │  │ hardware angle →      │  │
                                                   │  │ pulse width           │  │
                                                   │  └──────────┬────────────┘  │
                                                   └─────────────┼───────────────┘
                                                                 │ I2C
                                  ┌──────────────────────────────┼─────────────────┐
                                  │                              ▼                 │
                                  │   PCA9685 (16-ch, 12-bit PWM)  ──►  16 servos  │
                                  │   MPU9250 IMU  ──►  pitch / roll  ──►  PID     │
                                  └────────────────────────────────────────────────┘
```

<!-- TODO: replace this diagram with a cleaner image if you want, e.g. media/architecture.png -->

---

## Features

- **Calibration workflow:** interactive per-motor offset calibration (arrow-key nudging), saved to JSON and loaded automatically by every motion script, so `0°` always means true stand pose.
- **Safe servo layer:** logical-to-hardware angle mapping (`hardware = center ± logical + offset`), per-joint min/max limits, direction inversion, and refusal to move any uncalibrated joint.
- **Gait Studio:** terminal tool for building walking gaits keyframe by keyframe with live servo feedback, left/right mirroring, per-frame duration and hold times, and looped playback.
- **Parametric squat:** depth, knee ratio, ankle compensation and timing set from a JSON file or CLI flags; the geometry keeps the hips above the ankles for stability.
- **IMU balance control:** Madgwick-filtered roll and pitch drive two PID loops that correct through the ankles and foot rolls, with capped corrections and an automatic cut-off if the robot tilts past a safe angle. Live gain tuning from the keyboard and optional CSV logging.
- **Remote control:** a TCP server accepts newline-delimited JSON joint commands and replies with a success or error status per command.

---

## Repository Structure

```
humanoid_main/
├── config/
│   ├── robot.yaml            # I2C bus, PCA9685 boards, motion + safety settings
│   └── servos.yaml           # per-joint board, channel, offset, limits, direction
├── data/
│   ├── calibration/          # motor offsets, MPU9250 calibration
│   └── motions/              # squat parameters and recorded motions (JSON)
├── humanoid/
│   ├── hardware/             # PCA9658 driver, Servo, Robot classes
│   └── controller/server.py  # TCP server for remote joint commands
├── humanoid_ros2/            # ROS 2 TCP bridge package (humanoid_tcp_bridge)
├── media/                    # robot photos, CAD render, wiring diagram, demo videos
├── scripts/
│   ├── calibration/          # calibrate.py, zero_pos.py, single-motor tools
│   ├── motions/              # gait_studio.py, squat.py, balance.py
│   ├── sensors/mpu9250.py    # IMU + Madgwick AHRS
│   ├── ros2_bridge.py        # direct runner for the ROS 2 <-> TCP bridge
│   ├── test_ros2_commander.py
│   ├── test_tcp_client.py
│   └── servo_utils.py
└── requirements.txt
```

---

## Hardware

| Component | Details |
|---|---|
| Computer | Raspberry Pi 4B |
| PWM drivers | PCA9685, 16-channel, 12-bit, I2C address `0x40` (config also supports a second board at `0x41`) |
| Servos | 16 hobby servos, 500–2500 µs pulse range at 50 Hz |
| IMU | MPU9250 (gyro + accelerometer; magnetometer not used) |
| Structure | Custom CAD assembly ([Full_Assembly_CAD.png](media/Full_Assembly_CAD.png)) |
| Power | 3S2P 5000 mAh battery (11.1 V nominal, 30 A main fuse, 40 A switch), two LM25116 300 W bucks (6.0 V isolated L/R servo buses, 20 A rail fuses, 2200 µF caps), Pololu D36V50F5 buck (5.0 V / 5.5 A Pi rail) |

### Wiring & Power Architecture

| Device | Bus | Pins |
|---|---|---|
| PCA9685 (`0x40`, optional `#2` at `0x41`) | Software I2C, bus 3 | SDA = GPIO23 (pin 16), SCL = GPIO24 (pin 18) |
| MPU9250 (3.3 V only, `0x68`) | Hardware I2C, bus 1 | SDA = GPIO2 (pin 3), SCL = GPIO3 (pin 5) |

- **Isolated servo rails:** Servo Bus 1 (right side) and Servo Bus 2 (left side) use separate 6.0 V LM25116 bucks (`15 A` continuous / `20 A` peak) and never tie their `+` rails together; only grounds are shared.
- **Signal-only PCA9685:** Servo power never flows through the PCA9685 (`V+` left unconnected); perfboards distribute 6.0 V and PWM signals to each 3-pin servo header.
- **Channel allocation:** Board 0 (`0x40`) covers head (`ch 0`), arms/waist (`ch 1–5`), right leg (`ch 6–10`), and left leg (`ch 11–15`); Board 1 (`0x41`) covers `R_arm_roll` (`ch 0`).
- **Pi brownout protection:** The Raspberry Pi runs off its own Pololu D36V50F5 5.0 V buck with an `EN` low-battery cutoff and a balance-lead voltage alarm set at `9.9 V`.
- **Current & mass budget:** ~8–15 A normal walking (`~15–30 min` on 3S2P 5000 mAh), `40 A` worst-case stall (`16 × 2.5 A` at 6 V); battery + 3 bucks + wiring ≈ `350–450 g`.

![Power and control wiring diagram](media/The%20Circuit%20of%20the%20Humanoid.jpg)

---

## Getting Started

### 1. Install

```bash
git clone https://github.com/Pranava116/humanoid_main.git
cd humanoid_main
pip install -r requirements.txt
```

### 2. Enable I2C on the Raspberry Pi

```bash
sudo raspi-config        # Interface Options -> I2C -> Enable
```

Add a second (software) I2C bus for the PCA9685 to `/boot/firmware/config.txt`, then reboot:

```
dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=23,i2c_gpio_scl=24
```

Verify the devices:

```bash
sudo i2cdetect -y 3      # PCA9685 should appear at 0x40
sudo i2cdetect -y 1      # MPU9250 should appear at 0x68
```

### 3. Calibrate (first time only)

```bash
python3 scripts/calibration/calibrate.py             # all motors
python3 scripts/calibration/calibrate.py --motor 6   # a single motor
python3 scripts/calibration/zero_pos.py --mode center
```

Nudge each joint with the arrow keys until it looks straight, then press Enter to save. Offsets are written to `data/calibration/offsets.json`.

### 4. Run

```bash
# Squat
python3 scripts/motions/squat.py --reps 3 --depth 30

# Build and play a walking gait
python3 scripts/motions/gait_studio.py
python3 scripts/motions/gait_studio.py --dry        # no hardware, test the UI

# IMU balance (check IMU directions first, no servos move)
python3 scripts/motions/balance.py --check-imu
python3 scripts/motions/balance.py --log tune.csv

# Live IMU angles
python3 scripts/sensors/mpu9250.py
```

### 5. Teleoperation server

On the Raspberry Pi:

```bash
python3 humanoid/controller/server.py     # listens on 0.0.0.0:5000
```

Each command is one JSON object followed by a newline. The server replies with one JSON line per command.

```json
{"joint": "R_knee", "angle": 20}
```

```json
{"status": "success", "joint": "R_knee", "angle": 20}
```

Out-of-range angles and uncalibrated joints are rejected with `{"status": "error", "message": "..."}`.

---

## Teleoperation

As shown in [Teleop.mp4](media/Teleop.mp4), upper-body webcam pose tracking on the operator laptop streams live joint angles to the physical robot at 80 ms end-to-end latency.

- **Laptop-side ROS 2 TCP bridge:** `scripts/ros2_bridge.py` runs `HumanoidTcpBridge`, subscribing to `/joint_commands` (`sensor_msgs/JointState`) and `/humanoid/command` (`std_msgs/String`) and forwarding newline-delimited JSON commands to `humanoid/controller/server.py` on port `5000`.
- **Run the ROS 2 bridge:**
  ```bash
  python3 scripts/ros2_bridge.py --robot-ip <PI_IP> --port 5000
  ```
- **Verify connectivity without ROS 2:**
  ```bash
  python3 scripts/test_tcp_client.py --host <PI_IP> --port 5000
  ```

---

## Simulation and Modelling

- **CAD assembly:** Full mechanical assembly designed in CAD ([Full_Assembly_CAD.png](media/Full_Assembly_CAD.png)).
- **MuJoCo RL locomotion:** Reinforcement-learning walking policy evaluated in MuJoCo (`humanoid_v3`), shown in [RL_Walk.mp4](media/RL_Walk.mp4).

---

## Safety

- Joints with no calibration offset are never moved.
- Every command is checked against per-joint limits before it reaches a servo.
- Balance corrections are capped (default ±10°) and balance disables itself past a fall cut-off tilt (default 30°).
- Move the robot with feet just touching the floor, or hang it, when tuning balance for the first time.

---

## Results and Metrics

| Metric | Value |
|---|---|
| Degrees of freedom | 16 |
| Mass | 2.997 kg |
| Teleoperation latency | 80 ms |
| Command update rate | 50 Hz |
| Balance loop rate | 50 Hz |
| Battery runtime | ~15–30 min (3S2P 5000 mAh, 8–15 A walking) |

---

## Roadmap

- [ ] Stable walking gait with closed-loop balance
- [ ] Full ROS 2 control stack on the Pi
- [ ] Learning-based locomotion policy trained in simulation *(sim-to-real)*
- [ ] Onboard vision

---

## Author

**Pranava G Rao**, B.Tech, RNS Institute of Technology, Bangalore
[LinkedIn](https://linkedin.com/in/pranava-g-rao-23a232326/) · [GitHub](https://github.com/Pranava116) · pranavagrao116@gmail.com

## License

No license file has been added to this repository yet.
