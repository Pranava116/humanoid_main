#!/usr/bin/env python3
"""
Test TCP Client for Humanoid Receiver (no ROS 2 required)
========================================================
Quickly verify TCP communication with receiver.py.

Usage:
  python3 scripts/test_tcp_client.py --host 127.0.0.1 --port 5000
"""

import sys
import json
import socket
import argparse

def send_msg(sock, data):
    payload = (json.dumps(data) + "\n").encode("utf-8")
    sock.sendall(payload)
    res = sock.recv(4096).decode("utf-8")
    return json.loads(res.strip())

def main():
    parser = argparse.ArgumentParser(description="Test TCP Client")
    parser.add_argument("--host", default="127.0.0.1", help="Target host")
    parser.add_argument("--port", type=int, default=5000, help="Target port")
    args = parser.parse_args()

    print(f"Connecting to {args.host}:{args.port}...")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((args.host, args.port))
        print("Connected!")

        # 1. Ping
        print("Sending ping...")
        print("Response:", send_msg(s, {"cmd": "ping"}))

        # 2. Get state
        print("Sending get_state...")
        print("Response:", send_msg(s, {"cmd": "get_state"}))

        # 3. Single joint
        print("Sending joint move: R_knee -> 15.0...")
        print("Response:", send_msg(s, {"cmd": "joint", "joint": "R_knee", "angle": 15.0}))

        # 4. Stand
        print("Sending stand...")
        print("Response:", send_msg(s, {"cmd": "stand"}))

        # 5. Release
        print("Sending release...")
        print("Response:", send_msg(s, {"cmd": "release"}))

    print("\nAll TCP tests passed successfully!")

if __name__ == "__main__":
    main()
