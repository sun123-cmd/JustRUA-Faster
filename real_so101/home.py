#!/usr/bin/env python3
"""Smoothly return SO-101 Follower to safe resting pose and disable torque."""
import argparse
from pathlib import Path
import time
import yaml
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
SAFE_HOME = {
    "shoulder_pan": 1976,
    "shoulder_lift": 871,
    "elbow_flex": 3044,
    "wrist_flex": 829,
    "wrist_roll": 1006,
    "gripper": 1529,
}


def main():
    parser = argparse.ArgumentParser(description="Smoothly return SO-101 Follower to safe home and disable torque.")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "config.yaml"))
    parser.add_argument("--port", default=None, help="Override serial port from config.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    port = args.port or cfg["robot"]["port"]
    motors = {name: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, name in enumerate(JOINTS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect(handshake=False)
    try:
        cur = {j: int(bus.read("Present_Position", j, normalize=False)) for j in JOINTS}
        for j in JOINTS:
            bus.write("Torque_Enable", j, 1, normalize=False)
        for s in range(1, 41):
            a = s / 40.0
            for j in JOINTS:
                bus.write("Goal_Position", j, int(round(cur[j] + (SAFE_HOME[j] - cur[j]) * a)), normalize=False)
            time.sleep(0.05)
        print("Returned to safe home:", {j: int(bus.read("Present_Position", j, normalize=False)) for j in JOINTS})
    finally:
        bus.disconnect(disable_torque=True)
        print("Torque disabled.")


if __name__ == "__main__":
    main()
