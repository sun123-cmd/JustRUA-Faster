#!/usr/bin/env python3
"""Interactive safe joint calibration for SO-101 Follower matching so101_new_calib.urdf."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import yaml

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kinematics import ARM_JOINTS, SO101Kinematics

ALL_JOINTS = (*ARM_JOINTS, "gripper")
SIGN_PROMPTS = [
    ("shoulder_pan",  "把底座往【右侧】转大约 20~30°（从上往下看顺时针）"),
    ("shoulder_lift", "把竖直的大臂往【正前方】压低大约 20~30°"),
    ("elbow_flex",    "保持大臂不动，把水平的小臂往【下方】弯大约 20~30°"),
    ("wrist_flex",    "保持小臂不动，把手腕/夹爪往【下方】低头大约 20~30°"),
]


def read_all(bus: FeetechMotorsBus) -> dict[str, int]:
    return {j: int(bus.read("Present_Position", j, normalize=False)) for j in ALL_JOINTS}


def main():
    base_dir = Path(__file__).resolve().parent
    cfg_path = base_dir / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    out_path = Path(cfg["robot"]["calibration_file"])
    if not out_path.is_absolute():
        out_path = (base_dir / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    motors = {name: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, name in enumerate(ALL_JOINTS)}
    bus = FeetechMotorsBus(port=cfg["robot"]["port"], motors=motors)
    bus.connect(handshake=False)

    try:
        for j in ALL_JOINTS:
            bus.write("Torque_Enable", j, 0, normalize=False)
        print("=== SO-101 Follower 交互式标定（匹配 so101_new_calib.urdf，已卸力）===\n")

        # 1. Exact URDF zero pose: inverted-L (Γ) shape!
        print("[步骤 1/3] 请用手把白色 SO-101 摆到【倒 L 型（Γ 形）标准零位】：")
        print("  1) 底座朝正前方；")
        print("  2) 大臂【竖直向上】立起（约垂直桌面 90°）；")
        print("  3) 小臂 + 手腕 + 夹爪 从肘部【水平朝正前方】伸直（与大臂呈 90° 直角，夹爪水平平放）。")
        print("     （此时夹爪大约在底座正前方 39 cm、离桌面约 23 cm 高度）")
        input("摆好倒 L 型后按 Enter 记录零点... ")
        zero = read_all(bus)
        print("已记录零点 ticks:", zero, "\n")

        # 2. Automatic sign detection
        print("[步骤 2/3] 自动检测各关节正方向（每做完一个动作按 Enter，再大致回零）：")
        signs = {j: 1.0 for j in ALL_JOINTS}
        for j, desc in SIGN_PROMPTS:
            input(f"  -> 请{desc}，保持后按 Enter... ")
            cur = read_all(bus)[j]
            diff = cur - zero[j]
            if abs(diff) < 30:
                print(f"     [警告] {j} 变化量很小 ({diff} ticks)，默认 sign=+1.0")
                signs[j] = 1.0
            else:
                signs[j] = 1.0 if diff > 0 else -1.0
                print(f"     检测到 {j}: delta={diff:+d} ticks -> sign={signs[j]:+.0f}")
        print()

        # 3. Range of motion (including wrist_roll and gripper!)
        print("[步骤 3/3] 关节限位与夹爪行程记录：")
        print("  按 Enter 开始实时采样；请依次活动所有 6 个关节，")
        print("  特别记得：【拧一下 wrist_roll】以及把【夹爪完全闭合 + 完全张开】，完成后按 Ctrl+C。")
        input("准备好后按 Enter 开始采样... ")
        rmin = read_all(bus)
        rmax = dict(rmin)
        try:
            while True:
                cur = read_all(bus)
                for j in ALL_JOINTS:
                    rmin[j] = min(rmin[j], cur[j])
                    rmax[j] = max(rmax[j], cur[j])
                line = " | ".join(f"{j[:6]}:[{rmin[j]},{cur[j]},{rmax[j]}]" for j in ALL_JOINTS)
                print(f"\r{line}   ", end="", flush=True)
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\n采样结束！\n")

        calib = {}
        for j in ALL_JOINTS:
            calib[j] = {
                "homing_offset_center": int(zero[j]),
                "sign": float(signs[j]),
                "range_min": int(rmin[j]),
                "range_max": int(rmax[j]),
            }
        out_path.write_text(json.dumps(calib, indent=2))
        print(f"标定已保存到: {out_path}")

        urdf_path = Path(cfg["robot"]["urdf"])
        if not urdf_path.is_absolute():
            urdf_path = (base_dir / urdf_path).resolve()
        kin = SO101Kinematics(urdf_path)
        cur = read_all(bus)
        q_deg = [calib[j]["sign"] * (cur[j] - calib[j]["homing_offset_center"]) * (360.0 / 4096.0) for j in ARM_JOINTS]
        T = kin.fk_deg(q_deg)
        print("当前实时关节角 (deg):", {j: round(v, 1) for j, v in zip(ARM_JOINTS, q_deg)})
        print("当前实时 FK 末端 (m):", [round(float(v), 4) for v in T[:3, 3]])
        print("\n核对建议：把臂摆成倒 L 型时，FK 末端应接近 [0.39, 0.00, 0.23]；")
        print("把夹爪轻触桌面时，FK 的 z 应接近 0.00~0.02 m。")
    finally:
        bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
