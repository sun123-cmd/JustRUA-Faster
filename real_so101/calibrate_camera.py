#!/usr/bin/env python3
"""Interactive 6-point hand-eye calibration for cam_head (base_T_cam) + table height on SO-101."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot import SO101RealRobot


def main():
    base_dir = Path(__file__).resolve().parent
    cfg_path = base_dir / "config.yaml"
    out_dir = base_dir / "calibration" / "hand_eye"
    out_dir.mkdir(parents=True, exist_ok=True)

    robot = SO101RealRobot(cfg_path, execute=False)
    try:
        for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"):
            robot.bus.write("Torque_Enable", j, 0, normalize=False)

        print("=== cam_head 手眼外参标定采集（已卸力，共采 6 个点）===")
        print("请保持夹爪闭合，依次把【夹爪最前端尖端】放到工作区内 6 个分散位置：")
        print("  - 点 1~4：轻触蓝色工作垫/桌面 4 个不同角落（同时测量精确桌面高度 z_table）")
        print("  - 点 5~6：抬高 5~10 cm（例如轻触杯子边缘上方不同位置，增加高度方向约束）\n")

        samples = []
        for idx in range(1, 7):
            input(f"[{idx}/6] 把夹爪尖放到第 {idx} 个点并保持不动，按 Enter 拍照记录... ")
            st = robot.read_state()
            frames = robot.capture_cameras()
            img_path = out_dir / f"pt_{idx:02d}_cam_head.png"
            cv2.imwrite(str(img_path), cv2.cvtColor(frames["cam_head"], cv2.COLOR_RGB2BGR))
            samples.append({
                "id": idx,
                "eef_xyz_m": st["eef_xyz_m"],
                "arm_joints_deg": st["arm_joints_deg"],
                "image": str(img_path),
            })
            print(f"  已记录点 {idx}: FK xyz = {st['eef_xyz_m']} -> {img_path.name}")

        data_path = out_dir / "samples.json"
        data_path.write_text(json.dumps(samples, indent=2))
        z_table = float(np.median([s["eef_xyz_m"][2] for s in samples[:4]]))
        print(f"\n采集完成！已保存到 {data_path}")
        print(f"前 4 个桌面点的中位高度 z_table ≈ {z_table:.4f} m")
        print("下一步：告诉我“采完了”，我会解算 PnP 外参并把重投影误差画给你核对！")
    finally:
        robot.close()


if __name__ == "__main__":
    main()
