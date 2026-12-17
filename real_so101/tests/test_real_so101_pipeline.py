#!/usr/bin/env python3
"""Comprehensive 100%-offline unit & integration test suite for real SO-101 JustRUA optimizations.

Safety guarantee: ZERO hardware access (/dev/ttyACM*, /dev/serial/*, /dev/video* are NEVER opened),
ZERO secret access (auth.json / proxy/config.yaml are NEVER read).
"""

from __future__ import annotations

import argparse
import copy
import importlib.machinery
import importlib.util
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml

import os
SO101_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SO101_DIR.parent
if str(SO101_DIR) not in sys.path:
    sys.path.insert(0, str(SO101_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_robodojo_root = os.environ.get("ROBODOJO_ROOT")
if _robodojo_root and _robodojo_root not in sys.path:
    sys.path.append(_robodojo_root)

import kinematics as kin_mod
import robot as robot_mod
import run_justrua_so101 as runner_mod
from kinematics import ARM_JOINTS, SO101Kinematics
from robot import (
    ALL_JOINTS,
    SIGN_BIT_LOAD,
    SIGN_BIT_POSITION,
    SIGN_BIT_VELOCITY,
    SO101RealRobot,
    decode_sign_magnitude,
    encode_sign_magnitude,
    parse_sts3215_telemetry,
)

CONFIG_PATH = SO101_DIR / "config.yaml"
URDF_PATH = SO101_DIR / "assets" / "so101_new_calib.urdf"
RUN_LOGS_DIRS = [
    SO101_DIR / "runs/20261209_220738",
    SO101_DIR / "runs/20261209_221731",
]

DEFAULT_TEST_CALIB = {
    "shoulder_pan": {"homing_offset_center": 2050, "sign": 1.0, "range_min": 860, "range_max": 3170},
    "shoulder_lift": {"homing_offset_center": 2110, "sign": 1.0, "range_min": 860, "range_max": 3170},
    "elbow_flex": {"homing_offset_center": 1925, "sign": 1.0, "range_min": 840, "range_max": 3050},
    "wrist_flex": {"homing_offset_center": 2025, "sign": 1.0, "range_min": 810, "range_max": 3175},
    "wrist_roll": {"homing_offset_center": 1050, "sign": 1.0, "range_min": 200, "range_max": 3900},
    "gripper": {"homing_offset_center": 1525, "sign": 1.0, "range_min": 1520, "range_max": 2980},
}
_TEMP_TEST_DIR = tempfile.TemporaryDirectory()
_TEMP_CALIB_PATH = Path(_TEMP_TEST_DIR.name) / "so101_test_calib.json"
_TEMP_CONFIG_PATH = Path(_TEMP_TEST_DIR.name) / "config_test.yaml"


def _effective_config_and_calib() -> tuple[Path, Path]:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    calib_path = Path(cfg["robot"]["calibration_file"])
    if not calib_path.is_absolute():
        calib_path = (CONFIG_PATH.parent / calib_path).resolve()
    if calib_path.is_file():
        return CONFIG_PATH, calib_path
    if not _TEMP_CALIB_PATH.is_file():
        _TEMP_CALIB_PATH.write_text(json.dumps(DEFAULT_TEST_CALIB, indent=2), encoding="utf-8")
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy["robot"]["urdf"] = str(URDF_PATH)
    cfg_copy["robot"]["calibration_file"] = str(_TEMP_CALIB_PATH)
    _TEMP_CONFIG_PATH.write_text(yaml.safe_dump(cfg_copy, sort_keys=False), encoding="utf-8")
    return _TEMP_CONFIG_PATH, _TEMP_CALIB_PATH


def _pack_sts3215_block(
    pos_raw: int,
    vel_raw: int = 0,
    load_raw: int = 0,
    voltage_v: float = 11.8,
    temp_c: int = 34,
    status: int = 0,
    moving: int = 0,
) -> bytes:
    """Pack an 11-byte STS3215 SRAM telemetry block (addr 56..66)."""
    p_enc = encode_sign_magnitude(pos_raw, SIGN_BIT_POSITION)
    v_enc = encode_sign_magnitude(vel_raw, SIGN_BIT_VELOCITY)
    l_enc = encode_sign_magnitude(load_raw, SIGN_BIT_LOAD)
    v_byte = max(0, min(255, int(round(voltage_v * 10.0))))
    buf = bytearray(11)
    buf[0] = p_enc & 0xFF
    buf[1] = (p_enc >> 8) & 0xFF
    buf[2] = v_enc & 0xFF
    buf[3] = (v_enc >> 8) & 0xFF
    buf[4] = l_enc & 0xFF
    buf[5] = (l_enc >> 8) & 0xFF
    buf[6] = v_byte
    buf[7] = temp_c & 0xFF
    buf[8] = 0
    buf[9] = status & 0xFF
    buf[10] = 1 if moving else 0
    return bytes(buf)


class FakeGroupSyncRead:
    """Offline GroupSyncRead(56, 11) backed by FakeFeetechBus."""

    def __init__(self, port_handler, packet_handler, start_address: int, data_length: int):
        self.bus = port_handler._bus
        self.start_address = start_address
        self.data_length = data_length
        self.ids: list[int] = []
        self.data_dict: dict[int, list[int]] = {}

    def addParam(self, scs_id: int) -> bool:
        if scs_id not in self.ids:
            self.ids.append(scs_id)
        return True

    def txRxPacket(self) -> int:
        self.bus._record("sync_read", "SRAM_56_66", tuple(self.ids), None)
        self.data_dict.clear()
        for scs_id in self.ids:
            blk = self.bus._make_sram_block(scs_id, single_gripper=(len(self.ids) == 1))
            self.data_dict[scs_id] = list(blk)
        return 0

    def isAvailable(self, scs_id: int, address: int, data_length: int) -> bool:
        return scs_id in self.data_dict and address >= self.start_address and (
            address - self.start_address + data_length <= self.data_length
        )

    def getData(self, scs_id: int, address: int, data_length: int) -> int:
        off = address - self.start_address
        raw = self.data_dict[scs_id]
        val = 0
        for i in range(data_length):
            val |= (raw[off + i] & 0xFF) << (8 * i)
        return val


class FakeFeetechBus:
    """Thread-safe offline FeetechMotorsBus simulator with physics & fault injection."""

    def __init__(self, calib_path: Path):
        self.calib = json.loads(calib_path.read_text(encoding="utf-8"))
        self.motors = {
            name: SimpleNamespace(id=i + 1)
            for i, name in enumerate(ALL_JOINTS)
        }
        self._id_to_name = {m.id: name for name, m in self.motors.items()}
        self.port_handler = SimpleNamespace(_bus=self)
        self.packet_handler = SimpleNamespace()
        self.model_ctrl_table = {
            "sts3215": {
                "Present_Position": (56, 2),
                "Present_Velocity": (58, 2),
                "Present_Load": (60, 2),
                "Present_Voltage": (62, 1),
                "Status": (65, 1),
                "Moving": (66, 1),
            }
        }
        self._lock = threading.Lock()
        self.write_log: list[tuple[int, str, str, object, object]] = []
        self.disconnected = False

        # Safe home pose in raw ticks (above table, well inside workspace & calibrated range)
        self.pos_raw: dict[str, int] = {}
        self.goal_raw: dict[str, int] = {}
        self.vel_raw: dict[str, int] = {j: 0 for j in ALL_JOINTS}
        self.load_raw: dict[str, int] = {j: 0 for j in ALL_JOINTS}
        self.voltage_v: dict[str, float] = {j: 11.8 for j in ALL_JOINTS}
        self.status_byte: dict[str, int] = {j: 0 for j in ALL_JOINTS}
        self.moving_flag: dict[str, int] = {j: 0 for j in ALL_JOINTS}
        self.torque_enabled: dict[str, int] = {j: 0 for j in ALL_JOINTS}

        # Home arm angles [0, -25, 45, 55, 0] deg -> gripper comfortably above table (~z=0.14m)
        home_deg = {
            "shoulder_pan": 0.0,
            "shoulder_lift": -25.0,
            "elbow_flex": 45.0,
            "wrist_flex": 55.0,
            "wrist_roll": 0.0,
        }
        for j in ARM_JOINTS:
            c = self.calib[j]
            mid = 0.5 * (c["range_min"] + c["range_max"])
            raw = int(round(mid + home_deg[j] * (4096.0 / 360.0)))
            raw = max(c["range_min"] + 50, min(c["range_max"] - 50, raw))
            self.pos_raw[j] = raw
            self.goal_raw[j] = raw
        gc = self.calib["gripper"]
        g_mid = int(round(gc["range_min"] + 0.60 * (gc["range_max"] - gc["range_min"])))
        self.pos_raw["gripper"] = g_mid
        self.goal_raw["gripper"] = g_mid

        # Fault injection knobs
        self.sync_write_count = 0
        self.gripper_poll_count = 0
        self.inject_voltage_after_tick: tuple[int, float] | None = None
        self.inject_freeze_joint: tuple[str, int] | None = None
        self.inject_arm_overload: tuple[str, int] | None = None
        self.inject_gripper_overload_at_poll: tuple[int, int] | None = None  # (poll_num, stall_pos_raw)
        self.inject_gripper_contact_stall: tuple[int, int] | None = None  # (stall_pos_raw, load_raw)
        self.inject_transit_drift_ticks: dict[str, int] = {}
        self.inject_grasp_loss_after_tick: int | None = None
        self.inject_high_vel_reads: int = 0
        self.sync_write_sleep_s: float = 0.0
        self.raise_on_overload_write: bool = False
        self.inject_gripper_overload_on_tick: int | None = None

    def _record(self, op: str, reg: str, target: object, value: object) -> None:
        with self._lock:
            self.write_log.append((threading.get_ident(), op, reg, target, value))

    def _make_sram_block(self, scs_id: int, *, single_gripper: bool = False) -> bytes:
        j = self._id_to_name[scs_id]
        with self._lock:
            if j == "gripper" and single_gripper:
                self.gripper_poll_count += 1
                if self.inject_gripper_overload_at_poll is not None:
                    trig_poll, stall_raw = self.inject_gripper_overload_at_poll
                    if self.gripper_poll_count >= trig_poll and self.goal_raw["gripper"] < stall_raw:
                        self.pos_raw["gripper"] = stall_raw
                        self.load_raw["gripper"] = -650
                        self.status_byte["gripper"] = 0x20
                        self.vel_raw["gripper"] = 0
                        self.moving_flag["gripper"] = 0
                elif self.inject_gripper_contact_stall is not None:
                    stall_raw, load_val = self.inject_gripper_contact_stall
                    if self.goal_raw["gripper"] < stall_raw:
                        self.pos_raw["gripper"] = stall_raw
                        self.load_raw["gripper"] = load_val
                        self.vel_raw["gripper"] = 0
                        self.moving_flag["gripper"] = 0  # Specifically tests Rule-4 high-load guard!
                    else:
                        self.pos_raw["gripper"] = self.goal_raw["gripper"]
                        self.load_raw["gripper"] = 40
                        self.vel_raw["gripper"] = 0
                        self.moving_flag["gripper"] = 0
                else:
                    # Smoothly step gripper toward goal
                    diff = self.goal_raw["gripper"] - self.pos_raw["gripper"]
                    if abs(diff) > 120:
                        step = int(math.copysign(120, diff))
                        self.pos_raw["gripper"] += step
                        self.vel_raw["gripper"] = step
                        self.moving_flag["gripper"] = 1
                    else:
                        self.pos_raw["gripper"] = self.goal_raw["gripper"]
                        self.vel_raw["gripper"] = 0
                        self.moving_flag["gripper"] = 0

            vel = self.vel_raw[j]
            if j == "shoulder_pan" and self.inject_high_vel_reads > 0:
                self.inject_high_vel_reads -= 1
                vel = 350  # ~30.8 deg/s (> 10 deg/s gate)

            return _pack_sts3215_block(
                pos_raw=self.pos_raw[j],
                vel_raw=vel,
                load_raw=self.load_raw[j],
                voltage_v=self.voltage_v[j],
                status=self.status_byte[j],
                moving=self.moving_flag[j],
            )

    def sync_write(self, data_name: str, values: dict[str, int], normalize: bool = False) -> None:
        self._record("sync_write", data_name, dict(values), None)
        if self.sync_write_sleep_s > 0:
            time.sleep(self.sync_write_sleep_s)
        with self._lock:
            if data_name != "Goal_Position":
                return
            self.sync_write_count += 1
            t = self.sync_write_count

            if self.inject_voltage_after_tick is not None:
                trig_t, v_drop = self.inject_voltage_after_tick
                if t >= trig_t:
                    for j in ALL_JOINTS:
                        self.voltage_v[j] = v_drop

            if self.inject_arm_overload is not None:
                ov_j, ov_t = self.inject_arm_overload
                if t >= ov_t:
                    self.status_byte[ov_j] = 0x20

            if self.inject_gripper_overload_on_tick is not None and t == self.inject_gripper_overload_on_tick:
                self.status_byte["gripper"] = 0x20
                self.load_raw["gripper"] = -650

            for j, val in values.items():
                self.goal_raw[j] = int(val)
                if j == "gripper":
                    # Gripper follows during polls unless already matched
                    if self.inject_gripper_overload_at_poll is None and self.inject_gripper_contact_stall is None:
                        if abs(self.goal_raw[j] - self.pos_raw[j]) <= 40:
                            self.pos_raw[j] = self.goal_raw[j]
                    continue
                if self.inject_freeze_joint is not None:
                    fj, ft = self.inject_freeze_joint
                    if j == fj and t >= ft:
                        continue  # Frozen joint -> tracking error grows
                drift = self.inject_transit_drift_ticks.get(j, 0)
                self.pos_raw[j] = int(val) + drift

            if self.inject_grasp_loss_after_tick is not None and t >= self.inject_grasp_loss_after_tick:
                gc = self.calib["gripper"]
                self.pos_raw["gripper"] = gc["range_min"]  # 0.0% -> object slipped out!

    def write(self, data_name: str, motor: str, value: int, normalize: bool = False) -> None:
        self._record("write", data_name, motor, int(value))
        raise_overload = False
        with self._lock:
            was_overloaded = bool(self.status_byte[motor] & 0x20)
            if data_name == "Torque_Enable":
                self.torque_enabled[motor] = int(value)
                if int(value) == 0:
                    # Disabling torque clears latched Overload flag on real STS3215,
                    # but status reply of this packet can still carry ERRBIT_OVERLOAD
                    self.status_byte[motor] = 0
                    self.load_raw[motor] = 0
                    if self.raise_on_overload_write and was_overloaded:
                        raise_overload = True
            elif data_name == "Goal_Position":
                self.goal_raw[motor] = int(value)
                if motor == "gripper":
                    # Back-off relaxes load immediately
                    if self.inject_gripper_contact_stall is not None:
                        stall_raw, _ = self.inject_gripper_contact_stall
                        if int(value) >= stall_raw:
                            self.pos_raw["gripper"] = int(value)
                            self.load_raw["gripper"] = 30
                    elif self.inject_gripper_overload_at_poll is not None:
                        _, stall_raw = self.inject_gripper_overload_at_poll
                        if int(value) >= stall_raw:
                            self.pos_raw["gripper"] = int(value)
                            self.load_raw["gripper"] = 20
                if self.raise_on_overload_write and was_overloaded:
                    raise_overload = True
        if raise_overload:
            raise RuntimeError("[RxPacketError] Overload!")

    def read(self, data_name: str, motor: str, normalize: bool = False) -> int:
        self._record("read", data_name, motor, None)
        with self._lock:
            if data_name == "Present_Position":
                return self.pos_raw[motor]
            if data_name == "Present_Load":
                return encode_sign_magnitude(self.load_raw[motor], SIGN_BIT_LOAD)
            if data_name == "Present_Voltage":
                return int(round(self.voltage_v[motor] * 10.0))
            return 0

    def _read(self, addr: int, length: int, scs_id: int, num_retry: int = 1, raise_on_error: bool = False):
        j = self._id_to_name[scs_id]
        self._record("_read", f"addr_{addr}", j, None)
        with self._lock:
            return encode_sign_magnitude(self.pos_raw[j], SIGN_BIT_POSITION), 0, 0

    def disconnect(self) -> None:
        self.disconnected = True


class FakeCamera:
    """Offline V4L2-compatible fake camera with monotonic frame counters."""

    def __init__(self, width: int = 640, height: int = 480, base_color: tuple[int, int, int] = (40, 80, 120)):
        self.width = width
        self.height = height
        self.base_color = base_color
        self.grab_count = 0
        self.released = False
        self._frame = np.zeros((height, width, 3), dtype=np.uint8)
        self._frame[:, :] = base_color

    def grab(self) -> bool:
        if self.released:
            return False
        time.sleep(0.002)
        self.grab_count += 1
        return True

    def retrieve(self) -> tuple[bool, np.ndarray]:
        if self.released:
            return False, None
        img = self._frame.copy()
        img[0, 0, 0] = self.grab_count % 256
        return True, img

    def read(self) -> tuple[bool, np.ndarray]:
        if not self.grab():
            return False, None
        return self.retrieve()

    def release(self) -> None:
        self.released = True


class FakeDepthModel:
    """Offline DepthPro backend returning deterministic float32 metric depth."""

    def __init__(self):
        self.infer_calls = 0
        self.closed = False

    def infer(self, rgb: np.ndarray) -> np.ndarray:
        self.infer_calls += 1
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        return (0.45 + 0.25 * (yy / max(h, 1)) + 0.05 * (xx / max(w, 1))).astype(np.float32)

    def close(self) -> None:
        self.closed = True


class ScriptedActor:
    """Offline mock CodingClient returning scripted multi-waypoint responses."""

    def __init__(self, scripted_turns: list[dict], *, sleep_s: float = 0.0):
        self.scripted_turns = list(scripted_turns)
        self.sleep_s = sleep_s
        self.calls: list[dict] = []
        self._idx = 0

    def complete(self, messages, tools, effort=None):
        obs_text = ""
        last_user = [m for m in messages if m.get("role") == "user"]
        if last_user:
            for block in last_user[-1].get("content", []):
                if isinstance(block, dict) and block.get("type") == "text":
                    obs_text = block.get("text", "")
                    break
        self.calls.append(
            {
                "effort": effort,
                "num_messages": len(messages),
                "obs_text": obs_text,
            }
        )
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        if self._idx < len(self.scripted_turns):
            resp = self.scripted_turns[self._idx]
            self._idx += 1
            return resp
        return _make_reply([("give_up", {"reason": "script_exhausted"})], call_prefix=f"end_{self._idx}")


def _make_reply(calls: list[tuple[str, dict]], call_prefix: str = "call") -> dict:
    tool_calls = []
    for i, (fn, args) in enumerate(calls):
        tool_calls.append(
            {
                "id": f"{call_prefix}_{i}",
                "type": "function",
                "function": {"name": fn, "arguments": json.dumps(args)},
            }
        )
    return {
        "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": tool_calls}}],
        "usage": {
            "prompt_tokens": 1200,
            "prompt_tokens_details": {"cached_tokens": 900},
            "completion_tokens": 60,
            "completion_tokens_details": {"reasoning_tokens": 20},
        },
    }


def _make_offline_robot(
    *,
    execute: bool = True,
    use_camera_threads: bool = True,
    clock_scale: float = 0.05,
) -> tuple[SO101RealRobot, FakeFeetechBus, dict[str, FakeCamera]]:
    cfg_path, calib_path = _effective_config_and_calib()
    bus = FakeFeetechBus(calib_path)
    cams = {
        "cam_head": FakeCamera(640, 480, (30, 60, 90)),
        "cam_wrist": FakeCamera(640, 480, (90, 60, 30)),
    }
    with mock.patch.object(robot_mod, "_get_group_sync_read_cls", return_value=(FakeGroupSyncRead, 0)):
        robot = SO101RealRobot(
            cfg_path,
            execute=execute,
            bus=bus,
            cams=cams,
            open_hardware=False,
            use_camera_threads=use_camera_threads,
            clock_scale=clock_scale,
        )
    return robot, bus, cams


class TestSignMagnitudeAndTelemetry(unittest.TestCase):
    def test_sign_magnitude_bit10_and_bit15(self):
        # Present_Load uses bit 10 (0x0400)
        self.assertEqual(encode_sign_magnitude(-500, SIGN_BIT_LOAD), (1 << 10) | 500)
        self.assertEqual(decode_sign_magnitude((1 << 10) | 500, SIGN_BIT_LOAD), -500)
        self.assertEqual(decode_sign_magnitude(500, SIGN_BIT_LOAD), 500)
        self.assertEqual(decode_sign_magnitude(0, SIGN_BIT_LOAD), 0)

        # Present_Position / Present_Velocity use bit 15 (0x8000)
        self.assertEqual(encode_sign_magnitude(-120, SIGN_BIT_VELOCITY), (1 << 15) | 120)
        self.assertEqual(decode_sign_magnitude((1 << 15) | 120, SIGN_BIT_VELOCITY), -120)
        self.assertEqual(decode_sign_magnitude((1 << 15) | 42, SIGN_BIT_POSITION), -42)
        self.assertEqual(decode_sign_magnitude(2048, SIGN_BIT_POSITION), 2048)

        # Full 11-byte SRAM parse (addr 56..66) including Status bit 5 (0x20) Overload
        blk = _pack_sts3215_block(
            pos_raw=2150,
            vel_raw=-180,
            load_raw=-500,
            voltage_v=11.4,
            temp_c=38,
            status=0x20,
            moving=1,
        )
        parsed = parse_sts3215_telemetry(
            int.from_bytes(blk[0:2], "little"),
            int.from_bytes(blk[2:4], "little"),
            int.from_bytes(blk[4:6], "little"),
            blk[6],
            blk[7],
            blk[9],
            blk[10],
        )
        self.assertEqual(parsed["raw_pos"], 2150)
        self.assertEqual(parsed["raw_vel"], -180)
        self.assertEqual(parsed["raw_load"], -500)
        self.assertAlmostEqual(parsed["voltage_v"], 11.4, places=2)
        self.assertEqual(parsed["temp_c"], 38)
        self.assertEqual(parsed["status"], 0x20)
        self.assertTrue(parsed["overloaded"])
        self.assertTrue(parsed["moving"])

    def test_single_bus_owner_thread_and_sync_io(self):
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            owner_tid = robot._control.thread_ident
            main_tid = threading.get_ident()
            self.assertIsNotNone(owner_tid)
            self.assertNotEqual(owner_tid, main_tid)

            st = robot.read_state()
            target = [st["eef_xyz_m"][0] + 0.02, st["eef_xyz_m"][1], max(st["eef_xyz_m"][2], 0.12)]
            res = robot.execute_move(target, st["eef_rpy_rad"], None, phase="transit", max_ticks=20)
            self.assertEqual(res["mode"], "executed")

            # Every single bus operation must happen strictly on RobotControlThread!
            self.assertGreater(len(bus.write_log), 0)
            tids = {entry[0] for entry in bus.write_log}
            self.assertEqual(tids, {owner_tid}, f"Bus accessed off-thread: {tids} vs owner {owner_tid}")

            # Verify sync_read and sync_write are used (no per-joint Goal_Position writes for arm)
            ops = [entry[1] for entry in bus.write_log]
            self.assertIn("sync_read", ops)
            self.assertIn("sync_write", ops)
            arm_single_goal_writes = [
                e for e in bus.write_log
                if e[1] == "write" and e[2] == "Goal_Position" and e[3] in ARM_JOINTS
            ]
            self.assertEqual(arm_single_goal_writes, [])
        finally:
            robot.close()


class TestFastKinematicsAndReplay(unittest.TestCase):
    def test_fast_fk_and_60tick_batch_speed_and_accuracy(self):
        kin = SO101Kinematics(URDF_PATH)
        rng = np.random.default_rng(42)

        for _ in range(30):
            q_rad = rng.uniform(-1.0, 1.0, size=5)
            t_ref = kin.fk_rad(q_rad)
            t_fast = kin.fast_fk(q_rad)
            self.assertLess(float(np.max(np.abs(t_ref - t_fast))), 1e-12)

        q_batch = np.linspace(
            np.deg2rad([0.0, -30.0, 40.0, 50.0, 0.0]),
            np.deg2rad([25.0, -10.0, 60.0, 70.0, 20.0]),
            60,
        )
        # Warm-up call then time 60-tick batch
        xyz_batch = kin.fast_fk_xyz_batch(q_batch)
        t0 = time.perf_counter()
        xyz_batch = kin.fast_fk_xyz_batch(q_batch)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ref_xyz = np.array([kin.fk_rad(q)[:3, 3] for q in q_batch])
        self.assertLess(float(np.max(np.abs(xyz_batch - ref_xyz))), 1e-12)
        self.assertLess(dt_ms, 1.0, f"60-tick fast_fk_xyz_batch too slow: {dt_ms:.3f} ms")

    def test_33_logged_targets_ik_replay(self):
        kin_new = SO101Kinematics(URDF_PATH)
        bak_path = SO101_DIR / "kinematics.py.bak_pre_opt"

        targets = []
        for rdir in RUN_LOGS_DIRS:
            if not rdir.is_dir():
                continue
            for p in sorted(rdir.glob("turn_*_log.json")):
                d = json.loads(p.read_text())
                if d.get("call") != "move_eef":
                    continue
                args = d.get("args") or {}
                res = d.get("result") or {}
                m_after = res.get("measured_after") or {}
                q_after = m_after.get("arm_joints_deg")
                if not q_after:
                    continue
                xyz = [float(args["x"]), float(args["y"]), float(args["z"])]
                rpy = (
                    [float(args["roll"]), float(args["pitch"]), float(args["yaw"])]
                    if all(k in args for k in ("roll", "pitch", "yaw"))
                    else None
                )
                targets.append((xyz, rpy, [float(q_after[j]) for j in ARM_JOINTS]))

        if len(targets) >= 30 and bak_path.is_file():
            loader = importlib.machinery.SourceFileLoader("kin_bak", str(bak_path))
            spec = importlib.util.spec_from_loader("kin_bak", loader)
            kin_bak_mod = importlib.util.module_from_spec(spec)
            loader.exec_module(kin_bak_mod)
            kin_old = kin_bak_mod.SO101Kinematics(URDF_PATH)

            old_times, new_times = [], []
            max_pos_diff_mm = 0.0
            max_ori_diff_deg = 0.0
            prev_q = [0.0, -25.0, 45.0, 55.0, 0.0]
            for xyz, rpy, q_after in targets:
                t0 = time.perf_counter()
                _, pe_old, oe_old = kin_old.ik_deg(xyz, rpy, prev_q)
                old_times.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                _, pe_new, oe_new = kin_new.ik_deg(xyz, rpy, prev_q)
                new_times.append((time.perf_counter() - t0) * 1000.0)

                max_pos_diff_mm = max(max_pos_diff_mm, abs(pe_new - pe_old) * 1000.0)
                max_ori_diff_deg = max(max_ori_diff_deg, abs(oe_new - oe_old))
                prev_q = q_after

            self.assertLess(max_pos_diff_mm, 0.1, f"IK pos diff too large: {max_pos_diff_mm:.4f} mm")
            self.assertLess(max_ori_diff_deg, 0.1, f"IK ori diff too large: {max_ori_diff_deg:.4f} deg")
            self.assertLess(
                float(np.mean(new_times)),
                float(np.mean(old_times)) * 0.5,
                f"Expected >=2x speedup: old={np.mean(old_times):.2f}ms new={np.mean(new_times):.2f}ms",
            )
        else:
            # Portable synthetic 33-target reachability & warm-start accuracy test (no local run logs required)
            rng = np.random.default_rng(7)
            prev_q = np.array([0.0, -25.0, 45.0, 55.0, 0.0])
            for _ in range(33):
                q_true = prev_q + rng.uniform(-12.0, 12.0, size=5)
                q_true = np.clip(q_true, np.rad2deg(kin_new.lower_rad) + 5.0, np.rad2deg(kin_new.upper_rad) - 5.0)
                T = kin_new.fk_deg(q_true)
                q_sol, pe, oe = kin_new.ik_deg(T[:3, 3], kin_mod.mat_to_rpy(T[:3, :3]), prev_q)
                self.assertLess(pe * 1000.0, 1.5, f"Synthetic IK pos_err too large: {pe * 1000.0:.3f} mm")
                self.assertLess(oe, 2.0, f"Synthetic IK ori_err too large: {oe:.3f} deg")
                prev_q = q_sol


class TestSafetyGates(unittest.TestCase):
    def test_gate1_hard_ik_error_rejection(self):
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            # Physically unreachable pose (outside arm reach envelope or impossible 6D ori for 5-DoF)
            res = robot.execute_move(
                [0.37, 0.27, 0.29],
                [0.0, 1.4, 0.0],
                None,
                phase="contact",
                max_ticks=20,
            )
            self.assertEqual(res["mode"], "rejected")
            self.assertEqual(res["reason"], "ik_error_exceeded")
            self.assertEqual(bus.sync_write_count, 0, "Rejected IK must send ZERO sync_write packets!")
        finally:
            robot.close()

    def test_gate2_mid_arc_fk_table_collision_reject_and_auto_via(self):
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            # Direct unit test of validate_trajectory_fk() on an arc whose endpoints are above floor
            # while mid-arc dips below table_z + gravity_sag_margin
            st0 = robot.read_state()
            q_high = np.array([st0["arm_joints_deg"][j] for j in ARM_JOINTS], dtype=np.float64)
            q_low, pe, _ = robot.kin.ik_deg([0.24, 0.0, 0.008], st0["eef_rpy_rad"], q_high)
            self.assertLess(pe, 0.01)
            q_arc = np.vstack([q_high, q_low, q_high])
            # Temporarily raise min_z_table_m slightly above q_low's Z to guarantee mid-arc violation
            low_z = float(robot.kin.fast_fk_xyz(np.deg2rad(q_low))[2])
            orig_min_z = robot.cfg["safety"]["min_z_table_m"]
            orig_sag = robot.cfg["safety"]["gravity_sag_margin_m"]
            robot.cfg["safety"]["min_z_table_m"] = low_z + 0.010
            robot.cfg["safety"]["gravity_sag_margin_m"] = 0.004
            ok_fk, fk_info = robot.validate_trajectory_fk(q_arc, z_floor_m=low_z + 0.014)
            self.assertFalse(ok_fk)
            self.assertEqual(fk_info["reason"], "mid_trajectory_table_collision")
            self.assertAlmostEqual(fk_info["min_arc_z_m"], low_z, places=4)

            # Test calibrated joint limit rejection on validate_trajectory_fk
            robot.cfg["safety"]["min_z_table_m"] = orig_min_z
            robot.cfg["safety"]["gravity_sag_margin_m"] = orig_sag
            q_oob = np.array([[220.0, -25.0, 45.0, 55.0, 0.0]])
            ok_lim, lim_info = robot.validate_trajectory_fk(q_oob, z_floor_m=0.004)
            self.assertFalse(ok_lim)
            self.assertEqual(lim_info["reason"], "joint_limit_exceeded")

            # End-to-end Gate 2 test in plan_waypoint(): mock direct arc dipping below floor while
            # elevated via-point arc stays safely above floor -> contact REJECTS, transit AUTO-VIA!
            st = robot.read_state()
            target = [st["eef_xyz_m"][0] + 0.04, st["eef_xyz_m"][1] + 0.03, 0.06]
            real_validate = robot.validate_trajectory_fk

            def _dip_on_direct_only(q_traj, *, z_floor_m):
                # Direct trajectory stays near z~0.06 (<0.105), whereas auto via-point rises to safe_transit_z=0.12
                zs = robot.kin.fast_fk_xyz_batch(np.deg2rad(q_traj))[:, 2]
                if float(np.max(zs)) < 0.072:
                    return False, {"reason": "mid_trajectory_table_collision", "min_arc_z_m": -0.002}
                return real_validate(q_traj, z_floor_m=z_floor_m)

            with mock.patch.object(robot, "validate_trajectory_fk", side_effect=_dip_on_direct_only):
                # Contact phase MUST reject before tick 1!
                res_contact = robot.execute_move(target, st["eef_rpy_rad"], None, phase="contact", max_ticks=20)
                self.assertEqual(res_contact["mode"], "rejected")
                self.assertEqual(res_contact["reason"], "mid_trajectory_table_collision")
                self.assertEqual(bus.sync_write_count, 0)

                # Transit phase MUST auto-insert safe elevated via-point and pass full-tick FK!
                wp_transit, rej_transit = robot.plan_waypoint(
                    target, st["eef_rpy_rad"], None, phase="transit", max_ticks=60
                )
                self.assertIsNone(rej_transit)
                self.assertIsNotNone(wp_transit)
                self.assertTrue(wp_transit.via_inserted)
                self.assertGreaterEqual(wp_transit.min_arc_z_m, 0.008)
        finally:
            robot.close()

    def test_gate3_voltage_drop_and_tracking_error_and_arm_overload_watchdogs(self):
        # 3a. Voltage drop < 10.5V mid-motion -> abort, hold measured pos, NEVER disable arm torque
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.01)
        try:
            st = robot.read_state()
            bus.inject_voltage_after_tick = (3, 10.2)
            target = [st["eef_xyz_m"][0] + 0.05, st["eef_xyz_m"][1] + 0.05, 0.14]
            res = robot.execute_move(target, st["eef_rpy_rad"], None, phase="transit", max_ticks=40)
            self.assertEqual(res["mode"], "aborted")
            self.assertEqual(res["reason"], "low_bus_voltage")
            arm_torque_off = [
                e for e in bus.write_log
                if e[1] == "write" and e[2] == "Torque_Enable" and e[3] in ARM_JOINTS and e[4] == 0
            ]
            self.assertEqual(arm_torque_off, [], "Arm torque MUST NEVER be dropped on voltage abort!")
        finally:
            robot.close()

        # 3b. Stalled arm joint -> tracking error > 15 deg -> abort & hold, NEVER drop arm torque
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.01)
        try:
            st = robot.read_state()
            bus.inject_freeze_joint = ("shoulder_pan", 1)
            target = [st["eef_xyz_m"][0], st["eef_xyz_m"][1] + 0.14, 0.14]
            res = robot.execute_move(target, st["eef_rpy_rad"], None, phase="transit", max_ticks=40)
            self.assertEqual(res["mode"], "aborted")
            self.assertTrue(res["reason"].startswith("tracking_error:"))
            arm_torque_off = [
                e for e in bus.write_log
                if e[1] == "write" and e[2] == "Torque_Enable" and e[3] in ARM_JOINTS and e[4] == 0
            ]
            self.assertEqual(arm_torque_off, [])
        finally:
            robot.close()

        # 3c. Hardware Overload on arm joint -> abort & hold, NEVER drop arm torque
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.01)
        try:
            st = robot.read_state()
            bus.inject_arm_overload = ("elbow_flex", 2)
            target = [st["eef_xyz_m"][0] + 0.05, st["eef_xyz_m"][1] + 0.04, 0.14]
            res = robot.execute_move(target, st["eef_rpy_rad"], None, phase="transit", max_ticks=40)
            self.assertEqual(res["mode"], "aborted")
            self.assertEqual(res["reason"], "arm_overload:elbow_flex")
            arm_torque_off = [
                e for e in bus.write_log
                if e[1] == "write" and e[2] == "Torque_Enable" and e[3] in ARM_JOINTS and e[4] == 0
            ]
            self.assertEqual(arm_torque_off, [])
        finally:
            robot.close()

    def test_gate3_gripper_overload_backoff_order_and_contact_stall(self):
        # 3d. Gripper Overload bit 5 (id_=6): Goal_Position backoff MUST occur BEFORE Torque_Enable 0->1
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            st = robot.read_state()
            gc = bus.calib["gripper"]
            stall_raw = int(gc["range_min"] + 0.30 * (gc["range_max"] - gc["range_min"]))
            bus.inject_gripper_overload_at_poll = (2, stall_raw)

            res = robot.execute_move(st["eef_xyz_m"], st["eef_rpy_rad"], 0.0, phase="contact", max_ticks=20)
            self.assertEqual(res["mode"], "executed")
            self.assertTrue(res["overload_recovered"])

            # Inspect exact chronological order of gripper writes AFTER overload
            grip_writes = [
                (i, e[2], e[3], e[4])
                for i, e in enumerate(bus.write_log)
                if e[1] == "write" and e[3] == "gripper"
            ]
            goal_idxs = [(i, val) for i, reg, _, val in grip_writes if reg == "Goal_Position"]
            tq0_idxs = [i for i, reg, _, val in grip_writes if reg == "Torque_Enable" and val == 0]
            tq1_after_tq0 = [i for i, reg, _, val in grip_writes if reg == "Torque_Enable" and val == 1 and tq0_idxs and i > tq0_idxs[0]]

            self.assertTrue(goal_idxs, f"Expected Goal_Position backoff write, got {grip_writes}")
            self.assertTrue(tq0_idxs, f"Expected Torque_Enable=0 clear on gripper, got {grip_writes}")
            self.assertTrue(tq1_after_tq0, f"Expected Torque_Enable=1 re-enable on gripper, got {grip_writes}")
            backoff_idx, backoff_val = goal_idxs[-1]
            self.assertLess(backoff_idx, tq0_idxs[0], "Goal_Position backoff MUST precede Torque_Enable=0!")
            self.assertLess(tq0_idxs[0], tq1_after_tq0[0], "Torque_Enable=0 MUST precede Torque_Enable=1!")
            self.assertGreater(backoff_val, stall_raw, "Closing stall must back off open (> stall_raw)!")

            # Arm joints 1..5 MUST NEVER receive Torque_Enable=0 during gripper overload recovery
            arm_tq0 = [
                e for e in bus.write_log
                if e[1] == "write" and e[2] == "Torque_Enable" and e[3] in ARM_JOINTS and e[4] == 0
            ]
            self.assertEqual(arm_tq0, [])
        finally:
            robot.close()

        # 3e. 50 Hz Contact-stall detection (|load|>=350 & |delta_pos|<0.5% for 100ms) backs off early
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.05)
        try:
            st = robot.read_state()
            gc = bus.calib["gripper"]
            stall_raw = int(gc["range_min"] + 0.35 * (gc["range_max"] - gc["range_min"]))
            bus.inject_gripper_contact_stall = (stall_raw, -420)

            res = robot.execute_move(st["eef_xyz_m"], st["eef_rpy_rad"], 0.0, phase="contact", max_ticks=20)
            self.assertEqual(res["mode"], "executed")
            self.assertTrue(res["grasp_stalled"], "Contact-stall back-off should trigger even when Moving==0 under high load!")
            # Unscaled equivalent should be well below fixed 0.85s wait (~0.12-0.25s)
            self.assertLess(res["gripper_s"], 0.5 * 0.05 * 20)
            grip_goals = [
                e[4] for e in bus.write_log
                if e[1] == "write" and e[2] == "Goal_Position" and e[3] == "gripper"
            ]
            self.assertTrue(grip_goals and grip_goals[-1] == stall_raw + 20)
        finally:
            robot.close()


class TestGate4AsyncTransitAndCameras(unittest.TestCase):
    def test_contact_barrier_enforcement(self):
        robot, _, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            st = robot.read_state()
            far_high = [st["eef_xyz_m"][0] + 0.05, st["eef_xyz_m"][1] + 0.07, 0.14]
            near_low = [st["eef_xyz_m"][0] + 0.04, st["eef_xyz_m"][1], 0.025]

            # 1. Qualifying free-space transit -> ALLOWED
            wp_ok, rej = robot.plan_waypoint(far_high, st["eef_rpy_rad"], None, phase="transit", max_ticks=60)
            self.assertIsNone(rej)
            self.assertTrue(wp_ok.can_overlap_transit)

            # 2. phase == "contact" -> BLOCKED
            wp_c, rej = robot.plan_waypoint(far_high, st["eef_rpy_rad"], None, phase="contact", max_ticks=60)
            self.assertIsNone(rej)
            self.assertFalse(wp_c.can_overlap_transit)
            with self.assertRaises(ValueError):
                robot.submit_async_transit(wp_c)

            # 3. Low Z (< 0.05m) even if phase="transit" -> BLOCKED
            wp_low, rej = robot.plan_waypoint(near_low, st["eef_rpy_rad"], None, phase="transit", max_ticks=60)
            self.assertIsNone(rej)
            self.assertFalse(wp_low.can_overlap_transit)

            # 4. Gripper change > 5% during transit -> BLOCKED
            wp_grip, rej = robot.plan_waypoint(far_high, st["eef_rpy_rad"], 0.0, phase="transit", max_ticks=60)
            self.assertIsNone(rej)
            self.assertFalse(wp_grip.can_overlap_transit)
        finally:
            robot.close()

    def test_preempt_and_execute_smooth_ramp_from_live_q(self):
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.08)
        try:
            st = robot.read_state()
            # Long transit (~20+ ticks) so we can preempt mid-flight
            target_a = [st["eef_xyz_m"][0] + 0.02, st["eef_xyz_m"][1] + 0.13, 0.15]
            wp_a, rej = robot.plan_waypoint(target_a, st["eef_rpy_rad"], None, phase="transit", max_ticks=60)
            self.assertIsNone(rej)
            self.assertTrue(wp_a.can_overlap_transit)

            fut, inf = robot.submit_async_transit(wp_a)
            self.assertTrue(inf.active)
            # Wait until a few ticks have executed
            t_wait = time.monotonic()
            while bus.sync_write_count < 3 and (time.monotonic() - t_wait) < 2.0:
                time.sleep(0.005)

            target_b = [st["eef_xyz_m"][0] + 0.03, st["eef_xyz_m"][1] - 0.06, 0.15]
            prev_res, new_res = robot.preempt_and_execute(
                target_b, st["eef_rpy_rad"], None, phase="transit", max_ticks=60
            )
            self.assertIsNotNone(prev_res)
            self.assertEqual(prev_res["mode"], "preempted")
            self.assertEqual(new_res["mode"], "executed")

            # Verify EVERY consecutive sync_write arm command step is <= 5.05 deg/tick (no jump!)
            sync_writes = [e[3] for e in bus.write_log if e[1] == "sync_write" and e[2] == "Goal_Position"]
            self.assertGreater(len(sync_writes), 4)
            prev_deg = None
            max_step_deg = 0.0
            for goals in sync_writes:
                cur_deg = np.array([robot._raw_to_deg(j, goals[j]) for j in ARM_JOINTS])
                if prev_deg is not None:
                    step = float(np.max(np.abs(cur_deg - prev_deg)))
                    max_step_deg = max(max_step_deg, step)
                prev_deg = cur_deg
            self.assertLessEqual(
                max_step_deg,
                5.15,
                f"Preemption introduced discontinuity jump: max_step_deg={max_step_deg:.2f}",
            )
        finally:
            robot.close()

    def test_camera_ring_buffer_fresh_post_settle_capture(self):
        robot, bus, cams = _make_offline_robot(execute=False, use_camera_threads=True, clock_scale=0.05)
        try:
            # Wait briefly for background ring buffers to spin up and grab initial frames
            time.sleep(0.03)
            bus.inject_high_vel_reads = 2  # Velocity gate must spin until < 10 deg/s
            t0 = time.monotonic()
            frames = robot.capture_post_settle(settle_margin_s=0.04)
            self.assertEqual(bus.inject_high_vel_reads, 0, "Velocity gate did not wait for low speed!")
            self.assertEqual(set(frames.keys()), {"cam_head", "cam_wrist"})
            self.assertEqual(frames["cam_head"].shape, (480, 640, 3))
            self.assertEqual(frames["cam_wrist"].shape, (480, 640, 3))
            # Verify BGR->RGB conversion occurred (FakeCamera cam_head BGR=(30,60,90) -> RGB=(90,60,30))
            self.assertEqual(tuple(frames["cam_head"][10, 10]), (90, 60, 30))
            self.assertGreater(cams["cam_head"].grab_count, 1)
            self.assertGreaterEqual(time.monotonic() - t0, 0.001)
        finally:
            robot.close()


class TestRunnerPipelineIntegration(unittest.TestCase):
    def test_calibrated_grid_overlay_and_uv_table(self):
        cfg = yaml.safe_load(CONFIG_PATH.read_text())
        cam_cfg = cfg["cameras"]["cam_head"]
        self.assertTrue(cam_cfg.get("calibrated"))

        # Round-trip projection accuracy check at table_z and z=0.06
        base_T_cam = np.array(cam_cfg["extrinsics_base_T_cam"]["matrix_4x4"], dtype=np.float64)
        intr = cam_cfg["intrinsics"]
        for z_val in (float(cam_cfg["table_z_m"]), 0.06):
            for x, y in ((0.20, 0.00), (0.25, 0.10), (0.15, -0.10)):
                uv = runner_mod.project_base_to_pixel(np.array([x, y, z_val]), base_T_cam, intr)
                self.assertIsNotNone(uv)
                xy_back = runner_mod.unproject_pixel_to_plane(uv[0], uv[1], z_val, base_T_cam, intr)
                self.assertIsNotNone(xy_back)
                self.assertLess(math.hypot(xy_back[0] - x, xy_back[1] - y), 1e-4)

        # Grid overlay must NOT mutate raw RGB buffer (DepthPro receives clean raw RGB)
        raw = np.full((480, 640, 3), 120, dtype=np.uint8)
        raw_before = raw.copy()
        overlaid = runner_mod.render_metric_grid_overlay(raw, cam_cfg, grid_spacing_m=0.05)
        self.assertTrue(np.array_equal(raw, raw_before), "Grid overlay mutated input RGB array!")
        self.assertFalse(np.array_equal(overlaid, raw_before), "Grid overlay produced no visible lines!")

        # 4x4 projection table at z=table_z and z=0.06m
        table = runner_mod.build_uv_projection_table(cam_cfg)
        planes = table.get("planes") or table
        self.assertGreaterEqual(len(planes), 2, f"Expected >=2 Z planes, got {table.keys()}")

    def test_multi_waypoint_6d_dynamic_effort_and_no_double_log(self):
        robot, _, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.01)
        depth_model = FakeDepthModel()
        try:
            st = robot.read_state()
            # Generate two genuinely reachable 6D poses on the 5-DoF SO-101 manifold via FK
            T1 = robot.kin.fk_deg([8.0, -22.0, 35.0, 62.0, 12.0])
            rpy1 = kin_mod.mat_to_rpy(T1[:3, :3])
            T2 = robot.kin.fk_deg([8.0, -14.0, 48.0, 50.0, 20.0])
            rpy2 = kin_mod.mat_to_rpy(T2[:3, :3])
            wp1 = {
                "x": round(float(T1[0, 3]), 4),
                "y": round(float(T1[1, 3]), 4),
                "z": round(float(T1[2, 3]), 4),
                "roll": round(float(rpy1[0]), 4),
                "pitch": round(float(rpy1[1]), 4),
                "yaw": round(float(rpy1[2]), 4),
                "phase": "transit",
                "max_ticks": 30,
            }
            wp2 = {
                "x": round(float(T2[0, 3]), 4),
                "y": round(float(T2[1, 3]), 4),
                "z": round(float(T2[2, 3]), 4),
                "roll": round(float(rpy2[0]), 4),
                "pitch": round(float(rpy2[1]), 4),
                "yaw": round(float(rpy2[2]), 4),
                "gripper_pct": 85.0,
                "phase": "contact",
                "max_ticks": 20,
            }
            actor = ScriptedActor(
                [
                    _make_reply([("move_eef", wp1), ("move_eef", wp2)], call_prefix="t1"),
                    _make_reply([("give_up", {"reason": "done"})], call_prefix="t2"),
                ]
            )
            args = argparse.Namespace(
                task="pick up block",
                max_turns=5,
                img_format="jpeg",
                device="cpu",
                pipeline_tier=3,
                depth_mode="on_demand",
                no_grid_overlay=False,
                no_transit_overlap=False,
            )
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td)
                summary = runner_mod.run_episode(robot, depth_model, actor, args, run_dir)

                # Must have exactly 2 turn entries (NO double-counting on 2-call turn!)
                self.assertEqual(len(summary["turns"]), 2)
                self.assertEqual(summary["turns"][0]["num_waypoints"], 2)
                self.assertEqual(summary["turns"][0]["effort"], "medium")
                self.assertEqual(summary["turns"][1]["effort"], "medium")  # prev_was_contact=True
                self.assertNotIn("minimal", [c["effort"] for c in actor.calls])

                # DepthPro ran only on Turn 1 (cam_head only in on_demand mode!)
                self.assertEqual(summary["turns"][0]["depth_computed"], ["cam_head"])
                self.assertEqual(summary["turns"][1]["depth_computed"], [])
                self.assertEqual(depth_model.infer_calls, 1)

                # Turn 1 JSON log has both calls & results and PNGs exist
                t1_log = json.loads((run_dir / "turn_01_log.json").read_text())
                self.assertEqual(len(t1_log["calls"]), 2)
                self.assertEqual(len(t1_log["results"]), 2)
                self.assertAlmostEqual(t1_log["calls"][0]["args"]["roll"], wp1["roll"], places=4)
                self.assertAlmostEqual(t1_log["calls"][1]["args"]["yaw"], wp2["yaw"], places=4)
                self.assertTrue((run_dir / "turn_01_cam_head_rgb.png").is_file())
                self.assertTrue((run_dir / "latency_summary.json").is_file())
        finally:
            robot.close()

    def test_tier1_two_cam_depth_cpu_gpu_overlap(self):
        robot, _, _ = _make_offline_robot(execute=False, use_camera_threads=False, clock_scale=0.01)
        depth_model = FakeDepthModel()
        try:
            actor = ScriptedActor([_make_reply([("give_up", {"reason": "tier1_done"})], call_prefix="t1")])
            args = argparse.Namespace(
                task="inspect scene",
                max_turns=3,
                img_format="png",
                device="cpu",
                pipeline_tier=1,
                depth_mode="all",
                no_grid_overlay=False,
                no_transit_overlap=True,
            )
            with tempfile.TemporaryDirectory() as td:
                summary = runner_mod.run_episode(robot, depth_model, actor, args, Path(td))
                self.assertEqual(len(summary["turns"]), 1)
                self.assertEqual(summary["turns"][0]["depth_computed"], ["cam_head", "cam_wrist"])
                self.assertEqual(depth_model.infer_calls, 2)
                # Verify real depth.encode_depth succeeded with kwargs (no failure note in obs_text)
                self.assertNotIn("prediction failed", actor.calls[0]["obs_text"])
                self.assertNotIn("mismatch", actor.calls[0]["obs_text"])
        finally:
            robot.close()

    def test_tier3_async_transit_overlap_commit_accept_and_discard(self):
        # Case A: Qualifying async transit succeeds -> overlapped_hidden_s > 0 & effort="low" on Turn 2
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.05)
        depth_model = FakeDepthModel()
        try:
            st = robot.read_state()
            transit_target = {
                "x": round(st["eef_xyz_m"][0] + 0.02, 4),
                "y": round(st["eef_xyz_m"][1] + 0.09, 4),
                "z": 0.15,
                "roll": st["eef_rpy_rad"][0],
                "pitch": st["eef_rpy_rad"][1],
                "yaw": st["eef_rpy_rad"][2],
                "phase": "transit",
                "max_ticks": 40,
            }
            actor = ScriptedActor(
                [
                    _make_reply([("move_eef", transit_target)], call_prefix="t1"),
                    _make_reply([("give_up", {"reason": "arrived"})], call_prefix="t2"),
                ],
                sleep_s=0.08,  # Overlaps with in-flight transit!
            )
            args = argparse.Namespace(
                task="move over block",
                max_turns=4,
                img_format="jpeg",
                device="cpu",
                pipeline_tier=3,
                depth_mode="on_demand",
                no_grid_overlay=False,
                no_transit_overlap=False,
            )
            with tempfile.TemporaryDirectory() as td:
                summary = runner_mod.run_episode(robot, depth_model, actor, args, Path(td))
                self.assertEqual(len(summary["turns"]), 2)
                self.assertFalse(summary["turns"][1]["speculative_discarded"])
                self.assertGreater(summary["turns"][1]["overlapped_hidden_s"], 0.0)
                self.assertEqual(actor.calls[1]["effort"], "low")
                self.assertIn("In-flight async transit", actor.calls[1]["obs_text"])
                self.assertIn("predicted_arrival_eef_xyz_m", actor.calls[1]["obs_text"])
        finally:
            robot.close()

        # Case B: Drift > 20mm during async transit -> commit guard discards & forces Turn 3 recovery
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.04)
        depth_model = FakeDepthModel()
        try:
            st = robot.read_state()
            bus.inject_transit_drift_ticks = {"shoulder_pan": 110}  # ~9.7 deg (<15 deg watchdog) -> ~42mm > 20mm EEF drift!
            transit_target = {
                "x": round(st["eef_xyz_m"][0] + 0.02, 4),
                "y": round(st["eef_xyz_m"][1] + 0.09, 4),
                "z": 0.15,
                "roll": st["eef_rpy_rad"][0],
                "pitch": st["eef_rpy_rad"][1],
                "yaw": st["eef_rpy_rad"][2],
                "phase": "transit",
                "max_ticks": 40,
            }
            next_move = dict(transit_target, z=0.08, phase="contact")
            actor = ScriptedActor(
                [
                    _make_reply([("move_eef", transit_target)], call_prefix="t1"),
                    _make_reply([("move_eef", next_move)], call_prefix="t2"),
                    _make_reply([("give_up", {"reason": "recovered"})], call_prefix="t3"),
                ],
                sleep_s=0.05,
            )
            args = argparse.Namespace(
                task="drift test",
                max_turns=5,
                img_format="jpeg",
                device="cpu",
                pipeline_tier=3,
                depth_mode="on_demand",
                no_grid_overlay=False,
                no_transit_overlap=False,
            )
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td)
                summary = runner_mod.run_episode(robot, depth_model, actor, args, run_dir)
                self.assertEqual(len(summary["turns"]), 3)
                self.assertTrue(summary["turns"][1]["speculative_discarded"])
                # Turn 3 MUST recover with effort="medium" and fresh on-demand cam_head depth!
                self.assertEqual(actor.calls[2]["effort"], "medium")
                self.assertEqual(summary["turns"][2]["depth_computed"], ["cam_head"])
                t2_log = json.loads((run_dir / "turn_02_log.json").read_text())
                self.assertEqual(t2_log["results"][0]["mode"], "discarded_speculative")
                self.assertIn("eef_drift_exceeded", t2_log["results"][0]["reason"])
        finally:
            robot.close()

        # Case C: Grasp lost during async transit -> commit guard rejects with grasp_lost_during_transit
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            st = robot.read_state()
            # Simulate holding object (commanded 0%, measured 25%), then object slips to 0%
            gc = bus.calib["gripper"]
            bus.pos_raw["gripper"] = gc["range_min"]  # 0.0%
            live = robot.read_state()
            ok, reason = robot.check_commit_guard(
                live["eef_xyz_m"],
                expected_holding_object=True,
                live_state=live,
            )
            self.assertFalse(ok)
            self.assertTrue(reason.startswith("grasp_lost_during_transit"))
        finally:
            robot.close()

    def test_dry_run_default_never_enables_torque_or_moves(self):
        parsed = runner_mod.build_arg_parser().parse_args(["--task", "dry run check"])
        self.assertFalse(parsed.execute, "--execute MUST default to False (dry-run)!")

        robot, bus, _ = _make_offline_robot(execute=False, use_camera_threads=False, clock_scale=0.01)
        depth_model = FakeDepthModel()
        try:
            st = robot.read_state()
            move = {
                "x": round(st["eef_xyz_m"][0] + 0.03, 4),
                "y": round(st["eef_xyz_m"][1], 4),
                "z": 0.12,
                "roll": st["eef_rpy_rad"][0],
                "pitch": st["eef_rpy_rad"][1],
                "yaw": st["eef_rpy_rad"][2],
                "gripper_pct": 10.0,
                "phase": "contact",
            }
            actor = ScriptedActor(
                [
                    _make_reply([("move_eef", move)], call_prefix="d1"),
                    _make_reply([("give_up", {"reason": "dry_done"})], call_prefix="d2"),
                ]
            )
            args = argparse.Namespace(
                task="dry run test",
                max_turns=3,
                img_format="jpeg",
                device="cpu",
                pipeline_tier=3,
                depth_mode="on_demand",
                no_grid_overlay=False,
                no_transit_overlap=False,
            )
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td)
                summary = runner_mod.run_episode(robot, depth_model, actor, args, run_dir)
                self.assertEqual(len(summary["turns"]), 2)
                self.assertFalse(summary["transit_overlap"])
                t1_log = json.loads((run_dir / "turn_01_log.json").read_text())
                self.assertEqual(t1_log["results"][0]["mode"], "dry_run")
                # ZERO Torque_Enable or Goal_Position writes in dry-run!
                writes = [e for e in bus.write_log if e[1] in ("write", "sync_write")]
                self.assertEqual(writes, [], f"Dry-run wrote to bus: {writes}")
        finally:
            robot.close()



class TestReviewerRegressionFixes(unittest.TestCase):
    """Regression tests for all 6 reviewer findings (#54)."""

    def test_fix1_gripper_overload_rxpacket_exception_and_equal_cmd_backoff(self):
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            bus.raise_on_overload_write = True
            st = robot.read_state()
            gc = bus.calib["gripper"]
            stall_raw = int(gc["range_min"] + 0.30 * (gc["range_max"] - gc["range_min"]))
            bus.inject_gripper_overload_at_poll = (2, stall_raw)

            # Must NOT crash when FeetechMotorsBus.write raises RuntimeError("[RxPacketError] Overload!")
            res = robot.execute_move(st["eef_xyz_m"], st["eef_rpy_rad"], 0.0, phase="contact", max_ticks=20)
            self.assertEqual(res["mode"], "executed")
            self.assertTrue(res["overload_recovered"])

            grip_writes = [
                (i, e[2], e[4])
                for i, e in enumerate(bus.write_log)
                if e[1] == "write" and e[3] == "gripper"
            ]
            goal_idxs = [(i, v) for i, reg, v in grip_writes if reg == "Goal_Position"]
            tq0_idxs = [i for i, reg, v in grip_writes if reg == "Torque_Enable" and v == 0]
            tq1_after = [i for i, reg, v in grip_writes if reg == "Torque_Enable" and v == 1 and tq0_idxs and i > tq0_idxs[0]]
            self.assertEqual(len(tq0_idxs), 1, f"Expected single Torque_Enable=0 cycle, got {grip_writes}")
            self.assertLess(goal_idxs[-1][0], tq0_idxs[0])
            self.assertLess(tq0_idxs[0], tq1_after[0])
            self.assertGreater(goal_idxs[-1][1], stall_raw)

            # Verify cmd_raw == present_raw still eases open (+backoff_ticks) to relieve pinch
            safe_eq = robot._control._safe_backoff_and_clear_gripper_overload(stall_raw, stall_raw)
            self.assertEqual(safe_eq, stall_raw + 20)

            # Verify non-overload errors are NEVER swallowed by _write_ignore_overload
            with mock.patch.object(bus, "write", side_effect=ConnectionError("serial disconnected")):
                with self.assertRaises(ConnectionError):
                    robot._control._write_ignore_overload("Goal_Position", "gripper", stall_raw)
            with mock.patch.object(bus, "write", side_effect=RuntimeError("other bus failure")):
                with self.assertRaises(RuntimeError):
                    robot._control._write_ignore_overload("Goal_Position", "gripper", stall_raw)
        finally:
            robot.close()

    def test_fix2_build_state_dict_pure_and_no_double_overload_recovery(self):
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            telem = robot._control._read_all_telemetry_on_bus()
            telem["gripper"]["overloaded"] = True
            writes_before = len([e for e in bus.write_log if e[1] == "write"])
            state, _ = robot._control._build_state_dict(telem)
            writes_after = len([e for e in bus.write_log if e[1] == "write"])
            self.assertEqual(writes_before, writes_after, "_build_state_dict MUST be strictly pure (0 bus writes)!")
            self.assertIn("gripper", state["overloaded_joints"])

            # During arm motion, gripper overload on a tick must trigger Torque_Enable=0 EXACTLY ONCE (not twice!)
            bus.write_log.clear()
            bus.raise_on_overload_write = True
            st = robot.read_state()
            bus.inject_gripper_overload_on_tick = 2
            target = [st["eef_xyz_m"][0] + 0.03, st["eef_xyz_m"][1] + 0.04, 0.14]
            res = robot.execute_move(target, st["eef_rpy_rad"], None, phase="transit", max_ticks=30)
            self.assertEqual(res["mode"], "executed")
            self.assertTrue(res["overload_recovered"])
            grip_tq0 = [
                e for e in bus.write_log
                if e[1] == "write" and e[2] == "Torque_Enable" and e[3] == "gripper" and e[4] == 0
            ]
            self.assertEqual(len(grip_tq0), 1, f"Gripper Torque_Enable=0 fired {len(grip_tq0)}x instead of 1x!")
        finally:
            robot.close()

    def test_fix3_pre_tick1_arm_overload_abort_and_preempt_now_aborted_discard(self):
        # 3a. Pre-tick-1 arm overload -> immediate abort with 0 ticks & 0 sync_writes
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            st = robot.read_state()
            bus.status_byte["shoulder_lift"] = 0x20
            target = [st["eef_xyz_m"][0] + 0.03, st["eef_xyz_m"][1], 0.14]
            res = robot.execute_move(target, st["eef_rpy_rad"], None, phase="transit", max_ticks=30)
            self.assertEqual(res["mode"], "aborted")
            self.assertEqual(res["reason"], "arm_overload:shoulder_lift")
            self.assertEqual(res["ticks_executed"], 0)
            self.assertEqual(bus.sync_write_count, 0, "Pre-tick-1 arm overload must send 0 sync_writes!")
        finally:
            robot.close()

        # 3b. preempt_now MUST STILL discard when in-flight async transit aborted (voltage drop)
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.04)
        depth_model = FakeDepthModel()
        try:
            st = robot.read_state()
            bus.inject_voltage_after_tick = (2, 10.1)  # Aborts in-flight transit!
            transit_target = {
                "x": round(st["eef_xyz_m"][0] + 0.02, 4),
                "y": round(st["eef_xyz_m"][1] + 0.09, 4),
                "z": 0.15,
                "roll": st["eef_rpy_rad"][0],
                "pitch": st["eef_rpy_rad"][1],
                "yaw": st["eef_rpy_rad"][2],
                "phase": "transit",
                "max_ticks": 40,
            }
            preempt_target = dict(transit_target, y=round(st["eef_xyz_m"][1] - 0.03, 4), commit_mode="preempt_now")
            actor = ScriptedActor(
                [
                    _make_reply([("move_eef", transit_target)], call_prefix="p1"),
                    _make_reply([("move_eef", preempt_target)], call_prefix="p2"),
                    _make_reply([("give_up", {"reason": "done"})], call_prefix="p3"),
                ],
                sleep_s=0.06,
            )
            args = argparse.Namespace(
                task="preempt abort test",
                max_turns=5,
                img_format="jpeg",
                device="cpu",
                pipeline_tier=3,
                depth_mode="on_demand",
                no_grid_overlay=False,
                no_transit_overlap=False,
            )
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td)
                summary = runner_mod.run_episode(robot, depth_model, actor, args, run_dir)
                self.assertEqual(len(summary["turns"]), 3)
                self.assertTrue(summary["turns"][1]["speculative_discarded"])
                t2_log = json.loads((run_dir / "turn_02_log.json").read_text())
                self.assertEqual(t2_log["results"][0]["mode"], "discarded_speculative")
                self.assertIn("in_flight_aborted:low_bus_voltage", t2_log["results"][0]["reason"])
        finally:
            robot.close()

    def test_fix4_give_up_never_discarded_on_commit_guard_failure(self):
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.04)
        depth_model = FakeDepthModel()
        try:
            st = robot.read_state()
            bus.inject_transit_drift_ticks = {"shoulder_pan": 260}  # Huge drift -> Commit Guard would fail!
            transit_target = {
                "x": round(st["eef_xyz_m"][0] + 0.02, 4),
                "y": round(st["eef_xyz_m"][1] + 0.09, 4),
                "z": 0.15,
                "roll": st["eef_rpy_rad"][0],
                "pitch": st["eef_rpy_rad"][1],
                "yaw": st["eef_rpy_rad"][2],
                "phase": "transit",
                "max_ticks": 40,
            }
            actor = ScriptedActor(
                [
                    _make_reply([("move_eef", transit_target)], call_prefix="g1"),
                    _make_reply([("give_up", {"reason": "task_complete"})], call_prefix="g2"),
                ],
                sleep_s=0.05,
            )
            args = argparse.Namespace(
                task="give up safety test",
                max_turns=5,
                img_format="jpeg",
                device="cpu",
                pipeline_tier=3,
                depth_mode="on_demand",
                no_grid_overlay=False,
                no_transit_overlap=False,
            )
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td)
                summary = runner_mod.run_episode(robot, depth_model, actor, args, run_dir)
                self.assertEqual(len(summary["turns"]), 2, "give_up MUST stop episode cleanly, not be discarded!")
                self.assertFalse(summary["turns"][1]["speculative_discarded"])
                t2_log = json.loads((run_dir / "turn_02_log.json").read_text())
                self.assertEqual(t2_log["results"][0]["status"], "stopped")
        finally:
            robot.close()

    def test_fix5_turn1_explicit_gripper_50pct_on_transit_not_skipped(self):
        robot, bus, _ = _make_offline_robot(execute=True, use_camera_threads=False, clock_scale=0.02)
        try:
            # Physical gripper starts closed at ~10%, while default last_gripper_cmd_pct is 50.0 and _has_gripper_cmd=False
            gc = bus.calib["gripper"]
            bus.pos_raw["gripper"] = int(gc["range_min"] + 0.10 * (gc["range_max"] - gc["range_min"]))
            st = robot.read_state()
            self.assertFalse(robot._has_gripper_cmd)

            far_high = [st["eef_xyz_m"][0] + 0.03, st["eef_xyz_m"][1] + 0.08, 0.14]
            wp1, rej1 = robot.plan_waypoint(far_high, st["eef_rpy_rad"], 50.0, phase="transit", max_ticks=40)
            self.assertIsNone(rej1)
            self.assertGreater(wp1.gripper_delta_pct, 30.0, "Explicit Turn 1 gripper_pct=50.0 must NOT be skipped!")
            self.assertFalse(wp1.can_overlap_transit, "Contact Barrier must block overlap when jaws open 10%->50%!")

            # Execute it -> sets _has_gripper_cmd = True; now simulate jaws held at 35% against object
            res = robot._control.execute_planned_sync(wp1)
            self.assertEqual(res["mode"], "executed")
            self.assertTrue(robot._has_gripper_cmd)
            bus.pos_raw["gripper"] = int(gc["range_min"] + 0.35 * (gc["range_max"] - gc["range_min"]))
            st2 = robot.read_state()
            wp2, rej2 = robot.plan_waypoint(
                [st2["eef_xyz_m"][0], st2["eef_xyz_m"][1] - 0.08, 0.14],
                st2["eef_rpy_rad"],
                50.0,
                phase="transit",
                max_ticks=40,
            )
            self.assertIsNone(rej2)
            self.assertEqual(wp2.gripper_delta_pct, 0.0, "Echoed unchanged gripper_pct after prior cmd should hold raw pos!")
        finally:
            robot.close()

    def test_fix6_all_31_real_dec9_moves_pass_gate1_and_low_z_strict_ori(self):
        robot, bus, _ = _make_offline_robot(execute=False, use_camera_threads=False, clock_scale=0.01)
        try:
            checked = 0
            rejected_moves = []
            for rdir in RUN_LOGS_DIRS:
                if not rdir.is_dir():
                    continue
                logs = sorted(rdir.glob("turn_*_log.json"))
                prev_q = None
                for p in logs:
                    d = json.loads(p.read_text())
                    if d.get("call") != "move_eef":
                        continue
                    args = d.get("args") or {}
                    res = d.get("result") or {}
                    m_after = res.get("measured_after") or {}
                    q_after = m_after.get("arm_joints_deg")
                    if prev_q is not None:
                        xyz = [float(args["x"]), float(args["y"]), float(args["z"])]
                        rpy = (
                            [float(args["roll"]), float(args["pitch"]), float(args["yaw"])]
                            if all(k in args for k in ("roll", "pitch", "yaw"))
                            else None
                        )
                        phase = "transit" if xyz[2] >= 0.10 else "contact"
                        _, rej = robot.plan_waypoint(
                            xyz,
                            rpy,
                            args.get("gripper_pct"),
                            q_start_override_deg=prev_q,
                            phase=phase,
                            max_ticks=60 if phase == "transit" else 20,
                        )
                        checked += 1
                        if rej is not None and rej.get("reason") == "ik_error_exceeded":
                            rejected_moves.append((rdir.name, p.name, xyz, rej))
                    if q_after:
                        prev_q = np.array([float(q_after[j]) for j in ARM_JOINTS], dtype=np.float64)

            if checked >= 31:
                self.assertEqual(rejected_moves, [], f"Real Dec-9 moves falsely rejected by Gate 1: {rejected_moves}")
            else:
                # Portable high-Z wrist-stop pass check when local run logs are absent
                _, rej_high_ok = robot.plan_waypoint([0.23, 0.0, 0.15], [math.pi, 0.0, 0.0], None, phase="transit")
                self.assertTrue(rej_high_ok is None or rej_high_ok.get("reason") != "ik_error_exceeded")

            # Low-Z (z < 0.10m) bad orientation (> 15 deg) MUST still hard-reject!
            st = robot.read_state()
            _, rej_low = robot.plan_waypoint([0.23, 0.0, 0.04], [0.0, 1.2, 0.0], None, phase="contact")
            self.assertIsNotNone(rej_low)
            self.assertEqual(rej_low["reason"], "ik_error_exceeded")
            self.assertEqual(rej_low["max_ik_ori_err_deg"], 15.0)

            # High-Z (z >= 0.10m) impossible orientation (> 45 deg) MUST still hard-reject!
            _, rej_high = robot.plan_waypoint([0.23, 0.0, 0.14], [math.pi / 2.0, 0.0, 0.0], None, phase="transit")
            self.assertIsNotNone(rej_high)
            self.assertEqual(rej_high["reason"], "ik_error_exceeded")
            self.assertEqual(rej_high["max_ik_ori_err_deg"], 45.0)

            # Missing second camera in depth_mode="all" MUST NOT KeyError!
            robot_1cam, _, _ = _make_offline_robot(execute=False, use_camera_threads=False, clock_scale=0.01)
            try:
                robot_1cam.cams.pop("cam_wrist", None)
                depth_model = FakeDepthModel()
                actor = ScriptedActor([_make_reply([("give_up", {"reason": "one_cam_ok"})], call_prefix="c1")])
                args = argparse.Namespace(
                    task="missing cam test",
                    max_turns=2,
                    img_format="png",
                    device="cpu",
                    pipeline_tier=1,
                    depth_mode="all",
                    no_grid_overlay=False,
                    no_transit_overlap=True,
                )
                with tempfile.TemporaryDirectory() as td:
                    summary = runner_mod.run_episode(robot_1cam, depth_model, actor, args, Path(td))
                    self.assertEqual(len(summary["turns"]), 1)
                    self.assertEqual(depth_model.infer_calls, 1)
            finally:
                robot_1cam.close()
        finally:
            robot.close()

if __name__ == "__main__":
    unittest.main(verbosity=2)
