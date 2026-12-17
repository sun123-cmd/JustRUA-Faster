"""Safe hardware interface for single-arm SO-101 Follower + dual USB cameras.

Tier 1-3 pipeline & safety architecture:
- Background daemon camera ring-buffer threads (cap.grab() drain + on-demand retrieve).
- Single-owner RobotControlThread exclusively holding FeetechMotorsBus (zero UART contention).
- Contiguous 11-byte GroupSyncRead(addr=56, len=11) with mandatory STS3215 sign-magnitude
  decoding (bit 15 Pos/Vel, bit 10 Load), Status bit 5 Overload monitoring, and Moving flag.
- Broadcast bus.sync_write("Goal_Position") with monotonic deadline pacing.
- 50 Hz closed-loop gripper convergence + contact-stall back-off + safe Overload recovery
  (Goal_Position back-off BEFORE Torque_Enable=0->1 on id_=6 ONLY; arm torque preserved).
- Mandatory Safety Gates:
  1. Hard IK error gate (pos > 5mm or ori > 15deg -> reject before motion).
  2. Full-tick fast_fk_xyz_batch() table-collision & joint-limit guard on q_step[1..N]
     (with optional elevated transit via-point insertion, else reject before tick 1).
  3. 20 Hz bus voltage (>= 10.5V) & joint tracking error (<= 15deg) watchdog.
  4. Strict Contact Barrier + velocity-gated capture + commit-time drift & grasp-retention
     guard + smooth <= 5deg/tick preemption ramp for double-buffered async transit overlap.
"""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any
import cv2
import numpy as np
import yaml

from kinematics import ARM_JOINTS, SO101Kinematics, mat_to_rpy

ALL_JOINTS = (*ARM_JOINTS, "gripper")
TICKS_PER_REV = 4096.0

# STS3215 contiguous SRAM telemetry block (lerobot/motors/feetech/tables.py:83-89)
STS3215_TELEMETRY_ADDR = 56
STS3215_TELEMETRY_LEN = 11  # Pos(2), Vel(2), Load(2), Volt(1), Temp(1), Gap(1), Status(1), Moving(1)
STS3215_ADDR_POS = 56
STS3215_ADDR_VEL = 58
STS3215_ADDR_LOAD = 60
STS3215_ADDR_VOLT = 62
STS3215_ADDR_TEMP = 63
STS3215_ADDR_STATUS = 65
STS3215_ADDR_MOVING = 66
STS3215_ERRBIT_OVERLOAD = 0x20

SIGN_BIT_POSITION = 15
SIGN_BIT_VELOCITY = 15
SIGN_BIT_LOAD = 10


def decode_sign_magnitude(encoded_value: int, sign_bit_index: int) -> int:
    """Decode Feetech STS/SMS sign-magnitude register (matches lerobot.motors.encoding_utils)."""
    val = int(encoded_value)
    direction_bit = (val >> sign_bit_index) & 1
    magnitude = val & ((1 << sign_bit_index) - 1)
    return -magnitude if direction_bit else magnitude


def encode_sign_magnitude(value: int, sign_bit_index: int) -> int:
    """Encode signed integer to Feetech STS/SMS sign-magnitude representation."""
    max_mag = (1 << sign_bit_index) - 1
    mag = abs(int(value))
    if mag > max_mag:
        raise ValueError(f"Magnitude {mag} exceeds {max_mag} for sign bit {sign_bit_index}")
    return ((1 if value < 0 else 0) << sign_bit_index) | mag


def parse_sts3215_telemetry(
    raw_pos_u16: int,
    raw_vel_u16: int,
    raw_load_u16: int,
    raw_volt_u8: int,
    raw_temp_u8: int,
    raw_status_u8: int,
    raw_moving_u8: int,
) -> dict[str, Any]:
    """Decode one motor's 11-byte SRAM block (addr 56..66) with mandatory sign-magnitude decoding."""
    pos = decode_sign_magnitude(raw_pos_u16, SIGN_BIT_POSITION)
    vel = decode_sign_magnitude(raw_vel_u16, SIGN_BIT_VELOCITY)
    load = decode_sign_magnitude(raw_load_u16, SIGN_BIT_LOAD)
    status = int(raw_status_u8) & 0xFF
    return {
        "raw_pos": pos,
        "raw_vel": vel,
        "vel_deg_s": vel * (360.0 / TICKS_PER_REV),
        "raw_load": load,
        "voltage_v": round(int(raw_volt_u8) / 10.0, 1),
        "temp_c": int(raw_temp_u8),
        "status": status,
        "overloaded": bool(status & STS3215_ERRBIT_OVERLOAD),
        "moving": bool(raw_moving_u8),
    }


def _get_group_sync_read_cls():
    import scservo_sdk as scs
    return scs.GroupSyncRead, scs.COMM_SUCCESS


class CameraRingBuffer:
    """Single-camera daemon thread continuously draining V4L2 via cap.grab() + on-demand retrieve."""

    def __init__(self, name: str, cap: Any, *, poll_sleep_s: float = 0.001):
        self.name = name
        self.cap = cap
        self._poll_sleep_s = poll_sleep_s
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        self._last_grab_ts: float = 0.0
        self._seq: int = 0
        self._req_id: int = 0
        self._req_after_ts: float | None = None
        self._resp_id: int = 0
        self._resp_frame: np.ndarray | None = None
        self._resp_ts: float = 0.0
        self._resp_seq: int = 0
        self._last_error: str | None = None

        self._thread = threading.Thread(
            target=self._run, name=f"cam-ring-{name}", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                ok = self.cap.grab()
            except Exception as exc:
                with self._cond:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    self._cond.notify_all()
                time.sleep(0.01)
                continue
            if not ok:
                time.sleep(0.005)
                continue
            now = time.monotonic()
            need_retrieve = False
            req_id = 0
            with self._cond:
                self._last_grab_ts = now
                self._seq += 1
                if self._req_id > self._resp_id and (
                    self._req_after_ts is None or now >= self._req_after_ts
                ):
                    need_retrieve = True
                    req_id = self._req_id
            if need_retrieve:
                try:
                    ok2, bgr = self.cap.retrieve()
                    if ok2 and bgr is not None:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        with self._cond:
                            self._resp_frame = rgb
                            self._resp_ts = now
                            self._resp_seq = self._seq
                            self._resp_id = req_id
                            self._last_error = None
                            self._cond.notify_all()
                    else:
                        with self._cond:
                            self._last_error = f"Camera {self.name} retrieve returned empty frame"
                            self._cond.notify_all()
                except Exception as exc:
                    with self._cond:
                        self._last_error = f"{type(exc).__name__}: {exc}"
                        self._cond.notify_all()
            if self._poll_sleep_s > 0:
                time.sleep(self._poll_sleep_s)

    def request_frame(self, after_ts: float | None = None) -> int:
        with self._cond:
            self._req_id += 1
            self._req_after_ts = after_ts
            self._last_error = None
            return self._req_id

    def wait_frame(self, req_id: int, timeout_s: float = 1.5) -> tuple[np.ndarray, float, int]:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while self._resp_id < req_id:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    err = self._last_error or "timeout waiting for fresh frame"
                    raise RuntimeError(f"Camera {self.name} capture failed: {err}")
                self._cond.wait(timeout=min(rem, 0.05))
            assert self._resp_frame is not None
            return self._resp_frame.copy(), self._resp_ts, self._resp_seq

    def get_fresh_frame(
        self, after_ts: float | None = None, timeout_s: float = 1.5
    ) -> tuple[np.ndarray, float, int]:
        req_id = self.request_frame(after_ts=after_ts)
        return self.wait_frame(req_id, timeout_s=timeout_s)

    def close(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            self.cap.release()
        except Exception:
            pass


@dataclass
class PlannedWaypoint:
    requested_xyz: np.ndarray
    safe_target_xyz: np.ndarray
    target_rpy: np.ndarray | None
    was_clamped: bool
    phase: str
    dwell_ms: int
    gripper_pct: float | None
    gripper_cmd_pct: float
    gripper_raw: int
    gripper_delta_pct: float
    q_start_deg: np.ndarray
    q_planned_end_deg: np.ndarray
    q_traj_deg: np.ndarray  # shape (N, 5)
    exec_ticks: int
    needed_ticks: int
    ik_pos_err_m: float
    ik_ori_err_deg: float
    ik_s: float
    predicted_end_xyz: np.ndarray
    predicted_end_rpy: np.ndarray
    via_inserted: bool = False
    min_arc_z_m: float = 0.0
    can_overlap_transit: bool = False


@dataclass(frozen=True)
class RobotStateSnapshot:
    state: dict[str, Any]
    mono_ts: float
    max_arm_vel_deg_s: float = 0.0


@dataclass(frozen=True)
class InFlightInfo:
    active: bool
    chunk_id: int
    epoch: int
    phase: str
    predicted_arrival_xyz: list[float]
    predicted_arrival_rpy: list[float]
    eta_remaining_s: float
    ticks_done: int
    ticks_total: int
    gripper_cmd_pct: float
    expected_holding_object: bool


class RobotControlThread:
    """Single-owner actor thread holding exclusive access to FeetechMotorsBus."""

    def __init__(self, robot: "SO101RealRobot", bus: Any):
        self._robot = robot
        self._bus = bus
        self._cmd_q: queue.Queue[tuple[str, Any, Future[Any] | None]] = queue.Queue()
        self._stop_event = threading.Event()
        self._preempt_event = threading.Event()

        self._snapshot_lock = threading.Lock()
        self._latest_snapshot: RobotStateSnapshot | None = None
        self._in_flight: InFlightInfo | None = None
        self._active_future: Future[dict[str, Any]] | None = None
        self._epoch: int = 0
        self._chunk_seq: int = 0
        self._last_settle_ts: float = 0.0

        # Prepare dedicated GroupSyncRead instances if bus exposes port_handler & packet_handler
        self._sync_read_all = None
        self._sync_read_gripper = None
        self._comm_success = 0
        self._setup_sync_readers()

        self._thread = threading.Thread(
            target=self._loop, name="so101-bus-actor", daemon=True
        )
        self._thread.start()

    def _setup_sync_readers(self) -> None:
        if self._bus is None:
            return
        ph = getattr(self._bus, "port_handler", None)
        pkt = getattr(self._bus, "packet_handler", None)
        motors = getattr(self._bus, "motors", None)
        if ph is None or pkt is None or not motors:
            return
        # Allow mock buses to inject custom GroupSyncRead factory via bus.make_group_sync_read
        custom_factory = getattr(self._bus, "make_group_sync_read", None)
        if callable(custom_factory):
            gsr_all = custom_factory(STS3215_TELEMETRY_ADDR, STS3215_TELEMETRY_LEN)
            gsr_grip = custom_factory(STS3215_TELEMETRY_ADDR, STS3215_TELEMETRY_LEN)
            self._comm_success = getattr(self._bus, "_comm_success", 0)
        else:
            gsr_cls, comm_ok = _get_group_sync_read_cls()
            gsr_all = gsr_cls(ph, pkt, STS3215_TELEMETRY_ADDR, STS3215_TELEMETRY_LEN)
            gsr_grip = gsr_cls(ph, pkt, STS3215_TELEMETRY_ADDR, STS3215_TELEMETRY_LEN)
            self._comm_success = comm_ok
        for j in ALL_JOINTS:
            gsr_all.addParam(motors[j].id)
        gsr_grip.addParam(motors["gripper"].id)
        self._sync_read_all = gsr_all
        self._sync_read_gripper = gsr_grip

    @property
    def thread_ident(self) -> int | None:
        return self._thread.ident

    @property
    def last_settle_ts(self) -> float:
        with self._snapshot_lock:
            return self._last_settle_ts

    def latest_snapshot(self) -> RobotStateSnapshot | None:
        with self._snapshot_lock:
            return self._latest_snapshot

    def in_flight_info(self) -> InFlightInfo | None:
        with self._snapshot_lock:
            return self._in_flight

    def _set_in_flight(self, info: InFlightInfo | None) -> None:
        with self._snapshot_lock:
            self._in_flight = info

    def _publish_snapshot(self, state: dict[str, Any], max_vel: float) -> RobotStateSnapshot:
        snap = RobotStateSnapshot(state=state, mono_ts=time.monotonic(), max_arm_vel_deg_s=max_vel)
        with self._snapshot_lock:
            self._latest_snapshot = snap
        return snap

    def read_state_sync(self, timeout_s: float = 5.0) -> dict[str, Any]:
        # If currently executing an async trajectory, return the freshly published 20 Hz snapshot
        # instead of queueing behind a multi-second motion!
        inf = self.in_flight_info()
        snap = self.latest_snapshot()
        if inf is not None and inf.active and snap is not None and (time.monotonic() - snap.mono_ts) < 0.25:
            return dict(snap.state)
        fut: Future[Any] = Future()
        self._cmd_q.put(("read_state", None, fut))
        return fut.result(timeout=timeout_s)

    def execute_planned_sync(self, wp: PlannedWaypoint, timeout_s: float = 30.0) -> dict[str, Any]:
        fut: Future[Any] = Future()
        self._cmd_q.put(("exec", wp, fut))
        return fut.result(timeout=timeout_s)

    def submit_async_transit(self, wp: PlannedWaypoint, expected_holding: bool) -> tuple[Future[dict[str, Any]], InFlightInfo]:
        fut: Future[dict[str, Any]] = Future()
        with self._snapshot_lock:
            self._chunk_seq += 1
            cid = self._chunk_seq
            ep = self._epoch
            dt = (1.0 / float(self._robot.cfg["safety"]["control_hz"])) * self._robot._clock_scale
            info = InFlightInfo(
                active=True,
                chunk_id=cid,
                epoch=ep,
                phase=wp.phase,
                predicted_arrival_xyz=[round(float(v), 4) for v in wp.predicted_end_xyz],
                predicted_arrival_rpy=[round(float(v), 4) for v in wp.predicted_end_rpy],
                eta_remaining_s=round(wp.exec_ticks * dt, 3),
                ticks_done=0,
                ticks_total=wp.exec_ticks,
                gripper_cmd_pct=round(wp.gripper_cmd_pct, 1),
                expected_holding_object=expected_holding,
            )
            self._in_flight = info
            self._active_future = fut
        self._preempt_event.clear()
        self._cmd_q.put(("exec_async", (wp, cid, ep, expected_holding), fut))
        return fut, info

    def preempt(self) -> int:
        """Signal active async transit to halt smoothly and bump epoch."""
        with self._snapshot_lock:
            self._epoch += 1
            ep = self._epoch
        self._preempt_event.set()
        return ep

    def wait_in_flight(self, timeout_s: float = 30.0) -> dict[str, Any] | None:
        with self._snapshot_lock:
            fut = self._active_future
        if fut is None:
            return None
        try:
            return fut.result(timeout=timeout_s)
        finally:
            with self._snapshot_lock:
                if self._active_future is fut:
                    self._active_future = None
                    self._in_flight = None

    def close(self, disable_torque: bool) -> None:
        if self._stop_event.is_set():
            return
        self._preempt_event.set()
        fut: Future[Any] = Future()
        self._cmd_q.put(("shutdown", disable_torque, fut))
        try:
            fut.result(timeout=5.0)
        except Exception:
            pass
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    # Actor thread loop (EXCLUSIVELY touches self._bus)
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                cmd, payload, fut = self._cmd_q.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                if cmd == "read_state":
                    res = self._read_state_on_bus()
                    if fut is not None and not fut.done():
                        fut.set_result(res)
                elif cmd == "exec":
                    self._preempt_event.clear()
                    res = self._execute_on_bus(payload, async_meta=None)
                    if fut is not None and not fut.done():
                        fut.set_result(res)
                elif cmd == "exec_async":
                    wp, cid, ep, holding = payload
                    res = self._execute_on_bus(wp, async_meta=(cid, ep, holding))
                    self._set_in_flight(None)
                    if fut is not None and not fut.done():
                        fut.set_result(res)
                elif cmd == "shutdown":
                    disable_torque = bool(payload)
                    try:
                        if self._bus is not None:
                            self._bus.disconnect(disable_torque=disable_torque)
                    finally:
                        self._stop_event.set()
                        if fut is not None and not fut.done():
                            fut.set_result(True)
                    return
            except BaseException as exc:
                self._set_in_flight(None)
                if fut is not None and not fut.done():
                    fut.set_exception(exc)

    def _read_all_telemetry_on_bus(self) -> dict[str, dict[str, Any]]:
        """Read all 6 motors via 1 contiguous GroupSyncRead(56, 11) with bit-15/bit-10 decoding."""
        if self._sync_read_all is not None:
            motors = self._bus.motors
            comm = -1
            for _ in range(3):
                comm = self._sync_read_all.txRxPacket()
                if comm == self._comm_success:
                    break
            if comm == self._comm_success:
                out: dict[str, dict[str, Any]] = {}
                all_ok = True
                for j in ALL_JOINTS:
                    mid = motors[j].id
                    if hasattr(self._sync_read_all, "isAvailable") and not self._sync_read_all.isAvailable(
                        mid, STS3215_TELEMETRY_ADDR, STS3215_TELEMETRY_LEN
                    ):
                        all_ok = False
                        break
                    out[j] = parse_sts3215_telemetry(
                        self._sync_read_all.getData(mid, STS3215_ADDR_POS, 2),
                        self._sync_read_all.getData(mid, STS3215_ADDR_VEL, 2),
                        self._sync_read_all.getData(mid, STS3215_ADDR_LOAD, 2),
                        self._sync_read_all.getData(mid, STS3215_ADDR_VOLT, 1),
                        self._sync_read_all.getData(mid, STS3215_ADDR_TEMP, 1),
                        self._sync_read_all.getData(mid, STS3215_ADDR_STATUS, 1),
                        self._sync_read_all.getData(mid, STS3215_ADDR_MOVING, 1),
                    )
                if all_ok:
                    return out

        # Fallback: individual register reads (legacy / minimal mock bus)
        out = {}
        for j in ALL_JOINTS:
            overloaded = False
            try:
                pos = int(self._bus.read("Present_Position", j, normalize=False))
                load = int(self._bus.read("Present_Load", j, normalize=False))
                volt = round(int(self._bus.read("Present_Voltage", j, normalize=False)) / 10.0, 1)
                vel = 0
                moving = False
            except RuntimeError as exc:
                if "Overload" not in str(exc):
                    raise
                overloaded = True
                pos, load, volt, vel, moving = self._fallback_read_overloaded_joint(j)
            out[j] = {
                "raw_pos": pos,
                "raw_vel": vel,
                "vel_deg_s": vel * (360.0 / TICKS_PER_REV),
                "raw_load": load,
                "voltage_v": volt,
                "temp_c": 0,
                "status": STS3215_ERRBIT_OVERLOAD if overloaded else 0,
                "overloaded": overloaded,
                "moving": moving,
            }
        return out

    def _read_gripper_telemetry_on_bus(self) -> dict[str, Any]:
        """Fast 1-motor GroupSyncRead(56, 11) on id_=6 for 50 Hz gripper convergence polling."""
        if self._sync_read_gripper is not None:
            mid = self._bus.motors["gripper"].id
            comm = -1
            for _ in range(2):
                comm = self._sync_read_gripper.txRxPacket()
                if comm == self._comm_success:
                    break
            if comm == self._comm_success and (
                not hasattr(self._sync_read_gripper, "isAvailable")
                or self._sync_read_gripper.isAvailable(mid, STS3215_TELEMETRY_ADDR, STS3215_TELEMETRY_LEN)
            ):
                return parse_sts3215_telemetry(
                    self._sync_read_gripper.getData(mid, STS3215_ADDR_POS, 2),
                    self._sync_read_gripper.getData(mid, STS3215_ADDR_VEL, 2),
                    self._sync_read_gripper.getData(mid, STS3215_ADDR_LOAD, 2),
                    self._sync_read_gripper.getData(mid, STS3215_ADDR_VOLT, 1),
                    self._sync_read_gripper.getData(mid, STS3215_ADDR_TEMP, 1),
                    self._sync_read_gripper.getData(mid, STS3215_ADDR_STATUS, 1),
                    self._sync_read_gripper.getData(mid, STS3215_ADDR_MOVING, 1),
                )
        return self._read_all_telemetry_on_bus()["gripper"]

    def _fallback_read_overloaded_joint(self, j: str) -> tuple[int, int, float, int, bool]:
        id_ = self._bus.motors[j].id
        addr_p, len_p = self._bus.model_ctrl_table["sts3215"]["Present_Position"]
        val_p, _, _ = self._bus._read(addr_p, len_p, id_, num_retry=2, raise_on_error=False)
        pos = decode_sign_magnitude(int(val_p), SIGN_BIT_POSITION)
        return pos, 1000, 11.5, 0, False

    def _write_ignore_overload(self, data_name: str, motor: str, value: int) -> None:
        """Write a register tolerating ONLY latched STS3215 Overload RxPacketError (re-raises all other errors)."""
        try:
            self._bus.write(data_name, motor, value, normalize=False)
        except RuntimeError as exc:
            if "overload" in str(exc).lower():
                return
            raise

    def _safe_backoff_and_clear_gripper_overload(self, present_raw: int, cmd_raw: int) -> int:
        """MANDATORY SAFETY ORDER: back off Goal_Position BEFORE Torque_Enable=0->1 on id_=6 ONLY."""
        s_cfg = self._robot.cfg["safety"]
        backoff_ticks = int(s_cfg.get("gripper_backoff_ticks", 20))
        # Ease open whenever closing or equal (cmd_raw <= present_raw) to relieve jaw pinch; ease closed if opening
        if cmd_raw <= present_raw:
            safe_raw = present_raw + backoff_ticks
        else:
            safe_raw = present_raw - backoff_ticks
        safe_raw = self._robot._clamp_gripper_raw(safe_raw)

        # 1. Write backed-off Goal_Position FIRST (tolerating latched ERRBIT_OVERLOAD status reply)
        self._write_ignore_overload("Goal_Position", "gripper", safe_raw)
        # 2. Clear latched Overload flag on gripper (id_=6) ONLY — NEVER touch arm joints 1..5!
        self._write_ignore_overload("Torque_Enable", "gripper", 0)
        if self._robot.torque_enabled:
            self._write_ignore_overload("Torque_Enable", "gripper", 1)
        return safe_raw

    def _build_state_dict(self, telem: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], float]:
        """Strictly pure telemetry-to-state conversion (ZERO bus writes)."""
        raw_pos = {j: telem[j]["raw_pos"] for j in ALL_JOINTS}
        raw_load = {j: telem[j]["raw_load"] for j in ALL_JOINTS}
        voltages = {j: telem[j]["voltage_v"] for j in ALL_JOINTS}
        overloaded = [j for j in ALL_JOINTS if telem[j]["overloaded"]]
        max_arm_vel = max(abs(telem[j]["vel_deg_s"]) for j in ARM_JOINTS)

        arm_deg = np.array(
            [self._robot._raw_to_deg(j, raw_pos[j]) for j in ARM_JOINTS], dtype=np.float64
        )
        T = self._robot.kin.fk_deg(arm_deg)
        xyz = T[:3, 3]
        rpy = mat_to_rpy(T[:3, :3])
        gripper_pct = self._robot._gripper_raw_to_pct(raw_pos["gripper"])

        state = {
            "calibrated": self._robot.calibrated,
            "arm_joints_deg": {j: round(float(v), 2) for j, v in zip(ARM_JOINTS, arm_deg)},
            "eef_xyz_m": [round(float(v), 4) for v in xyz],
            "eef_rpy_rad": [round(float(v), 4) for v in rpy],
            "gripper_command_pct": round(float(self._robot.last_gripper_cmd_pct), 1),
            "gripper_measured_pct": round(float(gripper_pct), 1),
            "gripper_raw_load": int(raw_load["gripper"]),
            "gripper_moving": bool(telem["gripper"]["moving"]),
            "max_arm_vel_deg_s": round(float(max_arm_vel), 2),
            "overloaded_joints": overloaded,
            "bus_voltage_v": min(voltages.values()),
            "raw_ticks": raw_pos,
        }
        return state, max_arm_vel

    def _read_state_on_bus(self, *, recover_gripper_overload: bool = True) -> dict[str, Any]:
        telem = self._read_all_telemetry_on_bus()
        if recover_gripper_overload and telem["gripper"]["overloaded"] and self._robot.execute:
            cmd_raw = self._robot._gripper_pct_to_raw(self._robot.last_gripper_cmd_pct)
            self._safe_backoff_and_clear_gripper_overload(telem["gripper"]["raw_pos"], cmd_raw)
        state, max_vel = self._build_state_dict(telem)
        self._publish_snapshot(state, max_vel)
        return state

    def _sync_write_goals(self, goals_raw: dict[str, int]) -> None:
        if hasattr(self._bus, "sync_write"):
            self._bus.sync_write("Goal_Position", goals_raw, normalize=False)
        else:
            for j, val in goals_raw.items():
                self._bus.write("Goal_Position", j, val, normalize=False)

    def _execute_on_bus(
        self,
        wp: PlannedWaypoint,
        async_meta: tuple[int, int, bool] | None,
    ) -> dict[str, Any]:
        s_cfg = self._robot.cfg["safety"]
        dt = (1.0 / float(s_cfg["control_hz"])) * self._robot._clock_scale
        min_bus_v = float(s_cfg.get("min_bus_voltage_v", 10.5))
        max_track_deg = float(s_cfg.get("max_tracking_err_deg", 15.0))
        track_fault_streak_limit = int(s_cfg.get("tracking_fault_consecutive_ticks", 2))
        stall_load_thresh = int(s_cfg.get("gripper_stall_load", 350))
        backoff_ticks = int(s_cfg.get("gripper_backoff_ticks", 20))
        grip_timeout_s = float(s_cfg.get("gripper_settle_timeout_s", 1.2)) * self._robot._clock_scale
        grip_poll_dt = 0.02 * self._robot._clock_scale

        if not self._robot.execute:
            before = self._read_state_on_bus()
            if wp.gripper_pct is not None:
                self._robot.last_gripper_cmd_pct = wp.gripper_cmd_pct
                self._robot._has_gripper_cmd = True
            return {
                "mode": "dry_run",
                "clamped_to_workspace": wp.was_clamped,
                "requested_xyz_m": [round(float(v), 4) for v in wp.requested_xyz],
                "safe_target_xyz_m": [round(float(v), 4) for v in wp.safe_target_xyz],
                "phase": wp.phase,
                "via_inserted": wp.via_inserted,
                "min_arc_z_m": round(float(wp.min_arc_z_m), 4),
                "ik_pos_err_mm": round(wp.ik_pos_err_m * 1000.0, 2),
                "ik_ori_err_deg": round(wp.ik_ori_err_deg, 2),
                "ik_s": round(wp.ik_s, 4),
                "motion_s": 0.0,
                "gripper_s": 0.0,
                "ticks_planned": wp.exec_ticks,
                "ticks_needed_full": wp.needed_ticks,
                "planned_joints_deg": {j: round(float(v), 2) for j, v in zip(ARM_JOINTS, wp.q_planned_end_deg)},
                "predicted_end_xyz_m": [round(float(v), 4) for v in wp.predicted_end_xyz],
                "gripper_command_pct": round(self._robot.last_gripper_cmd_pct, 1),
                "measured_after": before,
            }

        if not self._robot.torque_enabled:
            for j in ALL_JOINTS:
                self._bus.write("Torque_Enable", j, 1, normalize=False)
            self._robot.torque_enabled = True

        # Check bus health right before tick 1 (voltage AND arm hardware overload)
        pre_telem = self._read_all_telemetry_on_bus()
        pre_state, _ = self._build_state_dict(pre_telem)
        if pre_state["bus_voltage_v"] < min_bus_v:
            return {
                "mode": "aborted",
                "reason": "low_bus_voltage",
                "bus_voltage_v": pre_state["bus_voltage_v"],
                "min_bus_voltage_v": min_bus_v,
                "ticks_executed": 0,
                "measured_after": pre_state,
            }
        pre_arm_overloaded = [j for j in ARM_JOINTS if pre_telem[j]["overloaded"]]
        if pre_arm_overloaded:
            return {
                "mode": "aborted",
                "reason": f"arm_overload:{','.join(pre_arm_overloaded)}",
                "ticks_executed": 0,
                "measured_after": pre_state,
            }

        # Hold prior gripper raw position while descending/moving in contact phase so jaws never sweep objects.
        grip_before_raw = int(pre_telem["gripper"]["raw_pos"])
        grip_before_pct = float(pre_state["gripper_measured_pct"])
        grip_target_raw = wp.gripper_raw
        grip_cmd_pct = wp.gripper_cmd_pct
        actuate_gripper_after_arm = (wp.gripper_delta_pct > 2.5) and (
            wp.phase == "contact" or grip_cmd_pct < grip_before_pct
        )
        in_motion_grip_raw = grip_before_raw if actuate_gripper_after_arm else grip_target_raw

        # Execute interpolated arm ticks via single-packet broadcast sync_write + monotonic deadline pacing
        motion_t0 = time.monotonic()
        next_tick_t = motion_t0
        ticks_executed = 0
        aborted_reason: str | None = None
        preempted = False
        overload_recovered = False
        grasp_stalled = False
        track_streak = 0
        prev_cmd_deg: np.ndarray | None = None
        last_safe_goals: dict[str, int] = {j: pre_telem[j]["raw_pos"] for j in ALL_JOINTS}

        total_ticks = len(wp.q_traj_deg)
        for idx in range(total_ticks):
            if self._preempt_event.is_set():
                preempted = True
                break
            q_step = wp.q_traj_deg[idx]
            goals_raw = {j: self._robot._deg_to_raw(j, float(deg)) for j, deg in zip(ARM_JOINTS, q_step)}
            goals_raw["gripper"] = in_motion_grip_raw
            self._sync_write_goals(goals_raw)
            last_safe_goals = goals_raw
            ticks_executed = idx + 1

            # Monotonic deadline sleep (zero cumulative drift from bus write overhead)
            next_tick_t += dt
            rem_sleep = next_tick_t - time.monotonic()
            if rem_sleep > 0:
                time.sleep(rem_sleep)

            # 20 Hz watchdog telemetry via single GroupSyncRead(56, 11)
            tick_telem = self._read_all_telemetry_on_bus()
            tick_state, max_vel = self._build_state_dict(tick_telem)
            self._publish_snapshot(tick_state, max_vel)

            if async_meta is not None:
                cid, ep, holding = async_meta
                rem_ticks = max(0, total_ticks - ticks_executed)
                self._set_in_flight(
                    InFlightInfo(
                        active=rem_ticks > 0,
                        chunk_id=cid,
                        epoch=ep,
                        phase=wp.phase,
                        predicted_arrival_xyz=[round(float(v), 4) for v in wp.predicted_end_xyz],
                        predicted_arrival_rpy=[round(float(v), 4) for v in wp.predicted_end_rpy],
                        eta_remaining_s=round(rem_ticks * dt, 3),
                        ticks_done=ticks_executed,
                        ticks_total=total_ticks,
                        gripper_cmd_pct=round(grip_cmd_pct, 1),
                        expected_holding_object=holding,
                    )
                )

            # Watchdog 1: bus voltage
            if tick_state["bus_voltage_v"] < min_bus_v:
                aborted_reason = "low_bus_voltage"
                hold_goals = {j: tick_telem[j]["raw_pos"] for j in ALL_JOINTS}
                self._sync_write_goals(hold_goals)
                break

            # Watchdog 2: hardware overload on arm joints 1..5 -> abort & hold safe position (never drop torque!)
            arm_overloaded = [j for j in ARM_JOINTS if tick_telem[j]["overloaded"]]
            if arm_overloaded:
                aborted_reason = f"arm_overload:{','.join(arm_overloaded)}"
                hold_goals = {j: tick_telem[j]["raw_pos"] for j in ALL_JOINTS}
                self._sync_write_goals(hold_goals)
                break
            if tick_telem["gripper"]["overloaded"]:
                in_motion_grip_raw = self._safe_backoff_and_clear_gripper_overload(
                    tick_telem["gripper"]["raw_pos"], in_motion_grip_raw
                )
                overload_recovered = True

            # Watchdog 3: joint tracking error against previous tick's command (allows 1-tick servo lag)
            if prev_cmd_deg is not None:
                meas_deg = np.array([tick_state["arm_joints_deg"][j] for j in ARM_JOINTS], dtype=np.float64)
                max_err = float(np.max(np.abs(meas_deg - prev_cmd_deg)))
                if max_err > max_track_deg:
                    track_streak += 1
                    if track_streak >= track_fault_streak_limit or max_err > (max_track_deg * 1.67):
                        aborted_reason = f"tracking_error:{max_err:.1f}deg"
                        hold_goals = {j: tick_telem[j]["raw_pos"] for j in ALL_JOINTS}
                        self._sync_write_goals(hold_goals)
                        break
                else:
                    track_streak = 0
            prev_cmd_deg = q_step

        motion_s = time.monotonic() - motion_t0

        # Update logical gripper command if not aborted/preempted
        if wp.gripper_pct is not None and aborted_reason is None and not preempted:
            self._robot.last_gripper_cmd_pct = grip_cmd_pct
            self._robot._has_gripper_cmd = True

        # 50 Hz Closed-Loop Gripper Convergence + Stall Back-Off + Safe Overload Recovery
        gripper_s = 0.0
        if aborted_reason is None and not preempted and wp.gripper_delta_pct > 2.5:
            grip_t0 = time.monotonic()
            # Ensure arm holds final target while gripper actuates
            final_goals = dict(last_safe_goals)
            final_goals["gripper"] = grip_target_raw
            self._sync_write_goals(final_goals)

            stall_start_ts: float | None = None
            settled_polls = 0
            prev_g_pct: float | None = None
            deadline = grip_t0 + grip_timeout_s

            while time.monotonic() < deadline:
                if self._preempt_event.is_set():
                    preempted = True
                    break
                time.sleep(grip_poll_dt)
                gt = self._read_gripper_telemetry_on_bus()
                g_pos_raw = int(gt["raw_pos"])
                g_pct = self._robot._gripper_raw_to_pct(g_pos_raw)
                g_load = abs(int(gt["raw_load"]))
                g_vel = abs(int(gt["raw_vel"]))
                g_moving = bool(gt["moving"])

                # 1. Hardware Overload bit 5 -> MUST back off Goal_Position BEFORE Torque_Enable 0->1 on id_=6 ONLY
                if gt["overloaded"]:
                    self._safe_backoff_and_clear_gripper_overload(g_pos_raw, grip_target_raw)
                    overload_recovered = True
                    break

                # 2. Target reached within 2.5%
                if abs(g_pct - grip_cmd_pct) <= 2.5:
                    break

                # 3. Contact-stall detection: |load| >= 350 and |delta_pos| < 0.5% for >= 100ms
                if g_load >= stall_load_thresh and prev_g_pct is not None and abs(g_pct - prev_g_pct) < 0.5:
                    if stall_start_ts is None:
                        stall_start_ts = time.monotonic()
                    elif (time.monotonic() - stall_start_ts) >= (0.10 * self._robot._clock_scale):
                        if grip_target_raw < g_pos_raw:
                            hold_raw = self._robot._clamp_gripper_raw(g_pos_raw + backoff_ticks)
                        else:
                            hold_raw = self._robot._clamp_gripper_raw(g_pos_raw - backoff_ticks)
                        self._bus.write("Goal_Position", "gripper", hold_raw, normalize=False)
                        grasp_stalled = True
                        break
                else:
                    stall_start_ts = None

                # 4. Settled: Moving == 0, |vel| < 5, and not stalled under high load for 2 consecutive polls (40ms)
                if (not g_moving) and g_vel < 5 and g_load < stall_load_thresh:
                    settled_polls += 1
                    if settled_polls >= 2:
                        break
                else:
                    settled_polls = 0

                prev_g_pct = g_pct

            gripper_s = time.monotonic() - grip_t0

        if aborted_reason is None and not preempted and wp.dwell_ms > 0:
            time.sleep((wp.dwell_ms / 1000.0) * self._robot._clock_scale)

        after = self._read_state_on_bus(recover_gripper_overload=False)
        with self._snapshot_lock:
            self._last_settle_ts = time.monotonic()

        arrival_err_m = float(np.linalg.norm(np.array(after["eef_xyz_m"]) - wp.safe_target_xyz))
        mode = "aborted" if aborted_reason is not None else ("preempted" if preempted else "executed")
        result = {
            "mode": mode,
            "clamped_to_workspace": wp.was_clamped,
            "safe_target_xyz_m": [round(float(v), 4) for v in wp.safe_target_xyz],
            "phase": wp.phase,
            "via_inserted": wp.via_inserted,
            "min_arc_z_m": round(float(wp.min_arc_z_m), 4),
            "ik_pos_err_mm": round(wp.ik_pos_err_m * 1000.0, 2),
            "ik_ori_err_deg": round(wp.ik_ori_err_deg, 2),
            "ik_s": round(wp.ik_s, 4),
            "motion_s": round(motion_s, 4),
            "gripper_s": round(gripper_s, 4),
            "ticks_executed": ticks_executed,
            "ticks_needed_full": wp.needed_ticks,
            "arrival_err_mm": round(arrival_err_m * 1000.0, 2),
            "overload_recovered": overload_recovered,
            "grasp_stalled": grasp_stalled,
            "measured_after": after,
        }
        if aborted_reason is not None:
            result["reason"] = aborted_reason
        return result


class SO101RealRobot:
    def __init__(
        self,
        config_path: str | Path,
        execute: bool = False,
        *,
        bus: Any = None,
        cams: dict[str, Any] | None = None,
        open_hardware: bool = True,
        use_camera_threads: bool = True,
        clock_scale: float = 1.0,
    ):
        self.config_path = Path(config_path).resolve()
        self.cfg = yaml.safe_load(self.config_path.read_text())
        self.execute = bool(execute)
        self._clock_scale = float(clock_scale)
        cfg_dir = self.config_path.parent
        urdf_path = Path(self.cfg["robot"]["urdf"])
        if not urdf_path.is_absolute():
            urdf_path = (cfg_dir / urdf_path).resolve()
        self.kin = SO101Kinematics(urdf_path)

        calib_path = Path(self.cfg["robot"]["calibration_file"])
        if not calib_path.is_absolute():
            calib_path = (cfg_dir / calib_path).resolve()
        self.calibrated = calib_path.is_file()
        self.calib = json.loads(calib_path.read_text()) if self.calibrated else None
        if self.execute and not self.calibrated:
            raise RuntimeError(
                f"Refusing to enable torque without joint calibration file: {calib_path}. "
                "Run calibration first or pass --dry-run."
            )

        self.torque_enabled = False
        self.last_gripper_cmd_pct = 50.0
        self._has_gripper_cmd = False
        self.bus = bus
        if open_hardware and self.bus is None:
            self.bus = self._connect_hardware_bus()

        self._control = RobotControlThread(self, self.bus) if self.bus is not None else None

        self.cams: dict[str, Any] = {}
        self._cam_rings: dict[str, CameraRingBuffer] = {}
        self._use_camera_threads = bool(use_camera_threads)
        if cams is not None:
            self.cams = dict(cams)
            if self._use_camera_threads:
                for name, cap in self.cams.items():
                    if hasattr(cap, "grab") and hasattr(cap, "retrieve"):
                        self._cam_rings[name] = CameraRingBuffer(name, cap)
        elif open_hardware:
            self._open_cameras()

    def _connect_hardware_bus(self) -> Any:
        from lerobot.motors import Motor, MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus

        motors = {name: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, name in enumerate(ALL_JOINTS)}
        bus = FeetechMotorsBus(port=self.cfg["robot"]["port"], motors=motors)
        bus.connect(handshake=False)
        # Apply official LeRobot SO-101 motor & gripper overload protection settings
        for j in ALL_JOINTS:
            try:
                bus.write("Torque_Enable", j, 0, normalize=False)
                bus.write("P_Coefficient", j, 16, normalize=False)
                bus.write("I_Coefficient", j, 0, normalize=False)
                bus.write("D_Coefficient", j, 32, normalize=False)
                if j == "gripper":
                    bus.write("Max_Torque_Limit", j, 500, normalize=False)
                    bus.write("Protection_Current", j, 250, normalize=False)
                    bus.write("Overload_Torque", j, 25, normalize=False)
            except Exception:
                pass
        return bus

    def _open_cameras(self) -> None:
        for name, ccfg in self.cfg["cameras"].items():
            real = str(Path(ccfg["device"]).resolve())
            cap = cv2.VideoCapture(real, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(ccfg["width"]))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(ccfg["height"]))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open camera {name} at {ccfg['device']} ({real})")
            for _ in range(8):
                cap.read()
            self.cams[name] = cap
            if self._use_camera_threads:
                self._cam_rings[name] = CameraRingBuffer(name, cap)

    def _raw_to_deg(self, joint: str, raw_tick: float) -> float:
        if self.calib and joint in self.calib:
            entry = self.calib[joint]
            zero = float(entry["homing_offset_center"])
            sign = float(entry.get("sign", 1.0))
            return sign * (raw_tick - zero) * (360.0 / TICKS_PER_REV)
        zero = float(self.cfg["robot"]["default_zero_ticks"][joint])
        return (raw_tick - zero) * (360.0 / TICKS_PER_REV)

    def _deg_to_raw(self, joint: str, deg: float) -> int:
        if self.calib and joint in self.calib:
            entry = self.calib[joint]
            zero = float(entry["homing_offset_center"])
            sign = float(entry.get("sign", 1.0))
            tick = zero + sign * deg * (TICKS_PER_REV / 360.0)
            return int(np.clip(round(tick), entry["range_min"], entry["range_max"]))
        zero = float(self.cfg["robot"]["default_zero_ticks"][joint])
        return int(np.clip(round(zero + deg * (TICKS_PER_REV / 360.0)), 0, 4095))

    def _deg_to_raw_unclamped(self, joint: str, deg: float) -> int:
        if self.calib and joint in self.calib:
            entry = self.calib[joint]
            zero = float(entry["homing_offset_center"])
            sign = float(entry.get("sign", 1.0))
            return int(round(zero + sign * deg * (TICKS_PER_REV / 360.0)))
        zero = float(self.cfg["robot"]["default_zero_ticks"][joint])
        return int(round(zero + deg * (TICKS_PER_REV / 360.0)))

    def _clamp_gripper_raw(self, raw_tick: int) -> int:
        if self.calib and "gripper" in self.calib:
            lo = int(self.calib["gripper"]["range_min"])
            hi = int(self.calib["gripper"]["range_max"])
            return int(np.clip(raw_tick, lo, hi))
        return int(np.clip(raw_tick, 1200, 2600))

    def _gripper_raw_to_pct(self, raw_tick: float) -> float:
        if self.calib and "gripper" in self.calib:
            lo = float(self.calib["gripper"]["range_min"])
            hi = float(self.calib["gripper"]["range_max"])
            return float(np.clip((raw_tick - lo) / max(hi - lo, 1.0) * 100.0, 0.0, 100.0))
        return float(np.clip((raw_tick - 1200.0) / 1400.0 * 100.0, 0.0, 100.0))

    def _gripper_pct_to_raw(self, pct: float) -> int:
        pct = float(np.clip(pct, 0.0, 100.0))
        if self.calib and "gripper" in self.calib:
            lo = float(self.calib["gripper"]["range_min"])
            hi = float(self.calib["gripper"]["range_max"])
            return int(round(lo + (pct / 100.0) * (hi - lo)))
        return int(round(1200.0 + (pct / 100.0) * 1400.0))

    def read_state(self) -> dict[str, Any]:
        if self._control is None:
            raise RuntimeError("Motor bus is not initialized")
        return self._control.read_state_sync()

    def last_settle_ts(self) -> float:
        return self._control.last_settle_ts if self._control is not None else 0.0

    def in_flight_info(self) -> InFlightInfo | None:
        return self._control.in_flight_info() if self._control is not None else None

    def wait_low_velocity(self, timeout_s: float = 0.5) -> float:
        """Velocity gate: wait until max arm joint speed < max_capture_vel_deg_s (default 10 deg/s)."""
        s_cfg = self.cfg["safety"]
        max_vel = float(s_cfg.get("max_capture_vel_deg_s", 10.0))
        if self._control is None:
            return time.monotonic()
        deadline = time.monotonic() + timeout_s * self._clock_scale
        while True:
            state = self.read_state()
            if float(state.get("max_arm_vel_deg_s", 0.0)) < max_vel:
                return time.monotonic()
            if time.monotonic() >= deadline:
                return time.monotonic()
            time.sleep(0.02 * self._clock_scale)

    def capture_cameras(
        self,
        *,
        after_ts: float | None = None,
        timeout_s: float = 1.5,
    ) -> dict[str, np.ndarray]:
        """Capture RGB frames from all cameras in parallel via background ring buffers."""
        if self._cam_rings:
            req_ids = {
                name: ring.request_frame(after_ts=after_ts)
                for name, ring in self._cam_rings.items()
            }
            out: dict[str, np.ndarray] = {}
            for name, ring in self._cam_rings.items():
                rgb, _, _ = ring.wait_frame(req_ids[name], timeout_s=timeout_s)
                out[name] = rgb
            return out

        out = {}
        for name, cap in self.cams.items():
            ok, bgr = False, None
            for _ in range(3):
                ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Camera {name} read failed")
            out[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return out

    def capture_post_settle(self, settle_margin_s: float = 0.040) -> dict[str, np.ndarray]:
        """Velocity-gated sharp frame capture ensuring exposure begins strictly post-deceleration."""
        settle_ts = max(self.last_settle_ts(), self.wait_low_velocity())
        after_ts = settle_ts + (settle_margin_s * self._clock_scale) if self._cam_rings else None
        return self.capture_cameras(after_ts=after_ts)

    def camera_calibration_summary(self, state: dict[str, Any]) -> dict[str, Any]:
        summary = {}
        for name, ccfg in self.cfg["cameras"].items():
            entry = {
                "label": ccfg["label"],
                "width": ccfg["width"],
                "height": ccfg["height"],
                "calibrated": bool(ccfg.get("calibrated", False)),
                "intrinsics": ccfg["intrinsics"],
            }
            if "extrinsics_base_T_cam" in ccfg:
                entry["base_T_cam"] = ccfg["extrinsics_base_T_cam"]
            elif "extrinsics_ee_T_cam" in ccfg:
                entry["ee_T_cam"] = ccfg["extrinsics_ee_T_cam"]
                entry["note"] = "Mounted on gripper_link; compose with current eef pose."
            summary[name] = entry
        return summary

    # ------------------------------------------------------------------
    # Safety Gate 1 & 2: Pre-Execution IK & Full-Tick FK Validation
    # ------------------------------------------------------------------
    def validate_trajectory_fk(
        self,
        q_traj_deg: np.ndarray,
        *,
        z_floor_m: float,
        xy_margin_m: float = 0.015,
    ) -> tuple[bool, dict[str, Any]]:
        """Validate EVERY interpolated tick against table Z floor, workspace XY, and joint range_min/max."""
        s_cfg = self.cfg["safety"]
        lo = np.array(s_cfg["workspace_min_xyz"], dtype=np.float64)
        hi = np.array(s_cfg["workspace_max_xyz"], dtype=np.float64)
        q_traj = np.asarray(q_traj_deg, dtype=np.float64).reshape(-1, 5)

        # 1. Calibrated joint tick bounds on every tick
        if self.calib:
            for k in range(q_traj.shape[0]):
                for j_idx, j_name in enumerate(ARM_JOINTS):
                    entry = self.calib.get(j_name)
                    if entry is None:
                        continue
                    raw_tick = self._deg_to_raw_unclamped(j_name, float(q_traj[k, j_idx]))
                    if raw_tick < int(entry["range_min"]) or raw_tick > int(entry["range_max"]):
                        return False, {
                            "reason": "joint_limit_exceeded",
                            "joint": j_name,
                            "tick": k + 1,
                            "raw_tick": raw_tick,
                            "range_min": int(entry["range_min"]),
                            "range_max": int(entry["range_max"]),
                        }

        # 2. Vectorized fast_fk_xyz_batch (<0.15ms for 60 ticks)
        xyzs = self.kin.fast_fk_xyz_batch(np.deg2rad(q_traj))
        min_z_idx = int(np.argmin(xyzs[:, 2]))
        min_z = float(xyzs[min_z_idx, 2])
        if min_z < z_floor_m - 1e-5:
            return False, {
                "reason": "mid_trajectory_table_collision",
                "violating_tick": min_z_idx + 1,
                "min_arc_z_m": round(min_z, 4),
                "min_allowed_z_m": round(z_floor_m, 4),
                "violating_xyz_m": [round(float(v), 4) for v in xyzs[min_z_idx]],
            }

        # 3. Workspace XY/Z ceiling envelope check
        for k in range(xyzs.shape[0]):
            x, y, z = float(xyzs[k, 0]), float(xyzs[k, 1]), float(xyzs[k, 2])
            if (
                x < lo[0] - xy_margin_m
                or x > hi[0] + xy_margin_m
                or y < lo[1] - xy_margin_m
                or y > hi[1] + xy_margin_m
                or z > hi[2] + xy_margin_m
            ):
                return False, {
                    "reason": "mid_trajectory_workspace_violation",
                    "violating_tick": k + 1,
                    "violating_xyz_m": [round(x, 4), round(y, 4), round(z, 4)],
                    "min_arc_z_m": round(min_z, 4),
                }

        return True, {"min_arc_z_m": min_z}

    def plan_waypoint(
        self,
        target_xyz: list[float],
        target_rpy: list[float] | None,
        gripper_pct: float | None,
        *,
        before_state: dict[str, Any] | None = None,
        q_start_override_deg: np.ndarray | None = None,
        phase: str = "contact",
        max_ticks: int | None = None,
        dwell_ms: int = 0,
        auto_transit_via: bool = True,
    ) -> tuple[PlannedWaypoint | None, dict[str, Any] | None]:
        """Pre-solve IK + Gate 1 (hard IK error) + Gate 2 (full-tick FK table-collision) off RT thread."""
        s_cfg = self.cfg["safety"]
        lo = np.array(s_cfg["workspace_min_xyz"], dtype=np.float64)
        hi = np.array(s_cfg["workspace_max_xyz"], dtype=np.float64)
        min_z_table = float(s_cfg["min_z_table_m"])
        sag_margin = float(s_cfg.get("gravity_sag_margin_m", 0.002))
        z_floor = min_z_table + sag_margin

        xyz = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        xyz_clamped = np.clip(xyz, lo, hi)
        xyz_clamped[2] = max(xyz_clamped[2], z_floor)
        was_clamped = not np.allclose(xyz, xyz_clamped, atol=1e-4)

        before = before_state if before_state is not None else self.read_state()
        q_curr = (
            np.asarray(q_start_override_deg, dtype=np.float64).reshape(5)
            if q_start_override_deg is not None
            else np.array([before["arm_joints_deg"][j] for j in ARM_JOINTS], dtype=np.float64)
        )
        T_start = self.kin.fk_deg(q_curr)
        start_xyz = T_start[:3, 3]

        ik_t0 = time.monotonic()
        q_target, ik_pos_err_m, ik_ori_err_deg = self.kin.ik_deg(
            xyz_clamped, target_rpy, q_init_deg=q_curr
        )
        ik_s = time.monotonic() - ik_t0

        # Safety Gate 1: Hard IK error rejection (strict 15 deg at z < 0.10m; high-Z 5-DoF wrist stop allowance at z >= 0.10m)
        max_ik_pos_m = float(s_cfg.get("max_ik_pos_err_mm", 5.0)) / 1000.0
        high_z_thresh = float(s_cfg.get("high_z_ori_threshold_m", 0.10))
        max_ik_ori_deg = (
            float(s_cfg.get("max_ik_ori_err_deg_high_z", 45.0))
            if float(xyz_clamped[2]) >= high_z_thresh
            else float(s_cfg.get("max_ik_ori_err_deg", 15.0))
        )
        if ik_pos_err_m > max_ik_pos_m or (target_rpy is not None and ik_ori_err_deg > max_ik_ori_deg):
            return None, {
                "mode": "rejected",
                "reason": "ik_error_exceeded",
                "clamped_to_workspace": was_clamped,
                "requested_xyz_m": [round(float(v), 4) for v in xyz],
                "safe_target_xyz_m": [round(float(v), 4) for v in xyz_clamped],
                "ik_pos_err_mm": round(ik_pos_err_m * 1000.0, 2),
                "ik_ori_err_deg": round(ik_ori_err_deg, 2),
                "max_ik_pos_err_mm": round(max_ik_pos_m * 1000.0, 2),
                "max_ik_ori_err_deg": round(max_ik_ori_deg, 2),
                "ik_s": round(ik_s, 4),
                "measured_after": before,
            }

        phase_norm = "transit" if str(phase).lower() == "transit" else "contact"
        max_step = float(s_cfg["max_joint_step_deg_per_tick"])
        cap_contact = int(s_cfg["max_ticks_per_decision"])
        cap_transit = int(s_cfg.get("max_ticks_transit", 60))
        tick_cap = cap_transit if phase_norm == "transit" else cap_contact
        if max_ticks is not None:
            tick_cap = max(1, min(int(max_ticks), tick_cap))

        delta = q_target - q_curr
        max_delta = float(np.max(np.abs(delta)))
        needed_ticks = max(1, int(np.ceil(max_delta / max_step)))
        exec_ticks = min(needed_ticks, tick_cap)
        frac = exec_ticks / needed_ticks
        q_planned_end = q_curr + delta * frac

        alphas = np.linspace(1.0 / exec_ticks, 1.0, exec_ticks, dtype=np.float64)[:, None]
        q_traj = q_curr[None, :] + (q_planned_end - q_curr)[None, :] * alphas

        # Safety Gate 2: Full-tick fast_fk validation on q_step[1..N]
        ok_fk, fk_info = self.validate_trajectory_fk(q_traj, z_floor_m=z_floor)
        via_inserted = False
        if not ok_fk and fk_info.get("reason") == "mid_trajectory_table_collision" and auto_transit_via and phase_norm == "transit":
            # Try automatic safe elevated via-point at midpoint XY with z = max(z_start, z_end, safe_transit_z_m)
            safe_z = float(s_cfg.get("safe_transit_z_m", 0.08))
            via_xyz = np.array(
                [
                    0.5 * (float(start_xyz[0]) + float(xyz_clamped[0])),
                    0.5 * (float(start_xyz[1]) + float(xyz_clamped[1])),
                    min(float(hi[2]), max(float(start_xyz[2]), float(xyz_clamped[2]), safe_z)),
                ],
                dtype=np.float64,
            )
            q_via, via_pos_err, via_ori_err = self.kin.ik_deg(via_xyz, target_rpy, q_init_deg=q_curr)
            via_max_ori = (
                float(s_cfg.get("max_ik_ori_err_deg_high_z", 45.0))
                if float(via_xyz[2]) >= high_z_thresh
                else float(s_cfg.get("max_ik_ori_err_deg", 15.0))
            )
            if via_pos_err <= max_ik_pos_m and (target_rpy is None or via_ori_err <= via_max_ori):
                n1 = max(1, int(np.ceil(float(np.max(np.abs(q_via - q_curr))) / max_step)))
                n2 = max(1, int(np.ceil(float(np.max(np.abs(q_target - q_via))) / max_step)))
                if n1 + n2 <= tick_cap:
                    a1 = np.linspace(1.0 / n1, 1.0, n1, dtype=np.float64)[:, None]
                    a2 = np.linspace(1.0 / n2, 1.0, n2, dtype=np.float64)[:, None]
                    q_traj_via = np.vstack(
                        [
                            q_curr[None, :] + (q_via - q_curr)[None, :] * a1,
                            q_via[None, :] + (q_target - q_via)[None, :] * a2,
                        ]
                    )
                    ok_via, via_info = self.validate_trajectory_fk(q_traj_via, z_floor_m=z_floor)
                    if ok_via:
                        q_traj = q_traj_via
                        exec_ticks = q_traj.shape[0]
                        needed_ticks = exec_ticks
                        q_planned_end = q_target
                        ok_fk = True
                        fk_info = via_info
                        via_inserted = True

        if not ok_fk:
            return None, {
                "mode": "rejected",
                **fk_info,
                "clamped_to_workspace": was_clamped,
                "requested_xyz_m": [round(float(v), 4) for v in xyz],
                "safe_target_xyz_m": [round(float(v), 4) for v in xyz_clamped],
                "ik_pos_err_mm": round(ik_pos_err_m * 1000.0, 2),
                "ik_ori_err_deg": round(ik_ori_err_deg, 2),
                "ik_s": round(ik_s, 4),
                "measured_after": before,
            }

        T_end = self.kin.fk_deg(q_planned_end)
        end_xyz = T_end[:3, 3]
        end_rpy = mat_to_rpy(T_end[:3, :3])

        if gripper_pct is None:
            # No gripper change requested: hold exact current raw position (never disturb a backed-off grasp)
            grip_cmd = float(self.last_gripper_cmd_pct)
            grip_raw = int(before["raw_ticks"]["gripper"])
            grip_delta = 0.0
        else:
            grip_cmd = float(np.clip(gripper_pct, 0.0, 100.0))
            if phase_norm == "transit" and self._has_gripper_cmd and abs(grip_cmd - float(self.last_gripper_cmd_pct)) <= 2.5:
                # Caller echoed unchanged gripper command during transit while holding an object -> hold raw pos
                grip_raw = int(before["raw_ticks"]["gripper"])
                grip_delta = 0.0
            else:
                grip_raw = self._gripper_pct_to_raw(grip_cmd)
                grip_delta = abs(grip_cmd - float(before["gripper_measured_pct"]))

        # Safety Gate 4 (Contact Barrier): NEVER allow double-buffered transit overlap across
        # z < contact_barrier_z_m (0.05m) or gripper actuation!
        barrier_z = float(s_cfg.get("contact_barrier_z_m", 0.05))
        can_overlap = (
            phase_norm == "transit"
            and float(start_xyz[2]) >= barrier_z
            and float(end_xyz[2]) >= barrier_z
            and float(fk_info["min_arc_z_m"]) >= barrier_z
            and grip_delta <= 5.0
            and exec_ticks >= 6
        )

        wp = PlannedWaypoint(
            requested_xyz=xyz,
            safe_target_xyz=xyz_clamped,
            target_rpy=np.asarray(target_rpy, dtype=np.float64) if target_rpy is not None else None,
            was_clamped=was_clamped,
            phase=phase_norm,
            dwell_ms=max(0, int(dwell_ms)),
            gripper_pct=gripper_pct,
            gripper_cmd_pct=grip_cmd,
            gripper_raw=grip_raw,
            gripper_delta_pct=grip_delta,
            q_start_deg=q_curr,
            q_planned_end_deg=q_planned_end,
            q_traj_deg=q_traj,
            exec_ticks=exec_ticks,
            needed_ticks=needed_ticks,
            ik_pos_err_m=ik_pos_err_m,
            ik_ori_err_deg=ik_ori_err_deg,
            ik_s=ik_s,
            predicted_end_xyz=end_xyz,
            predicted_end_rpy=end_rpy,
            via_inserted=via_inserted,
            min_arc_z_m=float(fk_info["min_arc_z_m"]),
            can_overlap_transit=can_overlap,
        )
        return wp, None

    def check_commit_guard(
        self,
        expected_start_xyz: list[float] | np.ndarray,
        expected_holding_object: bool,
        *,
        live_state: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Commit-time drift & grasp-retention guard for overlapped speculative GPT plans."""
        s_cfg = self.cfg["safety"]
        max_drift_m = float(s_cfg.get("commit_max_drift_mm", 20.0)) / 1000.0
        min_bus_v = float(s_cfg.get("min_bus_voltage_v", 10.5))

        state = live_state if live_state is not None else self.read_state()
        if state.get("overloaded_joints"):
            return False, f"overloaded_joints:{state['overloaded_joints']}"
        if float(state.get("bus_voltage_v", 12.0)) < min_bus_v:
            return False, f"low_bus_voltage:{state.get('bus_voltage_v')}"
        eef_now = np.asarray(state["eef_xyz_m"], dtype=np.float64)
        exp_xyz = np.asarray(expected_start_xyz, dtype=np.float64)
        drift_m = float(np.linalg.norm(eef_now - exp_xyz))
        if drift_m > max_drift_m:
            return False, f"eef_drift_exceeded:{drift_m * 1000.0:.1f}mm>{max_drift_m * 1000.0:.1f}mm"
        if expected_holding_object and float(state.get("gripper_measured_pct", 0.0)) < 3.0:
            return False, f"grasp_lost_during_transit:grip={state.get('gripper_measured_pct')}%"
        return True, "ok"

    def execute_move(
        self,
        target_xyz: list[float],
        target_rpy: list[float] | None,
        gripper_pct: float | None,
        *,
        phase: str = "contact",
        max_ticks: int | None = None,
        dwell_ms: int = 0,
    ) -> dict[str, Any]:
        """Synchronous single-waypoint execution (backward-compatible with original signature)."""
        if self._control is None:
            raise RuntimeError("Motor bus is not initialized")
        wp, rejected = self.plan_waypoint(
            target_xyz, target_rpy, gripper_pct, phase=phase, max_ticks=max_ticks, dwell_ms=dwell_ms
        )
        if rejected is not None:
            return rejected
        assert wp is not None
        return self._control.execute_planned_sync(wp)

    def submit_async_transit(
        self,
        wp: PlannedWaypoint,
        *,
        expected_holding_object: bool = False,
    ) -> tuple[Future[dict[str, Any]], InFlightInfo]:
        """Launch a validated transit waypoint on RobotControlThread concurrently with inference."""
        if self._control is None:
            raise RuntimeError("Motor bus is not initialized")
        if not wp.can_overlap_transit:
            raise ValueError("Refusing async overlap for waypoint that failed Contact Barrier")
        return self._control.submit_async_transit(wp, expected_holding_object)

    def wait_in_flight(self, timeout_s: float = 30.0) -> dict[str, Any] | None:
        if self._control is None:
            return None
        return self._control.wait_in_flight(timeout_s=timeout_s)

    def preempt_and_execute(
        self,
        target_xyz: list[float],
        target_rpy: list[float] | None,
        gripper_pct: float | None,
        *,
        phase: str = "contact",
        max_ticks: int | None = None,
        dwell_ms: int = 0,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Smoothly preempt any in-flight transit, re-plan from live q_measured_now (<=5deg/tick), and execute."""
        if self._control is None:
            raise RuntimeError("Motor bus is not initialized")
        self._control.preempt()
        prev_res = self._control.wait_in_flight()
        live = self.read_state()
        wp, rejected = self.plan_waypoint(
            target_xyz,
            target_rpy,
            gripper_pct,
            before_state=live,
            phase=phase,
            max_ticks=max_ticks,
            dwell_ms=dwell_ms,
        )
        if rejected is not None:
            return prev_res, rejected
        assert wp is not None
        return prev_res, self._control.execute_planned_sync(wp)

    def close(self) -> None:
        for ring in list(self._cam_rings.values()):
            ring.close()
        self._cam_rings.clear()
        for cap in self.cams.values():
            try:
                cap.release()
            except Exception:
                pass
        if self._control is not None:
            self._control.close(disable_torque=self.torque_enabled)
            self._control = None
