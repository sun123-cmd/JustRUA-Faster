#!/usr/bin/env python3
"""Run JustRUA (DepthPro + Codex CodingClient) on a real SO-101 arm with tiered pipelining."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import inspect
import io
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

SO101_DIR = Path(__file__).resolve().parent
REPO_ROOT = SO101_DIR.parent
if str(SO101_DIR) not in sys.path:
    sys.path.insert(0, str(SO101_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_robodojo_root = os.environ.get("ROBODOJO_ROOT")
if _robodojo_root and _robodojo_root not in sys.path:
    sys.path.append(_robodojo_root)

try:
    from policy.JustRUA.actor.client import CodingClient
    from policy.JustRUA.actor.runtime import EFFORT, MODEL
    from policy.JustRUA.observations import depth as depth_mod
    from policy.JustRUA.observations.depth import (
        DepthPro,
        GUIDE as DEPTH_GUIDE,
        predicted_image,
    )
except ImportError:
    from XPolicyLab.policy.JustRUA.actor.client import CodingClient
    from XPolicyLab.policy.JustRUA.actor.runtime import EFFORT, MODEL
    from XPolicyLab.policy.JustRUA.observations import depth as depth_mod
    from XPolicyLab.policy.JustRUA.observations.depth import (
        DepthPro,
        GUIDE as DEPTH_GUIDE,
        predicted_image,
    )

from robot import SO101RealRobot

_WARMUP_GPU_CLOCK = getattr(depth_mod, "warmup_orin_gpu_clock", None)

SYSTEM_PROMPT_BASE = """You are controlling a real 5-DoF + gripper single-arm SO-101 robot on a desk.
At each decision you receive:
- Overhead (cam_head) and wrist (cam_wrist) RGB images, plus colorized Depth Pro estimates when supplied.
- Camera calibration metadata (note whether calibrated=true or approximate).
- Current measured arm joints, forward-kinematics end-effector pose (base frame, metres, +x forward, +y left, +z up),
  and both commanded and measured gripper opening (0=closed, 100=open) plus gripper servo load.

Always open the gripper wide (gripper_pct=85..100) BEFORE descending onto an object, and close firmly (gripper_pct=0..5) to grasp.
Orientation convention (URDF gripper_frame_link): local +Z points out along the gripper fingers. So pointing straight down toward the table (z_axis=[0,0,-1]) corresponds to roll≈3.1416 rad, pitch≈0.0 rad (and yaw controls finger alignment around vertical, e.g. yaw≈atan2(y,x)+pi).
Always approach above the object before descending, table surface is at z ≈ -0.0047 m; keep z >= 0.004 m to avoid hitting the table, and stop with give_up once the task is complete or cannot proceed safely.
"""

SYSTEM_PROMPT_TIER1_EXTRA = """Use your local coding tools to inspect images, check coordinates, and plan carefully.
Each move_eef executes at most 20 small control steps and then returns the measured outcome so you can refine closed-loop.
"""

SYSTEM_PROMPT_TIER2_EXTRA = """Coordinate shortcut: cam_head RGB has a calibrated 5 cm base-frame (x,y) metric grid overlaid at table height, and Turn 1 supplies a 4x4 (u,v)->(x,y) projection table at z=table_z and z=0.06 m. Read (x,y) directly from the grid/table whenever clear to avoid slow bash/Python tool calls; your native coding sandbox remains available as fallback if geometry is ambiguous.
If Depth Pro was skipped on a routine turn and you need fresh metric depth, set need_depth=true in move_eef.
"""

SYSTEM_PROMPT_TIER3_EXTRA = """Multi-waypoint 6D execution: you may return 1 to 4 ordered move_eef tool calls in a single turn (full 6D pose x,y,z,roll,pitch,yaw,gripper_pct on every waypoint) to chain phases such as [pre_grasp (phase="transit", max_ticks=60), descend (phase="contact"), close_gripper (phase="contact"), lift (phase="transit")].
- Use phase="transit" (z >= 0.05 m, up to 60 ticks) for free-space approach, lift, and transport so long reaches finish in one turn.
- Use phase="contact" (<= 20 ticks) for precision descent (z < 0.05 m), grasp closing, and placement.
- When an observation includes in_flight_trajectory, the arm is executing that transit concurrently and will arrive at predicted_arrival_eef; plan your next waypoint(s) from predicted_arrival_eef (commit_mode="append") or set commit_mode="preempt_now" if you detect misalignment or slip.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "move_eef",
            "description": "Move the SO-101 end-effector toward an absolute 6D target in the robot base frame.",
            "parameters": {
                "type": "object",
                "required": ["x", "y", "z"],
                "properties": {
                    "x": {"type": "number", "description": "Target X in metres (base frame, forward)."},
                    "y": {"type": "number", "description": "Target Y in metres (base frame, left)."},
                    "z": {"type": "number", "description": "Target Z in metres (base frame, up, >= 0.004; measured table surface is at z ≈ -0.0047)."},
                    "roll": {"type": "number", "description": "Optional target roll in radians."},
                    "pitch": {"type": "number", "description": "Optional target pitch in radians."},
                    "yaw": {"type": "number", "description": "Optional target yaw in radians."},
                    "gripper_pct": {"type": "number", "description": "Optional gripper target 0 (closed) to 100 (open)."},
                    "phase": {
                        "type": "string",
                        "enum": ["transit", "contact"],
                        "description": "Optional motion phase: 'transit' (free-space z>=0.05m, up to 60 ticks) or 'contact' (precision <=20 ticks).",
                    },
                    "max_ticks": {
                        "type": "integer",
                        "description": "Optional tick limit for this waypoint (1..60 for transit, 1..20 for contact).",
                    },
                    "dwell_ms": {
                        "type": "integer",
                        "description": "Optional post-waypoint dwell pause in milliseconds (0..1000).",
                    },
                    "need_depth": {
                        "type": "boolean",
                        "description": "Set true to request fresh cam_head DepthPro on the next turn.",
                    },
                    "commit_mode": {
                        "type": "string",
                        "enum": ["append", "preempt_now"],
                        "description": "When an async transit is in flight: 'append' (default) chains on arrival, 'preempt_now' smoothly halts & redirects.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "give_up",
            "description": "Finish the episode when the task is completed or cannot proceed safely.",
            "parameters": {
                "type": "object",
                "required": ["reason"],
                "properties": {
                    "reason": {"type": "string", "description": "Whether completed or why stopping."},
                    "completed": {"type": "boolean", "description": "True if task succeeded."},
                },
            },
        },
    },
]


def build_system_prompt(tier: int, task: str | None = None, *, include_static_context: bool = False) -> str:
    parts = [SYSTEM_PROMPT_BASE.strip()]
    if tier <= 1:
        parts.append(SYSTEM_PROMPT_TIER1_EXTRA.strip())
    elif tier == 2:
        parts.append(SYSTEM_PROMPT_TIER2_EXTRA.strip())
    else:
        parts.append(SYSTEM_PROMPT_TIER2_EXTRA.strip())
        parts.append(SYSTEM_PROMPT_TIER3_EXTRA.strip())
    if include_static_context:
        parts.append(f"Depth image guide: {DEPTH_GUIDE}")
        if task:
            parts.append(f"Episode task: {task}")
    return "\n\n".join(parts)


# ----------------------------------------------------------------------
# Zero-Sandbox Calibrated cam_head Metric Grid & 4x4 (u,v)->(x,y) Table
# ----------------------------------------------------------------------
def project_base_to_pixel(
    xyz_base: np.ndarray,
    base_T_cam: np.ndarray,
    intrinsics: dict[str, Any],
) -> tuple[float, float] | None:
    """Project a 3D point in robot base frame into cam_head pixel (u, v)."""
    R_bc = base_T_cam[:3, :3]
    t_bc = base_T_cam[:3, 3]
    p_cam = R_bc.T @ (np.asarray(xyz_base, dtype=np.float64) - t_bc)
    if float(p_cam[2]) <= 1e-4:
        return None
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    u = fx * (float(p_cam[0]) / float(p_cam[2])) + cx
    v = fy * (float(p_cam[1]) / float(p_cam[2])) + cy
    return u, v


def unproject_pixel_to_plane(
    u: float,
    v: float,
    z_plane: float,
    base_T_cam: np.ndarray,
    intrinsics: dict[str, Any],
) -> tuple[float, float] | None:
    """Intersect calibrated cam_head ray at pixel (u, v) with horizontal plane z = z_plane."""
    R_bc = base_T_cam[:3, :3]
    t_bc = base_T_cam[:3, 3]
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    ray_base = R_bc @ ray_cam
    if abs(float(ray_base[2])) < 1e-6:
        return None
    lam = (float(z_plane) - float(t_bc[2])) / float(ray_base[2])
    if lam <= 0.0:
        return None
    p_base = t_bc + lam * ray_base
    return float(p_base[0]), float(p_base[1])


def render_metric_grid_overlay(
    rgb_head: np.ndarray,
    cam_head_cfg: dict[str, Any],
    *,
    grid_spacing_m: float = 0.05,
) -> np.ndarray:
    """Draw a subtle calibrated 5 cm base-frame (x,y) metric grid onto a COPY of cam_head RGB."""
    if not cam_head_cfg.get("calibrated") or "extrinsics_base_T_cam" not in cam_head_cfg:
        return rgb_head
    base_T_cam = np.asarray(cam_head_cfg["extrinsics_base_T_cam"]["matrix_4x4"], dtype=np.float64)
    intr = cam_head_cfg["intrinsics"]
    z_table = float(cam_head_cfg.get("table_z_m", -0.0047))

    out = rgb_head.copy()
    h, w = out.shape[:2]
    xs = np.round(np.arange(0.05, 0.351, grid_spacing_m), 3)
    ys = np.round(np.arange(-0.25, 0.251, grid_spacing_m), 3)

    overlay = out.copy()
    for x in xs:
        pts = []
        for y in ys:
            uv = project_base_to_pixel(np.array([x, y, z_table]), base_T_cam, intr)
            if uv is not None:
                pts.append((int(round(uv[0])), int(round(uv[1]))))
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(overlay, a, b, (0, 220, 220), 1, cv2.LINE_AA)
        uv_lbl = project_base_to_pixel(np.array([x, -0.25, z_table]), base_T_cam, intr)
        if uv_lbl is not None and 2 <= uv_lbl[0] < w - 36 and 12 <= uv_lbl[1] < h - 4:
            cv2.putText(
                overlay, f"x={x:.2f}", (int(uv_lbl[0]), int(uv_lbl[1])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 0), 1, cv2.LINE_AA,
            )

    for y in ys:
        pts = []
        for x in xs:
            uv = project_base_to_pixel(np.array([x, y, z_table]), base_T_cam, intr)
            if uv is not None:
                pts.append((int(round(uv[0])), int(round(uv[1]))))
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(overlay, a, b, (0, 220, 220), 1, cv2.LINE_AA)
        uv_lbl = project_base_to_pixel(np.array([0.35, y, z_table]), base_T_cam, intr)
        if uv_lbl is not None and 2 <= uv_lbl[0] < w - 42 and 12 <= uv_lbl[1] < h - 4:
            cv2.putText(
                overlay, f"y={y:+.2f}", (int(uv_lbl[0]), int(uv_lbl[1])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 180), 1, cv2.LINE_AA,
            )

    cv2.addWeighted(overlay, 0.45, out, 0.55, 0.0, dst=out)
    return out


def build_uv_projection_table(
    cam_head_cfg: dict[str, Any],
    *,
    z_planes: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """Build compact 4x4 (u,v) -> (x,y) lookup tables at z=table_z and z=0.06 m for Turn 1."""
    if not cam_head_cfg.get("calibrated") or "extrinsics_base_T_cam" not in cam_head_cfg:
        return {}
    base_T_cam = np.asarray(cam_head_cfg["extrinsics_base_T_cam"]["matrix_4x4"], dtype=np.float64)
    intr = cam_head_cfg["intrinsics"]
    w = int(cam_head_cfg.get("width", 640))
    h = int(cam_head_cfg.get("height", 480))
    z_table = float(cam_head_cfg.get("table_z_m", -0.0047))
    planes = z_planes if z_planes is not None else (z_table, 0.06)

    us = [int(round(w * frac)) for frac in (0.15, 0.38, 0.62, 0.85)]
    vs = [int(round(h * frac)) for frac in (0.15, 0.38, 0.62, 0.85)]
    table: dict[str, Any] = {"u_cols": us, "v_rows": vs, "planes": {}}
    for zp in planes:
        rows = []
        for v in vs:
            row = []
            for u in us:
                xy = unproject_pixel_to_plane(u, v, zp, base_T_cam, intr)
                row.append([round(xy[0], 3), round(xy[1], 3)] if xy is not None else None)
            rows.append(row)
        table["planes"][f"z={zp:.4f}"] = rows
    return table


def rgb_to_data_uri(rgb: np.ndarray, fmt: str = "JPEG", quality: int = 85) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _call_predicted_image(
    depth_model: Any,
    rgb: np.ndarray,
    *,
    depth_fmt: str,
    jpeg_quality: int,
) -> tuple[str | None, str | None]:
    """Call predicted_image cleanly with backward-compatible fallback for legacy 2-arg mocks."""
    try:
        return predicted_image(depth_model, rgb, fmt=depth_fmt, jpeg_quality=jpeg_quality)
    except TypeError:
        return predicted_image(depth_model, rgb)


def choose_turn_effort(
    turn: int,
    tier: int,
    *,
    prev_was_contact: bool,
    needs_recovery: bool,
) -> str:
    """Dynamic effort policy (#45 deposit_coin lesson): medium on T1/contact/recovery; low on transit only."""
    if tier <= 1 or turn == 1 or prev_was_contact or needs_recovery:
        return "medium"
    return "low"


def _actor_accepts_effort(actor: Any) -> bool:
    fn = getattr(actor, "complete", None)
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "effort" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def should_run_depth_on_turn(
    turn: int,
    depth_mode: str,
    *,
    needs_recovery: bool,
    model_requested_depth: bool,
) -> list[str]:
    """Return ordered list of camera names to run DepthPro on for this turn."""
    if depth_mode == "all":
        return ["cam_head", "cam_wrist"]
    if depth_mode == "head":
        return ["cam_head"]
    if turn == 1 or needs_recovery or model_requested_depth:
        return ["cam_head"]
    return []


def parse_move_eef_args(call_args: dict[str, Any]) -> tuple[list[float], list[float] | None, float | None, dict[str, Any]]:
    target_xyz = [float(call_args["x"]), float(call_args["y"]), float(call_args["z"])]
    target_rpy = None
    if any(k in call_args for k in ("roll", "pitch", "yaw")):
        default_yaw = math.atan2(target_xyz[1], max(target_xyz[0], 1e-3))
        target_rpy = [
            float(call_args.get("roll", math.pi)),
            float(call_args.get("pitch", 0.0)),
            float(call_args.get("yaw", default_yaw + math.pi)),
        ]
    gripper_pct = call_args.get("gripper_pct")
    if gripper_pct is not None:
        gripper_pct = float(gripper_pct)
    meta = {
        "phase": str(call_args.get("phase") or ("transit" if target_xyz[2] >= 0.05 and gripper_pct is None else "contact")).lower(),
        "max_ticks": int(call_args["max_ticks"]) if call_args.get("max_ticks") is not None else None,
        "dwell_ms": int(call_args.get("dwell_ms") or 0),
        "need_depth": bool(call_args.get("need_depth", False)),
        "commit_mode": str(call_args.get("commit_mode") or "append").lower(),
    }
    return target_xyz, target_rpy, gripper_pct, meta


def build_obs_message(
    turn: int,
    task: str,
    state: dict[str, Any],
    cam_cal: dict[str, Any],
    frames: dict[str, np.ndarray],
    depths: dict[str, tuple[str | None, str | None]],
    img_fmt: str,
    *,
    tier: int = 3,
    uv_table: dict[str, Any] | None = None,
    in_flight_context: dict[str, Any] | None = None,
    grid_overlaid: bool = False,
) -> tuple[dict[str, Any], float]:
    """Build cache-safe observation message (compact on T2+ for Tier 2/3, preserving KV cache prefix)."""
    if tier <= 1 or turn == 1:
        compact = tier >= 2
        sep = (",", ":") if compact else None
        indent = None if compact else 2
        text_lines = [f"Decision turn {turn}."]
        if tier <= 1:
            text_lines.append(f"Task: {task}")
            text_lines.append(f"Depth image guide: {DEPTH_GUIDE}")
        text_lines.append(f"Measured robot state:\n{json.dumps(state, indent=indent, separators=sep)}")
        text_lines.append(f"Camera calibration:\n{json.dumps(cam_cal, indent=indent, separators=sep)}")
        if uv_table:
            text_lines.append(
                "Calibrated cam_head 4x4 (u,v)->(x,y) lookup (metres, base frame):\n"
                + json.dumps(uv_table, separators=(",", ":"))
            )
        if grid_overlaid:
            text_lines.append("Note: cam_head RGB includes a calibrated 5 cm base-frame (x,y) grid overlay at table height.")
    else:
        text_lines = [
            "Turn " + str(turn) + ". State:" + json.dumps(state, separators=(",", ":")),
        ]
    if in_flight_context is not None:
        text_lines.append(
            "In-flight async transit (image captured sharp before/at transit launch; arm arriving at predicted pose):\n"
            + json.dumps(in_flight_context, separators=(",", ":"))
        )

    parts: list[dict[str, Any]] = [{"type": "text", "text": "\n\n".join(text_lines)}]
    total_bytes = 0
    for name in ("cam_head", "cam_wrist"):
        if name not in frames:
            continue
        rgb_uri = rgb_to_data_uri(frames[name], fmt=img_fmt)
        total_bytes += len(rgb_uri)
        label = f"[{name} RGB (5cm metric grid)]" if (name == "cam_head" and grid_overlaid) else f"[{name} RGB]"
        parts.append({"type": "text", "text": label})
        parts.append({"type": "image_url", "image_url": {"url": rgb_uri}})
        if name in depths:
            uri, err = depths[name]
            if uri is not None:
                total_bytes += len(uri)
                parts.append({"type": "text", "text": f"[{name} DepthPro predicted depth]"})
                parts.append({"type": "image_url", "image_url": {"url": uri}})
            elif err:
                parts.append({"type": "text", "text": f"[{name} DepthPro: {err}]"})
    return {"role": "user", "content": parts}, total_bytes / 1024.0


def call_with_heartbeat(fn, label: str, interval: float = 5.0):
    done = threading.Event()
    t0 = time.monotonic()

    def _beat():
        while not done.wait(interval):
            print(f"  [wait] {label} ... {time.monotonic() - t0:.1f}s elapsed", flush=True)

    th = threading.Thread(target=_beat, daemon=True)
    th.start()
    try:
        return fn(), time.monotonic() - t0
    finally:
        done.set()
        th.join(timeout=0.5)


def run_episode(
    robot: SO101RealRobot,
    depth_model: Any,
    actor: Any,
    args: argparse.Namespace,
    run_dir: Path,
    *,
    startup: dict[str, Any] | None = None,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Execute a complete closed-loop episode with Tier 1/2/3 pipelining and structured logging."""
    tier = int(getattr(args, "pipeline_tier", 3))
    depth_mode = getattr(args, "depth_mode", None) or ("all" if tier <= 1 else "on_demand")
    use_grid = (tier >= 2) and (not bool(getattr(args, "no_grid_overlay", False)))
    allow_transit_overlap = (tier >= 3) and (not bool(getattr(args, "no_transit_overlap", False))) and bool(robot.execute)
    pipe_cfg = robot.cfg.get("pipeline") or {}
    depth_fmt = "png" if tier <= 1 else "jpeg"
    depth_jpeg_q = int(pipe_cfg.get("depth_jpeg_quality", 80))
    grid_spacing = float(pipe_cfg.get("grid_spacing_m", 0.05))
    gpu_target_mhz = int(pipe_cfg.get("gpu_preramp_target_mhz", 1200))
    gpu_max_ms = int(pipe_cfg.get("gpu_preramp_max_ms", 280))
    device = getattr(args, "device", "cuda:0")

    cam_head_cfg = robot.cfg.get("cameras", {}).get("cam_head", {})
    uv_table = build_uv_projection_table(cam_head_cfg) if use_grid else None

    sys_prompt = system_prompt or build_system_prompt(tier, args.task, include_static_context=(tier >= 2))
    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    all_turn_latencies: list[dict[str, Any]] = []
    accepts_effort = _actor_accepts_effort(actor)

    log_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="so101-async-log")
    cpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="so101-cpu-post")

    def _async_save_png(arr: np.ndarray, path: Path) -> None:
        try:
            Image.fromarray(arr).save(path, format="PNG", compress_level=1)
        except Exception as exc:
            print(f"  [async-log] PNG save failed ({path.name}): {exc}", flush=True)

    def _async_save_json(payload: dict[str, Any], path: Path) -> None:
        try:
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"  [async-log] JSON save failed ({path.name}): {exc}", flush=True)

    prev_was_contact = True
    needs_recovery = False
    model_requested_depth = False
    pending_async_transit: dict[str, Any] | None = None

    try:
        for turn in range(1, int(args.max_turns) + 1):
            turn_t0 = time.monotonic()
            lat: dict[str, Any] = {
                "turn": turn,
                "read_state_s": 0.0,
                "capture_cams_s": 0.0,
                "gpu_preramp_s": 0.0,
                "depth_cam_head_s": 0.0,
                "depth_cam_wrist_s": 0.0,
                "encode_obs_s": 0.0,
                "actor_codex_s": 0.0,
                "ik_s": 0.0,
                "motion_s": 0.0,
                "gripper_s": 0.0,
                "robot_exec_s": 0.0,
                "overlapped_hidden_s": 0.0,
                "speculative_discarded": False,
                "depth_computed": [],
                "num_waypoints": 0,
            }

            # 1. State + sharp frames (reuse sharp pre-transit capture when async transit is in flight)
            in_flight_ctx = None
            if pending_async_transit is not None:
                state = pending_async_transit["state_at_capture"]
                frames = pending_async_transit["frames_at_capture"]
                in_flight_ctx = pending_async_transit["in_flight_context"]
            else:
                t = time.monotonic()
                state = robot.read_state()
                lat["read_state_s"] = round(time.monotonic() - t, 3)

                t = time.monotonic()
                frames = robot.capture_post_settle()
                lat["capture_cams_s"] = round(time.monotonic() - t, 3)

            # Fire-and-forget async PNG debug logging (0ms critical path)
            for name, rgb in frames.items():
                log_pool.submit(_async_save_png, rgb.copy(), run_dir / f"turn_{turn:02d}_{name}_rgb.png")

            # 2. DepthPro (non-sudo Orin GPU pre-ramp + CPU/GPU overlap across views)
            depth_cams = should_run_depth_on_turn(
                turn,
                depth_mode,
                needs_recovery=needs_recovery,
                model_requested_depth=model_requested_depth,
            )
            lat["depth_computed"] = list(depth_cams)
            depths: dict[str, tuple[str | None, str | None]] = {}

            if depth_cams and callable(_WARMUP_GPU_CLOCK) and str(device).startswith("cuda"):
                tp = time.monotonic()
                try:
                    _WARMUP_GPU_CLOCK(target_mhz=gpu_target_mhz, max_ms=gpu_max_ms, device=str(device))
                except Exception:
                    pass
                lat["gpu_preramp_s"] = round(time.monotonic() - tp, 3)

            if (
                len(depth_cams) == 2
                and depth_cams[0] in frames
                and depth_cams[1] in frames
                and hasattr(depth_model, "infer")
                and hasattr(depth_mod, "encode_depth")
            ):
                c0, c1 = depth_cams[0], depth_cams[1]
                td0 = time.monotonic()
                try:
                    pixels0 = depth_mod.prepare_rgb(frames[c0]) if hasattr(depth_mod, "prepare_rgb") else frames[c0]
                    d0 = depth_model.infer(pixels0)
                    fut_enc0 = cpu_pool.submit(
                        depth_mod.encode_depth,
                        d0,
                        pixels0.shape[:2],
                        fmt=depth_fmt,
                        jpeg_quality=depth_jpeg_q,
                    )
                except Exception as exc:
                    fut_enc0 = None
                    depths[c0] = (None, f"prediction failed ({type(exc).__name__})")
                lat[f"depth_{c0}_s"] = round(time.monotonic() - td0, 3)

                td1 = time.monotonic()
                depths[c1] = _call_predicted_image(
                    depth_model, frames[c1], depth_fmt=depth_fmt, jpeg_quality=depth_jpeg_q
                )
                lat[f"depth_{c1}_s"] = round(time.monotonic() - td1, 3)
                if fut_enc0 is not None:
                    depths[c0] = fut_enc0.result()
            else:
                for name in depth_cams:
                    if name not in frames:
                        continue
                    td = time.monotonic()
                    depths[name] = _call_predicted_image(
                        depth_model, frames[name], depth_fmt=depth_fmt, jpeg_quality=depth_jpeg_q
                    )
                    lat[f"depth_{name}_s"] = round(time.monotonic() - td, 3)

            if "cam_head" not in depths and depth_mode == "on_demand":
                depths["cam_head"] = (None, "skipped on routine turn; set need_depth=true if needed")

            # 3. Overlay 5cm metric grid on COPY of cam_head RGB (raw frames already went to DepthPro)
            t = time.monotonic()
            display_frames = dict(frames)
            grid_applied = False
            if use_grid and "cam_head" in display_frames and cam_head_cfg.get("calibrated"):
                display_frames["cam_head"] = render_metric_grid_overlay(
                    display_frames["cam_head"], cam_head_cfg, grid_spacing_m=grid_spacing
                )
                grid_applied = True

            cam_cal = robot.camera_calibration_summary(state)
            obs_msg, payload_kb = build_obs_message(
                turn,
                args.task,
                state,
                cam_cal,
                display_frames,
                depths,
                args.img_format,
                tier=tier,
                uv_table=uv_table if turn == 1 else None,
                in_flight_context=in_flight_ctx,
                grid_overlaid=grid_applied,
            )
            messages.append(obs_msg)
            lat["encode_obs_s"] = round(time.monotonic() - t, 3)
            lat["payload_kb"] = round(payload_kb, 1)

            # 4. Dynamic effort GPT API call
            turn_effort = choose_turn_effort(
                turn, tier, prev_was_contact=prev_was_contact, needs_recovery=needs_recovery
            )
            lat["effort"] = turn_effort
            print(
                f"\n=== Turn {turn}/{args.max_turns} [T{tier} effort={turn_effort}] | "
                f"eef={state['eef_xyz_m']} grip={state['gripper_measured_pct']}% | "
                f"obs: read={lat['read_state_s']:.3f}s cam={lat['capture_cams_s']:.3f}s "
                f"preramp={lat['gpu_preramp_s']:.3f}s depth=({lat['depth_cam_head_s']:.2f}+{lat['depth_cam_wrist_s']:.2f})s "
                f"payload={lat['payload_kb']:.0f}KB ===",
                flush=True,
            )

            def _invoke_actor():
                if accepts_effort:
                    return actor.complete(messages, TOOLS, effort=turn_effort)
                return actor.complete(messages, TOOLS)

            reply, actor_s = call_with_heartbeat(
                _invoke_actor,
                label=f"Turn {turn} {MODEL} ({turn_effort})",
                interval=5.0,
            )
            lat["actor_codex_s"] = round(actor_s, 3)
            usage = reply.get("usage") or {}
            pt = usage.get("prompt_tokens")
            ct = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            ot = usage.get("completion_tokens")
            rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            print(
                f"  [Actor done in {actor_s:.2f}s] tokens: prompt={pt} (cached={ct}), "
                f"out={ot} (reasoning={rt})",
                flush=True,
            )

            choice = reply["choices"][0]["message"]
            messages.append(choice)
            if choice.get("content"):
                print(f"  [Actor text] {choice['content']}", flush=True)

            tool_calls = choice.get("tool_calls") or []
            if not tool_calls:
                print("  [Actor] No tool calls returned; stopping.", flush=True)
                if pending_async_transit is not None:
                    robot.wait_in_flight()
                    pending_async_transit = None
                break

            # 5. Reconcile any in-flight async transit before executing new tool calls
            speculative_discarded = False
            discard_reason = ""
            if pending_async_transit is not None:
                only_give_up = all(c["function"]["name"] == "give_up" for c in tool_calls)
                first_call_args = (
                    json.loads(tool_calls[0]["function"]["arguments"])
                    if tool_calls[0]["function"]["name"] == "move_eef"
                    else {}
                )
                wants_preempt = str(first_call_args.get("commit_mode") or "append").lower() == "preempt_now"
                overlap_elapsed = time.monotonic() - pending_async_transit["launch_ts"]
                if (wants_preempt or only_give_up) and robot._control is not None:
                    robot._control.preempt()
                in_flight_res = robot.wait_in_flight()
                prev_motion_s = float((in_flight_res or {}).get("motion_s", 0.0))
                lat["overlapped_hidden_s"] = round(min(prev_motion_s, overlap_elapsed), 3)

                if not only_give_up and in_flight_res is not None:
                    if in_flight_res.get("mode") == "aborted":
                        speculative_discarded = True
                        discard_reason = f"in_flight_aborted:{in_flight_res.get('reason')}"
                        print(f"  [Commit Guard] Discarding speculative plan ({discard_reason}); forcing fresh obs.", flush=True)
                    elif not wants_preempt:
                        ok_commit, reason = robot.check_commit_guard(
                            pending_async_transit["expected_arrival_xyz"],
                            pending_async_transit["expected_holding_object"],
                            live_state=in_flight_res.get("measured_after"),
                        )
                        if not ok_commit:
                            speculative_discarded = True
                            discard_reason = reason
                            print(f"  [Commit Guard] Discarding speculative plan ({discard_reason}); forcing fresh obs.", flush=True)
                pending_async_transit = None

            # 6. Execute 1..4 ordered 6D tool_calls (single per-turn log entry -> fixes double-count bug)
            stop = False
            exec_t0 = time.monotonic()
            turn_calls_log: list[dict[str, Any]] = []
            turn_results_log: list[dict[str, Any]] = []
            max_wpts = 4 if tier >= 3 else 1
            model_requested_depth = False
            turn_had_contact = False
            turn_needs_recovery = False

            if speculative_discarded:
                lat["speculative_discarded"] = True
                turn_needs_recovery = True
                live_after = robot.read_state()
                for call in tool_calls:
                    fn = call["function"]["name"]
                    call_args = json.loads(call["function"]["arguments"])
                    res = {
                        "mode": "discarded_speculative",
                        "reason": discard_reason,
                        "measured_after": live_after,
                    }
                    turn_calls_log.append({"name": fn, "args": call_args})
                    turn_results_log.append(res)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(res)})
            else:
                move_count = 0
                for idx, call in enumerate(tool_calls):
                    fn = call["function"]["name"]
                    call_args = json.loads(call["function"]["arguments"])
                    is_last_call = (idx == len(tool_calls) - 1)
                    print(f"  [Tool call {idx+1}/{len(tool_calls)}] {fn}({json.dumps(call_args)})", flush=True)

                    if fn == "give_up":
                        result = {"status": "stopped", **call_args}
                        stop = True
                    elif fn == "move_eef":
                        move_count += 1
                        if move_count > max_wpts:
                            result = {
                                "mode": "skipped",
                                "reason": f"exceeded_max_waypoints:{max_wpts}",
                            }
                        else:
                            target_xyz, target_rpy, gripper_pct, meta = parse_move_eef_args(call_args)
                            if meta["need_depth"]:
                                model_requested_depth = True
                            if meta["phase"] == "contact" or target_xyz[2] < 0.05 or gripper_pct is not None:
                                turn_had_contact = True

                            wp, rejected = robot.plan_waypoint(
                                target_xyz,
                                target_rpy,
                                gripper_pct,
                                phase=meta["phase"],
                                max_ticks=meta["max_ticks"],
                                dwell_ms=meta["dwell_ms"],
                            )
                            if rejected is not None:
                                result = rejected
                                lat["ik_s"] = round(lat["ik_s"] + float(rejected.get("ik_s", 0.0)), 4)
                                turn_needs_recovery = True
                            else:
                                assert wp is not None
                                lat["ik_s"] = round(lat["ik_s"] + wp.ik_s, 4)
                                can_launch_async = (
                                    allow_transit_overlap
                                    and is_last_call
                                    and (turn < int(args.max_turns))
                                    and wp.can_overlap_transit
                                    and (not turn_needs_recovery)
                                )
                                if can_launch_async:
                                    # Velocity-gated sharp capture at transit launch BEFORE arm moves
                                    st_cap = robot.read_state()
                                    fr_cap = robot.capture_post_settle()
                                    exp_hold = (
                                        robot.last_gripper_cmd_pct <= 15.0
                                        and float(st_cap.get("gripper_measured_pct", 0.0)) >= 5.0
                                    )
                                    _, inf = robot.submit_async_transit(wp, expected_holding_object=exp_hold)
                                    pending_async_transit = {
                                        "launch_ts": time.monotonic(),
                                        "state_at_capture": st_cap,
                                        "frames_at_capture": fr_cap,
                                        "expected_arrival_xyz": list(inf.predicted_arrival_xyz),
                                        "expected_holding_object": exp_hold,
                                        "in_flight_context": {
                                            "chunk_id": inf.chunk_id,
                                            "phase": inf.phase,
                                            "predicted_arrival_eef_xyz_m": inf.predicted_arrival_xyz,
                                            "predicted_arrival_eef_rpy_rad": inf.predicted_arrival_rpy,
                                            "eta_remaining_s": inf.eta_remaining_s,
                                            "can_preempt": True,
                                        },
                                    }
                                    result = {
                                        "mode": "dispatched_async_transit",
                                        "safe_target_xyz_m": [round(float(v), 4) for v in wp.safe_target_xyz],
                                        "predicted_end_xyz_m": inf.predicted_arrival_xyz,
                                        "ticks_planned": wp.exec_ticks,
                                        "eta_s": inf.eta_remaining_s,
                                        "ik_pos_err_mm": round(wp.ik_pos_err_m * 1000.0, 2),
                                    }
                                else:
                                    assert robot._control is not None
                                    result = robot._control.execute_planned_sync(wp)
                                    lat["motion_s"] = round(lat["motion_s"] + float(result.get("motion_s", 0.0)), 4)
                                    lat["gripper_s"] = round(lat["gripper_s"] + float(result.get("gripper_s", 0.0)), 4)
                                    if result.get("mode") in ("aborted", "rejected"):
                                        turn_needs_recovery = True
                                    elif float(result.get("arrival_err_mm", 0.0)) > 25.0:
                                        turn_needs_recovery = True
                                    m_after = result.get("measured_after") or {}
                                    if (
                                        gripper_pct is not None
                                        and gripper_pct <= 15.0
                                        and float(m_after.get("gripper_measured_pct", 100.0)) < 3.0
                                    ):
                                        turn_needs_recovery = True
                    else:
                        result = {"error": f"Unknown tool {fn}"}

                    turn_calls_log.append({"name": fn, "args": call_args})
                    turn_results_log.append(result)
                    print(f"  [Tool result] {json.dumps(result)}", flush=True)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})

                    if result.get("mode") in ("rejected", "aborted") and not is_last_call:
                        for rem_call in tool_calls[idx + 1:]:
                            rem_fn = rem_call["function"]["name"]
                            rem_args = json.loads(rem_call["function"]["arguments"])
                            skip_res = {
                                "mode": "skipped",
                                "reason": f"prior_waypoint_{result.get('mode')}:{result.get('reason', '')}",
                            }
                            turn_calls_log.append({"name": rem_fn, "args": rem_args})
                            turn_results_log.append(skip_res)
                            messages.append({"role": "tool", "tool_call_id": rem_call["id"], "content": json.dumps(skip_res)})
                        break

                lat["num_waypoints"] = move_count

            lat["robot_exec_s"] = round(time.monotonic() - exec_t0, 3)
            lat["turn_total_s"] = round(time.monotonic() - turn_t0, 3)
            all_turn_latencies.append(dict(lat))

            prev_was_contact = turn_had_contact
            needs_recovery = turn_needs_recovery

            print(
                f"  [Breakdown Turn {turn}] total={lat['turn_total_s']:.2f}s | "
                f"actor={lat['actor_codex_s']:.2f}s ({100.0 * lat['actor_codex_s'] / max(lat['turn_total_s'], 1e-6):.1f}%) | "
                f"depth={lat['depth_cam_head_s'] + lat['depth_cam_wrist_s']:.2f}s (preramp={lat['gpu_preramp_s']:.2f}s) | "
                f"exec={lat['robot_exec_s']:.2f}s (ik={lat['ik_s']*1000:.0f}ms mot={lat['motion_s']:.2f}s grip={lat['gripper_s']:.2f}s) | "
                f"hidden={lat['overlapped_hidden_s']:.2f}s | cam+read={lat['capture_cams_s'] + lat['read_state_s']:.3f}s",
                flush=True,
            )

            last_call_rec = turn_calls_log[-1] if turn_calls_log else {"name": None, "args": {}}
            last_res_rec = turn_results_log[-1] if turn_results_log else {}
            turn_log_payload = {
                "turn": turn,
                "call": last_call_rec["name"],
                "args": last_call_rec["args"],
                "result": last_res_rec,
                "calls": turn_calls_log,
                "results": turn_results_log,
                "usage": usage,
                "latency": dict(lat),
            }
            log_pool.submit(_async_save_json, turn_log_payload, run_dir / f"turn_{turn:02d}_log.json")

            if stop:
                break
    finally:
        if pending_async_transit is not None:
            try:
                robot.wait_in_flight()
            except Exception:
                pass
        cpu_pool.shutdown(wait=True)
        log_pool.shutdown(wait=True)

    summary: dict[str, Any] = {
        "pipeline_tier": tier,
        "depth_mode": depth_mode,
        "grid_overlay": use_grid,
        "transit_overlap": allow_transit_overlap,
        "startup": startup or {},
        "turns": all_turn_latencies,
    }
    if all_turn_latencies:
        keys = (
            "turn_total_s",
            "actor_codex_s",
            "gpu_preramp_s",
            "depth_cam_head_s",
            "depth_cam_wrist_s",
            "ik_s",
            "motion_s",
            "gripper_s",
            "robot_exec_s",
            "overlapped_hidden_s",
            "capture_cams_s",
            "read_state_s",
            "encode_obs_s",
        )
        summary["avg_s"] = {k: round(float(np.mean([t[k] for t in all_turn_latencies])), 3) for k in keys}
        summary["total_s"] = {
            "active_episode_s": round(sum(t["turn_total_s"] for t in all_turn_latencies), 3),
            "total_hidden_s": round(sum(t["overlapped_hidden_s"] for t in all_turn_latencies), 3),
            "num_turns": len(all_turn_latencies),
            "total_waypoints": sum(t["num_waypoints"] for t in all_turn_latencies),
        }
        print("\n=== LATENCY SUMMARY (avg across turns) ===", flush=True)
        for k, v in summary["avg_s"].items():
            print(f"  {k:22s}: {v:6.3f}s", flush=True)
    (run_dir / "latency_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run JustRUA on real SO-101 arm with tiered latency pipelining")
    parser.add_argument("--task", required=True, help="Natural language task instruction")
    parser.add_argument("--config", default=str(SO101_DIR / "config.yaml"))
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--execute", action="store_true", help="Enable torque and move real motors (default: dry-run)")
    parser.add_argument("--device", default=os.environ.get("JUSTRUA_DEPTHPRO_DEVICE", "cuda:0"))
    parser.add_argument("--img-format", choices=("JPEG", "PNG"), default="JPEG", help="RGB upload format (default JPEG)")
    parser.add_argument("--pipeline-tier", type=int, choices=(1, 2, 3), default=3, help="Pipeline tier (1=zero-semantic, 2=+grid/jpeg/ondemand/effort, 3=+multi-wpt+transit-overlap)")
    parser.add_argument("--depth-mode", choices=("all", "head", "on_demand"), default=None, help="DepthPro views policy (default: all for tier1, on_demand for tier2/3)")
    parser.add_argument("--skip-depth-verify", action=argparse.BooleanOptionalAction, default=None, help="Skip 1.8 GB SHA-256 checkpoint check on startup (default: False in tier1, True in tier2/3)")
    parser.add_argument("--no-grid-overlay", action="store_true", help="Disable calibrated 5cm metric grid overlay on cam_head RGB")
    parser.add_argument("--no-transit-overlap", action="store_true", help="Disable Stage B double-buffered transit overlap in tier 3")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    depth_mode = args.depth_mode or ("all" if args.pipeline_tier <= 1 else "on_demand")
    skip_verify = (args.pipeline_tier >= 2) if args.skip_depth_verify is None else bool(args.skip_depth_verify)
    args.depth_mode = depth_mode
    args.skip_depth_verify = skip_verify

    run_dir = SO101_DIR / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[JustRUA-SO101] mode={'EXECUTE' if args.execute else 'DRY-RUN'} | "
        f"tier={args.pipeline_tier} depth={depth_mode} skip_verify={skip_verify} | "
        f"model={MODEL} effort={EFFORT} | img={args.img_format} | run_dir={run_dir}",
        flush=True,
    )

    sys_prompt = build_system_prompt(args.pipeline_tier, args.task, include_static_context=(args.pipeline_tier >= 2))
    startup: dict[str, Any] = {}
    t_start_all = time.monotonic()

    robot = None
    depth_model = None
    try:
        with CodingClient() as actor:
            # 3-thread parallel startup:
            # (1) CodingClient.warmup(..., background=True) [Codex app-server + bwrap verify]
            # (2) SO101RealRobot init [serial bus + V4L2 camera ring buffers]
            # (3) DepthPro load on main CUDA thread
            t_codex = time.monotonic()
            warmup_fn = getattr(actor, "warmup", None)
            if callable(warmup_fn):
                try:
                    warmup_fn(system_message=sys_prompt, tools=TOOLS, background=True)
                    startup["codex_warmup_dispatched"] = True
                except TypeError:
                    startup["codex_warmup_dispatched"] = False
            else:
                startup["codex_warmup_dispatched"] = False
            startup["codex_init_s"] = round(time.monotonic() - t_codex, 3)

            def _init_robot():
                tr = time.monotonic()
                r = SO101RealRobot(args.config, execute=args.execute)
                startup["robot_and_cams_s"] = round(time.monotonic() - tr, 3)
                return r

            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="so101-hw-init") as init_pool:
                robot_fut = init_pool.submit(_init_robot)
                td = time.monotonic()
                try:
                    depth_model = DepthPro(
                        os.environ["JUSTRUA_DEPTHPRO_CHECKPOINT"],
                        args.device,
                        verify=(not skip_verify),
                    )
                except TypeError:
                    depth_model = DepthPro(os.environ["JUSTRUA_DEPTHPRO_CHECKPOINT"], args.device)
                startup["depthpro_load_s"] = round(time.monotonic() - td, 3)
                robot = robot_fut.result()

            startup["startup_wall_s"] = round(time.monotonic() - t_start_all, 3)
            print(
                f"[Init] Parallel startup done in {startup['startup_wall_s']:.2f}s "
                f"(robot+cams={startup['robot_and_cams_s']:.2f}s, depthpro={startup['depthpro_load_s']:.2f}s, "
                f"codex_bg_warmup={startup['codex_warmup_dispatched']})",
                flush=True,
            )

            run_episode(
                robot,
                depth_model,
                actor,
                args,
                run_dir,
                startup=startup,
                system_prompt=sys_prompt,
            )
    finally:
        if depth_model is not None:
            depth_model.close()
        if robot is not None:
            robot.close()
        print(f"[JustRUA-SO101] Finished cleanly. Logs & latency_summary.json saved to {run_dir}", flush=True)


if __name__ == "__main__":
    main()
