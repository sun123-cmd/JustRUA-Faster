# JustRUA-Faster for Real SO-101 (`real_so101/`)

Standalone real-robot adapter running **JustRUA** (GPT-6 Codex agent + Depth Pro) on a single-arm **Seeed Studio SO-101** follower arm (5-DoF + gripper, Feetech STS3215 servos) with overhead (`cam_head`) and wrist (`cam_wrist`) USB cameras. **No Isaac Sim or RoboDojo installation is required.**

---

## Hardware Setup

1. **Robot Arm**: Seeed Studio SO-101 Follower (6× Feetech STS3215 servos at 1M baud, 12V supply).
   - Bind via persistent serial path: `ls -l /dev/serial/by-id/` and set `robot.port` in `config.yaml`.
2. **Cameras**: Two USB UVC cameras (`640×480` MJPG):
   - `cam_head`: Fixed overhead camera viewing the full workspace.
   - `cam_wrist`: Wrist-mounted camera above the gripper.
   - **Tip**: If both USB cameras report identical serial numbers, bind them via `/dev/v4l/by-path/...` in `config.yaml` so port assignments never swap across reboots.
3. **Compute Host** (tested on **Jetson AGX Orin**, ARM64):
   - Optional but recommended before running on Jetson Orin:
     ```bash
     sudo jetson_clocks
     ```
     This locks GPU frequency at `1300.5 MHz` and eliminates the `~209 ms/turn` DVFS idle ramp penalty after each GPT API wait. If running without `sudo jetson_clocks`, set `pipeline.gpu_preramp_max_ms: 0` in `config.yaml`.

---

## Installation

```bash
# Python environment with PyTorch (CUDA), LeRobot (Feetech SDK), OpenCV, SciPy, PyYAML
pip install feetech-servo-sdk lerobot opencv-python pillow pyyaml scipy numpy
pip install 'transformers==4.57.6' safetensors

# Download Apple Depth Pro checkpoint (pinned revision)
export JUSTRUA_DEPTHPRO_CHECKPOINT="$HOME/.local/share/justrua/depthpro"
python3 -m policy.JustRUA.download_checkpoint "$JUSTRUA_DEPTHPRO_CHECKPOINT"

# Install Codex CLI 0.153.4 (native coding sandbox) and isolated coding venv
npm install --prefix "$HOME/.local/share/justrua/tools" @openai/codex@0.153.4
export JUSTRUA_CODEX="$(dirname "$(find "$HOME/.local/share/justrua/tools/node_modules" -type f -name codex-code-mode-host -print -quit)")/codex"

python3 -m venv "$HOME/.local/share/justrua/coding-env"
export JUSTRUA_PYTHON="$HOME/.local/share/justrua/coding-env/bin/python"
"$JUSTRUA_PYTHON" -m pip install numpy Pillow

# Default model & reasoning effort (sign in with Codex CLI first)
export JUSTRUA_MODEL=gpt-6-astra
export JUSTRUA_EFFORT=medium

# Verify Linux bwrap sandbox & environment (starts zero model turns)
python3 -m policy.JustRUA.actor.preflight
```

---

## Calibration

### 1. Joint Calibration (`calibrate_so101.py`)

Matches the official URDF (`assets/so101_new_calib.urdf`), where zero pose `q = [0, 0, 0, 0, 0]` is an **inverted-L (`Γ`)**: upper arm vertical (`+Z`), forearm + wrist + gripper horizontal forward (`+X`, TCP ≈ `[0.3914, 0, 0.2265] m`).

```bash
python3 real_so101/calibrate_so101.py
```

Follow the 3 interactive prompts (torque is disabled):
1. Pose the arm into the inverted-L zero pose and press Enter.
2. Move each arm joint in the prompted direction to auto-detect servo sign polarity.
3. Sweep all 6 joints (including `wrist_roll` and full gripper open/close) to record `[range_min, range_max]`.

Saved to `real_so101/calibration/so101_follower.json` (git-ignored). **`--execute` refuses to enable torque without this calibration file.**

### 2. Overhead Camera Hand-Eye Calibration (`calibrate_camera.py`)

Captures 6 tip-to-pixel samples (4 points lightly touching the desk corners to measure `table_z_m` + 2 elevated points for Z constraint):

```bash
python3 real_so101/calibrate_camera.py
```

Solve `cv2.solvePnP` from the recorded 3D FK points and clicked 2D tip pixels, then update `cameras.cam_head.extrinsics_base_T_cam` and `table_z_m` in `config.yaml`.

---

## Running JustRUA on SO-101

```bash
# 0. Return smoothly to safe resting pose & disable torque
python3 real_so101/home.py

# 1. Mandatory dry-run sanity check (torque OFF by default)
python3 -u real_so101/run_justrua_so101.py \
  --task "Pick up the white candy on the blue mat and drop it into the metal cup." \
  --pipeline-tier 3 --max-turns 3

# 2. Live physical execution (Tier 3 full pipeline)
python3 -u real_so101/run_justrua_so101.py \
  --task "Pick up the white candy on the blue mat and drop it into the metal cup." \
  --pipeline-tier 3 --max-turns 15 --execute
```

### Pipeline Tiers & CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--pipeline-tier {1,2,3}` | `3` | **Tier 1**: zero-semantic engineering optimizations (parallel startup, BG camera ring buffer, `GroupSyncRead` + `sync_write`, async logger, 50 Hz closed-loop gripper, fast warm-start IK, all 4 safety gates). **Tier 2**: + 5 cm calibrated metric grid & Turn-1 `(u,v)→(x,y)` table (skips sandbox RTT), cache-safe Turn-0 prompt, JPEG q80 on-demand `cam_head` depth, dynamic `effort` (`low` transit / `medium` contact). **Tier 3**: + 1–4 ordered full-6D `move_eef` waypoints per turn + double-buffered `transit` execution–inference overlap with Contact Barrier. |
| `--depth-mode {all,head,on_demand}` | `all` (T1) / `on_demand` (T2/T3) | Controls whether Depth Pro runs on both cameras, `cam_head` only, or on-demand (Turn 1, failed grasp / arrival error > 25 mm, or `need_depth=true`). |
| `--skip-depth-verify` / `--no-skip-depth-verify` | `False` (T1) / `True` (T2/T3) | Skip 1.8 GB SHA-256 checkpoint verification at startup (`-6.9s` on Orin). |
| `--no-grid-overlay` | `False` | Disable the 5 cm base-frame metric grid overlay on `cam_head` RGB. |
| `--no-transit-overlap` | `False` | Keep multi-waypoint 6D in Tier 3 while disabling async execution–inference overlap. |
| `--execute` | `False` | Enable servo torque and physically move the arm (omit for `--dry-run`). |

Logs and per-stage timing summaries (`latency_summary.json`) are saved under `real_so101/runs/<timestamp>/`.

---

## Hardware Safety Architecture

1. **Gate 1 — Z-Aware IK Error Rejection (`robot.py`, `kinematics.py`)**: Hard-rejects any waypoint with `pos_err > 5.0 mm`, or `ori_err > 15.0°` when `z < 0.10 m` (`45.0°` allowed for `z >= 0.10 m` free-space moves where the 5-DoF `wrist_flex` reaches its `+95°` mechanical stop). Returns structured repair JSON to GPT.
2. **Gate 2 — Full-Tick FK Table-Collision Guard (`robot.py`, `kinematics.py`)**: Evaluates `fast_fk_xyz_batch()` (`0.23 ms` for 60 ticks) on every interpolated tick before tick 1 is sent. Enforces `fk_z >= min_z_table_m + gravity_sag_margin_m` and calibrated joint limits; inserts an elevated `safe_transit_z_m` via-point on transit arcs or hard-rejects unsafe contact trajectories.
3. **Gate 3 — Bus Voltage, Tracking & Gripper Overload Watchdogs (`robot.py`)**:
   - Single-owner `RobotControlThread` exclusively owns `FeetechMotorsBus` (preventing concurrent serial bus corruption).
   - Contiguous 11-byte `GroupSyncRead(addr=56, len=11)` with exact STS3215 sign-magnitude decoding (bit 15 for `Present_Position`/`Present_Velocity`, bit 10 for `Present_Load`) and hardware `Status` bit 5 (`0x20`) overload monitoring.
   - Aborts and holds measured position (never drops arm torque) on `bus_voltage < 10.5 V`, arm overload, or tracking error `> 15°`.
   - 50 Hz closed-loop gripper convergence + contact stall backoff (`|load| >= 350`), and overload-safe recovery (`Goal_Position` backoff *before* `Torque_Enable=0→1` on `id_=6` only).
4. **Gate 4 — Contact Barrier & Commit Guard (`robot.py`, `run_justrua_so101.py`)**:
   - Never overlaps inference across `z < 0.05 m` or gripper actuation.
   - Velocity-gated capture (`max_vel < 10°/s`, post-settle `+40 ms`) avoids wrist motion blur.
   - Verifies `< 20 mm` arrival drift and grasp retention before committing overlapped plans; smoothly ramps (`<= 5°/tick`) from live `q_measured` on preemption.

---

## Offline Unit & Safety Test Suite

Run all 22 offline tests (mock STS3215 bus, fault injection, sign-magnitude bit 10/15, overload recovery, mid-arc FK collision rejection, Contact Barrier, multi-waypoint 6D dry-run) with zero hardware attached:

```bash
python3 -m unittest discover -s real_so101/tests -v
```
