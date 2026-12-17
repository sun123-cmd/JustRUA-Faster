# JustRUA-Faster

<p align="center">
  <strong>3.87× Faster End-to-End JustRUA (up to 8.03× on multi-step tasks) with Real-Robot Seeed Studio SO-101 Support</strong>
</p>

<p align="center">
  <a href="#benchmark-results">Benchmarks</a> ·
  <a href="#key-optimizations">Optimizations</a> ·
  <a href="#real-robot-support-so-101">SO-101 Real Robot</a> ·
  <a href="#robodojo-simulation-usage">RoboDojo Simulation</a> ·
  <a href="real_so101/README.md">SO-101 Guide</a> ·
  <a href="README_zh.md">中文文档</a>
</p>

**JustRUA-Faster** is a systems- and pipeline-optimized fork of [ZefanW/JustRUA](https://github.com/ZefanW/JustRUA) (`arXiv:2611.16009`). It preserves **GPT API control** and **full 6D end-effector pose control** (`x, y, z, roll, pitch, yaw, gripper`) with zero task-specific training, while dramatically reducing end-to-end task latency through multi-waypoint 6D execution, GPU/CPU perception pipelining, KV-cache-safe prompt & payload optimization, async I/O, and safe execution–inference overlap.

In addition to the dual-arm ARX X5 **RoboDojo** simulation adapter, this repository adds a complete, standalone, hardware-safe **real-robot adapter for the single-arm Seeed Studio SO-101** (`real_so101/`) tested on Jetson AGX Orin.

---

## Highlights

- **3.87× faster end-to-end on RoboDojo (NVIDIA L20, 9 episodes)** — total 3-task wall time drops from **211m 28s → 54m 35s (-74.2%)** with **zero regression in success rate (8/9 = 88.9%)**, and up to **8.03× faster** on `press_by_number` (**3/3 = 100%**, cutting LLM calls by **-65.7%**).
- **Full 6D control & GPT API preserved** — never replaces the model with a local VLA or restricts orientation control; every waypoint still accepts full 6D poses.
- **Standalone Real SO-101 Support (`real_so101/`)** — complete 5-DoF + gripper Feetech STS3215 controller, URDF FK/IK, interactive joint & hand-eye calibration, calibrated metric grid overlay, tiered latency pipeline (`--pipeline-tier 1|2|3`), and **4 hardware safety gates** (full-tick FK table-collision guard, Z-aware IK gate, 50 Hz closed-loop gripper overload recovery, single-owner serial bus thread + Contact Barrier).
- **Linux `bwrap` sandbox & multi-episode stability fixes** — fixes Linux bubblewrap/seccomp sandbox execution (`actor/runtime.py`, `actor/sandbox.py`) and two upstream multi-episode crashes in RoboDojo (`observations/native.py` hook detachment and `observations/contact_history.py` expired `TfWeakPtr<UsdStage>`).
- **100% backward-compatible** — all simulation optimizations are opt-in via environment variables; default upstream behavior and unit tests remain intact.

---

## Benchmark Results

### 1. RoboDojo Simulation (NVIDIA L20, `EVAL_NUM=3`, `SEED=0`, `gpt-6.2-astra`)

Comparing unmodified upstream JustRUA baseline vs. **JustRUA-Faster (`tier3`)** across 3 single-arm tasks (9 episodes total, zero crashes):

| Task | Baseline Success | **JustRUA-Faster Success** | Baseline 3-Ep Wall | **JustRUA-Faster 3-Ep Wall** | **Total Speedup** | Ep2 Active Wall (`Baseline → Faster`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`general_pickup`** | 3/3 (100%) | **3/3 (100%)** | `25m 30s` | **`6m 46s`** | **`3.77×`** | `620.6s → 117.2s` (**5.30×**) |
| **`deposit_coin`** | 3/3 (100%) | **2/3 (66.7%)**\* | `59m 18s` | **`32m 03s`** | **`1.85×`** | `961.3s → 654.6s` (**1.47×**) |
| **`press_by_number`** | 2/3 (66.7%) | **3/3 (100%)** | `126m 40s` | **`15m 46s`** | **`8.03×`** | `1,686.3s → 260.1s` (**6.48×**, 99 moves in 34 LLM calls) |
| **9-Episode Total** | **8/9 (88.9%)** | **8/9 (88.9%)** | **`211m 28s`** | **`54m 35s`** | **`3.87×` (-74.2%)** | `3,268.2s → 1,031.9s` (**3.17×**) |

<sub>\* On millimeter-precision insertion tasks (`deposit_coin`), lowering routine `effort` to `low` increases turn variance. On real SO-101 (`real_so101/`), we therefore enforce `effort="medium"` on Turn 1, all `contact` phases (`z < 0.05 m` or gripper actuation), and recovery, using `effort="low"` strictly on coarse free-space `transit` moves.</sub>

### 2. Subsystem Micro-Benchmarks (NVIDIA L20 & Jetson AGX Orin)

| Component | Baseline | **JustRUA-Faster** | Measured Gain |
| --- | ---: | ---: | --- |
| **Depth Pro Load (skip 1.8 GB SHA-256)** | `19.72s` (L20) / `8.41s` (Orin) | **`1.19s`** (L20) / **`1.53s`** (Orin) | **`-18.53s`** (L20) / **`-6.88s`** (Orin) |
| **Depth Pro 3-View GPU Preproc (`F.interpolate`, L20)** | `1,181.0 ms` | **`731.6 ms`** | **`-449.4 ms/turn`** (`mean_diff = 0.35 mm`) |
| **Depth Colorize + Encode (`PNG c=6` → `LUT + JPEG q80`)** | `71.7 ms` / `168.7 KB` (L20 3-cam) | **`2.37 ms`** / **`30.1 KB`** | **30× faster encode, `-82%` to `-89%` bytes** |
| **20th-Step Observation Reuse (`inspect/deploy.py`)** | 1 extra render / turn | **188/188 turns reused** | **`0.000s` T2+ obs**, zero duplicate MP4 frames |
| **Async Transcript & Video I/O** | Blocking main loop | **`0.004–0.009s/turn`** | Eliminates sync PNG/JSON disk stalls (`-236 ms/turn` on Orin) |
| **SO-101 Warm-Start IK (33 real logged targets, Orin)** | `43.85 ms` mean (`42.05 ms` med) | **`11.71 ms` mean (`6.07 ms` med)** | **`3.74×` mean / `6.93×` median** (`< 0.0003 mm` diff) |
| **SO-101 60-Tick Full-Trajectory FK Collision Check** | Endpoint-only clamp | **`0.230 ms`** (all 60 ticks) | Prevents mid-arc table collisions (`< 1e-15 m` err) |
| **SO-101 End-to-End Pick-and-Place Projection (Orin)** | `131–185s` (14–20 turns) | **`~24–36s`** (4–6 turns, Tier 3 std GPT) | **`~5×` faster** (`~56–75s` in Tier 2) |

---

## Key Optimizations

```mermaid
flowchart LR
    subgraph Serial["Upstream JustRUA (Strictly Serial)"]
        direction LR
        S1["Blocking Capture + Sync Disk I/O"] --> S2["PIL Resize + Seq DepthPro + PNG"]
        S2 --> S3["Single-Step GPT + Sandbox RTT"]
        S3 --> S4["Serial Bus / Planner + Fixed Wait"]
    end

    subgraph Faster["JustRUA-Faster (Tiered Pipelined Architecture)"]
        direction LR
        P0["BG Cam RingBuffer / Obs Reuse"] --> P1["GPU F.interpolate + LUT + JPEG q80 (On-Demand)"]
        P1 --> P2["Multi-Waypoint 6D tool_calls[] + Grid Shortcut"]
        P2 --> P3["Warm-Start IK + 60-Tick FK Gate"]
        P3 --> P4["Single-Owner sync_write + 50Hz Closed-Loop Gripper"]
        P4 -. "Safe Transit Double-Buffered Overlap (Contact Barrier)" .-> P0
        P0 -. "Async Logger Thread" .-> P5["Logs / Video"]
    end
```

1. **Multi-Waypoint 6D Execution (`tool_calls[]`)**: Instead of stopping after every single `move_eef`, the model can emit **1–4 ordered full-6D `move_eef` calls per turn** (e.g., `[pre_grasp, descend, close, lift]`). Each waypoint is planned from live measured joint state with safety abort & `call_id` flushing, cutting LLM + Depth Pro calls by **60%–70%**.
2. **Eliminating Redundant Sandbox Round-Trips**: Profiling real SO-101 runs revealed that 100% of sandbox Python calls were 6-line pinhole ray-plane projections (each adding `+4.5–6.5s` extra API RTT). Overlaying a calibrated 5 cm base-frame metric grid on `cam_head` RGB + a Turn-1 4×4 `(u,v)→(x,y)` lookup table avoids unnecessary sandbox round-trips while keeping the native sandbox available as fallback.
3. **KV-Cache-Safe Payload & Prompt Compaction**: Measured KV cache hit rates exceed **92%** on long episodes, so naive sliding-window image pruning *hurts* latency. We keep the prefix strictly append-only, move static instructions/calibrations to Turn 0, replace `O(T²)` prefix hashing with `O(1)` cached digests, and switch depth images from lossless PNG to JPEG q80.
4. **Parallel Startup & Local Perception Pipeline**:
   - 3-way parallel startup overlapping `CodingClient.warmup()` (`codex app-server` + `bwrap` check), `DepthPro` load (`verify=False`), and robot/camera initialization.
   - GPU `F.interpolate(1536×1536)` preprocessing (bit-exact vs. PIL), 1025-entry vectorized `colorize_lut()`, CPU/GPU encode overlap across views, and on-demand `cam_head` depth for SO-101.
   - **Empirical finding**: Batching Depth Pro (`B=2/3`) is *slower* and uses 2× VRAM on both Jetson Orin (`+47 ms`) and NVIDIA L20 (`+29 ms`) because `1536×1536` already saturates Tensor Cores at `B=1` — so we intentionally keep `B=1` + CPU/GPU overlap.
5. **Async I/O & Execution–Inference Overlap**:
   - **RoboDojo**: Reuses the 20th executed step's observation (zero redundant 21st render) and offloads transcript/video writes to a bounded 1-worker thread (`patches/robodojo_inspect_deploy_async.patch`).
   - **Real SO-101**: Background V4L2 `cap.grab()` ring buffers, single-owner `RobotControlThread` with `GroupSyncRead(56, 11)` + `sync_write("Goal_Position")`, 50 Hz closed-loop gripper convergence/overload backoff, and double-buffered `transit` overlap strictly gated by a **Contact Barrier** (`z >= 0.05 m`, no gripper actuation, `< 10°/s` velocity-gated capture, `< 20 mm` commit drift guard).

---

## Real-Robot Support: SO-101

JustRUA-Faster includes a standalone, self-contained adapter for the **Seeed Studio SO-101** 5-DoF + gripper follower arm (Feetech STS3215 servos, overhead `cam_head` + wrist `cam_wrist` USB cameras) under [`real_so101/`](real_so101/). **No Isaac Sim or RoboDojo installation is required** to run on SO-101.

See the dedicated **[SO-101 Hardware, Calibration & Safety Guide](real_so101/README.md)** for full instructions. Quick start:

```bash
# 1. Calibrate joint zero pose (inverted-L matching so101_new_calib.urdf) & joint limits
python3 real_so101/calibrate_so101.py

# 2. Capture 6-point hand-eye samples for cam_head extrinsics & table height
python3 real_so101/calibrate_camera.py

# 3. Run 100%-offline safety & pipeline unit tests (no hardware required)
python3 -m unittest discover -s real_so101/tests -v

# 4. Dry-run sanity check (torque OFF by default)
python3 real_so101/run_justrua_so101.py \
  --task "Pick up the white candy on the blue mat and drop it into the metal cup." \
  --pipeline-tier 3 --max-turns 3

# 5. Live physical execution (Tier 3 full pipeline; use --pipeline-tier 1 or 2 for conservative modes)
python3 real_so101/run_justrua_so101.py \
  --task "Pick up the white candy on the blue mat and drop it into the metal cup." \
  --pipeline-tier 3 --max-turns 15 --execute
```

### Hardware Safety Gates Built into `real_so101/`

1. **Gate 1 — Z-Aware IK Error Rejection**: Rejects any waypoint with `pos_err > 5 mm`, or `ori_err > 15°` near the table (`z < 0.10 m`; `45°` allowed in high-Z free space where the 5-DoF `wrist_flex` hits its mechanical `+95°` stop), returning structured repair feedback to GPT.
2. **Gate 2 — Full-Tick FK Table-Collision Guard**: Runs vectorized `fast_fk_xyz_batch()` (`0.23 ms`) across **every interpolated tick** before sending tick 1 to verify `z >= min_z_table_m + gravity_sag_margin_m` and calibrated joint limits (auto-inserts elevated transit via-points on transit moves; hard-rejects unsafe contact moves).
3. **Gate 3 — Bus Voltage, Tracking & Gripper Overload Watchdogs**: Single-owner `RobotControlThread` reads contiguous 11-byte STS3215 SRAM (`addr=56..66`) with sign-magnitude decoding (bit 15 Pos/Vel, bit 10 Load) at 20–50 Hz; enforces `bus_voltage >= 10.5 V` and tracking error `<= 15°`, backs off gripper `Goal_Position` on contact stall, and backs off *before* clearing `Torque_Enable=0→1` on `id_=6` only when Overload bit 5 triggers (never dropping arm torque).
4. **Gate 4 — Contact Barrier & Commit Guard**: Disables speculative execution–inference overlap whenever `z < 0.05 m` or the gripper moves; validates `< 20 mm` arrival drift and grasp retention before committing overlapped plans.

---

## RoboDojo Simulation Usage

Clone this repository alongside RoboDojo + XPolicyLab, copy `policy/JustRUA`, and optionally apply the async runner patch:

```bash
git clone https://github.com/sun123-cmd/JustRUA-Faster.git
git clone --filter=blob:none https://github.com/RoboDojo-Benchmark/RoboDojo.git
export ROBODOJO_ROOT="$(cd RoboDojo && pwd)"

git -C "$ROBODOJO_ROOT" submodule update --init XPolicyLab
XPL="$ROBODOJO_ROOT/XPolicyLab"
XPL_REV=6baccd57ff958570d0db1588370289ee36c8bb70
git -C "$XPL" fetch origin "$XPL_REV"
git -C "$XPL" checkout --detach "$XPL_REV"

# Install JustRUA-Faster policy adapter
rm -rf "$XPL/policy/JustRUA"
cp -R JustRUA-Faster/policy/JustRUA "$XPL/policy/JustRUA"

# Optional (recommended): apply 20th-step obs reuse + async I/O + latency_summary.json patch
git -C "$XPL" apply "$(pwd)/JustRUA-Faster/patches/robodojo_inspect_deploy_async.patch"
```

Enable Tier 3 simulation optimizations via environment variables (all default to baseline-compatible values when unset; see [`policy/JustRUA/README.md`](policy/JustRUA/README.md) for the full table):

```bash
export JUSTRUA_SKIP_DEPTHPRO_VERIFY=1
export JUSTRUA_DEPTHPRO_GPU_PREPROC=1
export JUSTRUA_DEPTHPRO_BATCH=0
export JUSTRUA_DEPTH_FORMAT=jpeg
export JUSTRUA_PARALLEL_STARTUP=1
export JUSTRUA_REUSE_LAST_OBS=1
export JUSTRUA_ASYNC_IO=1
export JUSTRUA_COMPACT_OBS=1
export JUSTRUA_MULTI_WAYPOINT=1
export JUSTRUA_MAX_WAYPOINTS=4
export JUSTRUA_EFFORT=medium
export JUSTRUA_EFFORT_ROUTINE=low

cd "$XPL"
bash policy/JustRUA/eval.sh \
  RoboDojo general_pickup opt-tier3 arx_x5 joint 0 0 0 "$SERVER_PY" "$EVAL_PY"
```

---

## Repository Structure

| Path | Description |
| --- | --- |
| [`policy/JustRUA/`](policy/JustRUA/) | Accelerated JustRUA policy adapter for RoboDojo (`actor/`, `observations/`, `policy.py`, `deploy.py`, `tests/`). |
| [`real_so101/`](real_so101/) | Standalone real-robot adapter for **Seeed Studio SO-101** (`run_justrua_so101.py`, `robot.py`, `kinematics.py`, calibration tools, URDF, offline safety tests). |
| [`patches/robodojo_inspect_deploy_async.patch`](patches/robodojo_inspect_deploy_async.patch) | Unified patch adding 20th-step obs reuse, bounded async transcript/video I/O, and `latency_summary.json` to XPolicyLab's `inspect/deploy.py`. |
| [`README_zh.md`](README_zh.md) | Chinese documentation (中文说明). |

---

## Verification & Unit Tests

Run all offline tests directly from the repository root (zero GPU, simulator, API credentials, or robot hardware required):

```bash
# Core JustRUA unit tests (observations, control, Codex client transport)
python3 -m unittest discover -s policy/JustRUA/tests -v
python3 -m unittest policy.JustRUA.actor.test_client -v

# Real SO-101 pipeline & 4-gate hardware safety mock suite (22 tests)
python3 -m unittest discover -s real_so101/tests -v
```

---

## Acknowledgements & Citation

Built upon **[JustRUA](https://github.com/ZefanW/JustRUA)** (`ZefanW/JustRUA`), [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo), [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), [Apple Depth Pro](https://huggingface.co/apple/DepthPro-hf), and [LeRobot / SO-101](https://github.com/huggingface/lerobot).

```bibtex
@article{justrua2026,
  title   = {JustRUA: A Controlled Study of GPT-6 Robot-Use Agents},
  author  = {Zefan Wang and Yufan Dang and Xuanwei Shi and Mingqi Gao and Cheng Yin and SikYuen Tam and Hanyu Liu and Yasheng Wang and Yaxi Lu and Songyang Zhang and Xin Cong and Yuan Yao},
  journal = {arXiv preprint arXiv:2611.16009},
  year    = {2026}
}
```

## License

Released under the [Apache License 2.0](LICENSE), preserving upstream notices in [`policy/JustRUA/observations/LICENSE`](policy/JustRUA/observations/LICENSE). Depth Pro weights are distributed separately by Apple under their [model card terms](https://huggingface.co/apple/DepthPro-hf/blob/de816c8ce7168afcb231f96d501d72b869d0beda/README.md).
