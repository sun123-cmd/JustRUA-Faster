# JustRUA-Faster Policy Adapter (`policy/JustRUA/`)

Optimized evaluation-only policy for the dual-arm ARX X5 in RoboDojo (and shared actor/depth core for [`real_so101/`](../../real_so101/)). A single persistent GPT-6 Astra conversation controls each episode with full 6D end-effector pose targets, predicted Depth Pro maps, measured robot readings, and an isolated local coding runtime.

Compared to upstream JustRUA, this adapter adds **backward-compatible, env-gated latency and pipelining optimizations** achieving **3.87× end-to-end speedup** (up to **8.03×** on `press_by_number`) at identical success rate (**8/9 = 88.9%**) on NVIDIA L20, plus Linux `bwrap`/`seccomp` sandbox fixes and multi-episode USD/hook stability fixes.

---

## What Changed vs. Upstream JustRUA

- **Perception (`observations/depth.py`, `observations/observer.py`)**:
  - Optional skip of 1.8 GB SHA-256 verification (`JUSTRUA_SKIP_DEPTHPRO_VERIFY=1`, `-18.5s` load on L20 / `-6.9s` on Orin).
  - GPU `F.interpolate(1536×1536)` preprocessing matching `DepthProImageProcessor` (`JUSTRUA_DEPTHPRO_GPU_PREPROC=1`, `-449 ms/turn` on L20, `mean_diff = 0.35 mm`).
  - Vectorized 1025-entry uint8 `colorize_lut()`, PNG `compress_level=1` default, opt-in JPEG q80 (`JUSTRUA_DEPTH_FORMAT=jpeg`, `-82%` upload bytes), and 1-worker CPU/GPU encode overlap across cameras.
  - Jetson Orin DVFS helper `warmup_orin_gpu_clock()` and per-turn `observer.last_timings`.
- **Multi-Episode Stability (`observations/native.py`, `observations/contact_history.py`)**:
  - One-shot `reattach_on_reset` after `env.close()` prevents sensor hook detachment on Layout 1+.
  - `_is_live_stage()` queries live `omni.usd.get_context().get_stage()` first to prevent `SIGABRT` on expired `TfWeakPtr<UsdStage>` across layouts.
- **Actor & Policy (`actor/runtime.py`, `actor/client.py`, `actor/sandbox.py`, `policy.py`, `deploy.py`)**:
  - Linux `bwrap` filesystem permission grants (`binary`, `codex-home/tmp/arg0`, `JUSTRUA_PYTHON` symlink hops) and `seccomp`-safe `socket()` check in `sandbox.py`.
  - Thread-safe `CodingClient.warmup(..., background=True)` overlapped with `DepthPro` load in `deploy.py` (`JUSTRUA_PARALLEL_STARTUP=1`).
  - `O(1)` cached `_prefix_digests`, validated dynamic per-turn `effort` (`JUSTRUA_EFFORT_ROUTINE`), opt-in `JUSTRUA_ENABLE_FAST_MODE` / `JUSTRUA_SERVICE_TIER`, cache-safe `JUSTRUA_COMPACT_OBS=1`, configurable `JUSTRUA_CONTROL_CAP`, and opt-in **multi-waypoint 6D `tool_calls[]`** (`JUSTRUA_MULTI_WAYPOINT=1`, `JUSTRUA_MAX_WAYPOINTS=1..4`).
- **RoboDojo Runner Patch (`patches/robodojo_inspect_deploy_async.patch`)**:
  - Reuses the 20th executed step's observation (`JUSTRUA_REUSE_LAST_OBS=1`), offloads transcript & video writes to a bounded background thread (`JUSTRUA_ASYNC_IO=1`), and emits per-episode `latency_summary.json`.

---

## Optimization Environment Flags

All flags default to upstream-compatible values when unset:

| Environment Variable | Default | Recommended (`tier3`) | Effect |
| --- | --- | --- | --- |
| `JUSTRUA_SKIP_DEPTHPRO_VERIFY` | `0` | `1` | Skip 1.8 GB SHA-256 check on startup (keeps `use_fov_model` check). |
| `JUSTRUA_DEPTHPRO_GPU_PREPROC` | `1` (CUDA) | `1` | Run `1536×1536` bilinear antialias resize & normalize on GPU. |
| `JUSTRUA_DEPTHPRO_BATCH` | `0` | `0` | Keep `0` (`B=1×3` beats `B=3` on both L20 and Jetson Orin at half VRAM). |
| `JUSTRUA_DEPTH_FORMAT` | `png` | `jpeg` | Encode colorized depth maps as JPEG q80 (`-82%` payload, 30× faster encode). |
| `JUSTRUA_DEPTH_CAMERAS` | `all` | `all` (sim) / `head` (edge) | Subset of cameras for Depth Pro (`all`, `head`, `none`, or comma-separated). |
| `JUSTRUA_PARALLEL_STARTUP` | `1` | `1` | Run `CodingClient.warmup(background=True)` in parallel with Depth Pro load. |
| `JUSTRUA_REUSE_LAST_OBS` | `1` | `1` | Reuse the 20th executed step's observation (requires runner patch). |
| `JUSTRUA_ASYNC_IO` | `1` | `1` | Offload transcript/video writes to a bounded 1-worker thread (requires runner patch). |
| `JUSTRUA_COMPACT_OBS` | `0` | `1` | Cache-safe Turn-2+ deduplication of static calibration/headers (keeps prefix append-only). |
| `JUSTRUA_MULTI_WAYPOINT` | `0` | `1` | Allow 1–4 ordered full-6D `move_eef` calls per turn with live CuRobo per-waypoint planning & abort safety. |
| `JUSTRUA_MAX_WAYPOINTS` | `4` | `4` | Max ordered `move_eef` calls per turn when `JUSTRUA_MULTI_WAYPOINT=1`. |
| `JUSTRUA_CONTROL_CAP` | `20` | `20` | Control step cap per planned motion segment. |
| `JUSTRUA_EFFORT` | `medium` / env | `medium` | Reasoning effort for Turn 1 and recovery (`low`, `medium`, `high`, `xhigh`, `max`, `ultra`). |
| `JUSTRUA_EFFORT_ROUTINE` | *(unset)* | `low` | Optional lower reasoning effort on routine turns (keep `medium` for mm-precision contact tasks). |
| `JUSTRUA_ENABLE_FAST_MODE` | `0` | `0` | Opt-in Codex `fast_mode` feature flag (pair with `JUSTRUA_SERVICE_TIER`; note higher plan usage). |

---

## Install & Evaluate in RoboDojo

Use a working RoboDojo evaluation checkout with its Isaac environment, robot assets and Cartesian planner, and place XPolicyLab at `$ROBODOJO_ROOT/XPolicyLab`. Run from the XPolicyLab root:

```bash
export ROBODOJO_ROOT=/path/to/RoboDojo
export EVAL_PY=/path/to/robodojo-env/bin/python
export SERVER_PY=/path/to/policy-env/bin/python

bash policy/JustRUA/install.sh "$SERVER_PY"
bash policy/JustRUA/install.sh "$EVAL_PY"
"$EVAL_PY" -m pip install 'transformers==4.57.6' safetensors
export JUSTRUA_DEPTHPRO_CHECKPOINT="$HOME/.local/share/justrua/depthpro"
"$EVAL_PY" -m XPolicyLab.policy.JustRUA.download_checkpoint "$JUSTRUA_DEPTHPRO_CHECKPOINT"
```

### Coding Runtime & Preflight

```bash
npm install --prefix "$HOME/.local/share/justrua/tools" @openai/codex@0.153.4
mode_host="$(find "$HOME/.local/share/justrua/tools/node_modules" -type f -name codex-code-mode-host -print -quit)"
test -n "$mode_host" && export JUSTRUA_CODEX="$(dirname "$mode_host")/codex"

python3 -m venv "$HOME/.local/share/justrua/coding-env"
export JUSTRUA_PYTHON="$HOME/.local/share/justrua/coding-env/bin/python"
"$JUSTRUA_PYTHON" -m pip install numpy Pillow
"$EVAL_PY" -m XPolicyLab.policy.JustRUA.actor.preflight
```

### Run Evaluation & Offline Tests

```bash
bash policy/JustRUA/eval.sh \
  RoboDojo general_pickup opt-tier3 arx_x5 joint 0 0 0 "$SERVER_PY" "$EVAL_PY"

# Offline transport & unit checks
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash policy/JustRUA/eval.sh \
  RoboDojo insert_tubes no-checkpoint arx_x5 joint 0 0 0 "$SERVER_PY" "$EVAL_PY"

"$EVAL_PY" -m unittest discover -s policy/JustRUA/tests
"$EVAL_PY" -m unittest XPolicyLab.policy.JustRUA.actor.test_client
```
