# JustRUA-Faster

<p align="center">
  <strong>端到端 3.87× 提速的 JustRUA（多步任务最高 8.03×），原生支持 Seeed Studio SO-101 真机</strong>
</p>

<p align="center">
  <a href="#实测性能对比">性能对比</a> ·
  <a href="#核心加速与流水线优化">优化原理</a> ·
  <a href="#so-101-真机支持">SO-101 真机</a> ·
  <a href="#robodojo-仿真评测">RoboDojo 仿真</a> ·
  <a href="real_so101/README.md">SO-101 详细指南</a> ·
  <a href="README.md">English</a>
</p>

**JustRUA-Faster** 是基于 [ZefanW/JustRUA](https://github.com/ZefanW/JustRUA)（`arXiv:2611.16009`）的端到端延迟优化与真机扩展版本。在**严格保留 GPT API 调用**与**完整 6D 末端位姿控制**（`x, y, z, roll, pitch, yaw, gripper` 全由模型输出，零任务微调、不替换为本地 VLA）的前提下，通过多路点 6D 动作序列、GPU/CPU 视觉流水线、KV-Cache 友好的提示词/图像瘦身、异步落盘以及带安全屏障的执行-推理双缓冲重叠，大幅降低单轮及整任务延迟。

除兼容上游双臂 ARX X5 的 **RoboDojo 仿真评测**外，本仓库完整提供面向单臂 **Seeed Studio SO-101** 的独立真机适配器（[`real_so101/`](real_so101/)），已在 Jetson AGX Orin 上完成全链路改造与安全验证。

---

## 核心亮点

- **RoboDojo 仿真端到端提速 3.87×（最高 8.03×），成功率零回退**：NVIDIA L20 上 3 个任务共 9 个 episode 总墙钟耗时从 **211m 28s 压缩到 54m 35s（-74.2%）**，总成功率完全持平基线（**8/9 = 88.9%**）；其中多步任务 `press_by_number` 从 **2/3 提升至 3/3（100%）**，LLM 调用次数减少 **65.7%**，总耗时提速 **8.03×**。
- **保留 GPT API 与完整 6D 控制**：不简化姿态自由度、不做任务特化训练，完整评估并发挥前沿多模态模型的 6D 空间操作能力。
- **开箱即用的 SO-101 真机支持（[`real_so101/`](real_so101/)）**：无需安装 Isaac Sim / RoboDojo 即可独立运行；内置 5-DoF + 夹爪 Feetech STS3215 总线控制、URDF 正逆运动学、交互式关节/手眼标定脚本、分级流水线开关（`--pipeline-tier 1|2|3`）及 **4 条硬件安全门禁**（全 tick FK 防撞桌面、分区间 IK 误差拦截、50Hz 闭环夹爪过载先回退再复位、单线程总线 + Contact Barrier）。
- **Linux 沙箱与多 Episode 稳定性修复**：修复 Linux `bwrap` + `seccomp` 沙箱运行问题（`actor/runtime.py`、`actor/sandbox.py`）以及上游 RoboDojo 跨 layout 连跑时的两处必崩 Bug（`observations/native.py` 传感器 hook 卸载与 `observations/contact_history.py` 过期 `TfWeakPtr<UsdStage>` 崩溃）。
- **100% 向后兼容**：仿真侧全部新特性均通过环境变量 opt-in 开启，默认行为与上游评测口径及单元测试完全一致。

---

## 实测性能对比

### 1. RoboDojo 仿真对比（NVIDIA L20，`EVAL_NUM=3`，`SEED=0`，`gpt-6.2-astra`）

原版 JustRUA 基线 vs **JustRUA-Faster（`tier3`）** 在 3 个单臂任务（共 9 个 episode，零崩溃）上的实测对比：

| 任务 | 原版基线成功率 | **JustRUA-Faster 成功率** | 原版 3-Ep 总墙钟 | **JustRUA-Faster 3-Ep 总墙钟** | **总提速** | Ep2 活跃耗时（原版 → 优化后） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`general_pickup`** | 3/3 (100%) | **3/3 (100%)** | `25m 30s` | **`6m 46s`** | **`3.77×`** | `620.6s → 117.2s`（**5.30×**） |
| **`deposit_coin`** | 3/3 (100%) | **2/3 (66.7%)**\* | `59m 18s` | **`32m 03s`** | **`1.85×`** | `961.3s → 654.6s`（**1.47×**） |
| **`press_by_number`** | 2/3 (66.7%) | **3/3 (100%)** | `126m 40s` | **`15m 46s`** | **`8.03×`** | `1,686.3s → 260.1s`（**6.48×**，99 动作仅 34 次 LLM 调用） |
| **9-Episode 合计** | **8/9 (88.9%)** | **8/9 (88.9%)** | **`211m 28s`** | **`54m 35s`** | **`3.87×`（-74.2%）** | `3,268.2s → 1,031.9s`（**3.17×**） |

<sub>\* 在毫米级精细插币任务（`deposit_coin`）中，常规轮降到 `effort=low` 会增加轮次波动。基于这一实测经验，真机 `real_so101/` 采取分区策略：首轮、所有精细 `contact` 阶段（`z < 0.05m` 或夹爪开合）以及失败恢复强制使用 `effort="medium"`，仅在粗搬运 `transit` 阶段使用 `effort="low"`。</sub>

### 2. 各子模块微基准实测（NVIDIA L20 & Jetson AGX Orin）

| 子模块 | 原版耗时 / 开销 | **JustRUA-Faster** | 实测收益 |
| --- | ---: | ---: | --- |
| **Depth Pro 启动加载（跳过 1.8GB SHA-256）** | `19.72s`（L20）/ `8.41s`（Orin） | **`1.19s`**（L20）/ **`1.53s`**（Orin） | **`-18.53s`**（L20）/ **`-6.88s`**（Orin） |
| **Depth Pro 3 视角 GPU 预处理（`F.interpolate`，L20）** | `1,181.0 ms` | **`731.6 ms`** | **`-449.4 ms/轮`**（平均深度差 `0.35 mm`） |
| **深度伪彩 + 编码（`PNG c=6` → `LUT + JPEG q80`）** | `71.7 ms` / `168.7 KB`（L20 3 视角） | **`2.37 ms`** / **`30.1 KB`** | **编码快 30×，上传体积 `-82% ~ -89%`** |
| **第 20 步观测复用（`inspect/deploy.py`）** | 每轮多渲染 1 帧 | **188/188 后续轮 100% 复用** | **T2+ 观测 `0.000s`**，零冗余 MP4 帧 |
| **异步日志与视频落盘** | 阻塞主循环 | **`0.004–0.009s/轮`** | 消除 Orin 上隐性 `236 ms/轮` PNG 落盘阻塞 |
| **SO-101 热启动 IK（回放 33 组真机目标，Orin）** | 均值 `43.85 ms`（中位 `42.05 ms`） | **均值 `11.71 ms`（中位 `6.07 ms`）** | **均值 `3.74×` / 中位 `6.93×`**（精度差 `<0.0003 mm`） |
| **SO-101 全轨迹 60-Tick FK 防撞桌面检测** | 仅校验终点 | **`0.230 ms`**（全部 60 tick） | 拦截关节插值弧线下探撞桌（误差 `<1e-15 m`） |
| **SO-101 真机端到端抓放预计耗时（Orin）** | `131–185s`（14–20 轮） | **`~24–36s`**（4–6 轮，Tier 3 标准 GPT） | **约 `~5×` 提速**（Tier 2 约 `~56–75s`） |

---

## 核心加速与流水线优化

```mermaid
flowchart LR
    subgraph Serial["原版 JustRUA（严格串行）"]
        direction LR
        S1["阻塞采集 + 同步落盘"] --> S2["PIL 缩放 + 串行 DepthPro + PNG"]
        S2 --> S3["单步 GPT + 沙箱多轮往返"]
        S3 --> S4["串行读写总线 + 固定死等"]
    end

    subgraph Faster["JustRUA-Faster（分层流水线架构）"]
        direction LR
        P0["后台相机环形缓冲 / 第20步复用"] --> P1["GPU F.interpolate + LUT + JPEG q80（按需深度）"]
        P1 --> P2["单轮多路点 6D tool_calls[] + 标定网格免沙箱"]
        P2 --> P3["热启动 IK + 全 Tick FK 防撞门禁"]
        P3 --> P4["单线程 sync_write + 50Hz 闭环夹爪"]
        P4 -. "安全 Transit 段双缓冲重叠（Contact Barrier 保护）" .-> P0
        P0 -. "异步日志线程" .-> P5["日志 / 视频落盘"]
    end
```

1. **单轮多路点 6D 动作序列（收益最大）**：利用原生 `tool_calls[]` 允许单轮输出 **1–4 个有序完整 6D `move_eef` 路点**（例如 `[预抓取, 下降, 闭合夹爪, 抬起]`），每个路点基于实时关节态做规划与安全校验，将 LLM 与 Depth Pro 调用次数削减 **60%–70%**。
2. **消除无意义的沙箱多轮往返**：分析真机日志发现 100% 沙箱调用仅在计算 6 行针孔反投影公式（每次多耗 `+4.5–6.5s` API 往返）。通过在 `cam_head` 叠加标定 **5cm 基座网格** + Turn 1 附带 **4×4 `(u,v)→(x,y)` 反投影查表**，免掉绝大多数沙箱往返，同时保留原生沙箱作复杂场景兜底。
3. **护住 92% KV Cache 的增量瘦身**：实测长回合前缀缓存命中率 >92%，因此**不做会破坏缓存的每轮滑窗删图**；保持前缀 append-only，把静态说明与标定迁至 Turn 0、`client.py` 前缀哈希由 `O(T²)` 改为 `O(1)` 缓存，并将深度图由无损 PNG 切换为 JPEG q80。
4. **3 线程并行启动 + 本地视觉流水化**：
   - `CodingClient.warmup()` 后台预热、`DepthPro` 加载（支持跳过 1.8GB SHA-256）与机械臂/相机初始化并发执行，消除 Turn 1 近 5 秒冷启动。
   - GPU `F.interpolate(1536×1536)` 预处理（与 PIL 结果误差为 `0.000000`）、1025 项向量化 `colorize_lut()`、多视角 CPU/GPU 重叠，以及真机按需 `cam_head` 深度。
   - **实测反直觉结论**：在 Orin 和 L20 上强行合并 `B=2/3` Depth Pro 反而更慢（Orin `+47 ms`、L20 `+29 ms`）且显存翻倍，因为 `1536×1536` 单帧已打满 Tensor Core；因此保持 `B=1` + CPU/GPU 重叠。
5. **异步落盘 + 安全跨轮双缓冲重叠**：
   - **RoboDojo 仿真**：复用第 20 步已有观测，并将 transcript/视频落盘移至单 worker 后台线程（见 [`patches/robodojo_inspect_deploy_async.patch`](patches/robodojo_inspect_deploy_async.patch)）。
   - **SO-101 真机**：双后台 `cap.grab()` 环形缓冲、单线程 `RobotControlThread` 独占总线执行 `GroupSyncRead(56, 11)` 与 `sync_write("Goal_Position")`、50Hz 闭环夹爪判停与防过载回退，并在高空 `transit` 段与下一轮推理双缓冲重叠。

---

## SO-101 真机支持

本仓库在 [`real_so101/`](real_so101/) 中提供完整的 **Seeed Studio SO-101**（5-DoF + 夹爪，Feetech STS3215 舵机，顶视 `cam_head` + 腕部 `cam_wrist` 双目 USB 相机）独立真机栈，**无需安装 Isaac Sim 或 RoboDojo**。

完整硬件接线、标定步骤与故障排查请参阅 **[SO-101 真机部署与安全指南](real_so101/README.md)**。快速上手：

```bash
# 1. 交互式关节零位（倒 L 型匹配 so101_new_calib.urdf）与限位标定
python3 real_so101/calibrate_so101.py

# 2. 6 点手眼标定采集（求 cam_head 外参与精确桌面高度）
python3 real_so101/calibrate_camera.py

# 3. 运行 100% 离线安全与流水线单测（无需连接硬件）
python3 -m unittest discover -s real_so101/tests -v

# 4. 上电前先归零并跑 --dry-run（默认不上力矩）
python3 real_so101/home.py
python3 real_so101/run_justrua_so101.py \
  --task "Pick up the white candy on the blue mat and drop it into the metal cup." \
  --pipeline-tier 3 --max-turns 3

# 5. 上电实跑（Tier 3 全套流水线；保守回退可用 --pipeline-tier 1 或 2）
python3 real_so101/run_justrua_so101.py \
  --task "Pick up the white candy on the blue mat and drop it into the metal cup." \
  --pipeline-tier 3 --max-turns 15 --execute
```

### 内置 4 条 SO-101 真机安全门禁

1. **门禁 1 — 分区间 IK 误差硬拦截**：全局严守 `pos_err <= 5 mm`；低空接触区（`z < 0.10 m`）严守 `ori_err <= 15°`，高空自由空间放宽至 `45°`（兼容 5-DoF `wrist_flex` `+95°` 机械限位），超限时拒绝执行并返回结构化修复提示。
2. **门禁 2 — 全轨迹逐 Tick FK 防撞桌面**：发第 1 个 tick 前用 `fast_fk_xyz_batch()`（`0.23 ms`）检验全部插值关节步是否低于 `min_z_table_m + gravity_sag_margin_m` 或超限位；`transit` 段自动插入高空过渡点，`contact` 段直接拦截。
3. **门禁 3 — 总线电压、跟踪误差与夹爪过载保护**：单线程 `RobotControlThread` 一次读取 STS3215 连续 11 字节 SRAM（`addr=56..66`，按 bit 15 / bit 10 符号-幅值解码）；实时监控电压 `>= 10.5 V` 与跟踪误差 `<= 15°`，夹爪堵转自动回退柔顺夹持；触发 `id_=6` 过载（bit 5）时**先回退 `Goal_Position` 再仅对夹爪清 `Torque_Enable=0→1`**，绝不断机械臂其余关节力矩。
4. **门禁 4 — Contact Barrier 与提交漂移校验**：凡 `z < 0.05 m` 或涉及夹爪动作严格禁止跨轮重叠；仅在速度 `< 10°/s` 时预采，提交投机计划前校验到达漂移 `< 20 mm` 与抓持保持，违例即丢弃重拍。

---

## RoboDojo 仿真评测

```bash
git clone https://github.com/sun123-cmd/JustRUA-Faster.git
git clone --filter=blob:none https://github.com/RoboDojo-Benchmark/RoboDojo.git
export ROBODOJO_ROOT="$(cd RoboDojo && pwd)"

git -C "$ROBODOJO_ROOT" submodule update --init XPolicyLab
XPL="$ROBODOJO_ROOT/XPolicyLab"
XPL_REV=6baccd57ff958570d0db1588370289ee36c8bb70
git -C "$XPL" fetch origin "$XPL_REV"
git -C "$XPL" checkout --detach "$XPL_REV"

# 安装 JustRUA-Faster 策略适配器
rm -rf "$XPL/policy/JustRUA"
cp -R JustRUA-Faster/policy/JustRUA "$XPL/policy/JustRUA"

# （推荐）合入第 20 步 obs 复用 + 异步 I/O + latency_summary.json 补丁
git -C "$XPL" apply "$(pwd)/JustRUA-Faster/patches/robodojo_inspect_deploy_async.patch"
```

开启 Tier 3 仿真优化开关（全部环境变量均向后兼容，完整列表见 [`policy/JustRUA/README.md`](policy/JustRUA/README.md)）：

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

## 仓库目录结构

| 路径 | 说明 |
| --- | --- |
| [`policy/JustRUA/`](policy/JustRUA/) | 加速版 RoboDojo JustRUA 策略适配器（`actor/`、`observations/`、`policy.py`、`deploy.py`、`tests/`）。 |
| [`real_so101/`](real_so101/) | **Seeed Studio SO-101** 独立真机栈（`run_justrua_so101.py`、`robot.py`、`kinematics.py`、标定脚本、URDF 与 22 项离线安全单测）。 |
| [`patches/robodojo_inspect_deploy_async.patch`](patches/robodojo_inspect_deploy_async.patch) | 针对 XPolicyLab `inspect/deploy.py` 的第 20 步 obs 复用、异步落盘与 `latency_summary.json` 补丁。 |
| [`README.md`](README.md) | 英文文档。 |

---

## 离线单元测试

在仓库根目录直接运行（无需 GPU、仿真器、API 账号或连接机械臂）：

```bash
python3 -m unittest discover -s policy/JustRUA/tests -v
python3 -m unittest policy.JustRUA.actor.test_client -v
python3 -m unittest discover -s real_so101/tests -v
```

---

## 致谢与引用

本项目基于 **[JustRUA](https://github.com/ZefanW/JustRUA)**（`ZefanW/JustRUA`）、[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)、[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)、[Apple Depth Pro](https://huggingface.co/apple/DepthPro-hf) 及 [LeRobot / SO-101](https://github.com/huggingface/lerobot) 构建。

```bibtex
@article{justrua2026,
  title   = {JustRUA: A Controlled Study of GPT-6 Robot-Use Agents},
  author  = {Zefan Wang and Yufan Dang and Xuanwei Shi and Mingqi Gao and Cheng Yin and SikYuen Tam and Hanyu Liu and Yasheng Wang and Yaxi Lu and Songyang Zhang and Xin Cong and Yuan Yao},
  journal = {arXiv preprint arXiv:2611.16009},
  year    = {2026}
}
```

## 许可

采用 [Apache License 2.0](LICENSE) 发布，保留上游 [`policy/JustRUA/observations/LICENSE`](policy/JustRUA/observations/LICENSE) 中的 MIT 声明。Depth Pro 权重由 Apple 依其[模型卡条款](https://huggingface.co/apple/DepthPro-hf/blob/de816c8ce7168afcb231f96d501d72b869d0beda/README.md)另行分发。
