# HANDOFF.md — 新会话第一读（精确断点与下一步指令）

最后更新：2026-12-06 23:57（CST）

> **新窗口 / 接手 AI 必读顺序**：先读本文件 `HANDOFF.md` → 再读 `PROGRESS.md` → 了解路线全貌读 `TASK_PLAN.md` → 调参或改架构前**必须**读 `DECISIONS.md`（ADR-001 ~ ADR-009，避免踩已证伪方案的坑）→ 核对最新实测数据看 `TEST_RESULTS.md`。

---

## 1. 精确断点（当前状态）

- **Task C 真实 RMUC 高抛气动弹道 +“终端俯冲漏斗 · 穿面滑移纯侧切”重构（Plan C-B / ADR-009）已在本地完成全部代码落地、Isaac PhysX 闭环实测与全量单元测试**：
  - **真实赛场物理**：发射口下移至真实闸门窗口 `z = 0.95 m`（蓝防红 `(-12.35, 6.71, 0.95)` / 红防蓝 `(12.35, -6.71, 0.95)`），主参数改为发射仰角 `37°–45°`（默认 `42°`，最高点 `5.8–7.4 m` 越过 `3.50 m` 中央大符），200 Hz 物理子步施加二次空气阻力 `CdA = 6.0×10⁻⁴ m²`（`m = 0.30 kg`）；慢速教学/演示模式按时间缩放沿同一条高抛大弧线慢放（`g_eff = g * s²`，阻力系数不变）。
  - **终端俯冲漏斗 + 广角视觉 EKF + 高冲力撞后恢复**：
    - 伏击站迁移至己方基地前上方无障碍终端漏斗（`41°` 参考弹道 `z = 4.05 m`，`side_offset = 1.42 m`）；前视相机升级为 RMUC 常用 2.1 mm M12 广角全局快门镜头（`120° × 75°`，`+22°` 上仰）；
    - `DartVisionEKFObserver` 保持**零真值速度泄漏**（严禁读取 `frame.dart_velocity_world`），对 `v3 >= 10.3 m/s` 实速飞镖收紧地球重力先验（`P[6,6]=0.01`, `q_az=1e-4*dt`, `az ∈ [-9.95, -9.67]`），同时对 `<= 10 m/s` 慢放弹道（`v3 <= 9.49 m/s`）保持开放缩放重力跟踪；
    - `DartInterceptGuidance` 采用 Stage 1 恒高穿面沿轨滑移 + Stage 2 几何前缘护桨下垂补偿 `INTERCEPT_Z_OVER_DART_M = 0.036 m` / `flank_lead = 0.09 m` / `tau_v = 0.29 s` / `needed_t = sqrt(2*|lat|/4.6) + 0.04`（上限 `0.92 s`）纯侧切（`intercept_accel = 8.2 m/s²`）；
    - `propulsion.py` / `velocity_env.py` 采用 Stage B 统一陀螺进动前馈与跟踪误差阻尼、低姿态满额翻正（`r22 < 0.35` 用 `0.50 / 0.44`）、默认关闭的可选 `urgent_pullup: bool = False`（保护 Task B 零回归）与低空脱地拉升（`ground_escape`）。
  - **最终落盘代码全量实测验收结果**（详见 `project/agent/TEST_RESULTS.md` 第 5 节）：
    - **纯 CPU 单元测试**：**`169 passed in 6.11s`**（含 `test_import_boundaries.py`、ADR-005 与 4 项新增单测）；
    - **Task C 4 仰角无噪声全闭环（蓝/红 × `37°/40°/42°/45°`）**：**`8/8 PASS`**（`miss = 0.510–0.739 m`，`side_ratio = 0.996–1.000`，`return_err <= 3.4 mm`）；
    - **Task C 慢速高抛演示（蓝/红 × `5 / 10 m/s @ 42°`）**：**`4/4 PASS`**（`miss = 1.195–1.524 m`，`side_ratio >= 0.9995`）；
    - **Task C 交互式 Replay 无头冒烟（蓝/红，`42°` 真实高抛）**：**`2/2 REPLAY_DEMO_C_PASS`**（`14.95 s / 16.10 s`，`dart_plate_dist = 0.669 / 0.670 m`，`return_err = 0.0010 m`）；
    - **Task B 零回归复核（蓝/红，`ppo_b_vec_v5`）**：**`2/2 MISSION_B_LOOP_PASS`**（`15.20 s / 15.35 s`，`return_err = 0.001 m`）；
    - **Task C 极限 Sim2Real 压测**（`42°`，40 ms 延迟 + `0.04 m @ 5 m` 二次测距噪声 + `8%` 丢帧 + 双向 VIO 漂移 `(±0.25, ∓0.20, 0) m`，16 局蓝/红完全对称）：物理撞击 **`14/16 (87.5%)`**，`TASK_COMPLETE` **`8/16 (50%)`**（外漂侧 `6/8 = 75%`、内漂侧 `2/8` 部分擦边 `miss = 0.130–0.312 m < 0.50 m`），撞后恢复+越塔返航+精降 **`8/8 (100%)`**。
- **本地与云端同步状态（接手 AI 必看）**：
  - **模型权重**：方案 3 通宵训练产出的 3 份新权重（`ppo_a_vec_v11` / `ppo_b_vec_v5` / `ppo_c_vec_v1`）与评测报表均已从云端拉回本地 `Sim/runs/`（`SHA256_MATCH_ALL_6_FILES`），旧基线 `v10`/`v4` 全程只读保留。
  - **代码差异（重要）**：本次 **Plan C-B 的 20 份 `Sim/` 改动文件目前仅在本地工作区**，**尚未 `rsync` 同步到云端 L40（`120.209.70.195`）**；若后续需要在云端跑训练或评测，必须先执行第 4 节的 `rsync` 命令并在云端跑单测校验。
  - **Git 状态**：仓库根目录尚未执行首次提交，且**默认严禁修改根目录 C++ 实机代码**（`CMakeLists.txt`、`modules/`、`libs/`、根 `config/`）。

---

## 2. 本轮 Plan C-B 涉及的本地文件清单（20 份）

- **配置与 Schema**：`Sim/config/missions/c_intercept.yaml`、`Sim/airplan_sim/config/schema.py`、`Sim/airplan_sim/config/loader.py`
- **弹道、引导、状态机与感知**：`Sim/airplan_sim/mission/c_ballistics.py`、`Sim/airplan_sim/mission/c_controller.py`、`Sim/airplan_sim/mission/dart_intercept_guidance.py`、`Sim/airplan_sim/perception/dart_vision_ekf.py`、`Sim/airplan_sim/training/scripted_c.py`
- **环境、后端、推进与回放**：`Sim/airplan_sim/propulsion.py`、`Sim/airplan_sim/velocity_env.py`、`Sim/airplan_sim/envs/c_backend.py`、`Sim/airplan_sim/envs/scenario.py`、`Sim/airplan_sim/envs/mission_env.py`、`Sim/airplan_sim/envs/isaac_factory.py`、`Sim/airplan_sim/eval/replay_session.py`
- **运行脚本**：`Sim/scripts/missions/run_mission_c_loop.py`、`Sim/scripts/missions/run_mission_replay.py`
- **单元测试**：`Sim/tests/unit/envs/test_config_loader.py`、`Sim/tests/unit/envs/test_scenario.py`、`Sim/tests/unit/envs/test_propulsion_recovery.py`、`Sim/tests/unit/mission/test_task_c_plan_ca.py`

> **接手红线提醒（详见 `DECISIONS.md` ADR-009）**：
> - 禁止将伏击高度压低至 `3.88–3.95 m`、禁止将 `INTERCEPT_Z_OVER_DART_M` 调至 `0.045 m`、禁止将 `intercept_accel` 拉至 `9.0 m/s²`（均已实测引发机腹刮擦或脱靶）；
> - 禁止将 `r22 < 0` 翻正推力降回 `0.34`；禁止将 EKF 真实重力阈值降到 `<= 9.5 m/s`（会误伤 `slow_10`）；禁止修改 `plate_margin_m: 0.5` 或绕过 `SafetyGate`；任何改动后必须跑通 `pytest tests/unit -q`（含 `test_import_boundaries.py`）。

---

## 3. 建议的下一动作（按优先级排序）

1. **等待/配合用户在本地桌面运行 3D Kit Replay 直观验收 Plan C-B 高抛拦截效果**（支持 GUI 一键切换 `37°/40°/42°/45°` 与 `Slow 8 m/s`），并征得用户确认是否将 `AGENTS.md` 中的正式默认模型指针从 `v10 / v4` 升级为 `v11 / v5 / c_v1`。
2. **（按需）提升高抛极限 Sim2Real 内漂通过率（当前 `8/16`，撞击 `14/16`）**：
   - 当前在仅剩 `~3.5 m` 终端杠杆、`0.04 m @ 5 m`（12 m 处 `0.23 m`）测距噪点 + `±0.25/∓0.20 m` 恒定 VIO 漂移下，外漂侧 `6/8 (75%)` 通过，内漂侧 `6/8` 已物理撞中但多为擦边（`miss = 0.130–0.312 m < 0.50 m`）；若继续攻关，重点排查内漂缩短横向加速距离导致接近段提前到达/俯仰后仰或侧击法向偏斜问题，务必保持 `8/8` 无噪声 4 仰角 + `4/4` 慢放 + `2/2` Task B 零回归。
3. **（按需）同步 Plan C-B 代码至云端 L40**：使用下方 `rsync` 命令同步后在云端跑 `pytest tests/unit -q` 确认 `169 passed`。
4. **阶段 4 收尾与交付**：清理 `Sim/assets/scenes/` 临时 `.usda` 文件、更新 `Sim/README.md`，征得用户确认后执行首次 Git 提交。

---

## 4. 关键资产与常用命令速查

### 模型权重对照（本地与云端 `runs/` SHA-256 一致）
- **最新优胜模型（Plan 3 产出，Plan C-B 实测使用）**：
  - Task A：`Sim/runs/ppo_a_vec_v11/final_model.zip`（`observation_v1_vel5`）
  - Task B：`Sim/runs/ppo_b_vec_v5/final_model.zip`（`observation_v2_vel5`）
  - Task C 导航+恢复+越塔返航：`Sim/runs/ppo_c_vec_v1/final_model.zip`（`observation_v2_vel5`）
  - 对比报表：`Sim/runs/overnight_plan3/eval/overnight_summary.md`
- **历史只读基线（`AGENTS.md` 当前默认指针，未改动）**：
  - Task A：`Sim/runs/ppo_a_vec_v10/final_model.zip`
  - Task B / C：`Sim/runs/ppo_b_vec_v4/final_model.zip`

### 本机纯 CPU 单元测试（每次改代码必跑）
```bash
cd /home/cocla009/workspace/airplan_RL/Sim && \
PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. \
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q
```

### Task C 单回合 / 压测 PhysX 回归命令（Plan C-B 高抛仰角接口）
```bash
# 无噪声高抛闭环（--dart-angle 可选 37 / 40 / 42 / 45，--team 可选 blue / red）
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
  /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_c_loop.py \
  --visualizer none --team blue --dart-angle 42.0 \
  --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_c_vec_v1/final_model.zip \
  --episodes 1 --require-pass

# 极限 Sim2Real 压测（40 ms 延迟 + 0.04m@5m 噪声 + 8% 丢帧 + VIO 漂移）
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
  /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_c_loop.py \
  --visualizer none --team red --dart-angle 42.0 \
  --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_c_vec_v1/final_model.zip \
  --ekf-noise --ekf-pos-noise 0.04 --ekf-dropout 0.08 \
  --vio-drift-x 0.25 --vio-drift-y -0.20 --episodes 4 --seed 0
```

### Task B 零回归与 Task C 无头 Replay 冒烟
```bash
# Task B 蓝/红零回归
for tm in blue red; do
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
    /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_b_loop.py \
    --visualizer none --team $tm --episodes 1 --require-pass \
    --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_b_vec_v5/final_model.zip
done

# Task C 无头 Replay 冒烟（注意：无 --headless 参数，使用 --visualizer none --scripted-demo）
for tm in blue red; do
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
    /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_replay.py \
    --task C --team $tm --visualizer none --scripted-demo \
    --max-speed 6.0 --max-accel 5.0 \
    --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_c_vec_v1/final_model.zip
done
```

### 交互式 3D Replay（桌面有 RTX/Vulkan 环境时，支持 GUI 一键切换 37/40/42/45° 与 Slow 8 m/s）
```bash
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
  /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_replay.py \
  --task C --team blue --dart-angle 42 --visualizer kit --max-speed 6.0 --max-accel 5.0 \
  --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_c_vec_v1/final_model.zip
```

### 云端免密连接与增量同步命令（NVIDIA L40）
```bash
# 免密登录
ssh -i ~/.ssh/airplan_cloud_ed25519 -p 30580 root@120.209.70.195

# 本地 -> 云端增量代码同步（保护 runs/ 与 assets/）
rsync -rlptz --checksum --itemize-changes \
  -e "ssh -i ~/.ssh/airplan_cloud_ed25519 -p 30580 -o BatchMode=yes" \
  --exclude='__pycache__/' --exclude='*.pyc' --exclude='.pytest_cache/' \
  --exclude='runs/' --exclude='assets/' --exclude='artifacts/' \
  /home/cocla009/workspace/airplan_RL/Sim/ \
  root@120.209.70.195:/root/gpufree-data/airplan_RL/Sim/

# 云端运行单元测试
ssh -i ~/.ssh/airplan_cloud_ed25519 -p 30580 root@120.209.70.195 \
  "cd /root/gpufree-data/airplan_RL/Sim && PYTHONPATH=. /root/gpufree-data/envs/airplan_SIM/bin/python -m pytest tests/unit -q"
```
