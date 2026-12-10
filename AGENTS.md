# AGENTS.md — RMUC 2027 micro150 无人机任务仿真与 RL 训练项目指南

> 本文件位于仓库根目录，每次在新对话中打开本工作区时都会自动加载。
> **任何接手本仓库的 Agent 在修改代码前，先从 `project/agent/HANDOFF.md` 选择工作范围，再依次读取对应目录的 `HANDOFF.md` 和 `PROGRESS.md`。跨两条线的任务分别读取两套。**

## 1. 会话恢复与状态持久化协议（强制）

仿真交接位于 `project/agent/sim/`，实机 C++ 交接位于 `project/agent/real/`。仿真目录记录 `Sim/`、Isaac PhysX、任务 A/B/C、模型及训练。实机目录记录根项目 C++ 数据源、Runtime、模块和录制回放。每个目录都有以下五个文件，`project/agent/` 顶层同名文件提供导航。

| 文件 | 职责 | 何时读写 |
| --- | --- | --- |
| `HANDOFF.md` | 当前断点、下一步、关键路径和常用命令 | 新会话开始必读，每次重要阶段结束更新 |
| `PROGRESS.md` | 里程碑、已解决问题和剩余阻塞项 | 完成子里程碑或修复关键 bug 后更新 |
| `TASK_PLAN.md` | 路线、阶段拆分与验收标准 | 方案变更或新增阶段时更新 |
| `DECISIONS.md` | 关键架构与工程决策 | 做出重要设计或参数决策后追加 |
| `TEST_RESULTS.md` | 已执行的测试命令和结果 | 每次回归测试后追加最新证据 |

**重要约定**：
- 面向人类读者的方案、设计和实施文档放在 `docs/`。`project/agent/` 专用于 Agent 的进度记录和会话交接。
- 将阶段性改动和验证同步写到对应目录的 `PROGRESS.md`、`TEST_RESULTS.md` 和 `HANDOFF.md`。跨线回归按实际被测对象归档。例如开发实机 C++ 时运行的 `Sim/tests/unit` 记在 `sim/TEST_RESULTS.md`，C++ 验证记在 `real/TEST_RESULTS.md`。
- `Sim/HANDOFF.md` 保存 2026-12-04 之前的历史日志。当前仿真断点以 `project/agent/sim/HANDOFF.md` 为准。`Sim/AGENTS.md` 记录教学示例约定。

## 2. 项目范围与架构边界

- **主要工作目录**：`/home/cocla009/workspace/airplan_RL/Sim`（Python 仿真、任务系统、PPO 训练与评估）。
- **根目录 C++ 实机代码**（`CMakeLists.txt`、`modules/`、`libs/`、根 `config/`）：**默认不动、不新增、不修改**，除非用户明确提出实机代码需求。
- **核心设计文档**（`docs/总方案/`）：
  - `docs/总方案/project_framework.md` — 工程分层、import 边界、编码与测试规范
  - `docs/总方案/rl_mission_system_design.md` — 任务 A / B / C 接口契约、状态机与判定公式
  - `docs/总方案/rl_mission_implementation_plan.md` — 交付目标与验收口径
- **严格分层与 Import 边界**（由 `Sim/tests/unit/test_import_boundaries.py` 强制校验）：
  - `core/` → 仅可导入 `core/`
  - `contracts/` → `core/`, `contracts/`
  - `config/` → `core/`, `contracts/`, `config/`
  - `mission/`, `perception/`, `safety/` → 不得导入 `envs/` 或 Isaac/pxr
  - `envs/` → 编排层，负责连接后端与控制器/安全门/观测器
  - **禁止跨层 import**；改完代码必须跑全量单元测试验证 `test_import_boundaries.py`。

## 3. 本地环境与标准命令

### 3.1 Python / Conda 环境（本机）
- **Isaac Sim / PhysX 主环境**：`/home/cocla009/miniconda3/envs/airplan_SIM/bin/python`（含 `isaacsim` / `isaaclab` / `torch` / `stable-baselines3` / `pxr`，但不含 `pytest`）。
- **纯 CPU 单元测试命令**（借用 `aireplan_RL` 环境中的 `pytest` 包）：
  ```bash
  cd /home/cocla009/workspace/airplan_RL/Sim
  PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. \
    /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q
  ```
- 本机没有可用 Vulkan/RTX GPU 渲染（`omni.rtx` NVML 报错属预期），无头 PhysX 回归统一加 `--visualizer none`（默认 `--device cpu`）。正式 64-env GPU PPO 训练在云端执行。

### 3.2 最新正式模型权重
- **Task A**：`Sim/runs/ppo_a_vec_v10/final_model.zip`（`observation_v1_vel5`，`ego_velocity_scale = 5.0`）
- **Task B / Task C 导航+恢复+返航底座**：`Sim/runs/ppo_b_vec_v4/final_model.zip`（`observation_v2_vel5`，`ego_velocity_scale = 5.0`）

### 3.3 核心 PhysX 验收命令
- **Task C 无噪声全速域回归（蓝/红 × 5 / 12 / 18 / 20 m/s）**：
  ```bash
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
    /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_c_loop.py \
    --visualizer none --team blue --dart-speed 20.0 \
    --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_b_vec_v4/final_model.zip \
    --episodes 2 --require-pass
  ```
- **Task C Sim2Real 压测（40 ms 延迟 + 位置噪声 0.04 m@5m + 8% 丢帧 + VIO 漂移 `(0.25, -0.20, 0) m`）**：
  ```bash
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
    /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_c_loop.py \
    --visualizer none --team red --dart-speed 20.0 \
    --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_b_vec_v4/final_model.zip \
    --ekf-noise --ekf-pos-noise 0.04 --ekf-dropout 0.08 \
    --vio-drift-x 0.25 --vio-drift-y -0.20 \
    --episodes 4 --seed 0 --require-pass
  ```
- **统一交互式 3D Replay（Task A / B / C）**：
  ```bash
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
    /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_replay.py \
    --task C --team blue --visualizer kit --max-speed 6.0 --max-accel 5.0 \
    --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_b_vec_v4/final_model.zip
  ```

## 4. 不可违背的工程与 Sim2Real 红线

1. **红蓝双阵营对称**：所有任务与验收必须同时覆盖 `blue` 与 `red` 双阵营。
2. **SafetyGate 终裁不可绕过**：所有伺服/引导候选指令（`DownwardPBVSStrikeServo`、`DownwardLandingServo`、`DartInterceptGuidance`）必须在 `SafetyGate` 之前产生，并严格受 `POSE_LOST` / `FRONT_TOF_STOP` / `SECTOR_STOP` / `STRIKE_WINDOW_CLOSED` 最终裁决覆盖（`pose_lost` 必须零化水平/偏航/垂向速度并锁高）。
3. **无作弊 Sim2Real 观测边界**：
   - Task B 打击引导不得泄漏世界绝对坐标，须基于双目/前下视 PnP 相对坐标与 `DownwardLandingServo` 视觉地标；
   - Task C 飞镖观测器 `DartVisionEKFObserver` **严禁读取 `frame.dart_velocity_world`**，只能从带真实 FIFO 延迟与 3D 姿态投影的位置检测经 7 状态弹道卡尔曼滤波估计速度与重力加速度；
   - 降落确认必须满足物理接地接触力阈值（`contact_peak_n >= 0.15 N` 持续 `0.35 s`），不允许空中悬停判降落。
4. **不添加未授权的额外几何体或撞击护杠**：Task B 打击原生基地倾斜装甲板（`62.5°`、`z = 1.075 m`）；Task C 保护原生基地绿灯上方飞镖靶位（`z = 1.325 m`），且 `contact_surface: model`（使用真实机体碰撞体）。
5. **契约变更须同步测试**：凡新增或修改状态机、引导、观测或安全逻辑，必须同步补充纯 CPU 单元测试并保证全量通过。
