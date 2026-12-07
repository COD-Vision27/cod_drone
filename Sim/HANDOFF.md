# [已归档] RMUC 2027 无人机任务仿真 — 历史 AI Agent 交接文档（截至 2026-12-04）

> **注意**：本文件仅为 2026-12-04 及之前的历史研发日志归档，不再维护。  
> **新会话请阅读仓库根目录 `AGENTS.md` 与 `project/agent/HANDOFF.md` / `project/agent/PROGRESS.md`！**

更新：2026-12-04（已归档）  
适用仓库：`/home/cocla009/workspace/airplan_RL`  
主要工作目录：`/home/cocla009/workspace/airplan_RL/Sim`

---

## 0. 30 秒摘要

这是一个面向 RoboMaster RMUC 2027 的 micro150 无人机任务仿真与 RL 训练工程，包含三个任务：

- **A**：静态航点/避障导航；
- **B**：识别装甲板 → 大于 2 m/s 法向撞击 → 恢复 → 返航；
- **C**：仅凭前视视觉发现来袭飞镖 → 从非迎头方向主动撞击偏转 → 恢复 → 返航降落。

当前真实状态：

- **A**：**已完成闭环环境、奖励、三阶段课程与双阵营 Isaac Sim 联调**（`AController`、`AReward`、`MissionEnv` `Task.A` 分支、`ppo_a.yaml`、`train_ppo.py` 多阶段课程、`run_mission_a_loop.py`）；红/蓝双方基线在 `clear_short`（2/2，`t=11.25s`）与 `midfield_gantry`（4/4，`t=15.50~17.50s`）均 100% `TASK_COMPLETE`；3 阶段 768-step PPO smoke 训练与评估链路已跑通（完整收敛训练建议在云端进行）；
- **B**：**已完成 `contact_surface=model` 训练/课程/跨任务迁移底座**（`config/training/ppo_b.yaml`、`airplan_sim/training/transfer.py`、`BReward` 增加 `recovery_ok`/`return_reached`、`run_mission_b_loop.py` `--team`/`--model`）；已跑通 `A (100 维) -> B (128 维)` 权重迁移 + 三阶段课程 + `--n-envs 2 --team auto` 并行采样 smoke + 蓝/红 checkpoint 评估（待云端全量收敛）；
- **C**：**已完成 `contact_surface=model` 三阶段课程接线与双阵营训练/评估底座**（`ppo_c.yaml` 补齐 `fraction` 与 `n_envs: 2`、`CBackend` 支持 `dart_speed_mps=0.0` 静态预热及位姿重置、`run_mission_c_loop.py` `--team`/`--model`）；已跑通 `B -> C` 权重迁移 + 三阶段课程 PPO smoke + 蓝/红 checkpoint 评估（待云端全量收敛）；
- **地图**：**已完成同源视觉+全量碰撞重构与红/蓝双方语义提取**（`scripts/build/build_rmuc2027_map.py`）：
  - `rmuc2027_scene.usdc` 已直接基于官方 `d.geom_xpos/xmat` 世界变换生成（133 visual meshes + 118 side closures + 双侧 dock），无需 `rotateY(-90)`；
  - `rmuc2027_collision.usdc` 同源导入 56,882 官方碰撞几何（131 空间网格瓦片 802,976 三角面 + 2 凹凸地形 hfield + 双侧 dock 共 16 碰撞盒，去除 `LegacyCollision`）；
  - Isaac Sim PhysX 射线与可视化三角形对齐误差 `max_z_diff = 7.70 mm`，红/蓝双方 dock slot 落稳高度 `0.02475 m`、XY 漂移 `0.00000 m`；
  - 已补充红/蓝双色机库/基地/前哨站/飞镖发射站坐标（`map_metadata.json`），B/C 目标均为真实基地上方 AM11 大装甲板、支持 `teams.blue` 与 `teams.red`（Red 外向起点修正为 `slot_1` `(-1.03237595, -1.1366742, 1.78575)`、yaw `-135°`）。
- **训练与 Replay**：本地 `stable-baselines3 2.9.2` 可用；交互式 Replay 系统（`airplan_sim/eval/static_map.py`、`airplan_sim/eval/replay_session.py`、`scripts/build/build_nav_grid_2d.py`、`scripts/missions/run_mission_replay.py`）已落地并验通 2D 选点持续重规划、Task B `READY -> start_mission()` 实时速度遥测、Task C 空中悬停 `trigger_dart_launch()` 手动发射全链路；云端 `runs/cloud_v1` 已完成 Stage A（`stage_a/final_model.zip`，200k 步），Stage B 训练至 258,048 步并留存 `stage_b/checkpoints/ppo_b_249990_steps.zip`（碰撞瞬态发生 `depth_sectors._rotation` 异常中止，可断点续训）。
- **测试**：106 passed；
- **安全**：所有自主撞击/近障豁免都是 Sim-only，绝不能直接迁移实机。

**Step 1–4（地图 + A / B / C 全链路与多环境/串联流水线）已在本地搭建并 smoke 验通；下一步按 `run_cloud_pipeline.py` 同步并开启云端 RTX 4090 全量训练，最后进入 Step 5 sim2real。**

---

## 1. 硬约束（先读）

1. **只在 `Sim/` 内实现**  
   不要修改仓库根目录的实机代码、`modules/`、`libs/`、根 `config/`、根 `CMakeLists.txt`。当前工作全部在 `Sim/` 和 `docs/` 文档中。

2. **Sim-only 安全边界**
   - `sim_target_plate_exemption`
   - `sim_landing_zone_exemption`
   - `sim_dart_exemption`
   - `strike_probe_forward_m` / `probe_cross_m` 的隐形杆
   - C 的自动撞击/近障跳过

   这些是仿真专用机制，**不能**直接作为实机安全逻辑，也不能绕过真实安全门控。实机需要独立的安全门控后端、台架/隔离区试验、VIO/姿态恢复验证。

3. **模型接触面优先**
   - 正式 B/C 配置使用 `contact_surface: model`（模型/真实保护结构碰撞面）。
   - `contact_surface: probe` 只用于诊断；不能把诊断杆当成最终硬件，也不要把“加大杆子”当作解决方案。
   - 撞击姿态、接近方位、接触时机、接触点和撞击后恢复应由策略学习；不要写死一个接触点坐标。

4. **不要伪造结果**
   - 不要把 `DART_CONTACT` / `DART_DEFLECTED` 诊断结果当成 C 任务完成。
   - 不要把 probe 的 B PASS 当成裸模型/实机结论。
   - 训练前确认地图和起点是当前版本。

---

## 2. 环境与常用命令

### 2.1 本地

```bash
conda activate airplan_SIM
cd /home/cocla009/workspace/airplan_RL/Sim
```

本地环境已验证：

```text
Isaac Sim 6.2 / Isaac Lab 3.0
Python 3.12
torch 2.11.0+cu130
gymnasium 1.4.0
stable-baselines3 2.9.2
```

单元测试（pytest 安装在 `/tmp/step1_pytest`，不要装进 airplan_SIM）：

```bash
cd /home/cocla009/workspace/airplan_RL/Sim
PYTHONPATH=/tmp/step1_pytest:. conda run -n airplan_SIM python -m pytest -q tests/unit
# 当前: 91 passed
```

任务 A 导航/避障双阵营闭环（支持 `--stage clear_short|midfield_gantry|full_arena`、`--team blue|red|auto`、`--model <zip>`）：

```bash
conda run -n airplan_SIM python scripts/missions/run_mission_a_loop.py --visualizer none --device cpu --episodes 2 --team auto --stage clear_short --require-pass
conda run -n airplan_SIM python scripts/training/train_ppo.py --training-config config/training/ppo_a.yaml --device cpu --ppo-device cpu --total-timesteps 256 --output runs/ppo_a_smoke
```

任务 B 装配：

```bash
conda run -n airplan_SIM python scripts/checks/run_mission_b_assembly.py --visualizer none
# 当前: MISSION_B_OBSERVATION_ASSEMBLY_PASS
```

任务 C 校准：

```bash
conda run -n airplan_SIM python scripts/checks/run_mission_c_calibration.py --visualizer none --device cpu
# 当前: MISSION_C_CALIBRATION_PASS，10.15 s 命中板
```

完整 B / C 闭环：

```bash
conda run -n airplan_SIM python scripts/missions/run_mission_b_loop.py --visualizer none
conda run -n airplan_SIM python scripts/missions/run_mission_c_loop.py --visualizer none
```

注意：B/C 当前正式配置是 `contact_surface=model`，因此这两个 loop 不会走 probe 诊断路径；B 的旧 `MISSION_B_LOOP_PASS` 是 probe 结果，不是当前裸模型结果。

短 PPO 冒烟（本地，不用 GPU 训练）：

```bash
cd /home/cocla009/workspace/airplan_RL/Sim
conda run -n airplan_SIM python -m pytest -q tests/unit/training/test_ppo_smoke.py
```

### 2.2 云端 4090 / L40

云主机：

```bash
ssh -i ~/.ssh/airplan_cloud_ed25519 -p 30580 root@120.209.70.195
```

- 本机私钥：`~/.ssh/airplan_cloud_ed25519`；公钥已安装到云端 `root`。
- 云端硬件：NVIDIA L40 / 46 GB（容器配额 14 CPU 核 / 120 GB RAM）。
- 云端 Python 环境：
  `/root/gpufree-data/envs/airplan_SIM`
- 云端代码：
  `/root/gpufree-data/airplan_RL/Sim`
- 云端数据盘：
  `/root/gpufree-data`（约 49 GB 可用）、`/root/gpufree-share`（500 GB JuiceFS）
- 云端已部署与本地一致的 Isaac Sim / Isaac Lab / `stable-baselines3`；`sim_device=cpu`、`ppo_device=cuda:0`。

云端连接示例：

```bash
ssh -i ~/.ssh/airplan_cloud_ed25519 -p 30580 root@120.209.70.195
```

云端训练命令（确认同步后再跑）：

```bash
export ENV=/root/gpufree-data/envs/airplan_SIM
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
cd /root/gpufree-data/airplan_RL/Sim
$ENV/bin/python scripts/training/run_cloud_pipeline.py \
  --python-bin $ENV/bin/python \
  --n-envs 6 \
  --sim-device cpu \
  --ppo-device cuda:0 \
  --run-dir runs/cloud_v1
```

不要把云主机密码写进仓库或交接文档。

---

## 3. 当前地图状态（关键）

### 3.1 已导入什么

源文件：

```text
/home/cocla009/下载/rmuc2027/model.xml
/home/cocla009/下载/rmuc2027/assets/*.msh
```

这是从官方 `RMUC2027_V1.step` 派生的 MuJoCo MJCF，包含 131 个 visual mesh、56,898 个 collision geoms、两个 dock，以及 closure/ripple/surface repair。

已生成的运行时资产：

```text
Sim/assets/map/rmuc2027/rmuc2027_scene.usdc     # 同源真实世界坐标 visual USD（133 meshes + 118 closures）
Sim/assets/map/rmuc2027/rmuc2027_collision.usdc # 同源全量静态三角网/高度场/dock 碰撞 USD（131 瓦片, 56,882 geoms + 16 dock 盒）
Sim/assets/map/rmuc2027/map_metadata.json       # 从官方 XML/MSH 提取的红/蓝双色语义坐标与 slot 坐标
Sim/assets/scenes/micro150_rmuc2027_field.usda  # 当前 base scene（无 rotateY(-90)，无 LegacyCollision）
```

转换与验证链：

```bash
cd /home/cocla009/workspace/airplan_RL/Sim
python scripts/build/build_rmuc2027_map.py                 # 从 /home/cocla009/下载/rmuc2027 直接构建同源 visual + collision USD (~9.5s)
python scripts/checks/verify_rmuc2027_map.py --visualizer none --device cpu  # PhysX 射线 vs visual 对齐 + 双色 dock 落稳验证
```

### 3.2 当前 base scene 的真实做法

`Sim/assets/scenes/micro150_rmuc2027_field.usda` 目前包含：

1. **同源 field visual（`/World/Field`）**
   - 引用 `assets/map/rmuc2027/rmuc2027_scene.usdc`；
   - 保持 Z-up、米制真实世界坐标（无任何 `rotateY(-90)` 旋转补偿），同时显示官方 `rmuc2027_dock_positive_xy` 和 `rmuc2027_dock_negative_xy`。

2. **同源全量 collision（`/World/FieldCollision`）**
   - 引用 `assets/map/rmuc2027/rmuc2027_collision.usdc`，设为视觉隐藏（`visibility = "invisible"`）但完整参与 PhysX 物理；
   - 包含 `collision_geoms.xml`（2,929 box + 35,530 convex hull）、`surface_repair_geoms.xml`（18,303 convex hull）、`closure_geoms.xml`（118 side closure + 2 ripple heightfields），并按 2m×2m 合并为 131 个 `MeshCollisionAPI(approximation="none")` 瓦片；
   - 包含 `rmuc2027_dock_positive_xy` 与 `rmuc2027_dock_negative_xy` 各 8 个官方碰撞盒（底板、四周边框、内部十字隔板）。

3. **飞机起点（红/蓝双色 dock slot）**
   - 默认 base scene 停放于 **Blue dock (`positive_xy`) `slot_4`**：`(1.03237595, 1.1366742, 1.78575)`，yaw=+45°（`slot` 底面 `z=1.76`，相对十字隔板水平净空 `22.1 mm`，距底板 `1 mm` 落稳）；
   - **Red dock (`negative_xy`) `slot_1`**：`(-1.03237595, -1.1366742, 1.78575)`，yaw=-135°（外向 180° 镜像；原 `slot_4` yaw=+45° 朝向中央门架斜柱会触发近障误刹停）；`scene_builder.py` 与 `MissionConfig.teams` 支持 `--team blue/red/auto` 切换。

### 3.3 已提取的官方地图语义（`map_metadata.json`）

- 场地外框与围栏：`visual_001` 底板 `X ∈ [-14.0, 14.0], Y ∈ [-8.0016, 8.0016]`，`visual_004` 赛场侧边界 `X ∈ [-14.0, 14.0], Y ∈ [-7.5228, 7.5228]`；
- 红方（`-X` 侧）：
  - Dock (`rmuc2027_dock_negative_xy`)：中心 `(-1.03237595, -1.03237595, 1.6)`，`slot_1` 起点 `(-1.03237595, -1.1366742, 1.78575)`（yaw=-135°）
  - 基地上方 AM11 打击挂点：`(-11.465, 0.0, 1.30)`（`visual_129` CAD 中心 `(-11.61, 0, 1.29)`、法向 `+X`）
  - 前哨站 LED 顶部：`(-2.935, -3.899, 1.687)`；机库平台：`(-12.600, 4.667, 0.678)`
  - 飞镖发射口默认位置：`(-12.35, 6.71, 1.52)`（滑台 `visual_084` 前方安全净空区）
- 蓝方（`+X` 侧）：
  - Dock (`rmuc2027_dock_positive_xy`)：中心 `(1.03237595, 1.03237595, 1.6)`，`slot_4` 起点 `(1.03237595, 1.1366742, 1.78575)`
  - 基地上方 AM11 打击挂点：`(11.465, 0.0, 1.30)`（`visual_121` CAD 中心 `(11.61, 0, 1.29)`、法向 `-X`）
  - 前哨站 LED 顶部：`(2.935, 3.899, 1.687)`；机库平台：`(12.600, -4.667, 0.677)`
  - 飞镖发射口默认位置：`(12.35, -6.71, 1.52)`（滑台 `visual_072` 前方安全净空区）
- 验证结果：
  - `verify_rmuc2027_map.py`：`RMUC2027_MAP_VERIFY_PASS max_z_diff=7.70mm`，Blue/Red dock 重力静置 `height_above_slot=0.02475m, xy_drift=0.00000m`；
  - `run_mission_b_assembly.py --visualizer none --team blue/red`：双色均 `MISSION_B_OBSERVATION_ASSEMBLY_PASS`；
  - `run_mission_c_calibration.py --visualizer none --device cpu --team blue/red`：双色均 `t=9.95s, plate_hit=True, MISSION_C_CALIBRATION_PASS`（同时修复了 `VelocityEnv` 与 `CBackend` 对 5 ms 子步接触力峰值的捕获）。

---

## 4. 当前代码与配置状态

### 4.1 A/B/C 起点与双色支持

`a_nav.yaml`、`b_strike.yaml`、`c_intercept.yaml` 均已补全 `teams.blue` 与 `teams.red` 配置，并保持裸模型 `contact_surface: model`（无额外 probe 杆）：

```yaml
# Blue slot_4: [1.03237595, 1.1366742, 1.78575], yaw_rad: 0.7853981633974483
# Red  slot_1: [-1.03237595, -1.1366742, 1.78575], yaw_rad: -2.356194490192345
```

- **B 配置**：Blue 方从 `+X` dock 起飞打击红方基地上方 AM11 大板 `(-11.465, 0.0, 1.30)`（`normal=[1,0,0]`）；Red 方从 `-X` dock 起飞打击蓝方基地上方 AM11 大板 `(11.465, 0.0, 1.30)`（`normal=[-1,0,0]`），`contact_rect_m: [0.230, 0.127]`、`probe_forward_m: 0.0`；
- **C 配置**：Blue 方守护蓝方基地上方 AM11 `(11.465, 0.0, 1.30)` 拦截 `(-12.35, 6.71, 1.52)` 来袭飞镖；Red 方守护红方基地上方 AM11 `(-11.465, 0.0, 1.30)` 拦截 `(12.35, -6.71, 1.52)` 来袭飞镖，`probe_forward_m: 0.0, probe_cross_m: 0.0`。

### 4.2 B

- `contact_surface: model`（正式）；
- `strike.probe_forward_m: 0.13` 仅诊断；
- 旧 `MISSION_B_LOOP_PASS` 是 `contact_surface=probe` 的结果；
- 当前 B 正式模型路径尚未重新跑通。

### 4.3 C

- `contact_surface: model`（正式）；
- `probe_forward_m: 0.13`、`probe_cross_m: 0.15` 仅诊断；
- C 校准 PASS；
- C 状态机/视觉代理/后端/奖励/安全门控已实现；
- C 的 `CController` 当前有一些实验参数（`INTERCEPT_SIDE_OFFSET_M=0.40`、`INTERCEPT_TO_STRIKE_M=1.20`、`_side_sign` 翻转、STRIKE 在机体当前 x 横切），它们没有解决正式模型接触/恢复，不能当作最终控制律；
- 0.30 m 诊断杆得到过：
  ```text
  DART_CONTACT: side_ratio=0.573, force≈13.4 N
  DART_DEFLECTED: plate_miss≈7.49 m
  RECOVER 失败（旋转/掉高）
  ```
- 0.40 m 侧向偏移得到接触但 `VIOLATION_HEADON`；0.15 m 杆未形成接触。
- **C 仍未完成，不得标记 PASS。**

### 4.4 A

- 已实现完整 Task A 导航闭环（`airplan_sim/mission/a_controller.py` 中的 `AController` 与 `APhase`：`READY → TAKEOFF → NAVIGATE → COMPLETE / ABORT`）；
- 已实现 `AReward`（`airplan_sim/training/rewards.py`）与三阶段课程航点生成（`a_nav.yaml` `teams.blue/red.waypoint_stages`：`clear_short` / `midfield_gantry` / `full_arena`）；
- `MissionEnv`（`Task.A`）已接入动态阵营/起点切换（`VelocityEnv.set_spawn_pose()`、`allow_dynamic_spawn`）、多阶段 `options={"team", "stage"}` 与自动种子轮换；
- `config/training/ppo_a.yaml`、`scripts/training/train_ppo.py` 多阶段课程训练、以及 `scripts/missions/run_mission_a_loop.py` 闭环入口均已落地并通过 Isaac Sim 验证。

### 4.5 工程结构

```text
Sim/airplan_sim/
├── velocity_env.py          # 低层速度/高度/偏航 + 动态起点 + 可选 probe/额外刚体
├── envs/
│   ├── backend.py           # BackendFrame/协议/SmokeBackend
│   ├── scenario.py          # 确定性场景与 Task A 三阶段课程
│   ├── scene_builder.py     # A/B/C/marker/base scene
│   ├── isaac_backend.py     # 无人机+几何打击
│   ├── c_backend.py         # C 飞镖刚体/接触/偏转
│   ├── mission_env.py       # 固定任务环境（A/B/C）、安全、奖励、控制器
│   └── gym_env.py           # Gymnasium 适配
├── mission/
│   ├── a_controller.py      # A 状态机
│   ├── controller.py        # B 状态机
│   ├── c_controller.py      # C 状态机
│   ├── b_strike.py          # B 打击判定
│   ├── c_intercept.py       # C 接触/偏转判定
│   └── phases.py
├── perception/
│   ├── ideal.py
│   └── vision_proxy.py      # C 前视 FOV/距离/延迟代理
├── safety/gate.py
├── training/
│   ├── rewards.py           # A/B/C reward
│   ├── scripted_b.py
│   ├── scripted_c.py
│   └── ...
├── contracts/               # 100/128 维观测、动作、事件
└── config/schema.py, loader.py

Sim/config/
├── missions/a_nav.yaml, b_strike.yaml, c_intercept.yaml
├── training/ppo_a.yaml, ppo_c.yaml
└── assets/...

Sim/scripts/
├── build/                   # 资产转换、地图构建与场景生成
├── demos/                   # 机体查看器与基础飞行演示
├── missions/                # A/B/C 任务回合入口
├── checks/                  # 地图校验、场景装配与校准
└── training/                # PPO 训练入口

Sim/assets/
├── map/rmuc2027/            # 同源外观、全量静态碰撞 USD 与场地元数据
├── scenes/micro150_rmuc2027_field.usda
├── armor_am01/, armor_am11/, dart_dx_r1/
└── micro150/
```

### 4.6 关键契约

- 观测：A v1 100 维；B/C v2 128 维；
- 动作：3 维（前向/横向/偏航），固定模式限速；
- B/C 的 `contact_surface` 配置和 `StateEstimate`/`BackendFrame` 是当前版本；
- 不要改 schema 索引/观测长度而不升级 `schema_id`；
- `sim_target_plate_exemption` 等是 Sim-only。

---

## 5. 已验证结果与已知失败

### 5.1 已验证

```text
96 unit tests passed (含 transfer.py A->B->C 数值等价测试)
Task A clear_short 双阵营闭环: arrived_rate=1.000 (blue & red, t=11.25s, wp_dist=0.350m)
Task A midfield_gantry 双阵营闭环: arrived_rate=1.000 (blue & red 4 eps, t=15.50~17.50s, wp_dist=0.349m)
A -> B -> C 串联课程 PPO smoke (96+96+96 steps + 跨任务权重迁移): CLOUD_PIPELINE_DONE
B/C smoke checkpoint 蓝/红双阵营评估: MISSION_B_LOOP_DONE / MISSION_C_LOOP_DONE (正常出坞、识别并运行策略)
SubprocVecEnv 多进程采样 (--n-envs 2 --team auto, 隔离 XDG_CACHE_HOME): PASS (~65-68 FPS)
B 场景装配 (blue & red): MISSION_B_OBSERVATION_ASSEMBLY_PASS
C 无干预校准 (blue & red): MISSION_C_CALIBRATION_PASS
```

### 5.2 已知失败 / 待办

1. **云端全量收敛训练**：本地已完成 A/B/C 全流程与多进程 smoke 验证；需在云端 4090 跑完 A (`200k`) → B (`400k`) → C (`2M`) 全量收敛，确认正式 `contact_surface=model` 成功率与 10 m/s 实镖外推。
2. **云端 GPU PhysX**：C 校准在 `device=cuda:0` 时未命中板；`device=cpu` PASS。训练必须使用 `--device cpu` 的仿真物理，通过 `--n-envs` 提升采样吞吐（每个 worker 必须由 `train_ppo.py` 隔离 `XDG_CACHE_HOME`，否则会争抢 `~/.cache/ov/_cache.lock`）。
3. **云端 `Sim/` 同步**：开启云端后须先 `rsync` 同步本地最新 `Sim/` 再执行 `run_cloud_pipeline.py`。

---

## 6. 推荐工作顺序

### Step 1：完成地图与双色语义（已完成 ✅）

- 使用 `scripts/build/build_rmuc2027_map.py` 构建同源 `rmuc2027_scene.usdc` + `rmuc2027_collision.usdc`（56,882 geoms + 双侧 dock 16 碰撞盒）+ `map_metadata.json`；
- 移除 `LegacyCollision` 与 `rotateY(-90)`，`Micro150` 默认置于 dock `slot_4`（Red 外向切换至 `slot_1` yaw=-135°）；
- 补全红/蓝双色机库/基地上方 AM11 装甲板/飞镖发射点，完成 `verify_rmuc2027_map.py` 与双色 B 装配 / C 校准（`t=9.95s`）。

### Step 2：补 A 训练链路（已完成 ✅）

1. 完成 `MissionEnv` `Task.A` 分支、`AController`、`AReward` 与双阵营动态出生点切换；
2. 新增 `config/training/ppo_a.yaml`，扩展 `train_ppo.py` 支持 Task A 三阶段课程训练与 `scripts/missions/run_mission_a_loop.py` 评估入口；
3. 本地已完成 `clear_short` / `midfield_gantry` 双阵营 Isaac 闭环验收（`arrived_rate=1.000`）及课程 PPO smoke 训练+评估。

### Step 3：B 正式 model-only 搭建（已完成底座与 smoke ✅，待云端全量收敛）

1. 新增 `airplan_sim/training/transfer.py` 实现 `A (100 维) → B (128 维)` 函数保真零填充权重迁移与统一课程解析；
2. 新增 `config/training/ppo_b.yaml`（`contact_surface=model`、三阶段课程 `strike_align → midfield_strike → full_mission`），`BReward` 增加 `recovery_ok`/`return_reached` 里程碑奖励，`BController` 补齐双阵营重设及 dock 围框起降净空；
3. `run_mission_b_loop.py` 支持 `--team` / `--stage` / `--model` / `--episodes`；已在本地跑通 `A→B` 迁移 smoke 与蓝/红评估。

### Step 4：C 正式 model-only 搭建与多环境/云端流水线（已完成底座与 smoke ✅，待云端全量收敛）

1. `ppo_c.yaml` 补齐课程 `fraction`（`0.15/0.35/0.50`）与 `n_envs: 2`；`CController.reset()`、`ScenarioGenerator`、`CBackend` 支持双阵营切边与 `dart_speed_mps=0.0` 静态预热；
2. `train_ppo.py` 统一接入 `isaac_factory.py` 与 `SubprocVecEnv`（隔离 `XDG_CACHE_HOME` 消除 `_cache.lock` 锁死，支持 `--n-envs > 1` 同时采集蓝/红双阵营）；
3. 新增 `scripts/training/run_cloud_pipeline.py` 一键串联 `A → B → C` 训练与双阵营评估，已在本地跑通全串联 smoke。

### Step 5：sim2real

- 独立安全门控后端，不继承 Sim-only 豁免；
- 真实视觉、VIO、桨盘净空、质量/惯量、保护结构；
- 台架/隔离区撞击和恢复；
- 实机前不得直接使用当前自动撞击逻辑。

---

## 7. 云端注意事项

1. 先同步本地 `Sim/` 到云端（包括新地图资产、配置、代码）：
   - 同步 `Sim/assets/map/rmuc2027/` 下的外观、碰撞 USD 和元数据，以及 `Sim/assets/scenes/micro150_rmuc2027_field.usda`、旧 `field.usdc`、`assets/micro150`、`Sim/airplan_sim`、`Sim/scripts`、`Sim/config`、`Sim/pyproject.toml`。
2. 云端 Isaac 首次启动会编译 RTX shader；已缓存过一次，但新环境/新驱动仍可能重新编译。
3. 云端 GPU PhysX 和当前 CPU 基线不一致；C 校准必须先用 `--device cpu`。
4. 训练使用：
   ```text
   --device cpu --ppo-device cuda:0
   ```
5. `ppo_c.yaml` 的 2M 步按约 25 FPS 估计需要约 22 小时；当前只做代码/冒烟，正式训练前确认预算。
6. `stable-baselines3` 的 MlpPolicy 在 GPU 上收益有限；4090 主要被空闲，物理在 CPU。若追求吞吐，考虑多环境/更合适的策略网络，但先保证物理一致性。

---

## 8. 不要做的事

- 不要修改 `modules/`、`libs/`、根 `config/`、根 `CMakeLists.txt` 或实机代码。
- 不要恢复旧的 C scratch 训练，除非地图/起点已确认。
- 不要把 probe 结果当成 `contact_surface=model` 结果。
- 不要把 `DART_DEFLECTED` 诊断结果当成 C 任务 PASS。
- 不要放宽 `VIOLATION_HEADON` / `VIOLATION_WAIT` / 速度/入射角来“让它过”。
- 不要把 Sim-only 安全豁免复制到实机后端。
- 不要在未确认云端 `Sim/` 版本的情况下启动训练。
- 不要提交云主机密码、私钥内容或任何凭据。

---

## 9. 第一小时建议

1. 读：
   - `docs/总方案/rl_mission_system_design.md` 5.2 / 5.3 / 6.1 / 7；
   - `docs/总方案/rl_mission_implementation_plan.md` B/C；
   - `Sim/README.md` 地图/任务 B/C；
   - 本文件。
2. 跑：
   ```bash
   cd /home/cocla009/workspace/airplan_RL/Sim
   PYTHONPATH=/tmp/step1_pytest:. conda run -n airplan_SIM python -m pytest -q tests/unit
   conda run -n airplan_SIM python scripts/checks/run_mission_b_assembly.py --visualizer none
   conda run -n airplan_SIM python scripts/checks/run_mission_c_calibration.py --visualizer none --device cpu
   ```
3. 打开/检查：
   - `Sim/assets/scenes/micro150_rmuc2027_field.usda`
   - `Sim/assets/map/rmuc2027/rmuc2027_scene.usdc`
   - `Sim/config/missions/*.yaml`
4. 先修地图语义/碰撞和 dock collision，再决定 A/B/C 训练。
5. 不要直接开始 2M C 训练。

---

## 10. 需要用户确认的开放问题

- 官方完整 collision 从哪里获取/是否接受简化代理？
- 红方还是蓝方？positive/negative dock 选哪个？
- B 要打基地装甲还是前哨站装甲？
- C 的发射站/靶板具体模块坐标？
- 是否接受先以 visual + 近似 collision 训练，后续再替换？
- 云端训练预算/时间。

---

## 11. 关键命令速查

```bash
# 本地测试
cd /home/cocla009/workspace/airplan_RL/Sim
PYTHONPATH=/tmp/step1_pytest:. conda run -n airplan_SIM python -m pytest -q tests/unit

# B 装配
conda run -n airplan_SIM python scripts/checks/run_mission_b_assembly.py --visualizer none

# C 校准（必须 CPU 物理）
conda run -n airplan_SIM python scripts/checks/run_mission_c_calibration.py --visualizer none --device cpu

# B/C loop（当前正式 model 路径，预期不是 PASS）
conda run -n airplan_SIM python scripts/missions/run_mission_b_loop.py --visualizer none
conda run -n airplan_SIM python scripts/missions/run_mission_c_loop.py --visualizer none

# 云端
ssh -i ~/.ssh/airplan_cloud_ed25519 -p 30580 root@120.209.70.195
# 同步本地 Sim/ 到云端后，一键运行 A -> B -> C 串联训练与双阵营评估：
# OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y $ENV/bin/python scripts/training/run_cloud_pipeline.py --python-bin $ENV/bin/python --n-envs 6 --sim-device cpu --ppo-device cuda:0 --run-dir runs/cloud_v1
```

---

## 12. 2026-12-02 Task A 单进程 GPU 向量化与奖励重构里程碑（已同步本地与云端）

- **奖励函数重构（`airplan_sim/training/rewards.py`）**：修复 `AReward` 悬停刷分（`gamma=1.0` 无折现净距离势能，去掉 15m 截断与撞机 `next_potential=0` 漏洞），加入时间效率抵达奖励（`+40 + 15 * rem_frac`，路径越短越快得分越高）、前向机头对齐奖励（`heading_align_weight=0.04`）与空旷区侧移速度惩罚（`lateral_speed_penalty_weight=-0.04`，近障 `<1.1m` 豁免），贴合前视 60° 深度相机的真实飞行需求。
- **单进程 GPU 向量化栈（`airplan_sim/perception/batch_depth.py`, `airplan_sim/envs/vec_nav_env.py`）**：基于 `InteractiveScene` + `TiledCamera` + GPU `BatchDepthProjector` 实现与单环境数值等价的 64 并行 `VectorizedTaskAVecEnv`（L40 `cuda:0` 实测 `819–853 FPS`，显存仅 `6.4 GiB`，较旧 6 进程 CPU `52 FPS` 提速 **16 倍**），并支持 `mixed_arena` 混合阶段 + `nav_grid_2d.npz` 全场无碰撞随机目标采样与线性学习率衰减（`train_ppo.py`）。
- **Task A v2 实测结果（`runs/ppo_a_vec_v2/final_model.zip`，云端训练并已同步本地）**：
  - 标准 CPU `run_mission_a_loop.py` 三阶段确定性评估 **28/28 全部到达（100%）、0 碰撞、0 超时**：
    - `clear_short` (8 局)：`arrived_rate=1.000`，`t=3.15s–7.50s`，`mean_wp_dist=0.313m`
    - `midfield_gantry` (8 局)：`arrived_rate=1.000`，`t=7.75s–9.90s`，`mean_wp_dist=0.281m`
    - `full_arena` (12 局)：`arrived_rate=1.000`，`t=12.15s–16.00s`，`mean_wp_dist=0.254m`
  - 本地交互式 Replay（`MissionReplaySession`，已修复 `set_goal()` 到达后清除 `_terminated` 标志）连续点击 3 个未见过的随机 2D 地图坐标全部 `COMPLETE`（`0.249m / 0.302m / 0.255m`，前向巡航速度 `0.88–0.96 m/s`，侧向速度仅 `0.15–0.22 m/s`）。
- **Task A v4 抗摇摆 L1 稀疏平滑精调（`runs/ppo_a_vec_v4/final_model.zip`，云端训练并已同步本地）**：
  - 在 `AReward` 与 `compute_task_a_reward_batch` 加入纯非正 L1 动作变化率惩罚（`-0.04`）、空旷区 L1 侧移/偏航幅度惩罚（`-0.025`，近目标 `≤1.2m` 偏航 `-0.04`，近障 `<1.1m` 豁免）及 `-0.03 * |sin(hdg_err)|` 尖锐锁向，并配合 `init_action_std=0.25` 低噪声微调 `600k` steps。
  - 标准 CPU `run_mission_a_loop.py` 三阶段评估仍保持 **28/28（100%）到达、0 碰撞、0 超时**（`clear_short 0.287m` / `midfield_gantry 0.265m` / `full_arena 0.249m`，全场用时 `12.05s–15.85s` 较 v2 更短）。
  - 近目标（`<2m`）防抖定量对比（v2 -> v4）：侧移速度 `0.104 -> 0.019 m/s`（-81.7%），侧移动作 `0.135 -> 0.044`（-67.8%），机头航向误差 `6.4° -> 2.8°`（-56.3%），偏航变化率 `0.0146 -> 0.0117`（-19.9%），偏航翻转 `0.00`；连续 3 个未见 2D 地图随机点全部 `COMPLETE`。
- **Task A v5 高速直飞与无倒车严格对齐版（`runs/ppo_a_vec_v5/final_model.zip`，云端训练并已同步本地）**：
  - 修复 `vec_nav_env.py` 未按 `contracts/action.py:map_action` 截断负前向动作与合速度的隐藏不一致，并新增 `map_and_encode_nav_action_batch` 逐比特单测；
  - 将 `NAV_TRAIN` 速度包线提升至 `v_fwd_max=4.0 m/s, v_lat_max=1.0 m/s, yaw_max=1.5 rad/s, v_combined_max=4.0 m/s`（配合 `--max-speed 4.0 --max-accel 4.5`、`step_penalty=-0.08`、`time_efficiency_bonus=25.0`），保持 `NAV_FLIGHT=0.5 m/s` 实机首飞限制不动；
  - 重建 `0.70m` 膨胀 `nav_grid_2d.npz` + `replay_session.py` 中继航点直通前瞻跳过与大角度掉头原地转向/近障减速运动学包线，彻底消除绕大符停顿与大半径掉头撞前哨站问题。
  - 实测结果：标准 CPU 三阶段评估 **28/28（100%）到达、0 碰撞、0 超时**（`clear_short 2.50–3.85s` / `midfield_gantry 3.95–6.40s` / `full_arena 4.95–5.85s`，平均终点精度 **`0.163m`**）；本地 Replay 连续 4 段跨大符点击全部 `COMPLETE`（`3.70s / 4.95s / 5.75s / 5.65s`，`peak_v=4.03–4.07 m/s`，`final_d=0.041–0.166m`，`gate_stops=0`，`flips=0.00`）。
- **Task A v6 无地图抗漂移纯 PPO 底座（`runs/ppo_a_vec_v6/final_model.zip`，云端训练并已同步本地，将作为 B/C 权重迁移底座）**：
  - 在 `VectorizedTaskAVecEnv` 新增 `robust_arena` 阶段：40% 保留蓝/红起飞坪三阶段任务，60% 在全场无碰撞区随机空中起点 + 随机初始朝向 `[-π, +π]` + 跨大符遮挡目标，并注入随距离衰减的里程计漂移随机化（中段 `±0.45m` 位置、`±4°` 航向）；在 `AReward` 加入原生 `wrong_way_speed` 大角度掉头禁前冲惩罚与 `1.05m` 提前避障净距（`116 passed`）。
  - 实测结果：标准 CPU 三阶段评估 **28/28（100%）到达、0 碰撞、0 超时**（`clear_short 2.55–4.30s` / `midfield_gantry 4.05–4.70s` / `full_arena 4.80–5.75s`，`near|hdg_err|=2.4°`，`near|v_lat|=0.074 m/s`，`flips=0.00`）；**完全关闭 A\*（`--no-use-astar`，无全局地图）** 在本地 Replay 连续 4 段跨大符点击全部 `COMPLETE`（`3.35s / 4.15s / 5.30s / 5.15s`，`peak_v=4.02–4.03 m/s`，`gate_stops=0`，`final_d=0.186–0.235m`），且比开启 A\* 更快！
- **Task A v6 3D Kit 交互式 Replay 专项修复与 8 段穿大符验收（`airplan_sim/eval/replay_session.py`, `117 passed`）**：
  - **近目标左右摇摆根因修复**：`_sync_3d_target_marker()` 原在目标三维坐标 `(gx, gy, gz)` 处生成的空中实体球（`r=0.14m`）会被 Isaac RTX 深度相机当成真实障碍物，导致 PPO 在目标前左右躲避并反复触发 `SafetyGate`；现已改为贴地洋红色圆柱标记盘（`z=0.04m`，位于 `[-0.5, +0.5m]` 深度扇区带下方 `>1.2m`），叠加近目标 `<1.35m` 轻度航向锁定与侧向/偏航低通滤波，近目标 `<1.5m + 2.0s` 持续悬停滚转仅 `[-0.6°, +0.9°]`。
  - **起飞坪低高防磕碰**：`_apply_height_schedule()` 对 Task A 始终在 `TAKEOFF` 或距起飞坪 `<1.5m` 时保持 `z ≥ start_z + 0.30m`（不再因 PPO 模式跳过）。
  - **无图穿中心大符防撞与防安全门锁死**：`_apply_task_a_kinematic_envelope()` 升级为 24 扇区全视场主动牛顿制动（`v_fwd > v_safe` 时立即满刹车 `out[0]=0` 并保留满额 `4.5 m/s²` 减速度同时转向开阔侧）、无图模式（`--no-use-astar`）按 `3.0m` 深度视距与 `0.50m` 安全门物理制动上限限速 `3.12 m/s`（开启 `--use-astar` 保持 `4.0 m/s`）、不对称侧向排斥（消除左右同时 `<1.15m` 时把转向归零的 bug）及自适应避障换向滞回。
  - **本地 3D 同构 8 段无图压力测试（`flight_env` + `interactive_replay=True` + `--no-use-astar`）**：低高度起飞、近目标 2s 悬停、左右/对角穿大符及 `(-5,0)->(+5,0)` 10 米满速正面穿大符 **8/8 全部 `ARRIVED`、0 坠机、0 `SafetyGate` 锁死**（穿大符最小障碍间距 `0.80–0.83m`），官方无头演示 `REPLAY_DEMO_A_PASS`，单元测试 `117 passed`。
- **Task A v7 程序化多障碍/空中隧道训练与防锁死原地偏航脱困（`runs/ppo_a_vec_v7/final_model.zip`，云端训练并已同步本地，`119 passed`）**：
  - **防锁死原地偏航脱困（`airplan_sim/safety/gate.py`, `vec_nav_env.py`, `replay_session.py`）**：严格保留 `0.40 m / 0.50 m` 零平移撞障红线（`v_fwd=0, v_lat=0`）与 `POSE_LOST` 全三轴急停，同时在 `FRONT_TOF_STOP / SECTOR_STOP` 时保留原地偏航旋转，彻底消除贴障后永久冻死的死锁（本地 3D 实测贴前哨站 `0.41 m` 后仅 `0.15 s / 3 步` 即自动转开脱困）。
  - **程序化 3D 障碍与空中隧道课程（`airplan_sim/envs/procedural_obstacles.py`, `vec_nav_env.py`, `config/training/ppo_a_vec_v7.yaml`）**：基于 `RigidObjectCollectionCfg` 在 64 并行 GPU 环境内置 12 块可瞬移运动学碰撞体（6 立柱 + 4 墙/隧道侧板 + 2 顶底板，云端 L40 稳跑 `791–820 FPS`），覆盖 `rmuc_native (30%)` / `pillar_slalom (25%)` / `aerial_tunnel (25%)` / `baffle_wall (20%)`，从 v6 热启动训练 `2.6M` 步。
  - **实测对比（纯 PPO 无 Replay 护栏，32 局/类，`scripts/checks/eval_obstacle_course.py`）**：
    - `pillar_slalom`（密集立柱林）：**`31.2% -> 75.0%`**（+43.8%）
    - `aerial_tunnel`（3D 空中隧道）：**`90.6% -> 96.9%`**（31/32）
    - `rmuc_native`（原场地+跨大符）：`81.2%`（26/32）
    - `baffle_wall`（宽挡墙）：`3.1% -> 6.2%`（逐帧诊断定位根因：`AReward` 在 `1.05m < min_sec < 2.75m` 无超速制动惩罚，导致纯 PPO 贴到 `1.0m` 前仍维持 `act[0]=1.0` 满油门，超出 `3.0m` 深度视距的物理刹停距离）。
  - **标准基准与 3D Kit 同构验收（v7）**：标准 CPU 三阶段评估 **28/28（100%）到达、0 碰撞、0 超时**；本地 8 段无图 3D 穿大符压力测试 **8/8 全部 `ARRIVED`、0 坠机、0 死锁**；官方无头演示 `REPLAY_DEMO_A_PASS`。
- **Task A v8 敏捷纯 PPO 弧线绕障与去重护栏版（`runs/ppo_a_vec_v8/final_model.zip`，云端训练并已同步本地，`120 passed`）**：
  - **奖励升级（`rewards.py`, `mission_env.py`, `vec_nav_env.py`）**：新增仅针对正前方通航锥（列 `2..9`）`<2.65m` 的连续超速制动惩罚 `fwd_overspeed`（`-0.35 * (v_fwd - v_safe)`，侧边经过障碍不误伤），并在正前方有障时同步豁免航向/侧移/动作幅度惩罚，配合 `crash_penalty=-50.0` 与 `30% baffle_wall` 课程热启动训练 `1.8M` 步。
  - **拆除 Replay 笨重规则接管（`replay_session.py`）**：删除 `2.95m` 全视场急刹、`2.35m` 80% 转向覆写/10 步锁向与 `0.78` 盲飞限速，99% 飞行与绕障转向交还纯神经网络 PPO（仅留 `<1.35m` 柔和前向缓冲、`<0.58m` 原地偏航防锁死与近目标防抖）。
  - **纯 PPO 4 类障碍评测（v6 → v7 → v8，无 Replay 护栏，32 局/类）**：`aerial_tunnel` **`90.6% → 96.9% → 100.0% (32/32)`**，`baffle_wall` **`3.1% → 6.2% → 53.1% (17/32)`**，`pillar_slalom` `68.8%`，`rmuc_native` `81.2%`；标准 CPU 三阶段评估 **28/28（100%）到达、0 碰撞、0 超时**。
  - **本地 8 段无图 3D 穿大符实测（拆除重护栏后）**：**8/8 全部 `ARRIVED`、0 坠机、0 `SafetyGate` 触发**，全速巡航恢复 `4.01–4.10 m/s`；10 米满速正面穿大符耗时从 `7.75s → 4.40s`（`min_sec=1.94m` 丝滑大弧线绕行），`SETUP_FAR_LEFT` 从 `9.65s → 3.60s`（`min_sec=2.17m`），官方无头演示 `REPLAY_DEMO_A_PASS`。
- **Task A v9 第一步：训练/评估/Replay 统一「实测停距标定运动方向净空速度上界」（`runs/ppo_a_vec_v9/final_model.zip`，云端训练并已同步本地，`123 passed`）**：
  - **实测停距标定（`max_accel=4.5 m/s²`, 20 Hz）**：`2.0 m/s → 0.90 m`，`3.0 m/s → 1.67 m`，`3.51 m/s → 2.14 m`，`4.02 m/s → 2.67 m`（总滞后 `~0.20 s`，峰值减速度 `4.51 m/s²`）；据此落地共享模块 `airplan_sim/safety/clearance_envelope.py`（等宽扫掠碰撞管 `d·|sin(Δθ)| ≤ 0.45 m` 沿实际运动与动量方向连续限速，绝不接管 `yaw / v_lat` 转向），在 `vec_nav_env.py` 与 `mission_env.py` 100% 同构调用。
  - **256 局留出种子 `seed=777` 实测对照（v8 无上界 → v9 统一上界，64 局/类）**：
    - 全部 256 局**正面高速撞墙归零（`0/256`）**，总撞机降至 **`7/256 (2.7%)`**；
    - `baffle_wall`：到达 **`45.3% → 70.3% (45/64)`**，撞机 **`34/64 → 3/64`**，剩余失败全部转为 `TIMEOUT_STUCK (16/64)`；
    - `rmuc_native`：**`90.6% (58/64)`**（撞机 `1/64`，超时 `5/64`）；`aerial_tunnel`：**`96.9% (62/64)`**（撞机 `1/64`）；`pillar_slalom`：**`71.9% (46/64)`**（撞机 `2/64`，超时 `16/64`）；
    - 标准 CPU 三阶段评估：**28/28（100%）到达、0 碰撞、0 超时**。
  - **精准暴露出的唯一剩余瓶颈（为第二步提供铁证）**：高速撞墙已彻底解决，剩余失败 100% 集中在「低速停在宽墙/大符内角前，转头使障碍物移出 `60°` 视场后无记忆 MLP 立刻回正并反复贴墙犹豫（`TIMEOUT_STUCK` 38/256）」。
- **Task A v9 第二步：3 层机体中心局部滚动占据栅格与转头记忆引导（零重训，已同步本地与云端，`127 passed`）**：
  - **架构实现（`airplan_sim/perception/local_grid.py`, `batch_depth.py`, `backend.py`, `isaac_backend.py`, `mission_env.py`, `replay_session.py`）**：
    - `LayeredLocalRollingGrid`：以机体为中心的 `44×44`（`8.8 m × 8.8 m`, `0.20 m/格`）整数平移滚动栅格（无航向旋转模糊），保留 **3 个垂直高度层**（下层 `[-1.10, -0.35] m` / 飞行通航层 `[-0.35, +0.35] m` / 上层 `[+0.35, +1.10] m`，彻底防止把 3D 空中隧道顶底板压闭成墙）；
    - 直接由原始深度点云（非 24 扇区分位数）+ 短时相对里程计做 log-odds 融合、开阔射线自由空间雕刻与指数遗忘（`tau=6.0 s`，自然洗掉累积里程计漂移），在飞行通航层运行 `<0.4 ms/step` 8 邻域局部 A\* + 侧向滞回（`0.45 m`）与防穿墙脱困前瞻，**不改变 `100` 维 `ObservationV1` 契约且零全局地图（`--no-use-astar`）**。
  - **320 局留出种子 `seed=777` 全链路对照（v8 无上界 → v9 第一步速度上界 → v9 + 3 层局部滚动栅格，零重训，64 局/类）**：
    - `baffle_wall`（宽墙/L 形墙）：到达 **`45.3% → 70.3% → 93.8% (60/64)`**，撞机 `34 → 3 → 3`，超时 **`0 → 16 → 1`**；
    - `pillar_slalom`（密集立柱林）：到达 **`79.7% → 71.9% → 93.8% (60/64)`**，撞机 `13 → 2 → 4`，超时 **`0 → 16 → 0`**；
    - `aerial_tunnel`（3D 空中隧道）：到达 **`95.3% (61/64)`**，撞机 **`1/64`**，超时 `2`（3 层高度分治验证有效）；
    - `rmuc_native`（原场地+跨大符）：到达 **`87.5% (56/64)`**，超时 **`0/64`**（向量环境含起飞坪步 0 触发；首版 `96.9% / CRASH=1`；Replay 已按 `phase == "NAVIGATE"` 隔离起飞段）；
    - **4 类 256 局总计**：到达 **`78.9% (202/256) → 82.4% (211/256) → 92.6% (237/256)`**，**超时总计从 `38/256 (14.8%)` 暴降至 `3/256 (1.2%，-92.1%)`**；
    - **随时间累积相对里程计漂移专项压力测试（`baffle_wall + 0.08 m/s XY + 2.0°/s yaw` 随机游走）**：到达 **`95.3% (61/64)`**、撞机 `3`、**超时 `0/64`**，确认局部滚动栅格对累积相对漂移鲁棒无退化。
  - **本地 3D 同构验收（`v9 + LayeredLocalRollingGrid`，`--no-use-astar`）**：8 段压力测试 **0 坠机、0 `SafetyGate` 触发**（穿大符 3 段 `2.80–4.05 s`、`min_sec=1.84–2.59 m`，10 米满速正面穿大符 `4.50 s`），官方无头演示 **`REPLAY_DEMO_A_PASS`**（`peak=3.72 m/s`、`gate=none`），全量单测 **`127 passed`**。
- **Task A v10 第三步：独立观测版本 `observation_v1_vel5`（解除 `3–4 m/s` 速度饱和）+ 到达后防原地旋转悬停锁（`runs/ppo_a_vec_v10/final_model.zip`，云端训练并已同步本地，`130 passed`）**：
  - **版本化速度观测升级（`contracts/observation.py`, `training/transfer.py`, `mission_env.py`, `vec_nav_env.py`, `isaac_factory.py`, `train_ppo.py`, `run_mission_a_loop.py`, `run_mission_replay.py`）**：
    - 保留旧版 `observation_v1`（`3.0 m/s`）100% 兼容 `v1–v9` 旧模型，新增独立版本 `observation_v1_vel5` / `observation_v2_vel5`（`EGO_VELOCITY_SCALE_VEL5 = 5.0 m/s`，使 `3.0 m/s → 0.60`、`4.0 m/s → 0.80` 彻底解除饱和），并通过 `obs_schema.json` 自动识别模型尺度；
    - `load_ppo_with_transfer()` 新增首层 `obs[4:7]` 精确 `5/3` 列缩放，使 `v9 → v10` 热启动在 `|v| ≤ 3.0 m/s` 区间与旧策略逐比特函数等价、零冷启动跌落（`ppo_a_vec_v10.yaml`，云端 L40 训练 `1.507M` 步、`explained_variance = 0.952`）。
  - **根治到达后原地旋转（`eval/replay_session.py`）**：在交互式连续重定位模式下新增 `_goal_arrived_hold` 定点悬停锁（抵达最终目标 `dist_xy ≤ 0.38 m` 且 `speed_xy ≤ 0.65 m/s` 或触发 `TASK_COMPLETE` 即锁入 `[0, 0, 0]` 悬停，点击新目标自动解锁），并堵住 `<0.55 m` 微小过冲触发 180° 掉头旋转的漏洞；本地 3 段 5 秒持续悬停实测稳态偏航角速度 **`0.00 deg/s`**、5s 偏航漂移 **`0.44°–0.57°`**、稳态滚转 **`≤ 0.24°`**、落点精度 **`0.121–0.224 m`**。
  - **留出种子 `seed=777` 全链路对照（64 局/类，共 320 局，零全局地图）**：
    - **纯 `v10`（不挂局部栅格，仅解除 `3–4 m/s` 速度饱和）**：4 类 256 局到达 **`82.4% (v9) → 92.6% (237/256)`**、总撞机降至 **`5/256 (1.95%)`**（`baffle_wall 70.3% → 92.2% (59/64)`、`rmuc_native 93.8% (0 撞机)`、`pillar_slalom 71.9% → 85.9%`、`aerial_tunnel 98.4% (63/64, 0 超时)`）；
    - **`v10 + 3 层局部滚动栅格`（`NAVIGATE` 阶段隔离起飞坪）**：4 类 256 局 **`92.6% (237/256)`** 且总超时降至 **`3/256 (1.2%)`**（`rmuc_native 96.9% (62/64, 0 超时)`、`baffle_wall 92.2% (1 超时)`、`pillar_slalom 92.2% (2 超时)`、`aerial_tunnel 89.1% (0 超时)`）；**累积漂移 `baffle_wall+CUM_DRIFT` 保持 `95.3% (61/64, 0 超时)`**；
    - **标准 CPU 28 局三阶段基准（`--obs-schema auto`）**：**28/28（100%）到达、0 撞机、0 超时**（`clear_short 3.65–5.45s` / `midfield_gantry 3.45–5.10s` / `full_arena 4.75–5.80s`，`mean_wp_dist=0.234–0.266 m`），官方无头演示 **`REPLAY_DEMO_A_PASS`**（`peak=3.75 m/s`、`gate=none`）。

---

## 13. 2026-12-04 Task B 正式 `contact_surface=model` 单进程 GPU 向量化与蓝/红双队满分通关里程碑（已同步本地与云端）

- **正式无探杆 `contact_surface=model` 物理闭环根因修复（`isaac_backend.py`, `isaac_factory.py`, `mission/controller.py`, `mission_env.py`）**：
  - **实体撞击检测**：真实 `Micro150` 机身质心在撞击 AM11 装甲板表面时物理停在 `pdist = +0.047 m`（真实 PhysX 接触力 `57–76 N`）；将 `model` 模式的撞击触发改为**强制要求真实物理接触力 `min_contact_force_n = 2.0 N`** 且 `max_plane_distance_m = 0.14 m`（零空气误判，不放宽任何正式比赛撞击阈值 `v_min=2.0 m/s, incidence≤15°, rect=0.230×0.127 m, probe=0.0`）。
  - **撞后不掀翻 / 脱离基地顶檐吸壁**：RMUC2027 基地顶檐位于 `z ≈ 1.31–1.35 m`；更新 `BController._output()`：`OBSERVE/STRIKE` 瞄准 `plate_z - 0.05 = 1.25 m`（稳居 AM11 有效框 `[1.2365, 1.3635] m` 内且避开顶檐），`RECOVER` 降至 `plate_z - 0.25 = 1.05 m` 并向外退避 `0.80 m`，`RETURN` 在 `plate_clear < 0.85 m` 内保持 `1.05 m` 钻出基地屋檐后再爬升至 `2.04 m` 返航着陆。
  - **机巢出坞垂直保护对齐**：将 `in_landing_zone` 安全门豁免严格限定在 `RETURN / LAND` 阶段，并在 `OUTBOUND` 机巢起飞段（`z < takeoff_z + 0.16 m`）保持零水平平移直至越过机巢边缘，与 Task A `TAKEOFF` 行为 100% 一致。
- **单进程 64-env GPU 向量化 Task B 栈与防刷分奖励（`airplan_sim/envs/vec_strike_env.py`, `training/rewards.py`, `scripts/training/pretrain_b_bc.py`）**：
  - `VectorizedTaskBVecEnv` 在单进程 `InteractiveScene` + `TiledCamera` 上实现蓝/红交替 64 并行仿真（云端 L40 吞吐 `636–726 FPS`），与正式 CPU 场景 100% 几何同构（包含红/蓝基地目标 AM11 装甲板及左右 `y = ±0.60 m` 干扰装甲板）。
  - 重构 `BReward`（`gamma=1.0`、`potential_clip=None`、阶段切换航点重锚定、`STRIKE` 阶段超额速度塑形 `v_normal > 1.5 m/s` + 每步 `-0.20` 压迫 + 物理无效撞击即时终止），彻底封死慢速贴板刷分与超时悬停。
  - 两阶段训练流水线：先通过 `pretrain_b_bc.py` 用 `v10`（出坞/绕大符避障）+ 闭环几何专家（对准/撞击/恢复）采集纯成功轨迹做过滤 BC 预热（`runs/ppo_b_bc_init/model.zip`），再端到端纯 PPO 强化微调 `ppo_b_vec_v1`（`1.52M` 步）→ `ppo_b_vec_v2`（`900k` 步，补齐 3 板干扰几何与蓝/红双队平衡，末段 `ep_rew_mean = +81.2`, `explained_variance = 0.967`）。
- **Task B 正式交付模型：`runs/ppo_b_vec_v2/final_model.zip`（`observation_v2_vel5`，已同步本地与云端，SHA-256 校验一致）**：
  - **云端 64-env GPU 评估（`seed=777`，192 局）**：
    - `full_mission`（完整出坞-绕大能量机关-撞击-恢复-返航着陆）：**`64/64 (100.0%)` 完成**（蓝队 **`32/32`**，红队 **`32/32`**，合法撞击 **`64/64`**，`0` 无效撞击、`0` 坠机、`0` 超时）！
    - `midfield_strike`：**`58/64 (90.6%)` 完成**（蓝 `29/32`、红 `29/32`，合法撞击 `60/64`，`0` 坠机）。
  - **本地官方 CPU Isaac `run_mission_b_loop.py --obs-schema auto --require-pass` 蓝/红双队全阶段验收（全部 `MISSION_B_LOOP_PASS`，14/14 = 100%）**：
    - `blue` / `strike_align` (`2/2`)：`completed=1.000`, `strike_valid=1.000`, `v_norm=2.951 m/s`, `inc=9.78°`, `return_err=0.052 m` → **`MISSION_B_LOOP_PASS`**
    - `red` / `strike_align` (`2/2`)：`completed=1.000`, `strike_valid=1.000`, `v_norm=2.951 m/s`, `inc=9.78°`, `return_err=0.053 m` → **`MISSION_B_LOOP_PASS`**
    - `blue` / `midfield_strike` (`2/2`)：`completed=1.000`, `strike_valid=1.000`, `v_norm=2.935 m/s`, `inc=11.04°`, `return_err=0.029 m` → **`MISSION_B_LOOP_PASS`**
    - `red` / `midfield_strike` (`2/2`)：`completed=1.000`, `strike_valid=1.000`, `v_norm=2.935 m/s`, `inc=11.04°`, `return_err=0.030 m` → **`MISSION_B_LOOP_PASS`**
    - `blue` / `full_mission` (`3/3`)：`completed=1.000`, `strike_valid=1.000`, `v_norm=2.917 m/s`, `inc=12.07°`, `peak_contact=75.64 N`, `return_err=0.192 m`, `t=18.30 s`, `reward=+104.94` → **`MISSION_B_LOOP_PASS`**
    - `red` / `full_mission` (`3/3`)：`completed=1.000`, `strike_valid=1.000`, `v_norm=2.917 m/s`, `inc=12.08°`, `peak_contact=75.64 N`, `return_err=0.191 m`, `t=18.30 s`, `reward=+104.97` → **`MISSION_B_LOOP_PASS`**
  - 官方无头演示 `run_mission_replay.py --task B --model runs/ppo_b_vec_v2/final_model.zip --scripted-demo --visualizer none --device cpu` → **`REPLAY_DEMO_B_PASS`**；全量单测 **`135 passed`**。
  - **本地 3D Kit 交互式观看命令（旧竖板 v2）**：
    ```bash
    cd /home/cocla009/workspace/airplan_RL/Sim
    conda run -n airplan_SIM python scripts/missions/run_mission_replay.py \
      --task B --team blue --model runs/ppo_b_vec_v2/final_model.zip \
      --visualizer kit --device cpu
    ```

### 13.1 Task B v3 真实性三大升级：原场地上方 62.5° 斜面装甲板 + 4.0 m/s 高速返航 + 下视视觉标定精准入巢着陆（`runs/ppo_b_vec_v3/final_model.zip`，已同步本地与云端，`138 passed`）

针对 3D Kit 实机观感反馈的三项真实性问题，完成端到端升级并重新训练交付 **`runs/ppo_b_vec_v3/final_model.zip`**（`observation_v2_vel5`）：

1. **零额外刷板，直接俯冲撞击 RMUC2027 基地原生上方 62.5° 斜面装甲板（`b_strike.yaml`, `scene_builder.py`, `vec_strike_env.py`, `controller.py`, `landing_servo.py`, `velocity_env.py`, `isaac_backend.py`, `mission_env.py`）**：
   - 从 `build_strike_scene()` 与 `VectorizedTaskBVecEnv` 中彻底移除所有额外生成的 `armor_am11.usdc` 靶板与干扰板，直接对准 `rmuc2027_scene.usdc` / `rmuc2027_collision.usdc` 原生基地上方斜面装甲板（红方基地 `[-11.5942, 0.0, 1.3254]` / 蓝方基地 `[11.5926, 0.0, 1.3254]`，法向 `[±0.4617, 0.0, 0.8870]`，倾角 `62.5°`）；
   - `OBSERVE` 悬停于法向 `1.55 m` / `z = 2.70 m` 空中观测点，`STRIKE` 阶段通过 `compute_slanted_dive_vz()` 沿 3D 法向滑降线联动垂向速度（不修改 3 维动作契约、不放宽正式 `contact_surface=model` 判据 `probe=0.0, v_min=2.0 m/s, incidence≤15°, rect=0.230×0.127 m`），`RECOVER` 沿 `+normal` 垂直拉升至 `z ≈ 2.12 m`；
   - 在 `velocity_env.py` 与 `vec_strike_env.py` 底层混控新增 PX4/Betaflight 风格**滚转/俯仰优先偏航限幅（`≤30%` 单电机推力）+ 集体推力防饱和去耦合 + 大扰动（`tilt > 30°` 或 `|yaw_err| > 70°`）无奇异点减阶姿态恢复**，根治斜面高速撞击弹跳后的 `60°` 姿态锁死翻转，且在正常飞行区间与原 `SO(3)` 控制器逐比特等价。
2. **高速返航（`schemas/action.yaml`, `contracts/action.py`）**：
   - 将 `ActionMode.RETURN` 限速提升至 `v_fwd_max=4.0 m/s, v_lat_max=1.0 m/s, yaw_max=1.5 rad/s, v_combined_max=4.0 m/s`（与 `NAV_TRAIN` 对齐，保留 `NAV_FLIGHT=0.5 m/s` 实机首飞保护不动）；返航耗时从 v2 的 `~14 s` 压缩至 **`~5.8–6.0 s`**（实测返航巡航 `3.5–3.7 m/s`）。
3. **机巢起飞位视觉地标 + 下视相机视觉伺服精准对姿入巢（`mission/landing_servo.py`, `scene_builder.py`, `controller.py`, `mission_env.py`, `vec_strike_env.py`）**：
   - 在起飞机巢槽位表面（`z = takeoff_z - 0.024 m`）放置可见无碰撞高对比度视觉标定靶与绿色航向指示条（`/World/DockLandingMarker`），对齐精确 `takeoff_yaw`；
   - `RETURN` 高速飞至起飞点正上方 `+0.34 m`（水平误差 `≤ 0.45 m`、速度 `≤ 0.90 m/s`）即转入 `LAND`，由 `DownwardLandingServo` 模拟下视相机识别地标相对位姿 `(dx, dy, dz, dyaw)`：先在上方将水平误差收敛至 `≤ 4 cm` 且偏航回正至起飞前朝向（`≤ 3.5°`），再以 `0.38 m/s` 平稳垂直落入机巢槽位直至完全落稳（`xy ≤ 5.5 cm, |dz| ≤ 4.5 cm, |dyaw| ≤ 5.0°, speed ≤ 0.18 m/s` 持续 `0.35 s`）。
4. **Task B v3 全量验证结果（云端 Filtered BC `runs/ppo_b_bc_v3_init/model.zip` → PPO `ppo_b_vec_v3.yaml` `1.4M` 步，SHA-256 校验双端一致）**：
   - **云端 64-env GPU 评估（`seed=99`）**：
     - `full_mission`：**`64/64 (100.0%)` 完成**（蓝 **`32/32`**，红 **`32/32`**，合法撞击 **`64/64`**，`0` 坠机，`0` 超时，平均总耗时 **`16.36 s`**）；
     - `midfield_strike`：**`60/64 (93.8%)`**（蓝 `30/32`、红 `30/32`，合法撞击 `63/64`）；
     - `strike_align`：**`56/64 (87.5%)`**（蓝 `27/32`、红 `29/32`，合法撞击 `63/64`，`0` 坠机）。
   - **本地官方 CPU Isaac `run_mission_b_loop.py --obs-schema auto --require-pass`（`full_mission`，双队 `6/6 = 100%`）**：
     - `blue` (`3/3`)：`completed=1.000`, `strike_valid=1.000`, `v_norm=3.170 m/s`, `inc=8.46°`, `peak_contact=52.09 N`, **`return_err=0.011 m`**, 最终偏航 `+0.785 rad (+45.0° 精确还原起飞姿)`, `t=16.50 s` → **`MISSION_B_LOOP_PASS`**；
     - `red` (`3/3`)：`completed=1.000`, `strike_valid=1.000`, `v_norm=3.170 m/s`, `inc=8.46°`, `peak_contact=53.66 N`, **`return_err=0.011 m`**, 最终偏航 `-2.356 rad (-135.0° 精确还原起飞姿)`, `t=16.80 s` → **`MISSION_B_LOOP_PASS`**。
   - **本地官方无头演示 `run_mission_replay.py --task B --scripted-demo --visualizer none --device cpu`**：
     - `blue`：`REPLAY_DEMO_B_PASS final_phase=COMPLETE peak_speed=4.05 return_err=0.011 m`；
     - `red`：`REPLAY_DEMO_B_PASS final_phase=COMPLETE peak_speed=4.04 return_err=0.011 m`。
   - **本地 3D Kit 交互式观看命令（历史 v3，旧飞镖上靶 `z=1.325 m`）**：
     ```bash
     cd /home/cocla009/workspace/airplan_RL/Sim
     conda run -n airplan_SIM python scripts/missions/run_mission_replay.py \
       --task B --team blue --model runs/ppo_b_vec_v3/final_model.zip \
       --visualizer kit --device cpu
     # 红队改为 --team red；进入 3D 画面后按 G 键一键启动
     ```

### 13.2 Task B v4 基地真无人机斜面装甲板修正（`z=1.075 m`）+ 4 项 Codex P0/P1 安全与验收修复（`runs/ppo_b_vec_v4/final_model.zip`，已同步本地与云端，`142 passed`）

针对用户实测指出的目标板位置误选（v3 命中了绿灯上方的飞镖目标 `z=1.325 m`）及 Codex 审计提出的 4 项 P0/P1 安全与验收问题，完成端到端修复与重训交付 **`runs/ppo_b_vec_v4/final_model.zip`**（`observation_v2_vel5`）：

1. **修正目标为基地真正无人机倾斜装甲板（`config/missions/b_strike.yaml`）**：
   - 将目标从绿灯（`visual_124`, `z=1.242 m`）上方的飞镖目标（`z=1.3254 m`）切换至绿灯正下方带红/蓝发光灯条的基地斜面装甲板（`visual_125` + `visual_126`/`visual_118`，`elev=+62.5°`）：
     - 红方基地（蓝队目标）：`[-11.4446, 0.0, 1.0750]`，法向 `[+0.4618, 0.0, +0.8870]`；
     - 蓝方基地（红队目标）：`[+11.4430, 0.0, 1.0750]`，法向 `[-0.4618, 0.0, +0.8870]`；
     - 观测悬停点：`standoff_m = 1.55`, `height_m = 2.45`（沿 3D 法向通道射线校验 100% 无遮挡，正式 `contact_surface=model` 判据 `probe=0.0, v_min=2.0 m/s, incidence≤15°, rect=0.230×0.127 m` 与 `NAV_FLIGHT=0.5 m/s` 均未放宽）。
2. **P0 — `LAND` 阶段安全门最终裁决覆盖降落伺服（`envs/mission_env.py`, `envs/vec_strike_env.py`, `mission/landing_servo.py`）**：
   - 将 `DownwardLandingServo` 输出改为进入最终安全裁决前的候选指令；当发生 `pose_lost` / 位姿无效时，最终安全裁决同时清零水平速度与偏航角速度 `(0.0, 0.0, 0.0)`、清除垂向俯冲覆盖 `target_vz = None`、调用 `landing_servo.pause_descent(cur_z)` 将目标高度冻结在当前 `z`，并在单测中直接断言后端收到的实际命令。
3. **P1 — 下视地标丢失防盲降与重新锁定机制（`mission/landing_servo.py`, `envs/vec_strike_env.py`）**：
   - 地标 `visible=False` 首帧即冻结 `target_z`（`0.0 m` 下调）并清零水平/偏航指令；连续丢失达到 `LANDING_MARKER_MAX_LOST_S = 0.15 s` 后置 `descending = False`，恢复后需连续 `LANDING_MARKER_REACQUIRE_HITS = 3` 帧有效对齐观测才恢复下降（CPU/GPU 镜像一致，覆盖短时遮挡、持续 5 帧遮挡、恢复三种回归测试）。
4. **P1 — “位姿对齐”与“已物理落稳”分离判据（`mission/landing_servo.py`, `mission/controller.py`, `envs/mission_env.py`, `envs/vec_strike_env.py`）**：
   - 机巢降落（`require_dock_contact=True`）要求 `pose_aligned`（位置/朝向/速度）与 `grounded`（持续机巢物理接触力 `contact_peak_n >= LANDING_SEATED_MIN_CONTACT_N = 0.15 N`）同时持续 `0.35 s` 才触发 `LANDED -> COMPLETE`（悬停在停靠位上方 3 cm 接触力 `0.0 N` 永不误判落地；着陆阶段温和下压至 `takeoff_z - 0.35 m` 产生 `~0.31 N` 稳定接地力；CPU/GPU 使用一致判据）。
5. **P1 — Task B 回放演示严格 PASS 门控（`eval/replay_session.py`, `scripts/missions/run_mission_replay.py`）**：
   - 新增 `evaluate_task_b_demo_outcome()`：仅当 `final_phase == "COMPLETE"` 且观测到真实 `EventType.LANDED` 事件时才输出 `REPLAY_DEMO_B_PASS`；`ABORT`/超时/耗尽步数/缺失 `LANDED` 均向 stderr 输出 `REPLAY_DEMO_B_FAIL <reason>` 并以非零退出码终止。
6. **Task B v4 全量验证结果（云端 Filtered BC `runs/ppo_b_bc_v4_init/model.zip` → PPO `ppo_b_vec_v4.yaml` `1.4M` 步，SHA-256 校验双端一致）**：
   - **单元测试**：`pytest -q tests/unit` → **`142 passed`**（含上述 4 项 P0/P1 回归测试，本地与云端均通过）；
   - **云端 64-env GPU 评估（`seed=77`）**：
     - `full_mission`：**`64/64 (100.0%)` 完成**（蓝 **`32/32`**，红 **`32/32`**，合法撞击 **`64/64`**，`0` 坠机，`0` 超时）；
     - `midfield_strike`：**`63/64 (98.4%)`**（蓝 `31/32`、红 `32/32`，合法撞击 `63/64`，`0` 坠机，`0` 超时）；
     - `strike_align`：**`57/64 (89.1%)`**（蓝 `29/32`、红 `28/32`，`0` 坠机，`0` 超时）。
   - **本地官方 CPU Isaac `run_mission_b_loop.py --obs-schema auto --require-pass`（`full_mission`，双队 `6/6 = 100%`）**：
     - `blue` (`3/3`)：撞击点 `(-11.447, 0.022, 1.076)`（真值 `z=1.075 m` 偏差 `1.4 mm`），`v_norm=3.321 m/s`, `inc=4.45°`, `peak_contact=47.87 N`, **`return_err=0.001 m`**, 最终偏航 `+0.786 rad (+45.0°)`, `t=15.60 s` → **`MISSION_B_LOOP_PASS`**；
     - `red` (`3/3`)：撞击点 `(+11.446, -0.022, 1.076)`（真值 `z=1.075 m` 偏差 `1.5 mm`），`v_norm=3.321 m/s`, `inc=4.45°`, `peak_contact=68.20 N`, **`return_err=0.001 m`**, 最终偏航 `-2.356 rad (-135.0°)`, `t=15.70 s` → **`MISSION_B_LOOP_PASS`**。
   - **本地官方无头演示 `run_mission_replay.py --task B --scripted-demo --visualizer none --device cpu`（严格验收门）**：
     - `blue`：`REPLAY_DEMO_B_PASS final_phase=COMPLETE peak_speed=4.05 return_err=0.0011 m`（含 `16.1s LANDED` 完整 6 阶段事件）；
     - `red`：`REPLAY_DEMO_B_PASS final_phase=COMPLETE peak_speed=4.05 return_err=0.0011 m`（含 `16.4s LANDED` 完整 6 阶段事件）。
   - **本地 3D Kit 交互式观看命令（最新交付 v4 / 方案 A Sim2Real）**：
     ```bash
     cd /home/cocla009/workspace/airplan_RL/Sim
     conda run -n airplan_SIM python scripts/missions/run_mission_replay.py \
       --task B --team blue --model runs/ppo_b_vec_v4/final_model.zip \
       --visualizer kit --device cpu
     # 红队改为 --team red；进入 3D 画面后按 G 键一键启动
     ```

### 13.3 Task B 方案 A Sim2Real 架构升级：前视+下视 PnP 融合观测 + 纯相对坐标下视 PBVS 撞击伺服（`147 passed`）

面向实机部署（前视+下视双相机 PnP 相对位姿解算 → 飞抵基地上方 → 下视辅助定位撞击），落地分层解耦架构 **方案 A**（保留 `ppo_b_vec_v4/final_model.zip` 负责 `OUTBOUND` 高速避障、`RECOVER` 撞后姿态恢复与 `RETURN` `4.0 m/s` 高速返航；`OBSERVE/STRIKE` 切换为双相机 PnP + 纯相对坐标下视 PBVS 撞击；`LAND` 维持下视地标伺服 + 物理接地确认）：

1. **双相机 PnP 融合观测代理（`airplan_sim/perception/dual_cam_pnp.py`）**：
   - `DualCamPnPObserver` 实现标准 `TargetObserver` 接口（`b_strike.yaml` 切换为 `detector_mode: sim_vision`、`strike.control_mode: pbvs_downward`），支持通过 `CameraMountSpec` / `DualCamPnPConfig` 自由配置前视/下视相机安装俯仰角、HFOV/VFOV、有效测距、距离平方 PnP 噪声、法向角噪声、FIFO 视觉延迟队列与运动模糊随机丢帧；
   - 按逆方差融合前视与下视 3D 机体系 PnP 相对位姿，同时输出零全局漂移的 `PlateRelativeEstimate` 与标准 `PlateReport(source=SIM_VISION)`；
   - **实机硬件选型关键发现**：四旋翼向 `62.5°` 斜面加速俯冲时会产生 `~25°` 机头下俯，若下视相机 `-90°` 绝对垂直且半视场仅 `52°`，目标会在加速瞬间擦出前边缘（`27.5° + 25° = 52.5° > 52°`）；默认采用典型 `115°` 广角镜头并微前倾 `-78°`（兼顾正下方机巢地标视野与俯冲 `> 20°` 视场余量）。
2. **纯相对坐标下视 PBVS 撞击伺服（`airplan_sim/mission/strike_servo.py`, `mission/landing_servo.py`, `envs/mission_env.py`, `envs/vec_strike_env.py`）**：
   - `DownwardPBVSStrikeServo` 与 `compute_slanted_dive_vz_relative()` 彻底去除世界坐标依赖，仅消费机体水平系相对 PnP 位姿 `(pos_bh_m, normal_bh, age_s)` 与机体系速度 `vel_bh_mps`，并内置基于机体系速度的延迟补偿（`p_bh - vel_bh * age_s`）；
   - 分两步执行：① 未入下视锁定时以融合 PnP 引导飞至目标斜上方对准法向轴；② 下视锁定且横向/高度/偏航对齐后，以 `STRIKE_DIVE_NORMAL_SPEED_MPS = 2.95 m/s`（水平约 `1.36 m/s`，稳居四旋翼重力约束垂向加速包线内）沿 `62.5°` 法向俯冲；
   - **安全与观测有效期硬边界**：CPU/GPU 均在 `SafetyGate` 最终裁决前生成候选指令；`POSE_LOST`、`FRONT_TOF_STOP`/`SECTOR_STOP`、`STRIKE_WINDOW_CLOSED` 或 PnP 丢帧均强制清零水平/偏航指令、清除 `target_vz` 并冻结高度在当前 `z`（持续丢帧 `>= 0.15 s` 后需连续 `3` 帧重锁定）。
3. **本地全量验收与 Sim2Real 压力对照结果（真实 CPU Isaac PhysX + `ppo_b_vec_v4`）**：
   - **单元测试**：`pytest -q tests/unit` → **`147 passed`**（新增 [test_dual_cam_pbvs_strike.py](tests/unit/mission/test_dual_cam_pbvs_strike.py) 覆盖双相机交接、32 cm VIO 漂移零误差不变性、50 ms 延迟队列、3 帧重锁定与 P0/P1 安全门裁决）；
   - **标称 `full_mission` 双队验收（`run_mission_b_loop.py --require-pass`）**：
     - `blue` (`2/2`)：撞击点 `(-11.433, -0.004, 1.069)`、**`incidence = 1.75°`**（优于纯 RL 的 `4.45°`）、`v_norm = 3.09 m/s`、`t = 16.05 s`、`return_err = 0.001 m`、`yaw = +0.785 rad` → **`MISSION_B_LOOP_PASS`**；
     - `red` (`2/2`)：撞击点 `(+11.418, +0.005, 1.062)`、**`incidence = 1.75°`**、`v_norm = 3.09 m/s`、`t = 15.95 s`、`return_err = 0.001 m`、`yaw = -2.356 rad` → **`MISSION_B_LOOP_PASS`**；
   - **官方严格回放演示（`run_mission_replay.py --task B --scripted-demo`）**：
     - `blue`：`REPLAY_DEMO_B_PASS final_phase=COMPLETE peak_speed=4.05 return_err=0.0013 m`；
     - `red`：`REPLAY_DEMO_B_PASS final_phase=COMPLETE peak_speed=4.05 return_err=0.0013 m`；
   - **Sim2Real 恶劣工况对照测试（真实 PhysX）**：
     - 方案 A（`32.6 cm` 全局 VIO 漂移 `[+0.25, -0.20, +0.06] m` + PnP 噪声 + `50 ms` 延迟 + `5%` 丢帧）：合法撞击 **`4/4 (100%)`**，`mean_z = 1.076 m`、`mean_v = 3.14 m/s`、`mean_inc = 7.94°`；
     - 旧版世界坐标 RL + `IdealObserver`（同等 `32.6 cm` 全局 VIO 漂移）：合法撞击 **`0/4 (0%)`**；
     - 方案 A `full_mission`（PnP 噪声 + `50 ms` 延迟 + `8%` 原始无滤波丢帧）：`2/3` 完整通关（`mean_z = 1.076 m`、`mean_v = 3.27 m/s`、`mean_inc = 4.60°`）。
   - **云端 64-env GPU 方案 A 批量验收（`seed=88`，`ppo_b_vec_v4` + GPU 镜像下视 PBVS）**：
     - `full_mission nominal`：**`64/64 (100.0%)` 完成**（蓝 **`32/32`**，红 **`32/32`**，合法撞击 **`64/64`**，`0` 坠机，`0` 超时）；
     - `midfield_strike nominal`：**`63/64 (98.4%)` 完成**（蓝 `32/32`、红 `31/32`，合法撞击 **`64/64 (100.0%)`**，`0` 坠机）；
     - `strike_align nominal`：**`51/64` 完成**（合法撞击 `55/64`，`0` 坠机）；
     - `full_mission noise+5%drop`（无滤波原始噪声 + 5% 单帧直接冻结）：合法撞击 `43/64 (67.2%)`、完成 `37/64`（验证实机感知融合层需采用 EKF/运动外推平滑噪声并桥接 1–2 帧短暂运动模糊，同时保留 `>= 0.15 s` 持续丢帧硬冻结安全门）。
