# RMUC 2027 micro150 交互式 Replay 可视化验证实施全流程方案

版本 0.1 · 2026-12-02  
适用仓库：`/home/cocla009/workspace/airplan_RL`  
关联文档：[rl_mission_system_design.md](file:///home/cocla009/workspace/airplan_RL/docs/总方案/rl_mission_system_design.md)、[rl_mission_implementation_plan.md](file:///home/cocla009/workspace/airplan_RL/docs/总方案/rl_mission_implementation_plan.md)、[HANDOFF.md](file:///home/cocla009/workspace/airplan_RL/Sim/HANDOFF.md)

---

## 1. 目标与核心需求

在云端训练产出 `A / B / C` 的 PPO 模型权重（`final_model.zip`）后，本机（RTX 3060 Laptop / 桌面环境）需要一套**实时、可交互的 Isaac Sim Replay 系统**，用于直观验证训练模型的实际飞行与任务表现，而不是只看离线日志数字。

按任务划分，交互式 Replay 必须完整满足以下三类现场操作与可观测需求：

| 任务 | 初始状态 | 人工交互控制 | 核心过程表现 | HUD 必显实时数据 |
| --- | --- | --- | --- | --- |
| **A：点选航点避障导航** | 停放于红/蓝 Dock（`slot_1` / `slot_4`），按键起飞或首次点击即起飞 | **在地图上鼠标点一个点**（可连续多次改点，支持高度微调；可选直指目标或结合官方静态地图切分稀疏拐点） | 加载 Task A PPO 模型飞向目标点，过程中实时依据前视 24 扇区深度与前 ToF 自动减速/绕行避障，抵达后悬停等待下一次点选 | 当前位置 `(x, y, z)`、实时速度、目标点坐标与距离、前 ToF、24 扇区最近净空、`SafetyGate` 拦截原因 |
| **B：按键触发打击并返航** | 停放于起飞 Dock，处于待命状态（`READY`） | **按指定按键**（如 `G` / UI「开始打击」按钮）后开始执行整套任务 | 自动起飞 → `OUTBOUND` → `OBSERVE` 识别靶板 → `STRIKE`（>2 m/s 撞击）→ `RECOVER` 恢复姿态 → `RETURN` 飞回起飞点 → `LAND` | **全程实时速度**（`|v|`、水平速度 `|v_xy|`、机体系前向速度、对板法向速度）、入射角、当前阶段 `phase`、撞击峰值力与有效判定、返航误差 |
| **C：空中待机按键发镖拦截** | **飞机已处于空中起飞悬停/巡航待命状态**（位于 `SEARCH` 观察悬停点，不触发超时中止） | **按指定按键**（如 `F` / UI「发射飞镖」按钮）手动触发飞镖从对侧发射口射出 | 飞镖按设定速度（`2 / 5 / 10 m/s` 可选）飞向被保护装甲板；飞机仅靠前视视觉发现飞镖 → 侧向拦截撞击偏转 → `VERIFY` → `RECOVER` → 返航降落 | 当前阶段 `phase`、飞镖激活状态与速度、视觉捕获/FOV 有效状态、TTC、`side_ratio`、飞镖距板最小距离 `min_plate_dist`、自身实时速度与返航误差 |

> **约束**：所有交互触发、静态地图底图与豁免逻辑均仅保留在 `Sim/` 内，不修改仓库根目录实机 C++ 代码（`modules/`、`libs/`、根 `config/`、`CMakeLists.txt`），且不放宽 [gate.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/safety/gate.py) 与任务判定阈值。

---

## 2. 现状缺口分析（对照当前代码）

基于当前已落地的 `Sim/` 模块，直接支持 Replay 前需要补齐以下 5 个明确缺口：

1. **A 任务连续改点与“悬停待机”支持不足**
   - 现状：[AController](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/mission/a_controller.py) 抵达目标点（距离 `<= 0.35 m` 且速度 `<= 0.50 m/s`）后直接切入 `APhase.COMPLETE` 并使 `MissionEnv` 置 `terminated=True`，只能在 `reset()` 时重新指定航点。
   - 需求：Replay 模式下需支持**在线重设航点**（`retarget_waypoint(xyz)`），到达后保持安全悬停等待用户下一次点击，无需重启 Isaac 场景。

2. **B 任务缺乏“等待按键起飞”门控与全过程速度直显**
   - 现状：[BController.reset()](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/mission/controller.py) 会立刻进入 `BPhase.OUTBOUND`，且现有 [run_mission_b_loop.py](file:///home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_b_loop.py) 仅在终端按阶段切变时打印日志，无 `--visualizer kit` 实时速度仪表盘与按键触发等待态。
   - 需求：需要支持初始静止停留在 Dock（等待触发键才开始 `OUTBOUND`），并以 20 Hz 刷新实时速度曲线/数值（含法向接近速度、是否满足 `v_min >= 2.0 m/s`）。

3. **C 任务只支持 `launch_delay_s` 自动发射，且 `SEARCH` 有 20 s 超时**
   - 现状：[CBackend](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/envs/c_backend.py) 仅通过 `self._now_s >= self._launch_delay_s` 自动赋予飞镖初速度；同时 [c_intercept.yaml](file:///home/cocla009/workspace/airplan_RL/Sim/config/missions/c_intercept.yaml) 与 [CController](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/mission/c_controller.py) 规定 `SEARCH` 阶段超时 `search_s: 20.0`，等待按键超过 20 秒会被判 `DEADLINE_EXCEEDED`。
   - 需求：
     - `CBackend` 增加**手动发射模式**（`manual_launch=True` + `trigger_launch()`）；
     - `CController` 增加交互待机模式（未发射前不计 `SEARCH` 超时）；
     - Replay 启动 C 时**先自动完成起飞攀升并稳定悬停在空中观察点**（`search_waypoint_world`），向用户提示 `READY: 按 F 发射飞镖` 后进入人工等待状态。

4. **缺乏图形化交互地图点击选点与实时 HUD**
   - 现状：[view_airframe.py](file:///home/cocla009/workspace/airplan_RL/Sim/scripts/demos/view_airframe.py) 仅是静态 Open3D 网格查看器，无法驱动 PhysX 与深度传感器；现有 `run_mission_*_loop.py` 均为无界面/命令行运行，不支持鼠标点击地图坐标、键盘发指令与同屏遥测 HUD。

5. **A 任务在有先验全局地图时的可选拐点辅助**
   - 现状：若用户点击大型障碍（中央门架、基地墙体）正背面的坐标，纯 60° 前视深度局部 PPO 策略没有全局拓扑记忆，可能绕行超时。
   - 需求：利用已生成的 [map_metadata.json](file:///home/cocla009/workspace/airplan_RL/Sim/assets/map/rmuc2027/map_metadata.json) 与 `rmuc2027_collision.usdc` 离线/启动时构建 2D 可通行栅格，在 Replay UI 中提供开关：**「直飞点选（纯局部避障）」** vs **「全局静态 A* 稀疏拐点 + 局部 RL 避障」**，两种能力都可现场对比。

---

## 3. 总体架构设计

采用 **「Isaac Sim 主视口（3D 实时物理与渲染） + `omni.ui` 交互面板（2D 俯视地图选点 + 实时速度/传感器 HUD + 按键绑定）」** 一体化方案，不引入跨进程界面通信延迟，同时保留底层 `MissionEnv` 训练/评估契约完全不变。

```mermaid
flowchart TB
    subgraph UI["Isaac Sim GUI + omni.ui 交互层 (20 Hz 同步)"]
        Map2D["2D 俯视场地底图 (28m × 16m)\n• 静态障碍切片显示\n• 左键点选目标点 (x,y)\n• 实时绘制飞机位姿、60°视场与24扇区"]
        HUD["实时遥测 HUD\n• 实时速度 |v|, |v_xy|, v_normal\n• 当前阶段 Phase 与事件日志\n• SafetyGate 拦截指示 / 前ToF / 飞镖TTC"]
        Input["键盘/按钮控制\n• A: 点选地图设目标 / [ ] 调高度\n• B: 按 G 从起飞点开始打击并返航\n• C: 空中悬停就绪后按 F 发射飞镖\n• 通用: Space 暂停 / R 重置 / 1,2 切视角"]
    end

    subgraph Runtime["Replay 调度与环境适配层"]
        Runner["MissionReplaySession\n(统一管理 A / B / C 交互生命周期)"]
        Planner["可选全局静态 A* 拐点器\n(基于 rmuc2027_collision 2D 栅格)"]
        Policy["策略执行器\n• SB3 PPO 模型 (--model *.zip)\n• 或规则基线 (--policy scripted)"]
    end

    subgraph Core["已有仿真核心 (保持训练契约不变)"]
        Env["MissionEnv + A/B/CController + SafetyGate"]
        Backend["IsaacBackend / CBackend + VelocityEnv (200 Hz PhysX / 20 Hz RTX Depth)"]
    end

    Map2D -->|目标世界坐标| Planner
    Planner -->|当前激活子航点| Runner
    Input -->|触发信号 / 重置| Runner
    Runner -->|retarget / trigger_launch| Env
    Env --> Backend
    Backend -->|StateEstimate / 深度扇区 / 接触事件| Env
    Env -->|obs 100或128维| Policy
    Policy -->|action 3维| Env
    Env -->|info / metrics / 实时速度| HUD
    Env -->|位姿 / 轨迹 / 航点球体| Map2D
```

---

## 4. 分模块实施细节

### 4.1 全局静态地图 2D 切片与可选 A* 拐点模块（服务于 Task A UI 地图与辅助规划）
- **新增模块**：`Sim/airplan_sim/navigation/static_map.py`（注意遵守 [test_import_boundaries.py](file:///home/cocla009/workspace/airplan_RL/Sim/tests/unit/test_import_boundaries.py)，可归入独立工具或 `eval` / `cli` 边界内，不破坏 `core/contracts` 纯净度）。
- **离线缓存与启动加载**：
  - 从 `Sim/assets/map/rmuc2027/rmuc2027_collision.usdc`（或预先导出的轻量 `.npz` 栅格缓存 `Sim/assets/map/rmuc2027/nav_grid_2d.npz`）按工作高度层（如 `z ∈ [1.1, 2.2] m`，分辨率 `0.10 m/cell`，覆盖 `X ∈ [-14.0, 14.0], Y ∈ [-8.0, 8.0]`）提取 2D 占用栅格与膨胀安全区（机体半径 `0.25 m` + 裕度 `0.20 m`）。
  - 提供两个用途：
    1. 为 Replay UI 的 **2D 俯视地图窗口**提供精确的障碍物轮廓渲染与「不可点击障碍区」红色提示；
    2. 当用户勾选「全局 A* 拐点模式」时，计算从飞机当前 `(x, y)` 到点击终点 `(gx, gy)` 的稀疏无碰撞拐点列表，逐点喂给 Task A 模型执行，遇到局部动态偏差时仍由 Task A 模型的前视深度与 `SafetyGate` 实时避障。

### 4.2 Task A：连续重设目标与悬停待命扩展
- **修改 [a_controller.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/mission/a_controller.py)**：
  - 新增构造/重置参数 `continuous_retarget: bool = False`（默认 `False`，训练和现有单测行为 100% 不变）：
    - 当 `continuous_retarget=True` 时，抵达目标（`<= 0.35 m` 且 `<= 0.50 m/s`）触发 `TASK_COMPLETE` 事件记录一次到达，但**不中止回合**，而是进入悬停保持状态；
    - 新增 `set_waypoint(waypoint: Vec3)` 方法，允许在 `NAVIGATE` 中随时替换为新点击坐标 `(x, y, z)` 并同步更新 `MissionEnv` 目标高度。
  - 若处于 `TAKEOFF` 阶段尚未升空，允许点击后自动完成 Dock 离台攀升再飞向新航点；若点击位置在 `bounds` 外或位于静态碰撞内部，UI 给出明确警示且拒绝写入非法目标。
- **3D 视觉标记**：在 Isaac Sim 场景动态创建/更新 `/World/ReplayMarkers/WaypointTarget`（发光绿色球体）与历史轨迹线，直观看到目标位置与避障绕行弧线。

### 4.3 Task B：按键触发打击与全过程实时速度可观测
- **修改 [controller.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/mission/controller.py)**（保持默认 `wait_for_start=False` 不影响训练与单测）：
  - 增加 `wait_for_start: bool = False` 与 `start_mission()` 方法：
    - 开启时，`reset()` 停留在 `BPhase.READY`（`OUTBOUND` 计时器不启动），无人机在起飞 Dock 等待用户按键（`G` 或 UI「开始打击」按钮）；
    - 按键后调用 `start_mission()` 正式进入 `BPhase.OUTBOUND`，按训练策略自主完成 `OUTBOUND → OBSERVE → STRIKE → RECOVER → RETURN → LAND → COMPLETE`。
- **实时速度与打击指标计算（供 HUD 每帧 20 Hz 刷新）**：
  - 直接从 `StateEstimate.velocity_world_mps` 与 `target_plate.normal_world` 实时算出：
    - 三维合速度 `speed_3d = norm(v)`、水平合速度 `speed_xy = hypot(vx, vy)`、垂直速度 `vz`；
    - 机头朝向前向速度 `v_fwd`；
    - 对靶板法向接近速度 `v_normal = -dot(v, plate_normal)`（`STRIKE` 段直观对照 `>= 2.0 m/s` 达标红绿灯）；
    - 当前历史峰值速度 `peak_speed`、撞击瞬间的 `STRIKE_VALID` / `STRIKE_INVALID` 载荷（实测法向速度、入射角 `<= 15°`）、撞后 `RECOVER` 姿态倾角 `tilt_deg` 与返航距起飞点误差 `return_error_m`。

### 4.4 Task C：空中就绪悬停 + 手动按键发射飞镖
- **修改 [c_backend.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/envs/c_backend.py)**：
  - 新增 `manual_launch: bool = False` 与 `trigger_launch(speed_mps: float | None = None) -> bool`：
    - `manual_launch=True` 时，`step()` 不按 `launch_delay_s` 自动发射，飞镖保持静止在发射位，等待 `trigger_launch()` 被按键调用后才写入初速度、置 `self._launched = True`。
    - 支持 Replay 界面切换本次发射镖速（`2.0 m/s` / `5.0 m/s` / `10.0 m/s`），方便对比策略在不同来袭速度下的拦截表现。
- **修改 [c_controller.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/mission/c_controller.py)**：
  - 增加 `hold_search_until_launch: bool = False` 选项：在飞镖尚未发射前，跳过 `SEARCH` 阶段的 20 s 超时中止，让飞机持续稳定处于空中 `SEARCH` 待命状态（可随时按 `F` 发镖，不存在“看一眼状态机就超时崩溃”的问题）。
- **空中初始待机实现（“飞机已经在起飞状态”）**：
  - 在 Replay 初始化 Task C 时，采用**两段零突跳就绪流程**：
    1. 利用 `allow_dynamic_spawn=True` 直接将无人机初始位姿设在空中观察待命点 `search_waypoint_world`（高度在场地空中、机头朝向 `search_look_yaw_rad` 对准来袭飞镖通道），并执行 5~10 步（`0.25~0.50 s`）的定高零速度平衡推进热身（让 `QuadrotorPropulsion` 电机转速进入真实悬停配平，避免刚启动掉高）；
    2. 画面弹出提示 `AIRBORNE READY — 按 F 手动发射飞镖`，此时即便不按按键，飞机也在策略/悬停控制下稳定保持空中待命。
    3. 用户按下 `F` 后飞镖射出，模型全程靠 `VisionProxyObserver`（60° FOV、8 m 量程、50 ms 延时）自主完成 `DETECT → TRACK → INTERCEPT → STRIKE → VERIFY → RECOVER → RETURN → LAND`。

### 4.5 统一交互式 Replay 主入口与操控规范
- **新增脚本**：`Sim/scripts/missions/run_mission_replay.py`
  - 统一入口参数：
    ```bash
    conda run -n airplan_SIM python scripts/missions/run_mission_replay.py \
      --task A|B|C \
      --team blue|red \
      --model runs/.../final_model.zip \
      --visualizer kit \
      --device cpu
    ```
  - 同时支持 `--policy scripted`（用于对比规则基线与 RL 模型效果）以及 `--dart-speed`（Task C 发射速度）。
- **统一按键与界面交互映射**：
  - **2D 地图面板（`omni.ui` Window）**：
    - `鼠标左键点击地图`（Task A）：设置新目标点 `(x, y, target_z)`，地图上高亮终点及 A* 拐点（若开启）；
    - `[` / `]` 键：以 `0.1 m` 步进调节 Task A 目标飞行高度 `target_z`。
  - **任务触发键**：
    - `G` 键（或 UI 按钮 `Start Mission`）：Task B 从起飞点启动 `OUTBOUND → OBSERVE → STRIKE → RECOVER → RETURN → LAND`；
    - `F` 键（或 UI 按钮 `Launch Dart`）：Task C 在空中待命状态下手动发射飞镖。
  - **通用控制键**：
    - `Space`：暂停/继续仿真步进（方便截图或查看某帧姿态）；
    - `R`：一键重置当前任务回合（Task A/B 回到 Dock；Task C 回到空中待机悬停点）；
    - `1` / `2` / `3`：切换 3D 视口相机（全场俯瞰 / 无人机第三人称跟随 / 靶板或飞镖通道视角）。
  - **右侧遥测 HUD 面板（20 Hz 实时刷新）**：
    - 通用区：任务类型、阵营（Red/Blue）、当前 `Phase`、仿真时间 `t`、`SafetyGate` 状态灯；
    - 速度与传感区（重点突出）：`|v|`（m/s）、`v_xy`、`v_z`、`v_fwd`、Task B `v_normal_to_plate`、前 ToF 距离、24 扇区最低净空条形指示；
    - 事件结果区：最近一次关键事件详情（到达误差、撞击速度/入射角、飞镖偏转 `min_plate_dist`、返航误差 `return_error_m`）。

---

## 5. 分阶段实施流程与验证计划

| 阶段 | 实施内容 | 对应交付文件 | 验收标准（本机即可验证，不依赖云端） |
| --- | --- | --- | --- |
| **Step R1：控制器与后端交互扩展** | 1. `AController` 增加 `continuous_retarget` 与 `set_waypoint`；<br>2. `BController` 增加 `wait_for_start` 与 `start_mission()`；<br>3. `CBackend` 增加 `manual_launch` 与 `trigger_launch()`；<br>4. `CController` 增加 `hold_search_until_launch` | [a_controller.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/mission/a_controller.py)、[controller.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/mission/controller.py)、[c_backend.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/envs/c_backend.py)、[c_controller.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/mission/c_controller.py)、[mission_env.py](file:///home/cocla009/workspace/airplan_RL/Sim/airplan_sim/envs/mission_env.py) | 现有全部单元测试回归通过；新增单元测试覆盖 A 连续改点不断链、B 未触发前停留 `READY` 触发后正常走完、C `manual_launch=True` 等待超 30 s 不超时且 `trigger_launch()` 后精确射出并按标称线命中靶板 |
| **Step R2：静态场地 2D 栅格导出与可选 A* 拐点** | 1. 从 `rmuc2027_collision.usdc` 生成轻量 `nav_grid_2d.npz` 底图缓存；<br>2. 实现 2D 栅格查询、点选安全校验与稀疏 A* 拐点生成 | `Sim/scripts/build/build_nav_grid_2d.py`、`Sim/airplan_sim/navigation/static_map.py`、`Sim/assets/map/rmuc2027/nav_grid_2d.npz` | 单元测试验证 Red/Blue Dock、中央门架、前哨站栅格占位准确，`test_import_boundaries.py` 通过 |
| **Step R3：Replay 会话管理器与 `omni.ui` 交互界面** | 1. 实现 `MissionReplaySession`（含 Task C 空中悬停配平预热、3D 目标球体标记与 20 Hz 遥测结构体）；<br>2. 实现 Isaac Sim `omni.ui` 窗口（2D 俯视地图点击 + 实时速度/传感器 HUD + 键盘热键）；<br>3. 编写统一入口 `run_mission_replay.py` | `Sim/airplan_sim/eval/replay_session.py`、`Sim/scripts/missions/run_mission_replay.py` | 1. 无图形桌面可用 `--headless --scripted-demo` 做自动化回归（模拟点击 A 两点、按键触发 B、空中悬停 3 s 后按键发镖 C）；<br>2. 桌面 `--visualizer kit` 实测打开窗口不阻塞物理步进，HUD 20 Hz 实时刷新速度、地图点选和按键触发全部即时响应 |
| **Step R4：接回云端权重完成实机级仿真回放验收** | 从云端同步 `runs/cloud_v1/stage_{a,b,c}/final_model.zip` 到本机，分别运行 `Task A / B / C` 交互 Replay 录屏/实测验证 | [HANDOFF.md](file:///home/cocla009/workspace/airplan_RL/Sim/HANDOFF.md)、[README.md](file:///home/cocla009/workspace/airplan_RL/Sim/README.md) | **A**：随机点图 5 次均成功绕障抵达；<br>**B**：按 `G` 起飞 → 识别 → `>2.0 m/s` 撞击 → 恢复 → 返航回 Dock；<br>**C**：空中悬停稳态按 `F` 发镖 → 非迎头撞击偏转 → 飞镖未命中靶板 → 恢复返航 |

---

## 6. 风险与注意事项

1. **实时帧率与步长同步**：Isaac Sim 开启 `--visualizer kit` + 320×200 前视深度相机渲染时，若本机 RTX 3060 渲染帧率高于/低于 20 Hz，Replay 主循环需以固定 `dt_control = 0.05 s` 步进（可设置 `real_time=True` 限速到 1× 现实时间，方便人眼观察速度与打击瞬间；同时支持 `0.5×` 慢放开关方便看清 C 的高速拦截瞬间）。
2. **`SafetyGate` 逻辑不可绕过**：在 Task A 手动点选贴近障碍的点时，前端 `SafetyGate` 仍保留最终否决权（触发 `FRONT_TOF_STOP` / `SECTOR_STOP` 并在 HUD 亮红灯提示），确保展示的是“带真实安全边界的模型效果”。
3. **测试边界守护**：所有 Replay 代码放在 `airplan_sim/eval/` 与 `scripts/missions/`，遵守 [test_import_boundaries.py](file:///home/cocla009/workspace/airplan_RL/Sim/tests/unit/test_import_boundaries.py) 的层级规则（`eval` 可导入 `core/contracts/config/envs/eval/legacy`，不可反向污染 `core/contracts/mission`）。
