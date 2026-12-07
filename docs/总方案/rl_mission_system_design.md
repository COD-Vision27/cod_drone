# micro150 任务系统设计实现文档

版本 1.0 · 2026-12-01

## 1. 文档定位

本文是 [任务系统实现方案](rl_mission_implementation_plan.md) 的下层设计实现文档，面向任务 A/B/C 的仿真闭环，给出架构、接口与数据契约、状态机、场景与资产、保护层、训练评估和可验收的里程碑任务。实机迁移在第 10 节单列。

与既有文档的关系：

- [技术可行性方案](rl_drone_navigation_feasibility.md)：观测、动作、奖励、课程与飞控迁移的总体约束。
- [最小工程实施计划](rl_drone_navigation_implementation_plan.md)：T 编号的基础设施任务与冻结契约（100 维观测、3 维动作、奖励与终止语义）。本文复用其约定，不重复其内容。
- [任务系统实现方案](rl_mission_implementation_plan.md)：三个任务的交付目标、行为定义与验收口径。本文是其实现层展开。

不在本文范围：飞控固件实现、硬件选型、赛事规则解释；这些以既有文档和赛事规则为准。

## 2. 设计基线与既定决策

### 2.1 现有代码与资产

| 项 | 现状 | 本文用法 |
| --- | --- | --- |
| `Sim/airplan_sim/velocity_env.py` | 50 ms 策略步、5 ms 物理子步，合速度上限 1.0 m/s（软件上限，不是实飞许可），定高速度控制；`step()` 仅接收前向/横向并锁定初始航向 | 扩展为按模式配置的速度包线与偏航通道；仿真训练档与实飞首飞档分离 |
| `Sim/airplan_sim/depth_sectors.py` | 320×200 前视深度、60° 水平视场、3 m 截断、12×2 扇区 | 直接复用为障碍观测 |
| `Sim/airplan_sim/forward_range.py` | 前 ToF 单点测距 | 保护层输入 |
| `Sim/airplan_sim/sector_avoidance.py` | 规则绕障基线 | A 任务对照基线 |
| `Sim/airplan_sim/propulsion.py` | 四旋翼推力与力矩模型 | B/C 打击段推进验证 |
| 100 维观测契约 | T015 冻结，FP32，B_h 航向水平系 | v1 保持不变；B/C 使用 v2 |
| 3 维归一动作 | T018，前向/横移/偏航 | 复用映射，增加模式速度档 |
| `Sim/assets/dart_dx_r1` | 300 g 刚体，凸包碰撞，+X 机头，0.1940×0.10783×0.10783 m | C 任务靶镖 |
| 官方装甲板 STEP | AM01（141.2×127.0×51.7 mm）、AM11（236.4×128.0×53.8 mm）已下载解析 | 建装甲板资产 |

### 2.2 已确认决策

| 决策项 | 选择 |
| --- | --- |
| 策略组织 | 每任务独立 PPO，统一观测/动作接口 |
| 观测契约 | v1 100 维冻结；B/C 使用版本化 v2（128 维，第 4.3 节） |
| 装甲板资产 | 官方 AM01/AM11 STEP + 发光灯条 + 1–5 编号贴图 |
| 场景布置 | 小装甲目标 + 2 块干扰板 |
| 识别依据 | 编号 1–5 + 灯条红/蓝颜色 |
| 镖弹道 | 直线匀速，首次接触后转刚体动力学 |
| 镖命中假设 | 无我方干预时 100% 命中装甲板 |
| 实机 | 仿真优先，第 10 节单列 |

### 2.3 关键假设与边界

- 镖体质量 300 g（约值），惯量由凸包碰撞体近似，后续称重可修正。
- 装甲板为静态靶，安装在落地支架上；板面可配置内倾 15°（对齐真实安装）。
- 现有前视相机 60° 水平视场、3 m 深度截断决定深度可用距离；RGB 检测距离由标定另行给出。
- 打击窗口需要大于 2 m/s 的速度包线；现有 1.0 m/s 上限必须先扩展并通过台架验证，仿真可先行。
- VIO 在撞击下的保持是 B/C 成败条件；仿真用 `sim_ideal` / `sim_vision` 两种适配器表达，真实验收以 `sim_vision` 与实机记录为准。
- 镖的自身制导不建模；标称弹道由发射点指向靶心生成，无干预必命中。这是仿真假设，不是实机弹道验证。
- 当前前视链路是 RTX 几何深度；真实双目、图像识别、内外参与有效视场仍未验证。
- 装桨前必须核对 52 mm 轴距与 65 mm 桨的约 13 mm 重叠；实际桨径、旋向和机架版本未确认前，推进与飞行许可不成立。

## 3. 总体架构

### 3.1 数据流

```mermaid
flowchart LR
    subgraph Env["MissionEnv"]
        Scenario["ScenarioGenerator<br/>种子、场景、初始位姿"] --> Controller["MissionController<br/>阶段、模式、航点、事件"]
        Controller --> Obs["ObservationBuilder<br/>v1 100 / v2 128"]
        Obs --> Policy["Policy<br/>每任务 PPO"]
        Policy --> Gate["SafetyGate<br/>限速、打击窗口、否决"]
        Gate --> Backend["速度后端 / PhysX"]
        Backend --> State["StateEstimate<br/>位姿、速度、健康"]
        Backend --> Contact["接触与撞击<br/>事件/冲量/几何"]
        State --> Controller
        State --> Obs
        Contact --> Controller
        Contact --> Obs
        Observer["TargetObserver<br/>sim_ideal / sim_vision"] --> Controller
        Observer --> Obs
        Controller -->|模式许可| Gate
        Backend --> Dart["靶镖刚体<br/>直线弹道→自由刚体"]
        Dart --> Contact
    end
    State --> Log["日志与评估<br/>事件、指标、回放"]
    Contact --> Log
```

### 3.2 组件职责

| 组件 | 输入 | 输出 | 实现边界 |
| --- | --- | --- | --- |
| `MissionEnv` | `reset(seed, options)`、`step(action)` | obs、reward、terminated、truncated、info | 封装场景、任务、时限、随机种子、终止原因；统一事件与日志 |
| `ScenarioGenerator` | 任务配置、种子 | 场地锚点、装甲板/干扰板位姿、起飞/观察位姿、镖发射参数 | 场景可重复；所有绝对位置来自配置锚点 |
| `MissionController` | 配置、状态、识别/接触事件 | 阶段、模式、安全航点、打击窗口许可、任务事件、失败原因 | 实现 A/B/C 状态机；不直接产生电机指令 |
| `ObservationBuilder` | 状态、扇区、目标报告、接触历史 | v1 100 维或 v2 128 维 FP32 | 固定索引、归一化与掩码；不读真值进入策略 |
| `Policy` | 固定结构观测 | 3 维归一动作 | 每任务独立权重；连续动作 PPO；可导出 ONNX |
| `SafetyGate` | 原始动作、模式、状态、扇区、前 ToF、报告、飞控模式 | 可执行速度/偏航、保护原因、租约 | 独立于策略；打击窗口内仍保留碰撞/可见性/接管保护 |
| `TargetObserver` | 前视图像及采集元数据 | 装甲板报告、飞镖报告、位姿健康 | `sim_ideal` 读真值；`sim_vision` 走渲染图像检测 |
| `SpeedBackend` | 受约束速度/偏航 | 物理状态、接触事件 | Isaac 侧复用推进模型；SITL/实机同一接口 |
| `Logger/Evaluator` | 每步数据、事件、配置 | JSONL/NPZ、指标、回放 | 记录原始动作与执行动作、schema/资产/策略哈希 |

### 3.3 代码落位

完整的仿真工程结构、分层依赖、命名与调试约定见 [工程框架](project_framework.md)；实机代码不在该框架范围。任务系统新增包的职责如下；既有 `velocity_env.py`、`depth_sectors.py` 等保持不动，作为底层适配器。

| 包 | 职责 |
| --- | --- |
| `Sim/airplan_sim/core/` | 帧、时间、数学、错误类型 |
| `Sim/airplan_sim/contracts/` | 状态、报告、观测布局与打包、动作、事件 |
| `Sim/airplan_sim/config/` | YAML 加载、校验、哈希 |
| `Sim/airplan_sim/envs/` | `MissionEnv`、场景生成、回放 |
| `Sim/airplan_sim/mission/` | A/B/C 状态机与打击/拦截规则 |
| `Sim/airplan_sim/perception/` | `sim_ideal` / `sim_vision` 观察者 |
| `Sim/airplan_sim/safety/` | `SafetyGate`、限速、看门狗 |
| `Sim/airplan_sim/training/` | 奖励、课程、PPO 适配 |
| `Sim/airplan_sim/eval/`、`logging/` | 指标、报告、逐步日志 |
| `Sim/airplan_sim/cli/` | `run`/`train`/`eval`/`replay`/`inspect` |

配置分组：`Sim/config/missions/`、`Sim/config/assets/`、`Sim/config/safety/`、`Sim/config/training/`；已有的 `micro150*.yaml` 保留原路径。配置内资产路径统一相对 `Sim/` 根解析。

## 4. 接口与数据契约

### 4.1 环境 API

```python
class MissionEnv:
    def __init__(self, task: str, config: MissionConfig,
                 detector_mode: str = "sim_ideal", **kwargs) -> None: ...
    def reset(self, seed: int | None = None,
              options: dict | None = None) -> tuple[np.ndarray, dict]: ...
    def step(self, action: np.ndarray) -> tuple[
        np.ndarray, float, bool, bool, dict]: ...
```

- `task` 与观测 schema 在构造时固定：A 用 v1 100 维，B/C 用 v2 128 维。一个环境实例的 `observation_space`/`action_space` 不可在 `reset` 中改变；切换任务必须新建实例或使用独立工厂。`reset(options)` 只能切换 `scenario`、`curriculum_level`、`detector_mode`、`config_overrides` 和种子。
- `reset` 返回初始观测与 `info`；初始观测必须是有效首帧（含深度/扇区/ToF，或明确的无效掩码），不能返回空观测。现有 `VelocityEnv.reset()` 只返回 `FlightState` 且不采集深度帧，A01 必须先补齐首帧采集与打包。
- `info` 至少包含：`task`、`seed`、`scene_id`、`plate_report`、`dart_report`、`pose_health`、`config_hash`、`schema_id`。
- `step` 推进一个 50 ms 策略周期；`info` 至少包含：`phase`、`mode`、`termination_reason`、`events`、`reward_terms`、`metrics`、`plate_report`、`dart_report`、`pose_health`、`protection`。
- 终止原因枚举：`TASK_COMPLETE`、`CRASH`、`OUT_OF_BOUNDS`、`POSE_LOST`、`WRONG_TARGET`、`STRIKE_INVALID`、`DART_HIT_PLATE`、`RECOVERY_FAILED`、`ABORT`、`DEADLINE_EXCEEDED`（B/C 任务期限，terminated 失败）、`TIME_LIMIT`（A 常规时限，truncated）、`TRAIN_STEP_LIMIT`（训练器步数上限，truncated）。
- 终止与截断分离：`terminated=True` 表示任务因成功/失败结束；`truncated=True` 表示外部限制切断，训练时保留 bootstrap。A 的常规时限按 `truncated` 处理并在评估中记为未达标；B/C 的任务期限按 `terminated` 失败处理。

### 4.2 坐标与状态

- 世界系：Z 向上，米，右手系；场地锚点以 RMUC 场地系记录。
- `B_h`：机头航向水平系，前/左/上，与 T015 约定一致。
- `StateEstimate` 必须与 T011 契约一致：位置、速度、姿态四元数、**三轴角速度**、高度（世界 z、下 ToF 离地高度及有效性）、位置/速度精度、来源、reset 计数、质量/健康字段；跨进程头含 schema、seq、采集时刻、到达时刻、frame_id、validity。
- 时标：采集/到达时刻先映射到同一单调时钟（T011/T048；实机用 TIMESYNC 把飞控时间映射到伴飞单调钟，仿真用仿真时钟映射）。`到达 − 采集` 只是传输延迟，单独记录；保护与观测使用的陈旧年龄是 `使用时刻 − 采集时刻`，不能用到达延迟替代。不得用"当前时间"替代采集时标。
- 高度：世界 z 与下 ToF 离地高度分别记录，高台/坡面附近不能混用；高度有效性单独标记。
- `PlateReport`：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `plate_id` | int | 1–5；无效为 0 |
| `team` | enum | `red` / `blue` / `unknown` |
| `size_class` | enum | `small` / `large` / `unknown` |
| `position_world` | vec3 | 板中心世界位置 |
| `normal_world` | vec3 | 板面外法向（指向来袭侧） |
| `confidence` | float | 0–1 |
| `capture_time_s` | float | 图像/测量采集时间 |
| `valid` | bool | 身份与位姿是否可用 |
| `source` | enum | `sim_ideal` / `sim_vision` |

- `DartReport`：`position_world`、`velocity_world`、`confidence`、`capture_time_s`、`valid`、`source`。
- `PoseHealth`：`valid`、`age_s`、`precision_m`、`loss_reason`；`drift_m` 只能作为仿真诊断量，不能当作实机可直接观测的真实漂移。
- 所有时间字段保留来源（仿真/设备）与采集/到达分离；跨模块按 `capture_time` 对齐，并以"使用时刻 − 采集时刻"做有效性筛选。失定位后不得假设零速度可悬停，必须按飞控故障处置停止、移交或降落。

### 4.3 观测契约

#### v1：100 维（冻结）

沿用 T015：目标 0–3、估计运动 4–12、高度 13–14、两次执行动作 15–20、健康与年龄 21–25、精度 26–27、24 距离与 24 掩码 28–75、12 闭合率与 12 掩码 76–99。A 任务继续使用 v1，索引与语义不得改变。

#### v2：128 维（B/C）

v2 = v1 的 0–99 维不变 + 100–127 扩展块。所有扩展字段为 FP32，有限值，按 `B_h` 表达。

| 索引 | 字段 | 单位 | 归一化/裁剪 | 无效填值 |
| --- | --- | --- | --- | --- |
| 100–102 | 装甲板相对位置 `p_plate` | m | `/R_plate`，clip ±1；默认 `R_plate=10` | 0 |
| 103–105 | 装甲板外法向 `n_plate` | 单位向量 | 无 | 0 |
| 106 | 装甲板有效标志 | 0/1 | 无 | 0 |
| 107 | 装甲板置信度 | 0–1 | 无 | 0 |
| 108 | 装甲板采集年龄 | s | `/0.5 s`，clip 1 | 0 |
| 109 | 装甲板距离 | m | `/R_plate`，clip 1 | 0 |
| 110 | 法向对准余弦 | -1–1 | `v_n/|v|`，朝板飞行为 +1 | 0 |
| 111–113 | 飞镖相对位置 `p_dart` | m | `/R_dart`，clip ±1；默认 `R_dart=10` | 0 |
| 114–116 | 飞镖相对速度 `v_dart` | m/s | `/V_dart`，clip ±1；默认 `V_dart=25` | 0 |
| 117 | 飞镖最近接近时间 TTC | s | `/T_ttc`，clip 1；默认 `T_ttc=5` | 0 |
| 118 | 飞镖有效标志 | 0/1 | 无 | 0 |
| 119 | 飞镖置信度 | 0–1 | 无 | 0 |
| 120 | 飞镖采集年龄 | s | `/0.5 s`，clip 1 | 0 |
| 121–124 | 任务阶段 one-hot | 0/1 | 每任务映射见 5.4 | 全零 |
| 125 | 交战速度余量 | 比值 | `clip((|v|-v_min_task)/v_min_task, 0, 1)`；B 用 2 m/s，C 用 0.5 m/s | 0 |
| 126 | 交战几何余弦 | -1–1 | C：速度与镖速度方向的余弦；B：固定 0 | 0 |
| 127 | 保留 | — | 固定 0 | 0 |

规则：

- 装甲板编号（1–5）不进入策略观测；编号确认是 `MissionController` 的职责，避免策略把识别结果当成控制输入。
- B 任务中飞镖字段整体无效（掩码 0）；C 任务中装甲板字段表示被保护板。
- 阶段 one-hot 在 B/C 内按任务定义，同一任务内互斥；跨任务不共享语义，由各自策略训练。
- 归一化范围 `R_plate`、`R_dart`、`V_dart`、`T_ttc` 写入配置并计入 `schema_id`；修改任一范围必须升级 schema 版本。
- 观测中的板/镖年龄按"使用时刻 − 采集时刻"计算，单位秒并按 0.5 s 归一化；到达延迟另记，不进入年龄字段。

### 4.4 动作契约

3 维归一动作 `a=[a_fwd, a_lat, a_yaw] ∈ [-1,1]^3`：

```text
v_fwd = clip(a_fwd, 0, 1) * V_fwd(mode)
v_lat = a_lat * V_lat(mode)
yaw   = a_yaw * Yaw_max(mode)
若 (v_fwd² + v_lat²)^0.5 > V_combined(mode)：
    等比缩放 (v_fwd, v_lat)
```

| 模式 | `V_fwd` | `V_lat` | `Yaw_max` | `V_combined` | 使用场景 |
| --- | --- | --- | --- | --- | --- |
| `NAV_TRAIN` | 1.0 | 0.5 | 0.6 rad/s | 1.0 | 仿真训练；软件上限，不是实飞许可 |
| `NAV_FLIGHT` | 0.5 | 0.25 | 0.6 rad/s | 0.5 | 实飞首飞（T018） |
| `OBSERVE` | 0.8 | 0.4 | 0.6 rad/s | 0.8 | 仿真观察/搜索；实飞压回 `NAV_FLIGHT` |
| `STRIKE` | 3.0 | 0.8 | 0.6 rad/s | 3.0 | 仿真打击；实机需 T105/台架放行 |
| `INTERCEPT` | 6.0 | 2.0 | 1.5 rad/s | 6.0 | C 仿真拦截基线；实机需 T105/台架放行，不得直接继承 |
| `RECOVER` | 0.8 | 0.5 | 0.6 rad/s | 0.8 | 仿真恢复；实飞压回 `NAV_FLIGHT` |
| `RETURN` | 1.0 | 0.5 | 0.6 rad/s | 1.0 | 仿真返航；实飞压回 `NAV_FLIGHT` |

- 零动作精确映射为零速度；拒绝 NaN/Inf；前向不允许负值。
- 模式由 `MissionController` 选择，`SafetyGate` 可进一步压低上限；策略只看到阶段 one-hot 与几何量，不直接选择模式。
- 实飞首飞按 T018：前向 0.5、横向 0.25、偏航 ±0.6、合速 ≤0.5、垂速 ±0.25 m/s；`NAV_TRAIN` 的 1.0 只是仿真软件上限。
- `STRIKE`/`INTERCEPT` 的 3.0 m/s 仅用于仿真；实机放行需 T105 整链 ≤180 ms、台架推进/结构/制动和感知验收。
- 现有 `VelocityEnv.step(vx, vy)` 只执行前向/横向并锁定初始航向；偏航通道和任意方向返航需先扩展/标定。固定航向原型可先训练，但不能作为三轴策略或任意方向返航的验收证据。

### 4.5 任务配置 schema

B 示例：

```yaml
task: B
scene: b_plate
detector_mode: sim_ideal
seed_range: [0, 999]
assets:
  plate_small: assets/armor_am01/armor_am01.usdc
  plate_large: assets/armor_am11/armor_am11.usdc

plate:
  target: {id: 3, team: red, size: small}
  distractors:
    - {id: 1, team: blue, size: small}
    - {id: 5, team: red, size: small}
  pose:
    anchor: field_center
    position_m: [0.0, 0.0, 1.20]
    normal: [-1.0, 0.0, 0.0]
    tilt_deg: 15.0

observation:
  standoff_m: 3.0
  height_m: 1.2
  confirm_hits: 5
  confirm_max_age_s: 0.15
  confirm_min_confidence: 0.6

strike:
  v_min_mps: 2.0
  incidence_max_deg: 15.0
  contact_rect_m: [0.135, 0.125]
  retry: 0
  # 正式 B 使用模型/真实保护接触面；probe 仅作诊断。
  contact_surface: model
  probe_forward_m: 0.13

timeouts:
  outbound_s: 20.0
  observe_s: 10.0
  strike_s: 10.0
  recover_s: 5.0
  return_s: 30.0
  land_s: 10.0

reward: {profile: b_v1}
```

C 示例：

```yaml
task: C
scene: c_dart
detector_mode: sim_ideal
seed_range: [0, 999]
assets:
  plate_small: assets/armor_am01/armor_am01.usdc
  dart: assets/dart_dx_r1/dart_dx_r1.usdc

plate:
  protected: {id: 3, team: red, size: small}
  pose:
    anchor: field_center
    position_m: [0.0, 0.0, 1.20]
    normal: [-1.0, 0.0, 0.0]
    tilt_deg: 15.0

launch:
  position_m: [-14.0, 0.0, 2.0]
  delay_s: 5.0
  # 仿真基线先取 5.0；10.0 是待实测回填的工程示例，不是仿真已验证值。
  speed_mps: 5.0
  aim: plate_center

drone_start:
  position_m: [-8.0, 0.6, 1.8]
  yaw_rad: 3.141592653589793
  mode: airborne

intercept:
  approach_side_ratio_min: 0.5
  active_speed_min_mps: 0.5
  wait_tube_radius_m: 0.3
  wait_time_max_s: 1.0

deflection:
  plate_margin_m: 0.5
  verify_horizon_s: 5.0
  # 正式方案使用模型碰撞/真实保护结构；probe 只用于诊断。
  contact_surface: model
  probe_forward_m: 0.13
  probe_cross_m: 0.15

detection:
  range_m: 8.0
  horizontal_fov_deg: 60.0
  vertical_fov_deg: 40.0
  latency_s: 0.05
  confirm_hits: 3
  min_confidence: 0.6

timeouts:
  search_s: 20.0
  track_s: 5.0
  intercept_s: 15.0
  strike_s: 10.0
  verify_s: 6.0
  recover_s: 5.0
  return_s: 30.0
  land_s: 10.0

reward: {profile: c_v1}
```

所有坐标是示例锚点，待场地测绘后回填；配置加载时必须校验单位、范围和非空引用。

### 4.6 事件与日志

| 事件 | 触发条件 | 关键字段 |
| --- | --- | --- |
| `TAKEOFF_COMPLETE` | 起飞交接完成 | 时间、位姿、飞控模式 |
| `RECOGNITION_CONFIRMED` | 连续 N 帧正确编号/颜色/时效 | 板 ID、颜色、置信度、时标、相对位姿 |
| `RECOGNITION_REJECTED` | 错误 ID、低置信度、过期帧 | 原因、原始候选 |
| `STRIKE_WINDOW_OPEN` / `STRIKE_WINDOW_CLOSE` | 保护层打开/关闭打击窗口 | 模式、几何、位姿健康 |
| `STRIKE_CONTACT` | 机体与板接触 | 相对速度、法向速度、入射角、接触点、冲量 |
| `STRIKE_VALID` / `STRIKE_INVALID` | 有效性判定 | 判定项与阈值 |
| `DART_DETECTED` | 首次有效飞镖报告 | 距离、方位、时间、置信度 |
| `DART_CONTACT` | 机体与镖接触 | 相对速度、侧向比、接触法向、接触前悬停时长 |
| `DART_DEFLECTED` | 镖轨迹验证为不再命中 | 最近距离、方向变化、时标 |
| `PLATE_HIT` | 镖命中被保护板 | 命中点、时间、速度 |
| `RECOVERY_OK` / `RECOVERY_FAILED` | 撞后姿态与位姿健康 | 恢复时间、姿态、VIO 状态 |
| `RETURN_REACHED` / `LANDED` | 返航/降落判达 | 位置误差、速度、持续时间 |
| `VIOLATION_HEADON` / `VIOLATION_WAIT` | 违规拦截判定 | 几何、速度、等待时长 |
| `ABORT` / `DEADLINE_EXCEEDED` / `TIME_LIMIT` / `TRAIN_STEP_LIMIT` | 中止、任务期限失败、常规时限截断、训练器上限 | 原因、阶段、terminated/truncated |

日志：

- 每回合一份 `episode.jsonl`（逐步记录）+ `episode.npz`（数组：obs、action_raw、action_exec、state、reports）+ `meta.json`（配置/资产/策略/schema 哈希、种子、结果）。
- 逐步记录至少包含：`t`、`phase`、`mode`、`obs`、`action_raw`、`action_exec`、`protection`、`reward_terms`、`plate_report`、`dart_report`、`pose_health`。
- 事件带仿真时间与帧号；回放按同一 seed 与配置重建场景和策略输入。

## 5. 任务与状态机

### 5.1 A 公共导航回合

A 复用既有导航环境与 T015/T018 契约：固定高度、固定航向起步、静态障碍、50 ms 周期；奖励沿用 PBRS、净空、动作平滑与终止奖惩；成功条件为到达航点并低速持续达标；碰撞与越界为失败终止，时限到达为截断。B/C 在 A 之上增加观察、打击、拦截、恢复与返航阶段，共用导航底座与保护层。

训练回合默认从 `TAKEOFF_COMPLETE` 后的稳定空中状态开始；整机回放走确定性起飞流程，状态机与判据不变。

- A 的后端现状：现有 `VelocityEnv.step()` 只接收前向/横向并锁定初始航向；`reset()` 恢复出生位姿、清空推进且不采集首帧深度。A01 必须先补齐首帧观测、空中初始化与动作执行验收；偏航和任意方向返航在 A02 前完成扩展与标定。
- A 的常规时限按 `truncated` 处理（与原方案一致），评估时记为超时未达标；不触发终止奖励，保留 bootstrap。

### 5.2 B 定点识别与打击返航

状态机：

```text
READY → TAKEOFF → OUTBOUND → OBSERVE → STRIKE → RECOVER → RETURN → LAND → COMPLETE
                                 ↘ ABORT / FAIL
```

| 状态 | 进入条件 | 输出/动作 | 退出条件 | 超时 |
| --- | --- | --- | --- | --- |
| `READY` | 回合重置 | 等待 | 起飞交接完成 | — |
| `TAKEOFF` | 仿真从稳定空中状态起步 | 保持安全高度/航向 | `TAKEOFF_COMPLETE` | 配置 |
| `OUTBOUND` | 起飞完成 | 飞向观察航点 | 到达观察区 | `outbound_s` |
| `OBSERVE` | 到达观察区 | 悬停、对准目标板；累计识别命中 | 连续 N 帧正确 ID/颜色/时效 | `observe_s` |
| `STRIKE` | 识别确认 + 保护层开窗 | 沿板法向对准、加速、垂直撞击 | 撞击杆杆尖接触事件 | `strike_s` |
| `RECOVER` | 接触后 | 姿态/速度稳定、VIO 健康检查 | 姿态与位姿恢复 | `recover_s` |
| `RETURN` | 恢复完成 | 按起飞参考系返航 | 到达验收区 | `return_s` |
| `LAND` | 到达验收区 | 受控降落 | 触地/降落完成 | `land_s` |
| `COMPLETE` | 降落完成 | 结束 | — | — |

打击段判定：

- 板面外法向 `n`（单位向量，指向来袭侧），机体速度 `v`（世界系）。闭合速度 `v_n = -v·n`。
- 有效性：`v_n > v_min`（默认 2.0 m/s，严格大于）、入射角 `θ = acos(v_n/|v|) ≤ θ_max`（默认 15°）、接触点投影落在命中矩形（默认 135×125 mm 或 230×127 mm）内、`pose_health.valid` 为真。
- 记录：接触时标、相对速度、法向速度、入射角、接触点、冲量估计、板 ID/颜色、识别时标。
- 无效打击：按配置重试或进入 `ABORT`；重试前必须重新满足识别与几何条件。
- 撞击后：姿态回到安全包线、VIO 位姿有效才允许 `RECOVER → RETURN`；姿态或位姿丢失按保护状态机中止。
- 返航判达：距起飞点小于 0.25 m、速度低于 0.25 m/s，两项同时维持 0.5 s；着陆按飞控降落流程记录触地。
- 保护层在打击窗口内必须将指定目标板从近障制停中豁免（按板 ID/位姿或独立碰撞通道掩码），否则前 ToF/扇区会把目标板当成障碍而阻止计划内接触；其他障碍仍然减速/制停。
- 阶段超时语义见 8.4：B 的任务期限（观察/打击/返航超时）为 terminated 失败；训练器步数上限为 truncated。
- 现有绕障回归只覆盖非接触避障，不能作为撞击后定位保持、机体可控或安全返航的证据；这些由 B 任务测试和实机验收单独覆盖。

#### 5.2.1 B 的机体撞击接口

B 要求以大于 2 m/s 的法向速度撞击刚性装甲板，同时保持不坠机、位姿有效并返航。正式方案使用模型碰撞/真实保护结构（`contact_surface=model`），不使用运行时隐形杆。

此前为了定位接触问题，曾用 `contact_surface=probe` 的 0.13 m 前向杆做诊断，并得到过 B 闭环；该结果只作为**接触/状态机诊断**，不是模型或实机结论。裸 micro150 凸包在 2.1 m/s 下会因接触点偏离质心产生大角速度、翻转到 100° 以上；这属于撞击姿态/接触点/恢复控制问题，应由策略/RL 学习，或把真实缓冲结构正式建进 CAD/USD 后再验收。

此前 B 的 `MISSION_B_LOOP_PASS`（杆尖 2.099 m/s、0.54°、约 62.8 N、恢复倾斜 0.6°、返航 0.17 m）是在 `contact_surface=probe` 下得到的诊断结果，**不是模型/实机结论**。正式 B 配置已改为 `contact_surface=model`，使用模型碰撞/真实保护结构；裸模型在 2.1 m/s 下的翻转问题属于撞击姿态/接触点问题，由策略/RL 学习，后续在模型接触面上重新验收。

#### 5.2.2 B/C 接触面与撞击姿态契约

B/C 的接触问题必须拆成三层，不能把“模型不够强/杆子不够大”当成单一结论：

1. **接触面（固定）**：优先使用模型自身的碰撞体或真实保护结构（桨保护罩、缓冲杆、侧向偏转杆）。`contact_surface=model` 是正式默认；`contact_surface=probe` 只在诊断实验中使用，运行时隐形立方体不能作为最终硬件。若实机确实有缓冲杆/偏转杆，必须把几何、质量、惯量、碰撞和可视部分建进 USD/CAD，而不是代码临时加。
2. **撞击姿态/接触状态（学习）**：接近方位、提前量、切入时机、机体 roll/pitch/yaw、侧向速度、接触点落在接触面的哪个位置、接触后的恢复动作，都是策略/RL 的学习对象。接触点不写死坐标，由物理碰撞产生；奖励引导靠近飞镖质心或装甲板命中矩形，并惩罚迎头、等待、过大角速度和姿态扰动。
3. **有效性与安全（固定）**：速度、入射角、侧向比、等待、偏转距离、位姿/VIO、坠机和返航判据不变。接触面大小不能用于绕开这些判据。

当前证据的解释：

- 裸 micro150 凸包在 B 2.1 m/s 撞击时会因接触点偏离质心产生大角速度；这不是“结构被撞坏”，而是撞击姿态/接触点问题。
- C 0.15 m 诊断杆未接触，是末段横向对齐/时机问题；0.30 m 诊断杆有接触/偏转，但接触在杆边缘导致 yaw/掉高，RECOVER 失败；0.40 m 侧向偏移产生接触但速度迎头。三者都不能单独证明“硬件强度不足”。
- 因此正式方案不通过加大隐形杆解决 B/C；应固定真实接触面，用策略学习撞击姿态、接触点和恢复。

B 的正式验收在 `contact_surface=model` 或真实保护结构模型上完成；`probe` 只保留为显式诊断，不进入默认配置。

### 5.3 C 动态目标拦截与返航

状态机：

```text
READY → TAKEOFF → SEARCH → DETECT → TRACK → INTERCEPT → STRIKE → VERIFY → RECOVER → RETURN → LAND → COMPLETE
                                  ↘ EVADE → ABORT / RETRY
```

| 状态 | 进入条件 | 输出/动作 | 退出条件 | 超时 |
| --- | --- | --- | --- | --- |
| `READY` | 重置 | 等待 | 起飞完成 | — |
| `TAKEOFF` | 稳定空中状态 | 保持高度 | 完成 | 配置 |
| `SEARCH` | 起飞完成 | 进入观察区域，按视场扇区搜索 | 首次有效飞镖报告 | `search_s` |
| `DETECT` | 报告首次有效 | 记录检测距离/方位/时标 | 连续有效报告 | 配置 |
| `TRACK` | 检测稳定 | 维护镖的位置/速度估计，预测会遇 | 拦截几何可行 | `track_s` |
| `INTERCEPT` | 几何可行 | 从镖运动方向之外的方位接近；保护层开拦截窗口 | 进入接触距离 | `intercept_s` |
| `STRIKE` | 接近 | 侧向撞击镖体 | `DART_CONTACT` | `strike_s` |
| `VERIFY` | 接触后 | 跟踪镖轨迹，计算与板最近距离 | 偏转有效或板命中 | `verify_horizon_s` |
| `RECOVER` | 偏转有效 | 稳定姿态、VIO 健康 | 恢复完成 | `recover_s` |
| `RETURN` | 恢复完成 | 返航 | 到达验收区 | `return_s` |
| `LAND` | 到达 | 降落 | 完成 | `land_s` |
| `EVADE` | 几何不可行或头对头风险 | 侧向规避，避免被镖命中 | 威胁解除后重试或中止 | `evade_s` |

拦截几何约束：

- 侧向比 `side_ratio = |v_p - (v_p·u_d)u_d| / max(|v_p|, ε)`，其中 `u_d = v_d/|v_d|`；默认要求 `side_ratio ≥ 0.5`。
- 主动撞击速度 `|v_p| ≥ 0.5 m/s`；接触前不得在镖的预测线上悬停等待。
- 预置等待判定：接触前机体速度低于 `active_speed_min` 且距镖预测线小于 `wait_tube_radius` 的持续时间超过 `wait_time_max`，记 `VIOLATION_WAIT`。
- 迎头判定：机体速度沿镖速度方向的分量为负（迎面）且侧向比低于阈值，记 `VIOLATION_HEADON`。
- 偏转判定：接触后镖轨迹与被保护板最近距离大于 `plate_margin`（默认 0.5 m），且在验证时域内不命中板；记录最近距离、方向变化与时间戳。
- 自身约束：不得坠机、不得丢失位姿；若几何在时限内不可行，进入 `EVADE`，避免被镖命中后重试或中止。
- 基线校准：无飞机干预时，镖必须命中被保护板；否则场景/弹道配置错误。
- 直线弹道是仿真假设（100% 命中），不是实机弹道结论；实机镖的真实弹道、制导与发射散布需单独测量。
- 镖不作为近障制停对象，由威胁盾与 `EVADE` 处理；目标板豁免规则与 B 相同。
- 阶段超时（搜索/拦截/验证）为 terminated 失败；训练器步数上限为 truncated。
- 现有非接触绕障回归不能作为 C 接触后证据；偏转后的自身稳定性、位姿保持与返航由 C 任务测试和实机验收单独覆盖。

#### 5.3.1 C 的仿真实现状态（WIP，未通过完整闭环）

已落地：

- `build_c_scene`：被保护板、C 起始位姿、飞镖刚体（`assets/dart_dx_r1`）、飞镖初始朝向/无重力发射；C 基线校准脚本验证无干预时飞镖命中板。
- `CBackend`：飞镖发射延迟、机体-飞镖接触、飞镖-板接触、发射后最近板距与偏转方向记录；飞镖接触后启用重力。
- `VisionProxyObserver`：只在 60°×40° 前视视场、8 m 距离、采集延迟和置信度满足时输出 `sim_vision` 飞镖报告；不是图像检测器，最终视觉验收仍走 M11。
- `CController`：SEARCH→DETECT→TRACK→INTERCEPT→STRIKE→VERIFY→RECOVER→RETURN→LAND 状态机；侧向比、主动速度、迎头和预置等待判定；`CReward`、`ScriptedCPolicy`、`MissionEnv` C 分支和 C 安全门控（飞镖近障豁免，仿真专用）。
- 运行入口：`scripts/checks/run_mission_c_calibration.py`、`scripts/missions/run_mission_c_loop.py`。

已通过的校准（5 m/s 仿真基线）：无干预飞镖在 10.15 s 触发 `PLATE_HIT`，最近板距 0.103 m，输出 `MISSION_C_CALIBRATION_PASS`。

C 的正式默认接触面改为 `contact_surface=model`（模型碰撞/真实保护结构）；`probe_forward_m/probe_cross_m` 只保留为诊断。此前 0.30 m 诊断杆得到过 `DART_CONTACT`（侧向比 0.573、约 13.4 N）和 `DART_DEFLECTED`（板距 7.49 m），但接触在杆边缘，机体旋转/掉高，RECOVER 失败；0.15 m 诊断杆在 STRIKE 段只差约 4–5 cm 横向重叠，未产生接触；0.40 m 侧向偏移产生接触但速度迎头，被判 `VIOLATION_HEADON`。这些结果说明主因是**末段撞击姿态/接触点/时机**，不能直接推出“模型或保护强度不足”。

C 的方案因此改为：

- 固定模型/真实保护接触面、质量惯量和有效性判据；
- 用策略/RL 学习接近方位、提前量、侧向速度、接触时的 roll/pitch/yaw、接触点以及接触后恢复；
- 奖励包含侧向比、接触点靠近飞镖质心/有效面中心、接触时角速度和姿态扰动、偏转距离、板未命中、恢复和返航；
- 课程从慢速/无接触接近过渡到 5 m/s 基线，再评估 10 m/s 实镖包线；
- Gymnasium 适配器 `AirplanGymEnv`、云端训练入口 `scripts/training/train_ppo.py` 和 `config/training/ppo_c.yaml` 已落地；本地已安装 `stable-baselines3 2.9.2`，但只做导入/短 PPO 冒烟，正式训练在云端 4090 执行；
- 在训练和模型/真实接触面未验证前，C 仍标记 WIP，不得把诊断杆结果作为硬件放行证据。

C 仍未通过；6/2/1.5 拦截包线、5 m/s 镖速、C 起始点和 probe 参数均为仿真基线/诊断，不是实机放行数据。

### 5.4 MissionController 输出

| 输出 | 说明 |
| --- | --- |
| `phase` | B/C 阶段枚举；映射到观测 121–124 one-hot |
| `mode` | `NAV_TRAIN`/`NAV_FLIGHT`/`OBSERVE`/`STRIKE`/`INTERCEPT`/`RECOVER`/`RETURN`；决定动作缩放；仿真用 `NAV_TRAIN`，实飞首飞用 `NAV_FLIGHT` |
| `safe_waypoint` | 观察/搜索/返航的安全航点，进入观测目标字段与奖励 |
| `strike_permission` | 打击/拦截窗口许可；只有识别确认且几何有效时为真 |
| `events` | 识别、接触、偏转、违规、恢复、返航等事件 |
| `failure_reason` | `WRONG_TARGET`、`STRIKE_INVALID`、`DART_HIT_PLATE`、`POSE_LOST` 等 |

阶段 one-hot 映射：

| 任务 | 121 | 122 | 123 | 124 |
| --- | --- | --- | --- | --- |
| B | `OUTBOUND/OBSERVE` | `STRIKE` | `RECOVER` | `RETURN/LAND` |
| C | `SEARCH/DETECT` | `TRACK` | `INTERCEPT/STRIKE` | `VERIFY/RECOVER/RETURN` |

## 6. 仿真环境与资产

### 6.1 场景与生成

- 当前 Sim 已完成 `/home/cocla009/下载/rmuc2027` 官方 RMUC2027 V1 场地的同源视觉与全量碰撞重构（`Sim/scripts/build/build_rmuc2027_map.py`）：
  - 外观 USD：`assets/map/rmuc2027/rmuc2027_scene.usdc`（通过 MuJoCo `d.geom_xpos/xmat` 直接导出 133 个 visual meshes、118 个侧边封口及两侧 dock 到 Z-up 真实世界坐标，无需 `rotateY(-90)`）；
  - 碰撞 USD：`assets/map/rmuc2027/rmuc2027_collision.usdc`（同源三角化 56,882 个官方碰撞体为 131 个 2m×2m 静态三角网格瓦片 + 2 个凹凸地形高度场 + 红/蓝两侧 dock 各 8 个官方碰撞盒）；
  - 语义与校验：`assets/map/rmuc2027/map_metadata.json` 记录场地与红/蓝双方语义坐标；`scripts/checks/verify_rmuc2027_map.py` 验证 visual 与 PhysX collision 误差 `max_z_diff = 7.70 mm`，两侧 dock 均稳定承托机体；
  - 场外框尺寸为 `28.0 × 16.0 m`（底板边缘），赛场侧边界围栏位于 `Y = ±7.52 m`（28 × 15 m 规则区间内）。
- 红/蓝双方起点与目标语义统一纳入配置（`teams.blue` / `teams.red`，支持 `--team blue|red|auto`）：
  - 蓝方（`+X` 侧）：dock `slot_4` `(1.03237595, 1.1366742, 1.78575)`、yaw=45°；B 打击红方基地上方 AM11 装甲板 `(-11.465, 0.0, 1.30)`（法向 `+X`）；C 守护蓝方基地上方 AM11 `(11.465, 0.0, 1.30)`（法向 `-X`），拦截红方飞镖发射口 `(-12.35, 6.71, 1.52)` 来袭飞镖；
  - 红方（`-X` 侧）：dock `slot_1` `(-1.03237595, -1.1366742, 1.78575)`、yaw=-135°（外向）；B 打击蓝方基地上方 AM11 装甲板 `(11.465, 0.0, 1.30)`（法向 `-X`）；C 守护红方基地上方 AM11 `(-11.465, 0.0, 1.30)`（法向 `+X`），拦截蓝方飞镖发射口 `(12.35, -6.71, 1.52)` 来袭飞镖。
- 场地使用现有 RMUC2027 资产；起飞点与红/蓝阵营由任务配置或训练采样（`team="auto"` 按种子轮换）覆盖。
- 装甲板位置由场地锚点 + 相对偏移给出；观察航点由板位姿沿法向按 `standoff_m` 求出，高度按 `height_m`。
- 场景生成器必须校验：起飞/观察位置不在镖的标称线上，且与镖的预测线保持配置的最小侧向距离；否则重新采样。
- 干扰板与目标板同场，编号/颜色/尺寸由配置或种子抽样；所有板共享同一资产族。
- 重置：稳定空中状态；装甲板与镖的初始状态确定；同一 seed + 配置得到同一场景、同一初始观测。
- 随机化只作用于配置允许的字段（板位姿、编号/颜色、镖发射参数、光照），并写入 `scene_id` 与日志。

### 6.2 装甲板资产

采用官方 AM01/AM11 几何：

| 项 | AM01 小装甲 | AM11 大装甲 |
| --- | --- | --- |
| 模块外形 | 140 × 125 mm（STEP 实测 141.2×127.0×51.7 mm） | 235 × 127 mm（STEP 实测 236.4×128.0×53.8 mm） |
| 命中矩形 | 135 × 125 mm | 230 × 127 mm |
| 灯条 | 两条，长 56 mm，中心距约 131.6 mm | 两条，长 56 mm，中心距约 230 mm |
| 颜色 | 红/蓝可配 | 红/蓝可配 |
| 编号贴图 | 1–5，白色印字 | 1–5，白色印字 |
| 安装 | 静态支架，板面可内倾 15° | 静态支架，板面可内倾 15° |

资产实现：

- 官方 STEP 下载：`https://rm-static.djicdn.com/tem/RoboMaster裁判系统装甲模块AM01-STEP.STEP`、`...AM11-STEP.STEP`；按镖的流程用 OpenCASCADE 读取、三角化、缩放为米、+X 为板面外法向、原点在板中心。
- 灯条：以官方几何的灯条面为基，赋红色/蓝色自发光材质；保留灯条几何或加薄层发光面。
- 编号：生成 1–5 的白色数字贴图（透明底或黑底），贴到板面中央；编号是识别 ID，不改变碰撞。
- 碰撞：使用命中矩形对应的薄盒（135×125×19 mm 或 230×127×19 mm）作为静态碰撞体；外壳不计入打击判定。
- 目标板使用独立碰撞/查询通道或 ID 掩码，供**仿真**打击窗口内的近障豁免；干扰板仍按普通障碍处理。仿真射线可扩展返回命中 prim；实机前 ToF 只返回距离/有效性，不能证明回波来源。
- 资产目录：`Sim/assets/armor_am01/`、`Sim/assets/armor_am11/`，含 `meshes/`、`usdc`、`README.md` 与 `Sim/config/assets/armor_*.yaml`。
- 参考：官方产品页（AM01/AM11 尺寸与 STEP 下载）、2025 制作规范（灯条/编号安装）、rm_aim_sim（官方 AM02/AM12 几何、19 mm 板厚、内倾 15°、红/蓝与灯条发光面）。

### 6.3 飞镖资产与标称弹道

- 资产：`Sim/assets/dart_dx_r1`（300 g，凸包碰撞，+X 机头，体积质心原点）。
- 标称弹道：发射点 `P_l` → 板中心 `P_p`，方向 `u = (P_p - P_l)/|P_p - P_l|`，速度 `v_d = u * speed_mps`；发射时 `gravityEnabled=false`，直线匀速。
- 首次与机体接触后：`gravityEnabled=true`（USD 刚体属性在接触回调中切换），保留接触前速度并接受 PhysX 冲量；镖进入自由刚体状态，后续轨迹由碰撞与重力决定。
- 镖与板的接触：若未被机体接触而命中板，记 `PLATE_HIT`，用于 C 的基线校准与失败判定。
- 发射时序：`delay_s` 后生成；生成点必须与场地/机体/板留有净空；生成时冻结一小段以保证确定性（可选）。
- 镖的自身制导不建模；直线弹道就是"100% 命中"假设的实现。速度初值 10 m/s 为工程示例，需按规则/实测回填。
- 该直线弹道是仿真假设，不是实机弹道验证；实机镖的真实弹道、制导、发射散布与质量需单独测量。
- 镖与目标板的接触通道需与 6.2 的目标板掩码配合，避免近障制停误拦。
- 实机验证可增加重力/弹道变体作为配置，但不得把直线模型当成真实弹道；真实镖的轨迹以实测为准。

### 6.4 接触与撞击判定

- 接触来源：PhysX contact events（机体-板、机体-镖、镖-板、机体-环境）。
- 预步速度：接触前最后一帧的机体/镖速度用于相对速度与入射角计算；接触帧的冲量用于记录，不参与有效性阈值。
- B：`STRIKE_CONTACT` 由机体-板接触触发；`STRIKE_VALID` 按 5.2 公式判定；无效时记录失败项。
- C：`DART_CONTACT` 由机体-镖首次接触触发；记录 `side_ratio`、`|v_p|`、接触法向、接触前悬停时长；`DART_DEFLECTED` 由接触后镖轨迹与板的最近距离判定。
- 接触去抖：同一对刚体在短窗口内的多次接触合并为一次事件，取首次有效接触。
- 所有接触事件带时标、帧号、几何与冲量，进入日志与回放。

### 6.5 感知模拟

两种适配器共用接口：

```python
class TargetObserver:
    def observe(self, frame: FrameMeta, truth: SceneTruth | None) -> ObserverOutput: ...
```

- `sim_ideal`：读场景真值，返回装甲板/镖的完美报告；可选注入延迟、噪声、丢帧，用于早期课程。日志 `source=sim_ideal`，验收不作为最终视觉证据。
- `sim_vision`：前视相机渲染 → 检测 → 位姿/编号/速度估计；加入采集时标、推理延迟、丢帧、噪声与有效距离限制。最终验收使用此模式。
- 装甲板检测：灯条配对 → 板位姿/PnP → 中央编号 ROI → 1–5 分类；输出 ID、颜色、尺寸类、法向、置信度、时标。颜色由灯条像素判定。
- 飞镖检测：渲染图像上的小目标检测/跟踪，输出位置、速度、置信度；受 60° 视场与有效检测距离限制，超视场时报告无效。
- 位姿健康：`sim_ideal` 恒有效；`sim_vision` 可按撞击冲量注入短暂失跟/精度下降（如 0.2–0.5 s），任务状态机据此进入保护/中止。失定位后不得假设零速度可悬停，按飞控故障处置停止、移交或降落。
- 当前深度相机在无新帧时抛 `RuntimeError`（`Sim/airplan_sim/rendered_depth.py:151-152`）；适配器必须把缺帧、重复帧、乱序帧转为无效掩码/保护状态，不得让异常穿透训练或策略。
- `sim_ideal` 结果单列为接口/早期训练证据，不作为视觉验收；正式评估必须使用 `sim_vision`。
- 视觉无效性验收：画面外、遮挡、陈旧帧必须返回 `valid=0`；加噪声/丢帧不能替代这些几何与时效检查。
- 当前仿真相机是 RTX 几何深度；真实双目、图像识别、内外参与有效视场仍未验证，`sim_vision` 只代表仿真图像基线，不等同实机视觉。
- 策略输入只经 ObservationBuilder；真值只用于奖励、终止与离线评估。

### 6.6 场景校准

- 无飞机干预：镖从发射点沿标称弹道命中板，`PLATE_HIT` 必须为真；否则修正发射点/速度/板位姿。
- B 无打击基线：飞机完成观察与返航，不撞板；验证识别与返航链路。
- 同一 seed + 配置：场景、初始观测、镖发射时序、板报告完全一致；日志哈希可核对。
- 校准记录作为验收证据的一部分，不参与策略训练。
- sim 基线校准（无干预 100% 命中）只证明仿真场景自洽，不是实机弹道验证；两者结果分列。
- B/C 接触后的定位保持、可控与返航必须由新增测试覆盖；现有非接触绕障回归不作为证据。

## 7. 安全保护层

### 7.1 职责

`SafetyGate` 独立于策略，按模式与状态给出可执行速度/偏航，记录原始动作、执行动作、保护原因与租约。策略输出只是候选，保护层是否决者。保护循环以 50 Hz 独立于 20 Hz 策略运行；策略卡住时租约超时立即制动或移交。

### 7.2 规则

| 条件 | 动作 |
| --- | --- |
| 模式切换 | 按 4.4 表限制前向/横移/偏航与合速度 |
| 打击/拦截窗口未开 | 禁止使用 `STRIKE`/`INTERCEPT` 档速度，仿真压回 `NAV_TRAIN`/`OBSERVE` 上限，实飞压回 `NAV_FLIGHT` |
| 打击窗口开启 | 仅在识别确认、板报告有效、机体位于板法向接近锥内（初始 30°）、位姿健康时开窗；任一失效立即关窗 |
| 打击段目标板（仅仿真） | 仿真打击窗口内按射线命中身份/掩码豁免目标板；实机前 ToF 只返回距离/有效性，无法证明回波来源，保护层不得继承该豁免 |
| 实机近靶接近 | 目标确认、走廊清空与独立保护回归通过后才允许；未通过时全场按普通障碍制停 |
| 前 ToF/扇区近障 | 减速/制停；打击段仍然生效，但仿真目标板按上一行豁免 |
| 可见性失效 | 关窗并压回安全速度 |
| 位姿健康失效 | 关窗、进入保护/中止；按配置停止、移交飞控或降落；不得假设零速度可悬停 |
| 镖头对头威胁（C） | 触发 `EVADE` 侧向规避；不允许硬抗 |
| RC 接管 | 立即让出控制；记录接管时标与飞控模式 |
| 租约超时 | 50 Hz 独立保护循环检查租约；过期立即制动或移交，附加延迟 ≤20 ms 或立即制动（T065），不依赖策略下一次输出 |

### 7.3 速度包线

- 现有 `VelocityEnv` 的 1.0 m/s 改为按模式配置；仿真用 `NAV_TRAIN`/`STRIKE`/`INTERCEPT`，实飞首飞用 `NAV_FLIGHT` 的 0.5/0.25/0.5，二者不得混用。
- `STRIKE`/`INTERCEPT` 初始 3.0 m/s 仅用于仿真；实机放行需推进、姿态、结构撞击与制动实测，以及 T105 整链 ≤180 ms。
- 高速非接触避障继承 T104–T108：同实装配置的可靠探测距离、整链延迟、保证减速度与停距；漏检与未触发减速事件单列，不用分段 P99 相加。
- 高速放行样本：≥200 次观测→设定点事件、≥100 个有效制动样本；样本不足或环境未覆盖不判通过；不得把分段 P99 相加。
- 打击窗口的高度/姿态包线单独配置；窗口外保持常规安全限速。

## 8. 训练设计

### 8.1 运行器与并行

- 基线：SB3 PPO（与既有计划一致），连续动作 3 维，每任务独立权重；A 用 v1 观测，B/C 用 v2 观测。
- 远程 4090：Isaac Lab/PhysX 批量环境；本机 RTX 3060：冒烟、回放、小规模对照。
- 运行器可用 RSL-RL 做吞吐对照，但必须过同一观测/动作契约与一致性验证。

### 8.2 策略与课程

| 任务 | 观测 | 动作 | 课程 |
| --- | --- | --- | --- |
| A | v1 100 | 3 | 空场 → 静障 → 未知扇区 → 随机化 |
| B | v2 128 | 3 | 近距静止板 → 远距/观察航点 → 干扰板/错 ID → 返航降落 → 视觉延迟/丢帧 |
| C | v2 128 | 3 | 低速直线镖（5 m/s）→ 10 m/s → 15 m/s → 不同发射几何 → 检测延迟/丢帧 → 违规惩罚与规避 |

课程切换以通过的回合数和成功率门槛为准；不通过不上调难度。

### 8.3 奖励

通用：PBRS 塑形；真实终止的下一势为 0；普通时间截断保留 bootstrap；每项独立记录。A 的常规时限按截断处理（评估记超时未达标）；B/C 的任务期限按 terminated 失败；训练器步数上限按 truncated。

B 初始项：

| 项 | 初值 | 说明 |
| --- | --- | --- |
| 观察航点进展 | PBRS，权重 2.0 | 距离/航向进展 |
| 识别确认 | +5 | 连续 N 帧正确 ID/颜色 |
| 错 ID/无目标确认 | −10 | 误确认 |
| 打击接近塑形 | 权重 1.0 | 距离、法向对准、速度余量 |
| 有效打击 | +20 | 速度/入射角/命中矩形/位姿全满足 |
| 无效打击 | −10 | 任一判定失败 |
| 姿态/恢复 | 权重 0.5 | 撞后恢复与稳定 |
| 返航/降落 | +20 | 到达并降落 |
| 碰撞/坠机 | −25 | 环境接触/失稳 |
| 位姿丢失 | −15 | VIO 失效 |
| 每步时间 | −0.01 | 效率 |

C 初始项：

| 项 | 初值 | 说明 |
| --- | --- | --- |
| 搜索/检测 | +5 | 首次有效飞镖报告 |
| 跟踪维持 | 0.1/s | 有效报告持续 |
| 拦截几何塑形 | 权重 1.0 | 侧向比、接近速度、TTC |
| 侧向撞击 | +10 | 有效接触几何 |
| 偏转成功 | +25 | 镖不再命中板 |
| 板被命中 | −25 | 任务失败 |
| 违规（迎头/预置等待） | −30 | 规则禁止 |
| 坠机/位姿丢失 | −25 / −15 | 自身生存 |
| 返航/降落 | +20 | 完成 |
| 每步时间 | −0.01 | 效率 |

### 8.4 终止与截断

| 任务 | 终止（terminated） | 截断（truncated） |
| --- | --- | --- |
| A | 到达、碰撞、越界、失估计 | 常规时间上限（`TIME_LIMIT`；评估记超时未达标） |
| B | 完成、坠机、位姿丢失、无效打击耗尽、越界、任务期限超时（`DEADLINE_EXCEEDED`） | 训练器步数上限（`TRAIN_STEP_LIMIT`） |
| C | 偏转成功并返航/降落、板被命中、坠机、位姿丢失、越界、任务期限超时（`DEADLINE_EXCEEDED`） | 训练器步数上限（`TRAIN_STEP_LIMIT`） |

任务期限指任务规则内的硬失败（B 的观察/打击/返航超时，C 的搜索/拦截/验证超时），进入 terminated；A 的常规时限与原方案一致，进入 truncated，评估单独记超时。训练器为采样设置的步数上限统一为 truncated。B 的观察超时若按配置执行安全返航，返航动作可以成功，但任务结果仍记 `DEADLINE_EXCEEDED` 失败；C 的超时同理。

### 8.5 域随机化

- 机体质量 ±10%、推力/时间常数、动作延迟、VIO 噪声与失跟概率。
- 装甲板：编号 1–5、红/蓝、大小、位姿与内倾角、光照。
- 镖：发射点、速度（课程档内）、发射时序。
- 训练与留出场景分离；留出集固定种子与配置清单。

## 9. 评估与验收

### 9.1 指标

| 指标 | 定义 | 目标 |
| --- | --- | --- |
| A 成功率 / 碰撞率 | 到达且低速达标 / 接触环境 | ≥90% / ≤2% |
| A 超时 | 常规时限到达，评估记未达标；训练为截断 | 与到达/碰撞分开统计 |
| A 路径效率 | 路径长度中位数 / 安全最短路 | ≤1.5× |
| A 保护干预 | 保护干预步占比 | <15% |
| A 需绕行子集 | 成功率 vs 规则/仅制停基线 | 高于两者 |
| B 正确确认率 | 正确 ID/颜色/时效的确认回合占比 | ≥95% |
| B 误确认次数 | 错 ID/无目标样本中的确认次数 | 0 |
| B 有效打击率 | 速度/入射角/命中矩形/位姿全满足 | ≥90%（工程初值） |
| B 返航判达 | <0.25 m 且 <0.25 m/s 维持 0.5 s | 达成 |
| C 拦截成功率 | 偏转有效且自身存活/返航 | ≥85%（工程初值） |
| C 违规拦截次数 | 迎头/预置等待 | 0 |
| C 板命中次数 | 镖命中被保护板 | 0（验收工况） |
| C 偏转余量 | 镖与板最近距离 | > 配置安全余量 |
| 安全 | actor P99 / 整链危险事件到减速 P99 | ≤2 ms / ≤180 ms（T105，样本规则见 7.3） |
| 生存 | 不坠机、位姿不丢失 | 全部验收回合 |

### 9.2 基线与对照

- A：直指目标、仅保护制停、手写扇区绕障（已有）；PPO 的原始动作与执行动作在同场景、同保护层下对照，确认绕行由策略而非保护层完成。
- B：脚本化"对准-加速-撞击"基线；与 PPO 使用相同场景、传感与保护层。
- C：脚本化"侧向拦截"基线；对照 PPO，重点看违规次数与偏转余量。
- 现有绕障回归是非接触，不能作为 B/C 接触后证据；B/C 必须新增接触后定位保持、机体可控与安全返航测试。

### 9.3 测试矩阵

| 层级 | 内容 | 证据 |
| --- | --- | --- |
| 单元 | 观测索引/归一化、动作映射、状态机转移、打击/偏转公式、配置校验 | 测试日志与覆盖率 |
| 集成 | 无干预基线命中、B 打击回放、C 拦截回放、保护层故障注入 | 事件序列与回放 |
| 回归 | 同一 seed 的 obs/动作/事件一致；策略 PyTorch/ONNX 一致 | 哈希与逐帧对照 |
| 终止 | 最后一步到达、同 tick 碰撞/到达优先级、A 时限截断、B/C 任务期限 terminated、训练器上限 truncated | 标签与回报对照 |
| 感知无效性 | 画面外、遮挡、陈旧帧必须 valid=0；sim_ideal 与 sim_vision 结果分列 | 无效掩码与分列报告 |
| 时序异常 | 缺帧、重复帧、乱序、陈旧帧进入预期无效/保护；相机无新帧不抛穿 | 帧计数、掩码与保护原因 |
| 契约 | 任务/观测 schema 固定；v1 100 维回归；v2 128 维 | observation_space 与打包测试 |
| 验收 | 每训练种子 ≥200 留出回合（A/B/C 按方案要求） | 报告与完整回放 |

### 9.4 证据

- 场景与配置清单、资产/标定/schema 哈希、训练命令、checkpoint、留出评估报告、至少一段完整任务回放。
- 每回合日志含输入、原始动作、执行动作、识别/接触/违规事件与位姿健康。

## 10. 实机迁移（单列）

本节只列任务系统的增量；SITL、ARM、飞控与实飞基础任务沿用最小实施计划的 T070 之后。

| 项 | 内容 | 通过条件 |
| --- | --- | --- |
| 物理装甲板 | 官方 AM01/AM11 模块安装在支架，编号贴纸/灯条红蓝可配 | 图像视距与识别率满足场景要求 |
| 物理镖与发射 | 使用现有镖架与 300 g 镖，隔离区低速发射；触发装置留在发射器 | 无干预命中板；安全区清空 |
| 撞击与 VIO | 台架/低速飞行撞击板，记录冲量、姿态、VIO 失跟与恢复 | 不坠机、位姿可恢复 |
| 速度包线 | >2 m/s 推进、姿态、制动与结构实测 | 打击窗口内可控、可制停 |
| 安全链 | RC 接管、看门狗、低电量、定位失效、返航/降落；失定位无悬停假设 | 故障注入进入预期保护状态 |
| 高速非接触避障 | 继承 T104–T108：同实装配置的探测距离、整链延迟、保证减速度与停距；漏检/未触发减速事件单列 | 通过后才放行高速档 |
| 保护/发布循环 | 50 Hz 保护与发布独立于 20 Hz 策略；策略卡住时看门狗按时接管 | 注入策略阻塞/超时，检查接管时延 |
| 实机近靶接近 | 目标确认、走廊清空与独立保护回归；前 ToF 无身份时不豁免 | B/C 打击走廊验证 |
| 接触后证据 | 撞击后定位保持、姿态可控、安全返航与降落 | B/C 接触后验收 |
| 状态契约 | T011：三轴角速度、精度、采集/到达时刻、reset/质量字段 | 仿真/SITL/实机状态消息一致 |
| 视觉 | 真实双目、图像识别、内外参与有效视场验证 | sim_vision 对照与实机识别通过 |
| 装桨与结构 | 52 mm 轴距 vs 65 mm 桨约 13 mm 重叠核对；实际桨径/旋向/机架版本 | 推进与飞行许可成立 |
| 整链延迟 | T105：≥200 观测事件、≥100 有效制动样本、P99 ≤180 ms | 高速档放行 |
| 验收 | 与仿真同一指标、同一日志字段 | 记录归档，可复核 |

实机打击/拦截只在划定的隔离区域、按批准的速度与距离进行；未完成结构/VIO 标定前不放行 >2 m/s 撞击。M18 的前置还包括同版本 SITL、ARM 并发、无桨故障注入、低速试飞；A 首飞按 T018 的 0.5/0.25/0.5 验收。高速非接触避障继承 T104–T108；低速与高速都沿用 50 Hz 独立保护/发布循环（策略 20 Hz）。

## 11. 风险与待定项

| 风险/待定 | 影响 | 处理 |
| --- | --- | --- |
| 场地锚点、发射点、板位姿未测绘 | 场景无法落地 | 用配置占位；场地测绘后回填并冻结 seed 清单 |
| 镖速未定 | 拦截难度与课程档位 | 工程初值 5/10/15 m/s；规则/实测后回填 |
| 编号识别在仿真/实机的可靠性 | B 确认率、误确认 | 灯条+编号贴图；分类器训练与留出验证；`sim_vision` 验收 |
| 前视 60° 视场/3 m 深度 | 飞镖发现距离 | 限定来袭扇区或搜索机动；RGB 检测距离标定 |
| VIO 撞击失跟 | B/C 失败与安全 | 撞击扰动模型、健康判据、保护/中止 |
| >2 m/s 包线未标定 | 实机放行阻塞 | 台架推进/结构/制动力测试；仿真先行 |
| 违规判定阈值未规则确认 | C 验收争议 | 阈值配置化，记录几何原始量；评审确认 |
| 每任务独立策略的维护成本 | 训练/部署工作量 | 统一接口与观测 schema；后续可蒸馏/共享 |
| 300 g 质量误差 | 碰撞动力学 | 称重回填；训练域随机化 ±10% |
| 桨盘重叠 13 mm | 装桨/推进/飞行许可不成立 | 核对实际桨径/旋向/机架版本，装桨前测量 |
| 真实双目/图像识别未验证 | sim_vision 不等于实机视觉 | 台架/回放/实机视场与编号识别验收 |
| 速度档混用 | 仿真 1.0/3.0 被误当实飞许可 | 仿真档与实飞首飞档分离；T105/台架放行 |
| 目标板近障豁免缺失 | 保护层阻止计划内撞击 | 打击窗口按 ID/位姿/通道掩码豁免；其他障碍仍制停 |
| 前 ToF 无物体身份 | 实机无法按目标板豁免 | 实机保护不继承仿真豁免；近靶走廊单独验证 |
| 策略卡住/保护循环不独立 | 看门狗无法按时接管 | 50 Hz 独立保护循环与租约超时测试 |
| 数据年龄用到达延迟 | 旧帧被当作新帧 | 同一单调钟 + 使用时刻 − 采集时刻；缺帧/重复/乱序测试 |
| 实机接触后证据不足 | B/C 放行无依据 | 台架/低速接触后定位、可控、返航测试 |

## 12. 里程碑任务表

| ID | 任务 | 依赖 | 产物 | 验收证据 |
| --- | --- | --- | --- | --- |
| A01 | A 环境契约（空中初始化、首帧观测、vx/vy 执行、终止语义） | M03 | `test_a_contract.py`、`env.py` A 分支 | 首帧有效、零动作、9/10 tick 判达、A 时限截断、缺帧/重复/乱序保护 |
| A03 | v1 观测打包与基线回归（T015/T016） | M03 | `observation.py` v1 分支、golden | 100 维索引/掩码/归一化与 T015 一致 |
| A04 | 三轴动作响应与非接触保护回归（T018/T038/T042） | A01、M05 | 动作响应测试、保护回归 | 三轴响应一致、非接触保护回归、原始/执行动作对照 |
| A02 | A 训练与留出评估（v1 100、T018 低速档） | A01、A03、A04 | A checkpoint、评估报告 | T042 全部门槛：成功 ≥90%、碰撞 ≤2%、路径中位数 ≤1.5×、干预步 <15%、需绕行子集优于基线 |
| M01 | 装甲板资产（AM01/AM11 + 灯条 + 编号贴图） | — | `Sim/assets/armor_am01/`、`Sim/assets/armor_am11/`、配置 | 资产加载、尺寸/灯条/编号渲染截图 |
| M02a | A 场景与配置（无装甲板依赖） | — | `a_nav.yaml`、A 场景生成 | 同 seed 一致、A 场景不依赖 M01 |
| M02b | B/C 场景与配置（装甲板/干扰板/镖发射） | M01 | `b_strike.yaml`、`c_intercept.yaml`、场景生成 | 同 seed 一致、校准基线 |
| M03 | `MissionEnv` 与事件 API（固定任务/观测 schema、首帧） | M02a | `env.py`、`events.py` | reset/step、固定 obs、首帧、终止原因 |
| M04 | 观测 v2 契约与打包 | M03 | `observation.py`、schema 测试 | 128 维、v1 回归、索引/掩码/归一化 |
| M05 | 模式动作与打击窗口缩放（NAV_TRAIN/NAV_FLIGHT 分离） | M03 | `action.py`、安全配置 | 零动作、限幅、模式切换、偏航缺口记录 |
| M06 | `SafetyGate`（目标板豁免、无悬停假设） | M04、M05 | `safety.py` | 故障注入、窗口开关、目标板豁免、租约 |
| M07 | B 状态机与打击判定 | M04、M06 | `controller.py`（B） | 状态迁移、有效/无效打击回放 |
| M08 | B 任务环境（板/干扰板/奖励/终止/接触后测试） | M07、M02b | `b_strike.yaml`、`rewards.py` | 无干预返航、打击分支、接触后定位/可控/返航 |
| M09 | B 训练与基线 | M08 | checkpoint、训练命令 | 留出打击 ≥90%、确认 ≥95%、超时 terminated |
| M10 | B 评估与回放 | M09 | 评估脚本、报告 | 指标、误确认 0、完整回放 |
| M11 | 感知适配（sim_ideal/sim_vision、无效性测试） | M04 | `observer.py`、检测基线 | 延迟/噪声/丢帧、画面外/遮挡/陈旧无效、分列 |
| M12 | 飞镖场景与基线命中校准 | M01、M02b、M03 | `c_intercept.yaml`、镖发射 | 无干预 100% 命中记录；标注为仿真假设 |
| M13 | C 状态机（搜索/跟踪/拦截/偏转/规避） | M06、M12 | `controller.py`（C） | 状态迁移、违规/偏转回放 |
| M14 | C 任务环境（拦截接触、违规判定、奖励、接触后测试） | M13、M02b | `contacts.py`、`c_intercept.yaml` | 事件序列、违规计数、接触后稳定性/返航 |
| M15 | C 训练与基线 | M14 | checkpoint、训练命令 | 留出拦截 ≥85%、违规 0、超时 terminated |
| M16 | C 评估与回放 | M15 | 评估脚本、报告 | 偏转余量、板命中 0、完整回放 |
| M17 | 实机接口与 SITL 适配 | M06（视觉部分 M11） | 速度/动作/状态接口 | SITL 闭环、故障注入、T011 状态契约 |
| M18 | 实机隔离区验收 | M17、同版本 SITL/ARM 并发、无桨故障注入、低速试飞、T105 | 报告与记录 | 撞击/VIO/接管/返航、接触后可控与定位保持、整链 P99 ≤180 ms |

执行顺序：M02a/M03→A01→A03/A04→A02（A 基线）；M01→M02b→M03→M04/M05→M06→M07→M08→M09→M10；M11 可与 M08–M10 并行；M12→M13→M14→M15→M16；M17 基础接口在 M06 后启动，视觉联调在 M11 后；M18 需 M17 + 同版本 SITL/ARM 并发 + 无桨故障注入 + 低速试飞 + T105。A 任务复用既有 T 任务，但 A01/A02/A03/A04 是其独立验收入口。

## 13. 参考

- 官方装甲模块产品页（AM01/AM11 尺寸、使用说明书、STEP 下载）：https://www.robomaster.com/zh-CN/products/components/detail/149
- RoboMaster 2025 机甲大师高校系列赛机器人制作规范手册（装甲模块安装、编号设置）：https://terra-1-g.djicdn.com/b2a076471c6c4b72b574a977334d3e05/RoboMaster%202025%20%E6%9C%BA%E7%94%B2%E5%A4%A7%E5%B8%88%E9%AB%98%E6%A0%A1%E7%B3%BB%E5%88%97%E8%B5%9B%E6%9C%BA%E5%99%A8%E4%BA%BA%E5%88%B6%E4%BD%9C%E8%A7%84%E8%8C%83%E6%89%8B%E5%86%8CV1.2.0%20(20250403).pdf
- rm_aim_sim（Godot 自瞄仿真，官方 AM02/AM12 几何、灯条、编号贴图）：https://github.com/dengzhihang520/rm_aim_sim
- Daedalus / bevy_robomaster_simulator（大/小装甲、双色灯条、图像→标注→推理闭环）：https://github.com/Blackjack200/bevy_robomaster_simulator
- PlugYourRM（可插拔自瞄跟踪仿真）：https://github.com/Jacob123-p/PlugYourRM
- rm_auto_aim（灯条检测、PnP、EKF 跟踪参考）：https://github.com/FaterYU/rm_auto_aim
- simple_aim（灯条 56 mm、小/大装甲 135/230 mm 教学实现）：https://gitcode.com/seu-cx-solaris/simple_aim
- 官方 ARM 模块 STEP：`https://rm-static.djicdn.com/tem/RoboMaster裁判系统装甲模块AM01-STEP.STEP`、`...AM11-STEP.STEP`
- 本项目镖资产：`Sim/assets/dart_dx_r1/README.md`

## 14. 附录

### A. 观测 v2 快速核对

- 总维数 128，FP32，有限值；0–99 与 T015 完全一致。
- 无效语义：向量填 0、标志填 0、置信度 0、年龄 0；不得出现 NaN/Inf。
- 归一化范围与 `schema_id` 绑定；修改范围即升级 schema。
- 编号 1–5 不进入策略；识别确认由 MissionController 完成。

### B. 事件最小字段

`episode_id, t_s, frame_id, task, phase, mode, event, payload(dict), config_hash, schema_id, policy_hash, asset_hashes`。

### C. 术语

- `B_h`：机头航向水平系，前/左/上。
- `STRIKE`：B 的打击模式；`INTERCEPT`：C 的拦截模式。
- `STRIKE_VALID`：速度、入射角、命中矩形、位姿健康全部满足。
- `DART_DEFLECTED`：接触后镖轨迹不再命中被保护板且最近距离大于安全余量。
- `sim_ideal` / `sim_vision`：理想/视觉感知适配器标记。

## 15. 修订记录

- 1.0（2026-12-01）：导入官方 RMUC2027 V1 场地（MuJoCo visual → USD），新 base scene 使用 rotateY(-90) 纠正转换坐标，飞机移到 positive dock；B 装配与 C 校准在新场景通过。官方全量 collision（56,898 geoms）尚未导入，第一版用旧简化 collision 代理；base/outpost/armor/launch 语义坐标仍待补。
- 0.9（2026-12-01）：正式 B/C 接触面统一为 `contact_surface=model`，probe 仅诊断；补充模型撞击姿态/接触点学习；落地 Gymnasium 适配器、C PPO 配置和云端训练入口；本地仅做 PPO 冒烟，正式训练在云端 4090。
- 0.8（2026-12-01）：确立 B/C 接触面与撞击姿态契约：接触面用模型/真实保护结构，probe 降为诊断；撞击姿态、接触时机和接触点交给策略/RL；C 当前失败解释为撞击姿态/接触点问题，不直接归因硬件强度；补充 C 的撞击姿态奖励和课程方向。
- 0.7（2026-12-01）：C 接触面收回到正式配置（0.13 m 前伸、0.15 m 截面）；0.30 m 仅保留为诊断结论，不作为硬件；0.15 m 下脚本基线未形成接触，明确“末段接触点/时机交给策略学习”，RECOVER 仍需低力矩/居中接触或专门恢复控制。C 仍未完成。
- 0.6（2026-12-01）：C 闭环推进到真实接触/偏转：5.75 s `DART_CONTACT`（侧向比 0.573，约 13.4 N）、5 s 后 `DART_DEFLECTED`（板距 7.49 m）；新阻断为撞击后姿态/高度恢复失败（RECOVER）。C 仍未完成；0.30 m 侧向接触杆和 5 m/s 为仿真基线。
- 0.5（2026-12-01）：加入 C 仿真实现状态：场景/飞镖刚体/视觉代理/状态机/安全门控已落地，无干预校准通过；完整 C 闭环尚未形成拦截接触，明确标记 WIP；C 仿真基线改为 5 m/s、侧方 0.6 m 起始，10 m/s 仍为待实测工程示例；INTERCEPT 仿真包线放宽为 6/2/1.5，仅仿真。
- 0.4（2026-12-01）：补充 B 居中撞击杆接口与仿真闭环结果；明确实机杆件、质量/惯量、桨盘净空和相机遮挡为放行条件；撞击判定改用杆尖偏置并收紧平面容差。
- 0.3（2026-12-01）：按第二轮复查修正：A02 依赖改为 v1 打包/三轴响应/非接触保护回归并补 A03/A04；数据年龄改为同一单调钟下"使用−采集"，补缺帧/重复/乱序测试；A02 引用 T042 全部门槛；实机补 T104–T108 与 50 Hz 独立保护/发布；目标板豁免限定仿真、实机 ToF 无身份时不得继承；补充实机接触后证据与弹道变体说明。
- 0.2（2026-12-01）：按复查修正：仿真/实飞速度档分离；任务与观测 schema 固定；T011 状态契约补全；目标板近障豁免；A01/A02 与 M02a/M02b 里程碑；M17/M18 依赖与 T105 整链延迟；终止语义按任务区分（A 截断、B/C 任务期限 terminated、训练器上限 truncated）；sim_ideal 证据口径；桨盘净空与真实视觉风险。
- 0.1（2026-12-01）：初版。
