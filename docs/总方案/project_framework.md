# micro150 仿真任务系统工程框架

版本 0.2 · 2026-12-01

本文只覆盖 `Sim/` 下的仿真与训练实现；仓库根目录的 C++ 实机代码（`CMakeLists.txt`、`modules/`、`libs/`、根 `config/`）不在范围内，不新增、不修改。

本文回答三个问题：代码放在哪里、模块之间怎么依赖、出了问题先看哪里。它是 [任务系统设计实现文档](rl_mission_system_design.md) 的工程结构补充；任务语义、接口字段和验收门槛以设计文档为准，本文不重复。

## 1. 五分钟读懂

一句话：**契约层只描述数据，适配层只连接外部，任务层只做决策，编排层只按固定顺序调用，CLI 只做参数与输出。**

```text
CLI → MissionEnv（固定任务/观测 schema）
        ├─ ScenarioGenerator   场景、板、镖、种子
        ├─ MissionController   阶段、模式、安全航点、打击许可
        ├─ TargetObserver      装甲板/飞镖报告（sim_ideal / sim_vision）
        ├─ ObservationBuilder  100 / 128 维契约
        ├─ Policy              每任务 PPO 或脚本基线
        ├─ SafetyGate          限速、窗口、否决、租约
        ├─ SpeedBackend        Isaac / SITL / 回放
        └─ Logger/Evaluator    事件、指标、回放
```

一个 50 ms 控制周期的固定顺序：

1. 从后端读状态（位姿、速度、健康、扇区、前 ToF）。
2. 采集/对齐传感器，生成板/镖报告与年龄。
3. `MissionController` 更新阶段、模式、安全航点、打击许可。
4. `ObservationBuilder` 打包观测。
5. 策略产生 3 维原始动作。
6. `SafetyGate` 产生执行动作与保护原因。
7. 后端推进 10 个 5 ms 物理子步。
8. 处理接触/撞击、镖状态、目标命中。
9. 计算奖励、终止/截断、事件。
10. 写日志；进入下一周期。

**改动去哪找：**

| 要改的东西 | 先看 |
| --- | --- |
| 任务行为、阶段、打击/拦截判定 | `Sim/airplan_sim/mission/` |
| 观测/动作/状态/报告的字段与语义 | `Sim/schemas/` + `Sim/airplan_sim/contracts/` |
| 场景、板位姿、镖发射、种子 | `Sim/airplan_sim/envs/scenario.py` + `Sim/config/missions/` |
| 感知、编号识别、延迟/丢帧 | `Sim/airplan_sim/perception/` |
| 奖惩、课程、PPO | `Sim/airplan_sim/training/` |
| 限速、打击窗口、看门狗 | `Sim/airplan_sim/safety/` |
| 指标、报告、验收 | `Sim/airplan_sim/eval/` |
| 命令行、调试开关 | `Sim/airplan_sim/cli/` |
| 资产与网格 | `Sim/assets/` + `Sim/scripts/build/build_*.py` |

## 2. 目标与原则

目标：

- **整齐**：目录按职责分层，命名能看出单位、坐标系和用途。
- **详细**：契约、顺序、失败原因、验收证据都有明确位置。
- **可调试**：每一步都能回答"现在在哪个阶段、为什么是这个动作、保护层有没有否决、数据新不新鲜"。
- **人类可读**：文件短、函数纯、命名直白、测试即示例；不靠注释解释复杂控制流。
- **可增量**：先仿真闭环，再实机；不推翻现有教学代码和已验证模块。

原则：

1. **单一职责**：一个文件只放一个概念；一个函数只做一件事。
2. **依赖单向**：契约/核心 ← 适配 ← 任务/训练 ← 编排 ← CLI；禁止反向和循环依赖。
3. **契约先行**：字段、索引、单位、坐标系、无效语义先写进 schema，再写代码；代码与 schema 有一致性测试。
4. **配置驱动**：不在代码里写场景位置、速度阈值、奖励系数；一律 YAML + 数据类 + 哈希。
5. **可观测**：事件日志 + 逐步数组 + 回放 + 调试命令，四件套齐全。
6. **确定性**：同 seed、同配置、同动作序列 → 同观测、同事件、同结果。
7. **失败分层**：配置/契约错误立即失败；传感器异常转无效掩码；安全异常进入保护状态。三者不能混为一谈。
8. **增量迁移**：新代码用新结构；旧的 `velocity_env.py`、`depth_sectors.py`、教学代码保持可用，不搞一次性大搬迁。

## 3. 仓库布局

```text
Sim/
├── pyproject.toml                    # 打包、工具、入口点（当前为空，待启用）
├── schemas/                          # 仿真契约规范源（YAML，仅本仓库 Python 使用）
│   ├── state.yaml
│   ├── observation_v1.yaml
│   ├── observation_v2.yaml
│   ├── action.yaml
│   ├── reports.yaml
│   └── events.yaml
├── airplan_sim/
│   ├── core/                         # 纯工具：帧、时间、数学、错误
│   │   ├── frames.py
│   │   ├── time.py
│   │   ├── math.py
│   │   └── errors.py
│   ├── contracts/                    # 运行时数据类型与打包
│   │   ├── state.py
│   │   ├── reports.py
│   │   ├── observation.py
│   │   ├── action.py
│   │   └── events.py
│   ├── config/                       # YAML 加载、校验、哈希
│   │   ├── loader.py
│   │   └── schema.py
│   ├── envs/                         # 编排：环境、场景、回放
│   │   ├── mission_env.py
│   │   ├── scenario.py
│   │   └── replay.py
│   ├── mission/                      # A/B/C 状态机与任务规则
│   │   ├── controller.py
│   │   ├── phases.py
│   │   ├── b_strike.py
│   │   └── c_intercept.py
│   ├── perception/                   # 观察者与检测适配
│   │   ├── observer.py
│   │   ├── ideal.py
│   │   └── vision.py
│   ├── safety/                       # 保护层
│   │   ├── gate.py
│   │   ├── limits.py
│   │   └── watchdog.py
│   ├── training/                     # 奖励、课程、PPO 适配
│   │   ├── rewards.py
│   │   ├── curriculum.py
│   │   └── ppo.py
│   ├── eval/                         # 指标、报告、验收
│   │   ├── metrics.py
│   │   └── report.py
│   ├── logging/                      # 逐步日志、事件、调试 trace
│   │   ├── episode.py
│   │   └── trace.py
│   ├── cli/                          # 唯一命令行入口
│   │   ├── main.py
│   │   └── commands.py
│   ├── # 以下为既有模块，保持不动：
│   ├── velocity_env.py
│   ├── depth_sectors.py
│   ├── forward_range.py
│   ├── propulsion.py
│   ├── rendered_depth.py
│   ├── sector_avoidance.py
│   └── airframe.py
├── config/                           # YAML（按用途分组；旧路径保留）
│   ├── missions/{a_nav,b_strike,c_intercept}.yaml
│   ├── assets/{armor_am01,armor_am11,dart_dx_r1}.yaml
│   ├── safety/{sim_train,flight_first}.yaml
│   └── training/{ppo_a,ppo_b,ppo_c}.yaml
├── assets/
│   ├── micro150/
│   ├── map/rmuc_field/
│   ├── armor_am01/
│   ├── armor_am11/
│   └── dart_dx_r1/
├── scripts/                          # 现有构建/查看脚本；新 CLI 放包内
├── tests/
│   ├── unit/
│   ├── golden/
│   ├── integration/
│   └── isaac/                        # 标记为慢测
├── docs/study/                       # 教学代码，保持不动
├── runs/                             # 训练/评估输出（gitignore）
├── artifacts/                        # 验收报告与归档（gitignore/按需）
└── README.md
```

说明：

- 仓库根目录的 `CMakeLists.txt`、`modules/`、`libs/`、`config/`、`third_party/` 属于实机/基础代码，本框架不修改；不创建根级 `common/`。
- 新代码全部进 `Sim/airplan_sim/` 的新包；现有扁平模块不改路径，作为底层适配器被新代码调用。
- `Sim/schemas/` 是仿真契约的规范源；`Sim/airplan_sim/contracts/` 是它的 Python 运行时镜像，两者有一致性测试。
- `Sim/config/` 新配置按用途分组；已有的 `micro150*.yaml` 暂时保留原路径，避免破坏现有脚本和教学代码。
- `airplan_sim/config/` 是配置加载代码，`Sim/config/` 是 YAML；两者同名但路径前缀不同，阅读时先看前缀。
- `contracts/observation.py` 同时放布局与纯打包函数；`MissionEnv` 只负责提供输入，不重复拼装逻辑。
- 未来实机适配不在本框架；不改现有扁平模块的路径和语义。
- `Sim/runs/` 与 `Sim/artifacts/` 不提交训练产物；验收报告可按需提交摘要。

## 4. 分层与依赖规则

| 层 | 包 | 可以依赖 | 禁止依赖 | 说明 |
| --- | --- | --- | --- | --- |
| L0 | `core/`、`contracts/` | 标准库、numpy | Isaac、任务、训练、CLI | 纯函数与数据；可单测、可离线跑 |
| L1 | 现有 `velocity_env.py`、`depth_sectors.py`、`rendered_depth.py` 等 | L0 | 任务、训练、CLI | Isaac/物理适配；可被替换 |
| L1 | `perception/ideal.py`、`perception/vision.py` | L0 | 任务、训练、CLI | 观察者适配；`vision` 内部可延迟导入渲染依赖 |
| L2 | `mission/`、`safety/`、`training/` | L0、L1 | `envs/`、`cli/` | 任务决策、保护、奖励；不直接读 Isaac |
| L3 | `envs/`、`eval/`、`logging/` | L0–L2 | `cli/` | 编排与输出；`MissionEnv` 是唯一集成点 |
| L4 | `cli/`、`scripts/` | 所有 | — | 只做参数解析、调用、打印 |

规则：

- `core/` 与 `contracts/` 不导入 Isaac；Isaac 只在 L1 适配器或 `envs/` 的物理后端中导入。
- 任务层不读真值、不读配置文件文本；配置由 `envs/` 解析后以数据类传入。
- 日志对象通过参数传递，不使用全局单例；`core/` 不写日志。
- 用 `tests/test_import_boundaries.py` 静态扫描 import，防止反向依赖。

## 5. 运行时数据流

```mermaid
flowchart TB
    CLI["CLI\nrun / train / eval / replay / inspect"] --> Env["MissionEnv\n固定 task + schema"]
    Env --> Scenario["ScenarioGenerator\n种子 → 场景"]
    Env --> Backend["SpeedBackend\nIsaac / replay / SITL"]
    Env --> Observer["TargetObserver\nsim_ideal / sim_vision"]
    Env --> Controller["MissionController\nphase / mode / permission"]
    Env --> Obs["ObservationBuilder\nv1 100 / v2 128"]
    Obs --> Policy["Policy\nPPO / scripted"]
    Policy --> Gate["SafetyGate\nlimits / window / lease"]
    Gate --> Backend
    Backend --> Contacts["Contacts & Dart\n事件 / 冲量 / 轨迹"]
    Backend --> State["StateEstimate\npose / health / age"]
    Observer --> Controller
    Observer --> Obs
    State --> Controller
    State --> Obs
    Contacts --> Controller
    Contacts --> Obs
    Controller --> Gate
    Env --> Reward["Reward & Termination"]
    Env --> Log["EpisodeLogger\nJSONL + NPZ"]
    Env --> Eval["Evaluator\nmetrics / report"]
```

### 5.1 重置顺序

1. 解析并校验配置；计算 `config_hash`、`schema_id`。
2. 生成场景（板、干扰板、镖发射点、起飞/观察位姿），记录 `scene_id`。
3. 重置物理后端到稳定空中状态。
4. 采集首帧深度/扇区/ToF；构造 `StateEstimate` 与首份报告。
5. 调用一次 `MissionController`，确定初始阶段/模式。
6. 打包首帧观测（不得为空；无效字段带掩码）。
7. 返回 `obs, info`；启动 `EpisodeLogger`。

### 5.2 每步顺序

1. `Backend.step()` 完成上一动作后的物理推进（或先推进后观测，按后端约定固定顺序，不得混用）。
2. `Observer.observe()`：采集帧、检测、延迟/丢帧/遮挡，输出报告与年龄。
3. `MissionController.update()`：更新阶段、模式、安全航点、打击许可、任务事件。
4. `ObservationBuilder.build()`：按契约打包；所有字段有限、掩码正确。
5. `Policy.act()`：输出 3 维归一动作；记录原始动作。
6. `SafetyGate.apply()`：模式限速、打击窗口、近障/位姿/可见性否决、租约；记录执行动作与原因。
7. `Backend.apply()`：执行速度/偏航；10 个 5 ms 子步。
8. 处理接触/撞击、镖状态、板命中、偏转验证。
9. `Reward.compute()` 与终止/截断判定；生成事件。
10. `EpisodeLogger.log_step()`；若结束则写 `summary.json`。

顺序固定是调试的前提；任何"先推进还是先观测"的歧义都要在文档和测试中锁定。

## 6. 契约与单一事实源

### 6.1 Schema

- `Sim/schemas/*.yaml` 是仿真契约的规范源：字段名、索引、单位、坐标系、归一化、无效值、版本号。
- `Sim/airplan_sim/contracts/*.py` 是 Python 镜像：数据类、枚举、`pack()/unpack()`、默认值。
- `tests/golden/` 保存 schema 的 golden 向量；任一字段/索引/范围改动必须同时更新 YAML、Python 镜像、golden 和设计文档，并升级 `schema_id`。
- 本轮只做 Python 仿真；不生成 C++ 头文件，也不修改实机代码。跨语言复用另立项目。

### 6.2 单位与坐标系

命名必须带单位与坐标系：

```text
position_world_m, velocity_bh_mps, yaw_rate_rad_s,
plate_normal_world, age_s, ttc_s, v_min_mps
```

- 世界系：Z 向上、米、右手系。
- `B_h`：机头航向水平系，前/左/上。
- 机体：FLU；飞控：FRD；光流/相机：右/下/前。
- 转换函数只在 `core/frames.py` 实现；业务代码不允许手写旋转矩阵。
- 禁止裸 `x/y/z`、`pos`、`vel`；禁止无单位数字跨模块传递。

### 6.3 时间契约

- `core/time.py` 定义 `Clock` 协议：仿真钟、设备钟、回放钟。
- 每份数据保留 `capture_time`、`arrival_time`、`use_time`；
  `age = use_time - capture_time`，`transport_latency = arrival_time - capture_time`。
- 跨设备先映射到同一单调钟（T011/T048；实机 TIMESYNC），不得用到达延迟代替陈旧年龄。
- 时间倒退、重复帧、乱序帧、缺帧必须显式标记或进入保护；不得静默使用旧帧。
- 仿真时间与设备时间分开记录；回放使用记录时标，不重新生成时间。

### 6.4 错误分类

| 类型 | 例子 | 处理 |
| --- | --- | --- |
| `ConfigError` | YAML 缺字段、单位错、引用不存在 | 启动即失败，打印字段路径 |
| `ContractError` | 观测长度错、NaN、掩码不一致、schema 不符 | 测试/启动即失败；训练中不得继续 |
| `SensorInvalid` | 缺帧、遮挡、超视距、时间过旧 | 转无效掩码/置信度；进入保护或等待 |
| `SafetyAbort` | 近障、位姿失效、租约超时 | 保护层接管；记录原因与时标 |
| `MissionAbort` | 错目标、无效打击、偏转失败 | 任务状态机结束；写终止原因 |

`core/errors.py` 定义这些异常/枚举；库代码不打印、不吞异常。

## 7. 配置系统

- 配置分组：`missions/`（任务）、`assets/`（资产）、`safety/`（限速/窗口）、`training/`（PPO/课程）。
- 加载顺序：代码默认值 < YAML < CLI 覆盖；合并后得到单一不可变配置对象。
- 配置内资产路径统一相对 `Sim/` 根解析；加载器注入 `sim_root`，禁止依赖当前工作目录。
- 启动时打印/记录解析后的配置与 `config_hash`；运行目录保存一份 `resolved_config.yaml`。
- 校验：必填、类型、单位、范围、引用存在、互斥项；错误信息带文件与字段路径。
- 不在代码里写场景坐标、速度阈值、奖励系数；测试用的极小固定值必须显式标注为测试夹具。

示例：

```yaml
# Sim/config/missions/b_strike.yaml
task: B
seed_range: [0, 999]
detector_mode: sim_ideal
plate:
  target: {id: 3, team: red, size: small}
  distractors:
    - {id: 1, team: blue, size: small}
    - {id: 5, team: red, size: small}
observation:
  standoff_m: 3.0
  height_m: 1.2
strike:
  v_min_mps: 2.0
  incidence_max_deg: 15.0
  probe_forward_m: 0.13   # 居中的前向撞击杆；实机需等效接口
timeouts:
  observe_s: 10.0
  strike_s: 10.0
  return_s: 30.0
```

## 8. 日志、回放与调试

### 8.1 每次运行

```text
Sim/runs/<task>/<YYYYMMDD-HHMMSS>-<seed>-<confighash>/
├── resolved_config.yaml
├── meta.json              # 版本、哈希、任务、schema、策略、资产
├── summary.json           # 结果、指标、终止原因、耗时
├── stdout.log
├── episodes/
│   └── ep_000001/
│       ├── steps.npz      # obs/action_raw/action_exec/state/reports/health
│       ├── events.jsonl   # 逐事件，稳定字段
│       └── replay.npz     # seed/config/action 序列（可选）
└── checkpoints/           # 训练时
```

### 8.2 事件与逐步记录

- 事件必须带：`episode_id, t_s, frame_id, task, phase, mode, event, payload, config_hash, schema_id, policy_hash`。
- 逐步记录必须包含：原始动作、执行动作、保护原因、报告有效性/年龄、奖励分项、终止标志。
- 控制台只打印人类摘要（阶段变化、保护触发、事件计数、结果），详细数据进文件。
- 任何"为什么没动/为什么停/为什么判定成功"的问题，都要能从事件与逐步记录回答。

### 8.3 调试命令

以下命令在 `Sim/` 下运行。

```bash
# 不开物理，只看场景布置、FOV、镖线、板位姿
python -m airplan_sim.cli inspect --task C --seed 7

# 单回合，打印阶段/模式/否决/事件
python -m airplan_sim.cli run --task B --seed 7 --debug --record runs/debug_b

# 回放一回合，逐帧核对 obs/action/事件
python -m airplan_sim.cli replay --episode runs/debug_b/episodes/ep_000001

# 批量评估
python -m airplan_sim.cli eval --checkpoint runs/b/ckpt/last --episodes 200
```

`--debug` 打开：阶段/模式变化、保护原因、报告有效性与年龄、事件流；`--record` 写出完整日志；`--headless` 不渲染。库代码不使用 `print`，所有输出经 CLI/日志对象。

## 9. CLI 与工作流

以下命令在 `Sim/` 下运行（与现有 README 一致）。

- 唯一入口：`python -m airplan_sim.cli <command>`；`Sim/scripts/` 保留现有构建/查看脚本，不再新增业务脚本。
- 命令：`run`、`train`、`eval`、`replay`、`inspect`、`bench`。
- 每个命令支持 `--seed`、`--config`、`--task`、`--out`、`--debug`、`--headless`、`--dry-run`。
- `--dry-run` 只做配置/资产/契约校验，不启动物理；适合 CI 和快速回归。
- 退出码：0 成功；2 配置/契约错误；3 安全中止；4 训练/评估失败。脚本与 CI 据此判断。

## 10. 测试与验收

| 层级 | 范围 | 运行条件 | 证据 |
| --- | --- | --- | --- |
| 单元 | 数学、帧、时间、观测/动作、状态机、判定公式、配置校验 | 纯 CPU，无 Isaac | `pytest tests/unit` |
| Golden | 观测布局、schema 向量、动作映射 | 纯 CPU | `tests/golden/` 对照 |
| 集成 | 无 Isaac 的解析环境/回放；场景生成、终止、奖励 | 纯 CPU | `pytest tests/integration` |
| Isaac 冒烟 | 场景加载、首帧、单步、接触 | GPU/Isaac，标记 `isaac` | `pytest -m isaac` |
| 回放回归 | 同 seed/config/action → 同 obs/事件/结果 | 纯 CPU + Isaac 各一套 | 哈希与逐帧对照 |
| 验收 | 留出回合、指标、报告 | Isaac/实机 | 报告与完整回放 |

规范：

- 测试目录镜像包结构：`tests/unit/contracts/test_observation.py`、`tests/unit/mission/test_controller_b.py`。
- 纯逻辑测试不启动 Isaac；Isaac 测试只验证适配与集成，不重复纯逻辑。
- 每个新增字段/索引/公式先写失败测试，再改实现。
- 固定 seed；随机测试使用显式 seed 并记录。
- 覆盖率不是目标；契约、边界、失败路径必须覆盖。

## 11. 编码规范与人类可读性

### 11.1 命名与结构

- 代码标识符英文；设计文档、注释解释用中文。现有英文 docstring 风格保持。
- 单位与坐标系写进名字：`_m`、`_mps`、`_rad_s`、`_s`、`_world`、`_bh`、`_body`。
- 多字段返回用 `@dataclass(frozen=True)`；不用裸 dict（`info`/`payload` 例外，但键必须文档化）。
- 一个文件一个概念；单文件建议 ≤300 行；超过时先问"是不是混了两个职责"。
- 公共函数必须写 docstring：职责、输入、输出、单位、失败模式。
- 不写"魔法数"；常量集中在配置或模块顶部并说明来源。

### 11.2 控制流

- 纯函数做数学与判定；状态机用显式 `Phase` 枚举 + 转移表，不写深层嵌套 `if`。
- 适配器在边界：Isaac、相机、串口、网络；任务层不直接碰。
- 不用继承层级表达任务差异；用组合：`MissionController` + `BStrikeRules`/`CInterceptRules`。
- 禁止隐式全局状态；随机数、时钟、日志、配置都作为参数注入。
- 异常只在边界捕获；控制循环内不抛未处理异常。

### 11.3 工具

`Sim/pyproject.toml` 建议包含：

```toml
[project]
name = "airplan_sim"
requires-python = ">=3.10"

[project.scripts]
airplan = "airplan_sim.cli.main:main"

[tool.ruff]
line-length = 100

[tool.pytest.ini_options]
markers = ["isaac: requires Isaac Sim"]
addopts = "-m 'not isaac'"
```

实际依赖以 `airplan_SIM` conda 环境为准；`pyproject.toml` 只负责工具与入口，不强制重装 Isaac Lab。

### 11.4 评审清单

- 新增/修改的字段是否同时更新 schema、Python 镜像、golden、设计文档？
- 单位、坐标系、时间语义是否显式？
- 失败路径是否有测试？日志能否回答"为什么"？
- 是否有魔法数、隐式全局、跨层 import？
- 同 seed 是否可复现？回放是否一致？
- 新增文件是否超过 300 行或包含两个概念？
- 是否破坏现有教学代码/脚本？

## 12. 资产与运行产物

资产：

```text
Sim/assets/<name>/
├── README.md          # 来源、尺寸、坐标系、质量、限制
├── meshes/            # STL/OBJ
├── <name>.usdc        # 刚体/静态资产
└── preview.png        # 可选
Sim/config/assets/<name>.yaml   # usd_path、质量、尺寸、来源
```

- 原始 CAD 不入库；`scripts/build_*.py` 记录转换参数与源文件哈希。
- 资产变更必须更新 README、config、哈希；引用资产的场景测试要能发现缺失/尺寸变化。
- `Sim/runs/`、`Sim/artifacts/`、`build/` 的产物不进版本库；验收摘要可单独归档。

## 13. 范围边界：只做仿真

- 本框架只改 `Sim/`；不新增/修改根目录 `CMakeLists.txt`、`modules/`、`libs/`、根 `config/`、`third_party/`。
- 仿真契约只放 `Sim/schemas/` 与 `Sim/airplan_sim/contracts/`；不创建根级 `common/`，不生成 C++ 头文件。
- 实机任务/安全模块、SITL、飞控接入不在本框架范围；需要时另立任务与目录，不在此处预留代码。
- 现有教学代码 `Sim/docs/study/` 和既有扁平模块保持原路径与语义。

## 14. 增量落地顺序

| 步骤 | 内容 | 不做什么 | 完成标志 |
| --- | --- | --- | --- |
| 0 | 本文、`Sim/schemas/` 骨架、`pyproject` 工具、包目录 | 不改教学代码/现有模块 | 目录与契约评审通过 |
| 1 | `core/` + `contracts/` + 时间/帧/单位测试 | 不接 Isaac | 纯 CPU 测试全绿 |
| 2 | `envs/` + `scenario` + `MissionEnv` + 首帧/契约测试 | 不做任务学习 | 空场回合可重置/单步 |
| 3 | `mission/` + `safety/` + B 状态机 | 不做 C | B 分支可重放 |
| 4 | `training/` + `eval/` + B 训练/验收 | 不做实机 | B 指标与报告 |
| 5 | C 状态机/场景/训练/验收 | 不接实机 | C 指标与报告 |
| 6 | 实机适配、SITL、隔离区验收（不在本框架范围） | 不改 `modules/`、`libs/`、根 `CMakeLists.txt` | 另文/另阶段 |

每一步都应能独立回滚；不把"框架重构"和"任务功能"混在同一次提交。

## 15. 调试地图

| 症状 | 先查 |
| --- | --- |
| 策略不动/动作被压 | 模式限速、`SafetyGate` 否决原因、租约、观测有效性 |
| 观测不对/训练不收敛 | 观测布局 golden、坐标系、时间年龄、动作缩放、奖励分项 |
| 阶段卡住/不切换 | 报告 `valid/confidence/age`、控制器转移条件、超时语义 |
| 撞击没触发/误触发 | 接触通道、目标板掩码、`v_n`/入射角、预步速度 |
| 镖没被拦截/板被命中 | 镖弹道、检测延迟、拦截几何、`EVADE`、偏转判定 |
| 回放不一致 | config/资产/策略哈希、seed、时钟、缺失日志字段 |
| 训练结果不可比 | 课程档位、域随机化、终止/截断标签、留出集是否固定 |
| 实机与仿真不一致 | 状态契约、坐标变换、时间映射、速度包线、保护循环频率 |

## 16. 与现有文档的关系

- 任务语义、接口字段、验收门槛：[任务系统设计实现文档](rl_mission_system_design.md)。
- 基础 T 任务、冻结契约、时钟/状态/延迟要求：[最小工程实施计划](rl_drone_navigation_implementation_plan.md)。
- 任务目标与交付定义：[任务系统实现方案](rl_mission_implementation_plan.md)。

本文只规定工程结构与可读性；与设计文档冲突时，以设计文档的契约和验收为准，并回改本文。
