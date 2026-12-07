# DECISIONS.md — 关键架构与工程决策记录（ADR）

最后更新：2026-12-06

---

## ADR-001：红蓝双阵营对称与原生 RMUC 2027 靶位（禁止额外刷假板）
- **决策**：所有任务默认支持 `blue` / `red` / `auto`；Task B 打击原生基地倾斜装甲板（`62.5°`, `z = 1.075 m`），Task C 保护原生基地绿灯上方飞镖靶位（`z = 1.3254 m`），`contact_surface: model` 使用真实机体碰撞体，不添加护杠或额外竖板。
- **原因**：保证仿真碰撞几何与实机一致，避免策略对虚假碰撞体过拟合。

## ADR-002：Task B 采用“方案 A”——前/下视 PnP 融合 + 下视 PBVS 打击 + PPO 导航返航
- **决策**：不让端到端 PPO 直接输出最终撞板精对准，而由 `DualCamPnPObserver` + `DownwardPBVSStrikeServo`（纯相对坐标）完成最终撞击，`DownwardLandingServo` 完成视觉地标精降，PPO（`ppo_b_vec_v4`，`observation_v2_vel5`）负责出航、避障、恢复与 4 m/s 返航。
- **原因**：纯相对视觉伺服对全局 VIO 漂移免疫，实机只需替换 PnP/AprilTag 检测前端即可直接复用控制律。

## ADR-003：Task C 采用“路线 C-A”——最高点附近伏击 + 7 状态弹道 EKF + 纯垂直侧切 ZEM
- **决策**：
  1. 收到敌方飞镖闸门开启信号后，飞至标称 20 m/s 抛物线 `progress = 0.57`、`side_offset = 0.38 m` 伏击位（距己方机巢仅 `~1.42 m`，`vz ≈ -1.05 m/s`，剩余 `~11 m` 偏转杠杆只需偏转 `2.5°–3.0°` 即可脱靶 `> 1.0 m`）。
  2. `DartVisionEKFObserver` 仅消费带真实 40 ms FIFO 延迟与 3D 姿态投影的位置观测，通过 7 状态线性卡尔曼滤波 `[px, py, pz, vx, vy, vz, az]` 估计速度与重力加速度，**严禁读取 `frame.dart_velocity_world`**。
  3. 仅在卡尔曼测量更新**之后**检查水平速度 `vh_post >= 15.5 m/s` 并约束 `az ∈ [-10.3, -9.3]` 及 `P[6,6] <= 0.25`，防止首两帧远距测距噪点把 `az` 污染至 `-1.0 m/s²`。
  4. `DartInterceptGuidance` 在 `hits < 5` 未切入阶段保持水平悬停、直跟目标方位并限幅垂向预测时域（`min(t_go, 0.80 s)`、`vz ∈ [-0.60, 0.60]`），杜绝早期噪点甩头或盲目爬升；锁定后（`hits >= 6`）将垂向上升上限放宽至 `2.00 m/s`（覆盖 `18 m/s` 高弧弹道 `z = 4.14 m`），避免自下而上托举飞镖。
  5. 切入阶段坚持**纯垂直方向比例缩放**（禁止偏轴前推抢占 `accel_cap`），切入窗口 `INTERCEPT_CUT_IN_HORIZON_S = 0.67 s`（`t_cpa <= 0.75 s` 旁路等待锁定），配合两阶段偏航偏置（`hits < 6` 用 `0.72 rad`，`hits >= 6` 用 `INTERCEPT_CUT_YAW_BIAS_RAD = 0.95 rad`，`yaw_gain = 3.2`）借力 `v_fwd` 通道，维持 `side_ratio > 0.90 >> 0.50`。
- **禁止回退**：
  - 不得在 `v_lat` 饱和时用偏轴前推强行加 `v_fwd`（已验证在 `accel_cap` 模长限幅下会令加速度向量偏离 `u_perp` 约 `33°`，反而损失 `16%` 垂直加速度并缩短 `t_go`）；
  - 不得缩小伏击侧距至 `0.35 m`（会导致蓝方顺向漂移至 `0.225 m` 时过早擦边）。

## ADR-004：Task C `INTERCEPT/STRIKE` 冲刺期模式级水平加速度包线（`7.5 m/s²`）
- **决策**：为 `VelocityEnv` / `IsaacBackend` / `CBackend` 增加 `set_horizontal_accel_limit(accel_mps2: float | None)`，仅在 Task C `INTERCEPT/STRIKE` 实际切入且未安全冻结时启用 `7.5 m/s²`（约 `37°` 倾角、`~66%` 电机推力，`kv_xy = 4.0`，配套 `tau_v = 0.29 s`），其余所有阶段及 `POSE_LOST` 一律恢复默认 `5.0 m/s²`（`kv_xy = 3.0`）。
- **原因**：`micro150`（`0.150 kg`，单电机 `0.70 N × 4 = 2.80 N`）理论水平加速能力达 `13.5 m/s²`；原内环在 `INTERCEPT` 被死锁在巡航级 `5.0 m/s²`（`27°` 倾角），在逆向 VIO 漂移将侧距拉宽至 `0.505 m` 时物理上无法在 `0.45–0.50 s` 内横跨弹道线。`7.5 m/s²` 仍保留 `34%` 推力/姿态裕度，与真实飞控按模式切换最大倾角一致。

## ADR-005：剧烈撞镖后（`~100 rad/s` 倒扣自旋）两阶段陀螺进动恢复律、防自旋相移保升力与混控
- **决策**：在 `propulsion.py` 中抽离纯函数 `compute_attitude_recovery_torque` 与 `desaturate_rotor_thrusts`，并与 `velocity_env.py` 协同：
  - **Stage A（`w_perp > 18 rad/s`）**：全额翻滚制动，引入欧拉进动相位超前 `atan(omega_p * tau_m)` 防止电机滞后泵激翻滚；`tumble_arrest` 期间按姿态与下坠状态分级给总升力（`r22 >= 0.50 & falling_fast` 用 `0.56`，`r22 >= 0` 用 `0.50`，倒扣用 `0.34`）；
  - **Stage B（`|wz_b| > 6` 或 `R22 < 0.70`）**：无奇异约化姿态 + 陀螺进动前馈 `+I_zz * wz * (w_dy, -w_dx)` + 电机滞后相位超前 `atan(-wz * tau_m)`；
  - **高速偏航自旋保竖直优先**：当无主动 `target_vz` 且 `|wz_b| > 15 rad/s` 或 `r22 < 0.60` 时，将水平刹车倾角限幅压至 `accel_cap = 1.0 m/s²`（`10 < |wz_b| <= 15` 时 `<= 2.5 m/s²`），避免在高速偏航自旋下倾斜 `desired_up` 产生 `~90°` 方位相移而把刹车力变成侧向加速（曾导致 `Blue 20 m/s` 侧甩 `-7.6 m/s` 撞墙）；
  - **高速自旋专属分级保升力混控（不干扰 Task B 低自旋俯仰刹停）**：绝不从总升力硬扣超大横滚/俯仰峰值；仅在高速自旋急坠（`spin_falling = falling_fast and abs(wz_b) > 8.0`）时，在 `desaturate_rotor_thrusts` 中按倾角分级开放总升力上限与横滚/俯仰裕量（`r22 >= 0.88` 给 `coll_max = 0.90, min_rp = 0.10`；`0.68 <= r22 < 0.88` 给 `0.76 / 0.20`；`0.40 <= r22 < 0.68` 给 `0.68 / 0.24`），并在 `abs(wz_b) > 12.0` 时始终限制总升力以保证偏航制动余量；低自旋工况（`|wz_b| <= 8.0`，如 Task B 撞板俯仰弹回）保持 `coll_max = 0.62, min_rp = 0.20` 防止过冲倒扣。
  - **垂向俯冲加速度分模式限幅**：`velocity_env.py` 在 `target_vz_w_mps is not None` 时，仅在 Task C 冲刺侧切期（`horizontal_accel_override_mps2 is not None`）限制向下 `accel_z >= -4.2 m/s²` 以保护横向侧切推力；常规俯冲（如 Task B `62.5°` 装甲板法向俯冲）保持 `-7.0 m/s²`（与 `vec_strike_env.py` 对齐），确保红蓝双阵营精准命中 `0.127 m` 装甲板中心。
- **原因**：20 m/s、300 g 飞镖撞击 150 g 机体会产生近 `100 rad/s` 自旋与倒扣；普通 SO(3) PD 在强陀螺耦合、25 ms 电机滞后与高速自旋下会发散、侧甩或跌落触地；同时必须避免高自旋保升力策略误伤低自旋 Task B 俯冲与撞板回正。

## ADR-006：抗 VIO 漂移与越过大符塔的 `RETURN -> LAND` 扩视场捕获及机巢竖直通道精降
- **决策**：
  1. `CController.update()` 新增可选参数 `landing_marker_visible: bool | None = None`。当为 `False` 时禁止 `RETURN -> LAND` 盲切；当为 `True` 时放宽交接半径至 `RETURN_MARKER_CAPTURE_RADIUS_M = 0.95 m`（由无漂移下视视觉地标接管）。
  2. 经实测 `rmuc2027_collision.usdc`：场地中央大符塔（`tile_07_04`）在 `z = 2.2–3.2 m` 存在外扩平台（`[-0.90, 0.90]^2`，其中 `z = 2.52 m` 有平台、`r = 0.40 m` 处机巢侧上方达 `2.86 m`、塔顶最高 `3.50 m`），而蓝/红双机巢正上方 `r < 0.30 m` 竖直通道完全无遮挡。因此 `MissionEnv` 在 Task C `RETURN` 阶段保持越塔巡航高度 `transit_z = takeoff_z + 1.86 m`（`3.65 m > 3.50 m`），既彻底杜绝任意返航转弯方向刮擦大符，又自带 `~2.38 m` 下视相机视场半径（`dz = 1.86 m <= 2.60 m`）提前捕获机巢地标；交接保持期上限同样保留至 `takeoff_z + 1.90 m`。
  3. `DownwardLandingServo` 在 `horiz_error_m > 0.22 m`（尚未对准进入 `r < 0.30 m` 无障碍机巢竖直通道）时，同时维持不低于入场高度与视场保护高度 `max(current_target_z, takeoff_z + max(0.34, min(1.90, horiz_error_m / tan(52°) * 1.35)))`；一旦水平对准进入 `horiz_error_m <= 0.22 m` 安全通道，再平稳下切至标准 `overhead_z`（`+0.34 m`）完成 `<= 4 cm / <= 3.5°` 精对准并垂直落入机巢。
  4. `DownwardLandingServo` 丢标即冻结下降、持续丢标需连续 3 帧重捕获、以及 `SafetyGate` `pose_lost` 终裁零化输出的安全不变式全部完整保留。
- **原因**：同时根治了三类实测故障——(a) VIO 漂移 `(0.25, -0.20, 0) m` 导致红方在低空 `+0.34 m` 视场外盲切 `LAND` 永久悬停死锁；(b) `RETURN` 提前下降至 `2.13 m / 2.64 m` 时 PPO 绕转刮卡在中央大符 `2.52 m` 平台；(c) 偏离机巢中心超过 `0.30 m` 时提前下降擦碰 `2.86 m` 大符挑檐。

## ADR-007：SafetyGate 终裁与物理接触接地确认
- **决策**：所有任务（B / C）的伺服候选指令均在 `SafetyGate.apply()` 之前生成并受其最终裁决覆盖；着陆成功必须满足物理接触力 `contact_peak_n >= 0.15 N` 持续 `0.35 s`（`LAND_SEATED_HOLD_S`）。
- **原因**：修复 Codex 审计 P0/P1 缺陷（`pose_lost` 后伺服仍下发速度、空中悬停误判 `LANDED`）。

## ADR-008：长时通宵 Sim2Real 训练（方案 3）与 6 重防意外工程架构
- **决策**：
  1. **零高风险重写**：继续复用成熟稳定的 64-env GPU 环境 `VectorizedTaskAVecEnv` 与 `VectorizedTaskBVecEnv`，通过 `Sim2RealDRConfig`（默认 `enabled=False`）按 YAML 可选开启 10 项 PPO 可观测/动力学域随机化（VIO 位置/偏航漂移、速度/角速度噪声、深度噪声与 8% 丢帧、推力/加速度 ±8% 抖动、恒定水平风扰）；Task C 专项微调通过 `VectorizedTaskBVecEnv` 的 `task_c_return` 课程实现（撞后远距高空随机位置/初速/偏航出发 → 越 3.50 m 中央大符塔 → 抗 VIO/偏航漂移高速返航降落）。
     - **预检消融发现（禁止回退）**：在 `VectorizedTaskBVecEnv` 实测消融证实，Task B `STRIKE` 由固定 `DownwardPBVSStrikeServo` 接管（PPO 不控制该段），若在训练时开启未滤波的原始 `pnp_noise_enabled / pnp_dropout_prob` 会导致 `>45%` 回合在 `STRIKE` 阶段因单帧丢标硬冻结而被判 `strike_invalid` 提前终止，既向 PPO 注入不可控 `-15` 噪声惩罚，又截断后续 `RECOVER/RETURN/LAND` 样本；而关闭原始 PBVS 丢标、保留全部 10 项 VIO/深度/IMU/推力/风扰 DR 且在 `RETURN/LAND` 屏蔽 `plate_valid` 时，`strike_valid = 100%`，剩余失败全部落在 PPO 可学习的导航/恢复/返航环节。
  2. **分块接力进程（Chunked Sub-Runs）**：14M 步拆分为 8 个独立短块（Task A 2 块 4M + Task B/C 4 块 6M + Task C 专项 2 块 4M，每块 1.5M–2.0M steps），每块结束完整关闭 Isaac Sim 释放显存并落盘到持久化盘 `/root/gpufree-data`，支持任意断点续跑；所有子进程强制注入 `OMNI_KIT_ACCEPT_EULA=YES` 与 `stdin=DEVNULL` 杜绝非交互挂起。
  3. **PPO 数值安全阀与自动降 LR 重试**：统一启用 `target_kl=0.03`、`max_grad_norm=0.5`、`action_std ∈ [0.05, 0.45]` 与 `TrainingWatchdogCallback`（NaN/Inf 熔断 + 原子 `heartbeat.json` + 250k checkpoint）；编排器在块异常时清理残留进程并以 0.5× LR 从最近健康 checkpoint 重试（最多 2 次），仍失败则跳过该块继续后续阶段与评测。
  4. **强制 3 分钟全链路预检（Preflight）**：正式启动前必须在云端 L40 上以极短步数跑通全部三阶段、跨块热启动与大样本评测脚本。
  5. **完全脱离终端 + 软截止时间保护**：以 `setsid nohup` 独立会话运行，并在总墙钟上限（默认 7.8 h）前优雅落盘转入最终大样本对比评测。
  6. **旧权重严格只读与自动对比报表**：`ppo_a_vec_v10` 与 `ppo_b_vec_v4` 全程只读，新权重独立输出至 `ppo_a_vec_v11` / `ppo_b_vec_v5` / `ppo_c_vec_v1`，训练完毕自动输出 `overnight_summary.md` 与 `overnight_summary.json`。
- **原因**：避免单进程长时间 PhysX/RTX 显存累积泄漏、热启动策略发散或无人值守中途中断导致整晚算力浪费。

## ADR-009：Task C 升级“Plan C-B”——真实高抛气动弹道（`37°–45°`）与“终端俯冲漏斗 · 穿面滑移纯侧切”
- **背景**：对照 `li718peizhe/feibiao`（`37°`, `CdA=6e-4 m²`）、`RobertOlomon/GuidedDartSim`（`45°`, `z0=0.94 m`）、`scutrobotlab/SimulatorX`（`45°`）及 `HURS0219/dart_final_work` 四个开源 RMUC 飞镖项目，并实测本仓库 `rmuc2027_scene.usdc` 飞镖站闸门开放窗口（`y ∈ [6.30, 7.05] m`, `z ∈ [0.10, 1.15] m`），发现旧版 Plan C-A（`z0 = 1.52 m`, `v0 = 20 m/s` 无阻平抛 `18.3°`, 顶点 `3.53 m`）既偏离赛场物理，其“中场大符旁定高伏击”也无法应对真实 `37°–45°` 大高抛（顶点 `5.8–7.4 m` 超出 `micro150` 4.5 m 空域上限、不同仰角中场高度差超 2 m、且防不住制导飞镖末端修偏）。
- **决策**：
  1. **真实高抛气动弹道（`c_intercept.yaml` / `c_ballistics.py` / `c_backend.py` / `velocity_env.py`）**：出膛点移至真实闸门内 `z = 0.95 m`（蓝防红 `(-12.35, 6.71, 0.95)` / 红防蓝 `(12.35, -6.71, 0.95)`）；以发射仰角 `elevation_deg`（默认 `42°`，覆盖 `37°/40°/42°/45°`）为主参数，按含二次空气阻力（`CdA = 6.0×10⁻⁴ m²`, `m = 0.30 kg`）的 200 Hz velocity-Verlet 方程反解真实初速（`~15.9–16.3 m/s`），并在 `VelocityEnv` 200 Hz 子步中实时施加气动阻力与风向标姿态对齐；慢速教学/Replay 模式按时间缩放沿同一高抛弧线慢放（`g_eff = g * s²`，阻力系数不变）。
  2. **终端俯冲漏斗伏击 + 恒高穿面滑移纯侧切（`c_ballistics.py` / `dart_intercept_guidance.py` / `mission_env.py`）**：伏击站迁移至己方基地前上方无障碍终端漏斗（`41°` 参考弹道 `z = 4.05 m`，`side_offset = 1.42 m`）；Stage 1 求解来镖穿过当前安全高度平面的精确穿面点并纯水平沿轨滑移对准；Stage 2 启用 `intercept_accel = 8.2 m/s²`（约 `40°` 倾角）、几何前缘护桨下垂补偿 `INTERCEPT_Z_OVER_DART_M = 0.036 m`（`0.06 * sin(40°)` 精准居中撞击）、`flank_lead = 0.09 m`、`tau_v = 0.29 s` 与切入提前量 `needed_t = sqrt(2*|lat|/4.6) + 0.04`（上限 `0.92 s`）。
  3. **2.1 mm M12 广角全局快门相机 + 收紧地球重力 EKF 先验（`c_intercept.yaml` / `dart_vision_ekf.py`）**：前视相机采用 RMUC 机载常见 `120° × 75°`（`+22°` 上仰）广角视场，防止 `40°` 侧切滚转将近距来镖甩出水平视场；EKF 严禁读取 `frame.dart_velocity_world`，并对 `v3 >= 10.3 m/s` 实速飞镖（覆盖全部 `35°–48°` 来镖最低 `10.49 m/s`，且与 `<= 10 m/s` 慢放最高 `9.49 m/s` 物理分离）收紧地球重力先验（`P[6,6]=0.01`, `q_az=1e-4*dt`, `az ∈ [-9.95, -9.67]`）。
  4. **高冲力斜撞后恢复加固（`propulsion.py` / `velocity_env.py`）**：Stage B 采用统一陀螺进动前馈与追踪误差阻尼；`r22 < 0.35` 保留全额翻正裕量（`0.50 / 0.44`）；`desaturate_rotor_thrusts` 新增默认关闭的可选 `urgent_pullup: bool = False`，仅在低空高速下坠或低空脱地（`ground_escape`）时开启 `0.90` 拉升，保持 ADR-005 与 Task B 零回归。
- **禁止回退（已证伪方案）**：
  - 不得将伏击高度下压至 `3.88–3.95 m` 或将 `INTERCEPT_Z_OVER_DART_M` 调至 `0.045 m`（会造成机腹刮擦 `n_z = -0.46..-0.64` 与 `45°` 脱靶距退化）；
  - 不得将 `intercept_accel` 拉高至 `9.0 m/s²`（`42°` 倾角过陡引发提前撞后背/机腹刮擦）；
  - 不得在 `r22 < 0` 将翻正总推力压回 `0.34`（损失 32% 翻正力矩，令 8/8 退化至 5/8）；
  - 不得将 EKF 真实重力速度阈值下调至 `<= 9.5 m/s`（会误触 `10 m/s` 慢放弹道 `g_eff = 3.84 m/s²`）或将 `trigger_horizon` 上限无校准放开至 `0.94 s`（导致 `45°` 提前 1 帧切入并在撞前 `-2.0 m/s` 反向急刹）。
