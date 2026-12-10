# 仿真工程决策

沿用原 ADR 编号。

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

## ADR-010：Task C Plan C-B 高抛 Sim2Real 内漂加固（Joseph-Form EKF + 54° 保视场偏航 + 二阶加速度滑行 ZEM）
- **背景**：在 ADR-009 落地后，42° 高抛 16 局极限 Sim2Real 压测（40 ms 延迟 + `0.04 m @ 5 m` 噪声 + `8%` 丢帧 + 双向 `(±0.25, ∓0.20, 0) m` VIO 漂移）物理撞击率为 `14/16`，但有效拦偏仅 `8/16 (50%)`（内漂侧仅 `2/8 = 25%`）。逐帧诊断定位出 5 个独立根因：(1) EKF 从低速噪点帧（`P[6,6]=9.0`）切入全速先验时直接覆写 `P[6,6]=0.02` 破坏协方差正定性，在 `seed=3` 引发近距发散（`ve = 8.23 m/s`）；(2) 内漂（`lat ≈ 1.29 m < hold_lateral = 1.42 m`）触发 Stage 1 向外后退（`vp = -0.22 m/s`）与早期噪点沿轨错滑（`va = ±0.47 m/s`）；(3) `73°`（及 `62°`）切入偏航在 `38°–42°` 滚转下将陡峭俯冲来镖甩出 `120° × 75°` 垂直视场上沿（`+37.5°`），造成 6–8 帧近距失明；(4) 一阶 ZEM 忽略四旋翼约 `0.07–0.10 s` 姿态滚转滞后，导致早切入过冲机腹或撞前反向急刹抬升前桨；(5) `VelocityEnv` 200 Hz 多子步碰撞快照中第二子步高反弹力覆写首子步 `drone_vel_pre/dart_vel_pre`，偶发误判 `STRIKE_INVALID`。
- **决策**：
  1. **EKF Joseph-Form 标量重力先验更新（`dart_vision_ekf.py`）**：严禁直接覆写 `P[6,6]`；当 `v3_post >= 10.3` 且 `P[6,6] > 0.02` 时，以标准标量观测 `H = e_6, z = -g_prior, R = 0.01` 执行 Joseph 形式 `P = (I - K H) P (I - K H)^T + K R K^T` 更新并对称化，严格保证协方差正定与跨协方差一致。
  2. **Stage 1 零后退死区与门控穿面滑移（`dart_intercept_guidance.py`）**：横向 `[min(0.85, hold_lateral_m), hold_lateral_m]` 内设 `err_perp = 0.0` 杜绝内漂后退；穿面沿轨滑移仅在 `hits >= 6` 且垂直裕量超限（`|r_int[2]| > 0.42` 或预测高度超出安全走廊）时开启，避免 `42°` 噪点帧在切入前积累错误 `v_along`；切入提前量微调为 `sqrt(2*|lat|/4.2) + 0.06`（仍受 `0.92 s` 上限约束）。
  3. **54° 保视场切入偏航（`dart_intercept_guidance.py`）**：`INTERCEPT_CUT_YAW_BIAS_RAD = 0.94`（`53.9°`，末端 `t_go <= 0.14 s` 为 `1.02 rad`），在 `42°` 滚转与 `42°` 俯冲下仍保留 `+9°` 垂向视场与 `+13°` 水平视场余量，同时保留 `5.10 m/s` 侧向速度上限。
  4. **Stage 2 二阶加速度滑行 ZEM（`dart_intercept_guidance.py`）**：用机载速度差分估计 `a_perp_cur`（零作弊，`reset()/pause()` 清零），加入指数衰减姿态滑行积分 `accel_coast`（`tau_a = 0.07 s`）与 `N' = 3.0`、`INTERCEPT_STRIKE_SIDE_LEAD_M = 0.025 m`、`t_pred = max(0.02, min(t_cross, 3.0))`（避免末帧 `0.06 s` 夹逼下偏），将全部撞击点收敛至 `+2..+4 cm` 核心正侧切靶心（`side_ratio >= 0.9948`、`n_y = 0.80–0.99`）。
  5. **多子步首撞前速保留（`velocity_env.py`）**：同一 50 ms 控制步内已有有效接触快照（`force_n > 0.2`）时，后续更高力反弹子步仅更新峰值力与撞后速度，保留首撞子步真实 `drone_vel_pre / dart_vel_pre`。
- **实测效果**：16 局极限 Sim2Real 压测有效拦偏率从 `8/16 (50%)` 跃升至 **`16/16 (100%)`**（内漂 `2/8 → 8/8`、`plate_hit = 0/16`、均值靶距 `0.654 m`），端到端 `TASK_COMPLETE` 达 **`14/16 (87.5%)`**（蓝方 `8/8`、红方 `6/8`）；同时 4 仰角无噪声 `8/8`、慢放 `4/4`、Replay `2/2`、Task B `2/2` 全部零回归，单测 `173 passed`。
- **禁止回退**：
  - 严禁重新引入对 `self.P[6, 6]` 的直接覆写；
  - 严禁将 `INTERCEPT_CUT_YAW_BIAS_RAD` 回调至 `>= 1.08 rad`（会在 `40°+` 滚转时裁切垂直视场上沿导致 6 帧失明）；
  - 严禁将 `INTERCEPT_STRIKE_SIDE_LEAD_M` 调回 `>= 0.05 m`（配二阶滑行会整体滞后擦尾翼）或 `0.00 m`（早切入易偏早擦机腹）。

## ADR-012：Task C 升级“Plan C-C”——真 Sim2Real 同向追击轻刮实体拦截 + 生存红线 + 正姿偏航自旋刹车 + 自动导演跟随相机
- **背景**：在本地 3D Kit Replay 实测 Plan C-B 时发现，用 `150 g` micro150 机体以大相对速度硬撞 `300 g` 刚体飞镖（冲量 `~5.87 N·s`、撞后翻滚 `155°`、`98 rad/s`）会把无人机撞飞出地图；后续初版测试过“高推力旋翼下洗无接触吹偏”，但按牛顿动量守恒核算，`150 g` 无人机（满推力 `2.6 N`）在飞镖掠过桨下的 `0.022 s` 内滑流总动量极限仅 `0.057 N·s`（真机仅可吹偏 `~4–6 cm`），过度放大的下洗力违背真机 Sim2Real 原则。因此最终定型为**严格遵循牛顿力学的真实物理同向轻刮侧碰**，同时修复了撞后正姿偏航自旋期间水平刹车被锁死导致漂移出图的底层缺陷，并补齐 3D 自动导演跟随相机。
- **决策**：
  1. **真实 RMUC 飞镖质量与柔顺材质标定（`c_intercept.yaml` / `scene_builder.py` / `c_ballistics.py`）**：将飞镖质量由旧 asset 硬编码 `0.30 kg` 校准为真实 RMUC 碳纤/3D 打印飞镖含 `39.5 g` 官方触发头合计 **`0.15 kg`**（规则上限 `<= 0.35 kg`），在 `scene_builder.py` 对 `/World/Dart` 显式写入 `UsdPhysics.MassAPI` 与柔顺物理材质（`restitution=0.15`, `staticFriction=0.20`, `dynamicFriction=0.18`）；正式配置默认 **`downwash_wake_enabled: false`**，强制每次拦截都必须发生真实 PhysX 实体刚体碰撞（可选尾流模块在 `velocity_env.py` 中同样钳位于牛顿动量上限 `<= 0.20 * thrust_n`）。
  2. **Sim2Real 无人机生存红线与场地出界判废（`c_intercept.py` / `c_controller.py` / `c_backend.py`）**：`c_backend.py` 将碰撞冲量修正为精确动量变化 `m_dart * ||v_post - v_pre||`；`c_intercept.py` 强制执行实体碰撞生存硬红线（`max_impact_impulse_ns = 1.5`, `max_impact_rel_speed_mps = 12.2`, `max_impact_angular_speed_rad_s = 55.0`），暴力硬撞直接判 `STRIKE_INVALID`；`CController` 新增场地边界监控（`|x| > 14.2` 或 `|y| > 7.7` 或 `z > 8.5` 或 `z < -0.5` 立即判 `CRASH`）。
  3. **高杠杆高位伏击 + 近距保视场锁死 + 同向追击侧翼轻刮（`c_ballistics.py` / `dart_intercept_guidance.py`）**：
     - 伏击站上移至无障碍高空 `DEFAULT_AMBUSH_ALTITUDE_M = 5.55 m`（`x ≈ ±5.11 m`，`side_offset = 1.28 m`，剩余弹道时间 `t_rem = 0.54–0.63 s` 翻倍增杠杆，完全高于 `3.50 m` 中央大符塔）；
     - Stage 2 前半程限幅 `a_cap = 6.2 m/s²`（压住滚转倾角 `<= 32°`）并保持 `54°` 保视场偏航至 **`t_go <= 0.48 s` 且 `hits >= 11`**，确保 EKF 在 `3.5–5.5 m` 近距收敛至 `pe ~ 1 cm, ve ~ 0.02 m/s` 后再平滑转入 `123°`（`2.15 rad`）同向追击航向；同向追击门控于实速飞镖 `v_dh_norm >= 7.0 m/s`（慢放演示保持纯侧切 `side_ratio ~ 0.9999`）；
     - 采用 **`INTERCEPT_Z_OVER_DART_M = 0.035 m`** + **`INTERCEPT_STRIKE_SIDE_LEAD_M = 0.068 m`** 侧翼轻刮对准，避开镖尖正撞、令微机外侧护桨以 `99%+` 纯侧向法向（`n_y ≈ 0.992`）轻刮飞镖侧面，仅用 **`0.16–0.39 N·s`** 真实冲量（旧版 `5.87 N·s` 的 `1/15–1/30`）即可把飞镖实打实撞偏 **`0.77–1.43 m`**，同时机身角速度控制在 `21.8–36.8 rad/s`；`_predict_rel_ballistic` 增加极值速度 `80 m/s` 钳位根除 RK2 溢出警告。
  4. **撞后正姿偏航自旋期间水平刹车恢复（`velocity_env.py`）**：修复旧版 `abs(wz_b) > 15.0` 一刀切将 `accel_cap` 锁死在 `1.0 m/s²` 导致无人机回正后仍以 `8 m/s` 漂移出图的缺陷——仅在 `r22 < 0.65` 或 `|wz_b| > 45.0` 时限幅 `1.0 m/s²`，一旦机体回正（`r22 >= 0.80, w_perp <= 8.0`）即依托 Stage B 陀螺进动前馈开放 `7.5 m/s²` 刹车，原地 `< 1.5 m` 内稳住返航。
  5. **3D Kit Replay 双目标自动导演相机与鼠标接管（`run_mission_replay.py` / `replay_session.py`）**：新增 `_SmoothReplayCamera` 并设为默认 `[0] Director` 模式：采用世界系指数平滑跟随消除机身偏航/翻滚甩镜，Task C 来镖期间自动侧向同框无人机 + 来镖 + 受保护基地；写入前读取 `ViewportCameraState`，检测鼠标拖拽/缩放（`> 0.14 m`）即自动切 `AutoCam: FREE` 交出控制权，按 `[0]/[1]/[C]` 可一键恢复；新增 `[T] Speed: 1.0x / 0.35x` 实时慢放切换。
- **实测效果**：16 局极限 Sim2Real 双向压测达成 **`16/16 (100%) TASK_COMPLETE`**（全员真实物理碰撞 `is_wake_deflection=False`，`impulse = 0.216–0.389 N·s`，`omega = 21.8–36.8 rad/s`，`miss = 0.766–1.431 m`，均值 `1.139 m`，`t = 17.10–19.00 s`）；4 仰角无噪声 `8/8`、慢放高抛 `4/4`、Replay C `2/2`、Task B `2/2` 全量零回归；纯 CPU 单元测试 **`177 passed`**。
- **禁止回退**：
  - 严禁重新开启夸大的非接触下洗偏转（`downwash_wake_enabled: true` + 违背牛顿动量上限的气动系数）；
  - 严禁将 `INTERCEPT_STRIKE_SIDE_LEAD_M` 压回 `<= 0.035 m`（会撞上飞镖尖头使 `n_x` 增大、`omega` 飙升至 `90 rad/s`）；
  - 严禁将 `INTERCEPT_PURSUIT_YAW_BIAS_RAD` 提前至 `t_go > 0.62 s` 或 `hits < 10` 触发（会在 `6 m` 处甩出 HFOV），或取消 `pursuit_active` 的 `v_dh_norm >= 7.0` 门控（会令 `5 m/s` 慢放 `side_ratio < 0.50`）；
  - 严禁在 `r22 >= 0.80` 已回正状态下将 `|wz_b| > 15` 刹车限幅锁回 `1.0 m/s²`（会导致撞后水平漂移出图）。

## ADR-013：Task C 升级“Plan C-D”——真实机载 TideSense VIO 深度相机纯 2D Bearing-Only + `B=50 mm` 近距双目融合 + 锁眼倒飞侧切（Eye-Locked Backpedal-Cut）+ 高空撞后错向推力回撤与急刹
- **背景**：Plan C-C 虽已实现 100% 真实刚体轻刮拦截，但其前视传感沿用理想化全距 3D 测距 + `120°×75°` 宽视场模型，尚未严格受限于 `micro150` 实机机载 **HumpbackLab TideSense VIO 深度相机** 的真实光学与基线约束（`2×OV9281`、`640×400 @ 20 Hz`、`90°×62°` FOV、基线 `B = 50 mm`、`45 ms` 延迟，超过 `5.5 m` 后双目视差退化不可用），且旧版 `+18°` 上仰安装配同向甩头追击会在近距倒飞抬头或大倾角滚转时造成视场黑障。本轮将 Task C 感知、伏击初始化、末端引导与高空撞后刹车全面升级为严格贴合实机 TideSense 硬件与无作弊 Sim2Real 红线的闭环体系。
- **决策**：
  1. **真实 TideSense VIO 深度相机光学与双目边界（`c_intercept.yaml` / `schema.py` / `loader.py` / `run_mission_c_loop.py`）**：默认启用 `sensor_mode: tidesense_bearing_stereo`，参数锁定为 `90° × 62°` FOV、**`camera_pitch_deg: 5.0°`**（兼容倒飞抬头 `+15°..+25°` 不甩丢高空飞镖，同时保障地面/墙体 VIO 特征可见）、`640 × 400`、`B = 50 mm`、`stereo_max_range_m = 5.5 m`、`pixel_noise_px = 1.2`、`disparity_noise_px = 0.5`、`min_detect_px = 2.5`、`latency_s = 0.045`。
  2. **远距纯 2D Bearing-Only + 近距 `B=50 mm` 双目非线性弹道 EKF（`dart_vision_ekf.py`）**：
     - 远距（`z_c > 5.5 m`）严格仅输入 2D 归一化像素射线 `(u, v)`，并实施物理飞镖剪影 `>= 2.5 px` 门控与中央大符塔 AABB 遮挡射线裁剪（`_ray_hits_aabb`），仅前 8 帧叠加由赛场静态几何（敌方闸门 + 己方基地）导出的弱走廊面先验（`σ_plane = 0.45 m`）；**严禁读取 `frame.dart_velocity_world` 或任何发射仰角/初速/瞄准偏移真值**；
     - 近距（`z_c <= 5.5 m`）融合真实 `B = 50 mm` 双目深度（`σ_z = z² · σ_d / (f · B)`），并在极端远距单目深度塌缩（`dp_c[2] < 0.35 * z_depth`）时基于真实双目 3D 点防御性回锚；
     - 地球重力锁死阈值设为 `v3 >= 10.8 m/s`，慢速（`5–10 m/s`）演示按 `(v3/15.5)²` 设定初值并保持 `az` 开放估计，彻底消除 `10 m/s @ 42°` 慢放误锁 `-9.81 m/s²` 导致的单目发散，同时对所有标称 `37°–45°`（`15–17 m/s`，`v3 >= 11.2 m/s`）弹道零影响。近距完整噪声下 EKF 收敛至 **`pe = 1–4 cm, ve = 0.03–0.15 m/s`**。
  3. **侧翼最优初始化 + 锁眼倒飞侧切（Eye-Locked Backpedal-Cut，`c_ballistics.py` / `dart_intercept_guidance.py`）**：
     - 伏击站设为 `DEFAULT_AMBUSH_ALTITUDE_M = 5.55 m`、`DEFAULT_AMBUSH_SIDE_OFFSET_M = 1.50 m`、`DEFAULT_AMBUSH_YAW_BIAS_RAD = -0.38 rad`（偏离侧切方向 `~22°`）；
     - Stage 2 取消盲目大偏航甩头，改为连续视觉伺服 `fov_lead = (0.52 if cutting else 0.38) * cut_sign`：全程将飞镖锁死在 TideSense `±45°` HFOV / `±31°` VFOV 内直至碰撞（恒定方位碰撞几何 + 近距双目连续锁死），同时令 `+u_perp` 与 `+u_flight` 在机体 `Y_body` 轴上**异号抵消**（解除 `v_lat_max = 2.0 m/s` 瓶颈），对称 X 机架沿 `-X_body` 倒飞实现同向追击（`v_along` 上限 `4.2 m/s`、平滑爬升 `v_along_cur + 1.35`）；
     - 修复 `_solve_along_zero_time` / `t_pred` 下限由 `0.04 s` 降至 `0.005 s` 根除末 50 ms `-20 cm` 下坠误差，配合 `INTERCEPT_Z_OVER_DART_M = 0.036 m`、`INTERCEPT_STRIKE_SIDE_LEAD_M = 0.018 m` 实现全员真实刚体轻刮（`rel_spd = 9.88–11.27 m/s << 12.2 m/s`，`imp = 0.18–0.47 N·s << 1.5 N·s`，`side_ratio = 0.66–0.85`）。
  4. **高空撞后错向推力回撤与紧急水平刹车（`propulsion.py` / `velocity_env.py`）**：
     - `propulsion.py` 新增向后兼容参数 `min_coll_frac: float = 0.45`，并在 `spin_falling and r22 >= 0.72` 段开放 `coll_max = 0.85 * max_thrust / min_rp_room = 0.14 * max_thrust`；
     - `velocity_env.py` 新增 `wrong_way_thrust`（`z > 2.2 m` 且 `speed_xy > 3.0 m/s` 且 `b_z · v_xy > 0.20 * speed_xy` 时将总推力回撤至 `0.20 * max_thrust`，防止进动倾斜顺撞击方向把飞机推向后墙）、`zero_vel_cmd` 门控的高速急刹（`accel_cap = 12.0 m/s²` 直至 `speed_xy <= 1.5 m/s`，完全不影响常规导航）以及 `ground_escape / urgent_pullup` 的 `vz_w < 0.4` 门控。
- **实测效果**：纯 CPU 单元测试 **`181 passed in 5.03s`**；16 局 TideSense 极限双向 Sim2Real 压测达成 **`16/16 (100%)` 真实实体碰撞** + **`16/16 (100%)` 基地零命中保护**（`min_plate_dist = 0.72–1.65 m`）+ **`15/16 (93.75%) TASK_COMPLETE`**（红方 `8/8`、蓝方内漂 `4/4`、蓝方外漂 `3/4`）；4 仰角无噪声 `8/8`、慢放高抛 `5 / 10 m/s` `4/4`、Task C Replay `2/2`、Task B 零回归 `2/2` 全量 100% 通过。
- **禁止回退**：
  - 严禁将 `c_intercept.yaml` 的 `sensor_mode` 退回全距 3D 测距，或将 `camera_pitch_deg` 改回 `18°`（倒飞抬头会造成 VFOV 黑障）；
  - 严禁将 `INTERCEPT_CO_DIRECTIONAL_MAX_MPS` 压低至 `<= 3.1 m/s`（会削弱 `Y_body` 抵消并造成机头硬撞 `omega = 70–83 rad/s`）或将 `INTERCEPT_Z_OVER_DART_M` 压至 `0.015 m`（导致 `37°/40°` 机腹擦碰）；
  - 严禁将 `wrong_way_thrust` 回撤推力压至 `0.15`（会导致低空失高 `RECOVERY_FAILED`）或将 `DEFAULT_AMBUSH_ALTITUDE_M` 拉高至 `5.60 m`；
  - 严禁将 `update_bearing_stereo` 重力锁死阈值压回 `<= 10.3 m/s`（会令 `10 m/s @ 42°` 慢放飞镖错误锁死 `-9.81 m/s²` 导致单目发散）。
