# 仿真任务进度

最后更新：2026-12-10

---

## 1. 总体里程碑完成度

| 阶段 / 任务 | 状态 | 核心交付物 / 模型权重 | 验收状态 |
| --- | --- | --- | --- |
| **Task A**（4.0 m/s 全场地导航避障 + Replay 地图点选改目标） | 已完成 | `Sim/runs/ppo_a_vec_v10/final_model.zip`（`observation_v1_vel5`） | 红蓝双阵营多航点导航 + SafetyGate + Kit Replay 验证通过 |
| **Task B**（方案 A：双目/前下视 PnP + 下视 PBVS 打击 + 视觉地标精降） | **已完成（零回归复核通过）** | `Sim/runs/ppo_b_vec_v4/final_model.zip`（`observation_v2_vel5`） | **蓝/红闭环 2/2 `MISSION_B_LOOP_PASS`**（`16.30s / 16.05s`，`return_err = 0.001m / 0.002m`）+ 物理接触接地 |
| **Task C — C1~C6**（路线 C-A：20 m/s 抛物线 + 7 状态弹道 EKF + 纯垂直侧切 + 100 rad/s 恢复 + 抗 VIO 漂移精降 + 交互式 Replay） | **已完成** | 复用 `ppo_b_vec_v4` + `DartVisionEKFObserver` + `DartInterceptGuidance` + `DownwardLandingServo` | **158/158 单元测试通过；20/20 全量 PhysX 通过（Task B 2/2 + Task C Replay 2/2 + Sim2Real 压测 8/8 + 全速域无噪声 8/8）** |
| **Task C — C7**（云端主机重认证、代码同步与单测校验） | **已完成** | `ssh -i ~/.ssh/airplan_cloud_ed25519 -p 30580 root@120.209.70.195`（`NVIDIA L40`） | 免密连通、`rsync` 同步 21 份 `Sim/` 变更文件 + 交接文档、23 文件 SHA-256 全匹配、云端 `158 passed` |
| **C8 / 方案 3**（带 6 重保险的通宵三任务 Sim2Real 强化训练 + 200+ 回合自动对比评测） | **已完成并已拉回本地（待用户试跑确认升级基线）** | 本地 & 云端 `Sim/runs/{ppo_a_vec_v11,ppo_b_vec_v5,ppo_c_vec_v1}/final_model.zip`（`SHA256_MATCH_ALL_6_FILES`）+ `Sim/runs/overnight_plan3/eval/overnight_summary.md` | **8/8 块零重试一次过关**（`6h37m`、`14.0M steps`），Stage 4 评测 `rc=0`：Task A `v11`（强 DR `92.2%→93.0%`、无噪声 `93.0%→93.8%`）、Task B `v5`（强 DR `62.5%→67.2%`、合法打击 `89.1%→98.4%`、0 撞机）、Task C `c_v1`（24 局双向 VIO `58.3%→75.0%`、`seed 0..3` `16/16=100%`、全速域 `8/8 PASS`、三任务 Replay `6/6 PASS`） |
| **Task C — Plan C-D（真实机载 TideSense VIO 深度相机纯 2D Bearing-Only + `B=50 mm` 近距双目融合 + 侧翼初始化 + 锁眼倒飞侧切 + 高空撞后急刹）** | **已完成全量闭环与 Sim2Real 终验** | `c_intercept.yaml` + `schema.py` + `loader.py` + `dart_vision_ekf.py` + `c_ballistics.py` + `dart_intercept_guidance.py` + `propulsion.py` + `velocity_env.py` + `run_mission_c_loop.py` + `ppo_c_vec_v1` | **181/181 单测通过**；**16 局 TideSense 双向极限 Sim2Real `16/16 (100%)` 真实实体碰撞 + `16/16 (100%)` 基地保护（`0.72–1.65 m`）+ `15/16 (93.75%) TASK_COMPLETE`**（红方 `8/8`、蓝方内漂 `4/4`、蓝方外漂 `3/4`，`rel_spd = 9.88–11.27 m/s`、`imp = 0.18–0.47 N·s`、`omega = 25.7–51.6 rad/s`）；**4 仰角 `8/8 PASS`**；**慢放 `5/10 m/s` `4/4 PASS`**；**Replay C `2/2 PASS`**；**Task B 零回归 `2/2 PASS`** |
| **Task C — Plan C-C（真 Sim2Real 同向轻刮实体拦截 + 自动导演相机）**（`0.15 kg` 真实飞镖 + 柔顺材质 + `downwash_wake_enabled: false` 强制真实实体接触 + `z=5.55m` 高杠杆伏击 + 同向追击侧翼轻刮 + 正姿偏航自旋刹车 + 生存红线与出界判废 + 双目标自动导演相机） | **已完成全量闭环与 Sim2Real 终验（100% 全过）** | `c_intercept.yaml` + `scene_builder.py` + `velocity_env.py` + `c_backend.py` + `c_ballistics.py` + `c_intercept.py` + `c_controller.py` + `dart_intercept_guidance.py` + `run_mission_replay.py` + `ppo_c_vec_v1` | **177/177 单测通过**；**16 局极限 Sim2Real `16/16 (100%) TASK_COMPLETE`**（全员真实实体轻刮、`imp = 0.216–0.389 N·s`、`omega = 21.8–36.8 rad/s`、`miss = 0.766–1.431 m`、均值 `1.139 m`、`17.10–19.00 s`）；**4 仰角无噪声 `8/8 PASS`**；**慢放高抛 `4/4 PASS`**；**Replay `2/2 PASS`**；**Task B 零回归 `2/2 PASS`** |
| **Task C — Plan C-B（真实高抛气动弹道重构 + Sim2Real 内漂加固）**（`37°–45°` + `z0=0.95m` + `CdA=6e-4` + Joseph-Form EKF + `54°` 保视场偏航 + 二阶加速度滑行 ZEM + Stage 1 零后退死区） | 已被 Plan C-C 取代升级 | `c_ballistics.py` + `c_intercept.yaml` + `dart_vision_ekf.py` + `dart_intercept_guidance.py` + `propulsion.py` + `velocity_env.py` + `ppo_c_vec_v1` | 历史基线：`173/173` 单测、16 局 Sim2Real 拦偏 `16/16` / 完赛 `14/16`（已被 Plan C-C 升级至 `16/16` 零碰撞完赛） |
| **阶段 4**（收尾清理、文档对齐与 Git 同步） | 进行中 | Git 初始基线 `7ed82c3` 已推送至 `COD-Vision27/cod_drone`；`AGENTS.md` + `project/agent/sim/*.md` 持续更新 | 待用户确认提交本轮 Sim2Real 加固成果及按需同步云端 L40 |

---

## 2. 已解决的关键 P0 / P1 问题清单

### 2.0.0 本轮（2026-12-08）Task C Plan C-D 真实机载 TideSense VIO 深度相机可观测性 + 锁眼倒飞侧切 + 高空撞后急刹（ADR-013）
1. **[P0] 全距理想 3D 测距与 `120°×75°/+18°` 视场不符合实机 TideSense 硬件且倒飞抬头引发 VFOV 黑障**：
   - **修复**：`c_intercept.yaml` / `dart_vision_ekf.py` 全面切换为真实机载 **HumpbackLab TideSense VIO 深度相机**（`90°×62°`、**`+5°` 上仰**、`640×400 @ 20 Hz`、`B = 50 mm`、`45 ms` 延迟），远距 `> 5.5 m` 严格为纯 2D Bearing-Only 像素射线（叠加 `>= 2.5 px` 物理剪影门控与中央大符 AABB 遮挡裁剪 + 前 8 帧 `0.45 m` 静态走廊面弱先验），仅 `<= 5.5 m` 融合真实 `B = 50 mm` 双目深度并含近距塌缩防御性回锚；`c_ballistics.py` / `dart_intercept_guidance.py` 落地**侧翼最优初始化（`z = 5.55 m, side = 1.50 m, yaw_bias = -0.38 rad`）+ 锁眼倒飞侧切（Eye-Locked Backpedal-Cut）**，全程将飞镖锁在 `±45°` HFOV / `±31°` VFOV 内直至碰撞，同时令 `+u_perp` 与 `+u_flight` 在 `Y_body` 轴异号抵消（解除 `v_lat_max = 2.0 m/s` 瓶颈）；修复 `_solve_along_zero_time` / `t_pred` 下限至 `0.005 s` 消除末 50 ms `-20 cm` 下坠偏差。
2. **[P0] 高空 `z = 5.5 m` 撞后进动错向推力将飞机推向后墙 + 常规刹车限幅不足**：
   - **修复**：`propulsion.py` 增加可选 `min_coll_frac` 与 `r22 >= 0.72` 高推力段（`0.85 * max_thrust`）；`velocity_env.py` 新增 `wrong_way_thrust` 错向推力回撤（`0.20 * max_thrust`）、`zero_vel_cmd` 门控高速急刹（`accel_cap = 12.0 m/s²` 至 `speed_xy <= 1.5 m/s`，不影响 Task A/B 正常巡航）与 `vz_w < 0.4` 拉升门控。
3. **[P1] `10.0 m/s @ 42°` 慢放飞镖远距单目误锁 `-9.81 m/s²` 地球重力导致深度发散**：
   - **修复**：`dart_vision_ekf.py` 将地球重力锁死阈值提高至 `v3 >= 10.8 m/s`、慢速初值按 `(v3/15.5)²` 标定，使 `5 / 10 m/s` 慢放恢复 `4/4 PASS` 且标称 `37°–45°` 逐位零回归。
- **结果**：**`181/181` 纯 CPU 单元测试通过**；16 局 TideSense 双向极限 Sim2Real 达成 **`16/16 (100%)` 真实物理接触 + `16/16 (100%)` 基地零命中保护（`0.72–1.65 m`）+ `15/16 (93.75%) TASK_COMPLETE`**；4 仰角 `8/8`、慢放 `4/4`、Replay C `2/2`、Task B `2/2` 全量零回归。

### 2.0.1 此前（2026-12-07）Task C Plan C-C 真 Sim2Real 同向轻刮实体拦截与 3D 自动导演相机（ADR-012）
1. **[P0] 旧 Plan C-B 硬撞 `300 g` 刚体飞镖被撞飞出图 + 撞后偏航自旋锁死水平刹车导致漂移出界**：
   - **修复**：校准真实 RMUC 飞镖质量 `0.15 kg` 与柔顺碰撞材质，正式配置关闭非接触下洗作弊（`downwash_wake_enabled: false`，强制真实 PhysX 实体碰撞）；`c_intercept.py` / `c_controller.py` 新增实体碰撞生存硬红线（`impulse <= 1.5 N·s`、`rel_speed <= 12.2 m/s`、`omega <= 55 rad/s`）与场地越界立即判 `CRASH`；`velocity_env.py` 修复 `|wz_b| > 15` 锁死 `accel_cap = 1.0` 的缺陷，一旦回正（`r22 >= 0.80, w_perp <= 8.0`）即开放 `7.5 m/s²` 刹车，原地 `< 1.5 m` 内稳住。
2. **[P0] 高杠杆同向追击侧翼轻刮 + 近距保视场防提前甩头**：
   - **修复**：伏击站上移至无障碍高空 `z = 5.55 m`（`t_rem = 0.54–0.63 s`）；Stage 2 前半程限幅 `a_cap = 6.2 m/s²` 且门控 `123°` 追击偏航于 `t_go <= 0.48 s & hits >= 11`（实速飞镖 `v_dh >= 7.0 m/s`）保持近距 EKF `1 cm` 锁定；采用 `INTERCEPT_Z_OVER_DART_M = 0.035 m` + `INTERCEPT_STRIKE_SIDE_LEAD_M = 0.068 m` 避开镖尖正撞，以 `99%+` 纯侧向法向（`n_y ≈ 0.992`）轻刮飞镖侧面；`_predict_rel_ballistic` 增加极值速度 `80 m/s` 钳位根除 RK2 溢出警告。
3. **[P1] 3D Kit Replay 缺少平滑自动移动视角**：
   - **修复**：`run_mission_replay.py` 新增 `_SmoothReplayCamera`（默认 `[0] Director` 双目标自动构图：平滑跟随无偏航甩镜，来镖时自动同框无人机 + 飞镖 + 基地，鼠标拖拽/缩放自动释放为 `FREE`，`[0]/[1]/[C]` 一键重接），并新增 `[T] Speed: 1.0x / 0.35x` 实时慢放切换。
- **结果**：16 局极限 Sim2Real 双向压测 **`16/16 (100%) TASK_COMPLETE`**（全员真实实体轻刮、`imp = 0.216–0.389 N·s`、`omega = 21.8–36.8 rad/s`、`miss = 0.766–1.431 m`、`17.10–19.00 s`）；4 仰角 `8/8`、慢放 `4/4`、Replay `2/2`、Task B `2/2` 全部零回归，单测 **`177 passed`**。

### 2.0.2 此前（2026-12-07）Task C Plan C-B 高抛 Sim2Real 内漂擦边根治（ADR-010）
1. **[P0] EKF 重力先验直接覆写 `P[6,6]` 破坏正定性**：
   - **修复**：`dart_vision_ekf.py` 改为标准 Joseph-Form 标量卡尔曼先验更新，彻底根除 `seed=3` 近距发散（`ve = 8.23 m/s`）与数值溢出警告。
2. **[P0] 高滚转角 `62°–73°` 偏航裁切垂直视场上沿导致 6–8 帧近距失明**：
   - **修复**：`dart_intercept_guidance.py` 将 `INTERCEPT_CUT_YAW_BIAS_RAD` 收敛为 `0.94 rad`（`53.9°`，保留 `+9°` VFOV 余量与 `5.10 m/s` 侧向速度上限）。
3. **[P0] 内漂触发 Stage 1 后退/噪点错滑 + 一阶 ZEM 姿态滞后过冲与尾翼擦边**：
   - **修复**：新增 `[0.85, 1.42] m` 零后退死区与门控穿面滑移；Stage 2 升级为机载二阶加速度滑行 ZEM（`tau_a = 0.07 s`、`N' = 3.0`、`INTERCEPT_STRIKE_SIDE_LEAD_M = 0.025 m`、`needed_t = sqrt(2*|lat|/4.2) + 0.06`），并将 `r_int` 预测夹逼降至 `0.02 s`。
4. **[P1] `VelocityEnv` 多子步碰撞快照覆写撞前速度**：
   - **修复**：`velocity_env.py` 保留同一 50 ms 步内首撞子步真实 `drone_vel_pre / dart_vel_pre`，消除硬核侧击的误判 `STRIKE_INVALID`。
- **结果**：16 局极限 Sim2Real 有效拦偏 **`8/16 (50%) → 16/16 (100%)`**（内漂 `25% → 100%`），`TASK_COMPLETE` **`8/16 → 14/16 (87.5%)`**，且 4 仰角 `8/8`、慢放 `4/4`、Replay `2/2`、Task B `2/2` 与 `173` 项单测全部零回归。

### 2.0 本轮（2026-12-06 晚）Task C Plan C-B 真实高抛气动弹道与终端漏斗重构
1. **[P0] 旧平抛弹道偏离真实 RMUC 赛场物理**：
   - **修复**：参照 4 个开源 RMUC 飞镖项目与本场地 `rmuc2027_scene.usdc` 闸门实测，将出膛点移至真实闸门窗口 `z = 0.95 m`，以发射仰角 `37°–45°`（默认 `42°`，最高点 `5.8–7.4 m`）为主参数并在 200 Hz 物理子步加入二次空气阻力 `CdA = 6.0×10⁻⁴ m²`；伏击方案由中场大符旁重构为己方基地前上方无障碍“终端俯冲漏斗”（`41° @ z = 4.05 m`，`side_offset = 1.42 m`）+ Stage 1 恒高穿面滑移 + Stage 2 纯侧切（`INTERCEPT_Z_OVER_DART_M = 0.036 m`，`flank_lead = 0.09 m`，`intercept_accel = 8.2 m/s²`）。
2. **[P0] 陡峭俯冲高速斜撞后恢复与低自旋急坠（`red 40°`）**：
   - **修复**：`propulsion.py` 新增可选 `urgent_pullup: bool = False`（默认关闭，不回归 Task B 低自旋撞板保护），与 `velocity_env.py` 中的 `r22 < 0.35` 满额翻正（`0.50 / 0.44`）及 `ground_escape` 协同，使蓝/红 `37°/40°/42°/45°` 全部实现 `8/8 TASK_COMPLETE`。
3. **[P1] 大倾角侧切滚转-仰角耦合脱视场与 EKF 远距重力漂移 / `slow_10` 误触**：
   - **修复**：`c_intercept.yaml` 升级为标准 RMUC 2.1 mm M12 广角镜头（`120° × 75°`，`+22°` 上仰）保持近距 `2.5–3.5 m` 连续跟踪；`dart_vision_ekf.py` 对 `v3 >= 10.3 m/s` 实速飞镖收紧地球重力先验（`P[6,6]=0.01`，`az ∈ [-9.95, -9.67]`），同时与 `<= 10 m/s` 慢放弹道（`v3 <= 9.49 m/s`）物理隔离；`dart_intercept_guidance.py` 校准切入提前量 `sqrt(2*|lat|/4.6)+0.04`（上限 `0.92 s`）消除 `45°` 提前 1 帧切入导致的撞前反向急刹。

### 2.1 本轮（2026-12-05 ~ 2026-12-06）Task C 压测、Replay 与 Task B 零回归根治
1. **[P0] 红方 `LAND` 悬停死锁（`DEADLINE_EXCEEDED`）**：
   - **根因**：VIO 漂移 `(0.25, -0.20, 0) m` 使红方返航悬停物理偏离机巢 `0.50–0.56 m`，在 `+0.34 m` 低空超出下视相机视场半径（`0.44 m`）；旧 `CController` 盲切 `LAND` 后 `DownwardLandingServo` 持续见不到地标，输出零速直至超时。
   - **修复**：`c_controller.py` 新增 `landing_marker_visible` 门控（`False` 禁止盲切、`True` 放宽视觉交接半径至 `0.95 m`）；`mission_env.py` 与 `landing_servo.py` 协同在高视场高度完成视觉捕获并保持视场余量。
2. **[P0] 逆向 VIO 漂移下红方拦截差 `~15 cm` 擦空**：
   - **根因**：漂移将红方侧距拉宽至 `0.505 m`，内环死锁巡航加速度 `5.0 m/s²` 物理上无法在 `0.45 s` 内横跨；同时 EKF 前 2 帧远距噪点把 `az` 污染至 `-1.0 m/s²`。
   - **修复**：`dart_vision_ekf.py` 更新后按 `vh_post >= 15.5` 钳位 `az` 并收紧 `P[6,6] <= 0.25`；`dart_intercept_guidance.py` 在 `hits < 5` 抑制早甩头/盲爬、保持纯垂直比例缩放（`tau_v = 0.29`、`cut_in_horizon = 0.67`、两阶段偏航 `0.72/0.95 rad`）；`velocity_env.py` / `isaac_backend.py` / `c_backend.py` / `mission_env.py` 接入切入期模式级 `7.5 m/s²`（`kv_xy = 4.0`）冲刺包线。
3. **[P1] `18 m/s` 高弧弹道自下而上托举擦边（`0.46 m`）**：
   - **修复**：`dart_intercept_guidance.py` 锁定后（`hits >= 6`）将 `vz_up_max` 放宽至 `2.00 m/s`，蓝/红 `18 m/s` 脱靶距提升至 `0.649 m / 0.650 m`。
4. **[P1] `RETURN` 途中刮卡中央大符塔（蓝/红 `ep=2` 返航超时）**：
   - **根因**：实测 `rmuc2027_collision.usdc` 确认中央大符 `tile_07_04` 在 `z = 2.52 m` 有外扩平台、塔顶最高 `3.50 m`，而双机巢正上方 `r < 0.30 m` 竖直通道无遮挡。
   - **修复**：Task C `RETURN` 保持越塔高度 `takeoff_z + 1.86 m`（`3.65 m > 3.50 m`）；`DownwardLandingServo` 在 `horiz_error_m > 0.22 m` 时保持越檐高度，进入安全竖直通道后再下切至 `+0.34 m` 精降。
5. **[P1] 20 m/s 撞后高速自旋侧甩、大倾角回正饥饿与低空触地（含红方 Replay `RECOVERY_FAILED`）**：
   - **根因**：(a) `wz ≈ +35 rad/s` 自旋期间大倾角刹车产生 `~90°` 方位相移把刹车力变为侧向加速；(b) `r22 >= 0.65` 即放开 `coll_max = 0.90` 将倾斜 `35°` 时的横滚/俯仰回正裕量压至 `0.10` 并耗尽偏航制动余量。
   - **修复**：`velocity_env.py` 增加高速偏航自旋保竖直优先（`|wz_b| > 15` 或 `r22 < 0.60` 限幅 `accel_cap = 1.0 m/s²`）；`propulsion.py` 改为高自旋专属分级退饱和（`spin_falling = falling_fast and abs(wz_b) > 8.0`，`r22 = 0.40/0.68/0.88` 对应 `coll_max = 0.68/0.76/0.90`、`min_rp = 0.24/0.20/0.10`）。
6. **[P1] Task B 零回归复核暴露的两项耦合缺陷（蓝方撞后 `RECOVERY_FAILED` + 红方 `0.4 mm` 擦边）**：
   - **根因**：(a) Task B 撞板弹回几乎无偏航自旋（`wz ≈ -1 rad/s`）但俯仰角速达 `-13.6 rad/s`，误触发高升力限幅会削弱俯仰刹停力矩；(b) Task C 的 `-4.2 m/s²` 向下加速度限幅拖慢了 Task B `62.5°` 法向俯冲（原 `-7.0 m/s²`），导致红方落点偏上斜 `0.0639 m > 0.0635 m` 半高。
   - **修复**：`propulsion.py` 限定 `spin_falling` 仅在 `abs(wz_b) > 8.0` 生效；`velocity_env.py` 仅在冲刺侧切期用 `-4.2 m/s²`，常规俯冲恢复 `-7.0 m/s²`。Task B 蓝/红双方均恢复 `100% PASS`（`16.30 s / 16.05 s`，`err = 0.001 m / 0.002 m`）。

### 2.2 此前已解决的历史 P0 / P1 问题
- 修复 Task B `pose_lost` 后伺服绕过 `SafetyGate`、空中悬停误判 `LANDED`（改为物理接触力 `>= 0.15 N` 持续 `0.35 s`）；
- 移除旧额外竖板与虚拟撞击护杠，切换为原生 RMUC 2027 倾斜装甲板（`z = 1.075 m`）与飞镖靶位（`z = 1.325 m`）、`contact_surface: model`；
- 实现 `DartVisionEKFObserver` 零真值速度泄漏（严禁读取 `frame.dart_velocity_world`）；
- 修复 Kit Replay `[R] Reset` 死锁与 `[G]` 多轮触发问题；
- 统一 `observation_v1_vel5` / `observation_v2_vel5`（`ego_velocity_scale = 5.0`）自动随 `obs_schema.json` 加载。

---

## 3. 剩余待办

1. **[待用户本地 3D Kit Replay 验收与统一 Git 提交]** Plan C-D 已完成全部代码落地、181 项单测与全量 Isaac PhysX 回归；遵循用户“暂时不提交，最后一起提交”指示，所有改动暂留本地工作区，待用户本地 3D Kit Replay 直观验收后统一 `git commit / push`，并按需 `rsync` 同步 `Sim/` 至云端 L40。
