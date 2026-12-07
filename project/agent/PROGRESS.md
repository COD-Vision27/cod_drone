# PROGRESS.md — 任务里程碑与问题解决进度

最后更新：2026-12-06

---

## 1. 总体里程碑完成度

| 阶段 / 任务 | 状态 | 核心交付物 / 模型权重 | 验收状态 |
| --- | --- | --- | --- |
| **Task A**（4.0 m/s 全场地导航避障 + Replay 地图点选改目标） | 已完成 | `Sim/runs/ppo_a_vec_v10/final_model.zip`（`observation_v1_vel5`） | 红蓝双阵营多航点导航 + SafetyGate + Kit Replay 验证通过 |
| **Task B**（方案 A：双目/前下视 PnP + 下视 PBVS 打击 + 视觉地标精降） | **已完成（零回归复核通过）** | `Sim/runs/ppo_b_vec_v4/final_model.zip`（`observation_v2_vel5`） | **蓝/红闭环 2/2 `MISSION_B_LOOP_PASS`**（`16.30s / 16.05s`，`return_err = 0.001m / 0.002m`）+ 物理接触接地 |
| **Task C — C1~C6**（路线 C-A：20 m/s 抛物线 + 7 状态弹道 EKF + 纯垂直侧切 + 100 rad/s 恢复 + 抗 VIO 漂移精降 + 交互式 Replay） | **已完成** | 复用 `ppo_b_vec_v4` + `DartVisionEKFObserver` + `DartInterceptGuidance` + `DownwardLandingServo` | **158/158 单元测试通过；20/20 全量 PhysX 通过（Task B 2/2 + Task C Replay 2/2 + Sim2Real 压测 8/8 + 全速域无噪声 8/8）** |
| **Task C — C7**（云端主机重认证、代码同步与单测校验） | **已完成** | `ssh -i ~/.ssh/airplan_cloud_ed25519 -p 30580 root@120.209.70.195`（`NVIDIA L40`） | 免密连通、`rsync` 同步 21 份 `Sim/` 变更文件 + 交接文档、23 文件 SHA-256 全匹配、云端 `158 passed` |
| **C8 / 方案 3**（带 6 重保险的通宵三任务 Sim2Real 强化训练 + 200+ 回合自动对比评测） | **已完成并已拉回本地（待用户试跑确认升级基线）** | 本地 & 云端 `Sim/runs/{ppo_a_vec_v11,ppo_b_vec_v5,ppo_c_vec_v1}/final_model.zip`（`SHA256_MATCH_ALL_6_FILES`）+ `Sim/runs/overnight_plan3/eval/overnight_summary.md` | **8/8 块零重试一次过关**（`6h37m`、`14.0M steps`），Stage 4 评测 `rc=0`：Task A `v11`（强 DR `92.2%→93.0%`、无噪声 `93.0%→93.8%`）、Task B `v5`（强 DR `62.5%→67.2%`、合法打击 `89.1%→98.4%`、0 撞机）、Task C `c_v1`（24 局双向 VIO `58.3%→75.0%`、`seed 0..3` `16/16=100%`、全速域 `8/8 PASS`、三任务 Replay `6/6 PASS`） |
| **Task C — Plan C-B（真实高抛气动弹道重构）**（`37°–45°` + `z0=0.95m` + `CdA=6e-4` + 终端俯冲漏斗穿面滑移纯侧切 + `120°×75°` 广角视觉 EKF + Stage B / `urgent_pullup` 恢复） | **已完成全量闭环验收** | `c_ballistics.py` + `c_intercept.yaml` + `dart_vision_ekf.py` + `dart_intercept_guidance.py` + `propulsion.py` + `velocity_env.py` + `ppo_c_vec_v1` | **169/169 单测通过**；**4 仰角无噪声 `8/8 PASS`**；**慢速高抛 `4/4 PASS`**；**Replay `2/2 PASS`**；**Task B 零回归 `2/2 PASS`**；**16 局极限 Sim2Real 撞击 `14/16 (87.5%)` / 完成 `8/16 (50%)`（外漂 `6/8=75%`，撞后恢复返航精降 `8/8=100%`）** |
| **阶段 4**（收尾清理、文档对齐与可选首次 Git 提交） | 待执行 | `AGENTS.md` + `project/agent/*.md`（6/6 完成，旧 `Sim/HANDOFF.md` 已标注归档） | 待用户 3D Kit 实测确认后清理与提交 |

---

## 2. 已解决的关键 P0 / P1 问题清单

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

1. **[待用户验收 — 3D Kit 直观确认与基线升级]** 用户在本地桌面运行 `run_mission_replay.py --task C --dart-angle 42 --visualizer kit` 验收真实高抛拦截效果，并确认是否将 `AGENTS.md` 默认模型指针从 `v10 / v4` 升级为 `ppo_a_vec_v11 / ppo_b_vec_v5 / ppo_c_vec_v1`。
2. **[待同步 — 云端 L40 代码对齐]** Plan C-B 的 20 份 `Sim/` 变更文件目前仅在本地，尚未 `rsync` 同步至云端 L40（`/root/gpufree-data/airplan_RL/Sim`）；如需在云端继续训练或评测，须先同步并跑 `pytest tests/unit -q`（确认 `169 passed`）。
3. **[可选优化 — 高抛极限 Sim2Real 内漂加固]** 在 `0.04 m @ 5 m` + `8%` 丢帧 + 双向 `(±0.25, ∓0.20, 0) m` 极限压测下，当前撞击 `14/16 (87.5%)`、完成 `8/16 (50%)`（外漂 `6/8=75%`，内漂 `2/8` 多为擦边 `0.13–0.31 m < 0.50 m`），后续可针对内漂接近段做专项提升。
4. **[待执行 — 阶段 4 收尾]** 清理 `Sim/assets/scenes/` 临时 `.usda` 场景文件、补充 `Sim/README.md`，并经用户确认后执行仓库首份 Git 初始提交。
