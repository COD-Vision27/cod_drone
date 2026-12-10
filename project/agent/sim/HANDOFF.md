# 仿真交接与当前断点

最后更新：2026-12-08 17:15（CST）

> 仿真新会话先读本文件，再读同目录的 [PROGRESS.md](PROGRESS.md)。

---

## 1. 精确断点（当前状态）

- **Task C 真实 RMUC 高抛气动弹道 +“终端俯冲漏斗 · 穿面滑移纯侧切”重构（Plan C-B / ADR-009）已在本地完成全部代码落地、Isaac PhysX 闭环实测与全量单元测试**：
  - **真实赛场物理**：发射口下移至真实闸门窗口 `z = 0.95 m`（蓝防红 `(-12.35, 6.71, 0.95)` / 红防蓝 `(12.35, -6.71, 0.95)`），主参数改为发射仰角 `37°–45°`（默认 `42°`，最高点 `5.8–7.4 m` 越过 `3.50 m` 中央大符），200 Hz 物理子步施加二次空气阻力 `CdA = 6.0×10⁻⁴ m²`（`m = 0.30 kg`）；慢速教学/演示模式按时间缩放沿同一条高抛大弧线慢放（`g_eff = g * s²`，阻力系数不变）。
  - **终端俯冲漏斗 + 广角视觉 EKF + 高冲力撞后恢复**：
    - 伏击站迁移至己方基地前上方无障碍终端漏斗（`41°` 参考弹道 `z = 4.05 m`，`side_offset = 1.42 m`）；前视相机升级为 RMUC 常用 2.1 mm M12 广角全局快门镜头（`120° × 75°`，`+22°` 上仰）；
    - `DartVisionEKFObserver` 保持**零真值速度泄漏**（严禁读取 `frame.dart_velocity_world`），对 `v3 >= 10.3 m/s` 实速飞镖收紧地球重力先验（`P[6,6]=0.01`, `q_az=1e-4*dt`, `az ∈ [-9.95, -9.67]`），同时对 `<= 10 m/s` 慢放弹道（`v3 <= 9.49 m/s`）保持开放缩放重力跟踪；
    - `DartInterceptGuidance` 采用 Stage 1 恒高穿面沿轨滑移 + Stage 2 几何前缘护桨下垂补偿 `INTERCEPT_Z_OVER_DART_M = 0.036 m` / `flank_lead = 0.09 m` / `tau_v = 0.29 s` / `needed_t = sqrt(2*|lat|/4.6) + 0.04`（上限 `0.92 s`）纯侧切（`intercept_accel = 8.2 m/s²`）；
    - `propulsion.py` / `velocity_env.py` 采用 Stage B 统一陀螺进动前馈与跟踪误差阻尼、低姿态满额翻正（`r22 < 0.35` 用 `0.50 / 0.44`）、默认关闭的可选 `urgent_pullup: bool = False`（保护 Task B 零回归）与低空脱地拉升（`ground_escape`）。
  - **最终落盘代码全量实测验收结果**（详见 `project/agent/sim/TEST_RESULTS.md` 第 5 节）：
    - **纯 CPU 单元测试**：**`169 passed in 6.11s`**（含 `test_import_boundaries.py`、ADR-005 与 4 项新增单测）；
    - **Task C 4 仰角无噪声全闭环（蓝/红 × `37°/40°/42°/45°`）**：**`8/8 PASS`**（`miss = 0.510–0.739 m`，`side_ratio = 0.996–1.000`，`return_err <= 3.4 mm`）；
    - **Task C 慢速高抛演示（蓝/红 × `5 / 10 m/s @ 42°`）**：**`4/4 PASS`**（`miss = 1.195–1.524 m`，`side_ratio >= 0.9995`）；
    - **Task C 交互式 Replay 无头冒烟（蓝/红，`42°` 真实高抛）**：**`2/2 REPLAY_DEMO_C_PASS`**（`14.95 s / 16.10 s`，`dart_plate_dist = 0.669 / 0.670 m`，`return_err = 0.0010 m`）；
    - **Task B 零回归复核（蓝/红，`ppo_b_vec_v5`）**：**`2/2 MISSION_B_LOOP_PASS`**（`15.20 s / 15.35 s`，`return_err = 0.001 m`）；
    - **Task C 极限 Sim2Real 压测**（`42°`，40 ms 延迟 + `0.04 m @ 5 m` 二次测距噪声 + `8%` 丢帧 + 双向 VIO 漂移 `(±0.25, ∓0.20, 0) m`，16 局蓝/红完全对称）：物理撞击 **`14/16 (87.5%)`**，`TASK_COMPLETE` **`8/16 (50%)`**（外漂侧 `6/8 = 75%`、内漂侧 `2/8` 部分擦边 `miss = 0.130–0.312 m < 0.50 m`），撞后恢复+越塔返航+精降 **`8/8 (100%)`**。
- **Task C Plan C-D（真实机载 HumpbackLab TideSense VIO 深度相机纯 2D Bearing-Only + `B=50 mm` 近距双目融合 + 侧翼最优初始化 + 锁眼倒飞侧切 + 高空撞后急刹，ADR-013）已完成全部代码落地、纯 CPU 单测与全量 Isaac PhysX 闭环终验（改动暂留本地未提交）**：
  - **严格实机硬件与无作弊 Sim2Real 红线**：
    1. 真实传感器为 `micro150` 机载 **HumpbackLab TideSense VIO 深度相机**（`2×OV9281` 全局快门、`640×400 @ 20 Hz`、基线 `B = 50 mm`、`45 ms` 延迟、`90° × 62°` FOV、**`+5°` 上仰安装**兼顾倒飞抬头 VFOV 与 VIO 地面/墙体特征）；远距（`z_c > 5.5 m`）严格为**纯 2D Bearing-Only 像素射线 `(u, v)`**（经 `>= 2.5 px` 物理剪影门控与中央大符 AABB 遮挡裁剪 + 前 8 帧 `σ_plane = 0.45 m` 静态赛场走廊面弱先验），仅近距 `z_c <= 5.5 m` 融合真实 `B = 50 mm` 双目深度（`σ_z = z² · σ_d / (f · B)`）并带近距深度回锚防塌缩保护；全程**零真值速度/仰角/初速泄漏**，慢放（`5–10 m/s`）以 `v3 >= 10.8 m/s` 与标称地球重力先验物理隔离；
    2. 侧翼初始化（`z = 5.55 m, side = 1.50 m, yaw_bias = -0.38 rad`）+ **锁眼倒飞侧切（Eye-Locked Backpedal-Cut）**：连续视觉伺服 `fov_lead = (0.52 if cutting else 0.38) * cut_sign` 全程无盲甩头将飞镖锁在 `±45°` HFOV / `±31°` VFOV 内直至碰撞，同时令 `+u_perp` 与 `+u_flight` 在 `Y_body` 轴异号抵消、对称 X 机架沿 `-X_body` 同向倒飞轻刮，修复 `_solve_along_zero_time` / `t_pred` 下限至 `0.005 s`；
    3. 全程保持 `downwash_wake_enabled: false`（100% 真实 PhysX 实体轻刮碰撞）与生存硬红线（`impulse <= 1.5 N·s`、`rel_speed <= 12.2 m/s`、`omega <= 55 rad/s`）；`propulsion.py` / `velocity_env.py` 补齐高空撞后错向推力回撤（`0.20 * max_thrust`）与 `zero_vel_cmd` 门控高速急刹（`accel_cap = 12.0 m/s²`）。
  - **全量终验实测结果（2026-12-08，`TEST_RESULTS.md` 第 21 节）**：
    - **纯 CPU 单元测试 + 编译**：**`181 passed in 5.03s`**（含 `test_import_boundaries.py`、`test_propulsion_recovery.py` 与 4 项新增 Plan C-D 专属单测）；
    - **16 局 TideSense 双向极限 Sim2Real 压测**（`42°`、`1.2 px` + `0.5 px` + `45 ms` + `8%` 丢帧 + 双向 `(±0.25, ∓0.20, 0) m` VIO 漂移）：**`16/16 (100%)` 真实物理接触**（全员 `is_wake_deflection=False`，`rel_spd = 9.88–11.27 m/s`、`imp = 0.18–0.47 N·s`、`omega = 25.7–51.6 rad/s`、`side_ratio = 0.66–0.85`）、**`16/16 (100%)` 基地零命中保护**（`min_plate_dist = 0.72–1.65 m`）、**`15/16 (93.75%) TASK_COMPLETE`**（红方 `8/8`、蓝方内漂 `4/4`、蓝方外漂 `3/4`）；
    - **全量零回归（`16/16 PASS`）**：4 仰角无噪声 `8/8 PASS`（`1.050–1.173 m`）、慢放高抛 `5 / 10 m/s @ 42°` `4/4 PASS`（`1.232–2.011 m`）、Task C 无头 Replay `2/2 REPLAY_DEMO_C_PASS`（`16.75 s / 16.55 s`，`1.268 / 1.282 m`，`return_err = 0.001 m`）、Task B 零回归 `2/2 MISSION_B_LOOP_PASS`（`15.45 s / 15.35 s`，`return_err = 0.001 m`）。
- **Task C Plan C-C 真 Sim2Real 同向轻刮实体拦截 + 3D 自动导演相机（2026-12-07 / ADR-012）已完成并全量终验（100% 全过，100% 真实物理碰撞）**：
  - **真 Sim2Real 物理拦截机理**（根治旧版 `150 g` 无人机硬撞 `300 g` 飞镖被撞飞出图，且关闭不真实的非接触下洗吹偏）：
    1. `c_intercept.yaml` / `scene_builder.py` / `c_ballistics.py`：飞镖质量校准为真实 RMUC 碳纤/3D 打印飞镖含触发头 **`0.15 kg`** + 柔顺物理材质（`restitution=0.15`, `staticFriction=0.20`, `dynamicFriction=0.18`）；默认 **`downwash_wake_enabled: false`**（强制每次通过都发生真实 PhysX 实体接触）；伏击站上移至无障碍高空 **`z = 5.55 m`**（`side_offset = 1.28 m`，剩余弹道时间 `t_rem = 0.54–0.63 s` 翻倍增杠杆）；
    2. `c_backend.py` / `c_intercept.py` / `c_controller.py`：碰撞冲量修正为精确动量变化 `m_dart * ||v_post - v_pre||`；强制执行实体碰撞生存硬红线（`impulse <= 1.5 N·s`、`rel_speed <= 12.2 m/s`、`omega <= 55 rad/s`）与场地越界立即判 `CRASH`；
    3. `dart_intercept_guidance.py` / `velocity_env.py`：Stage 2 前半程限幅 `a_cap = 6.2 m/s²`、门控 `123°` 同向追击偏航于 `t_go <= 0.48 s & hits >= 11`（仅对 `v_dh >= 7.0 m/s` 实速飞镖启用）保持近距 EKF `1 cm` 锁死，以 `INTERCEPT_Z_OVER_DART_M = 0.035 m` + `INTERCEPT_STRIKE_SIDE_LEAD_M = 0.068 m` 避开镖尖正撞、实现 `99%+` 纯侧向轻刮；同时修复 `velocity_env.py` 撞后正姿偏航自旋期间水平刹车锁死缺陷（`r22 >= 0.80, w_perp <= 8.0` 即开放 `7.5 m/s²` 刹车），杜绝水平漂移出图；
    4. `run_mission_replay.py` / `replay_session.py`：新增 `_SmoothReplayCamera` 默认 `[0] Director` 双目标自动导演相机（平滑跟随无甩镜、来镖自动同框无人机+飞镖+基地、鼠标拖拽/缩放自动释放控制权、`[0]/[1]/[C]` 恢复）与 `[T] Speed: 1.0x / 0.35x` 实时慢放切换。
  - **全量实测验收结果（2026-12-07，`TEST_RESULTS.md` 第 14 节）**：
    - **纯 CPU 单元测试 + Replay 编译**：**`177 passed in 4.74s`**（含 `test_import_boundaries.py` 与 4 项新增单测）；
    - **Task C 极限 Sim2Real 双向 16 局压测**（`42°`、40 ms 延迟 + `0.04 m @ 5 m` 噪声 + `8%` 丢帧 + 双向 `(±0.25, ∓0.20, 0) m` VIO 漂移）：**`16/16 (100.0%) TASK_COMPLETE`**，全员真实物理轻刮碰撞（`is_wake_deflection=False`、`impulse = 0.216–0.389 N·s`、`omega = 21.8–36.8 rad/s`、`min_plate_dist = 0.766–1.431 m`、均值 `1.139 m`、`t = 17.10–19.00 s`、零出界、零恢复失败）；
    - **全量零回归（`16/16 PASS`）**：4 仰角无噪声 `8/8 PASS`（全员 `n_y = 0.991–0.993` 真实侧翼轻刮、`0.984–1.216 m`、`imp = 0.158–0.288 N·s`、`omega = 24.4–34.0 rad/s`）、慢放高抛 `4/4 PASS`（`1.232–3.357 m`）、Task C 无头 Replay `2/2 REPLAY_DEMO_C_PASS`（`return_err = 0.0010 m`）、Task B 蓝/红闭环 `2/2 MISSION_B_LOOP_PASS`（`15.20s / 15.35s`，`return_err = 0.001 m`）。
- **Git 与云端同步状态**：
  - Git 初始基线 `7ed82c3` 已推送至 `git@github.com:COD-Vision27/cod_drone.git`（`master`）；遵循用户“暂时不提交，最后一起提交”指示，Plan C-B / C-C / C-D 全部改动与交接文档暂留本地工作区，待用户本地 Kit Replay 验收后统一提交推送；
  - `Sim/` 自 Plan C-B / C-C / C-D 以来的改动**尚未 `rsync` 同步到云端 L40（`120.209.70.195`）**；若后续在云端训练/评测，须先 `rsync` 并跑单测确认 `181 passed`。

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

1. **本地 3D Kit Replay 直观验收 Plan C-D 并统一 Git 提交**：
   - 使用下方交互式 3D Kit Replay 命令直观验收 Plan C-D（默认 `[0] Director` 双目标自动导演相机，支持 `[T]` 切 `0.35x` 慢放与 `37°/40°/42°/45°` 仰角一键切换）；
   - 验收确认后统一 `git commit / push`（继续严格遵守“暂时不提交，最后一起提交”），并按需 `rsync` 同步 `Sim/` 到云端 L40。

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

### 交互式 3D Replay（默认 `[0] Director` 自动导演视角，支持鼠标接管、`[T]` `0.35x` 慢放与一键切换 37/40/42/45°）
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
