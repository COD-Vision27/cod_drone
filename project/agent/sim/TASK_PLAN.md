# TASK_PLAN.md — RMUC 2027 micro150 仿真与 RL 任务总计划

最后更新：2026-12-06

## 总体目标

在 RMUC 2027 真实场地与 `micro150` 四旋翼 PhysX 仿真中，交付覆盖红蓝双阵营、面向 Sim2Real 迁移的 A / B / C 三大任务闭环（环境、感知代理、状态机、安全门、PPO 策略、交互式 3D Replay 与云端训练流水线）。

---

## 阶段拆解与验收标准

### 阶段 1：Task A 自主导航避障（已完成）
- **目标**：4.0 m/s（`observation_v1_vel5`）全场地红蓝双阵营导航避障，支持 3D Replay 地图点击实时改目标（`retarget_waypoint`），到点稳停不原地自旋。
- **训练底座**：云端 64-env GPU `VectorizedNavEnv`（`Sim/config/training/ppo_a_vec_v10.yaml`）→ `Sim/runs/ppo_a_vec_v10/final_model.zip`。
- **验收标准**：蓝/红多航点连续导航 + 障碍绕行 + SafetyGate 净空包线 + Replay 交互验证通过。

### 阶段 2：Task B 定点识别、垂直打击与视觉地标返航降落（已完成）
- **目标**：从己方机巢起飞 → 绕障飞抵敌方基地斜上方观察位 → 识别确认原生倾斜装甲板（`62.5°`, `z = 1.075 m`）→ 沿法向 `> 2.0 m/s`、入射角 `≤ 15°` 垂直撞击 → 撞后抗扰恢复 → `4.0 m/s` 高速返航 → 下视视觉地标伺服精对准 + 物理接地力 `>= 0.15 N` 确认降落。
- **Sim2Real 方案（方案 A）**：
  - `DualCamPnPObserver`（前视 + 下视 PnP 融合代理，带真实延迟/噪声/丢帧）；
  - `DownwardPBVSStrikeServo`（纯相对坐标下视 PBVS 撞击伺服，抗 VIO 漂移）；
  - `DownwardLandingServo`（下视视觉地标精降 + 丢标冻结防盲降 + `SafetyGate` 最终裁决）；
  - 64-env GPU PPO（`Sim/runs/ppo_b_vec_v4/final_model.zip`，`observation_v2_vel5`）负责导航、恢复与高速返航。
- **验收标准**：蓝/红双阵营全闭环 `TASK_COMPLETE`、Kit Replay `[R] Reset` 无死锁、`[G]` 可连续多轮触发、全量单元测试通过。

### 阶段 3：Task C 真实高抛气动飞镖动态拦截与返航（C1–C9 均已完成闭环验收）
- **演进历程**：
  - **路线 C-A（C1–C8，已归档验证）**：20 m/s 真空抛物线 + 7 状态弹道 EKF + 最高点伏击纯侧切 + 100 rad/s 恢复 + 越塔返航精降 + 方案 3 通宵 14M steps 三任务 Sim2Real 强化训练（产出 `ppo_a_vec_v11` / `ppo_b_vec_v5` / `ppo_c_vec_v1` 并拉回本地）。
  - **路线 C-B（C9，当前现行方案，详见 `DECISIONS.md` ADR-009）**：
    - 真实 RMUC 闸门出膛（`z = 0.95 m`）+ 发射仰角主参数（`37°–45°`，默认 `42°`，最高点 `5.8–7.4 m` 越过 `3.50 m` 中央大符）+ 200 Hz 二次空气阻力（`CdA = 6.0×10⁻⁴ m²`, `m = 0.30 kg`）；慢速教学/演示按时间缩放沿同一高抛弧线慢放；
    - 己方基地前上方无障碍“终端俯冲漏斗”伏击（`41°` 参考弹道 `z = 4.05 m`，`side_offset = 1.42 m`）+ Stage 1 恒高穿面沿轨滑移 + Stage 2 纯侧切（`intercept_accel = 8.2 m/s²`, `INTERCEPT_Z_OVER_DART_M = 0.036 m`, `flank_lead = 0.09 m`）；
    - RMUC 2.1 mm M12 广角镜头（`120° × 75°`, `+22°` 上仰）+ `DartVisionEKFObserver`（零真值速度泄漏，实速 `v3 >= 10.3 m/s` 收紧地球重力先验，慢放 `<= 10 m/s` 保持缩放重力开放跟踪）；
    - `propulsion.py` + `velocity_env.py` Stage B 统一陀螺进动前馈与跟踪阻尼、低姿态满额翻正（`r22 < 0.35`）、默认关闭的可选 `urgent_pullup` 与 `ground_escape`（保持 Task B 零回归）；
    - 复用方案 3 专项微调的 `ppo_c_vec_v1` 负责部署、恢复、越塔返航与视觉精降底座。
- **子任务清单**：
  - [x] C1–C6（路线 C-A 闭环）：抛物线弹道、7 状态 EKF、纯侧切、100 rad/s 恢复、抗 VIO 漂移精降、Replay 冒烟与 Task B 零回归（20/20 PhysX PASS）
  - [x] C7：云端主机（`ssh -p 30580 root@120.209.70.195`，NVIDIA L40，`/root/gpufree-data/airplan_RL/Sim`）免密重认证 + `rsync` 同步 + SHA-256 校验 + 云端单测通过
  - [x] C8（方案 3 通宵终极版，14.0M steps 全 8 块零重试一次通过，耗时 `6h37m`）：产出 `ppo_a_vec_v11` / `ppo_b_vec_v5` / `ppo_c_vec_v1` 与评测报表并已拉回本地（`SHA256_MATCH_ALL_6_FILES`）
  - [x] C9（路线 C-B 真实高抛气动弹道 + 终端俯冲漏斗重构，本地闭环全量验收）：
    - [x] 纯 CPU 单元测试 `169 passed`（含 `test_import_boundaries.py`、ADR-005 与 4 项新增单测）
    - [x] 蓝/红 4 仰角无噪声闭环（`37°/40°/42°/45°`）`8/8 PASS` + 慢速高抛（`5/10 m/s @ 42°`）`4/4 PASS`
    - [x] 蓝/红 Task C 无头 Replay `2/2 PASS` + Task B 零回归（`ppo_b_vec_v5`）`2/2 PASS`
    - [x] 16 局极限 Sim2Real 双向 VIO 漂移压测（物理撞击 `14/16 = 87.5%`，完成 `8/16 = 50%`，外漂 `6/8 = 75%`，撞后恢复返航精降 `8/8 = 100%`）
  - [ ] C9-Followup（可选）：将本地 Plan C-B 改动 `rsync` 同步至云端 L40，并按需加固高抛极限 Sim2Real 内漂工况

### 阶段 4：整体清理、文档对齐与交付评审（待执行）
- 用户桌面 3D Kit Replay 实测后，确认是否将 `AGENTS.md` 默认模型指针升级至 `v11 / v5 / c_v1`；
- 清理临时生成的冗余场景/缓存文件（确认 `Sim/assets/scenes/` 与 `Sim/runs/` 无垃圾产物）；
- 补全 `Sim/README.md` 与交付验收清单；
- 可选：做一次首份 Git 初始提交（当前 `master` 分支尚无 commit，需经用户确认）。
