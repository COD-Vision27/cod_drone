# TEST_RESULTS.md — 单元测试与 Isaac PhysX 实测回归记录

最后更新：2026-12-06

> 本文件仅记录真实执行并观察到完整输出的测试命令与数据，禁止臆测或省略失败项。

---

## 1. 全量纯 CPU 单元测试（含 Import 边界与契约校验）

- **执行时间**：2026-12-06
- **命令**：
  ```bash
  cd /home/cocla009/workspace/airplan_RL/Sim && \
  PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. \
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q
  ```
- **结果**：**`158 passed in 4.17s`**（退出码 `0`）
- **本轮新增覆盖**：
  - `Sim/tests/unit/mission/test_task_c_plan_ca.py`：
    - `test_dart_guidance_pure_perpendicular_cut_and_early_hit_stability`（验证纯垂直侧切比例缩放 `side_ratio > 0.98`、低 `hits` 抑制早甩头/盲爬）
    - `test_c_controller_return_blocks_blind_land_and_accepts_visual_marker_capture`（验证 `landing_marker_visible=False` 拦截盲切 `LAND`、`True` 允许 `0.95 m` 视觉交接）
  - `Sim/tests/unit/mission/test_landing_servo.py`：
    - `test_downward_landing_servo_preserves_fov_height_under_large_vio_offset`（验证 VIO 大横向偏差下视场保护高度）
    - `test_downward_landing_servo_holds_over_rune_altitude_until_inside_dock_chimney`（验证 `3.65 m` 越塔入场在 `horiz_error > 0.22 m` 时保持越檐高度、进入无障碍竖直通道后再下切至 `+0.34 m`）
  - `Sim/tests/unit/envs/test_propulsion_recovery.py`：
    - `test_desaturate_preserves_uprighting_authority_when_tilted_and_opens_pullup_when_upright`（验证高自旋倾斜回正裕量、接近竖直全额拉升、偏航制动留余量，以及低自旋 Task B 俯仰刹停保留 `coll_max = 0.62`）
  - 含 `tests/unit/test_import_boundaries.py` 全量通过，确认无跨层导入违规。

---

## 2. 全量 20 回合 Isaac PhysX 终验（Task B + Task C Replay + Task C Sim2Real + 多速域回归）

- **执行时间**：2026-12-06（总耗时 `5m24s`，`set -eo pipefail` 全程 `--require-pass` / `--scripted-demo`，退出码 `0`，输出 `ALL_20_EPISODES_PASSED`）
- **使用模型**：`/home/cocla009/workspace/airplan_RL/Sim/runs/ppo_b_vec_v4/final_model.zip`（`observation_v2_vel5`）

### 2.1 Task B 蓝/红闭环零回归复核（2 / 2 PASS）

- **命令**：
  ```bash
  for tm in blue red; do
    /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
      /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_b_loop.py \
      --visualizer none --team $tm \
      --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_b_vec_v4/final_model.zip \
      --episodes 1 --require-pass
  done
  ```
- **实测结果**：

| 阵营 | 终止状态 | 用时 | 有效打击 / 撞后恢复 | 归位误差 `return_err` | 峰值接触力 | 回合奖励 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `blue` | `COMPLETE` (`TASK_COMPLETE`) | `16.30 s` | `True / True` | `0.001 m` | `68.32 N` | `113.15` | `MISSION_B_LOOP_PASS` |
| `red` | `COMPLETE` (`TASK_COMPLETE`) | `16.05 s` | `True / True` | `0.002 m` | `53.27 N` | `113.75` | `MISSION_B_LOOP_PASS` |

### 2.2 Task C 交互式 Replay 无头脚本化冒烟（2 / 2 PASS）

- **命令**：
  ```bash
  for tm in blue red; do
    /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
      /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_replay.py \
      --task C --team $tm --visualizer none --scripted-demo \
      --max-speed 6.0 --max-accel 5.0 \
      --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_b_vec_v4/final_model.zip
  done
  ```
- **实测结果**：

| 阵营 | 终止状态 | 用时 | 飞镖速度 | 最小靶距 `dart_plate_dist` | 归位误差 `return_err` | 事件链路 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `blue` | `COMPLETE` (`TASK_COMPLETE`) | `15.20 s` | `20.0 m/s` | `0.953 m` | `0.0011 m` | `DART_DETECTED -> DART_CONTACT -> DART_DEFLECTED -> RECOVERY_OK -> RETURN_REACHED -> LANDED` | `REPLAY_DEMO_C_PASS` |
| `red` | `COMPLETE` (`TASK_COMPLETE`) | `15.70 s` | `20.0 m/s` | `0.959 m` | `0.0012 m` | `DART_DETECTED -> DART_CONTACT -> DART_DEFLECTED -> RECOVERY_OK -> RETURN_REACHED -> LANDED` | `REPLAY_DEMO_C_PASS` |

### 2.3 Task C Sim2Real 严苛压测（40 ms FIFO 延迟 + `0.04 m@5m` 测距噪声 + `8%` 丢帧 + VIO 漂移 `(0.25, -0.20, 0) m`，8 / 8 PASS）

- **命令**：
  ```bash
  for tm in blue red; do
    /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
      /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_c_loop.py \
      --visualizer none --team $tm --dart-speed 20.0 \
      --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_b_vec_v4/final_model.zip \
      --ekf-noise --ekf-pos-noise 0.04 --ekf-dropout 0.08 \
      --vio-drift-x 0.25 --vio-drift-y -0.20 \
      --episodes 4 --seed 0 --require-pass
  done
  ```
- **实测结果**：

| 阵营 | Episode / Seed | 终止状态 | 用时 | 接触 / 偏转 / 护靶 | 最小靶距 `min_plate_dist` | 撞后恢复 | 回合奖励 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `blue` | ep=0 / seed=0 | `COMPLETE` (`TASK_COMPLETE`) | `14.95 s` | `True / True / plate_hit=False` | `1.286 m` | `True` | `40.73` |
| `blue` | ep=1 / seed=1 | `COMPLETE` (`TASK_COMPLETE`) | `15.70 s` | `True / True / plate_hit=False` | `1.050 m` | `True` | `42.82` |
| `blue` | ep=2 / seed=2 | `COMPLETE` (`TASK_COMPLETE`) | `17.80 s` | `True / True / plate_hit=False` | `0.703 m` | `True` | `27.37` |
| `blue` | ep=3 / seed=3 | `COMPLETE` (`TASK_COMPLETE`) | `18.55 s` | `True / True / plate_hit=False` | `0.503 m` | `True` | `34.48` |
| **blue 汇总** | **4 / 4 PASS** | **`completed_rate=1.000`** | — | **`contact=1.000 / deflected=1.000 / plate_hit=0.000`** | **`mean=0.886 m`** | **`1.000`** | `MISSION_C_LOOP_PASS` |
| `red` | ep=0 / seed=0 | `COMPLETE` (`TASK_COMPLETE`) | `18.85 s` | `True / True / plate_hit=False` | `1.167 m` | `True` | `33.60` |
| `red` | ep=1 / seed=1 | `COMPLETE` (`TASK_COMPLETE`) | `19.90 s` | `True / True / plate_hit=False` | `1.363 m` | `True` | `31.55` |
| `red` | ep=2 / seed=2 | `COMPLETE` (`TASK_COMPLETE`) | `16.55 s` | `True / True / plate_hit=False` | `0.500 m` | `True` | `36.65` |
| `red` | ep=3 / seed=3 | `COMPLETE` (`TASK_COMPLETE`) | `15.70 s` | `True / True / plate_hit=False` | `0.793 m` | `True` | `38.79` |
| **red 汇总** | **4 / 4 PASS** | **`completed_rate=1.000`** | — | **`contact=1.000 / deflected=1.000 / plate_hit=0.000`** | **`mean=0.956 m`** | **`1.000`** | `MISSION_C_LOOP_PASS` |

### 2.4 Task C 全速域无噪声回归（蓝/红 × `5.0 / 12.0 / 18.0 / 20.0 m/s`，8 / 8 PASS）

- **命令**：
  ```bash
  for tm in blue red; do
    for spd in 5.0 12.0 18.0 20.0; do
      /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
        /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_c_loop.py \
        --visualizer none --team $tm --dart-speed $spd \
        --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_b_vec_v4/final_model.zip \
        --episodes 1 --require-pass
    done
  done
  ```
- **实测结果**：

| 阵营 | 飞镖速度 | 终止状态 | 用时 | 接触 / 偏转 / 护靶 | `min_plate_dist` | 撞后恢复 | 回合奖励 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `blue` | `5.0 m/s` | `COMPLETE` (`TASK_COMPLETE`) | `18.00 s` | `True / True / plate_hit=False` | `0.854 m` | `True` | `38.86` |
| `blue` | `12.0 m/s` | `COMPLETE` (`TASK_COMPLETE`) | `21.30 s` | `True / True / plate_hit=False` | `0.578 m` | `True` | `30.58` |
| `blue` | `18.0 m/s` | `COMPLETE` (`TASK_COMPLETE`) | `16.95 s` | `True / True / plate_hit=False` | `0.649 m` | `True` | `37.09` |
| `blue` | `20.0 m/s` | `COMPLETE` (`TASK_COMPLETE`) | `19.80 s` | `True / True / plate_hit=False` | `0.934 m` | `True` | `28.27` |
| `red` | `5.0 m/s` | `COMPLETE` (`TASK_COMPLETE`) | `18.55 s` | `True / True / plate_hit=False` | `0.994 m` | `True` | `38.93` |
| `red` | `12.0 m/s` | `COMPLETE` (`TASK_COMPLETE`) | `17.75 s` | `True / True / plate_hit=False` | `0.597 m` | `True` | `28.67` |
| `red` | `18.0 m/s` | `COMPLETE` (`TASK_COMPLETE`) | `16.35 s` | `True / True / plate_hit=False` | `0.650 m` | `True` | `37.05` |
| `red` | `20.0 m/s` | `COMPLETE` (`TASK_COMPLETE`) | `18.15 s` | `True / True / plate_hit=False` | `0.941 m` | `True` | `27.60` |

- **总结论**：**20 / 20 回合全部通过（`ALL_20_EPISODES_PASSED`）**。

---

## 3. 云端主机同步与环境一致性验证（2026-12-06）

- **云端实例**：`gpufree-container`（`ssh -i ~/.ssh/airplan_cloud_ed25519 -p 30580 root@120.209.70.195`）
- **GPU**：`NVIDIA L40`（`46068 MiB` 总显存，`44614 MiB` 空闲）
- **云端目录与 Python**：`/root/gpufree-data/airplan_RL/Sim`、`/root/gpufree-data/envs/airplan_SIM/bin/python`
- **同步与校验结果**：
  - `rsync -rlptz --checksum` 同步全部 21 份 `Sim/` 新增/修改代码、配置与测试文件，以及根目录 `AGENTS.md` 与 `docs/agent/*.md`（保留云端 `runs/` 与 `assets/`）；
  - **23 文件 SHA-256 校验**（21 份同步文件 + `runs/ppo_a_vec_v10/final_model.zip` + `runs/ppo_b_vec_v4/final_model.zip`）：**`SHA256_MATCH_ALL_23_FILES`**；
  - **云端全量单元测试**（`PYTHONPATH=. /root/gpufree-data/envs/airplan_SIM/bin/python -m pytest tests/unit -q`）：**`158 passed, 1 warning in 6.85s`**。

---

## 4. 方案 3 通宵训练单测、消融诊断、云端真机预检与正式开跑验证（2026-12-06）

### 4.1 本地与云端扩展单元测试（新增 `test_overnight_plan3.py`）
- **本机结果**：**`164 passed in 7.05s`**（含 `test_import_boundaries.py` 与 6 项 Plan 3 DR / Watchdog / 编排器 / 只读保护 / 报表渲染单测）。
- **云端结果**：**`164 passed, 1 warning in 5.83s`**。

### 4.2 云端 L40 强 DR 单项消融诊断（`ppo_b_vec_v4`, `full_mission`, 16 局/项）
| 条件 | 完成 | 合法打击 | 无效打击 | 撞机 / 超时 | 结论 |
| --- | --- | --- | --- | --- | --- |
| `none` | `16/16` | `16/16` | `0` | `0 / 0` | 基线稳定 |
| `vio_only`（`±0.30 m / ±4°`） | `14/16` | `16/16` | `0` | `0 / 2` | PPO 可学习短板 |
| `depth_only`（噪声 + 8% 丢帧） | `16/16` | `16/16` | `0` | `0 / 0` | 稳定 |
| `dyn_only`（推力/加速 ±8% + 风扰） | `12/16` | `16/16` | `0` | `1 / 3` | PPO 可学习短板 |
| `pnp_only`（未滤波 PnP + 4% 单帧冻结） | `8/16` | `9/16` | `7` | `1 / 0` | 固定 PBVS 丢标冻结引发不可控无效撞击，训练期关闭 |

### 4.3 云端 L40 全链路真机预检（`run_overnight_plan3.py --preflight --preflight-steps 4096`）
- **总耗时**：`288.3 s`（`status=completed`，退出码 `0`，0 报错，显存释放回 `173 / 46068 MiB`，GPU `44°C`）：
  - `[1/4] a_v11_c1`：`23.4 s`、`692.5 fps`、`ep_rew_mean=25.161`
  - `[2/4] b_v5_c1`：`23.4 s`、`622.5 fps`
  - `[3/4] b_v5_c2`：`22.8 s`、`640.8 fps`（跨块热启动验证通过）
  - `[4/4] c_v1_c1`：`23.0 s`、`658.9 fps`（跨阶段热启动验证通过）
  - **Stage 4 快速对比评测**（`rc=0`，`194.5 s`）：GPU Task A 强 DR `87.5%`、GPU Task B/C 强 DR `full_mission 62.5% / task_c_return_ep 100.0% / crash 0.0%`、PhysX Task B blue `100% PASS (0.001 m)`、PhysX Task C blue 压测 `100% PASS (0.649 m)`、Task C Replay `REPLAY_DEMO_C_PASS`。

### 4.4 正式通宵长训启动与稳态确认（`02:19` 启动，`02:21` 实测）
- **进程**：编排器 `PID=59354`（`PPID=1`，`setsid nohup` 独立会话）、训练子进程 `PID=59418`（第 1 块 `a_v11_c1`）。
- **实时心跳与 SB3 指标**（`chunks/a_v11_c1/heartbeat.json`）：
  - `rollouts=5`、`num_timesteps=81,920`、`fps=750.5`、`ep_rew_mean=35.956`（由 `31.6` 稳步上升）、`ep_len_mean=134.37`、`explained_variance=0.927–0.938`、`approx_kl=0.013`、`action_std_mean=0.2178`、`status="running"`。
- **云端资源**：`NVIDIA L40` 显存 `6413 / 46068 MiB`、温度 `46°C`、`102.1 W`；`/root/gpufree-data` 剩余 `22 GB`。

### 4.5 方案 3 通宵全量训练（14.0M steps）与 Stage 4 自动对比评测最终实测（2026-12-06 `02:19:15 -> 08:56:44`）

- **总体结论**：`PLAN3_FINISHED status=completed`，总耗时 **`23,849.7 s`（6 小时 37 分 30 秒）**；8 个训练块全部 **`attempt 1/3` 一次成功（0 重试、0 报错）**，Stage 4 评测 `rc=0`（`2,394.5 s`）。
- **8 块训练实测吞吐与奖励**：
  - `a_v11_c1`（2M 轻 DR）：`2669.8 s`、`759.7 fps`、`ep_rew_mean = 50.317`
  - `a_v11_c2`（2M 强 DR）：`2732.7 s`、`742.2 fps`、`ep_rew_mean = 38.226` → `runs/ppo_a_vec_v11/final_model.zip`
  - `b_v5_c1`（1.5M 轻 DR）：`2423.8 s`、`626.4 fps`、`ep_rew_mean = 89.126`
  - `b_v5_c2`（1.5M 强 DR）：`2403.5 s`、`631.6 fps`、`ep_rew_mean = 64.854`
  - `b_v5_c3`（1.5M 强 DR）：`2468.3 s`、`614.9 fps`、`ep_rew_mean = 66.330`
  - `b_v5_c4`（1.5M 强 DR 收口）：`2435.1 s`、`623.3 fps`、`ep_rew_mean = 68.162` → `runs/ppo_b_vec_v5/final_model.zip`
  - `c_v1_c1`（2M Task C 越塔返航）：`3153.2 s`、`642.5 fps`、`ep_rew_mean = 52.439`
  - `c_v1_c2`（2M Task C 低 LR 收口）：`3166.7 s`、`639.8 fps`、`ep_rew_mean = 42.944` → `runs/ppo_c_vec_v1/final_model.zip`
- **Stage 4 新旧模型大样本对比核心结果**（原始完整报表位于云端 `/root/gpufree-data/airplan_RL/Sim/runs/overnight_plan3/eval/overnight_summary.md`）：
  1. **Task A 64-env GPU 4 类障碍地形（32 局/类，共 128 局/条件）**：
     - `ppo_a_vec_v10`：无噪声 `93.0%`（撞机 `7.0%`） / 强 DR `92.2%`（撞机 `7.8%`）
     - **`ppo_a_vec_v11`**：无噪声 **`93.8%`**（`rmuc_native 84.4%→90.6%`，撞机 `6.2%`） / 强 DR **`93.0%`**（`rmuc_native 96.9%`、`aerial_tunnel 100.0%`，撞机 `7.0%`）
  2. **Task B / Task C 返航 64-env GPU（64 局/套）**：
     - `ppo_b_vec_v4`：无噪声 `100.0%` / 强 DR `full_mission 62.5%`（合法打击 `89.1%`，撞机 `0.8%`），`task_c_return_ep 100.0%`
     - **`ppo_b_vec_v5`**：无噪声 **`100.0%`** / 强 DR **`full_mission 67.2%`**（合法打击 **`98.4%`**，撞机 **`0.0%`**），`task_c_return_ep 100.0%`
     - `ppo_c_vec_v1`：无噪声 `96.9%` / 强 DR `full_mission 67.2%`（合法打击 `100.0%`，撞机 `0.0%`），`task_c_return_ep 100.0%`
  3. **官方单环境 Isaac PhysX Task B 闭环（蓝/红各 2 局）**：
     - `v4` / `v5` / `c_v1` 全部 **`4/4 PASS`（`return_err = 0.001 m`）**，用时从 `v4` 的 `16.10s / 15.70s` 缩短至 `v5` 的 **`15.35s / 15.35s`** 与 `c_v1` 的 **`15.20s / 15.20s`**。
  4. **官方单环境 Isaac PhysX Task C 双向 VIO 漂移（`+0.25/-0.20` 与 `-0.25/+0.20` × 蓝/红 × `seed 0..5`，24 局/模型）**：
     - `ppo_b_vec_v4`：总完成率 **`58.3%`（14/24）**，其中 `seed 0..3` 为 `12/16 (75.0%)`；
     - `ppo_b_vec_v5`：总完成率 **`70.9%`（17/24）**，其中 `seed 0..3` 为 `15/16 (93.8%)`；
     - **`ppo_c_vec_v1`**：总完成率 **`75.0%`（18/24）**，其中原 `seed 0..3` 双向 16 局达 **`16/16 (100.0%)`**，且所有成功偏转后的恢复+越塔返航+降落 **`18/18 (100.0%)`**；全部 6 次未通过均集中在 `seed=4`（`t=4.80s contact=False`，与 PPO 无关）及 `seed=5` 逆向漂移擦边。
  5. **官方单环境 Isaac PhysX Task C 全速域回归（`5/12/18/20 m/s` × 蓝/红）**：`ppo_b_vec_v5` **`8/8 PASS`**、`ppo_c_vec_v1` **`8/8 PASS`**。
  6. **三任务无头 Replay 冒烟（蓝/红）**：Task A `v11` **`2/2 PASS`**、Task B `v5` **`2/2 PASS`**、Task C `c_v1` **`2/2 PASS`**。

---

## 5. Task C Plan C-B（真实高抛气动弹道 `37°–45°` + 终端俯冲漏斗）全量终验（2026-12-06）

- **执行时间**：2026-12-06（全部于最终落盘代码上实测执行）
- **使用模型**：Task C 使用 `Sim/runs/ppo_c_vec_v1/final_model.zip`，Task B 使用 `Sim/runs/ppo_b_vec_v5/final_model.zip`

### 5.1 全量纯 CPU 单元测试（含 Import 边界与 4 项新增单测）
- **命令**：
  ```bash
  cd /home/cocla009/workspace/airplan_RL/Sim && \
  PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. \
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q
  ```
- **结果**：**`169 passed in 6.11s`**（退出码 `0`）
- **新增覆盖**：
  - `tests/unit/envs/test_propulsion_recovery.py`：`test_desaturate_urgent_pullup_opens_lift_for_low_spin_plunge_without_affecting_default`、`test_stage_b_attitude_recovery_gyroscopic_alignment_and_inverted_singularity`
  - `tests/unit/mission/test_task_c_plan_ca.py`：`test_ekf_tight_earth_gravity_prior_for_full_speed_and_open_for_slow_motion`、`test_c_intercept_wide_angle_m12_camera_config_and_banked_visibility`

### 5.2 Task C 真实高抛 4 仰角无噪声闭环 + 慢速高抛演示（12 / 12 PASS）
- **测试矩阵**：蓝/红 ×（`37° / 40° / 42° / 45°` 含 `CdA = 6e-4 m²` 气动阻力实速 + `5.0 / 10.0 m/s @ 42°` 时间缩放慢放高抛），均完整走通 `DEPLOY -> SEARCH -> DETECT -> INTERCEPT -> STRIKE -> VERIFY -> RECOVER -> RETURN -> LAND -> COMPLETE`。

| 阵营 | 工况 | 终止状态 | 用时 | 最小靶距 `min_plate_dist` | 侧切纯度 `side_ratio` | 偏转角 `d_ang` | 归位误差 `return_err` | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `blue` | `37°` 实速 | `COMPLETE` (`TASK_COMPLETE`) | `20.00 s` | `0.510 m` | `0.9960` | `6.03°` | `0.0033 m` | `PASS` |
| `blue` | `40°` 实速 | `COMPLETE` (`TASK_COMPLETE`) | `19.55 s` | `0.516 m` | `0.9981` | `6.84°` | `0.0013 m` | `PASS` |
| `blue` | `42°` 实速 | `COMPLETE` (`TASK_COMPLETE`) | `33.20 s` | `0.738 m` | `0.9996` | `5.29°` | `0.0022 m` | `PASS` |
| `blue` | `45°` 实速 | `COMPLETE` (`TASK_COMPLETE`) | `35.70 s` | `0.725 m` | `1.0000` | `2.49°` | `0.0010 m` | `PASS` |
| `blue` | `5.0 m/s @ 42°` | `COMPLETE` (`TASK_COMPLETE`) | `22.00 s` | `1.524 m` | `0.9997` | `12.30°` | `0.0010 m` | `PASS` |
| `blue` | `10.0 m/s @ 42°` | `COMPLETE` (`TASK_COMPLETE`) | `28.80 s` | `1.242 m` | `0.9995` | `6.31°` | `0.0034 m` | `PASS` |
| `red` | `37°` 实速 | `COMPLETE` (`TASK_COMPLETE`) | `23.65 s` | `0.690 m` | `0.9960` | `6.01°` | `0.0010 m` | `PASS` |
| `red` | `40°` 实速 | `COMPLETE` (`TASK_COMPLETE`) | `18.80 s` | `0.519 m` | `0.9981` | `6.83°` | `0.0010 m` | `PASS` |
| `red` | `42°` 实速 | `COMPLETE` (`TASK_COMPLETE`) | `34.85 s` | `0.739 m` | `0.9996` | `5.27°` | `0.0010 m` | `PASS` |
| `red` | `45°` 实速 | `COMPLETE` (`TASK_COMPLETE`) | `26.50 s` | `0.634 m` | `1.0000` | `2.61°` | `0.0034 m` | `PASS` |
| `red` | `5.0 m/s @ 42°` | `COMPLETE` (`TASK_COMPLETE`) | `22.05 s` | `1.522 m` | `0.9998` | `12.08°` | `0.0010 m` | `PASS` |
| `red` | `10.0 m/s @ 42°` | `COMPLETE` (`TASK_COMPLETE`) | `24.00 s` | `1.195 m` | `0.9995` | `6.46°` | `0.0010 m` | `PASS` |

### 5.3 Task C 无头 Replay 冒烟（2 / 2 PASS）与 Task B 零回归复核（2 / 2 PASS）
- **Task C Replay**（`run_mission_replay.py --task C --team blue/red --visualizer none --scripted-demo --max-speed 6.0 --max-accel 5.0 --model Sim/runs/ppo_c_vec_v1/final_model.zip`）：
  - `blue`：`COMPLETE (TASK_COMPLETE)`、`14.95 s`、`angle=42.0deg speed=phys`、`dart_plate_dist = 0.669 m`、`return_err = 0.0010 m` → **`REPLAY_DEMO_C_PASS`**
  - `red`：`COMPLETE (TASK_COMPLETE)`、`16.10 s`、`angle=42.0deg speed=phys`、`dart_plate_dist = 0.670 m`、`return_err = 0.0010 m` → **`REPLAY_DEMO_C_PASS`**
- **Task B 零回归**（`run_mission_b_loop.py --visualizer none --team blue/red --episodes 1 --require-pass --model Sim/runs/ppo_b_vec_v5/final_model.zip`）：
  - `blue`：`COMPLETE (TASK_COMPLETE)`、`15.20 s`、`strike_valid=True`、`recovery_ok=True`、`return_err = 0.001 m`、`peak_contact = 59.81 N` → **`MISSION_B_LOOP_PASS`**
  - `red`：`COMPLETE (TASK_COMPLETE)`、`15.35 s`、`strike_valid=True`、`recovery_ok=True`、`return_err = 0.001 m`、`peak_contact = 65.29 N` → **`MISSION_B_LOOP_PASS`**

### 5.4 Task C 极限 Sim2Real 双向 VIO 漂移压测（`42°` 真实高抛，16 局）
- **压测条件**：40 ms FIFO 延迟 + `0.04 m @ 5 m`（12 m 处 `0.23 m`）二次测距噪声 + `8%` 丢帧 + 双向恒定 VIO 漂移 `(+0.25, -0.20, 0) m` / `(-0.25, +0.20, 0) m` × 蓝/红 × `seed 0..3`，且在仅剩 `~3.5 m` 终端杠杆下维持严格 `plate_margin_m = 0.50 m`。
- **实测汇总**（红蓝完全镜像对称）：
  - **`blue`（8 局）**：物理撞击 **`7/8 (87.5%)`**，`TASK_COMPLETE` **`4/8 (50.0%)`**（外漂 `(-0.25,+0.20)` `3/4=75%`，内漂 `(+0.25,-0.20)` `1/4`），成功偏转后恢复+越塔返航+精降 **`4/4 (100%)`**（用时 `20.00–22.60 s`，`miss = 0.505–0.617 m`）；
  - **`red`（8 局）**：物理撞击 **`7/8 (87.5%)`**，`TASK_COMPLETE` **`4/8 (50.0%)`**（外漂 `(+0.25,-0.20)` `3/4=75%`，内漂 `(-0.25,+0.20)` `1/4`），成功偏转后恢复+越塔返航+精降 **`4/4 (100%)`**（用时 `19.10–23.10 s`，`miss = 0.509–0.692 m`）；
  - **合计（16 局）**：物理撞击 **`14/16 (87.5%)`**，`TASK_COMPLETE` **`8/16 (50.0%)`**，成功偏转后恢复返航精降 **`8/8 (100%)`**；其余 8 局中 6 局物理击中但擦边 `miss = 0.130–0.312 m < 0.50 m`，2 局（`seed=0` 内漂）擦空。
