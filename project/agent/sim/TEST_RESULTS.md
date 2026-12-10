# 仿真测试结果

保留原有测试节号。最新已记录全量单测为 2026-12-10 的 `184 passed in 4.01s`，见文末附录。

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

## 8. Task C Plan C-B 高抛 Sim2Real 内漂加固全量终验（2026-12-07）

- **执行时间**：2026-12-07（在完成 EKF Joseph-Form 重力先验、54° 保视场偏航、二阶加速度滑行 ZEM、Stage 1 零后退死区与多子步撞击快照修复后实测）
- **改动文件**：`Sim/airplan_sim/perception/dart_vision_ekf.py`、`Sim/airplan_sim/mission/dart_intercept_guidance.py`、`Sim/airplan_sim/velocity_env.py`、`Sim/tests/unit/mission/test_task_c_plan_ca.py`
- **使用模型**：Task C 使用 `Sim/runs/ppo_c_vec_v1/final_model.zip`，Task B 使用 `Sim/runs/ppo_b_vec_v5/final_model.zip`

### 8.1 全量纯 CPU 单元测试（含 Import 边界与 4 项新增单测）
- **命令**：
  ```bash
  cd /home/cocla009/workspace/airplan_RL/Sim && \
  PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. \
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q
  ```
- **结果**：**`173 passed in 4.67s`**（退出码 `0`）
- **新增 4 项单测**（`Sim/tests/unit/mission/test_task_c_plan_ca.py`）：
  - `test_ekf_gravity_prior_joseph_update_preserves_psd_after_noisy_seed`
  - `test_stage1_inward_drift_no_retreat_deadband_and_calm_along_track`
  - `test_fov_preserving_cut_yaw_bias_tracks_steep_dive_under_40deg_bank`
  - `test_stage2_second_order_accel_coast_reduces_overshoot_demand`

### 8.2 Task C 极限 Sim2Real 双向 VIO 漂移压测（`42°` 真实高抛，16 局）
- **压测条件**：与第 5.4 节完全一致（40 ms FIFO 延迟 + `0.04 m @ 5 m` 二次测距噪声 + `8%` 丢帧 + 双向恒定 VIO 漂移 `(+0.25, -0.20, 0) m` / `(-0.25, +0.20, 0) m` × 蓝/红 × `seed 0..3`，严格 `plate_margin_m = 0.50 m`）。
- **核心飞跃（对比 5.4 节基线）**：
  - 物理撞击率：**`14/16 (87.5%)` → `16/16 (100.0%)`**
  - 有效拦偏率（`min_plate_dist >= 0.50 m`）：**`8/16 (50.0%)` → `16/16 (100.0%)`**（内漂侧由 **`2/8 (25%)` → `8/8 (100%)`**，零漏拦、零擦边、零打靶 `plate_hit = 0/16`）
  - 端到端 `TASK_COMPLETE`：**`8/16 (50.0%)` → `14/16 (87.5%)`**

| 阵营 | VIO 漂移方向 | 有效拦偏 | `TASK_COMPLETE` | 均值靶距 | 逐局 `min_plate_dist` (`seed 0..3`) | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| `blue` | 内漂 `(+0.25, -0.20)` | **`4/4`** | **`4/4` (`MISSION_C_LOOP_PASS`)** | **`0.698 m`** | `0.927 / 0.649 / 0.553 / 0.663 m` | `recovery_ok=4/4`、`t=18.05–27.55s` |
| `blue` | 外漂 `(-0.25, +0.20)` | **`4/4`** | **`4/4` (`MISSION_C_LOOP_PASS`)** | **`0.600 m`** | `0.589 / 0.622 / 0.656 / 0.534 m` | `recovery_ok=4/4`、`t=20.55–32.50s` |
| `red` | 内漂 `(-0.25, +0.20)` | **`4/4`** | **`3/4`** | **`0.715 m`** | `0.931 / 0.715 / 0.553 / 0.661 m` | `ep=0`（`0.931 m`, `5.87 N·s` 大冲量）击退贴墙倾倒 `70.8°` 触发 `RECOVERY_FAILED` |
| `red` | 外漂 `(+0.25, -0.20)` | **`4/4`** | **`3/4`** | **`0.604 m`** | `0.591 / 0.628 / 0.660 / 0.540 m` | `ep=3`（`0.540 m`, `129.7°` 翻滚）`RECOVER` 超时触发 `RECOVERY_FAILED` |
| **合计** | **双向 16 局** | **`16/16 (100%)`** | **`14/16 (87.5%)`** | **`0.654 m`** | 全部 `>= 0.534 m`、`side_ratio >= 0.9948` | `plate_hit = 0/16` |

### 8.3 全量零回归终验（16 / 16 PASS）
- **Task C 4 仰角无噪声全闭环（`8/8 MISSION_C_LOOP_PASS`）**：
  - `blue`：`37°` `0.582 m` (`20.25s`) / `40°` `0.575 m` (`25.30s`) / `42°` `0.690 m` (`34.15s`) / `45°` `0.651 m` (`17.60s`)
  - `red`：`37°` `0.707 m` (`22.55s`) / `40°` `0.577 m` (`26.30s`) / `42°` `0.883 m` (`32.65s`) / `45°` `0.656 m` (`17.25s`)
- **Task C 慢速高抛演示（`4/4 MISSION_C_LOOP_PASS`）**：
  - `blue`：`5.0 m/s @ 42°` `1.699 m` (`23.80s`) / `10.0 m/s @ 42°` `1.161 m` (`29.05s`)
  - `red`：`5.0 m/s @ 42°` `1.772 m` (`23.35s`) / `10.0 m/s @ 42°` `1.161 m` (`27.10s`)
- **Task C 无头 Replay 冒烟（`2/2 REPLAY_DEMO_C_PASS`）**：
  - `blue`：`COMPLETE` (`31.05s`)、`dart_plate_dist = 0.847 m`、`return_err = 0.0011 m`
  - `red`：`COMPLETE` (`30.25s`)、`dart_plate_dist = 0.795 m`、`return_err = 0.0010 m`
- **Task B 零回归复核（`2/2 MISSION_B_LOOP_PASS`，`--max-speed 6.0 --max-accel 5.0`）**：
  - `blue`：`COMPLETE` (`15.20s`)、`strike_valid=True`、`recovery_ok=True`、`return_err = 0.001 m`、`peak_contact = 56.03 N`
  - `red`：`COMPLETE` (`15.60s`)、`strike_valid=True`、`recovery_ok=True`、`return_err = 0.001 m`、`peak_contact = 69.37 N`

## 14. Task C Plan C-C 真 Sim2Real 重构（同向追击真实物理轻刮侧碰 + 生存红线 + 自动导演相机）全量终验（2026-12-07）

- **执行时间**：2026-12-07（对应 ADR-012，`downwash_wake_enabled: false`、100% 真实 PhysX 实体刚体碰撞）
- **改动文件**：`Sim/config/missions/c_intercept.yaml`、`Sim/airplan_sim/config/{schema,loader}.py`、`Sim/airplan_sim/envs/{scene_builder,c_backend,isaac_factory}.py`、`Sim/airplan_sim/velocity_env.py`、`Sim/airplan_sim/mission/{c_ballistics,c_intercept,c_controller,dart_intercept_guidance}.py`、`Sim/airplan_sim/eval/replay_session.py`、`Sim/scripts/missions/run_mission_replay.py`、`Sim/tests/unit/mission/test_task_c_plan_ca.py`
- **使用模型**：Task C 使用 `Sim/runs/ppo_c_vec_v1/final_model.zip`，Task B 使用 `Sim/runs/ppo_b_vec_v5/final_model.zip`

### 14.1 全量纯 CPU 单元测试与 Replay 脚本编译检查
- **命令**：
  ```bash
  cd /home/cocla009/workspace/airplan_RL/Sim && \
  PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. \
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q && \
  /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m py_compile scripts/missions/run_mission_replay.py
  ```
- **结果**：**`177 passed in 4.74s`**（含 `test_import_boundaries.py`、`py_compile` 退出码 `0`）
- **新增 4 项单测**（`Sim/tests/unit/mission/test_task_c_plan_ca.py`）：
  - `test_sim2real_survivability_redlines_reject_violent_impacts_and_allow_wake_deflection`
  - `test_c_controller_aborts_immediately_when_knocked_out_of_arena_bounds`
  - `test_co_directional_pursuit_commands_forward_along_track_and_gentle_flank_alignment`
  - `test_ballistic_prediction_clamps_extreme_outlier_velocity_without_overflow`

### 14.2 Task C 极限 Sim2Real 双向 VIO 漂移压测（`42°` 高抛，16 局全闭环，100% 真实物理碰撞）
- **压测条件**：40 ms FIFO 延迟 + `0.04 m @ 5 m` 二次测距噪声 + `8%` 丢帧 + 双向恒定 VIO 漂移 `(+0.25, -0.20, 0) m` / `(-0.25, +0.20, 0) m` × 蓝/红 × `seed 0..3`，`downwash_wake_enabled: false`，严格 `plate_margin_m = 0.50 m` + 实体生存红线（`impulse <= 1.5 N·s`, `rel_speed <= 12.2 m/s`, `omega <= 55 rad/s`）+ 出界判废。
- **核心飞跃（对比 Plan C-B 第 8.2 节）**：
  - 端到端 `TASK_COMPLETE`：**`14/16 (87.5%)` → `16/16 (100.0%)`**（零 `RECOVERY_FAILED`、零出界、零作弊！）
  - 拦截方式：**`16/16 (100.0%)` 真实 PhysX 实体轻刮碰撞（`is_wake_deflection = False`）**
  - 碰撞冲量与角速度：冲量从 `5.87 N·s` 骤降至 **`0.216–0.389 N·s`**（降低 **15–27 倍**）；撞后角速度从 `98 rad/s` 降至 **`21.8–36.8 rad/s`**
  - 真实拦偏距：均值从 `0.654 m` 提升至 **`1.139 m`**（全部 `0.766–1.431 m`，超红线 `0.50 m` 逾 2 倍）；全闭环完赛时间 **`17.10–19.00 s`**

| 阵营 | VIO 漂移方向 | 真实碰撞拦偏 | `TASK_COMPLETE` | 均值靶距 | 逐局 `min_plate_dist` (`seed 0..3`) | 冲量 / 撞后角速度范围 |
| --- | --- | --- | --- | --- | --- | --- |
| `blue` | 内漂 `(+0.25, -0.20)` | **`4/4`** | **`4/4` (`MISSION_C_LOOP_PASS`)** | **`1.192 m`** | `1.431 / 1.278 / 0.766 / 1.294 m` | `0.216–0.362 N·s` / `21.8–28.9 rad/s` |
| `blue` | 外漂 `(-0.25, +0.20)` | **`4/4`** | **`4/4` (`MISSION_C_LOOP_PASS`)** | **`1.080 m`** | `1.184 / 1.173 / 0.878 / 1.087 m` | `0.228–0.389 N·s` / `29.3–36.8 rad/s` |
| `red` | 内漂 `(-0.25, +0.20)` | **`4/4`** | **`4/4` (`MISSION_C_LOOP_PASS`)** | **`1.194 m`** | `1.425 / 1.285 / 0.772 / 1.294 m` | `0.216–0.362 N·s` / `21.8–28.9 rad/s` |
| `red` | 外漂 `(+0.25, -0.20)` | **`4/4`** | **`4/4` (`MISSION_C_LOOP_PASS`)** | **`1.089 m`** | `1.248 / 1.136 / 0.878 / 1.094 m` | `0.225–0.378 N·s` / `28.8–35.4 rad/s` |
| **合计** | **双向 16 局** | **`16/16 (100%)`** | **`16/16 (100%)`** | **`1.139 m`** | 全部 `>= 0.766 m`、100% 真实实体接触 | **`plate_hit = 0/16`、`recovery_ok = 16/16`** |

### 14.3 全量零回归终验（16 / 16 PASS）
- **Task C 4 仰角无噪声全闭环（`8/8 MISSION_C_LOOP_PASS`，100% 真实侧翼轻刮 `n_y = 0.991–0.993`、`imp = 0.158–0.288 N·s`、`omega = 24.4–34.0 rad/s`）**：
  - `blue`：`37°` `0.984 m` (`17.30s`) / `40°` `1.206 m` (`17.85s`) / `42°` `1.054 m` (`17.30s`) / `45°` `1.211 m` (`18.50s`)
  - `red`：`37°` `0.989 m` (`17.40s`) / `40°` `1.205 m` (`17.85s`) / `42°` `1.057 m` (`17.25s`) / `45°` `1.216 m` (`18.25s`)
- **Task C 慢速高抛演示（`4/4 MISSION_C_LOOP_PASS`，100% 真实实体碰撞）**：
  - `blue`：`5.0 m/s @ 42°` `3.357 m` (`22.05s`, `side_ratio=0.9999`, `imp=0.243 N·s`, `omega=17.5 rad/s`) / `10.0 m/s @ 42°` `1.282 m` (`19.50s`, `imp=0.173 N·s`, `omega=10.4 rad/s`)
  - `red`：`5.0 m/s @ 42°` `3.356 m` (`21.00s`, `side_ratio=0.9999`, `imp=0.244 N·s`, `omega=18.1 rad/s`) / `10.0 m/s @ 42°` `1.232 m` (`19.25s`, `imp=0.223 N·s`, `omega=9.7 rad/s`)
- **Task C 无头 Replay 冒烟（`2/2 REPLAY_DEMO_C_PASS`）**：
  - `blue`：`COMPLETE`、`return_err = 0.0010 m`
  - `red`：`COMPLETE`、`return_err = 0.0010 m`
- **Task B 零回归复核（`2/2 MISSION_B_LOOP_PASS`，`ppo_b_vec_v5`）**：
  - `blue`：`COMPLETE` (`15.20s`)、`strike_valid=True`、`recovery_ok=True`、`return_err = 0.001 m`、`peak_contact = 59.81 N`
  - `red`：`COMPLETE` (`15.35s`)、`strike_valid=True`、`recovery_ok=True`、`return_err = 0.001 m`、`peak_contact = 65.29 N`

## 21. Task C Plan C-D（真实机载 TideSense VIO 深度相机纯 2D Bearing-Only + `B=50 mm` 双目 + 锁眼倒飞侧切）全量终验（2026-12-08）

### 21.1 纯 CPU 全量单元测试与脚本编译校验
```bash
cd /home/cocla009/workspace/airplan_RL/Sim && \
PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. \
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q && \
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m py_compile scripts/missions/run_mission_replay.py scripts/missions/run_mission_c_loop.py
```
- **结果**：**`181 passed in 5.03s`**（含 `test_import_boundaries.py`、`test_action.py`、更新后的 `test_propulsion_recovery.py` 含 `r22 >= 0.72` 及 `min_coll_frac=0.20` 回撤校验、以及 4 项新增 Plan C-D 单测：TideSense 纯 2D Bearing-Only + `B=50 mm` 双目零速度泄漏 EKF、中央大符 AABB 遮挡与 `>= 2.5 px` 剪影门控、锁眼倒飞侧切 `Y_body` 抵消与蓝红对称性、慢放 `10.0 m/s @ 42°` 不误锁地球重力校验）；`py_compile` 返回 `0`。

### 21.2 Task C 极限 Sim2Real 双向 16 局全闭环压测（TideSense 真实光学 + 双目噪声 + 45 ms 延迟 + 8% 丢帧 + 双向 VIO 漂移）
- **压测条件**：`c_intercept.yaml`（`sensor_mode: tidesense_bearing_stereo`，`90°×62° / +5°`，`640×400`，`B=50 mm`，`stereo_max_range_m=5.5 m`，`1.2 px` 像素噪声 + `0.5 px` 视差噪声 + `45 ms` 延迟 + `8%` 丢帧，`downwash_wake_enabled: false`）+ `ppo_c_vec_v1` + 蓝/红 × 内漂/外漂 `(±0.25, ∓0.20, 0) m` × `seed 0..3`（16 局）：
  - **真实物理接触率**：**`16 / 16 (100.0%)`**（全员 `is_wake_deflection: False`，**0 局 `STRIKE_INVALID`**）；
  - **碰撞生存硬红线**：`rel_speed = 9.88–11.27 m/s << 12.20 m/s`、`impulse = 0.18–0.47 N·s << 1.50 N·s`、`omega = 25.7–51.6 rad/s < 55.0 rad/s`、`side_ratio = 0.66–0.85 >> 0.50`；
  - **基地零命中保护率**：**`16 / 16 (100.0%)`**（`min_plate_dist = 0.72–1.65 m >> 0.50 m`，**0 局 `plate_hit`**）；
  - **端到端完赛率（`TASK_COMPLETE`）**：**`15 / 16 (93.75%)`**（红方 **`8/8 = 100%`**、蓝方内漂 **`4/4 = 100%`**、蓝方外漂 **`3/4`**；唯一未完赛局 `blue OUTWARD ep=1` 已实撞拦偏至 `1.193 m`，撞后于 `t = 7.90 s` 轻触后墙 `x = +14.20 m` 触发出界中止）。

### 21.3 全量无噪声与跨任务零回归（`16 / 16 = 100.0% PASS`）
1. **Task C 4 仰角无噪声闭环（蓝/红 × `37° / 40° / 42° / 45°`，`ppo_c_vec_v1`）**：
   - **结果**：**`8 / 8 (100.0%) MISSION_C_LOOP_PASS`**（全员 `TASK_COMPLETE`、100% 真实物理侧翼轻刮，`blue`: `37° 1.066 m` / `40° 1.052 m` / `42° 1.149 m` / `45° 1.169 m`；`red`: `37° 1.076 m` / `40° 1.050 m` / `42° 1.156 m` / `45° 1.173 m`；修复 `10 m/s` 慢放后复抽 `blue 42° = 1.149 m`、`red 45° = 1.173 m` 逐位一致零回归）。
2. **Task C 慢放高抛演示（蓝/红 × `5.0 / 10.0 m/s @ 42°`，`ppo_c_vec_v1`）**：
   ```bash
   for spd in 5.0 10.0; do
     for team in blue red; do
       /home/cocla009/miniconda3/envs/airplan_SIM/bin/python \
         /home/cocla009/workspace/airplan_RL/Sim/scripts/missions/run_mission_c_loop.py \
         --visualizer none --team "$team" --dart-speed "$spd" --dart-angle 42.0 \
         --model /home/cocla009/workspace/airplan_RL/Sim/runs/ppo_c_vec_v1/final_model.zip \
         --episodes 1 --require-pass
     done
   done
   ```
   - **结果**：**`4 / 4 (100.0%) MISSION_C_LOOP_PASS`**：
     - `blue 5.0 m/s`：`t=21.55s`，`min_plate_dist = 1.809 m`，`rel_speed = 4.40 m/s`，`impulse = 0.138 N·s`，`side_ratio = 1.000`，`omega = 19.4 rad/s`；
     - `red  5.0 m/s`：`t=21.00s`，`min_plate_dist = 2.011 m`，`rel_speed = 4.40 m/s`，`impulse = 0.165 N·s`，`side_ratio = 1.000`，`omega = 22.1 rad/s`；
     - `blue 10.0 m/s`：`t=19.30s`，`min_plate_dist = 1.232 m`，`rel_speed = 6.07 m/s`，`impulse = 0.153 N·s`，`side_ratio = 0.711`，`omega = 30.1 rad/s`；
     - `red  10.0 m/s`：`t=18.55s`，`min_plate_dist = 1.232 m`，`rel_speed = 6.07 m/s`，`impulse = 0.151 N·s`，`side_ratio = 0.711`，`omega = 30.3 rad/s`。
3. **Task C 无头 Replay 冒烟（蓝/红，`42°`，`ppo_c_vec_v1`）**：
   - **结果**：**`2 / 2 (100.0%) REPLAY_DEMO_C_PASS`**（`blue`: `16.75 s`，`dart_plate_dist = 1.268 m`，`return_err = 0.0010 m`；`red`: `16.55 s`，`dart_plate_dist = 1.282 m`，`return_err = 0.0010 m`）。
4. **Task B 零回归复核（蓝/红，`ppo_b_vec_v5`）**：
   - **结果**：**`2 / 2 (100.0%) MISSION_B_LOOP_PASS`**（`blue`: `15.45 s`，`normal_speed = 3.16 m/s`，`incidence = 1.73°`，`return_err = 0.001 m`；`red`: `15.35 s`，`normal_speed = 3.16 m/s`，`incidence = 1.73°`，`return_err = 0.001 m`）。


## 附录：实机开发期间运行的仿真回归

保留原执行命令和原节号。标准测试命令也见 [仿真交接](HANDOFF.md)。

### 原第 6. SR01 串口 YAML 加载与构建基线（2026-12-07）

- 在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q`，结果为 `169 passed in 4.44s`。

### 原第 7. SR02 消息头与时间状态（2026-12-07）

- 在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q`，结果为 `173 passed in 14.77s`。

### 原第 10. SR03 C++ 外参读取与变换验证（2026-12-07）

- 在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q`，当前工作区结果为 `170 passed, 3 failed in 4.05s`。失败均位于 `tests/unit/mission/test_task_c_plan_ca.py`，本次变更范围为实机 C++ 外参接口。单独运行同一环境下的 `tests/unit/test_import_boundaries.py -q` 得到 `1 passed`。

### 原第 11. SR03 Eigen 外参换算回归（2026-12-07）

- 在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，结果为 `169 passed, 4 failed in 4.19s`。失败均在当前工作区的 `tests/unit/mission/test_task_c_plan_ca.py`，Eigen 改动仅涉及实机 C++。单独运行同环境下的 `tests/unit/test_import_boundaries.py -q` 得到 `1 passed in 0.18s`。

### 原第 13. SR03 外参四元数顺序统一验证（2026-12-07）

在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，当前工作区结果为 `176 passed in 4.78s`。

### 原第 15. SR04 运动和飞控反馈类型验证（2026-12-07）

在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，结果为 `175 passed, 2 failed in 5.29s`。失败位于当前工作区的 `tests/unit/mission/test_task_c_plan_ca.py`，本次代码改动仅涉及 C++ 数据契约与测试。单独运行 `tests/unit/test_import_boundaries.py -q` 得到 `1 passed in 0.21s`。

### 原第 16. SR05 视觉、深度与测距类型验证（2026-12-07）

在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，结果为 `174 passed, 3 failed in 5.31s`，失败分别出现在 `test_config_loader.py` 和 `test_task_c_plan_ca.py`。单独运行同环境下的 `tests/unit/test_import_boundaries.py -q` 得到 `1 passed in 0.16s`。

### 原第 17. SR06 数据源接口和合成发布验证（2026-12-08）

在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，当前工作区结果为 `171 passed, 6 failed in 4.50s`，失败位于 `test_config_loader.py` 和 `test_task_c_plan_ca.py`。本次代码改动在实机 C++ 接口和测试。单独运行同环境下的 `tests/unit/test_import_boundaries.py -q` 得到 `1 passed in 0.17s`。

### 原第 18. SR06 数据源教学样例回归（2026-12-08）

在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，结果为 `171 passed, 6 failed in 5.38s`，失败项与第 17 节相同。单独运行 `tests/unit/test_import_boundaries.py -q` 得到 `1 passed in 0.21s`。

### 原第 19. SR07 状态估计回调和位姿时效验证（2026-12-08）

在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，结果为 `180 passed in 4.72s`。

### 原第 20. SR07 单路测距观察模块验证（2026-12-08）

在 `Sim/` 运行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，结果为 `179 passed, 1 failed in 4.92s`。失败项位于仿真 `test_propulsion_recovery.py`。单独运行同环境下的 `tests/unit/test_import_boundaries.py -q` 得到 `1 passed in 0.18s`。
- 在 `Sim/` 下执行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，以 `0` 退出，结果为 `181 passed in 5.43s`。

### 原第 22. SR08 规划与控制共享类型验证（2026-12-08）

- 在 `Sim/` 下执行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，以 `0` 退出，结果为 `181 passed in 5.52s`。
- 在 `Sim/` 重跑本节的全量单测命令，退出码为 `0`，结果为 `181 passed in 4.51s`。

### 原第 23. SR09 来源与模块配置绑定验证（2026-12-08）

- 在 `Sim/` 下执行 `env PYTHONPATH=/home/cocla009/miniconda3/envs/aireplan_RL/lib/python3.12/site-packages:. /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m pytest tests/unit -q --tb=no`，退出码为 `0`，结果为 `181 passed in 4.80s`。

### 原第 24. SR10 合成位姿一对多分发（2026-12-08）

- 在 `Sim/` 重跑第 23 节的全量单测命令，退出码为 `1`，结果为 `170 passed, 11 failed in 4.33s`。失败分布为 `tests/unit/envs/test_config_loader.py` 一项和 `tests/unit/mission/test_task_c_plan_ca.py` 十项。本次改动在 C++ 和文档中。使用相同 Python 环境单独运行 `-m pytest tests/unit/test_import_boundaries.py -q`，以 `0` 退出，结果为 `1 passed in 0.18s`。
- 在 `Sim/` 重跑上述全量和导入边界命令。全量单测 `170 passed, 11 failed in 4.37s`，失败集合与上次一致。导入边界单测 `1 passed in 0.20s`。
- 在 `Sim/` 重跑第 23 节的全量单测命令，退出码为 `0`，结果为 `184 passed in 5.42s`。
- 在 `Sim/` 重跑第 23 节的全量单测命令，退出码为 `0`，结果为 `184 passed in 3.90s`。

### 原第 25. 独立 Runtime 教学程序（2026-12-09）

- 在 `Sim/` 重跑第 23 节的全量单测命令，以 `0` 退出，结果为 `184 passed in 4.06s`。
- 重新运行仿真全量单测，以 `0` 退出，结果为 `184 passed in 3.73s`。

### 原第 26. SR11 位姿录制、回放和诊断（2026-12-09）

- 在 `Sim/` 重跑第 23 节的全量单测命令，以 `0` 退出，结果为 `184 passed in 4.10s`。
- 重跑仿真全量单测，以 `0` 退出，结果为 `184 passed in 4.10s`。
- 重跑仿真全量单测，以 `0` 退出，结果为 `184 passed in 5.33s`。

### 原第 27. SR11 内存多流回放（2026-12-10）

- 重跑仿真全量单测，以 `0` 退出，结果为 `184 passed in 3.94s`。

### 原第 28. SR11 多流持久化与诊断导出（2026-12-10）

- 重跑仿真全量单测，以 `0` 退出，结果为 `184 passed in 3.99s`。

### 原第 29. SR12a ArduCopter MAVLink 飞控数据源（2026-12-10）

- 重跑仿真全量单测，以 `0` 退出，结果为 `184 passed in 4.01s`。
