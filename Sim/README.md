# 无人机仿真

> 交接给下一个 AI agent：请优先阅读仓库根目录 `../AGENTS.md` 与 `../project/agent/HANDOFF.md`（本目录下的 `Sim/HANDOFF.md` 仅为 2026-12-04 之前历史归档）。当前 Task A / B / C 均已完成全闭环与 20/20 PhysX 终验，正式 B/C 统一使用 `contact_surface=model`。

## 脚本目录

| 目录 | 用途 |
| --- | --- |
| `scripts/build/` | 构建机体、场地和任务场景，转换 CAD 资产。 |
| `scripts/demos/` | 查看机体和场地，运行定高飞行、测距、深度和绕障演示。 |
| `scripts/missions/` | 运行完整的 B/C 任务回合。 |
| `scripts/checks/` | 校验场地、装配和任务基线。 |
| `scripts/training/` | 启动 PPO 训练。 |

## micro150 机体资产

`assets/micro150/micro150.urdf` 由小机机 V2.0 的 15 个装配 STL 生成。生成时保留零件的相对位置，将 CAD 的毫米坐标转换为前、左、上（FLU）的米制坐标。机身原点在四个电机轴的平面中心、机架碳板中面。摄像头所在侧定为机头。采用原始装配朝向，旋翼在碳板下方，香橙派算力板在上方。

`micro150.usdc` 由 URDF 转换得到，包含一个自由运动的刚体和四个旋翼安装参考系。可视网格保留 CAD 装配，碰撞采用包住整机的凸包。机体外廓约为 98.3 × 98.3 × 49.8 mm。整机质量采用给定的 0.150 kg，质心暂设在机身原点，惯量暂按同尺寸均匀长方体估算。电池、接收机、灯具和 VIO 的实际安装位置需另行量测，以便更新质心和惯量。前摄和 CAD 光流计的安装参考系保留在原零件表面，实际下视相机的位置及光轴待标定。

CAD 中四个旋翼轴在机身水平面上的坐标为 `(±26, ±26) mm`，相邻轴距约 52 mm。若 65 mm 桨盘处于同一高度，相邻桨盘将重叠约 13 mm。当前资产使用 CAD 中的电机网格和旋翼作用点。实际桨径、旋向和机架版本需在推进标定前核对。

如需重新生成 URDF、网格及 USD，需要自行提供 15 个装配 STL，并用 `--source` 指定它们所在的目录。脚本使用 `airplan_SIM` 环境中的 `trimesh` 和独立 URDF 转换器。

```bash
conda activate airplan_SIM
cd Sim
python -m scripts.build.build_micro150 --source /path/to/小机机V2.0
```

### 三维查看

在本机桌面打开 USD 的可视网格，旋转和缩放检查机体装配。

```bash
cd Sim
python -m scripts.demos.view_airframe --usd assets/micro150/micro150.usdc
```

## RMUC 场地仿真

`assets/scenes/micro150_rmuc2027_field.usda` 直接引用同源重构的官方 RMUC2027 V1 场地外观 USD（`assets/map/rmuc2027/rmuc2027_scene.usdc`，无 `rotateY(-90)` 旋转补偿）与同源全量静态碰撞 USD（`assets/map/rmuc2027/rmuc2027_collision.usdc`，含 131 空间网格瓦片、56,882 官方碰撞几何、2 块凹凸高度场及红/蓝两侧 dock 共 16 个碰撞盒），并附有提取坐标文件 `assets/map/rmuc2027/map_metadata.json`。飞机默认置于蓝方 positive dock `slot_4` `(1.03237595, 1.1366742, 1.78575)`、yaw=45°（亦可通过 `--team red` 切换至红方 negative dock `slot_1` `(-1.03237595, -1.1366742, 1.78575)`、yaw=-135°），机体碰撞外壳底部距 slot 碰撞面 1 mm。可直接在 Isaac Sim 打开这个 USD，本机的查看器也默认打开整个场景。

重新构建地图资产或验证对齐，可运行：

```bash
cd Sim
python scripts/build/build_rmuc2027_map.py
python scripts/checks/verify_rmuc2027_map.py --visualizer none --device cpu
```

```bash
conda activate airplan_SIM
cd Sim
python -m scripts.demos.view_airframe
```

查看器默认显示场地全景。按住左键拖动可围绕当前焦点旋转，滚轮在限定距离内缩放。全景下按住右键拖动可在场地范围内平移焦点。按 `1` 回到全景，按 `2` 锁定飞机近景，按 `R` 重置当前视角。也可以加 `--camera Drone` 直接打开近景。单独打开机体 USD 时可旋转到机身下方检查装配。

### 定高速度控制

`airplan_sim/velocity_env.py` 提供 `reset()` 和 `step(vx, vy)`。`reset()` 从查看器所用的场景 USD 读取平台位姿，把飞机重置为静止，电机转速归零。`set_target_height()` 设置机身原点的世界系目标高度，默认保持初始高度。`step()` 接收机体前向和左向速度，单位为 m/s，合速度限为 1.0 m/s。每条指令运行 10 个 PhysX 物理步，并返回仿真时间、世界系位置、速度及姿态。入口的物理步长为 0.005 s，每条指令运行 0.05 s。

速度控制器根据实际速度和高度求出推力与姿态需求，再分配给四个旋翼。旋翼模型计算合力与力矩，由 PhysX 更新机体状态。入口使用 `config/micro150_sim_propulsion.yaml` 中的仿真参数。实机推进标定仍记录在 `config/micro150.yaml`。

```bash
conda activate airplan_SIM
cd Sim
python -m scripts.demos.run_micro150_scene --visualizer none
```

在 `Sim/` 中也可以直接运行 `python scripts/demos/run_micro150_scene.py --visualizer none`。

程序从平台起步，先用 3 秒垂直升高约 0.50 m，再执行 2 秒前向 0.5 m/s 和 2 秒零速度指令，并输出仿真状态。

### 前向测距与刹停

`step()` 返回的 `forward_range` 是理想化的单点测距。射线以机体上的前摄安装点为起点，方向沿机头的水平投影，最大量程为 3.0 m。PhysX 从场景碰撞体中取最近的命中并跳过机体自身。采样与 `FlightState.time_s` 对齐。自行创建 `SimulationContext` 时，通过 `SimulationCfg(enable_scene_query_support=True)` 启用测距。

- `valid=True` 且 `distance_m` 有值，表示量程内的最近障碍距离。
- `valid=True` 且 `distance_m=None`，表示量程内无回波，终端显示 `clear`。
- `valid=False` 表示读数不可用，终端显示 `invalid`。

从 `Sim/` 运行以下两种工况。挡板仅加入当前运行的场景。两种工况都执行同一规则，从 0.50 m/s 前飞开始，前向距离不超过 0.40 m 或读数失效时发送零速度指令并保持。

```bash
python scripts/demos/run_micro150_scene.py --visualizer none --range-demo wall
python scripts/demos/run_micro150_scene.py --visualizer none --range-demo clear
```

### 前视深度转扇区

`airplan_sim/depth_sectors.py` 可独立运行。用 `project_depth()` 把校正图的光轴深度（米）投影到机头航向对齐的水平系 `B_h`，坐标顺序为前、左、上。输入还包括相机光学系到机身的外参，以及帧采集时的机身到世界系旋转。零值、负值及非有限值视为缺测。

`summarize_sectors()` 使用调用方提供的双目共同视场角边界和相对机身的高度边界。输出三个长度为 24 的数组。编号为 `高度带 × 12 + 方向`，从低带到高带，每带从最右到最左。距离是水平距离，最大保留 3 m。

- `distance_m` 是当前扇区内有邻域支持的点的保守 10% 近分位距离。
- `valid` 指示当前扇区是否有测量证据。未知扇区距离填 0，必须配合该标记读取。
- `nearest_m` 保留扇区内有邻域支持的最近点距离，用于后续近障保护。

当前原型用图像四邻域内相距不超过 5 cm 的点提供支持，供合成帧验证。以下角度、内参和高度带均为合成示例。实机取值由双目标定和机体扫掠体确定。在 `Sim/` 运行即可看左、中、右挡板的输出。

```bash
python - <<'PY'
import numpy as np
from airplan_sim.depth_sectors import CameraIntrinsics, project_depth, summarize_sectors

intrinsics = CameraIntrinsics(121, 81, 100, 100, 60, 40)
camera_to_body = np.eye(4)
camera_to_body[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
azimuth_edges = np.deg2rad(np.linspace(-30, 30, 13))
height_edges = [-0.2, 0.0, 0.2]

for label, column in [('left', 12), ('center', 57), ('right', 108)]:
    depth = np.zeros((81, 121))
    depth[43:46, column - 1:column + 2] = 1.0
    points = project_depth(depth, intrinsics, camera_to_body, np.eye(3))
    obs = summarize_sectors(points, azimuth_edges, height_edges)
    indices = np.flatnonzero(obs.valid)
    print(label, 'valid bins:', indices.tolist(), 'distances (m):', obs.distance_m[indices].round(3))
PY
```

### Isaac 前视深度闭环

在 `Sim/` 中运行下列命令。飞机从高地平台升高 0.50 m 后，程序在相机前放置一块近面距光心约 1.00 m 的挡板。检查初始中心深度，再用定高速度接口向前飞 1 秒，检查新帧序号、约 0.05 s 的采集间隔、中心深度及扇区距离。通过后输出 `DEPTH_DEMO_PASS`。

```bash
python scripts/demos/run_micro150_scene.py --visualizer none --depth-demo
```

`config/micro150_front_depth.yaml` 定义前视深度相机。默认分辨率为 320×200，水平视场为 60°，近远裁剪距离为 0.03–3.0 m。修改 YAML 后重新启动即可生效。也可以在命令末尾加 `--depth-config config/自定义.yaml` 载入一份调试配置。

安装点由 `mount_prim` 指定。平移偏移以米为单位，姿态偏移采用 `[x, y, z, w]` 四元数，两者都相对安装点的前、左、上坐标系。焦距由水平视场推导，水平扇区边界随视场更新。调整 `sector_height_edges_m` 可改变相对机身的两个高度带。

相机输出 `distance_to_image_plane`，以米为单位，和采集时的机身姿态一起送入扇区转换模块。开启深度后，每次 `step()` 返回的 `depth_frame` 带有帧号、仿真采集时间、轴向深度图、内参和扇区观测。相机每个控制步采集一帧，当前仿真采样频率为 20 Hz。首次开启 RTX 渲染时，Kit 可能自动下载渲染扩展和着色器缓存。

### 低速绕障基线

`airplan_sim/sector_avoidance.py` 从前视深度扇区和前 ToF 选择直行、左前方、右前方或零速度。它检查候选方向的两个高度带，只在扇区有充分观测且最近点距离超过 1.10 m 时推进。前向速度为 0.25 m/s，绕行时叠加 0.10 m/s 的横向速度。前 ToF 距离不超过 0.40 m 或读数无效时发出零速度指令。

从 `Sim/` 运行两种镜像工况。`left` 和 `right` 表示挡板位置。较远的背景墙为可通行方向提供有效深度回波。仿真脚本用几何核对机体通过挡板及其保守净距，并检查 PhysX 接触力。选对方向、完全通过、净距下界至少为 0.10 m 且绕行阶段无接触时，输出 `AVOIDANCE_DEMO_PASS`。

```bash
python scripts/demos/run_micro150_scene.py --visualizer none --avoidance-demo left
python scripts/demos/run_micro150_scene.py --visualizer none --avoidance-demo right
```

### 任务 B 识别-打击-返航闭环

任务 B 使用 `config/missions/b_strike.yaml`。观察航点、目标板身份/法向、撞击速度与入射角、返航验收区均由该配置定义；`Sim/config/missions/c_intercept.yaml` 是后续 C 任务配置。完整闭环命令：

```bash
conda run -n airplan_SIM python scripts/missions/run_mission_b_loop.py --visualizer none
```

脚本按 `OUTBOUND → OBSERVE → STRIKE → RECOVER → RETURN → LAND → COMPLETE` 运行，使用 `Sim/airplan_sim/training/scripted_b.py` 的规则策略作为装配/状态机基线，并打印阶段、杆尖撞击速度/入射角、RECOVER 接触峰值和返航误差。通过条件包括有效撞击和返航，最后输出 `MISSION_B_LOOP_PASS`。

B 的正式配置为 `contact_surface=model`，使用模型碰撞/真实保护结构；`probe` 只保留为显式诊断，不进入默认配置。此前 B 的 probe 诊断结果（杆尖 2.099 m/s、返航 0.17 m）不是裸模型/实机结论；裸模型在 2.1 m/s 的翻转属于撞击姿态/接触点问题，由策略学习。详见任务系统设计文档 5.2.1/5.2.2。

单独验证几何撞击与速度包线：

```bash
conda run -n airplan_SIM python scripts/checks/run_mission_b_strike.py --visualizer none
```

### 任务 C 飞镖拦截（WIP）

C 场景由 `config/missions/c_intercept.yaml` 定义。无干预校准验证飞镖按标称线命中被保护板：

```bash
conda run -n airplan_SIM python scripts/checks/run_mission_c_calibration.py --visualizer none
```

完整 C 闭环入口：

```bash
conda run -n airplan_SIM python scripts/missions/run_mission_c_loop.py --visualizer none
```

当前状态：C 场景、飞镖刚体、`sim_vision` 前视 FOV/距离门控代理、C 状态机、奖励、脚本策略与 C 安全门控已落地；校准通过（5 m/s 基线，10.15 s 命中）。C 的正式默认接触面是 `contact_surface=model`（模型碰撞/真实保护结构）；`probe_forward_m/probe_cross_m` 只在 `contact_surface=probe` 时作为诊断接口，不能替代真实硬件。0.30 m probe 曾得到真实 `DART_CONTACT`/`DART_DEFLECTED`，但接触在杆边缘导致 yaw/掉高、RECOVER 失败；0.40 m 侧向偏移产生接触但速度迎头。根因按“撞击姿态/接触点/时机”处理，不直接归因硬件强度。C 尚未完成；下一步用策略/RL 学习接近姿态、接触点和恢复；Gymnasium 适配器 `airplan_sim/envs/gym_env.py`、训练入口 `scripts/training/train_ppo.py` 和 `config/training/ppo_c.yaml` 已落地。本地已安装 `stable-baselines3 2.9.2` 并完成短 PPO 冒烟，但正式训练在云端 4090 执行。5 m/s/6 m/s 包线是仿真基线，10 m/s 实镖与真实保护结构需实测；详见任务系统设计文档 5.3.1/5.2.2。

### 交互式 Replay 与 2D 地图选点可视化

`scripts/missions/run_mission_replay.py` 提供 A / B / C 三任务的 20 Hz 交互式 Replay 与 HUD（支持 `omni.ui` 控件 + 2D 静态栅格地图点击 + 键盘快捷键）：

```bash
cd Sim
# 生成 / 更新 2D 静态可通行栅格（写入 assets/map/rmuc2027/nav_grid_2d.npz）
conda run -n airplan_SIM python scripts/build/build_nav_grid_2d.py

# Task A（推荐无地图纯 PPO 模式，无需全局先验图/重定位，仅靠前视深度相机 4 m/s 绕大符直飞）：
conda run -n airplan_SIM python scripts/missions/run_mission_replay.py --task A --visualizer kit --device cpu --model runs/ppo_a_vec_v6/final_model.zip --no-use-astar

# Task A（可选：开启静态 2D A* 粗引导 + PPO 局部控制）：
conda run -n airplan_SIM python scripts/missions/run_mission_replay.py --task A --visualizer kit --device cpu --model runs/ppo_a_vec_v6/final_model.zip

# Task B：dock READY 待机 -> 按 G 或点击 [Start Task B] 启动出征-识别-撞击-返航，实时显示 3D/水平/前向/法向速度与入射角
conda run -n airplan_SIM python scripts/missions/run_mission_replay.py --task B --visualizer kit --device cpu

# Task C：无人机已在 SEARCH 点悬停待机 -> 按 F 或点击 [Launch Dart] 触发飞镖发射并观察拦截全过程
conda run -n airplan_SIM python scripts/missions/run_mission_replay.py --task C --visualizer kit --device cpu --dart-speed 5.0
```

无窗口自动化验收可追加 `--visualizer none --scripted-demo`。常用热键：`G`（启动 Task B）、`F`（发射 Task C 飞镖）、`Space`（暂停/继续）、`R`（重置）、`[` / `]`（目标高度 ±0.1 m）、`1` / `2` / `3` / `4`（尾随 / 俯视 / 全景或靶板 / 机载第一视角 FPV，配合 `Follow` 开关实时跟随）。

### 云端 PPO 训练

本机负责代码、单元测试及短程 smoke 验证；Task A 推荐使用单进程 GPU 向量化训练（`InteractiveScene` + `TiledCamera` + `BatchDepthProjector`，64 并行环境在云端 L40 上实测 `~820–850 FPS`，显存约 `6.4 GiB`），Task B / C 当前使用多进程 CPU 采样（后续可扩展至单进程向量化）：

```bash
cd Sim
# Task A 单进程 GPU 向量化训练（v1 -> v2 -> v4 -> v5 4.0 m/s -> v6 无地图抗漂移/随机起点与朝向基础底座）
python scripts/training/train_ppo.py --training-config config/training/ppo_a_vec.yaml --output runs/ppo_a_vec_v1 --visualizer none
python scripts/training/train_ppo.py --training-config config/training/ppo_a_vec_v2.yaml --init-model runs/ppo_a_vec_v1/final_model.zip --output runs/ppo_a_vec_v2 --visualizer none
python scripts/training/train_ppo.py --training-config config/training/ppo_a_vec_v4.yaml --init-model runs/ppo_a_vec_v2/final_model.zip --output runs/ppo_a_vec_v4 --visualizer none
python scripts/training/train_ppo.py --training-config config/training/ppo_a_vec_v5.yaml --init-model runs/ppo_a_vec_v4/final_model.zip --output runs/ppo_a_vec_v5 --visualizer none
python scripts/training/train_ppo.py --training-config config/training/ppo_a_vec_v6.yaml --init-model runs/ppo_a_vec_v5/final_model.zip --output runs/ppo_a_vec_v6 --visualizer none
```

传统多进程模式（Task B / C 或 CPU 基线）：

```bash
cd Sim
pip install -e .[rl]          # 云端环境安装 gymnasium + stable-baselines3
python scripts/training/run_cloud_pipeline.py --n-envs 4 --sim-device cpu --ppo-device cuda:0 --run-dir runs/cloud_v1
```

`config/training/{ppo_a,ppo_b,ppo_c}.yaml` 默认分别配置 200k / 400k / 2M 步与三阶段课程，通过 `airplan_sim/training/transfer.py` 完成 `A (100 维) → B (128 维) → C (128 维)` 权重迁移；训练与评估日志写入 `runs/`。正式上云前请先将本地最新 `Sim/` 同步至云端。

## 四旋翼推进

`config/micro150.yaml` 指向生成的机体 USD，并记录旋翼节点和旋向。旋翼节点的局部 `+Z` 是推力轴，旋向采用对角同向的初始约定。

`airplan_sim/propulsion.py` 使用从机体资产及其配置读取的旋翼位置、推力轴和旋向。当前模型使用固定的旋翼安装位置和推力轴，四个电机共用一套标定。`PropulsionConfig.from_file()` 从 `config/micro150.yaml` 读取单电机最大推力、反扭矩与推力的比值以及电机时间常数。三个参数需要实际推进系统的标定数据。

`QuadrotorPropulsion` 的每个输入是 `0–1` 的目标转速比例。输入张量形状为 `(环境数, 4)`，列顺序由 `rotor_names` 给出。每个物理步先调用 `queue_wrench()`，再由运行环境将力和力矩提交给 PhysX。重置单个并行环境时，将对应的索引传给 `reset()`。
