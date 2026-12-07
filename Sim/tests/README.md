# 仿真测试

测试目录按包结构组织；纯逻辑测试不启动 Isaac。

```bash
cd Sim

# 不依赖 pytest；直接运行需要把 Sim/ 加入 PYTHONPATH
PYTHONPATH=. python tests/unit/test_schemas.py
PYTHONPATH=. python tests/unit/test_import_boundaries.py
PYTHONPATH=. python tests/unit/core/test_math.py
PYTHONPATH=. python tests/unit/core/test_frames.py
PYTHONPATH=. python tests/unit/core/test_time.py
PYTHONPATH=. python tests/unit/contracts/test_state.py
PYTHONPATH=. python tests/unit/contracts/test_reports.py
PYTHONPATH=. python tests/unit/contracts/test_observation.py
PYTHONPATH=. python tests/unit/contracts/test_action.py
PYTHONPATH=. python tests/unit/contracts/test_events.py
PYTHONPATH=. python tests/unit/envs/test_config_loader.py
PYTHONPATH=. python tests/unit/envs/test_scenario.py
PYTHONPATH=. python tests/unit/envs/test_mission_env.py
PYTHONPATH=. python tests/unit/envs/test_scene_builder.py
PYTHONPATH=. python tests/unit/envs/test_isaac_backend.py
PYTHONPATH=. python tests/unit/envs/test_strike_detection.py
PYTHONPATH=. python tests/unit/mission/test_b_strike.py
PYTHONPATH=. python tests/unit/mission/test_b_controller.py
PYTHONPATH=. python tests/unit/safety/test_gate.py
PYTHONPATH=. python tests/unit/perception/test_ideal_observer.py
PYTHONPATH=. python tests/unit/training/test_rewards_b.py
PYTHONPATH=. python tests/unit/training/test_rewards_c.py
PYTHONPATH=. python tests/unit/envs/test_gym_env.py
PYTHONPATH=. python tests/unit/training/test_ppo_smoke.py
PYTHONPATH=. python tests/unit/assets/test_armor_assets.py

# 安装 pytest 后，在 Sim/ 下运行
pytest tests/unit

# Isaac 冒烟（需 GPU/Isaac Sim）
pytest -m isaac

# 任务 B 装配与闭环冒烟
conda run -n airplan_SIM python scripts/checks/run_mission_b_assembly.py --visualizer none
conda run -n airplan_SIM python scripts/checks/run_mission_b_strike.py --visualizer none
conda run -n airplan_SIM python scripts/missions/run_mission_b_loop.py --visualizer none

# 目标：最后一条输出 MISSION_B_LOOP_PASS，并打印杆尖法向速度、入射角、
# RECOVER 接触峰值、返航误差。撞击杆接口见任务系统设计文档 5.2.1。

# 任务 C 飞镖校准与拦截闭环（WIP：校准通过，完整闭环尚未通过）
conda run -n airplan_SIM python scripts/checks/run_mission_c_calibration.py --visualizer none
conda run -n airplan_SIM python scripts/missions/run_mission_c_loop.py --visualizer none
```

约定：

- `tests/unit/core/`：数学、帧、时间。
- `tests/unit/contracts/`：状态、报告、观测打包、动作映射、事件。
- `tests/unit/config/`、`tests/unit/envs/`：配置加载、场景、MissionEnv 骨架、几何撞击判定。
- `tests/unit/mission/`、`tests/unit/safety/`：B 状态机、打击判定、保护层。
- `tests/unit/assets/`：装甲板 USD 结构、变体、碰撞与配置。
- `tests/unit/test_schemas.py`、`test_import_boundaries.py`：契约 YAML 与包依赖边界。
- `tests/golden/`：观测布局/schema 的固定向量。
- `tests/integration/`：无 Isaac 的解析环境或回放。
- `tests/isaac/`：场景加载、首帧、接触；标记 `isaac`。
- 新增字段/索引/公式先写失败测试，再改实现。
- 随机测试必须显式 seed 并记录。
