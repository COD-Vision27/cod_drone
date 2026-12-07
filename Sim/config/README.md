# 仿真配置

本目录只服务 `Sim/` 的 Python 仿真；根目录 `config/` 的实机串口配置不在范围内。

## 布局

| 路径 | 内容 |
| --- | --- |
| `missions/` | 任务配置：`a_nav.yaml`、`b_strike.yaml`、`c_intercept.yaml` |
| `contact_surface` | `model` 使用模型/真实保护碰撞面（正式默认）；`probe` 仅启用仿真隐形杆做诊断 |
| `b_strike.yaml` 的 `strike.probe_forward_m` | B 诊断 probe 的前伸量；B 的 probe PASS 不是裸模型/实机结论 |
| `assets/` | 资产配置：装甲板、飞镖；`dart_dx_r1.yaml` 已移入 |
| `assets/map/rmuc2027/` | 官方 RMUC2027 V1 场地的 visual-only USD；base scene 再叠加旧 collision 代理和 dock |
| `safety/` | 保护层配置：`sim_train.yaml`、`flight_first.yaml` |
| `training/` | PPO/课程配置：`ppo_a.yaml`、`ppo_b.yaml`、`ppo_c.yaml` |
| `micro150*.yaml` | 现有 airframe/推进/深度配置，暂时保留原路径 |

## 约定

- YAML 内资产路径统一相对 `Sim/` 根解析；不依赖当前工作目录。
- 文件名：任务用 `<task>_<scenario>.yaml`，资产用 `<asset>.yaml`，保护/训练档用 `<profile>.yaml`。
- 不在配置里写密钥；场景坐标、速度阈值、奖励系数一律进配置。
- 配置文件由代码默认值 + YAML + CLI 覆盖合并；启动时记录 `config_hash`。
- Step 0 只建目录；正式任务配置在 M02 落地。

## 校验

配置加载器落地后，`airplan ... --dry-run` 只做字段/单位/引用校验，不启动物理。
