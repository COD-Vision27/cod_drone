# 仿真契约 schema

本目录是 `Sim/airplan_sim/contracts/` 的规范源。所有字段、索引、单位、坐标系、归一化和无效语义先在这里修改，再改 Python 镜像和 golden 测试。

## 文件

| 文件 | 内容 | 状态 |
| --- | --- | --- |
| `state.yaml` | 状态估计字段、采集/到达/使用时刻、高度语义 | draft |
| `observation_v1.yaml` | 冻结的 100 维导航观测 | frozen |
| `observation_v2.yaml` | v1 + 100–127 扩展块，共 128 维 | draft |
| `action.yaml` | 3 维动作、模式速度档、实飞首飞档 | draft |
| `reports.yaml` | 装甲板/飞镖报告、位姿健康 | draft |
| `events.yaml` | 事件信封、事件类型、终止/截断分类 | draft |

## 规则

- v1 的 0–99 维语义不得改变；v2 只追加 100–127。
- 任何字段/索引/范围改动必须同时更新：本目录 YAML、`Sim/airplan_sim/contracts/`、`Sim/tests/golden/` 和设计文档，并升级 `schema_id`。
- 所有时间字段保留采集/到达/使用三者；保护/观测的年龄是 `use_time - capture_time`，`arrival - capture` 只是传输延迟。
- 无效值：标量填 0、掩码填 0、置信度 0、年龄 0；禁止 NaN/Inf。
- 本目录只服务 `Sim/` 的 Python 仿真；不生成 C++ 头文件，不修改实机代码。

## 校验

```bash
cd Sim
PYTHONPATH=. python tests/unit/test_schemas.py
PYTHONPATH=. python tests/unit/test_import_boundaries.py
```

安装 pytest 后也可以运行 `pytest tests/unit`（Isaac 测试需 `-m isaac`）。
