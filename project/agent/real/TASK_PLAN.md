# 实机框架路线

先定义通用的传感器数据、算法模块输入输出与配置绑定，用合成和回放数据验证接口可替换，再接入真实设备。A/B/C 作为后续应用使用这些接口。任务依赖与逐项验收条件见 [无人机实机框架接口实施计划](../../../docs/总方案/sim2real_interface_implementation_plan.md)。

## 近期任务

1. **SR11 多流录制、回放与诊断导出已验收** 已移除冗余的单路 `pose_replay` 原型，统一为 `Clock` + `SampleIngress` + `ReplaySource` + `SaveRecording/LoadRecording`（YAML 清单 + 二进制栅格侧车，支持全部 7 类 `SourceSample`）+ PlotJuggler 诊断 CSV 导出。
2. **SR12a 飞控 MAVLink 数据源（待真串口实测）** 已接入 ArduCopter 飞控数据源（`MavlinkFlightControllerSource`）与精简真实串口通信测试 `mavlink_fc_source_test`。
3. **下一步** 真机串口实测 ArduCopter 飞控数据录制；随后接入 TideSense VIO `DataSource`（SR12b）、飞控时钟映射（`TIMESYNC`）与指令下发。
