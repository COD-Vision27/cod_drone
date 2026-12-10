# 实机框架进度

最后更新：2026-12-10

| 阶段 | 状态 | 交付物 | 验收 |
| --- | --- | --- | --- |
| **SR12c 飞控指令下发：GUIDED 速度控制 + 发送方向验证**（2026-12-10） | 发送方向实机验证通过；速度控制编码通过，待实机 GUIDED 验证 | `VelocitySetpoint`、`SendVelocitySetpoint()`、`SetGuidedMode()`、`SetArmed()`、`RequestMessageInterval()`、`--tx-check`、`COMMAND_ACK` 日志、`mavlink_fc_source_unit_test` | `SET_MESSAGE_INTERVAL(511)` 实机获 `COMMAND_ACK result=0`，6 秒 `imu=107`（约 20 Hz）、`ekf_ok=true`；`SET_POSITION_TARGET_LOCAL_NED` 编码往返一致；实机速度需 EKF 位置估计、拆桨、10–50 Hz 连续发送 |
| **SR12a 飞控 MAVLink 数据源（ArduCopter）**（2026-12-10） | 真串口通信已验证（`/dev/ttyS2` @ 500000，1 Hz HEARTBEAT） | `ardupilotmega` 方言、`MavlinkFlightControllerSource`、真实串口测试 `mavlink_fc_source_test` | 已实测收到 HEARTBEAT（STABILIZE、未解锁）；`serial.cpp` 已补 500000 波特率；`TIMESYNC` 已被抓到但尚未解析 |
| **SR11 多流持久化与诊断导出**（2026-12-10） | 离线验收通过（已移除冗余 `pose_replay`） | `replay_source.{hpp,cpp}`（YAML 清单 + `blobs/` 二进制侧车）、`replay_diagnostics.{hpp,cpp}`、`multi_stream_replay_test` | 4 流（Pose/IMU/Range/Image）落盘重载与 13 次读取/CSV 逐字节一致，覆盖全部 7 类 `SourceSample` 往返、单流纯位姿无 `blobs/` 回归与路径穿越拦截，ASan/UBSan 通过 |
| **SR11 内存多流回放**（2026-12-10） | 离线验收通过 | `core/clock.hpp`、`replay_source.{hpp,cpp}`、`sample_ingress.{hpp,cpp}`、`multi_stream_replay_test` | 双源合成与单 `ReplaySource` 回放的 6 条 IMU/位姿跨流及等时交付顺序、12 次事件间穿插读取、停发后过期、样本头保留与 `HostMonotonicClock` 接入均通过，ASan/UBSan 通过 |
| **实机框架 SR11 单路原型**（2026-12-09） | 已由多流 `replay_source` 替代删除 | 原 `pose_replay` / `pose_replay_test`（已清理） | 历史单路 24 次读数验收留档；单流纯位姿文件回放已并入 `multi_stream_replay_test` 回归 |
| **实机框架 SR10**（2026-12-09） | 离线路由验收通过 | `SampleRouter`、`runtime_flow_test.cpp` | 同一估计器的位姿与可选 IMU 分别校验和接收。当前保留单源与双源两份测试配置，均通过 |
| **实机框架 SR09**（2026-12-08） | 配置验收通过 | `config/runtime.yaml`、`runtime_config_check` | 合成位姿和测距绑定成功，缺失及错误类型指出模块和输入，未配置的可选输入被跳过 |
| **实机框架 SR08**（2026-12-08） | 接口验收通过 | `planning_types.hpp`、`planning_control_test` | 合成位姿有效时输出带截止时刻的候选。位姿过期时输出 `Invalid`，速度和截止时刻缺省 |
| **实机框架 SR07**（2026-12-08） | 最小回调链路通过 | `modules/state_estimator/`、`modules/perception/` | 位姿和单路测距的回调接入通过。`GetLatestRange()` 缺测、正常和过期判定通过 |
| **实机框架 SR06**（2026-12-08） | 软件验收通过 | `data_source.hpp`、`data_source_test` | 双路发布、来源和时间字段、停用单路与停止发布全部通过，测试按使用步骤输出结果 |
| **实机框架 SR05**（2026-12-07） | 软件验收通过 | `perception_samples.hpp`、`perception_samples_test` | 图像步幅、只读缓冲跨线程持有、深度换算和无效值、测距方向与光流单位均通过 |
| **实机框架 SR04**（2026-12-07） | 软件验收通过 | `drone_status.hpp`、`drone_status_test` | IMU、位姿和反馈各自的消息头，以及已测零值与未知值均通过无设备验证 |
| **实机框架 SR03**（2026-12-07） | 软件验收通过 | `config/frames.yaml`、Eigen 版 `frame.hpp`、`frame_test` | `wxyz` 配置、旧 `xyzw` 兼容、轴向与组合变换验证通过。实机外参待标定 |
| **实机框架 SR02**（2026-12-07） | 已完成 | `libs/core/include/core/sample_header.hpp` | C++ 无设备样例覆盖正常、缺测、仅到达时刻、时钟未映射、零延迟和时间边界 |
| **实机框架 SR01**（2026-12-07） | 已完成无设备构建基线 | `yaml_convert.hpp` 和 `serial_test <config.yaml>` | GNU C++ 11.4.0 与 CMake 4.4.5 配置、编译和加载串口配置通过。9 个命令行样本退出码符合预期，仿真单测 `169 passed` |

- 已执行结果见 [TEST_RESULTS.md](TEST_RESULTS.md)。实机外参待标定，首个真实数据源接入属于 SR12。
- 独立 Runtime 教学程序与早期单路原型 `pose_replay` 均已按用户要求删除。当前使用 `multi_stream_replay_test`、`sample_routing_test`、`runtime_config_check`、`environment_observer_test`、`state_estimator_test`、`planning_control_test`。
