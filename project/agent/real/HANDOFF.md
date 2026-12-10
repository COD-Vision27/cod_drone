# 实机 C++ 交接与当前断点

最后更新：2026-12-10

先读本文件，再读 [PROGRESS.md](PROGRESS.md)。路线见 [TASK_PLAN.md](TASK_PLAN.md)，设计决定见 [DECISIONS.md](DECISIONS.md)，已执行验证见 [TEST_RESULTS.md](TEST_RESULTS.md)。

## 当前基线

- SR01–SR10 已有离线验证。`libs/core/` 定义数据类型（含 `RasterBuffer::data()/size_bytes()`）与统一时钟抽象（`core/clock.hpp`）。Runtime 读取 YAML、校验绑定并按 `source_id` 分发，统一串行入口由 `SampleIngress` 提供。`StateEstimator` 接位姿和可选 IMU，`EnvironmentObserver` 接可选测距和可选图像。
- **冗余的单路 `pose_replay` 模块与 `pose_replay_test` 已按用户指示清理删除**，由通用多流 `replay_source` 完整替代（含单流纯位姿落盘回归）。
- **SR11 多流录制、文件持久化与诊断导出已完成并通过验收**（测试记录第 27、28 节）：
  - `modules/replay/` 提供 `replay::replay_source`（`replay_source.{hpp,cpp}`、`replay_diagnostics.{hpp,cpp}`）：
    - `SaveRecording()` / `LoadRecording()` 实现 `format_version: 2` YAML 清单 + 相对路径二进制侧车文件（`blobs/event_XXXXXX.bin`，仅在存在 `ImageFrame` / `DepthFrame` 栅格时创建，含路径穿越与字节长度防护），覆盖全部 7 类 `SourceSample`；
    - `ReplaySource` 支持内存 `Recording` 或清单路径直接构造，复用 `DataSource`、`ValidateBindings()` 与 `SampleRouter`，交付前推进 `VirtualClock`；
    - `FormatDiagnosticsCsv()` / `SaveDiagnosticsCsv()` 导出 PlotJuggler 兼容多流诊断 CSV（位姿/IMU/测距/图像统一 `time_s` 轴，`0=Missing / 1=Valid / 2=Invalid`）。
  - `multi_stream_replay_test`（位于 `modules/replay/test/`）已验证 4 流合成（[multi_stream_synthetic.yaml](../../../modules/replay/test/multi_stream_synthetic.yaml)）落盘 `recording.yaml` + `blobs/*.bin` 后经单 `ReplaySource`（[multi_stream_replay.yaml](../../../modules/replay/test/multi_stream_replay.yaml)）重载回放，事件顺序、带填充步幅的图像像素、13 次穿插读取及 `diagnostics.csv` 逐字节一致，并覆盖 `DepthFrame`/`FlightControllerFeedback`/`OpticalFlowSample` 落盘往返、单流纯位姿无 `blobs/` 回归、非法清单/路径穿越拦截与 `HostMonotonicClock` 接入。
- **SR12（飞控优先）：ArduCopter MAVLink 2.0 飞控数据源已完成并验收**（测试记录第 29 节）：
  - `modules/serial/CMakeLists.txt` 默认方言切换为 `ardupilotmega`，修复 `MavlinkParser` 构造/析构缺失与头文件顺序，增加 `serial::serial` 别名；
  - 新增 `MavlinkFlightControllerSource`（`modules/serial/include/mavlink_fc_source.hpp`、`src/mavlink_fc_source.cpp`），实现 `core::DataSource`，提供 `fc.imu`（`SCALED_IMU` / `HIGHRES_IMU` → `ImuSample`，精确 `mG → m/s²`、`mrad/s → rad/s`，`capture_mono_ns` 在时钟未映射前显式保持 `std::nullopt`）、`fc.feedback`（`HEARTBEAT` 解码 ArduCopter `COPTER_MODE` 与 `SAFETY_ARMED`，融合 `EKF_STATUS_REPORT` 标志与方差健康状态）和可选 `fc.range`（`DISTANCE_SENSOR` cm → m 及 FRD 方向向量/越界与无效信号门控）；
  - 支持真串口后台读取线程（`open_serial_on_start = true`）与无硬件 `FeedBytes()` 两种模式；
  - `mavlink_fc_source_test` 已按用户要求简化为**真实串口通信验证程序**（移除虚拟 PTY 测试与重复的 `read_fc_mavlink`），4 步清晰展示“读 `serial.yaml` → 创建 `MavlinkFlightControllerSource` 并查看 `Capabilities()` → 打开真实串口监听 `HEARTBEAT`/`EKF`/`IMU`/`RANGE` 并更新 `StateEstimator` → 停止回收线程并汇总收包结果”。
- **真串口已定位并打通**：ArduCopter 接在 `/dev/ttyS2`（UART2，PB0/PB1），500000 波特率；`config/serial.yaml` 已改为该设备，`serial.cpp` 已补 `B500000`。2026-12-10 实测 1 Hz `HEARTBEAT`（STABILIZE、未解锁）通过，原始抓包另见约 1 帧/6 s 的 `TIMESYNC`（尚未解析）。
- **SR12c 飞控指令下发（GUIDED 速度控制）已实现**（测试记录第 30 节）：
  - `MavlinkFlightControllerSource` 新增 `VelocitySetpoint`、`SendVelocitySetpoint()`、`SetGuidedMode()`、`SetArmed()`；
  - 速度指令使用 `SET_POSITION_TARGET_LOCAL_NED`（msgid 84），纯速度 `type_mask = 0x0DC7`（带偏航 `0x09C7`），`LOCAL_NED` 或 `BODY_OFFSET_NED` 坐标系，需 10–50 Hz 连续发送；
  - 发送身份默认 `sender_system_id=255`、`sender_component_id=191`，目标自动使用心跳学到的飞控 `sysid`、`compid=1`；写串口与 `Stop()` 共用 `write_mutex_`；
  - `COMMAND_ACK` 已接入日志；`mavlink_fc_source_unit_test` 通过纯 CPU 往返解析验证编码。
- **飞控接收方向已实机验证**：`mavlink_fc_source_test <serial.yaml> <秒数> --tx-check` 会在收到首个飞控报文后请求 `SCALED_IMU`/`EKF_STATUS_REPORT` 流；2026-12-10 实测收到 `COMMAND_ACK(511, result=0)`，6 秒 `imu=107`（约 20 Hz）、`ekf_ok=true`，证明飞控确实收到并处理板子发送的数据。该模式不切模式、不解锁、不发速度。
- 实机外参待标定。

## 下一步：GUIDED 速度实机验证 / TideSense 数据源接入

1. 台架**拆桨**，确认飞控 EKF 有位置/速度估计（GPS 或 VIO）；否则 GUIDED/解锁会被拒。
2. 用 `SetGuidedMode()` → `SetArmed(true)` → 以 20 Hz 持续 `SendVelocitySetpoint()` 做小速度验证；停止发送后飞控会在 `GUID_TIMEOUT`（默认 3 s）刹停。
3. 再看 `COMMAND_ACK` 日志与心跳中的 `mode=GUIDED armed=true`，并推进 TideSense VIO `DataSource`（SR12b）或飞控时钟映射（`TIMESYNC`）。

## 目前的回归入口

```bash
cmake -S . -B build -DEigen3_DIR=/home/cocla009/tools/env/share/eigen3/cmake -DMAVLINK_DIALECT=ardupilotmega
cmake --build build --target mavlink_fc_source_test mavlink_fc_source_unit_test serial_test multi_stream_replay_test sample_routing_test runtime_config_check environment_observer_test state_estimator_test planning_control_test -j 4
# 纯 CPU 速度指令编码回归：
modules/serial/test/build/mavlink_fc_source_unit_test
# 接上真实 ArduCopter 飞控串口后运行（默认监听 5 秒）：
build/modules/serial/mavlink_fc_source_test config/serial.yaml 5
# 同时验证发送方向（请求 IMU/EKF 流，不切模式/不解锁/不发速度）：
build/modules/serial/mavlink_fc_source_test config/serial.yaml 6 --tx-check
modules/serial/test/build/serial_test config/serial.yaml
build/modules/replay/multi_stream_replay_test modules/replay/test/multi_stream_synthetic.yaml modules/replay/test/multi_stream_replay.yaml build/multi_stream_replay_demo
build/modules/runtime/sample_routing_test modules/runtime/test/sample_routing_one_to_one.yaml modules/runtime/test/sample_routing_two_sources.yaml
build/modules/runtime/runtime_config_check config/runtime.yaml
```

人类设计文档见 [接口实施计划](../../../docs/总方案/sim2real_interface_implementation_plan.md) 与 [启动绑定和数据分发](../../../docs/总方案/sim2real_data_routing_design.md)。
