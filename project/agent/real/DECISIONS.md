# 实机框架工程决策

沿用原 ADR 编号。

## ADR-011 实机外参统一采用 Eigen 几何类型

- SR03 的平移、旋转和刚体变换分别使用 `Eigen::Vector3d`、`Eigen::Quaterniond` 和 `Eigen::Isometry3d`。通过 `core::core` 传播 CMake 依赖 `Eigen3::Eigen`。
- 实机外参 YAML 使用 `quaternion_wxyz`，顺序 `[w, x, y, z]` 对应 `Eigen::Quaterniond(w, x, y, z)`。读取器兼容旧键 `quaternion_xyzw`，同一条外参同时声明两个键时拒绝加载。Eigen 的 `coeffs()` 顺序是 `[x, y, z, w]`。查询遵循列向量约定 `p_target = target_from_source * p_source`，方向向量使用 `target_from_source.linear()`。
- 用 Eigen 完成归一化、旋转、求逆和组合，供后续实机几何运算复用。现有坐标系名称、变换方向及待标定语义继续由 `config/frames.yaml` 定义。

## ADR-014 实机启动配置按数据流 ID 绑定输入

- 启动应用按 YAML 中的实例名和类型创建启用的数据源。模块输入填写 `DataSource::Capabilities()` 提供的 `source_id`，启动时核对消息类型。
- 启用的数据源之间要求 `source_id` 唯一，使回调可以用消息头中的 `source_id` 匹配校验后的绑定。
- 省略可选输入时跳过绑定。只要显式配置了输入，就要求对应的流存在且类型匹配，以便在启动时发现拼写错误或错误接线。

## ADR-015 应用层在启动时建立同步分发表

- 应用将校验通过的 `InputBinding` 和各输入的接收函数交给 `SampleRouter`，按流 ID 建立一对多关系。路由关系在本次运行内固定，每个源只注册一个回调。
- 同步订阅者在回调期间借用样本。需要跨回调保存时持有自己的副本。应用先停止数据源，再释放路由表和消费模块。
- 一个模块可以声明多种输入。校验按输入口独立匹配消息类型。`state_estimator` 的 `pose` 为必需输入，`imu` 为可选输入。两路回调更新同一个估计器的独立缓存。

## ADR-016 Runtime 教学装配独立于业务入口

- 教学目录独立配置和构建，链接正式配置、路由、估计与环境观察模块。模拟采集使用固定步长的虚拟时钟，单个飞控源从同一模拟连接取得三类帧。
- 正式端口由原有 `ValidateBindings()` 校验。环境图像和记录端口由教学模块声明并补充校验，之后统一生成 `InputBinding` 交给原有 `SampleRouter`。

## ADR-017 SR11 单路位姿记录与定时诊断

- 位姿记录按进入应用的接收顺序保存。回放采用原记录的主机单调时钟坐标，按 `arrival_mono_ns` 交付，同一到达时刻保持文件顺序，采集时刻及其他样本字段保留原值。
- 应用定时读取 `StateEstimator`，将每次读取的状态和年龄输出为独立的诊断 CSV，使断流期间仍有连续的年龄曲线。原始样本的 YAML 用于回放，CSV 用于观察输出。
- 记录格式和回放数据源放在 `modules/replay/`。初始化入口从配置选择来源，加载回放文件成功后再将其作为 `DataSource` 接入原有绑定和分发流程。

## ADR-018 多路回放使用一条交付时间线（内存版已实现验收）

- 通用 `ReplaySource`（`modules/replay/include/replay_source.hpp`）复用 `DataSource`、`SourceSample` 和 `SampleRouter`。核心记录类型为 `Recording` 和 `ReplayEvent`，构造时通过 `ValidateRecording()` 校验流声明、类型/坐标系匹配及 `delivery_mono_ns` 非降序。
- 统一串行入口 `SampleIngress`（`modules/runtime/include/sample_ingress.hpp`）加锁读取当前时钟并按实际分发顺序记录，再调用 `SampleRouter::Dispatch()`。相同交付时刻保留原顺序；交付时刻用于调度，样本原有 `capture_mono_ns`、`arrival_mono_ns`、`source_stamp_ns` 和 `sequence` 保持原值。
- 统一时钟抽象放在 `libs/core/include/core/clock.hpp`（`Clock`、`HostMonotonicClock`、`VirtualClock`）。实机应用使用主机单调时钟，回放应用使用虚拟时钟；`ReplaySource::AdvanceTo()` 在每次发布前将 `VirtualClock` 推进至事件 `delivery_mono_ns`，全部到期事件交付后再推进至目标读取时刻，定时读取按时间穿插并直接传入 `EstimateAt(now_mono_ns)`。首轮已验收 IMU 与位姿的内存回放。

## ADR-019 多流持久化采用 YAML 清单 + 二进制栅格侧车并移除单路 `pose_replay`

- `SaveRecording()` / `LoadRecording()` 采用 `format_version: 2` YAML 清单文件（如 `recording.yaml`）保存流声明、交付时间线及全部 7 类 `SourceSample` 元数据与标量/向量载荷；当且仅当存在 `ImageFrame` 或 `DepthFrame` 的 `RasterBuffer` 时，将原始只读字节写入同目录下相对路径侧车文件 `blobs/event_XXXXXX.bin`（保留精确 `row_stride_bytes` 与像素编码，加载时拒绝绝对路径与 `..` 穿越并校验字节长度）。目录整体可自由搬迁且避免 YAML/Base64 膨胀。
- 多流诊断导出由 `replay_diagnostics.{hpp,cpp}` 统一提供，输出 PlotJuggler 兼容 CSV（`time_s` 首列，覆盖位姿/IMU/测距/图像序号、测量值、延迟、年龄与 `0/1/2` 有效状态）。
- `EnvironmentObserver` 与 `runtime_config` 增加可选 `image` 输入，复用 `RasterBuffer` 只读共享存储。
- 早期单路位姿原型 `pose_replay` / `pose_replay_test` 已完全被 `replay_source` 替代，删除以消除重复维护。

## ADR-020 飞控串口数据源采用 ArduPilot `ardupilotmega` 方言与严格 SR02/SR04 语义

- 实机飞控确认为 ArduPilot / ArduCopter，`modules/serial/CMakeLists.txt` 默认方言切换为 `ardupilotmega`（超集，涵盖 `common`/`standard`/`minimal` 及 `COPTER_MODE`、`EKF_STATUS_REPORT`）。
- `MavlinkFlightControllerSource` 实现 `core::DataSource`，从单条串口连接提供 `fc.imu`（`SCALED_IMU` 经 `1e-3 * 9.80665` 与 `1e-3` 转 SI，亦兼容 `HIGHRES_IMU`）、`fc.feedback`（`HEARTBEAT` 解码 `COPTER_MODE` 与 `SAFETY_ARMED`，结合 `EKF_STATUS_REPORT` 标志与 `< 0.8` 方差判健康，过滤 GCS/无效自动驾驶仪心跳与非目标 `sysid`）及可选 `fc.range`（`DISTANCE_SENSOR` cm → m 与 FRD 方向向量）。
- 严格遵循 SR02/SR04 契约：未建立飞控到主机的时钟映射（`TIMESYNC`）前，`capture_mono_ns` 显式保留 `std::nullopt` 而非伪造等于 `arrival_mono_ns`；未明确上报的 `rc_override_active` 显式保留 `std::nullopt`。
- 同时提供真串口后台线程（`open_serial_on_start = true`，`Stop()` 回收线程保证停发后返回）与无硬件 `FeedBytes()` 入口，便于确定性单测、PTY 伪终端集成测试与实机复用。

## ADR-021 飞控速度指令采用 GUIDED + `SET_POSITION_TARGET_LOCAL_NED`

- 伴飞计算机对飞控的速度控制走 ArduPilot GUIDED 模式：`SetGuidedMode()` 用 `MAV_CMD_DO_SET_MODE`（`param1=MAV_MODE_FLAG_CUSTOM_MODE_ENABLED`，`param2=COPTER_MODE::GUIDED=4`）切模式，`SetArmed()` 用 `MAV_CMD_COMPONENT_ARM_DISARM`（`param2=0` 保留正常预检），然后以 10–50 Hz 连续发送 `SET_POSITION_TARGET_LOCAL_NED`（msgid 84）。
- 纯速度控制使用 `type_mask=0x0DC7`（忽略位置/加速度/偏航/偏航速率）；需要同时控偏航时使用 `0x09C7` 并填写 `yaw`。坐标系 `MAV_FRAME_LOCAL_NED`（北/东/下）或 `MAV_FRAME_BODY_OFFSET_NED`（前/右/下），NED 下 `vz` 为正表示下降。
- 目标 ID 从收到的合法自动驾驶仪 `HEARTBEAT` 学习 `sysid`，`target_component=1`；本机发送身份默认 `sysid=255`、`compid=191`（`MAV_COMP_ID_ONBOARD_COMPUTER`），均可在 `MavlinkFlightControllerConfig` 覆盖。`SET_POSITION_TARGET_LOCAL_NED` 是 target 报文、没有 ACK，因此用 `COMMAND_ACK` 验证模式/解锁命令，用心跳 `mode/armed` 与实机运动验证速度控制。
- 速度指令按 `GUID_TIMEOUT`（默认 3 s）超时刹停，调用方必须持续发送；GUIDED 需要 EKF 位置/速度估计（GPS 或 VIO），台架测试必须拆桨。发送路径与 `Stop()` 共用 `write_mutex_`，避免关闭串口与在途写冲突。
- 为纯 CPU 回归，编码逻辑抽成公开静态函数 `EncodeVelocitySetpoint()`，`mavlink_fc_source_unit_test` 不打开真实串口、通过 `mavlink_msg_to_send_buffer()` + `MavlinkParser` 往返校验 msgid、坐标系、`type_mask` 与速度/偏航字段。
