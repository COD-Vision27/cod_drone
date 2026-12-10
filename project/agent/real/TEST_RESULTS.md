# 实机框架测试结果

保留原有测试节号。这里记录已执行的实机 C++ 构建和离线验证。

## 6. SR01 串口 YAML 加载与构建基线（2026-12-07）

从仓库根目录运行以下命令，GNU C++ 11.4.0 与 CMake 4.4.5 配置、编译和冒烟运行均返回 `0`。

```bash
cmake -S . -B /tmp/airplan-yaml-config-build -DAIRPLAN_ENABLE_TIDESENSE=OFF -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=/tmp/airplan-yaml-config-build/bin
cmake --build /tmp/airplan-yaml-config-build --target serial_test -j 4
/tmp/airplan-yaml-config-build/bin/serial_test config/serial.yaml
```

- 仓库配置输出 `device=/dev/ttyUSB0 baud_rate=57600`。含空格路径下的有效配置输出 `device=/dev/ttyACM1 baud_rate=115200`。
- 缺 `serial`、缺 `port`、端口为 `null`、波特率类型错误、YAML 格式错误和文件不存在均返回 `1`，错误包含配置路径。未传入路径时返回 `2` 并显示用法。

## 7. SR02 消息头与时间状态（2026-12-07）

- 从仓库根目录用 `c++ -std=c++17 -Wall -Wextra -Werror -pedantic -fsanitize=undefined -fno-sanitize-recover=undefined -Ilibs/core/include -x c++ - -o /tmp/airplan-sr02-sample-header-test` 编译通过标准输入提供的断言样例，运行 `/tmp/airplan-sr02-sample-header-test` 返回 `0`。覆盖正常延迟与年龄、缺测、仅有到达时刻、原始采集时刻未映射、零延迟、测量无效但时刻已知、时序错误与整数边界。

---

## 9. SR03 前视与下视外参 YAML 结构检查（2026-12-07）

在仓库根目录通过 `/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -` 运行 PyYAML 的 `safe_load` 和结构断言，退出码为 `0`。根节点为 `fc_body_frd`，前视与下视光学系各有一条记录，两条记录的平移和四元数均为 `null`，表示待标定。

## 10. SR03 C++ 外参读取与变换验证（2026-12-07）

从仓库根目录运行以下命令，配置、编译和两个可执行目标均返回 `0`。

```bash
cmake -S . -B /tmp/airplan-sr03-build -DAIRPLAN_ENABLE_TIDESENSE=OFF -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=/tmp/airplan-sr03-build/bin
cmake --build /tmp/airplan-sr03-build --target frame_test serial_test -j 4
/tmp/airplan-sr03-build/bin/frame_test config/frames.yaml
/tmp/airplan-sr03-build/bin/serial_test config/serial.yaml
```

- `frame_test` 输出 `Frame tests passed`。已验证前视光轴在飞控系中指向 +X，下视光轴指向 +Z，前视到下视含平移的组合和回转正确，未知坐标系、待标定外参和无效四元数产生预期错误。
- `serial_test` 输出 `device=/dev/ttyUSB0 baud_rate=57600`。

## 11. SR03 Eigen 外参换算回归（2026-12-07）

下载 Ubuntu 的 `libeigen3-dev` 包并解压到临时目录，用 Eigen 3.4.0 配置和编译。以下命令均返回 `0`。

```bash
cmake -S . -B /tmp/airplan-frame-eigen-build -DEigen3_DIR=/tmp/airplan-eigen.mmXn1o/prefix/usr/share/eigen3/cmake -DAIRPLAN_ENABLE_TIDESENSE=OFF -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=/tmp/airplan-frame-eigen-build/bin
cmake --build /tmp/airplan-frame-eigen-build --target frame_test serial_test -j 4
/tmp/airplan-frame-eigen-build/bin/frame_test config/frames.yaml
/tmp/airplan-frame-eigen-build/bin/serial_test config/serial.yaml
```

- `frame_test` 输出 `Frame tests passed`，覆盖 YAML 四元数换序、非单位四元数归一化、光轴与右轴、包含平移的组合与往返、同坐标系恒等变换和缺失外参报错。
- `serial_test` 输出 `device=/dev/ttyUSB0 baud_rate=57600`。

## 12. Eigen 本机用户目录安装验证（2026-12-07）

Ubuntu `libeigen3-dev` 3.4.0 开发包安装到 `/home/cocla009/tools/env`。`pkg-config` 返回 3.4.0，构建目标使用该前缀下的 Eigen 头文件。

```bash
cmake -S . -B build -DEigen3_DIR=/home/cocla009/tools/env/share/eigen3/cmake
(cd build && cmake ..)
cmake --build build --target frame_test serial_test -j 4
build/libs/yaml_convert/frame_test config/frames.yaml
modules/serial/test/build/serial_test config/serial.yaml
```

两次 CMake 配置、两个构建目标和两个验证程序均返回 `0`。外参测试输出 `Frame tests passed`，串口测试输出 `device=/dev/ttyUSB0 baud_rate=57600`。

## 13. SR03 外参四元数顺序统一验证（2026-12-07）

```bash
cmake --build build --target frame_test serial_test -j 4
build/libs/yaml_convert/frame_test config/frames.yaml
modules/serial/test/build/serial_test config/serial.yaml
```

三个命令均返回 `0`。外参测试覆盖新 `quaternion_wxyz` 配置、旧 `quaternion_xyzw` 兼容、两种键同时出现时的拒绝，以及原有轴向、前后向转换和缺标定检查。串口测试输出 `device=/dev/ttyUSB0 baud_rate=57600`。


---

## 15. SR04 运动和飞控反馈类型验证（2026-12-07）

```bash
cmake -S . -B build
cmake --build build --target drone_status_test frame_test serial_test -j 4
build/libs/core/drone_status_test
build/libs/yaml_convert/frame_test config/frames.yaml
modules/serial/test/build/serial_test config/serial.yaml
```

CMake 配置、构建和三个 C++ 验证程序均返回 `0`。`drone_status_test` 覆盖 IMU、外部位姿和飞控反馈的正常及缺测样本，并校验零角速度、原点位姿、零速度、零质量和明确未解锁。外参和串口配置回归也通过。

## 16. SR05 视觉、深度与测距类型验证（2026-12-07）

```bash
cmake -S . -B build
cmake --build build --target perception_samples_test drone_status_test frame_test serial_test -j 4
build/libs/core/perception_samples_test
build/libs/core/drone_status_test
build/libs/yaml_convert/frame_test config/frames.yaml
modules/serial/test/build/serial_test config/serial.yaml
```

CMake 配置、构建及四个程序均返回 `0`。SR05 样例覆盖图像步幅与生产者销毁后的异步读取、截断缓冲与越界访问、16 位深度单位换算和无效码、32 位浮点深度与 NaN、测距方向、光流单位与积分时间。

用 `c++ -std=c++17 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-sanitize-recover=undefined -pthread -Ilibs/core/include -isystem /home/cocla009/tools/env/include/eigen3 libs/core/test/perception_samples_test.cpp -o /tmp/airplan-sr05-perception-samples-sanitized` 编译通过。沙箱下 LeakSanitizer 因 ptrace 限制无法运行。用 `env ASAN_OPTIONS=detect_leaks=0 /tmp/airplan-sr05-perception-samples-sanitized` 验证地址错误和未定义行为，返回 `0`。

## 17. SR06 数据源接口和合成发布验证（2026-12-08）

```bash
cmake -S . -B build
cmake --build build --target data_source_test perception_samples_test drone_status_test frame_test serial_test -j 4
build/libs/core/data_source_test
build/libs/core/perception_samples_test
build/libs/core/drone_status_test
build/libs/yaml_convert/frame_test config/frames.yaml
modules/serial/test/build/serial_test config/serial.yaml
```

CMake 配置、构建和五个 C++ 验证程序均返回 `0`。`data_source_test` 验证合成 IMU 与图像的能力声明、发布顺序、消息头、图像缓冲、停用图像后 IMU 序号连续，以及停止后的发布行为。

## 18. SR06 数据源教学样例回归（2026-12-08）

在仓库根目录运行 `cmake --build build --target data_source_test -j 4` 和 `build/libs/core/data_source_test`，均返回 `0`。示例先打印两路数据流，启动后收到一条 IMU 样本和一帧图像，关闭图像后收到下一条 IMU 样本，停止后样本总数保持为 3。

## 19. SR07 状态估计回调和位姿时效验证（2026-12-08）

```bash
cmake -S . -B build
cmake --build build --target state_estimator_test data_source_test -j 4
build/modules/state_estimator/state_estimator_test
build/libs/core/data_source_test
```

以上命令均返回 `0`。合成回调送入采集时刻为 100 ms、到达时刻为 112 ms 的位姿。配置允许 100 ms 年龄时，130 ms 和 200 ms 查询有效，201 ms 查询标记为无效。测试还覆盖首次缺测、可选速度缺失、采集时间未映射、姿态字段缺失，以及原数据源测试回归。

## 20. SR07 单路测距观察模块验证（2026-12-08）

```bash
cmake -S . -B build
cmake --build build --target environment_observer_test state_estimator_test data_source_test perception_samples_test -j 4
build/modules/perception/environment_observer_test
build/modules/state_estimator/state_estimator_test
build/libs/core/data_source_test
build/libs/core/perception_samples_test
```

以上命令均返回 `0`。测距用例通过回调送入采集时刻为 100 ms 的 1.2 m 前向测距，验证未收到样本时缺测、130 ms 和 200 ms 有效、201 ms 过期，以及采集时刻未知或缺方向时报告无效。


---

### SR07 测距读取接口更名回归（2026-12-08）

- `cmake --build build --target environment_observer_test -j 4` 和 `build/modules/perception/environment_observer_test` 均以 `0` 退出。`GetLatestRange()` 的缺测、正常、过期和字段检查通过。

## 22. SR08 规划与控制共享类型验证（2026-12-08）

- 用 `/usr/bin/c++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -Ilibs/core/include -isystem /home/cocla009/tools/env/include/eigen3 -x c++ -` 编译单独包含 `core/planning_types.hpp` 的临时样例并运行，编译和执行均以 `0` 退出。断言覆盖缺省状态、目标位置及坐标系的复制、零速度与未提供速度的区别，以及候选截止时刻的存储。

### SR08 离线联调测试（2026-12-08）

- `cmake -S . -B build` 和 `cmake --build build --target planning_control_test state_estimator_test environment_observer_test -j 4` 退出码均为 `0`。重新配置前直接构建新目标时，旧 Makefile 尚无目标定义，退出码为 `2`。
- `build/modules/planning/test/planning_control_test` 退出码为 `0`。同一条合成位姿在 `130 ms` 得到有效候选和 `150 ms` 截止时刻，在 `201 ms` 得到 `Invalid` 候选，速度与截止时刻均缺省。
- `build/modules/state_estimator/state_estimator_test` 和 `build/modules/perception/environment_observer_test` 均以 `0` 退出。

## 23. SR09 来源与模块配置绑定验证（2026-12-08）

- `cmake -S . -B build` 和 `cmake --build build --target runtime_config_check planning_control_test data_source_test frame_test -j 4` 退出码均为 `0`。
- `build/modules/runtime/runtime_config_check config/runtime.yaml` 退出码为 `0`，输出 `estimator.pose -> synthetic.pose (source pose_fixture)` 和 `observer.range -> synthetic.range (source range_fixture)`。
- 用临时 YAML 重跑同一校验程序。禁用测距源并省略 `observer.inputs.range` 得到退出码 `0` 和跳过日志。省略必需位姿、把位姿接到测距、引用未知位姿流、引用已禁用位姿流、显式引用未知测距流、合成源的流 ID 冲突、`enabled` 字段使用序列这七种情况都以 `1` 退出，诊断包含对应输入、冲突流或加载错误。
- `build/modules/planning/test/planning_control_test`、`build/libs/core/data_source_test`、`build/libs/yaml_convert/frame_test config/frames.yaml` 均以 `0` 退出。

## 24. SR10 合成位姿一对多分发（2026-12-08）

- `cmake -S . -B build` 和 `cmake --build build --target sample_routing_test runtime_config_check state_estimator_test environment_observer_test planning_control_test -j 4` 均以 `0` 退出。
- `build/modules/runtime/sample_routing_test modules/runtime/test/sample_routing.yaml` 退出码为 `0`。一次发布将序号 `7` 的位姿交给两个估计器，各接收一次。在 `130 ms`、`201 ms`、`202 ms` 分别验证 `Valid`、`Invalid` 和停止并重置后的 `Missing`。停止后触发发布时未再通知订阅者。
- 临时 YAML 加入省略可选测距输入的观察模块时退出码为 `0`。将 `estimator_b` 改为未注册接收函数的 `estimator_c` 时退出码为 `1`，报告 `No handler for 'estimator_c.pose'`。
- SR09 默认配置校验、状态估计、环境观察和规划控制离线测试均以 `0` 退出。

### SR09 与 SR10 测试文件合并回归（2026-12-08）

- `cmake -S . -B build` 和 `cmake --build build --target sample_routing_test runtime_config_check -j 4` 均以 `0` 退出。
- `build/modules/runtime/sample_routing_test modules/runtime/test/sample_routing.yaml` 以 `0` 退出。输出六步日志，含两条校验通过的绑定、发布一次进入两个接收函数以及 `Valid`、`Invalid`、`Missing`。
- `build/modules/runtime/runtime_config_check config/runtime.yaml` 以 `0` 退出。临时 YAML 验证缺必需位姿和类型不匹配以 `1` 退出，省略可选测距以 `0` 退出。完整测试用未注册的估计器实例名验证以 `1` 退出，同时报告缺接收函数。

### SR10 一对一与一对多对照回归（2026-12-09）

- `cmake --build build --target sample_routing_test runtime_config_check -j 4` 退出码为 `0`。
- `build/modules/runtime/sample_routing_test modules/runtime/test/sample_routing_one_to_one.yaml modules/runtime/test/sample_routing.yaml` 退出码为 `0`。两个案例各发布一次位姿，一对一的 A、B 分别收到 `1`、`0` 次，一对多分别收到 `1`、`1` 次，过期和重置断言通过。交换配置顺序时，一对一的接收次数断言失败，退出码为 `1`。
- 原有的 `build/modules/runtime/sample_routing_test modules/runtime/test/sample_routing.yaml` 与 `build/modules/runtime/runtime_config_check config/runtime.yaml` 均以 `0` 退出。

### SR10 同一个估计器接一个或多个数据源（2026-12-09）

- `cmake --build build --target sample_routing_test runtime_config_check state_estimator_test planning_control_test -j 4` 退出码为 `0`。
- `build/modules/runtime/sample_routing_test modules/runtime/test/sample_routing_one_to_one.yaml modules/runtime/test/sample_routing_two_sources.yaml` 退出码为 `0`。单源案例中同一实例收到位姿 `1` 次、IMU `0` 次。双源案例中同一实例收到位姿 `1` 次、IMU `1` 次，分别保留序号 `7` 和 `12`。两次重置都清空两路缓存。
- 单独传入 `modules/runtime/test/sample_routing.yaml` 的单源双订阅测试、`build/modules/runtime/runtime_config_check config/runtime.yaml`、`build/modules/state_estimator/state_estimator_test`、`build/modules/planning/test/planning_control_test` 均以 `0` 退出。
- 用 `runtime_config_check` 检查临时配置。将 `imu` 指向位姿流、只声明 IMU 而缺必需的位姿输入、将 `imu` 输入键改为未知的 `gyro` 时，均以 `1` 退出并指出模块和输入。
- 移除旧的 `sample_routing.yaml` 后，重新运行上述双配置命令和 `build/modules/runtime/runtime_config_check config/runtime.yaml`，两者均以 `0` 退出。测试目录只剩当前的一对一与双源 YAML，设计文档链接均有效。

## 25. 独立 Runtime 教学程序（2026-12-09）

本节为历史记录。独立教学示例已于 2026-12-10 删除，当前验证入口为 `sample_routing_test`、`runtime_config_check` 和 `pose_replay_test`。

- `cmake -S examples/runtime_tutorial -B build/runtime_tutorial -DEigen3_DIR=/home/cocla009/tools/env/share/eigen3/cmake` 和 `cmake --build build/runtime_tutorial --target runtime_tutorial -j 4` 均以 `0` 退出。
- `build/runtime_tutorial/runtime_tutorial examples/runtime_tutorial/runtime.yaml` 以 `0` 退出。完整输出保存在 `examples/runtime_tutorial/run-output.txt`，再次执行逐行一致。验证单个飞控对象注册一次并提供三条流、估计器收到 `12` 条 IMU 和 `3` 条位姿、观察器收到 `3` 张图像与 `5` 条测距、记录器收到 `3` 张图像与 `2` 条反馈。图像序号 `1` 一次发布、两次交付，记录器退出采集后仍读到首像素 `10`。
- 临时修改 YAML 将 `estimator` 改名为 `pose_cache` 并启用 `recorder.range`，同一二进制正常接收 `5` 条新增测距，记录总数为 `10`。禁用相机并省略两个图像输入后正常退出，记录器仅收到 `2` 条反馈。将教学图像端口改接 IMU 和将正式 IMU 端口改接测距均以 `1` 退出，报出具体端口和类型，且尚未开始采集。
- `cmake --build build --target sample_routing_test runtime_config_check -j 4`、第 24 节的现有双配置测试和 `build/modules/runtime/runtime_config_check config/runtime.yaml` 均以 `0` 退出。

### 迁入 Runtime 测试目录后的回归

- `cmake -S modules/runtime/test/tutorial -B build/runtime_tutorial_test -DEigen3_DIR=/home/cocla009/tools/env/share/eigen3/cmake`、`cmake --build build/runtime_tutorial_test --target runtime_tutorial -j 4` 和 `build/runtime_tutorial_test/runtime_tutorial modules/runtime/test/tutorial/runtime.yaml` 均以 `0` 退出。输出和 `modules/runtime/test/tutorial/run-output.txt` 逐字节一致，README 相对链接均有效。

## 26. SR11 位姿录制、回放和诊断（2026-12-09）

- `cmake -S . -B build`、`cmake --build build --target pose_replay_test sample_routing_test runtime_config_check state_estimator_test -j 4` 均以 `0` 退出。
- `build/modules/runtime/pose_replay_test modules/runtime/test/sample_routing_one_to_one.yaml modules/runtime/test/pose_replay.yaml build/pose_replay_demo` 以 `0` 退出。合成和回放各收到序号 `1`、`2`，全部 24 次读取的诊断 CSV 一致。额外验证相同接收时刻按文件顺序交付、重复推进同一时刻无重复样本、停止后无回调、重启从头回放。
- 解析实际生成的 `build/pose_replay_demo/pose_diagnostics.csv`。确认 24 行、缺测值留空、第二条样本在 `110 ms` 送达、延迟 `10 ms`、在 `200 ms` 年龄 `100 ms` 且有效、在 `210 ms` 年龄 `110 ms` 且失效。将两个配置都换成合成源时，测试以 `1` 退出。
- 第 24 节的单源双源 C++ 测试、`build/modules/runtime/runtime_config_check config/runtime.yaml` 和 `build/modules/state_estimator/state_estimator_test` 均以 `0` 退出。

### 回放模块迁移与初始化回归

- `cmake -S . -B build` 和 `cmake --build build --target pose_replay_test sample_routing_test runtime_config_check -j 4` 以 `0` 退出。第 26 节的回放测试将输出目录改为 `build/pose_replay_module` 后以 `0` 退出。日志按配置初始化合成源和回放源，各自的 24 次诊断一致。两份输出和迁移前的 YAML、CSV 经 `cmp` 比较一致。
- 临时配置禁用回放源，联调程序在构造回放源前报告必需的 `pose_fixture` 已禁用，以 `1` 退出。原有 `sample_routing_test` 和 `runtime_config_check` 正常退出。
- 单独配置、编译并运行 `modules/runtime/test/tutorial/`，退出码为 `0`，输出与教学目录实测记录一致。

### 删除独立 Runtime 教学示例后的回归（2026-12-10）

- 已删除 `modules/runtime/test/tutorial/`，并清理专为独立教学构建保留的条件。`cmake -S . -B build` 和 `cmake --build build --target sample_routing_test runtime_config_check pose_replay_test -j 4` 退出码为 `0`。
- 双配置分发测试、默认配置校验和位姿回放测试均以 `0` 退出。回放仍通过全部 24 次诊断比较。

## 27. SR11 内存多流回放验证（2026-12-10）

```bash
cmake -S . -B build -DEigen3_DIR=/home/cocla009/tools/env/share/eigen3/cmake
cmake --build build --target multi_stream_replay_test pose_replay_test sample_routing_test runtime_config_check state_estimator_test data_source_test -j 4
build/modules/runtime/multi_stream_replay_test modules/runtime/test/sample_routing_two_sources.yaml modules/runtime/test/multi_stream_replay.yaml
build/modules/runtime/pose_replay_test modules/runtime/test/sample_routing_one_to_one.yaml modules/runtime/test/pose_replay.yaml build/pose_replay_module
build/modules/runtime/sample_routing_test modules/runtime/test/sample_routing_one_to_one.yaml modules/runtime/test/sample_routing_two_sources.yaml
build/modules/runtime/runtime_config_check config/runtime.yaml
build/modules/state_estimator/state_estimator_test
build/libs/core/data_source_test
```

- 以上配置、编译和 6 个 C++ 验证程序全部以 `0` 退出。
- `multi_stream_replay_test` 验证：
  - 双源合成（`sample_routing_two_sources.yaml`）与单 `ReplaySource` 回放（`multi_stream_replay.yaml`）复用同一 `ValidateBindings()`、`SampleRouter`、`SampleIngress`、`StateEstimator` 与 `Clock` 接口；
  - 6 条 IMU/位姿事件按跨流顺序（`15 ms` IMU #1 → `20 ms` Pose #1 & IMU #2 → `65 ms` IMU #3 → `110 ms` IMU #4 & Pose #2）完全一致交付，覆盖正/反两种等时交付顺序及 `delivery_mono_ns > arrival_mono_ns`（保留样本头原有 `capture_mono_ns`、`arrival_mono_ns`、`source_stamp_ns`、`sequence`）；
  - 12 次穿插读取（含 `16 ms`、`68 ms` 两事件之间的读取及停发后 `200 ms` 边界 `Valid` / `210 ms` 过期 `Invalid`）在合成与回放间逐项一致；
  - 覆盖等待 `delivery_mono_ns`、重复推进不重发、回调内 `Stop()` 立即中止剩余等时事件、重启从头回放、`ValidateRecording()` 7 类非法记录拦截、单调时钟回退拦截，以及 `HostMonotonicClock` 经 `SampleIngress` 驱动 `StateEstimator` 冒烟。
- 以 `c++ -std=c++17 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-sanitize-recover=undefined -pthread` 独立编译并用 `ASAN_OPTIONS=detect_leaks=0` 运行 `multi_stream_replay_test`，零告警、退出码 `0`。
- 单路位姿回放 `pose_replay_test`（24 次诊断一致）、`sample_routing_test`、`runtime_config_check`、`state_estimator_test`、`data_source_test` 回归均通过。

## 28. 移除 `pose_replay` + 多流持久化（含测距/图像侧车）与诊断 CSV 验证（2026-12-10）

```bash
cmake -S . -B build -DEigen3_DIR=/home/cocla009/tools/env/share/eigen3/cmake
cmake --build build --target multi_stream_replay_test sample_routing_test runtime_config_check environment_observer_test state_estimator_test planning_control_test perception_samples_test data_source_test -j 4
build/modules/replay/multi_stream_replay_test modules/replay/test/multi_stream_synthetic.yaml modules/replay/test/multi_stream_replay.yaml build/multi_stream_replay_demo
build/modules/runtime/sample_routing_test modules/runtime/test/sample_routing_one_to_one.yaml modules/runtime/test/sample_routing_two_sources.yaml
build/modules/runtime/runtime_config_check config/runtime.yaml
build/modules/perception/environment_observer_test
build/modules/state_estimator/state_estimator_test
build/modules/planning/test/planning_control_test
build/libs/core/perception_samples_test
build/libs/core/data_source_test
```

- 以上配置、编译和 8 个 C++ 验证程序全部以 `0` 退出。
- `multi_stream_replay_test` 验证：
  - 4 流合成源（`multi_stream_synthetic.yaml`：Pose + IMU + Range + 带填充步幅 3×2 `Mono8` Image）经统一 `SampleIngress` 落盘 `build/multi_stream_replay_demo/recording.yaml` 及 `blobs/event_000004.bin` / `blobs/event_000009.bin`，再由单 `ReplaySource(recording_path, clock)`（`multi_stream_replay.yaml`）重载回放；
  - 10 条跨流与等时交付事件、完整样本头、带填充步幅的图像像素及 13 次穿插读取（含位姿与测距在 `200 ms` 边界 `Valid` / `210 ms` 停发过期 `Invalid`）逐字节一致；
  - 导出的 PlotJuggler 兼容 `build/multi_stream_replay_demo/diagnostics.csv`（21 列、13 行数据）在合成源与磁盘回放源间逐字节一致；
  - 覆盖其余 3 类样本落盘往返（`DepthFrame` 的 `Uint16LE` 无效值与 `Float32LE` `NaN`、`FlightControllerFeedback`、`OpticalFlowSample`）、单流纯位姿落盘无 `blobs/` 目录回归、缺失清单/错误版本/`..` 路径穿越拦截、`ReplaySource` 控制逻辑与 `HostMonotonicClock` 接入。
- 以 `c++ -std=c++17 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-sanitize-recover=undefined -pthread` 独立编译并用 `ASAN_OPTIONS=detect_leaks=0` 运行，零告警、退出码 `0`。
- `runtime_config_check config/runtime.yaml` 正常输出 `observer.image skipped (optional input omitted)` 并以 `0` 退出，既有单测全部零回归。

## 29. SR12a ArduCopter MAVLink 飞控数据源验证（2026-12-10）

```bash
cmake -S . -B build -DEigen3_DIR=/home/cocla009/tools/env/share/eigen3/cmake -DMAVLINK_DIALECT=ardupilotmega
cmake --build build --target mavlink_fc_source_test read_fc_mavlink serial_test multi_stream_replay_test sample_routing_test runtime_config_check -j 4
build/modules/serial/mavlink_fc_source_test
modules/serial/test/build/serial_test config/serial.yaml
build/modules/replay/multi_stream_replay_test modules/replay/test/multi_stream_synthetic.yaml modules/replay/test/multi_stream_replay.yaml build/multi_stream_replay_demo
build/modules/runtime/sample_routing_test modules/runtime/test/sample_routing_one_to_one.yaml modules/runtime/test/sample_routing_two_sources.yaml
build/modules/runtime/runtime_config_check config/runtime.yaml
```

- 以上配置（生成 `ardupilotmega` 9 份 XML / 326 种 MAVLink 2.0 消息）、编译和 5 个验证程序全部以 `0` 退出。
- `mavlink_fc_source_test` 验证：
  - 逐字节分片解码 ArduCopter `HEARTBEAT`（`GUIDED`/`GUIDED_NOGPS`、解锁状态、`capture_mono_ns`/`rc_override_active` 显式缺省）、`EKF_STATUS_REPORT`（健康/方差超限 `>= 0.8` 切换并透传到后续心跳）、`SCALED_IMU`（`mG → m/s²`、`mrad/s → rad/s`）、`HIGHRES_IMU`（NaN 判 `Invalid`）、`DISTANCE_SENSOR`（下视 `+Z` FRD、cm → m、越界判 `Invalid`）；
  - 正确忽略 GCS 心跳与不匹配 `sysid`，验证 `Stop()` 停发与重启序号归零；
  - Linux 伪终端（PTY）真实串口线程集成：`MavlinkFlightControllerSource` 打开 `/dev/pts/N` 真实设备节点 → 后台线程解析 MAVLink 2.0 字节流 → 经 `SampleIngress`（`HostMonotonicClock`）+ `SampleRouter` 更新 `StateEstimator` 并落盘 `SaveRecording()` → 经 `ReplaySource` 回放得到一致的 `ImuSample`。
- 以 `c++ -std=c++17 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-sanitize-recover=undefined -pthread` 独立编译并用 `ASAN_OPTIONS=detect_leaks=0` 运行 `mavlink_fc_source_test`，零告警、退出码 `0`。
- `read_fc_mavlink` 实机串口读取与录制工具编译通过；`serial_test`、`multi_stream_replay_test`、`sample_routing_test`、`runtime_config_check` 回归均通过。

### 改为精简真实串口通信测试后的编译与冒烟（2026-12-10）

- 按用户要求移除虚拟 PTY 测试与重复的 `read_fc_mavlink`，将 `modules/serial/test/mavlink_fc_source_test.cpp` 改写为精简真实串口通信测试。
- `cmake -S . -B build -DEigen3_DIR=/home/cocla009/tools/env/share/eigen3/cmake -DMAVLINK_DIALECT=ardupilotmega` 和 `cmake --build build --target mavlink_fc_source_test serial_test -j 4` 均以 `0` 退出。
- 无参调用 `build/modules/serial/mavlink_fc_source_test` 打印用法并返回 `2`；无真实串口设备时运行 `build/modules/serial/mavlink_fc_source_test config/serial.yaml 2` 正常打印配置与 3 条声明流，在打开 `/dev/ttyUSB0` 失败时清晰报错并返回 `1`；`modules/serial/test/build/serial_test config/serial.yaml` 返回 `0`。

## 30. SR12c GUIDED 速度指令编码与真串口回归（2026-12-10）

```bash
cmake -S . -B build
cmake --build build --target mavlink_fc_source_unit_test mavlink_fc_source_test serial_test -j 4
modules/serial/test/build/mavlink_fc_source_unit_test
cd build && ./modules/serial/mavlink_fc_source_test ../config/serial.yaml 3
```

- 新增 `modules/serial/test/mavlink_fc_source_unit_test.cpp`，纯 CPU 验证 `EncodeVelocitySetpoint()`：
  - `msgid=84 (SET_POSITION_TARGET_LOCAL_NED)`、发送者 `sysid/compid=255/191`、目标 `sysid/compid=1/1`；
  - `body_frame=false` → `MAV_FRAME_LOCAL_NED`，纯速度 `type_mask=0x0DC7`，位置/偏航字段为零；
  - `body_frame=true` + `yaw_rad=1.25` → `MAV_FRAME_BODY_OFFSET_NED`，`type_mask=0x09C7`，偏航按弧度编码；
  - 零速度设定点编码为零；所有帧经 `mavlink_msg_to_send_buffer()` + `MavlinkParser` 往返解析成功。
  - 运行输出 `MavlinkFlightControllerSource velocity encoding tests passed`，退出码 `0`。
- `cmake -S . -B build` 重新配置与 `mavlink_fc_source_unit_test mavlink_fc_source_test serial_test` 编译均以 `0` 退出。
- 真串口回归：`cd build && ./modules/serial/mavlink_fc_source_test ../config/serial.yaml 3` 在 `/dev/ttyS2` @ 500000 收到 3 个 HEARTBEAT（`mode=STABILIZE armed=false`），统计 `feedback=3 imu=0 range=0`，退出码 `0`。
- 未执行实机解锁/切 GUIDED/速度发送；该回归只覆盖编码与既有接收链路。

## 31. 飞控接收方向（伴飞计算机 → 飞控）实机验证（2026-12-10）

```bash
cmake --build build --target mavlink_fc_source_test -j 4
cd build && ./modules/serial/mavlink_fc_source_test ../config/serial.yaml 6 --tx-check
```

- 新增 `--tx-check`：收到首个飞控报文后通过 `RequestMessageInterval()` 发送 `MAV_CMD_SET_MESSAGE_INTERVAL`（511），请求 `SCALED_IMU` 20 Hz 与 `EKF_STATUS_REPORT` 5 Hz。该命令无动作、不切模式、不解锁、不发速度。
- 实测 `/dev/ttyS2` @ 500000：
  - 收到 2 条 `COMMAND_ACK command=511 result=0`（`MAV_RESULT_ACCEPTED`），证明飞控收到并接受板子发送的命令；
  - 6 秒统计 `feedback=37 imu=107 range=251`，IMU 约 20 Hz，`ekf_ok=true`，说明飞控已按请求推送 `SCALED_IMU`/`EKF_STATUS_REPORT`；
  - 退出码 `0`，输出“4. 发送方向验证通过：飞控收到 SET_MESSAGE_INTERVAL 请求并开始推送 SCALED_IMU”。
- 结论：**接收方向与发送方向均已实机验证**；未执行解锁、GUIDED 切换或速度发送。
