# Sim2Real 启动绑定与数据分发设计

应用启动时读取 YAML，确定每个模块订阅哪条流。每个数据源只注册一个回调，收到样本后由应用层按 `source_id` 分发。同一条流可以有多个订阅者。例如，测试中的两个状态估计器都订阅 `synthetic.pose`，因此数据源发布一次，两个估计器各收到一次。

## 完整数据流图

图中展示一个源分发给两个模块。第 3 节从模块的角度对照一个估计器接一路或两路输入。

```mermaid
flowchart TD
    subgraph INIT["① 启动时接线"]
        YAML["读取 YAML 配置<br/>两个估计器都订阅 synthetic.pose"]
        CAPS["查询数据源 Capabilities()<br/>synthetic.pose 提供 ExternalPose"]
        CHECK{"数据流存在且类型匹配？"}
        YAML --> CHECK
        CAPS --> CHECK
        CHECK -->|通过| BIND["生成两条 InputBinding"]
        CHECK -->|失败| ERROR["报告模块名、输入名和错误原因"]
        BIND --> TABLE["建立分发表<br/>synthetic.pose → estimator_a.pose、estimator_b.pose"]
    end

    subgraph RUN["② 运行时传数据"]
        SOURCE["合成位姿源<br/>Start() 只注册一次回调"]
        SAMPLE["发布一条 ExternalPose<br/>序号 7，采集于 100 ms"]
        ROUTER["SampleRouter.Dispatch()<br/>读取消息头的 source_id 并查表"]
        A["estimator_a.UpdatePose()<br/>保存样本"]
        B["estimator_b.UpdatePose()<br/>保存样本"]
        SOURCE --> SAMPLE --> ROUTER
        ROUTER -->|交付一次| A
        ROUTER -->|交付一次| B
        A --> FRESH["130 ms 调用 EstimateAt()<br/>两边都是 Valid"]
        B --> FRESH
        FRESH --> STALE["201 ms 再读同一条样本<br/>两边都是 Invalid"]
    end

    subgraph STOP["③ 关闭时清缓存"]
        HALT["调用数据源 Stop()<br/>停止回调"]
        RESET["调用两个估计器的 Reset()<br/>清空缓存"]
        MISSING["再次读取<br/>两边都是 Missing"]
        HALT --> RESET --> MISSING
    end

    TABLE -->|建表完成后启动| SOURCE
    TABLE -.->|提供查找规则| ROUTER
    STALE --> HALT
```

## 1. 启动时接线

1. `LoadRuntimeConfig()` 读取 YAML。图中的配置包含一个名为 `pose_fixture` 的数据源实例，以及 `estimator_a` 和 `estimator_b` 两个模块实例。
2. `ValidateBindings()` 向启用的数据源查询 `Capabilities()`，按数据流 ID 找到生产者，并核对模块要求的消息类型。必需输入不可用时，启动报错。可选输入省略时，校验结果会标记为跳过。
3. 应用把每个 `模块名.输入名` 对应的接收函数交给 `SampleRouter`。`InputBinding` 告诉它这份接收函数应该放到哪条流的订阅列表里。已绑定的输入如果缺少接收函数，构造分发表时就会报错。

图中的两条输入绑定会进入分发表的同一个列表。

| 数据流 ID | 生产者实例 | 接收函数 |
| --- | --- | --- |
| `synthetic.pose` | `pose_fixture` | `estimator_a.pose`、`estimator_b.pose` |

每条流的 ID 在启用的数据源之间唯一，订阅者可以有多个。应用在数据源开始发布之前完成建表。修改接线通过修改 YAML 并重启应用生效。 [绑定校验](../../modules/runtime/src/runtime_config.cpp) · [分发实现](../../modules/runtime/src/sample_router.cpp)

## 2. 发布、接收与关闭

数据源调用 `Start()` 注册一个回调，回调收到完整的 `SourceSample` 后交给 `router.Dispatch(sample)`。分发器从样本头读出 `source_id`，查找订阅列表，并同步执行列表里的接收函数。测试的接收函数取出 `ExternalPose`，再调用各自的 `UpdatePose()`。当前分发器对没有订阅者的流直接返回。

接收函数在调用期间通过 `const SourceSample&` 读取样本。`StateEstimator` 会复制位姿到自己的缓存。需要跨线程或延后处理的订阅者应保存拥有数据的样本副本。图像样本的副本可以共享只读像素缓冲。同步分发运行在发布方调用回调的线程里，耗时的订阅者会延长这次发布。接入实际设备时，应用需要根据消费者的工作量决定是否在该消费者侧排队。

关闭时先让数据源 `Stop()`，等待回调停止，再重置或销毁消费模块。应用应在回调存活期间保留分发器及其引用的模块。`Reset()` 清空缓存，读取返回 `Missing`。如果仍有新样本送到，模块会从新样本重新建立缓存。 [数据源接口](../../libs/core/include/core/data_source.hpp) · [状态估计接口](../../modules/state_estimator/include/state_estimator.hpp)

## 3. 对照一个模块接一个或多个数据源

两个案例各创建一个 `estimator`，由 YAML 决定它接几路输入。`pose` 是必需输入，`imu` 是可选输入。校验器分别核对 `ExternalPose` 和 `ImuSample`，分发器用 `estimator.pose` 和 `estimator.imu` 找到两个回调。两个回调引用的是同一个 C++ 对象。

```text
一对一
  pose_fixture ── synthetic.pose ──→ estimator.pose ──→ UpdatePose()

一对多
  pose_fixture ── synthetic.pose ──→ estimator.pose ──→ UpdatePose() ┐
  imu_fixture  ── synthetic.imu  ──→ estimator.imu  ──→ UpdateImu()  ┘ 同一个估计器
```

在仓库根目录依次传入一对一和一对多的 YAML。

```bash
cmake -S . -B build
cmake --build build --target sample_routing_test
build/modules/runtime/sample_routing_test \
  modules/runtime/test/sample_routing_one_to_one.yaml \
  modules/runtime/test/sample_routing_two_sources.yaml
```

| 案例 | 同一个估计器的 `pose` 输入 | 同一个估计器的 `imu` 输入 |
| --- | --- | --- |
| 一个源 | 收到一次，位姿序号为 `7` | 收到零次，读取为 `Missing` |
| 两个源 | 收到一次，位姿序号为 `7` | 收到一次，IMU 序号为 `12` |

从 `TestRuntimeFlow()` 看第 1、2 步的配置加载和校验，再看 `TestEstimatorInputs()` 的第 3 至第 6 步。`UpdateImu()` 保存最近收到的原始 IMU 样本，`GetLatestImu()` 可以读取它。这个案例验证了两路样本各进各的缓存，以及重置会清空两路。 [一对一 YAML](../../modules/runtime/test/sample_routing_one_to_one.yaml) · [一对多 YAML](../../modules/runtime/test/sample_routing_two_sources.yaml) · [统一测试代码](../../modules/runtime/test/runtime_flow_test.cpp)

`runtime_config_check` 使用同一个测试文件，在输出绑定后返回。

## 4. SR11 多流录制、回放与诊断曲线

从仓库根目录执行。第一个 YAML 启用四路合成源（位姿、IMU、测距、图像），第二个 YAML 只把 `sources` 切换成单个 `replay` 数据源，下游 `estimator` 与 `observer` 的输入绑定完全不变。命令最后一个参数指定输出目录。 [四流合成配置](../../modules/replay/test/multi_stream_synthetic.yaml) · [多流回放配置](../../modules/replay/test/multi_stream_replay.yaml)

```bash
cmake -S . -B build -DEigen3_DIR=/home/cocla009/tools/env/share/eigen3/cmake
cmake --build build --target multi_stream_replay_test
build/modules/replay/multi_stream_replay_test \
  modules/replay/test/multi_stream_synthetic.yaml \
  modules/replay/test/multi_stream_replay.yaml \
  build/multi_stream_replay_demo
```

程序产出以下文件：

| 文件 | 内容 |
| --- | --- |
| `recording.yaml` | 统一串行入口 `SampleIngress` 按交付顺序记录的多流清单（`format_version: 2`）。包含 `streams` 声明和 `events` 交付时间线；每条事件记录 `delivery_mono_ns`、消息类型、完整样本头和载荷字段（四元数按 `[w, x, y, z]` 保存，支持全部 7 类 `SourceSample`） |
| `blobs/event_XXXXXX.bin` | 当记录包含 `ImageFrame` 或 `DepthFrame` 栅格像素时生成的相对路径原始二进制侧车文件（保留精确 `row_stride_bytes` 与像素编码；纯标量记录不生成此目录） |
| `diagnostics.csv` | 应用按统一时钟定时读取 `StateEstimator` 和 `EnvironmentObserver` 后导出的多流诊断曲线，包含 `time_s` 及位姿/IMU/测距/图像的序号、测量值、延迟、年龄和有效状态 |

`modules/replay/` 提供多流记录持久化（`SaveRecording` / `LoadRecording`）、通用 `ReplaySource` 与诊断导出（`FormatDiagnosticsCsv` / `SaveDiagnosticsCsv`）；`libs/core/include/core/clock.hpp` 提供实机 `HostMonotonicClock` 与回放 `VirtualClock`；`modules/runtime/` 的 `SampleIngress` 在统一串行入口完成取时、记录并调用 `SampleRouter::Dispatch()`。 [回放接口](../../modules/replay/include/replay_source.hpp) · [诊断导出](../../modules/replay/include/replay_diagnostics.hpp) · [联调入口](../../modules/replay/test/multi_stream_replay_test.cpp)

`ReplaySource::AdvanceTo()` 按 `delivery_mono_ns` 调度，交付前将 `VirtualClock` 推进至该事件时刻，全部到期事件交付后再推进至目标读取时刻；同交付时刻保持记录顺序，样本原有的 `capture_mono_ns`、`arrival_mono_ns` 和 `sequence` 保持原值。 [回放源码](../../modules/replay/src/replay_source.cpp)

在 PlotJuggler 中导入 `diagnostics.csv`，选择 `time_s` 作为横轴，即可同时查看 `pose_x_m`、`pose_age_ms`、`pose_validity`、`imu_wz_rad_s`、`range_distance_m`、`range_age_ms`、`range_validity` 与 `image_sequence`。`*_validity` 列的 `0`、`1`、`2` 依次表示 `Missing`、`Valid`、`Invalid`，缺失数值留空。测试验证 4 流合成源与落盘重载回放源的全部事件顺序、像素缓冲和诊断 CSV 逐字节一致。
