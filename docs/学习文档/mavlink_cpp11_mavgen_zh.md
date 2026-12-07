# 使用 MAVLink C++11 库（mavgen）

`mavgen` 生成的 MAVLink C++11 库是一套纯头文件库，针对 RAM 和闪存有限的资源受限系统做了优化。

这套库在 MAVLink C 库上提供了一层轻量封装。它沿用 C 库的字节流解析、数据包成帧、通道管理和 MAVLink 1 互操作机制，例如 `mavlink_parse_char()` 仍然可用。C++ 层将每种消息表示为一个结构体，通过其 `serialize()` 和 `deserialize()` 方法读写载荷。用 C 接口时，同类操作通过独立的打包函数和解码函数完成。C++ 接口位于 `mavlink` 命名空间下。

本文介绍如何生成和集成这套库，以及如何收发消息、接入消息签名并与 MAVLink 1 设备通信。[英文原文《Using C++ 11 (mavgen)》](https://mavlink.io/en/mavgen_cpp/)

## 获取 MAVLink C++11 库

MAVLink C 库有可直接下载的预生成仓库。C++11 库需要先安装 `mavgen`，然后使用 `--lang=C++11` 为所需的方言（dialect）生成头文件。方言由 XML 文件定义，规定了消息、枚举以及它引用的其他方言。生成的头文件可以放在项目树中的任意位置。[安装 MAVLink 工具链](https://mavlink.io/en/getting_started/installation.html) · [生成 MAVLink 库](https://mavlink.io/en/getting_started/generate_libraries.html)

## 将库加入 C++ 项目

假设生成的 MAVLink 头文件位于 `generated/include/mavlink/`。使用 `common` 方言时，在 C++ 源文件中包含该方言的入口头文件。

```cpp
#include <mavlink/common/common.hpp>
```

入口头文件会引入该方言定义的全部消息，以及该方言所引用的其他方言的头文件。继承自 C 层的成帧和解析函数位于 `mavlink` 命名空间下，例如 `mavlink::mavlink_parse_char()`。每个方言各有一个子命名空间，例如 `mavlink::common`。消息和枚举位于定义它们的方言命名空间下。

> [!WARNING]
> 项目只应直接包含一个方言的入口头文件。如果需要使用多个方言中的消息，请创建一个父方言 XML 文件，由它引用所需方言，再包含这个父方言生成的入口头文件。

> [!TIP]
> 请通过方言入口引入消息头文件。自行生成头文件时，把生成位置的相应上级目录加入 C++ 编译器的头文件搜索路径。

编译时至少启用 C++11。下面的 `-I generated/include` 对应 `#include` 中 `mavlink/` 的上一级目录。

```sh
g++ -std=c++11 ... -I generated/include ...
```

## 将库加入 CMake 项目

在 MAVLink 源码目录中配置 CMake，将 `common` 方言的 MAVLink 2.0 头文件安装到本地 `install` 目录。

```sh
cmake -Bbuild -H. -DCMAKE_INSTALL_PREFIX=install -DMAVLINK_DIALECT=common -DMAVLINK_VERSION=2.0
cmake --build build --target install
```

`MAVLINK_ENABLE_CXX` 默认开启。启用时，同一次安装会生成并安装 C 头文件（`*.h`）和 C++11 头文件（`*.hpp`）。

在自己的 `CMakeLists.txt` 中用 `find_package()` 查找 MAVLink，再将程序目标链接到 `MAVLink::mavlink`。

```cmake
find_package(MAVLink REQUIRED)

add_executable(my_program my_program.cpp)
target_compile_features(my_program PRIVATE cxx_std_11)

target_link_libraries(my_program PRIVATE MAVLink::mavlink)
```

配置自己的项目时，通过 `CMAKE_PREFIX_PATH` 告诉 CMake MAVLink 安装在哪里。以下命令假设 `mavlink` 和 `my_program` 是同级目录，实际使用时可按项目结构调整路径。

```sh
cd ../my_program
cmake -Bbuild -H. -DCMAKE_PREFIX_PATH=../mavlink/install
```

## 编译警告

### `-Waddress-of-packed-member`

编译包含 MAVLink 头文件的源码时，可能看到类似的警告。

```text
mavlink/common/../mavlink_helpers.h:86:24: warning: taking address of packed member of ‘__mavlink_message’ may result in an unaligned pointer value [-Waddress-of-packed-member]
   86 |  crc_accumulate_buffer(&msg->checksum, _MAV_PAYLOAD(msg), msg->len);
```

这条警告表示，对紧凑布局（`packed`）结构体的成员取地址，得到的指针可能没有按该成员类型的要求对齐。在要求对齐的硬件上，经由这个指针访问成员可能触发硬件异常（HardFault）。原文指出，多数常用于运行 MAVLink 的架构并不会因此触发异常，可以用 `-Wno-address-of-packed-member` 屏蔽这条编译警告。

> [!NOTE]
> Cortex-M0 及其他部分平台已报告过此类未对齐访问导致的 HardFault。如果在其他硬件上遇到同样的问题，可以向 `ArduPilot/pymavlink` 提交问题。[Cortex-M0 问题报告](https://github.com/ArduPilot/pymavlink/issues/5) · [其他平台的讨论](https://github.com/ArduPilot/pymavlink/issues/836) · [pymavlink 问题跟踪](https://github.com/ArduPilot/pymavlink/issues)

## MAVLink 1 兼容性

C++11 生成器始终生成 MAVLink 2 头文件。旧版 `c_library_v1` 只支持 MAVLink 1，且没有对应的 C++11 版本。用 MAVLink 2 头文件编译的 C++ 程序依然可以与仅支持 MAVLink 1 的系统通信。收发 MAVLink 1 帧的做法沿用 C 库，并可按通道配置发送格式。参见下文的「与 MAVLink 1 系统协作」。[旧版 `c_library_v1`](https://github.com/mavlink/c_library_v1)

## 多路数据流与通道

MAVLink 用「通道」（channel）区分同一程序中的多路独立数据流。通道是库内部的逻辑编号，库按编号维护各自的接收状态、缓冲区和发送状态。收发时要为每一路数据流使用对应的通道。

Windows、Linux 和 macOS 上默认最多有 16 个通道，其他系统默认最多有 4 个。可以用 `MAVLINK_COMM_NUM_BUFFERS` 修改通道及其通信缓冲区的数量。例如，在内存很紧张且只处理一路数据流的设备上，可以将它设为 `1`。

只有一路 MAVLink 数据流时，使用 `mavlink::MAVLINK_COMM_0`，也就是通道 0。

## 接收消息

接收和解码分两步。

1. **解析数据包。** 将字节流逐字节交给解析器，得到代表完整数据包的 `mavlink::mavlink_message_t` 对象。
2. **解码消息载荷。** 根据数据包中的消息 ID 选择对应的生成结构体，再反序列化载荷。结构体字段与 XML 消息定义中的字段对应。

### 解析数据包

`mavlink::mavlink_parse_char()` 来自 `mavlink_helpers.h`，每次处理一个字节。函数返回 `0` 时，本次调用没有产出可用的完整数据包，例如数据包还未接收完毕（`MAVLINK_FRAMING_INCOMPLETE`）。返回 `1`（`MAVLINK_FRAMING_OK`）时，`r_message` 指向的对象中有可供处理的完整数据包。解析过程中，`r_mavlink_status` 指向的对象会收到通道的解析状态与统计信息。

```cpp
MAVLINK_HELPER uint8_t mavlink_parse_char(uint8_t chan, uint8_t c, mavlink_message_t* r_message, mavlink_status_t* r_mavlink_status)
```

| 参数 | 含义 |
| --- | --- |
| `uint8_t chan` | 当前数据流使用的通道编号。 |
| `uint8_t c` | 本次要解析的单个字节。 |
| `mavlink_message_t* r_message` | 指向调用方提供的消息对象，供函数写入解析结果。返回 `1` 后可读取完整消息。 |
| `mavlink_status_t* r_mavlink_status` | 指向调用方提供的状态对象。可通过 `parse_state` 查看当前解析阶段。 |

> [!NOTE]
> **译注**　原文提到 `msg_received` 和失败时的 `NULL`。在当前 `pymavlink` 实现中，`msg_received` 属于解析器内部状态，函数只将 `parse_state` 等部分字段复制到调用方提供的状态对象。应用应以返回值为准。数据包尚未接收完毕，或 CRC 校验、签名验证失败时，`mavlink_parse_char()` 都可以返回 `0`。`r_message` 是调用方传入的输出指针。[解析函数实现](https://github.com/ArduPilot/pymavlink/blob/master/generator/C/include_v2.0/mavlink_helpers.h)

下面的片段展示了典型用法。假设 `buffer` 和 `num_bytes_read` 来自一次套接字（例如 `socket_fd`）或串口读取。每解析出一个完整数据包，示例就打印消息 ID、序列号、来源组件 ID 和来源系统 ID。

```cpp
#include <mavlink/common/common.hpp>

mavlink::mavlink_status_t status;
mavlink::mavlink_message_t message;
int chan = mavlink::MAVLINK_COMM_0;

for (int i = 0; i < num_bytes_read; ++i) {
    if (mavlink::mavlink_parse_char(chan, buffer[i], &message, &status) == 1) {
        printf("Received message with ID %d, sequence: %d from component %d of system %d\n",
               message.msgid, message.seq, message.compid, message.sysid);
        // 在这里解码消息载荷。
    }
}
```

> [!WARNING]
> C++11 生成的头文件只声明 `mavlink::mavlink_get_msg_entry()`，应用程序需要提供该函数的定义。`mavlink_parse_char()` 通过它按消息 ID 查询消息长度和 CRC 额外值（CRC extra）。调用解析器的程序如果遗漏该定义，会在链接阶段报错。

可以直接查询所用方言生成的 `MESSAGE_ENTRIES`。这个表按消息 ID 排序。下面采用 UDP 示例中的线性查找方式，匹配成功时返回对应表项，未知消息 ID 返回 `nullptr`。[C++ UDP 示例](https://mavlink.io/en/mavgen_cpp/example_cpp_udp.html)

```cpp
namespace mavlink {

const mavlink_msg_entry_t* mavlink_get_msg_entry(uint32_t msgid)
{
    for (const auto& entry : common::MESSAGE_ENTRIES) {
        if (entry.msgid == msgid) {
            return &entry;
        }
    }
    return nullptr;
}

} // namespace mavlink
```

### 解码载荷

`mavlink::mavlink_message_t` 保存 MAVLink 数据包中的字段，例如消息 ID `msgid` 和序列化载荷 `payload64`。要读取某种消息的具体字段，可以按 `msgid` 写一个 `switch`，创建对应的生成结构体，用数据包构造 `mavlink::MsgMap`，然后把它传给该结构体的 `deserialize()`。

> [!NOTE]
> **译注**　原文使用 `mavlink::common::msg::GLOBAL_POSITION_INT`。当前定义将 `GLOBAL_POSITION_INT` 放在 `standard.xml`，由 `common.xml` 引入。以下示例采用当前生成的 `mavlink::standard::msg::GLOBAL_POSITION_INT`，仍可通过 `common.hpp` 使用。如果使用较旧的方言定义，请以本地生成的命名空间为准。[`GLOBAL_POSITION_INT` 消息定义](https://mavlink.io/en/messages/standard.html#GLOBAL_POSITION_INT)

```cpp
if (mavlink::mavlink_parse_char(chan, byte, &message, &status) == 1) {
    switch (message.msgid) {
    case mavlink::standard::msg::GLOBAL_POSITION_INT::MSG_ID:
        {
            // 将整个载荷反序列化到生成的结构体。
            mavlink::standard::msg::GLOBAL_POSITION_INT global_position;
            mavlink::MsgMap map(&message);
            global_position.deserialize(map);
        }
        break;
    default:
        break;
    }
}
```

每个生成的消息结构体都包含与 XML 定义对应的字段，以及成帧层使用的静态常量。下面用 `GLOBAL_POSITION_INT` 展示其中的主要成员。`MSG_ID` 是消息 ID，`LENGTH` 是包含扩展字段时的完整载荷长度，`MIN_LENGTH` 是不含扩展字段的载荷长度，`CRC_EXTRA` 是计算校验值时使用的消息专属附加字节。

```cpp
namespace mavlink {
namespace standard {
namespace msg {

struct GLOBAL_POSITION_INT : mavlink::Message {
    static constexpr msgid_t MSG_ID = 33;
    static constexpr size_t LENGTH = 28;
    static constexpr size_t MIN_LENGTH = 28;
    static constexpr uint8_t CRC_EXTRA = 104;

    uint32_t time_boot_ms; /*< [ms] 时间戳，自系统启动起经过的时间。 */
    int32_t lat;           /*< [degE7] 纬度，单位为度，编码值放大 10^7 倍。 */
    int32_t lon;           /*< [degE7] 经度，单位为度，编码值放大 10^7 倍。 */
    int32_t alt;           /*< [mm] 相对于平均海平面（MSL）的高度。 */
    int32_t relative_alt;  /*< [mm] 相对于返航点（home）的高度。 */
    int16_t vx;            /*< [cm/s] 地速的 X 分量，向北为正。 */
    int16_t vy;            /*< [cm/s] 地速的 Y 分量，向东为正。 */
    int16_t vz;            /*< [cm/s] 速度的 Z 分量，向下为正。 */
    uint16_t hdg;          /*< [cdeg] 飞行器航向（偏航角），单位为百分之一度。 */

    void serialize(MsgMap& map) const override { ... }
    void deserialize(MsgMap& map) override { ... }
};

} // namespace msg
} // namespace standard
} // namespace mavlink
```

C 接口提供读取单个字段的函数。C++ 接口中，先反序列化整个结构体，再直接读取需要的字段，例如 `global_position.lat`。

### 解码命令

MAVLink 命令以 `MAV_CMD` 枚举值标识，并由 `COMMAND_INT` 或 `COMMAND_LONG` 消息承载。

解析这两种消息的步骤与解析其他消息一致。先在 `switch` 中匹配 `mavlink::common::msg::COMMAND_INT::MSG_ID` 或 `mavlink::common::msg::COMMAND_LONG::MSG_ID`，再将载荷反序列化到对应的生成结构体。

> [!NOTE]
> `COMMAND_INT` 中第 5 和第 6 个命令参数分别放在 `x`、`y` 字段中，类型为 `int32_t`。第 7 个参数 `z` 仍然是 `float`。它还包含 `frame` 字段，用于指定位置参数所用的坐标参考系。`COMMAND_LONG` 的七个参数均为 `float`。这里按消息定义校正了原文的参数编号。[`COMMAND_INT` 消息定义](https://mavlink.io/en/messages/common.html#COMMAND_INT) · [`COMMAND_LONG` 消息定义](https://mavlink.io/en/messages/common.html#COMMAND_LONG)

要识别具体命令，将解码后结构体的 `command` 字段转换成 `mavlink::common::MAV_CMD`，再用 `switch` 按枚举值分派。命令参数的解释和命令的执行逻辑由应用程序实现。

### 额外检查

可定义 `MAVLINK_CHECK_MESSAGE_LENGTH` 来启用接收消息的长度检查，以便尽早识别无效消息。容易出现字节丢失或多出字节的传输介质可以使用此选项，例如信号时强时弱的无线链路。只有在确定通道上出现的消息类型都在生成头文件中定义时，才启用这项检查。

## 发送消息

发送消息时，先填写生成的消息结构体，再把它序列化为 `mavlink::mavlink_message_t`。随后调用成帧函数填入包头并计算 CRC，最后将数据包转换为字节序列，交给 UART、UDP 套接字等传输接口。

```cpp
// 填写生成的 HEARTBEAT 结构体。
mavlink::minimal::msg::HEARTBEAT heartbeat;
heartbeat.type = static_cast<uint8_t>(mavlink::minimal::MAV_TYPE::GENERIC);
heartbeat.autopilot = static_cast<uint8_t>(mavlink::minimal::MAV_AUTOPILOT::GENERIC);
heartbeat.base_mode = 0;
heartbeat.custom_mode = 0;
heartbeat.system_status = static_cast<uint8_t>(mavlink::minimal::MAV_STATE::STANDBY);

// 将消息序列化到 mavlink_message_t。
mavlink::mavlink_message_t message;
mavlink::MsgMap map(message);
heartbeat.serialize(map);

// 完成成帧。此时写入系统 ID、组件 ID 和序列号，并计算 CRC。
mavlink::mavlink_finalize_message_chan(
    &message,
    system_id,
    static_cast<uint8_t>(mavlink::minimal::MAV_COMPONENT::COMP_ID_PERIPHERAL),
    mavlink::MAVLINK_COMM_0,
    heartbeat.MIN_LENGTH,
    heartbeat.LENGTH,
    heartbeat.CRC_EXTRA);

// 将数据包转换为要发送的字节序列。
uint8_t buffer[MAVLINK_MAX_PACKET_LEN];
const int len = mavlink::mavlink_msg_to_send_buffer(buffer, &message);
// 将 buffer[0..len) 写入所用的传输接口，例如 UART 或 UDP 套接字。
```

`mavlink_finalize_message_chan()` 直接接收消息结构体提供的 `MIN_LENGTH`、`LENGTH` 和 `CRC_EXTRA`，因此发送时可从该消息类型取值，省去额外查表。

`MAV_TYPE`、`MAV_AUTOPILOT` 等枚举在 C++11 接口中采用作用域枚举（`enum class`）。当结构体字段的类型是 `uint8_t` 时，需用 `static_cast<uint8_t>` 将枚举值写入字段。读取字段并与枚举值比较时，可以用 `static_cast` 将其转回对应的枚举类型。

## 消息签名

消息签名为 MAVLink 2 提供来源认证，让接收方能够验证消息是否来自受信任的来源。C++11 库沿用其底层 C 库的签名机制。应用可以按照《C 消息签名》完成所需的配置与逻辑，并通过 `mavlink::` 命名空间调用相应函数。[消息签名机制](https://mavlink.io/en/guide/message_signing.html) · [C 消息签名](https://mavlink.io/en/mavgen_c/message_signing_c.html)

## 连接与心跳

发送和接收哪些消息取决于通信双方的功能。多数系统使用的通用消息记录在 `common.xml` 的消息参考中。MAVLink 还定义了多种微服务（microservices），用于约定一组消息如何交互。[通用消息集 `common.xml`](https://mavlink.io/en/messages/common.html) · [微服务](https://mavlink.io/en/services/index.html)

MAVLink 组件至少应实现 `HEARTBEAT` 心跳与连接协议。其他组件通过心跳获知该组件是否在线，并将相关信息用于路由。[心跳与连接协议](https://mavlink.io/en/services/heartbeat.html) · [MAVLink 路由](https://mavlink.io/en/guide/routing.html)

## 与 MAVLink 1 系统协作

以下示例使用 MAVLink 2 的 C++11 头文件与支持 MAVLink 1 的系统通信。

### 版本握手与协商

通信双方可以先通过握手了解彼此支持的 MAVLink 版本，再协商当前通道使用的版本。[MAVLink 版本与握手](https://mavlink.io/en/guide/mavlink_version.html)

### 发送和接收 MAVLink 1 数据包

库默认使用 MAVLink 2 帧格式发送数据包。要让某个通道以 MAVLink 1 格式发包，可以修改该通道状态对象的 `flags` 字段。下面的代码将通道 0 后续发出的数据包设为 MAVLink 1 格式。

> [!NOTE]
> **译注**　以下代码按生成头文件校订了宏的写法。`MAVLINK_STATUS_FLAG_OUT_MAVLINK1`、`MAVLINK_STATUS_FLAG_IN_MAVLINK1` 和 `MAVLINK_STX_MAVLINK1` 都是预处理宏，使用时省略 `mavlink::` 前缀。通道枚举值和函数仍位于 `mavlink` 命名空间下。[标志位和帧起始标记的定义](https://github.com/ArduPilot/pymavlink/blob/master/generator/C/include_v2.0/mavlink_types.h)

```cpp
mavlink::mavlink_status_t* chan_state = mavlink::mavlink_get_channel_status(mavlink::MAVLINK_COMM_0);
chan_state->flags |= MAVLINK_STATUS_FLAG_OUT_MAVLINK1;
```

解析器会自动识别收到的 MAVLink 1 帧。如需判断某个数据包使用的帧格式，可以读取 `message.magic`，也就是数据包的起始标记。

```cpp
if (message.magic == MAVLINK_STX_MAVLINK1) {
    printf("This is a MAVLink 1 message\n");
}
```

大多数情况下，应用可以沿用同一套消息处理逻辑。MAVLink 1 与 MAVLink 2 共用 XML 消息定义，解析器处理帧格式，应用按消息 ID 解码载荷。

> [!NOTE]
> MAVLink 1 的消息 ID 必须小于 `256`。消息 ID 为 `256` 或更大的消息无法用 MAVLink 1 帧接收。

如果发现通信对端发送了 MAVLink 2 数据包，原文建议将该通道的发送格式切换到 MAVLink 2。最简单的做法是检查最近收到的数据包使用的版本。以下示例沿用前面取得的 `chan_state`，将 `buf[i]` 作为当前字节交给同一个通道的解析器。

```cpp
if (mavlink::mavlink_parse_char(mavlink::MAVLINK_COMM_0, buf[i], &message, &status)) {
    // 检查收到的有效数据包是否采用 MAVLink 2 帧格式。
    if (!(mavlink::mavlink_get_channel_status(mavlink::MAVLINK_COMM_0)->flags & MAVLINK_STATUS_FLAG_IN_MAVLINK1)) {
        // 清除发送 MAVLink 1 的标志，切换为发送 MAVLink 2。
        chan_state->flags &= ~(MAVLINK_STATUS_FLAG_OUT_MAVLINK1);
    }
}
```
