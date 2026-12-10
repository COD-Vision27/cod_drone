#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include <mavlink/ardupilotmega/ardupilotmega.hpp>

namespace airplan::serial {

class MavlinkParser {
public:
    using MessageCallback = std::function<void(const mavlink::mavlink_message_t&)>;

    MavlinkParser() = default;
    ~MavlinkParser() = default;

    void Reset();
    void Feed(const uint8_t* data, std::size_t size);

    void SetMessageCallback(MessageCallback cb) { callback_ = std::move(cb); }

private:
    mavlink::mavlink_message_t rx_{};     // 正在解析的帧，必须跨 Feed 保留
    mavlink::mavlink_status_t status_{};  // 解析状态，必须跨 Feed 保留
    MessageCallback callback_;
};

}  // namespace airplan::serial
