#include "codlog/codlog.hpp"
#pragma once
#include <mavlink/common/common.hpp>

namespace airplan::serial{

class MavlinkParser{
public:
    MavlinkParser();

    ~MavlinkParser();

    void Feed(const uint8_t* data, const std::size_t& size);

    using MessageCallback =
        std::function<void(const mavlink::mavlink_message_t&)>;

    void SetMessageCallback(MessageCallback cb) {
        callback_ = std::move(cb);
    }


private:
    mavlink::mavlink_message_t rx_{};       // 正在解析的帧，必须跨 Feed 保留
    mavlink::mavlink_status_t status_{};    // 解析状态，必须跨 Feed 保留
    MessageCallback callback_;

};



}