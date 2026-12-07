#include "../include/mavlink_parser.hpp"


namespace mavlink {

const mavlink_msg_entry_t* mavlink_get_msg_entry(uint32_t msgid) {
    for (const auto& entry : common::MESSAGE_ENTRIES) {
        if (entry.msgid == msgid) {
            return &entry;
        }
    }
    return nullptr;
}

}  // namespace mavlink




namespace airplan::serial{
    void HandleMessage(const mavlink::mavlink_message_t& message,
                   const MavlinkParser::MessageCallback& cb) {


        switch (message.msgid) {
            
        case mavlink::standard::msg::GLOBAL_POSITION_INT::MSG_ID: {
            mavlink::standard::msg::GLOBAL_POSITION_INT pos{};
            mavlink::MsgMap map(&message);
            pos.deserialize(map);
            // TODO: 更新状态 / 转发
            break;
        }
        default:
            break;
        }

        if (cb) {
            cb(message);   // 原始帧也给上层一份，方便扩展
        }
    }
    
    void MavlinkParser::Feed(const uint8_t* data, const std::size_t& size) {
        if (data == nullptr || size == 0) {
            return;
        }

        for (std::size_t i = 0; i < size; ++i) {
            mavlink::mavlink_message_t message;
            const uint8_t result = mavlink::mavlink_parse_char_buffer(
                &rx_, &status_, data[i], &message, nullptr);

            if (result == 1) {
                HandleMessage(message, callback_);
            }
        }
    }


}  // namespace airplan::serial
