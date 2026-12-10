#include "mavlink_parser.hpp"

namespace mavlink {

const mavlink_msg_entry_t* mavlink_get_msg_entry(uint32_t msgid) {
    for (const auto& entry : ardupilotmega::MESSAGE_ENTRIES) {
        if (entry.msgid == msgid) {
            return &entry;
        }
    }
    return nullptr;
}

}  // namespace mavlink

namespace airplan::serial {

void MavlinkParser::Reset() {
    rx_ = {};
    status_ = {};
}

void MavlinkParser::Feed(const uint8_t* data, std::size_t size) {
    if (data == nullptr || size == 0) {
        return;
    }

    for (std::size_t i = 0; i < size; ++i) {
        mavlink::mavlink_message_t message{};
        const uint8_t result = mavlink::mavlink_parse_char_buffer(&rx_, &status_, data[i], &message, nullptr);
        if (result == 1 && callback_) {
            callback_(message);
        }
    }
}

}  // namespace airplan::serial
