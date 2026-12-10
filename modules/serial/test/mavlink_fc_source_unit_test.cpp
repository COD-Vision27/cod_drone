#include "mavlink_fc_source.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

int failures = 0;

void Expect(bool condition, const char* description) {
    if (!condition) {
        std::cerr << "FAIL: " << description << '\n';
        ++failures;
    }
}

bool NearlyEqual(float actual, float expected, float epsilon = 1e-5f) {
    return std::fabs(actual - expected) <= epsilon;
}

std::vector<std::uint8_t> ToWireBytes(const mavlink::mavlink_message_t& packet) {
    std::vector<std::uint8_t> bytes(MAVLINK_MAX_PACKET_LEN);
    const std::uint16_t len = mavlink::mavlink_msg_to_send_buffer(bytes.data(), &packet);
    bytes.resize(len);
    return bytes;
}

mavlink::common::msg::SET_POSITION_TARGET_LOCAL_NED ParseVelocityFrame(
    const mavlink::mavlink_message_t& packet,
    bool& parsed) {
    airplan::serial::MavlinkParser parser;
    mavlink::mavlink_message_t received{};
    bool got_frame = false;
    parser.SetMessageCallback([&](const mavlink::mavlink_message_t& message) {
        received = message;
        got_frame = true;
    });

    const auto bytes = ToWireBytes(packet);
    parser.Feed(bytes.data(), bytes.size());
    parsed = got_frame &&
             received.msgid == mavlink::common::msg::SET_POSITION_TARGET_LOCAL_NED::MSG_ID &&
             received.sysid == packet.sysid &&
             received.compid == packet.compid;

    mavlink::common::msg::SET_POSITION_TARGET_LOCAL_NED decoded{};
    mavlink::MsgMap map(&received);
    decoded.deserialize(map);
    return decoded;
}

void TestLocalNedVelocityWithoutYaw() {
    airplan::serial::VelocitySetpoint setpoint;
    setpoint.vx_mps = 1.5;
    setpoint.vy_mps = -0.5;
    setpoint.vz_mps = -0.25;

    const auto packet = airplan::serial::MavlinkFlightControllerSource::EncodeVelocitySetpoint(
        setpoint, 123456, 1, 1, 255, 191);

    Expect(packet.msgid == mavlink::common::msg::SET_POSITION_TARGET_LOCAL_NED::MSG_ID,
           "velocity frame must use SET_POSITION_TARGET_LOCAL_NED (msgid 84)");
    Expect(packet.sysid == 255 && packet.compid == 191,
           "velocity frame must carry the configured sender identity");

    bool parsed = false;
    const auto decoded = ParseVelocityFrame(packet, parsed);
    Expect(parsed, "velocity frame must survive a MAVLink parser round trip");
    Expect(decoded.target_system == 1 && decoded.target_component == 1,
           "velocity target must be the autopilot (sysid=1, compid=1)");
    Expect(decoded.coordinate_frame ==
               static_cast<std::uint8_t>(mavlink::common::MAV_FRAME::LOCAL_NED),
           "body_frame=false must select MAV_FRAME_LOCAL_NED");
    Expect(decoded.type_mask == 0x0DC7,
           "velocity-only mask must ignore position/acceleration/yaw/yaw-rate (0x0DC7)");
    Expect(NearlyEqual(decoded.vx, 1.5f) && NearlyEqual(decoded.vy, -0.5f) &&
               NearlyEqual(decoded.vz, -0.25f),
           "velocity components must be encoded in m/s");
    Expect(NearlyEqual(decoded.x, 0.0f) && NearlyEqual(decoded.y, 0.0f) &&
               NearlyEqual(decoded.z, 0.0f),
           "ignored position components must be zero");
    Expect(NearlyEqual(decoded.yaw, 0.0f) && NearlyEqual(decoded.yaw_rate, 0.0f),
           "ignored yaw components must be zero");
}

void TestBodyFrameVelocityWithYaw() {
    airplan::serial::VelocitySetpoint setpoint;
    setpoint.vx_mps = 2.0;
    setpoint.body_frame = true;
    setpoint.yaw_rad = 1.25;

    const auto packet = airplan::serial::MavlinkFlightControllerSource::EncodeVelocitySetpoint(
        setpoint, 42, 1, 1, 1, 191);

    bool parsed = false;
    const auto decoded = ParseVelocityFrame(packet, parsed);
    Expect(parsed, "body-frame velocity frame must survive a parser round trip");
    Expect(decoded.coordinate_frame ==
               static_cast<std::uint8_t>(mavlink::common::MAV_FRAME::BODY_OFFSET_NED),
           "body_frame=true must select MAV_FRAME_BODY_OFFSET_NED");
    Expect(decoded.type_mask == 0x09C7,
           "mask with yaw control must be 0x09C7 (only yaw-rate ignored)");
    Expect(NearlyEqual(decoded.yaw, 1.25f), "yaw setpoint must be encoded in radians");
    Expect(NearlyEqual(decoded.vx, 2.0f), "body-frame forward velocity must be encoded");
}

void TestZeroVelocity() {
    airplan::serial::VelocitySetpoint setpoint;
    const auto packet = airplan::serial::MavlinkFlightControllerSource::EncodeVelocitySetpoint(
        setpoint, 0, 1, 1, 255, 191);

    bool parsed = false;
    const auto decoded = ParseVelocityFrame(packet, parsed);
    Expect(parsed, "zero velocity frame must survive a parser round trip");
    Expect(NearlyEqual(decoded.vx, 0.0f) && NearlyEqual(decoded.vy, 0.0f) &&
               NearlyEqual(decoded.vz, 0.0f),
           "zero velocity setpoint must encode zeros");
}

}  // namespace

int main() {
    TestLocalNedVelocityWithoutYaw();
    TestBodyFrameVelocityWithYaw();
    TestZeroVelocity();

    if (failures == 0) {
        std::cout << "MavlinkFlightControllerSource velocity encoding tests passed\n";
        return 0;
    }
    std::cerr << failures << " check(s) failed\n";
    return 1;
}
