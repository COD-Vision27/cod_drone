#pragma once

#include "core/clock.hpp"
#include "core/data_source.hpp"
#include "core/serial_config.hpp"
#include "mavlink_parser.hpp"
#include "serial.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace airplan::serial {

// Velocity-only setpoint for ArduPilot GUIDED mode (SET_POSITION_TARGET_LOCAL_NED).
// LOCAL_NED: vx = North, vy = East, vz = Down. BODY_OFFSET_NED: vx = Forward,
// vy = Right, vz = Down. In both frames a positive vz descends; climbing is negative.
struct VelocitySetpoint {
    double vx_mps = 0.0;
    double vy_mps = 0.0;
    double vz_mps = 0.0;
    bool body_frame = false;
    // When unset, yaw is left uncontrolled (type_mask ignores yaw and yaw_rate).
    std::optional<double> yaw_rad;
};

struct MavlinkFlightControllerConfig {
    core::SerialConfig serial{};
    // When true, Start() opens the serial device and runs a background reader thread.
    // Set false for deterministic byte-feed tests via FeedBytes().
    bool open_serial_on_start = true;
    std::string imu_source_id = "fc.imu";
    std::string feedback_source_id = "fc.feedback";
    std::string range_source_id = "fc.range";
    std::string body_frame_id = "fc_body_frd";
    // 0 accepts any autopilot system ID; nonzero filters to the matching MAVLink sysid.
    std::uint8_t target_system_id = 0;
    bool include_range_stream = true;

    // MAVLink identity used when the companion computer sends commands to the autopilot.
    std::uint8_t sender_system_id = 255;
    std::uint8_t sender_component_id = 191;  // MAV_COMP_ID_ONBOARD_COMPUTER
    std::uint8_t target_component_id = 1;    // MAV_COMP_ID_AUTOPILOT1
};

// ArduCopter MAVLink 2.0 flight controller DataSource.
// Publishes ImuSample (SCALED_IMU / HIGHRES_IMU), FlightControllerFeedback (HEARTBEAT / EKF_STATUS_REPORT),
// and optionally RangeSample (DISTANCE_SENSOR).
// Capture times stay absent (std::nullopt) until host-to-FC clock mapping is established (SR02).
class MavlinkFlightControllerSource final : public core::DataSource {
public:
    explicit MavlinkFlightControllerSource(MavlinkFlightControllerConfig config);
    MavlinkFlightControllerSource(MavlinkFlightControllerConfig config, const core::Clock& clock);
    ~MavlinkFlightControllerSource() override;

    MavlinkFlightControllerSource(const MavlinkFlightControllerSource&) = delete;
    MavlinkFlightControllerSource& operator=(const MavlinkFlightControllerSource&) = delete;

    [[nodiscard]] std::vector<core::SourceCapability> Capabilities() const override;
    void Start(SampleCallback on_sample) override;
    void Stop() override;

    // Feeds raw MAVLink wire bytes directly (useful for offline/unit testing when open_serial_on_start is false).
    void FeedBytes(const std::uint8_t* data, std::size_t size);

    // Decodes an ArduCopter HEARTBEAT custom_mode value into a readable flight mode name.
    [[nodiscard]] static std::string DecodeArduCopterMode(std::uint32_t custom_mode);

    // GUIDED-mode velocity control. The caller must keep sending at 10-50 Hz:
    // ArduPilot brakes/hovers when no new target arrives within GUID_TIMEOUT (3 s default).
    // Requires the autopilot to be armed and in GUIDED mode with a healthy position/velocity estimate.
    bool SendVelocitySetpoint(const VelocitySetpoint& setpoint);

    // MAV_CMD_DO_SET_MODE -> ArduCopter GUIDED. A COMMAND_ACK is logged by OnMavlinkMessage.
    bool SetGuidedMode();

    // MAV_CMD_COMPONENT_ARM_DISARM. param2 stays 0 so normal pre-arm checks still apply.
    bool SetArmed(bool arm);

    // MAV_CMD_SET_MESSAGE_INTERVAL: ask the autopilot to stream a message at interval_us.
    // Non-actuating command, suitable for verifying the companion -> FC direction.
    bool RequestMessageInterval(std::uint32_t message_id, std::uint32_t interval_us);

    // Pure encoder exposed for offline (CPU-only) tests. Does not touch the serial port.
    [[nodiscard]] static mavlink::mavlink_message_t EncodeVelocitySetpoint(
        const VelocitySetpoint& setpoint,
        std::uint32_t time_boot_ms,
        std::uint8_t target_system,
        std::uint8_t target_component,
        std::uint8_t sender_system_id,
        std::uint8_t sender_component_id);

private:
    void ValidateConfig() const;
    void ReadLoop();
    void OnMavlinkMessage(const mavlink::mavlink_message_t& message);
    void EmitSample(core::SourceSample sample);

    // Caller must hold write_mutex_ and have verified serial_ is open.
    bool WritePacketLocked(const mavlink::mavlink_message_t& packet);
    bool SendMessage(const mavlink::Message& message);
    bool SendCommandLong(std::uint8_t target_system,
                         std::uint16_t command,
                         float p1 = 0.0f,
                         float p2 = 0.0f,
                         float p3 = 0.0f,
                         float p4 = 0.0f,
                         float p5 = 0.0f,
                         float p6 = 0.0f,
                         float p7 = 0.0f);

    void HandleHeartbeat(const mavlink::mavlink_message_t& message, std::int64_t arrival_mono_ns);
    void HandleEkfStatus(const mavlink::mavlink_message_t& message, std::int64_t arrival_mono_ns);
    void HandleScaledImu(const mavlink::mavlink_message_t& message, std::int64_t arrival_mono_ns);
    void HandleHighresImu(const mavlink::mavlink_message_t& message, std::int64_t arrival_mono_ns);
    void HandleDistanceSensor(const mavlink::mavlink_message_t& message, std::int64_t arrival_mono_ns);

    MavlinkFlightControllerConfig config_;
    core::HostMonotonicClock default_clock_;
    const core::Clock& clock_;
    MavlinkParser parser_;
    std::optional<Serial> serial_;
    std::thread reader_thread_;
    std::atomic<bool> running_{false};
    SampleCallback on_sample_;

    // Serializes outgoing frames; Stop() uses the same mutex before closing the port.
    std::mutex write_mutex_;
    // Autopilot sysid learned from HEARTBEAT; used as target_system for outgoing commands.
    std::atomic<std::uint8_t> peer_system_id_{1};

    std::uint64_t imu_seq_ = 0;
    std::uint64_t feedback_seq_ = 0;
    std::uint64_t range_seq_ = 0;

    std::optional<std::string> last_flight_mode_;
    std::optional<bool> last_armed_;
    std::optional<bool> last_estimator_healthy_;
};

}  // namespace airplan::serial
