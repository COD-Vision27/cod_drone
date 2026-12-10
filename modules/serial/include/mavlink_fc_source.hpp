#pragma once

#include "core/clock.hpp"
#include "core/data_source.hpp"
#include "core/serial_config.hpp"
#include "mavlink_parser.hpp"
#include "serial.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace airplan::serial {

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

private:
    void ValidateConfig() const;
    void ReadLoop();
    void OnMavlinkMessage(const mavlink::mavlink_message_t& message);
    void EmitSample(core::SourceSample sample);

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

    std::uint64_t imu_seq_ = 0;
    std::uint64_t feedback_seq_ = 0;
    std::uint64_t range_seq_ = 0;

    std::optional<std::string> last_flight_mode_;
    std::optional<bool> last_armed_;
    std::optional<bool> last_estimator_healthy_;
};

}  // namespace airplan::serial
