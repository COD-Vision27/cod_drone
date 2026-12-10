#include "mavlink_fc_source.hpp"

#include "codlog/codlog.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

constexpr double kStandardGravityMps2 = 9.80665;
constexpr double kMilliGToMps2 = 1e-3 * kStandardGravityMps2;
constexpr double kMilliRadToRad = 1e-3;
constexpr double kCmToMeters = 0.01;
constexpr std::int64_t kNsPerMs = 1'000'000LL;
constexpr std::int64_t kNsPerUs = 1'000LL;

// SET_POSITION_TARGET_LOCAL_NED type_mask bits (1 = ignore dimension).
constexpr std::uint16_t kIgnorePositionMask = 0x0007;       // bits 0-2
constexpr std::uint16_t kIgnoreAccelerationMask = 0x01C0;   // bits 6-8
constexpr std::uint16_t kIgnoreYawMask = 0x0400;            // bit 10
constexpr std::uint16_t kIgnoreYawRateMask = 0x0800;        // bit 11

std::uint32_t HostBootMilliseconds() {
    return static_cast<std::uint32_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

std::optional<std::int64_t> MicrosecondsToNs(std::uint64_t time_usec) {
    constexpr auto kMaxUsec = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max() / kNsPerUs);
    if (time_usec > kMaxUsec) {
        return std::nullopt;
    }
    return static_cast<std::int64_t>(time_usec) * kNsPerUs;
}

std::optional<Eigen::Vector3d> DecodeSensorDirectionFrd(std::uint8_t orientation,
                                                        const std::array<float, 4>& custom_q_wxyz) {
    using Orientation = mavlink::common::MAV_SENSOR_ORIENTATION;
    switch (static_cast<Orientation>(orientation)) {
        case Orientation::ROTATION_NONE: return Eigen::Vector3d{1.0, 0.0, 0.0};
        case Orientation::ROTATION_YAW_90: return Eigen::Vector3d{0.0, 1.0, 0.0};
        case Orientation::ROTATION_YAW_180:
        case Orientation::ROTATION_PITCH_180: return Eigen::Vector3d{-1.0, 0.0, 0.0};
        case Orientation::ROTATION_YAW_270: return Eigen::Vector3d{0.0, -1.0, 0.0};
        case Orientation::ROTATION_PITCH_90: return Eigen::Vector3d{0.0, 0.0, -1.0};
        case Orientation::ROTATION_PITCH_270: return Eigen::Vector3d{0.0, 0.0, 1.0};
        case Orientation::ROTATION_CUSTOM: {
            const Eigen::Quaterniond q{custom_q_wxyz[0], custom_q_wxyz[1], custom_q_wxyz[2], custom_q_wxyz[3]};
            if (!q.coeffs().allFinite() || q.coeffs().isZero(0.0)) {
                return std::nullopt;
            }
            return (q.normalized() * Eigen::Vector3d::UnitX()).normalized();
        }
        default: return std::nullopt;
    }
}

bool IsEkfHealthy(const mavlink::ardupilotmega::msg::EKF_STATUS_REPORT& report) {
    using Flags = mavlink::ardupilotmega::EKF_STATUS_FLAGS;
    const auto has_flag = [&](Flags flag) {
        return (report.flags & static_cast<std::uint16_t>(flag)) != 0;
    };

    const bool attitude_ok = has_flag(Flags::ATTITUDE);
    const bool not_uninitialized = !has_flag(Flags::UNINITIALIZED);
    const bool not_const_pos = !has_flag(Flags::CONST_POS_MODE);
    const bool not_glitching = !has_flag(Flags::GPS_GLITCHING);
    const bool variances_finite = std::isfinite(report.velocity_variance) &&
                                  std::isfinite(report.pos_horiz_variance) &&
                                  std::isfinite(report.pos_vert_variance);
    // Per ardupilotmega.xml: below 0.5 is good, 0.5~0.79 is warning, >= 0.8 is bad.
    const bool variances_ok = variances_finite && report.velocity_variance < 0.8f &&
                              report.pos_horiz_variance < 0.8f && report.pos_vert_variance < 0.8f;
    return attitude_ok && not_uninitialized && not_const_pos && not_glitching && variances_ok;
}

}  // namespace

namespace airplan::serial {

MavlinkFlightControllerSource::MavlinkFlightControllerSource(MavlinkFlightControllerConfig config)
    : MavlinkFlightControllerSource(std::move(config), default_clock_) {}

MavlinkFlightControllerSource::MavlinkFlightControllerSource(MavlinkFlightControllerConfig config,
                                                             const core::Clock& clock)
    : config_(std::move(config)), clock_(clock) {
    ValidateConfig();
    parser_.SetMessageCallback([this](const mavlink::mavlink_message_t& msg) { OnMavlinkMessage(msg); });
}

MavlinkFlightControllerSource::~MavlinkFlightControllerSource() { Stop(); }

void MavlinkFlightControllerSource::ValidateConfig() const {
    if (config_.imu_source_id.empty() || config_.feedback_source_id.empty() || config_.body_frame_id.empty()) {
        throw std::invalid_argument("MavlinkFlightControllerSource requires non-empty imu/feedback stream IDs and body frame");
    }
    if (config_.include_range_stream && config_.range_source_id.empty()) {
        throw std::invalid_argument("MavlinkFlightControllerSource requires non-empty range_source_id when range stream is enabled");
    }
    if (config_.imu_source_id == config_.feedback_source_id ||
        (config_.include_range_stream &&
         (config_.range_source_id == config_.imu_source_id ||
          config_.range_source_id == config_.feedback_source_id))) {
        throw std::invalid_argument("MavlinkFlightControllerSource stream IDs must be distinct");
    }
}

std::vector<core::SourceCapability> MavlinkFlightControllerSource::Capabilities() const {
    std::vector<core::SourceCapability> caps{
        {core::SampleKind::Imu, config_.imu_source_id, config_.body_frame_id},
        {core::SampleKind::FlightControllerFeedback, config_.feedback_source_id, config_.body_frame_id},
    };
    if (config_.include_range_stream) {
        caps.push_back({core::SampleKind::Range, config_.range_source_id, config_.body_frame_id});
    }
    return caps;
}

void MavlinkFlightControllerSource::Start(SampleCallback on_sample) {
    if (running_.load(std::memory_order_acquire) || on_sample_ || !on_sample) {
        throw std::logic_error("Start requires a stopped flight controller source and a valid callback");
    }

    parser_.Reset();
    imu_seq_ = 0;
    feedback_seq_ = 0;
    range_seq_ = 0;
    peer_system_id_.store(1, std::memory_order_release);
    last_flight_mode_.reset();
    last_armed_.reset();
    last_estimator_healthy_.reset();
    on_sample_ = std::move(on_sample);

    if (config_.open_serial_on_start) {
        serial_.emplace(config_.serial);
        if (!serial_->open()) {
            serial_.reset();
            on_sample_ = {};
            throw std::runtime_error("Cannot open flight controller serial port '" + config_.serial.device + "'");
        }
        running_.store(true, std::memory_order_release);
        reader_thread_ = std::thread(&MavlinkFlightControllerSource::ReadLoop, this);
    } else {
        running_.store(true, std::memory_order_release);
    }
}

void MavlinkFlightControllerSource::Stop() {
    running_.store(false, std::memory_order_release);
    if (reader_thread_.joinable()) {
        reader_thread_.join();
    }
    if (serial_) {
        // Wait for an in-flight SendPacket() before invalidating the port.
        std::lock_guard<std::mutex> lock(write_mutex_);
        serial_->close();
        serial_.reset();
    }
    on_sample_ = {};
}

void MavlinkFlightControllerSource::FeedBytes(const std::uint8_t* data, std::size_t size) {
    if (!running_.load(std::memory_order_acquire)) {
        return;
    }
    parser_.Feed(data, size);
}

std::string MavlinkFlightControllerSource::DecodeArduCopterMode(std::uint32_t custom_mode) {
    using Mode = mavlink::ardupilotmega::COPTER_MODE;
    switch (static_cast<Mode>(custom_mode)) {
        case Mode::STABILIZE: return "STABILIZE";
        case Mode::ACRO: return "ACRO";
        case Mode::ALT_HOLD: return "ALT_HOLD";
        case Mode::AUTO: return "AUTO";
        case Mode::GUIDED: return "GUIDED";
        case Mode::LOITER: return "LOITER";
        case Mode::RTL: return "RTL";
        case Mode::CIRCLE: return "CIRCLE";
        case Mode::LAND: return "LAND";
        case Mode::DRIFT: return "DRIFT";
        case Mode::SPORT: return "SPORT";
        case Mode::FLIP: return "FLIP";
        case Mode::AUTOTUNE: return "AUTOTUNE";
        case Mode::POSHOLD: return "POSHOLD";
        case Mode::BRAKE: return "BRAKE";
        case Mode::THROW: return "THROW";
        case Mode::AVOID_ADSB: return "AVOID_ADSB";
        case Mode::GUIDED_NOGPS: return "GUIDED_NOGPS";
        case Mode::SMART_RTL: return "SMART_RTL";
        case Mode::FLOWHOLD: return "FLOWHOLD";
        case Mode::FOLLOW: return "FOLLOW";
        case Mode::ZIGZAG: return "ZIGZAG";
        case Mode::SYSTEMID: return "SYSTEMID";
        case Mode::AUTOROTATE: return "AUTOROTATE";
        case Mode::AUTO_RTL: return "AUTO_RTL";
        case Mode::TURTLE: return "TURTLE";
        default: return "COPTER_MODE_" + std::to_string(custom_mode);
    }
}

mavlink::mavlink_message_t MavlinkFlightControllerSource::EncodeVelocitySetpoint(
    const VelocitySetpoint& setpoint,
    std::uint32_t time_boot_ms,
    std::uint8_t target_system,
    std::uint8_t target_component,
    std::uint8_t sender_system_id,
    std::uint8_t sender_component_id) {
    mavlink::common::msg::SET_POSITION_TARGET_LOCAL_NED msg{};
    msg.time_boot_ms = time_boot_ms;
    msg.target_system = target_system;
    msg.target_component = target_component;
    msg.coordinate_frame = static_cast<std::uint8_t>(
        setpoint.body_frame ? mavlink::common::MAV_FRAME::BODY_OFFSET_NED
                            : mavlink::common::MAV_FRAME::LOCAL_NED);

    // Use velocity only; ignore position, acceleration, and yaw rate.
    std::uint16_t type_mask = kIgnorePositionMask | kIgnoreAccelerationMask | kIgnoreYawRateMask;
    if (setpoint.yaw_rad) {
        msg.yaw = static_cast<float>(*setpoint.yaw_rad);
        msg.yaw_rate = 0.0f;
    } else {
        type_mask |= kIgnoreYawMask;
    }
    msg.type_mask = type_mask;

    msg.x = 0.0f;
    msg.y = 0.0f;
    msg.z = 0.0f;
    msg.vx = static_cast<float>(setpoint.vx_mps);
    msg.vy = static_cast<float>(setpoint.vy_mps);
    msg.vz = static_cast<float>(setpoint.vz_mps);
    msg.afx = 0.0f;
    msg.afy = 0.0f;
    msg.afz = 0.0f;

    return msg.pack(sender_system_id, sender_component_id);
}

bool MavlinkFlightControllerSource::WritePacketLocked(const mavlink::mavlink_message_t& packet) {
    std::array<std::uint8_t, MAVLINK_MAX_PACKET_LEN> buffer{};
    const std::uint16_t len = mavlink::mavlink_msg_to_send_buffer(buffer.data(), &packet);
    if (len == 0) {
        return false;
    }
    if (!serial_->WriteAll(buffer.data(), len)) {
        codlog::error("failed to write MAVLink frame to flight controller serial port");
        return false;
    }
    return true;
}

bool MavlinkFlightControllerSource::SendMessage(const mavlink::Message& message) {
    std::lock_guard<std::mutex> lock(write_mutex_);
    if (!serial_ || !running_.load(std::memory_order_acquire)) {
        return false;
    }
    // Pack under the mutex: MAVLink's transmit sequence counter is shared state.
    return WritePacketLocked(
        message.pack(config_.sender_system_id, config_.sender_component_id));
}

bool MavlinkFlightControllerSource::SendCommandLong(std::uint8_t target_system,
                                                    std::uint16_t command,
                                                    float p1,
                                                    float p2,
                                                    float p3,
                                                    float p4,
                                                    float p5,
                                                    float p6,
                                                    float p7) {
    mavlink::common::msg::COMMAND_LONG msg{};
    msg.target_system = target_system;
    msg.target_component = config_.target_component_id;
    msg.command = command;
    msg.confirmation = 0;
    msg.param1 = p1;
    msg.param2 = p2;
    msg.param3 = p3;
    msg.param4 = p4;
    msg.param5 = p5;
    msg.param6 = p6;
    msg.param7 = p7;
    return SendMessage(msg);
}

bool MavlinkFlightControllerSource::SendVelocitySetpoint(const VelocitySetpoint& setpoint) {
    if (!std::isfinite(setpoint.vx_mps) || !std::isfinite(setpoint.vy_mps) ||
        !std::isfinite(setpoint.vz_mps) ||
        (setpoint.yaw_rad && !std::isfinite(*setpoint.yaw_rad))) {
        codlog::error("refusing non-finite velocity setpoint");
        return false;
    }

    std::lock_guard<std::mutex> lock(write_mutex_);
    if (!serial_ || !running_.load(std::memory_order_acquire)) {
        return false;
    }
    // Pack under the mutex: MAVLink's transmit sequence counter is shared state.
    return WritePacketLocked(EncodeVelocitySetpoint(
        setpoint,
        HostBootMilliseconds(),
        peer_system_id_.load(std::memory_order_acquire),
        config_.target_component_id,
        config_.sender_system_id,
        config_.sender_component_id));
}

bool MavlinkFlightControllerSource::SetGuidedMode() {
    const auto mode_flag =
        static_cast<std::uint8_t>(mavlink::minimal::MAV_MODE_FLAG::CUSTOM_MODE_ENABLED);
    const auto guided_mode =
        static_cast<std::uint8_t>(mavlink::ardupilotmega::COPTER_MODE::GUIDED);
    return SendCommandLong(peer_system_id_.load(std::memory_order_acquire),
                           static_cast<std::uint16_t>(mavlink::ardupilotmega::MAV_CMD::DO_SET_MODE),
                           static_cast<float>(mode_flag),
                           static_cast<float>(guided_mode));
}

bool MavlinkFlightControllerSource::SetArmed(bool arm) {
    return SendCommandLong(
        peer_system_id_.load(std::memory_order_acquire),
        static_cast<std::uint16_t>(mavlink::ardupilotmega::MAV_CMD::COMPONENT_ARM_DISARM),
        arm ? 1.0f : 0.0f);
}

bool MavlinkFlightControllerSource::RequestMessageInterval(std::uint32_t message_id,
                                                           std::uint32_t interval_us) {
    return SendCommandLong(
        peer_system_id_.load(std::memory_order_acquire),
        static_cast<std::uint16_t>(mavlink::ardupilotmega::MAV_CMD::SET_MESSAGE_INTERVAL),
        static_cast<float>(message_id),
        static_cast<float>(interval_us));
}

void MavlinkFlightControllerSource::ReadLoop() {
    std::array<std::uint8_t, 512> buffer{};
    while (running_.load(std::memory_order_acquire)) {
        const ssize_t n = serial_->Read(buffer.data(), buffer.size());
        if (n > 0) {
            parser_.Feed(buffer.data(), static_cast<std::size_t>(n));
        } else if (n < 0) {
            codlog::error("Flight controller serial read loop stopped due to read error");
            break;
        } else {
            // Avoid busy-spinning if a pseudo-terminal peer closes before Stop().
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
}

void MavlinkFlightControllerSource::EmitSample(core::SourceSample sample) {
    if (!running_.load(std::memory_order_acquire) || !on_sample_) {
        return;
    }
    on_sample_(std::move(sample));
}

void MavlinkFlightControllerSource::OnMavlinkMessage(const mavlink::mavlink_message_t& message) {
    if (!running_.load(std::memory_order_acquire)) {
        return;
    }
    if (config_.target_system_id != 0 && message.sysid != config_.target_system_id) {
        return;
    }
    const auto arrival_mono_ns = clock_.NowMonoNs();
    switch (message.msgid) {
        case mavlink::minimal::msg::HEARTBEAT::MSG_ID:
            HandleHeartbeat(message, arrival_mono_ns);
            break;
        case mavlink::ardupilotmega::msg::EKF_STATUS_REPORT::MSG_ID:
            HandleEkfStatus(message, arrival_mono_ns);
            break;
        case mavlink::common::msg::SCALED_IMU::MSG_ID:
            HandleScaledImu(message, arrival_mono_ns);
            break;
        case mavlink::common::msg::HIGHRES_IMU::MSG_ID:
            HandleHighresImu(message, arrival_mono_ns);
            break;
        case mavlink::common::msg::DISTANCE_SENSOR::MSG_ID:
            if (config_.include_range_stream) {
                HandleDistanceSensor(message, arrival_mono_ns);
            }
            break;
        case mavlink::common::msg::COMMAND_ACK::MSG_ID: {
            mavlink::common::msg::COMMAND_ACK ack{};
            mavlink::MsgMap map(&message);
            ack.deserialize(map);
            codlog::info("FC COMMAND_ACK command=" + std::to_string(ack.command) +
                         " result=" + std::to_string(ack.result));
            break;
        }
        default:
            break;
    }
}

void MavlinkFlightControllerSource::HandleHeartbeat(const mavlink::mavlink_message_t& message,
                                                    std::int64_t arrival_mono_ns) {
    mavlink::minimal::msg::HEARTBEAT hb{};
    mavlink::MsgMap map(&message);
    hb.deserialize(map);

    // Ignore ground stations or non-autopilot components sharing the link.
    if (hb.autopilot == static_cast<std::uint8_t>(mavlink::minimal::MAV_AUTOPILOT::INVALID)) {
        return;
    }

    // Learn the autopilot sysid so outgoing commands target the actual vehicle.
    peer_system_id_.store(static_cast<std::uint8_t>(message.sysid), std::memory_order_release);

    const bool armed = (hb.base_mode & static_cast<std::uint8_t>(mavlink::minimal::MAV_MODE_FLAG::SAFETY_ARMED)) != 0;
    last_armed_ = armed;
    if (hb.autopilot == static_cast<std::uint8_t>(mavlink::minimal::MAV_AUTOPILOT::ARDUPILOTMEGA)) {
        last_flight_mode_ = DecodeArduCopterMode(hb.custom_mode);
    } else {
        last_flight_mode_ = "CUSTOM_MODE_" + std::to_string(hb.custom_mode);
    }

    core::FlightControllerFeedback feedback;
    feedback.header.source_id = config_.feedback_source_id;
    feedback.header.frame_id = config_.body_frame_id;
    feedback.header.sequence = ++feedback_seq_;
    feedback.header.validity = core::SampleValidity::Valid;
    feedback.header.arrival_mono_ns = arrival_mono_ns;
    feedback.flight_mode = last_flight_mode_;
    feedback.armed = last_armed_;
    feedback.estimator_healthy = last_estimator_healthy_;
    EmitSample(std::move(feedback));
}

void MavlinkFlightControllerSource::HandleEkfStatus(const mavlink::mavlink_message_t& message,
                                                    std::int64_t arrival_mono_ns) {
    mavlink::ardupilotmega::msg::EKF_STATUS_REPORT report{};
    mavlink::MsgMap map(&message);
    report.deserialize(map);

    last_estimator_healthy_ = IsEkfHealthy(report);

    core::FlightControllerFeedback feedback;
    feedback.header.source_id = config_.feedback_source_id;
    feedback.header.frame_id = config_.body_frame_id;
    feedback.header.sequence = ++feedback_seq_;
    feedback.header.validity = core::SampleValidity::Valid;
    feedback.header.arrival_mono_ns = arrival_mono_ns;
    feedback.flight_mode = last_flight_mode_;
    feedback.armed = last_armed_;
    feedback.estimator_healthy = last_estimator_healthy_;
    EmitSample(std::move(feedback));
}

void MavlinkFlightControllerSource::HandleScaledImu(const mavlink::mavlink_message_t& message,
                                                    std::int64_t arrival_mono_ns) {
    mavlink::common::msg::SCALED_IMU imu{};
    mavlink::MsgMap map(&message);
    imu.deserialize(map);

    core::ImuSample sample;
    sample.header.source_id = config_.imu_source_id;
    sample.header.frame_id = config_.body_frame_id;
    sample.header.sequence = ++imu_seq_;
    sample.header.validity = core::SampleValidity::Valid;
    sample.header.source_stamp_ns = static_cast<std::int64_t>(imu.time_boot_ms) * kNsPerMs;
    sample.header.source_clock_domain = "fc_boot_ms";
    sample.header.arrival_mono_ns = arrival_mono_ns;
    sample.specific_force_mps2 = Eigen::Vector3d{
        static_cast<double>(imu.xacc) * kMilliGToMps2,
        static_cast<double>(imu.yacc) * kMilliGToMps2,
        static_cast<double>(imu.zacc) * kMilliGToMps2,
    };
    sample.angular_velocity_rad_s = Eigen::Vector3d{
        static_cast<double>(imu.xgyro) * kMilliRadToRad,
        static_cast<double>(imu.ygyro) * kMilliRadToRad,
        static_cast<double>(imu.zgyro) * kMilliRadToRad,
    };
    EmitSample(std::move(sample));
}

void MavlinkFlightControllerSource::HandleHighresImu(const mavlink::mavlink_message_t& message,
                                                     std::int64_t arrival_mono_ns) {
    mavlink::common::msg::HIGHRES_IMU imu{};
    mavlink::MsgMap map(&message);
    imu.deserialize(map);

    core::ImuSample sample;
    sample.header.source_id = config_.imu_source_id;
    sample.header.frame_id = config_.body_frame_id;
    sample.header.sequence = ++imu_seq_;
    sample.header.source_stamp_ns = MicrosecondsToNs(imu.time_usec);
    sample.header.source_clock_domain = sample.header.source_stamp_ns ? "fc_usec" : "";
    sample.header.arrival_mono_ns = arrival_mono_ns;

    const bool has_mask = imu.fields_updated != 0;
    const bool accel_updated = !has_mask || ((imu.fields_updated & 0x07u) == 0x07u);
    const bool gyro_updated = !has_mask || ((imu.fields_updated & 0x38u) == 0x38u);

    bool all_finite = true;
    if (accel_updated) {
        const Eigen::Vector3d accel{imu.xacc, imu.yacc, imu.zacc};
        if (accel.allFinite()) {
            sample.specific_force_mps2 = accel;
        } else {
            all_finite = false;
        }
    }
    if (gyro_updated) {
        const Eigen::Vector3d gyro{imu.xgyro, imu.ygyro, imu.zgyro};
        if (gyro.allFinite()) {
            sample.angular_velocity_rad_s = gyro;
        } else {
            all_finite = false;
        }
    }
    const bool has_any_reading = sample.specific_force_mps2.has_value() || sample.angular_velocity_rad_s.has_value();
    sample.header.validity = (all_finite && has_any_reading) ? core::SampleValidity::Valid : core::SampleValidity::Invalid;
    EmitSample(std::move(sample));
}

void MavlinkFlightControllerSource::HandleDistanceSensor(const mavlink::mavlink_message_t& message,
                                                         std::int64_t arrival_mono_ns) {
    mavlink::common::msg::DISTANCE_SENSOR dist{};
    mavlink::MsgMap map(&message);
    dist.deserialize(map);

    core::RangeSample sample;
    sample.header.source_id = config_.range_source_id;
    sample.header.frame_id = config_.body_frame_id;
    sample.header.sequence = ++range_seq_;
    sample.header.source_stamp_ns = static_cast<std::int64_t>(dist.time_boot_ms) * kNsPerMs;
    sample.header.source_clock_domain = "fc_boot_ms";
    sample.header.arrival_mono_ns = arrival_mono_ns;

    const double distance_m = static_cast<double>(dist.current_distance) * kCmToMeters;
    sample.distance_m = distance_m;
    if (dist.max_distance > 0) {
        sample.min_range_m = static_cast<double>(dist.min_distance) * kCmToMeters;
        sample.max_range_m = static_cast<double>(dist.max_distance) * kCmToMeters;
    }

    const std::array<float, 4> custom_q{dist.quaternion[0], dist.quaternion[1], dist.quaternion[2], dist.quaternion[3]};
    sample.direction = DecodeSensorDirectionFrd(dist.orientation, custom_q);

    bool signal_invalid = false;
    if (dist.signal_quality == 1) {
        signal_invalid = true;
        sample.quality = 0.0;
    } else if (dist.signal_quality >= 2) {
        sample.quality = static_cast<double>(dist.signal_quality) / 100.0;
    }

    const bool out_of_range = dist.max_distance > 0 &&
                              (dist.current_distance < dist.min_distance || dist.current_distance > dist.max_distance);
    sample.header.validity = (!sample.direction || signal_invalid || out_of_range) ? core::SampleValidity::Invalid
                                                                                   : core::SampleValidity::Valid;
    EmitSample(std::move(sample));
}

}  // namespace airplan::serial
