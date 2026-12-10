#include "core/clock.hpp"
#include "environment_observer.hpp"
#include "replay_diagnostics.hpp"
#include "replay_source.hpp"
#include "sample_ingress.hpp"
#include "sample_router.hpp"
#include "state_estimator.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace core = airplan::core;
namespace perception = airplan::perception;
namespace replay = airplan::replay;
namespace runtime = airplan::runtime;
using airplan::state_estimator::StateEstimator;
using namespace std::chrono_literals;

constexpr auto pose_stream_id = "synthetic.pose";
constexpr auto pose_frame_id = "odom";
constexpr auto imu_stream_id = "synthetic.imu";
constexpr auto imu_frame_id = "imu_link";
constexpr auto range_stream_id = "synthetic.range";
constexpr auto range_frame_id = "fc_body_frd";
constexpr auto image_stream_id = "synthetic.front";
constexpr auto image_frame_id = "front_cam_optical";

constexpr std::int64_t ToNs(std::chrono::milliseconds time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time).count();
}

void Require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Fn>
void RequireThrows(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const Exception&) {
        threw = true;
    }
    Require(threw, message);
}

class SyntheticSingleStreamSource final : public core::DataSource {
public:
    explicit SyntheticSingleStreamSource(core::SourceCapability capability) : capability_(std::move(capability)) {}

    std::vector<core::SourceCapability> Capabilities() const override { return {capability_}; }

    void Start(SampleCallback on_sample) override {
        Require(!on_sample_ && static_cast<bool>(on_sample), "synthetic source start requires stopped state and callback");
        on_sample_ = std::move(on_sample);
    }

    void Stop() override { on_sample_ = {}; }

    void Publish(core::SourceSample sample) const {
        if (on_sample_) {
            on_sample_(std::move(sample));
        }
    }

private:
    core::SourceCapability capability_;
    SampleCallback on_sample_;
};

core::ExternalPose MakePose(std::uint64_t seq, std::int64_t capture_ns, std::int64_t arrival_ns, double x_m) {
    core::ExternalPose pose;
    pose.header.source_id = pose_stream_id;
    pose.header.frame_id = pose_frame_id;
    pose.header.sequence = seq;
    pose.header.validity = core::SampleValidity::Valid;
    pose.header.capture_mono_ns = capture_ns;
    pose.header.arrival_mono_ns = arrival_ns;
    if (seq == 1) {
        pose.header.source_clock_domain = "vio_clock";
        pose.header.source_stamp_ns = 0;
        pose.velocity = core::LinearVelocity{"odom", Eigen::Vector3d{0.5, -0.25, 0.0}, 0.02};
        pose.position_precision_m = 0.015;
        pose.quality = 0.98;
    }
    pose.child_frame_id = "fc_body_frd";
    pose.position_m = Eigen::Vector3d{x_m, 0.0, 0.0};
    pose.orientation = Eigen::Quaterniond::Identity();
    return pose;
}

core::ImuSample MakeImu(std::uint64_t seq, std::int64_t capture_ns, std::int64_t arrival_ns,
                        const Eigen::Vector3d& gyro_rad_s) {
    core::ImuSample imu;
    imu.header.source_id = imu_stream_id;
    imu.header.frame_id = imu_frame_id;
    imu.header.sequence = seq;
    imu.header.validity = core::SampleValidity::Valid;
    imu.header.capture_mono_ns = capture_ns;
    imu.header.arrival_mono_ns = arrival_ns;
    if (seq == 1) {
        imu.header.source_clock_domain = "imu_clock";
        imu.header.source_stamp_ns = 1000;
        imu.specific_force_mps2 = Eigen::Vector3d{0.0, 0.0, -9.81};
    }
    imu.angular_velocity_rad_s = gyro_rad_s;
    return imu;
}

core::RangeSample MakeRange(std::uint64_t seq, std::int64_t capture_ns, std::int64_t arrival_ns, double distance_m) {
    core::RangeSample range;
    range.header.source_id = range_stream_id;
    range.header.frame_id = range_frame_id;
    range.header.sequence = seq;
    range.header.validity = core::SampleValidity::Valid;
    range.header.capture_mono_ns = capture_ns;
    range.header.arrival_mono_ns = arrival_ns;
    range.distance_m = distance_m;
    range.direction = Eigen::Vector3d::UnitX();
    range.min_range_m = 0.05;
    range.max_range_m = 4.0;
    range.quality = 0.95;
    return range;
}

core::ImageFrame MakeImage(std::uint64_t seq, std::int64_t capture_ns, std::int64_t arrival_ns,
                           std::uint8_t first_pixel) {
    core::ImageFrame frame;
    frame.header.source_id = image_stream_id;
    frame.header.frame_id = image_frame_id;
    frame.header.sequence = seq;
    frame.header.validity = core::SampleValidity::Valid;
    frame.header.capture_mono_ns = capture_ns;
    frame.header.arrival_mono_ns = arrival_ns;
    frame.calibration_id = "front_ov9281_v1";
    // 3x2 Mono8 with padded row stride = 4 bytes (tests stride preservation across disk persistence).
    std::vector<std::uint8_t> bytes{
        first_pixel, static_cast<std::uint8_t>(first_pixel + 1), static_cast<std::uint8_t>(first_pixel + 2), 0xEE,
        static_cast<std::uint8_t>(first_pixel + 10), static_cast<std::uint8_t>(first_pixel + 11),
        static_cast<std::uint8_t>(first_pixel + 12),
    };
    frame.pixels.emplace(3, 2, 4, core::PixelEncoding::Mono8, std::move(bytes));
    return frame;
}

struct DeliveryTrace {
    std::int64_t clock_mono_ns = 0;
    core::SampleKind kind = core::SampleKind::Imu;
    std::string source_id;
    std::uint64_t sequence = 0;
    std::optional<std::int64_t> capture_mono_ns;
    std::optional<std::int64_t> arrival_mono_ns;

    bool operator==(const DeliveryTrace& other) const {
        return clock_mono_ns == other.clock_mono_ns && kind == other.kind && source_id == other.source_id &&
               sequence == other.sequence && capture_mono_ns == other.capture_mono_ns &&
               arrival_mono_ns == other.arrival_mono_ns;
    }
};

bool OptionalVecEqual(const std::optional<Eigen::Vector3d>& a, const std::optional<Eigen::Vector3d>& b) {
    if (a.has_value() != b.has_value()) {
        return false;
    }
    return !a || a->isApprox(*b);
}

bool OptionalRasterEqual(const std::optional<core::RasterBuffer>& a, const std::optional<core::RasterBuffer>& b) {
    if (a.has_value() != b.has_value()) {
        return false;
    }
    if (!a) {
        return true;
    }
    return a->width_px() == b->width_px() && a->height_px() == b->height_px() &&
           a->row_stride_bytes() == b->row_stride_bytes() && a->encoding() == b->encoding() &&
           a->size_bytes() == b->size_bytes() && std::memcmp(a->data(), b->data(), a->size_bytes()) == 0;
}

bool HeadersMatch(const core::sample_header& a, const core::sample_header& b) {
    return a.schema_version == b.schema_version && a.source_id == b.source_id && a.sequence == b.sequence &&
           a.frame_id == b.frame_id && a.validity == b.validity && a.source_stamp_ns == b.source_stamp_ns &&
           a.source_clock_domain == b.source_clock_domain && a.capture_mono_ns == b.capture_mono_ns &&
           a.arrival_mono_ns == b.arrival_mono_ns;
}

bool SamplesMatch(const core::SourceSample& a, const core::SourceSample& b) {
    if (a.index() != b.index()) {
        return false;
    }
    if (std::holds_alternative<core::ExternalPose>(a)) {
        const auto& pa = std::get<core::ExternalPose>(a);
        const auto& pb = std::get<core::ExternalPose>(b);
        const bool orientation_ok = pa.orientation.has_value() == pb.orientation.has_value() &&
                                    (!pa.orientation || pa.orientation->isApprox(*pb.orientation));
        const bool vel_ok = pa.velocity.has_value() == pb.velocity.has_value() &&
                            (!pa.velocity || (pa.velocity->frame_id == pb.velocity->frame_id &&
                                              pa.velocity->value_mps.isApprox(pb.velocity->value_mps) &&
                                              pa.velocity->precision_mps == pb.velocity->precision_mps));
        return HeadersMatch(pa.header, pb.header) && pa.child_frame_id == pb.child_frame_id &&
               OptionalVecEqual(pa.position_m, pb.position_m) && orientation_ok && vel_ok &&
               pa.position_precision_m == pb.position_precision_m && pa.quality == pb.quality;
    }
    if (std::holds_alternative<core::ImuSample>(a)) {
        const auto& ia = std::get<core::ImuSample>(a);
        const auto& ib = std::get<core::ImuSample>(b);
        return HeadersMatch(ia.header, ib.header) &&
               OptionalVecEqual(ia.specific_force_mps2, ib.specific_force_mps2) &&
               OptionalVecEqual(ia.angular_velocity_rad_s, ib.angular_velocity_rad_s);
    }
    if (std::holds_alternative<core::RangeSample>(a)) {
        const auto& ra = std::get<core::RangeSample>(a);
        const auto& rb = std::get<core::RangeSample>(b);
        return HeadersMatch(ra.header, rb.header) && ra.distance_m == rb.distance_m &&
               OptionalVecEqual(ra.direction, rb.direction) && ra.min_range_m == rb.min_range_m &&
               ra.max_range_m == rb.max_range_m && ra.quality == rb.quality;
    }
    if (std::holds_alternative<core::ImageFrame>(a)) {
        const auto& fa = std::get<core::ImageFrame>(a);
        const auto& fb = std::get<core::ImageFrame>(b);
        return HeadersMatch(fa.header, fb.header) && fa.calibration_id == fb.calibration_id &&
               OptionalRasterEqual(fa.pixels, fb.pixels);
    }
    return false;
}

struct SessionResult {
    replay::Recording recording;
    std::vector<DeliveryTrace> delivery_trace;
    std::vector<replay::DiagnosticRow> diagnostics;
    core::ImageFrame final_image;
};

SessionResult RunSession(const runtime::RuntimeConfig& config, const runtime::SourceInstances& source_instances,
                         const std::vector<core::DataSource*>& active_sources, const core::Clock& clock,
                         const std::function<void(std::int64_t)>& advance_to,
                         const std::vector<std::int64_t>& read_times_ns) {
    SessionResult result;
    const auto bindings = runtime::ValidateBindings(config, source_instances);
    for (const auto& [name, source_config] : config.sources) {
        if (!source_config.enabled) {
            continue;
        }
        const auto caps = source_instances.at(name).get().Capabilities();
        result.recording.streams.insert(result.recording.streams.end(), caps.begin(), caps.end());
    }

    StateEstimator estimator{100ms};
    perception::EnvironmentObserver observer{100ms};
    const runtime::SampleRouter::InputHandlers handlers{
        {{"estimator", "pose"}, [&](const core::SourceSample& sample) {
            const auto& pose = std::get<core::ExternalPose>(sample);
            result.delivery_trace.push_back({clock.NowMonoNs(), core::SampleKind::ExternalPose, pose.header.source_id,
                                             pose.header.sequence, pose.header.capture_mono_ns,
                                             pose.header.arrival_mono_ns});
            estimator.UpdatePose(pose);
        }},
        {{"estimator", "imu"}, [&](const core::SourceSample& sample) {
            const auto& imu = std::get<core::ImuSample>(sample);
            result.delivery_trace.push_back({clock.NowMonoNs(), core::SampleKind::Imu, imu.header.source_id,
                                             imu.header.sequence, imu.header.capture_mono_ns,
                                             imu.header.arrival_mono_ns});
            estimator.UpdateImu(imu);
        }},
        {{"observer", "range"}, [&](const core::SourceSample& sample) {
            const auto& range = std::get<core::RangeSample>(sample);
            result.delivery_trace.push_back({clock.NowMonoNs(), core::SampleKind::Range, range.header.source_id,
                                             range.header.sequence, range.header.capture_mono_ns,
                                             range.header.arrival_mono_ns});
            observer.UpdateRange(range);
        }},
        {{"observer", "image"}, [&](const core::SourceSample& sample) {
            const auto& image = std::get<core::ImageFrame>(sample);
            result.delivery_trace.push_back({clock.NowMonoNs(), core::SampleKind::Image, image.header.source_id,
                                             image.header.sequence, image.header.capture_mono_ns,
                                             image.header.arrival_mono_ns});
            observer.UpdateImage(image);
        }},
    };
    const runtime::SampleRouter router{bindings, handlers};
    runtime::SampleIngress ingress{
        clock, router,
        [&](std::int64_t delivery_mono_ns, const core::SourceSample& sample) {
            result.recording.events.push_back({delivery_mono_ns, sample});
        },
    };

    std::size_t started = 0;
    try {
        for (auto* source : active_sources) {
            source->Start([&ingress](core::SourceSample sample) { ingress.Deliver(sample); });
            ++started;
        }
        for (const auto read_time_ns : read_times_ns) {
            advance_to(read_time_ns);
            const auto now_ns = clock.NowMonoNs();
            Require(now_ns == read_time_ns, "clock must align with each scheduled read time");
            result.diagnostics.push_back(replay::MakeDiagnosticRow(
                now_ns, estimator.EstimateAt(now_ns), estimator.GetLatestImu(), observer.GetLatestRange(now_ns),
                observer.GetLatestImage()));
        }
    } catch (...) {
        for (std::size_t i = 0; i < started; ++i) {
            active_sources[i]->Stop();
        }
        throw;
    }
    for (auto* source : active_sources) {
        source->Stop();
    }
    result.final_image = observer.GetLatestImage();
    return result;
}

struct ScheduledSyntheticEvent {
    std::int64_t delivery_mono_ns;
    std::string source_name;
    core::SourceSample sample;
};

SessionResult RunSyntheticFourSources(const runtime::RuntimeConfig& config,
                                      const std::vector<std::int64_t>& read_times_ns) {
    Require(config.sources.at("pose_fixture").enabled && config.sources.at("pose_fixture").type == "synthetic_pose" &&
                config.sources.at("imu_fixture").enabled && config.sources.at("imu_fixture").type == "synthetic_imu" &&
                config.sources.at("range_fixture").enabled &&
                config.sources.at("range_fixture").type == "synthetic_range" &&
                config.sources.at("image_fixture").enabled &&
                config.sources.at("image_fixture").type == "synthetic_image",
            "first config must enable synthetic pose, imu, range, and image sources");

    SyntheticSingleStreamSource pose_source{{core::SampleKind::ExternalPose, pose_stream_id, pose_frame_id}};
    SyntheticSingleStreamSource imu_source{{core::SampleKind::Imu, imu_stream_id, imu_frame_id}};
    SyntheticSingleStreamSource range_source{{core::SampleKind::Range, range_stream_id, range_frame_id}};
    SyntheticSingleStreamSource image_source{{core::SampleKind::Image, image_stream_id, image_frame_id}};

    const std::vector<ScheduledSyntheticEvent> schedule{
        // 15 ms: IMU #1 (delivery 15 ms > arrival 14 ms).
        {ToNs(15ms), "imu_fixture", MakeImu(1, ToNs(12ms), ToNs(14ms), {0.1, 0.0, 0.0})},
        // 20 ms: equal-timestamp Pose #1 followed by IMU #2.
        {ToNs(20ms), "pose_fixture", MakePose(1, ToNs(10ms), ToNs(18ms), 1.0)},
        {ToNs(20ms), "imu_fixture", MakeImu(2, ToNs(19ms), ToNs(20ms), {0.0, 0.2, 0.0})},
        // 45 ms: Range #1 + Image #1 at the same delivery time.
        {ToNs(45ms), "range_fixture", MakeRange(1, ToNs(40ms), ToNs(43ms), 1.85)},
        {ToNs(45ms), "image_fixture", MakeImage(1, ToNs(41ms), ToNs(44ms), 0x10)},
        // 65 ms: IMU #3 between Pose #1 and Pose #2.
        {ToNs(65ms), "imu_fixture", MakeImu(3, ToNs(63ms), ToNs(64ms), {0.0, 0.0, 0.3})},
        // 110 ms: equal-timestamp in reverse stream order (IMU #4 -> Pose #2 -> Range #2 -> Image #2).
        {ToNs(110ms), "imu_fixture", MakeImu(4, ToNs(107ms), ToNs(109ms), {0.0, 0.0, 0.4})},
        {ToNs(110ms), "pose_fixture", MakePose(2, ToNs(100ms), ToNs(108ms), 2.0)},
        {ToNs(110ms), "range_fixture", MakeRange(2, ToNs(100ms), ToNs(109ms), 1.25)},
        {ToNs(110ms), "image_fixture", MakeImage(2, ToNs(102ms), ToNs(109ms), 0x40)},
    };

    core::VirtualClock clock{0};
    std::size_t next_event = 0;
    const runtime::SourceInstances source_instances{
        {"pose_fixture", std::cref(pose_source)},
        {"imu_fixture", std::cref(imu_source)},
        {"range_fixture", std::cref(range_source)},
        {"image_fixture", std::cref(image_source)},
    };
    const std::vector<core::DataSource*> active_sources{&pose_source, &imu_source, &range_source, &image_source};
    const auto advance_to = [&](std::int64_t target_mono_ns) {
        while (next_event < schedule.size() && schedule[next_event].delivery_mono_ns <= target_mono_ns) {
            const auto& item = schedule[next_event++];
            clock.AdvanceTo(item.delivery_mono_ns);
            if (item.source_name == "pose_fixture") {
                pose_source.Publish(item.sample);
            } else if (item.source_name == "imu_fixture") {
                imu_source.Publish(item.sample);
            } else if (item.source_name == "range_fixture") {
                range_source.Publish(item.sample);
            } else {
                image_source.Publish(item.sample);
            }
        }
        clock.AdvanceTo(target_mono_ns);
    };
    return RunSession(config, source_instances, active_sources, clock, advance_to, read_times_ns);
}

SessionResult RunReplayFromFile(const runtime::RuntimeConfig& config, const std::filesystem::path& manifest_path,
                                const std::vector<std::int64_t>& read_times_ns) {
    Require(config.sources.at("replay_fixture").enabled && config.sources.at("replay_fixture").type == "replay",
            "second config must enable replay source");

    core::VirtualClock clock{0};
    replay::ReplaySource replay_source{manifest_path, clock};
    const runtime::SourceInstances source_instances{
        {"replay_fixture", std::cref(replay_source)},
    };
    const std::vector<core::DataSource*> active_sources{&replay_source};
    const auto advance_to = [&replay_source](std::int64_t target_mono_ns) {
        replay_source.AdvanceTo(target_mono_ns);
    };
    return RunSession(config, source_instances, active_sources, clock, advance_to, read_times_ns);
}

void CheckSessionSemantics(const SessionResult& session) {
    const std::vector<DeliveryTrace> expected_trace{
        {ToNs(15ms), core::SampleKind::Imu, imu_stream_id, 1, ToNs(12ms), ToNs(14ms)},
        {ToNs(20ms), core::SampleKind::ExternalPose, pose_stream_id, 1, ToNs(10ms), ToNs(18ms)},
        {ToNs(20ms), core::SampleKind::Imu, imu_stream_id, 2, ToNs(19ms), ToNs(20ms)},
        {ToNs(45ms), core::SampleKind::Range, range_stream_id, 1, ToNs(40ms), ToNs(43ms)},
        {ToNs(45ms), core::SampleKind::Image, image_stream_id, 1, ToNs(41ms), ToNs(44ms)},
        {ToNs(65ms), core::SampleKind::Imu, imu_stream_id, 3, ToNs(63ms), ToNs(64ms)},
        {ToNs(110ms), core::SampleKind::Imu, imu_stream_id, 4, ToNs(107ms), ToNs(109ms)},
        {ToNs(110ms), core::SampleKind::ExternalPose, pose_stream_id, 2, ToNs(100ms), ToNs(108ms)},
        {ToNs(110ms), core::SampleKind::Range, range_stream_id, 2, ToNs(100ms), ToNs(109ms)},
        {ToNs(110ms), core::SampleKind::Image, image_stream_id, 2, ToNs(102ms), ToNs(109ms)},
    };
    Require(session.delivery_trace == expected_trace,
            "delivery order, delivery clock, and original capture/arrival headers must match exactly");

    const auto find_row = [&](std::int64_t time_ns) -> const replay::DiagnosticRow& {
        for (const auto& row : session.diagnostics) {
            if (row.now_mono_ns == time_ns) {
                return row;
            }
        }
        throw std::runtime_error("missing scheduled diagnostic row");
    };

    const auto& r0 = find_row(ToNs(0ms));
    Require(r0.pose_validity == core::SampleValidity::Missing && r0.imu_validity == core::SampleValidity::Missing &&
                r0.range_validity == core::SampleValidity::Missing &&
                r0.image_validity == core::SampleValidity::Missing,
            "at 0 ms all streams must start missing");

    const auto& r16 = find_row(ToNs(16ms));
    Require(r16.pose_validity == core::SampleValidity::Missing && r16.imu_validity == core::SampleValidity::Valid &&
                r16.imu_sequence == 1 && r16.range_validity == core::SampleValidity::Missing &&
                r16.image_validity == core::SampleValidity::Missing,
            "at 16 ms (between IMU #1 and Pose #1) only IMU #1 must be visible");

    const auto& r20 = find_row(ToNs(20ms));
    Require(r20.pose_validity == core::SampleValidity::Valid && r20.pose_sequence == 1 &&
                r20.pose_transport_latency_ns == ToNs(8ms) && r20.pose_age_ns == ToNs(10ms) &&
                r20.imu_sequence == 2 && r20.range_validity == core::SampleValidity::Missing,
            "at 20 ms Pose #1 and IMU #2 must be applied while range/image remain missing");

    const auto& r50 = find_row(ToNs(50ms));
    Require(r50.range_validity == core::SampleValidity::Valid && r50.range_sequence == 1 &&
                r50.range_distance_m == 1.85 && r50.range_age_ns == ToNs(10ms) &&
                r50.image_validity == core::SampleValidity::Valid && r50.image_sequence == 1 &&
                r50.image_width_px == 3 && r50.image_height_px == 2,
            "at 50 ms Range #1 and Image #1 must be visible");

    const auto& r68 = find_row(ToNs(68ms));
    Require(r68.pose_sequence == 1 && r68.imu_sequence == 3 && r68.range_sequence == 1 && r68.image_sequence == 1,
            "at 68 ms IMU #3 must update between events");

    const auto& r110 = find_row(ToNs(110ms));
    Require(r110.pose_validity == core::SampleValidity::Valid && r110.pose_sequence == 2 &&
                r110.imu_sequence == 4 && r110.range_validity == core::SampleValidity::Valid &&
                r110.range_sequence == 2 && r110.range_distance_m == 1.25 && r110.image_sequence == 2,
            "at 110 ms all 4 equal-timestamp streams must update");

    const auto& r200 = find_row(ToNs(200ms));
    Require(r200.pose_validity == core::SampleValidity::Valid && r200.pose_age_ns == ToNs(100ms) &&
                r200.range_validity == core::SampleValidity::Valid && r200.range_age_ns == ToNs(100ms),
            "at 200 ms both Pose #2 and Range #2 must still be valid at the 100 ms boundary");

    const auto& r210 = find_row(ToNs(210ms));
    Require(r210.pose_validity == core::SampleValidity::Invalid && r210.pose_age_ns == ToNs(110ms) &&
                r210.range_validity == core::SampleValidity::Invalid && r210.range_age_ns == ToNs(110ms) &&
                r210.imu_sequence == 4 && r210.image_sequence == 2,
            "at 210 ms both Pose #2 and Range #2 must expire after sources stop publishing");

    // Verify image raster bytes survive stop & disk persistence with padded row stride intact.
    Require(session.final_image.calibration_id == "front_ov9281_v1" && session.final_image.pixels.has_value() &&
                session.final_image.pixels->row_stride_bytes() == 4 &&
                session.final_image.pixels->RowData(0)[0] == 0x40 &&
                session.final_image.pixels->RowData(1)[2] == 0x4C,
            "latest image frame must preserve calibration_id, row stride, and pixel bytes");
}

void CheckAllRemainingSampleKindsPersistence(const std::filesystem::path& scratch_dir) {
    // Round-trip DepthFrame (Uint16LE + Float32LE NaN), FlightControllerFeedback, and OpticalFlowSample.
    replay::Recording original;
    original.streams = {
        {core::SampleKind::Depth, "synthetic.depth", "front_depth_optical"},
        {core::SampleKind::FlightControllerFeedback, "synthetic.fc", "fc_body_frd"},
        {core::SampleKind::OpticalFlow, "synthetic.flow", "down_flow"},
    };

    core::DepthFrame depth_u16;
    depth_u16.header.source_id = "synthetic.depth";
    depth_u16.header.frame_id = "front_depth_optical";
    depth_u16.header.sequence = 1;
    depth_u16.header.validity = core::SampleValidity::Valid;
    depth_u16.header.capture_mono_ns = ToNs(10ms);
    depth_u16.header.arrival_mono_ns = ToNs(15ms);
    depth_u16.calibration_id = "depth_cal_1";
    depth_u16.distance_model = core::DepthDistanceModel::OpticalAxis;
    depth_u16.meters_per_unit = 0.001;
    depth_u16.invalid_raw_value = 0.0;
    // Two pixels: 1500 mm (0x05DC LE) and 0 (invalid).
    depth_u16.pixels.emplace(2, 1, 4, core::PixelEncoding::Uint16LE, std::vector<std::uint8_t>{0xDC, 0x05, 0x00, 0x00});

    core::DepthFrame depth_f32;
    depth_f32.header.source_id = "synthetic.depth";
    depth_f32.header.frame_id = "front_depth_optical";
    depth_f32.header.sequence = 2;
    depth_f32.header.validity = core::SampleValidity::Valid;
    depth_f32.header.capture_mono_ns = ToNs(20ms);
    depth_f32.header.arrival_mono_ns = ToNs(25ms);
    depth_f32.calibration_id = "depth_cal_1";
    depth_f32.distance_model = core::DepthDistanceModel::AlongRay;
    depth_f32.meters_per_unit = 1.0;
    std::vector<std::uint8_t> f32_bytes(8);
    const float valid_m = 2.25f;
    const float nan_m = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(f32_bytes.data(), &valid_m, 4);
    std::memcpy(f32_bytes.data() + 4, &nan_m, 4);
    depth_f32.pixels.emplace(2, 1, 8, core::PixelEncoding::Float32LE, std::move(f32_bytes));

    core::FlightControllerFeedback fc;
    fc.header.source_id = "synthetic.fc";
    fc.header.frame_id = "fc_body_frd";
    fc.header.sequence = 5;
    fc.header.validity = core::SampleValidity::Valid;
    fc.header.capture_mono_ns = ToNs(30ms);
    fc.header.arrival_mono_ns = ToNs(31ms);
    fc.flight_mode = "OFFBOARD";
    fc.armed = false;
    fc.estimator_healthy = true;
    fc.rc_override_active = false;

    core::OpticalFlowSample flow;
    flow.header.source_id = "synthetic.flow";
    flow.header.frame_id = "down_flow";
    flow.header.sequence = 9;
    flow.header.validity = core::SampleValidity::Valid;
    flow.header.capture_mono_ns = ToNs(40ms);
    flow.header.arrival_mono_ns = ToNs(42ms);
    flow.displacement = Eigen::Vector2d{0.012, -0.004};
    flow.unit = core::OpticalFlowUnit::Radians;
    flow.integration_time = 20ms;
    flow.quality = 0.87;

    original.events = {
        {ToNs(16ms), depth_u16},
        {ToNs(26ms), depth_f32},
        {ToNs(32ms), fc},
        {ToNs(43ms), flow},
    };

    const auto manifest = scratch_dir / "extra_kinds" / "recording.yaml";
    replay::SaveRecording(manifest, original);
    const auto loaded = replay::LoadRecording(manifest);
    Require(loaded.events.size() == 4, "all 4 extra-kind events must reload");

    const auto& d1 = std::get<core::DepthFrame>(loaded.events[0].sample);
    Require(d1.DistanceMetersAt(0, 0) == 1.5 && !d1.DistanceMetersAt(1, 0).has_value(),
            "Uint16LE depth pixels and invalid raw value must survive disk round-trip");

    const auto& d2 = std::get<core::DepthFrame>(loaded.events[1].sample);
    Require(d2.DistanceMetersAt(0, 0) == 2.25 && !d2.DistanceMetersAt(1, 0).has_value() &&
                d2.distance_model == core::DepthDistanceModel::AlongRay,
            "Float32LE depth pixels including NaN must survive disk round-trip");

    const auto& lfc = std::get<core::FlightControllerFeedback>(loaded.events[2].sample);
    Require(lfc.flight_mode == "OFFBOARD" && lfc.armed == false && lfc.estimator_healthy == true &&
                lfc.rc_override_active == false,
            "FlightControllerFeedback fields including explicit false must survive disk round-trip");

    const auto& lflow = std::get<core::OpticalFlowSample>(loaded.events[3].sample);
    Require(lflow.displacement && lflow.displacement->isApprox(Eigen::Vector2d{0.012, -0.004}) &&
                lflow.unit == core::OpticalFlowUnit::Radians && lflow.integration_time == 20ms &&
                lflow.quality == 0.87,
            "OpticalFlowSample fields must survive disk round-trip");
}

void CheckSingleStreamPoseOnlyWithoutBlobs(const std::filesystem::path& scratch_dir) {
    // Replaces old pose_replay single-stream regression: no blobs/ directory created when no rasters exist.
    const auto pose_dir = scratch_dir / "pose_only";
    std::filesystem::remove_all(pose_dir);
    replay::Recording pose_only;
    pose_only.streams = {{core::SampleKind::ExternalPose, pose_stream_id, pose_frame_id}};
    pose_only.events = {
        {ToNs(20ms), MakePose(1, ToNs(10ms), ToNs(20ms), 1.0)},
        {ToNs(110ms), MakePose(2, ToNs(100ms), ToNs(110ms), 2.0)},
    };
    const auto manifest = pose_dir / "recording.yaml";
    replay::SaveRecording(manifest, pose_only);
    Require(!std::filesystem::exists(pose_dir / "blobs"),
            "pose-only recording must not create an unnecessary blobs/ directory");

    core::VirtualClock clock{0};
    replay::ReplaySource source{manifest, clock};
    std::vector<std::uint64_t> seqs;
    source.Start([&seqs](core::SourceSample sample) { seqs.push_back(core::SampleHeaderOf(sample).sequence); });
    source.AdvanceTo(ToNs(110ms));
    source.Stop();
    Require(seqs == std::vector<std::uint64_t>{1, 2}, "single-stream pose replay from file must deliver seq 1, 2");
}

void CheckPersistenceErrorGuards(const std::filesystem::path& scratch_dir) {
    const auto bad_dir = scratch_dir / "bad_manifests";
    std::filesystem::create_directories(bad_dir);

    RequireThrows<std::runtime_error>([&] { (void)replay::LoadRecording(bad_dir / "does_not_exist.yaml"); },
                                      "missing manifest must throw");

    const auto bad_ver = bad_dir / "bad_version.yaml";
    {
        std::ofstream out(bad_ver);
        out << "format_version: 99\nstreams: []\nevents: []\n";
    }
    RequireThrows<std::invalid_argument>([&] { (void)replay::LoadRecording(bad_ver); },
                                         "unsupported format_version must throw");

    const auto traversal = bad_dir / "traversal.yaml";
    {
        std::ofstream out(traversal);
        out << "format_version: 2\n"
            << "streams:\n"
            << "  - kind: image\n"
            << "    source_id: synthetic.front\n"
            << "    frame_id: front_cam_optical\n"
            << "events:\n"
            << "  - delivery_mono_ns: 1000\n"
            << "    kind: image\n"
            << "    header:\n"
            << "      schema_version: 1\n"
            << "      source_id: synthetic.front\n"
            << "      sequence: 1\n"
            << "      frame_id: front_cam_optical\n"
            << "      validity: valid\n"
            << "      source_clock_domain: ''\n"
            << "    calibration_id: cal\n"
            << "    pixels:\n"
            << "      width_px: 1\n"
            << "      height_px: 1\n"
            << "      row_stride_bytes: 1\n"
            << "      encoding: mono8\n"
            << "      size_bytes: 1\n"
            << "      blob: ../escape.bin\n";
    }
    RequireThrows<std::invalid_argument>([&] { (void)replay::LoadRecording(traversal); },
                                         "parent traversal in blob path must be rejected");
}

void CheckReplaySourceControlsAndValidation(const replay::Recording& recording) {
    {
        core::VirtualClock clock{0};
        replay::ReplaySource source{recording, clock};
        std::vector<std::pair<std::int64_t, std::uint64_t>> delivered;
        const auto on_sample = [&](core::SourceSample sample) {
            delivered.emplace_back(clock.NowMonoNs(), core::SampleHeaderOf(sample).sequence);
        };

        Require(source.NextDeliveryMonoNs() == ToNs(15ms), "next delivery time should start at 15 ms");
        source.Start(on_sample);
        source.AdvanceTo(ToNs(14ms));
        Require(delivered.empty() && clock.NowMonoNs() == ToNs(14ms),
                "must not deliver IMU #1 at arrival_mono_ns=14ms before delivery_mono_ns=15ms");
        source.AdvanceTo(ToNs(15ms));
        source.AdvanceTo(ToNs(15ms));
        Require(delivered.size() == 1 && delivered[0] == std::make_pair(ToNs(15ms), std::uint64_t{1}) &&
                    source.NextDeliveryMonoNs() == ToNs(20ms),
                "repeated AdvanceTo at 15 ms must deliver IMU #1 once");

        // Stop inside the first equal-timestamp callback at 20 ms -> second 20 ms event must not fire.
        source.Stop();
        delivered.clear();
        clock.Reset(0);
        source.Start([&](core::SourceSample sample) {
            const auto& header = core::SampleHeaderOf(sample);
            delivered.emplace_back(clock.NowMonoNs(), header.sequence);
            if (header.source_id == pose_stream_id && header.sequence == 1) {
                source.Stop();
            }
        });
        source.AdvanceTo(ToNs(20ms));
        Require(delivered.size() == 2 && delivered[0] == std::make_pair(ToNs(15ms), std::uint64_t{1}) &&
                    delivered[1] == std::make_pair(ToNs(20ms), std::uint64_t{1}),
                "Stop() inside an equal-timestamp callback must halt remaining events immediately");
        source.AdvanceTo(ToNs(200ms));
        Require(delivered.size() == 2, "AdvanceTo after Stop must not deliver further events");

        // Restart replays from the beginning.
        delivered.clear();
        clock.Reset(0);
        source.Start(on_sample);
        source.AdvanceTo(ToNs(110ms));
        Require(delivered.size() == 10 && !source.NextDeliveryMonoNs().has_value(),
                "restarting ReplaySource must replay all 10 events from the beginning");
        RequireThrows<std::invalid_argument>([&] { source.AdvanceTo(ToNs(109ms)); },
                                             "non-monotonic AdvanceTo must throw");
        RequireThrows<std::logic_error>([&] { source.Start(on_sample); },
                                        "calling Start while running must throw");
        source.Stop();
        RequireThrows<std::logic_error>([&] { source.Start({}); },
                                        "calling Start with an empty callback must throw");
    }

    // ValidateRecording error checks.
    {
        replay::Recording empty;
        RequireThrows<std::invalid_argument>([&] { replay::ValidateRecording(empty); },
                                             "empty streams must be rejected");

        replay::Recording dup_stream = recording;
        dup_stream.streams.push_back(dup_stream.streams[0]);
        RequireThrows<std::invalid_argument>([&] { replay::ValidateRecording(dup_stream); },
                                             "duplicate stream ID must be rejected");

        replay::Recording wrong_kind = recording;
        auto imu_on_pose = MakeImu(9, ToNs(120ms), ToNs(121ms), {0.0, 0.0, 0.0});
        imu_on_pose.header.source_id = pose_stream_id;
        imu_on_pose.header.frame_id = pose_frame_id;
        wrong_kind.events.push_back({ToNs(122ms), imu_on_pose});
        RequireThrows<std::invalid_argument>([&] { replay::ValidateRecording(wrong_kind); },
                                             "event with mismatched SampleKind must be rejected");

        replay::Recording out_of_order = recording;
        out_of_order.events[2].delivery_mono_ns = ToNs(19ms);
        RequireThrows<std::invalid_argument>([&] { replay::ValidateRecording(out_of_order); },
                                             "decreasing delivery_mono_ns must be rejected");
    }
}

void CheckHostMonotonicClockWithIngress(const runtime::RuntimeConfig& synthetic_config) {
    SyntheticSingleStreamSource pose_source{{core::SampleKind::ExternalPose, pose_stream_id, pose_frame_id}};
    SyntheticSingleStreamSource imu_source{{core::SampleKind::Imu, imu_stream_id, imu_frame_id}};
    SyntheticSingleStreamSource range_source{{core::SampleKind::Range, range_stream_id, range_frame_id}};
    SyntheticSingleStreamSource image_source{{core::SampleKind::Image, image_stream_id, image_frame_id}};
    const runtime::SourceInstances source_instances{
        {"pose_fixture", std::cref(pose_source)},
        {"imu_fixture", std::cref(imu_source)},
        {"range_fixture", std::cref(range_source)},
        {"image_fixture", std::cref(image_source)},
    };
    const auto bindings = runtime::ValidateBindings(synthetic_config, source_instances);
    StateEstimator estimator{1000ms};
    perception::EnvironmentObserver observer{1000ms};
    const runtime::SampleRouter::InputHandlers handlers{
        {{"estimator", "pose"}, [&](const core::SourceSample& s) { estimator.UpdatePose(std::get<core::ExternalPose>(s)); }},
        {{"estimator", "imu"}, [&](const core::SourceSample& s) { estimator.UpdateImu(std::get<core::ImuSample>(s)); }},
        {{"observer", "range"}, [&](const core::SourceSample& s) { observer.UpdateRange(std::get<core::RangeSample>(s)); }},
        {{"observer", "image"}, [&](const core::SourceSample& s) { observer.UpdateImage(std::get<core::ImageFrame>(s)); }},
    };
    const runtime::SampleRouter router{bindings, handlers};
    core::HostMonotonicClock host_clock;
    replay::Recording recorded;
    recorded.streams = {
        {core::SampleKind::ExternalPose, pose_stream_id, pose_frame_id},
        {core::SampleKind::Imu, imu_stream_id, imu_frame_id},
        {core::SampleKind::Range, range_stream_id, range_frame_id},
        {core::SampleKind::Image, image_stream_id, image_frame_id},
    };
    runtime::SampleIngress ingress{
        host_clock, router,
        [&](std::int64_t delivery_mono_ns, const core::SourceSample& sample) {
            recorded.events.push_back({delivery_mono_ns, sample});
        },
    };

    pose_source.Start([&ingress](core::SourceSample s) { ingress.Deliver(s); });
    imu_source.Start([&ingress](core::SourceSample s) { ingress.Deliver(s); });
    range_source.Start([&ingress](core::SourceSample s) { ingress.Deliver(s); });
    image_source.Start([&ingress](core::SourceSample s) { ingress.Deliver(s); });
    const auto t0 = host_clock.NowMonoNs();
    pose_source.Publish(MakePose(1, t0, t0, 1.5));
    imu_source.Publish(MakeImu(1, t0, t0, {0.1, 0.2, 0.3}));
    range_source.Publish(MakeRange(1, t0, t0, 1.4));
    image_source.Publish(MakeImage(1, t0, t0, 0x20));
    const auto read_t = host_clock.NowMonoNs();
    pose_source.Stop();
    imu_source.Stop();
    range_source.Stop();
    image_source.Stop();

    Require(recorded.events.size() == 4 && recorded.events[0].delivery_mono_ns >= t0 &&
                recorded.events[3].delivery_mono_ns >= recorded.events[0].delivery_mono_ns,
            "HostMonotonicClock through SampleIngress must stamp nondecreasing delivery times");
    replay::ValidateRecording(recorded);
    Require(estimator.EstimateAt(read_t).header.validity == core::SampleValidity::Valid &&
                observer.GetLatestRange(read_t).header.validity == core::SampleValidity::Valid &&
                observer.GetLatestImage().header.validity == core::SampleValidity::Valid,
            "HostMonotonicClock estimates must work directly with estimator and observer");
}

void CheckCsvOutput(const std::filesystem::path& csv_path, std::size_t expected_rows) {
    std::ifstream in(csv_path);
    Require(static_cast<bool>(in), "diagnostics CSV must exist and be readable");
    std::string line;
    Require(static_cast<bool>(std::getline(in, line)), "diagnostics CSV must have a header line");
    Require(line == "time_s,pose_sequence,pose_x_m,pose_y_m,pose_z_m,pose_transport_latency_ms,pose_age_ms,"
                    "pose_validity,imu_sequence,imu_wx_rad_s,imu_wy_rad_s,imu_wz_rad_s,imu_validity,"
                    "range_sequence,range_distance_m,range_age_ms,range_validity,"
                    "image_sequence,image_width_px,image_height_px,image_validity",
            "diagnostics CSV header must match PlotJuggler schema");
    std::size_t rows = 0;
    while (std::getline(in, line)) {
        if (!line.empty()) {
            ++rows;
        }
    }
    Require(rows == expected_rows, "diagnostics CSV row count must match scheduled reads");
}

}  // namespace

int main(int argc, char* argv[]) try {
    if (argc != 4) {
        std::cerr << "Usage: multi_stream_replay_test <synthetic.yaml> <replay.yaml> <output-directory>\n";
        return 2;
    }

    const auto synthetic_config = runtime::LoadRuntimeConfig(argv[1]);
    const auto replay_config = runtime::LoadRuntimeConfig(argv[2]);
    const std::filesystem::path output_dir{argv[3]};
    std::filesystem::create_directories(output_dir);
    const auto recording_path = output_dir / "recording.yaml";
    const auto diagnostics_path = output_dir / "diagnostics.csv";

    const std::vector<std::int64_t> read_times_ns{
        ToNs(0ms),   ToNs(10ms),  ToNs(16ms),  ToNs(20ms),  ToNs(50ms),  ToNs(60ms),
        ToNs(68ms),  ToNs(105ms), ToNs(110ms), ToNs(115ms), ToNs(200ms), ToNs(210ms), ToNs(220ms),
    };

    // 1. Run 4 synthetic sources, persist multi-stream Recording (YAML + binary blobs) to disk.
    const auto synthetic = RunSyntheticFourSources(synthetic_config, read_times_ns);
    CheckSessionSemantics(synthetic);
    replay::SaveRecording(recording_path, synthetic.recording);
    Require(std::filesystem::exists(output_dir / "blobs" / "event_000004.bin") &&
                std::filesystem::exists(output_dir / "blobs" / "event_000009.bin"),
            "image raster payloads must be persisted as sidecar binary blobs");

    // 2. Reload from disk via ReplaySource and re-run through the identical runtime pipeline.
    const auto replayed = RunReplayFromFile(replay_config, recording_path, read_times_ns);
    CheckSessionSemantics(replayed);

    Require(synthetic.delivery_trace == replayed.delivery_trace,
            "synthetic and disk-replayed delivery traces must match identically");
    Require(synthetic.recording.events.size() == replayed.recording.events.size(),
            "replayed recording must contain the same number of events");
    for (std::size_t i = 0; i < synthetic.recording.events.size(); ++i) {
        Require(synthetic.recording.events[i].delivery_mono_ns == replayed.recording.events[i].delivery_mono_ns &&
                    SamplesMatch(synthetic.recording.events[i].sample, replayed.recording.events[i].sample),
                "disk-replayed events, headers, and pixel buffers must match original recording");
    }

    // 3. Export PlotJuggler diagnostics CSV and verify byte-for-byte determinism.
    const auto synthetic_csv = replay::FormatDiagnosticsCsv(synthetic.diagnostics);
    const auto replayed_csv = replay::FormatDiagnosticsCsv(replayed.diagnostics);
    Require(synthetic_csv == replayed_csv, "synthetic and disk-replayed diagnostics CSV must match byte-for-byte");
    replay::SaveDiagnosticsCsv(diagnostics_path, replayed.diagnostics);
    CheckCsvOutput(diagnostics_path, read_times_ns.size());

    // 4. Verify all remaining SampleKind persistence, single-stream pose-only, error guards, controls, and live clock.
    CheckAllRemainingSampleKindsPersistence(output_dir / "checks");
    CheckSingleStreamPoseOnlyWithoutBlobs(output_dir / "checks");
    CheckPersistenceErrorGuards(output_dir / "checks");
    CheckReplaySourceControlsAndValidation(synthetic.recording);
    CheckHostMonotonicClockWithIngress(synthetic_config);

    std::cout << "多流持久化回放与诊断导出验证通过：4 流 10 条事件（含测距/图像侧车）与 13 次读取逐字节一致\n"
              << "回放清单 " << recording_path << "\n诊断曲线 " << diagnostics_path << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
