#include "replay_source.hpp"

#include "yaml_convert.hpp"

#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace {

using airplan::core::DepthDistanceModel;
using airplan::core::DepthFrame;
using airplan::core::ExternalPose;
using airplan::core::FlightControllerFeedback;
using airplan::core::ImageFrame;
using airplan::core::ImuSample;
using airplan::core::LinearVelocity;
using airplan::core::OpticalFlowSample;
using airplan::core::OpticalFlowUnit;
using airplan::core::PixelEncoding;
using airplan::core::RangeSample;
using airplan::core::RasterBuffer;
using airplan::core::SampleKind;
using airplan::core::SampleValidity;
using airplan::core::SourceCapability;
using airplan::core::SourceSample;
using airplan::core::sample_header;

constexpr int kFormatVersion = 2;

const char* KindName(SampleKind kind) {
    switch (kind) {
        case SampleKind::Imu: return "imu";
        case SampleKind::Image: return "image";
        case SampleKind::ExternalPose: return "external_pose";
        case SampleKind::FlightControllerFeedback: return "flight_controller_feedback";
        case SampleKind::Depth: return "depth";
        case SampleKind::Range: return "range";
        case SampleKind::OpticalFlow: return "optical_flow";
    }
    throw std::invalid_argument("Unknown sample kind");
}

SampleKind ReadKind(const YAML::Node& node) {
    const auto value = node.as<std::string>();
    if (value == "imu") return SampleKind::Imu;
    if (value == "image") return SampleKind::Image;
    if (value == "external_pose") return SampleKind::ExternalPose;
    if (value == "flight_controller_feedback") return SampleKind::FlightControllerFeedback;
    if (value == "depth") return SampleKind::Depth;
    if (value == "range") return SampleKind::Range;
    if (value == "optical_flow") return SampleKind::OpticalFlow;
    throw YAML::RepresentationException(node.Mark(), "Unknown sample kind '" + value + "'");
}

const char* ValidityName(SampleValidity validity) {
    switch (validity) {
        case SampleValidity::Valid: return "valid";
        case SampleValidity::Missing: return "missing";
        case SampleValidity::Invalid: return "invalid";
    }
    throw std::invalid_argument("Unknown sample validity");
}

SampleValidity ReadValidity(const YAML::Node& node) {
    const auto value = node.as<std::string>();
    if (value == "valid") return SampleValidity::Valid;
    if (value == "missing") return SampleValidity::Missing;
    if (value == "invalid") return SampleValidity::Invalid;
    throw YAML::RepresentationException(node.Mark(), "Unknown sample validity '" + value + "'");
}

const char* PixelEncodingName(PixelEncoding encoding) {
    switch (encoding) {
        case PixelEncoding::Mono8: return "mono8";
        case PixelEncoding::Rgb8: return "rgb8";
        case PixelEncoding::Bgr8: return "bgr8";
        case PixelEncoding::Uint16LE: return "uint16le";
        case PixelEncoding::Float32LE: return "float32le";
    }
    throw std::invalid_argument("Unknown pixel encoding");
}

PixelEncoding ReadPixelEncoding(const YAML::Node& node) {
    const auto value = node.as<std::string>();
    if (value == "mono8") return PixelEncoding::Mono8;
    if (value == "rgb8") return PixelEncoding::Rgb8;
    if (value == "bgr8") return PixelEncoding::Bgr8;
    if (value == "uint16le") return PixelEncoding::Uint16LE;
    if (value == "float32le") return PixelEncoding::Float32LE;
    throw YAML::RepresentationException(node.Mark(), "Unknown pixel encoding '" + value + "'");
}

const char* DepthModelName(DepthDistanceModel model) {
    switch (model) {
        case DepthDistanceModel::OpticalAxis: return "optical_axis";
        case DepthDistanceModel::AlongRay: return "along_ray";
    }
    throw std::invalid_argument("Unknown depth distance model");
}

DepthDistanceModel ReadDepthModel(const YAML::Node& node) {
    const auto value = node.as<std::string>();
    if (value == "optical_axis") return DepthDistanceModel::OpticalAxis;
    if (value == "along_ray") return DepthDistanceModel::AlongRay;
    throw YAML::RepresentationException(node.Mark(), "Unknown depth distance model '" + value + "'");
}

const char* OpticalFlowUnitName(OpticalFlowUnit unit) {
    switch (unit) {
        case OpticalFlowUnit::Pixels: return "pixels";
        case OpticalFlowUnit::Radians: return "radians";
    }
    throw std::invalid_argument("Unknown optical flow unit");
}

OpticalFlowUnit ReadOpticalFlowUnit(const YAML::Node& node) {
    const auto value = node.as<std::string>();
    if (value == "pixels") return OpticalFlowUnit::Pixels;
    if (value == "radians") return OpticalFlowUnit::Radians;
    throw YAML::RepresentationException(node.Mark(), "Unknown optical flow unit '" + value + "'");
}

template <typename T>
std::optional<T> ReadOptional(const YAML::Node& node) {
    if (!node || node.IsNull()) {
        return std::nullopt;
    }
    return node.as<T>();
}

template <typename T>
void WriteOptional(YAML::Node& node, const char* key, const std::optional<T>& value) {
    if (value) {
        node[key] = *value;
    }
}

std::array<double, 2> ToArray2(const Eigen::Vector2d& value) { return {value.x(), value.y()}; }

Eigen::Vector2d ReadVector2(const YAML::Node& node) {
    const auto xy = node.as<std::array<double, 2>>();
    return {xy[0], xy[1]};
}

std::array<double, 3> ToArray3(const Eigen::Vector3d& value) { return {value.x(), value.y(), value.z()}; }

Eigen::Vector3d ReadVector3(const YAML::Node& node) {
    const auto xyz = node.as<std::array<double, 3>>();
    return {xyz[0], xyz[1], xyz[2]};
}

YAML::Node EncodeHeader(const sample_header& header) {
    YAML::Node node;
    node["schema_version"] = header.schema_version;
    node["source_id"] = header.source_id;
    node["sequence"] = header.sequence;
    node["frame_id"] = header.frame_id;
    node["validity"] = ValidityName(header.validity);
    WriteOptional(node, "source_stamp_ns", header.source_stamp_ns);
    node["source_clock_domain"] = header.source_clock_domain;
    WriteOptional(node, "capture_mono_ns", header.capture_mono_ns);
    WriteOptional(node, "arrival_mono_ns", header.arrival_mono_ns);
    return node;
}

sample_header DecodeHeader(const YAML::Node& node) {
    if (!node || !node.IsMap()) {
        throw std::invalid_argument("Replay event requires a header map");
    }
    sample_header header;
    header.schema_version = node["schema_version"].as<std::uint16_t>();
    header.source_id = node["source_id"].as<std::string>();
    header.sequence = node["sequence"].as<std::uint64_t>();
    header.frame_id = node["frame_id"].as<std::string>();
    header.validity = ReadValidity(node["validity"]);
    header.source_stamp_ns = ReadOptional<std::int64_t>(node["source_stamp_ns"]);
    header.source_clock_domain = node["source_clock_domain"].as<std::string>();
    header.capture_mono_ns = ReadOptional<std::int64_t>(node["capture_mono_ns"]);
    header.arrival_mono_ns = ReadOptional<std::int64_t>(node["arrival_mono_ns"]);
    return header;
}

std::filesystem::path ManifestBaseDir(const std::filesystem::path& manifest_path) {
    return manifest_path.has_parent_path() ? manifest_path.parent_path() : std::filesystem::path{"."};
}

YAML::Node EncodeRaster(const RasterBuffer& raster, const std::filesystem::path& base_dir, std::size_t event_index) {
    std::ostringstream filename;
    filename << "event_" << std::setw(6) << std::setfill('0') << event_index << ".bin";
    const std::filesystem::path rel_path = std::filesystem::path{"blobs"} / filename.str();
    const std::filesystem::path full_path = base_dir / rel_path;
    std::filesystem::create_directories(full_path.parent_path());

    std::ofstream out(full_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Cannot open raster blob '" + full_path.string() + "' for writing");
    }
    const auto byte_count = raster.size_bytes();
    out.write(reinterpret_cast<const char*>(raster.data()), static_cast<std::streamsize>(byte_count));
    out.close();
    if (!out) {
        throw std::runtime_error("Failed writing raster blob '" + full_path.string() + "'");
    }

    YAML::Node node;
    node["width_px"] = raster.width_px();
    node["height_px"] = raster.height_px();
    node["row_stride_bytes"] = raster.row_stride_bytes();
    node["encoding"] = PixelEncodingName(raster.encoding());
    node["size_bytes"] = byte_count;
    node["blob"] = rel_path.generic_string();
    return node;
}

RasterBuffer DecodeRaster(const YAML::Node& node, const std::filesystem::path& base_dir) {
    if (!node.IsMap()) {
        throw std::invalid_argument("Raster pixels node must be a map");
    }
    const auto width_px = node["width_px"].as<std::size_t>();
    const auto height_px = node["height_px"].as<std::size_t>();
    const auto row_stride_bytes = node["row_stride_bytes"].as<std::size_t>();
    const auto encoding = ReadPixelEncoding(node["encoding"]);
    const auto expected_size = node["size_bytes"].as<std::size_t>();
    const std::filesystem::path rel_path{node["blob"].as<std::string>()};
    if (rel_path.empty() || rel_path.is_absolute()) {
        throw std::invalid_argument("Raster blob path must be a non-empty relative path");
    }
    for (const auto& part : rel_path) {
        if (part == "..") {
            throw std::invalid_argument("Raster blob path must not contain parent traversal ('..')");
        }
    }

    const std::filesystem::path full_path = base_dir / rel_path;
    std::ifstream in(full_path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Cannot open raster blob '" + full_path.string() + "'");
    }
    const auto stream_size = in.tellg();
    if (stream_size < 0 || static_cast<std::size_t>(stream_size) != expected_size) {
        throw std::runtime_error("Raster blob '" + full_path.string() + "' size does not match manifest");
    }
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(expected_size);
    if (expected_size > 0) {
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(expected_size));
        if (!in) {
            throw std::runtime_error("Failed reading raster blob '" + full_path.string() + "'");
        }
    }
    return RasterBuffer{width_px, height_px, row_stride_bytes, encoding, std::move(bytes)};
}

YAML::Node EncodeSamplePayload(const SourceSample& sample, const std::filesystem::path& base_dir,
                               std::size_t event_index) {
    YAML::Node node;
    node["kind"] = KindName(airplan::core::SampleKindOf(sample));
    node["header"] = EncodeHeader(airplan::core::SampleHeaderOf(sample));

    std::visit(
        [&](const auto& message) {
            using Message = std::decay_t<decltype(message)>;
            if constexpr (std::is_same_v<Message, ImuSample>) {
                if (message.specific_force_mps2) {
                    node["specific_force_mps2"] = ToArray3(*message.specific_force_mps2);
                }
                if (message.angular_velocity_rad_s) {
                    node["angular_velocity_rad_s"] = ToArray3(*message.angular_velocity_rad_s);
                }
            } else if constexpr (std::is_same_v<Message, ExternalPose>) {
                node["child_frame_id"] = message.child_frame_id;
                if (message.position_m) {
                    node["position_m"] = ToArray3(*message.position_m);
                }
                if (message.orientation) {
                    const auto& q = *message.orientation;
                    node["quaternion_wxyz"] = std::array<double, 4>{q.w(), q.x(), q.y(), q.z()};
                }
                if (message.velocity) {
                    YAML::Node vel;
                    vel["frame_id"] = message.velocity->frame_id;
                    vel["value_mps"] = ToArray3(message.velocity->value_mps);
                    WriteOptional(vel, "precision_mps", message.velocity->precision_mps);
                    node["velocity"] = vel;
                }
                WriteOptional(node, "position_precision_m", message.position_precision_m);
                WriteOptional(node, "quality", message.quality);
            } else if constexpr (std::is_same_v<Message, RangeSample>) {
                WriteOptional(node, "distance_m", message.distance_m);
                if (message.direction) {
                    node["direction"] = ToArray3(*message.direction);
                }
                WriteOptional(node, "min_range_m", message.min_range_m);
                WriteOptional(node, "max_range_m", message.max_range_m);
                WriteOptional(node, "quality", message.quality);
            } else if constexpr (std::is_same_v<Message, ImageFrame>) {
                node["calibration_id"] = message.calibration_id;
                if (message.pixels) {
                    node["pixels"] = EncodeRaster(*message.pixels, base_dir, event_index);
                }
            } else if constexpr (std::is_same_v<Message, DepthFrame>) {
                node["calibration_id"] = message.calibration_id;
                if (message.pixels) {
                    node["pixels"] = EncodeRaster(*message.pixels, base_dir, event_index);
                }
                if (message.distance_model) {
                    node["distance_model"] = DepthModelName(*message.distance_model);
                }
                WriteOptional(node, "meters_per_unit", message.meters_per_unit);
                WriteOptional(node, "invalid_raw_value", message.invalid_raw_value);
            } else if constexpr (std::is_same_v<Message, FlightControllerFeedback>) {
                WriteOptional(node, "flight_mode", message.flight_mode);
                WriteOptional(node, "armed", message.armed);
                WriteOptional(node, "estimator_healthy", message.estimator_healthy);
                WriteOptional(node, "rc_override_active", message.rc_override_active);
            } else if constexpr (std::is_same_v<Message, OpticalFlowSample>) {
                if (message.displacement) {
                    node["displacement"] = ToArray2(*message.displacement);
                }
                if (message.unit) {
                    node["unit"] = OpticalFlowUnitName(*message.unit);
                }
                if (message.integration_time) {
                    node["integration_time_ns"] = message.integration_time->count();
                }
                WriteOptional(node, "quality", message.quality);
            }
        },
        sample);
    return node;
}

SourceSample DecodeSamplePayload(const YAML::Node& node, const std::filesystem::path& base_dir) {
    const auto kind = ReadKind(node["kind"]);
    auto header = DecodeHeader(node["header"]);

    switch (kind) {
        case SampleKind::Imu: {
            ImuSample sample;
            sample.header = std::move(header);
            if (const auto force = node["specific_force_mps2"]; force && !force.IsNull()) {
                sample.specific_force_mps2 = ReadVector3(force);
            }
            if (const auto gyro = node["angular_velocity_rad_s"]; gyro && !gyro.IsNull()) {
                sample.angular_velocity_rad_s = ReadVector3(gyro);
            }
            return sample;
        }
        case SampleKind::ExternalPose: {
            ExternalPose pose;
            pose.header = std::move(header);
            pose.child_frame_id = node["child_frame_id"].as<std::string>();
            if (const auto pos = node["position_m"]; pos && !pos.IsNull()) {
                pose.position_m = ReadVector3(pos);
            }
            if (const auto quat = ReadOptional<std::array<double, 4>>(node["quaternion_wxyz"])) {
                const auto& [w, x, y, z] = *quat;
                pose.orientation = Eigen::Quaterniond{w, x, y, z};
            }
            if (const auto vel = node["velocity"]; vel && !vel.IsNull()) {
                pose.velocity = LinearVelocity{vel["frame_id"].as<std::string>(), ReadVector3(vel["value_mps"]),
                                               ReadOptional<double>(vel["precision_mps"])};
            }
            pose.position_precision_m = ReadOptional<double>(node["position_precision_m"]);
            pose.quality = ReadOptional<double>(node["quality"]);
            return pose;
        }
        case SampleKind::Range: {
            RangeSample range;
            range.header = std::move(header);
            range.distance_m = ReadOptional<double>(node["distance_m"]);
            if (const auto dir = node["direction"]; dir && !dir.IsNull()) {
                range.direction = ReadVector3(dir);
            }
            range.min_range_m = ReadOptional<double>(node["min_range_m"]);
            range.max_range_m = ReadOptional<double>(node["max_range_m"]);
            range.quality = ReadOptional<double>(node["quality"]);
            return range;
        }
        case SampleKind::Image: {
            ImageFrame frame;
            frame.header = std::move(header);
            frame.calibration_id = node["calibration_id"].as<std::string>();
            if (const auto pixels = node["pixels"]; pixels && !pixels.IsNull()) {
                frame.pixels = DecodeRaster(pixels, base_dir);
            }
            return frame;
        }
        case SampleKind::Depth: {
            DepthFrame frame;
            frame.header = std::move(header);
            frame.calibration_id = node["calibration_id"].as<std::string>();
            if (const auto pixels = node["pixels"]; pixels && !pixels.IsNull()) {
                frame.pixels = DecodeRaster(pixels, base_dir);
            }
            if (const auto model = node["distance_model"]; model && !model.IsNull()) {
                frame.distance_model = ReadDepthModel(model);
            }
            frame.meters_per_unit = ReadOptional<double>(node["meters_per_unit"]);
            frame.invalid_raw_value = ReadOptional<double>(node["invalid_raw_value"]);
            return frame;
        }
        case SampleKind::FlightControllerFeedback: {
            FlightControllerFeedback fb;
            fb.header = std::move(header);
            fb.flight_mode = ReadOptional<std::string>(node["flight_mode"]);
            fb.armed = ReadOptional<bool>(node["armed"]);
            fb.estimator_healthy = ReadOptional<bool>(node["estimator_healthy"]);
            fb.rc_override_active = ReadOptional<bool>(node["rc_override_active"]);
            return fb;
        }
        case SampleKind::OpticalFlow: {
            OpticalFlowSample flow;
            flow.header = std::move(header);
            if (const auto disp = node["displacement"]; disp && !disp.IsNull()) {
                flow.displacement = ReadVector2(disp);
            }
            if (const auto unit = node["unit"]; unit && !unit.IsNull()) {
                flow.unit = ReadOpticalFlowUnit(unit);
            }
            if (const auto dt_ns = ReadOptional<std::int64_t>(node["integration_time_ns"])) {
                flow.integration_time = std::chrono::nanoseconds{*dt_ns};
            }
            flow.quality = ReadOptional<double>(node["quality"]);
            return flow;
        }
    }
    throw std::invalid_argument("Unsupported sample kind in replay manifest");
}

}  // namespace

namespace airplan::replay {

void ValidateRecording(const Recording& recording) {
    if (recording.streams.empty()) {
        throw std::invalid_argument("Replay recording requires at least one declared stream");
    }

    std::map<std::string, core::SourceCapability> declared_streams;
    for (const auto& stream : recording.streams) {
        if (stream.source_id.empty() || stream.frame_id.empty()) {
            throw std::invalid_argument("Replay stream requires non-empty source_id and frame_id");
        }
        const auto [existing, inserted] = declared_streams.emplace(stream.source_id, stream);
        if (!inserted) {
            throw std::invalid_argument("Replay recording has duplicate stream ID '" + existing->first + "'");
        }
    }

    std::optional<std::int64_t> previous_delivery;
    for (const auto& event : recording.events) {
        const auto& header = core::SampleHeaderOf(event.sample);
        const auto kind = core::SampleKindOf(event.sample);
        const auto stream = declared_streams.find(header.source_id);
        if (stream == declared_streams.end()) {
            throw std::invalid_argument("Replay event references undeclared stream '" + header.source_id + "'");
        }
        if (stream->second.kind != kind) {
            throw std::invalid_argument("Replay event kind does not match stream '" + header.source_id + "'");
        }
        if (stream->second.frame_id != header.frame_id) {
            throw std::invalid_argument("Replay event frame_id does not match stream '" + header.source_id + "'");
        }
        if (previous_delivery && event.delivery_mono_ns < *previous_delivery) {
            throw std::invalid_argument("Replay recording requires delivery_mono_ns in nondecreasing order");
        }
        previous_delivery = event.delivery_mono_ns;
    }
}

void SaveRecording(const std::filesystem::path& manifest_path, const Recording& recording) {
    ValidateRecording(recording);
    const auto base_dir = ManifestBaseDir(manifest_path);
    if (manifest_path.has_parent_path() && !manifest_path.parent_path().empty()) {
        std::filesystem::create_directories(manifest_path.parent_path());
    }

    YAML::Node root;
    root["format_version"] = kFormatVersion;

    YAML::Node streams(YAML::NodeType::Sequence);
    for (const auto& stream : recording.streams) {
        YAML::Node entry;
        entry["kind"] = KindName(stream.kind);
        entry["source_id"] = stream.source_id;
        entry["frame_id"] = stream.frame_id;
        streams.push_back(entry);
    }
    root["streams"] = streams;

    YAML::Node events(YAML::NodeType::Sequence);
    for (std::size_t i = 0; i < recording.events.size(); ++i) {
        const auto& event = recording.events[i];
        YAML::Node entry = EncodeSamplePayload(event.sample, base_dir, i);
        entry["delivery_mono_ns"] = event.delivery_mono_ns;
        events.push_back(entry);
    }
    root["events"] = events;

    std::ofstream output(manifest_path);
    output << YAML::Dump(root) << '\n';
    output.close();
    if (!output) {
        throw std::runtime_error("Cannot write replay manifest '" + manifest_path.string() + "'");
    }
}

Recording LoadRecording(const std::filesystem::path& manifest_path) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(manifest_path.string());
    } catch (const std::exception& error) {
        throw std::runtime_error("Cannot load replay manifest '" + manifest_path.string() + "': " + error.what());
    }
    if (!root.IsMap()) {
        throw std::invalid_argument("Replay manifest '" + manifest_path.string() + "' root must be a map");
    }
    const auto version = root["format_version"];
    if (!version || version.as<int>() != kFormatVersion) {
        throw std::invalid_argument("Unsupported replay manifest format_version in '" + manifest_path.string() + "'");
    }
    const auto streams_node = root["streams"];
    const auto events_node = root["events"];
    if (!streams_node.IsSequence() || !events_node.IsSequence()) {
        throw std::invalid_argument("Replay manifest requires 'streams' and 'events' sequences");
    }

    Recording recording;
    for (const auto& stream_node : streams_node) {
        if (!stream_node.IsMap()) {
            throw std::invalid_argument("Each stream entry in replay manifest must be a map");
        }
        recording.streams.push_back({ReadKind(stream_node["kind"]), stream_node["source_id"].as<std::string>(),
                                     stream_node["frame_id"].as<std::string>()});
    }

    const auto base_dir = ManifestBaseDir(manifest_path);
    for (const auto& event_node : events_node) {
        if (!event_node.IsMap()) {
            throw std::invalid_argument("Each event entry in replay manifest must be a map");
        }
        const auto delivery_mono_ns = event_node["delivery_mono_ns"].as<std::int64_t>();
        recording.events.push_back({delivery_mono_ns, DecodeSamplePayload(event_node, base_dir)});
    }

    ValidateRecording(recording);
    return recording;
}

ReplaySource::ReplaySource(const std::filesystem::path& manifest_path)
    : ReplaySource(LoadRecording(manifest_path)) {}

ReplaySource::ReplaySource(const std::filesystem::path& manifest_path, core::VirtualClock& clock)
    : ReplaySource(LoadRecording(manifest_path), clock) {}

ReplaySource::ReplaySource(Recording recording) : recording_(std::move(recording)) {
    ValidateRecording(recording_);
}

ReplaySource::ReplaySource(Recording recording, core::VirtualClock& clock)
    : recording_(std::move(recording)), clock_(&clock) {
    ValidateRecording(recording_);
}

std::vector<core::SourceCapability> ReplaySource::Capabilities() const { return recording_.streams; }

void ReplaySource::Start(SampleCallback on_sample) {
    if (on_sample_ || !on_sample) {
        throw std::logic_error("Start requires a stopped replay source and a callback");
    }
    next_ = 0;
    last_advance_ns_.reset();
    on_sample_ = std::move(on_sample);
}

void ReplaySource::Stop() { on_sample_ = {}; }

void ReplaySource::AdvanceTo(std::int64_t target_mono_ns) {
    if (!on_sample_) {
        return;
    }
    if (last_advance_ns_ && target_mono_ns < *last_advance_ns_) {
        throw std::invalid_argument("Replay time must advance monotonically");
    }
    if (clock_ && target_mono_ns < clock_->NowMonoNs()) {
        throw std::invalid_argument("Replay target time precedes virtual clock");
    }
    last_advance_ns_ = target_mono_ns;
    while (on_sample_ && next_ < recording_.events.size() &&
           recording_.events[next_].delivery_mono_ns <= target_mono_ns) {
        const auto& event = recording_.events[next_];
        if (clock_) {
            clock_->AdvanceTo(event.delivery_mono_ns);
        }
        ++next_;
        const auto callback = on_sample_;
        callback(event.sample);
    }
    if (clock_ && on_sample_) {
        clock_->AdvanceTo(target_mono_ns);
    }
}

std::optional<std::int64_t> ReplaySource::NextDeliveryMonoNs() const {
    if (next_ >= recording_.events.size()) {
        return std::nullopt;
    }
    return recording_.events[next_].delivery_mono_ns;
}

}  // namespace airplan::replay
