#pragma once

#include "core/drone_status.hpp"
#include "core/perception_samples.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace airplan::replay {

struct DiagnosticRow {
    std::int64_t now_mono_ns = 0;

    // ExternalPose snapshot (evaluated at now_mono_ns)
    core::SampleValidity pose_validity = core::SampleValidity::Missing;
    std::optional<std::uint64_t> pose_sequence;
    std::optional<Eigen::Vector3d> pose_position_m;
    std::optional<std::int64_t> pose_transport_latency_ns;
    std::optional<std::int64_t> pose_age_ns;

    // Latest IMU snapshot
    core::SampleValidity imu_validity = core::SampleValidity::Missing;
    std::optional<std::uint64_t> imu_sequence;
    std::optional<Eigen::Vector3d> imu_angular_velocity_rad_s;

    // Range snapshot (evaluated at now_mono_ns)
    core::SampleValidity range_validity = core::SampleValidity::Missing;
    std::optional<std::uint64_t> range_sequence;
    std::optional<double> range_distance_m;
    std::optional<std::int64_t> range_age_ns;

    // Latest image metadata snapshot
    core::SampleValidity image_validity = core::SampleValidity::Missing;
    std::optional<std::uint64_t> image_sequence;
    std::optional<std::size_t> image_width_px;
    std::optional<std::size_t> image_height_px;
};

[[nodiscard]] DiagnosticRow MakeDiagnosticRow(std::int64_t now_mono_ns, const core::ExternalPose& pose,
                                              const core::ImuSample& imu = {},
                                              const core::RangeSample& range = {},
                                              const core::ImageFrame& image = {});

// Formats rows as PlotJuggler-friendly CSV (time_s first column; validity 0=Missing, 1=Valid, 2=Invalid).
[[nodiscard]] std::string FormatDiagnosticsCsv(const std::vector<DiagnosticRow>& rows);

void SaveDiagnosticsCsv(const std::filesystem::path& path, const std::vector<DiagnosticRow>& rows);

}  // namespace airplan::replay
