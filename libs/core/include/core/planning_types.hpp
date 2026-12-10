#pragma once

#include "core/sample_header.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <optional>

namespace airplan::core {

struct Goal {
    sample_header header;
    // Desired position in header.frame_id, in meters.
    std::optional<Eigen::Vector3d> position_m;
};

struct PlanningReference {
    sample_header header;
    // Position reference for the current control step, in header.frame_id.
    std::optional<Eigen::Vector3d> position_m;
};

struct ControlCandidate {
    sample_header header;
    // Linear velocity in header.frame_id, in meters per second.
    std::optional<Eigen::Vector3d> linear_velocity_mps;

    // Exclusive deadline on the host monotonic clock. An absent deadline
    // or a read at or after the deadline makes the candidate unusable.
    std::optional<std::int64_t> valid_until_mono_ns;
};

}  // namespace airplan::core
