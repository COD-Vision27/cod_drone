#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace airplan::core {

struct VisionPose {
    // Sample time in the VIO source's clock domain, before host clock mapping.
    std::int64_t source_stamp_ns = 0;
    // Time at receipt on the companion computer's monotonic clock.
    std::int64_t arrival_mono_ns = 0;

    // Reference frame of the pose ("odom" for TideSense's IMU pose).
    std::string frame_id;
    std::array<double, 3> position_m{};
    std::array<double, 4> orientation_xyzw{0.0, 0.0, 0.0, 1.0};
};

struct VisionTracking {
    // TideSense reports tracking separately and does not timestamp that message.
    std::int64_t arrival_mono_ns = 0;
    bool has_valid_pose = false;
};

}  // namespace airplan::core
