#pragma once

#include "core/drone_status.hpp"

#include <chrono>
#include <cstdint>
#include <mutex>

namespace airplan::state_estimator {

class StateEstimator {
public:
    explicit StateEstimator(std::chrono::nanoseconds max_pose_age);

    // Called by the source callback. The latest received pose is stored by value.
    void UpdatePose(const core::ExternalPose& pose);
    void UpdateImu(const core::ImuSample& imu);

    // Clears both inputs. Reads report Missing until a new sample arrives.
    void Reset();

    // Returns a copy with validity evaluated at the supplied host monotonic time.
    [[nodiscard]] core::ExternalPose EstimateAt(std::int64_t now_mono_ns) const;

    // Returns the latest IMU sample as reported by the source.
    [[nodiscard]] core::ImuSample GetLatestImu() const;

private:
    const std::chrono::nanoseconds max_pose_age_;
    mutable std::mutex mutex_;
    core::ExternalPose latest_pose_;
    core::ImuSample latest_imu_;
};

}  // namespace airplan::state_estimator
