#include "state_estimator.hpp"

#include <stdexcept>

namespace airplan::state_estimator {

StateEstimator::StateEstimator(std::chrono::nanoseconds max_pose_age)
    : max_pose_age_(max_pose_age) {
    if (max_pose_age_ < std::chrono::nanoseconds::zero()) {
        throw std::invalid_argument("max_pose_age must be nonnegative");
    }
}

void StateEstimator::UpdatePose(const core::ExternalPose& pose) {
    const std::lock_guard<std::mutex> lock(mutex_);
    latest_pose_ = pose;
}

void StateEstimator::UpdateImu(const core::ImuSample& imu) {
    const std::lock_guard<std::mutex> lock(mutex_);
    latest_imu_ = imu;
}

core::ImuSample StateEstimator::GetLatestImu() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return latest_imu_;
}

void StateEstimator::Reset() {
    const std::lock_guard<std::mutex> lock(mutex_);
    latest_pose_ = core::ExternalPose{};
    latest_imu_ = core::ImuSample{};
}

core::ExternalPose StateEstimator::EstimateAt(std::int64_t now_mono_ns) const {
    core::ExternalPose estimate;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        estimate = latest_pose_;
    }

    if (estimate.header.validity != core::SampleValidity::Valid) {
        return estimate;
    }

    const auto age_ns = estimate.header.age_at_ns(now_mono_ns);
    const bool has_pose = !estimate.header.frame_id.empty() && !estimate.child_frame_id.empty() &&
                          estimate.position_m && estimate.position_m->allFinite() &&
                          estimate.orientation && estimate.orientation->coeffs().allFinite() &&
                          !estimate.orientation->coeffs().isZero(0.0);
    if (!has_pose || !age_ns || *age_ns > max_pose_age_.count()) {
        estimate.header.validity = core::SampleValidity::Invalid;
    }
    return estimate;
}

}  // namespace airplan::state_estimator
