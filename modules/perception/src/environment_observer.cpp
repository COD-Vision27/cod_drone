#include "environment_observer.hpp"

#include <cmath>
#include <stdexcept>

namespace airplan::perception {

EnvironmentObserver::EnvironmentObserver(std::chrono::nanoseconds max_range_age)
    : max_range_age_(max_range_age) {
    if (max_range_age_ < std::chrono::nanoseconds::zero()) {
        throw std::invalid_argument("max_range_age must be nonnegative");
    }
}

void EnvironmentObserver::UpdateRange(const core::RangeSample& range) {
    const std::lock_guard<std::mutex> lock(mutex_);
    latest_range_ = range;
}

void EnvironmentObserver::UpdateImage(const core::ImageFrame& image) {
    const std::lock_guard<std::mutex> lock(mutex_);
    latest_image_ = image;
}

core::ImageFrame EnvironmentObserver::GetLatestImage() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return latest_image_;
}

core::RangeSample EnvironmentObserver::GetLatestRange(std::int64_t now_mono_ns) const {
    core::RangeSample observation;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        observation = latest_range_;
    }

    if (observation.header.validity != core::SampleValidity::Valid) {
        return observation;
    }

    const auto age_ns = observation.header.age_at_ns(now_mono_ns);
    const bool has_distance = observation.distance_m && std::isfinite(*observation.distance_m) &&
                              *observation.distance_m >= 0.0;
    const bool has_direction = !observation.header.frame_id.empty() && observation.direction &&
                               observation.direction->allFinite() && !observation.direction->isZero(0.0);
    if (!age_ns || *age_ns > max_range_age_.count() || !has_distance || !has_direction) {
        observation.header.validity = core::SampleValidity::Invalid;
        return observation;
    }

    observation.direction = observation.direction->stableNormalized();
    return observation;
}

}  // namespace airplan::perception
