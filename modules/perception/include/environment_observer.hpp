#pragma once

#include "core/perception_samples.hpp"

#include <chrono>
#include <cstdint>
#include <mutex>

namespace airplan::perception {

class EnvironmentObserver {
public:
    explicit EnvironmentObserver(std::chrono::nanoseconds max_range_age);

    // Called by the data source callback to store the latest range or image sample.
    void UpdateRange(const core::RangeSample& range);
    void UpdateImage(const core::ImageFrame& image);

    // Returns a snapshot whose validity is evaluated at the supplied monotonic time.
    [[nodiscard]] core::RangeSample GetLatestRange(std::int64_t now_mono_ns) const;

    // Returns the latest image frame as reported by the source (pixel buffer is shared read-only).
    [[nodiscard]] core::ImageFrame GetLatestImage() const;

private:
    const std::chrono::nanoseconds max_range_age_;
    mutable std::mutex mutex_;
    core::RangeSample latest_range_;
    core::ImageFrame latest_image_;
};

}  // namespace airplan::perception
