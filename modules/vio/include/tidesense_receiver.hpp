#pragma once

#include <functional>
#include <memory>

#include <core/vision_pose.hpp>

namespace rclcpp {
class Node;
class SubscriptionBase;
}

namespace airplan::vio {

class TideSenseReceiver {
public:
    using PoseCallback = std::function<void(const core::VisionPose&)>;
    using TrackingCallback = std::function<void(const core::VisionTracking&)>;

    // Callbacks run as separate events on the supplied node's executor.
    TideSenseReceiver(rclcpp::Node& node, PoseCallback on_pose, TrackingCallback on_tracking);

    TideSenseReceiver(const TideSenseReceiver&) = delete;
    TideSenseReceiver& operator=(const TideSenseReceiver&) = delete;

private:
    std::shared_ptr<rclcpp::SubscriptionBase> pose_subscription_;
    std::shared_ptr<rclcpp::SubscriptionBase> tracking_subscription_;
};

}  // namespace airplan::vio
