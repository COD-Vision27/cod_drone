#include "tidesense_receiver.hpp"

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>

namespace {

std::int64_t MonotonicNowNs() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

}  // namespace

namespace airplan::vio {

TideSenseReceiver::TideSenseReceiver(
    rclcpp::Node& node, PoseCallback on_pose, TrackingCallback on_tracking) {
    if (!on_pose || !on_tracking) {
        throw std::invalid_argument("TideSense requires pose and tracking callbacks");
    }

    rclcpp::SensorDataQoS qos;
    qos.keep_last(1);

    pose_subscription_ = node.create_subscription<geometry_msgs::msg::PoseStamped>(
        "/tidesense/pose", qos,
        [callback = std::move(on_pose)](const geometry_msgs::msg::PoseStamped& message) {
            const auto arrival_mono_ns = MonotonicNowNs();
            const auto& stamp = message.header.stamp;
            const auto source_stamp = std::chrono::seconds{stamp.sec} +
                                      std::chrono::nanoseconds{stamp.nanosec};
            const auto& position = message.pose.position;
            const auto& orientation = message.pose.orientation;
            callback(core::VisionPose{
                source_stamp.count(),
                arrival_mono_ns,
                message.header.frame_id,
                {position.x, position.y, position.z},
                {orientation.x, orientation.y, orientation.z, orientation.w},
            });
        });

    tracking_subscription_ = node.create_subscription<std_msgs::msg::Bool>(
        "/tidesense/tracking", qos,
        [callback = std::move(on_tracking)](const std_msgs::msg::Bool& message) {
            callback(core::VisionTracking{MonotonicNowNs(), message.data});
        });
}

}  // namespace airplan::vio
