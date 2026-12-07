#include "tidesense_receiver.hpp"

#include <cinttypes>
#include <memory>
#include <optional>

#include <rclcpp/rclcpp.hpp>

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("airplan_tidesense_receiver");
    const auto logger = node->get_logger();
    rclcpp::Clock log_clock{RCL_STEADY_TIME};
    std::optional<bool> last_tracking;

    airplan::vio::TideSenseReceiver receiver(
        *node,
        [&logger, &log_clock](const airplan::core::VisionPose& pose) {
            const auto& p = pose.position_m;
            const auto& q = pose.orientation_xyzw;
            RCLCPP_INFO_THROTTLE(
                logger, log_clock, 200,
                "pose source_stamp_ns=%" PRId64 " arrival_mono_ns=%" PRId64 " frame=%s "
                "position_m=(%.6f, %.6f, %.6f) orientation_xyzw=(%.6f, %.6f, %.6f, %.6f)",
                pose.source_stamp_ns, pose.arrival_mono_ns, pose.frame_id.c_str(),
                p[0], p[1], p[2], q[0], q[1], q[2], q[3]);
        },
        [&logger, &last_tracking](const airplan::core::VisionTracking& tracking) {
            if (last_tracking == tracking.has_valid_pose) {
                return;
            }
            last_tracking = tracking.has_valid_pose;
            RCLCPP_INFO(logger, "tracking=%s arrival_mono_ns=%" PRId64,
                        tracking.has_valid_pose ? "true" : "false", tracking.arrival_mono_ns);
        });

    RCLCPP_INFO(logger, "Waiting for TideSense pose and tracking.");
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
