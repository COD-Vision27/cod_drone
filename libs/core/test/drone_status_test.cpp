#include "core/drone_status.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>

namespace {

using airplan::core::ExternalPose;
using airplan::core::FlightControllerFeedback;
using airplan::core::ImuSample;
using airplan::core::LinearVelocity;
using airplan::core::SampleValidity;

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void TestImu() {
    const ImuSample missing;
    Require(missing.header.validity == SampleValidity::Missing &&
                !missing.specific_force_mps2 && !missing.angular_velocity_rad_s,
            "an unreported IMU sample has no measurements");

    ImuSample sample;
    sample.header.frame_id = "imu_link";
    sample.header.capture_mono_ns = 100;
    sample.header.validity = SampleValidity::Valid;
    sample.specific_force_mps2 = Eigen::Vector3d{0.0, 0.0, -9.81};
    sample.angular_velocity_rad_s = Eigen::Vector3d::Zero();
    Require(sample.specific_force_mps2 && sample.specific_force_mps2->z() == -9.81 &&
                sample.angular_velocity_rad_s && sample.angular_velocity_rad_s->isZero(),
            "a valid IMU sample can report zero angular rate");
}

void TestExternalPose() {
    const ExternalPose missing;
    Require(missing.header.validity == SampleValidity::Missing && !missing.position_m &&
                !missing.orientation && !missing.velocity && !missing.position_precision_m && !missing.quality,
            "an unreported pose has no data");

    ExternalPose pose;
    pose.header.frame_id = "odom";
    pose.header.capture_mono_ns = 200;
    pose.header.validity = SampleValidity::Valid;
    pose.child_frame_id = "fc_body_frd";
    pose.position_m = Eigen::Vector3d::Zero();
    pose.orientation = Eigen::Quaterniond::Identity();
    Require(pose.position_m && pose.position_m->isZero() && pose.orientation &&
                pose.orientation->isApprox(Eigen::Quaterniond::Identity()) && !pose.velocity,
            "a pose at the origin can be reported without velocity");

    pose.velocity = LinearVelocity{"fc_body_frd", Eigen::Vector3d::Zero(), std::nullopt};
    pose.quality = 0.0;
    Require(pose.velocity && pose.velocity->value_mps.isZero() &&
                pose.velocity->frame_id == "fc_body_frd" && !pose.velocity->precision_mps && pose.quality == 0.0,
            "measured zero velocity and zero quality are distinct from missing values");
}

void TestFeedback() {
    const FlightControllerFeedback missing;
    Require(missing.header.validity == SampleValidity::Missing && !missing.flight_mode &&
                !missing.armed && !missing.estimator_healthy && !missing.rc_override_active,
            "an unreported feedback sample has no state flags");

    FlightControllerFeedback feedback;
    feedback.header.source_id = "flight_controller";
    feedback.header.arrival_mono_ns = 300;
    feedback.header.validity = SampleValidity::Valid;
    feedback.flight_mode = "MANUAL";
    feedback.armed = false;
    feedback.estimator_healthy = true;
    Require(feedback.flight_mode == "MANUAL" && feedback.armed == false &&
                feedback.estimator_healthy == true && !feedback.rc_override_active,
            "an explicit false remains available alongside an unreported flag");
}

}  // namespace

int main() {
    try {
        TestImu();
        TestExternalPose();
        TestFeedback();
        std::cout << "Drone status tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
