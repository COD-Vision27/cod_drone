#pragma once

#include "core/sample_header.hpp"

#include <Eigen/Geometry>

#include <optional>
#include <string>

namespace airplan::core {

struct ImuSample {
    sample_header header;
    // Both vectors use header.frame_id. Specific force is the accelerometer reading
    // before gravity compensation.
    std::optional<Eigen::Vector3d> specific_force_mps2; //imu测量的比力，f = a - g
    std::optional<Eigen::Vector3d> angular_velocity_rad_s; //imu测量的角速度
};

struct LinearVelocity {
    std::string frame_id; //注意这里说的是这个速度属于哪个坐标系，可以与ExternalPose的frame不同
    Eigen::Vector3d value_mps = Eigen::Vector3d::Zero(); //三维线速度
    std::optional<double> precision_mps; //速度精度
};

//外部组件返回的位姿态
struct ExternalPose {
    sample_header header;
    // header.frame_id is the reference frame. Position is the child origin in that
    // reference frame, and orientation rotates vectors from child to reference.
    std::string child_frame_id; //哪个坐标系下的位姿
    std::optional<Eigen::Vector3d> position_m; //位置
    std::optional<Eigen::Quaterniond> orientation; //四元数，姿态
    std::optional<LinearVelocity> velocity; //速度
    std::optional<double> position_precision_m; //位置精度
    // Normalized source quality in [0, 1], if reported.
    std::optional<double> quality; //当前姿态的整体质量
};



struct FlightControllerFeedback {
    sample_header header;
    std::optional<std::string> flight_mode; //飞行模式
    std::optional<bool> armed; //是否已经解锁
    std::optional<bool> estimator_healthy;
    std::optional<bool> rc_override_active;
};

}  // namespace airplan::core
