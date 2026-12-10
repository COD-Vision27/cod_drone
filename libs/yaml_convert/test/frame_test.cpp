#include "yaml_convert.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using airplan::core::FramesConfig;

constexpr auto root_frame = "fc_body_frd";
constexpr auto front_frame = "front_camera_optical";
constexpr auto down_frame = "down_camera_optical";

void Require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void ExpectVector(const Eigen::Vector3d& actual, const Eigen::Vector3d& expected, std::string_view message) {
    Require((actual - expected).cwiseAbs().maxCoeff() < 1e-9, message);
}

template <typename Error, typename Operation>
void ExpectError(Operation operation, std::string_view detail, std::string_view context) {
    try {
        operation();
    } catch (const Error& error) {
        const std::string_view message = error.what();
        Require(message.find(detail) != std::string_view::npos, message);
        Require(message.find(context) != std::string_view::npos, message);
        return;
    }
    throw std::runtime_error("Expected failure for " + std::string(detail));
}

void TestKnownTransforms() {
    const auto config = YAML::Load(R"(
root_frame: fc_body_frd
transforms:
  - parent: fc_body_frd
    child: front_camera_optical
    translation_m: [0.10, 0, 0]
    quaternion_wxyz: [1, 1, 1, 1]
  - parent: fc_body_frd
    child: down_camera_optical
    translation_m: [0.02, 0, 0.04]
    quaternion_wxyz: [0.7071067811865476, 0, 0, 0.7071067811865476]
)").as<FramesConfig>();

    const Eigen::Vector3d optical_axis = Eigen::Vector3d::UnitZ();
    const auto body_from_front = config.LookupTransform(root_frame, front_frame);
    const auto body_from_down = config.LookupTransform(root_frame, down_frame);
    ExpectVector(body_from_front.linear() * optical_axis, Eigen::Vector3d::UnitX(), "front optical axis");
    ExpectVector(body_from_down.linear() * optical_axis, Eigen::Vector3d::UnitZ(), "down optical axis");
    ExpectVector(body_from_down.linear() * Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY(),
                 "down optical right axis and wxyz ordering");
    ExpectVector(body_from_front * Eigen::Vector3d::Zero(), {0.10, 0, 0}, "front origin");

    const auto down_from_front = config.LookupTransform(down_frame, front_frame);
    const Eigen::Vector3d down_point = down_from_front * optical_axis;
    ExpectVector(down_point, {0, -1.08, -0.04}, "front-to-down point");
    const auto front_from_down = config.LookupTransform(front_frame, down_frame);
    ExpectVector(front_from_down * down_point, optical_axis, "round trip");
}

void TestLegacyQuaternionOrder() {
    const auto config = YAML::Load(R"(
root_frame: fc_body_frd
transforms:
  - parent: fc_body_frd
    child: down_camera_optical
    translation_m: [0, 0, 0]
    quaternion_xyzw: [0, 0, 0.7071067811865476, 0.7071067811865476]
)").as<FramesConfig>();
    const auto body_from_down = config.LookupTransform(root_frame, down_frame);
    ExpectVector(body_from_down.linear() * Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY(),
                 "legacy xyzw ordering");
}

void TestPendingConfig() {
    const auto config = YAML::Load(R"(
root_frame: fc_body_frd
transforms:
  - parent: fc_body_frd
    child: front_camera_optical
    translation_m: [0.10, 0, 0]
    quaternion_wxyz: null
  - parent: fc_body_frd
    child: down_camera_optical
    translation_m: null
    quaternion_wxyz: null
)").as<FramesConfig>();
    Require(config.transforms[0].translation_m.has_value() && !config.transforms[0].rotation,
            "keep measured translation when rotation is pending");
    ExpectError<std::invalid_argument>([&] {
        static_cast<void>(config.LookupTransform(root_frame, "unknown_frame", "camera_stream"));
    }, "unknown frame 'unknown_frame'", "camera_stream");
    ExpectError<std::invalid_argument>([&] {
        static_cast<void>(config.LookupTransform(root_frame, front_frame, "front_stream"));
    }, "uncalibrated transform 'front_camera_optical'", "front_stream");

    const auto identity = config.LookupTransform(down_frame, down_frame);
    ExpectVector(identity * Eigen::Vector3d{1, 2, 3}, {1, 2, 3}, "same-frame identity");
}

void TestProjectConfig(const char* path) {
    const auto config = airplan::yaml_convert::LoadYaml<FramesConfig>(path);
    Require(config.root_frame == root_frame, "flight controller root frame");
    static_cast<void>(config.LookupTransform(front_frame, front_frame));
    static_cast<void>(config.LookupTransform(down_frame, down_frame));
}

void TestInvalidConfig() {
    ExpectError<YAML::Exception>([] {
        static_cast<void>(YAML::Load(R"(
root_frame: fc_body_frd
transforms:
  - parent: fc_body_frd
    child: front_camera_optical
    translation_m: null
    quaternion_wxyz: [0, 0, 0, 0]
)").as<FramesConfig>());
    }, "front_camera_optical", "rotation quaternion must be finite and nonzero");

    ExpectError<YAML::Exception>([] {
        static_cast<void>(YAML::Load(R"(
root_frame: fc_body_frd
transforms:
  - parent: fc_body_frd
    child: front_camera_optical
    translation_m: null
    quaternion_wxyz: null
    quaternion_xyzw: [0, 0, 0, 1]
)").as<FramesConfig>());
    }, "front_camera_optical", "defines both quaternion_wxyz and quaternion_xyzw");
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: frame_test <frames.yaml>\n";
        return 2;
    }
    try {
        TestKnownTransforms();
        TestLegacyQuaternionOrder();
        TestPendingConfig();
        TestProjectConfig(argv[1]);
        TestInvalidConfig();
        std::cout << "Frame tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
