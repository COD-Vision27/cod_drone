#pragma once

#include "core/frame.hpp"
#include "core/serial_config.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <yaml-cpp/yaml.h>

namespace YAML {

template <>
struct convert<airplan::core::SerialConfig> {
    static bool decode(const Node& root, airplan::core::SerialConfig& config) {
        if (!root.IsMap()) {
            return false;
        }

        const Node serial = root["serial"];
        if (!serial || !serial.IsMap()) {
            return false;
        }

        const Node port = serial["port"];
        const Node baud_rate = serial["baud_rate"];
        if (!port || !port.IsScalar() || !baud_rate || !baud_rate.IsScalar()) {
            return false;
        }

        config = {port.as<std::string>(), baud_rate.as<int>()};
        return true;
    }
};

template <>
struct convert<airplan::core::FramesConfig> {
    static bool decode(const Node& root, airplan::core::FramesConfig& config) {
        if (!root.IsMap()) {
            return false;
        }

        const Node root_frame = root["root_frame"];
        const Node transforms = root["transforms"];
        if (!root_frame || !root_frame.IsScalar() || !transforms || !transforms.IsSequence()) {
            return false;
        }

        airplan::core::FramesConfig parsed;
        parsed.root_frame = root_frame.as<std::string>();
        for (const auto& transform : transforms) {
            if (!transform.IsMap()) {
                return false;
            }
            const Node parent = transform["parent"];
            const Node child = transform["child"];
            if (!parent || !parent.IsScalar() || !child || !child.IsScalar()) {
                return false;
            }

            airplan::core::FrameExtrinsic frame;
            frame.parent = parent.as<std::string>();
            frame.child = child.as<std::string>();
            const Node translation = transform["translation_m"];
            const Node quaternion_wxyz = transform["quaternion_wxyz"];
            const Node quaternion_xyzw = transform["quaternion_xyzw"];
            if (quaternion_wxyz && quaternion_xyzw) {
                throw RepresentationException(transform.Mark(), "frame '" + frame.child
                                              + "' defines both quaternion_wxyz and quaternion_xyzw");
            }
            if (!translation || (!quaternion_wxyz && !quaternion_xyzw)) {
                throw RepresentationException(transform.Mark(), "frame '" + frame.child
                                              + "' requires translation_m and quaternion_wxyz");
            }
            if (!translation.IsNull()) {
                const auto xyz = translation.as<std::array<double, 3>>();
                frame.translation_m = Eigen::Vector3d{xyz[0], xyz[1], xyz[2]};
            }
            if (quaternion_wxyz && !quaternion_wxyz.IsNull()) {
                const auto wxyz = quaternion_wxyz.as<std::array<double, 4>>();
                frame.rotation = Eigen::Quaterniond{wxyz[0], wxyz[1], wxyz[2], wxyz[3]};
            } else if (quaternion_xyzw && !quaternion_xyzw.IsNull()) {
                const auto xyzw = quaternion_xyzw.as<std::array<double, 4>>();
                frame.rotation = Eigen::Quaterniond{xyzw[3], xyzw[0], xyzw[1], xyzw[2]};
            }
            parsed.transforms.push_back(std::move(frame));
        }

        try {
            parsed.Validate();
        } catch (const std::invalid_argument& error) {
            throw RepresentationException(root.Mark(), error.what());
        }
        config = std::move(parsed);
        return true;
    }
};

}  // namespace YAML

namespace airplan::yaml_convert {

template <typename Config>
Config LoadYaml(const std::string& path) {
    try {
        return YAML::LoadFile(path).as<Config>();
    } catch (const YAML::Exception& error) {
        throw std::runtime_error("Cannot load YAML config '" + path + "': " + error.what());
    }
}

}  // namespace airplan::yaml_convert
