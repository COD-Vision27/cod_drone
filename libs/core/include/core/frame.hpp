#pragma once

#include <Eigen/Geometry>

#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace airplan::core {

struct FrameExtrinsic {
    std::string parent;
    std::string child;
    std::optional<Eigen::Vector3d> translation_m;
    std::optional<Eigen::Quaterniond> rotation;
};

struct FramesConfig {
    std::string root_frame;
    std::vector<FrameExtrinsic> transforms;

    void Validate() const {
        if (root_frame.empty()) {
            throw std::invalid_argument("root_frame must not be empty");
        }
        std::set<std::string> names{root_frame};
        for (const auto& frame : transforms) {
            if (frame.parent != root_frame) {
                throw std::invalid_argument("frame '" + frame.child + "' must have parent '" + root_frame + "'");
            }
            if (frame.child.empty() || !names.insert(frame.child).second) {
                throw std::invalid_argument("empty or duplicate frame name '" + frame.child + "'");
            }
            ValidateExtrinsic(frame);
        }
    }

    // Converts column vectors as p_target = target_from_source * p_source.
    [[nodiscard]] Eigen::Isometry3d LookupTransform(std::string_view target, std::string_view source,
                                                   std::string_view source_id = "unspecified") const {
        const auto* target_frame = FindFrame(target, source_id);
        const auto* source_frame = FindFrame(source, source_id);
        if (target_frame == source_frame) {
            return Eigen::Isometry3d::Identity();
        }
        const auto root_from_target = ToRoot(target_frame, source_id);
        const auto root_from_source = ToRoot(source_frame, source_id);
        return root_from_target.inverse() * root_from_source; // target2source * Point
    }

private:
    static void ValidateExtrinsic(const FrameExtrinsic& frame) {
        if (frame.translation_m && !frame.translation_m->allFinite()) {
            throw std::invalid_argument("frame '" + frame.child + "': translation_m must be finite");
        }
        if (frame.rotation) {
            const auto& coefficients = frame.rotation->coeffs();
            if (!coefficients.allFinite() || coefficients.cwiseAbs().maxCoeff() == 0.0) {
                throw std::invalid_argument("frame '" + frame.child + "': rotation quaternion must be finite and nonzero");
            }
        }
    }

    const FrameExtrinsic* FindFrame(std::string_view name, std::string_view source_id) const {
        if (name == root_frame) {
            return nullptr;
        }
        for (const auto& frame : transforms) {
            if (frame.child == name) {
                return &frame;
            }
        }
        throw std::invalid_argument("unknown frame '" + std::string(name) + "' for source '"
                                    + std::string(source_id) + "'");
    }

    static Eigen::Isometry3d ToRoot(const FrameExtrinsic* frame, std::string_view source_id) {
        if (frame == nullptr) {
            return Eigen::Isometry3d::Identity();
        }
        if (!frame->translation_m || !frame->rotation) {
            throw std::invalid_argument("uncalibrated transform '" + frame->child + "' to '"
                                        + frame->parent + "' for source '" + std::string(source_id) + "'");
        }
        ValidateExtrinsic(*frame);
        Eigen::Quaterniond rotation = *frame->rotation;
        rotation.coeffs() = rotation.coeffs().stableNormalized();

        Eigen::Isometry3d root_from_child = Eigen::Isometry3d::Identity();
        root_from_child.linear() = rotation.toRotationMatrix();
        root_from_child.translation() = *frame->translation_m;
        return root_from_child;
    }
};

}  // namespace airplan::core
