#include "state_estimator.hpp"

#include "core/data_source.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace {

using airplan::core::DataSource;
using airplan::core::ExternalPose;
using airplan::core::SampleKind;
using airplan::core::SampleValidity;
using airplan::core::SourceCapability;
using airplan::core::SourceSample;
using airplan::state_estimator::StateEstimator;
using namespace std::chrono_literals;

class PoseSource final : public DataSource {
public:
    std::vector<SourceCapability> Capabilities() const override {
        return {{SampleKind::ExternalPose, "fixture.pose", "odom"}};
    }

    void Start(SampleCallback on_sample) override { on_sample_ = std::move(on_sample); }
    void Stop() override { on_sample_ = {}; }

    void Publish(const ExternalPose& pose) const {
        if (on_sample_) {
            on_sample_(pose);
        }
    }

private:
    SampleCallback on_sample_;
};

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::int64_t ToNs(std::chrono::milliseconds time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time).count();
}

void TestStateEstimatorUsage() {
    StateEstimator estimator{100ms};
    PoseSource source;
    Require(estimator.EstimateAt(ToNs(0ms)).header.validity == SampleValidity::Missing,
            "pose starts missing");

    // 模拟应用启动时，把数据源的回调接到估计模块上。
    source.Start([&estimator](SourceSample sample) {
        if (const auto* pose = std::get_if<ExternalPose>(&sample)) {
            estimator.UpdatePose(*pose);
        }
    });

    ExternalPose pose;
    pose.header.source_id = "fixture.pose";
    pose.header.frame_id = "odom";
    pose.header.validity = SampleValidity::Valid;
    pose.header.capture_mono_ns = ToNs(100ms);
    pose.header.arrival_mono_ns = ToNs(112ms);
    pose.child_frame_id = "fc_body_frd";
    pose.position_m = Eigen::Vector3d{1.0, 2.0, 3.0};
    pose.orientation = Eigen::Quaterniond::Identity();
    source.Publish(pose);

    const auto fresh = estimator.EstimateAt(ToNs(130ms));
    Require(fresh.header.validity == SampleValidity::Valid && fresh.position_m &&
                fresh.position_m->isApprox(Eigen::Vector3d{1.0, 2.0, 3.0}) && !fresh.velocity,
            "fresh pose retains its position and optional missing velocity");
    Require(estimator.EstimateAt(ToNs(200ms)).header.validity == SampleValidity::Valid,
            "pose is valid at the configured age limit");
    const auto stale = estimator.EstimateAt(ToNs(201ms));
    Require(stale.header.validity == SampleValidity::Invalid && stale.header.capture_mono_ns == ToNs(100ms),
            "pose expires based on capture time even when no new message arrives");
    std::cout << "同一条位姿在 130 ms 有效，在 201 ms 已过期\n";

    pose.header.capture_mono_ns.reset();
    pose.header.arrival_mono_ns = ToNs(210ms);
    source.Publish(pose);
    Require(estimator.EstimateAt(ToNs(220ms)).header.validity == SampleValidity::Invalid,
            "unmapped capture time does not produce a valid estimate");

    pose.header.capture_mono_ns = ToNs(230ms);
    pose.header.arrival_mono_ns = ToNs(232ms);
    pose.orientation.reset();
    source.Publish(pose);
    Require(estimator.EstimateAt(ToNs(240ms)).header.validity == SampleValidity::Invalid,
            "an incomplete pose does not produce a valid estimate");
    source.Stop();
}

}  // namespace

int main() {
    try {
        TestStateEstimatorUsage();
        std::cout << "State estimator tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
