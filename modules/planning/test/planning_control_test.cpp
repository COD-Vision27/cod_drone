#include "core/planning_types.hpp"
#include "state_estimator.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace {

using airplan::core::ControlCandidate;
using airplan::core::ExternalPose;
using airplan::core::Goal;
using airplan::core::PlanningReference;
using airplan::core::SampleValidity;
using airplan::state_estimator::StateEstimator;
using namespace std::chrono_literals;

std::int64_t ToNs(std::chrono::milliseconds time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time).count();
}

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

PlanningReference PlanForTest(const ExternalPose& pose, const Goal& goal) {
    PlanningReference reference;
    reference.header.frame_id = goal.header.frame_id;
    reference.header.validity = pose.header.validity;
    if (reference.header.validity == SampleValidity::Valid) {
        reference.position_m = goal.position_m;
    }
    return reference;
}

ControlCandidate ControlForTest(const PlanningReference& reference, std::chrono::milliseconds now) {
    ControlCandidate candidate;
    candidate.header.frame_id = reference.header.frame_id;
    candidate.header.validity = reference.header.validity;
    if (candidate.header.validity == SampleValidity::Valid) {
        candidate.linear_velocity_mps = Eigen::Vector3d::Zero();
        candidate.valid_until_mono_ns = ToNs(now + 20ms);
    }
    return candidate;
}

void TestPlanningControlHandoff() {
    StateEstimator estimator{100ms};

    ExternalPose pose;
    pose.header.frame_id = "odom";
    pose.header.validity = SampleValidity::Valid;
    pose.header.capture_mono_ns = ToNs(100ms);
    pose.header.arrival_mono_ns = ToNs(110ms);
    pose.child_frame_id = "fc_body_frd";
    pose.position_m = Eigen::Vector3d::Zero();
    pose.orientation = Eigen::Quaterniond::Identity();
    estimator.UpdatePose(pose);

    Goal goal;
    goal.header.frame_id = "odom";
    goal.header.validity = SampleValidity::Valid;
    goal.position_m = Eigen::Vector3d{1.0, 0.0, 0.0};

    const auto reference = PlanForTest(estimator.EstimateAt(ToNs(130ms)), goal);
    Require(reference.header.validity == SampleValidity::Valid && reference.position_m &&
                reference.position_m->isApprox(*goal.position_m),
            "fresh pose produces a reference at the fixed goal");
    const auto candidate = ControlForTest(reference, 130ms);
    Require(candidate.header.validity == SampleValidity::Valid &&
                candidate.header.frame_id == goal.header.frame_id &&
                candidate.linear_velocity_mps && candidate.linear_velocity_mps->isZero() &&
                candidate.valid_until_mono_ns == ToNs(150ms),
            "valid reference produces a zero-velocity candidate with a deadline");
    std::cout << "130 ms 时得到有效候选，截止时刻为 150 ms\n";

    // 用同一条缓存位姿再跑一轮，让采样时间自然过期。
    const auto stale_reference = PlanForTest(estimator.EstimateAt(ToNs(201ms)), goal);
    Require(stale_reference.header.validity == SampleValidity::Invalid && !stale_reference.position_m,
            "expired pose produces an invalid reference");
    const auto stale_candidate = ControlForTest(stale_reference, 201ms);
    Require(stale_candidate.header.validity == SampleValidity::Invalid &&
                !stale_candidate.linear_velocity_mps && !stale_candidate.valid_until_mono_ns,
            "invalid reference produces no velocity or deadline");
    std::cout << "201 ms 时位姿已过期，候选指令无效\n";
}

}  // namespace

int main() {
    try {
        TestPlanningControlHandoff();
        std::cout << "Planning and control handoff test passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
