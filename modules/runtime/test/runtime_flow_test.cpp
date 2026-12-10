#include "codlog/codlog.hpp"
#include "sample_router.hpp"
#include "state_estimator.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace std::chrono_literals;
using airplan::core::DataSource;
using airplan::core::ExternalPose;
using airplan::core::ImuSample;
using airplan::core::SampleKind;
using airplan::core::SampleValidity;
using airplan::core::SourceCapability;
using airplan::core::SourceSample;
using airplan::runtime::InputBinding;
using airplan::runtime::SampleRouter;
using airplan::runtime::SourceInstances;
using airplan::state_estimator::StateEstimator;

constexpr auto stream_id = "synthetic.pose";
constexpr auto frame_id = "odom";
constexpr auto imu_stream_id = "synthetic.imu";
constexpr auto imu_frame_id = "imu_link";

enum class TestCase { ConfigOnly, OneSource, TwoSources, FanOut };

std::int64_t ToNs(std::chrono::milliseconds time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time).count();
}

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class SyntheticSource final : public DataSource {
public:
    explicit SyntheticSource(SourceCapability capability) : capability_(std::move(capability)) {}

    std::vector<SourceCapability> Capabilities() const override { return {capability_}; }

    void Start(SampleCallback on_sample) override {
        Require(!on_sample_, "source must be started only once per session");
        on_sample_ = std::move(on_sample);
    }

    void Stop() override { on_sample_ = {}; }

    void Publish(SourceSample sample) const {
        if (on_sample_) {
            on_sample_(std::move(sample));
        }
    }

private:
    SourceCapability capability_;
    SampleCallback on_sample_;
};

using SyntheticSources = std::map<std::string, SyntheticSource>;

ExternalPose MakePose() {
    ExternalPose pose;
    pose.header.source_id = stream_id;
    pose.header.sequence = 7;
    pose.header.frame_id = frame_id;
    pose.header.validity = SampleValidity::Valid;
    pose.header.capture_mono_ns = ToNs(100ms);
    pose.header.arrival_mono_ns = ToNs(110ms);
    pose.child_frame_id = "fc_body_frd";
    pose.position_m = Eigen::Vector3d{1.0, 0.0, 0.0};
    pose.orientation = Eigen::Quaterniond::Identity();
    return pose;
}

void TestEstimatorInputs(const std::vector<InputBinding>& bindings, SyntheticSources& sources, bool expect_imu) {
    Require(sources.size() == (expect_imu ? 2u : 1u), "expected one pose source and, when configured, one IMU source");

    // 3. 整个案例只创建一个估计器。两个接收函数引用同一个 estimator。
    StateEstimator estimator{100ms};
    int pose_received = 0;
    int imu_received = 0;
    const SampleRouter::InputHandlers handlers{
        {{"estimator", "pose"}, [&](const SourceSample& sample) {
            estimator.UpdatePose(std::get<ExternalPose>(sample));
            ++pose_received;
            std::cout << "   synthetic.pose → estimator.pose → UpdatePose()\n";
        }},
        {{"estimator", "imu"}, [&](const SourceSample& sample) {
            estimator.UpdateImu(std::get<ImuSample>(sample));
            ++imu_received;
            std::cout << "   synthetic.imu  → estimator.imu  → UpdateImu()\n";
        }},
    };
    const SampleRouter router{bindings, handlers};
    std::cout << "3. 为同一个 estimator 建立输入分发表\n";

    // 4. 每个启用的源启动一次，各发布自己的消息类型。
    for (auto& entry : sources) {
        entry.second.Start([&router](SourceSample sample) { router.Dispatch(sample); });
    }
    std::cout << "4. 发布合成样本，观察它们进入哪个输入口\n";
    sources.at("pose_fixture").Publish(MakePose());
    if (expect_imu) {
        ImuSample imu;
        imu.header.source_id = imu_stream_id;
        imu.header.frame_id = imu_frame_id;
        imu.header.sequence = 12;
        imu.header.validity = SampleValidity::Valid;
        imu.header.capture_mono_ns = ToNs(105ms);
        imu.header.arrival_mono_ns = ToNs(112ms);
        imu.angular_velocity_rad_s = Eigen::Vector3d{0.0, 0.0, 0.5};
        sources.at("imu_fixture").Publish(imu);
    }

    // 5. 从同一个估计器读取两份结果，核对输入次数和数据来源。
    const auto pose = estimator.EstimateAt(ToNs(130ms));
    const auto imu = estimator.GetLatestImu();
    Require(pose_received == 1 && pose.header.validity == SampleValidity::Valid &&
                pose.header.source_id == stream_id && pose.header.sequence == 7,
            "the estimator must receive pose sample 7 exactly once");
    if (expect_imu) {
        Require(imu_received == 1 && imu.header.validity == SampleValidity::Valid &&
                    imu.header.source_id == imu_stream_id && imu.header.sequence == 12 &&
                    imu.angular_velocity_rad_s && imu.angular_velocity_rad_s->isApprox(Eigen::Vector3d{0.0, 0.0, 0.5}),
                "the same estimator must also receive IMU sample 12 exactly once");
    } else {
        Require(imu_received == 0 && imu.header.validity == SampleValidity::Missing && !imu.angular_velocity_rad_s,
                "an omitted IMU input must stay empty");
    }
    std::cout << "5. 同一个 estimator 收到 pose " << pose_received << " 次、imu " << imu_received << " 次\n";

    // 6. 停止数据源，再清空同一个估计器的两份缓存。
    for (auto& entry : sources) {
        entry.second.Stop();
    }
    estimator.Reset();
    Require(estimator.EstimateAt(ToNs(131ms)).header.validity == SampleValidity::Missing &&
                estimator.GetLatestImu().header.validity == SampleValidity::Missing,
            "reset must clear both estimator inputs");
    std::cout << "6. 停止并重置后，pose 和 imu 都返回 Missing\n";
}

void TestFanOut(const std::vector<InputBinding>& bindings, SyntheticSources& fixtures) {
    // 单配置入口保留一个数据源分发给两个估计器的回归案例。
    StateEstimator estimator_a{100ms};
    StateEstimator estimator_b{100ms};
    int received_a = 0;
    int received_b = 0;
    const SampleRouter::InputHandlers handlers{
        {{"estimator_a", "pose"}, [&estimator_a, &received_a](const SourceSample& sample) {
            std::cout << "   → estimator_a.pose 收到位姿，调用 UpdatePose()\n";
            estimator_a.UpdatePose(std::get<ExternalPose>(sample));
            ++received_a;
        }},
        {{"estimator_b", "pose"}, [&estimator_b, &received_b](const SourceSample& sample) {
            std::cout << "   → estimator_b.pose 收到位姿，调用 UpdatePose()\n";
            estimator_b.UpdatePose(std::get<ExternalPose>(sample));
            ++received_b;
        }},
    };
    const SampleRouter router{bindings, handlers};
    std::cout << "3. 用校验通过的绑定和接收函数建立分发表\n";

    // 4. 启动 YAML 中启用的源。每个源的一次回调由路由器分发给所有订阅者。
    for (auto& entry : fixtures) {
        entry.second.Start([&router](SourceSample sample) { router.Dispatch(sample); });
    }
    const auto pose = MakePose();
    auto& pose_source = fixtures.at("pose_fixture");
    std::cout << "4. pose_fixture 发布一次 synthetic.pose，路由器按 source_id 分发\n";
    pose_source.Publish(pose);

    // 5. 同一条位姿在不同时间读取，会得到不同的有效状态。
    const auto fresh_a = estimator_a.EstimateAt(ToNs(130ms));
    const auto fresh_b = estimator_b.EstimateAt(ToNs(130ms));
    Require(received_a == 1 && received_b == 1,
            "one publish must reach each configured subscriber exactly once");
    const auto check_fresh_pose = [&pose](const ExternalPose& estimate) {
        Require(estimate.header.validity == SampleValidity::Valid &&
                    estimate.header.source_id == stream_id && estimate.header.frame_id == frame_id &&
                    estimate.header.sequence == 7 && estimate.header.capture_mono_ns == ToNs(100ms) &&
                    estimate.header.arrival_mono_ns == ToNs(110ms) && estimate.position_m &&
                    estimate.position_m->isApprox(*pose.position_m),
                "each subscriber must preserve the valid pose and its metadata");
    };
    check_fresh_pose(fresh_a);
    check_fresh_pose(fresh_b);
    std::cout << "5. 130 ms  收到的位姿序号为 7，采集于 100 ms，状态 Valid\n"
              << "   A 收到 " << received_a << " 次，B 收到 " << received_b << " 次\n";

    const auto stale_a = estimator_a.EstimateAt(ToNs(201ms));
    const auto stale_b = estimator_b.EstimateAt(ToNs(201ms));
    Require(stale_a.header.validity == SampleValidity::Invalid && stale_a.header.sequence == 7,
            "A must report that sample 7 expired");
    Require(stale_b.header.validity == SampleValidity::Invalid && stale_b.header.sequence == 7,
            "B must report that sample 7 expired");
    std::cout << "   201 ms  A 和 B 都返回 Invalid\n";

    // 6. 先停止回调，再清除模块缓存。
    for (auto& entry : fixtures) {
        entry.second.Stop();
    }
    estimator_a.Reset();
    estimator_b.Reset();
    pose_source.Publish(pose);  // 模拟停止后又触发一次采集。
    Require(received_a == 1 && received_b == 1, "stopped source must not deliver another sample");
    const auto reset_a = estimator_a.EstimateAt(ToNs(202ms));
    const auto reset_b = estimator_b.EstimateAt(ToNs(202ms));
    Require(reset_a.header.validity == SampleValidity::Missing && reset_b.header.validity == SampleValidity::Missing &&
                !reset_a.position_m && !reset_b.position_m &&
                !reset_a.header.capture_mono_ns && !reset_b.header.capture_mono_ns,
            "reset must clear the pose and its capture time");
    std::cout << "6. 202 ms  停止数据源并重置后，两个估计器均返回 Missing\n";
}

void TestRuntimeFlow(const std::string& config_path, TestCase test_case) {
    // 1. 读取 YAML，并按 type 创建启用的合成数据源。
    const auto config = airplan::runtime::LoadRuntimeConfig(config_path);
    const std::map<std::string, SourceCapability> fixture_types{
        {"synthetic_pose", {SampleKind::ExternalPose, stream_id, frame_id}},
        {"synthetic_imu", {SampleKind::Imu, imu_stream_id, imu_frame_id}},
        {"synthetic_range", {SampleKind::Range, "synthetic.range", "fc_body_frd"}},
    };
    SyntheticSources fixtures;
    SourceInstances sources;
    for (const auto& [name, source_config] : config.sources) {
        if (!source_config.enabled) {
            continue;
        }
        const auto type = fixture_types.find(source_config.type);
        if (type == fixture_types.end()) {
            throw std::runtime_error("Source '" + name + "' has unknown fixture type '" + source_config.type + "'");
        }
        const auto fixture = fixtures.try_emplace(name, type->second).first;
        sources.emplace(name, std::cref(fixture->second));
    }

    // 2. 通过 Capabilities() 核对每个模块输入，生成绑定结果。
    const auto bindings = airplan::runtime::ValidateBindings(config, sources);
    if (test_case != TestCase::ConfigOnly) {
        std::cout << "1. 读取 YAML，创建启用的合成数据源\n"
                  << "2. 查询数据源能力，校验每个模块的输入\n";
    }
    for (const auto& binding : bindings) {
        const auto label = binding.module_name + "." + binding.input_name;
        if (binding.stream) {
            airplan::codlog::info(label + " -> " + binding.stream->capability.source_id +
                                  " (source " + binding.stream->source_name + ")");
        } else {
            airplan::codlog::info(label + " skipped (optional input omitted)");
        }
    }

    switch (test_case) {
        case TestCase::ConfigOnly: return;
        case TestCase::OneSource: return TestEstimatorInputs(bindings, fixtures, false);
        case TestCase::TwoSources: return TestEstimatorInputs(bindings, fixtures, true);
        case TestCase::FanOut: return TestFanOut(bindings, fixtures);
    }
}

}  // namespace

int main(int argc, char* argv[]) {
#ifdef AIRPLAN_RUNTIME_CHECK_ONLY
    constexpr bool check_only = true;
    constexpr auto program = "runtime_config_check";
#else
    constexpr bool check_only = false;
    constexpr auto program = "sample_routing_test";
#endif
    if (argc != 2 && (check_only || argc != 3)) {
        std::cerr << "Usage: " << program << " <config.yaml>\n";
        if (!check_only) {
            std::cerr << "       " << program << " <one-source.yaml> <two-sources.yaml>\n";
        }
        return 2;
    }
    try {
        if (argc == 3) {
            std::cout << "\n=== 一对一  一个 estimator 接一个位姿源 ===\n";
            TestRuntimeFlow(argv[1], TestCase::OneSource);
            std::cout << "\n=== 一对多  一个 estimator 接位姿源和 IMU 源 ===\n";
            TestRuntimeFlow(argv[2], TestCase::TwoSources);
        } else {
            TestRuntimeFlow(argv[1], check_only ? TestCase::ConfigOnly : TestCase::FanOut);
        }
    } catch (const std::exception& error) {
        if (check_only) {
            airplan::codlog::error(error.what());
        } else {
            std::cerr << error.what() << '\n';
        }
        return 1;
    }
    return 0;
}
