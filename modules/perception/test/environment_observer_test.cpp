#include "environment_observer.hpp"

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
using airplan::core::RangeSample;
using airplan::core::SampleKind;
using airplan::core::SampleValidity;
using airplan::core::SourceCapability;
using airplan::core::SourceSample;
using airplan::perception::EnvironmentObserver;
using namespace std::chrono_literals;

class RangeSource final : public DataSource {
public:
    std::vector<SourceCapability> Capabilities() const override {
        return {{SampleKind::Range, "fixture.front_range", "fc_body_frd"}};
    }

    void Start(SampleCallback on_sample) override { on_sample_ = std::move(on_sample); }
    void Stop() override { on_sample_ = {}; }

    void Publish(const RangeSample& sample) const {
        if (on_sample_) {
            on_sample_(sample);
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

void TestEnvironmentObserverUsage() {
    EnvironmentObserver observer{100ms};
    RangeSource source;

    // 还没有收到测距时，查询得到缺测。
    Require(observer.GetLatestRange(ToNs(0ms)).header.validity == SampleValidity::Missing,
            "range starts missing");

    // 应用启动时，把测距数据源接到观察模块。
    source.Start([&observer](SourceSample sample) {
        if (const auto* range = std::get_if<RangeSample>(&sample)) {
            observer.UpdateRange(*range);
        }
    });

    RangeSample range;
    range.header.source_id = "fixture.front_range";
    range.header.frame_id = "fc_body_frd";
    range.header.validity = SampleValidity::Valid;
    range.header.capture_mono_ns = ToNs(100ms);
    range.header.arrival_mono_ns = ToNs(112ms);
    range.distance_m = 1.2;
    range.direction = Eigen::Vector3d::UnitX();
    source.Publish(range);

    // 同一条测距在前一次查询有效，稍后查询时已过期。
    const auto fresh = observer.GetLatestRange(ToNs(130ms));
    Require(fresh.header.validity == SampleValidity::Valid && fresh.distance_m == 1.2 &&
                fresh.direction && fresh.direction->isApprox(Eigen::Vector3d::UnitX()),
            "fresh forward distance is preserved");
    Require(observer.GetLatestRange(ToNs(200ms)).header.validity == SampleValidity::Valid,
            "range is valid at the configured age limit");
    const auto stale = observer.GetLatestRange(ToNs(201ms));
    Require(stale.header.validity == SampleValidity::Invalid && stale.header.capture_mono_ns == ToNs(100ms),
            "range expires based on capture time without a new message");
    std::cout << "130 ms 时前向测距为 1.2 m，201 ms 时已过期\n";

    range.header.capture_mono_ns.reset();
    range.header.arrival_mono_ns = ToNs(210ms);
    source.Publish(range);
    Require(observer.GetLatestRange(ToNs(220ms)).header.validity == SampleValidity::Invalid,
            "unknown capture time cannot be treated as fresh");

    range.header.capture_mono_ns = ToNs(230ms);
    range.header.arrival_mono_ns = ToNs(232ms);
    range.direction.reset();
    source.Publish(range);
    Require(observer.GetLatestRange(ToNs(240ms)).header.validity == SampleValidity::Invalid,
            "range without direction is unusable");
    source.Stop();
}

}  // namespace

int main() {
    try {
        TestEnvironmentObserverUsage();
        std::cout << "Environment observer tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
