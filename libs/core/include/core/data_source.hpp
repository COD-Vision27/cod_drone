#pragma once

#include "core/drone_status.hpp"
#include "core/perception_samples.hpp"

#include <functional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace airplan::core {


//定义支持的传感器数据
enum class SampleKind { Imu, Image, ExternalPose, FlightControllerFeedback, Depth, Range, OpticalFlow };


//描述数据源
struct SourceCapability {
    SampleKind kind;
    std::string source_id; //对应rentime.yaml里面的inputs
    std::string frame_id;
};


//统一不同传感器的数据类型
using SourceSample = std::variant<ImuSample, ImageFrame, ExternalPose, FlightControllerFeedback,
                                  DepthFrame, RangeSample, OpticalFlowSample>;

[[nodiscard]] inline SampleKind SampleKindOf(const SourceSample& sample) {
    return std::visit(
        [](const auto& message) -> SampleKind {
            using Message = std::decay_t<decltype(message)>;
            if constexpr (std::is_same_v<Message, ImuSample>) {
                return SampleKind::Imu;
            } else if constexpr (std::is_same_v<Message, ImageFrame>) {
                return SampleKind::Image;
            } else if constexpr (std::is_same_v<Message, ExternalPose>) {
                return SampleKind::ExternalPose;
            } else if constexpr (std::is_same_v<Message, FlightControllerFeedback>) {
                return SampleKind::FlightControllerFeedback;
            } else if constexpr (std::is_same_v<Message, DepthFrame>) {
                return SampleKind::Depth;
            } else if constexpr (std::is_same_v<Message, RangeSample>) {
                return SampleKind::Range;
            } else if constexpr (std::is_same_v<Message, OpticalFlowSample>) {
                return SampleKind::OpticalFlow;
            }
        },
        sample);
}

[[nodiscard]] inline const sample_header& SampleHeaderOf(const SourceSample& sample) {
    return std::visit([](const auto& message) -> const sample_header& { return message.header; }, sample);
}


class DataSource {
public:
    using SampleCallback = std::function<void(SourceSample)>;

    virtual ~DataSource() = default;

    // Lists supported streams, including streams that are currently disabled.
    [[nodiscard]] virtual std::vector<SourceCapability> Capabilities() const = 0;

    // The owner serializes Start and Stop. Each callback receives an owning sample.
    virtual void Start(SampleCallback on_sample) = 0;

    // Delivery has stopped when this call returns.
    virtual void Stop() = 0;
};

}  // namespace airplan::core
