#include "core/perception_samples.hpp"

#include <chrono>
#include <cmath>
#include <exception>
#include <future>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

using airplan::core::DepthDistanceModel;
using airplan::core::DepthFrame;
using airplan::core::ImageFrame;
using airplan::core::OpticalFlowSample;
using airplan::core::OpticalFlowUnit;
using airplan::core::PixelEncoding;
using airplan::core::RangeSample;
using airplan::core::RasterBuffer;
using airplan::core::SampleValidity;

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error, typename Operation>
void RequireThrows(Operation operation, const char* message) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void TestImageOwnershipAndStride() {
    ImageFrame queued;
    {
        ImageFrame producer;
        producer.header.frame_id = "front_camera_optical";
        producer.header.validity = SampleValidity::Valid;
        producer.calibration_id = "front_fixture";
        producer.pixels = RasterBuffer{2, 2, 4, PixelEncoding::Mono8, {10, 20, 0xff, 0xff, 30, 40}};
        queued = producer;
        Require(queued.pixels->RowData(0) == producer.pixels->RowData(0), "frame copies share their bytes");
    }

    auto consumer = std::async(std::launch::async, [frame = std::move(queued)] {
        const auto& pixels = frame.pixels.value();
        Require(pixels.width_px() == 2 && pixels.height_px() == 2 && pixels.row_stride_bytes() == 4,
                "image layout preserved during delivery");
        const auto* second_row = pixels.RowData(1);
        Require(second_row[0] == 30 && second_row[1] == 40, "async consumer reads through padded stride");
        RequireThrows<std::out_of_range>([&] { static_cast<void>(pixels.RowData(2)); }, "invalid row accepted");
    });
    consumer.get();

    RequireThrows<std::invalid_argument>([] { RasterBuffer image{2, 1, 5, PixelEncoding::Rgb8, {}}; },
                                         "stride smaller than RGB row accepted");
    RequireThrows<std::invalid_argument>([] { RasterBuffer image{2, 2, 4, PixelEncoding::Mono8, {0, 0, 0, 0, 0}}; },
                                         "truncated raster accepted");
}

void TestDepth() {
    DepthFrame depth;
    depth.header.validity = SampleValidity::Valid;
    depth.distance_model = DepthDistanceModel::OpticalAxis;
    depth.meters_per_unit = 0.001;
    depth.invalid_raw_value = 65535;
    depth.pixels = RasterBuffer{3, 2, 8, PixelEncoding::Uint16LE,
                               {0, 4, 0xff, 0xff, 0, 0, 0xff, 0xff, 0xd0, 0x07, 0, 0, 0, 0}};

    Require(std::abs(depth.DistanceMetersAt(0, 0).value() - 1.024) < 1e-12, "uint16 depth scale");
    Require(depth.DistanceMetersAt(0, 1) == 2.0, "depth stride and little-endian decoding");
    Require(!depth.DistanceMetersAt(1, 0), "raw invalid depth sentinel");
    Require(depth.DistanceMetersAt(2, 0) == 0.0, "zero can be measured independently of the sentinel");
    RequireThrows<std::out_of_range>([&] { static_cast<void>(depth.DistanceMetersAt(3, 1)); },
                                     "invalid depth column accepted");
    depth.distance_model.reset();
    Require(!depth.DistanceMetersAt(0, 0), "depth is unavailable if its distance model is unknown");

    depth.distance_model = DepthDistanceModel::AlongRay;
    depth.meters_per_unit = 1.0;
    depth.invalid_raw_value.reset();
    depth.pixels = RasterBuffer{2, 1, 8, PixelEncoding::Float32LE, {0, 0, 0xc0, 0x3f, 0, 0, 0xc0, 0x7f}};
    Require(depth.DistanceMetersAt(0, 0) == 1.5 && !depth.DistanceMetersAt(1, 0), "float depth and NaN");
    depth.header.validity = SampleValidity::Invalid;
    Require(!depth.DistanceMetersAt(0, 0), "invalid frame has no usable depth");
}

void TestRangeAndFlow() {
    RangeSample range;
    Require(!range.distance_m && !range.direction, "unreported range starts missing");
    range.header.frame_id = "down_camera_optical";
    range.header.validity = SampleValidity::Valid;
    range.distance_m = 1.2;
    range.direction = Eigen::Vector3d::UnitZ();
    Require(range.header.frame_id == "down_camera_optical" &&
                (range.distance_m.value() * range.direction.value()).isApprox(Eigen::Vector3d{0.0, 0.0, 1.2}),
            "range is expressed along the declared measurement axis");

    OpticalFlowSample flow;
    Require(!flow.displacement && !flow.unit && !flow.integration_time, "unreported flow starts missing");
    flow.header.frame_id = "down_camera_optical";
    flow.header.validity = SampleValidity::Valid;
    flow.displacement = Eigen::Vector2d::Zero();
    flow.unit = OpticalFlowUnit::Pixels;
    flow.integration_time = std::chrono::milliseconds{20};
    Require(flow.displacement && flow.displacement->isZero() && flow.unit == OpticalFlowUnit::Pixels &&
                flow.integration_time == std::chrono::milliseconds{20},
            "zero measured flow retains its units and integration window");
}

}  // namespace

int main() {
    try {
        TestImageOwnershipAndStride();
        TestDepth();
        TestRangeAndFlow();
        std::cout << "Perception sample tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
