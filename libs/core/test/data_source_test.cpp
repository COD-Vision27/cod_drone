#include "core/data_source.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace {

using airplan::core::DataSource;
using airplan::core::ImageFrame;
using airplan::core::ImuSample;
using airplan::core::PixelEncoding;
using airplan::core::SampleKind;
using airplan::core::SampleValidity;
using airplan::core::SourceCapability;
using airplan::core::SourceSample;
using airplan::core::sample_header;

constexpr auto imu_source_id = "synthetic.imu";
constexpr auto image_source_id = "synthetic.front";
constexpr auto imu_frame_id = "imu_link";
constexpr auto image_frame_id = "front_camera_optical";

class SyntheticSource final : public DataSource {
public:
    std::vector<SourceCapability> Capabilities() const override {
        return {{SampleKind::Imu, imu_source_id, imu_frame_id},
                {SampleKind::Image, image_source_id, image_frame_id}};
    }

    void Start(SampleCallback on_sample) override {
        on_sample_ = std::move(on_sample);
    }

    void Stop() override {
        on_sample_ = {};
    }

    void SetImageEnabled(bool enabled) {
        image_enabled_ = enabled;
    }

    void PublishAt(std::int64_t capture_mono_ns);

private:
    SampleCallback on_sample_;
    bool image_enabled_ = true;
    std::uint64_t next_imu_sequence_ = 0;
    std::uint64_t next_image_sequence_ = 0;
};

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void CheckHeader(const sample_header& header, const SourceCapability& stream,
                 std::uint64_t sequence, std::int64_t capture_mono_ns) {
    Require(header.source_id == stream.source_id && header.frame_id == stream.frame_id,
            "sample must match the declared source and frame");
    Require(header.sequence == sequence && header.capture_mono_ns == capture_mono_ns &&
                header.validity == SampleValidity::Valid,
            "sample must keep its sequence, capture time and validity");
}

void TestDataSourceUsage() {
    std::vector<SourceSample> received;
    SyntheticSource synthetic;
    // 使用者只需要这份 DataSource 接口。
    DataSource& source = synthetic;

    // 1. 查询数据源支持哪些数据。
    const auto streams = source.Capabilities();
    Require(streams.size() == 2, "source must describe two streams");
    Require(streams[0].kind == SampleKind::Imu && streams[1].kind == SampleKind::Image,
            "the streams are IMU and image");
    std::cout << "支持的数据流 " << streams[0].source_id << ", " << streams[1].source_id << '\n';

    // 2. 启动并注册回调。每收到一条消息，就把它存下来。
    synthetic.PublishAt(0);  // 启动前触发一次，下面收到的第一条样本仍应从序号 0 开始。
    source.Start([&received](SourceSample sample) {
        received.push_back(std::move(sample));
    });
    synthetic.PublishAt(100);  // 测试手动触发一次，模拟设备采集。
    Require(received.size() == 2, "one IMU sample and one frame must arrive");

    // 3. 从两条收到的消息中分别取出 IMU 和图像。
    {
        const auto& imu = std::get<ImuSample>(received[0]);
        const auto& image = std::get<ImageFrame>(received[1]);
        CheckHeader(imu.header, streams[0], 0, 100);
        CheckHeader(image.header, streams[1], 0, 100);
        Require(image.pixels && image.pixels->RowData(0)[1] == 34, "the saved frame must still own its pixels");
    }
    std::cout << "启动后收到 1 条 IMU 样本和 1 帧图像\n";

    // 4. 模拟关闭图像流，IMU 仍应继续发送。
    synthetic.SetImageEnabled(false);
    synthetic.PublishAt(200);
    Require(received.size() == 3, "only one new sample should arrive");
    CheckHeader(std::get<ImuSample>(received[2]).header, streams[0], 1, 200);
    std::cout << "关闭图像流后又收到 1 条 IMU 样本\n";

    // 5. 停止后再次模拟采集，回调不会再收到样本。
    source.Stop();
    synthetic.PublishAt(300);
    Require(received.size() == 3, "sample count must stay at three after Stop");
    std::cout << "停止后样本总数仍为 " << received.size() << '\n';
}

sample_header MakeHeader(const char* source_id, const char* frame_id,
                         std::uint64_t sequence, std::int64_t capture_mono_ns) {
    sample_header header;
    header.source_id = source_id;
    header.frame_id = frame_id;
    header.sequence = sequence;
    header.capture_mono_ns = capture_mono_ns;
    header.arrival_mono_ns = capture_mono_ns;
    header.validity = SampleValidity::Valid;
    return header;
}

// 合成设备的内部实现。一次采集产生 IMU 样本和一张两像素的图像。
void SyntheticSource::PublishAt(std::int64_t capture_mono_ns) {
    if (!on_sample_) {
        return;
    }

    ImuSample imu;
    imu.header = MakeHeader(imu_source_id, imu_frame_id, next_imu_sequence_++, capture_mono_ns);
    imu.specific_force_mps2 = Eigen::Vector3d{0.0, 0.0, -9.81};
    imu.angular_velocity_rad_s = Eigen::Vector3d::Zero();
    on_sample_(std::move(imu));

    if (image_enabled_) {
        ImageFrame image;
        image.header = MakeHeader(image_source_id, image_frame_id, next_image_sequence_++, capture_mono_ns);
        image.pixels.emplace(2, 1, 2, PixelEncoding::Mono8, std::vector<std::uint8_t>{12, 34});
        on_sample_(std::move(image));
    }
}

}  // namespace

int main() {
    try {
        TestDataSourceUsage();
        std::cout << "Data source tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
