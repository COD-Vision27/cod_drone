#include "mavlink_fc_source.hpp"
#include "state_estimator.hpp"
#include "yaml_convert.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <variant>

namespace {

std::atomic<bool> g_stop_requested{false};

void OnSignal(int) { g_stop_requested.store(true, std::memory_order_release); }

const char* KindName(airplan::core::SampleKind kind) {
    switch (kind) {
        case airplan::core::SampleKind::Imu: return "imu";
        case airplan::core::SampleKind::FlightControllerFeedback: return "flight_controller_feedback";
        case airplan::core::SampleKind::Range: return "range";
        default: return "other";
    }
}

}  // namespace

int main(int argc, char* argv[]) try {
    if (argc < 2 || argc > 4) {
        std::cerr << "用法: mavlink_fc_source_test <serial.yaml> [监听秒数，默认 5] [--tx-check]\n";
        return 2;
    }

    bool tx_check = false;
    if (argc == 4) {
        if (std::string(argv[3]) != "--tx-check") {
            std::cerr << "未知参数: " << argv[3] << "\n"
                      << "用法: mavlink_fc_source_test <serial.yaml> [监听秒数，默认 5] [--tx-check]\n";
            return 2;
        }
        tx_check = true;
    }

    int duration_s = 5;
    if (argc >= 3) {
        duration_s = std::stoi(argv[2]);
        if (duration_s <= 0) {
            throw std::invalid_argument("监听秒数必须为正整数");
        }
    }

    std::signal(SIGINT, OnSignal);
    std::signal(SIGTERM, OnSignal);

    // 1. 读取真实串口配置，创建 ArduCopter 飞控数据源（DataSource）。
    airplan::serial::MavlinkFlightControllerConfig cfg;
    cfg.serial = airplan::yaml_convert::LoadYaml<airplan::core::SerialConfig>(argv[1]);
    cfg.open_serial_on_start = true;

    airplan::serial::MavlinkFlightControllerSource fc_source{cfg};
    std::cout << "1. 已加载串口配置: device=" << cfg.serial.device << " baud_rate=" << cfg.serial.baud_rate << '\n';
    std::cout << "   数据源声明的数据流:\n";
    for (const auto& cap : fc_source.Capabilities()) {
        std::cout << "   - " << cap.source_id << " (" << KindName(cap.kind) << ", frame=" << cap.frame_id << ")\n";
    }

    // 2. 准备消费模块（这里用 StateEstimator 接收 IMU）并统计各路收包数。
    airplan::state_estimator::StateEstimator estimator{std::chrono::milliseconds(100)};
    std::atomic<std::uint64_t> feedback_count{0};
    std::atomic<std::uint64_t> imu_count{0};
    std::atomic<std::uint64_t> range_count{0};
    std::atomic<bool> stream_requested{false};

    // 3. 启动真实串口后台读取线程：收到 MAVLink 2.0 报文后自动转成标准 SourceSample 回调到这里。
    std::cout << "2. 打开真实串口并开始监听 " << duration_s << " 秒（可按 Ctrl+C 提前结束）...\n";
    if (tx_check) {
        std::cout << "   已启用 --tx-check：收到首个飞控报文后请求 SCALED_IMU/EKF_STATUS_REPORT 流。\n";
    }
    fc_source.Start([&](airplan::core::SourceSample sample) {
        std::visit(
            [&](const auto& msg) {
                using T = std::decay_t<decltype(msg)>;
                if constexpr (std::is_same_v<T, airplan::core::FlightControllerFeedback>) {
                    if (tx_check && !stream_requested.exchange(true, std::memory_order_acq_rel)) {
                        const bool imu_ok = fc_source.RequestMessageInterval(
                            mavlink::common::msg::SCALED_IMU::MSG_ID, 50'000);
                        const bool ekf_ok = fc_source.RequestMessageInterval(
                            mavlink::ardupilotmega::msg::EKF_STATUS_REPORT::MSG_ID, 200'000);
                        std::cout << "   [TX] SET_MESSAGE_INTERVAL SCALED_IMU@20Hz="
                                  << (imu_ok ? "sent" : "failed")
                                  << " EKF_STATUS_REPORT@5Hz=" << (ekf_ok ? "sent" : "failed") << '\n';
                    }
                    const auto n = feedback_count.fetch_add(1, std::memory_order_relaxed) + 1;
                    std::cout << "   [FC #" << n << "] mode=" << (msg.flight_mode ? *msg.flight_mode : "unknown")
                              << " armed=" << (msg.armed ? (*msg.armed ? "true" : "false") : "unknown")
                              << " ekf_ok="
                              << (msg.estimator_healthy ? (*msg.estimator_healthy ? "true" : "false") : "unknown")
                              << '\n';
                } else if constexpr (std::is_same_v<T, airplan::core::ImuSample>) {
                    estimator.UpdateImu(msg);
                    const auto n = imu_count.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n == 1 || n % 20 == 0) {
                        std::cout << std::fixed << std::setprecision(3) << "   [IMU #" << n << "]";
                        if (msg.specific_force_mps2) {
                            std::cout << " acc=(" << msg.specific_force_mps2->x() << ", "
                                      << msg.specific_force_mps2->y() << ", " << msg.specific_force_mps2->z()
                                      << ") m/s^2";
                        }
                        if (msg.angular_velocity_rad_s) {
                            std::cout << " gyro=(" << msg.angular_velocity_rad_s->x() << ", "
                                      << msg.angular_velocity_rad_s->y() << ", " << msg.angular_velocity_rad_s->z()
                                      << ") rad/s";
                        }
                        std::cout << '\n';
                    }
                } else if constexpr (std::is_same_v<T, airplan::core::RangeSample>) {
                    const auto n = range_count.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n == 1 || n % 10 == 0) {
                        std::cout << std::fixed << std::setprecision(3) << "   [RANGE #" << n << "] dist="
                                  << (msg.distance_m ? std::to_string(*msg.distance_m) + " m" : "none")
                                  << " valid=" << (msg.header.validity == airplan::core::SampleValidity::Valid)
                                  << '\n';
                    }
                }
            },
            sample);
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(duration_s);
    while (!g_stop_requested.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    // 4. 停止数据源（回收读取线程并关闭串口）并输出通信结论。
    fc_source.Stop();
    const auto total_fb = feedback_count.load();
    const auto total_imu = imu_count.load();
    const auto total_range = range_count.load();
    std::cout << "3. 串口已关闭。统计: feedback=" << total_fb << " imu=" << total_imu << " range=" << total_range
              << '\n';

    if (total_imu > 0) {
        const auto latest_imu = estimator.GetLatestImu();
        std::cout << "   StateEstimator 已缓存最新 IMU（seq=" << latest_imu.header.sequence << "）\n";
    }

    if (total_fb + total_imu + total_range == 0) {
        std::cerr << "未收到任何 MAVLink 飞控报文。请检查串口设备、波特率、TX/RX 接线以及 ArduPilot SERIALx_PROTOCOL=2。\n";
        return 1;
    }

    if (tx_check) {
        if (total_imu > 0) {
            std::cout << "4. 发送方向验证通过：飞控收到 SET_MESSAGE_INTERVAL 请求并开始推送 SCALED_IMU。\n";
        } else {
            std::cerr << "4. 发送方向验证失败：未收到请求后的 SCALED_IMU。\n"
                         "   检查飞控 SERIALx_PROTOCOL=2、MAVLink 签名设置、板子 TX 与飞控 RX 接线。\n";
            return 1;
        }
    } else {
        std::cout << "4. 真实串口通信验证通过。\n";
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "错误: " << error.what() << '\n';
    return 1;
}
