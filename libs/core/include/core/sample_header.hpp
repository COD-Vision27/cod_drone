#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace airplan::core {

enum class SampleValidity {
    Valid,
    Missing,
    Invalid,
};

struct sample_header {
    std::uint16_t schema_version = 1; //消息格式版本
    std::string source_id; //数据流标识
    std::uint64_t sequence = 0;  // 这一路的数据序号
    std::string frame_id; //测量值所用的坐标系
    SampleValidity validity = SampleValidity::Missing; //这条测量是否有效

    // Raw capture time in the source clock domain. An empty domain means unknown.
    std::optional<std::int64_t> source_stamp_ns; //原始设备采集时间
    std::string source_clock_domain; //时钟戳来自哪个时钟

    // Capture time after clock mapping, and receipt time, on the host monotonic clock.
    // Unavailable times are absent. Zero is a valid timestamp.
    std::optional<std::int64_t> capture_mono_ns; //采集时间转换到飞机的单调时钟后的时间
    std::optional<std::int64_t> arrival_mono_ns; //飞机接受到消息时的时间

    [[nodiscard]] std::optional<std::int64_t> transport_latency_ns() const {
        if (!capture_mono_ns || !arrival_mono_ns) {
            return std::nullopt;
        }
        return ElapsedNs(*capture_mono_ns, *arrival_mono_ns);
    }

    // use_mono_ns is on the same host clock as the mapped capture time.
    [[nodiscard]] std::optional<std::int64_t> age_at_ns(std::int64_t use_mono_ns) const {
        if (!capture_mono_ns) {
            return std::nullopt;
        }
        if (arrival_mono_ns &&
            (*arrival_mono_ns < *capture_mono_ns || use_mono_ns < *arrival_mono_ns)) {
            return std::nullopt;
        }
        return ElapsedNs(*capture_mono_ns, use_mono_ns);
    }

private:
    static std::optional<std::int64_t> ElapsedNs(std::int64_t start, std::int64_t end) {
        constexpr auto max = std::numeric_limits<std::int64_t>::max();
        if (end < start || (start < 0 && end > max + start)) {
            return std::nullopt;
        }
        return end - start;
    }
};

}  // namespace airplan::core
