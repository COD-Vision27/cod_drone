#pragma once

#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace airplan::core {

class Clock {
public:
    virtual ~Clock() = default;

    // Returns the current timestamp on the active monotonic timeline, in nanoseconds.
    [[nodiscard]] virtual std::int64_t NowMonoNs() const = 0;
};

class HostMonotonicClock final : public Clock {
public:
    [[nodiscard]] std::int64_t NowMonoNs() const override {
        const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    }
};

class VirtualClock final : public Clock {
public:
    explicit VirtualClock(std::int64_t initial_mono_ns = 0) : now_mono_ns_(initial_mono_ns) {}

    [[nodiscard]] std::int64_t NowMonoNs() const override { return now_mono_ns_; }

    void AdvanceTo(std::int64_t now_mono_ns) {
        if (now_mono_ns < now_mono_ns_) {
            throw std::invalid_argument("Virtual clock time must advance monotonically");
        }
        now_mono_ns_ = now_mono_ns;
    }

    void Reset(std::int64_t initial_mono_ns = 0) { now_mono_ns_ = initial_mono_ns; }

private:
    std::int64_t now_mono_ns_ = 0;
};

}  // namespace airplan::core
