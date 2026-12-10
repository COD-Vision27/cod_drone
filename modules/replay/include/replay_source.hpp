#pragma once

#include "core/clock.hpp"
#include "core/data_source.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace airplan::replay {

struct ReplayEvent {
    std::int64_t delivery_mono_ns = 0;
    core::SourceSample sample;
};

struct Recording {
    std::vector<core::SourceCapability> streams;
    std::vector<ReplayEvent> events;
};

// Validates stream declarations, event-to-stream matching, and nondecreasing delivery order.
void ValidateRecording(const Recording& recording);

// Persists a multi-stream recording as a YAML manifest plus relative binary sidecar blobs
// (under <manifest_dir>/blobs/) whenever ImageFrame or DepthFrame rasters are present.
void SaveRecording(const std::filesystem::path& manifest_path, const Recording& recording);
[[nodiscard]] Recording LoadRecording(const std::filesystem::path& manifest_path);

class ReplaySource final : public core::DataSource {
public:
    explicit ReplaySource(const std::filesystem::path& manifest_path);
    ReplaySource(const std::filesystem::path& manifest_path, core::VirtualClock& clock);
    explicit ReplaySource(Recording recording);
    ReplaySource(Recording recording, core::VirtualClock& clock);

    [[nodiscard]] std::vector<core::SourceCapability> Capabilities() const override;
    void Start(SampleCallback on_sample) override;
    void Stop() override;

    // Delivers events with delivery_mono_ns <= target_mono_ns in recorded order.
    // When bound to a VirtualClock, advances it to each event's delivery_mono_ns
    // before invoking the callback, then advances it to target_mono_ns.
    void AdvanceTo(std::int64_t target_mono_ns);

    [[nodiscard]] std::optional<std::int64_t> NextDeliveryMonoNs() const;

private:
    Recording recording_;
    core::VirtualClock* clock_ = nullptr;
    SampleCallback on_sample_;
    std::size_t next_ = 0;
    std::optional<std::int64_t> last_advance_ns_;
};

}  // namespace airplan::replay
