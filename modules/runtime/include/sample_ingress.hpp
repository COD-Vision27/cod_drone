#pragma once

#include "core/clock.hpp"
#include "sample_router.hpp"

#include <cstdint>
#include <functional>
#include <mutex>

namespace airplan::runtime {

// Unified serialized application entry for one or more DataSources.
// Stamps delivery_mono_ns from the active clock, invokes the optional recorder
// in exact dispatch order (leaving sample headers intact), then dispatches.
class SampleIngress {
public:
    using RecordCallback = std::function<void(std::int64_t delivery_mono_ns, const core::SourceSample&)>;

    SampleIngress(const core::Clock& clock, const SampleRouter& router, RecordCallback on_record = {});

    void Deliver(const core::SourceSample& sample);

private:
    const core::Clock& clock_;
    const SampleRouter& router_;
    RecordCallback on_record_;
    std::mutex mutex_;
};

}  // namespace airplan::runtime
