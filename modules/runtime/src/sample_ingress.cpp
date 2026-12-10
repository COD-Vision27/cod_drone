#include "sample_ingress.hpp"

#include <utility>

namespace airplan::runtime {

SampleIngress::SampleIngress(const core::Clock& clock, const SampleRouter& router, RecordCallback on_record)
    : clock_(clock), router_(router), on_record_(std::move(on_record)) {}

void SampleIngress::Deliver(const core::SourceSample& sample) {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto delivery_mono_ns = clock_.NowMonoNs();
    if (on_record_) {
        on_record_(delivery_mono_ns, sample);
    }
    router_.Dispatch(sample);
}

}  // namespace airplan::runtime
