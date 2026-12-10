#include "sample_router.hpp"

#include <stdexcept>
#include <variant>

namespace airplan::runtime {

SampleRouter::SampleRouter(const std::vector<InputBinding>& bindings, const InputHandlers& handlers) {
    for (const auto& binding : bindings) {
        if (!binding.stream) {
            continue;
        }
        const auto handler = handlers.find({binding.module_name, binding.input_name});
        if (handler == handlers.end() || !handler->second) {
            throw std::runtime_error("No handler for '" + binding.module_name + "." + binding.input_name + "'");
        }
        routes_[binding.stream->capability.source_id].push_back(handler->second);
    }
}

void SampleRouter::Dispatch(const core::SourceSample& sample) const {
    const auto& source_id = core::SampleHeaderOf(sample).source_id;
    const auto route = routes_.find(source_id);
    if (route == routes_.end()) {
        return;
    }
    for (const auto& receive : route->second) {
        receive(sample);
    }
}

}  // namespace airplan::runtime
