#pragma once

#include "runtime_config.hpp"

#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace airplan::runtime {

class SampleRouter {
public:
    using Handler = std::function<void(const core::SourceSample&)>;
    using InputKey = std::pair<std::string, std::string>;  // Module name and input name.
    using InputHandlers = std::map<InputKey, Handler>;

    SampleRouter(const std::vector<InputBinding>& bindings, const InputHandlers& handlers);

    // Runs handlers synchronously. A handler may borrow the sample until it returns.
    void Dispatch(const core::SourceSample& sample) const;

private:
    std::map<std::string, std::vector<Handler>> routes_;  // Stream ID to subscribers.
};

}  // namespace airplan::runtime
