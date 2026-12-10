#pragma once

#include "core/data_source.hpp"

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace airplan::runtime {

struct SourceConfig {
    std::string type;
    bool enabled = false;
};

struct ModuleConfig {
    std::string type;
    std::map<std::string, std::string> inputs;  // Input name to stream ID.
};

struct RuntimeConfig {
    std::map<std::string, SourceConfig> sources;
    std::map<std::string, ModuleConfig> modules;
};


//yaml中sources的name，以及对应的DataSource
using SourceInstances = std::map<std::string, std::reference_wrapper<const core::DataSource>>;


struct BoundStream {
    std::string source_name;
    core::SourceCapability capability;
};

struct InputBinding {
    std::string module_name;
    std::string input_name;
    std::optional<BoundStream> stream;  // Absent when an optional input is omitted.
};

[[nodiscard]] RuntimeConfig LoadRuntimeConfig(const std::string& path);

// Checks subscriptions against enabled sources' capabilities. Throws on configuration errors.
[[nodiscard]] std::vector<InputBinding> ValidateBindings(const RuntimeConfig& config,
                                                         const SourceInstances& sources);

}  // namespace airplan::runtime
