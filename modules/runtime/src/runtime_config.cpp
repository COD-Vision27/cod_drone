#include "runtime_config.hpp"

#include "yaml_convert.hpp"

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace YAML {

template <>
struct convert<airplan::runtime::SourceConfig> {
    static bool decode(const Node& node, airplan::runtime::SourceConfig& config) {
        if (!node.IsMap()) {
            return false;
        }
        config.type = node["type"].as<std::string>();
        config.enabled = node["enabled"].as<bool>();
        return true;
    }
};

template <>
struct convert<airplan::runtime::ModuleConfig> {
    static bool decode(const Node& node, airplan::runtime::ModuleConfig& config) {
        if (!node.IsMap()) {
            return false;
        }
        config.type = node["type"].as<std::string>();
        const auto inputs = node["inputs"];
        if (inputs) {
            config.inputs = inputs.as<decltype(config.inputs)>();
        }
        return true;
    }
};

template <>
struct convert<airplan::runtime::RuntimeConfig> {
    static bool decode(const Node& root, airplan::runtime::RuntimeConfig& config) {
        if (!root.IsMap()) {
            return false;
        }
        config.sources = root["sources"].as<decltype(config.sources)>();
        config.modules = root["modules"].as<decltype(config.modules)>();
        return true;
    }
};

}  // namespace YAML

namespace airplan::runtime {
namespace {

struct InputSpec {
    const char* input_name;
    core::SampleKind kind;
    bool required;
};

const std::map<std::string_view, std::vector<InputSpec>> input_specs = {
    {"state_estimator", {{"pose", core::SampleKind::ExternalPose, true},
                         {"imu", core::SampleKind::Imu, false}}},
    {"environment_observer", {{"range", core::SampleKind::Range, false},
                              {"image", core::SampleKind::Image, false}}},
};

const char* KindName(core::SampleKind kind) {
    switch (kind) {
        case core::SampleKind::Imu: return "imu";
        case core::SampleKind::Image: return "image";
        case core::SampleKind::ExternalPose: return "external_pose";
        case core::SampleKind::FlightControllerFeedback: return "flight_controller_feedback";
        case core::SampleKind::Depth: return "depth";
        case core::SampleKind::Range: return "range";
        case core::SampleKind::OpticalFlow: return "optical_flow";
    }
    return "unknown";
}

std::map<std::string, BoundStream> CollectStreams(const RuntimeConfig& config,
                                                 const SourceInstances& sources) {
    std::map<std::string, BoundStream> streams;
    for (const auto& [name, source_config] : config.sources) {
        if (!source_config.enabled) {
            continue;
        }
        const auto source = sources.find(name);
        if (source == sources.end()) {
            throw std::runtime_error("Enabled source '" + name + "' was not created");
        }
        for (const auto& capability : source->second.get().Capabilities()) {
            if (capability.source_id.empty()) {
                throw std::runtime_error("Source '" + name + "' reports an empty stream ID");
            }
            const auto [existing, added] = streams.emplace(capability.source_id, BoundStream{name, capability});
            if (!added) {
                throw std::runtime_error("Duplicate stream ID '" + capability.source_id + "' from sources '" +
                                         existing->second.source_name + "' and '" + name + "'");
            }
        }
    }
    return streams;
}

}  // namespace

RuntimeConfig LoadRuntimeConfig(const std::string& path) {
    return yaml_convert::LoadYaml<RuntimeConfig>(path);
}

std::vector<InputBinding> ValidateBindings(const RuntimeConfig& config, const SourceInstances& sources) {
    if (config.modules.empty()) {
        throw std::runtime_error("No modules configured");
    }
    const auto streams = CollectStreams(config, sources);
    std::vector<InputBinding> bindings;
    for (const auto& [module_name, module] : config.modules) {
        const auto module_specs = input_specs.find(module.type);
        if (module_specs == input_specs.end()) {
            throw std::runtime_error("Module '" + module_name + "' has unknown type '" + module.type + "'");
        }
        const auto& specs = module_specs->second;
        for (const auto& input : module.inputs) {
            if (std::none_of(specs.begin(), specs.end(), [&input](const InputSpec& spec) {
                    return input.first == spec.input_name;
                })) {
                throw std::runtime_error("Module '" + module_name + "' has unknown input '" + input.first + "'");
            }
        }

        for (const auto& spec : specs) {
            const auto input = module.inputs.find(spec.input_name);
            const auto label = "Module '" + module_name + "' input '" + spec.input_name + "'";
            if (input == module.inputs.end()) {
                if (spec.required) {
                    throw std::runtime_error(label + " is required");
                }
                bindings.push_back({module_name, spec.input_name, std::nullopt});
                continue;
            }

            const auto stream = streams.find(input->second);
            if (stream == streams.end()) {
                throw std::runtime_error(label + " references stream '" + input->second +
                                         "', which no enabled source provides");
            }
            if (stream->second.capability.kind != spec.kind) {
                throw std::runtime_error(label + " expects " + KindName(spec.kind) + ", but stream '" +
                                         input->second + "' provides " + KindName(stream->second.capability.kind));
            }
            bindings.push_back({module_name, spec.input_name, stream->second});
        }
    }
    return bindings;
}

}  // namespace airplan::runtime
