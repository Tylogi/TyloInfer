#pragma once

#include <cstddef>
#include <optional>
#include <string>

namespace tyloi {
class ModelSource;
}

namespace tyloi::host {
std::string hardware();
struct InspectionOptions {
    bool analysis = false;
    bool include_tensors = true;
    std::size_t offset = 0;
    std::optional<std::size_t> limit;
};
std::string inspect_config(const ModelSource& source, const std::string& config);
std::string inspect(const ModelSource& source, const std::string& config,
                    std::optional<InspectionOptions> options = std::nullopt);
int serve(const std::string& engine);
} // namespace tyloi::host
