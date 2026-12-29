#pragma once

#include "engine/weights/source/meta.h"

#include <string>
#include <string_view>

namespace tyloi::models {

std::string gguf_name(const std::string& name, std::string_view arch = {});
Metadata gguf_config(const Metadata& meta, const Metadata& shapes, const std::string& arch);

} // namespace tyloi::models
