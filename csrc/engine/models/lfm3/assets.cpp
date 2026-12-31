#include "assets.h"

#include "engine/weights/source/meta.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace tyloi::models::lfm3::d1 {

std::string read_json(const std::filesystem::path& path, std::uintmax_t limit) {
    if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) > limit)
        throw std::invalid_argument("d1 is missing compatible local assets");
    std::ifstream file(path, std::ios::binary);
    std::ostringstream content;
    content << file.rdbuf();
    if (!file || !content)
        throw std::invalid_argument("cannot read d1 asset: " + path.string());
    return content.str();
}

std::string model_config(const std::filesystem::path& path) {
    return read_json(assets(path) / "config.json", 1u << 20);
}

bool matches_gguf(std::string_view architecture, std::string_view decision_type) {
    return architecture == "lfm3" && decision_type == "lfm3-d1";
}

bool matches_model_config(std::string_view payload) {
    const auto config = tyloi::weights::Metadata::try_parse(payload);
    if (!config.is_object())
        return false;
    const auto* architectures = config.find("architectures");
    const auto* type = config.find("model_type");
    const auto* text = config.find("text_config");
    if (architectures == nullptr || !architectures->is_array() || architectures->elements().size() != 1 ||
        architectures->elements().front() != "D1Model" || type == nullptr || !type->is_string() ||
        type->get<std::string>() != "lfm3_vl" || text == nullptr || !text->is_object())
        return false;
    const auto* nested = text->find("model_type");
    return nested != nullptr && nested->is_string() && nested->get<std::string>() == "lfm3";
}

} // namespace tyloi::models::lfm3::d1
