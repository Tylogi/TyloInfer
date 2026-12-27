#include "prepare.h"

#include "engine/weights/source/metadata.h"

namespace tyloi::models {

std::unordered_set<std::int64_t> stop_token_ids(std::string_view config, std::int64_t vocabulary) {
    std::unordered_set<std::int64_t> result;
    if (vocabulary <= 0)
        return result;
    const auto root = tyloi::Metadata::try_parse(config);
    if (!root.is_object())
        return result;
    const auto* text = &root;
    if (root.contains("text_config") && root["text_config"].is_object())
        text = &root["text_config"];
    auto found = text->find("eos_token_id");
    if (!found || found->is_null()) {
        text = &root;
        found = text->find("eos_token_id");
    }
    if (!found)
        return result;
    const auto add = [&](const auto& value) {
        if (!value.is_number_integer())
            return;
        if (value.is_number_unsigned() && value.template get<std::uint64_t>() >= std::uint64_t(vocabulary))
            return;
        const auto id = value.template get<std::int64_t>();
        if (id >= 0 && id < vocabulary)
            result.insert(id);
    };
    if (found->is_array())
        for (const auto& value : found->elements())
            add(value);
    else
        add(*found);
    return result;
}

} // namespace tyloi::models
