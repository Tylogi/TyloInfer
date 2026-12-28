#include "engine/weights/source/metadata.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using tyloi::Metadata;

int main() {
    const auto doc =
        Metadata::parse(R"({"list":[1,-2],"flag":true,"id":18446744073709551615,"name":"x","optional":null})");
    if (doc.at("id").get<std::uint64_t>() != UINT64_MAX ||
        doc.at("list").get<std::vector<int>>() != std::vector<int>{1, -2} || !doc.at("flag").get<bool>() ||
        doc.value("missing", "fallback") != "fallback" || !doc.at("optional").is_null() ||
        !Metadata::try_parse("bad").is_null() || Metadata::parse(doc.dump()) != doc)
        throw std::runtime_error("incorrect metadata round trip");
    if (doc.at("id") == -1 || doc.at("list") != Metadata::Array{1, -2})
        throw std::runtime_error("incorrect signed/unsigned comparison");
    const auto nested = std::string(512, '[') + "0" + std::string(512, ']');
    if (!Metadata::try_parse(nested).is_array() || !Metadata::try_parse("[" + nested + "]").is_null())
        throw std::runtime_error("incorrect metadata nesting limit");
    for (const auto& value : {Metadata(-1), Metadata(1e30), doc.at("id")}) {
        try {
            (void)value.get<unsigned>();
            throw std::runtime_error("out-of-range metadata accepted");
        } catch (const std::out_of_range&) {
        }
    }
}
