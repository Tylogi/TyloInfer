#include "engine/plan.h"
#include "engine/state/kv/layout.h"
#include "engine/weights/source/meta.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using tyloi::weights::Metadata;
using namespace tyloi::planning;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

const Metadata& required(const Metadata& object, std::string_view key) {
    if (const auto* value = object.find(key))
        return *value;
    fail("missing fixture field: " + std::string(key));
}

std::string string(const Metadata& object, std::string_view key, std::string fallback = {}) {
    const auto* value = object.find(key);
    return value && value->is_string() ? value->get<std::string>() : fallback;
}

std::uint64_t bytes(const Metadata& object, std::string_view key, std::uint64_t fallback = 0) {
    const auto* value = object.find(key);
    return value && !value->is_null() ? value->get<std::uint64_t>() : fallback;
}

std::optional<std::uint64_t> optional_bytes(const Metadata& object, std::string_view key) {
    const auto* value = object.find(key);
    if (!value || value->is_null())
        return {};
    return value->get<std::uint64_t>();
}

std::optional<double> optional_double(const Metadata& object, std::string_view key) {
    const auto* value = object.find(key);
    if (!value || value->is_null())
        return {};
    return value->get<double>();
}

Settings settings(const Metadata* source) {
    Settings result;
    if (!source || !source->is_object())
        return result;
    result.kv_placement = string(*source, "kvPlacement", "auto");
    result.kv_allocation = string(*source, "kvAllocation");
    result.kv_quantization_bits = optional_double(*source, "kvQuantizationBits");
    result.kv_gpu_budget_bytes = optional_bytes(*source, "kvGpuBudgetBytes");
    result.qsa_mode =
        string(*source, "qsaMode").empty() ? std::optional<std::string>{} : std::optional{string(*source, "qsaMode")};
    return result;
}

CacheProfile profile(const Metadata& source) {
    CacheProfile result;
    result.max_context = static_cast<int>(bytes(source, "max_context"));
    result.fixed_bytes = bytes(source, "fixed_bytes");
    result.packed_kv_group = optional_bytes(source, "packed_kv_group");
    if (const auto* fixed = source.find("fixed_components")) {
        for (const auto& value : fixed->elements()) {
            FixedComponent item;
            item.group = string(value, "group");
            item.name = string(value, "name");
            item.layers = bytes(value, "layers");
            item.bytes = bytes(value, "bytes");
            item.int8_bytes = optional_bytes(value, "int8_bytes");
            item.max_rows = optional_bytes(value, "max_rows");
            result.fixed_components.push_back(std::move(item));
        }
    }
    if (const auto* components = source.find("components")) {
        for (const auto& value : components->elements()) {
            CacheComponent item;
            item.group = string(value, "group");
            item.name = string(value, "name");
            item.subgroup = string(value, "subgroup");
            item.layers = bytes(value, "layers");
            item.bytes_per_row = bytes(value, "bytes_per_row");
            item.tokens_per_row = bytes(value, "tokens_per_row", 1);
            item.allocation = string(value, "allocation", "exact");
            item.minimum_rows = bytes(value, "minimum_rows");
            item.row_rounding = string(value, "row_rounding", "ceil");
            item.active_after = bytes(value, "active_after");
            item.head_dimension = optional_bytes(value, "head_dimension");
            item.kv_heads = optional_bytes(value, "kv_heads");
            item.max_read_rows_per_token = optional_bytes(value, "max_read_rows_per_token");
            item.int8_bytes_per_row = optional_bytes(value, "int8_bytes_per_row");
            result.components.push_back(std::move(item));
        }
    }
    return result;
}

Model qsa_model(const Metadata& inspection) {
    Model result;
    const auto& config = required(inspection, "config");
    result.config_json = config.dump();
    if (const auto* layout = inspection.find("qsa_cache_layout"); layout && layout->is_object())
        for (const auto& [key, value] : layout->fields())
            result.qsa_cache_layout.emplace(key, value.get<std::uint64_t>());
    if (const auto* tensors = inspection.find("tensors"); tensors && tensors->is_object())
        for (const auto& [key, value] : tensors->fields())
            result.tensors.push_back({key, 0, {}, {}});
    return result;
}

void expect_error(const Metadata& expected, const std::function<void()>& call, const std::string& label) {
    const auto text = string(expected, "error");
    const auto colon = text.find(':');
    const auto code = text.substr(0, colon);
    try {
        call();
    } catch (const Error& error) {
        if (error.code != code)
            fail(label + ": expected " + code + ", got " + error.code);
        return;
    } catch (const std::exception& error) {
        fail(label + ": unexpected exception: " + error.what());
    }
    fail(label + ": expected planning error " + code);
}

void compare_tier(const Metadata& expected, const Tier& actual, const std::string& label) {
    const auto& value = required(expected, "value");
    const auto check = [&](std::string_view key, std::uint64_t actual_value) {
        if (actual_value != bytes(value, key))
            fail(label + ": " + std::string(key) + " differs (actual=" + std::to_string(actual_value) +
                 ", expected=" + std::to_string(bytes(value, key)) + ")");
    };
    check("indexerBytes", actual.indexer_bytes);
    check("rawBytes", actual.raw_bytes);
    check("gpuBudgetBytes", actual.gpu_budget_bytes);
    check("ramRequiredBytes", actual.ram_required_bytes);
    check("ramWorkingSetBytes", actual.ram_working_set_bytes);
    check("ssdCapacityBytes", actual.ssd_capacity_bytes);
    const auto fraction = value.at("fraction").get<double>();
    if (std::abs(actual.fraction - fraction) > 4 * std::numeric_limits<double>::epsilon())
        fail(label + ": fraction differs");
    if (actual.cache_mode != string(value, "cacheMode"))
        fail(label + ": cache mode differs");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: kv_plan_test models-kv-budget.fixtures.json\n";
        return 2;
    }
    try {
        const auto fixtures = Metadata::parse(tyloi::weights::read_text(argv[1]));
        if (!fixtures.is_array() || fixtures.elements().size() != 344)
            fail("expected all 344 KV budget fixtures");
        const Metadata* qsa_reference = nullptr;
        std::size_t fixture_index = 0;
        for (const auto& fixture : fixtures.elements()) {
            try {
                const auto& input = required(fixture, "case");
                const auto& result = required(fixture, "result");
                const auto operation = string(input, "operation");
                const auto context = static_cast<int>(bytes(input, "context"));
                const auto label = operation + " context=" + std::to_string(context);
                if (result.contains("error")) {
                    if (operation == "fraction")
                        fail(label + ": fraction cannot fail");
                    if (operation == "tier") {
                        expect_error(
                            result,
                            [&] {
                                tier(context, bytes(input, "indexer"), bytes(input, "raw"),
                                     optional_bytes(input, "gpu"));
                            },
                            label);
                    } else if (operation == "qsa") {
                        const auto model = qsa_model(required(input, "inspection"));
                        expect_error(
                            result,
                            [&] { qsa(model, context, settings(input.find("settings")), string(input, "mode")); },
                            label);
                    } else {
                        if (input.find("profile") == nullptr || required(input, "profile").is_null()) {
                            if (string(result, "error").rfind("kv_memory_unsupported:", 0) != 0)
                                fail(label + ": unexpected missing-profile error");
                        } else {
                            const auto cache = profile(required(input, "profile"));
                            expect_error(
                                result, [&] { checkpoint(cache, context, settings(input.find("settings"))); }, label);
                        }
                    }
                    ++fixture_index;
                    continue;
                }
                if (operation == "fraction") {
                    const auto expected = result.at("value").get<double>();
                    if (std::abs(tyloi::state::kv_resident_fraction(context) - expected) >
                        4 * std::numeric_limits<double>::epsilon())
                        fail(label + ": fraction differs");
                } else if (operation == "tier") {
                    compare_tier(
                        result,
                        tier(context, bytes(input, "indexer"), bytes(input, "raw"), optional_bytes(input, "gpu")),
                        label);
                } else if (operation == "qsa") {
                    const auto model = qsa_model(required(input, "inspection"));
                    qsa_reference = &required(input, "inspection");
                    compare_tier(result, qsa(model, context, settings(input.find("settings")), string(input, "mode")),
                                 label);
                } else {
                    const auto cache = profile(required(input, "profile"));
                    compare_tier(result, checkpoint(cache, context, settings(input.find("settings"))), label);
                }
            } catch (const std::exception& error) {
                fail("fixture #" + std::to_string(fixture_index) + ": " + error.what());
            }
            ++fixture_index;
        }

        // Indexed attention is priced as a full QSA layer, as required by the native layout.
        if (!qsa_reference)
            fail("missing QSA fixture reference");
        auto indexed = qsa_model(*qsa_reference);
        indexed.config_json =
            R"({"model_type":"qwen4_exp","num_hidden_layers":3,"num_key_value_heads":2,"head_dim":256,"indexer_head_dim":128,"indexer_compress_ratio":4,"indexer_budget":2048,"layer_types":["linear_attention","indexed_attention","linear_attention"]})";
        auto full = indexed;
        full.config_json =
            R"({"model_type":"qwen4_exp","num_hidden_layers":3,"num_key_value_heads":2,"head_dim":256,"indexer_head_dim":128,"indexer_compress_ratio":4,"indexer_budget":2048,"layer_types":["linear_attention","full_attention","linear_attention"]})";
        const auto indexed_result = qsa(indexed, 4096, settings(nullptr), "affine8");
        const auto full_result = qsa(full, 4096, settings(nullptr), "affine8");
        if (indexed_result.ram_required_bytes != full_result.ram_required_bytes)
            fail("indexed attention does not match full QSA layer pricing");

        // Missing shared-cache metadata is a zero-sized default for dense Qwen4.
        auto defaults = qsa_model(*qsa_reference);
        defaults.config_json =
            R"({"model_type":"qwen4","num_hidden_layers":4,"full_attention_interval":4,"num_key_value_heads":2,"head_dim":256,"indexer_head_dim":128,"indexer_compress_ratio":4})";
        defaults.qsa_cache_layout.erase("shared_vram_cache_bytes");
        defaults.qsa_cache_layout["dense_shared_vram_cache_bytes"] = 0;
        Settings ssd;
        ssd.kv_placement = "auto_ssd";
        const auto default_layout = qsa(defaults, 8192, ssd, "affine8");
        if (default_layout.gpu_budget_bytes != 34334720 || default_layout.ram_required_bytes != 54790144 ||
            default_layout.ssd_capacity_bytes != 11116544)
            fail("QSA defaults charged an unexpected dense-cache budget");
        std::cout << "kv_plan_test: 344 fixtures passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
