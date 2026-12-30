#include "inputs.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace tyloi::worker {
namespace {

using json = nlohmann::ordered_json;

[[noreturn]] void invalid(std::string_view message) { throw std::invalid_argument(std::string(message)); }

template <class Value>
void append_tensor(std::vector<Value>& destination, std::vector<std::int64_t>& destination_shape,
                   const std::vector<Value>& source, const std::vector<std::int64_t>& source_shape,
                   std::string_view field) {
    if (source_shape.empty())
        return;
    if (destination_shape.empty()) {
        destination = source;
        destination_shape = source_shape;
        return;
    }
    if (destination_shape.size() != source_shape.size() ||
        !std::equal(destination_shape.begin() + 1, destination_shape.end(), source_shape.begin() + 1))
        invalid(std::string("media ") + std::string(field) + " tensors have incompatible shapes");
    if (destination_shape[0] > std::numeric_limits<std::int64_t>::max() - source_shape[0])
        invalid(std::string("media ") + std::string(field) + " shape overflows");
    destination.insert(destination.end(), source.begin(), source.end());
    destination_shape[0] += source_shape[0];
}

} // namespace

std::string decision_request_json(const DecideRequest& request) {
    if (request.reads().empty() || request.reads_size() > 64)
        invalid("decisions require 1 to 64 reads");

    const auto& first = request.reads(0);
    json questions = json::object();
    for (const auto& read : request.reads()) {
        if (read.type().empty() || read.labels_size() == 0 || read.labels_size() != read.option_texts_size())
            invalid("decision reads require matching labels and options");
        json question{{"type", read.type()}};
        if (!read.instructions().empty())
            question["instructions"] = read.instructions();
        if (read.type() == "choice") {
            json criteria = json::object();
            for (int index = 0; index < read.labels_size(); ++index)
                criteria[read.labels(index)] = read.option_texts(index);
            question["criteria"] = std::move(criteria);
        } else if (read.type() == "score") {
            json criteria = json::array();
            for (const auto& option : read.option_texts())
                criteria.push_back(option);
            question["criteria"] = std::move(criteria);
        } else if (read.type() == "noul") {
            if (read.option_texts_size() != 2)
                invalid("noul decisions require two options");
            question["criteria"] = json{{"true", read.option_texts(0)}, {"false", read.option_texts(1)}};
        } else {
            invalid("unsupported decision type");
        }
        questions["q" + std::to_string(questions.size())] = std::move(question);
    }

    // D1 applies each read's instructions in its own question. A top-level copy
    // would make the first read's instructions repeat for every batch member.
    json body{{"state", first.state()}, {"questions", std::move(questions)}};
    return body.dump();
}

void merge_media(MfqMultimodalInput& destination, MfqMultimodalInput source) {
    if (destination.processor_name.empty()) {
        destination = std::move(source);
        return;
    }
    if (destination.processor != source.processor || destination.processor_name != source.processor_name)
        invalid("media attachments must use one processor");
    append_tensor(destination.pixel_values, destination.pixel_shape, source.pixel_values, source.pixel_shape,
                  "pixel_values");
    append_tensor(destination.patch_mask, destination.patch_mask_shape, source.patch_mask, source.patch_mask_shape,
                  "patch_mask");
    append_tensor(destination.target_sizes, destination.target_sizes_shape, source.target_sizes,
                  source.target_sizes_shape, "target_sizes");
    append_tensor(destination.vision_grid, destination.vision_grid_shape, source.vision_grid, source.vision_grid_shape,
                  "vision_grid");
    if (!destination.vision_types.empty() || !source.vision_types.empty()) {
        if (destination.vision_grid_shape.empty() || source.vision_grid_shape.empty() ||
            destination.vision_types.size() !=
                static_cast<std::size_t>(destination.vision_grid_shape[0] - source.vision_grid_shape[0]) ||
            source.vision_types.size() != static_cast<std::size_t>(source.vision_grid_shape[0]))
            invalid("media vision types do not match vision grids");
        destination.vision_types.insert(destination.vision_types.end(), source.vision_types.begin(),
                                        source.vision_types.end());
    }
    append_tensor(destination.image_grid, destination.image_grid_shape, source.image_grid, source.image_grid_shape,
                  "image_grid");
    const auto destination_video_count = destination.video_grid.size() / 3;
    const auto source_video_count = source.video_grid.size() / 3;
    if (destination.cached_video_hashes.empty())
        destination.cached_video_hashes.resize(destination_video_count);
    else if (destination.cached_video_hashes.size() != destination_video_count)
        invalid("media cached video hashes do not match video grids");
    if (source.cached_video_hashes.empty())
        source.cached_video_hashes.resize(source_video_count);
    else if (source.cached_video_hashes.size() != source_video_count)
        invalid("media cached video hashes do not match video grids");
    append_tensor(destination.video_grid, destination.video_grid_shape, source.video_grid, source.video_grid_shape,
                  "video_grid");
    append_tensor(destination.audio_features, destination.audio_features_shape, source.audio_features,
                  source.audio_features_shape, "audio_features");
    if (!source.audio_lengths.empty()) {
        if (source.audio_features_shape.empty() ||
            source.audio_lengths.size() != static_cast<std::size_t>(source.audio_features_shape[0]))
            invalid("media audio lengths do not match audio features");
        if (!destination.audio_features_shape.empty() &&
            destination.audio_lengths.size() !=
                static_cast<std::size_t>(destination.audio_features_shape[0] - source.audio_features_shape[0]))
            invalid("media audio lengths do not match audio features");
        destination.audio_lengths.insert(destination.audio_lengths.end(), source.audio_lengths.begin(),
                                         source.audio_lengths.end());
    }
    destination.cached_video_hashes.insert(destination.cached_video_hashes.end(), source.cached_video_hashes.begin(),
                                           source.cached_video_hashes.end());
}

void apply_kv_input(const KvCacheSpec& spec, engine::KvLoadOptions& options) {
    auto raw = state::RawKvPrecision::unspecified;
    switch (spec.precision()) {
    case KV_PRECISION_MODE_FP16:
        raw = state::RawKvPrecision::fp16;
        break;
    case KV_PRECISION_MODE_INT8:
        raw = state::RawKvPrecision::int8;
        break;
    case KV_PRECISION_MODE_TURBOQUANT:
        if (!spec.has_key_bits() && !spec.has_value_bits())
            invalid("kv TURBOQUANT requires key_bits/value_bits");
        break;
    case KV_PRECISION_MODE_AUTO:
    case KV_PRECISION_MODE_UNSPECIFIED:
        break;
    default:
        invalid("unknown kv precision");
    }
    std::optional<double> key, value;
    if (spec.precision() == KV_PRECISION_MODE_TURBOQUANT) {
        if (spec.has_key_bits())
            key = spec.key_bits();
        if (spec.has_value_bits())
            value = spec.value_bits();
    }
    options.precision = state::kv_precision(raw, key, value);
    if (spec.has_allocation()) {
        switch (spec.allocation()) {
        case KV_ALLOCATION_MODE_SAFE:
            options.allocation = engine::KvAllocationMode::safe;
            break;
        case KV_ALLOCATION_MODE_STREAMING:
            options.allocation = engine::KvAllocationMode::streaming;
            break;
        case KV_ALLOCATION_MODE_DYNAMIC:
            options.dynamic = true;
            break;
        case KV_ALLOCATION_MODE_PREALLOCATED:
            options.vram_preallocated = true;
            break;
        default:
            invalid("unknown kv allocation");
        }
    }
    if (spec.has_preallocate())
        options.ram_preallocated = spec.preallocate();
    if (spec.has_vram_preallocated())
        options.vram_preallocated = spec.vram_preallocated();
}

} // namespace tyloi::worker
