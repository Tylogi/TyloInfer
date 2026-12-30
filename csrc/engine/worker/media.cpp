#include "media.h"

#include "runtime.h"
#include "engine/engine.h"
#include "engine/requests/capabilities.h"
#include "engine/requests/media.h"
#include "engine/requests/media/prepare.h"
#include "engine/requests/request.h"
#include "engine/requests/result.h"
#include "engine/state/session/prefix_blocks.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tyloi::worker {
namespace {

using json = nlohmann::ordered_json;
using namespace std::chrono_literals;

constexpr std::size_t maximum_media_bytes = 1ULL << 30;
constexpr std::size_t mel_bins = 80;
constexpr std::int32_t mel_sample_rate = 16'000;

std::atomic<std::uint64_t> request_sequence{0};

grpc::Status status(grpc::StatusCode code, std::string message) { return {code, std::move(message)}; }

grpc::Status unavailable() { return status(grpc::StatusCode::UNAVAILABLE, "worker runtime is not loaded"); }

bool instance_matches(const Runtime& runtime, std::string_view instance_id) {
    if (instance_id.empty())
        return false;
    const auto& spec = runtime.spec();
    return !spec.has_instance_id() || spec.instance_id() == instance_id;
}

grpc::Status check_instance(const Runtime& runtime, std::string_view instance_id) {
    if (instance_matches(runtime, instance_id))
        return grpc::Status::OK;
    return status(grpc::StatusCode::INVALID_ARGUMENT, "instance_id does not match the loaded worker");
}

std::vector<float> decode_f32(std::string_view bytes, std::size_t maximum, const char* field) {
    if (bytes.empty() || bytes.size() % sizeof(float) != 0)
        throw std::invalid_argument(std::string(field) + " must contain float32 values");
    if (bytes.size() / sizeof(float) > maximum)
        throw std::invalid_argument(std::string(field) + " is too large");
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    for (const float value : values)
        if (!std::isfinite(value))
            throw std::invalid_argument(std::string(field) + " contains a non-finite value");
    return values;
}

void set_f32_bytes(std::string* output, const std::vector<float>& values) {
    output->assign(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
}

std::vector<std::int64_t> ids(const google::protobuf::RepeatedField<std::int64_t>& values) {
    return {values.begin(), values.end()};
}

std::string decision_request_json(const DecideRequest& request) {
    if (request.reads().empty() || request.reads_size() > 64)
        throw std::invalid_argument("decisions require 1 to 64 reads");

    const auto& first = request.reads(0);
    json questions = json::object();
    for (const auto& read : request.reads()) {
        if (read.type().empty() || read.labels_size() == 0 || read.labels_size() != read.option_texts_size())
            throw std::invalid_argument("decision reads require matching labels and options");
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
                throw std::invalid_argument("noul decisions require two options");
            question["criteria"] = json{{"true", read.option_texts(0)}, {"false", read.option_texts(1)}};
        } else {
            throw std::invalid_argument("unsupported decision type");
        }
        questions["q" + std::to_string(questions.size())] = std::move(question);
    }

    json body{{"state", first.state()}, {"questions", std::move(questions)}};
    if (!first.instructions().empty())
        body["instructions"] = first.instructions();
    return body.dump();
}

engine::DecisionText decision_text(const DecideRequest& request, bool d1) {
    engine::DecisionText result;
    result.cache_salt = request.cache_salt();
    result.prefix_cache = request.prefix_cache();
    result.full_vocabulary = request.full_vocabulary();
    for (const auto& [key, value] : request.chat_template_kwargs())
        result.chat_template_kwargs.emplace(key, value);
    result.reads.reserve(request.reads_size());
    for (const auto& input : request.reads()) {
        engine::DecisionTextRead read;
        read.prompt = input.prompt();
        read.state = input.state();
        read.instructions = input.instructions();
        read.type = input.type();
        read.labels.assign(input.labels().begin(), input.labels().end());
        read.option_texts.assign(input.option_texts().begin(), input.option_texts().end());
        read.binary = input.binary();
        result.reads.push_back(std::move(read));
    }
    if (d1)
        result.model_format_request = decision_request_json(request);
    return result;
}

grpc::Status decision_status(const engine::Failed& failure) {
    if (failure.code == "invalid_request" || failure.code == "unsupported_input")
        return status(grpc::StatusCode::INVALID_ARGUMENT, failure.message);
    if (failure.code == "resource_exhausted")
        return status(grpc::StatusCode::RESOURCE_EXHAUSTED, failure.message);
    if (failure.code == "request_cancelled")
        return status(grpc::StatusCode::CANCELLED, failure.message);
    return status(grpc::StatusCode::FAILED_PRECONDITION, failure.message);
}

std::size_t tensor_count(const std::vector<std::int64_t>& shape, std::string_view field, bool allow_zero) {
    if (shape.empty() || shape.size() > 4)
        throw std::invalid_argument(std::string(field) + " shape must have between 1 and 4 dimensions");
    std::size_t count = 1;
    for (const auto dimension : shape) {
        if (dimension < 0 || (!allow_zero && dimension == 0) ||
            static_cast<std::uint64_t>(dimension) > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
            (dimension > 0 && count > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dimension)))
            throw std::invalid_argument(std::string(field) + " has an invalid tensor shape");
        count *= static_cast<std::size_t>(dimension);
    }
    return count;
}

std::vector<std::int64_t> tensor_shape(const MediaTensor& tensor, std::string_view field, bool allow_zero) {
    std::vector<std::int64_t> shape;
    shape.assign(tensor.shape().begin(), tensor.shape().end());
    (void)tensor_count(shape, field, allow_zero);
    return shape;
}

template <class Value>
std::pair<std::vector<Value>, std::vector<std::int64_t>> decode_tensor(const MediaPayload& root, const char* name,
                                                                       const char* dtype, bool allow_zero = false) {
    const std::string field = std::string("media.") + name;
    const auto found = root.tensors().find(name);
    if (found == root.tensors().end())
        throw std::invalid_argument(field + " is required");
    const auto& tensor = found->second;
    if (tensor.dtype() != dtype)
        throw std::invalid_argument(field + " must use dtype " + dtype);
    const auto shape = tensor_shape(tensor, field, allow_zero);
    const auto count = tensor_count(shape, field, allow_zero);
    if (count > maximum_media_bytes / sizeof(Value))
        throw std::invalid_argument(field + " exceeds the media size limit");
    const auto& bytes = tensor.data();
    if (bytes.size() != count * sizeof(Value))
        throw std::invalid_argument(field + " byte length does not match its shape");
    std::vector<Value> values(count);
    if (!bytes.empty())
        std::memcpy(values.data(), bytes.data(), bytes.size());
    if constexpr (std::is_same_v<Value, float>) {
        for (const auto value : values)
            if (!std::isfinite(value))
                throw std::invalid_argument(field + " contains a non-finite value");
    }
    return {std::move(values), shape};
}

std::vector<std::string> encoded_cached_hashes(const MediaPayload& root, std::size_t video_count) {
    if (root.cached_video_hashes().empty())
        return {};
    if (root.cached_video_hashes_size() != static_cast<int>(video_count))
        throw std::invalid_argument("media.cached_video_hashes must contain one hash per video");
    std::vector<std::string> result;
    result.reserve(video_count);
    for (const auto& hash : root.cached_video_hashes()) {
        if (!hash.empty() && (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos))
            throw std::invalid_argument("media.cached_video_hashes entries must be lowercase SHA-256 hashes");
        result.push_back(hash);
    }
    return result;
}

MfqMultimodalInput decode_media_payload(std::string_view encoded) {
    if (encoded.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("media payload is too large");
    MediaPayload value;
    if (!value.ParseFromArray(encoded.data(), static_cast<int>(encoded.size())))
        throw std::invalid_argument("media payload is not a valid MediaPayload");
    if (value.processor().empty())
        throw std::invalid_argument("media payload requires a processor");
    const auto& processor = value.processor();
    if (processor != "grid_vision" && processor != "radio_cpe" && value.cached_video_hashes_size() != 0)
        throw std::invalid_argument("cached_video_hashes are only valid for grid-Vision media");
    if (processor == "deepseek_v4" || processor == "deepseek_v41") {
        MfqMultimodalInput result;
        result.processor =
            processor == "deepseek_v41" ? MfqMultimodalProcessor::deepseek_v41 : MfqMultimodalProcessor::deepseek_v4;
        result.processor_name = processor;
        auto pixels = decode_tensor<float>(value, "pixel_values", "float32");
        auto mask = decode_tensor<std::uint8_t>(value, "patch_mask", "uint8");
        auto grid = decode_tensor<std::int32_t>(value, "vision_grid", "int32");
        result.pixel_values = std::move(pixels.first);
        result.pixel_shape = std::move(pixels.second);
        result.patch_mask = std::move(mask.first);
        result.patch_mask_shape = std::move(mask.second);
        result.vision_grid = std::move(grid.first);
        result.vision_grid_shape = std::move(grid.second);
        if (result.pixel_shape.size() != 3 || result.pixel_shape[0] <= 0 || result.pixel_shape[2] != 3 * 14 * 14 ||
            result.patch_mask_shape.size() != 2 || result.vision_grid_shape.size() != 2 ||
            result.vision_grid_shape[1] != 4 || result.pixel_shape[0] != result.patch_mask_shape[0] ||
            result.pixel_shape[0] != result.vision_grid_shape[0] || result.pixel_shape[1] != result.patch_mask_shape[1])
            throw std::invalid_argument("DeepSeek media tensor geometry is invalid");
        for (std::int64_t item = 0; item < result.pixel_shape[0]; ++item) {
            const auto vit_h = result.vision_grid[4 * item];
            const auto vit_w = result.vision_grid[4 * item + 1];
            const auto llm_h = result.vision_grid[4 * item + 2];
            const auto llm_w = result.vision_grid[4 * item + 3];
            if (vit_h <= 0 || vit_w <= 0 || vit_h > std::numeric_limits<std::int64_t>::max() / vit_w ||
                vit_h * vit_w > result.pixel_shape[1] || llm_h != (vit_h + 2) / 3 || llm_w != (vit_w + 2) / 3)
                throw std::invalid_argument("DeepSeek media vision grid is invalid");
            const auto active = vit_h * vit_w;
            for (std::int64_t patch = 0; patch < result.pixel_shape[1]; ++patch) {
                const auto actual = result.patch_mask[static_cast<std::size_t>(item * result.pixel_shape[1] + patch)];
                if (actual > 1 || static_cast<bool>(actual) != (patch < active))
                    throw std::invalid_argument("DeepSeek media patch mask is invalid");
            }
        }
        return result;
    }
    if (processor == "grid_vision" || processor == "radio_cpe") {
        MfqMultimodalInput result;
        result.processor = MfqMultimodalProcessor::grid_vision;
        result.processor_name = processor;
        auto pixels = decode_tensor<float>(value, "pixel_values", "float32", true);
        auto grid = decode_tensor<std::int32_t>(value, "vision_grid_thw", "int32");
        auto types = decode_tensor<std::int32_t>(value, "vision_types", "int32");
        result.pixel_values = std::move(pixels.first);
        result.pixel_shape = std::move(pixels.second);
        result.vision_grid = std::move(grid.first);
        result.vision_grid_shape = std::move(grid.second);
        result.vision_types = std::move(types.first);
        if (result.pixel_shape.size() != 2 || result.pixel_shape[0] < 0 || result.pixel_shape[1] <= 0 ||
            result.vision_grid_shape.size() != 2 || result.vision_grid_shape[0] <= 0 ||
            result.vision_grid_shape[1] != 3 || types.second != std::vector<std::int64_t>{result.vision_grid_shape[0]})
            throw std::invalid_argument("grid-Vision media tensor geometry is invalid");
        std::vector<std::int32_t> images, videos;
        std::uint64_t patches = 0;
        std::uint64_t cached_patches = 0;
        for (std::int64_t item = 0; item < result.vision_grid_shape[0]; ++item) {
            const auto offset = static_cast<std::size_t>(3 * item);
            const auto temporal = result.vision_grid[offset];
            const auto height = result.vision_grid[offset + 1];
            const auto width = result.vision_grid[offset + 2];
            const auto type = result.vision_types[static_cast<std::size_t>(item)];
            if (temporal <= 0 || height <= 0 || width <= 0 || (type != 1 && type != 2))
                throw std::invalid_argument("grid-Vision dimensions or modality type are invalid");
            const auto frame = static_cast<std::uint64_t>(temporal);
            const auto rows = static_cast<std::uint64_t>(height);
            const auto columns = static_cast<std::uint64_t>(width);
            if (rows > std::numeric_limits<std::uint64_t>::max() / columns ||
                frame > std::numeric_limits<std::uint64_t>::max() / (rows * columns) ||
                patches > std::numeric_limits<std::uint64_t>::max() - frame * rows * columns)
                throw std::invalid_argument("grid-Vision patch count overflows");
            const auto item_patches = frame * rows * columns;
            patches += item_patches;
            auto& output = type == 1 ? images : videos;
            output.insert(output.end(), result.vision_grid.begin() + static_cast<std::ptrdiff_t>(offset),
                          result.vision_grid.begin() + static_cast<std::ptrdiff_t>(offset + 3));
            if (type == 1 && temporal != 1)
                throw std::invalid_argument("grid-Vision images must have temporal size one");
        }
        result.cached_video_hashes = encoded_cached_hashes(value, videos.size() / 3);
        for (std::size_t index = 0; index < result.cached_video_hashes.size(); ++index) {
            if (result.cached_video_hashes[index].empty())
                continue;
            const auto offset = static_cast<std::size_t>(3 * index);
            const auto temporal = static_cast<std::uint64_t>(videos[offset]);
            const auto height = static_cast<std::uint64_t>(videos[offset + 1]);
            const auto width = static_cast<std::uint64_t>(videos[offset + 2]);
            cached_patches += temporal * height * width;
        }
        if (patches < cached_patches || patches - cached_patches != static_cast<std::uint64_t>(result.pixel_shape[0]))
            throw std::invalid_argument("grid-Vision pixel count disagrees with its grids");
        const auto optional_grid = [&](const char* name, const std::vector<std::int32_t>& expected) {
            const auto found = value.tensors().find(name);
            if (found == value.tensors().end()) {
                if (!expected.empty())
                    throw std::invalid_argument("grid-Vision split grids disagree with media order");
                return std::pair<std::vector<std::int32_t>, std::vector<std::int64_t>>{{}, {0, 3}};
            }
            auto decoded = decode_tensor<std::int32_t>(value, name, "int32");
            if (decoded.second != std::vector<std::int64_t>{static_cast<std::int64_t>(expected.size() / 3), 3} ||
                decoded.first != expected)
                throw std::invalid_argument("grid-Vision split grids disagree with media order");
            return decoded;
        };
        auto image_grid = optional_grid("image_grid_thw", images);
        auto video_grid = optional_grid("video_grid_thw", videos);
        result.image_grid = std::move(image_grid.first);
        result.image_grid_shape = std::move(image_grid.second);
        result.video_grid = std::move(video_grid.first);
        result.video_grid_shape = std::move(video_grid.second);
        return result;
    }
    if (processor != "minicpmo")
        throw std::invalid_argument("unsupported media processor");
    MfqMultimodalInput result;
    result.processor = MfqMultimodalProcessor::minicpmo;
    result.processor_name = processor;
    const auto has_tensor = [&](const char* name) { return value.tensors().find(name) != value.tensors().end(); };
    const bool any_image = has_tensor("pixel_values") || has_tensor("patch_mask") || has_tensor("target_sizes");
    const bool all_image = has_tensor("pixel_values") && has_tensor("patch_mask") && has_tensor("target_sizes");
    const bool any_audio = has_tensor("audio_features") || has_tensor("audio_lengths");
    const bool all_audio = has_tensor("audio_features") && has_tensor("audio_lengths");
    if (any_image != all_image || any_audio != all_audio || (!all_image && !all_audio))
        throw std::invalid_argument("MiniCPM media tensors must be supplied as complete groups");
    if (all_image) {
        auto pixels = decode_tensor<float>(value, "pixel_values", "float32");
        auto mask = decode_tensor<std::uint8_t>(value, "patch_mask", "uint8");
        auto sizes = decode_tensor<std::int32_t>(value, "target_sizes", "int32");
        result.pixel_values = std::move(pixels.first);
        result.pixel_shape = std::move(pixels.second);
        result.patch_mask = std::move(mask.first);
        result.patch_mask_shape = std::move(mask.second);
        result.target_sizes = std::move(sizes.first);
        result.target_sizes_shape = std::move(sizes.second);
        if (result.pixel_shape.size() != 4 || result.pixel_shape[1] != 3 || result.pixel_shape[2] != 14 ||
            result.pixel_shape[3] <= 0 || result.pixel_shape[3] % 14 || result.patch_mask_shape.size() != 2 ||
            result.target_sizes_shape.size() != 2 || result.target_sizes_shape[1] != 2 ||
            result.pixel_shape[0] != result.patch_mask_shape[0] ||
            result.pixel_shape[0] != result.target_sizes_shape[0] ||
            result.patch_mask_shape[1] != result.pixel_shape[3] / 14)
            throw std::invalid_argument("MiniCPM image tensor geometry is invalid");
        for (std::int64_t item = 0; item < result.pixel_shape[0]; ++item) {
            const auto rows = result.target_sizes[2 * item];
            const auto columns = result.target_sizes[2 * item + 1];
            if (rows <= 0 || columns <= 0 || rows * columns > result.patch_mask_shape[1])
                throw std::invalid_argument("MiniCPM target size disagrees with image geometry");
            for (std::int64_t patch = 0; patch < result.patch_mask_shape[1]; ++patch) {
                const auto actual =
                    result.patch_mask[static_cast<std::size_t>(item * result.patch_mask_shape[1] + patch)];
                if (actual > 1 || static_cast<bool>(actual) != (patch < rows * columns))
                    throw std::invalid_argument("MiniCPM patch mask is invalid");
            }
        }
    }
    if (all_audio) {
        auto features = decode_tensor<float>(value, "audio_features", "float32");
        auto lengths = decode_tensor<std::int64_t>(value, "audio_lengths", "int64");
        result.audio_features = std::move(features.first);
        result.audio_features_shape = std::move(features.second);
        result.audio_lengths = std::move(lengths.first);
        if (result.audio_features_shape.size() != 3 || result.audio_features_shape[0] <= 0 ||
            result.audio_features_shape[1] != 80 || result.audio_features_shape[2] < 9 ||
            result.audio_features_shape[2] > 3000 ||
            lengths.second != std::vector<std::int64_t>{result.audio_features_shape[0]})
            throw std::invalid_argument("MiniCPM audio tensor geometry is invalid");
        for (const auto length : result.audio_lengths)
            if (length < 9 || length > result.audio_features_shape[2])
                throw std::invalid_argument("MiniCPM audio length is out of range");
    }
    return result;
}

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
        throw std::invalid_argument(std::string("media ") + std::string(field) + " tensors have incompatible shapes");
    if (destination_shape[0] > std::numeric_limits<std::int64_t>::max() - source_shape[0])
        throw std::invalid_argument(std::string("media ") + std::string(field) + " shape overflows");
    destination.insert(destination.end(), source.begin(), source.end());
    destination_shape[0] += source_shape[0];
}

void merge_media(MfqMultimodalInput& destination, MfqMultimodalInput source) {
    if (destination.processor_name.empty()) {
        destination = std::move(source);
        return;
    }
    if (destination.processor != source.processor || destination.processor_name != source.processor_name)
        throw std::invalid_argument("media attachments must use one processor");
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
            throw std::invalid_argument("media vision types do not match vision grids");
        destination.vision_types.insert(destination.vision_types.end(), source.vision_types.begin(),
                                        source.vision_types.end());
    }
    append_tensor(destination.image_grid, destination.image_grid_shape, source.image_grid, source.image_grid_shape,
                  "image_grid");
    append_tensor(destination.video_grid, destination.video_grid_shape, source.video_grid, source.video_grid_shape,
                  "video_grid");
    append_tensor(destination.audio_features, destination.audio_features_shape, source.audio_features,
                  source.audio_features_shape, "audio_features");
    if (!source.audio_lengths.empty()) {
        if (source.audio_features_shape.empty() ||
            source.audio_lengths.size() != static_cast<std::size_t>(source.audio_features_shape[0]))
            throw std::invalid_argument("media audio lengths do not match audio features");
        if (!destination.audio_features_shape.empty() &&
            destination.audio_lengths.size() !=
                static_cast<std::size_t>(destination.audio_features_shape[0] - source.audio_features_shape[0]))
            throw std::invalid_argument("media audio lengths do not match audio features");
        destination.audio_lengths.insert(destination.audio_lengths.end(), source.audio_lengths.begin(),
                                         source.audio_lengths.end());
    }
    destination.cached_video_hashes.insert(destination.cached_video_hashes.end(), source.cached_video_hashes.begin(),
                                           source.cached_video_hashes.end());
}

void fill_decision_result(const engine::DecisionReadResult& input, DecisionReadResult* output) {
    output->mutable_probabilities()->Assign(input.probabilities.begin(), input.probabilities.end());
    output->set_prompt_tokens(input.prompt_tokens);
    output->set_cached_tokens(input.cached_tokens);
    output->set_prefill_ms(input.prefill_ms);
    output->set_confidence(input.confidence);
    if (input.label_mass)
        output->set_label_mass(*input.label_mass);
    if (input.argmax_is_label)
        output->set_argmax_is_label(*input.argmax_is_label);
    if (input.score)
        output->set_score(*input.score);
}

std::vector<float> audio_mel(const std::string& bytes, std::int32_t frames, const char* field) {
    if (frames < 0 || std::size_t(frames) > std::numeric_limits<std::size_t>::max() / mel_bins)
        throw std::invalid_argument(std::string(field) + " has invalid frame count");
    const auto expected = std::size_t(frames) * mel_bins * sizeof(float);
    if (bytes.size() != expected)
        throw std::invalid_argument(std::string(field) + " does not match its frame count");
    if (!frames)
        return {};
    return decode_f32(bytes, std::size_t(frames) * mel_bins, field);
}

MfqDuplexSessionParams duplex_init(const DuplexSessionInit& input) {
    MfqDuplexSessionParams result;
    result.system_prefix = ids(input.system_prefix());
    result.system_suffix = ids(input.system_suffix());
    result.special_ids = ids(input.special_ids());
    result.forbidden_ids = ids(input.forbidden_ids());
    result.reference_audio_frames = input.reference_audio_frames();
    result.reference_audio_features =
        audio_mel(input.reference_audio_mel_f32(), result.reference_audio_frames, "reference_audio_mel_f32");
    result.greedy = input.has_greedy() ? input.greedy() : false;
    result.temperature = input.has_temperature() ? input.temperature() : .7;
    result.top_k = input.has_top_k() ? input.top_k() : 100;
    result.top_p = input.has_top_p() ? input.top_p() : .8;
    result.listen_probability_scale = input.has_listen_probability_scale() ? input.listen_probability_scale() : 1.0;
    result.repetition_penalty = input.has_repetition_penalty() ? input.repetition_penalty() : 1.05;
    result.repetition_window = input.has_repetition_window() ? input.repetition_window() : 512;
    result.tts_temperature = input.has_tts_temperature() ? input.tts_temperature() : .8;
    result.tts_repetition_penalty = input.has_tts_repetition_penalty() ? input.tts_repetition_penalty() : 1.05;
    result.seed = input.seed();
    return result;
}

MfqDuplexStepInput duplex_step(const DuplexStepInput& input) {
    MfqDuplexStepInput result;
    result.audio_frames = input.audio_frames();
    result.audio_features = audio_mel(input.audio_mel_f32(), result.audio_frames, "audio_mel_f32");
    result.text_tokens = ids(input.text_tokens());
    result.max_new_speak_tokens = input.max_new_speak_tokens() ? input.max_new_speak_tokens() : 20;
    result.force_listen = input.force_listen();
    result.force_speak = input.force_speak();
    if (result.force_listen && result.force_speak)
        throw std::invalid_argument("force_listen and force_speak are mutually exclusive");
    return result;
}

grpc::Status realtime_error(grpc::ServerContext& context,
                            grpc::ServerReaderWriter<RealtimeServerEvent, RealtimeClientEvent>& stream,
                            grpc::StatusCode code, const std::string& message) {
    if (!context.IsCancelled()) {
        RealtimeServerEvent event;
        event.mutable_error()->set_code(ERROR_CODE_INVALID_SPEC);
        event.mutable_error()->set_message(message);
        stream.Write(event);
    }
    return status(code, message);
}

void prepare_input(const MediaInput& input, std::string& data, PrepareMediaResponse& response) {
    if (input.items_size() == 0 || input.items_size() > 64)
        throw std::invalid_argument("invalid media count");
    media::PlanRequest plan;
    plan.processor = input.processor();
    plan.texts.assign(input.texts().begin(), input.texts().end());
    for (const auto& item : input.items())
        plan.inputs.push_back({item.type(), item.role()});
    plan.validate_only = !input.has_video_index();
    if (input.has_video_index()) {
        if (!input.plan_only())
            throw std::invalid_argument("video selection requires plan_only");
        plan.video_index = input.video_index();
        plan.fps = input.fps();
        plan.times.assign(input.times().begin(), input.times().end());
    }
    const auto selection = media::plan(plan);
    response.set_separator(selection.separator);
    if (input.plan_only()) {
        if (!data.empty())
            throw std::invalid_argument("media planning cannot include pixel data");
        if (selection.indices)
            response.mutable_indices()->Assign(selection.indices->begin(), selection.indices->end());
        return;
    }

    media::PrepareRequest request;
    request.processor = input.processor();
    std::string_view bytes(data);
    for (const auto& item : input.items()) {
        if (item.size() > bytes.size())
            throw std::invalid_argument("truncated media upload");
        auto& value = request.inputs.emplace_back();
        value.type = item.type();
        value.data = bytes.substr(0, item.size());
        bytes.remove_prefix(item.size());
        value.width = item.width();
        value.height = item.height();
        value.fps = item.fps();
        value.duration = item.duration();
        value.indices.assign(item.indices().begin(), item.indices().end());
        value.timestamps.assign(item.timestamps().begin(), item.timestamps().end());
        if (item.has_cached_hash())
            value.cached_hash = item.cached_hash();
    }
    if (!bytes.empty())
        throw std::invalid_argument("unexpected media upload bytes");
    auto prepared = media::prepare(request);
    response.mutable_placeholders()->Assign(prepared.placeholders.begin(), prepared.placeholders.end());
    response.mutable_video_hashes()->Assign(prepared.video_hashes.begin(), prepared.video_hashes.end());
    MediaPayload payload;
    payload.set_processor(prepared.processor);
    payload.mutable_cached_video_hashes()->Assign(prepared.cached_video_hashes.begin(),
                                                  prepared.cached_video_hashes.end());
    for (auto& [name, tensor] : prepared.tensors) {
        auto& field = (*payload.mutable_tensors())[name];
        field.set_dtype(tensor.dtype);
        field.mutable_shape()->Assign(tensor.shape.begin(), tensor.shape.end());
        field.set_data(std::move(tensor.data));
    }
    if (payload.ByteSizeLong() > maximum_media_bytes || !payload.SerializeToString(&data))
        throw std::length_error("prepared media exceeds the size limit");
}

} // namespace

MediaService::MediaService(std::function<std::shared_ptr<Runtime>()> acquire, Authorize authorize)
    : acquire_(std::move(acquire)), authorize_(std::move(authorize)) {}

bool Runtime::store_media(PreparedMedia media) {
    std::lock_guard lock(media_mutex_);
    for (const auto& entry : media_)
        if (entry->handle == media.handle)
            return entry->mime_type == media.mime_type && entry->data == media.data;
    // Active requests retain their shared blobs across FIFO eviction.
    while (!media_.empty() && (media_.size() >= 256 || media_bytes_ > maximum_media_bytes - media.data.size())) {
        media_bytes_ -= media_.front()->data.size();
        media_.pop_front();
    }
    media_.push_back(std::make_shared<const PreparedMedia>(std::move(media)));
    media_bytes_ += media_.back()->data.size();
    return true;
}

std::shared_ptr<const PreparedMedia> Runtime::find_media(std::string_view handle) const {
    std::lock_guard lock(media_mutex_);
    for (const auto& entry : media_)
        if (entry->handle == handle)
            return entry;
    return {};
}

void MediaService::attach_media(const google::protobuf::RepeatedPtrField<MediaAttachment>& attachments,
                                engine::EngineRequest& work, const Runtime& runtime,
                                const engine::EngineInfo& info) const {
    if (!work.decision && !work.input.chat)
        throw std::invalid_argument("media attachments require chat input");
    if (!work.decision && !work.input.sampling.enable_vision)
        throw std::invalid_argument("vision is disabled for this request");
    const auto& capabilities = work.decision ? info.decision_capabilities : info.capabilities;
    if ((!work.decision && !info.multimodal) ||
        (!capabilities.image_input && !capabilities.video_input && !capabilities.audio_input))
        throw std::invalid_argument("the loaded model has no native media runtime");

    MfqMultimodalInput media;
    bool decoded = false;
    std::vector<std::string> attachment_hashes;
    attachment_hashes.reserve(attachments.size());
    for (const auto& attachment : attachments) {
        std::string_view payload;
        std::shared_ptr<const PreparedMedia> prepared;
        if (attachment.has_inline_bytes()) {
            payload = attachment.inline_bytes();
            if (payload.empty())
                throw std::invalid_argument("inline media payload must be non-empty");
        } else if (attachment.has_prepared_media_handle()) {
            if (attachment.prepared_media_handle().empty())
                throw std::invalid_argument("prepared_media_handle must be non-empty");
            prepared = runtime.find_media(attachment.prepared_media_handle());
            if (!prepared)
                throw std::invalid_argument("prepared media handle is unknown or expired");
            if (!attachment.mime_type().empty() && attachment.mime_type() != prepared->mime_type)
                throw std::invalid_argument("media mime_type disagrees with the prepared media handle");
            payload = prepared->data;
            if (payload.empty())
                throw std::invalid_argument("prepared media payload must be non-empty");
        } else if (attachment.has_cached_video_hash()) {
            const auto& hash = attachment.cached_video_hash();
            if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw std::invalid_argument("cached_video_hash must be a lowercase SHA-256 hash");
            attachment_hashes.push_back(hash);
            continue;
        } else {
            throw std::invalid_argument("media attachment payload is required");
        }

        auto decoded_media = decode_media_payload(payload);
        if (!decoded) {
            media = std::move(decoded_media);
            decoded = true;
        } else {
            merge_media(media, std::move(decoded_media));
        }
    }
    if (!decoded)
        throw std::invalid_argument("cached_video_hash requires an encoded grid-Vision payload");
    if (!attachment_hashes.empty()) {
        if (media.processor != MfqMultimodalProcessor::grid_vision)
            throw std::invalid_argument("cached_video_hash is only valid for grid-Vision media");
        const auto video_count = media.video_grid.size() / 3;
        if (attachment_hashes.size() != video_count)
            throw std::invalid_argument("cached_video_hash count does not match video grids");
        if (!media.cached_video_hashes.empty() && media.cached_video_hashes != attachment_hashes)
            throw std::invalid_argument("cached_video_hash disagrees with the encoded media payload");
        media.cached_video_hashes = std::move(attachment_hashes);
    }

    const bool has_audio = !media.audio_features.empty();
    const bool has_video = media.processor == MfqMultimodalProcessor::grid_vision && !media.video_grid.empty();
    const bool has_image = media.processor == MfqMultimodalProcessor::grid_vision ? !media.image_grid.empty()
                                                                                  : !media.pixel_values.empty();
    if (has_audio && !capabilities.audio_input)
        throw std::invalid_argument("the loaded model does not support audio input");
    if (has_video && !capabilities.video_input)
        throw std::invalid_argument("the loaded model does not support video input");
    if (has_image && !capabilities.image_input)
        throw std::invalid_argument("the loaded model does not support image input");
    if (has_video && (has_image || media.video_grid.size() > 3) && !capabilities.interleaved_vision)
        throw std::invalid_argument("the loaded model does not support multiple visual inputs with video");
    work.input.media = std::move(media);
}

grpc::Status MediaService::PrepareMedia(grpc::ServerContext* context, grpc::ServerReader<PrepareMediaChunk>* reader,
                                        PrepareMediaResponse* response) {
    if (auto result = authorize_(*context); !result.ok())
        return result;
    auto runtime = acquire_();
    if (!runtime)
        return unavailable();

    PrepareMediaChunk chunk;
    if (!reader->Read(&chunk))
        return context->IsCancelled() ? grpc::Status::CANCELLED
                                      : status(grpc::StatusCode::INVALID_ARGUMENT, "empty media stream");
    if (auto result = check_instance(*runtime, chunk.instance_id()); !result.ok())
        return result;
    const auto instance_id = chunk.instance_id();
    auto mime_type = chunk.mime_type();
    const auto input = std::unique_ptr<MediaInput>(chunk.release_input());
    if ((!input && mime_type.empty()) || mime_type.size() > 255 || mime_type.find('\0') != std::string::npos)
        return status(grpc::StatusCode::INVALID_ARGUMENT, "invalid media MIME type");
    std::string data = std::move(*chunk.mutable_data());
    try {
        while (reader->Read(&chunk)) {
            if (context->IsCancelled())
                return grpc::Status::CANCELLED;
            if (chunk.has_input() || chunk.instance_id() != instance_id || chunk.mime_type() != mime_type)
                return status(grpc::StatusCode::INVALID_ARGUMENT, "inconsistent media stream");
            if (chunk.data().size() > maximum_media_bytes - data.size())
                return status(grpc::StatusCode::RESOURCE_EXHAUSTED, "media upload exceeds the size limit");
            data.append(chunk.data());
        }
        if (context->IsCancelled())
            return grpc::Status::CANCELLED;
        if (input) {
            prepare_input(*input, data, *response);
            if (input->plan_only())
                return grpc::Status::OK;
        }
    } catch (const std::bad_alloc&) {
        return status(grpc::StatusCode::RESOURCE_EXHAUSTED, "insufficient memory for media");
    } catch (const std::length_error& error) {
        return status(grpc::StatusCode::RESOURCE_EXHAUSTED, error.what());
    } catch (const std::exception& error) {
        return status(grpc::StatusCode::INVALID_ARGUMENT, error.what());
    }
    if (context->IsCancelled())
        return grpc::Status::CANCELLED;
    if (data.empty())
        return status(grpc::StatusCode::INVALID_ARGUMENT, "empty media payload");

    const auto handle = cache::block_hash_hex(cache::sha256(data.data(), data.size()));
    if (!runtime->store_media({handle, std::move(mime_type), std::move(data)}))
        return status(grpc::StatusCode::ALREADY_EXISTS, "media handle collides with a different payload");
    response->set_media_handle(handle);
    response->set_sha256(handle);
    return grpc::Status::OK;
}

grpc::Status MediaService::ComputeMel(grpc::ServerContext* context, const ComputeMelRequest* request,
                                      ComputeMelResponse* response) {
    if (auto result = authorize_(*context); !result.ok())
        return result;
    if (context->IsCancelled())
        return status(grpc::StatusCode::CANCELLED, "Mel request was cancelled");
    auto runtime = acquire_();
    if (!runtime)
        return unavailable();
    if (auto result = check_instance(*runtime, request->instance_id()); !result.ok())
        return result;
    if (request->sample_rate() != mel_sample_rate)
        return status(grpc::StatusCode::INVALID_ARGUMENT, "sample_rate must be 16000");
    try {
        const auto samples = decode_f32(request->pcm_f32(), 16000ULL * 600, "pcm_f32");
        const auto mel = media::mel(samples, !request->has_fixed_floor() || request->fixed_floor());
        response->set_frames(static_cast<std::int32_t>(mel.size() / mel_bins));
        response->set_bins(mel_bins);
        set_f32_bytes(response->mutable_mel_f32(), mel);
        return context->IsCancelled() ? status(grpc::StatusCode::CANCELLED, "Mel request was cancelled")
                                      : grpc::Status::OK;
    } catch (const std::invalid_argument& error) {
        return status(grpc::StatusCode::INVALID_ARGUMENT, error.what());
    } catch (const std::runtime_error& error) {
        return status(grpc::StatusCode::INVALID_ARGUMENT, error.what());
    } catch (const std::exception& error) {
        return status(grpc::StatusCode::FAILED_PRECONDITION, error.what());
    }
}

grpc::Status MediaService::Decide(grpc::ServerContext* context, const DecideRequest* request,
                                  DecideResponse* response) {
    if (auto result = authorize_(*context); !result.ok())
        return result;
    auto runtime = acquire_();
    if (!runtime)
        return unavailable();
    if (auto result = check_instance(*runtime, request->instance_id()); !result.ok())
        return result;
    if (request->reads().empty() || request->reads_size() > 64)
        return status(grpc::StatusCode::INVALID_ARGUMENT, "decisions require 1 to 64 reads");
    std::size_t request_bytes = request->cache_salt().size() + request->media_prompt().size();
    for (const auto& read : request->reads()) {
        if (read.labels_size() == 0 || read.labels_size() > 255 || read.labels_size() != read.option_texts_size() ||
            (read.type() != "choice" && read.type() != "noul" && read.type() != "score"))
            return status(grpc::StatusCode::INVALID_ARGUMENT, "decision read labels or type are invalid");
        request_bytes += read.prompt().size() + read.state().size() + read.instructions().size() + read.type().size();
        for (const auto& value : read.labels())
            request_bytes += value.size();
        for (const auto& value : read.option_texts())
            request_bytes += value.size();
    }
    if (request_bytes > 16ULL * 1024 * 1024)
        return status(grpc::StatusCode::RESOURCE_EXHAUSTED, "decision request exceeds the text limit");

    const auto& selected = request->target_paired_decision() ? runtime->decisions() : runtime->engine();
    const auto info = selected.info();
    if (!info.decisions && info.model_type != "lfm3_d1")
        return status(grpc::StatusCode::FAILED_PRECONDITION, "decision reads are unavailable for this worker");

    const bool d1 = info.model_type == "lfm3_d1" || info.capabilities.family == "lfm3_d1";
    try {
        engine::EngineRequest work;
        work.id = "decision-" + std::to_string(request_sequence.fetch_add(1, std::memory_order_relaxed));
        const auto request_id = work.id;
        work.input.chat = false;
        work.input.stream = true;
        work.decision = decision_text(*request, d1);
        if (request->media().empty() != request->media_prompt().empty())
            throw std::invalid_argument("decision media and placeholders must be supplied together");
        if (!request->media().empty()) {
            work.input.prompt = request->media_prompt();
            attach_media(request->media(), work, *runtime, info);
        }
        auto output = selected.submit(std::move(work));
        for (;;) {
            if (context->IsCancelled()) {
                try {
                    selected.cancel_async(request_id);
                } catch (...) {
                }
                return status(grpc::StatusCode::CANCELLED, "decision request was cancelled");
            }
            for (auto& event : output->wait_for(50ms)) {
                if (auto* read = std::get_if<engine::DecisionReadResult>(&event.data)) {
                    fill_decision_result(*read, response->add_results());
                } else if (std::holds_alternative<engine::Completed>(event.data)) {
                    if (response->results_size() != request->reads_size())
                        return status(grpc::StatusCode::FAILED_PRECONDITION, "decision response read count changed");
                    return context->IsCancelled()
                               ? status(grpc::StatusCode::CANCELLED, "decision request was cancelled")
                               : grpc::Status::OK;
                } else if (std::holds_alternative<engine::Cancelled>(event.data)) {
                    return status(grpc::StatusCode::CANCELLED, "decision request was cancelled");
                } else if (const auto* failure = std::get_if<engine::Failed>(&event.data)) {
                    return decision_status(*failure);
                }
            }
        }
    } catch (const std::invalid_argument& error) {
        return status(grpc::StatusCode::INVALID_ARGUMENT, error.what());
    } catch (const std::exception& error) {
        return status(grpc::StatusCode::FAILED_PRECONDITION, error.what());
    }
}

grpc::Status MediaService::Realtime(grpc::ServerContext* context,
                                    grpc::ServerReaderWriter<RealtimeServerEvent, RealtimeClientEvent>* stream) {
    if (auto result = authorize_(*context); !result.ok())
        return result;
    std::unique_lock<std::timed_mutex> realtime_lock(realtime_mutex_, std::defer_lock);
    while (!realtime_lock.try_lock_for(50ms)) {
        if (context->IsCancelled())
            return status(grpc::StatusCode::CANCELLED, "realtime request was cancelled");
    }
    auto runtime = acquire_();
    if (!runtime)
        return unavailable();
    const auto& engine = runtime->engine();
    if (!engine.info().duplex)
        return status(grpc::StatusCode::FAILED_PRECONDITION, "realtime duplex is unavailable for this worker");

    bool active = false;
    std::unordered_set<std::int64_t> control_tokens;
    const auto stop = [&] {
        if (!active)
            return;
        try {
            (void)engine.control(engine::StopDuplex{});
        } catch (...) {
        }
        active = false;
    };
    RealtimeClientEvent event;
    while (stream->Read(&event)) {
        if (context->IsCancelled()) {
            stop();
            return status(grpc::StatusCode::CANCELLED, "realtime request was cancelled");
        }
        try {
            if (event.event_case() == RealtimeClientEvent::kInit) {
                if (active)
                    throw std::invalid_argument("realtime session is already initialized");
                const auto& init = event.init();
                if (auto result = check_instance(*runtime, init.instance_id()); !result.ok()) {
                    return realtime_error(*context, *stream, result.error_code(), result.error_message());
                }
                auto parameters = duplex_init(init);
                if (init.has_system_prompt()) {
                    if (!parameters.system_prefix.empty() || !parameters.system_suffix.empty() ||
                        !parameters.special_ids.empty() || !parameters.forbidden_ids.empty())
                        throw std::invalid_argument("system_prompt cannot be combined with explicit token IDs");
                    engine.prepare_duplex_session(init.system_prompt(), parameters);
                }
                control_tokens.insert(parameters.special_ids.begin(), parameters.special_ids.end());
                (void)engine.control(std::move(parameters));
                active = true;
                RealtimeServerEvent ready;
                ready.set_ready(true);
                if (!stream->Write(ready)) {
                    stop();
                    return status(grpc::StatusCode::CANCELLED, "realtime response stream was closed");
                }
            } else if (event.event_case() == RealtimeClientEvent::kStep) {
                if (!active)
                    return realtime_error(*context, *stream, grpc::StatusCode::FAILED_PRECONDITION,
                                          "realtime session init must precede steps");
                auto input = duplex_step(event.step());
                if (event.step().has_text()) {
                    if (event.step().text().empty() || !input.text_tokens.empty())
                        throw std::invalid_argument("text must be non-empty and cannot be combined with text_tokens");
                    engine.prepare_duplex_step(event.step().text(), input);
                }
                if (input.text_tokens.empty() && !input.audio_frames)
                    throw std::invalid_argument("duplex input requires audio or text");
                const auto result = std::get<MfqDuplexStepResult>(engine.control(std::move(input)));
                if (context->IsCancelled()) {
                    stop();
                    return status(grpc::StatusCode::CANCELLED, "realtime request was cancelled");
                }
                RealtimeServerEvent reply;
                auto* step = reply.mutable_step();
                step->set_mode(result.is_listen ? "listen" : result.audio_tokens.empty() ? "text" : "speak");
                step->set_text_delta(engine.decode_tokens(result.generated_tokens, control_tokens));
                for (const auto token : result.audio_tokens)
                    step->add_audio_tokens(token);
                step->set_chunk_eos(result.tts_force_flush);
                step->set_turn_eos(result.end_of_turn);
                if (!stream->Write(reply)) {
                    stop();
                    return status(grpc::StatusCode::CANCELLED, "realtime response stream was closed");
                }
            } else {
                throw std::invalid_argument("realtime event must contain init or step");
            }
        } catch (const std::invalid_argument& error) {
            stop();
            return realtime_error(*context, *stream, grpc::StatusCode::INVALID_ARGUMENT, error.what());
        } catch (const std::exception& error) {
            stop();
            return realtime_error(*context, *stream, grpc::StatusCode::FAILED_PRECONDITION, error.what());
        }
        event.Clear();
    }
    stop();
    return context->IsCancelled() ? status(grpc::StatusCode::CANCELLED, "realtime request was cancelled")
                                  : grpc::Status::OK;
}

} // namespace tyloi::worker
