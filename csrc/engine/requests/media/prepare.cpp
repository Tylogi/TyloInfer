#include "prepare.h"
#include "engine/io/sha256.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace tyloi::media {

namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
size_t pixels(int w, int h) {
    require(w > 0 && h > 0 && w <= 32768 && h <= 32768 && int64_t(w) * h <= 33554432, "Invalid image dimensions");
    return size_t(w) * h * 3;
}

template <typename T> Image resample(const Image& src, int extent, bool horizontal, Resize mode) {
    constexpr bool quantize = std::is_same_v<T, double>;
    const int length = horizontal ? src.width : src.height;
    const int lines = horizontal ? src.height : src.width;
    Image dst{horizontal ? extent : lines, horizontal ? lines : extent, {}};
    dst.rgb.resize(pixels(dst.width, dst.height));
    const T scale = T(length) / extent, radius = std::max(T(1), scale);
    std::vector<T> weights;
    const auto kernel = [&](int i) {
        T center = (i + T(.5)) * scale - T(.5);
        int first = std::max(0, int(std::ceil(center - 2 * radius)));
        int last = std::min(length - 1, int(std::floor(center + 2 * radius)));
        weights.clear();
        T total = 0;
        for (int j = first; j <= last; ++j) {
            T x = std::abs(j - center) / radius;
            T w = x < 1 ? ((1.5f * x - 2.5f) * x * x + 1) : -.5f * (((x - 5) * x + 8) * x - 4);
            weights.push_back(w);
            total += w;
        }
        for (auto& w : weights)
            w /= total;
        return first;
    };
    // PIL uses 22 fractional bits. ATen chooses the largest scale fitting int16 per axis.
    int precision = 22;
    if (mode == Resize::tensor_uint8) {
        T largest = 0;
        for (int i = 0; i < extent; ++i) {
            kernel(i);
            largest = std::max(largest, *std::max_element(weights.begin(), weights.end()));
        }
        while (precision > 0 && std::round(largest * (1 << precision)) >= 32768)
            --precision;
    }
    for (int i = 0; i < extent; ++i) {
        const int first = kernel(i);
        const int last = first + int(weights.size()) - 1;
        if constexpr (quantize) {
            const auto unit = 1 << precision;
            for (auto& w : weights)
                w = std::round(w * unit) / unit;
        }
        for (int line = 0; line < lines; ++line) {
            T sums[3]{};
            for (int j = first; j <= last; ++j) {
                auto index = horizontal ? line * length + j : j * lines + line;
                for (int c = 0; c < 3; ++c)
                    sums[c] += weights[j - first] * src.rgb[3 * index + c];
            }
            auto index = horizontal ? line * extent + i : i * lines + line;
            for (int c = 0; c < 3; ++c)
                dst.rgb[3 * index + c] = quantize ? std::clamp(std::round(sums[c]), T(0), T(255)) : sums[c];
        }
    }
    return dst;
}
} // namespace

Image resize(const Image& src, int w, int h, Resize mode) {
    require(src.rgb.size() == pixels(src.width, src.height), "Invalid RGB image");
    if (src.width == w && src.height == h)
        return src;
    if (mode != Resize::tensor_float) {
        if (src.width == w)
            return resample<double>(src, h, false, mode);
        if (src.height == h)
            return resample<double>(src, w, true, mode);
        return resample<double>(resample<double>(src, w, true, mode), h, false, mode);
    }
    if (src.width == w)
        return resample<float>(src, h, false, mode);
    if (src.height == h)
        return resample<float>(src, w, true, mode);
    return resample<float>(resample<float>(src, h, false, mode), w, true, mode);
}

Image Input::frame(size_t index) const {
    const size_t bytes = pixels(width, height);
    require(index < indices.size(), "Invalid frame index");
    require(index < data.size() / bytes, "Truncated RGB frame");
    const auto* first = reinterpret_cast<const uint8_t*>(data.data()) + index * bytes;
    return {width, height, {first, first + bytes}};
}

std::vector<float> Input::audio() const {
    const auto n = data.size();
    require(n && n % 4 == 0 && n <= 16000 * 600 * 4, "Invalid audio size");
    std::vector<float> samples(n / 4);
    std::memcpy(samples.data(), data.data(), n);
    for (float x : samples)
        require(std::isfinite(x), "Non-finite audio");
    return samples;
}

void Output::record_video(const Input& input, std::span<const float> pixels) {
    if (video_references)
        video_hashes.push_back(input.cached_hash
                                   ? *input.cached_hash
                                   : tyloi::sha256_hex(tyloi::sha256(pixels.data(), pixels.size_bytes())));
}

void Output::write(const std::string& name, std::vector<int64_t> shape, const char* dtype, const void* data,
                   size_t count, size_t item_size) {
    size_t expected = 1;
    for (auto dim : shape) {
        require(dim >= 0 && (!dim || expected <= (1ull << 31) / dim), "Invalid tensor dimensions");
        expected *= dim;
    }
    require(count == expected, "Media tensor size mismatch");
    const size_t bytes = count * item_size;
    require(bytes <= (1ull << 30) - total_bytes, "Media tensors exceed 1 GiB");
    total_bytes += bytes;
    auto& tensor = tensors[name];
    tensor.dtype = dtype;
    tensor.shape = std::move(shape);
    if (bytes)
        tensor.data.assign(static_cast<const char*>(data), bytes);
}

#define ADD_TENSOR(T, name)                                                                                            \
    void Output::add(const std::string& key, std::vector<int64_t> shape, const std::vector<T>& data) {                 \
        write(key, std::move(shape), name, data.data(), data.size(), sizeof(T));                                       \
    }
ADD_TENSOR(float, "float32")
ADD_TENSOR(int32_t, "int32")
ADD_TENSOR(int64_t, "int64")
ADD_TENSOR(uint8_t, "uint8")
#undef ADD_TENSOR

namespace {
const Processor& processor_for(const std::string& name) {
    static const std::vector<std::string_view> qwen = {"<|vision_start|>", "<|image_pad|>", "<|video_pad|>",
                                                       "<|vision_end|>"};
    static const std::map<std::string, Processor> processors = {
        {"qwen_image", {.prepare = qwen_grid, .reserved = qwen}},
        {"qwen_grid",
         {.prepare = qwen_grid,
          .frames = qwen_frames,
          .reserved = qwen,
          .system_image = false,
          .interleaved_vision = true,
          .video_references = true}},
        {"d3",
         {.prepare = d3_grid,
          .frames = d3_frames,
          .reserved = qwen,
          .system_image = false,
          .interleaved_vision = true}},
        {"d1",
         {.prepare = d1_grid,
          .frames = qwen_frames,
          .reserved = {"<|vision_start|>", "<|image|>", "<|video|>", "<|vision_end|>"},
          .system_image = false,
          .interleaved_vision = true}},
        {"minicpm",
         {.prepare = minicpm,
          .frames = minicpm_frames,
          .separator = "\n",
          .reserved = {"<image_id>", "</image_id>", "<image>", "</image>", "<slice>", "</slice>", "<audio>", "</audio>",
                       "<|audio_start|>", "<|audio_end|>"},
          .audio = true}},
        {"deepseek_v4",
         {.prepare = [](const auto& in, auto& out) { deepseek(false, in, out); },
          .separator = "\n\n",
          .reserved = {"<｜deepseek_image｜>"}}},
        {"deepseek_v41",
         {.prepare = [](const auto& in, auto& out) { deepseek(true, in, out); },
          .separator = "\n\n",
          .reserved = {"<｜deepseek_image｜>"}}},
        {"glm_grid",
         {.prepare = glm_grid,
          .reserved = {"<|image|>", "<|video|>", "<|begin_of_image|>", "<|end_of_image|>", "<|begin_of_video|>",
                       "<|end_of_video|>"}}},
        {"radio", {.prepare = radio, .reserved = {"<img>", "</img>", "<image>"}}},
    };
    const auto it = processors.find(name);
    require(it != processors.end(), "Unknown media processor");
    return it->second;
}

void validate(const Processor& processor, const std::string& type, size_t count) {
    require(type == "image_url" || (type == "input_audio" && processor.audio) ||
                (type == "video_url" && processor.frames && (count == 1 || processor.interleaved_vision)),
            "Unsupported media for this model");
}
} // namespace

PlanResult plan(const PlanRequest& request) {
    const auto& processor = processor_for(request.processor);
    require(!request.inputs.empty() && request.inputs.size() <= 64, "Invalid media count");
    for (const auto& value : request.texts) {
        for (const auto marker : processor.reserved)
            require(value.find(marker) == std::string::npos, "Media placeholder tokens cannot be supplied as text");
    }
    PlanResult result{processor.separator, std::nullopt};
    if (request.video_index) {
        require(*request.video_index < request.inputs.size(), "Invalid video index");
        require(request.inputs[*request.video_index].type == "video_url", "video_index must point to a video input");
    }
    for (size_t input_index = 0; input_index < request.inputs.size(); ++input_index) {
        const auto& item = request.inputs[input_index];
        validate(processor, item.type, request.inputs.size());
        require(item.role != "system" || processor.system_image, "Unsupported system media");
        if (item.type != "video_url")
            continue;
        require(item.role == "user", "Video requires a user message");
        if (request.validate_only)
            continue;
        if (request.video_index && input_index != *request.video_index)
            continue;
        require(!result.indices, "Multiple videos require video_index");
        const double fps = request.fps;
        const auto& times = request.times;
        require(std::isfinite(fps) && fps > 0 && !times.empty() && times.size() <= INT32_MAX &&
                    std::all_of(times.begin(), times.end(), [](double t) { return std::isfinite(t); }),
                "Invalid video timestamps");
        result.indices = processor.frames(times, fps);
    }
    return result;
}

Output prepare(const PrepareRequest& request) {
    const auto& processor = processor_for(request.processor);
    const auto& inputs = request.inputs;
    require(!inputs.empty() && inputs.size() <= 64, "Invalid media count");
    Output out;
    out.video_references = processor.video_references;
    for (const auto& input : inputs) {
        validate(processor, input.type, inputs.size());
        if (input.cached_hash) {
            require(processor.video_references && input.type == "video_url" && input.data.empty() &&
                        input.cached_hash->size() == 64 &&
                        input.cached_hash->find_first_not_of("0123456789abcdef") == std::string::npos,
                    "Invalid cached video digest");
        }
        if (input.type == "video_url")
            out.cached_video_hashes.push_back(input.cached_hash.value_or(""));
        if (input.type != "input_audio") {
            const size_t bytes = pixels(input.width, input.height);
            const size_t frames = input.indices.size();
            require(frames && frames <= 2048 && (input.type == "video_url" || frames == 1) &&
                        input.timestamps.size() == frames && std::isfinite(input.fps) && input.fps > 0 &&
                        std::isfinite(input.duration) && input.duration >= 0 &&
                        std::all_of(input.timestamps.begin(), input.timestamps.end(),
                                    [](double t) { return std::isfinite(t) && t >= 0; }),
                    "Invalid frame metadata");
            require(input.indices.front() >= 0 && std::adjacent_find(input.indices.begin(), input.indices.end(),
                                                                     std::greater_equal<int>()) == input.indices.end(),
                    "Invalid frame indices");
            require(input.cached_hash || input.data.size() == bytes * frames, "Incorrect RGB byte count");
        }
    }
    processor.prepare(inputs, out);
    require(out.placeholders.size() == inputs.size(), "Incorrect media placeholder count");
    if (std::none_of(out.cached_video_hashes.begin(), out.cached_video_hashes.end(),
                     [](const auto& hash) { return !hash.empty(); }))
        out.cached_video_hashes.clear();
    return out;
}
} // namespace tyloi::media
