#include "prepare.h"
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
    require(n && n % sizeof(float) == 0 && n <= max_audio_samples * sizeof(float), "Invalid audio size");
    std::vector<float> samples(n / sizeof(float));
    std::memcpy(samples.data(), data.data(), n);
    for (float x : samples)
        require(std::isfinite(x), "Non-finite audio");
    return samples;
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
    if (bytes > max_payload_bytes - total_bytes)
        throw std::length_error("Media tensors exceed 1 GiB");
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
struct Processor {
    std::function<void(const std::vector<Input>&, Output&)> prepare;
    VideoSampling sampling = VideoSampling::none;
    const char* separator = "";
    std::vector<std::string_view> reserved;
    bool audio = false;
    bool system_image = true;
    bool interleaved_vision = false;
};

const Processor& processor_for(const std::string& name) {
    static const std::vector<std::string_view> qwen = {"<|vision_start|>", "<|image_pad|>", "<|video_pad|>",
                                                       "<|vision_end|>"};
    static const std::map<std::string, Processor> processors = {
        {"qwen_image", {.prepare = qwen_grid, .reserved = qwen}},
        {"qwen_grid",
         {.prepare = qwen_grid,
          .sampling = VideoSampling::qwen,
          .reserved = qwen,
          .system_image = false,
          .interleaved_vision = true}},
        {"d3",
         {.prepare = d3_grid,
          .sampling = VideoSampling::d3,
          .reserved = qwen,
          .system_image = false,
          .interleaved_vision = true}},
        {"d1",
         {.prepare = d1_grid,
          .sampling = VideoSampling::qwen,
          .reserved = {"<|vision_start|>", "<|image|>", "<|video|>", "<|vision_end|>"},
          .system_image = false,
          .interleaved_vision = true}},
        {"minicpm",
         {.prepare = minicpm,
          .sampling = VideoSampling::minicpm,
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
                (type == "video_url" && processor.sampling != VideoSampling::none &&
                 (count == 1 || processor.interleaved_vision)),
            "Unsupported media for this model");
}
} // namespace

EncodedOutput prepare_encoded(const EncodedRequest& request, const DecodeControl& control) {
    control.check();
    const auto& processor = processor_for(request.processor);
    require(!request.inputs.empty() && request.inputs.size() <= 64, "Invalid media count");
    for (const auto& value : request.texts) {
        for (const auto marker : processor.reserved)
            require(value.find(marker) == std::string::npos, "Media placeholder tokens cannot be supplied as text");
    }
    for (const auto& item : request.inputs) {
        validate(processor, item.type, request.inputs.size());
        require(item.role != "system" || processor.system_image, "Unsupported system media");
        if (item.type == "video_url")
            require(item.role == "user", "Video requires a user message");
    }

    std::vector<Input> inputs;
    inputs.reserve(request.inputs.size());
    std::size_t remaining = max_decoded_bytes;
    for (const auto& item : request.inputs) {
        inputs.push_back(decode_encoded(item, remaining, control, processor.sampling));
        remaining -= inputs.back().data.size();
    }

    control.check();
    EncodedOutput result{processor.separator, {}};
    processor.prepare(inputs, result.output);
    control.check();
    require(result.output.placeholders.size() == inputs.size(), "Incorrect media placeholder count");
    return result;
}
} // namespace tyloi::media
