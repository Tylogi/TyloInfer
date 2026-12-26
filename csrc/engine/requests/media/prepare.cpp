#include "prepare.h"
#include "engine/io/path.h"
#include "engine/state/session/prefix_blocks.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace tyloi::media {
namespace fs = std::filesystem;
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
    // An odd GLM video repeats its last frame without duplicating the raw file.
    if (index && indices[index] == indices[index - 1])
        --index;
    std::ifstream stream(path, std::ios::binary);
    std::vector<uint8_t> raw(bytes);
    stream.seekg(index * bytes);
    require(bool(stream.read(reinterpret_cast<char*>(raw.data()), bytes)), "Truncated RGB frame");
    return {width, height, {raw.begin(), raw.end()}};
}

std::vector<float> Input::audio() const {
    auto n = fs::file_size(path);
    require(n && n % 4 == 0 && n <= 16000 * 600 * 4, "Invalid audio size");
    std::vector<float> samples(n / 4);
    std::ifstream stream(path, std::ios::binary);
    require(bool(stream.read(reinterpret_cast<char*>(samples.data()), n)), "Truncated audio");
    for (float x : samples)
        require(std::isfinite(x), "Non-finite audio");
    return samples;
}

Output::Output(const fs::path& path, const std::string& token) {
    require(token.size() == 64 && token.find_first_not_of("0123456789abcdef") == std::string::npos,
            "Invalid media token");
    require(fs::is_regular_file(fs::symlink_status(path)) && !fs::file_size(path) && fs::hard_link_count(path) == 1,
            "Expected a private empty media file");
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    char header[64]{};
    std::copy(tensor_file_magic.begin(), tensor_file_magic.end(), header);
    for (size_t i = 0; i < 32; ++i)
        header[tensor_file_magic.size() + i] = char(std::stoi(token.substr(2 * i, 2), nullptr, 16));
    file.write(header, 64);
    auto utf8 = path.u8string();
    tensors = {{"binary_file", {{"path", std::string(utf8.begin(), utf8.end())}, {"token", token}}}};
}

void Output::write(const std::string& name, std::vector<int64_t> shape, const char* dtype, const void* data,
                   size_t count, size_t item_size) {
    size_t expected = 1;
    for (auto dim : shape) {
        require(dim >= 0 && (!dim || expected <= (1ull << 31) / dim), "Invalid tensor dimensions");
        expected *= dim;
    }
    require(count == expected, "Media tensor size mismatch");
    auto pos = size_t(file.tellp()), bytes = count * item_size;
    const auto pad = (64 - pos % 64) % 64;
    require(pos + pad + bytes <= (2ull << 30), "Media tensors exceed 2 GiB");
    char padding[64]{};
    file.write(padding, pad);
    if (bytes)
        file.write(static_cast<const char*>(data), bytes);
    tensors[name] = {{"dtype", dtype}, {"shape", std::move(shape)}, {"data_offset", pos + pad}, {"data_length", bytes}};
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

void Output::record_video(const Input& input, std::span<const float> pixels) {
    if (!video_references)
        return;
    video_hashes.push_back(input.cached_hash.empty()
                               ? cache::block_hash_hex(cache::sha256(pixels.data(), pixels.size_bytes()))
                               : input.cached_hash);
}

void Output::finish() {
    tensors["binary_file"]["size"] = size_t(file.tellp());
    file.close();
}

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
        {"minicpm_mel", {.prepare = minicpm_mel, .audio = true}},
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

Json plan(const Json& request) {
    const auto& processor = processor_for(request.at("processor").get_ref<const std::string&>());
    const auto& inputs = request.at("inputs");
    require(inputs.is_array() && !inputs.empty() && inputs.size() <= 64, "Invalid media count");
    for (const auto& text : request.at("texts")) {
        const auto& value = text.get_ref<const std::string&>();
        for (const auto marker : processor.reserved)
            require(value.find(marker) == std::string::npos, "Media placeholder tokens cannot be supplied as text");
    }
    Json result = {{"separator", processor.separator}};
    const auto index = request.find("video_index");
    const bool validate_only = request.value("validate_only", false);
    if (index != request.end()) {
        require(index->is_number_integer() && index->get<uint64_t>() < inputs.size(), "Invalid video index");
        require(inputs[index->get<size_t>()].at("type") == "video_url", "video_index must point to a video input");
    }
    for (size_t input_index = 0; input_index < inputs.size(); ++input_index) {
        const auto& item = inputs[input_index];
        const auto type = item.at("type").get<std::string>();
        validate(processor, type, inputs.size());
        require(item.at("role") != "system" || processor.system_image, "Unsupported system media");
        if (type != "video_url")
            continue;
        require(item.at("role") == "user", "Video requires a user message");
        if (validate_only)
            continue;
        if (index != request.end() && input_index != index->get<size_t>())
            continue;
        require(!result.contains("indices"), "Multiple videos require video_index");
        const double fps = request.at("fps");
        const auto times = request.at("times").get<std::vector<double>>();
        require(std::isfinite(fps) && fps > 0 && !times.empty() && times.size() <= INT32_MAX &&
                    std::all_of(times.begin(), times.end(), [](double t) { return std::isfinite(t); }),
                "Invalid video timestamps");
        result["indices"] = processor.frames(times, fps);
    }
    return result;
}

Json prepare(const Json& request) {
    auto dir = fs::canonical(path_from_utf8(request.at("directory").get<std::string>()));
    require(dir.filename().string().starts_with("tylo-media-") &&
                dir.parent_path() == fs::canonical(fs::temp_directory_path()),
            "Invalid media directory");
    const auto& processor = processor_for(request.at("processor").get_ref<const std::string&>());
    std::vector<Input> inputs;
    std::vector<std::string> video_refs;
    for (const auto& item : request.at("inputs")) {
        auto path = dir / (std::to_string(inputs.size()) + ".raw");
        require(inputs.size() < 64, "Invalid media count");
        Input input{item.at("type").get<std::string>(), path};
        if (item.contains("cached_hash")) {
            input.cached_hash = item.at("cached_hash").get<std::string>();
            require(processor.video_references && input.type == "video_url" && input.cached_hash.size() == 64 &&
                        input.cached_hash.find_first_not_of("0123456789abcdef") == std::string::npos,
                    "Invalid cached video digest");
        } else {
            require(fs::is_regular_file(fs::symlink_status(path)), "Invalid media input");
        }
        if (input.type == "video_url")
            video_refs.push_back(input.cached_hash);
        if (input.type == "input_audio") {
            input.fixed_floor = item.value("fixed_floor", false);
        } else {
            input.width = item.at("width");
            input.height = item.at("height");
            pixels(input.width, input.height);
            input.fps = item.value("fps", 1.);
            input.duration = item.value("duration", 0.);
            input.indices = item.value("indices", std::vector<int>{0});
            input.timestamps = item.value("timestamps", std::vector<double>{0});
            require(input.indices.size() && input.indices.size() <= 2048 &&
                        input.timestamps.size() == input.indices.size() && std::isfinite(input.fps) && input.fps > 0,
                    "Invalid frame metadata");
            if (!input.cached_hash.empty()) {
                require(input.indices.front() >= 0 &&
                            std::adjacent_find(input.indices.begin(), input.indices.end(), std::greater_equal<int>()) ==
                                input.indices.end(),
                        "Invalid cached video frame indices");
            }
        }
        inputs.push_back(std::move(input));
    }
    require(!inputs.empty(), "Missing media input");
    Output out(dir / "mfq-multimodal-input.bin", request.at("token").get<std::string>());
    out.video_references = processor.video_references;
    for (const auto& input : inputs)
        validate(processor, input.type, inputs.size());
    processor.prepare(inputs, out);
    out.finish();
    require(out.placeholders.size() == inputs.size(), "Incorrect media placeholder count");
    if (std::any_of(video_refs.begin(), video_refs.end(), [](const auto& hash) { return !hash.empty(); }))
        out.tensors["cached_video_hashes"] = std::move(video_refs);
    Json result = {{"media", std::move(out.tensors)}, {"placeholders", std::move(out.placeholders)}};
    if (!out.video_hashes.empty())
        result["video_hashes"] = std::move(out.video_hashes);
    return result;
}
} // namespace tyloi::media
