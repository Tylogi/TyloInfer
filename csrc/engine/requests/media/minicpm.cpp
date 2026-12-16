#include "prepare.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::media {
namespace {

constexpr int kPatch = 14, kScale = 448, kUnknowns = 64;
constexpr int kMaxImageSlices = 9;
constexpr size_t kAudioChunkSamples = size_t(30) * 16000, kMinAudioSamples = 1600;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

// Python round() is banker's rounding; nearbyint matches under the default mode.
int ensure_divide(double length, int divisor) {
    return std::max(int(std::nearbyint(length / divisor)) * divisor, divisor);
}

std::pair<int, int> best_resize(double width, double height, bool allow_upscale) {
    require(width > 0 && height > 0, "image dimensions must be positive");
    if (width * height > double(kScale) * kScale || allow_upscale) {
        const double ratio = width / height;
        height = int(kScale / std::sqrt(ratio)); // Python int() truncates.
        width = int(height * ratio);
    }
    return {ensure_divide(width, kPatch), ensure_divide(height, kPatch)};
}

// (columns, rows) grid whose aspect is closest to the image, or none.
std::optional<std::pair<int, int>> sliced_grid(int width, int height, int max_slices) {
    const double ratio = double(width) * height / (double(kScale) * kScale);
    const int multiple = std::min(int(std::ceil(ratio)), max_slices);
    if (multiple <= 1)
        return std::nullopt;
    std::vector<std::pair<int, int>> candidates;
    for (int count : {multiple - 1, multiple, multiple + 1}) {
        if (count == 1 || count > max_slices)
            continue;
        for (int columns = 1; columns <= count; ++columns)
            if (count % columns == 0)
                candidates.push_back({columns, count / columns});
    }
    if (candidates.empty())
        return std::nullopt;
    const double log_ratio = std::log(double(width) / height);
    auto best = candidates.begin();
    double best_error = -1;
    for (auto it = candidates.begin(); it != candidates.end(); ++it) {
        const double error = std::abs(log_ratio - std::log(double(it->first) / it->second));
        if (best_error < 0 || error < best_error) {
            best = it;
            best_error = error;
        }
    }
    return *best;
}

std::pair<int, int> refine_size(int width, int height, int columns, int rows) {
    const int refined_width = ensure_divide(width, columns);
    const int refined_height = ensure_divide(height, rows);
    const auto tile = best_resize(refined_width / double(columns), refined_height / double(rows), true);
    return {tile.first * columns, tile.second * rows};
}

Image crop(const Image& image, int left, int top, int width, int height) {
    Image out{width, height, {}};
    out.rgb.resize(size_t(width) * height * 3);
    for (int y = 0; y < height; ++y)
        std::copy_n(image.rgb.begin() + 3 * (size_t(top + y) * image.width + left), 3 * size_t(width),
                    out.rgb.begin() + 3 * size_t(y) * width);
    return out;
}

// Normalized CHW plane: (v/255 - 0.5) / 0.5.
std::vector<float> normalize(const Image& image) {
    require(image.rgb.size() == size_t(image.width) * image.height * 3, "Invalid RGB image");
    std::vector<float> out(image.rgb.size());
    const size_t plane = image.rgb.size() / 3;
    for (size_t i = 0; i < plane; ++i)
        for (size_t c = 0; c < 3; ++c)
            out[c * plane + i] = (image.rgb[3 * i + c] / 255.f - .5f) / .5f;
    return out;
}

std::string unknowns(int count = kUnknowns) {
    std::string text;
    for (int i = 0; i < count; ++i)
        text += "<unk>";
    return text;
}

std::string image_placeholder(int index, const std::optional<std::pair<int, int>>& grid) {
    std::string result =
        "<image_id>" + std::to_string(index) + "</image_id><image>" + unknowns() + "</image>";
    if (!grid)
        return result;
    const auto [columns, rows] = *grid;
    std::string slice;
    slice.reserve(size_t(columns) * 13);
    for (int i = 0; i < columns; ++i)
        slice += "<slice>" + unknowns() + "</slice>";
    for (int r = 0; r < rows; ++r) {
        if (r)
            result += "\n";
        result += slice;
    }
    return result;
}

struct Patch {
    std::vector<float> plane; // normalized CHW
    int rows, columns;
};

} // namespace

std::vector<int> minicpm_frames(std::span<const double> times, double) {
    std::vector<int> result;
    double next = 0;
    for (size_t i = 0; i < times.size() && result.size() < 64; ++i) {
        if (times[i] < next) continue;
        result.push_back(int(i));
        next = times[i] + 1;
    }
    return result;
}

void minicpm_mel(const std::vector<Input>& inputs, Output& output) {
    require(inputs.size() == 1 && inputs.front().type == "input_audio", "Expected a single waveform");
    const auto& input = inputs.front();
    const auto features = mel(input.audio(), input.fixed_floor);
    output.add("features", {80, int64_t(features.size() / 80)}, features);
    output.tensors["processor"] = "minicpmo";
    output.placeholders.emplace_back();
}

void minicpm(const std::vector<Input>& inputs, Output& output) {
    std::vector<Patch> patches;
    std::vector<std::vector<float>> audio; // flat [80, frames] each
    int image_index = 0;
    for (const auto& input : inputs) {
        if (input.type == "input_audio") {
            auto waveform = input.audio();
            require(waveform.size() <= kMinAudioSamples + 60 * kAudioChunkSamples,
                    "audio input exceeds the size limit");
            if (waveform.size() < kMinAudioSamples)
                waveform.resize(kMinAudioSamples, 0.f);
            std::string placeholder;
            for (size_t start = 0; start < waveform.size(); start += kAudioChunkSamples) {
                const auto size = std::min(kAudioChunkSamples, waveform.size() - start);
                if (size < kMinAudioSamples)
                    waveform.resize(start + kMinAudioSamples, 0.f);
                auto features = mel(
                    std::span<const float>(waveform).subspan(start, std::max(kMinAudioSamples, size)), false);
                const auto frames = features.size() / 80;
                require(features.size() % 80 == 0 && frames >= 9 && frames <= 3000,
                        "processed audio tensor geometry is invalid");
                audio.push_back(std::move(features));
                if (!placeholder.empty())
                    placeholder += "\n";
                placeholder += "<|audio_start|>" + unknowns(int((frames + 1) / 2 / 5)) + "<|audio_end|>";
            }
            require(!audio.empty(), "audio input contains no chunks");
            output.placeholders.push_back(std::move(placeholder));
            continue;
        }
        const bool video = input.type == "video_url";
        require(video || input.type == "image_url", "Unsupported media type");
        const size_t count = video ? input.indices.size() : 1;
        require(count > 0, "video contains no frames");
        std::string placeholder;
        for (size_t i = 0; i < count; ++i) {
            auto image = input.frame(i);
            require(image.width == input.width && image.height == input.height,
                    "Frame size does not match metadata");
            std::optional<std::pair<int, int>> grid;
            std::vector<Image> slices;
            if (video) {
                const auto [w, h] = best_resize(input.width, input.height, true);
                slices.push_back(resize(image, w, h));
            } else {
                grid = sliced_grid(input.width, input.height, kMaxImageSlices);
                const auto [w, h] = best_resize(input.width, input.height, !grid);
                slices.push_back(resize(image, w, h));
                if (grid) {
                    const auto [columns, rows] = *grid;
                    const auto [rw, rh] = refine_size(input.width, input.height, columns, rows);
                    auto refined = resize(image, rw, rh);
                    const int tw = refined.width / columns, th = refined.height / rows;
                    for (int r = 0; r < rows; ++r)
                        for (int c = 0; c < columns; ++c)
                            slices.push_back(crop(refined, c * tw, r * th, tw, th));
                }
            }
            for (auto& slice : slices) {
                require(slice.width % kPatch == 0 && slice.height % kPatch == 0,
                        "processed image is not divisible by the patch size");
                require(patches.size() < 256, "Too many MiniCPM image slices");
                patches.push_back({normalize(slice), slice.height / kPatch, slice.width / kPatch});
            }
            if (!placeholder.empty())
                placeholder += "\n";
            placeholder += image_placeholder(image_index, video ? std::nullopt : grid);
            ++image_index;
        }
        output.placeholders.push_back(std::move(placeholder));
    }
    require(!patches.empty() || !audio.empty(), "multimodal request contains no processed media");

    if (!patches.empty()) {
        size_t max_length = 0, max_patches = 0;
        for (const auto& patch : patches) {
            max_length = std::max(max_length, size_t(patch.rows) * patch.columns * kPatch);
            max_patches = std::max(max_patches, size_t(patch.rows) * patch.columns);
        }
        require(patches.size() * 3 * kPatch * max_length <= (1u << 29), "MiniCPM tensor exceeds 2 GiB");
        std::vector<float> pixels(patches.size() * 3 * kPatch * max_length, 0.f);
        std::vector<uint8_t> mask(patches.size() * max_patches, 0);
        std::vector<int32_t> sizes(patches.size() * 2);
        for (size_t s = 0; s < patches.size(); ++s) {
            const auto& patch = patches[s];
            const int width = patch.columns * kPatch;
            const size_t plane = size_t(patch.rows) * kPatch * width;
            for (int c = 0; c < 3; ++c) {
                const float* channel = patch.plane.data() + c * plane;
                for (int r = 0; r < patch.rows; ++r)
                    for (int col = 0; col < patch.columns; ++col)
                        for (int py = 0; py < kPatch; ++py)
                            for (int px = 0; px < kPatch; ++px) {
                                const size_t t = size_t(r * patch.columns + col) * kPatch + px;
                                pixels[(s * 3 + c) * kPatch * max_length + size_t(py) * max_length + t] =
                                    channel[size_t(r * kPatch + py) * width + col * kPatch + px];
                            }
            }
            for (size_t p = 0; p < size_t(patch.rows) * patch.columns; ++p)
                mask[s * max_patches + p] = 1;
            sizes[2 * s] = patch.rows;
            sizes[2 * s + 1] = patch.columns;
        }
        output.add("pixel_values", {int64_t(patches.size()), 3, kPatch, int64_t(max_length)}, pixels);
        output.add("patch_mask", {int64_t(patches.size()), int64_t(max_patches)}, mask);
        output.add("target_sizes", {int64_t(patches.size()), 2}, sizes);
    }
    if (!audio.empty()) {
        size_t max_frames = 0;
        for (const auto& features : audio)
            max_frames = std::max(max_frames, features.size() / 80);
        std::vector<float> padded(audio.size() * 80 * max_frames, 0.f);
        std::vector<int64_t> lengths(audio.size());
        for (size_t a = 0; a < audio.size(); ++a) {
            const auto frames = audio[a].size() / 80;
            for (size_t c = 0; c < 80; ++c)
                std::copy_n(audio[a].begin() + c * frames, frames,
                            padded.begin() + (a * 80 + c) * max_frames);
            lengths[a] = int64_t(frames);
        }
        output.add("audio_features", {int64_t(audio.size()), 80, int64_t(max_frames)}, padded);
        output.add("audio_lengths", {int64_t(audio.size())}, lengths);
    }
    output.tensors["processor"] = "minicpmo";
}

} // namespace tyloi::media
