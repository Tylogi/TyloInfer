#include "prepare.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::media {
namespace {

constexpr int kMerge = 2, kTemporal = 2;
// Mirrors the 2 GiB cap enforced by Output::write.
constexpr size_t kMaxFloats = (2ull << 30) / sizeof(float) - 1024;

struct Family {
    int patch;
    float mean[3];
    float std[3];
};

constexpr Family kQwen{16, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}};
constexpr Family kGlm{14, {0.48145466f, 0.4578275f, 0.40821073f}, {0.26862954f, 0.26130258f, 0.27577711f}};

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

// Python round() is banker's rounding; nearbyint matches under the default mode.
double round_half_even(double value) { return std::nearbyint(value); }

std::string repeat(const char* token, int count) {
    require(count >= 0, "Negative token count");
    std::string out;
    out.reserve(size_t(count) * std::char_traits<char>::length(token));
    for (int i = 0; i < count; ++i)
        out += token;
    return out;
}

std::string seconds(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.1f", value);
    return buffer;
}

// Normalized CHW plane of one frame; padding elsewhere is normalized zero.
std::vector<float> normalize(const Image& image, const Family& family) {
    require(image.rgb.size() == size_t(image.width) * size_t(image.height) * 3, "Invalid RGB image");
    std::vector<float> out(image.rgb.size());
    const size_t plane = size_t(image.width) * size_t(image.height);
    for (int c = 0; c < 3; ++c)
        for (size_t i = 0; i < plane; ++i)
            out[c * plane + i] = (image.rgb[3 * i + c] / 255.0f - family.mean[c]) / family.std[c];
    return out;
}

// Zero-pads the bottom/right of a normalized CHW plane up to the target size.
std::vector<float> pad(const std::vector<float>& chw, int height, int width, int target_height,
                       int target_width, const Family& family) {
    if (height == target_height && width == target_width)
        return chw;
    std::vector<float> out(size_t(target_height) * target_width * 3);
    const size_t source_plane = size_t(height) * width;
    const size_t target_plane = size_t(target_height) * target_width;
    for (int c = 0; c < 3; ++c) {
        const float pad_value = (0.0f - family.mean[c]) / family.std[c];
        std::fill(out.begin() + c * target_plane, out.begin() + (c + 1) * target_plane, pad_value);
        for (int y = 0; y < height; ++y)
            std::copy_n(chw.begin() + c * source_plane + size_t(y) * width, width,
                        out.begin() + c * target_plane + size_t(y) * target_width);
    }
    return out;
}

// One merged-cell patch row laid out [channel][temporal][py][px]; the temporal
// planes alternate a and b (b == a broadcasts a single image across time).
void append_patch(std::vector<float>& rows, const std::vector<float>& a, const std::vector<float>& b,
                  const Family& family, int width, int cell_row, int cell_col, int sub_row, int sub_col) {
    const size_t plane = a.size() / 3;
    for (int c = 0; c < 3; ++c)
        for (int t = 0; t < kTemporal; ++t) {
            const auto& frame = t ? b : a;
            const float* base = frame.data() + c * plane +
                                size_t(cell_row * kMerge + sub_row) * family.patch * width +
                                size_t(cell_col * kMerge + sub_col) * family.patch;
            for (int py = 0; py < family.patch; ++py)
                for (int px = 0; px < family.patch; ++px)
                    rows.push_back(base[size_t(py) * width + px]);
        }
}

void patchify(std::vector<float>& rows, const std::vector<float>& a, const std::vector<float>& b,
              const Family& family, int grid_height, int grid_width) {
    require(grid_height % kMerge == 0 && grid_width % kMerge == 0,
            "Grid dimensions do not divide merge geometry");
    for (int ca = 0; ca < grid_height / kMerge; ++ca)
        for (int cb = 0; cb < grid_width / kMerge; ++cb)
            for (int mi = 0; mi < kMerge; ++mi)
                for (int mj = 0; mj < kMerge; ++mj)
                    append_patch(rows, a, b, family, grid_width * family.patch, ca, cb, mi, mj);
}

// Qwen smart_resize; frames == 1 for images, otherwise the video frame count.
std::pair<int, int> qwen_resize(int frames, int h, int w, bool video, long long max_pixels,
                                long long min_pixels) {
    const int factor = kQwen.patch * kMerge;
    require(h > 0 && w > 0 && std::max(h, w) <= 200.0 * std::min(h, w), "Qwen media dimensions are invalid");
    if (video)
        require(h >= factor && w >= factor, "Qwen video height and width must be at least one merged patch");
    int rh = int(round_half_even(h / double(factor))) * factor;
    int rw = int(round_half_even(w / double(factor))) * factor;
    const long long aligned = video ? int64_t((frames + 1) / 2) * 2 : 1;
    const long long budget = aligned * rh * rw;
    if (budget > max_pixels) {
        const double beta = std::sqrt(double(frames) * h * w / double(max_pixels));
        rh = std::max(factor, int(std::floor(h / beta / factor)) * factor);
        rw = std::max(factor, int(std::floor(w / beta / factor)) * factor);
    } else if (budget < min_pixels) {
        const double beta = std::sqrt(double(min_pixels) / (double(frames) * h * w));
        rh = int(std::ceil(h * beta / factor)) * factor;
        rw = int(std::ceil(w * beta / factor)) * factor;
    }
    require(rh > 0 && rw > 0, "Qwen resize produced invalid dimensions");
    return {rh, rw};
}

// GLM smart_resize; maximum_tokens == 0 selects the image budget.
std::pair<int, int> glm_resize(int frames, int h, int w, long long maximum_tokens) {
    const int factor = kGlm.patch * kMerge;
    const long long pixels_per_token = kTemporal * factor * factor;
    const long long min_pixels = 16 * pixels_per_token;
    const long long max_pixels = (maximum_tokens ? maximum_tokens : 8000) * pixels_per_token;
    const auto align = [factor](int value) { return int((value + factor - 1) / factor) * factor; };
    const int aligned_frames = std::max(kTemporal, int(round_half_even(frames / 2.0)) * 2);
    int aligned_height = align(h), aligned_width = align(w);
    long long budget = int64_t(aligned_frames) * aligned_height * aligned_width;
    if (budget < min_pixels) {
        const double scale = std::sqrt(double(min_pixels) / (double(frames) * h * w));
        aligned_height = align(std::max(1, int(std::ceil(h * scale))));
        aligned_width = align(std::max(1, int(std::ceil(w * scale))));
        budget = int64_t(aligned_frames) * aligned_height * aligned_width;
    }
    if (budget > max_pixels) {
        require(max_pixels >= int64_t(aligned_frames) * factor * factor,
                "GLM-5-Next image token budget is too small");
        int low = 1, high = h, best_height = factor, best_width = factor;
        while (low <= high) {
            const int content_height = (low + high) / 2;
            const int content_width = std::max(1, int(int64_t(w) * content_height / h));
            const int candidate_height = align(content_height);
            const int candidate_width = align(content_width);
            if (int64_t(aligned_frames) * candidate_height * candidate_width <= max_pixels) {
                best_height = candidate_height;
                best_width = candidate_width;
                low = content_height + 1;
            } else {
                high = content_height - 1;
            }
        }
        aligned_height = best_height;
        aligned_width = best_width;
    }
    return {aligned_height, aligned_width};
}

// GLM content region: fits the target with aspect preserved, downscaled only
// when the source already has at least the minimum token budget.
std::pair<int, int> glm_content(int frames, int h, int w, int target_height, int target_width) {
    const long long pixels_per_token = kTemporal * 28 * 28;
    double scale = std::min(double(target_height) / h, double(target_width) / w);
    if (int64_t(frames) * h * w >= pixels_per_token * 16)
        scale = std::min(1.0, scale);
    const int content_height = std::max(1, std::min(target_height, int(std::floor(h * scale))));
    const int content_width = std::max(1, std::min(target_width, int(std::floor(w * scale))));
    return {content_height, content_width};
}

// Resizes one frame to the family's target and returns its normalized plane.
std::vector<float> prepare_frame(const Image& image, const Family& family, bool glm, int content_height,
                                 int content_width, int target_height, int target_width, bool quantize = true) {
    auto resized = resize(image, content_width, content_height, quantize);
    auto normalized = normalize(resized, family);
    if (glm)
        return pad(normalized, content_height, content_width, target_height, target_width, family);
    return normalized;
}

} // namespace

std::vector<int> qwen4_frames(std::span<const double> times, double fps) {
    // SGLang smart_nframes followed by linspace(...).round(), including both endpoints.
    const int target = int(std::clamp(times.size() * 2.0 / fps, 4.0, 768.0));
    const int count = std::min(int(times.size()), target) / kTemporal * kTemporal;
    require(count >= kTemporal, "Qwen4 requires at least two video frames");
    std::vector<int> result(count);
    for (int i = 0; i < count; ++i)
        result[i] = int(round_half_even(double(i) * (times.size() - 1) / (count - 1)));
    return result;
}

void grid(const std::string& architecture, const std::vector<Input>& inputs, Output& output) {
    const bool glm = architecture == "glm5_next";
    require(glm || architecture == "qwen3_5" || architecture == "qwen4" || architecture == "qwen4_exp",
            "Unsupported grid architecture");
    const Family& family = glm ? kGlm : kQwen;
    const int columns = 3 * kTemporal * family.patch * family.patch;
    std::vector<float> pixels;
    std::vector<int32_t> grids, types, image_grids, video_grids;

    for (const auto& input : inputs) {
        require(input.type == "image_url" || input.type == "video_url",
                "Grid inputs must be images or videos");
        const int h = input.height, w = input.width;
        require(h > 0 && w > 0, "Invalid frame dimensions");
        const bool video = input.type == "video_url";
        const size_t count = video ? input.indices.size() : 1;
        require(count > 0, "Video contains no frames");
        if (video)
            for (double t : input.timestamps)
                require(std::isfinite(t) && t >= 0, "Invalid video timestamp");

        int target_height, target_width, content_height = 0, content_width = 0;
        if (glm) {
            std::tie(target_height, target_width) =
                glm_resize(video ? int(count) : kTemporal, h, w, video ? 240000 : 0);
            std::tie(content_height, content_width) =
                glm_content(video ? int(count) : kTemporal, h, w, target_height, target_width);
        } else if (video && architecture == "qwen4_exp") {
            // Qwen-VL budgets each temporal group in merged 32x32 patches.
            require(count >= 2 && count <= 768 && count % kTemporal == 0,
                    "Qwen4 video needs complete frame pairs");
            constexpr int area = kQwen.patch * kQwen.patch * kMerge * kMerge;
            const auto max_pixels = std::min<int64_t>(768 * area, 115200LL * area * kTemporal / count);
            std::tie(target_height, target_width) =
                qwen_resize(kTemporal, h, w, true, max_pixels * kTemporal, 128 * area * kTemporal);
            content_height = target_height;
            content_width = target_width;
        } else {
            std::tie(target_height, target_width) = video
                                                        ? qwen_resize(int(count), h, w, true, 25165824, 4096)
                                                        : qwen_resize(1, h, w, false, 16777216, 65536);
            content_height = target_height;
            content_width = target_width;
        }
        const int grid_height = target_height / family.patch;
        const int grid_width = target_width / family.patch;
        const size_t groups = video ? (count + 1) / 2 : 1;
        const size_t rows = groups * grid_height * grid_width;
        // Reject oversized payloads before decoding frames into memory.
        require(pixels.size() <= kMaxFloats && rows <= (kMaxFloats - pixels.size()) / columns,
                "Media tensors exceed 2 GiB");

        std::string placeholder;
        if (video) {
            std::vector<float> first;
            for (size_t i = 0; i < count; ++i) {
                auto image = input.frame(i);
                require(image.width == w && image.height == h, "Video changes dimensions between frames");
                auto normalized = prepare_frame(image, family, glm, content_height, content_width,
                                                target_height, target_width, architecture != "qwen4_exp");
                if (i % 2) {
                    patchify(pixels, first, normalized, family, grid_height, grid_width);
                } else {
                    first = std::move(normalized);
                }
            }
            if (count % 2)
                patchify(pixels, first, first, family, grid_height, grid_width);
            const int frame_tokens = grid_height * grid_width / (kMerge * kMerge);
            if (glm) {
                std::vector<double> stamps;
                for (size_t i = 0; i < count; i += kTemporal)
                    stamps.push_back(input.timestamps[i]);
                stamps.resize(groups); // Pads a trailing odd frame with the last stamp.
                placeholder = "<|begin_of_video|>";
                for (double t : stamps)
                    placeholder += "<|begin_of_image|>" + repeat("<|image|>", frame_tokens) +
                                   "<|end_of_image|>" + seconds(t) + " seconds";
                placeholder += "<|end_of_video|>";
            } else {
                std::vector<double> stamps = input.timestamps;
                if (stamps.size() % kTemporal)
                    stamps.push_back(stamps.back());
                require(stamps.size() / kTemporal == groups, "Video timestamps disagree with temporal grid");
                for (size_t g = 0; g < groups; ++g)
                    placeholder += "<" + seconds((stamps[2 * g] + stamps[2 * g + 1]) / 2) +
                                   " seconds><|vision_start|>" + repeat("<|video_pad|>", frame_tokens) +
                                   "<|vision_end|>";
            }
            for (int32_t value : {int32_t(groups), int32_t(grid_height), int32_t(grid_width)})
                grids.push_back(value);
            for (int32_t value : {int32_t(groups), int32_t(grid_height), int32_t(grid_width)})
                video_grids.push_back(value);
            types.push_back(2);
        } else {
            auto image = input.frame(0);
            require(image.width == w && image.height == h, "Frame size does not match metadata");
            auto normalized =
                prepare_frame(image, family, glm, content_height, content_width, target_height, target_width);
            patchify(pixels, normalized, normalized, family, grid_height, grid_width);
            const int merged = grid_height * grid_width / (kMerge * kMerge);
            placeholder = glm ? "<|begin_of_image|>" + repeat("<|image|>", merged) + "<|end_of_image|>"
                              : "<|vision_start|>" + repeat("<|image_pad|>", merged) + "<|vision_end|>";
            for (int32_t value : {int32_t(1), int32_t(grid_height), int32_t(grid_width)})
                grids.push_back(value);
            for (int32_t value : {int32_t(1), int32_t(grid_height), int32_t(grid_width)})
                image_grids.push_back(value);
            types.push_back(1);
        }
        output.placeholders.push_back(std::move(placeholder));
    }

    require(!pixels.empty() && pixels.size() <= kMaxFloats, "Media tensors exceed 2 GiB");
    const size_t rows = grids.size() / 3;
    output.add("pixel_values", {int64_t(pixels.size() / columns), int64_t(columns)}, pixels);
    output.add("vision_grid_thw", {int64_t(rows), 3}, grids);
    output.add("vision_types", {int64_t(rows)}, types);
    if (!image_grids.empty())
        output.add("image_grid_thw", {int64_t(image_grids.size() / 3), 3}, image_grids);
    if (!video_grids.empty())
        output.add("video_grid_thw", {int64_t(video_grids.size() / 3), 3}, video_grids);
    output.tensors["version"] = 3;
    output.tensors["processor"] = "grid_vision.v1";
}

} // namespace tyloi::media
