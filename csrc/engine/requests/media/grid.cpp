#include "prepare.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::media {
namespace {

constexpr int kMerge = 2, kTemporal = 2, kQwenPatch = 16, kGlmPatch = 14;
constexpr double kQwenVideoFps = 2.0;
constexpr size_t kQwenMinVideoFrames = 4, kQwenMaxVideoFrames = 768;
constexpr int64_t kQwenVideoMaxPixels = 25165824, kQwenVideoMinPixels = 4096;
constexpr size_t kD3MaxVideoFrames = 32, kD3MaxVideoTokens = 16384;
constexpr int64_t kD3VideoMaxPixels = 200704, kD3VideoMinPixels = 4096;
constexpr int64_t kVisionImageMaxPixels = 1638400, kVisionImageMinPixels = 65536;
// Mirrors the 2 GiB cap enforced by Output::write.
constexpr size_t kMaxFloats = (2ull << 30) / sizeof(float) - 1024;

struct Geometry {
    int height, width, content_height, content_width;
    Resize resize = Resize::pil;
};

struct Family {
    int patch;
    float mean[3];
    float std[3];
    Geometry (*geometry)(const Input&);
    std::string (*placeholder)(const Input&, int tokens);
    size_t max_video_tokens = 0;
};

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
std::vector<float> normalize(const Image& image, const Family& family, Resize mode) {
    require(image.rgb.size() == size_t(image.width) * size_t(image.height) * 3, "Invalid RGB image");
    std::vector<float> out(image.rgb.size());
    const size_t plane = size_t(image.width) * size_t(image.height);
    for (int c = 0; c < 3; ++c) {
        for (size_t i = 0; i < plane; ++i) {
            const auto pixel = image.rgb[3 * i + c];
            out[c * plane + i] = mode == Resize::tensor_uint8
                ? (pixel - 255.f * family.mean[c]) / (255.f * family.std[c])
                : (pixel / 255.f - family.mean[c]) / family.std[c];
        }
    }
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

// Smart resize with separate temporal counts for the budget and scale calculation.
std::pair<int, int> smart_resize(int h, int w, int64_t budget_frames, int64_t scale_frames,
                                 long long max_pixels, long long min_pixels) {
    const int factor = kQwenPatch * kMerge;
    require(budget_frames > 0 && scale_frames > 0 && h > 0 && w > 0, "Qwen media dimensions are invalid");
    if (budget_frames > 1 && (h < factor || w < factor)) {
        const auto scale = std::max(double(factor) / h, double(factor) / w);
        h = int(h * scale);
        w = int(w * scale);
    }
    require(std::max(h, w) <= 200.0 * std::min(h, w), "Qwen media dimensions are invalid");
    int rh = int(round_half_even(h / double(factor))) * factor;
    int rw = int(round_half_even(w / double(factor))) * factor;
    const long long budget = budget_frames * rh * rw;
    if (budget > max_pixels) {
        const double beta = std::sqrt(double(scale_frames) * h * w / double(max_pixels));
        rh = std::max(factor, int(std::floor(h / beta / factor)) * factor);
        rw = std::max(factor, int(std::floor(w / beta / factor)) * factor);
    } else if (budget < min_pixels) {
        const double beta = std::sqrt(double(min_pixels) / (double(scale_frames) * h * w));
        rh = int(std::ceil(h * beta / factor)) * factor;
        rw = int(std::ceil(w * beta / factor)) * factor;
    }
    require(rh > 0 && rw > 0, "Qwen resize produced invalid dimensions");
    return {rh, rw};
}

// GLM smart_resize; maximum_tokens == 0 selects the image budget.
std::pair<int, int> glm_resize(int frames, int h, int w, long long maximum_tokens) {
    const int factor = kGlmPatch * kMerge;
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

Geometry qwen_geometry(const Input& input) {
    const bool video = input.type == "video_url";
    const auto frames = input.indices.size();
    if (video)
        require(frames >= kTemporal && frames <= kQwenMaxVideoFrames, "Invalid Qwen video frame count");
    const auto budget_frames = video ? int64_t((frames + 1) / 2) * 2 : 1;
    const auto [h, w] = smart_resize(input.height, input.width, budget_frames, budget_frames,
                                     video ? kQwenVideoMaxPixels : 16777216,
                                     video ? kQwenVideoMinPixels : 65536);
    return {h, w, h, w, video ? Resize::tensor_uint8 : Resize::pil};
}

Geometry image_geometry(const Input& input, Resize mode) {
    const auto [h, w] = smart_resize(input.height, input.width, 1, 1,
                                     kVisionImageMaxPixels, kVisionImageMinPixels);
    return {h, w, h, w, mode};
}

Geometry d3_geometry(const Input& input) {
    if (input.type != "video_url") return image_geometry(input, Resize::pil);
    const auto frames = input.indices.size();
    require(frames > 0 && frames <= kD3MaxVideoFrames, "Invalid D3 video frame count");
    const auto budget_frames = int64_t((frames + 1) / 2) * 2;
    const auto [h, w] = smart_resize(input.height, input.width, budget_frames, budget_frames,
                                     kD3VideoMaxPixels * budget_frames, kD3VideoMinPixels);
    return {h, w, h, w, Resize::tensor_uint8};
}

Geometry d1_geometry(const Input& input) {
    if (input.type != "video_url") return image_geometry(input, Resize::tensor_uint8);
    const auto frames = input.indices.size();
    require(frames >= kTemporal && frames <= kQwenMaxVideoFrames, "Invalid D1 video frame count");
    const auto budget_frames = int64_t(round_half_even(frames / 2.0)) * 2;
    const auto [h, w] = smart_resize(input.height, input.width, budget_frames, int64_t(frames),
                                     kQwenVideoMaxPixels, kQwenVideoMinPixels);
    return {h, w, h, w, Resize::tensor_uint8};
}

Geometry glm_geometry(const Input& input) {
    const bool video = input.type == "video_url";
    const int frames = video ? int(input.indices.size()) : kTemporal;
    const auto [h, w] = glm_resize(frames, input.height, input.width, video ? 240000 : 0);
    const auto [ch, cw] = glm_content(frames, input.height, input.width, h, w);
    return {h, w, ch, cw};
}

std::string token_placeholder(const Input& input, int tokens, const char* image_token,
                              const char* video_token) {
    if (input.type == "image_url")
        return "<|vision_start|>" + repeat(image_token, tokens) + "<|vision_end|>";
    const auto& stamps = input.timestamps;
    const auto frame = std::string(" seconds><|vision_start|>") + repeat(video_token, tokens) + "<|vision_end|>";
    std::string prompt;
    for (size_t i = 0; i < stamps.size(); i += kTemporal) {
        const auto last = std::min(i + 1, stamps.size() - 1);
        prompt += "<" + seconds((stamps[i] + stamps[last]) / 2) + frame;
    }
    return prompt;
}

std::string qwen_placeholder(const Input& input, int tokens) {
    return token_placeholder(input, tokens, "<|image_pad|>", "<|video_pad|>");
}

std::string d1_placeholder(const Input& input, int tokens) {
    return token_placeholder(input, tokens, "<|image|>", "<|video|>");
}

std::string glm_placeholder(const Input& input, int tokens) {
    const auto frame = "<|begin_of_image|>" + repeat("<|image|>", tokens) + "<|end_of_image|>";
    if (input.type == "image_url") return frame;
    std::string prompt = "<|begin_of_video|>";
    for (size_t i = 0; i < input.timestamps.size(); i += kTemporal)
        prompt += frame + seconds(input.timestamps[i]) + " seconds";
    return prompt + "<|end_of_video|>";
}

constexpr Family kQwen{kQwenPatch, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, qwen_geometry, qwen_placeholder};
constexpr Family kD3{kQwenPatch, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, d3_geometry, qwen_placeholder,
                     kD3MaxVideoTokens};
constexpr Family kD1{kQwenPatch, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, d1_geometry, d1_placeholder};
constexpr Family kGlm{kGlmPatch, {0.48145466f, 0.4578275f, 0.40821073f}, {0.26862954f, 0.26130258f, 0.27577711f},
                      glm_geometry, glm_placeholder};

} // namespace

static std::vector<int> sample_frames(std::span<const double> times, double fps, size_t max_frames) {
    // Matches Qwen3VLVideoProcessor.sample_frames: clamp the count, then
    // uniformly sample both endpoints with NumPy's ties-to-even rounding.
    require(std::isfinite(fps) && fps > 0 && !times.empty(), "Invalid video sampling parameters");
    const auto requested = std::clamp(times.size() * kQwenVideoFps / fps,
                                      double(kQwenMinVideoFrames), double(max_frames));
    const auto count = std::min(times.size(), static_cast<size_t>(requested));
    if (count == 1) return {0};
    std::vector<int> result(count);
    const double step = double(times.size() - 1) / double(count - 1);
    for (size_t i = 0; i < count; ++i)
        result[i] = int(round_half_even(double(i) * step));
    return result;
}

std::vector<int> qwen_frames(std::span<const double> times, double fps) {
    return sample_frames(times, fps, kQwenMaxVideoFrames);
}

std::vector<int> d3_frames(std::span<const double> times, double fps) {
    return sample_frames(times, fps, kD3MaxVideoFrames);
}

namespace {
void grid(const Family& family, const std::vector<Input>& inputs, Output& output) {
    const int columns = 3 * kTemporal * family.patch * family.patch;
    std::vector<float> pixels;
    std::vector<int32_t> grids, types, image_grids, video_grids;
    size_t video_tokens = 0;

    for (const auto& input : inputs) {
        const auto first_pixel = pixels.size();
        require(input.type == "image_url" || input.type == "video_url",
                "Grid inputs must be images or videos");
        const int h = input.height, w = input.width;
        require(h > 0 && w > 0, "Invalid frame dimensions");
        const bool video = input.type == "video_url";
        const size_t count = video ? input.indices.size() : 1;
        require(count > 0, "Video contains no frames");
        if (video) {
            require(input.timestamps.size() == count, "Video timestamps disagree with frame indices");
            for (double t : input.timestamps)
                require(std::isfinite(t) && t >= 0, "Invalid video timestamp");
        }

        const auto [height, width, ch, cw, mode] = family.geometry(input);
        const int grid_height = height / family.patch;
        const int grid_width = width / family.patch;
        const int groups = int((count + kTemporal - 1) / kTemporal);
        const size_t rows = size_t(groups) * grid_height * grid_width;
        if (video && family.max_video_tokens) {
            video_tokens += rows / (kMerge * kMerge);
            require(video_tokens <= family.max_video_tokens, "Video exceeds the decision model token limit");
        }
        if (input.cached_hash.empty()) {
            require(rows <= (kMaxFloats - pixels.size()) / columns, "Media tensors exceed 2 GiB");
            pixels.reserve(pixels.size() + rows * columns);
            const auto frame = [&](size_t i) {
                auto values = normalize(resize(input.frame(i), cw, ch, mode), family, mode);
                if (height != ch || width != cw) return pad(values, ch, cw, height, width, family);
                return values;
            };
            for (size_t i = 0; i < count; i += kTemporal) {
                const auto first = frame(i);
                if (i + 1 < count)
                    patchify(pixels, first, frame(i + 1), family, grid_height, grid_width);
                else
                    patchify(pixels, first, first, family, grid_height, grid_width);
            }
        }
        if (video) output.record_video(input, std::span<const float>(pixels).subspan(first_pixel));
        auto& split = video ? video_grids : image_grids;
        for (int value : {groups, grid_height, grid_width}) {
            grids.push_back(value);
            split.push_back(value);
        }
        types.push_back(video ? 2 : 1);
        output.placeholders.push_back(family.placeholder(input, grid_height * grid_width / (kMerge * kMerge)));
    }

    require(pixels.size() <= kMaxFloats, "Media tensors exceed 2 GiB");
    const size_t rows = grids.size() / 3;
    output.add("pixel_values", {int64_t(pixels.size() / columns), int64_t(columns)}, pixels);
    output.add("vision_grid_thw", {int64_t(rows), 3}, grids);
    output.add("vision_types", {int64_t(rows)}, types);
    if (!image_grids.empty())
        output.add("image_grid_thw", {int64_t(image_grids.size() / 3), 3}, image_grids);
    if (!video_grids.empty())
        output.add("video_grid_thw", {int64_t(video_grids.size() / 3), 3}, video_grids);
    output.tensors["processor"] = "grid_vision";
}

} // namespace

void qwen_grid(const std::vector<Input>& inputs, Output& output) {
    grid(kQwen, inputs, output);
}

void d3_grid(const std::vector<Input>& inputs, Output& output) {
    grid(kD3, inputs, output);
}

void d1_grid(const std::vector<Input>& inputs, Output& output) {
    grid(kD1, inputs, output);
}

void glm_grid(const std::vector<Input>& inputs, Output& output) {
    grid(kGlm, inputs, output);
}

} // namespace tyloi::media
