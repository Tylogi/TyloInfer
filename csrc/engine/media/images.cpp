#include "prepare.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace tyloi::media {
namespace {
using Channels = std::array<float, 3>;

// The flattened patch order is row, column, channel, y, x.
void append_patches(const Image& image, int patch, Channels mean, Channels stddev, std::vector<float>& pixels) {
    if (image.width % patch || image.height % patch)
        throw std::runtime_error("Invalid image patch dimensions");
    for (int top = 0; top < image.height; top += patch)
        for (int left = 0; left < image.width; left += patch)
            for (int c = 0; c < 3; ++c)
                for (int y = top; y < top + patch; ++y)
                    for (int x = left; x < left + patch; ++x)
                        pixels.push_back((image.rgb[3 * (y * image.width + x) + c] / 255.f - mean[c]) / stddev[c]);
}

struct Grid {
    int rows, columns;
    int height() const { return (rows + 2) / 3; }
    int width() const { return (columns + 2) / 3; }
    int tokens(bool v41) const {
        if (v41)
            return height() * (width() + 1) + 2;
        // V4 packs pairs of rows and pads the last pair to a multiple of four.
        const int pairs = ((height() + 1) / 2) * (width() + 1);
        return 2 + 2 * (pairs + pairs % 2);
    }
};

Grid deepseek_grid(const Input& input, bool v41) {
    int h = input.height, w = v41 ? input.width : std::min(input.width, 8 * h);
    const double scale = std::max(1., (v41 ? 544. : 384.) / std::sqrt(double(h) * w));
    h = int(h * scale);
    w = int(w * scale);
    Grid grid{(h + 13) / 14, (w + 13) / 14};
    const int limit = v41 ? 1024 : 381;
    for (int budget = limit; grid.tokens(v41) > limit; --budget) {
        if (budget <= 4 || (v41 && budget < limit))
            throw std::runtime_error("Image exceeds token budget");
        const double ratio = double(h) / w;
        const double cols = std::sqrt((budget - 2) / ratio + .25) - .5;
        const int stride = v41 ? 1 : 2;
        if (cols < 1)
            grid = {3 * ((budget - 2) / 2 / stride * stride), 3};
        else if (cols * ratio < stride)
            grid = {3 * stride, 3 * ((budget - 2) / stride - 1)};
        else {
            const int rows = int(cols * ratio) / stride * stride;
            const double fit = std::min(int(cols) * 42. / w, rows * 42. / h);
            grid = {int(h * fit / 14), int(w * fit / 14)};
        }
    }
    return grid;
}

Image fit_image(const Image& src, int w, int h, bool stretch) {
    if (stretch || src.width * h == src.height * w)
        return resize(src, w, h);
    const double scale = std::min(double(w) / src.width, double(h) / src.height);
    const auto content = resize(src, std::max(1, int(std::nearbyint(src.width * scale))),
                                std::max(1, int(std::nearbyint(src.height * scale))));
    const int x = int(std::nearbyint((w - content.width) / 2.)), y = int(std::nearbyint((h - content.height) / 2.));
    Image out{w, h, std::vector<float>(size_t(w) * h * 3, 127.f)};
    for (int i = 0; i < content.height; ++i)
        std::copy_n(content.rgb.data() + 3 * size_t(i) * content.width, 3 * content.width,
                    out.rgb.data() + 3 * (size_t(y + i) * w + x));
    return out;
}
} // namespace

void deepseek(bool v41, const std::vector<Input>& inputs, Output& output) {
    std::vector<int32_t> grids;
    int maximum = 0;
    for (const auto& input : inputs) {
        if (input.type != "image_url")
            throw std::runtime_error("DeepSeek requires an image");
        auto grid = deepseek_grid(input, v41);
        maximum = std::max(maximum, grid.rows * grid.columns);
        grids.insert(grids.end(), {grid.rows, grid.columns, grid.height(), grid.width()});
    }
    const int64_t n = int64_t(inputs.size()), channels = 3LL * 14 * 14;
    std::vector<float> pixels;
    if (inputs.size() * maximum * channels > max_payload_bytes / sizeof(float))
        throw std::length_error("DeepSeek tensor exceeds 1 GiB");
    pixels.reserve(n * maximum * channels);
    std::vector<uint8_t> mask(n * maximum);
    for (size_t i = 0; i < inputs.size(); ++i) {
        const int rows = grids[4 * i], cols = grids[4 * i + 1];
        auto source = inputs[i].frame();
        auto image = fit_image(source, cols * 14, rows * 14, !v41 && source.width >= source.height * 8);
        append_patches(image, 14, {.5f, .5f, .5f}, {.5f, .5f, .5f}, pixels);
        pixels.resize((i + 1) * maximum * channels);
        std::fill_n(mask.data() + i * maximum, rows * cols, 1);
        output.placeholders.emplace_back("<｜deepseek_image｜>");
    }
    output.processor = v41 ? "deepseek_v41" : "deepseek_v4";
    output.add("pixel_values", {n, maximum, channels}, pixels);
    output.add("patch_mask", {n, maximum}, mask);
    output.add("vision_grid", {n, 4}, grids);
}

void radio(const std::vector<Input>& inputs, Output& output) {
    constexpr int budget = 13312;
    std::vector<float> pixels;
    std::vector<int32_t> grids;
    for (const auto& input : inputs) {
        if (input.type != "image_url")
            throw std::runtime_error("RADIO requires an image");
        int rows = int(std::nearbyint(input.height / 16. + .5)), cols = int(std::nearbyint(input.width / 16. + .5));
        const double scale = std::min(1., std::sqrt(double(budget) / (rows * cols)));
        rows = int(rows * scale);
        cols = int(cols * scale);
        if (rows * cols < 1024) {
            const double grow = std::sqrt(1024. / (rows * cols));
            rows = int(std::ceil(rows * grow));
            cols = int(std::ceil(cols * grow));
        }
        auto align = [](int x, int other) {
            if (x % 2 == 0)
                return x;
            return (x + 1) * other <= budget ? x + 1 : std::max(2, x - 1);
        };
        rows = align(rows, cols);
        cols = align(cols, rows);
        if (pixels.size() + size_t(rows) * cols * 768 > max_payload_bytes / sizeof(float))
            throw std::length_error("RADIO tensor exceeds 1 GiB");
        auto image = resize(input.frame(), cols * 16, rows * 16, Resize::tensor_float);
        append_patches(image, 16, {.48145466f, .4578275f, .40821073f}, {.26862954f, .26130258f, .27577711f}, pixels);
        grids.insert(grids.end(), {1, rows, cols});
        std::string placeholder = "<img>";
        for (int j = 0; j < rows * cols / 4; ++j)
            placeholder += "<image>";
        output.placeholders.push_back(placeholder + "</img>");
    }
    const int64_t n = int64_t(inputs.size());
    output.processor = "radio_cpe";
    output.add("pixel_values", {int64_t(pixels.size() / 768), 768}, pixels);
    output.add("vision_grid_thw", {n, 3}, grids);
    output.add("vision_types", {n}, std::vector<int32_t>(n, 1));
    output.add("image_grid_thw", {n, 3}, grids);
}
} // namespace tyloi::media
