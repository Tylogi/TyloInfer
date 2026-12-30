#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::media {
struct PlanInput {
    std::string type;
    std::string role;
};

struct PlanRequest {
    std::string processor;
    std::vector<PlanInput> inputs;
    std::vector<std::string> texts;
    std::optional<std::size_t> video_index;
    bool validate_only = false;
    double fps = 0;
    std::vector<double> times;
};

struct PlanResult {
    std::string separator;
    std::optional<std::vector<int>> indices;
};

struct Tensor {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::string data;
};

// Decoded frames use interleaved RGB, in [0, 255].
struct Image {
    int width, height;
    std::vector<float> rgb;
};
struct Input {
    std::string type;      // image_url, video_url or input_audio
    std::string_view data; // RGB24 frames or mono f32le samples at 16 kHz
    int width = 0, height = 0;
    double fps = 0, duration = 0;
    std::vector<int> indices;
    std::vector<double> timestamps;
    std::optional<std::string> cached_hash;
    Image frame(std::size_t index = 0) const;
    std::vector<float> audio() const;
};

struct PrepareRequest {
    std::string processor;
    std::vector<Input> inputs;
};

enum class Resize { pil, tensor_float, tensor_uint8 };
Image resize(const Image& image, int width, int height, Resize mode = Resize::pil);
std::vector<float> mel(std::span<const float> samples, bool fixed_floor);

struct Output {
    std::vector<std::string> cached_video_hashes;
    std::map<std::string, Tensor> tensors;
    std::string processor;
    std::vector<std::string> placeholders; // one per Input, in order
    bool video_references = false;
    std::vector<std::string> video_hashes;
    void record_video(const Input&, std::span<const float> pixels);
    void add(const std::string& name, std::vector<std::int64_t> shape, const std::vector<float>& values);
    void add(const std::string& name, std::vector<std::int64_t> shape, const std::vector<std::int32_t>& values);
    void add(const std::string& name, std::vector<std::int64_t> shape, const std::vector<std::int64_t>& values);
    void add(const std::string& name, std::vector<std::int64_t> shape, const std::vector<std::uint8_t>& values);

  private:
    std::size_t total_bytes = 0;
    void write(const std::string&, std::vector<std::int64_t>, const char*, const void*, std::size_t, std::size_t);
};

void qwen_grid(const std::vector<Input>& inputs, Output& output);
void d3_grid(const std::vector<Input>& inputs, Output& output);
void d1_grid(const std::vector<Input>& inputs, Output& output);
void glm_grid(const std::vector<Input>& inputs, Output& output);
void deepseek(bool v41, const std::vector<Input>& inputs, Output& output);
void radio(const std::vector<Input>& inputs, Output& output);
void minicpm(const std::vector<Input>& inputs, Output& output);

// Each family owns both frame selection and the corresponding tensor layout.
struct Processor {
    std::function<void(const std::vector<Input>&, Output&)> prepare;
    std::vector<int> (*frames)(std::span<const double>, double fps) = nullptr;
    const char* separator = "";
    std::vector<std::string_view> reserved;
    bool audio = false;
    bool system_image = true;
    bool interleaved_vision = false;
    bool video_references = false;
};
std::vector<int> qwen_frames(std::span<const double> times, double fps);
std::vector<int> d3_frames(std::span<const double> times, double fps);
std::vector<int> minicpm_frames(std::span<const double> times, double fps);

PlanResult plan(const PlanRequest& request);
Output prepare(const PrepareRequest& request);

} // namespace tyloi::media
