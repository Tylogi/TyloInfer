#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::media {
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
    std::string type; // image_url, video_url or input_audio
    std::string data; // RGB24 frames or mono f32le samples at 16 kHz
    int width = 0, height = 0;
    double fps = 0;
    std::vector<int> indices;
    std::vector<double> timestamps;
    Image frame(std::size_t index = 0) const;
    std::vector<float> audio() const;
};

struct EncodedInput {
    std::string type;      // image_url, video_url or input_audio
    std::string role;      // user, system, assistant, etc.
    std::string_view data; // encoded media file bytes
};

struct EncodedRequest {
    std::string processor;
    std::vector<std::string> texts;
    std::vector<EncodedInput> inputs;
};

inline constexpr std::size_t max_audio_samples = 16000ULL * 600;
inline constexpr std::size_t max_decoded_bytes = 512ULL * 1024 * 1024;
inline constexpr std::size_t max_payload_bytes = 1ULL << 30; // Serialized tensors and worker handle cache.

struct DecodeControl {
    std::function<bool()> cancelled = {};
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    void check() const;
};

enum class VideoSampling : std::uint8_t { none, qwen, d3, minicpm };
std::vector<int> grid_frames(VideoSampling sampling, std::size_t count, double fps);
Input decode_encoded(const EncodedInput& input, std::size_t budget, const DecodeControl& control = {},
                     VideoSampling sampling = VideoSampling::none);

enum class Resize : std::uint8_t { pil, tensor_float, tensor_uint8 };
Image resize(const Image& image, int width, int height, Resize mode = Resize::pil);
std::vector<float> mel(std::span<const float> samples, bool fixed_floor);

struct Output {
    std::map<std::string, Tensor> tensors;
    std::string processor;
    std::vector<std::string> placeholders; // one per Input, in order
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

struct EncodedOutput {
    std::string separator;
    Output output;
};

EncodedOutput prepare_encoded(const EncodedRequest& request, const DecodeControl& control = {});

} // namespace tyloi::media
