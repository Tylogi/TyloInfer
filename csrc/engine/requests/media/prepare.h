#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::media {
using Json = nlohmann::ordered_json;
inline constexpr std::array<uint8_t, 8> tensor_file_magic{'M', 'F', 'Q', 'M', 'M'};

// Decoded frames use interleaved RGB, in [0, 255].
struct Image {
    int width, height;
    std::vector<float> rgb;
};
struct Input {
    std::string type;           // image_url, video_url or input_audio
    std::filesystem::path path; // RGB24 frames or mono f32le samples at 16 kHz
    int width = 0, height = 0;
    double fps = 0, duration = 0;
    std::vector<int> indices;
    std::vector<double> timestamps;
    std::string cached_hash;
    bool fixed_floor = false;
    Image frame(size_t index = 0) const;
    std::vector<float> audio() const;
};

enum class Resize { pil, tensor_float, tensor_uint8 };
Image resize(const Image& image, int width, int height, Resize mode = Resize::pil);
std::vector<float> mel(std::span<const float> samples, bool fixed_floor);

struct Output {
    Output(const std::filesystem::path& path, const std::string& token);
    Json tensors;
    std::vector<std::string> placeholders; // one per Input, in order
    bool video_references = false;
    std::vector<std::string> video_hashes;
    void record_video(const Input&, std::span<const float> pixels);
    void add(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& values);
    void add(const std::string& name, std::vector<int64_t> shape, const std::vector<int32_t>& values);
    void add(const std::string& name, std::vector<int64_t> shape, const std::vector<int64_t>& values);
    void add(const std::string& name, std::vector<int64_t> shape, const std::vector<uint8_t>& values);
    void finish();

  private:
    std::ofstream file;
    void write(const std::string&, std::vector<int64_t>, const char*, const void*, size_t, size_t);
};

void qwen_grid(const std::vector<Input>& inputs, Output& output);
void d3_grid(const std::vector<Input>& inputs, Output& output);
void d1_grid(const std::vector<Input>& inputs, Output& output);
void glm_grid(const std::vector<Input>& inputs, Output& output);
void deepseek(bool v41, const std::vector<Input>& inputs, Output& output);
void radio(const std::vector<Input>& inputs, Output& output);
void minicpm(const std::vector<Input>& inputs, Output& output);
void minicpm_mel(const std::vector<Input>& inputs, Output& output);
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
Json plan(const Json& request);
Json prepare(const Json& request);
} // namespace tyloi::media
