#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace tyloi::tensor {

enum class ScalarType : std::uint8_t {
    boolean,
    uint8,
    int8,
    int16,
    int32,
    int64,
    float16,
    bfloat16,
    float32,
    float64,
    float8_e4m3fn,
    uint16,
    uint32,
    uint64,
};

enum class DeviceType : std::uint8_t { cpu, cuda, metal };

inline constexpr std::size_t kMaximumTensorRank = 8;

constexpr std::size_t scalar_size(ScalarType type) {
    switch (type) {
    case ScalarType::boolean:
    case ScalarType::uint8:
    case ScalarType::int8:
    case ScalarType::float8_e4m3fn:
        return 1;
    case ScalarType::int16:
    case ScalarType::uint16:
    case ScalarType::float16:
    case ScalarType::bfloat16:
        return 2;
    case ScalarType::int32:
    case ScalarType::uint32:
    case ScalarType::float32:
        return 4;
    case ScalarType::int64:
    case ScalarType::uint64:
    case ScalarType::float64:
        return 8;
    }
    return 0;
}

struct Device {
    DeviceType type = DeviceType::cpu;
    std::int32_t index = 0;

    constexpr Device() noexcept = default;
    constexpr explicit Device(DeviceType device_type, std::int32_t device_index = 0) noexcept
        : type(device_type), index(device_index) {}
    constexpr bool is_cpu() const noexcept { return type == DeviceType::cpu; }
    constexpr bool is_cuda() const noexcept { return type == DeviceType::cuda; }
    constexpr bool is_metal() const noexcept { return type == DeviceType::metal; }
    constexpr bool operator==(const Device&) const noexcept = default;
};

struct TensorView {
    void* data = nullptr;
    std::array<std::int64_t, kMaximumTensorRank> sizes{};
    std::array<std::int64_t, kMaximumTensorRank> strides{};
    std::uint8_t rank = 0;
    ScalarType scalar_type = ScalarType::float32;
    Device device{};

    constexpr bool defined() const noexcept { return data != nullptr; }
    std::int64_t size(std::int64_t dimension) const;
    std::int64_t stride(std::int64_t dimension) const;
    std::int64_t numel() const;
    std::size_t nbytes() const;
    bool is_contiguous() const noexcept;
    template <typename T> T* data_as() const noexcept { return static_cast<T*>(data); }
};

TensorView make_contiguous_view_impl(void* data, const std::int64_t* shape, std::size_t rank, ScalarType scalar_type,
                                     Device device);
TensorView reshape_view_impl(const TensorView& source, const std::int64_t* shape, std::size_t rank);
bool try_reshape_strides(const TensorView& source, TensorView& result);
TensorView flatten_view(const TensorView& source, std::int64_t start, std::int64_t end);
TensorView transpose_view(const TensorView& source, std::int64_t first_dimension, std::int64_t second_dimension);

template <typename Shape>
TensorView make_contiguous_view(void* data, const Shape& shape, ScalarType scalar_type, Device device) {
    return make_contiguous_view_impl(data, shape.data(), shape.size(), scalar_type, device);
}

template <typename Shape> TensorView reshape_view(const TensorView& source, const Shape& shape) {
    return reshape_view_impl(source, shape.data(), shape.size());
}

class TensorOptions {
  public:
    TensorOptions& dtype(ScalarType value) & noexcept;
    TensorOptions dtype(ScalarType value) const& noexcept;
    TensorOptions&& dtype(ScalarType value) && noexcept;
    TensorOptions& device(Device value) & noexcept;
    TensorOptions device(Device value) const& noexcept;
    TensorOptions&& device(Device value) && noexcept;
    TensorOptions& device(DeviceType value) & noexcept;
    TensorOptions device(DeviceType value) const& noexcept;
    TensorOptions&& device(DeviceType value) && noexcept;
    TensorOptions& pinned_memory(bool value) & noexcept;
    TensorOptions pinned_memory(bool value) const& noexcept;
    TensorOptions&& pinned_memory(bool value) && noexcept;
    ScalarType scalar_type() const noexcept;
    const Device& target_device() const noexcept;
    bool pinned() const noexcept;
    bool has_dtype() const noexcept;
    bool has_device() const noexcept;
    bool has_pinned_memory() const noexcept;

  private:
    ScalarType scalar_type_ = ScalarType::float32;
    Device device_{};
    bool pinned_ = false;
    bool has_scalar_type_ = false;
    bool has_device_ = false;
    bool has_pinned_ = false;
};

inline constexpr ScalarType kBool = ScalarType::boolean;
inline constexpr ScalarType kUInt8 = ScalarType::uint8;
inline constexpr ScalarType kInt8 = ScalarType::int8;
inline constexpr ScalarType kInt16 = ScalarType::int16;
inline constexpr ScalarType kInt32 = ScalarType::int32;
inline constexpr ScalarType kInt64 = ScalarType::int64;
inline constexpr ScalarType kFloat16 = ScalarType::float16;
inline constexpr ScalarType kHalf = ScalarType::float16;
inline constexpr ScalarType kBFloat16 = ScalarType::bfloat16;
inline constexpr ScalarType kFloat32 = ScalarType::float32;
inline constexpr ScalarType kFloat64 = ScalarType::float64;
inline constexpr ScalarType kFloat8E4M3FN = ScalarType::float8_e4m3fn;
inline constexpr DeviceType kCPU = DeviceType::cpu;
inline constexpr DeviceType kCUDA = DeviceType::cuda;

} // namespace tyloi::tensor
