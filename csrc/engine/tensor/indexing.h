#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi {
namespace indexing {
struct NoneType final {};
inline constexpr NoneType None{};

class Slice final {
  public:
    Slice() = default;
    Slice(std::int64_t start, std::int64_t end, std::int64_t step = 1)
        : start_(start), end_(end), step_(step), has_start_(true), has_end_(true) {}
    Slice(std::int64_t start, NoneType, std::int64_t step = 1) : start_(start), step_(step), has_start_(true) {}
    bool has_start() const noexcept { return has_start_; }
    bool has_end() const noexcept { return has_end_; }
    std::int64_t start() const noexcept { return start_; }
    std::int64_t end() const noexcept { return end_; }
    std::int64_t step() const noexcept { return step_; }

  private:
    std::int64_t start_ = 0;
    std::int64_t end_ = 0;
    std::int64_t step_ = 1;
    bool has_start_ = false;
    bool has_end_ = false;
};
} // namespace indexing

class TensorIndex final {
  public:
    enum class Kind : std::uint8_t { integer, slice, tensor };
    TensorIndex(std::int64_t value);
    TensorIndex(int value);
    TensorIndex(const indexing::Slice& value);
    TensorIndex(const DenseTensor& value);
    Kind kind() const noexcept { return kind_; }
    std::int64_t integer() const noexcept { return integer_; }
    const indexing::Slice& slice() const noexcept { return slice_; }
    const DenseTensor& tensor() const;

  private:
    Kind kind_ = Kind::integer;
    std::int64_t integer_ = 0;
    indexing::Slice slice_{};
    std::shared_ptr<DenseTensor> tensor_;
};

} // namespace tyloi
