#include "engine/state/kv/offload.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>

namespace tyloi::state {
namespace {
tensor::Tensor indices(const std::vector<int64_t>& values, tensor::Device device) {
    auto host = ::tyloi::ops::empty(
        {static_cast<int64_t>(values.size())},
        tensor::TensorOptions().device(tensor::Device{tensor::DeviceType::cpu, 0}).dtype(tensor::kInt64));
    if (!values.empty())
        std::memcpy(host.dense().data_ptr(), values.data(), values.size() * sizeof(int64_t));
    return host.relocated(device);
}
} // namespace

KvOffloadSequence::KvOffloadSequence(std::shared_ptr<KvOffloadStore> store, int64_t width, int64_t block_rows,
                                     tensor::ScalarType dtype)
    : store_(std::move(store)), width_(width), block_rows_(block_rows), dtype_(dtype) {
    if (!store_ || width <= 0 || block_rows <= 0)
        throw std::invalid_argument("invalid CUDA KV sequence geometry");
    const auto device = store_->config().device;
    const bool metal = device.is_metal() && device.index == 0;
    if ((!device.is_cuda() || device.index < 0) && !metal)
        throw std::invalid_argument("invalid CUDA KV sequence geometry");
    if (dtype != tensor::kFloat16 && dtype != tensor::kInt32 && !(device.is_cuda() && dtype == tensor::kInt16) &&
        !(metal && (dtype == tensor::ScalarType::bfloat16 || dtype == tensor::ScalarType::float32 ||
                    dtype == tensor::ScalarType::uint32)))
        throw std::invalid_argument("invalid CUDA KV sequence geometry");
    const auto width_bytes = tensor::scalar_size(dtype);
    const auto limit = store_->config().buffer_bytes / 2;
    if (static_cast<std::uint64_t>(width) > limit / width_bytes ||
        static_cast<std::uint64_t>(block_rows) > limit / (static_cast<std::size_t>(width) * width_bytes))
        throw std::invalid_argument("invalid CUDA KV sequence geometry");
}

void KvOffloadSequence::reset() {
    blocks_.clear();
    position_ = 0;
    options_ = {};
}

void KvOffloadSequence::append(const tensor::Tensor& source) {
    const auto device = store_->config().device;
    if (source.device() != device || source.is_encoded() || source.dim() != 2 || source.size(1) != width_ ||
        source.size(0) <= 0)
        throw std::invalid_argument("invalid CUDA KV rows");
    if (host_only()) {
        append_host_only(ops::contiguous(ops::cast(source, dtype_)).relocated(tensor::Device{tensor::kCPU, 0}), true);
        return;
    }
    const auto offset = position_;
    const auto previous_count = blocks_.size();
    const auto previous_tail = position_ % block_rows_ ? blocks_.back() : KvOffloadStore::BlockPtr{};
    try {
        auto rows = ::tyloi::ops::cast(source, dtype_);
        const auto options = rows.options();
        if (position_ % block_rows_) {
            auto previous = store_->read(blocks_.back());
            const std::array<tensor::Tensor, 2> parts{previous, rows};
            rows = ::tyloi::ops::cat(parts, 0);
            blocks_.pop_back();
        }
        for (int64_t begin = 0; begin < rows.size(0); begin += block_rows_)
            blocks_.push_back(store_->write(
                ::tyloi::ops::slice(rows, 0, begin, begin + std::min(block_rows_, rows.size(0) - begin))));
        position_ += source.size(0);
        if (offset == 0)
            options_ = options;
    } catch (...) {
        blocks_.resize(previous_count - (previous_tail ? 1 : 0));
        if (previous_tail)
            blocks_.push_back(previous_tail);
        position_ = offset;
        throw;
    }
}

bool KvOffloadSequence::supports_staged_host_append(tensor::ScalarType dtype) const {
    return dtype == dtype_ && host_only();
}

void KvOffloadSequence::append_host(const tensor::Tensor& source, bool transferred_from_device) {
    if (source.device() != tensor::Device{tensor::kCPU, 0} || source.is_encoded() || source.scalar_type() != dtype_ ||
        source.dim() != 2 || source.size(1) != width_ || source.size(0) <= 0)
        throw std::invalid_argument("invalid host KV rows");
    if (host_only()) {
        append_host_only(ops::contiguous(source), transferred_from_device);
        return;
    }
    if (transferred_from_device)
        throw std::invalid_argument("staged KV rows require a host-only sequence");
    const auto device = store_->config().device;
    const auto bytes = std::size_t(width_) * tensor::scalar_size(dtype_);
    const auto chunk = std::max(block_rows_, int64_t(store_->config().buffer_bytes / bytes));
    const auto offset = position_;
    const auto previous_count = blocks_.size();
    const auto previous_tail = position_ % block_rows_ ? blocks_.back() : KvOffloadStore::BlockPtr{};
    try {
        for (int64_t start = 0; start < source.size(0); start += chunk) {
            auto part = ops::contiguous(ops::slice(source, 0, start, start + std::min(chunk, source.size(0) - start)));
            append(part.relocated(device));
        }
    } catch (...) {
        blocks_.resize(previous_count - bool(previous_tail));
        if (previous_tail)
            blocks_.push_back(previous_tail);
        position_ = offset;
        if (!offset)
            options_ = {};
        throw;
    }
}

KvOffloadSequence::Bookmark KvOffloadSequence::bookmark() const {
    Bookmark saved;
    saved.owner = store_;
    saved.blocks.assign(blocks_.begin(), blocks_.end());
    saved.position = position_;
    saved.width = width_;
    saved.block_rows = block_rows_;
    saved.dtype = dtype_;
    return saved;
}

void KvOffloadSequence::restore_host(const tensor::Tensor& source, const Bookmark& saved) {
    if (position_ || source.device() != tensor::Device{tensor::kCPU, 0} || source.is_encoded() ||
        source.scalar_type() != dtype_ || source.dim() != 2 || source.size(1) != width_ || source.size(0) <= 0)
        throw std::invalid_argument("invalid streamed KV checkpoint");
    KvOffloadSequence restored(store_, width_, block_rows_, dtype_);
    if (saved.owner.lock() == store_ && saved.position == source.size(0) && saved.width == width_ &&
        saved.block_rows == block_rows_ && saved.dtype == dtype_) {
        restored.blocks_.reserve(saved.blocks.size());
        for (const auto& previous : saved.blocks) {
            auto block = previous.lock();
            if (!block)
                break;
            restored.blocks_.push_back(std::move(block));
        }
        restored.position_ = std::min(saved.position, int64_t(restored.blocks_.size()) * block_rows_);
        restored.options_ = source.options().device(store_->config().device).pinned_memory(false);
    }
    if (restored.position_ < source.size(0))
        restored.append_host(ops::slice(source, 0, restored.position_, source.size(0)));
    *this = std::move(restored);
}

void KvOffloadSequence::truncate(int64_t position) {
    if (position < 0 || position > position_)
        throw std::out_of_range("CUDA KV trim exceeds its sequence");
    if (position == position_)
        return;
    if (truncate_host(position))
        return;
    const auto full = position / block_rows_, tail = position % block_rows_;
    KvOffloadStore::BlockPtr remainder;
    if (tail) {
        auto source = store_->read(blocks_.at(full));
        remainder = store_->write(::tyloi::ops::slice(source, 0, 0, tail));
    }
    blocks_.resize(full);
    if (remainder)
        blocks_.push_back(std::move(remainder));
    position_ = position;
}

tensor::Tensor KvOffloadSequence::gather(const std::vector<int64_t>& rows) const {
    if (rows.empty() || blocks_.empty())
        throw std::invalid_argument("empty CUDA KV selection");
    std::map<int64_t, std::pair<std::vector<int64_t>, std::vector<int64_t>>> groups;
    for (std::size_t output = 0; output < rows.size(); ++output) {
        if (rows[output] < 0 || rows[output] >= position_)
            throw std::out_of_range("CUDA KV selected row exceeds its sequence");
        auto& group = groups[rows[output] / block_rows_];
        group.first.push_back(rows[output] % block_rows_);
        group.second.push_back(output);
    }
    auto result = ::tyloi::ops::empty({static_cast<int64_t>(rows.size()), width_}, options_);
    for (const auto& [block, group] : groups) {
        auto payload = store_->read(blocks_.at(block));
        auto selected = ::tyloi::ops::index_select(payload, 0, indices(group.first, options_.target_device()));
        ::tyloi::ops::index_copy(result, 0, indices(group.second, options_.target_device()), selected);
    }
    return result;
}

tensor::Tensor KvOffloadSequence::range(int64_t start, int64_t count) const {
    if (start < 0 || count <= 0 || start > position_ || count > position_ - start)
        throw std::out_of_range("CUDA KV range exceeds its sequence");
    auto result = ::tyloi::ops::empty({count, width_}, options_);
    for (int64_t written = 0; written < count;) {
        const auto row = start + written, block = row / block_rows_, offset = row % block_rows_;
        auto source = store_->read(blocks_.at(block));
        const auto n = std::min(count - written, source.size(0) - offset);
        result = ::tyloi::ops::update_slice(result, ::tyloi::ops::slice(source, 0, offset, offset + n), 0, written);
        written += n;
    }
    return result;
}
} // namespace tyloi::state
