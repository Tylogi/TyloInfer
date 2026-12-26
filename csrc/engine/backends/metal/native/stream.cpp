#include "stream.h"

#include "tensor/tensor.h"

#include <mlx/primitives.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace tyloi::metal {
namespace {
thread_local Stream* active_stream = nullptr;
}

Stream::Stream(mlx::core::Stream stream) : stream_(stream) {
    if (stream.device != mlx::core::Device(mlx::core::Device::gpu, 0))
        throw std::invalid_argument("Metal stream requires GPU device 0");
    // MLX's default device is process-wide, whereas its default streams are
    // thread-local. Select Metal once, before executor scopes start work.
    static std::once_flag initialized;
    std::call_once(initialized, [device = stream.device] {
        if (mlx::core::default_device() != device)
            mlx::core::set_default_device(device);
    });
}

Stream::~Stream() {
    try {
        drain(*this);
    } catch (...) {
        // Releasing owners without proving completion could free live device memory.
        std::terminate();
    }
}

StreamGuard::StreamGuard(Stream& stream)
    : previous_(active_stream), previous_default_(mlx::core::default_stream(stream.get().device)) {
    mlx::core::set_default_stream(stream.get());
    active_stream = &stream;
}

StreamGuard::~StreamGuard() {
    active_stream = previous_;
    mlx::core::set_default_stream(previous_default_);
}

void Stream::record(const std::vector<mlx::core::array>& values) {
    Submission submission;
    submission.outputs = values;
    submission.backings = metal::backings(std::span<const mlx::core::array>(values), &submission.streams);
    pending_.push_back(std::move(submission));
}

void Stream::retire_ready() {
    std::erase_if(pending_, [](const Submission& submission) {
        return std::all_of(submission.outputs.begin(), submission.outputs.end(),
                           [](const auto& node) { return node.is_available(); });
    });
}

void eval(mlx::core::array& value) {
    if (!active_stream) {
        value.eval();
        return;
    }
    std::lock_guard lock(active_stream->mutex_);
    active_stream->retire_ready();
    active_stream->record({value});
    value.eval();
    active_stream->retire_ready();
}

void eval(std::vector<mlx::core::array> values) {
    if (!active_stream) {
        mlx::core::eval(std::move(values));
        return;
    }
    std::lock_guard lock(active_stream->mutex_);
    active_stream->retire_ready();
    active_stream->record(values);
    mlx::core::eval(std::move(values));
    active_stream->retire_ready();
}

void submit(std::vector<mlx::core::array> values) {
    if (!active_stream)
        throw std::logic_error("Metal submission requires an active stream");
    std::lock_guard lock(active_stream->mutex_);
    active_stream->retire_ready();
    active_stream->record(values);
    // Retain already scheduled roots without inserting another completion task.
    std::unordered_set<std::uintptr_t> unique;
    std::erase_if(values, [&](const auto& value) {
        return value.status() != mlx::core::array::Status::unscheduled || !unique.insert(value.id()).second;
    });
    if (!values.empty())
        mlx::core::async_eval(std::move(values));
}

void wait(Stream& stream) {
    std::lock_guard lock(stream.mutex_);
    mlx::core::synchronize(stream.get());
    stream.retire_ready();
}

void submit_write(std::vector<mlx::core::array> values) {
    if (active_stream)
        submit(std::move(values));
    else
        mlx::core::async_eval(std::move(values));
}

void drain(Stream& stream) {
    std::lock_guard lock(stream.mutex_);
    std::set<mlx::core::Stream> streams;
    for (const auto& submission : stream.pending_)
        streams.insert(submission.streams.begin(), submission.streams.end());
    streams.erase(stream.get());
    if (auto current = mlx::core::peek_default_stream(mlx::core::default_device()))
        streams.erase(*current);
    mlx::core::synchronize(stream.get());
    mlx::core::synchronize();
    for (const auto& recorded : streams)
        mlx::core::synchronize(recorded);
    stream.pending_.clear();
}

} // namespace tyloi::metal
