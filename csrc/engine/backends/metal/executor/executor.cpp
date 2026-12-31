#include "executor.h"

#include "engine/backends/metal/native/memory.h"
#include "engine/backends/metal/native/profile.h"
#include "engine/backends/metal/native/stream.h"
#include "engine/backends/metal/native/tensor/tensor.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tyloi::metal {
namespace {

thread_local Executor* active_executor = nullptr;

void require_device(tensor::Device device) {
    if (device != tensor::Device{tensor::DeviceType::metal, 0})
        throw std::invalid_argument("Metal executor requires Metal device 0");
}

class ExecutorScope final : public tyloi::Executor::Scope {
  public:
    explicit ExecutorScope(Executor& executor) : binding_(executor.stream()), previous_(active_executor) {
        active_executor = &executor;
    }
    ~ExecutorScope() override { active_executor = previous_; }

  private:
    StreamGuard binding_;
    Executor* previous_;
};

} // namespace

Executor::Executor(std::shared_ptr<Stream> stream) : stream_(std::move(stream)) {
    if (!stream_)
        throw std::invalid_argument("Metal executor requires a stream");
}

Executor& Executor::current() {
    if (!active_executor)
        throw std::logic_error("no active Metal executor scope");
    return *active_executor;
}

void Executor::require_current(const char* operation) const {
    if (active_executor != this)
        throw std::logic_error(std::string("Metal executor is not active for ") + operation);
}

std::unique_ptr<tyloi::Executor::Scope> Executor::enter() { return std::make_unique<ExecutorScope>(*this); }

std::unique_ptr<tyloi::Executor::Timer> Executor::timer() {
    require_current("timer");
    return metal::timer(stream_);
}

std::unique_ptr<tyloi::Executor::Profile> Executor::profile(const char* name) {
    require_current("profile");
    return metal::profile(stream_, name);
}

std::unique_ptr<tyloi::Executor::Graph> Executor::graph() { return {}; }

void Executor::submit(std::span<const tensor::Tensor> outputs) {
    require_current("submit");
    std::vector<mlx::core::array> values;
    values.reserve(outputs.size());
    for (const auto& output : outputs) {
        if (!output.defined())
            continue;
        if (output.is_encoded())
            throw std::invalid_argument("cannot submit encoded tensor");
        if (output.device() == tensor::Device{tensor::DeviceType::cpu, 0}) {
            if (!output.representation<tensor::DenseTensor>())
                throw std::invalid_argument("unsupported CPU tensor representation");
            continue;
        }
        if (output.device() != tensor::Device{tensor::DeviceType::metal, 0})
            throw std::invalid_argument("Metal submission requires CPU:0 or Metal:0 tensors");
        values.push_back(metal::as_array(output));
    }
    if (!values.empty())
        metal::submit(std::move(values));
}

std::vector<tyloi::Executor::Memory> Executor::memory(std::span<const tensor::Device> devices) const {
    require_current("memory");
    for (const auto device : devices)
        if (device != tensor::Device{tensor::DeviceType::cpu, 0})
            require_device(device);
    if (devices.empty())
        return {};
    const auto snapshot = metal::memory();
    const auto unlimited = std::numeric_limits<std::size_t>::max();
    if (snapshot.active > unlimited - snapshot.cache)
        throw std::overflow_error("Metal allocator accounting overflow");
    const auto reserved = snapshot.active + snapshot.cache;
    const auto resident = std::max(reserved, snapshot.footprint);
    const auto headroom = snapshot.limit > resident ? snapshot.limit - resident : 0;
    std::vector<tyloi::Executor::Memory> result;
    result.reserve(devices.size());
    for (const auto device : devices)
        result.push_back({device, snapshot.active, reserved, snapshot.available, snapshot.total,
                          snapshot.limit == unlimited ? 0 : snapshot.limit, resident,
                          std::min(snapshot.available, headroom), 0, tensor::Device{tensor::DeviceType::metal, 0},
                          snapshot.wired});
    return result;
}

void Executor::reclaim(tensor::Device device) {
    require_current("reclaim");
    require_device(device);
    drain();
    metal::clear_cache();
}

void Executor::set_memory_limit(tensor::Device device, std::size_t bytes) {
    require_current("set_memory_limit");
    require_device(device);
    drain();
    if (bytes && metal::active_memory() > bytes)
        throw std::invalid_argument("Metal memory limit is smaller than live allocations");
    metal::clear_cache();
    if (bytes && metal::memory().footprint > bytes)
        throw std::invalid_argument("Metal memory limit is smaller than the process footprint");
    metal::set_memory_limit(bytes ? bytes : std::numeric_limits<std::size_t>::max());
}

void Executor::drain() {
    require_current("drain");
    residency_.drain();
    metal::drain(*stream_);
}

void Executor::clear() {
    require_current("clear");
    drain();
    residency_.reset();
    metal::clear_cache();
}

} // namespace tyloi::metal
