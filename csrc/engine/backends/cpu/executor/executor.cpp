#include "engine/backends/cpu/executor/executor.h"
#include "engine/memory/host.h"
#include "engine/weights/loader.h"

namespace tyloi::cpu {
namespace {
void require_cpu(tensor::Device device) {
    if (device != tensor::Device{})
        throw std::invalid_argument("CPU executor requires CPU device 0");
}

class ClockTimer final : public Executor::Timer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_ = Clock::now(), end_ = start_;

  public:
    void stop() override { end_ = Clock::now(); }
    double elapsed_ms() const override { return std::chrono::duration<double, std::milli>(end_ - start_).count(); }
};
class SynchronousProfile final : public Executor::Profile {
  public:
    void finish() override {}
};
} // namespace

std::unique_ptr<Executor::Timer> Executor::timer() { return std::make_unique<ClockTimer>(); }
std::unique_ptr<Executor::Profile> Executor::profile(const char*) { return std::make_unique<SynchronousProfile>(); }
std::unique_ptr<Executor::Graph> Executor::graph() { throw std::logic_error("CPU graph capture is unavailable"); }
std::vector<Executor::Memory> Executor::memory(std::span<const tensor::Device> devices) const {
    const auto host = memory::sample_host_memory();
    std::vector<Memory> result;
    for (auto device : devices) {
        require_cpu(device);
        result.push_back({device,
                          host.resident_bytes,
                          host.resident_bytes,
                          host.available_host_bytes(),
                          host.total_bytes,
                          limit_,
                          host.resident_bytes,
                          host.headroom(limit_),
                          0,
                          {},
                          0,
                          {}});
    }
    return result;
}
void Executor::set_memory_limit(tensor::Device device, std::size_t bytes) {
    require_cpu(device);
    limit_ = bytes;
}
void Executor::reclaim(tensor::Device device) {
    require_cpu(device);
    memory::trim_host_cache();
}
} // namespace tyloi::cpu

namespace tyloi {
// CPU tensors already own their host storage. There is no second device copy to evict.
struct Residency::Resources {
    std::size_t budget = 0;
};
Residency::Residency() : data_(std::make_unique<Resources>()) {}
Residency::~Residency() = default;
void Residency::begin_load(bool) { reset(); }
Residency::SourceRegistration Residency::begin_source_registration() {
    if (source_registration_active_)
        throw std::logic_error("weight source registration already active");
    source_registration_active_ = true;
    return SourceRegistration(*this, {}, {});
}
void Residency::commit_source_registration(std::optional<std::size_t>) { source_registration_active_ = false; }
void Residency::rollback_source_registration(std::optional<std::size_t>, std::optional<std::size_t>) noexcept {
    source_registration_active_ = false;
}
void Residency::configure(std::size_t bytes, const weights::CachePolicy&, bool, const std::string&) { resize(bytes); }
void Residency::resize(std::size_t bytes) { data_->budget = bytes; }
std::size_t Residency::budget() const { return data_->budget; }
std::size_t Residency::minimum() const { return 0; }
bool Residency::empty() const { return true; }
bool Residency::needs_finalize() const { return false; }
void Residency::finalize(std::size_t, std::size_t) {}
std::vector<std::pair<std::string, double>> Residency::metrics() const { return {}; }
void Residency::drain() const {}
void weights::Loader::drain() const {}
void Residency::reset() noexcept { data_->budget = 0; }

tensor::Tensor weights::Loader::native(const std::string& name) const {
    cpu::require_cpu(placement.target);
    return host(name);
}
} // namespace tyloi

namespace tyloi::weights {
tensor::Tensor Loader::host(const std::string& name) const { return read_host(name); }
} // namespace tyloi::weights
