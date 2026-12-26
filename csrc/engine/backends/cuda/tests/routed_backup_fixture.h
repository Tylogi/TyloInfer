#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <thread>

namespace tyloi {
struct Device;
class DenseTensor;
namespace weights {
class RoutedBackupHostCopy;
}
namespace cuda::test::routed_backup_detail {
void require(bool value, const char* message);
template <class Ready> void await(Ready ready, const char* message) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ready()) {
        require(std::chrono::steady_clock::now() < deadline, message);
        std::this_thread::yield();
    }
}

// Both existing prefetch workers stay occupied. Queued CPU tails must not be
// needed to satisfy a reader already executing on either of these workers.
class WorkerGate {
    struct State {
        std::promise<void> release;
        std::shared_future<void> allowed = release.get_future().share();
        std::array<std::promise<void>, 2> arrived;
    };

  public:
    using Copies = std::array<std::shared_ptr<weights::RoutedBackupHostCopy>, 2>;
    explicit WorkerGate(Copies work = {});
    ~WorkerGate() noexcept;
    void open();

  private:
    void release();
    void close() noexcept;
    std::shared_ptr<State> state_ = std::make_shared<State>();
    Copies work_;
    std::array<std::future<void>, 2> finished_;
    bool opened_ = false;
};

DenseTensor host(std::size_t bytes, int value, bool pinned = false);
bool all(const DenseTensor& tensor, std::uint8_t value);

void readable_before_gpu_retirement(Device device, bool staged);
void cpu_lease_after_backup(Device device);
void role_slot_permutation(Device device, unsigned backed, bool identity, bool fail_publish);
void prefill_nonmonotonic_slots(Device device, bool overlap);
void exchanges(Device device, bool destroy_pending);
void retired_slot_tickets(Device device);
void idle_packet_admission(Device device);
void reclaim_completed_upload_source(Device device, bool mapped);
void idle_packet_completion(Device device);
void idle_packet_small_then_large(Device device);
void backup_packet_capacity(Device device, bool pinned_backup, bool enough_room);
void backup_allocation_padding(Device device, bool enough_room);
} // namespace cuda::test::routed_backup_detail
} // namespace tyloi
