#include "routed_expert_cases.h"
#include "routed_backup_fixture.h"
#include "engine/weights/cache/routed_admission.h"
#include "engine/memory/host.h"

#include <algorithm>
#include <iostream>

namespace tyloi::cuda::test {
namespace routed_backup_detail {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

WorkerGate::WorkerGate(Copies work) : work_(std::move(work)) {
    try {
        for (std::size_t i = 0; i < finished_.size(); ++i) {
            auto arrived = state_->arrived[i].get_future();
            std::packaged_task<void()> job([state = state_, copy = work_[i], i] {
                state->arrived[i].set_value();
                require(state->allowed.wait_for(std::chrono::seconds(30)) == std::future_status::ready,
                        "prefetch gate was not released");
                if (copy)
                    copy->finish();
            });
            finished_[i] = job.get_future();
            weights::submit_weight_prefetch(std::move(job));
            require(arrived.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                    "prefetch gate did not acquire its worker");
            arrived.get();
        }
    } catch (...) {
        close();
        throw;
    }
}
WorkerGate::~WorkerGate() noexcept { close(); }
void WorkerGate::open() {
    release();
    bool timed_out = false;
    std::exception_ptr error;
    for (auto& result : finished_)
        if (result.valid()) {
            if (result.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                timed_out = true;
                // Rescue unclaimed copies before reporting a worker regression.
                for (const auto& copy : work_)
                    if (copy)
                        copy->try_run();
                if (result.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                    // A failed rescue must not hang the process-wide pool's teardown.
                    std::fputs("prefetch test worker remained blocked after release and rescue\n", stderr);
                    std::terminate();
                }
            }
            try {
                result.get();
            } catch (...) {
                if (!error)
                    error = std::current_exception();
            }
        }
    require(!timed_out, "prefetch callers did not finish within their bounded wait");
    if (error)
        std::rethrow_exception(error);
}

void WorkerGate::release() {
    if (!opened_) {
        opened_ = true;
        state_->release.set_value();
    }
}
void WorkerGate::close() noexcept {
    try {
        open();
    } catch (...) {
    }
}

DenseTensor host(std::size_t bytes, int value, bool pinned) {
    return cuda::full({static_cast<std::int64_t>(bytes)}, value,
                      TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(pinned));
}
bool all(const DenseTensor& tensor, std::uint8_t value) {
    const auto cpu = tensor.is_cpu() ? tensor : tensor.cpu();
    return std::all_of(cpu.data_ptr<std::uint8_t>(), cpu.data_ptr<std::uint8_t>() + cpu.nbytes(),
                       [&](auto byte) { return byte == value; });
}

void fail_copy(const std::vector<HostCopy>&) { throw std::runtime_error("injected backup CPU copy failure"); }

void worker_cooperation_and_failure(Device device) {
    const auto make_copy = [&] {
        const auto payload = cuda::full({64}, 37, TensorOptions{}.device(device).dtype(kUInt8));
        auto staged = host(64, 0, true);
        auto target = host(64, 0xa5);
        auto progress = std::make_shared<weights::RoutedResidentUpload>(1);
        const auto stream = current_stream(device.index).stream();
        TYLOINFER_NATIVE_CUDA_CHECK(
            cudaMemcpyAsync(staged.data_ptr(), payload.data_ptr(), 64, cudaMemcpyDeviceToHost, stream));
        progress->record(0, stream);
        progress->wait(0);
        auto ready = std::make_shared<weights::RoutedLayerUpload>(weights::RoutedLayerUpload{progress, 0});
        return std::pair{std::make_shared<weights::RoutedBackupHostCopy>(
                             ready, std::vector<weights::RoutedBackupHostCopy::Copy>{{staged, target, {}}}),
                         target};
    };
    auto first = make_copy(), second = make_copy();
    std::array<std::shared_ptr<weights::RoutedBackupHostCopy>, 2> work{first.first, second.first};
    WorkerGate callers(work);
    for (const auto& copy : work)
        weights::submit_routed_backup_host_copy(copy);
    callers.open();
    await([&] { return std::ranges::all_of(work, [](const auto& copy) { return copy->reusable(); }); },
          "cooperative worker copies did not acknowledge their queued tasks");
    require(all(first.second, 37) && all(second.second, 37), "cooperative prefetch copies changed payload bytes");
    auto failed = make_copy();
    failed.first->try_run(fail_copy);
    bool propagated = false;
    try {
        failed.first->finish();
    } catch (const std::runtime_error& error) {
        propagated = std::string(error.what()) == "injected backup CPU copy failure";
    }
    require(propagated && all(failed.second, 0xa5), "failed CPU backup published or hid its source error");
    weights::RoutedAdmission::Backup backup{7, failed.second, {}, {}, false};
    backup.host_copy = failed.first;
    bool refused = false;
    try {
        backup.publish_staged();
    } catch (const std::runtime_error&) {
        refused = true;
    }
    require(refused, "failed backup became visible to an immediate source reader");
}
} // namespace routed_backup_detail

void verify_routed_backup_host_copy(Device device) {
    routed_backup_detail::readable_before_gpu_retirement(device, true);
    routed_backup_detail::readable_before_gpu_retirement(device, false);
    routed_backup_detail::cpu_lease_after_backup(device);
    for (const unsigned backed : {0u, 2u, 7u}) {
        routed_backup_detail::role_slot_permutation(device, backed, false, false);
        routed_backup_detail::role_slot_permutation(device, backed, false, true);
    }
    routed_backup_detail::role_slot_permutation(device, 2u, true, false);
    routed_backup_detail::prefill_nonmonotonic_slots(device, false);
    routed_backup_detail::prefill_nonmonotonic_slots(device, true);
    routed_backup_detail::exchanges(device, false);
    routed_backup_detail::exchanges(device, true);
    routed_backup_detail::retired_slot_tickets(device);
    routed_backup_detail::idle_packet_admission(device);
    routed_backup_detail::reclaim_completed_upload_source(device, false);
    routed_backup_detail::reclaim_completed_upload_source(device, true);
    routed_backup_detail::idle_packet_completion(device);
    routed_backup_detail::idle_packet_small_then_large(device);
    routed_backup_detail::backup_packet_capacity(device, false, true);
    routed_backup_detail::backup_packet_capacity(device, false, false);
    routed_backup_detail::backup_packet_capacity(device, true, false);
    routed_backup_detail::backup_allocation_padding(device, false);
    routed_backup_detail::backup_allocation_padding(device, true);
    routed_backup_detail::worker_cooperation_and_failure(device);
    std::cout << "Shared staged backup CPU completion, slot ownership, cooperative workers and failure PASS\n";
}
} // namespace tyloi::cuda::test
