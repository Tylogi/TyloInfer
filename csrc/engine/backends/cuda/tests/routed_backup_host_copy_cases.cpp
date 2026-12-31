#include "routed_expert_cases.h"
#include "routed_backup_fixture.h"
#include "engine/backends/cuda/executor/residency/admission_support.h"
#include "engine/backends/cuda/executor/residency/admission_exchange.h"
#include "engine/backends/cuda/executor/residency/admission_plan.h"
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

tensor::DenseTensor host(std::size_t bytes, int value, bool pinned) {
    return cuda::full({static_cast<std::int64_t>(bytes)}, value,
                      tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kUInt8).pinned_memory(pinned));
}
bool all(const tensor::DenseTensor& tensor, std::uint8_t value) {
    const auto cpu = tensor.is_cpu() ? tensor : tensor.cpu();
    return std::all_of(cpu.data_ptr<std::uint8_t>(), cpu.data_ptr<std::uint8_t>() + cpu.nbytes(),
                       [&](auto byte) { return byte == value; });
}

void fail_copy(const std::vector<memory::HostCopy>&) { throw std::runtime_error("injected backup CPU copy failure"); }

void worker_cooperation_and_failure(tensor::Device device) {
    const auto make_copy = [&] {
        const auto payload = cuda::full({64}, 37, tensor::TensorOptions{}.device(device).dtype(tensor::kUInt8));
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

void exchanges(tensor::Device device, bool destroy_pending) {
    using Admission = weights::RoutedAdmission;
    auto admission = std::make_unique<Admission>();
    auto large = std::make_shared<tensor::DenseTensor>(host(4096, 65));
    auto incoming = std::make_shared<tensor::DenseTensor>(host(256, 73));
    auto next = std::make_shared<tensor::DenseTensor>(host(256, 91));
    std::shared_ptr<const tensor::DenseTensor> recovered;
    std::weak_ptr<tensor::DenseTensor> backup_owner;
    tensor::DenseTensor slot, backup_target, saved_staging;
    std::vector<Admission::Change> published;
    const auto retain = [&](const Admission::Image& image) {
        const auto source = image.key == 1
                                ? (recovered ? recovered : large)
                                : std::shared_ptr<const tensor::DenseTensor>(image.key == 2 ? incoming : next);
        return Admission::Source{source->data_ptr<std::byte>(), nullptr, source};
    };
    const auto allocate_backup = [&](const Admission::Image& image) {
        auto value = std::make_shared<tensor::DenseTensor>(host(image.bytes, 0xa5));
        backup_owner = value;
        backup_target = *value;
        return Admission::Backup{image.key, *value, value, {}, false};
    };
    const auto publish = [&](std::span<const Admission::Change> changes) {
        published.assign(changes.begin(), changes.end());
        slot = changes.front().target;
    };
    const auto submit = [&](std::uint64_t key, std::uint64_t old, bool backed, bool initial) {
        std::array<Admission::Candidate, 2> candidates;
        candidates[0] = {0, std::size_t(key), 10.f, true, {}};
        candidates[0].images.push_back({key, initial ? 4096u : 256u, 4096, true, false});
        candidates[1] = {0, std::size_t(old), 0.f, false, {}};
        candidates[1].images.push_back({old, 256, 4096, backed, false, true, true});
        const auto count = initial ? 1u : 2u;
        const auto bytes = admission->admit(
            std::span{candidates}.first(count), device, initial ? 4096 : 0, initial ? 4096 : 0, 1u << 20, 1u << 20,
            retain, [&](const auto&) { return slot; }, allocate_backup, publish, [](const auto&) {}, 1, !initial, 0,
            1u << 20, [](auto, const auto&) { return std::array<std::size_t, 3>{1u << 20, 1u << 20, 0}; },
            [](auto&) {});
        require(bytes == (initial ? 4096 : 256), "shared backup fixture did not submit its expert image");
        published.front().ready->wait();
    };
    submit(1, 0, true, true);
    admission->collect([](const auto&) { return true; });
    WorkerGate gate;
    submit(2, 1, false, false);
    require(admission->backup_images().size() == 1 && admission->backup_images()[0].host_copy &&
                !admission->backup_images()[0].host_copy->ready() && all(backup_target, 0xa5),
            "GPU completion exposed a CPU backup before copying its staged bytes");
    saved_staging = admission->backup_images()[0].staging;
    const auto cpu_tail = admission->backup_images()[0].host_copy;
    int publications = 0;
    admission->collect([&](const auto&) {
        ++publications;
        return true;
    });
    require(!publications, "collect published a queued CPU backup");
    require(admission->reclaim_idle_packets(4096) == 0,
            "pressure reclaimed a packet before its queued CPU copy completed");
    if (destroy_pending) {
        admission.reset();
        require(all(backup_target, 65), "admission teardown did not cooperatively finish its queued backup");
        require(backup_owner.expired(), "a queued completed task still retained its backup payload owner");
        require(cpu_tail->ready() && !cpu_tail->reusable(),
                "cooperative completion released its slot ticket before the queued task retired");
    } else {
        // GPU-ready slot zero still belongs to its pending CPU tail. The next
        // exchange must use another slot without overwriting the old staging.
        submit(3, 2, true, false);
        require(!admission->backup_images()[0].host_copy->ready() && all(backup_target, 0xa5) &&
                    all(slot.narrow(0, 0, 256), 91),
                "slot reuse ran or overwrote an unrelated pending backup");
        std::vector<std::shared_ptr<const weights::RoutedLayerUpload>> dependencies;
        recovered = std::static_pointer_cast<const tensor::DenseTensor>(admission->backup_source(1, &dependencies));
        require(recovered && all(*recovered, 65) && dependencies.empty(),
                "immediate backup read returned an incomplete pageable target");
        submit(1, 3, true, false);
        require(all(slot.narrow(0, 0, 256), 65), "a second exchange could not restore its original GPU bytes");
        admission->collect([&](const auto&) {
            ++publications;
            return true;
        });
        require(publications == 1, "completed CPU backup was not published exactly once");
    }
    // A queued task must observe the run-once completion after its reader or
    // destructor claimed the copy. Poisoning staging cannot change the target.
    std::memset(saved_staging.data_ptr(), 0xe7, saved_staging.nbytes());
    gate.open();
    await([&] { return cpu_tail->reusable(); }, "queued backup task did not acknowledge its retirement");
    require(all(backup_target, 65), "queued backup task copied a second time after cooperative completion");
}

void retired_slot_tickets(tensor::Device device) {
    using Admission = weights::RoutedAdmission;
    Admission admission;
    const auto source = std::make_shared<tensor::DenseTensor>(host(4096, 65));
    std::map<std::uint64_t, tensor::DenseTensor> resident;
    std::vector<Admission::Change> published;
    std::vector<std::shared_ptr<weights::RoutedBackupHostCopy>> tails;
    std::vector<tensor::DenseTensor> targets;
    std::size_t publications = 0, retained = 0;
    const auto submit = [&](std::uint64_t key, std::uint64_t victim, std::size_t bytes, std::size_t groups = 1) {
        std::array<Admission::Candidate, 2> candidates;
        candidates[0] = {0, std::size_t(key), 10.f, true, {}};
        candidates[0].images.push_back({key, bytes, 4096, true, false});
        candidates[1] = {0, std::size_t(victim), 0.f, false, {}};
        candidates[1].images.push_back({victim, 256, 4096, false, false, true, true});
        published.clear();
        return admission.admit(
            std::span{candidates}.first(victim ? 2 : 1), device, victim ? 0 : 4096, victim ? 0 : 4096, 1u << 20,
            1u << 20,
            [&](const auto&) {
                ++retained;
                return Admission::Source{source->data_ptr<std::byte>(), nullptr, source};
            },
            [&](const auto& image) { return resident.at(image.key); },
            [&](const auto& image) {
                auto target = std::make_shared<tensor::DenseTensor>(host(image.bytes, 0xa5));
                return Admission::Backup{image.key, *target, target, {}, false};
            },
            [&](std::span<const Admission::Change> changes) {
                published.assign(changes.begin(), changes.end());
                for (const auto& change : changes) {
                    ++publications;
                    if (change.outgoing)
                        resident.erase(change.outgoing);
                    resident[change.incoming] = change.target;
                }
            },
            [](const auto&) {}, groups, victim != 0, 0, 1u << 20,
            [](auto, const auto&) { return std::array<std::size_t, 3>{1u << 20, 1u << 20, 0}; }, [](auto&) {});
    };
    WorkerGate gate;
    for (std::size_t i = 0; i < weights::routed_upload_slots; ++i) {
        const auto old = std::uint64_t(2 * i + 1), next = old + 1;
        require(submit(old, 0, 4096) == 4096, "ticket fixture could not prime its next upload packet");
        published.front().ready->wait();
        admission.collect([](const auto&) { return true; });
        require(submit(next, old, 256) == 256, "ticket fixture could not stage its next backup");
        published.front().ready->wait();
        require(!admission.backup_images().empty(), "ticket fixture did not retain its outgoing image");
        const auto& backup = admission.backup_images().back();
        require(backup.host_copy && backup.staging.defined(), "ticket fixture did not use a staged CPU backup");
        tails.push_back(backup.host_copy);
        targets.push_back(backup.target);
        tails.back()->finish();
        require(tails.back()->ready() && !tails.back()->reusable() && all(targets.back(), 65),
                "foreground completion retired a still queued backup task");
        admission.retire_upload(published.front().ready);
        admission.collect([](const auto&) { return true; });
        require(admission.backup_images().empty() && !tails.back()->reusable(),
                "retiring an upload or publishing its backup discarded the queued task ticket");
    }
    auto packet = host(4096, 0, true);
    require(!admission.reuse_upload_packet(packet) && admission.reclaim_idle_packets(4096) == 0,
            "pressure reused a slot before its queued task acknowledged retirement");
    const auto old_publications = publications, old_retained = retained;
    // A fresh 768-byte packet rounds to 1024, leaving room for this backup.
    // Reusing an unacknowledged slot here would enqueue a fourth CPU tail.
    require(submit(100, 2 * weights::routed_upload_slots, 768) == 0,
            "three unacknowledged slots admitted a fourth staged backup");
    require(submit(101, 0, 4096, SIZE_MAX) == 0, "forced refill reused a slot with an unacknowledged CPU task");
    require(publications == old_publications && retained == old_retained,
            "blocked slot admission retained sources or published weights");
    gate.open();
    await([&] { return std::ranges::all_of(tails, [](const auto& copy) { return copy->reusable(); }); },
          "retired slot tickets did not receive their worker acknowledgments");
    require(submit(100, 2 * weights::routed_upload_slots, 768) == 768, "acknowledged slots did not become reusable");
    published.front().ready->wait();
    require(!admission.backup_images().empty(), "acknowledged slot did not retain its outgoing image");
    const auto next_tail = admission.backup_images().back().host_copy;
    require(bool(next_tail), "acknowledged slot did not stage its new backup");
    next_tail->finish();
    await([&] { return next_tail->reusable(); }, "replacement backup task did not retire");
    admission.collect([](const auto&) { return true; });
    for (const auto& target : targets)
        require(all(target, 65), "slot retirement changed a completed backup payload");
}
} // namespace routed_backup_detail

void verify_routed_backup_host_copy(tensor::Device device) {
    using routed_backup_detail::BackupTarget;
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
    routed_backup_detail::backup_packet_capacity(device, BackupTarget::pageable, true);
    routed_backup_detail::backup_packet_capacity(device, BackupTarget::pageable, false);
    routed_backup_detail::backup_packet_capacity(device, BackupTarget::pinned, false);
    routed_backup_detail::backup_packet_capacity(device, BackupTarget::padded, false);
    routed_backup_detail::backup_packet_capacity(device, BackupTarget::padded, true);
    routed_backup_detail::worker_cooperation_and_failure(device);
    std::cout << "Shared staged backup CPU completion, slot ownership, cooperative workers and failure PASS\n";
}
} // namespace tyloi::cuda::test
