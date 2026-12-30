#include "ledger.h"
#include "hardware.h"

#include <algorithm>
#include <limits>

namespace tyloi::host {
namespace {
void charge(std::uint64_t& total, std::uint64_t bytes) {
    if (bytes > std::numeric_limits<std::uint64_t>::max() - total)
        throw std::invalid_argument("Reservation exceeds address space");
    total += bytes;
}
} // namespace

planning::Result Ledger::plan(planning::Request request, const std::string& id) {
    std::lock_guard lock(mutex_);
    auto& hw = request.hardware;
    const bool admission = !id.empty();
    // A live worker is included in the OS free count. Only its measured
    // allocation can be credited back to a replacement on that worker.
    Reservation resident;
    if (admission) {
        const auto sample = sample_hardware();
        if (sample.devices.size() != hw.devices.size())
            throw planning::Error("hardware_stale", "Device list changed during admission");
        for (const auto& [key, entry] : entries_) {
            if (entry.active && key != id) {
                charge(resident.ram, entry.ram);
                for (const auto& [device, bytes] : entry.devices)
                    charge(resident.devices[device], bytes);
            }
        }
        const auto previous = entries_.find(id);
        const auto* old = previous == entries_.end() ? nullptr : &previous->second;
        auto available = [](std::optional<std::uint64_t> free, std::optional<std::uint64_t> total, std::uint64_t used,
                            std::uint64_t credit) {
            if (free) {
                charge(*free, credit);
                if (total)
                    *free = std::min(*free, *total - std::min(*total, used));
            }
            return free;
        };
        const auto ram = old ? old->ram : 0;
        hw.available_ram_bytes = available(sample.available_ram_bytes, sample.total_ram_bytes, resident.ram, ram);
        hw.commit_available_bytes =
            available(sample.commit_available_bytes, sample.commit_limit_bytes, resident.ram, ram);
        for (std::size_t i = 0; i < hw.devices.size(); ++i) {
            auto& device = hw.devices[i];
            const auto& actual = sample.devices[i];
            if (device.id != actual.id)
                throw planning::Error("hardware_stale", "Device changed during admission");
            const auto credit = old && old->devices.contains(device.id) ? old->devices.at(device.id) : 0;
            device.available_bytes =
                available(actual.available_bytes, actual.total_bytes, resident.devices[device.id], credit);
        }
    }
    for (const auto& [key, reservation] : entries_) {
        if (key == id || reservation.active)
            continue;
        charge(hw.reserved_ram_bytes, reservation.ram);
        charge(hw.reserved_ssd_bytes, reservation.disk);
        if (!hw.unified)
            for (auto& device : hw.devices) {
                auto at = reservation.devices.find(device.id);
                if (at != reservation.devices.end())
                    charge(device.reserved_bytes, at->second);
            }
    }
    const bool unified = hw.unified;
    auto result = planning::plan(std::move(request));
    if (admission && result.blocking_reasons.empty()) {
        Reservation next;
        next.ram = result.required_ram_bytes;
        next.disk = result.ssd_required_bytes.value_or(0);
        if (!unified)
            for (const auto& device : result.devices)
                next.devices[device.id] = device.total_required_bytes;
        entries_.insert_or_assign(id, std::move(next));
    }
    return result;
}

void Ledger::calibrate(const std::string& id, const rpc::DeviceBytes& measured, std::uint64_t ram) {
    std::lock_guard lock(mutex_);
    auto& entry = entries_.at(id);
    if (!entry.active) {
        entry.ram = 0;
        for (auto& [_, bytes] : entry.devices)
            bytes = 0;
    }
    for (const auto& [device, bytes] : measured)
        if (entry.devices.contains(device))
            entry.devices[device] = bytes;
    if (ram)
        entry.ram = ram;
    entry.active = true;
}

void Ledger::release(const std::string& id) {
    std::lock_guard lock(mutex_);
    entries_.erase(id);
}
} // namespace tyloi::host
