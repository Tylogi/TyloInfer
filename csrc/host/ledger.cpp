#include "ledger.h"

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

planning::Result Ledger::plan(planning::Request request, const std::string& id, const rpc::HardwareInfo& sample) {
    std::lock_guard lock(mutex_);
    auto& hw = request.hardware;
    const bool admission = !id.empty();
    if (!hw.devices.empty() &&
        std::all_of(hw.devices.begin(), hw.devices.end(), [](const auto& d) { return d.unified; }))
        hw.unified = true;
    // A live worker is included in the OS free count. Only its measured
    // allocation can be credited back to a replacement on that worker.
    Reservation resident;
    if (admission) {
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
        if (key == id)
            continue;
        charge(hw.reserved_ram_bytes, reservation.active ? reservation.pending_ram : reservation.ram);
        if (!reservation.active)
            charge(hw.reserved_ssd_bytes, reservation.disk);
        if (!hw.unified)
            for (auto& device : hw.devices) {
                auto at = reservation.devices.find(device.id);
                if (at != reservation.devices.end())
                    charge(device.reserved_bytes, reservation.active ? reservation.pending_per_device : at->second);
            }
    }
    const bool unified = hw.unified;
    auto result = planning::plan(std::move(request));
    if (admission && result.blocking_reasons.empty()) {
        Reservation next;
        next.ram = result.required_ram_bytes;
        next.disk = result.ssd_required_bytes.value_or(0);
        next.unified = unified;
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
    // A failed sample must not release the admission or a successful budget increase.
    const bool sampled = !measured.empty();
    for (auto& [device, bytes] : entry.devices) {
        const auto it =
            std::find_if(measured.begin(), measured.end(), [&](const auto& m) { return m.first == device; });
        if (it != measured.end())
            bytes = it->second;
        else
            charge(bytes, entry.pending_per_device);
    }
    if (sampled) {
        entry.ram = ram;
        if (entry.unified)
            for (const auto& [_, bytes] : measured)
                charge(entry.ram, bytes);
    } else {
        charge(entry.ram, entry.pending_ram);
    }
    entry.pending_ram = entry.pending_per_device = 0;
    entry.active = true;
}

bool Ledger::reserve_budget(const std::string& id, const rpc::HardwareInfo& sample, std::uint64_t gpu,
                            std::uint64_t ram) {
    std::lock_guard lock(mutex_);
    const auto found = entries_.find(id);
    if (found == entries_.end() || !found->second.active)
        return false;
    auto& entry = found->second;
    if (entry.unified) {
        if (gpu > std::numeric_limits<std::uint64_t>::max() - ram)
            return false;
        ram += gpu;
        gpu = 0;
    }
    // OS free counts already exclude active allocations, but not in-flight growth.
    const auto fits = [&](const std::string& device, std::optional<std::uint64_t> free,
                          std::optional<std::uint64_t> total, std::uint64_t growth) {
        auto remaining = total.value_or(std::numeric_limits<std::uint64_t>::max());
        auto available = free.value_or(remaining);
        for (const auto& [_, other] : entries_) {
            if (!device.empty() && !other.devices.contains(device))
                continue;
            const auto used = device.empty() ? other.ram : other.devices.at(device);
            const auto pending = device.empty() ? other.pending_ram : other.pending_per_device;
            remaining -= std::min(remaining, used);
            remaining -= std::min(remaining, pending);
            available -= std::min(available, other.active ? pending : used);
        }
        return growth <= std::min(remaining, available);
    };
    if (ram && (!fits({}, sample.available_ram_bytes, sample.total_ram_bytes, ram) ||
                !fits({}, sample.commit_available_bytes, sample.commit_limit_bytes, ram)))
        return false;
    if (gpu && entry.devices.empty())
        return false;
    const auto count = entry.devices.size();
    const auto share = gpu ? gpu / count + (gpu % count != 0) : 0;
    if (share) {
        for (const auto& [id, _] : entry.devices) {
            const auto device = std::find_if(sample.devices.begin(), sample.devices.end(),
                                             [&](const auto& item) { return item.id == id; });
            if (device == sample.devices.end() || !fits(id, device->available_bytes, device->total_bytes, share))
                return false;
        }
    }
    entry.pending_ram = ram;
    entry.pending_per_device = share;
    return true;
}

void Ledger::rollback_budget(const std::string& id) {
    std::lock_guard lock(mutex_);
    auto& entry = entries_.at(id);
    entry.pending_ram = entry.pending_per_device = 0;
}

void Ledger::release(const std::string& id) {
    std::lock_guard lock(mutex_);
    entries_.erase(id);
}
} // namespace tyloi::host
