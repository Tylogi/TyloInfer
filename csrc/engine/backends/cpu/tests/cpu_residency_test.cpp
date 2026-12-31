#include "tests/support/check.h"
#include "engine/backends/cpu/executor/executor.h"
#include "engine/weights/loader.h"
#include "engine/weights/memory.h"
#include "engine/weights/tables/rows.h"

#include <cstring>
#include <stdexcept>

using tyloi::test::require;

namespace {
using namespace tyloi;

class Matrix final : public weights::Source {
    std::vector<weights::TensorMetadata> records{{"m", "F32", "F32", std::vector<std::int64_t>{2, 1}, 28}};
    std::vector<std::filesystem::path> paths;
    std::vector<std::string> names;
    std::unordered_map<std::string, std::string> meta;

  public:
    const std::vector<std::filesystem::path>& source_paths() const noexcept override { return paths; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override { return meta; }
    const std::vector<weights::TensorMetadata>& tensors() const noexcept override { return records; }
    const weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        return name == "m" ? &records.front() : nullptr;
    }
    const std::vector<std::string>& assets() const noexcept override { return names; }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override { throw std::out_of_range("no assets"); }
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* out, std::size_t size) const override {
        const std::uint32_t data[]{2, 2, 0, 1, 0, 0x3f800000, 0x40000000};
        require(name == "m" && offset <= sizeof(data) && size <= sizeof(data) - offset);
        std::memcpy(out, reinterpret_cast<const std::byte*>(data) + offset, size);
    }
};
} // namespace
int main() {
    cpu::Executor executor;
    auto scope = executor.enter();
    auto& residency = executor.residency();
    residency.begin_load();
    residency.configure(4096, {}, false, {});
    {
        auto failed = residency.begin_source_registration();
        try {
            auto nested = residency.begin_source_registration();
            require(false);
        } catch (const std::logic_error&) {
        }
    }
    auto retry = residency.begin_source_registration();
    retry.commit();
    auto registration = residency.begin_source_registration();
    Matrix matrix;
    weights::Loader loader(matrix, residency, {}, {});
    weights::Memory ledger;
    weights::LoadScope loading(ledger);
    auto value = loader.native("m");
    require(ledger.resident_bytes() == 8);
    ledger.observe(value);
    require(ledger.resident_bytes() == 8);
    auto row = weights::read_rows(matrix, "m", 1, 1);
    require(row.size(0) == 1 && *row.dense().data_ptr<float>() == 2.f);
    registration.commit();
    const tyloi::tensor::Device cpu{};
    const auto before_limit = executor.memory({&cpu, 1}).front();
    require(before_limit.device == tyloi::tensor::Device{} && before_limit.resident > 0 && before_limit.available > 0 &&
            before_limit.allocatable > 0 && before_limit.limit == 0);
    executor.set_memory_limit(cpu, 1);
    const auto limited = executor.memory({&cpu, 1}).front();
    require(limited.limit == 1 && limited.resident == limited.allocated && limited.allocatable == 0);
    executor.reclaim(cpu);
    auto timer = executor.timer();
    timer->stop();
    require(timer->elapsed_ms() >= 0);
    try {
        auto graph = executor.graph();
        (void)graph;
        require(false);
    } catch (const std::logic_error&) {
    }
    executor.drain();
    require(residency.budget() == 4096);
    executor.clear();
    require(residency.empty() && residency.budget() == 0);
}
