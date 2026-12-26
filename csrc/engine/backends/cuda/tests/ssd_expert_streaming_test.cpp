#include "execution_fixture.h"
#include "routed_transfer_phase_test.h"
#include "routed_failure_lifetime_test.h"
#include "routed_prefill_admission_test.h"
#include "routed_speculative_contract_test.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/copy_batch.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/activation.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/models/common/ffn.h"
#include "engine/models/source/model.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_images.h"
#include "engine/weights/encoding/mfe.h"
#include "engine/weights/format.h"
#include "engine/weights/encoding/quant/nint_blob.h"
#include "engine/weights/moe/batch.h"
#include "engine/weights/moe/image_provider.h"
#include "engine/weights/moe/host/arena.h"
#include "engine/weights/moe/prepare/quant_range_source.h"
#include "engine/weights/moe/residency/kv_expert_loan.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace tb = tyloi::cuda;
using tyloi::DenseTensor;
using tyloi::Tensor;

void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void check_packed_metadata() {
    // The bit decoder is private to the NINT codec. Exercise it through the
    // public unpacker, including both adjacent metadata streams and Q bytes.
    for (int bits = 1; bits <= 8; ++bits)
        for (std::size_t count = 0; count <= 257; ++count) {
            std::vector<std::uint8_t> blob{1, std::uint8_t(bits)}, scales(count), minima(count);
            const auto append = [&]<class T>(T value) {
                const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
                blob.insert(blob.end(), bytes, bytes + sizeof(value));
            };
            append(std::int32_t(1));
            append(std::int32_t(0));
            append(std::int32_t(count));
            append(std::uint32_t(2));
            append(std::int64_t(1));
            append(std::int64_t(count));
            append(std::uint32_t(1));
            append(std::uint32_t(count));
            append(std::uint16_t(0x3c00));
            append(std::uint16_t(0));
            const auto metadata_start = blob.size(), packed_bytes = (count * bits + 7) / 8;
            for (std::size_t i = 0; i < count; ++i) {
                scales[i] = std::uint8_t((i * 13 + count * 7) & ((1u << bits) - 1));
                minima[i] = std::uint8_t((i * 7 + count * 11) & ((1u << bits) - 1));
            }
            const auto pack = [&](const std::vector<std::uint8_t>& values) {
                const auto begin = blob.size();
                blob.resize(begin + packed_bytes, 0);
                for (std::size_t i = 0; i < values.size(); ++i)
                    for (int bit = 0; bit < bits; ++bit)
                        blob[begin + (i * bits + bit) / 8] |= ((values[i] >> bit) & 1u) << ((i * bits + bit) & 7);
            };
            pack(scales);
            pack(minima);
            const std::vector<std::uint8_t> packed_q((count + 7) / 8, 0xa5);
            blob.insert(blob.end(), packed_q.begin(), packed_q.end());
            const auto original = blob;
            if (!count) {
                bool rejected = false;
                try {
                    (void)tyloi::nint::unpack(blob);
                } catch (const std::runtime_error&) {
                    rejected = true;
                }
                check(rejected && blob == original, "empty public NINT geometry was accepted or modified");
                continue;
            }
            const auto decoded = tyloi::nint::unpack(blob);
            check(decoded.sub_scale == scales && decoded.sub_min == minima &&
                      decoded.q_packed.size() == packed_q.size() + 8 &&
                      std::equal(packed_q.begin(), packed_q.end(), decoded.q_packed.begin()) &&
                      std::all_of(decoded.q_packed.begin() + packed_q.size(), decoded.q_packed.end(),
                                  [](std::uint8_t value) { return value == 0; }) &&
                      blob == original,
                  "packed metadata unpack changed values, consumed its neighbor or modified its source");
            for (const auto end :
                 {metadata_start + packed_bytes - 1, metadata_start + 2 * packed_bytes - 1, blob.size() - 1}) {
                auto truncated = blob;
                truncated.resize(end);
                const auto before = truncated;
                bool rejected = false;
                try {
                    (void)tyloi::nint::unpack(truncated);
                } catch (const std::runtime_error&) {
                    rejected = true;
                }
                check(rejected && truncated == before, "truncated packed metadata was accepted or modified");
            }
            auto trailing = blob;
            trailing.push_back(0xa5);
            bool rejected = false;
            try {
                (void)tyloi::nint::unpack(trailing);
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            check(rejected, "NINT codec silently consumed a trailing guard byte");
        }
}
void check_pinned_arena() {
    auto arena = std::make_shared<MoePinnedExpertArena>(1024);
    check(arena->largest_free_bytes() == 1024, "empty pinned arena lost its free interval size");
    auto a = arena->allocate(255), b = arena->allocate(256), c = arena->allocate(512);
    check(a && b && c && arena->used_bytes() == 1024, "pinned expert allocations were not bounded and aligned");
    check(!arena->allocate(16), "pinned expert arena exceeded its capacity");
    check(arena->largest_free_bytes() == 0, "full pinned arena reported a free interval");
    a.reset();
    c.reset();
    check(arena->largest_free_bytes() == 512, "fragmented pinned arena counted separated free intervals as contiguous");
    check(!arena->allocate(768), "pinned arena reused an interval protected by a live lease");
    b.reset();
    check(arena->largest_free_bytes() == 1024, "pinned arena free size did not follow interval coalescing");
    auto joined = arena->allocate(1024);
    check(joined && joined->data() == arena->data(), "pinned expert intervals did not coalesce");
    auto storage = arena->tensor();
    arena.reset();
    std::memset(joined->data(), 0x5a, joined->bytes());
    joined.reset();
    check(static_cast<const uint8_t*>(storage.data_ptr())[1023] == 0x5a,
          "pinned expert view outlived its storage owner");
    {
        auto fragmented = std::make_shared<MoePinnedExpertArena>(1024);
        auto x = fragmented->allocate(256), guard = fragmented->allocate(128), y = fragmented->allocate(128),
             tail = fragmented->allocate(512);
        auto* small = y->data();
        auto* large = x->data();
        x.reset();
        y.reset();
        auto picked = fragmented->allocate(128), next = fragmented->allocate(256);
        check(picked && next && picked->data() == small && next->data() == large,
              "pinned expert allocation fragmented an available larger interval");
    }
    if (tyloi::cuda::NativeDmaBatch::available()) {
        auto gpu = tb::empty({1024}, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
        void* alias = nullptr;
        TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&alias, storage.data_ptr(), 0));
        const std::vector<tyloi::cuda::DmaCopy> copies{{gpu.data_ptr(), storage.data_ptr(), 1024}};
        check(tyloi::cuda::NativeDmaBatch::submit(
                  copies, mfq_current_cuda_stream(), 1,
                  [&](const void*, std::size_t) { return reinterpret_cast<CUdeviceptr>(alias); }),
              "single merged projection bypassed the native DMA path");
        auto result = gpu.cpu().contiguous();
        check(std::memcmp(result.data_ptr(), storage.data_ptr(), 1024) == 0,
              "single native DMA copy changed the payload");
    }
}
void check_reused_expert_pages() {
    using tyloi::cuda::KvExpertLoan;
    {
        KvExpertLoan loan;
        auto memory = tb::empty({int64_t(2 * KvExpertLoan::page)},
                                tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
        loan.add(memory, 2, KvExpertLoan::page, true);
        const auto put = [&](int expert) {
            bool hit = false;
            check(loan.pin_projection(17, expert, {int64_t(KvExpertLoan::page)}, mfq_current_cuda_stream(), hit,
                                      [&](void* dst, const auto&) {
                                          TYLOINFER_CUDA_CHECK(cudaMemsetAsync(dst, expert, KvExpertLoan::page,
                                                                               mfq_current_cuda_stream()));
                                      }),
                  "forecast protection prevented an unrelated allocation");
        };
        const auto advance = [&] {
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            loan.next_packet();
        };
        put(1);
        put(2);
        advance();
        check(loan.protect_packet_fields({{17, 1, -1}, {17, 99, -1}}, true) == 1,
              "forecast protection counted a missing field");
        put(3);
        advance();
        check(loan.find_for_exchange({17, 1, 0}, KvExpertLoan::page) &&
                  !loan.find_for_exchange({17, 2, 0}, KvExpertLoan::page),
              "current allocation evicted a forecast hit");
        check(loan.reuse_stats().forecast_eviction_skips > 0, "forecast prevented no actual eviction candidate");
        put(4);
        advance();
        check(!loan.find_for_exchange({17, 1, 0}, KvExpertLoan::page), "forecast protection outlived its packet");
    }
    for (bool enabled : {false, true}) {
        KvExpertLoan loan;
        loan.set_reuse_priority(enabled);
        auto memory = tb::empty({int64_t(8 * KvExpertLoan::page)},
                                tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
        loan.add(memory, 8, KvExpertLoan::page, true);
        const auto advance = [&] {
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            loan.next_packet();
        };
        const auto put = [&](int expert, int source = 17) {
            bool hit = false;
            check(loan.pin_projection(source, expert, {int64_t(KvExpertLoan::page)}, mfq_current_cuda_stream(), hit,
                                      [&](void* dst, const auto&) {
                                          TYLOINFER_CUDA_CHECK(cudaMemsetAsync(dst, expert, KvExpertLoan::page,
                                                                               mfq_current_cuda_stream()));
                                      }),
                  "reuse cache could not allocate an unprotected page");
        };
        const auto hit = [&](int expert) {
            std::array<std::size_t, 8> offsets{};
            std::size_t bytes = 0;
            check(loan.pin_existing_projection(17, expert, {int64_t(KvExpertLoan::page)}, offsets, bytes),
                  "reuse fixture lost a hot projection");
        };
        put(1);
        put(2);
        advance();
        if (enabled) {
            loan.set_reuse_learning(false);
            hit(1);
            hit(2);
            advance();
            check(!loan.reuse_stats().promotions, "synthetic accesses promoted GPU cache entries");
            loan.set_reuse_learning(true);
        }
        hit(1);
        hit(2);
        advance();
        for (int expert = 10; expert < 42; ++expert) {
            put(expert, 99);
            advance();
        }
        check(bool(loan.find_for_exchange({17, 1, 0}, KvExpertLoan::page)) == enabled,
              "a one-use source scan displaced a protected recurring expert");
        if (!enabled)
            continue;
        auto stats = loan.reuse_stats();
        check(stats.promotions == 2 && stats.protected_pages == 2 && stats.probation_evictions > 0,
              "reuse cache did not distinguish repeat hits from one-use insertions");
        // Rejected speculative hits must not promote a cold expert.
        put(3);
        put(4);
        advance();
        loan.begin_speculative(2);
        const std::array<int32_t, 2> ids{3, 4};
        loan.next_packet();
        loan.speculative_packet({17, 18, 19}, ids.data(), 2, 1, 64);
        hit(3);
        hit(4);
        loan.commit_speculative(std::array<std::uint8_t, 2>{1, 0});
        advance();
        loan.begin_speculative(2);
        const std::array<int32_t, 2> cancelled{4, 3};
        loan.next_packet();
        loan.speculative_packet({17, 18, 19}, cancelled.data(), 2, 1, 64);
        hit(4);
        hit(3);
        loan.discard_speculative();
        advance();
        loan.begin_speculative(1);
        const int32_t rejected = 4;
        loan.next_packet();
        loan.speculative_packet({17, 18, 19}, &rejected, 1, 1, 64);
        hit(4);
        loan.commit_speculative(std::array<std::uint8_t, 1>{0});
        advance();
        for (int expert = 42; expert < 74; ++expert) {
            put(expert, 99);
            advance();
        }
        check(loan.find_for_exchange({17, 3, 0}, KvExpertLoan::page) &&
                  !loan.find_for_exchange({17, 4, 0}, KvExpertLoan::page),
              "rejected draft routes gained cache protection");
        for (int expert = 5; expert < 17; ++expert) {
            put(expert);
            advance();
            hit(expert);
            advance();
        }
        check(loan.reuse_stats().protected_pages <= 4, "reuse protection consumed the probationary space");
        loan.retire_expert(17, 16, 1);
        advance();
        check(!loan.find_for_exchange({17, 16, 0}, KvExpertLoan::page),
              "retired reused expert survived its reader fence");
        loan.ensure(8);
        check(!loan.bytes() && !loan.reuse_stats().protected_pages, "KV growth retained protected expert pages");
        const auto region = loan.add(memory, 8, KvExpertLoan::page, true, 1, true, true);
        put(1);
        advance();
        hit(1);
        advance();
        loan.set_reuse_priority(false);
        loan.set_reuse_priority(true);
        hit(1);
        advance();
        loan.remove(region);
        check(!loan.bytes() && !loan.reuse_stats().protected_pages, "removed workspace retained reused expert links");
    }
    {
        KvExpertLoan loan;
        loan.set_reuse_priority(true);
        auto memory = tb::empty({int64_t(16 * KvExpertLoan::page)},
                                tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
        loan.add(memory, 16, KvExpertLoan::page, true);
        const auto advance = [&] {
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            loan.next_packet();
        };
        const auto put = [&](int expert) {
            bool hit = false;
            check(loan.pin_projection(17, expert, {int64_t(KvExpertLoan::page)}, mfq_current_cuda_stream(), hit,
                                      [&](void* dst, const auto&) {
                                          TYLOINFER_CUDA_CHECK(cudaMemsetAsync(dst, expert, KvExpertLoan::page,
                                                                               mfq_current_cuda_stream()));
                                      }),
                  "phase-change cache could not allocate a projection");
            return hit;
        };
        for (int expert = 0; expert < 12; ++expert) {
            put(expert);
            advance();
            put(expert);
            advance();
        }
        for (int expert = 20; expert < 36; ++expert) {
            put(expert);
            advance();
        }
        int hits = 0;
        for (int round = 0; round < 4; ++round)
            for (int expert = 100; expert < 106; ++expert) {
                hits += put(expert);
                advance();
            }
        check(hits >= 12, "GPU probation cache could not learn a changed recurring working set");
    }
    {
        KvExpertLoan loan;
        const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8);
        auto first = tb::empty({int64_t(12 * KvExpertLoan::page)}, options);
        auto second = tb::empty({int64_t(8 * KvExpertLoan::page)}, options);
        loan.add(first, 12, KvExpertLoan::page, true);
        loan.add(second, 8, KvExpertLoan::page, true);
        const auto advance = [&] {
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            loan.next_packet();
        };
        const auto put = [&](int expert, int pages) {
            bool hit = false;
            check(loan.pin_projection(17, expert, {int64_t(pages * KvExpertLoan::page)}, mfq_current_cuda_stream(), hit,
                                      [&](void* dst, const auto&) {
                                          TYLOINFER_CUDA_CHECK(cudaMemsetAsync(dst, expert, pages * KvExpertLoan::page,
                                                                               mfq_current_cuda_stream()));
                                      }),
                  "fragmented expert cache could not allocate a projection");
        };
        put(1, 8);
        advance();
        put(2, 4);
        advance();
        put(3, 4);
        advance();
        put(4, 4);
        advance();
        loan.retire_expert(17, 1, 1);
        loan.retire_expert(17, 3, 1);
        advance();
        put(5, 4);
        advance();
        put(6, 8);
        advance();
        check(loan.find_for_exchange({17, 2, 0}, 4 * KvExpertLoan::page) &&
                  loan.find_for_exchange({17, 4, 0}, 4 * KvExpertLoan::page) && loan.bytes() == 20 * KvExpertLoan::page,
              "small expert used the only large hole and caused an unnecessary eviction");
    }
    for (bool forecast : {false, true}) {
        KvExpertLoan loan;
        loan.set_reuse_priority(true);
        auto memory = tb::empty({int64_t(8 * KvExpertLoan::page)},
                                tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
        loan.add(memory, 8, KvExpertLoan::page, true);
        const auto advance = [&] {
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            loan.next_packet();
        };
        const auto put = [&] {
            bool hit = false;
            check(loan.pin_projection(17, 0, {int64_t(KvExpertLoan::page)}, mfq_current_cuda_stream(), hit,
                                      [&](void* dst, const auto&) {
                                          TYLOINFER_CUDA_CHECK(
                                              cudaMemsetAsync(dst, 1, KvExpertLoan::page, mfq_current_cuda_stream()));
                                      }),
                  "protected reuse fixture could not allocate an expert");
            return hit;
        };
        check(!put(), "fresh protected reuse fixture unexpectedly hit");
        advance();
        check(loan.protect_packet_fields({{17, 0, -1}}, forecast) == 1 && !loan.reuse_stats().promotions,
              "packet protection itself learned expert reuse");
        check(put() && loan.reuse_stats().protected_pages == 1 && loan.reuse_stats().promotions == 1,
              "packet protection hid a later real reuse hit");
        check(put() && loan.reuse_stats().promotions == 1, "same-packet views counted as separate real uses");
        advance();
    }
    for (int accepted : {0, 1, 2}) {
        KvExpertLoan loan;
        loan.set_reuse_priority(true);
        auto memory = tb::empty({int64_t(8 * KvExpertLoan::page)},
                                tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
        loan.add(memory, 8, KvExpertLoan::page, true);
        loan.begin_speculative(2);
        const int32_t ids[] = {0, 0};
        loan.speculative_packet({17, 17, 17}, ids, 2, 1, 1);
        const auto put = [&] {
            bool hit = false;
            check(loan.pin_projection(17, 0, {int64_t(KvExpertLoan::page)}, mfq_current_cuda_stream(), hit,
                                      [&](void* dst, const auto&) {
                                          TYLOINFER_CUDA_CHECK(
                                              cudaMemsetAsync(dst, 1, KvExpertLoan::page, mfq_current_cuda_stream()));
                                      }),
                  "multi-row reuse fixture could not allocate an expert");
        };
        put();
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
        if (accepted)
            loan.commit_speculative(std::array<std::uint8_t, 2>{1, std::uint8_t(accepted == 2)});
        else
            loan.discard_speculative();
        check(loan.reuse_stats().protected_pages == std::size_t(accepted == 2),
              "GPU reuse learning differs from the number of accepted token uses");
        if (!accepted) {
            loan.next_packet();
            put();
            check(!loan.reuse_stats().protected_pages, "rejected insertion counted as a prior real use");
            loan.next_packet();
            put();
            check(loan.reuse_stats().protected_pages == 1, "a second real use after rejection was not learned");
        }
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    }
    std::cout << "SSD reused expert pages: scan/eviction/speculation/retirement/KV growth PASS\n";
}
std::shared_ptr<MoeQuantRangeSource> source(const std::filesystem::path& path,
                                            const std::string& name = "linear.weight") {
    auto model = tyloi::open_model_source(path.string());
    auto read = model->tensor_reader(name);
    auto store = std::make_shared<tyloi::MfeQuantExpertStore>(
        tyloi::require_tensor(*model, name).nbytes,
        [read](std::size_t offset, uint8_t* dst, std::size_t n) { read(offset, reinterpret_cast<std::byte*>(dst), n); },
        model->tensor_batch_reader(name));
    return std::make_shared<MoeQuantRangeSource>(std::move(store));
}
void check_output(const tyloi::DenseTensor& actual, const tyloi::DenseTensor& expected) {
    auto a = actual.to(tyloi::kCPU).to(tyloi::kFloat32).contiguous();
    auto e = expected.to(tyloi::kCPU).to(tyloi::kFloat32).contiguous();
    check(a.sizes() == e.sizes(), "SSD expert output shape differs");
    for (int64_t i = 0; i < a.numel(); ++i) {
        const auto x = a.data_ptr<float>()[i], y = e.data_ptr<float>()[i];
        if (!std::isfinite(x) || std::abs(x - y) > 5e-5f + .005f * std::abs(y))
            throw std::runtime_error("SSD expert result differs from full-RAM pipeline at " + std::to_string(i) +
                                     " actual=" + std::to_string(x) + " expected=" + std::to_string(y));
    }
}

struct Settings {
    std::map<std::string, std::optional<std::string>> previous;
    void set(const char* key, const std::string& value) {
        if (!previous.contains(key))
            previous.emplace(key, tb::env_value(key));
        tb::env_set(key, value.c_str());
    }
    ~Settings() {
        for (const auto& [key, value] : previous)
            if (value)
                tb::env_set(key.c_str(), value->c_str());
            else
                tb::env_clear(key.c_str());
    }
};

// Rename real checkpoint tensors without copying payloads or bypassing Loader.
// Retained source readers and the injected failure flag outlive every worker.
class FixtureSource final : public tyloi::source::Source {
    struct Entry {
        std::shared_ptr<const tyloi::source::Source> source;
        std::string original;
        int role;
    };
    std::map<std::string, Entry> entries_;
    std::vector<tyloi::TensorMetadata> tensors_;

  public:
    std::shared_ptr<std::atomic_int> fail_role = std::make_shared<std::atomic_int>(-1);
    void add(const std::filesystem::path& path, const std::string& original, const std::string& name, int role = -1) {
        std::shared_ptr<const tyloi::source::Source> source = tyloi::open_model_source(path.string());
        auto info = tyloi::require_tensor(*source, original);
        info.name = name;
        tensors_.push_back(std::move(info));
        entries_.emplace(name, Entry{std::move(source), original, role});
    }
    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> empty;
        return empty;
    }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override {
        static const std::unordered_map<std::string, std::string> empty;
        return empty;
    }
    const std::vector<tyloi::TensorMetadata>& tensors() const noexcept override { return tensors_; }
    const tyloi::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        for (const auto& item : tensors_)
            if (item.name == name)
                return &item;
        return nullptr;
    }
    TensorReader tensor_reader(std::string_view name) const override {
        const auto& entry = entries_.at(std::string(name));
        return [read = entry.source->tensor_reader(entry.original), fault = fail_role,
                role = entry.role](std::uint64_t offset, std::byte* output, std::size_t size) {
            if (role >= 0 && fault->load() == role)
                throw std::runtime_error("SSD fixture injected source failure");
            read(offset, output, size);
        };
    }
    TensorBatchReader tensor_batch_reader(std::string_view name) const override {
        const auto& entry = entries_.at(std::string(name));
        const auto batch = entry.source->tensor_batch_reader(entry.original);
        if (!batch)
            return {};
        return [batch, fault = fail_role, role = entry.role](const std::vector<tyloi::ReadSpan>& spans) {
            if (role >= 0 && fault->load() == role)
                throw std::runtime_error("SSD fixture injected source failure");
            batch(spans);
        };
    }
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                         std::size_t size) const override {
        tensor_reader(name)(offset, output, size);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> empty;
        return empty;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override {
        throw std::out_of_range("SSD fixture has no assets");
    }
};

struct Run {
    struct Layer {
        std::vector<Tensor> gate_up;
        Tensor down, shared_gate;
        tyloi::models::Mlp shared;
    };
    FixtureSource model;
    tyloi::weights::Cache owner;
    std::vector<std::shared_ptr<MoeQuantRangeSource>> sources;
    std::vector<Layer> layers;
    std::shared_ptr<tyloi::weights::RoutedExpertCache> cache;
    std::vector<const tyloi::weights::RoutedExpertBank*> banks;
    std::size_t device_budget, host_budget;
    int width = 0, experts = 0;

    Run(const std::filesystem::path& path, bool streaming, bool combined = false, const std::string& prefix = "",
        int repeats = 1) {
        const bool mixed = path.stem() == "mixed", wide = path.stem() == "phase-wide";
        device_budget = streaming ? (prefix.empty() ? ((mixed || wide) ? 512 * 1024 : 32768) : 64 << 20) : 0;
        host_budget = prefix.empty() ? (streaming ? (wide    ? 4 << 20
                                                     : mixed ? 512 * 1024
                                                             : 32768)
                                                  : (wide ? 64 : 8) << 20)
                                     : (streaming ? std::size_t(32) << 20 : std::size_t(4) << 30);
        std::vector<std::string> prefixes;
        const auto separator = prefix.find(';');
        if (separator == std::string::npos)
            prefixes.assign(repeats, prefix);
        else
            prefixes = {prefix.substr(0, separator), prefix.substr(separator + 1)};
        layers.resize(prefixes.size());
        const std::array<std::string, 3> roles{"gate", "up", "down"};
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            for (int role = 0; role < 3; ++role) {
                if (combined && role == 1) {
                    sources.push_back(sources.back());
                    continue;
                }
                const auto file = prefix.empty()
                                      ? path.parent_path() / (path.stem().string() + "-" +
                                                              std::to_string(combined && role == 0 ? 3 : role) + ".mfq")
                                      : path;
                const auto original =
                    prefix.empty() ? "linear.weight" : prefixes[layer] + "." + roles[role] + ".weight";
                sources.push_back(source(file, original));
                model.add(file, original,
                          "model.layers." + std::to_string(layer) + ".experts." + roles[role] + ".weight", role);
            }
            if (!prefix.empty()) {
                const auto shared = prefixes[layer].substr(0, prefixes[layer].size() - 8) + ".shared_expert";
                for (const auto& role : {"gate", "up", "down", "router"})
                    model.add(path, shared + "." + role + ".weight",
                              "shared." + std::to_string(layer) + "." + role + ".weight");
            }
        }
        width = sources[0]->metadata()->neuron_len;
        experts = sources[0]->metadata()->n_experts;
        Settings settings;
        settings.set("TYLOINFER_MOE_HOST_CACHE_BYTES", std::to_string(host_budget));
        settings.set("TYLOINFER_MOE_HOST_PHYSICAL_BYTES", "0");
        owner.begin_load();
        // configure(0) means automatic sizing; one byte followed by resize(0)
        // explicitly selects the all-RAM reference without a GPU cache.
        owner.configure(std::max(std::size_t(1), device_budget), {}, false, {});
        const auto loader = owner.loader(model, {}, {.target = tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device())});
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            for (int role = 0; role < 3; ++role) {
                if (combined && role == 1)
                    continue;
                auto weight =
                    loader.experts("model.layers." + std::to_string(layer) + ".experts." + roles[role] + ".weight",
                                   true, int(layer), combined && role == 0 ? "gate_up" : roles[role]);
                const auto* bank = tyloi::weights::expert_images(weight, loader.placement.target);
                check(bank && bank->valid(), "Loader did not publish a public expert image provider");
                if (!cache)
                    cache = bank->cache;
                check(bank->cache == cache, "SSD projections did not share one public cache");
                banks.push_back(bank);
                if (role == 2)
                    layers[layer].down = std::move(weight);
                else
                    layers[layer].gate_up.push_back(std::move(weight));
            }
            if (!prefix.empty()) {
                const auto name = "shared." + std::to_string(layer);
                layers[layer].shared.gate_up() = {loader.weight(name + ".gate.weight"),
                                                  loader.weight(name + ".up.weight")};
                layers[layer].shared.down() = loader.weight(name + ".down.weight");
                layers[layer].shared_gate = loader.weight(name + ".router.weight");
            }
        }
        owner.finalize();
        owner.resize(device_budget);
        check(cache && cache->budget() == device_budget, "explicit SSD GPU cache budget changed");
    }

    std::map<std::string, double> metrics() const {
        const auto values = cache->metrics();
        return {values.begin(), values.end()};
    }
    void bounded() const {
        const auto m = metrics();
        check(m.at("resident_expert_cache_bytes") <= m.at("expert_cache_budget_bytes"),
              "SSD expert cache exceeded its device budget");
        check(m.at("ram_expert_payload_bytes") <= m.at("ram_expert_cache_budget_bytes") &&
                  m.at("ram_expert_cache_budget_bytes") <= double(host_budget),
              "SSD expert LRU exceeded its RAM budget");
    }
    DenseTensor forward_layer(std::size_t layer, const DenseTensor& x, const DenseTensor& ids,
                              const DenseTensor& scores, double limit = 0) {
        auto& weights = layers.at(layer);
        tyloi::weights::ExpertBatch batch(weights.gate_up, weights.down, Tensor(ids), 0, x.size(0),
                                          tyloi::ops::MlpActivation::silu_gated, x.size(0) > 32);
        Tensor shared, logits;
        if (weights.shared.down().defined()) {
            shared = tyloi::models::mlp(weights.shared, Tensor(x));
            if (weights.shared_gate.defined())
                logits = tyloi::ops::project(Tensor(x), weights.shared_gate);
        }
        tyloi::ops::ExpertSpec spec;
        spec.layer = int(layer);
        spec.swiglu_limit = limit;
        return tyloi::ops::Ffn::combine(tyloi::ops::Ffn::routed(Tensor(x), Tensor(scores), batch, spec), Tensor(scores),
                                        shared, logits)
            .dense();
    }
    DenseTensor forward(const DenseTensor& x, const DenseTensor& ids, const DenseTensor& scores) {
        auto input = x;
        DenseTensor output;
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            output = forward_layer(layer, input, ids, scores);
            if (layer + 1 < layers.size())
                input = (tb::tanh(output) * .1).to(tyloi::kFloat16);
        }
        return output;
    }
    // Separate projections preserve the public staged activation boundaries:
    // unclipped sigmoid/product round in projection dtype; clipped math is F32.
    DenseTensor reference_layer(std::size_t layer, const DenseTensor& x, const DenseTensor& ids,
                                const DenseTensor& scores, double limit = 0) {
        const auto& weights = layers.at(layer);
        auto gate = tyloi::ops::project(Tensor(x), weights.gate_up[0], Tensor(ids)).dense();
        DenseTensor up;
        if (weights.gate_up.size() == 1) {
            const auto width = gate.size(-1) / 2;
            up = gate.slice(-1, width, 2 * width);
            gate = gate.slice(-1, 0, width);
        } else
            up = tyloi::ops::project(Tensor(x), weights.gate_up[1], Tensor(ids)).dense();
        DenseTensor hidden;
        if (limit > 0) {
            gate = tb::clamp_max(gate.to(tyloi::kFloat32), limit);
            up = tb::clamp(up.to(tyloi::kFloat32), -limit, limit);
            hidden = (tb::silu(gate) * up).to(tyloi::kFloat16).contiguous();
        } else
            hidden = ((gate * tb::sigmoid(gate)) * up).contiguous();
        const auto pairs = tyloi::ops::project(Tensor(hidden), weights.down, Tensor(ids));
        auto output = tyloi::ops::weighted_reduce(pairs, Tensor(scores)).dense();
        if (weights.shared.down().defined()) {
            auto shared = tyloi::models::mlp(weights.shared, Tensor(x)).dense();
            if (weights.shared_gate.defined())
                shared = shared * tb::sigmoid(tyloi::ops::project(Tensor(x), weights.shared_gate).dense());
            output = output + shared;
        }
        return output;
    }
    DenseTensor reference(const DenseTensor& x, const DenseTensor& ids, const DenseTensor& scores) {
        auto input = x;
        DenseTensor output;
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            output = reference_layer(layer, input, ids, scores);
            if (layer + 1 < layers.size())
                input = (tb::tanh(output) * .1).to(tyloi::kFloat16);
        }
        return output;
    }
};

template <class Function>
std::unique_ptr<tb::DecodeWindow> record(Function&& forward, DenseTensor& output, bool independent = false) {
    auto window = std::make_unique<tb::DecodeWindow>(mfq_current_cuda_stream(), false, independent);
    auto capture = window->begin_capture();
    while (capture->next()) {
        bool warm;
        try {
            output = forward();
            warm = capture->finish();
        } catch (...) {
            if (!capture->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (warm) {
            capture->pause();
            output = {};
            capture->resume();
        }
    }
    capture->complete();
    capture.reset();
    check(window->valid() && window->nodes(), "public SSD DecodeWindow did not capture GPU work");
    return window;
}

// Canonical field order is needed only by these file-codec byte assertions.
std::vector<DenseTensor> moe_cache_fields(const MixedMoePool& pool) {
    if (pool.family == MixedMoeFamily::Nint)
        return {pool.nint.q_packed, pool.nint.row_q_bits,   pool.nint.row_q_bit_offsets, pool.nint.sub_scale,
                pool.nint.sub_min,  pool.nint.neuron_scale, pool.nint.neuron_min};
    if (pool.family == MixedMoeFamily::Nint8Zero)
        return {pool.q8_zero.q_packed, pool.q8_zero.q8_zero_scale};
    if (pool.family == MixedMoeFamily::Nvq)
        return {pool.nvq.indices_packed, pool.nvq.aux_packed, pool.nvq.sub_scale_packed, pool.nvq.neuron_scale};
    if (pool.family == MixedMoeFamily::Mxfp4)
        return {pool.mxfp4.values, pool.mxfp4.scales};
    std::vector<DenseTensor> fields;
    pool.visit_tensors([&](const DenseTensor& value) { fields.push_back(value); });
    return fields;
}

void check_source_fields(const Run& candidate) {
    const auto experts = candidate.experts;
    for (const auto& quant : candidate.sources)
        for (std::size_t pool = 0; pool < quant->store().pool_count(); ++pool) {
            if (quant->metadata()->pools[pool].family != MixedMoeFamily::Nvq)
                continue;
            const auto& members = quant->store().pool_expert_ids(pool);
            if (members.size() < 2)
                continue;
            const std::vector<int> selected{members[0], members[1]};
            const auto prototype = moe_cache_fields(quant->read_expert(selected[0]));
            std::array<tyloi::DenseTensor, 4> storage, targets;
            for (int f = 0; f < 4; ++f) {
                storage[f] = tb::full({int64_t(prototype[f].nbytes() * 2 + 32)}, 0xa5,
                                      tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kUInt8));
                targets[f] = tb::from_blob(storage[f].data_ptr<uint8_t>() + 16, {prototype[f].numel() * 2},
                                           prototype[f].options());
            }
            check(quant->copy_nvq_expert_fields(selected, targets),
                  "aligned NVQ experts could not share their canonical reads");
            for (int i = 0; i < 2; ++i) {
                const auto expected =
                    moe_cache_fields(quant->decode_expert(selected[i], quant->store().read_expert(selected[i])));
                for (int f = 0; f < 4; ++f)
                    check(std::memcmp(static_cast<const uint8_t*>(targets[f].data_ptr()) + i * prototype[f].nbytes(),
                                      expected[f].data_ptr(), prototype[f].nbytes()) == 0,
                          "bulk NVQ runtime fields changed canonical bytes");
            }
            for (int f = 0; f < 4; ++f) {
                const auto* bytes = storage[f].data_ptr<uint8_t>();
                for (int i = 0; i < 16; ++i)
                    check(bytes[i] == 0xa5 && bytes[storage[f].numel() - 1 - i] == 0xa5,
                          "bulk NVQ runtime copy overwrote guards");
            }
        }
    {
        auto pageable = std::make_shared<MoeQuantRangeSource>(
            std::make_shared<tyloi::MfeQuantExpertStore>(candidate.sources[0]->store()));
        pageable->bind_pinned_arena(std::make_shared<MoePinnedExpertArena>(16));
        const auto expert = 31 % experts;
        const auto actual = moe_cache_fields(pageable->read_expert(expert));
        const auto decoded = moe_cache_fields(pageable->decode_expert(expert, pageable->store().read_expert(expert)));
        check(actual.size() == decoded.size(), "pageable expert field count differs");
        for (std::size_t f = 0; f < actual.size(); ++f)
            check(actual[f].numel() == decoded[f].numel() && actual[f].scalar_type() == decoded[f].scalar_type() &&
                      (!actual[f].numel() || !std::memcmp(actual[f].data_ptr(), decoded[f].data_ptr(),
                                                          actual[f].numel() * actual[f].element_size())),
                  "pageable expert fields changed when the pinned arena could not fit an expert");
    }
    {
        auto partial = std::make_shared<MoeQuantRangeSource>(
            std::make_shared<tyloi::MfeQuantExpertStore>(candidate.sources[0]->store()));
        const auto expert = 31 % experts;
        const auto decoded = moe_cache_fields(partial->decode_expert(expert, partial->store().read_expert(expert)));
        std::size_t largest = 0;
        for (const auto& field : decoded)
            largest = std::max(largest, std::size_t(field.nbytes()));
        auto arena = std::make_shared<MoePinnedExpertArena>((largest + 15) & ~std::size_t(15));
        partial->bind_pinned_arena(arena);
        {
            const auto actual = moe_cache_fields(partial->read_expert(expert));
            check(actual.size() == decoded.size(), "partially pinned expert lost a field");
            bool pinned = false, pageable = false;
            for (std::size_t f = 0; f < actual.size(); ++f) {
                if (!actual[f].nbytes())
                    continue;
                pinned |= actual[f].options().pinned();
                pageable |= !actual[f].options().pinned();
                check(actual[f].nbytes() == decoded[f].nbytes() &&
                          !std::memcmp(actual[f].data_ptr(), decoded[f].data_ptr(), actual[f].nbytes()),
                      "partially pinned expert changed decoded field bytes");
            }
            check(pinned && pageable && arena->used_bytes() <= arena->bytes(),
                  "fragmented expert allocation did not use bounded mixed storage");
        }
        check(arena->used_bytes() == 0, "partially pinned expert leaked field leases");
    }
}

void check_file_failure_and_hits(Run& candidate, Run& reference, tb::Executor& executor) {
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat16);
    auto input = tb::full({1, candidate.width}, .015, options);
    auto ids = tb::full({1, 2}, 31 % candidate.experts, options.dtype(tyloi::kInt32));
    auto scores = tb::full({1, 2}, .5, options.dtype(tyloi::kFloat32));
    const auto expected = reference.reference(input, ids, scores).cpu().clone();

    // The all-RAM reference has no GPU slots. Duplicate preparation must share
    // one source lease, and a subsequent preparation must not reread the file.
    const auto* bank = reference.banks.front();
    const std::array<std::int64_t, 2> repeated{31 % reference.experts, 31 % reference.experts};
    auto held = reference.cache->prepare(*bank, repeated, nullptr, false);
    held.wait();
    const auto before_hits = reference.metrics();
    auto again = reference.cache->prepare(*bank, repeated, nullptr, false);
    again.wait();
    const auto after_hits = reference.metrics();
    check(held.images[0].data_ptr() == held.images[1].data_ptr() &&
              again.images[0].data_ptr() == again.images[1].data_ptr(),
          "duplicate routes acquired more than one public image lease");
    // Public preparation counts each unique image, not each duplicate slot.
    check(after_hits.at("ssd_expert_read_count") == before_hits.at("ssd_expert_read_count") &&
              after_hits.at("ram_expert_cache_hits") == before_hits.at("ram_expert_cache_hits") + 1,
          "resident RAM hits launched source reads");
    held.retire();
    again.retire();
    held.clear();
    again.clear();

    // Empty GPU capacity first: RAM-pressure evacuation is allowed to preserve
    // an otherwise unique expert in a free GPU slot.
    executor.drain();
    candidate.cache->resize(0);
    candidate.cache->share_host(std::numeric_limits<std::size_t>::max());
    candidate.cache->share_host(0);
    check(candidate.metrics().at("ram_expert_payload_bytes") == 0, "file-failure fixture retained a warm RAM image");
    const auto before = candidate.metrics();
    candidate.model.fail_role->store(1);
    bool failed = false;
    try {
        (void)candidate.forward(input, ids, scores);
    } catch (const std::exception& error) {
        failed = std::string(error.what()).find("SSD fixture injected source failure") != std::string::npos;
        if (!failed)
            throw;
    }
    candidate.model.fail_role->store(-1);
    check(failed, "real Loader source failure was not propagated from the selected Up image");
    check(candidate.metrics().at("ssd_expert_read_count") > before.at("ssd_expert_read_count"),
          "source-failure fixture never completed its preceding Gate read");
    check_output(candidate.forward(input, ids, scores), expected);
    executor.drain();
    candidate.bounded();
    candidate.cache->resize(candidate.device_budget);

    const auto* image = candidate.banks.front();
    const std::array<std::int64_t, 1> invalid{candidate.experts};
    failed = false;
    try {
        auto result = candidate.cache->prepare(*image, invalid);
        result.wait();
    } catch (const std::out_of_range&) {
        failed = true;
    }
    check(failed, "out-of-range SSD expert ID was accepted");
    check_output(candidate.forward(input, ids, scores), expected);
    candidate.bounded();
}

void check_token_reuse(const std::filesystem::path& root, const std::string& format) {
    Run reference(root / (format + ".mfq"), false), candidate(root / (format + ".mfq"), true);
    if (format == "nvq")
        for (const auto& layer : candidate.layers)
            for (const auto* projection : {&layer.gate_up[0], &layer.gate_up[1], &layer.down}) {
                const auto* weight = projection->representation<tyloi::MfeTensor>();
                check(weight != nullptr, "raw NVQ Loader fixture lost its numerical representation");
                for (const auto& pool : weight->pools)
                    check(pool.family == MixedMoeFamily::Nvq && !pool.nvq.dense_groups,
                          "raw NVQ fixture silently used a repacked layout");
            }
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat16);
    const auto* only = tb::env_lookup("TYLOINFER_TOKEN_REUSE_TEST_ROWS");
    const auto selected_rows = only ? std::atoi(only) : 0;
    int cases = 0;
    for (int rows : {2, 3, 4, 6, 8, 16, 32})
        for (int sharing : {0, 1, 2}) {
            if (selected_rows && rows != selected_rows)
                continue;
            std::vector<float> values(rows * candidate.width);
            std::vector<std::int32_t> routes(rows * 3);
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = std::sin(float(i) * .017f) * .03f;
            for (int t = 0; t < rows; ++t)
                for (int r = 0; r < 3; ++r)
                    routes[t * 3 + r] = sharing == 0   ? r
                                        : sharing == 1 ? (t + r) % candidate.experts
                                                       : (t * 3 + r) % candidate.experts;
            if (sharing == 2)
                routes.back() = -1;
            auto input = tb::tensor(values).reshape({rows, candidate.width}).to(options);
            auto ids = tb::tensor(routes).reshape({rows, 3}).to(tyloi::kCUDA);
            auto scores = tb::full({rows, 3}, 1.f / 3, options.dtype(tyloi::kFloat32));
            check_output(candidate.forward(input, ids, scores), reference.reference(input, ids, scores));
            DenseTensor output;
            auto window = record([&] { return candidate.forward(input, ids, scores); }, output);
            for (int step = 0; step < 3; ++step) {
                input.copy_(tb::tensor(values).reshape({rows, candidate.width}).to(options) * (1.0 + .1 * step));
                const auto expected = reference.reference(input, ids, scores).cpu().clone();
                window->run();
                check_output(output, expected);
            }
            candidate.bounded();
            ++cases;
        }
    std::cout << format << "_token_reuse_cases=" << cases
              << " repeated/distinct/missing routes and public Graph numerical PASS\n";
    std::cout
        << "NOT COVERED: removed private token-group toggle and timing ablation; see arch-runtime-gap-tracker.md\n";
}

void check_clipped_pipeline(const std::filesystem::path& root, tb::Executor& executor) {
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat16);
    std::vector<float> values{-65504, -100, -11, -10, -1, -0.0f, 0, 1, 9.99f, 10, 11, 100, 65504};
    auto gate = tb::tensor(values).to(options);
    std::reverse(values.begin(), values.end());
    auto up = tb::tensor(values).to(options);
    check_output(clipped_silu_mul_cuda(gate, up, 10),
                 (tb::silu(tb::clamp_max(gate.to(tyloi::kFloat32), 10)) * tb::clamp(up.to(tyloi::kFloat32), -10, 10))
                     .to(tyloi::kFloat16));
    int cases = 0;
    for (const auto* format : {"nint", "nvq3j", "mxfp4", "mixed"}) {
        if (const auto* selected = tb::env_lookup("TYLOINFER_SSD_EXPERT_TEST_FORMAT");
            selected && std::string(selected).find(format) == std::string::npos)
            continue;
        if (!std::filesystem::exists(root / (std::string(format) + "-0.mfq")))
            continue;
        for (const bool ssd : {false, true})
            for (const double limit : {.01, 10.}) {
                Run reference(root / (std::string(format) + ".mfq"), false, false, "", 2);
                Run candidate(root / (std::string(format) + ".mfq"), ssd, false, "", 2);
                const bool mixed = std::string(format) == "mixed";
                std::array<tyloi::models::Moe, 2> layers;
                for (int layer = 0; layer < 2; ++layer) {
                    auto& model = layers[layer];
                    model.gate_up = candidate.layers[layer].gate_up;
                    model.down = candidate.layers[layer].down;
                    model.layer = layer;
                    model.top_k = 2;
                    model.swiglu_limit = limit;
                    model.routing.normalize = true;
                    model.routing.activation = tyloi::ops::RouterActivation::sqrt_softplus;
                    model.router =
                        Tensor(tb::zeros({candidate.experts, candidate.width}, options.dtype(tyloi::kFloat32)));
                    const int base = mixed ? 6 : 0;
                    model.hash_ids =
                        Tensor(tb::tensor(std::vector<std::int32_t>{base, base + 1, base + 1, base + 2, base + 2, base})
                                   .reshape({3, 2})
                                   .to(tyloi::kCUDA));
                    model.shared.swiglu_limit = limit;
                    model.shared.gate_up() = {Tensor(tb::full({16, candidate.width}, .003, options)),
                                              Tensor(tb::full({16, candidate.width}, .003, options))};
                    model.shared.down() = Tensor(tb::full({candidate.width, 16}, .003, options));
                }
                struct Replay {
                    DenseTensor input, ids, output;
                    std::unique_ptr<tb::DecodeWindow> window;
                };
                // Keep short-window graphs alive through M11/M143 and subsequent
                // cache eviction. This checks real descriptors, not private counters.
                std::map<std::pair<int, int>, std::unique_ptr<Replay>> replays;
                for (int tokens : {1, 2, 3, 4, 5, 6, 1, 11, 143, 1, 1}) {
                    tyloi::weights::Cache::Routes journal;
                    const bool speculative = ssd && tokens <= 6;
                    if (speculative)
                        journal.begin(candidate.owner, tokens);
                    for (int layer = 0; layer < 2; ++layer) {
                        std::vector<float> input(tokens * candidate.width);
                        const float amplitude = std::string(format) == "nvq3j" || mixed ? .003f : .3f;
                        for (std::size_t i = 0; i < input.size(); ++i)
                            input[i] = std::sin(float(i) * .13f) * amplitude;
                        std::vector<std::int32_t> selected(tokens * 2);
                        std::vector<std::int64_t> token_ids(tokens);
                        for (int t = 0; t < tokens; ++t) {
                            token_ids[t] = (t + tokens + layer) % 3;
                            for (int r = 0; r < 2; ++r)
                                selected[t * 2 + r] = (mixed ? 6 : 0) + int(token_ids[t] + r) % 3;
                        }
                        auto x = tb::tensor(input).reshape({tokens, candidate.width}).to(options);
                        auto ids = tb::tensor(token_ids).to(tyloi::kCUDA);
                        auto routes = tb::tensor(selected).reshape({tokens, 2}).to(tyloi::kCUDA);
                        auto scores = tb::full({tokens, 2}, .5, options.dtype(tyloi::kFloat32));
                        auto expected = reference.reference_layer(layer, x, routes, scores, limit);
                        // Independent dense shared branch, including its clamp.
                        const auto dense_gate = tyloi::ops::project(Tensor(x), layers[layer].shared.gate_up()[0])
                                                    .dense()
                                                    .to(tyloi::kFloat32);
                        const auto dense_up = tyloi::ops::project(Tensor(x), layers[layer].shared.gate_up()[1])
                                                  .dense()
                                                  .to(tyloi::kFloat32);
                        const auto hidden =
                            (tb::silu(tb::clamp_max(dense_gate, limit)) * tb::clamp(dense_up, -limit, limit))
                                .to(tyloi::kFloat16);
                        expected = (expected + tyloi::ops::project(Tensor(hidden), layers[layer].shared.down()).dense())
                                       .cpu()
                                       .clone();
                        if (tokens <= 6) {
                            auto& replay = replays[{tokens, layer}];
                            if (!replay) {
                                replay = std::make_unique<Replay>();
                                replay->input = x;
                                replay->ids = ids;
                                auto* stable = replay.get();
                                const auto learning = candidate.cache->set_learning(false);
                                try {
                                    replay->window = record(
                                        [&, stable, layer] {
                                            return tyloi::models::moe(layers[layer], Tensor(stable->input), false,
                                                                      Tensor(stable->ids))
                                                .dense();
                                        },
                                        replay->output);
                                } catch (...) {
                                    candidate.cache->set_learning(learning);
                                    throw;
                                }
                                candidate.cache->set_learning(learning);
                            } else {
                                replay->input.copy_(x);
                                replay->ids.copy_(ids);
                            }
                            replay->window->run();
                            check_output(replay->output, expected);
                        } else
                            check_output(tyloi::models::moe(layers[layer], Tensor(x), false, Tensor(ids)).dense(),
                                         expected);
                        ++cases;
                    }
                    if (speculative)
                        journal.resolve(tokens - 1, tokens == 6);
                    candidate.bounded();
                    if (tokens == 143 && ssd) {
                        executor.drain();
                        candidate.cache->resize(0);
                        candidate.cache->resize(candidate.device_budget);
                    }
                }
            }
    }
    check(cases > 0, "missing clipped FFN fixtures");
    std::cout << "clipped SSD model/Loader/ExpertBatch and retained public Graph cases=" << cases << " PASS\n";
}

void check_matrix(Run& reference, Run& candidate, const std::string& format, bool external, tb::Executor& executor,
                  int& cases) {
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat16);
    for (const int rows : {1, 2, 3, 4, 5, 6, 8, 32, 1024, 143, 1, 1024})
        for (const bool graph : {false, true}) {
            if (graph && rows > 32)
                continue;
            std::cerr << "ssd_case format=" << format << " rows=" << rows << " graph=" << graph << '\n';
            auto x = tb::zeros({rows, candidate.width}, options);
            auto ids = tb::zeros({rows, 2}, options.dtype(tyloi::kInt32));
            auto scores = tb::full({rows, 2}, .5, options.dtype(tyloi::kFloat32));
            const auto set_input = [&](int step) {
                std::vector<float> values(rows * candidate.width);
                std::vector<std::int32_t> routes(rows * 2);
                for (std::size_t i = 0; i < values.size(); ++i)
                    values[i] = (external ? .1f : .001f) * std::sin(float(i + step * 17) * .027f);
                for (int i = 0; i < rows * 2; ++i)
                    routes[i] =
                        rows > 32
                            ? (i + step * 19) % candidate.experts
                            : (31 + i % 2 + (step == 2 ? 11 : 0) + (graph && format == "phase-wide" ? rows * 2 : 0)) %
                                  candidate.experts;
                x.copy_(tb::tensor(values).reshape({rows, candidate.width}).to(options));
                ids.copy_(tb::tensor(routes).reshape({rows, 2}).to(tyloi::kCUDA));
            };
            std::vector<DenseTensor> expected;
            for (int step = 0; step < 3; ++step) {
                set_input(step);
                expected.push_back(reference.reference(x, ids, scores).cpu().clone());
            }
            DenseTensor result;
            std::unique_ptr<tb::DecodeWindow> window;
            auto mode = tb::Executor::current_ffn();
            mode.batch_serial = rows == 32;
            auto execution = executor.enter(mode);
            if (graph)
                window = record([&] { return candidate.forward(x, ids, scores); }, result, rows == 32);
            for (int step = 0; step < 3; ++step) {
                set_input(step);
                const auto before = candidate.metrics();
                if (window)
                    window->run();
                else
                    result = candidate.forward(x, ids, scores);
                check_output(result, expected[step]);
                executor.drain();
                const auto after = candidate.metrics();
                if (rows <= 32)
                    check(after.at("ssd_expert_read_count") - before.at("ssd_expert_read_count") <=
                              2 * candidate.banks.size(),
                          "one public window reread an expert for repeated token routes");
                check(after.at("ssd_expert_enabled") == 1 && after.at("ssd_expert_payload_bytes") > 0,
                      "SSD expert residency was not reported");
                candidate.bounded();
            }
            ++cases;
        }
    auto small = tb::full({1, candidate.width}, .015, options);
    auto large = tb::full({1024, candidate.width}, .015, options);
    std::vector<std::int32_t> single(10), routes(10240);
    for (std::size_t i = 0; i < single.size(); ++i)
        single[i] = (31 + int(i)) % candidate.experts;
    for (std::size_t i = 0; i < routes.size(); ++i)
        routes[i] = int(i) % candidate.experts;
    auto small_ids = tb::tensor(single).reshape({1, 10}).to(tyloi::kCUDA);
    auto large_ids = tb::tensor(routes).reshape({1024, 10}).to(tyloi::kCUDA);
    auto small_scores = tb::full({1, 10}, .1, options.dtype(tyloi::kFloat32));
    auto large_scores = tb::full({1024, 10}, .1, options.dtype(tyloi::kFloat32));
    const auto expected_small = reference.reference(small, small_ids, small_scores).cpu().clone();
    const auto expected_large = reference.reference(large, large_ids, large_scores).cpu().clone();
    DenseTensor output;
    auto retained = record([&] { return candidate.forward(small, small_ids, small_scores); }, output);
    const auto nodes = retained->nodes();
    for (int request = 0; request < 3; ++request) {
        check_output(candidate.forward(large, large_ids, large_scores), expected_large);
        executor.drain();
        candidate.cache->resize(0);
        candidate.cache->resize(candidate.device_budget);
        retained->run();
        check_output(output, expected_small);
        check(retained->nodes() == nodes, "prefill replaced the retained public DecodeWindow");
        candidate.bounded();
        cases += 2;
    }
}

int main(int argc, char** argv) try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        return 77;
    TestExecution execution;
    Settings settings;
    settings.set("TYLOINFER_MOE_SSD_EXPERTS", "1");
    settings.set("TYLOINFER_MOE_DIRECT_RAM", "1");
    check_packed_metadata();
    check_pinned_arena();
    check_reused_expert_pages();
    if (argc == 2 && std::string(argv[1]) == "--read-progress") {
        tb::test::verify_routed_transfer_phases(execution.executor);
        std::cout << "NOT COVERED: removed speculative forecast submission and priority queue; see "
                     "arch-runtime-gap-tracker.md\n";
        return 0;
    }
    check(argc == 2 || argc == 3, "expected SSD expert fixture directory or model and expert tensor prefix");
    if (argc == 3 && std::string(argv[2]) == "--mxfp4-token-reuse") {
        check_token_reuse(argv[1], "mx4");
        return 0;
    }
    if (argc == 3 && std::string(argv[2]) == "--nvq-token-reuse") {
        check_token_reuse(argv[1], "nvq");
        return 0;
    }
    if (argc == 3 && std::string(argv[2]) == "--clipped-check") {
        check_clipped_pipeline(argv[1], execution.executor);
        return 0;
    }

    tb::test::verify_routed_transfer_phases(execution.executor);
    tb::test::verify_routed_failure_lifetimes(execution.executor);
    tb::test::verify_routed_prefill_admission(execution.device);
    tb::test::verify_routed_speculative_contract(execution.device);
    if (const auto* fraction = tb::env_lookup("TYLOINFER_SSD_EXPERT_TEST_PCIE_FRACTION");
        fraction && std::stod(fraction) != 1.)
        throw std::invalid_argument(
            "legacy SSD CPU/GPU fraction ablation has no public equivalent; see arch-runtime-gap-tracker.md");
    int cases = 0;
    for (const char* format :
         {"nint", "nvq2j", "nvq3j", "nvq2j-l", "nvq2j-xl", "nvq3j-l", "nint-combined", "mixed", "phase-wide"}) {
        if (const auto* selected = tb::env_lookup("TYLOINFER_SSD_EXPERT_TEST_FORMAT");
            selected && std::string(selected) != format)
            continue;
        if (argc == 3 && std::string(format) != "nint")
            continue;
        const bool combined = std::string(format) == "nint-combined";
        const auto path = argc == 3
                              ? std::filesystem::path(argv[1])
                              : std::filesystem::path(argv[1]) / (std::string(combined ? "nint" : format) + ".mfq");
        const std::string prefix = argc == 3 ? argv[2] : "";
        Run reference(path, false, combined, prefix), candidate(path, true, combined, prefix);
        check_source_fields(candidate);
        if (prefix.empty() && std::string(format) == "nint")
            check_file_failure_and_hits(candidate, reference, execution.executor);
        check_matrix(reference, candidate, format, !prefix.empty(), execution.executor, cases);
        if (std::string(format) == "mixed") {
            for (const auto* bank : candidate.banks)
                for (std::int64_t expert = 0; expert < candidate.experts; ++expert) {
                    auto image = candidate.cache->prepare(*bank, {&expert, 1}, nullptr, false);
                    image.wait();
                    check(image.images.size() == 1 && image.images[0].nbytes() == bank->bytes(expert),
                          "mixed SSD working set lost a cold expert image");
                    image.retire();
                }
        }
        candidate.bounded();
        const auto metrics = candidate.metrics();
        check(metrics.at("ram_expert_pinned_reserved_bytes") > 0,
              "SSD RAM cache did not allocate reusable pinned storage");
        check(metrics.at("ssd_expert_bytes_read") > 0, "SSD expert path did not read checkpoint payloads");
        check(metrics.at("ram_expert_cache_evictions") > 0, "tiny RAM cache did not exercise eviction");
        std::cout << "ssd_experts format=" << format << " reads=" << metrics.at("ssd_expert_read_count")
                  << " bytes=" << metrics.at("ssd_expert_bytes_read") << " bounded_RAM=1 public_graph=1 PASS\n";
    }
    check(cases > 0, "no SSD expert matrix cases were selected");
    std::cout << "SSD public expert streaming cases=" << cases << " PASS\n";
    std::cout << "NOT COVERED: private predictor submission, automatic FFN Graph counters and old fraction ablation; "
                 "see arch-runtime-gap-tracker.md\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
