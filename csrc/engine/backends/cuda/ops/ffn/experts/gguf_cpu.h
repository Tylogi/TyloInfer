#pragma once

#include "engine/backends/cpu/executor/expert_pool.h"
#include "engine/backends/cpu/native/gguf_cpu.h"
#include "engine/backends/cpu/native/gguf_cpu_activation.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/gguf/rotation.h"
#include "engine/weights/cache/ggml.h"

namespace tyloi::cuda::gguf {

class HostExpertMath {
    using Images = std::array<std::shared_ptr<const std::byte>, 3>;
    struct Job {
        Images images;
        std::array<int, 4> pairs{};
        std::int64_t expert = -1;
        std::size_t pageable_bytes = 0;
        int count = 0;
    };

public:
    static bool supports(const std::array<const GgmlExpertBank*, 3>& banks, int rows) {
        if (rows < 1 || rows > 4 || !cpu::gguf::available()) return false;
        const auto& gate = banks[0]->image;
        const auto& up = banks[1]->image;
        const auto& down = banks[2]->image;
        return !gate.correction && !up.correction && !down.correction &&
            !gate.quad_storage_rows && !up.quad_storage_rows && !down.quad_storage_rows &&
            gate.neuron_len == up.neuron_len && gate.neuron_len % 256 == 0 &&
            gate.out == up.out && gate.out == down.neuron_len && down.neuron_len % 64 == 0 &&
            cpu::gguf::input_supported(gate.type) && cpu::gguf::input_supported(up.type) &&
            cpu::gguf::down_supported(down.type);
    }

    HostExpertMath(RoutedHostBuffers& buffers, std::array<const GgmlExpertBank*, 3> banks)
        : buffers(buffers), banks_(banks) {}

    std::size_t select(std::span<const std::int64_t> ids, std::vector<std::int64_t>& missing, double fraction) {
        buffers.partition(missing, fraction, jobs_, [&](auto expert) -> std::optional<Job> {
            Job job{};
            job.expert = expert;
            job.images = banks_[0]->cache->retain_ram_expert(banks_, expert, job.pageable_bytes);
            if (!job.images[0]) return std::nullopt;
            for (std::size_t pair = 0; pair < ids.size(); ++pair) if (ids[pair] == expert) {
                if (job.count == job.pairs.size()) return std::nullopt;
                job.pairs[job.count++] = static_cast<int>(pair);
            }
            return job;
        });
        return jobs_.size();
    }

    void run() {
        if (jobs_.empty()) return;
        const int rows = static_cast<int>(buffers.input.size(0));
        const int routes = buffers.routes;
        const int columns = static_cast<int>(buffers.input.size(1));
        const int width = static_cast<int>(banks_[0]->image.out);
        const int output = static_cast<int>(buffers.values.size(1));
        const auto input_bytes = cpu::gguf::input_bytes(columns);
        const auto hidden_bytes = cpu::gguf::hidden_bytes(width, banks_[2]->image.type);
        const auto dispatch = cpu::gguf::projection_dispatch();
        const auto prepare_input = [&](std::size_t role) {
            const auto& rotation = banks_[role]->image.rotation;
            const auto source = rotation ? apply_rotation(*rotation, buffers.input) : buffers.input;
            packed_[role].resize(rows * input_bytes);
            for (int row = 0; row < rows; ++row)
                cpu::gguf::quantize_input(source.data_ptr<float>() + row * columns,
                    packed_[role].data() + row * input_bytes, columns);
        };
        prepare_input(0);
        const bool separate = !same_input_basis(banks_[0]->image, banks_[1]->image);
        if (separate) prepare_input(1);
        const auto pair_count = static_cast<std::size_t>(buffers.values.size(0));
        const auto dims = TensorOptions{}.device(kCPU).dtype(kFloat32);
        if (!hidden_.defined()) hidden_ = cuda::empty({static_cast<std::int64_t>(pair_count), width}, dims);
        auto* hidden_rows = hidden_.data_ptr<float>();
        packed_hidden_.resize(pair_count * hidden_bytes);
        const auto projection = [&](const Job& job, std::size_t role) {
            const auto& bank = banks_[role]->image;
            return cpu::gguf::Projection{reinterpret_cast<const std::uint8_t*>(job.images[role].get()),
                bank.row_bytes, bank.type, static_cast<int>(bank.out), static_cast<int>(bank.neuron_len)};
        };
        const auto gate_up = [&](int64_t begin, int64_t end) {
            constexpr int tile_rows = 256;
            std::array<std::array<float, tile_rows>, 4> up_tile;
            while (begin < end) {
                const auto& job = jobs_[begin / width];
                const int first = static_cast<int>(begin % width);
                const int count = static_cast<int>(std::min<std::int64_t>({width - first, end - begin, tile_rows}));
                std::array<float*, 4> hidden{}, up{};
                for (int i = 0; i < job.count; ++i) {
                    hidden[i] = hidden_rows + job.pairs[i] * width + first;
                    up[i] = up_tile[i].data();
                }
                for (int role = 0; role < 2; ++role) {
                    std::array<const void*, 4> inputs{};
                    for (int i = 0; i < job.count; ++i) {
                        const auto pair = job.pairs[i];
                        inputs[i] = packed_[separate ? role : 0].data() + (pair / routes) * input_bytes;
                    }
                    auto tile = projection(job, role);
                    tile.data += first * tile.row_bytes;
                    tile.rows = count;
                    cpu::gguf::project(tile, inputs.data(), job.count, role ? up.data() : hidden.data(),
                        0, count, dispatch);
                }
                for (int i = 0; i < job.count; ++i)
                    cpu::gguf::swiglu(hidden[i], up[i], hidden[i], count, true, 0);
                begin += count;
            }
        };
        const auto prepare_hidden = [&] {
            const auto& rotation = banks_[2]->image.rotation;
            for (const auto& job : jobs_) for (int i = 0; i < job.count; ++i) {
                const auto pair = job.pairs[i];
                if (rotation) {
                    auto hidden = hidden_.select(0, pair);
                    apply_rotation_inplace(*rotation, hidden);
                }
                cpu::gguf::quantize_hidden(hidden_rows + pair * width, packed_hidden_.data() + pair * hidden_bytes,
                    width, banks_[2]->image.type);
            }
        };
        const auto down = [&](int64_t begin, int64_t end) {
            while (begin < end) {
                const auto& job = jobs_[begin / output];
                const int first = static_cast<int>(begin % output);
                const auto count = std::min<int64_t>(output - first, end - begin);
                std::array<const void*, 4> inputs{};
                std::array<float*, 4> results{};
                for (int i = 0; i < job.count; ++i) {
                    const auto pair = job.pairs[i];
                    inputs[i] = packed_hidden_.data() + pair * hidden_bytes;
                    results[i] = buffers.values.data_ptr<float>() + pair * output;
                }
                cpu::gguf::project(projection(job, 2), inputs.data(), job.count, results.data(),
                    first, first + static_cast<int>(count), dispatch);
                begin += count;
            }
        };
        auto& workers = cpu::expert_pool();
        auto* profile = routed_replay_profile;
        HostParallelProfile gate_up_profile{}, down_profile{};
        workers.rows(jobs_.size() * width, gate_up, profile ? &gate_up_profile : nullptr, false);
        prepare_hidden();
        workers.rows(jobs_.size() * output, down, profile ? &down_profile : nullptr, false);
        if (profile) {
            profile->host_gate_up_ns += gate_up_profile.wall_ns;
            profile->host_down_ns += down_profile.wall_ns;
            profile->host_pool_wait_ns += gate_up_profile.caller_wait_ns + down_profile.caller_wait_ns;
            profile->host_pool_wake_ns = std::max({profile->host_pool_wake_ns,
                gate_up_profile.worker_wake_max_ns, down_profile.worker_wake_max_ns});
            profile->host_pool_work_ns += gate_up_profile.work_ns + down_profile.work_ns;
        }
        jobs_.clear();
    }

    RoutedHostBuffers& buffers;

private:
    std::array<const GgmlExpertBank*, 3> banks_;
    std::vector<Job> jobs_;
    std::array<std::vector<std::byte>, 2> packed_;
    std::vector<std::byte> packed_hidden_;
    DenseTensor hidden_;
};

} // namespace tyloi::cuda::gguf
