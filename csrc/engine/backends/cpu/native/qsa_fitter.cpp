#include "engine/tensor/encoding/qsa/tq_cpu.h"
#include "engine/tensor/encoding/qsa/energy_allocation.h"
#include "engine/tensor/encoding/ggml/include/ggml.h"
#include "engine/memory/parallel.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace tyloi::encoding::qsa {
struct CpuTqBlockFitter::Impl {
    MicroblockImage canonical;
    std::size_t rows = 0;
    int workers = 1;
    int state_bits = 16;
    std::array<std::vector<float>, 2> decoded;
    std::array<std::vector<double>, 2> energy;
    std::array<std::vector<CpuTqRow>, 2> fitted;
    std::array<int, 2> fitted_bits{};
    std::array<std::uint8_t, 2> packed_tags{};
    RowPrecisionAllocation allocation;
    mutable std::mutex mutex;
    Impl(const MicroblockImage& source, std::size_t count, int worker_count, RowPrecisionAllocation policy, int profile)
        : canonical(source), rows(count), workers(worker_count), state_bits(profile), allocation(policy) {
        if (!rows || rows % 4 || rows > std::numeric_limits<std::size_t>::max() / 520 || workers < 1 || profile < 8 ||
            profile > 16 || source.key_state_bits != 16 || source.value_state_bits != 16 ||
            source.key_bits != source.value_bits ||
            (source.key_bits != 0 && source.key_bits != 8 && source.key_bits != affine8_tag))
            throw std::invalid_argument("CPU QSA re-quantization requires FP16, Affine8 or canonical TQ8 modes");
        const bool fp16 = source.key_bits == 0;
        const bool affine = source.key_bits == affine8_tag;
        const auto metadata = fp16     ? 0
                              : affine ? ((3 * rows + 3) & ~std::size_t(3))
                                       : ((2 * rows + (rows + 1) / 2 + 3) & ~std::size_t(3));
        for (int kind = 0; kind < 2; ++kind) {
            const auto& input = kind ? source.value : source.key;
            if (input.size() != metadata + rows * (fp16 ? 512 : 256))
                throw std::invalid_argument("invalid canonical microblock geometry");
            decoded[kind].reserve(rows * 256);
            for (std::size_t row = 0; row < rows; ++row) {
                if (fp16) {
                    for (std::size_t d = 0; d < 256; ++d) {
                        const auto at = 2 * (row * 256 + d);
                        decoded[kind].push_back(ggml_fp16_to_fp32(input[at] | std::uint16_t(input[at + 1]) << 8));
                    }
                    continue;
                }
                if (affine) {
                    const float scale = ggml_fp16_to_fp32(input[row * 2] | std::uint16_t(input[row * 2 + 1]) << 8);
                    const auto zero = std::int8_t(input[rows * 2 + row]);
                    for (std::size_t d = 0; d < 256; ++d)
                        decoded[kind].push_back(float(int(std::int8_t(input[metadata + row * 256 + d])) - int(zero)) *
                                                scale);
                    continue;
                }
                CpuTqRow c;
                c.bits = 8;
                c.anchor = input[row * 2] | std::uint16_t(input[row * 2 + 1]) << 8;
                c.selector = (input[2 * rows + row / 2] >> ((row & 1) * 4)) & 15;
                c.payload.assign(input.begin() + metadata + row * 256, input.begin() + metadata + (row + 1) * 256);
                const auto x = decode_cpu_tq_row(c);
                decoded[kind].insert(decoded[kind].end(), x.begin(), x.end());
            }
            energy[kind].resize(rows);
            for (std::size_t row = 0; row < rows; ++row)
                for (std::size_t d = 0; d < 256; ++d) {
                    const auto x = double(decoded[kind][row * 256 + d]);
                    if (!std::isfinite(x))
                        throw std::invalid_argument("non-finite canonical QSA modes");
                    energy[kind][row] += x * x;
                }
        }
    }
    std::vector<std::uint8_t> pack(int kind, int budget_bits) {
        if (budget_bits == 8 && canonical.key_bits == 0) {
            // Affine8 uses the GPU encoder's upward-rounded FP16 step and
            // includes zero in each row's range. No trellis fit is needed.
            const auto header = (3 * rows + 3) & ~std::size_t(3);
            std::vector<std::uint8_t> output(header + rows * 256);
            for (std::size_t row = 0; row < rows; ++row)
                pack_affine8_row(decoded[kind].data() + row * 256, output, rows, row);
            packed_tags[kind] = affine8_tag;
            return output;
        }
        if (budget_bits == 8) {
            packed_tags[kind] = kind ? canonical.value_bits : canonical.key_bits;
            return kind ? canonical.value : canonical.key;
        }
        if (budget_bits < 1 || budget_bits > 7)
            throw std::invalid_argument("invalid CPU QSA target precision");
        auto bits = allocation == RowPrecisionAllocation::Energy
                        ? allocate_energy_bits(energy[kind], budget_bits)
                        : std::vector<std::uint8_t>(rows, std::uint8_t(budget_bits));
        if (fitted_bits[kind] != budget_bits) {
            // Fit exactly one energy-assigned width per row. Keep at most
            // one encoded row in the memo, never a bank of candidate widths.
            fitted_bits[kind] = 0;
            fitted[kind].resize(rows);
            tyloi::memory::host_parallel_for(
                0, std::int64_t(rows), 1, workers, [&](std::int64_t begin, std::int64_t end) {
                    for (auto row = begin; row < end; ++row) {
                        auto& target = fitted[kind][row];
                        if (target.bits != bits[row] || target.payload.size() != 32 * bits[row])
                            target = fit_cpu_tq_row(decoded[kind].data() + row * 256, bits[row], 1024, state_bits);
                    }
                });
            fitted_bits[kind] = budget_bits;
        }
        const bool mixed = std::any_of(bits.begin(), bits.end(), [&](auto bit) { return bit != budget_bits; });
        packed_tags[kind] = mixed ? 255 : std::uint8_t(budget_bits);
        const auto map = 2 * rows + (rows + 1) / 2;
        const auto header = (map + (mixed ? (3 * rows + 7) / 8 : 0) + 3) & ~std::size_t(3);
        std::vector<std::uint8_t> output(header);
        for (std::size_t row = 0; row < rows; ++row) {
            const auto& c = fitted[kind][row];
            output[2 * row] = std::uint8_t(c.anchor);
            output[2 * row + 1] = std::uint8_t(c.anchor >> 8);
            output[2 * rows + row / 2] |= c.selector << ((row & 1) * 4);
            if (mixed) {
                const auto at = row * 3, shift = at & 7;
                output[map + at / 8] |= std::uint8_t((bits[row] - 1) << shift);
                if (shift > 5)
                    output[map + at / 8 + 1] |= std::uint8_t((bits[row] - 1) >> (8 - shift));
            }
            output.insert(output.end(), c.payload.begin(), c.payload.end());
        }
        return output;
    }
};
CpuTqBlockFitter::CpuTqBlockFitter(const MicroblockImage& canonical, std::size_t rows, int workers,
                                   RowPrecisionAllocation policy, int state_bits)
    : impl_(std::make_unique<Impl>(canonical, rows, workers, policy, state_bits)) {}
CpuTqBlockFitter::~CpuTqBlockFitter() = default;
MicroblockImage CpuTqBlockFitter::image(Precision p) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    MicroblockImage result;
    result.key = impl_->pack(0, p.key_bits);
    result.value = impl_->pack(1, p.value_bits);
    result.key_bits = impl_->packed_tags[0];
    result.value_bits = impl_->packed_tags[1];
    result.key_state_bits = p.key_bits == 8 ? 16 : std::uint8_t(impl_->state_bits);
    result.value_state_bits = p.value_bits == 8 ? 16 : std::uint8_t(impl_->state_bits);
    return result;
}
std::size_t CpuTqBlockFitter::bytes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::size_t bytes = impl_->canonical.key.size() + impl_->canonical.value.size();
    for (const auto& kind : impl_->decoded)
        bytes += kind.size() * sizeof(float);
    for (const auto& kind : impl_->energy)
        bytes += kind.size() * sizeof(double);
    for (const auto& kind : impl_->fitted)
        for (const auto& row : kind)
            bytes += sizeof(row) + row.payload.size();
    return bytes;
}
} // namespace tyloi::encoding::qsa
