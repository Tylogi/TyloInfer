#include "tq_projection_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/weights/tables/tq.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tests/packed_tq_fixture.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/projection/host_experts.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"


namespace tyloi::cuda::test {
void verify_tq_host_projection(Executor& executor) {
    const auto require = [](bool condition, const char* message) {
        if (!condition)
            throw std::runtime_error(message);
    };
    const auto rejected = [](auto&& operation) {
        try {
            operation();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    if (!cpu::packed_tq_rows_kernel()) {
        std::cout << "TQ host projection: AVX2/F16C unavailable, shared GPU capability retained\n";
        return;
    }
    int cases = 0;
    for (const bool column_scales : {false, true}) {
        const int stored = column_scales ? 320 : 512, columns = stored - 3, outputs = 11;
        const std::array fixtures{::tyloi::test::PackedTqFixture(outputs, stored, column_scales, 10, 37),
                                  ::tyloi::test::PackedTqFixture(outputs, stored, column_scales, 10, 93)};
        auto reads = std::make_shared<int>(0);
        std::vector<std::shared_ptr<encoding::TqRows>> segments;
        std::size_t bytes = 0;
        for (const auto& fixture : fixtures) {
            auto wire = std::make_shared<std::vector<std::uint8_t>>(fixture.wire());
            bytes += wire->size();
            segments.push_back(std::make_shared<encoding::TqRows>(
                wire->size(), [wire, reads](std::uint64_t offset, std::byte* output, std::size_t size) {
                    if (offset > wire->size() || size > wire->size() - offset)
                        throw std::out_of_range("TQ host arithmetic fixture read");
                    ++*reads;
                    std::memcpy(output, wire->data() + offset, size);
                }));
        }
        auto table = std::make_shared<encoding::TqTable>(std::move(segments), columns, 2 * outputs, bytes);
        auto storage = std::make_shared<weights::RoutedExpertCache>(0, 4 * bytes, 0);
        auto tq = std::make_shared<TqCache>(storage, executor.tq());
        auto bank = std::make_shared<TqBank>();
        bank->cache = tq;
        bank->experts = 2;
        bank->out = outputs;
        bank->input = columns;
        bank->source_id = tq->add(table, outputs);
        const tensor::Tensor weight(bank);
        const auto projection = host_expert_projection(weight, false);
        const auto down = host_expert_projection(weight, true);
        require(bool(projection) && bool(down) && projection.half_output && down.half_output &&
                    projection.columns == columns && projection.outputs == outputs && projection.shares_input(weight) &&
                    !projection.export_input,
                "TQ factory lost a projection dtype, geometry or input-sharing contract");
        require(!projection.supports(-1) && projection.supports(0) && projection.supports(1) && !projection.supports(2),
                "TQ factory accepted an out-of-range expert");
        auto input = cuda::empty({5, columns}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32));
        for (int row = 0; row < 5; ++row)
            for (int col = 0; col < columns; ++col)
                input.data_ptr<float>()[row * columns + col] =
                    ggml_fp16_to_fp32(ggml_fp32_to_fp16(float(((row * 31 + col * 17) % 101) - 50) / (37 + row)));
        const std::array selected{4, 1, 4, 0, 3, 2};
        HostProjectionInput prepared;
        prepared.capacity_selected = selected.size() + 3;
        projection.prepare(input, selected, prepared);
        const auto* backing = prepared.scratch.data_ptr();
        require(projection.workspace_bytes(5, prepared.capacity_selected) ==
                        prepared.capacity_selected * columns * sizeof(float) &&
                    down.workspace_bytes(5, 6) == 0,
                "TQ host scratch differs from its shared workspace declaration");
        HostProjectionInput hidden;
        down.prepare(input, {}, hidden);
        require(hidden.values.data_ptr() == input.data_ptr() && !hidden.scratch.defined(),
                "TQ Down projection copied its already prepared input");
        const int read_count = *reads;
        for (int expert = 0; expert < 2; ++expert) {
            auto wire = fixtures[expert].wire();
            auto native = weights::tq_image(wire, encoding::TqLayout(wire.data(), wire.size()));
            auto image = cuda::from_blob(native.data(), {std::int64_t(native.size())},
                                         tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kUInt8))
                             .clone();
            const auto rows = projection.bind(expert, image);
            require(rejected([&] { projection.bind(expert, image.narrow(0, 0, image.numel() - 1)); }),
                    "untrusted TQ projection accepted a truncated image");
            auto invalid = image.clone();
            const auto invalidate_offset = [&](std::uint8_t* bytes) {
                encoding::TqLayout::integer(bytes + 64 + (outputs / 2) * 8, 0xffffffffu, 4);
            };
            invalidate_offset(invalid.data_ptr<std::uint8_t>());
            require(rejected([&] { projection.bind(expert, invalid); }),
                    "untrusted TQ projection accepted an out-of-range row");
            if (!expert) {
                auto corrupt = std::make_shared<std::vector<std::uint8_t>>(wire);
                invalidate_offset(corrupt->data());
                std::vector<std::shared_ptr<encoding::TqRows>> part{std::make_shared<encoding::TqRows>(
                    corrupt->size(), [corrupt](std::uint64_t offset, std::byte* target, std::size_t size) {
                        std::memcpy(target, corrupt->data() + offset, size);
                    })};
                auto source_cache = std::make_shared<TqCache>(0, 4 * bytes, 0, false, executor.tq());
                const auto source = source_cache->add(
                    std::make_shared<encoding::TqTable>(std::move(part), columns, outputs, corrupt->size()), outputs);
                const std::int64_t id = 0;
                require(rejected([&] { source_cache->get(source, &id, 1, mfq_current_cuda_device()); }),
                        "registered TQ source published an image with an out-of-range row");
            }
            image = {};
            native.clear();
            wire.clear();
            const int stride = outputs + 3, count = 4, offset = 1;
            std::vector<float> actual(count * stride, -999);
            rows.run(prepared, offset, count, actual.data(), stride, 1, outputs - 1);
            for (int sample = 0; sample < count; ++sample)
                for (int out = 0; out < stride; ++out) {
                    if (out < 1 || out >= outputs - 1) {
                        require(actual[sample * stride + out] == -999, "TQ adapter changed an inactive output");
                        continue;
                    }
                    double expected = 0, magnitude = 0;
                    for (int col = 0; col < columns; ++col) {
                        const auto product = double(fixtures[expert].decoded(out, col)) *
                                             input.data_ptr<float>()[selected[offset + sample] * columns + col];
                        expected += product;
                        magnitude += std::abs(product);
                    }
                    require(std::abs(actual[sample * stride + out] - expected) <=
                                ::tyloi::test::dot_bound(columns, magnitude, true),
                            "TQ host adapter changed a selected input row or decoded dot");
                }
            ++cases;
        }
        projection.prepare(input, std::span<const int>(selected.data(), 2), prepared);
        require(prepared.scratch.data_ptr() == backing && prepared.values.size(0) == 2,
                "TQ host adapter reallocated its planned selected-row scratch");
        require(*reads == read_count && storage->resident_bytes() == 0,
                "TQ host arithmetic read its source or retained GPU weights");
    }
    std::cout << "TQ host projection factory: row/column scales, mixed precision, duplicate input rows cases=" << cases
              << " PASS\n";
}
} // namespace tyloi::cuda::test
