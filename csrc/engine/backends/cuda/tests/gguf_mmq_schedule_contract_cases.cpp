#include "gguf_prefill_fusion_cases.h"
#include <iostream>
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/mmq/mmq.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/tensor/encoding/ggml/decode.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

namespace tyloi::cuda::test::gguf_mmq_schedule_contract {
using gguf_storage_test::require;
tensor::DenseTensor reference_mmq_activation(tensor::DenseTensor input) {
    using namespace tyloi;
    auto host = input.to(tensor::kCPU, tensor::kFloat32).contiguous();
    const auto width = host.size(-1);
    auto* values = host.data_ptr<float>();
    for (std::int64_t row = 0; row < host.numel() / width; ++row) {
        for (std::int64_t first = 0; first < width; first += 32) {
            auto* block = values + row * width + first;
            float absolute = 0;
            for (int i = 0; i < 32; ++i)
                absolute = std::max(absolute, std::abs(block[i]));
            const float inverse = absolute > 0 ? 127.f / absolute : 0.f;
            const float scale = inverse > 0 ? 1.f / inverse : 0.f;
            for (int i = 0; i < 32; ++i)
                block[i] = std::round(block[i] * inverse) * scale;
        }
    }
    return host.to(input.device());
}

bool verify_mmq_schedule(int device_index) {
    using namespace tyloi;
    namespace gguf = tyloi::cuda::gguf;
    constexpr int width = 256, routes = 3;
    constexpr std::array joined{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0};
    constexpr std::array mixed{GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0};
    for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0})
        if (!gguf::mmq::fits(type, width, device_index))
            return false;

    const tensor::Device device(tensor::kCUDA, device_index);
    const auto host = tensor::TensorOptions{}.device(tensor::kCPU);
    for (const auto [tokens, experts] : {std::pair{67, 3}, std::pair{257, 33}}) {
        auto host_ids = cuda::empty({tokens, routes}, host.dtype(tensor::kInt32));
        auto input_host = cuda::empty({tokens, width}, host.dtype(tensor::kFloat32));
        for (int item = 0; item < tokens * routes; ++item)
            host_ids.data_ptr<std::int32_t>()[item] =
                item / routes < (experts > 3 ? tokens / 2 : 11) ? experts - 1 : item % experts;
        for (int item = 0; item < tokens * width; ++item)
            input_host.data_ptr<float>()[item] = .1f * std::sin(float(item) * .17f);
        const auto input = input_host.to(device, tensor::kFloat16);
        const auto ids = host_ids.to(device);
        const auto rows = weights::group_expert_rows(ids, experts);
        require(rows.groups.size() == static_cast<std::size_t>(experts),
                "MMQ schedule fixture did not visit every expert");
        const auto scores = cuda::full({tokens, routes}, .13, input.options().dtype(tensor::kFloat32));
        const auto quantized = reference_mmq_activation(input);

        for (const auto& types : {joined, mixed}) {
            auto cache = std::make_shared<weights::RoutedExpertCache>(0, 4ULL << 20, 0);
            std::array<std::shared_ptr<GgmlExpertBank>, 3> banks;
            std::array<tensor::DenseTensor, 3> decoded;
            for (std::size_t role = 0; role < banks.size(); ++role) {
                const auto type = types[role];
                auto bank = std::make_shared<GgmlExpertBank>();
                bank->cache = cache;
                bank->target = device;
                bank->experts = experts;
                bank->image.type = type;
                bank->image.out = width;
                bank->image.neuron_len = width;
                bank->image.row_bytes = ggml_row_size(type, width);
                bank->expert_bytes = width * bank->image.row_bytes;

                auto packed = std::make_shared<std::vector<std::uint8_t>>(experts * bank->expert_bytes);
                for (std::size_t item = 0; item < packed->size(); ++item)
                    (*packed)[item] = static_cast<std::uint8_t>((item * 29 + item / 11 + 7 + 13 * role) & 63);
                auto dense = cuda::empty({experts, width, width}, host.dtype(tensor::kFloat32));
                for (int row = 0; row < experts * width; ++row)
                    encoding::ggml::decode_row(type, packed->data() + row * bank->image.row_bytes,
                                               dense.data_ptr<float>() + row * width, width);
                decoded[role] = dense.to(device);
                bank->source_id =
                    cache->register_source(bank,
                                           [packed](std::uint64_t offset, std::byte* output, std::size_t count) {
                                               if (offset > packed->size() || count > packed->size() - offset)
                                                   throw std::out_of_range("MMQ schedule fixture read");
                                               std::memcpy(output, packed->data() + offset, count);
                                           },
                                           {});
                banks[role] = std::move(bank);
            }

            auto expected = cuda::zeros({tokens, width}, scores.options());
            for (int expert = 0; expert < experts; ++expert) {
                const auto gate =
                    cuda::clamp_max(cuda::matmul(quantized, decoded[0].select(0, expert).transpose(0, 1)), .2);
                const auto up =
                    cuda::clamp(cuda::matmul(quantized, decoded[1].select(0, expert).transpose(0, 1)), -.2, .2);
                const auto hidden = gate * cuda::sigmoid(gate) * up;
                const auto down =
                    cuda::matmul(reference_mmq_activation(hidden), decoded[2].select(0, expert).transpose(0, 1))
                        .to(tensor::kFloat16)
                        .to(tensor::kFloat32);
                auto routing = (ids == expert).to(tensor::kFloat32) * scores;
                expected = expected + down * routing.sum(1, true);
            }
            const auto pairs = gguf::project_prefill_moe(*banks[0], *banks[1], *banks[2], rows, input, .2);
            require(pairs.defined(), "MMQ scheduler did not accept a supported streamed expert group");
            const auto result = (pairs.to(tensor::kFloat32) * scores.unsqueeze(-1)).sum(1);
            const auto error = (result - expected).abs().max().item<float>();
            const auto maximum = expected.abs().max().item<float>();
            if (!std::isfinite(error) || error > maximum * .001f + 2e-5f)
                std::cerr << "MMQ schedule tokens=" << tokens << " experts=" << experts
                          << " joined=" << (types == joined) << " error=" << error << " reference=" << maximum << '\n';
            require(std::isfinite(error) && error <= maximum * .001f + 2e-5f,
                    "MMQ schedule changed clamping, quantized activation or route reduction");
            require(cache->resident_bytes() == 0, "MMQ upload promoted temporary images");
        }
    }
    return true;
}
} // namespace tyloi::cuda::test::gguf_mmq_schedule_contract
