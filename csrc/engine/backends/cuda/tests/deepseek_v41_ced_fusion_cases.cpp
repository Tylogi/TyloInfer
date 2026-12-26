#include "deepseek_v41_ced_cases.h"
#include "routed_loader_integration_cases.h"

namespace tyloi::cuda::test::deepseek_v41_ced {
namespace tb = tyloi::cuda;
using namespace tyloi;
using namespace tyloi::cuda;
using namespace tyloi::cuda::deepseek_v41_runtime;
namespace model_impl = tyloi::cuda::deepseek_v41;
namespace codec = tyloi::models::deepseek_v41;

void check_tail_rope() {
    TestExecution execution;
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat32);
    int cases = 0;
    for (auto dtype : {tyloi::kFloat16, tyloi::kFloat32})
        for (int tokens : {1, 6, 129, 4080}) {
            const int heads = tokens == 4080 ? 64 : 3, width = tokens == 4080 ? 512 : 96;
            auto x = tb::full({1, tokens, heads, width}, .25, options.dtype(dtype)).transpose(1, 2);
            auto positions = tb::arange(tokens, options.dtype(tyloi::kInt64));
            auto angles = tb::arange(tokens * 32, options).reshape({tokens, 32}) * .013;
            auto cosine = tb::cos(angles), sine = tb::sin(angles);
            auto head = x.slice(-1, 0, width - 64).contiguous(), tail = x.slice(-1, width - 64, width).contiguous();
            auto rotated = glm_interleaved_rope_cuda(tail, positions, cosine, sine, 64);
            auto expected = tb::cat({head, rotated}, -1).contiguous();
            auto actual = dsv4_tail_rope_cuda(x, positions, cosine, sine, 64);
            require((actual.to(tyloi::kFloat32) - expected.to(tyloi::kFloat32)).abs().max().item<float>() == 0,
                    "fused strided tail RoPE differs from materialized rotation");
            ++cases;
        }
    std::cout << "tail_rope_cases=" << cases << " FP16/FP32 strided/large-grid exact PASS\n";
}

void check_modality_routing() {
    TestExecution execution;
    int cases = 0;
    for (auto dtype : {tyloi::kFloat16, tyloi::kFloat32})
        for (int experts : {384, 641})
            for (int rows : {2, 5}) {
                auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat32);
                auto logits = (tb::arange(int64_t(rows) * experts, options) * .001)
                                  .reshape({rows, experts})
                                  .to(dtype)
                                  .contiguous();
                std::vector<float> biases(rows * experts, 0.f);
                for (int row = 0; row < rows; ++row)
                    biases[row * experts + (row * 53 + 7) % experts] = 1000.f;
                auto bias = tb::tensor(biases, options).reshape({rows, experts});
                auto batch = moe_topk_cuda(logits, 6, false, true, true, false, bias, 1e-20, 1.0);
                auto shared_bias = bias.narrow(0, 0, 1).contiguous();
                auto shared = moe_topk_cuda(logits, 6, false, true, true, false, shared_bias, 1e-20, 1.0);
                auto flat_bias =
                    moe_topk_cuda(logits, 6, false, true, true, false, shared_bias.reshape({experts}), 1e-20, 1.0);
                require((shared[0].to(tyloi::kFloat32) - flat_bias[0].to(tyloi::kFloat32)).abs().max().item<float>() ==
                                0 &&
                            (shared[1] - flat_bias[1]).abs().max().item<float>() < 1e-6,
                        "per-token routing removed the existing shared correction bias broadcast");
                for (int row = 0; row < rows; ++row) {
                    auto expected = moe_topk_cuda(logits.narrow(0, row, 1).contiguous(), 6, false, true, true, false,
                                                  bias.narrow(0, row, 1).reshape({experts}), 1e-20, 1.0);
                    require((batch[0].narrow(0, row, 1).to(tyloi::kFloat32) - expected[0].to(tyloi::kFloat32))
                                    .abs()
                                    .max()
                                    .item<float>() == 0,
                            "per-token vision bias selected another token's experts");
                    require((batch[1].narrow(0, row, 1) - expected[1]).abs().max().item<float>() < 1e-6,
                            "vision correction bias changed unbiased routing weights");
                }
                ++cases;
            }
    std::cout << "modality_router_cases=" << cases << " cached/generic FP16/FP32 PASS\n";
}

} // namespace tyloi::cuda::test::deepseek_v41_ced
