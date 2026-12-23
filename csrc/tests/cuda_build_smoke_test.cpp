#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/determinism.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/attention/gdn/launch.h"
#include "engine/backends/cuda/ops/attention/launch.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/models/deepseek_v4/model.h"
#include "engine/generation/mtp/generation.h"
#include "engine/models/qwen4/predictor.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void check_deterministic_mode() {
    using namespace tyloi;
    namespace mtp = engine::mtp;
    models::qwen4::Predictor predictor;
    mtp::PolicyState state;
    const auto policy = [&](int maximum) {
        return mtp::make_depth_policy(predictor, maximum, state, {});
    };
    cuda::env_clear(cuda::deterministic_option);
    cuda::env_clear("TYLOINFER_MTP_FIXED_DRAFT_DEPTH");
    cuda::env_set("TYLOINFER_MOE_RAM_PCIE_FRACTION", "0.5");
    if (cuda::options::ram_pcie_fraction() != 0.5 || policy(3)->fixed_depth() != 0)
        throw std::runtime_error("default inference must retain mixed routing and adaptive MTP");

    cuda::env_set(cuda::deterministic_option, "1");
    if (cuda::options::ram_pcie_fraction() != 1.0)
        throw std::runtime_error("deterministic routing must keep RAM expert math on GPU");
    for (int limit : {1, 3, 2}) {
        const auto depth = policy(limit);
        if (depth->fixed_depth() != limit || depth->depth() != limit)
            throw std::runtime_error("deterministic MTP must follow each request limit");
    }
    cuda::env_set("TYLOINFER_MTP_FIXED_DRAFT_DEPTH", "2");
    if (policy(3)->fixed_depth() != 2)
        throw std::runtime_error("deterministic MTP must respect an explicit fixed depth");
    bool rejected = false;
    try { (void)policy(1); } catch (const std::runtime_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("fixed depth exceeded the request limit");

    cuda::env_clear("TYLOINFER_MTP_FIXED_DRAFT_DEPTH");
    cuda::env_set(cuda::deterministic_option, "0");
    if (cuda::options::ram_pcie_fraction() != 0.5 || policy(3)->fixed_depth() != 0)
        throw std::runtime_error("disabling deterministic mode must restore normal scheduling");
    cuda::env_clear(cuda::deterministic_option);
    cuda::env_clear("TYLOINFER_MOE_RAM_PCIE_FRACTION");
}
} // namespace

int main() try {
    check_deterministic_mode();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    tyloi::cuda::Executor executor({}, 0);
    auto scope = executor.enter();
    const auto options = tyloi::TensorOptions().device(tyloi::Device(tyloi::kCUDA, 0)).dtype(tyloi::kFloat32);
    const auto close = [](const char* stage, const tyloi::DenseTensor& actual, const std::vector<float>& expected) {
        auto host = actual.to(tyloi::kCPU, tyloi::kFloat32).contiguous();
        if (host.numel() != static_cast<std::int64_t>(expected.size()))
            throw std::runtime_error(std::string(stage) + " output size differs from the reference");
        for (std::size_t i = 0; i < expected.size(); ++i)
            if (!(std::abs(host.data_ptr<float>()[i] - expected[i]) < 1e-5f))
                throw std::runtime_error(std::string(stage) + " output differs from the reference");
    };

    auto logits = tyloi::cuda::tensor(std::vector<float>{1, 3, 2}, options).reshape({1, 3});
    if (sample_greedy_cuda(logits).cpu().item<std::int64_t>() != 1)
        throw std::runtime_error("CUDA greedy sampling did not select the largest logit");
    auto q = tyloi::cuda::ones({1, 1, 1, 32}, options);
    auto gate = tyloi::cuda::zeros({1, 1, 1}, options);
    auto beta = tyloi::cuda::ones({1, 1, 1}, options);
    auto recurrent = gdn_cuda(q, q, q, gate, beta, std::nullopt);
    close("GDN output", recurrent[0], std::vector<float>(32, std::sqrt(32.f)));
    close("GDN state", recurrent[1], std::vector<float>(32 * 32, 1.f));

    auto input = tyloi::cuda::tensor(std::vector<float>{1, 3, 5, 7}, options).reshape({1, 1, 1, 4});
    auto positions = tyloi::cuda::zeros({1}, options.dtype(tyloi::kInt32));
    auto frequencies = tyloi::cuda::ones({2}, options);
    auto axes = tyloi::cuda::zeros({2}, options.dtype(tyloi::kInt32));
    close("RoPE", rotary_embedding_cached_cuda(input, positions, frequencies, axes, 8), {1, 3, 5, 7});

    tyloi::cuda::deepseek_v4::Model model;
    model.metadata.hidden_size = model.config.hidden_size = 2;
    model.metadata.hc_mult = model.config.hc_mult = 2;
    model.metadata.rms_norm_eps = model.config.rms_norm_eps = 0;
    model.config.hc_eps = 0;
    model.output_head.function = tyloi::cuda::zeros({2, 4}, options);
    model.output_head.scale = tyloi::cuda::ones({2}, options);
    model.output_head.base = tyloi::cuda::zeros({2}, options);
    model.output_norm = tyloi::cuda::ones({2}, options);
    model.embed = tyloi::cuda::tensor(std::vector<float>{1, 0, 0, 1}, options).reshape({2, 2});
    model.lm_head = model.embed;
    const tyloi::models::CausalModel& language = model;
    auto ids = tyloi::cuda::ones({1}, options.dtype(tyloi::kInt64));
    close("embedding", language.embedding(ids).dense(), {0, 1});
    const std::vector<float> expected{3 / std::sqrt(17.f), 5 / std::sqrt(17.f)};
    auto hidden = language.normalize(input.reshape({1, 1, 2, 2}), 1, 1);
    close("residual normalization", hidden.dense(), expected);
    auto collapsed = tyloi::cuda::tensor(std::vector<float>{3, 5}, options).reshape({1, 1, 2});
    close("normalization", language.normalize(collapsed, 1, 1).dense(), expected);
    close("logits", language.logits(hidden, false, tyloi::models::LogitPrecision::input).dense(), expected);
    executor.drain();
    std::cout << "CUDA build smoke passed: sampling, GDN state, RoPE, DeepSeek V4 output\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
