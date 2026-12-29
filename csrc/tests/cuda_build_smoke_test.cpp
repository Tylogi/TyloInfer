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

#include "engine/models/lfm3/config.h"
#include "engine/models/lfm3/serving.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/qwen4/runtime_family.h"
#include "tests/support/check.h"
#include <chrono>
#include <filesystem>
#include <fstream>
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
    const auto policy = [&](int maximum) { return mtp::make_depth_policy(predictor, maximum, state, {}); };
    cuda::deterministic_requested.store(true, std::memory_order_relaxed);
    for (int limit : {1, 3, 2}) {
        const auto depth = policy(limit);
        if (depth->fixed_depth() != limit || depth->depth() != limit)
            throw std::runtime_error("deterministic MTP must follow each request limit");
    }
    cuda::deterministic_requested.store(false, std::memory_order_relaxed);
    if (policy(3)->fixed_depth() != 0)
        throw std::runtime_error("normal MTP did not restore adaptive scheduling");
}
void check_probes() {
    using namespace tyloi;
    for (const auto* bad :
         {"null", "{}", R"({"model_type":null,"architectures":["D1Model"]})",
          R"({"model_type":"lfm3_vl","architectures":{}})", R"({"model_type":"lfm3_vl","architectures":[42]})"}) {
        try {
            (void)models::lfm3::Config::from_json(bad);
            throw std::runtime_error("invalid D1 identity accepted");
        } catch (const std::invalid_argument&) {
        }
    }
    const auto dir = std::filesystem::temp_directory_path() /
                     ("tyloi-d1-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct ProbeGuard {
        const std::filesystem::path& dir;
        ~ProbeGuard() {
            std::error_code error;
            std::filesystem::remove_all(dir, error);
        }
    };
    if (!std::filesystem::create_directory(dir))
        throw std::runtime_error("D1 probe directory already exists");
    ProbeGuard guard{dir};
    const auto cfg = dir / "config.json";
    const auto other = dir / "other.mfq";
    std::ofstream(other) << "MFQ";
    const std::string valid =
        R"({"architectures":["D1Model"],"model_type":"lfm3_vl","text_config":{"model_type":"lfm3"}})";
    for (const auto& bad :
         {std::string(1u << 20, ' ') + valid, std::string("{"),
          std::string(R"({"architectures":["D1Model"],"model_type":null})"), std::string(R"({"architectures":null})"),
          std::string(R"({"architectures":["D1Model"],"model_type":"lfm3_vl","text_config":{"model_type":null}})")}) {
        std::ofstream(cfg) << bad;
        if (models::lfm3::d1::has_model_config(dir) || models::lfm3::d1::has_model_config(other))
            throw std::runtime_error("invalid D1 probe matched");
    }
    std::ofstream(cfg) << valid;
    if (!models::lfm3::d1::has_model_config(dir) || models::lfm3::d1::has_model_config(other))
        throw std::runtime_error("D1 probe ignored checkpoint identity");
    const std::int64_t layers[]{1};
    const auto plan = models::qwen4::target_tap_plan(models::qwen4::Variant::released);
    models::TargetTaps taps(layers, plan.streams(4), tyloi::tensor::Device(tyloi::tensor::kCPU));
    int value = 1;
    tyloi::test::require(!taps.contains(1) && plan.input_slot(taps, 2, value),
                         "next-input tap blocked output chaining");
}
} // namespace

int main() try {
    check_deterministic_mode();
    check_probes();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    tyloi::cuda::Executor executor({}, 0);
    auto scope = executor.enter();
    const auto options = tyloi::tensor::TensorOptions()
                             .device(tyloi::tensor::Device(tyloi::tensor::kCUDA, 0))
                             .dtype(tyloi::tensor::kFloat32);
    const auto close = [](const char* stage, const tyloi::tensor::DenseTensor& actual,
                          const std::vector<float>& expected) {
        auto host = actual.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
        if (host.numel() != static_cast<std::int64_t>(expected.size()))
            throw std::runtime_error(std::string(stage) + " output size differs from the reference");
        for (std::size_t i = 0; i < expected.size(); ++i)
            if (!(std::abs(host.data_ptr<float>()[i] - expected[i]) < 1e-5f))
                throw std::runtime_error(std::string(stage) + " output differs from the reference");
    };

    auto logits = tyloi::cuda::tensor(std::vector<float>{1, 3, 2}, options).reshape({1, 3});
    if (sample_greedy_cuda(logits).cpu().item<std::int64_t>() != 1)
        throw std::runtime_error("CUDA greedy sampling did not select the largest logit");
    for (float v : {-INFINITY, INFINITY, NAN}) {
        auto invalid = tyloi::cuda::tensor(std::vector<float>{v, v}, options).reshape({1, 2});
        auto token = sample_softmax_cuda(invalid, tyloi::cuda::zeros({1}, options), 1).cpu().item<std::int64_t>();
        if (token < 0 || token >= 2)
            throw std::runtime_error("invalid softmax fallback");
    }
    auto q = tyloi::cuda::ones({1, 1, 1, 32}, options);
    auto gate = tyloi::cuda::zeros({1, 1, 1}, options);
    auto beta = tyloi::cuda::ones({1, 1, 1}, options);
    auto recurrent = gdn_cuda(q, q, q, gate, beta, std::nullopt);
    close("GDN output", recurrent[0], std::vector<float>(32, std::sqrt(32.f)));
    close("GDN state", recurrent[1], std::vector<float>(32 * 32, 1.f));

    auto input = tyloi::cuda::tensor(std::vector<float>{1, 3, 5, 7}, options).reshape({1, 1, 1, 4});
    auto positions = tyloi::cuda::zeros({1}, options.dtype(tyloi::tensor::kInt32));
    auto frequencies = tyloi::cuda::ones({2}, options);
    auto axes = tyloi::cuda::zeros({2}, options.dtype(tyloi::tensor::kInt32));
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
    auto ids = tyloi::cuda::ones({1}, options.dtype(tyloi::tensor::kInt64));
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
