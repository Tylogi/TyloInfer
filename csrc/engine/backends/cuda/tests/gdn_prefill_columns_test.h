#pragma once
#include "capture_fixture.h"
#include "engine/backends/cuda/native/env.h"

class GdnColumnsScope {
    std::string previous_;
    bool present_;
    const char* key_;

  public:
    explicit GdnColumnsScope(int columns, const char* key = "TYLOINFER_GDN_PREFILL_COLUMNS")
        : present_(tyloi::cuda::env_lookup(key) != nullptr), key_(key) {
        if (present_)
            previous_ = tyloi::cuda::env_lookup(key_);
        set(columns, key_);
    }
    static void set(int columns, const char* key = "TYLOINFER_GDN_PREFILL_COLUMNS") {
        const auto value = columns < 0 ? std::string() : std::to_string(columns);
        try {
            if (value.empty())
                tyloi::cuda::env_clear(key);
            else
                tyloi::cuda::env_set(key, value.c_str());
        } catch (const std::runtime_error& error) {
            throw std::runtime_error(std::string("GDN columns option: ") + error.what());
        }
    }
    ~GdnColumnsScope() {
        if (present_)
            tyloi::cuda::env_set(key_, previous_.c_str());
        else
            tyloi::cuda::env_clear(key_);
    }
};

void gdn_prefill_columns_case() {
    GdnColumnsScope keyhead(0, "TYLOINFER_GDN_PREFILL_KEYHEAD");
    GdnColumnsScope option(0);
    const auto bits = [](const tyloi::DenseTensor& a, const tyloi::DenseTensor& b, const char* label) {
        auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
        if (x.sizes() != y.sizes() || std::memcmp(x.data_ptr(), y.data_ptr(), x.numel() * x.element_size()))
            throw std::runtime_error(std::string(label) + " differs");
    };
    int cases = 0;
    for (int batch : {1, 2})
        for (int tokens : {1, 2, 3, 4, 5, 6, 8, 31, 1024})
            for (bool transposed : {false, true})
                for (bool tiled : {false, true})
                    for (bool initial : {false, true}) {
                        constexpr int width = 128, nk = 2, nv = 6;
                        auto q = data({batch, nk, tokens, width}, 361, .04f).to(tyloi::kFloat32);
                        auto k = data({batch, nk, tokens, width}, 362, .04f).to(tyloi::kFloat32);
                        auto v = data({batch, nv, tokens, width}, 363, .19f).to(tyloi::kFloat32);
                        auto g = tb::ones({batch, nv, tokens}, q.options()) * (-.07f);
                        auto beta = tb::ones({batch, nv, tokens}, q.options()) * .21f;
                        auto state = data({batch, nv, width, width}, 364, .03f).to(tyloi::kFloat32);
                        const auto call = [&](bool inplace) {
                            if (tiled) {
                                auto s = initial ? state.clone() : tb::zeros(state.sizes(), state.options());
                                return (transposed ? gdn_inplace_transposed_tiled_cuda
                                                   : gdn_inplace_tiled_cuda)(q, k, v, g, beta, s);
                            }
                            if (inplace) {
                                auto s = state.clone();
                                return (transposed ? gdn_inplace_transposed_cuda : gdn_inplace_cuda)(q, k, v, g, beta,
                                                                                                     s);
                            }
                            MfqOptional<tyloi::DenseTensor> input;
                            if (initial)
                                input = state;
                            return (transposed ? gdn_transposed_cuda : gdn_cuda)(q, k, v, g, beta, input);
                        };
                        GdnColumnsScope::set(0);
                        auto expected = call(false);
                        for (int columns : {2, 4}) {
                            GdnColumnsScope::set(columns);
                            auto actual = call(false);
                            bits(actual[0], expected[0], "GDN multi-column output");
                            bits(actual[1], expected[1], "GDN multi-column state");
                            ++cases;
                            if (initial && !tiled) {
                                actual = call(true);
                                bits(actual[0], expected[0], "GDN inplace output");
                                bits(actual[1], expected[1], "GDN inplace state");
                                ++cases;
                            }
                        }
                    }
    // Independent FP64 recurrence: decay, dot, rank-one update, and query dot.
    constexpr int D = 128, Hq = 2, Hv = 6, T = 17;
    auto q = data({1, Hq, T, D}, 371, .04f).to(tyloi::kFloat32), k = data({1, Hq, T, D}, 372, .04f).to(tyloi::kFloat32);
    auto v = data({1, Hv, T, D}, 373, .19f).to(tyloi::kFloat32),
         state = data({1, Hv, D, D}, 374, .03f).to(tyloi::kFloat32);
    auto g = tb::ones({1, Hv, T}, q.options()) * (-.07f), beta = tb::ones({1, Hv, T}, q.options()) * .21f;
    auto qc = q.cpu(), kc = k.cpu(), vc = v.cpu(), sc = state.cpu(), gc = g.cpu(), bc = beta.cpu();
    std::vector<float> expected_output(Hv * T * D), expected_state(Hv * D * D);
    for (int h = 0; h < Hv; ++h) {
        const int kh = h / (Hv / Hq);
        std::vector<double> s(D * D);
        for (int i = 0; i < D * D; ++i)
            s[i] = sc.data_ptr<float>()[h * D * D + i];
        for (int t = 0; t < T; ++t) {
            const double decay = std::exp(double(gc.data_ptr<float>()[h * T + t]));
            for (int col = 0; col < D; ++col) {
                double dot = 0;
                for (int row = 0; row < D; ++row)
                    dot += s[row * D + col] * kc.data_ptr<float>()[(kh * T + t) * D + row];
                const double delta =
                    (vc.data_ptr<float>()[(h * T + t) * D + col] - decay * dot) * bc.data_ptr<float>()[h * T + t];
                double attended = 0;
                for (int row = 0; row < D; ++row) {
                    s[row * D + col] = decay * s[row * D + col] + kc.data_ptr<float>()[(kh * T + t) * D + row] * delta;
                    attended += s[row * D + col] * qc.data_ptr<float>()[(kh * T + t) * D + row];
                }
                expected_output[(h * T + t) * D + col] = float(attended / std::sqrt(double(D)));
            }
        }
        for (int i = 0; i < D * D; ++i)
            expected_state[h * D * D + i] = float(s[i]);
    }
    for (int columns : {2, 4}) {
        GdnColumnsScope::set(columns);
        auto actual = gdn_cuda(q, k, v, g, beta, state);
        equal(actual[0], tb::tensor(expected_output).reshape({1, Hv, T, D}), "GDN FP64 output oracle", 2e-7f, 5e-5f);
        equal(actual[1], tb::tensor(expected_state).reshape({1, Hv, D, D}), "GDN FP64 state oracle", 2e-7f, 5e-5f);
    }
    std::cout << "GDN prefill multi-column exact cases=" << cases << " plus FP64 output/state oracle PASS\n";
}
