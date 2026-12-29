#include "mlx_minicpmo45.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        using namespace tyloi::metal;
        if (argc > 2)
            throw std::runtime_error("usage: mfq-metal-minicpmo45-test [MODEL.mfq]");
        detail::test_minicpmo45_metal_profile_dispatch();
        detail::test_minicpmo45_qwen3_cache_equivalence();
        detail::test_minicpmo45_chunked_prefill_generation();
        detail::test_minicpmo45_qk_norm_rope();
        detail::test_minicpmo45_gqa_attention();
        detail::test_minicpmo45_gqa_reduction();
        if (argc == 2) {
            const MfqContainer model(argv[1]);
            auto runtime = MlxMiniCPMO45Runtime::load(model, 2048, true);
            if (runtime.layer_count() != 36 || runtime.maximum_context() != 2048 || runtime.vocabulary_size() <= 0) {
                throw std::runtime_error("MiniCPM-o 4.5 full-model integration geometry mismatch");
            }
        }
        std::cout << "MFQ MiniCPM-o 4.5 Qwen3 BF16/cache numerical tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
