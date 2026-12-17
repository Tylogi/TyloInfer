tyloinfer_add_cuda_optimization(qwen4 1.21.0
    plugin.cpp mmq_prepare.cu repeat.cu router.cu residual.cu
    native_residual.cu prefill.cu indexed.cu indexed_short.cu decode.cu fixed.cu
    topk.cu tail.cu gdn.cu gate_up.cu down.cu)
target_link_libraries(tyloinfer-opt-qwen4 PRIVATE mfq-ggml-internal-headers)
