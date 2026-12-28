add_library(mfq-quant-readers STATIC
    formats.cpp
    ggml/decode.cpp
    ggml/decode.h
    bytes.h
    formats.h
    dense/blob.cpp
    dense/blob.h
    sq/fp8_blob.cpp
    sq/fp8_blob.h
    quant/nint_rows.cpp
    quant/nint_blob.cpp
    quant/nint_blob.h
    quant/nvq_rows.cpp
    quant/vq_blob.cpp
    quant/vq_blob.h
    quant/mfe_quant_expert_store.cpp
    quant/mfe_index.cpp
    quant/mfe_index.h
    quant/mfe_blob.cpp
    quant/mfe_blob.h
    mx/affine.cpp
    mx/affine.h
    quant/mx_blob.cpp
    quant/mx_blob.h
    tq/table.cpp
    readers/tq_table.h
    # QSA codecs live in tensor/encoding; mutable KV policy is built by state.
    ${PROJECT_SOURCE_DIR}/engine/tensor/encoding/qsa/tq_cpu.cpp
)
target_include_directories(mfq-quant-readers PRIVATE
    ${PROJECT_SOURCE_DIR})
target_link_libraries(mfq-quant-readers PRIVATE mfq-ggml-internal-headers mfq-ggml)
target_compile_features(mfq-quant-readers PUBLIC cxx_std_17 PRIVATE cxx_std_20)
set_target_properties(mfq-quant-readers PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-quant-readers PRIVATE /EHsc)
endif()
