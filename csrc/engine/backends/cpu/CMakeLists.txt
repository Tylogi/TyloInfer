# Thread primitives do not pull in expert scheduling or model loading.
find_package(Threads REQUIRED)
add_library(mfq-host-parallel STATIC
    native/host_parallel.cpp
    native/host_parallel.h
    native/host_copy.cpp
    native/host_copy.h
    native/host_working_set.cpp
    native/host_working_set.h
    native/features.cpp
    native/features.h
    native/host_memory_copy.cpp
    native/host_memory_copy.h
    native/topology.cpp
    native/topology.h
    native/cpu_affinity_win.h
)
target_include_directories(mfq-host-parallel PRIVATE
    ${PROJECT_SOURCE_DIR}
)
target_compile_features(mfq-host-parallel PUBLIC cxx_std_17)
target_link_libraries(mfq-host-parallel PUBLIC Threads::Threads)
set_target_properties(mfq-host-parallel PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(mfq::host-parallel ALIAS mfq-host-parallel)

if(MSVC)
    target_compile_options(mfq-host-parallel PRIVATE /EHsc)
endif()

add_library(mfq-cpu-execution STATIC
    executor/expert_pool.cpp
    executor/expert_pool.h
    native/measure.cpp
    native/measure.h
)
target_include_directories(mfq-cpu-execution PRIVATE
    ${PROJECT_SOURCE_DIR}
)
target_compile_features(mfq-cpu-execution PUBLIC cxx_std_17)
target_link_libraries(mfq-cpu-execution PUBLIC mfq-host-parallel)
set_target_properties(mfq-cpu-execution PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Compressed host math; shared by CUDA offload and other host consumers.
add_library(mfq-cpu-ops STATIC
    ops/tensor.cpp
    ops/tensor.h
    ops/attention/qsa_indexer.cpp
    ops/projection/packed_tq.cpp
)
target_include_directories(mfq-cpu-ops PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/ops/projection)
target_include_directories(mfq-cpu-ops PRIVATE
    ${PROJECT_SOURCE_DIR}
)
target_link_libraries(mfq-cpu-ops PUBLIC mfq-host-parallel PRIVATE mfq-ggml)
target_compile_features(mfq-cpu-ops PUBLIC cxx_std_17)
target_compile_features(mfq-cpu-ops PRIVATE cxx_std_20)
set_target_properties(mfq-cpu-ops PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64|i.86)$")
    target_sources(mfq-host-parallel PRIVATE native/host_memory_copy_avx2.cpp)
    target_compile_definitions(mfq-host-parallel PRIVATE TYLOINFER_CPU_PACKED_AVX2=1)
    target_sources(mfq-cpu-ops PRIVATE ops/attention/qsa_indexer_avx2.cpp)
    target_sources(mfq-cpu-ops PRIVATE ops/projection/packed_tq_avx2.cpp ops/projection/packed_tq_factored_avx2.cpp)
    target_compile_definitions(mfq-cpu-ops PRIVATE TYLOINFER_CPU_PACKED_AVX2=1)
    if(MSVC)
        set_source_files_properties(ops/projection/packed_tq_avx2.cpp ops/projection/packed_tq_factored_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
        set_source_files_properties(native/host_memory_copy_avx2.cpp ops/attention/qsa_indexer_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
    else()
        set_source_files_properties(ops/projection/packed_tq_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mf16c;-mno-fma;-ffp-contract=off")
        set_source_files_properties(ops/projection/packed_tq_factored_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mf16c;-mfma;-ffp-contract=off")
        set_source_files_properties(native/host_memory_copy_avx2.cpp ops/attention/qsa_indexer_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-ffp-contract=off")
    endif()
endif()
add_library(mfq::cpu-ops ALIAS mfq-cpu-ops)

add_library(mfq-gguf-cpu STATIC native/gguf_cpu.cpp)
target_include_directories(mfq-gguf-cpu PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-gguf-cpu PUBLIC cxx_std_17)
target_link_libraries(mfq-gguf-cpu PRIVATE mfq-ggml mfq-ggml-internal-headers)
set_target_properties(mfq-gguf-cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64|i.86)$")
    set(gguf_cpu_avx2 native/gguf_cpu_avx2.cpp native/gguf_cpu_q2_avx2.cpp
        native/gguf_cpu_prepare_avx2.cpp native/gguf_cpu_k_avx2.cpp
        native/gguf_cpu_extended_avx2.cpp native/gguf_cpu_trellis_avx2.cpp)
    target_sources(mfq-gguf-cpu PRIVATE ${gguf_cpu_avx2})
    target_compile_definitions(mfq-gguf-cpu PRIVATE TYLOINFER_GGUF_CPU_AVX2=1)
    if(MSVC)
        set_source_files_properties(${gguf_cpu_avx2} PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
    else()
        set_source_files_properties(${gguf_cpu_avx2} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    endif()
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles([=[
        #include <immintrin.h>
        #if !defined(_MSC_VER)
        __attribute__((target("avx512f,avx512vl,avx512vnni")))
        #endif
        __m256i probe(__m256i a, __m256i b, __m256i c) {
            return _mm256_dpwssd_epi32(_mm256_dpbusd_epi32(a, b, c), b, c);
        }
        int main() { return 0; }
    ]=] TYLOINFER_COMPILER_GGUF_VNNI_EVEX)
    if(TYLOINFER_COMPILER_GGUF_VNNI_EVEX)
        target_compile_definitions(mfq-gguf-cpu PRIVATE TYLOINFER_GGUF_VNNI_EVEX=1)
    endif()
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        check_cxx_source_compiles([=[
            #include <immintrin.h>
            #if !defined(_MSC_VER)
            __attribute__((target("avx512vbmi,avx512bw,avx512dq,avx512vl,bmi2")))
            #endif
            __m512i probe(__m512i a, __m512i b, unsigned long long mask) {
                return _mm512_multishift_epi64_epi8(a,
                    _mm512_maskz_mov_epi16(static_cast<__mmask32>(_pdep_u64(mask, mask)), b));
            }
            int main() { return 0; }
        ]=] TYLOINFER_COMPILER_GGUF_IQ3_REGISTER)
        if(TYLOINFER_COMPILER_GGUF_IQ3_REGISTER)
            set(iq3_register_source native/gguf_cpu_iq3_register.cpp)
            target_sources(mfq-gguf-cpu PRIVATE ${iq3_register_source})
            target_compile_definitions(mfq-gguf-cpu PRIVATE TYLOINFER_GGUF_CPU_IQ3_REGISTER=1)
            if(MSVC)
                set_source_files_properties(${iq3_register_source} PROPERTIES
                    COMPILE_OPTIONS "/arch:AVX512;/fp:precise")
            else()
                set_source_files_properties(${iq3_register_source} PROPERTIES
                    COMPILE_OPTIONS "-mavx512vbmi;-mavx512bw;-mavx512dq;-mavx512vl;-mbmi2;-mfma;-mf16c;-ffp-contract=off")
            endif()
        endif()
    endif()
endif()

if(MSVC)
    target_compile_options(mfq-cpu-execution PRIVATE /EHsc)
endif()
