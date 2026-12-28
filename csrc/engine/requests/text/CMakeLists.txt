# Tokenizer, grammar and chat templates.
# SPDX-License-Identifier: MIT AND Apache-2.0

find_package(Threads REQUIRED)

find_program(TYLOINFER_NODE_EXECUTABLE node REQUIRED)
set(_normalizer "${TYLOINFER_REPOSITORY_ROOT}/scripts/engram_normalization.mjs")
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/engram_normalization.inc"
    COMMAND "${TYLOINFER_NODE_EXECUTABLE}" "${_normalizer}" "${CMAKE_CURRENT_BINARY_DIR}/engram_normalization.inc"
    DEPENDS "${_normalizer}" VERBATIM)

add_library(mfq-tokenizer STATIC
    "${CMAKE_CURRENT_BINARY_DIR}/engram_normalization.inc"
    engram.cpp
    include/mfq_text.h
    src/mfq_text.cpp
    src/mfq_vocab.cpp
    src/mfq_vocab.h
    src/mfq_grammar.cpp
    src/mfq_grammar.h
    src/mfq_chat.cpp
    src/mfq_chat.h
    src/mfq_gguf_loader.h
    src/mfq_impl.h
    src/unicode.cpp
    src/unicode.h
    src/unicode-data.cpp
    src/unicode-data.h
    chat/common.cpp
    chat/common.h
    chat/chat-auto-parser-generator.cpp
    chat/chat-auto-parser-helpers.cpp
    chat/chat-diff-analyzer.cpp
    chat/chat-peg-parser.cpp
    chat/chat.cpp
    chat/json-schema-to-grammar.cpp
    chat/peg-parser.cpp
    chat/unicode.cpp
    chat/unicode.h
    chat/jinja/caps.cpp
    chat/jinja/lexer.cpp
    chat/jinja/parser.cpp
    chat/jinja/runtime.cpp
    chat/jinja/string.cpp
    chat/jinja/value.cpp
)
add_library(mfq::tokenizer ALIAS mfq-tokenizer)
# Keep the established target name while downstream build files migrate.
add_library(mfq-text-runtime ALIAS mfq-tokenizer)
target_include_directories(mfq-tokenizer
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/chat
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
# GGML logging macros share a header with unused static tensor helpers.
target_include_directories(mfq-tokenizer SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src)
target_compile_features(mfq-tokenizer PUBLIC cxx_std_17)
target_link_libraries(mfq-tokenizer
    PUBLIC mfq-ggml Threads::Threads
    PRIVATE mfq::json
)
set_target_properties(mfq-tokenizer PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
if(MSVC)
    set_source_files_properties(src/unicode-data.cpp PROPERTIES COMPILE_OPTIONS /w)
    target_compile_options(mfq-tokenizer
        PUBLIC
            "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
        PRIVATE /EHsc
    )
else()
    set_source_files_properties(src/unicode-data.cpp PROPERTIES COMPILE_OPTIONS -w)
endif()

if(BUILD_TESTING)
    add_executable(mfq-tokenizer-test
        tests/mfq_text_runtime_test.cpp
    )
    target_include_directories(mfq-tokenizer-test PRIVATE src ${PROJECT_SOURCE_DIR})
    target_link_libraries(mfq-tokenizer-test PRIVATE mfq-tokenizer mfq::json)
    target_compile_features(mfq-tokenizer-test PRIVATE cxx_std_17)
    add_test(NAME mfq-tokenizer-test COMMAND mfq-tokenizer-test)
endif()
