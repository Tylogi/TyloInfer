# Request contracts, tokenizer, grammar, templates, and media preprocessing.
# SPDX-License-Identifier: MIT AND Apache-2.0

find_package(Threads REQUIRED)

add_library(mfq-requests STATIC
    requests.cpp
    strings.cpp
)
add_library(mfq::requests ALIAS mfq-requests)
target_include_directories(mfq-requests PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-requests PUBLIC cxx_std_20)
set_target_properties(mfq-requests PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-requests PRIVATE /utf-8 /EHsc)
endif()

add_library(mfq-tokenizer STATIC
    tokenizer/tokenizer.cpp
    tokenizer/context.cpp
    tokenizer/vocab.cpp
    tokenizer/unicode.cpp
    tokenizer/tables.cpp
)
add_library(mfq::tokenizer ALIAS mfq-tokenizer)
target_include_directories(mfq-tokenizer PUBLIC ${PROJECT_SOURCE_DIR})
# GGML logging macros share a header with unused static tensor helpers.
target_include_directories(mfq-tokenizer SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src)
target_compile_features(mfq-tokenizer PUBLIC cxx_std_20)
target_link_libraries(mfq-tokenizer
    PUBLIC mfq-ggml Threads::Threads
    PRIVATE mfq-requests mfq::json
)
set_target_properties(mfq-tokenizer PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    set_source_files_properties(tokenizer/tables.cpp PROPERTIES COMPILE_OPTIONS /w)
    target_compile_options(mfq-tokenizer
        PUBLIC
            "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
        PRIVATE /EHsc
    )
else()
    set_source_files_properties(tokenizer/tables.cpp PROPERTIES COMPILE_OPTIONS -w)
endif()

add_library(mfq-text STATIC
    pipeline/processor.cpp
    pipeline/output.cpp
    grammar/constraint.cpp
    grammar/gbnf.cpp
    grammar/schema.cpp
    jinja/caps.cpp
    jinja/lexer.cpp
    jinja/parser.cpp
    jinja/runtime.cpp
    jinja/string.cpp
    jinja/value.cpp
    chat/templates.cpp
    chat/format.cpp
    chat/peg.cpp
    chat/syntax.cpp
    chat/autoparser.cpp
    chat/helpers.cpp
    chat/diff.cpp
)
add_library(mfq::text ALIAS mfq-text)
target_include_directories(mfq-text PUBLIC ${PROJECT_SOURCE_DIR})
target_include_directories(mfq-text SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src)
target_compile_features(mfq-text PUBLIC cxx_std_20)
target_link_libraries(mfq-text
    PUBLIC mfq-requests
    PRIVATE mfq-tokenizer mfq::json
)
set_target_properties(mfq-text PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-text PRIVATE /utf-8 /EHsc)
endif()

add_library(mfq-media STATIC
    media/prepare.cpp
    media/grid.cpp
    media/images.cpp
    media/minicpm.cpp
    media/mel.cpp
)
add_library(mfq::media ALIAS mfq-media)
target_include_directories(mfq-media PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-media PUBLIC cxx_std_20)
set_target_properties(mfq-media PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-media PRIVATE /utf-8 /EHsc)
endif()
