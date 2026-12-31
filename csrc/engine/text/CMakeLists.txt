# Pure CPU text processing: tokenizer, grammar, Jinja templates, chat parsing, and streaming.
# SPDX-License-Identifier: MIT AND Apache-2.0

find_package(Threads REQUIRED)

add_library(mfq-tokenizer STATIC
    tokenizer/tokenizer.cpp
    tokenizer/context.cpp
    tokenizer/vocab.cpp
    tokenizer/unicode.cpp
    tokenizer/tables.cpp
)
add_library(mfq::tokenizer ALIAS mfq-tokenizer)
target_include_directories(mfq-tokenizer PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-tokenizer PUBLIC cxx_std_20)
target_link_libraries(mfq-tokenizer
    PUBLIC mfq-ggml Threads::Threads
    PRIVATE mfq-util mfq::json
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
    processor.cpp
    stream.cpp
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
target_compile_features(mfq-text PUBLIC cxx_std_20)
target_link_libraries(mfq-text
    PUBLIC mfq-requests
    PRIVATE mfq-tokenizer mfq-util mfq::json
)
set_target_properties(mfq-text PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-text PRIVATE /utf-8 /EHsc)
endif()
