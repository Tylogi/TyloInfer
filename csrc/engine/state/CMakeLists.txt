find_package(Threads REQUIRED)

add_library(mfq-disk-budget STATIC disk_budget.cpp)
target_link_libraries(mfq-disk-budget PRIVATE mfq-io)
target_include_directories(mfq-disk-budget PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-disk-budget PRIVATE cxx_std_17)
set_target_properties(mfq-disk-budget PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-qsa-kv-store STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/kv/qsa_blocks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kv/qsa_blocks.h
    ${CMAKE_CURRENT_SOURCE_DIR}/kv/qsa/adaptive_cache.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kv/qsa/adaptive_cache.h
    ${CMAKE_CURRENT_SOURCE_DIR}/kv/qsa/precision_policy.h
    ${CMAKE_CURRENT_SOURCE_DIR}/kv/qsa/ram_policy.h
    ${CMAKE_CURRENT_SOURCE_DIR}/kv/qsa/ram_store.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kv/qsa/ram_store.h
    ${PROJECT_SOURCE_DIR}/engine/backends/cpu/native/qsa_fitter.cpp
)
target_include_directories(mfq-qsa-kv-store PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/engine/state
)
target_link_libraries(mfq-qsa-kv-store PUBLIC Threads::Threads mfq-quant-readers
    PRIVATE mfq-host-parallel mfq-disk-budget)
target_compile_features(mfq-qsa-kv-store PUBLIC cxx_std_17)
set_target_properties(mfq-qsa-kv-store PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-prefix-blocks STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/session/prefix_blocks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/session/prefix_blocks.h
)
target_include_directories(mfq-prefix-blocks PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/session
)
target_link_libraries(mfq-prefix-blocks PRIVATE Threads::Threads mfq-io mfq-disk-budget)
if(WIN32)
    target_link_libraries(mfq-prefix-blocks PRIVATE bcrypt)
endif()
target_compile_features(mfq-prefix-blocks PUBLIC cxx_std_17)
set_target_properties(mfq-prefix-blocks PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    target_compile_options(mfq-disk-budget PRIVATE /utf-8 /EHsc)
    target_compile_options(mfq-qsa-kv-store PRIVATE /utf-8 /EHsc)
    target_compile_options(mfq-prefix-blocks PRIVATE /utf-8 /EHsc)
endif()
