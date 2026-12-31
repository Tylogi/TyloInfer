add_library(mfq-host-inspection STATIC model/inspect.cpp)
target_link_libraries(mfq-host-inspection PUBLIC mfq-model-source PRIVATE mfq::json mfq-plan)
set_target_properties(mfq-host-inspection PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-host-inspection PRIVATE /utf-8 /EHsc)
endif()

target_compile_definitions(mfq-host-inspection PRIVATE TYLOINFER_CUDA_LAYOUT=$<BOOL:${TYLOINFER_BUILD_CUDA_ENGINE}>)
if(TYLOINFER_BUILD_CUDA_ENGINE)
    target_link_libraries(mfq-host-inspection PRIVATE mfq-model-layout)
endif()

if(NOT TYLOINFER_BUILD_RPC)
    return()
endif()

add_executable(tyloi-host control.cpp hardware.cpp process.cpp ledger.cpp)
target_link_libraries(tyloi-host PRIVATE mfq-transport-rpc mfq-host-inspection mfq-host-memory mfq::json ${CMAKE_DL_LIBS})
set_target_properties(tyloi-host PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

# Read the ABI constant without pulling the plugin interface into the host.
set(abi_header "${PROJECT_SOURCE_DIR}/plugins/abi.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${abi_header}")
file(STRINGS "${abi_header}" abi_line REGEX "^#define TYLOINFER_PLUGIN_ABI [0-9]+u?$")
if(NOT abi_line MATCHES " ([0-9]+)u?$")
    message(FATAL_ERROR "Cannot read TYLOINFER_PLUGIN_ABI")
endif()
target_compile_definitions(tyloi-host PRIVATE TYLOINFER_HOST_PLUGIN_ABI=${CMAKE_MATCH_1} NOMINMAX)
if(TYLOINFER_BUILD_CUDA_ENGINE)
    target_compile_definitions(tyloi-host PRIVATE TYLOINFER_HOST_BACKEND="cuda"
        TYLOINFER_HOST_CUDA_MAJOR=${CUDAToolkit_VERSION_MAJOR} TYLOINFER_HOST_CUDA_MINOR=${CUDAToolkit_VERSION_MINOR})
elseif(TYLOINFER_BUILD_METAL_RUNTIME)
    target_compile_definitions(tyloi-host PRIVATE TYLOINFER_HOST_BACKEND="metal")
    set_target_properties(tyloi-host PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/metal")
    add_custom_command(TARGET tyloi-host POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E create_symlink "$<TARGET_FILE:tyloi-host>" "${PROJECT_BINARY_DIR}/tyloi-host"
        BYPRODUCTS "${PROJECT_BINARY_DIR}/tyloi-host" VERBATIM)
elseif(TYLOINFER_BUILD_HIP_RUNTIME)
    target_compile_definitions(tyloi-host PRIVATE TYLOINFER_HOST_BACKEND="hip")
endif()
if(WIN32)
    target_link_libraries(tyloi-host PRIVATE advapi32)
endif()
if(MSVC)
    target_sources(tyloi-host PRIVATE ${PROJECT_SOURCE_DIR}/cmake/utf8.manifest)
    target_compile_options(tyloi-host PRIVATE /utf-8 /EHsc)
endif()
if(BUILD_TESTING)
    tyloinfer_test(cpu tyloinfer-rpc-host "${TYLOINFER_NODE_EXECUTABLE}"
        "${TYLOINFER_REPOSITORY_ROOT}/app/shared/inference/tests/rpc-host.test.ts" $<TARGET_FILE:tyloi-host>)
    tyloinfer_test(cpu tyloinfer-rpc-plan "${TYLOINFER_NODE_EXECUTABLE}"
        "${TYLOINFER_REPOSITORY_ROOT}/app/shared/inference/tests/models-load-plan.test.ts" $<TARGET_FILE:tyloi-host>)
    set_tests_properties(tyloinfer-rpc-host tyloinfer-rpc-plan PROPERTIES TIMEOUT 60)
    if(TYLOINFER_BUILD_CUDA_ENGINE)
        tyloinfer_test(gpu-fast tyloinfer-rpc-engine "${TYLOINFER_NODE_EXECUTABLE}"
            "${TYLOINFER_REPOSITORY_ROOT}/app/shared/inference/tests/rpc-engine.test.ts" $<TARGET_FILE:tyloi-host>)
        set_tests_properties(tyloinfer-rpc-engine PROPERTIES TIMEOUT 90)
    endif()
endif()
