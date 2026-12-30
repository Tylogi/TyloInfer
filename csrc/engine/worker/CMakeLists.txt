# Keep backend assembly and generated service code out of mfq-engine.
if(WIN32)
    add_library(tyloi-runtime SHARED)
    set(worker tyloi-runtime)
    add_executable(tyloi-engine ../../apps/windows_launcher.cpp)
    target_compile_definitions(tyloi-engine PRIVATE TYLOI_ENTRY=tyloi_engine_main)
    target_link_libraries(tyloi-engine PRIVATE tyloi-runtime)
    if(MSVC)
        target_sources(tyloi-engine PRIVATE ../../apps/utf8.manifest)
    endif()
    set_target_properties(tyloi-runtime PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
else()
    add_executable(tyloi-engine)
    set(worker tyloi-engine)
endif()
target_sources(${worker} PRIVATE main.cpp control.cpp runtime.cpp inference.cpp media.cpp
    ../requests/media/prepare.cpp ../requests/media/grid.cpp ../requests/media/images.cpp
    ../requests/media/minicpm.cpp ../requests/media/mel.cpp)
target_compile_features(${worker} PRIVATE cxx_std_20)
target_compile_definitions(${worker} PRIVATE NOMINMAX TYLOINFER_HOST_VERSION="${host_version}"
    TYLOINFER_WORKER_CUDA=$<BOOL:${TYLOINFER_BUILD_CUDA_ENGINE}>
    TYLOINFER_WORKER_METAL=$<BOOL:${TYLOINFER_BUILD_METAL_RUNTIME}>)
target_include_directories(${worker} PRIVATE "${generated}" "${PROJECT_SOURCE_DIR}")
target_link_libraries(${worker} PRIVATE mfq-transport-rpc gRPC::grpc++ protobuf::libprotobuf absl::base
    mfq-engine mfq::json)
if(MSVC)
    target_compile_options(${worker} PRIVATE /utf-8 /EHsc /bigobj)
endif()
if(TYLOINFER_BUILD_METAL_RUNTIME)
    set_target_properties(tyloi-engine PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/metal")
    add_custom_command(TARGET tyloi-engine POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E create_symlink "$<TARGET_FILE:tyloi-engine>" "${PROJECT_BINARY_DIR}/tyloi-engine"
        BYPRODUCTS "${PROJECT_BINARY_DIR}/tyloi-engine" VERBATIM)
else()
    set_target_properties(tyloi-engine PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endif()
if(NOT TYLOINFER_BUILD_CUDA_ENGINE AND NOT TYLOINFER_BUILD_METAL_RUNTIME AND CMAKE_LINK_GROUP_USING_RESCAN_SUPPORTED)
    target_link_libraries(${worker} PRIVATE "$<LINK_GROUP:RESCAN,mfq-engine,mfq-tensor>")
endif()
