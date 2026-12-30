if(TARGET mfq-transport)
    include(${PROJECT_SOURCE_DIR}/host/targets.cmake)
    if(WIN32)
        target_link_libraries(tyloi-runtime PRIVATE CUDA::cuda_driver)
    elseif(TYLOINFER_BUILD_RPC)
        target_link_libraries(tyloi-engine PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
    else()
        target_link_libraries(tyloi-host PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
    endif()
    foreach(target IN LISTS TYLOI_CLI_COMPILE_TARGETS)
        target_link_libraries(${target} PRIVATE mfq-transport)
        target_compile_definitions(${target} PRIVATE TYLOINFER_CLI_CUDA=1 TYLOINFER_CLI_METAL=0 NOMINMAX)
        mfq_configure_cuda_engine_target(${target})
        if(MSVC)
            target_compile_options(${target} PRIVATE /utf-8 /EHsc /bigobj)
        endif()
    endforeach()
    foreach(runtime IN LISTS TYLOI_RUNTIME_TARGETS)
        # Resolve transport and protocol references before rescanning the engine archives.
        target_link_libraries(${runtime} PRIVATE mfq-protocol mfq-cuda-engine)
        tyloinfer_rescan_cuda_engine(${runtime})
        set_target_properties(${runtime} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
        )
        if(NOT WIN32)
            set(TYLOINFER_SYSTEM_RUNTIME_DIR
                "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}" CACHE PATH
                "directory containing the host libstdc++ runtime")
            set_property(TARGET ${runtime} PROPERTY
                BUILD_RPATH "${TYLOINFER_SYSTEM_RUNTIME_DIR}")
        endif()
    endforeach()
endif()
