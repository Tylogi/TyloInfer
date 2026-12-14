if(TARGET mfq-transport)
    include(${PROJECT_SOURCE_DIR}/host/targets.cmake)
    if(WIN32)
        target_link_libraries(tyloi-runtime PRIVATE CUDA::cuda_driver)
    else()
        target_link_libraries(tyloi-host PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
    endif()
    foreach(runtime IN LISTS TYLOI_RUNTIME_TARGETS)
        target_link_libraries(${runtime} PRIVATE
            mfq-cuda-engine mfq-transport)
        if(CMAKE_LINK_GROUP_USING_RESCAN_SUPPORTED)
            target_link_libraries(${runtime} PRIVATE
                "$<LINK_GROUP:RESCAN,mfq-cuda-engine,mfq-engine,mfq-cuda-core,mfq-tensor>")
        endif()
        target_compile_definitions(${runtime} PRIVATE TYLOINFER_CLI_CUDA=1 TYLOINFER_CLI_METAL=0)
        mfq_configure_cuda_engine_target(${runtime})
        target_compile_definitions(${runtime} PRIVATE NOMINMAX)
        if(MSVC)
            target_compile_options(${runtime} PRIVATE /utf-8 /EHsc /bigobj)
        endif()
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
