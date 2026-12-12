if(TARGET mfq-transport)
    add_executable(tyloi-engine
        ${PROJECT_SOURCE_DIR}/apps/runtime_main.cpp
        ${PROJECT_SOURCE_DIR}/commands/runtime.cpp
        ${PROJECT_SOURCE_DIR}/commands/cli.cpp
    )
    include(${PROJECT_SOURCE_DIR}/host/targets.cmake)
    target_link_libraries(tyloi-host PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
    foreach(runtime IN ITEMS tyloi-engine tyloi-host)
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
