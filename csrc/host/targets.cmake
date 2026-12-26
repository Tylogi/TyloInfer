set(TYLOI_HOST_SOURCES
    ${PROJECT_SOURCE_DIR}/host/main.cpp
    ${PROJECT_SOURCE_DIR}/host/host.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/prepare.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/grid.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/images.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/minicpm.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/mel.cpp
    ${PROJECT_SOURCE_DIR}/host/analysis.cpp
    ${PROJECT_SOURCE_DIR}/host/child.cpp
    ${PROJECT_SOURCE_DIR}/host/hardware.cpp)
set(TYLOI_COMMAND_SOURCES
    ${PROJECT_SOURCE_DIR}/commands/runtime.cpp
    ${PROJECT_SOURCE_DIR}/commands/cli.cpp)

if(WIN32)
    # Link CUDA once while keeping separate host and worker processes.
    add_library(tyloi-runtime SHARED ${TYLOI_HOST_SOURCES} ${TYLOI_COMMAND_SOURCES}
        ${PROJECT_SOURCE_DIR}/apps/runtime_main.cpp)
    target_link_libraries(tyloi-runtime PRIVATE advapi32)
    foreach(role IN ITEMS host engine)
        add_executable(tyloi-${role} ${PROJECT_SOURCE_DIR}/apps/windows_launcher.cpp)
        target_compile_definitions(tyloi-${role} PRIVATE TYLOI_ENTRY=tyloi_${role}_main)
        target_link_libraries(tyloi-${role} PRIVATE tyloi-runtime)
        if(MSVC)
            target_sources(tyloi-${role} PRIVATE ${PROJECT_SOURCE_DIR}/apps/utf8.manifest)
        endif()
        set_target_properties(tyloi-${role} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
    endforeach()
    set(TYLOI_RUNTIME_TARGETS tyloi-runtime)
    set(TYLOI_CLI_COMPILE_TARGETS ${TYLOI_RUNTIME_TARGETS})
else()
    add_library(tyloi-cli-common OBJECT ${TYLOI_COMMAND_SOURCES})
    add_executable(tyloi-engine ${PROJECT_SOURCE_DIR}/apps/runtime_main.cpp)
    add_executable(tyloi-host ${TYLOI_HOST_SOURCES})
    target_link_libraries(tyloi-engine PRIVATE tyloi-cli-common)
    target_link_libraries(tyloi-host PRIVATE tyloi-cli-common)
    target_compile_definitions(tyloi-host PRIVATE NOMINMAX)
    set(TYLOI_RUNTIME_TARGETS tyloi-engine tyloi-host)
    set(TYLOI_CLI_COMPILE_TARGETS ${TYLOI_RUNTIME_TARGETS} tyloi-cli-common)
endif()
add_dependencies(tyloi-host tyloi-engine)
