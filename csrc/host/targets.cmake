add_executable(tyloi-host
    ${PROJECT_SOURCE_DIR}/host/main.cpp
    ${PROJECT_SOURCE_DIR}/host/host.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/prepare.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/grid.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/images.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/minicpm.cpp
    ${PROJECT_SOURCE_DIR}/engine/requests/media/mel.cpp
    ${PROJECT_SOURCE_DIR}/host/analysis.cpp
    ${PROJECT_SOURCE_DIR}/host/child.cpp
    ${PROJECT_SOURCE_DIR}/host/hardware.cpp
    ${PROJECT_SOURCE_DIR}/commands/runtime.cpp
    ${PROJECT_SOURCE_DIR}/commands/cli.cpp)
target_compile_features(tyloi-host PRIVATE cxx_std_20)
target_include_directories(tyloi-host PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_definitions(tyloi-host PRIVATE NOMINMAX)
if(WIN32)
    target_link_libraries(tyloi-host PRIVATE advapi32)
endif()
add_dependencies(tyloi-host tyloi-engine)
