add_library(tyloinfer-plugin-fixture MODULE fixture.cpp)
add_library(tyloinfer-plugin-bad-fixture MODULE bad_fixture.cpp)
foreach(target tyloinfer-plugin-fixture tyloinfer-plugin-bad-fixture)
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR})
    set_target_properties(${target} PROPERTIES PREFIX "")
endforeach()
add_executable(tyloinfer-plugin-loader-test loader_test.cpp)
target_compile_definitions(tyloinfer-plugin-loader-test PRIVATE NOMINMAX)
target_link_libraries(tyloinfer-plugin-loader-test PRIVATE mfq-plugin-loader)
add_dependencies(tyloinfer-plugin-loader-test tyloinfer-plugin-fixture tyloinfer-plugin-bad-fixture)
add_test(NAME tyloinfer-plugin-loader-test COMMAND tyloinfer-plugin-loader-test
    $<TARGET_FILE:tyloinfer-plugin-bad-fixture>
    $<TARGET_FILE:tyloinfer-plugin-fixture>
    "${CMAKE_CURRENT_BINARY_DIR}/test-install")
