add_library(tyloinfer-plugin-fixture MODULE fixture.cpp)
add_library(tyloinfer-plugin-bad-fixture MODULE fixture.cpp)
foreach(target tyloinfer-plugin-fixture tyloinfer-plugin-bad-fixture)
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR})
    set_target_properties(${target} PROPERTIES PREFIX "")
endforeach()
target_compile_definitions(tyloinfer-plugin-bad-fixture PRIVATE TYLOINFER_TEST_BAD_ABI=1)
add_executable(tyloinfer-plugin-loader-test loader_test.cpp ${PROJECT_SOURCE_DIR}/engine/plugins/loader.cpp)
target_include_directories(tyloinfer-plugin-loader-test PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_features(tyloinfer-plugin-loader-test PRIVATE cxx_std_20)
target_compile_definitions(tyloinfer-plugin-loader-test PRIVATE NOMINMAX)
target_link_libraries(tyloinfer-plugin-loader-test PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(tyloinfer-plugin-loader-test tyloinfer-plugin-fixture tyloinfer-plugin-bad-fixture)
add_test(NAME tyloinfer-plugin-loader-test COMMAND tyloinfer-plugin-loader-test
    $<TARGET_FILE:tyloinfer-plugin-bad-fixture>
    $<TARGET_FILE:tyloinfer-plugin-fixture>
    "${CMAKE_CURRENT_BINARY_DIR}/test-install")
