find_package(absl CONFIG REQUIRED)
find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)

get_filename_component(protocol "${TYLOINFER_REPOSITORY_ROOT}/protocol" ABSOLUTE)
set(generated "${CMAKE_CURRENT_BINARY_DIR}/proto_gen")
file(GLOB schemas CONFIGURE_DEPENDS "${protocol}/*.proto")
# Removing a schema must also invalidate the outputs on Makefile generators.
set(schema_list "${CMAKE_CURRENT_BINARY_DIR}/schemas.txt")
file(CONFIGURE OUTPUT "${schema_list}" CONTENT "@schemas@" @ONLY)
foreach(schema IN LISTS schemas)
    get_filename_component(name "${schema}" NAME_WE)
    list(APPEND sources "${generated}/${name}.pb.cc" "${generated}/${name}.grpc.pb.cc")
    list(APPEND headers "${generated}/${name}.pb.h" "${generated}/${name}.grpc.pb.h")
endforeach()
add_custom_command(
    OUTPUT ${sources} ${headers}
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${generated}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${generated}"
    COMMAND protobuf::protoc "--proto_path=${protocol}" "--cpp_out=${generated}"
        "--grpc_out=${generated}" "--plugin=protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin>"
        ${schemas}
    DEPENDS "${schema_list}" ${schemas} protobuf::protoc gRPC::grpc_cpp_plugin
    VERBATIM)

if(WIN32)
    add_compile_definitions(NOMINMAX)
endif()
if(MSVC)
    add_compile_options(/utf-8 /EHsc)
endif()

add_library(mfq-transport-rpc STATIC ${sources} ${headers})
target_include_directories(mfq-transport-rpc PRIVATE "${generated}")
target_link_libraries(mfq-transport-rpc PRIVATE gRPC::grpc++ protobuf::libprotobuf absl::base)
set_target_properties(mfq-transport-rpc PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    add_executable(tyloinfer-rpc-test rpc_test.cpp)
    target_include_directories(tyloinfer-rpc-test PRIVATE "${generated}" "${PROJECT_SOURCE_DIR}")
    target_link_libraries(tyloinfer-rpc-test PRIVATE mfq-transport-rpc gRPC::grpc++ protobuf::libprotobuf)
    tyloinfer_test(cpu tyloinfer-rpc-test)

    tyloinfer_test(cpu tyloinfer-rpc-roundtrip "${TYLOINFER_NODE_EXECUTABLE}"
        "${TYLOINFER_REPOSITORY_ROOT}/app/inference/tests/rpc.test.ts" $<TARGET_FILE:tyloinfer-rpc-test>)
    set_tests_properties(tyloinfer-rpc-roundtrip PROPERTIES TIMEOUT 30)
endif()
