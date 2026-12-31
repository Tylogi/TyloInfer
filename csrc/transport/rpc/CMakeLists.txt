find_package(absl CONFIG REQUIRED)
find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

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

add_library(mfq-transport-rpc STATIC ${sources} ${headers} transport.cpp auth.cpp convert.cpp plan.cpp instances.cpp forward.cpp server.cpp)
target_compile_features(mfq-transport-rpc PRIVATE cxx_std_20)
file(READ "${TYLOINFER_REPOSITORY_ROOT}/package.json" manifest)
string(JSON host_version GET "${manifest}" version)
target_compile_definitions(mfq-transport-rpc PRIVATE TYLOINFER_HOST_VERSION="${host_version}")
target_include_directories(mfq-transport-rpc PRIVATE "${generated}" "${PROJECT_SOURCE_DIR}")
target_link_libraries(mfq-transport-rpc PRIVATE gRPC::grpc++ protobuf::libprotobuf absl::base OpenSSL::Crypto mfq::json)
if(WIN32)
    target_link_libraries(mfq-transport-rpc PRIVATE advapi32)
endif()
set_target_properties(mfq-transport-rpc PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(NOT TYLOINFER_BUILD_HIP_RUNTIME)
    add_subdirectory("${PROJECT_SOURCE_DIR}/engine/worker" "${PROJECT_BINARY_DIR}/engine/worker")
endif()

if(BUILD_TESTING)
    add_executable(tyloinfer-rpc-worker-fixture rpc_worker_fixture.cpp)
    target_include_directories(tyloinfer-rpc-worker-fixture PRIVATE "${generated}" "${PROJECT_SOURCE_DIR}")
    target_compile_features(tyloinfer-rpc-worker-fixture PRIVATE cxx_std_20)
    target_link_libraries(tyloinfer-rpc-worker-fixture PRIVATE mfq-transport-rpc gRPC::grpc++ protobuf::libprotobuf
        absl::absl_check)

    add_executable(tyloinfer-rpc-supervisor-test rpc_supervisor_test.cpp
        "${PROJECT_SOURCE_DIR}/host/supervisor_fixture.cpp" "${PROJECT_SOURCE_DIR}/host/process.cpp"
        "${PROJECT_SOURCE_DIR}/host/ledger.cpp")
    target_include_directories(tyloinfer-rpc-supervisor-test PRIVATE "${generated}" "${PROJECT_SOURCE_DIR}")
    target_compile_features(tyloinfer-rpc-supervisor-test PRIVATE cxx_std_20)
    target_link_libraries(tyloinfer-rpc-supervisor-test PRIVATE mfq-transport-rpc mfq-plan
        gRPC::grpc++ protobuf::libprotobuf absl::absl_check)
    add_dependencies(tyloinfer-rpc-supervisor-test tyloinfer-rpc-worker-fixture)
    tyloinfer_test(cpu tyloinfer-rpc-supervisor-test tyloinfer-rpc-supervisor-test
        $<TARGET_FILE:tyloinfer-rpc-worker-fixture>)
    set_tests_properties(tyloinfer-rpc-supervisor-test PROPERTIES TIMEOUT 60)

    add_executable(tyloinfer-rpc-test rpc_test.cpp)
    target_include_directories(tyloinfer-rpc-test PRIVATE "${generated}" "${PROJECT_SOURCE_DIR}")
    target_link_libraries(tyloinfer-rpc-test PRIVATE mfq-transport-rpc gRPC::grpc++ protobuf::libprotobuf absl::absl_check)
    tyloinfer_test(cpu tyloinfer-rpc-test)
    add_executable(tyloinfer-rpc-auth-test auth_test.cpp)
    target_include_directories(tyloinfer-rpc-auth-test PRIVATE "${generated}" "${PROJECT_SOURCE_DIR}")
    target_link_libraries(tyloinfer-rpc-auth-test PRIVATE mfq-transport-rpc gRPC::grpc++ protobuf::libprotobuf absl::absl_check)
    target_compile_features(tyloinfer-rpc-auth-test PRIVATE cxx_std_20)
    tyloinfer_test(cpu tyloinfer-rpc-auth-test)

    tyloinfer_test(cpu tyloinfer-rpc-roundtrip "${TYLOINFER_NODE_EXECUTABLE}"
        "${TYLOINFER_REPOSITORY_ROOT}/app/shared/inference/tests/rpc.test.ts" $<TARGET_FILE:tyloinfer-rpc-test>)
    set_tests_properties(tyloinfer-rpc-roundtrip PROPERTIES TIMEOUT 30)
endif()
