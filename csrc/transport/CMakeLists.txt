# Private HTTP/stdio transport for Engine applications.

find_package(Threads REQUIRED)
add_subdirectory(protocol)
if(TYLOINFER_BUILD_RPC)
    add_subdirectory(rpc)
endif()

# Keep httplib's macros and include directory exclusive to the HTTP translation unit.
add_library(mfq-transport-http OBJECT src/http.cpp)
target_include_directories(mfq-transport-http PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(mfq-transport-http PRIVATE mfq-protocol mfq::json mfq::http)
target_compile_definitions(mfq-transport-http PRIVATE NOMINMAX)
set_target_properties(mfq-transport-http PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-transport STATIC
    include/transport.h
    src/stdio.cpp
)
add_library(mfq::transport ALIAS mfq-transport)
target_include_directories(mfq-transport PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(mfq-transport PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(mfq-transport
    PUBLIC mfq-engine mfq-protocol
    PRIVATE mfq-transport-http mfq::json Threads::Threads
)
target_compile_definitions(mfq-transport PRIVATE NOMINMAX)
target_compile_features(mfq-transport PUBLIC cxx_std_17)
set_target_properties(mfq-transport PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(WIN32)
    target_link_libraries(mfq-transport PRIVATE advapi32)
endif()
if(MSVC)
    target_compile_options(mfq-transport-http PRIVATE /utf-8 /EHsc)
    target_compile_options(mfq-transport PRIVATE /utf-8 /EHsc)
endif()
