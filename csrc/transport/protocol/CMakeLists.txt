# Shared private runtime protocol.
add_library(mfq-protocol STATIC
    protocol.cpp
    runtime.cpp
    profile.cpp
    multimodal.cpp
    metrics.cpp
    timing.cpp
    decision.cpp
    realtime.cpp
)
target_link_libraries(mfq-protocol PUBLIC mfq-engine PRIVATE mfq::json)
target_compile_definitions(mfq-protocol PRIVATE NOMINMAX)
if(WIN32)
    target_link_libraries(mfq-protocol PRIVATE advapi32)
endif()
if(MSVC)
    target_compile_options(mfq-protocol PRIVATE /utf-8 /EHsc)
endif()
