# Imported targets may describe either a DLL or its import library. In
# particular, FindSQLite3 creates an UNKNOWN target for sqlite3.lib, so
# TARGET_RUNTIME_DLLS alone cannot locate its runtime in the SDK's bin folder.
function(tyloinfer_test_runtime test)
    if(NOT WIN32)
        return()
    endif()
    foreach(dependency IN LISTS ARGN)
        if(NOT TARGET "${dependency}")
            message(FATAL_ERROR "Unknown runtime dependency target: ${dependency}")
        endif()
        get_target_property(_type "${dependency}" TYPE)
        if(_type STREQUAL "INTERFACE_LIBRARY")
            message(FATAL_ERROR "Runtime dependency must name a binary target: ${dependency}")
        endif()
        # Keep configuration selection in the target expression. The adjacent
        # bin locations cover SDK import libraries in lib/ and lib/<arch>/;
        # the target's actual binary directory takes precedence for DLL targets.
        set_property(TEST "${test}" APPEND PROPERTY ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:${dependency}>/../../bin"
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:${dependency}>/../bin"
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:${dependency}>")
    endforeach()
endfunction()
