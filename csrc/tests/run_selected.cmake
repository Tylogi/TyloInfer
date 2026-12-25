# Refresh generated targets and CTest files before looking up the selector.
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${build}" --target help
    OUTPUT_VARIABLE targets COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" targets "${targets}")
foreach(line IN LISTS targets)
    string(REGEX REPLACE ":.*$" "" target "${line}")
    if(target STREQUAL selector)
        set(selection --target "${selector}")
        break()
    endif()
endforeach()
# A pure label can span several targets, so build the complete test set.
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${build}" ${selection} --parallel "${jobs}"
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${build}" --print-labels
    OUTPUT_VARIABLE lines COMMAND_ERROR_IS_FATAL ANY)
set(filter -R)
string(REPLACE "\n" ";" lines "${lines}")
foreach(line IN LISTS lines)
    string(STRIP "${line}" line)
    if(in_labels AND line STREQUAL selector)
        set(filter -L)
        break()
    elseif(line STREQUAL "All Labels:")
        set(in_labels TRUE)
    endif()
endforeach()
string(REGEX REPLACE "([][.+*?()^$|\\\\])" "\\\\\\1" literal "${selector}")
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${build}" --no-tests=error
    ${filter} "^${literal}$" --output-on-failure COMMAND_ERROR_IS_FATAL ANY)
