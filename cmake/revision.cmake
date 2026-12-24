# Refresh at build time, including uncommitted changes. Source archives have no Git dependency.
set(revision "unknown")
if(EXISTS "${SOURCE}/.git")
    execute_process(COMMAND git rev-parse --short=12 HEAD WORKING_DIRECTORY "${SOURCE}"
                    OUTPUT_VARIABLE hash OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(hash)
        set(revision "${hash}")
        execute_process(COMMAND git status --porcelain --untracked-files=normal WORKING_DIRECTORY "${SOURCE}"
                        OUTPUT_VARIABLE changes ERROR_QUIET)
        if(changes)
            string(APPEND revision "-dirty")
        endif()
    endif()
endif()
file(CONFIGURE OUTPUT "${OUTPUT}" CONTENT "#define UMA_BENCH_REVISION \"@revision@\"\n" @ONLY)
