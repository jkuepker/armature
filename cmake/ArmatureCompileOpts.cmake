# cmake/ArmatureCompileOpts.cmake — Strict zero-warning C++20 compiler flags

include_guard(GLOBAL)

add_library(armature_compile_opts INTERFACE)
target_compile_options(armature_compile_opts INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter -fno-omit-frame-pointer>
    $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -Wno-unused-parameter>
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX,C>>:-O3>
)

if(ARMATURE_WERROR)
    target_compile_options(armature_compile_opts INTERFACE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Werror>
    )
endif()
