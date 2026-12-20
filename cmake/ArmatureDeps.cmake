# cmake/ArmatureDeps.cmake — Portable discovery for simdjson, llhttp, and fmt
#
# Discovery order (per library):
#   1. Already-defined target from a parent project (e.g., simdjson / llhttp / fmt)
#   2. Homebrew prefix (/opt/homebrew/opt/<pkg>) on macOS (when ARMATURE_USE_SYSTEM_DEPS=ON)
#   3. CMake find_package / pkg-config / standard system paths (when ARMATURE_USE_SYSTEM_DEPS=ON)
#   4. FetchContent fallback (when ARMATURE_ALLOW_FETCHCONTENT=ON)

include_guard(GLOBAL)
include(FetchContent)

find_package(Threads REQUIRED)
find_package(PkgConfig QUIET)

function(_armature_try_system_lib ALIAS_NAME PKG_NAME HEADER LIB_NAMES)
    if(NOT ARMATURE_USE_SYSTEM_DEPS)
        return()
    endif()

    set(_inc_hints "")
    set(_lib_hints "")
    if(APPLE)
        list(APPEND _inc_hints "/opt/homebrew/opt/${PKG_NAME}/include" "/usr/local/opt/${PKG_NAME}/include")
        list(APPEND _lib_hints "/opt/homebrew/opt/${PKG_NAME}/lib" "/usr/local/opt/${PKG_NAME}/lib")
    endif()
    list(APPEND _inc_hints "/usr/local/include" "/usr/include")
    list(APPEND _lib_hints "/usr/local/lib" "/usr/lib" "/usr/lib/x86_64-linux-gnu" "/usr/lib/aarch64-linux-gnu")

    find_path(_ARM_INC_${ALIAS_NAME} NAMES ${HEADER} HINTS ${_inc_hints})
    find_library(_ARM_LIB_${ALIAS_NAME} NAMES ${LIB_NAMES} HINTS ${_lib_hints})
    if(_ARM_INC_${ALIAS_NAME} AND _ARM_LIB_${ALIAS_NAME})
        add_library(armature::${ALIAS_NAME} INTERFACE IMPORTED GLOBAL)
        target_include_directories(armature::${ALIAS_NAME} SYSTEM INTERFACE "${_ARM_INC_${ALIAS_NAME}}")
        target_link_libraries(armature::${ALIAS_NAME} INTERFACE "${_ARM_LIB_${ALIAS_NAME}}")
        target_compile_definitions(armature::${ALIAS_NAME} INTERFACE ARMATURE_HAS_${ALIAS_NAME}=1)
        message(STATUS "armature dep ${ALIAS_NAME}: system (${_ARM_LIB_${ALIAS_NAME}})")
    endif()
endfunction()

# ---- simdjson ----
if(NOT TARGET armature::SIMDJSON)
    if(TARGET simdjson)
        add_library(armature::SIMDJSON INTERFACE IMPORTED GLOBAL)
        target_link_libraries(armature::SIMDJSON INTERFACE simdjson)
        target_compile_definitions(armature::SIMDJSON INTERFACE ARMATURE_HAS_SIMDJSON=1)
    else()
        _armature_try_system_lib(SIMDJSON simdjson simdjson.h "simdjson")
    endif()
endif()
if(NOT TARGET armature::SIMDJSON AND ARMATURE_ALLOW_FETCHCONTENT)
    set(SIMDJSON_DEVELOPER_MODE OFF CACHE BOOL "" FORCE)
    set(SIMDJSON_ENABLE_THREADS ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        simdjson
        GIT_REPOSITORY https://github.com/simdjson/simdjson.git
        GIT_TAG        v3.10.1
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(simdjson)
    if(TARGET simdjson)
        target_compile_options(simdjson PRIVATE -w)
    endif()
    add_library(armature::SIMDJSON INTERFACE IMPORTED GLOBAL)
    target_link_libraries(armature::SIMDJSON INTERFACE simdjson)
    target_compile_definitions(armature::SIMDJSON INTERFACE ARMATURE_HAS_SIMDJSON=1)
endif()

# ---- llhttp ----
if(NOT TARGET armature::LLHTTP)
    if(TARGET llhttp_static)
        add_library(armature::LLHTTP INTERFACE IMPORTED GLOBAL)
        target_link_libraries(armature::LLHTTP INTERFACE llhttp_static)
        target_compile_definitions(armature::LLHTTP INTERFACE ARMATURE_HAS_LLHTTP=1)
    elseif(TARGET llhttp)
        add_library(armature::LLHTTP INTERFACE IMPORTED GLOBAL)
        target_link_libraries(armature::LLHTTP INTERFACE llhttp)
        target_compile_definitions(armature::LLHTTP INTERFACE ARMATURE_HAS_LLHTTP=1)
    else()
        _armature_try_system_lib(LLHTTP llhttp llhttp.h "llhttp;llhttp_static")
    endif()
endif()
if(NOT TARGET armature::LLHTTP AND ARMATURE_ALLOW_FETCHCONTENT)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(BUILD_STATIC_LIBS ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        llhttp
        GIT_REPOSITORY https://github.com/nodejs/llhttp.git
        GIT_TAG        release/v9.2.1
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(llhttp)
    foreach(_t IN ITEMS llhttp_static llhttp)
        if(TARGET ${_t})
            target_compile_options(${_t} PRIVATE -w)
        endif()
    endforeach()
    add_library(armature::LLHTTP INTERFACE IMPORTED GLOBAL)
    if(TARGET llhttp_static)
        target_link_libraries(armature::LLHTTP INTERFACE llhttp_static)
    else()
        target_link_libraries(armature::LLHTTP INTERFACE llhttp)
    endif()
    target_compile_definitions(armature::LLHTTP INTERFACE ARMATURE_HAS_LLHTTP=1)
endif()

# ---- fmt ----
if(NOT TARGET armature::FMT)
    if(TARGET fmt::fmt)
        add_library(armature::FMT INTERFACE IMPORTED GLOBAL)
        target_link_libraries(armature::FMT INTERFACE fmt::fmt)
        target_compile_definitions(armature::FMT INTERFACE ARMATURE_HAS_FMT=1)
    else()
        _armature_try_system_lib(FMT fmt fmt/core.h "fmt")
    endif()
endif()
if(NOT TARGET armature::FMT AND ARMATURE_ALLOW_FETCHCONTENT)
    set(FMT_DOC OFF CACHE BOOL "" FORCE)
    set(FMT_TEST OFF CACHE BOOL "" FORCE)
    set(FMT_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        fmt
        GIT_REPOSITORY https://github.com/fmtlib/fmt.git
        GIT_TAG        11.0.2
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(fmt)
    if(TARGET fmt)
        target_compile_options(fmt PRIVATE -w)
    endif()
    add_library(armature::FMT INTERFACE IMPORTED GLOBAL)
    target_link_libraries(armature::FMT INTERFACE fmt::fmt)
    target_compile_definitions(armature::FMT INTERFACE ARMATURE_HAS_FMT=1)
endif()

foreach(_req IN ITEMS SIMDJSON LLHTTP FMT)
    if(NOT TARGET armature::${_req})
        message(FATAL_ERROR "armature requires ${_req}; install it or enable ARMATURE_ALLOW_FETCHCONTENT=ON")
    endif()
endforeach()
