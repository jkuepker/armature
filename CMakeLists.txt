cmake_minimum_required(VERSION 3.25)

project(armature VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Detect standalone vs embedded subproject build
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(_ARMATURE_IS_TOPLEVEL ON)
else()
    set(_ARMATURE_IS_TOPLEVEL OFF)
endif()

option(ARMATURE_BUILD_TESTS       "Build unit and property tests under tests/" ${_ARMATURE_IS_TOPLEVEL})
option(ARMATURE_BUILD_EXAMPLES    "Build examples/starter_engine/"             ${_ARMATURE_IS_TOPLEVEL})
option(ARMATURE_WERROR            "Treat warnings as errors"                   OFF)
option(ARMATURE_USE_SYSTEM_DEPS   "Prefer Homebrew/system simdjson/llhttp/fmt" ON)
option(ARMATURE_ALLOW_FETCHCONTENT "Fallback to FetchContent if deps missing"  ON)
option(ARMATURE_INSTALL           "Generate install() rules and the ArmatureConfig.cmake package" ${_ARMATURE_IS_TOPLEVEL})

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ArmatureCompileOpts)
include(ArmatureDeps)
if(ARMATURE_BUILD_TESTS)
    include(CTest)
endif()

# -----------------------------------------------------------------------------
# Public pure-C++20 headers (zero GPU or third-party header leakage)
# -----------------------------------------------------------------------------
add_library(armature_headers INTERFACE)
target_include_directories(armature_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
# Warning flags (incl. -Werror) are build-tree only: never exported to package consumers.
target_link_libraries(armature_headers INTERFACE
    $<BUILD_INTERFACE:armature_compile_opts>
    Threads::Threads
)
add_library(armature::headers ALIAS armature_headers)

# -----------------------------------------------------------------------------
# 1. armature_platform (tiny OS shims: F_NOCACHE/O_DIRECT, socket flags)
# -----------------------------------------------------------------------------
file(GLOB _ARM_PLATFORM_SRCS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/platform/*.cpp"
)
add_library(armature_platform STATIC ${_ARM_PLATFORM_SRCS})
target_link_libraries(armature_platform PUBLIC armature_headers)
target_include_directories(armature_platform PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)
add_library(armature::platform ALIAS armature_platform)

# -----------------------------------------------------------------------------
# 2. armature_tokenizer (BPE/tiktoken/HF, pretokenizers, templates, parsers, JSON grammar)
# -----------------------------------------------------------------------------
file(GLOB_RECURSE _ARM_TOKENIZER_SRCS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizer/*.cpp"
)
add_library(armature_tokenizer STATIC ${_ARM_TOKENIZER_SRCS})
target_link_libraries(armature_tokenizer
    PUBLIC  armature_headers
    PRIVATE armature::SIMDJSON
)
target_include_directories(armature_tokenizer PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizer")
add_library(armature::tokenizer ALIAS armature_tokenizer)

# -----------------------------------------------------------------------------
# 3. armature_cache (RadixTree, Scheduler, SuffixAutomaton, AdaptiveSpec, BLAKE3, SsdStore)
# -----------------------------------------------------------------------------
file(GLOB _ARM_CACHE_SRCS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/cache/*.cpp"
)
add_library(armature_cache STATIC ${_ARM_CACHE_SRCS})
target_link_libraries(armature_cache
    PUBLIC  armature_headers
    PRIVATE armature_platform
)
target_include_directories(armature_cache PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/cache")
add_library(armature::cache ALIAS armature_cache)

# -----------------------------------------------------------------------------
# 4. armature_runtime (string-keyed ModelRegistry, DpRouterEngine)
# -----------------------------------------------------------------------------
file(GLOB _ARM_RUNTIME_SRCS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/*.cpp"
)
add_library(armature_runtime STATIC ${_ARM_RUNTIME_SRCS})
target_link_libraries(armature_runtime
    PUBLIC armature_headers armature_tokenizer armature_cache
)
add_library(armature::runtime ALIAS armature_runtime)

# -----------------------------------------------------------------------------
# 5. armature_server (POSIX poll + llhttp HTTP/1.1 + SSE, OpenAI API, Prometheus metrics)
# -----------------------------------------------------------------------------
file(GLOB _ARM_SERVER_SRCS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/server/*.cpp"
)
add_library(armature_server STATIC ${_ARM_SERVER_SRCS})
target_link_libraries(armature_server
    PUBLIC  armature_headers armature_tokenizer
    PRIVATE armature_platform armature::LLHTTP armature::FMT armature::SIMDJSON
)
target_include_directories(armature_server PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/server")
add_library(armature::server ALIAS armature_server)

# -----------------------------------------------------------------------------
# 6. armature_format (frozen DYNAMO01/STATOR01 headers, FITQ + safetensors metadata parsers)
# -----------------------------------------------------------------------------
file(GLOB _ARM_FORMAT_SRCS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/format/*.cpp"
)
add_library(armature_format STATIC ${_ARM_FORMAT_SRCS})
target_link_libraries(armature_format
    PUBLIC  armature_headers
    PRIVATE armature::SIMDJSON
)
add_library(armature::format ALIAS armature_format)

# -----------------------------------------------------------------------------
# Umbrella target for GPU engine consumers
# -----------------------------------------------------------------------------
add_library(armature_core INTERFACE)
target_link_libraries(armature_core INTERFACE
    armature_headers
    armature_platform
    armature_tokenizer
    armature_cache
    armature_runtime
    armature_server
    armature_format
)
add_library(armature::core ALIAS armature_core)

# -----------------------------------------------------------------------------
# Install + package export (ARMATURE_INSTALL; default ON standalone, OFF when embedded)
# -----------------------------------------------------------------------------
if(ARMATURE_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    set(_ARM_INSTALL_TARGETS "")
    foreach(_t IN ITEMS headers platform tokenizer cache runtime server format core)
        set_target_properties(armature_${_t} PROPERTIES EXPORT_NAME ${_t})
        list(APPEND _ARM_INSTALL_TARGETS armature_${_t})
    endforeach()

    install(TARGETS ${_ARM_INSTALL_TARGETS}
        EXPORT ArmatureTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/armature"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
    )
    set(_ARM_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/Armature")
    install(EXPORT ArmatureTargets
        NAMESPACE armature::
        DESTINATION "${_ARM_CMAKE_DIR}"
    )
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArmatureConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/ArmatureConfig.cmake"
        INSTALL_DESTINATION "${_ARM_CMAKE_DIR}"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/ArmatureConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/ArmatureConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/ArmatureConfigVersion.cmake"
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArmatureDeps.cmake"
        DESTINATION "${_ARM_CMAKE_DIR}"
    )
endif()

# -----------------------------------------------------------------------------
# Starter reference engine example
# -----------------------------------------------------------------------------
if(ARMATURE_BUILD_EXAMPLES)
    add_executable(armature-reference
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/starter_engine/reference_engine.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/starter_engine/main.cpp"
    )
    target_link_libraries(armature-reference PRIVATE armature::core)
    target_include_directories(armature-reference PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples/starter_engine")
endif()

# -----------------------------------------------------------------------------
# Unit & property test suite
# -----------------------------------------------------------------------------
if(ARMATURE_BUILD_TESTS)
    file(GLOB _ARM_UNIT_TESTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit/test_*.cpp")
    foreach(_src IN LISTS _ARM_UNIT_TESTS)
        get_filename_component(_name "${_src}" NAME_WE)
        add_executable(${_name} "${_src}")
        target_link_libraries(${_name} PRIVATE armature::core)
        target_include_directories(${_name} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CMAKE_CURRENT_SOURCE_DIR}/examples/starter_engine"
        )
        add_test(NAME ${_name} COMMAND ${_name})
        set_tests_properties(${_name} PROPERTIES LABELS "unit")
    endforeach()

    file(GLOB _ARM_PROP_TESTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/property/prop_*.cpp")
    foreach(_src IN LISTS _ARM_PROP_TESTS)
        get_filename_component(_name "${_src}" NAME_WE)
        add_executable(${_name} "${_src}")
        target_link_libraries(${_name} PRIVATE armature::core)
        target_include_directories(${_name} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CMAKE_CURRENT_SOURCE_DIR}/examples/starter_engine"
        )
        add_test(NAME ${_name} COMMAND ${_name})
        set_tests_properties(${_name} PROPERTIES LABELS "property")
    endforeach()
endif()
