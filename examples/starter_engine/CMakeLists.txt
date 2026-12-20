cmake_minimum_required(VERSION 3.25)

# Standalone example showing how an external GPU engine mounts onto `armature::core`.
# Usage:
#   cmake -B build -DARMATURE_DIR=/path/to/armature -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
project(armature_starter_engine VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ARMATURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "Path to the armature repository")

# Disable armature's own tests/examples when embedding it as a subproject.
set(ARMATURE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ARMATURE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${ARMATURE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/armature")

add_executable(armature-reference-standalone
    reference_engine.cpp
    main.cpp
)
target_link_libraries(armature-reference-standalone PRIVATE armature::core)
target_include_directories(armature-reference-standalone PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
