cmake_minimum_required(VERSION 3.10)
project(KMeansCPP VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Options
option(BUILD_CUDA "Build with CUDA support" OFF)
option(BUILD_PYTHON "Build Python bindings" ON)
option(BUILD_TESTS "Build tests" ON)

# Include directories
include_directories(include)

# Source files
set(SOURCES
    src/factory.cpp
    src/kmeans_cpu.cpp
)

# CUDA support
if(BUILD_CUDA)
    enable_language(CUDA)
    set(SOURCES ${SOURCES} src/kmeans_cuda.cu)
    add_definitions(-DHAS_CUDA)
endif()

# Find and link OpenMP
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(kmeans_lib PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "Found OpenMP: enabling parallel build flags")
else()
    message(STATUS "OpenMP not found: building without OpenMP support")
endif()

# Create library
add_library(kmeans_lib ${SOURCES})

# Python bindings
if(BUILD_PYTHON)
    find_package(pybind11 REQUIRED)
    pybind11_add_module(kmeans_cpp kmeans_cpp/bindings.cpp)
    target_link_libraries(kmeans_cpp PRIVATE kmeans_lib)
endif()

# Tests
if(BUILD_TESTS)
    enable_testing()
    add_executable(kmeans_test tests/test_kmeans.py)
    # For C++ tests, you would add them here
    # add_executable(cpp_tests tests/cpp_test.cpp)
    # target_link_libraries(cpp_tests kmeans_lib)
endif()

# Installation
install(TARGETS kmeans_lib
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(DIRECTORY include/
    DESTINATION include
    FILES_MATCHING PATTERN "*.hpp"
)
