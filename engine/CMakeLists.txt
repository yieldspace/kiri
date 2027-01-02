cmake_minimum_required(VERSION 3.18)
project(kiri_optimizer VERSION 0.7.0 LANGUAGES C CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(KIRI_OPTIMIZER_BUILD_SHARED "Build shared library libkiri_optimizer" ON)
option(KIRI_OPTIMIZER_BUILD_STATIC "Build static library libkiri_optimizer_static" ON)
option(KIRI_OPTIMIZER_BUILD_TESTS "Build C++23 unified optimizer tests" ON)
option(KIRI_OPTIMIZER_NATIVE_ARCH "Optimize for host CPU microarchitecture (-mcpu/-march=native)" ON)
option(KIRI_OPTIMIZER_USE_BLAS "Link Accelerate/BLAS/LAPACK for fast Cholesky/OBQ/DGEMM" ON)

set(KIRI_BLAS_LIBS "")
set(KIRI_BLAS_DEFS "")
if(KIRI_OPTIMIZER_USE_BLAS)
    if(APPLE)
        find_library(KIRI_ACCELERATE_FRAMEWORK Accelerate)
        if(KIRI_ACCELERATE_FRAMEWORK)
            list(APPEND KIRI_BLAS_LIBS ${KIRI_ACCELERATE_FRAMEWORK})
            list(APPEND KIRI_BLAS_DEFS KIRI_USE_ACCELERATE=1 ACCELERATE_NEW_LAPACK)
            message(STATUS "kiri-optimizer: Using Apple Accelerate BLAS/LAPACK")
        endif()
    else()
        find_package(BLAS QUIET)
        find_package(LAPACK QUIET)
        if(BLAS_FOUND)
            list(APPEND KIRI_BLAS_LIBS ${BLAS_LIBRARIES})
            list(APPEND KIRI_BLAS_DEFS KIRI_USE_CBLAS=1)
            if(LAPACK_FOUND)
                list(APPEND KIRI_BLAS_LIBS ${LAPACK_LIBRARIES})
                list(APPEND KIRI_BLAS_DEFS KIRI_USE_LAPACK=1)
            endif()
            message(STATUS "kiri-optimizer: Using system BLAS=${BLAS_LIBRARIES} LAPACK=${LAPACK_LIBRARIES}")
        endif()
    endif()
endif()

# Locate `kiri-runtime` headers (CLI flag -> env -> sdist staged headers ->
# sibling repo -> FetchContent fallback).
option(KIRI_FETCH_RUNTIME "Fetch kiri-runtime headers via FetchContent when sibling repo is absent" ON)
set(KIRI_RUNTIME_DIR "" CACHE PATH "Path to kiri-runtime repository root")
if(NOT KIRI_RUNTIME_DIR)
    if(DEFINED ENV{KIRI_RUNTIME_DIR} AND NOT "$ENV{KIRI_RUNTIME_DIR}" STREQUAL "")
        set(KIRI_RUNTIME_DIR "$ENV{KIRI_RUNTIME_DIR}")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../_kiri_runtime_headers/core/kiri_graph_ir.hpp")
        get_filename_component(KIRI_RUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../_kiri_runtime_headers" ABSOLUTE)
    else()
        get_filename_component(KIRI_RUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../kiri-runtime" ABSOLUTE)
    endif()
endif()

if(NOT EXISTS "${KIRI_RUNTIME_DIR}/core/kiri_graph_ir.hpp" AND KIRI_FETCH_RUNTIME)
    include(FetchContent)
    if(POLICY CMP0169)
        cmake_policy(PUSH)
        cmake_policy(SET CMP0169 OLD)
    endif()
    FetchContent_Declare(
        kiri_runtime_headers
        GIT_REPOSITORY https://github.com/yieldspace/kiri-runtime.git
        GIT_TAG main
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(kiri_runtime_headers)
    if(NOT kiri_runtime_headers_POPULATED)
        message(STATUS "kiri-optimizer: Fetching kiri-runtime headers from GitHub...")
        FetchContent_Populate(kiri_runtime_headers)
    endif()
    if(POLICY CMP0169)
        cmake_policy(POP)
    endif()
    set(KIRI_RUNTIME_DIR "${kiri_runtime_headers_SOURCE_DIR}")
endif()

if(NOT EXISTS "${KIRI_RUNTIME_DIR}/core/kiri_graph_ir.hpp")
    message(FATAL_ERROR
        "Could not locate kiri-runtime headers at '${KIRI_RUNTIME_DIR}/core/kiri_graph_ir.hpp'. "
        "Pass -DKIRI_RUNTIME_DIR=/path/to/kiri-runtime, set KIRI_RUNTIME_DIR, or enable -DKIRI_FETCH_RUNTIME=ON."
    )
endif()
message(STATUS "kiri-optimizer: Using kiri-runtime headers from ${KIRI_RUNTIME_DIR}")

set(KIRI_OPTIMIZER_SOURCES
    src/kiri_ir.cpp
    src/kiri_egraph.cpp
    src/kiri_pgo.cpp
    src/kiri_target.cpp
    src/kiri_pass_manager.cpp
    src/kiri_solver.cpp
    src/kiri_loop_align.cpp
    src/kiri_intra_fold.cpp
    src/kiri_orchestrator.cpp
    src/passes/kiri_builtin_passes.cpp
    src/passes/kiri_egraph_pass.cpp
    src/passes/kiri_specialize_pass.cpp
    src/passes/kiri_weight_passes.cpp
    src/passes/kiri_quant_passes.cpp
    src/passes/kiri_vertical_passes.cpp
    src/kiri_optimizer_c_api.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../kiri/kernels/cpu/kiri_cpu_quant_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../kiri/kernels/cpu/kiri_cpu_trellis_kernels.cpp
)

function(kiri_configure_optimizer_target target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_23)
    set_target_properties(${target_name} PROPERTIES CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_include_directories(${target_name}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${KIRI_RUNTIME_DIR}/include
            ${KIRI_RUNTIME_DIR}/core
    )
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /O2 /EHsc /fp:fast)
    else()
        target_compile_options(${target_name} PRIVATE -O3 -fno-math-errno -ffp-contract=fast)
        if(KIRI_OPTIMIZER_NATIVE_ARCH)
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)")
                target_compile_options(${target_name} PRIVATE -mcpu=native)
            elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)")
                target_compile_options(${target_name} PRIVATE -march=native)
            endif()
        endif()
    endif()
    if(KIRI_BLAS_DEFS)
        target_compile_definitions(${target_name} PRIVATE ${KIRI_BLAS_DEFS})
    endif()
    if(KIRI_BLAS_LIBS)
        target_link_libraries(${target_name} PRIVATE ${KIRI_BLAS_LIBS})
    endif()
endfunction()

if(KIRI_OPTIMIZER_BUILD_STATIC)
    add_library(kiri_optimizer_static STATIC ${KIRI_OPTIMIZER_SOURCES})
    kiri_configure_optimizer_target(kiri_optimizer_static)
    if(NOT WIN32)
        set_target_properties(kiri_optimizer_static PROPERTIES OUTPUT_NAME kiri_optimizer)
    endif()
endif()

if(KIRI_OPTIMIZER_BUILD_SHARED)
    add_library(kiri_optimizer SHARED ${KIRI_OPTIMIZER_SOURCES})
    target_compile_definitions(kiri_optimizer PRIVATE KIRI_OPTIMIZER_BUILD_SHARED=1)
    kiri_configure_optimizer_target(kiri_optimizer)
endif()

add_executable(kiri-opt src/kiri_opt_main.cpp)
kiri_configure_optimizer_target(kiri-opt)
target_link_libraries(kiri-opt PRIVATE kiri_optimizer_static)

if(KIRI_OPTIMIZER_BUILD_TESTS)
    find_library(KIRI_RUNTIME_LIB
        NAMES kiri_runtime libkiri_runtime
        PATHS "${KIRI_RUNTIME_DIR}/build" "${KIRI_RUNTIME_DIR}/bindings/python/kiri_runtime/_lib"
        NO_DEFAULT_PATH
    )
    if(KIRI_RUNTIME_LIB)
        enable_testing()
        add_executable(test_kiri_optimizer tests/test_kiri_optimizer.cpp)
        target_compile_features(test_kiri_optimizer PUBLIC cxx_std_23)
        set_target_properties(test_kiri_optimizer PROPERTIES CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
        target_include_directories(test_kiri_optimizer PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${KIRI_RUNTIME_DIR}/include
            ${KIRI_RUNTIME_DIR}/core
        )
        target_link_libraries(test_kiri_optimizer PRIVATE kiri_optimizer_static ${KIRI_RUNTIME_LIB})
        get_filename_component(KIRI_RT_LIB_DIR "${KIRI_RUNTIME_LIB}" DIRECTORY)
        set_target_properties(test_kiri_optimizer PROPERTIES BUILD_RPATH "${KIRI_RT_LIB_DIR}")
        if(MSVC)
            target_compile_options(test_kiri_optimizer PRIVATE /O2 /EHsc)
        else()
            target_compile_options(test_kiri_optimizer PRIVATE -O2)
        endif()
        add_test(NAME kiri_optimizer COMMAND test_kiri_optimizer)
        message(STATUS "kiri-optimizer: Linking test_kiri_optimizer against ${KIRI_RUNTIME_LIB}")
    else()
        message(STATUS "kiri-optimizer: libkiri_runtime not found in ${KIRI_RUNTIME_DIR}/build; skipping test_kiri_optimizer")
    endif()
endif()
