cmake_minimum_required(VERSION 3.16)
project(TabWeave VERSION 0.6.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(TABWEAVE_NATIVE_ARCH "Enable native CPU architecture tuning" ON)
option(TABWEAVE_ENABLE_METAL "Enable Apple Metal GPU acceleration on macOS" ON)
option(TABWEAVE_ENABLE_LTO "Enable ThinLTO optimization for Release builds" OFF)
set(TABWEAVE_PGO_MODE "" CACHE STRING "PGO mode: '', 'generate', or 'use'")
set(TABWEAVE_PGO_PROFILE "" CACHE FILEPATH "Path to merged .profdata file when TABWEAVE_PGO_MODE=use")

# Include Eigen3 (required)
if(NOT EIGEN3_INCLUDE_DIR)
  find_package(Eigen3 3.3 QUIET NO_MODULE)
  if(NOT Eigen3_FOUND)
    find_package(Eigen3 QUIET NO_MODULE)
  endif()
  if(TARGET Eigen3::Eigen)
    get_target_property(EIGEN3_INCLUDE_DIR Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
  endif()
endif()
if(NOT EIGEN3_INCLUDE_DIR)
  find_path(EIGEN3_INCLUDE_DIR Eigen/Core
    HINTS
      $ENV{EIGEN3_INCLUDE_DIR}
      $ENV{CONDA_PREFIX}/include/eigen3
      $ENV{CONDA_PREFIX}/Library/include/eigen3
      /opt/homebrew/opt/eigen/include/eigen3
      /usr/local/opt/eigen/include/eigen3
      /opt/homebrew/include/eigen3
      /usr/local/include/eigen3
      /opt/local/include/eigen3
      /usr/include/eigen3
  )
endif()
if(NOT EIGEN3_INCLUDE_DIR)
  message(FATAL_ERROR
    "Eigen3 headers (Eigen/Core) not found.\n"
    "Install Eigen3 before building TabWeave:\n"
    "  macOS (Homebrew): brew install eigen\n"
    "  Ubuntu / Debian:  sudo apt-get install libeigen3-dev\n"
    "  Fedora / RHEL:    sudo dnf install eigen3-devel\n"
    "  Conda:            conda install -c conda-forge eigen\n"
    "Or pass -DEIGEN3_INCLUDE_DIR=/path/to/eigen3 to cmake."
  )
endif()

# Optimization & safety flags (preserve assertions/debug symbols in Debug builds)
set(TABWEAVE_CXX_FLAGS -DEIGEN_DONT_PARALLELIZE)
if(NOT MSVC)
  list(APPEND TABWEAVE_CXX_FLAGS
    $<$<NOT:$<CONFIG:Debug>>:-O3>
    $<$<NOT:$<CONFIG:Debug>>:-ffp-contract=fast>
    $<$<NOT:$<CONFIG:Debug>>:-fno-math-errno>
    $<$<NOT:$<CONFIG:Debug>>:-fno-trapping-math>
    $<$<NOT:$<CONFIG:Debug>>:-DNDEBUG>
    $<$<NOT:$<CONFIG:Debug>>:-DEIGEN_NO_DEBUG>
  )
  if(TABWEAVE_NATIVE_ARCH)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
      list(APPEND TABWEAVE_CXX_FLAGS -mcpu=native -mtune=native)
    else()
      list(APPEND TABWEAVE_CXX_FLAGS -march=native -mtune=native)
    endif()
  endif()
endif()

set(TABWEAVE_LIBS "")

if(APPLE)
  list(APPEND TABWEAVE_CXX_FLAGS -DTABWEAVE_USE_ACCELERATE=1 -DACCELERATE_NEW_LAPACK)
  find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
  list(APPEND TABWEAVE_LIBS ${ACCELERATE_FRAMEWORK})

  # OpenMP via Homebrew libomp
  find_path(LIBOMP_INCLUDE_DIR omp.h
    HINTS /opt/homebrew/opt/libomp/include /usr/local/opt/libomp/include
  )
  find_library(LIBOMP_LIBRARY omp
    HINTS /opt/homebrew/opt/libomp/lib /usr/local/opt/libomp/lib
  )
  if(LIBOMP_INCLUDE_DIR AND LIBOMP_LIBRARY)
    if(CMAKE_CXX_COMPILER_ID MATCHES "AppleClang|Clang")
      list(APPEND TABWEAVE_CXX_FLAGS $<$<COMPILE_LANGUAGE:CXX>:-Xclang> $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>)
    else()
      list(APPEND TABWEAVE_CXX_FLAGS $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>)
    endif()
    include_directories(${LIBOMP_INCLUDE_DIR})
    list(APPEND TABWEAVE_LIBS ${LIBOMP_LIBRARY})
  endif()

  if(TABWEAVE_ENABLE_METAL)
    find_library(METAL_FRAMEWORK Metal)
    find_library(MPS_FRAMEWORK MetalPerformanceShaders)
    find_library(FOUNDATION_FRAMEWORK Foundation)
    if(METAL_FRAMEWORK AND MPS_FRAMEWORK AND FOUNDATION_FRAMEWORK)
      enable_language(OBJCXX)
      set(CMAKE_OBJCXX_STANDARD 20)
      set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
      set(TABWEAVE_METAL_ACTIVE TRUE)
      list(APPEND TABWEAVE_CXX_FLAGS -DTABWEAVE_USE_METAL=1)
      list(APPEND TABWEAVE_LIBS ${METAL_FRAMEWORK} ${MPS_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
      message(STATUS "TabWeave Metal GPU acceleration: ENABLED")
    else()
      message(WARNING "TABWEAVE_ENABLE_METAL=ON but Metal/MPS/Foundation frameworks were not found; using CPU only")
    endif()
  endif()
else()
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    list(APPEND TABWEAVE_LIBS OpenMP::OpenMP_CXX)
  endif()
endif()

# Optional ThinLTO and Clang PGO flags (non-MSVC)
set(TABWEAVE_LINK_FLAGS "")
if(NOT MSVC)
  if(TABWEAVE_ENABLE_LTO)
    if(CMAKE_CXX_COMPILER_ID MATCHES "AppleClang|Clang")
      list(APPEND TABWEAVE_CXX_FLAGS $<$<NOT:$<CONFIG:Debug>>:-flto=thin>)
      list(APPEND TABWEAVE_LINK_FLAGS $<$<NOT:$<CONFIG:Debug>>:-flto=thin>)
      message(STATUS "TabWeave ThinLTO: ENABLED")
    else()
      list(APPEND TABWEAVE_CXX_FLAGS $<$<NOT:$<CONFIG:Debug>>:-flto>)
      list(APPEND TABWEAVE_LINK_FLAGS $<$<NOT:$<CONFIG:Debug>>:-flto>)
      message(STATUS "TabWeave LTO: ENABLED")
    endif()
  endif()
  if(TABWEAVE_PGO_MODE STREQUAL "generate")
    list(APPEND TABWEAVE_CXX_FLAGS $<$<COMPILE_LANGUAGE:CXX>:-fprofile-instr-generate>)
    list(APPEND TABWEAVE_LINK_FLAGS -fprofile-instr-generate)
    message(STATUS "TabWeave PGO mode: GENERATE")
  elseif(TABWEAVE_PGO_MODE STREQUAL "use")
    if(NOT TABWEAVE_PGO_PROFILE)
      message(FATAL_ERROR "TABWEAVE_PGO_MODE=use requires -DTABWEAVE_PGO_PROFILE=/path/to/merged.profdata")
    endif()
    list(APPEND TABWEAVE_CXX_FLAGS $<$<COMPILE_LANGUAGE:CXX>:-fprofile-instr-use=${TABWEAVE_PGO_PROFILE}> $<$<COMPILE_LANGUAGE:CXX>:-Wno-profile-instr-unprofiled> $<$<COMPILE_LANGUAGE:CXX>:-Wno-profile-instr-out-of-date>)
    message(STATUS "TabWeave PGO mode: USE (${TABWEAVE_PGO_PROFILE})")
  elseif(NOT TABWEAVE_PGO_MODE STREQUAL "")
    message(FATAL_ERROR "Invalid TABWEAVE_PGO_MODE='${TABWEAVE_PGO_MODE}'. Expected '', 'generate', or 'use'.")
  endif()
endif()

include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${EIGEN3_INCLUDE_DIR}
)

# Shared library for C ABI, R, and Python bindings
set(TABWEAVE_LIB_SOURCES src/c_api.cpp)
if(TABWEAVE_METAL_ACTIVE)
  list(APPEND TABWEAVE_LIB_SOURCES src/metal_backend.mm)
  set_source_files_properties(src/metal_backend.mm PROPERTIES
    COMPILE_OPTIONS "-fobjc-arc"
  )
endif()
add_library(tabweave SHARED ${TABWEAVE_LIB_SOURCES})
target_compile_definitions(tabweave PRIVATE TABWEAVE_EXPORTS)
target_compile_options(tabweave PRIVATE ${TABWEAVE_CXX_FLAGS})
target_link_options(tabweave PRIVATE ${TABWEAVE_LINK_FLAGS})
target_link_libraries(tabweave PRIVATE ${TABWEAVE_LIBS})
set_target_properties(tabweave PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  OUTPUT_NAME "tabweave"
)

# Native unit & diagnostic test binary
add_executable(test_tabweave tests/test_tabweave.cpp)
target_compile_options(test_tabweave PRIVATE ${TABWEAVE_CXX_FLAGS})
target_link_options(test_tabweave PRIVATE ${TABWEAVE_LINK_FLAGS})
target_link_libraries(test_tabweave PRIVATE tabweave ${TABWEAVE_LIBS})
enable_testing()
add_test(NAME tabweave_unit_tests COMMAND test_tabweave)
set(TABWEAVE_PY_CANDIDATE "${CMAKE_CURRENT_SOURCE_DIR}/.tabarena_venv/bin/python")
if(EXISTS "${TABWEAVE_PY_CANDIDATE}")
  add_test(NAME tabweave_python_smoke COMMAND "${TABWEAVE_PY_CANDIDATE}" "${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/tabweave.py")
  add_test(NAME tabweave_tabarena_adapter COMMAND "${TABWEAVE_PY_CANDIDATE}" "${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/tabweave_tabarena.py")
endif()

# Native C++ 5-fold CV ablation benchmark runner
add_executable(bench_runner benchmarks/bench_runner.cpp)
target_compile_options(bench_runner PRIVATE ${TABWEAVE_CXX_FLAGS})
target_link_options(bench_runner PRIVATE ${TABWEAVE_LINK_FLAGS})
target_link_libraries(bench_runner PRIVATE tabweave ${TABWEAVE_LIBS})

install(TARGETS tabweave
  LIBRARY DESTINATION tabweave
  RUNTIME DESTINATION tabweave
)
