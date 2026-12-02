cmake_minimum_required(VERSION 3.16)
project(TabWeave VERSION 0.6.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(TABWEAVE_NATIVE_ARCH "Enable native CPU architecture tuning" ON)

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
      list(APPEND TABWEAVE_CXX_FLAGS -Xclang -fopenmp)
    else()
      list(APPEND TABWEAVE_CXX_FLAGS -fopenmp)
    endif()
    include_directories(${LIBOMP_INCLUDE_DIR})
    list(APPEND TABWEAVE_LIBS ${LIBOMP_LIBRARY})
  endif()
else()
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    list(APPEND TABWEAVE_LIBS OpenMP::OpenMP_CXX)
  endif()
endif()

include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${EIGEN3_INCLUDE_DIR}
)

# Shared library for C ABI, R, and Python bindings
add_library(tabweave SHARED src/c_api.cpp)
target_compile_definitions(tabweave PRIVATE TABWEAVE_EXPORTS)
target_compile_options(tabweave PRIVATE ${TABWEAVE_CXX_FLAGS})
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
target_link_libraries(test_tabweave PRIVATE tabweave ${TABWEAVE_LIBS})
enable_testing()
add_test(NAME tabweave_unit_tests COMMAND test_tabweave)

# Native C++ 5-fold CV ablation benchmark runner
add_executable(bench_runner benchmarks/bench_runner.cpp)
target_compile_options(bench_runner PRIVATE ${TABWEAVE_CXX_FLAGS})
target_link_libraries(bench_runner PRIVATE tabweave ${TABWEAVE_LIBS})

install(TARGETS tabweave
  LIBRARY DESTINATION tabweave
  RUNTIME DESTINATION tabweave
)
