cmake_minimum_required(VERSION 3.25)
project(mlir-llm LANGUAGES CXX C)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/build_tools/cmake")

include(Version.cmake)
include(CMakeOptions.cmake)

set(MLIR_LLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(MLIR_LLM_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")

if(PROJECT_IS_TOP_LEVEL)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# -------------------------------------------------
# Setup LLVM / MLIR
# -------------------------------------------------
find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)

message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

set(LLVM_RUNTIME_OUTPUT_INTDIR "${CMAKE_BINARY_DIR}/bin")
set(LLVM_LIBRARY_OUTPUT_INTDIR "${CMAKE_BINARY_DIR}/lib")
set(MLIR_BINARY_DIR "${CMAKE_BINARY_DIR}")

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11 CACHE STRING "C standard to conform to")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)
include(AddMLIRLLM)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
link_directories(${LLVM_BUILD_LIBRARY_DIR})
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

if(MLIR_LLM_ENABLE_WERROR)
  add_compile_options(-Werror)
endif()

# -------------------------------------------------
# Optional Torch-MLIR C++ Dialect Integration
# -------------------------------------------------
if(MLIR_LLM_ENABLE_TORCH)
  find_package(torch_mlir REQUIRED)
  add_definitions(-DMLIR_LLM_ENABLE_TORCH)
endif()

# -------------------------------------------------
# Umbrella targets
# -------------------------------------------------
add_custom_target(mlir-llm-headers)
if(TARGET mlir-headers)
  add_dependencies(mlir-llm-headers mlir-headers)
endif()

add_custom_target(check-all-mlir-llm)

# -------------------------------------------------
# Subprojects
# -------------------------------------------------
foreach(project_name IN LISTS MLIR_LLM_ENABLE_PROJECTS)
  add_subdirectory(${project_name})
endforeach()
