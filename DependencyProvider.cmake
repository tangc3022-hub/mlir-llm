#-------------------------------------------------------------------------------------
# MLIR-LLM Dependency Provider (modeled after MLIR-TensorRT DependencyProvider.cmake)
#
# Resolves:
#   - LLVM / MLIR (via local MLIR_LLM_PREBUILT_LLVM_INSTALL_DIR or standard find_package)
#   - torch-mlir (via local MLIR_LLM_TORCH_MLIR_SOURCE_DIR or FetchContent)
#-------------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.25)

include(FetchContent)

set(MLIR_LLM_TOP_LEVEL_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(MLIR_LLM_TORCH_MLIR_COMMIT "d7e34845a7bbc717c5710769b721698d9cc37a9b" CACHE STRING
  "Default pinned llvm/torch-mlir commit when fetching automatically")

macro(mlir_llm_provide_dependency method dep_name)
  if("${dep_name}" STREQUAL "LLVM" OR "${dep_name}" STREQUAL "MLIR")
    if(MLIR_LLM_PREBUILT_LLVM_INSTALL_DIR)
      set(LLVM_DIR "${MLIR_LLM_PREBUILT_LLVM_INSTALL_DIR}/lib/cmake/llvm"
        CACHE PATH "Path to LLVM CMake config directory" FORCE)
      set(MLIR_DIR "${MLIR_LLM_PREBUILT_LLVM_INSTALL_DIR}/lib/cmake/mlir"
        CACHE PATH "Path to MLIR CMake config directory" FORCE)
    endif()
    find_package(${dep_name} ${ARGN} BYPASS_PROVIDER)
  elseif("${dep_name}" STREQUAL "torch_mlir")
    if(MLIR_LLM_TORCH_MLIR_SOURCE_DIR)
      set(torch_mlir_SOURCE_DIR "${MLIR_LLM_TORCH_MLIR_SOURCE_DIR}")
    else()
      FetchContent_Declare(
        torch_mlir
        URL "https://github.com/llvm/torch-mlir/archive/${MLIR_LLM_TORCH_MLIR_COMMIT}.zip"
      )
      FetchContent_Populate(torch_mlir)
    endif()
    set(torch_mlir_BINARY_DIR "${CMAKE_BINARY_DIR}/_deps/torch_mlir-build")
    add_subdirectory(
      "${MLIR_LLM_TOP_LEVEL_DIR}/third_party/torch-mlir-cmake"
      "${torch_mlir_BINARY_DIR}"
      EXCLUDE_FROM_ALL
    )
    set(torch_mlir_FOUND TRUE)
  endif()
endmacro()

cmake_language(
  SET_DEPENDENCY_PROVIDER mlir_llm_provide_dependency
  SUPPORTED_METHODS FIND_PACKAGE
)
