#-------------------------------------------------------------------------------------
# MLIR-LLM build configuration options (modeled after MLIR-TensorRT CMakeOptions.cmake)
#-------------------------------------------------------------------------------------

option(MLIR_LLM_ENABLE_TORCH
  "Enable C++ Torch-MLIR dialect and Torch-to-Linalg/StableHLO integration" OFF)
option(MLIR_LLM_ENABLE_STABLEHLO
  "Enable StableHLO lowering target support" OFF)
option(MLIR_LLM_ENABLE_PYTHON
  "Enable building MLIR-LLM Python bindings (C API + nanobind)" OFF)
option(MLIR_LLM_ENABLE_TESTING
  "Enable building MLIR lit and C++ unit tests" ON)
option(MLIR_LLM_ENABLE_WERROR
  "Treat compiler warnings as errors" OFF)

set(MLIR_LLM_PREBUILT_LLVM_INSTALL_DIR "" CACHE PATH
  "Path to a prebuilt LLVM/MLIR install directory containing lib/cmake/mlir")
set(MLIR_LLM_TORCH_MLIR_SOURCE_DIR "" CACHE PATH
  "Optional local checkout of llvm/torch-mlir (otherwise fetched via DependencyProvider)")

# Ordered list of subprojects under this repository (mirrors MLIR-TensorRT's
# MLIR_TRT_ENABLE_PROJECTS convention).
set(MLIR_LLM_ENABLE_PROJECTS_DEFAULT
  mlir-llm
)
set(MLIR_LLM_ENABLE_PROJECTS "${MLIR_LLM_ENABLE_PROJECTS_DEFAULT}" CACHE STRING
  "Subprojects to enable in MLIR-LLM")
