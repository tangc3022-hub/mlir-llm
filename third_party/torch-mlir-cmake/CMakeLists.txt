#-------------------------------------------------------------------------------------
# Torch-MLIR CMake integration wrapper (modeled after mlir-tensorrt/third_party/torch-mlir-cmake)
#
# Provides the `MLIRLLMTorchMLIR` C++ library target wrapping the upstream
# llvm/torch-mlir `torch` / `torch_conversion` dialects and conversion passes
# without relying on Torch-MLIR's top-level LLVM superbuild CMake.
#-------------------------------------------------------------------------------------

message(STATUS "Adding Torch-MLIR CMake targets for MLIR-LLM")
message(STATUS "  torch-mlir source dir: ${torch_mlir_SOURCE_DIR}")
message(STATUS "  torch-mlir binary dir: ${torch_mlir_BINARY_DIR}")

include_directories(
  "${torch_mlir_SOURCE_DIR}/include"
  "${torch_mlir_BINARY_DIR}/include"
)

set(TORCH_MLIR_TABLEGEN_FLAGS "")
set(TORCH_MLIR_ENABLE_STABLEHLO "${MLIR_LLM_ENABLE_STABLEHLO}")
set(TORCH_MLIR_ENABLE_REFBACKEND OFF)
set(TORCH_MLIR_ENABLE_TOSA OFF)
set(TORCH_MLIR_ENABLE_ONNX_C_IMPORTER OFF)

if(TORCH_MLIR_ENABLE_STABLEHLO)
  add_definitions(-DTORCH_MLIR_ENABLE_STABLEHLO)
  list(APPEND TORCH_MLIR_TABLEGEN_FLAGS "-DTORCH_MLIR_ENABLE_STABLEHLO")
endif()

add_subdirectory(
  "${torch_mlir_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_BINARY_DIR}/include"
)

set(torch_mlir_core_source_files
  lib/Dialect/Torch/IR/TorchDialect.cpp
  lib/Dialect/Torch/IR/TorchOps.cpp
  lib/Dialect/Torch/IR/TorchOpsODSGenerated.cpp
  lib/Dialect/Torch/IR/TorchTypes.cpp
  lib/Dialect/Torch/IR/UtilsForODSGenerated.cpp
  lib/Dialect/Torch/Utils/SparsityUtils.cpp
  lib/Dialect/Torch/Utils/TorchUpstream.cpp
  lib/Dialect/Torch/Utils/Utils.cpp
  lib/Dialect/TorchConversion/IR/TorchConversionDialect.cpp
  lib/Dialect/TorchConversion/IR/TorchConversionOps.cpp
)

list(TRANSFORM torch_mlir_core_source_files PREPEND "${torch_mlir_SOURCE_DIR}/")

add_mlir_llm_library(MLIRLLMTorchMLIR
  ${torch_mlir_core_source_files}
  PARTIAL_SOURCES_INTENDED
  DEPENDS
    MLIRTorchConversionOpsIncGen
    MLIRTorchOpsIncGen
    MLIRTorchTypesIncGen
  LINK_LIBS
    MLIRArithDialect
    MLIRFuncDialect
    MLIRIR
    MLIRLinalgDialect
    MLIRMLProgramDialect
    MLIRSCFDialect
    MLIRTensorDialect
)

target_include_directories(MLIRLLMTorchMLIR
  PUBLIC
    $<BUILD_INTERFACE:${torch_mlir_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${torch_mlir_BINARY_DIR}/include>
)
