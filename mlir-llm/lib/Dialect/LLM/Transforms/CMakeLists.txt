add_mlir_llm_library(MLIRLLMTransforms
  Passes.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_LLM_DIALECT_SOURCE_DIR}/include/mlir-llm/Dialect/LLM/Transforms

  DEPENDS
  MLIRLLMTransformsPassesIncGen

  LINK_LIBS
  MLIRIR
  MLIRLLMDialect
  MLIRPass
  MLIRSupport
)
