add_mlir_llm_library(MLIRLLMDialect
  LLMAttrs.cpp
  LLMDialect.cpp
  LLMOps.cpp
  LLMTypes.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_LLM_DIALECT_SOURCE_DIR}/include/mlir-llm/Dialect/LLM/IR

  DEPENDS
  MLIRLLMAttrsIncGen
  MLIRLLMDialectIncGen
  MLIRLLMEnumsIncGen
  MLIRLLMOpsIncGen
  MLIRLLMTypesIncGen

  LINK_LIBS
  MLIRBytecodeOpInterface
  MLIRControlFlowInterfaces
  MLIRFunctionInterfaces
  MLIRIR
  MLIRSideEffectInterfaces
  MLIRSupport
)
