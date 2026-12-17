add_mlir_llm_capi_library(MLIRLLMCAPI
  Dialects.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_LLM_DIALECT_SOURCE_DIR}/include/mlir-llm-c

  LINK_LIBS
  MLIRCAPIIR
  MLIRLLMDialect
)
