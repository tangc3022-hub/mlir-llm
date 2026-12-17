add_mlir_llm_library(MLIRLLMManifestExporter
  ManifestExporter.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_LLM_DIALECT_SOURCE_DIR}/include/mlir-llm/Target/Manifest

  LINK_LIBS
  MLIRIR
  MLIRLLMDialect
  MLIRSupport
  MLIRTranslateLib
)
