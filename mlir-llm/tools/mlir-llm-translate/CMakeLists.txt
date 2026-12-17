set(LIBS
  MLIRLLMDialect
  MLIRLLMManifestExporter
  MLIRTranslateLib
  MLIRSupport
)

add_llvm_executable(mlir-llm-translate mlir-llm-translate.cpp)
llvm_update_compile_flags(mlir-llm-translate)
target_link_libraries(mlir-llm-translate PRIVATE ${LIBS})
mlir_check_all_link_libraries(mlir-llm-translate)
