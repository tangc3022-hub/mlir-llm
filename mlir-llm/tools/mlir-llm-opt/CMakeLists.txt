get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)

set(LIBS
  MLIRLLMDialect
  MLIRLLMTransforms
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIROptLib
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTransforms
)

if(MLIR_LLM_ENABLE_TORCH)
  list(APPEND LIBS MLIRLLMTorchMLIR)
endif()

add_llvm_executable(mlir-llm-opt mlir-llm-opt.cpp)
llvm_update_compile_flags(mlir-llm-opt)
target_link_libraries(mlir-llm-opt PRIVATE ${LIBS})
mlir_check_all_link_libraries(mlir-llm-opt)
