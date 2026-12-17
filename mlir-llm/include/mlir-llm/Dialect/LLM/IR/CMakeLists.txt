set(LLVM_TARGET_DEFINITIONS LLMEnums.td)
mlir_tablegen(LLMEnums.h.inc -gen-enum-decls)
mlir_tablegen(LLMEnums.cpp.inc -gen-enum-defs)
mlir_llm_add_tablegen_target(MLIRLLMEnumsIncGen)

set(LLVM_TARGET_DEFINITIONS LLMDialect.td)
mlir_tablegen(LLMDialect.h.inc -gen-dialect-decls -dialect=llm)
mlir_tablegen(LLMDialect.cpp.inc -gen-dialect-defs -dialect=llm)
mlir_llm_add_tablegen_target(MLIRLLMDialectIncGen)

set(LLVM_TARGET_DEFINITIONS LLMTypes.td)
mlir_tablegen(LLMTypes.h.inc -gen-typedef-decls -typedefs-dialect=llm)
mlir_tablegen(LLMTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=llm)
mlir_llm_add_tablegen_target(MLIRLLMTypesIncGen)

set(LLVM_TARGET_DEFINITIONS LLMAttrs.td)
mlir_tablegen(LLMAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=llm)
mlir_tablegen(LLMAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=llm)
mlir_llm_add_tablegen_target(MLIRLLMAttrsIncGen)

set(LLVM_TARGET_DEFINITIONS LLMOps.td)
mlir_tablegen(LLMOps.h.inc -gen-op-decls)
mlir_tablegen(LLMOps.cpp.inc -gen-op-defs)
mlir_llm_add_tablegen_target(MLIRLLMOpsIncGen)
