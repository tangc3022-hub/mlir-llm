set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name LLM)
mlir_llm_add_tablegen_target(MLIRLLMTransformsPassesIncGen)
