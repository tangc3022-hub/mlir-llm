//===- Passes.td - LLM Dialect transform passes ------------*- tablegen -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_TRANSFORMS_PASSES_TD
#define MLIR_LLM_DIALECT_LLM_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def LLMLowerNestedTorchPass : Pass<"llm-lower-nested-torch", "mlir::ModuleOp"> {
  let summary = "Lower nested torch dialect payloads while preserving outer llm boundaries";
  let description = [{
    Implements L1 -> L2 monotonic lowering: preserves `llm.model`, `llm.stage`,
    `llm.layer`, and outer `llm.<op>` semantic wrappers while lowering nested
    `torch` dialect regions via Torch-MLIR pipelines to `linalg` or `stablehlo`.
  }];
  let options = [
    Option<"targetBackend", "target-backend", "std::string", "\"linalg\"",
           "Target inner tensor dialect: 'linalg' or 'stablehlo'">
  ];
}

def LLMInlineFallbackRegionsPass : Pass<"llm-inline-fallback-regions", "mlir::ModuleOp"> {
  let summary = "Inline optional reference regions of unsupported high-level llm ops";
  let description = [{
    For target backends that do not implement native fused kernels for a
    high-level `llm.<op>` (such as `llm.moe` or `llm.gdn_chunk`), inlines its
    optional nested reference region (`torch` / `linalg` / `stablehlo`) for
    zero-drift fallback lowering.
  }];
}

#endif // MLIR_LLM_DIALECT_LLM_TRANSFORMS_PASSES_TD
