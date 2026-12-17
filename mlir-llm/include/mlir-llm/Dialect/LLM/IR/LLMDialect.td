//===- LLMDialect.td - LLM Dialect definition --------------*- tablegen -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_IR_LLMDIALECT_TD
#define MLIR_LLM_DIALECT_LLM_IR_LLMDIALECT_TD

include "mlir/IR/OpBase.td"

def LLM_Dialect : Dialect {
  let name = "llm";
  let summary = "High-level nested hybrid MLIR dialect for LLMs and VLMs.";
  let description = [{
    The `llm` dialect sits above the `torch` dialect in a monotonic top-down
    lowering stack. It preserves model-level stage topology aligned with
    Hugging Face Transformers `export_for_generation` / `decompose_for_generation`,
    structured layer regions (`llm.layer`), first-class heterogeneous state types
    (`!llm.kv_cache`, `!llm.recurrent_state`, `!llm.conv_state`), external weight
    handles (`!llm.weight`), and high-level semantic operators (e.g. `llm.moe`,
    `llm.attention`, `llm.gdn_chunk`, `llm.mrope`) with optional nested `torch`
    dialect reference regions. Quantization is intentionally kept orthogonal.
  }];
  let cppNamespace = "::mlir::llm";

  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;

  let extraClassDeclaration = [{
    void registerTypes();
    void registerAttributes();
  }];
}

class LLM_Op<string mnemonic, list<Trait> traits = []>
    : Op<LLM_Dialect, mnemonic, traits>;

#endif // MLIR_LLM_DIALECT_LLM_IR_LLMDIALECT_TD
