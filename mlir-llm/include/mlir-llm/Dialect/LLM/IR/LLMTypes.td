//===- LLMTypes.td - LLM Dialect types ---------------------*- tablegen -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_IR_LLMTYPES_TD
#define MLIR_LLM_DIALECT_LLM_IR_LLMTYPES_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir-llm/Dialect/LLM/IR/LLMDialect.td"
include "mlir-llm/Dialect/LLM/IR/LLMEnums.td"

class LLM_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<LLM_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def LLM_KVCacheType : LLM_Type<"KVCache", "kv_cache"> {
  let summary = "First-class KV cache state handle";
  let description = [{
    Represents a per-layer KV cache handle independent of physical memory layout
    (paged, contiguous, or ring buffer).
    Syntax: `!llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>`
  }];
  let parameters = (ins
    "KVCacheMode":$mode,
    "int64_t":$heads,
    "int64_t":$head_dim,
    "::mlir::Type":$dtype,
    OptionalParameter<"std::optional<int64_t>">:$window_size,
    OptionalParameter<"std::optional<int64_t>">:$kv_lora_rank
  );
  let assemblyFormat = "`<` struct(params) `>`";
}

def LLM_RecurrentStateType : LLM_Type<"RecurrentState", "recurrent_state"> {
  let summary = "First-class recurrent / linear-attention state handle";
  let description = [{
    Represents fixed-size per-layer recurrent state for GDN, Mamba/SSM, RWKV,
    or linear attention layers.
    Syntax: `!llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>`
  }];
  let parameters = (ins
    "RecurrentMode":$mode,
    ArrayRefParameter<"int64_t">:$shape,
    "::mlir::Type":$dtype
  );
  let assemblyFormat = "`<` `mode` `=` $mode `,` `shape` `=` `[` $shape `]` `,` `dtype` `=` $dtype `>`";
}

def LLM_ConvStateType : LLM_Type<"ConvState", "conv_state"> {
  let summary = "First-class causal 1D convolution window state handle";
  let description = [{
    Represents causal depthwise Conv1d history window state for linear attention
    and SSM layers.
    Syntax: `!llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>`
  }];
  let parameters = (ins
    "int64_t":$kernel_size,
    "int64_t":$channels,
    "::mlir::Type":$dtype
  );
  let assemblyFormat = "`<` struct(params) `>`";
}

def LLM_WeightType : LLM_Type<"Weight", "weight"> {
  let summary = "External zero-copy weight handle (quantization-agnostic)";
  let description = [{
    Lightweight handle referencing an external weight tensor (e.g. Safetensors
    shard key) by logical shape and element type without embedding dense data
    or coupling quantization encodings.
    Syntax: `!llm.weight<[152064, 3584], bf16>`
  }];
  let parameters = (ins
    ArrayRefParameter<"int64_t">:$shape,
    "::mlir::Type":$dtype
  );
  let assemblyFormat = "`<` `[` $shape `]` `,` $dtype `>`";
}

def LLM_AnyStateType : AnyTypeOf<[
  LLM_KVCacheType,
  LLM_RecurrentStateType,
  LLM_ConvStateType
], "any llm state handle">;

#endif // MLIR_LLM_DIALECT_LLM_IR_LLMTYPES_TD
