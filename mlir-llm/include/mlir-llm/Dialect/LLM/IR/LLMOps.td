//===- LLMOps.td - LLM Dialect operations ------------------*- tablegen -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_IR_LLMOPS_TD
#define MLIR_LLM_DIALECT_LLM_IR_LLMOPS_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir-llm/Dialect/LLM/IR/LLMDialect.td"
include "mlir-llm/Dialect/LLM/IR/LLMAttrs.td"
include "mlir-llm/Dialect/LLM/IR/LLMTypes.td"

//===----------------------------------------------------------------------===//
// Module, Stage, Pipeline & Layer Hierarchy Ops
//===----------------------------------------------------------------------===//

def LLM_ModelOp : LLM_Op<"model", [
    IsolatedFromAbove,
    Symbol,
    SymbolName,
    SymbolVisibility,
    SymbolTable,
    NoTerminator,
    SingleBlock
]> {
  let summary = "Top-level container for a complete generative LLM/VLM model";
  let description = [{
    Encapsulates all stage subgraphs (`llm.stage`), global configuration
    metadata (`vocab_size`, `hidden_size`, `weights_index`, `profiles`),
    and the declarative execution topology (`llm.pipeline`).
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    I64Attr:$vocab_size,
    I64Attr:$hidden_size,
    OptionalAttr<StrAttr>:$weights_index,
    OptionalAttr<ArrayAttr>:$profiles
  );

  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    $sym_name prop-dict attr-dict-with-keyword $body
  }];

  let hasVerifier = 1;
}

def LLM_StageOp : LLM_Op<"stage", [
    IsolatedFromAbove,
    FunctionOpInterface,
    SymbolName,
    SymbolVisibility
]> {
  let summary = "Generation stage aligned with Transformers export_for_generation";
  let description = [{
    Represents a single exportable generation stage (`modality_encoder`,
    `projector`, `prefill`, `decode`, or `lm_head`) with explicit `#llm.port`
    argument/result annotations and nested `llm.layer` / `torch` dialect ops.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    LLM_StageRoleAttr:$role,
    TypeAttrOf<FunctionType>:$function_type,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );

  let regions = (region AnyRegion:$body);

  let extraClassDeclaration = [{
    ArrayRef<Type> getArgumentTypes() { return getFunctionType().getInputs(); }
    ArrayRef<Type> getResultTypes() { return getFunctionType().getResults(); }
    Region *getCallableRegion() { return &getBody(); }
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def LLM_PipelineOp : LLM_Op<"pipeline", [
    HasParent<"ModelOp">
]> {
  let summary = "Declarative stage orchestration topology for generic Runtime";
  let description = [{
    Declares the execution sequence of stages inside an `llm.model` (e.g.
    `[@image_encoder, @multi_modal_projector, @language_model, @lm_head]` for
    prefill and `[@decode]` for autoregressive decode), allowing a generic
    Runtime to execute any model family without model-specific glue code.
  }];

  let arguments = (ins
    ArrayAttr:$prefill_stages,
    ArrayAttr:$decode_stages
  );

  let assemblyFormat = [{
    `prefill` `=` $prefill_stages `decode` `=` $decode_stages attr-dict
  }];
}

def LLM_LayerOp : LLM_Op<"layer", [
    SingleBlockImplicitTerminator<"YieldOp">,
    RecursiveMemoryEffects
]> {
  let summary = "Structured Transformer/Hybrid layer scope (nested hybrid container)";
  let description = [{
    Encapsulates a single model layer with explicit `index`, `mixer`, and
    optional `ffn_kind` / `layer_group` attributes. Its body region mixes
    high-level `llm.*` semantic ops with nested `torch` (or lowered
    `stablehlo`/`linalg`) ops and terminates with `llm.yield`.
  }];

  let arguments = (ins
    I32Attr:$index,
    LLM_MixerAttr:$mixer,
    OptionalAttr<LLM_FFNKindAttr>:$ffn_kind,
    OptionalAttr<StrAttr>:$layer_group,
    Variadic<AnyType>:$inputs
  );
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    `(` $inputs `)` prop-dict attr-dict `:` functional-type($inputs, $results) $body
  }];

  let hasVerifier = 1;
}

def LLM_ReturnOp : LLM_Op<"return", [
    Pure,
    Terminator,
    ReturnLike,
    HasParent<"StageOp">
]> {
  let summary = "Terminates an llm.stage region";
  let arguments = (ins Variadic<AnyType>:$operands);
  let builders = [OpBuilder<(ins), [{ /* empty */ }]>];
  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

def LLM_YieldOp : LLM_Op<"yield", [
    Pure,
    Terminator,
    ReturnLike
]> {
  let summary = "Terminates an llm.layer or optional semantic op reference region";
  let arguments = (ins Variadic<AnyType>:$operands);
  let builders = [OpBuilder<(ins), [{ /* empty */ }]>];
  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

//===----------------------------------------------------------------------===//
// High-Level Semantic Ops (with Optional Nested Reference Regions)
//===----------------------------------------------------------------------===//

def LLM_AttentionOp : LLM_Op<"attention", [
    SingleBlockImplicitTerminator<"YieldOp">,
    RecursiveMemoryEffects
]> {
  let summary = "Unified high-level attention op (Dense/GQA/MLA/Sparse/SlidingWindow)";
  let arguments = (ins
    AnyType:$query,
    LLM_KVCacheType:$kv_cache,
    Optional<AnyType>:$batch_offset,
    LLM_AttnModeAttr:$mode,
    DefaultValuedAttr<BoolAttr, "true">:$causal,
    OptionalAttr<F64Attr>:$scale,
    OptionalAttr<I64Attr>:$window_size,
    OptionalAttr<F64Attr>:$softcap
  );
  let results = (outs AnyType:$output);
  let regions = (region MaxSizedRegion<1>:$body);

  let assemblyFormat = [{
    $query `,` $kv_cache (`,` $batch_offset^)? prop-dict attr-dict
    `:` `(` type($query) `,` type($kv_cache) (`,` type($batch_offset)^)? `)` `->` type($output)
    ($body^)?
  }];
}

def LLM_GDNChunkOp : LLM_Op<"gdn_chunk", [
    SingleBlockImplicitTerminator<"YieldOp">,
    RecursiveMemoryEffects,
    AttrSizedOperandSegments
]> {
  let summary = "Gated Delta Rule chunkwise parallel prefill op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    LLM_RecurrentStateType:$state,
    Optional<AnyType>:$batch_offset,
    OptionalAttr<I64Attr>:$chunk_size,
    OptionalAttr<BoolAttr>:$use_qk_l2norm,
    OptionalAttr<F64Attr>:$eps
  );
  let results = (outs
    AnyType:$output,
    LLM_RecurrentStateType:$new_state
  );
  let regions = (region MaxSizedRegion<1>:$body);

  let assemblyFormat = [{
    `(` $inputs `)` `,` $state (`,` $batch_offset^)? prop-dict attr-dict
    `:` `(` `(` type($inputs) `)` `,` type($state) (`,` type($batch_offset)^)? `)`
    `->` `(` type($output) `,` type($new_state) `)`
    ($body^)?
  }];
}

def LLM_GDNRecurrentOp : LLM_Op<"gdn_recurrent", [
    SingleBlockImplicitTerminator<"YieldOp">,
    RecursiveMemoryEffects,
    AttrSizedOperandSegments
]> {
  let summary = "Gated Delta Rule single-step recurrent decode op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    LLM_RecurrentStateType:$state,
    Optional<AnyType>:$batch_offset,
    OptionalAttr<BoolAttr>:$use_qk_l2norm,
    OptionalAttr<F64Attr>:$eps
  );
  let results = (outs
    AnyType:$output,
    LLM_RecurrentStateType:$new_state
  );
  let regions = (region MaxSizedRegion<1>:$body);

  let assemblyFormat = [{
    `(` $inputs `)` `,` $state (`,` $batch_offset^)? prop-dict attr-dict
    `:` `(` `(` type($inputs) `)` `,` type($state) (`,` type($batch_offset)^)? `)`
    `->` `(` type($output) `,` type($new_state) `)`
    ($body^)?
  }];
}

def LLM_RecurrentScanOp : LLM_Op<"recurrent_scan", [
    SingleBlockImplicitTerminator<"YieldOp">,
    RecursiveMemoryEffects,
    AttrSizedOperandSegments
]> {
  let summary = "Generic structured recurrent scan rerolled from dynamic Python loops";
  let arguments = (ins
    Variadic<AnyType>:$scan_inputs,
    LLM_RecurrentStateType:$init_state,
    Optional<AnyType>:$batch_offset,
    DefaultValuedAttr<I64Attr, "2">:$scan_dim
  );
  let results = (outs
    AnyType:$output,
    LLM_RecurrentStateType:$final_state
  );
  let regions = (region MaxSizedRegion<1>:$body);

  let assemblyFormat = [{
    `(` $scan_inputs `)` `init` `(` $init_state `)` (`,` $batch_offset^)? prop-dict attr-dict
    `:` `(` `(` type($scan_inputs) `)` `,` type($init_state) (`,` type($batch_offset)^)? `)`
    `->` `(` type($output) `,` type($final_state) `)`
    ($body^)?
  }];
}

def LLM_CausalConv1dOp : LLM_Op<"causal_conv1d", [
    SingleBlockImplicitTerminator<"YieldOp">,
    RecursiveMemoryEffects,
    AttrSizedOperandSegments
]> {
  let summary = "Streaming causal 1D depthwise convolution with conv_state";
  let arguments = (ins
    AnyType:$input,
    LLM_ConvStateType:$conv_state,
    Optional<AnyType>:$weight,
    Optional<AnyType>:$batch_offset
  );
  let results = (outs
    AnyType:$output,
    LLM_ConvStateType:$new_conv_state
  );
  let regions = (region MaxSizedRegion<1>:$body);

  let assemblyFormat = [{
    $input `,` $conv_state (`weight` `=` $weight^ `:` type($weight))? (`,` $batch_offset^)? attr-dict
    `:` `(` type($input) `,` type($conv_state) (`,` type($batch_offset)^)? `)`
    `->` `(` type($output) `,` type($new_conv_state) `)`
    ($body^)?
  }];
}

def LLM_MoEOp : LLM_Op<"moe", [
    SingleBlockImplicitTerminator<"YieldOp">,
    Pure
]> {
  let summary = "High-level Mixture-of-Experts semantic op with optional torch reference region";
  let arguments = (ins
    AnyType:$hidden_states,
    AnyType:$router_weight,
    AnyType:$gate_up_weights,
    AnyType:$down_weights,
    I32Attr:$num_experts,
    I32Attr:$top_k,
    DefaultValuedAttr<BoolAttr, "false">:$shared_expert,
    DefaultValuedAttr<BoolAttr, "true">:$norm_topk_prob
  );
  let results = (outs AnyType:$output);
  let regions = (region MaxSizedRegion<1>:$body);

  let assemblyFormat = [{
    $hidden_states `,` $router_weight `,` $gate_up_weights `,` $down_weights prop-dict attr-dict
    `:` `(` type($hidden_states) `,` type($router_weight) `,`
            type($gate_up_weights) `,` type($down_weights) `)`
    `->` type($output)
    ($body^)?
  }];

  let hasVerifier = 1;
}

def LLM_RoPEOp : LLM_Op<"rope", [
    SingleBlockImplicitTerminator<"YieldOp">,
    Pure
]> {
  let summary = "Rotary Position Embedding (1D RoPE)";
  let arguments = (ins
    AnyType:$query,
    AnyType:$key,
    AnyType:$position_ids,
    DefaultValuedAttr<BoolAttr, "false">:$interleaved
  );
  let results = (outs AnyType:$rot_query, AnyType:$rot_key);
  let regions = (region MaxSizedRegion<1>:$body);

  let assemblyFormat = [{
    $query `,` $key `,` $position_ids prop-dict attr-dict
    `:` `(` type($query) `,` type($key) `,` type($position_ids) `)`
    `->` `(` type($rot_query) `,` type($rot_key) `)`
    ($body^)?
  }];
}

def LLM_MRoPEOp : LLM_Op<"mrope", [
    SingleBlockImplicitTerminator<"YieldOp">,
    Pure
]> {
  let summary = "Multimodal Multi-Dimensional Rotary Position Embedding (MRoPE)";
  let arguments = (ins
    AnyType:$query,
    AnyType:$key,
    AnyType:$position_ids,
    DenseI64ArrayAttr:$mrope_section,
    DefaultValuedAttr<BoolAttr, "false">:$interleaved
  );
  let results = (outs AnyType:$rot_query, AnyType:$rot_key);
  let regions = (region MaxSizedRegion<1>:$body);

  let assemblyFormat = [{
    $query `,` $key `,` $position_ids prop-dict attr-dict
    `:` `(` type($query) `,` type($key) `,` type($position_ids) `)`
    `->` `(` type($rot_query) `,` type($rot_key) `)`
    ($body^)?
  }];
}

def LLM_RMSNormOp : LLM_Op<"rms_norm", [Pure]> {
  let summary = "Root Mean Square Layer Normalization";
  let arguments = (ins
    AnyType:$input,
    Optional<AnyType>:$weight,
    DefaultValuedAttr<F64Attr, "1.0e-6">:$eps,
    DefaultValuedAttr<BoolAttr, "false">:$add_unit_offset
  );
  let results = (outs AnyType:$output);

  let assemblyFormat = [{
    $input (`,` $weight^)? prop-dict attr-dict
    `:` `(` type($input) (`,` type($weight)^)? `)` `->` type($output)
  }];
}

//===----------------------------------------------------------------------===//
// Boundary, State Lifecycle & External Weight Ops
//===----------------------------------------------------------------------===//

def LLM_EmbeddingOp : LLM_Op<"embedding", [Pure]> {
  let summary = "Token vocabulary embedding lookup bound to an external weight handle";
  let arguments = (ins
    AnyType:$input_ids,
    LLM_WeightType:$weight
  );
  let results = (outs AnyType:$embeddings);

  let assemblyFormat = [{
    $input_ids `,` $weight attr-dict
    `:` `(` type($input_ids) `,` type($weight) `)` `->` type($embeddings)
  }];
}

def LLM_StateReadOp : LLM_Op<"state_read", [Pure, AttrSizedOperandSegments]> {
  let summary = "Reads a request-scoped state view from a first-class state handle";
  let arguments = (ins
    LLM_AnyStateType:$state,
    Optional<AnyType>:$batch_offset,
    Optional<AnyType>:$slot_mapping
  );
  let results = (outs Variadic<AnyType>:$views);

  let assemblyFormat = [{
    $state (`batch_offset` `=` $batch_offset^)? (`slot_mapping` `=` $slot_mapping^)?
    attr-dict `:` `(` type($state) (`,` type($batch_offset)^)? (`,` type($slot_mapping)^)? `)`
    `->` `(` type($views) `)`
  }];
}

def LLM_StateUpdateOp : LLM_Op<"state_update", [Pure]> {
  let summary = "Functionally updates a first-class state handle in SSA form";
  let arguments = (ins
    LLM_AnyStateType:$state,
    Variadic<AnyType>:$updates
  );
  let results = (outs LLM_AnyStateType:$new_state);

  let assemblyFormat = [{
    $state (`,` $updates^)? attr-dict
    `:` `(` type($state) (`,` type($updates)^)? `)` `->` type($new_state)
  }];

  let hasVerifier = 1;
}

def LLM_TokenSelectOp : LLM_Op<"token_select", [Pure]> {
  let summary = "Selects valid/final tokens per packed sequence prior to lm_head";
  let arguments = (ins
    AnyType:$hidden_states,
    AnyType:$indices_or_offsets,
    DefaultValuedAttr<StrAttr, "\"last_per_request\"">:$mode
  );
  let results = (outs AnyType:$selected);

  let assemblyFormat = [{
    $hidden_states `,` $indices_or_offsets prop-dict attr-dict
    `:` `(` type($hidden_states) `,` type($indices_or_offsets) `)` `->` type($selected)
  }];
}

def LLM_WeightRefOp : LLM_Op<"weight_ref", [Pure]> {
  let summary = "References an external Safetensors weight shard key (quantization-agnostic)";
  let arguments = (ins StrAttr:$weight_id);
  let results = (outs LLM_WeightType:$weight);

  let assemblyFormat = [{
    $weight_id attr-dict `:` type($weight)
  }];
}

#endif // MLIR_LLM_DIALECT_LLM_IR_LLMOPS_TD
