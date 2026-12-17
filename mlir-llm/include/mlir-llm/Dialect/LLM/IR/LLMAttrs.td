//===- LLMAttrs.td - LLM Dialect attributes ----------------*- tablegen -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_IR_LLMATTRS_TD
#define MLIR_LLM_DIALECT_LLM_IR_LLMATTRS_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir-llm/Dialect/LLM/IR/LLMDialect.td"
include "mlir-llm/Dialect/LLM/IR/LLMEnums.td"

def LLM_StageRoleAttr : EnumAttr<LLM_Dialect, LLM_StageRoleEnum, "role"> {
  let assemblyFormat = "`<` $value `>`";
}

def LLM_MixerAttr : EnumAttr<LLM_Dialect, LLM_MixerKindEnum, "mixer"> {
  let assemblyFormat = "`<` $value `>`";
}

def LLM_FFNKindAttr : EnumAttr<LLM_Dialect, LLM_FFNKindEnum, "ffn_kind"> {
  let assemblyFormat = "`<` $value `>`";
}

def LLM_AttnModeAttr : EnumAttr<LLM_Dialect, LLM_AttnModeEnum, "attn_mode"> {
  let assemblyFormat = "`<` $value `>`";
}

def LLM_PortAttr : AttrDef<LLM_Dialect, "Port"> {
  let mnemonic = "port";
  let summary = "Runtime port semantic annotation for llm.stage arguments/results";
  let parameters = (ins
    "PortKind":$kind,
    OptionalParameter<"std::optional<int32_t>">:$dims
  );
  let assemblyFormat = "`<` $kind (`,` `dims` `=` $dims^)? `>`";
}

def LLM_ProfileAttr : AttrDef<LLM_Dialect, "Profile"> {
  let mnemonic = "profile";
  let summary = "Dynamic batch/context runtime profile bounds";
  let parameters = (ins
    "int64_t":$prefill_max_batch,
    "int64_t":$decode_max_batch,
    "int64_t":$max_context_len,
    DefaultValuedParameter<"int64_t", "1">:$speculative_tokens
  );
  let assemblyFormat = "`<` struct(params) `>`";
}

#endif // MLIR_LLM_DIALECT_LLM_IR_LLMATTRS_TD
