//===- LLMEnums.td - LLM Dialect enums ---------------------*- tablegen -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_IR_LLMENUMS_TD
#define MLIR_LLM_DIALECT_LLM_IR_LLMENUMS_TD

include "mlir/IR/EnumAttr.td"

def LLM_StageRoleEnum : I32EnumAttr<"StageRole",
    "Stage role aligned 1:1 with Hugging Face Transformers export_for_generation", [
  I32EnumAttrCase<"ModalityEncoder", 0, "modality_encoder">,
  I32EnumAttrCase<"Projector",       1, "projector">,
  I32EnumAttrCase<"Prefill",         2, "prefill">,
  I32EnumAttrCase<"Decode",          3, "decode">,
  I32EnumAttrCase<"LMHead",          4, "lm_head">
]> {
  let cppNamespace = "::mlir::llm";
  let genSpecializedAttr = 0;
}

def LLM_PortKindEnum : I32EnumAttr<"PortKind",
    "Runtime ABI semantic role for stage input/output ports", [
  I32EnumAttrCase<"InputIds",       0, "input_ids">,
  I32EnumAttrCase<"PixelValues",    1, "pixel_values">,
  I32EnumAttrCase<"AudioFeatures",  2, "audio_features">,
  I32EnumAttrCase<"MediaGridTHW",   3, "media_grid_thw">,
  I32EnumAttrCase<"ModalityEmbeds", 4, "modality_embeds">,
  I32EnumAttrCase<"HiddenStates",   5, "hidden_states">,
  I32EnumAttrCase<"PositionIds",    6, "position_ids">,
  I32EnumAttrCase<"BatchOffset",    7, "batch_offset">,
  I32EnumAttrCase<"SlotMapping",    8, "slot_mapping">,
  I32EnumAttrCase<"SeqLens",        9, "seq_lens">,
  I32EnumAttrCase<"TokenIndices",  10, "token_indices">,
  I32EnumAttrCase<"Logits",        11, "logits">
]> {
  let cppNamespace = "::mlir::llm";
  let genSpecializedAttr = 0;
}

def LLM_MixerKindEnum : I32EnumAttr<"MixerKind",
    "Sequence mixer type of an llm.layer", [
  I32EnumAttrCase<"DenseAttn",     0, "dense_attn">,
  I32EnumAttrCase<"GQA",           1, "gqa">,
  I32EnumAttrCase<"MLA",           2, "mla">,
  I32EnumAttrCase<"SparseAttn",    3, "sparse_attn">,
  I32EnumAttrCase<"SlidingWindow", 4, "sliding_window">,
  I32EnumAttrCase<"GDN",           5, "gdn">,
  I32EnumAttrCase<"Mamba",         6, "mamba">,
  I32EnumAttrCase<"LinearAttn",    7, "linear_attn">,
  I32EnumAttrCase<"Custom",        8, "custom">
]> {
  let cppNamespace = "::mlir::llm";
  let genSpecializedAttr = 0;
}

def LLM_FFNKindEnum : I32EnumAttr<"FFNKind",
    "Feed-forward network kind of an llm.layer", [
  I32EnumAttrCase<"DenseMLP",             0, "dense_mlp">,
  I32EnumAttrCase<"RoutedMoE",            1, "routed_moe">,
  I32EnumAttrCase<"SharedPlusRoutedMoE",  2, "shared_plus_routed_moe">
]> {
  let cppNamespace = "::mlir::llm";
  let genSpecializedAttr = 0;
}

def LLM_KVCacheModeEnum : I32EnumAttr<"KVCacheMode",
    "KV cache representation mode", [
  I32EnumAttrCase<"Dense",         0, "dense">,
  I32EnumAttrCase<"SlidingWindow", 1, "sliding_window">,
  I32EnumAttrCase<"Sparse",        2, "sparse">,
  I32EnumAttrCase<"MLA",           3, "mla">
]> {
  let cppNamespace = "::mlir::llm";
  let genSpecializedAttr = 0;
}

def LLM_RecurrentModeEnum : I32EnumAttr<"RecurrentMode",
    "Recurrent / linear attention state mode", [
  I32EnumAttrCase<"GDN",        0, "gdn">,
  I32EnumAttrCase<"Mamba",      1, "mamba">,
  I32EnumAttrCase<"RWKV",       2, "rwkv">,
  I32EnumAttrCase<"LinearAttn", 3, "linear_attn">
]> {
  let cppNamespace = "::mlir::llm";
  let genSpecializedAttr = 0;
}

def LLM_AttnModeEnum : I32EnumAttr<"AttnMode",
    "Attention mode for llm.attention", [
  I32EnumAttrCase<"Dense",         0, "dense">,
  I32EnumAttrCase<"GQA",           1, "gqa">,
  I32EnumAttrCase<"MLA",           2, "mla">,
  I32EnumAttrCase<"Sparse",        3, "sparse">,
  I32EnumAttrCase<"SlidingWindow", 4, "sliding_window">
]> {
  let cppNamespace = "::mlir::llm";
  let genSpecializedAttr = 0;
}

#endif // MLIR_LLM_DIALECT_LLM_IR_LLMENUMS_TD
