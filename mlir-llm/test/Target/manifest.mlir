// RUN: mlir-llm-translate --llm-to-manifest %S/../Dialect/LLM/ops.mlir | FileCheck %s

// CHECK: "spec_version": "0.4"
// CHECK: "model_name": "hybrid_llm_sample"
// CHECK: "vocab_size": 152064
// CHECK: "hidden_size": 3584
// CHECK: "prefill_stages":
// CHECK: "decode_stages":
// CHECK: "state_table":
// CHECK: "kind": "recurrent_state"
// CHECK: "kind": "conv_state"
// CHECK: "kind": "kv_cache"
