// RUN: mlir-llm-opt %s | FileCheck %s

// CHECK-LABEL: llm.model @hybrid_llm_sample
llm.model @hybrid_llm_sample <{
  vocab_size = 152064 : i64,
  hidden_size = 3584 : i64,
  weights_index = "assets/weights_index.json",
  profiles = [
    #llm.profile<prefill_max_batch = 4, decode_max_batch = 16, max_context_len = 32768>
  ]
}> {
  // CHECK: llm.pipeline prefill = [@prefill] decode = [@decode]
  llm.pipeline prefill = [@prefill] decode = [@decode]

  // CHECK-LABEL: llm.stage @prefill role = #llm.role<prefill>
  llm.stage @prefill role = #llm.role<prefill> (
    %input_ids  : tensor<?xi64> {llm.port = #llm.port<input_ids>},
    %pos_ids    : tensor<3x?xi64> {llm.port = #llm.port<position_ids, dims = 3>},
    %cu_seqlens : tensor<?xi32> {llm.port = #llm.port<batch_offset>},
    %s0_rec     : !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
    %s0_conv    : !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
    %s1_kv      : !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  ) -> (
    tensor<?x3584xbf16> {llm.port = #llm.port<hidden_states>},
    !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
    !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
    !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  ) {
    %w_emb = llm.weight_ref "model.embed_tokens.weight" : !llm.weight<[152064, 3584], bf16>
    %hidden = llm.embedding %input_ids, %w_emb : (tensor<?xi64>, !llm.weight<[152064, 3584], bf16>) -> tensor<?x3584xbf16>

    // CHECK: llm.layer
    %h0, %s0_rec_out, %s0_conv_out = llm.layer (%hidden, %s0_rec, %s0_conv) <{
      index = 0 : i32,
      mixer = #llm.mixer<gdn>,
      ffn_kind = #llm.ffn_kind<routed_moe>
    }> : (tensor<?x3584xbf16>,
         !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
         !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>)
     -> (tensor<?x3584xbf16>,
         !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
         !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>) {
      %n0 = llm.rms_norm %hidden <{eps = 1.0e-6 : f64}> : (tensor<?x3584xbf16>) -> tensor<?x3584xbf16>
      %conv_out, %new_conv = llm.causal_conv1d %n0, %s0_conv, %cu_seqlens
        : (tensor<?x3584xbf16>, !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>, tensor<?xi32>)
       -> (tensor<?x3584xbf16>, !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>)
      %gdn_out, %new_rec = llm.gdn_chunk (%conv_out), %s0_rec, %cu_seqlens
        : ((tensor<?x3584xbf16>), !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>, tensor<?xi32>)
       -> (tensor<?x3584xbf16>, !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>)
      %w_router = llm.weight_ref "model.layers.0.mlp.gate.weight" : !llm.weight<[64, 3584], bf16>
      %w_gate_up = llm.weight_ref "model.layers.0.mlp.gate_up.weight" : !llm.weight<[64, 2048, 3584], bf16>
      %w_down = llm.weight_ref "model.layers.0.mlp.down.weight" : !llm.weight<[64, 3584, 1024], bf16>
      %moe_out = llm.moe %gdn_out, %w_router, %w_gate_up, %w_down <{
        num_experts = 64 : i32, top_k = 8 : i32, norm_topk_prob = true
      }> : (tensor<?x3584xbf16>, !llm.weight<[64, 3584], bf16>, !llm.weight<[64, 2048, 3584], bf16>, !llm.weight<[64, 3584, 1024], bf16>)
       -> tensor<?x3584xbf16> {
        llm.yield %gdn_out : tensor<?x3584xbf16>
      }
      llm.yield %moe_out, %new_rec, %new_conv : tensor<?x3584xbf16>,
        !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
        !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>
    }

    %h1, %s1_kv_out = llm.layer (%h0, %s1_kv) <{
      index = 1 : i32,
      mixer = #llm.mixer<gqa>,
      ffn_kind = #llm.ffn_kind<dense_mlp>
    }> : (tensor<?x3584xbf16>, !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>)
     -> (tensor<?x3584xbf16>, !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>) {
      %q_rot, %k_rot = llm.mrope %h0, %h0, %pos_ids <{mrope_section = array<i64: 16, 24, 24>}>
        : (tensor<?x3584xbf16>, tensor<?x3584xbf16>, tensor<3x?xi64>)
       -> (tensor<?x3584xbf16>, tensor<?x3584xbf16>)
      %s1_updated = llm.state_update %s1_kv, %k_rot, %h0, %cu_seqlens
        : (!llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>,
           tensor<?x3584xbf16>, tensor<?x3584xbf16>, tensor<?xi32>)
       -> !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
      %attn_out = llm.attention %q_rot, %s1_updated, %cu_seqlens <{
        mode = #llm.attn_mode<gqa>, causal = true
      }> : (tensor<?x3584xbf16>, !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>, tensor<?xi32>)
       -> tensor<?x3584xbf16>
      llm.yield %attn_out, %s1_updated : tensor<?x3584xbf16>, !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
    }

    llm.return %h1, %s0_rec_out, %s0_conv_out, %s1_kv_out
      : tensor<?x3584xbf16>,
        !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
        !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
        !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  }

  // CHECK-LABEL: llm.stage @decode role = #llm.role<decode>
  llm.stage @decode role = #llm.role<decode> (
    %input_ids    : tensor<?xi64> {llm.port = #llm.port<input_ids>},
    %cu_seqlens   : tensor<?xi32> {llm.port = #llm.port<batch_offset>},
    %s0_rec       : !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
    %s0_conv      : !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
    %s1_kv        : !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  ) -> (
    tensor<?x3584xbf16> {llm.port = #llm.port<hidden_states>},
    !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
    !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
    !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  ) {
    %w_emb = llm.weight_ref "model.embed_tokens.weight" : !llm.weight<[152064, 3584], bf16>
    %hidden = llm.embedding %input_ids, %w_emb : (tensor<?xi64>, !llm.weight<[152064, 3584], bf16>) -> tensor<?x3584xbf16>
    %last = llm.token_select %hidden, %cu_seqlens <{mode = "last_per_request"}> : (tensor<?x3584xbf16>, tensor<?xi32>) -> tensor<?x3584xbf16>
    llm.return %last, %s0_rec, %s0_conv, %s1_kv
      : tensor<?x3584xbf16>,
        !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
        !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
        !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  }
}
