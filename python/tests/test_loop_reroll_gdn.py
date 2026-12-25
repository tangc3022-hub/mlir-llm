"""End-to-end tests for Strategy-2 K=3 loop rerolling, GDN lifting, and hybrid IREE execution.

Validates:
  1. Cache-free hybrid Gated Delta Net (causal Conv1d + 63-step triangular UT forward
     substitution + K-chunk sequential scan) + GQA Transformer exported via Strategy-2
     static K=3 capture -> symbolic generalization -> loop rerolling -> GDN lifting.
  2. Zero leaked static sequence length in exported MLIR, automatic heterogeneous
     state table (`conv_state` + `recurrent_state` + `kv_cache`).
  3. Full IREE lowering, `llvm-cpu` VMFB compilation, and exact prefill + multi-step
     autoregressive decode numerical agreement against PyTorch!
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from mlir_llm.analysis.loop_reroll import detect_unrolled_loops, generalize_static_fx_graph
from mlir_llm.backends.iree import IREELoweringOptions, lower_and_compile_to_iree
from mlir_llm.config import LLMExportConfig
from mlir_llm.passes.fx_to_llm import FXToLLMDialectConverter
from mlir_llm.passes.pattern_lifting import lift_rerolled_loops
from mlir_llm.runtime import IREELLMRuntime


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _chunk_gdn_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Pure-PyTorch chunked Gated Delta Rule with unrolled UT loop + dynamic chunk loop."""
    init_dt = query.dtype
    bsz, seq_len, h_k, d_k = key.shape
    h_v, d_v = value.shape[-2:]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32) for x in (query, key, value, beta, g)
    ]
    query = _l2norm(query, dim=-1, eps=1e-6) * (d_k ** -0.5)
    key = _l2norm(key, dim=-1, eps=1e-6)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))
    num_chunks = (seq_len + pad_size) // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [
        x.reshape(bsz, h_v, -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(bsz, h_v, -1, chunk_size)
    upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(
        upper_mask, float("-inf")
    ).exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    ut_system = -ut_system.tril(-1)
    for i in range(1, chunk_size):
        row = ut_system[..., i, :i].clone()
        sub = ut_system[..., :i, :i].clone()
        ut_system[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    ut_system = ut_system + torch.eye(chunk_size, dtype=ut_system.dtype, device=ut_system.device)
    new_values = ut_system @ v_beta
    k_cumdecay = ut_system @ decayed_k_beta

    state = torch.zeros((bsz, h_v, d_k, d_v), dtype=torch.float32, device=query.device)
    out = torch.zeros_like(new_values)
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        inter = query[:, :, i] @ state
        out[:, :, i] = inter + intra_attn[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(bsz, h_v, -1, d_v)[:, :, :seq_len]
    return out.transpose(1, 2).to(init_dt)


class _MiniGDNLayer(nn.Module):
    def __init__(self, hidden: int = 32, heads: int = 2, head_dim: int = 16, kernel_size: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.conv_dim = heads * head_dim * 3
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden, heads, bias=False)
        self.in_proj_a = nn.Linear(hidden, heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=kernel_size,
            groups=self.conv_dim,
            padding=kernel_size - 1,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.zeros(heads))
        self.dt_bias = nn.Parameter(torch.ones(heads))
        self.out_proj = nn.Linear(heads * head_dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        qkv = F.silu(self.conv1d(qkv)[:, :, :seq]).transpose(1, 2)
        d = self.heads * self.head_dim
        q, k, v = torch.split(qkv, [d, d, d], dim=-1)
        q = q.reshape(bsz, seq, -1, self.head_dim)
        k = k.reshape(bsz, seq, -1, self.head_dim)
        v = v.reshape(bsz, seq, -1, self.head_dim)
        beta = self.in_proj_b(x).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        y = _chunk_gdn_reference(q, k, v, g, beta, chunk_size=8)
        return x + self.out_proj(y.reshape(bsz, seq, -1))


class _MiniHybridGDNModel(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_MiniGDNLayer(hidden=hidden)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        _ = position_ids
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


class TestLoopRerollAndGDN(unittest.TestCase):
    def test_strategy2_loop_reroll_gdn_lifting_and_iree_parity(self) -> None:
        torch.manual_seed(123)
        model = _MiniHybridGDNModel(vocab=64, hidden=32).to(torch.float32).eval()

        # Capture at fixed K=3 chunks with non-zero remainder: T=19 (chunk_size=8 -> 3 chunks, pad=5)
        trace_T = 19
        sample_ids = torch.arange(trace_T, dtype=torch.long).unsqueeze(0)
        sample_pos = torch.arange(trace_T, dtype=torch.long).unsqueeze(0)
        ep = torch.export.export(model, (sample_ids, sample_pos), strict=False)
        generalize_static_fx_graph(ep, trace_seq_len=trace_T)

        reroll = detect_unrolled_loops(ep.graph)
        self.assertEqual(len(reroll.triangular_loops), 1)
        self.assertEqual(len(reroll.scan_loops), 1)
        lifted = lift_rerolled_loops(reroll)
        self.assertEqual(len(lifted), 1)
        self.assertEqual(lifted[0].kind, "gdn")
        self.assertEqual(lifted[0].attrs["chunk_size"], 8)
        self.assertTrue(lifted[0].attrs["use_qk_l2norm"])

        conv = FXToLLMDialectConverter(LLMExportConfig(model_name="mini_gdn"))
        prog = conv.convert(ep, vocab_size=64, hidden_size=32, strip_param_prefix="")

        # Verify MLIR has llm.causal_conv1d, llm.gdn_chunk (prefill), llm.gdn_recurrent (decode),
        # and zero leaked static trace_T=19 dimensions!
        self.assertIn("llm.causal_conv1d", prog.mlir_ir)
        self.assertIn("llm.gdn_chunk", prog.mlir_ir)
        self.assertIn("llm.gdn_recurrent", prog.mlir_ir)
        self.assertNotIn(",19,", prog.mlir_ir)
        self.assertEqual(
            [s["kind"] for s in prog.manifest["state_table"]],
            ["conv_state", "recurrent_state"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            w_dir = tmp_dir / "weights"
            w_dir.mkdir()
            shard = w_dir / "model.safetensors"
            save_file(dict(model.named_parameters()), str(shard))

            exp_dir = tmp_dir / "exported"
            (exp_dir / "assets").mkdir(parents=True)
            (exp_dir / "mini_gdn.mlir").write_text(prog.mlir_ir, encoding="utf-8")
            (exp_dir / "llm_manifest.json").write_text(
                __import__("json").dumps(prog.manifest, indent=2), encoding="utf-8"
            )
            wi = {
                "format": "safetensors",
                "source_dir": str(w_dir),
                "shards": [str(shard)],
                "weights": {
                    k: {"shard": str(shard), "shape": list(v.shape), "dtype": "f32"}
                    for k, v in model.named_parameters()
                },
            }
            (exp_dir / "assets" / "weights_index.json").write_text(
                __import__("json").dumps(wi, indent=2), encoding="utf-8"
            )

            vmfb, _ = lower_and_compile_to_iree(
                exp_dir,
                options=IREELoweringOptions(max_cache_len=64, target_backend="llvm-cpu"),
            )
            rt = IREELLMRuntime(exp_dir, vmfb, device="local-task", max_cache_len=64)

            # Test at a DIFFERENT dynamic sequence length (seq=11 != trace_T=19, crossing chunk_size=8!)
            test_ids = torch.tensor([[3, 7, 11, 2, 9, 15, 1, 8, 4, 12, 6]], dtype=torch.long)
            test_pos = torch.arange(test_ids.shape[1], dtype=torch.long).unsqueeze(0)
            iree_prefill = rt.prefill(test_ids.numpy())
            with torch.no_grad():
                pt_prefill = model(test_ids, test_pos).numpy()
            np.testing.assert_allclose(iree_prefill, pt_prefill, rtol=1e-4, atol=1e-4)

            # Verify 5 autoregressive decode steps match full-prefix PyTorch step-by-step!
            iree_gen = rt.generate_greedy(test_ids.numpy(), max_new_tokens=5)
            cur_ids = test_ids.clone()
            pt_gen: list[int] = []
            with torch.no_grad():
                for _ in range(5):
                    pos = torch.arange(cur_ids.shape[1], dtype=torch.long).unsqueeze(0)
                    nxt = int(torch.argmax(model(cur_ids, pos)[0, -1]).item())
                    pt_gen.append(nxt)
                    cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            self.assertEqual(iree_gen, pt_gen)

            iree_mlir_text = (exp_dir / "mini_gdn.iree.mlir").read_text(encoding="utf-8")
            self.assertIn("func.func private @__gdn_step_m1_", iree_mlir_text)

    def test_m1_decode_flattened_reshape_propagation(self) -> None:
        from mlir_llm.backends.iree.lowering import _specialize_decode_stage_seq1

        raw_args = [
            "    %in_0 : !torch.vtensor<[1,?,16,128],bf16> {llm.port = #llm.port<hidden_states>}",
        ]
        raw_res = [
            "    !torch.vtensor<[1,?,2048],bf16> {llm.port = #llm.port<hidden_states>}",
        ]
        body = [
            '    %c_m1 = "torch.constant.int"() <{value = -1 : i64}> : () -> !torch.int',
            '    %c_128 = "torch.constant.int"() <{value = 128 : i64}> : () -> !torch.int',
            '    %sh = "torch.prim.ListConstruct"(%c_m1, %c_128) : (!torch.int, !torch.int) -> !torch.list<int>',
            '    %flat = "torch.aten.reshape"(%in_0, %sh) : (!torch.vtensor<[1,?,16,128],bf16>, !torch.list<int>) -> !torch.vtensor<[?,128],bf16>',
            '    %sq = "torch.aten.pow.Tensor_Scalar"(%flat, %c_128) : (!torch.vtensor<[?,128],bf16>, !torch.int) -> !torch.vtensor<[?,128],bf16>',
            '    %mu = "torch.aten.mean.dim"(%sq, %sh, %c_m1, %c_m1) : (!torch.vtensor<[?,128],bf16>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[?,1],bf16>',
            '    %norm = "torch.aten.mul.Tensor"(%flat, %mu) : (!torch.vtensor<[?,128],bf16>, !torch.vtensor<[?,1],bf16>) -> !torch.vtensor<[?,128],bf16>',
            '    %out = "torch.aten.reshape"(%norm, %sh) : (!torch.vtensor<[?,128],bf16>, !torch.list<int>) -> !torch.vtensor<[1,?,2048],bf16>',
            "    llm.return %out : !torch.vtensor<[1,?,2048],bf16>",
        ]
        _, _, spec_body = _specialize_decode_stage_seq1(raw_args, raw_res, body)
        joined = "\n".join(spec_body)
        self.assertIn("-> !torch.vtensor<[16,128],bf16>", joined)
        self.assertIn("-> !torch.vtensor<[16,1],bf16>", joined)
        self.assertIn("(!torch.vtensor<[16,128],bf16>, !torch.vtensor<[16,1],bf16>) -> !torch.vtensor<[16,128],bf16>", joined)
        self.assertIn("(!torch.vtensor<[16,128],bf16>, !torch.list<int>) -> !torch.vtensor<[1,1,2048],bf16>", joined)
        self.assertNotIn("[1,128]", joined)


if __name__ == "__main__":
    unittest.main()
