"""End-to-end verification of the 5 InferGen-inspired compiler & runtime upgrades:
  1. Pre-export Python AST `for t in range(seq):` -> `higher_order.scan` lifting +
     local FX functionalization + IREE `scf.for` compilation & execution.
  2. Fail-closed compile-time numeric certification: mutant GDN math is caught and
     safely downgraded to `llm.recurrent_scan` (still compiling & matching PyTorch!).
  3. `StateContract` + `O(w)` ring-buffer sliding-window KV cache (`cap = min(max_seq, w)`)
     + runtime `truncate()` (O(1) on `truncatable`, fail-closed rejection on `length_bound`)
     + `snapshot()` / `restore()` / `retention_report()`.
  4. `@decode` static `M=1` specialization + `iree.abi.tied` in-place state tying +
     optional `last_token_logits_only` prefill `lm_head` slicing.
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

from mlir_llm.analysis.loop_reroll import generalize_static_fx_graph
from mlir_llm.backends.iree import IREELoweringOptions, lower_and_compile_to_iree
from mlir_llm.config import LLMExportConfig
from mlir_llm.exporter import LLMExporter
from mlir_llm.passes.fx_to_llm import FXToLLMDialectConverter
from mlir_llm.runtime import IREELLMRuntime


class _PythonForLoopRecurrentModel(nn.Module):
    """Plain PyTorch model with a dynamic Python `for t in range(seq):` recurrence
    and local unaliased in-place tensor mutations (`mul_`, `detach_`)."""

    def __init__(self, vocab: int = 48, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.in_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        _ = position_ids
        h = self.embed(input_ids).clone()
        # Provably unaliased local mutations functionalized by `functionalize_local_mutations`
        h.mul_(0.5)
        h.detach_()

        x = self.in_proj(h)
        decay = torch.sigmoid(self.gate_proj(h))
        state = torch.zeros_like(x[:, 0])
        outs = []
        for t in range(x.shape[1]):
            state = torch.tanh(state * decay[:, t] + x[:, t])
            outs.append(state)
        y = torch.stack(outs, dim=1)
        return self.lm_head(h + y)


def _mutant_chunk_gdn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Structurally identical to GDN (63-step UT loop + 4-matmul K-chunk scan),
    but intentionally alters `+` vs `-` in the delta residual (`v_new = new_values + ...`)
    so compile-time numeric certification MUST reject `llm.gdn_chunk` fail-closed!"""
    init_dt = query.dtype
    bsz, seq_len, h_k, d_k = key.shape
    h_v, d_v = value.shape[-2:]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32) for x in (query, key, value, beta, g)
    ]
    query = (query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)) * (d_k ** -0.5)
    key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)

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
        # INTENTIONAL SEMANTIC MUTATION: `new_values + 2.0 * (k_cumdecay @ state)` instead of `-`!
        v_new = new_values[:, :, i] - (k_cumdecay[:, :, i] @ state) * (-2.0)
        inter = query[:, :, i] @ state
        out[:, :, i] = inter + intra_attn[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(bsz, h_v, -1, d_v)[:, :, :seq_len]
    return out.transpose(1, 2).to(init_dt)


class _MutantGDNModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.q_p = nn.Linear(hidden, 16, bias=False)
        self.k_p = nn.Linear(hidden, 16, bias=False)
        self.v_p = nn.Linear(hidden, 16, bias=False)
        self.b_p = nn.Linear(hidden, 2, bias=False)
        self.a_p = nn.Linear(hidden, 2, bias=False)
        self.lm_head = nn.Linear(16, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        _ = position_ids
        bsz, seq = input_ids.shape
        x = self.embed(input_ids)
        q = self.q_p(x).view(bsz, seq, 2, 8)
        k = self.k_p(x).view(bsz, seq, 2, 8)
        v = self.v_p(x).view(bsz, seq, 2, 8)
        beta = self.b_p(x).sigmoid()
        g = -F.softplus(self.a_p(x).float())
        y = _mutant_chunk_gdn(q, k, v, g, beta, chunk_size=8)
        return self.lm_head(y.reshape(bsz, seq, 16))


class _SlidingWindowGQAModel(nn.Module):
    def __init__(self, vocab: int = 48, hidden: int = 32, window_size: int = 4) -> None:
        super().__init__()
        self.window_size = window_size
        self.embed = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, 32, bias=False)
        self.k_proj = nn.Linear(hidden, 16, bias=False)
        self.v_proj = nn.Linear(hidden, 16, bias=False)
        self.o_proj = nn.Linear(32, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        _ = position_ids
        bsz, seq = input_ids.shape
        h = self.embed(input_ids)
        q = self.q_proj(h).view(bsz, seq, 4, 8).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq, 2, 8).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, 2, 8).transpose(1, 2)
        ke = k.unsqueeze(2).expand(bsz, 2, 2, seq, 8).reshape(bsz, 4, seq, 8)
        ve = v.unsqueeze(2).expand(bsz, 2, 2, seq, 8).reshape(bsz, 4, seq, 8)
        pos = torch.arange(seq, device=h.device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        mask = (diff >= 0) & (diff < self.window_size)
        attn = F.scaled_dot_product_attention(q, ke, ve, attn_mask=mask)
        h = h + self.o_proj(attn.transpose(1, 2).reshape(bsz, seq, 32))
        return self.lm_head(h)


class _DenseTruncatableModel(nn.Module):
    def __init__(self, vocab: int = 48, hidden: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, 32, bias=False)
        self.k_proj = nn.Linear(hidden, 16, bias=False)
        self.v_proj = nn.Linear(hidden, 16, bias=False)
        self.lm_head = nn.Linear(32, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        _ = position_ids
        bsz, seq = input_ids.shape
        h = self.embed(input_ids)
        q = self.q_proj(h).view(bsz, seq, 4, 8).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq, 2, 8).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, 2, 8).transpose(1, 2)
        ke = k.unsqueeze(2).expand(bsz, 2, 2, seq, 8).reshape(bsz, 4, seq, 8)
        ve = v.unsqueeze(2).expand(bsz, 2, 2, seq, 8).reshape(bsz, 4, seq, 8)
        attn = F.scaled_dot_product_attention(q, ke, ve, is_causal=True)
        return self.lm_head(attn.transpose(1, 2).reshape(bsz, seq, 32))


class TestInferGenUpgrades(unittest.TestCase):
    def test_ast_python_for_loop_lifts_to_scan_and_executes_in_iree(self) -> None:
        torch.manual_seed(101)
        model = _PythonForLoopRecurrentModel().to(torch.float32).eval()
        sample_ids = torch.tensor([[3, 8, 1, 14, 5]], dtype=torch.long)
        sample_pos = torch.arange(5, dtype=torch.long).unsqueeze(0)
        seq_dim = torch.export.Dim("seq", min=2, max=64)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            wdir = tdir / "w"
            wdir.mkdir()
            save_file(dict(model.named_parameters()), str(wdir / "model.safetensors"))

            exporter = LLMExporter(LLMExportConfig(model_name="ast_scan_model"))
            res = exporter.export_pytorch_module(
                model,
                (sample_ids, sample_pos),
                dynamic_shapes={"input_ids": {1: seq_dim}, "position_ids": {1: seq_dim}},
                vocab_size=48,
                hidden_size=16,
                model_path=wdir,
            )
            self.assertIn("llm.recurrent_scan", res.mlir_ir)
            self.assertEqual(res.manifest["state_contracts"]["infergen_recoverability"], "length_bound")
            self.assertFalse(res.manifest["state_contracts"]["truncatable"])

            edir = tdir / "exp"
            res.save(edir)
            vmfb, _ = lower_and_compile_to_iree(
                edir,
                options=IREELoweringOptions(max_cache_len=64, target_backend="llvm-cpu"),
            )
            rt = IREELLMRuntime(edir, vmfb, device="local-task", max_cache_len=64)

            # Test on a different prompt length (seq=7 != sample=5) + 4 decode steps!
            test_ids = torch.tensor([[4, 11, 2, 9, 7, 13, 6]], dtype=torch.long)
            test_pos = torch.arange(7, dtype=torch.long).unsqueeze(0)
            iree_pre = rt.prefill(test_ids.numpy())
            with torch.no_grad():
                pt_pre = model(test_ids, test_pos).numpy()
            np.testing.assert_allclose(iree_pre, pt_pre, rtol=1e-4, atol=1e-4)

            iree_gen = rt.generate_greedy(test_ids.numpy(), max_new_tokens=4)
            cur = test_ids.clone()
            pt_gen = []
            with torch.no_grad():
                for _ in range(4):
                    p = torch.arange(cur.shape[1], dtype=torch.long).unsqueeze(0)
                    nxt = int(torch.argmax(model(cur, p)[0, -1]).item())
                    pt_gen.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            self.assertEqual(iree_gen, pt_gen)

    def test_fail_closed_certification_rejects_mutant_gdn_to_recurrent_scan(self) -> None:
        torch.manual_seed(202)
        model = _MutantGDNModel().to(torch.float32).eval()
        trace_T = 19
        s_ids = torch.arange(trace_T, dtype=torch.long).unsqueeze(0)
        s_pos = torch.arange(trace_T, dtype=torch.long).unsqueeze(0)
        ep = torch.export.export(model, (s_ids, s_pos), strict=False)
        generalize_static_fx_graph(ep, trace_seq_len=trace_T)

        conv = FXToLLMDialectConverter(LLMExportConfig(model_name="mutant_gdn"))
        prog = conv.convert(ep, vocab_size=32, hidden_size=16, strip_param_prefix="")

        # Certification MUST catch the mutant `- (-2.0)` residual and refuse `llm.gdn_chunk`,
        # falling back fail-closed to `llm.recurrent_scan` with the steady-state body!
        self.assertNotIn("llm.gdn_chunk", prog.mlir_ir)
        self.assertIn("llm.recurrent_scan", prog.mlir_ir)
        certs = prog.manifest["certifications"]
        self.assertEqual(len(certs), 1)
        self.assertFalse(certs[0]["passed"])
        self.assertEqual(certs[0]["fallback_to"], "llm.recurrent_scan")

    def test_ow_ring_sliding_window_and_state_contract_lifecycle(self) -> None:
        torch.manual_seed(303)
        window_w = 4
        max_cache = 64
        sw_model = _SlidingWindowGQAModel(window_size=window_w).to(torch.float32).eval()
        s_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        s_pos = torch.arange(4, dtype=torch.long).unsqueeze(0)
        seq_dim = torch.export.Dim("seq", min=2, max=max_cache)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            wdir = tdir / "w_sw"
            wdir.mkdir()
            save_file(dict(sw_model.named_parameters()), str(wdir / "model.safetensors"))

            exp = LLMExporter(LLMExportConfig(model_name="sw_ring"))
            res = exp.export_pytorch_module(
                sw_model,
                (s_ids, s_pos),
                dynamic_shapes={"input_ids": {1: seq_dim}, "position_ids": {1: seq_dim}},
                vocab_size=48,
                hidden_size=32,
                model_path=wdir,
            )
            edir = tdir / "exp_sw"
            res.save(edir)

            vmfb, iree_mlir_p = lower_and_compile_to_iree(
                edir,
                options=IREELoweringOptions(max_cache_len=max_cache, target_backend="llvm-cpu"),
            )
            assert iree_mlir_p is not None
            iree_mlir_txt = iree_mlir_p.read_text(encoding="utf-8")
            # Physical KV buffer capacity in MLIR MUST be O(w) = 4, NOT max_cache = 64!
            self.assertIn("tensor<2x1x2x4x8xf32>", iree_mlir_txt)
            self.assertNotIn("tensor<2x1x2x64x8xf32>", iree_mlir_txt)
            # Static M=1 decode specialization + in-place tied state!
            self.assertIn("func.func @decode(%in_0_b: tensor<1x1xi64>", iree_mlir_txt)
            self.assertIn("iree.abi.tied =", iree_mlir_txt)

            rt = IREELLMRuntime(edir, vmfb, device="local-task", max_cache_len=max_cache)
            # Prompt of length 6 (> window_w = 4!) + 5 decode steps (total 11 > 2 * window_w!)
            long_prompt = torch.tensor([[5, 9, 2, 14, 7, 11]], dtype=torch.long)
            long_pos = torch.arange(6, dtype=torch.long).unsqueeze(0)
            pre_out = rt.prefill(long_prompt.numpy())
            with torch.no_grad():
                pt_pre = sw_model(long_prompt, long_pos).numpy()
            np.testing.assert_allclose(pre_out, pt_pre, rtol=1e-4, atol=1e-4)

            # Check O(w) retention report (`2 * 2 * 4 * 8 * 4B = 512 bytes` bounded!)
            rep = rt.retention_report()
            self.assertTrue(rep["bounded_state"])
            self.assertFalse(rep["truncatable"])
            self.assertEqual(rep["retained_kv_bytes"], 2 * 2 * window_w * 8 * 4)

            # Backward truncate MUST reject fail-closed on sliding_window_ring!
            with self.assertRaises(ValueError):
                rt.truncate(3)

            # COW snapshot/restore branches cleanly from mid-generation!
            snap = rt.snapshot()
            tok_a1 = int(np.argmax(rt.decode_step(3)[0, -1]))
            tok_a2 = int(np.argmax(rt.decode_step(tok_a1)[0, -1]))
            rt.restore(snap)
            tok_b1 = int(np.argmax(rt.decode_step(3)[0, -1]))
            tok_b2 = int(np.argmax(rt.decode_step(tok_b1)[0, -1]))
            self.assertEqual((tok_a1, tok_a2), (tok_b1, tok_b2))

            # Full end-to-end greedy rollout matches PyTorch sliding-window reference!
            iree_gen = rt.generate_greedy(long_prompt.numpy(), max_new_tokens=5)
            cur = long_prompt.clone()
            pt_gen = []
            with torch.no_grad():
                for _ in range(5):
                    p = torch.arange(cur.shape[1], dtype=torch.long).unsqueeze(0)
                    nxt = int(torch.argmax(sw_model(cur, p)[0, -1]).item())
                    pt_gen.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            self.assertEqual(iree_gen, pt_gen)

        # Now verify O(1) `truncate()` AND `last_token_logits_only=True` on a truncatable dense model!
        dense_model = _DenseTruncatableModel().to(torch.float32).eval()
        with tempfile.TemporaryDirectory() as tmp2:
            tdir2 = Path(tmp2)
            wdir2 = tdir2 / "w_d"
            wdir2.mkdir()
            save_file(dict(dense_model.named_parameters()), str(wdir2 / "model.safetensors"))
            exp2 = LLMExporter(LLMExportConfig(model_name="dense_trunc"))
            res2 = exp2.export_pytorch_module(
                dense_model,
                (s_ids, s_pos),
                dynamic_shapes={"input_ids": {1: seq_dim}, "position_ids": {1: seq_dim}},
                vocab_size=48,
                hidden_size=32,
                model_path=wdir2,
            )
            edir2 = tdir2 / "exp_d"
            res2.save(edir2)
            vmfb2, _ = lower_and_compile_to_iree(
                edir2,
                options=IREELoweringOptions(
                    max_cache_len=32,
                    target_backend="llvm-cpu",
                    last_token_logits_only=True,
                ),
            )
            rt2 = IREELLMRuntime(edir2, vmfb2, device="local-task", max_cache_len=32)
            p6 = torch.tensor([[2, 6, 10, 4, 8, 12]], dtype=torch.long)
            pre_lt = rt2.prefill(p6.numpy())
            # `last_token_logits_only=True` slices hidden state to [1, 1, vocab]!
            self.assertEqual(pre_lt.shape, (1, 1, 48))
            with torch.no_grad():
                pt6 = dense_model(p6, torch.arange(6).unsqueeze(0)).numpy()
            np.testing.assert_allclose(pre_lt[:, 0, :], pt6[:, -1, :], rtol=1e-4, atol=1e-4)

            # Roll back from cur_pos=6 to target_pos=3 via O(1) `truncate(3)` and decode token `4`!
            rt2.truncate(3)
            self.assertEqual(rt2.cur_pos, 3)
            step4 = rt2.decode_step(4)
            np.testing.assert_allclose(step4[:, 0, :], pt6[:, 3, :], rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
