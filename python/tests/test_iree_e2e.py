"""End-to-end production compilation & inference tests on IREE (`llm` -> IREE `.vmfb` -> Runtime).

Verifies:
  1. Cache-free 2-layer GQA Transformer exported to nested `llm` + `torch` MLIR,
     saved with a real `.safetensors` shard, lowered to IREE Input MLIR, compiled to
     `llvm-cpu` `.vmfb`, and executed via generic `IREELLMRuntime`.
  2. Exact prefill & multi-step autoregressive decode agreement against PyTorch!
  3. Multi-backend AOT cross-compilation of the exact same IR to `cuda` (`sm_80`)
     and `rocm` (`gfx942`).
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

from mlir_llm.backends.iree import (
    IREELoweringOptions,
    compile_iree_mlir_to_vmfb,
    lower_and_compile_to_iree,
)
from mlir_llm.config import LLMExportConfig
from mlir_llm.exporter import LLMExporter
from mlir_llm.runtime import IREELLMRuntime


class _MiniGQADecoderLayer(nn.Module):
    def __init__(self, hidden: int = 64, q_heads: int = 4, kv_heads: int = 2) -> None:
        super().__init__()
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // q_heads
        self.q_proj = nn.Linear(hidden, q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.fc1 = nn.Linear(hidden, hidden * 2, bias=False)
        self.fc2 = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        q = self.q_proj(x).view(bsz, seq, self.q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        rep = self.q_heads // self.kv_heads
        k_exp = k.unsqueeze(2).expand(bsz, self.kv_heads, rep, seq, self.head_dim).reshape(
            bsz, self.q_heads, seq, self.head_dim
        )
        v_exp = v.unsqueeze(2).expand(bsz, self.kv_heads, rep, seq, self.head_dim).reshape(
            bsz, self.q_heads, seq, self.head_dim
        )
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        attn = attn.transpose(1, 2).reshape(bsz, seq, -1)
        h = x + self.o_proj(attn)
        return h + self.fc2(F.silu(self.fc1(h)))


class _MiniGQACausalLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_MiniGQADecoderLayer(hidden), _MiniGQADecoderLayer(hidden)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        # Touch position_ids so signature matches standard (input_ids, position_ids)
        _ = position_ids
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


class TestIREEEndToEnd(unittest.TestCase):
    def test_iree_safetensors_runtime_matches_pytorch_and_multibackend_compiles(self) -> None:
        torch.manual_seed(42)
        model = _MiniGQACausalLM(vocab=64, hidden=64).to(torch.float32).eval()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "weights"
            model_dir.mkdir()
            save_file(dict(model.named_parameters()), str(model_dir / "model.safetensors"))

            sample_ids = torch.tensor([[2, 5, 9, 12]], dtype=torch.long)
            sample_pos = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
            seq_dim = torch.export.Dim("seq", min=2, max=64)

            exporter = LLMExporter(LLMExportConfig(model_name="mini_gqa_iree"))
            res = exporter.export_pytorch_module(
                model,
                (sample_ids, sample_pos),
                dynamic_shapes={"input_ids": {1: seq_dim}, "position_ids": {1: seq_dim}},
                vocab_size=64,
                hidden_size=64,
                model_path=model_dir,
            )
            exp_dir = tmp_dir / "exported"
            res.save(exp_dir)

            # 1. Compile to llvm-cpu & execute via generic IREELLMRuntime
            opts_cpu = IREELoweringOptions(max_cache_len=64, target_backend="llvm-cpu")
            vmfb_cpu, iree_mlir_path = lower_and_compile_to_iree(exp_dir, options=opts_cpu)
            self.assertTrue(vmfb_cpu.exists())
            assert iree_mlir_path is not None

            rt = IREELLMRuntime(exp_dir, vmfb_cpu, device="local-task", max_cache_len=64)
            iree_prefill = rt.prefill(sample_ids.numpy())
            with torch.no_grad():
                pt_prefill = model(sample_ids, sample_pos).numpy()

            np.testing.assert_allclose(iree_prefill, pt_prefill, rtol=1e-4, atol=1e-4)

            # Verify 4 autoregressive greedy decode steps match full-prefix PyTorch step-by-step!
            iree_gen = rt.generate_greedy(sample_ids.numpy(), max_new_tokens=4)
            cur_ids = sample_ids.clone()
            pt_gen: list[int] = []
            with torch.no_grad():
                for _ in range(4):
                    pos = torch.arange(cur_ids.shape[1], dtype=torch.long).unsqueeze(0)
                    nxt = int(torch.argmax(model(cur_ids, pos)[0, -1]).item())
                    pt_gen.append(nxt)
                    cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            self.assertEqual(iree_gen, pt_gen)

            # 2. Multi-backend AOT cross-compilation of the exact same IREE MLIR!
            iree_mlir_text = iree_mlir_path.read_text(encoding="utf-8")
            vmfb_cuda = compile_iree_mlir_to_vmfb(
                iree_mlir_text,
                options=IREELoweringOptions(
                    max_cache_len=64, target_backend="cuda", target_chip="sm_80"
                ),
            )
            self.assertGreater(len(vmfb_cuda), 1024)

            vmfb_rocm = compile_iree_mlir_to_vmfb(
                iree_mlir_text,
                options=IREELoweringOptions(
                    max_cache_len=64, target_backend="rocm", target_chip="gfx942"
                ),
            )
            self.assertGreater(len(vmfb_rocm), 1024)


if __name__ == "__main__":
    unittest.main()
