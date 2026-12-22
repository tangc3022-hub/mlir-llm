"""End-to-end MVP tests for InferGen-inspired graph-driven FX -> `llm` + `torch` conversion.

Validates:
  1. Zero-cache-code Hybrid PyTorch model (CausalConv1d + Recurrent cumsum +
     Shared-KV Dual Attention, inspired by InferGen Figure 2) -> automatic state
     derivation, producer-keyed KV sharing, and joint prefix recoverability `R(S)`.
  2. Pure causal attention model -> `joint_recoverability == "any_prefix"`.
  3. Dual C++ verification via `mlir-llm-opt`, `mlir-llm-translate`, and Torch-MLIR.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mlir_llm.config import LLMExportConfig
from mlir_llm.exporter import LLMExporter

REPO_ROOT = Path(__file__).resolve().parents[2]
MLIR_LLM_OPT = REPO_ROOT / "build" / "bin" / "mlir-llm-opt"
MLIR_LLM_TRANSLATE = REPO_ROOT / "build" / "bin" / "mlir-llm-translate"


class _HybridConvScanBlock(nn.Module):
    """Cache-free block with causal depthwise Conv1d + causal cumsum recurrence."""

    def __init__(self, hidden: int = 32, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=kernel_size, groups=hidden, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Causal left-only padding of width (kernel_size - 1)
        xt = x.transpose(1, 2)
        xp = F.pad(xt, (self.kernel_size - 1, 0))
        conv_out = self.conv(xp).transpose(1, 2)
        # Explicit causal recurrence along time axis (dim=1)
        carry = torch.cumsum(conv_out, dim=1)
        return x + self.proj(carry)


class _SharedKVDualAttnBlock(nn.Module):
    """Cache-free GQA block where sliding-window & full attention share ONE KV producer."""

    def __init__(self, hidden: int = 32, q_heads: int = 4, kv_heads: int = 2) -> None:
        super().__init__()
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // q_heads
        self.q_proj = nn.Linear(hidden, q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        q = self.q_proj(x).view(bsz, seq, self.q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)

        # GQA repeat_kv
        rep = self.q_heads // self.kv_heads
        k_exp = k.unsqueeze(2).expand(bsz, self.kv_heads, rep, seq, self.head_dim).reshape(
            bsz, self.q_heads, seq, self.head_dim
        )
        v_exp = v.unsqueeze(2).expand(bsz, self.kv_heads, rep, seq, self.head_dim).reshape(
            bsz, self.q_heads, seq, self.head_dim
        )

        # Branch 1: Sliding-window causal mask (w=4)
        pos = torch.arange(seq, device=x.device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        sw_mask = (diff >= 0) & (diff < 4)
        out_sw = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=sw_mask)

        # Branch 2: Full causal attention reading the SAME (k, v) producer!
        out_full = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)

        merged = (out_sw + out_full).transpose(1, 2).reshape(bsz, seq, -1)
        return x + self.o_proj(merged)


class _CacheFreeHybridModel(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 32, include_conv_scan: bool = True) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        if include_conv_scan:
            self.blocks = nn.ModuleList(
                [_HybridConvScanBlock(hidden=hidden), _SharedKVDualAttnBlock(hidden=hidden)]
            )
        else:
            self.blocks = nn.ModuleList([_SharedKVDualAttnBlock(hidden=hidden)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(h)


class TestGraphCaptureMVP(unittest.TestCase):
    def _verify_with_mlir_and_torch_mlir(self, mlir_text: str) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            mlir_path = Path(tmp) / "model.mlir"
            mlir_path.write_text(mlir_text, encoding="utf-8")

            if MLIR_LLM_OPT.exists():
                generic_ir = subprocess.check_output(
                    [
                        str(MLIR_LLM_OPT),
                        "--allow-unregistered-dialect",
                        "--mlir-print-op-generic",
                        str(mlir_path),
                    ],
                    text=True,
                )
                # Verify all nested torch.aten.* ops via Torch-MLIR C++ verifier
                from torch_mlir import ir as tm_ir
                from torch_mlir.dialects import torch as torch_dialect

                with tm_ir.Context() as ctx:
                    ctx.allow_unregistered_dialects = True
                    torch_dialect.register_dialect(ctx)
                    mod = tm_ir.Module.parse(generic_ir, context=ctx)
                    mod.operation.verify()

            if MLIR_LLM_TRANSLATE.exists():
                cpp_json = subprocess.check_output(
                    [
                        str(MLIR_LLM_TRANSLATE),
                        "--allow-unregistered-dialect",
                        "--llm-to-manifest",
                        str(mlir_path),
                    ],
                    text=True,
                )
                return json.loads(cpp_json)
        return {}

    def test_cache_free_hybrid_model_derives_shared_kv_conv_and_recurrent(self) -> None:
        model = _CacheFreeHybridModel(vocab=128, hidden=32, include_conv_scan=True).to(
            torch.bfloat16
        ).eval()
        sample_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        seq = torch.export.Dim("seq", min=2, max=256)

        exporter = LLMExporter(LLMExportConfig(model_name="hybrid_mvp"))
        res = exporter.export_pytorch_module(
            model,
            (sample_ids,),
            dynamic_shapes={"input_ids": {1: seq}},
            vocab_size=128,
            hidden_size=32,
        )

        # Expect 3 distinct states: conv_state (k=4), recurrent_state, and ONE shared kv_cache
        contracts = res.manifest["state_contracts"]["states"]
        kinds = [c["kind"] for c in contracts]
        self.assertEqual(kinds, ["conv_state", "kv_cache", "recurrent_state"])

        kv_c = contracts[1]
        self.assertEqual(kv_c["heads"], 2)  # GQA minimal KV heads traced past repeat_kv!
        self.assertEqual(kv_c["head_dim"], 8)
        self.assertEqual(kv_c["retention_window"], "full_prefix")  # Union of w=4 and full!
        self.assertEqual(len(kv_c["consumers"]), 2)  # Shared by both attention branches!

        # Hybrid model with conv + cumsum -> joint recoverability must be snapshot_only
        self.assertEqual(res.manifest["state_contracts"]["joint_recoverability"], "snapshot_only")

        # Verify MLIR syntax + C++ LLMDialect Verifier + Torch-MLIR C++ Verifier
        cpp_manifest = self._verify_with_mlir_and_torch_mlir(res.mlir_ir)
        if cpp_manifest:
            self.assertEqual(cpp_manifest["pipeline"], res.manifest["pipeline"])
            self.assertEqual(len(cpp_manifest["state_table"]), 3)

    def test_pure_full_attention_recovers_any_prefix(self) -> None:
        model = _CacheFreeHybridModel(vocab=128, hidden=32, include_conv_scan=False).to(
            torch.bfloat16
        ).eval()
        sample_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        seq = torch.export.Dim("seq", min=2, max=256)

        exporter = LLMExporter(LLMExportConfig(model_name="shared_kv_only"))
        res = exporter.export_pytorch_module(
            model,
            (sample_ids,),
            dynamic_shapes={"input_ids": {1: seq}},
            vocab_size=128,
            hidden_size=32,
        )

        # Removing conv + cumsum automatically restores any_prefix joint recoverability!
        self.assertEqual(res.manifest["state_contracts"]["joint_recoverability"], "any_prefix")
        self.assertEqual(len(res.manifest["state_table"]), 1)
        self._verify_with_mlir_and_torch_mlir(res.mlir_ir)


if __name__ == "__main__":
    unittest.main()
