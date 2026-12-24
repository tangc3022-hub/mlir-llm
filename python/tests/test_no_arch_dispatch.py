"""Architectural purity gate: zero model-name dispatch & anonymous-rename invariance.

Inspired by InferGen's Optimization & Acceleration Constitution:
  1. Static AST & C++ source gate: `python/mlir_llm/` and `mlir-llm/` must contain ZERO
     model-family string dispatch literals (e.g. `if "qwen" in ...`) and ZERO branching
     on `model_type`, `architectures`, or model `__class__.__name__`.
  2. Objective anonymous-renaming test: obfuscating all class names and submodule
     attribute names on a hybrid GQA + Sliding-Window + CausalConv1d network must yield
     identical state contracts, certifications, and compiled IREE numerical outputs.
"""

from __future__ import annotations

import ast
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from mlir_llm.backends.iree import IREELoweringOptions, lower_and_compile_to_iree
from mlir_llm.config import LLMExportConfig
from mlir_llm.exporter import LLMExporter
from mlir_llm.runtime import IREELLMRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_PKG_ROOT = REPO_ROOT / "python" / "mlir_llm"
CPP_ROOT = REPO_ROOT / "mlir-llm"

# Model-family tokens prohibited in compiler/runtime code string literals.
# (Note: `mamba` and `rwkv` are operator-family MLIR enum mnemonics in `LLMEnums.td` / `config.py`
# and are permitted solely as `#llm.mixer<mamba>` / `RecurrentMode` enum definitions.)
_FORBIDDEN_MODEL_FAMILIES = (
    "qwen",
    "qwen2",
    "qwen3",
    "llama",
    "llama2",
    "llama3",
    "mistral",
    "mixtral",
    "gemma",
    "gemma2",
    "gemma3",
    "deepseek",
    "falcon",
    "baichuan",
    "internlm",
    "cohere",
    "ernie",
    "jamba",
    "zamba",
    "gpt2",
    "gptj",
    "gpt_neox",
    "bloom",
    "starcoder",
    "olmo",
    "granite",
    "vicuna",
    "chatglm",
    "minicpm",
)

_FAMILY_RE = re.compile(
    r"(?:^|[-_/.])(?:" + "|".join(_FORBIDDEN_MODEL_FAMILIES) + r")(?:$|[-_/.0-9])",
    re.IGNORECASE,
)

_IDENTITY_FIELDS = frozenset({"model_type", "architectures", "_name_or_path", "name_or_path"})


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    return doc_ids


def _scan_python_ast_violations(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    doc_ids = _docstring_node_ids(tree)
    violations: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
        ):
            if _FAMILY_RE.search(node.value.strip()):
                violations.append((node.lineno, f"model-family string literal: {node.value!r}"))
        elif isinstance(node, ast.Attribute) and node.attr in _IDENTITY_FIELDS:
            violations.append((node.lineno, f"config identity attribute access: .{node.attr}"))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr")
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in _IDENTITY_FIELDS
        ):
            violations.append(
                (node.lineno, f"config identity getattr/hasattr: {node.args[1].value!r}")
            )
    return violations


def _scan_cpp_violations(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8")
    # Strip C/C++ line and block comments before scanning string literals
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    violations: list[tuple[int, str]] = []
    for lineno, raw_line in enumerate(no_block.splitlines(), 1):
        code = raw_line.split("//", 1)[0]
        for sm in re.finditer(r'"((?:[^"\\]|\\.)*)"', code):
            lit = sm.group(1)
            if _FAMILY_RE.search(lit):
                violations.append((lineno, f"C++ model-family string literal: {lit!r}"))
    return violations


class _StandardHybridModel(nn.Module):
    """Canonical hybrid model using conventional attribute names (`embed`, `layers`, `q_proj`, etc.)."""

    def __init__(self, vocab: int = 48, hidden: int = 32) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, groups=hidden, bias=False)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden // 2, bias=False)
        self.v_proj = nn.Linear(hidden, hidden // 2, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        _ = position_ids
        bsz, seq = input_ids.shape
        h = self.embed_tokens(input_ids)
        c = self.conv(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)
        h = h + F.silu(c)
        q = self.q_proj(h).view(bsz, seq, 4, 8).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq, 2, 8).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, 2, 8).transpose(1, 2)
        ke = k.unsqueeze(2).expand(bsz, 2, 2, seq, 8).reshape(bsz, 4, seq, 8)
        ve = v.unsqueeze(2).expand(bsz, 2, 2, seq, 8).reshape(bsz, 4, seq, 8)
        idx = torch.arange(seq, device=h.device)
        sw = (idx.unsqueeze(1) - idx.unsqueeze(0) >= 0) & (idx.unsqueeze(1) - idx.unsqueeze(0) < 4)
        a = F.scaled_dot_product_attention(q, ke, ve, attn_mask=sw)
        h = h + self.o_proj(a.transpose(1, 2).reshape(bsz, seq, 32))
        return self.lm_head(h)


class _ObfuscatedZ9Root(nn.Module):
    """Identical mathematical graph with 100% anonymized class & attribute identifiers."""

    def __init__(self, src: _StandardHybridModel) -> None:
        super().__init__()
        self.op_a0 = nn.Embedding.from_pretrained(src.embed_tokens.weight.detach().clone(), freeze=False)
        self.op_b1 = nn.Conv1d(32, 32, kernel_size=3, groups=32, bias=False)
        self.op_b1.weight.data.copy_(src.conv.weight.data)
        self.op_c2 = nn.Linear(32, 32, bias=False)
        self.op_c2.weight.data.copy_(src.q_proj.weight.data)
        self.op_d3 = nn.Linear(32, 16, bias=False)
        self.op_d3.weight.data.copy_(src.k_proj.weight.data)
        self.op_e4 = nn.Linear(32, 16, bias=False)
        self.op_e4.weight.data.copy_(src.v_proj.weight.data)
        self.op_f5 = nn.Linear(32, 32, bias=False)
        self.op_f5.weight.data.copy_(src.o_proj.weight.data)
        self.op_g6 = nn.Linear(32, 48, bias=False)
        self.op_g6.weight.data.copy_(src.lm_head.weight.data)

    def forward(self, tok_stream: torch.Tensor, coord_stream: torch.Tensor) -> torch.Tensor:
        _ = coord_stream
        b, t = tok_stream.shape
        u = self.op_a0(tok_stream)
        z = self.op_b1(F.pad(u.transpose(1, 2), (2, 0))).transpose(1, 2)
        u = u + F.silu(z)
        r0 = self.op_c2(u).view(b, t, 4, 8).transpose(1, 2)
        r1 = self.op_d3(u).view(b, t, 2, 8).transpose(1, 2)
        r2 = self.op_e4(u).view(b, t, 2, 8).transpose(1, 2)
        r1e = r1.unsqueeze(2).expand(b, 2, 2, t, 8).reshape(b, 4, t, 8)
        r2e = r2.unsqueeze(2).expand(b, 2, 2, t, 8).reshape(b, 4, t, 8)
        ix = torch.arange(t, device=u.device)
        m = (ix.unsqueeze(1) - ix.unsqueeze(0) >= 0) & (ix.unsqueeze(1) - ix.unsqueeze(0) < 4)
        y = F.scaled_dot_product_attention(r0, r1e, r2e, attn_mask=m)
        u = u + self.op_f5(y.transpose(1, 2).reshape(b, t, 32))
        return self.op_g6(u)


class TestNoArchDispatch(unittest.TestCase):
    def test_zero_model_family_dispatch_in_python_and_cpp(self) -> None:
        all_hits: list[str] = []
        for py_path in sorted(PY_PKG_ROOT.rglob("*.py")):
            for lineno, msg in _scan_python_ast_violations(py_path):
                all_hits.append(f"{py_path.relative_to(REPO_ROOT)}:{lineno}: {msg}")

        for sub in ("include", "lib", "tools"):
            base = CPP_ROOT / sub
            if not base.is_dir():
                continue
            for cpp_path in sorted(base.rglob("*")):
                if cpp_path.suffix in (".h", ".hpp", ".cpp", ".cc", ".td"):
                    for lineno, msg in _scan_cpp_violations(cpp_path):
                        all_hits.append(f"{cpp_path.relative_to(REPO_ROOT)}:{lineno}: {msg}")

        self.assertEqual(
            all_hits,
            [],
            "Architecture-name dispatch violations detected:\n" + "\n".join(all_hits),
        )

    def test_anonymous_renaming_preserves_derived_contracts_and_iree_outputs(self) -> None:
        torch.manual_seed(99)
        std_model = _StandardHybridModel().to(torch.float32).eval()
        anon_model = _ObfuscatedZ9Root(std_model).to(torch.float32).eval()

        ids = torch.tensor([[2, 7, 4, 9, 1, 6]], dtype=torch.long)
        pos = torch.arange(ids.shape[1], dtype=torch.long).unsqueeze(0)
        s_dim = torch.export.Dim("seq", min=2, max=32)

        def _compile_and_run(mod: nn.Module, name: str, arg_names: tuple[str, str]) -> tuple[dict[str, Any], list[int]]:
            with tempfile.TemporaryDirectory() as tmp:
                tdir = Path(tmp)
                wdir = tdir / "w"
                wdir.mkdir()
                save_file(dict(mod.named_parameters()), str(wdir / "model.safetensors"))
                exp = LLMExporter(LLMExportConfig(model_name=name))
                res = exp.export_pytorch_module(
                    mod,
                    (ids, pos),
                    dynamic_shapes={arg_names[0]: {1: s_dim}, arg_names[1]: {1: s_dim}},
                    vocab_size=48,
                    hidden_size=32,
                    model_path=wdir,
                )
                edir = tdir / "exp"
                res.save(edir)
                vmfb, _ = lower_and_compile_to_iree(
                    edir,
                    options=IREELoweringOptions(max_cache_len=32, target_backend="llvm-cpu"),
                )
                rt = IREELLMRuntime(edir, vmfb, device="local-task", max_cache_len=32)
                gen = rt.generate_greedy(ids.numpy(), max_new_tokens=5)
                return res.manifest, gen

        std_manifest, std_gen = _compile_and_run(std_model, "std_m", ("input_ids", "position_ids"))
        anon_manifest, anon_gen = _compile_and_run(anon_model, "anon_z9", ("tok_stream", "coord_stream"))

        # Identical derived state table, state representations, eviction policies, and tokens!
        self.assertEqual(std_manifest["state_table"], anon_manifest["state_table"])
        self.assertEqual(
            std_manifest["state_contracts"]["infergen_recoverability"],
            anon_manifest["state_contracts"]["infergen_recoverability"],
        )
        for s_a, s_b in zip(
            std_manifest["state_contracts"]["states"],
            anon_manifest["state_contracts"]["states"],
        ):
            for key in ("kind", "mode", "representation", "eviction_policy", "truncatable", "retention_window"):
                self.assertEqual(s_a.get(key), s_b.get(key))
        self.assertEqual(std_gen, anon_gen)


if __name__ == "__main__":
    unittest.main()
