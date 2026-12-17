"""Boundary interception rules preventing Dynamo from flattening high-level LLM ops into ATen.

Before calling `torch_mlir.fx` / `FxImporter`, the frontend identifies:
  - Layer containers (`llm.layer`)
  - High-level composite ops without native ATen equivalents (`llm.moe`,
    `llm.attention`, `llm.gdn_chunk`, `llm.gdn_recurrent`, `llm.causal_conv1d`,
    `llm.rope`, `llm.mrope`, `llm.rms_norm`)
Each intercepted module is wrapped as an outer `llm.<op>`, while its internal
PyTorch graph is optionally imported via `torch-mlir` into the op's nested
reference region for zero-drift fallback lowering.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class InterceptionRule:
    """Declarative rule mapping a PyTorch module/callable pattern to an `llm` op."""

    llm_op_name: str
    class_name_suffixes: tuple[str, ...]
    emit_torch_fallback_region: bool = True


@dataclass
class InterceptionPlan:
    """Ordered collection of interception rules applied during L0 -> L1 export."""

    rules: list[InterceptionRule] = field(default_factory=list)

    def match_module(self, module_class_name: str) -> InterceptionRule | None:
        for rule in self.rules:
            if any(module_class_name.endswith(s) for s in rule.class_name_suffixes):
                return rule
        return None


def default_interception_plan(
    *, emit_torch_fallback_regions: bool = True
) -> InterceptionPlan:
    """Returns the default LLM Dialect v0.4 boundary interception plan."""
    return InterceptionPlan(
        rules=[
            InterceptionRule(
                llm_op_name="llm.layer",
                class_name_suffixes=("DecoderLayer", "TransformerBlock", "HybridLayer"),
                emit_torch_fallback_region=True,
            ),
            InterceptionRule(
                llm_op_name="llm.moe",
                class_name_suffixes=("SparseMoeBlock", "MoE", "MoeBlock"),
                emit_torch_fallback_region=emit_torch_fallback_regions,
            ),
            InterceptionRule(
                llm_op_name="llm.attention",
                class_name_suffixes=("Attention", "SdpaAttention", "FlashAttention2"),
                emit_torch_fallback_region=emit_torch_fallback_regions,
            ),
            InterceptionRule(
                llm_op_name="llm.gdn_chunk",
                class_name_suffixes=("GatedDeltaNet", "LinearAttention"),
                emit_torch_fallback_region=emit_torch_fallback_regions,
            ),
            InterceptionRule(
                llm_op_name="llm.rms_norm",
                class_name_suffixes=("RMSNorm",),
                emit_torch_fallback_region=False,
            ),
            InterceptionRule(
                llm_op_name="llm.mrope",
                class_name_suffixes=("RotaryEmbedding",),
                emit_torch_fallback_region=emit_torch_fallback_regions,
            ),
        ]
    )
