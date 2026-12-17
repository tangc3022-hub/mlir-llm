"""MLIR-LLM Python Exporter Library.

Provides the L0 -> L1 frontend pipeline that:
1. Decomposes Hugging Face Transformers models using `decompose_for_generation`
   into standard `llm.stage` components (`modality_encoder`, optional
   `projector`, `prefill`/`language_model`, `decode`, optional `lm_head`).
2. Intercepts Transformer layers and high-level semantic operators (MoE,
   Attention, GDN, CausalConv1d, RoPE/MRoPE) before Dynamo flattens them.
3. Converts PyTorch FX / `torch.export` graphs into `torch` Dialect IR via
   `torch-mlir` (`FxImporter` / `torch_mlir.fx.export_and_import`).
4. Emits nested hybrid `llm` + `torch` Dialect MLIR alongside `llm_manifest.json`.
"""

from .config import (
    DynamicProfile,
    FFNKind,
    LLMExportConfig,
    LayerSpec,
    MixerKind,
    PortKind,
    StageRole,
    StateSpec,
)
from .exporter import LLMExportResult, LLMExporter

__all__ = [
    "DynamicProfile",
    "FFNKind",
    "LLMExportConfig",
    "LLMExportResult",
    "LLMExporter",
    "LayerSpec",
    "MixerKind",
    "PortKind",
    "StageRole",
    "StateSpec",
]

__version__ = "0.4.0"
