"""Configuration, type schemas, and compiler-runtime contract dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StageRole(str, Enum):
    """Stage roles aligned 1:1 with Transformers `decompose_for_generation`."""

    MODALITY_ENCODER = "modality_encoder"
    PROJECTOR = "projector"
    PREFILL = "prefill"
    DECODE = "decode"
    LM_HEAD = "lm_head"


class PortKind(str, Enum):
    """Runtime ABI semantic role annotated via `#llm.port<...>`."""

    INPUT_IDS = "input_ids"
    PIXEL_VALUES = "pixel_values"
    AUDIO_FEATURES = "audio_features"
    MEDIA_GRID_THW = "media_grid_thw"
    MODALITY_EMBEDS = "modality_embeds"
    HIDDEN_STATES = "hidden_states"
    POSITION_IDS = "position_ids"
    BATCH_OFFSET = "batch_offset"
    SLOT_MAPPING = "slot_mapping"
    SEQ_LENS = "seq_lens"
    TOKEN_INDICES = "token_indices"
    LOGITS = "logits"


class MixerKind(str, Enum):
    """Sequence mixer kind annotated on `llm.layer`."""

    DENSE_ATTN = "dense_attn"
    GQA = "gqa"
    MLA = "mla"
    SPARSE_ATTN = "sparse_attn"
    SLIDING_WINDOW = "sliding_window"
    GDN = "gdn"
    MAMBA = "mamba"
    LINEAR_ATTN = "linear_attn"
    CUSTOM = "custom"


class FFNKind(str, Enum):
    """FFN kind annotated on `llm.layer`."""

    DENSE_MLP = "dense_mlp"
    ROUTED_MOE = "routed_moe"
    SHARED_PLUS_ROUTED_MOE = "shared_plus_routed_moe"


@dataclass(frozen=True)
class DynamicProfile:
    """Dynamic batch & context bounds for `#llm.profile<...>`."""

    prefill_max_batch: int = 4
    decode_max_batch: int = 16
    max_context_len: int = 32768
    speculative_tokens: int = 1

    def to_mlir_attr(self) -> str:
        return (
            f"#llm.profile<prefill_max_batch = {self.prefill_max_batch}, "
            f"decode_max_batch = {self.decode_max_batch}, "
            f"max_context_len = {self.max_context_len}, "
            f"speculative_tokens = {self.speculative_tokens}>"
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "prefill_max_batch": self.prefill_max_batch,
            "decode_max_batch": self.decode_max_batch,
            "max_context_len": self.max_context_len,
            "speculative_tokens": self.speculative_tokens,
        }


@dataclass(frozen=True)
class StateSpec:
    """Per-layer heterogeneous state handle specification."""

    layer_index: int
    kind: str  # "kv_cache" | "recurrent_state" | "conv_state"
    dtype: str = "bf16"
    mode: str | None = None
    heads: int | None = None
    head_dim: int | None = None
    window_size: int | None = None
    kv_lora_rank: int | None = None
    shape: tuple[int, ...] | None = None
    kernel_size: int | None = None
    channels: int | None = None

    def to_mlir_type(self) -> str:
        if self.kind == "kv_cache":
            parts = [
                f"mode = {self.mode or 'dense'}",
                f"heads = {self.heads}",
                f"head_dim = {self.head_dim}",
                f"dtype = {self.dtype}",
            ]
            if self.window_size is not None:
                parts.append(f"window_size = {self.window_size}")
            if self.kv_lora_rank is not None:
                parts.append(f"kv_lora_rank = {self.kv_lora_rank}")
            return f"!llm.kv_cache<{', '.join(parts)}>"
        if self.kind == "recurrent_state":
            dims = ", ".join(str(d) for d in (self.shape or ()))
            return (
                f"!llm.recurrent_state<mode = {self.mode or 'gdn'}, "
                f"shape = [{dims}], dtype = {self.dtype}>"
            )
        if self.kind == "conv_state":
            return (
                f"!llm.conv_state<kernel_size = {self.kernel_size}, "
                f"channels = {self.channels}, dtype = {self.dtype}>"
            )
        raise ValueError(f"Unsupported LLM state kind: {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "layer_index": self.layer_index,
            "kind": self.kind,
            "dtype": self.dtype,
        }
        if self.mode is not None:
            entry["mode"] = self.mode
        if self.heads is not None:
            entry["heads"] = self.heads
        if self.head_dim is not None:
            entry["head_dim"] = self.head_dim
        if self.window_size is not None:
            entry["window_size"] = self.window_size
        if self.kv_lora_rank is not None:
            entry["kv_lora_rank"] = self.kv_lora_rank
        if self.shape is not None:
            entry["shape"] = list(self.shape)
        if self.kernel_size is not None:
            entry["kernel_size"] = self.kernel_size
        if self.channels is not None:
            entry["channels"] = self.channels
        return entry


@dataclass(frozen=True)
class LayerSpec:
    """Structural metadata for one `llm.layer`."""

    index: int
    mixer: MixerKind = MixerKind.GQA
    ffn_kind: FFNKind = FFNKind.DENSE_MLP
    states: tuple[StateSpec, ...] = ()
    layer_group: str | None = None


@dataclass
class LLMExportConfig:
    """Top-level configuration for exporting Transformers models to `llm` + `torch` MLIR."""

    model_name: str = "llm_model"
    weights_index: str = "assets/weights_index.json"
    profiles: list[DynamicProfile] = field(default_factory=lambda: [DynamicProfile()])
    multi_token_decode: bool = False
    preserve_layer_regions: bool = True
    emit_optional_torch_fallback_regions: bool = True
    # Torch-MLIR output dialect for nested subgraphs ("torch" for L1 nested hybrid IR;
    # "linalg-on-tensors" / "stablehlo" only when eagerly lowering inner payloads).
    torch_mlir_output_type: str = "torch"
    externalize_weights: bool = True
    # Capture backend:
    # - "graph": InferGen-style whole-stage torch.export + FX BuildStep analysis (zero arch hardcoding)
    # - "module": legacy module-attribute traversal exporter
    capture_mode: str = "graph"
