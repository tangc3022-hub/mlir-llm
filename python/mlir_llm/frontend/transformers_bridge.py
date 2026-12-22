"""Bridge to Hugging Face Transformers native `decompose_for_generation` API.

Strictly aligns stage boundaries with `transformers.exporters.utils.decompose_for_generation`
(Transformers v5+):
  - Text-only models: `prefill`, `decode`
  - Multimodal models: `<modality>_encoder` (1..N), optional `multi_modal_projector` /
    `connector`, `language_model` (role=`prefill`), `lm_head`, `decode`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import FFNKind, LayerSpec, MixerKind, StageRole, StateSpec

_PROJECTOR_NAMES = {
    "multi_modal_projector",
    "projector",
    "connector",
    "embed_vision",
    "embed_audio",
}

_TORCH_DTYPE_TO_MLIR = {
    "torch.bfloat16": "bf16",
    "bfloat16": "bf16",
    "BF16": "bf16",
    "torch.float16": "f16",
    "float16": "f16",
    "F16": "f16",
    "torch.float32": "f32",
    "float32": "f32",
    "F32": "f32",
    "torch.int64": "si64",
    "int64": "si64",
    "I64": "si64",
    "torch.int32": "si32",
    "int32": "si32",
    "I32": "si32",
}


def mlir_dtype_from_str(dtype_obj: Any, default: str = "bf16") -> str:
    return _TORCH_DTYPE_TO_MLIR.get(str(dtype_obj), default)


@dataclass
class StageComponent:
    """One decomposed stage returned by Transformers `decompose_for_generation`."""

    name: str
    role: StageRole
    module: Any
    sample_inputs: dict[str, Any]
    modality: str | None = None


def infer_stage_role(component_name: str) -> tuple[StageRole, str | None]:
    """Maps a Transformers `decompose_for_generation` component key to `#llm.role`."""
    if component_name in ("prefill", "language_model"):
        return StageRole.PREFILL, None
    if component_name == "decode":
        return StageRole.DECODE, None
    if component_name == "lm_head":
        return StageRole.LM_HEAD, None
    if component_name in _PROJECTOR_NAMES or component_name.endswith("_projector"):
        return StageRole.PROJECTOR, None
    if component_name.endswith("_encoder"):
        modality = component_name.removesuffix("_encoder")
        return StageRole.MODALITY_ENCODER, modality
    raise ValueError(
        f"Unrecognized Transformers generation component name: {component_name!r}"
    )


def decompose_transformers_model(
    model: Any,
    sample_inputs: dict[str, Any],
    *,
    generation_config: Any = None,
    multi_token_decode: bool = False,
) -> list[StageComponent]:
    """Calls `transformers.exporters.utils.decompose_for_generation` and wraps stages."""
    try:
        from transformers.exporters.utils import decompose_for_generation
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face Transformers >= 5.x with `transformers.exporters.utils."
            "decompose_for_generation` is required to decompose models."
        ) from exc

    raw_components = decompose_for_generation(
        model,
        sample_inputs,
        generation_config=generation_config,
        multi_token_decode=multi_token_decode,
    )

    # Some VLMs (e.g. Qwen3-VL) run the vision tower during generate() prefill
    # preparation before the captured top-level forward(), so decompose_multimodal
    # may omit `<modality>_encoder` even when pixel_values/audio_features were supplied.
    # Recover any present modal encoder via Transformers' canonical accessor so the
    # exported llm.model always has a complete end-to-end multimodal pipeline.
    if "language_model" in raw_components:
        from transformers.exporters.utils import _find_multimodal_submodules

        discovered = _find_multimodal_submodules(model)
        recovered: dict[str, tuple[Any, dict[str, Any]]] = {}
        for mod_name, input_keys in (
            ("image_encoder", ("pixel_values", "image_grid_thw")),
            ("audio_encoder", ("input_features", "audio_features")),
        ):
            if mod_name in discovered and mod_name not in raw_components:
                if any(k in sample_inputs for k in input_keys):
                    enc_inputs = {
                        k: sample_inputs[k] for k in input_keys if k in sample_inputs
                    }
                    recovered[mod_name] = (discovered[mod_name], enc_inputs)
        if recovered:
            raw_components = {**recovered, **raw_components}

    stages: list[StageComponent] = []
    for name, (submodel, subinputs) in raw_components.items():
        role, modality = infer_stage_role(name)
        stages.append(
            StageComponent(
                name=name,
                role=role,
                module=submodel,
                sample_inputs=dict(subinputs),
                modality=modality,
            )
        )
    return stages


def infer_state_table_from_config(
    hf_config: Any,
    *,
    dtype: str | None = None,
) -> list[LayerSpec]:
    """Derives the per-layer heterogeneous `LayerSpec` + `StateSpec` list from a HF config.

    Handles dense attention, GQA, sliding-window, MLA, MoE, and hybrid linear-attention
    configs (via `layer_types` if present on `hf_config` or `hf_config.text_config`).
    """
    text_cfg = getattr(hf_config, "text_config", hf_config)
    resolved_dtype = dtype or mlir_dtype_from_str(
        getattr(text_cfg, "dtype", None) or getattr(text_cfg, "torch_dtype", "bf16")
    )
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0))
    num_heads = int(getattr(text_cfg, "num_attention_heads", 1))
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", num_heads))
    hidden_size = int(getattr(text_cfg, "hidden_size", 0))
    head_dim = int(getattr(text_cfg, "head_dim", hidden_size // max(num_heads, 1)))
    sliding_window = getattr(text_cfg, "sliding_window", None)
    use_sliding_window = getattr(text_cfg, "use_sliding_window", None)
    sliding_window_active = (
        bool(use_sliding_window)
        if use_sliding_window is not None
        else (sliding_window is not None)
    )
    kv_lora_rank = getattr(text_cfg, "kv_lora_rank", None)
    layer_types = getattr(text_cfg, "layer_types", None)

    num_experts = getattr(text_cfg, "num_experts", None) or getattr(
        text_cfg, "num_local_experts", None
    )
    has_shared_expert = bool(
        getattr(text_cfg, "shared_expert_intermediate_size", None)
        or getattr(text_cfg, "n_shared_experts", None)
    )
    default_ffn = (
        FFNKind.SHARED_PLUS_ROUTED_MOE
        if (num_experts and has_shared_expert)
        else (FFNKind.ROUTED_MOE if num_experts else FFNKind.DENSE_MLP)
    )

    layers: list[LayerSpec] = []
    for idx in range(num_layers):
        ltype = layer_types[idx] if (layer_types and idx < len(layer_types)) else None
        if ltype in ("linear_attention", "gdn", "gated_delta_net"):
            linear_heads = int(
                getattr(text_cfg, "linear_num_value_heads", num_kv_heads)
            )
            linear_k_dim = int(getattr(text_cfg, "linear_key_head_dim", head_dim))
            linear_v_dim = int(getattr(text_cfg, "linear_value_head_dim", head_dim))
            conv_kernel = int(getattr(text_cfg, "linear_conv_kernel_dim", 4))
            states = (
                StateSpec(
                    layer_index=idx,
                    kind="recurrent_state",
                    mode="gdn",
                    shape=(linear_heads, linear_k_dim, linear_v_dim),
                    dtype="f32",
                ),
                StateSpec(
                    layer_index=idx,
                    kind="conv_state",
                    kernel_size=conv_kernel,
                    channels=hidden_size,
                    dtype=resolved_dtype,
                ),
            )
            layers.append(
                LayerSpec(index=idx, mixer=MixerKind.GDN, ffn_kind=default_ffn, states=states)
            )
        elif ltype == "sliding_attention" or (ltype is None and sliding_window_active):
            states = (
                StateSpec(
                    layer_index=idx,
                    kind="kv_cache",
                    mode="sliding_window",
                    heads=num_kv_heads,
                    head_dim=head_dim,
                    dtype=resolved_dtype,
                    window_size=int(sliding_window) if sliding_window else None,
                ),
            )
            layers.append(
                LayerSpec(
                    index=idx,
                    mixer=MixerKind.SLIDING_WINDOW,
                    ffn_kind=default_ffn,
                    states=states,
                )
            )
        elif kv_lora_rank is not None:
            states = (
                StateSpec(
                    layer_index=idx,
                    kind="kv_cache",
                    mode="mla",
                    heads=num_kv_heads,
                    head_dim=head_dim,
                    dtype=resolved_dtype,
                    kv_lora_rank=int(kv_lora_rank),
                ),
            )
            layers.append(
                LayerSpec(index=idx, mixer=MixerKind.MLA, ffn_kind=default_ffn, states=states)
            )
        else:
            mixer = MixerKind.GQA if num_kv_heads != num_heads else MixerKind.DENSE_ATTN
            states = (
                StateSpec(
                    layer_index=idx,
                    kind="kv_cache",
                    mode="dense",
                    heads=num_kv_heads,
                    head_dim=head_dim,
                    dtype=resolved_dtype,
                ),
            )
            layers.append(
                LayerSpec(index=idx, mixer=mixer, ffn_kind=default_ffn, states=states)
            )
    return layers


def build_weights_index(
    model: Any,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Builds a zero-copy Safetensors external weight index (`weights_index.json`)."""
    weights: dict[str, dict[str, Any]] = {}
    shards: list[str] = []

    if model_path is not None:
        base = Path(model_path)
        if base.is_dir():
            st_files = sorted(base.glob("*.safetensors"))
            if st_files:
                from safetensors import safe_open

                for st_file in st_files:
                    shards.append(str(st_file))
                    with safe_open(str(st_file), framework="pt", device="cpu") as f:
                        for key in f.keys():
                            sl = f.get_slice(key)
                            weights[key] = {
                                "shard": str(st_file),
                                "shape": list(sl.get_shape()),
                                "dtype": mlir_dtype_from_str(sl.get_dtype()),
                            }

    if model is not None:
        if not weights:
            for name, param in model.named_parameters():
                weights[name] = {
                    "shard": "in_memory",
                    "shape": list(param.shape),
                    "dtype": mlir_dtype_from_str(param.dtype),
                }
        # Also record non-persistent buffers (e.g. rotary_emb.inv_freq) and tied aliases
        for name, buf in model.named_buffers():
            if name not in weights:
                entry: dict[str, Any] = {
                    "shard": "computed_buffer",
                    "shape": list(buf.shape),
                    "dtype": mlir_dtype_from_str(buf.dtype),
                }
                if buf.numel() <= 4096:
                    entry["inline_data"] = buf.detach().cpu().float().tolist()
                weights[name] = entry
        if "lm_head.weight" not in weights:
            for alias in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
                if alias in weights:
                    weights["lm_head.weight"] = {**weights[alias], "tied_to": alias}
                    break

    return {
        "format": "safetensors",
        "source_dir": str(model_path) if model_path is not None else "",
        "shards": shards,
        "weights": weights,
    }
