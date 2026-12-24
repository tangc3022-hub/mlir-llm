"""High-level `LLMExporter` orchestrating Transformers decomposition and Torch-MLIR import."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .analysis.loop_reroll import generalize_static_fx_graph
from .config import LLMExportConfig, LayerSpec, StageRole
from .frontend.capture import (
    functionalize_local_mutations,
    lift_ast_recurrence_loops,
    size_oblivious_export_context,
)
from .frontend.torch_mlir_bridge import TorchMLIRImportOptions, TorchMLIRImporter
from .frontend.transformers_bridge import (
    build_weights_index,
    decompose_transformers_model,
    infer_state_table_from_config,
    mlir_dtype_from_str,
)
from .ir.builder import (
    LLMModelIRBuilder,
    LayerIRSubgraphs,
    StageIRArtifact,
    VisionBlockIRSubgraph,
    VisionEncoderIRPayload,
)
from .passes.fx_to_llm import FXToLLMDialectConverter
from .passes.interception import InterceptionPlan, default_interception_plan


def _make_qkv_wrapper(attn_module: Any) -> Any:
    import torch

    has_qk_norm = hasattr(attn_module, "q_norm") and hasattr(attn_module, "k_norm")
    head_dim = getattr(attn_module, "head_dim", None)

    class _QKVProj(torch.nn.Module):
        def __init__(self, attn: Any) -> None:
            super().__init__()
            self.q_proj = attn.q_proj
            self.k_proj = attn.k_proj
            self.v_proj = attn.v_proj
            if has_qk_norm:
                self.q_norm = attn.q_norm
                self.k_norm = attn.k_norm

        def forward(self, x: torch.Tensor):
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            if has_qk_norm:
                seq = x.shape[0]
                q = self.q_norm(q.view(seq, -1, head_dim)).view(seq, -1)
                k = self.k_norm(k.view(seq, -1, head_dim)).view(seq, -1)
            return q, k, v

    return _QKVProj(attn_module)


def _make_oproj_residual_wrapper(o_proj_module: Any) -> Any:
    import torch

    class _OProjResidual(torch.nn.Module):
        def __init__(self, o_proj: Any) -> None:
            super().__init__()
            self.o_proj = o_proj

        def forward(self, attn_out: torch.Tensor, residual: torch.Tensor):
            return residual + self.o_proj(attn_out)

    return _OProjResidual(o_proj_module)


def _make_mlp_residual_wrapper(mlp_module: Any) -> Any:
    import torch

    class _MLPResidual(torch.nn.Module):
        def __init__(self, mlp: Any) -> None:
            super().__init__()
            self.gate_proj = mlp.gate_proj
            self.up_proj = mlp.up_proj
            self.down_proj = mlp.down_proj
            self.act_fn = mlp.act_fn

        def forward(self, x: torch.Tensor, residual: torch.Tensor):
            return residual + self.down_proj(
                self.act_fn(self.gate_proj(x)) * self.up_proj(x)
            )

    return _MLPResidual(mlp_module)


def _make_multimodal_merge_wrapper(image_token_id: int) -> Any:
    import torch

    class _MultimodalTokenMerge(torch.nn.Module):
        def forward(
            self,
            input_ids: torch.Tensor,
            text_embeds: torch.Tensor,
            modality_embeds: torch.Tensor,
        ) -> torch.Tensor:
            mask = (input_ids == image_token_id).unsqueeze(-1).expand_as(text_embeds)
            return text_embeds.masked_scatter(mask, modality_embeds)

    return _MultimodalTokenMerge()


def _make_vision_block_wrapper(vis_block: Any, num_heads: int, head_dim: int) -> Any:
    import torch
    import torch.nn.functional as F

    class _VisionBlock(torch.nn.Module):
        def __init__(self, blk: Any) -> None:
            super().__init__()
            self.norm1 = blk.norm1
            self.attn = blk.attn
            self.norm2 = blk.norm2
            self.mlp = blk.mlp

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            seq = hidden_states.shape[0]
            h = self.norm1(hidden_states)
            qkv = self.attn.qkv(h).view(seq, 3, num_heads, head_dim)
            q = qkv[:, 0].transpose(0, 1).unsqueeze(0)
            k = qkv[:, 1].transpose(0, 1).unsqueeze(0)
            v = qkv[:, 2].transpose(0, 1).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(seq, num_heads * head_dim)
            hidden_states = hidden_states + self.attn.proj(attn_out)
            hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
            return hidden_states

    return _VisionBlock(vis_block)


def _resolve_lm_weight_prefix(weights_index: dict[str, Any]) -> str:
    keys = weights_index.get("weights", {})
    if "model.language_model.embed_tokens.weight" in keys:
        return "model.language_model"
    return "model"


def _resolve_mrope_spec(text_cfg: Any) -> tuple[int, tuple[int, ...] | None, bool]:
    rope_scaling = getattr(text_cfg, "rope_scaling", None) or getattr(
        text_cfg, "rope_parameters", None
    )
    if isinstance(rope_scaling, dict) and rope_scaling.get("mrope_section"):
        section = tuple(int(x) for x in rope_scaling["mrope_section"])
        interleaved = bool(rope_scaling.get("mrope_interleaved", False))
        return 3, section, interleaved
    if getattr(text_cfg, "use_mrope", False):
        return 3, (16, 24, 24), False
    return 1, None, False


def _export_with_reroll_fallback(
    wrapper: Any,
    args: tuple[Any, ...],
    *,
    dynamic_shapes: dict[str, Any],
    max_ctx: int,
    fallback_seq_len: int = 130,
    prefer_static_reroll: bool = False,
) -> tuple[Any, bool]:
    """Exports `wrapper` with dynamic sequence dim, falling back to Strategy-2 K=3 static
    capture + symbolic generalization when dynamic Python loops (e.g. GDN) block tracing.

    Returns `(exported_program, used_static_reroll)`.
    """
    import torch

    lifted_wrapper, _ = lift_ast_recurrence_loops(wrapper)
    if not prefer_static_reroll:
        try:
            with size_oblivious_export_context():
                ep = torch.export.export(
                    lifted_wrapper,
                    args,
                    dynamic_shapes=dynamic_shapes,
                    strict=False,
                )
            functionalize_local_mutations(ep)
            return ep, False
        except Exception:
            pass

    # Strategy 2: Capture at fixed small K=3 chunks (e.g. T=130 -> num_chunks=3, pad=62)
    # so Python `for` loops trace cleanly, then promote concrete seq dims back to SymInt.
    resized_args: list[Any] = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if arg.ndim == 2 and arg.dtype in (torch.int64, torch.int32):
                resized_args.append(
                    torch.arange(fallback_seq_len, device=arg.device, dtype=arg.dtype).unsqueeze(0)
                    if arg.max().item() > 0 or arg.shape[1] > 1
                    else torch.zeros((arg.shape[0], fallback_seq_len), device=arg.device, dtype=arg.dtype)
                )
            elif arg.ndim == 3 and arg.dtype in (torch.int64, torch.int32):
                p_1d = torch.arange(fallback_seq_len, device=arg.device, dtype=arg.dtype)
                resized_args.append(
                    p_1d.view(1, 1, fallback_seq_len).expand(arg.shape[0], arg.shape[1], fallback_seq_len).clone()
                )
            elif arg.ndim == 3 and arg.is_floating_point():
                resized_args.append(
                    torch.zeros((arg.shape[0], fallback_seq_len, arg.shape[2]), device=arg.device, dtype=arg.dtype)
                )
            else:
                resized_args.append(arg)
        else:
            resized_args.append(arg)

    with size_oblivious_export_context():
        ep_static = torch.export.export(wrapper, tuple(resized_args), strict=False)
    functionalize_local_mutations(ep_static)
    ep_gen = generalize_static_fx_graph(
        ep_static,
        trace_seq_len=fallback_seq_len,
        max_seq_len=max_ctx,
    )
    return ep_gen, True


@dataclass
class LLMExportResult:
    """Artifacts produced by `LLMExporter.export_for_generation`."""

    mlir_ir: str
    manifest: dict[str, Any]
    manifest_json: str
    weights_index: dict[str, Any]
    stages: list[StageIRArtifact]
    layers: list[LayerSpec]

    def save(self, output_dir: str | Path) -> tuple[Path, Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        mlir_path = out / f"{self.manifest['model_name']}.mlir"
        manifest_path = out / "llm_manifest.json"
        weights_index_rel = Path(self.manifest["weights_index"])
        weights_index_path = out / weights_index_rel
        weights_index_path.parent.mkdir(parents=True, exist_ok=True)

        mlir_path.write_text(self.mlir_ir, encoding="utf-8")
        manifest_path.write_text(self.manifest_json, encoding="utf-8")
        weights_index_path.write_text(
            json.dumps(self.weights_index, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return mlir_path, manifest_path, weights_index_path


class LLMExporter:
    """Exports a Hugging Face Transformers model (LLM or VLM) to nested `llm` + `torch` MLIR."""

    def __init__(
        self,
        config: LLMExportConfig | None = None,
        *,
        interception_plan: InterceptionPlan | None = None,
        torch_mlir_importer: TorchMLIRImporter | None = None,
    ) -> None:
        self.config = config or LLMExportConfig()
        self.interception_plan = interception_plan or default_interception_plan(
            emit_torch_fallback_regions=self.config.emit_optional_torch_fallback_regions
        )
        self.torch_mlir_importer = torch_mlir_importer or TorchMLIRImporter(
            TorchMLIRImportOptions(output_type=self.config.torch_mlir_output_type)
        )

    def _export_vision_encoder_stage(
        self,
        comp: Any,
        *,
        hf_config: Any,
    ) -> StageIRArtifact:
        import torch

        vis_mod = comp.module
        vis_cfg = getattr(hf_config, "vision_config", None) or getattr(vis_mod, "config", None)
        vis_hidden = int(getattr(vis_cfg, "hidden_size", 1024))
        out_hidden = int(getattr(vis_cfg, "out_hidden_size", vis_hidden))
        num_heads = int(getattr(vis_cfg, "num_heads", 16))
        head_dim = vis_hidden // num_heads
        merge_factor = int(getattr(vis_cfg, "spatial_merge_size", 2))
        in_channels = int(getattr(vis_cfg, "in_channels", 3))
        patch_size = int(getattr(vis_cfg, "patch_size", 16))
        temporal_patch = int(getattr(vis_cfg, "temporal_patch_size", 2))
        pixel_dim = in_channels * temporal_patch * patch_size * patch_size

        first_param = next(vis_mod.parameters())
        pt_dtype = first_param.dtype
        mlir_dtype = mlir_dtype_from_str(pt_dtype)

        pv = torch.zeros((16, pixel_dim), dtype=pt_dtype)
        n_patches = torch.export.Dim("num_patches", min=4, max=65536)
        pe_frag = self.torch_mlir_importer.import_stateless_module(
            vis_mod.patch_embed,
            (pv,),
            dynamic_shapes={"hidden_states": {0: n_patches}},
            func_name="vis_patch_embed",
            cache_key=("vis_patch_embed", pixel_dim, vis_hidden, str(pt_dtype)),
        )

        vh = torch.zeros((16, vis_hidden), dtype=pt_dtype)
        blocks: list[VisionBlockIRSubgraph] = []
        for idx, blk_mod in enumerate(vis_mod.blocks):
            blk_wrapper = _make_vision_block_wrapper(blk_mod, num_heads, head_dim)
            blk_key = (
                "vis_block",
                vis_hidden,
                num_heads,
                tuple(tuple(p.shape) for _, p in blk_wrapper.named_parameters()),
                str(pt_dtype),
            )
            blk_frag = self.torch_mlir_importer.import_stateless_module(
                blk_wrapper,
                (vh,),
                dynamic_shapes={"hidden_states": {0: n_patches}},
                func_name=f"vis_block_{idx}",
                cache_key=blk_key,
            )
            blocks.append(
                VisionBlockIRSubgraph(
                    index=idx,
                    block_fragment=blk_frag,
                    param_prefix=f"model.visual.blocks.{idx}",
                )
            )

        merge_unit = merge_factor * merge_factor
        merger_dim = torch.export.Dim("num_merged", min=1, max=16384)
        merger_frag = self.torch_mlir_importer.import_stateless_module(
            vis_mod.merger,
            (vh,),
            dynamic_shapes={"x": {0: merge_unit * merger_dim}},
            func_name="vis_merger",
            cache_key=("vis_merger", vis_hidden, out_hidden, merge_unit, str(pt_dtype)),
        )

        payload = VisionEncoderIRPayload(
            patch_embed_fragment=pe_frag,
            patch_embed_prefix="model.visual.patch_embed",
            blocks=blocks,
            merger_fragment=merger_frag,
            merger_prefix="model.visual.merger",
            pixel_input_dim=pixel_dim,
            vision_hidden_size=vis_hidden,
            out_hidden_size=out_hidden,
            grid_merge_factor=merge_factor,
            dtype=mlir_dtype,
        )
        return StageIRArtifact(
            name=comp.name,
            role=comp.role,
            modality=comp.modality or "image",
            grid_merge_factor=merge_factor,
            vision_payload=payload,
        )

    def _export_lm_head_stage(
        self,
        comp: Any,
        *,
        hf_config: Any,
        weights_index: dict[str, Any],
    ) -> StageIRArtifact:
        import torch

        text_cfg = getattr(hf_config, "text_config", hf_config)
        hidden_size = int(getattr(text_cfg, "hidden_size", 0))
        max_ctx = max(p.max_context_len for p in self.config.profiles)
        lm_head = comp.module
        pt_dtype = lm_head.weight.dtype
        mlir_dtype = mlir_dtype_from_str(pt_dtype)

        sample_h = torch.zeros((4, hidden_size), dtype=pt_dtype)
        seq_dim = torch.export.Dim("seq", min=1, max=max_ctx)
        lm_prefix = _resolve_lm_weight_prefix(weights_index)
        lm_head_key = (
            "lm_head.weight"
            if "lm_head.weight" in weights_index.get("weights", {})
            else f"{lm_prefix}.embed_tokens.weight"
        )
        lm_head_frag = self.torch_mlir_importer.import_stateless_module(
            lm_head,
            (sample_h,),
            dynamic_shapes={"input": {0: seq_dim}},
            func_name="lm_head",
            cache_key=("lm_head", tuple(lm_head.weight.shape), str(pt_dtype)),
        )
        return StageIRArtifact(
            name=comp.name,
            role=comp.role,
            lm_head_fragment=lm_head_frag,
            lm_head_weight_key=lm_head_key,
            hidden_dtype=mlir_dtype,
        )

    def _resolve_language_backbone_and_head(self, module: Any) -> tuple[Any, Any | None]:
        if hasattr(module, "layers"):
            return module, None
        inner = getattr(module, "model", module)
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model, getattr(module, "lm_head", None)
        if hasattr(inner, "layers"):
            return inner, getattr(module, "lm_head", None)
        return module, getattr(module, "lm_head", None)

    def _export_structured_causal_stage(
        self,
        comp: Any,
        *,
        layers: list[LayerSpec],
        hf_config: Any,
        weights_index: dict[str, Any],
        has_separate_lm_head: bool,
        has_modality_encoder: bool,
    ) -> StageIRArtifact:
        import torch

        text_cfg = getattr(hf_config, "text_config", hf_config)
        hidden_size = int(getattr(text_cfg, "hidden_size", 0))
        rms_eps = float(getattr(text_cfg, "rms_norm_eps", 1e-6))
        max_ctx = max(p.max_context_len for p in self.config.profiles)

        backbone, lm_head = self._resolve_language_backbone_and_head(comp.module)
        first_param = next(backbone.parameters())
        pt_dtype = first_param.dtype
        mlir_dtype = mlir_dtype_from_str(pt_dtype)
        lm_prefix = _resolve_lm_weight_prefix(weights_index)
        pos_dims, mrope_section, mrope_interleaved = _resolve_mrope_spec(text_cfg)

        sample_h = torch.zeros((4, hidden_size), dtype=pt_dtype)
        seq_dim = torch.export.Dim("seq", min=1, max=max_ctx)

        layer_subgraphs: list[LayerIRSubgraphs] = []
        for layer_spec, layer_mod in zip(layers, backbone.layers):
            idx = layer_spec.index
            attn_mod = layer_mod.self_attn
            mlp_mod = layer_mod.mlp

            qkv_wrapper = _make_qkv_wrapper(attn_mod)
            qkv_key = (
                "qkv",
                tuple(tuple(p.shape) for _, p in qkv_wrapper.named_parameters()),
                hasattr(attn_mod, "q_norm"),
                str(pt_dtype),
            )
            qkv_frag = self.torch_mlir_importer.import_stateless_module(
                qkv_wrapper,
                (sample_h,),
                dynamic_shapes={"x": {0: seq_dim}},
                func_name=f"layer{idx}_qkv",
                cache_key=qkv_key,
            )

            q_out_dim = attn_mod.q_proj.weight.shape[0]
            sample_q = torch.zeros((4, q_out_dim), dtype=pt_dtype)
            oproj_wrapper = _make_oproj_residual_wrapper(attn_mod.o_proj)
            oproj_key = (
                "oproj",
                tuple(tuple(p.shape) for _, p in oproj_wrapper.named_parameters()),
                str(pt_dtype),
            )
            oproj_frag = self.torch_mlir_importer.import_stateless_module(
                oproj_wrapper,
                (sample_q, sample_h),
                dynamic_shapes={"attn_out": {0: seq_dim}, "residual": {0: seq_dim}},
                func_name=f"layer{idx}_oproj",
                cache_key=oproj_key,
            )

            mlp_wrapper = _make_mlp_residual_wrapper(mlp_mod)
            mlp_key = (
                "mlp",
                tuple(tuple(p.shape) for _, p in mlp_wrapper.named_parameters()),
                type(mlp_mod.act_fn).__name__,
                str(pt_dtype),
            )
            mlp_frag = self.torch_mlir_importer.import_stateless_module(
                mlp_wrapper,
                (sample_h, sample_h),
                dynamic_shapes={"x": {0: seq_dim}, "residual": {0: seq_dim}},
                func_name=f"layer{idx}_mlp",
                cache_key=mlp_key,
            )

            layer_subgraphs.append(
                LayerIRSubgraphs(
                    layer_spec=layer_spec,
                    qkv_fragment=qkv_frag,
                    qkv_param_prefix=f"{lm_prefix}.layers.{idx}.self_attn",
                    o_proj_fragment=oproj_frag,
                    o_proj_param_prefix=f"{lm_prefix}.layers.{idx}.self_attn",
                    mlp_fragment=mlp_frag,
                    mlp_param_prefix=f"{lm_prefix}.layers.{idx}.mlp",
                    input_norm_key=f"{lm_prefix}.layers.{idx}.input_layernorm.weight",
                    post_attn_norm_key=f"{lm_prefix}.layers.{idx}.post_attention_layernorm.weight",
                    rms_norm_eps=rms_eps,
                )
            )

        accepts_modality = comp.role == StageRole.PREFILL and has_modality_encoder
        mm_merge_frag = None
        if accepts_modality:
            image_token_id = int(getattr(hf_config, "image_token_id", 151655))
            mm_wrapper = _make_multimodal_merge_wrapper(image_token_id)
            sample_ids = torch.zeros((4,), dtype=torch.int64)
            mm_seq = torch.export.Dim("mm_tokens", min=1, max=max_ctx)
            sample_mm = torch.zeros((2, hidden_size), dtype=pt_dtype)
            mm_merge_frag = self.torch_mlir_importer.import_stateless_module(
                mm_wrapper,
                (sample_ids, sample_h, sample_mm),
                dynamic_shapes={
                    "input_ids": {0: seq_dim},
                    "text_embeds": {0: seq_dim},
                    "modality_embeds": {0: mm_seq},
                },
                func_name="multimodal_token_merge",
                cache_key=("mm_merge", image_token_id, hidden_size, str(pt_dtype)),
            )

        outputs_hidden = (
            comp.role == StageRole.PREFILL and (has_separate_lm_head or lm_head is None)
        )
        lm_head_frag = None
        lm_head_key = (
            "lm_head.weight"
            if "lm_head.weight" in weights_index.get("weights", {})
            else f"{lm_prefix}.embed_tokens.weight"
        )
        if not outputs_hidden and lm_head is not None:
            lm_head_frag = self.torch_mlir_importer.import_stateless_module(
                lm_head,
                (sample_h,),
                dynamic_shapes={"input": {0: seq_dim}},
                func_name=f"{comp.name}_lm_head",
                cache_key=("lm_head", tuple(lm_head.weight.shape), str(pt_dtype)),
            )

        return StageIRArtifact(
            name=comp.name,
            role=comp.role,
            modality=comp.modality,
            layer_subgraphs=layer_subgraphs,
            lm_head_fragment=lm_head_frag,
            lm_head_weight_key=lm_head_key,
            embed_weight_key=f"{lm_prefix}.embed_tokens.weight",
            final_norm_key=f"{lm_prefix}.norm.weight",
            final_norm_eps=rms_eps,
            hidden_dtype=mlir_dtype,
            position_dims=pos_dims,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            accepts_modality_embeds=accepts_modality,
            modality_merge_fragment=mm_merge_frag,
            outputs_hidden_states=outputs_hidden,
        )

    def export_pytorch_module(
        self,
        module: Any,
        example_args: tuple[Any, ...],
        *,
        dynamic_shapes: Any = None,
        time_axis: int = 1,
        vocab_size: int = 0,
        hidden_size: int = 0,
        model_path: str | Path | None = None,
        strip_param_prefix: str = "",
    ) -> LLMExportResult:
        """Exports any cache-free PyTorch `nn.Module` via InferGen-style FX analysis + Torch-MLIR."""
        import torch

        lifted_mod, _ = lift_ast_recurrence_loops(module)
        max_ctx = max(p.max_context_len for p in self.config.profiles)
        ep, _ = _export_with_reroll_fallback(
            lifted_mod,
            example_args,
            dynamic_shapes=dynamic_shapes,
            max_ctx=max_ctx,
        )
        converter = FXToLLMDialectConverter(self.config)
        synthesized = converter.convert(
            ep,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            time_axis=time_axis,
            strip_param_prefix=strip_param_prefix,
        )
        weights_index = build_weights_index(module, model_path=model_path)
        manifest_json = (
            json.dumps(synthesized.manifest, indent=2, ensure_ascii=False) + "\n"
        )
        return LLMExportResult(
            mlir_ir=synthesized.mlir_ir,
            manifest=synthesized.manifest,
            manifest_json=manifest_json,
            weights_index=weights_index,
            stages=[],
            layers=[],
        )

    def _export_multimodal_graph_driven(
        self,
        components: list[Any],
        *,
        hf_config: Any,
        model: Any,
        model_path: str | Path | None,
    ) -> LLMExportResult:
        """Graph-driven InferGen export for multimodal VLMs (e.g. Qwen3-VL) reusing `decompose_for_generation`."""
        import torch

        text_cfg = getattr(hf_config, "text_config", hf_config)
        vocab_size = int(getattr(text_cfg, "vocab_size", 0))
        hidden_size = int(getattr(text_cfg, "hidden_size", 0))
        max_ctx = max(p.max_context_len for p in self.config.profiles)
        weights_index = build_weights_index(model, model_path=model_path)
        lm_prefix = _resolve_lm_weight_prefix(weights_index)
        converter = FXToLLMDialectConverter(self.config)
        helper_builder = LLMModelIRBuilder(
            self.config, vocab_size=vocab_size, hidden_size=hidden_size, layers=[]
        )

        by_role: dict[StageRole, list[Any]] = {}
        for c in components:
            by_role.setdefault(c.role, []).append(c)

        lm_comp = by_role[StageRole.PREFILL][0]
        lm_head_comp = by_role.get(StageRole.LM_HEAD, [None])[0]
        decode_comp = by_role.get(StageRole.DECODE, [None])[0]
        vis_comps = by_role.get(StageRole.MODALITY_ENCODER, [])

        stages_mlir: list[str] = []
        stages_meta: list[dict[str, Any]] = []
        prefill_pipeline: list[str] = []
        decode_pipeline: list[str] = []

        # 1. Modality encoders (fallback to structured torch-mlir ViT when data-dependent tolist() occurs)
        for vcomp in vis_comps:
            stage_art = self._export_vision_encoder_stage(vcomp, hf_config=hf_config)
            vis_lines = helper_builder._emit_vision_encoder_stage(stage_art)
            stages_mlir.append("\n".join(vis_lines))
            stages_meta.append(
                {
                    "name": stage_art.name,
                    "role": stage_art.role.value,
                    "modality": stage_art.modality,
                    "grid_merge_factor": stage_art.grid_merge_factor,
                    "inputs": stage_art.inputs,
                    "outputs": stage_art.outputs,
                }
            )
            prefill_pipeline.append(stage_art.name)

        # 2. Language model prefill stage (100% graph-driven FX analysis via InferGen BuildStep)
        lm_in = lm_comp.sample_inputs
        seq_dim = torch.export.Dim("seq", min=2, max=max_ctx)

        class _PureLM(torch.nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, inputs_embeds: torch.Tensor, position_ids: torch.Tensor):
                out = self.m(
                    inputs_embeds=inputs_embeds,
                    position_ids=position_ids,
                    use_cache=False,
                )
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        pos = lm_in["position_ids"]
        emb = lm_in["inputs_embeds"]
        pos_seq_axis = pos.ndim - 1
        ep_lm, used_reroll = _export_with_reroll_fallback(
            _PureLM(lm_comp.module),
            (emb, pos),
            dynamic_shapes={"inputs_embeds": {1: seq_dim}, "position_ids": {pos_seq_axis: seq_dim}},
            max_ctx=max_ctx,
        )
        lm_mlir, lm_meta, lm_analysis = converter.convert_stage(
            ep_lm,
            stage_name=lm_comp.name,
            stage_role="prefill",
            output_port="hidden_states" if lm_head_comp is not None else "logits",
            time_axis=1,
            strip_param_prefix="m.",
            add_param_prefix=f"{lm_prefix}.",
        )
        stages_mlir.append(lm_mlir)
        stages_meta.append(lm_meta)
        prefill_pipeline.append(lm_comp.name)

        # 3. Standalone lm_head stage (if separated by decompose_for_generation)
        if lm_head_comp is not None:
            head_art = self._export_lm_head_stage(
                lm_head_comp, hf_config=hf_config, weights_index=weights_index
            )
            head_lines = helper_builder._emit_lm_head_stage(head_art)
            stages_mlir.append("\n".join(head_lines))
            stages_meta.append(
                {
                    "name": head_art.name,
                    "role": head_art.role.value,
                    "inputs": head_art.inputs,
                    "outputs": head_art.outputs,
                }
            )
            prefill_pipeline.append(head_art.name)

        # 4. Autoregressive decode stage (100% graph-driven FX analysis: embed + LM + lm_head)
        if decode_comp is not None:
            lm_backbone = lm_comp.module
            head_mod = lm_head_comp.module if lm_head_comp is not None else getattr(model, "lm_head", None)

            class _PureDecodeLM(torch.nn.Module):
                def __init__(self, m: Any, head: Any) -> None:
                    super().__init__()
                    self.m = m
                    self.head = head

                def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor):
                    out = self.m(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        use_cache=False,
                    )
                    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                    return self.head(h) if self.head is not None else h

            sample_ids = torch.zeros((1, emb.shape[1]), dtype=torch.long, device=emb.device)
            ep_dec, _ = _export_with_reroll_fallback(
                _PureDecodeLM(lm_backbone, head_mod),
                (sample_ids, pos),
                dynamic_shapes={"input_ids": {1: seq_dim}, "position_ids": {pos_seq_axis: seq_dim}},
                max_ctx=max_ctx,
                prefer_static_reroll=used_reroll,
            )
            head_key_override = {
                f"{lm_prefix}.head.weight": (
                    "lm_head.weight"
                    if "lm_head.weight" in weights_index.get("weights", {})
                    else f"{lm_prefix}.embed_tokens.weight"
                )
            }
            dec_mlir, dec_meta, _ = converter.convert_stage(
                ep_dec,
                stage_name=decode_comp.name,
                stage_role="decode",
                output_port="logits" if head_mod is not None else "hidden_states",
                time_axis=1,
                strip_param_prefix="m.",
                add_param_prefix=f"{lm_prefix}.",
                param_key_overrides=head_key_override,
            )
            stages_mlir.append(dec_mlir)
            stages_meta.append(dec_meta)
            decode_pipeline.append(decode_comp.name)

        profiles_str = ", ".join(p.to_mlir_attr() for p in self.config.profiles)
        prefill_syms = ", ".join(f"@{s}" for s in prefill_pipeline)
        decode_syms = ", ".join(f"@{s}" for s in decode_pipeline)
        model_lines = [
            f"llm.model @{self.config.model_name} <{{",
            f"  vocab_size = {vocab_size} : i64,",
            f"  hidden_size = {hidden_size} : i64,",
            f'  weights_index = "{self.config.weights_index}",',
            f"  profiles = [{profiles_str}]",
            "}> {",
            f"  llm.pipeline prefill = [{prefill_syms}] decode = [{decode_syms}]",
            "",
            "\n\n".join(stages_mlir),
            "}",
        ]
        mlir_ir = "\n".join(model_lines) + "\n"

        manifest: dict[str, Any] = {
            "spec_version": "0.4",
            "model_name": self.config.model_name,
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "weights_index": self.config.weights_index,
            "profiles": [p.to_dict() for p in self.config.profiles],
            "pipeline": {
                "prefill_stages": prefill_pipeline,
                "decode_stages": decode_pipeline,
            },
            "stages": stages_meta,
            "state_table": [c.state_spec.to_dict() for c in lm_analysis.state_contracts],
            "state_contracts": {
                "joint_recoverability": lm_analysis.joint_recoverability,
                "infergen_recoverability": lm_analysis.infergen_recoverability,
                "truncatable": lm_analysis.truncatable,
                "states": [c.to_dict() for c in lm_analysis.state_contracts],
            },
            "certifications": lm_analysis.certifications,
        }
        manifest_json = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        return LLMExportResult(
            mlir_ir=mlir_ir,
            manifest=manifest,
            manifest_json=manifest_json,
            weights_index=weights_index,
            stages=[],
            layers=[],
        )

    def _export_transformers_graph_driven(
        self,
        prefill_comp: Any,
        *,
        hf_config: Any,
        model: Any,
        model_path: str | Path | None,
    ) -> LLMExportResult:
        """Reuses `decompose_for_generation` prefill inputs with `use_cache=False` for InferGen FX synthesis."""
        import torch

        submod = prefill_comp.module
        subin = prefill_comp.sample_inputs
        text_cfg = getattr(hf_config, "text_config", hf_config)
        vocab_size = int(getattr(text_cfg, "vocab_size", 0))
        hidden_size = int(getattr(text_cfg, "hidden_size", 0))
        max_ctx = max(p.max_context_len for p in self.config.profiles)

        input_ids = subin["input_ids"]
        position_ids = subin.get("position_ids")

        class _PureForwardWrapper(torch.nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor):
                out = self.m(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    use_cache=False,
                    return_dict=False,
                )
                return out[0] if isinstance(out, (tuple, list)) else out

        if position_ids is None:
            position_ids = torch.arange(
                input_ids.shape[1], device=input_ids.device, dtype=torch.long
            ).unsqueeze(0)

        wrapper = _PureForwardWrapper(submod)
        seq_dim = torch.export.Dim("seq", min=2, max=max_ctx)
        ep, _ = _export_with_reroll_fallback(
            wrapper,
            (input_ids, position_ids),
            dynamic_shapes={"input_ids": {1: seq_dim}, "position_ids": {1: seq_dim}},
            max_ctx=max_ctx,
        )
        converter = FXToLLMDialectConverter(self.config)
        synthesized = converter.convert(
            ep,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            time_axis=1,
            strip_param_prefix="m.",
        )
        weights_index = build_weights_index(model, model_path=model_path)
        manifest_json = (
            json.dumps(synthesized.manifest, indent=2, ensure_ascii=False) + "\n"
        )
        return LLMExportResult(
            mlir_ir=synthesized.mlir_ir,
            manifest=synthesized.manifest,
            manifest_json=manifest_json,
            weights_index=weights_index,
            stages=[],
            layers=[],
        )

    def export_for_generation(
        self,
        model: Any,
        sample_inputs: dict[str, Any],
        *,
        generation_config: Any = None,
        model_path: str | Path | None = None,
    ) -> LLMExportResult:
        """Runs the end-to-end Transformers -> Torch-MLIR -> LLM Dialect export."""
        hf_config = getattr(model, "config", None)
        text_cfg = getattr(hf_config, "text_config", hf_config)
        vocab_size = int(getattr(text_cfg, "vocab_size", 0))
        hidden_size = int(getattr(text_cfg, "hidden_size", 0))
        first_param = next(model.parameters(), None)
        resolved_dtype = (
            mlir_dtype_from_str(first_param.dtype) if first_param is not None else "bf16"
        )
        layers = (
            infer_state_table_from_config(hf_config, dtype=resolved_dtype)
            if hf_config is not None
            else []
        )
        weights_index = build_weights_index(model, model_path=model_path)

        components = decompose_transformers_model(
            model,
            sample_inputs,
            generation_config=generation_config,
            multi_token_decode=self.config.multi_token_decode,
        )

        has_separate_lm_head = any(c.role == StageRole.LM_HEAD for c in components)
        has_modality_encoder = any(
            c.role == StageRole.MODALITY_ENCODER for c in components
        )

        # Graph-driven InferGen path (zero arch hardcoding)
        if self.config.capture_mode == "graph":
            if not has_modality_encoder and not has_separate_lm_head:
                prefill_comp = next(
                    (c for c in components if c.role == StageRole.PREFILL), None
                )
                if prefill_comp is not None and "input_ids" in prefill_comp.sample_inputs:
                    return self._export_transformers_graph_driven(
                        prefill_comp,
                        hf_config=hf_config,
                        model=model,
                        model_path=model_path,
                    )
            else:
                return self._export_multimodal_graph_driven(
                    components,
                    hf_config=hf_config,
                    model=model,
                    model_path=model_path,
                )

        builder = LLMModelIRBuilder(
            self.config,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            layers=layers,
        )

        for comp in components:
            if (
                comp.role == StageRole.MODALITY_ENCODER
                and hasattr(comp.module, "blocks")
                and hasattr(comp.module, "patch_embed")
                and hasattr(comp.module, "merger")
            ):
                stage_artifact = self._export_vision_encoder_stage(
                    comp, hf_config=hf_config
                )
            elif comp.role == StageRole.LM_HEAD:
                stage_artifact = self._export_lm_head_stage(
                    comp, hf_config=hf_config, weights_index=weights_index
                )
            elif self.config.preserve_layer_regions and comp.role in (
                StageRole.PREFILL,
                StageRole.DECODE,
            ):
                stage_artifact = self._export_structured_causal_stage(
                    comp,
                    layers=layers,
                    hf_config=hf_config,
                    weights_index=weights_index,
                    has_separate_lm_head=has_separate_lm_head,
                    has_modality_encoder=has_modality_encoder,
                )
            else:
                torch_ir = self.torch_mlir_importer.export_and_import_module(
                    comp.module,
                    kwargs=comp.sample_inputs,
                    func_name=comp.name,
                )
                stage_artifact = StageIRArtifact(
                    name=comp.name,
                    role=comp.role,
                    modality=comp.modality,
                    torch_mlir_ir=torch_ir,
                )
            builder.add_stage(stage_artifact)

        mlir_ir = builder.build_mlir()
        manifest = builder.build_manifest()
        manifest_json = builder.build_manifest_json()

        return LLMExportResult(
            mlir_ir=mlir_ir,
            manifest=manifest,
            manifest_json=manifest_json,
            weights_index=weights_index,
            stages=builder.stages,
            layers=layers,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mlir-llm-export",
        description="Export a Hugging Face Transformers model (LLM or VLM) to nested `llm` + `torch` MLIR.",
    )
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override the MLIR symbol name for llm.model",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write MLIR, llm_manifest.json, and assets/weights_index.json",
    )
    parser.add_argument("--prompt", default="Hello MLIR-LLM", help="Sample prompt for tracing")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Model precision for tracing",
    )
    parser.add_argument(
        "--capture-mode",
        default="graph",
        choices=["graph", "module"],
        help="Graph capture strategy: 'graph' (InferGen-style FX analysis) or 'module' (legacy)",
    )
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoConfig

    pt_dtype = getattr(torch, args.dtype)
    hf_config = AutoConfig.from_pretrained(args.model)
    is_vlm = hasattr(hf_config, "vision_config") and hf_config.vision_config is not None

    if is_vlm:
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model)
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=pt_dtype, use_kernels=False
        )
        model.eval()
        image = Image.new("RGB", (64, 64), color=(128, 128, 128))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": args.prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        sample_inputs = dict(processor(text=[text], images=[image], return_tensors="pt"))
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=pt_dtype, use_kernels=False
        )
        model.eval()
        sample_inputs = dict(tokenizer(args.prompt, return_tensors="pt"))

    raw_name = args.model_name or Path(args.model).name
    sanitized_name = raw_name.lower().replace("-", "_").replace(".", "_")
    exporter = LLMExporter(
        LLMExportConfig(model_name=sanitized_name, capture_mode=args.capture_mode)
    )
    result = exporter.export_for_generation(
        model, sample_inputs, model_path=args.model
    )
    mlir_path, manifest_path, weights_path = result.save(args.output_dir)
    print(f"Exported MLIR:          {mlir_path}")
    print(f"Exported Manifest:      {manifest_path}")
    print(f"Exported Weights Index: {weights_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
