"""Assembles valid nested `llm` + `torch` Dialect MLIR modules and `llm_manifest.json`."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..config import LLMExportConfig, LayerSpec, StageRole
from ..frontend.torch_mlir_bridge import (
    StatelessTorchMLIRFragment,
    inline_torch_fragment,
)

_VTENSOR_RE = re.compile(r"!torch\.vtensor<\[([^\]]*)\],([^>]+)>")


def _format_mlir_f64(val: float) -> str:
    """Formats a Python float with a decimal point required by MLIR float literals."""
    return f"{val:.6e}"


def vtensor_to_weight_type(vtensor_type: str) -> str:
    """Converts `!torch.vtensor<[D0,D1],bf16>` to `!llm.weight<[D0, D1], bf16>`."""
    m = _VTENSOR_RE.match(vtensor_type.strip())
    if not m:
        raise ValueError(f"Expected !torch.vtensor<...>, got {vtensor_type!r}")
    dims = ", ".join(d.strip() for d in m.group(1).split(",") if d.strip())
    dtype = m.group(2).strip()
    return f"!llm.weight<[{dims}], {dtype}>"


@dataclass
class LayerIRSubgraphs:
    """Torch-MLIR imported subgraphs for one Transformer/Hybrid language layer."""

    layer_spec: LayerSpec
    qkv_fragment: StatelessTorchMLIRFragment
    qkv_param_prefix: str
    o_proj_fragment: StatelessTorchMLIRFragment
    o_proj_param_prefix: str
    mlp_fragment: StatelessTorchMLIRFragment
    mlp_param_prefix: str
    input_norm_key: str
    post_attn_norm_key: str
    rms_norm_eps: float = 1e-6


@dataclass
class VisionBlockIRSubgraph:
    """Torch-MLIR imported subgraph for one Vision Transformer block."""

    index: int
    block_fragment: StatelessTorchMLIRFragment
    param_prefix: str


@dataclass
class VisionEncoderIRPayload:
    """Structured modality_encoder payload (patch_embed + ViT layers + merger)."""

    patch_embed_fragment: StatelessTorchMLIRFragment
    patch_embed_prefix: str
    blocks: list[VisionBlockIRSubgraph]
    merger_fragment: StatelessTorchMLIRFragment
    merger_prefix: str
    pixel_input_dim: int
    vision_hidden_size: int
    out_hidden_size: int
    grid_merge_factor: int = 2
    dtype: str = "bf16"


@dataclass
class StageIRArtifact:
    """One `llm.stage` with structured nested `llm` + `torch` IR."""

    name: str
    role: StageRole
    torch_mlir_ir: str = ""
    modality: str | None = None
    grid_merge_factor: int | None = None
    inputs: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    # Structured CausalLM / language_model stage payload
    layer_subgraphs: list[LayerIRSubgraphs] = field(default_factory=list)
    lm_head_fragment: StatelessTorchMLIRFragment | None = None
    lm_head_weight_key: str = "lm_head.weight"
    embed_weight_key: str = "model.embed_tokens.weight"
    final_norm_key: str = "model.norm.weight"
    final_norm_eps: float = 1e-6
    hidden_dtype: str = "bf16"
    position_dims: int = 1
    mrope_section: tuple[int, ...] | None = None
    mrope_interleaved: bool = False
    accepts_modality_embeds: bool = False
    modality_merge_fragment: StatelessTorchMLIRFragment | None = None
    outputs_hidden_states: bool = False
    # Structured modality_encoder payload
    vision_payload: VisionEncoderIRPayload | None = None


class LLMModelIRBuilder:
    """Constructs valid `llm.model` MLIR (parseable by `mlir-llm-opt`) & `llm_manifest.json`."""

    def __init__(
        self,
        config: LLMExportConfig,
        *,
        vocab_size: int,
        hidden_size: int,
        layers: list[LayerSpec],
    ) -> None:
        self.config = config
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.layers = layers
        self.stages: list[StageIRArtifact] = []

    def add_stage(self, stage: StageIRArtifact) -> None:
        self.stages.append(stage)

    def build_pipeline_order(self) -> tuple[list[str], list[str]]:
        """Derives declarative `prefill_stages` and `decode_stages` per spec Section 3.3."""
        encoders = [s.name for s in self.stages if s.role == StageRole.MODALITY_ENCODER]
        projectors = [s.name for s in self.stages if s.role == StageRole.PROJECTOR]
        prefills = [s.name for s in self.stages if s.role == StageRole.PREFILL]
        lm_heads = [s.name for s in self.stages if s.role == StageRole.LM_HEAD]
        decodes = [s.name for s in self.stages if s.role == StageRole.DECODE]

        prefill_pipeline = encoders + projectors + prefills + lm_heads
        decode_pipeline = list(decodes)
        return prefill_pipeline, decode_pipeline

    def _emit_weight_refs_and_casts(
        self,
        fragment: StatelessTorchMLIRFragment,
        *,
        param_prefix: str,
        ssa_prefix: str,
        key_overrides: dict[str, str] | None = None,
        indent: str,
    ) -> tuple[list[str], dict[str, str]]:
        lines: list[str] = []
        bindings: dict[str, str] = {}
        overrides = key_overrides or {}
        for idx, (target, vtensor_ty) in enumerate(
            zip(fragment.param_targets, fragment.param_types)
        ):
            full_key = overrides.get(
                target, f"{param_prefix}.{target}" if param_prefix else target
            )
            weight_ty = vtensor_to_weight_type(vtensor_ty)
            w_ssa = f"%{ssa_prefix}_w{idx}"
            t_ssa = f"%{ssa_prefix}_wt{idx}"
            lines.append(f'{indent}{w_ssa} = llm.weight_ref "{full_key}" : {weight_ty}')
            lines.append(
                f"{indent}{t_ssa} = builtin.unrealized_conversion_cast {w_ssa} : "
                f"{weight_ty} to {vtensor_ty}"
            )
            bindings[target] = t_ssa
        return lines, bindings

    def _emit_vision_encoder_stage(self, stage: StageIRArtifact) -> list[str]:
        vp = stage.vision_payload
        assert vp is not None
        dtype = vp.dtype
        pv_ty = f"!torch.vtensor<[?,{vp.pixel_input_dim}],{dtype}>"
        grid_ty = "!torch.vtensor<[?,3],si64>"
        vh_ty = f"!torch.vtensor<[?,{vp.vision_hidden_size}],{dtype}>"
        out_ty = f"!torch.vtensor<[?,{vp.out_hidden_size}],{dtype}>"

        stage.grid_merge_factor = vp.grid_merge_factor
        stage.inputs = [
            {"index": 0, "type": pv_ty, "port": "pixel_values"},
            {"index": 1, "type": grid_ty, "port": "media_grid_thw"},
        ]
        stage.outputs = [
            {"index": 0, "type": out_ty, "port": "modality_embeds"},
        ]

        modality_str = stage.modality or "image"
        lines: list[str] = [
            f"  llm.stage @{stage.name} role = #llm.role<{stage.role.value}> (",
            f"    %pixel_values : {pv_ty} {{llm.port = #llm.port<pixel_values>}},",
            f"    %grid_thw : {grid_ty} {{llm.port = #llm.port<media_grid_thw>}}",
            "  ) -> (",
            f"    {out_ty} {{llm.port = #llm.port<modality_embeds>}}",
            f'  ) attributes {{grid_merge_factor = {vp.grid_merge_factor} : i32, modality = "{modality_str}"}} {{',
        ]

        # 1. Patch embedding (imported via torch-mlir)
        w_lines, w_bindings = self._emit_weight_refs_and_casts(
            vp.patch_embed_fragment,
            param_prefix=vp.patch_embed_prefix,
            ssa_prefix="vis_pe",
            indent="    ",
        )
        lines.extend(w_lines)
        op_lines, pe_rets = inline_torch_fragment(
            vp.patch_embed_fragment,
            ssa_prefix="vis_pe",
            param_bindings=w_bindings,
            user_bindings=["%pixel_values"],
            indent="    ",
        )
        lines.extend(op_lines)
        cur_vh = pe_rets[0]

        # 2. Vision Transformer blocks wrapped in llm.layer (index = 0..N-1)
        for blk in vp.blocks:
            bidx = blk.index
            h_out = f"%vis_h{bidx}"
            lines.append(
                f"    {h_out} = llm.layer ({cur_vh}) <{{"
                f"index = {bidx} : i32, mixer = #llm.mixer<dense_attn>, "
                f"ffn_kind = #llm.ffn_kind<dense_mlp>"
                f"}}> : ({vh_ty}) -> ({vh_ty}) {{"
            )
            w_lines, w_bindings = self._emit_weight_refs_and_casts(
                blk.block_fragment,
                param_prefix=blk.param_prefix,
                ssa_prefix=f"vis_b{bidx}",
                indent="      ",
            )
            lines.extend(w_lines)
            op_lines, blk_rets = inline_torch_fragment(
                blk.block_fragment,
                ssa_prefix=f"vis_b{bidx}",
                param_bindings=w_bindings,
                user_bindings=[cur_vh],
                indent="      ",
            )
            lines.extend(op_lines)
            lines.append(f"      llm.yield {blk_rets[0]} : {vh_ty}")
            lines.append("    }")
            cur_vh = h_out

        # 3. Spatial patch merger (imported via torch-mlir)
        w_lines, w_bindings = self._emit_weight_refs_and_casts(
            vp.merger_fragment,
            param_prefix=vp.merger_prefix,
            ssa_prefix="vis_merger",
            indent="    ",
        )
        lines.extend(w_lines)
        op_lines, m_rets = inline_torch_fragment(
            vp.merger_fragment,
            ssa_prefix="vis_merger",
            param_bindings=w_bindings,
            user_bindings=[cur_vh],
            indent="    ",
        )
        lines.extend(op_lines)
        lines.append(f"    llm.return {m_rets[0]} : {out_ty}")
        lines.append("  }")
        return lines

    def _emit_lm_head_stage(self, stage: StageIRArtifact) -> list[str]:
        assert stage.lm_head_fragment is not None
        dtype = stage.hidden_dtype
        h_ty = f"!torch.vtensor<[?,{self.hidden_size}],{dtype}>"
        offset_ty = "!torch.vtensor<[?],si32>"
        logits_ty = f"!torch.vtensor<[?,{self.vocab_size}],{dtype}>"

        stage.inputs = [
            {"index": 0, "type": h_ty, "port": "hidden_states"},
            {"index": 1, "type": offset_ty, "port": "batch_offset"},
        ]
        stage.outputs = [
            {"index": 0, "type": logits_ty, "port": "logits"},
        ]

        lines: list[str] = [
            f"  llm.stage @{stage.name} role = #llm.role<{stage.role.value}> (",
            f"    %hidden : {h_ty} {{llm.port = #llm.port<hidden_states>}},",
            f"    %cu_seqlens : {offset_ty} {{llm.port = #llm.port<batch_offset>}}",
            "  ) -> (",
            f"    {logits_ty} {{llm.port = #llm.port<logits>}}",
            "  ) {",
            f'    %h_last = llm.token_select %hidden, %cu_seqlens <{{mode = "last_per_request"}}> : ({h_ty}, {offset_ty}) -> {h_ty}',
        ]
        w_lines, w_bindings = self._emit_weight_refs_and_casts(
            stage.lm_head_fragment,
            param_prefix="",
            ssa_prefix="lm_head",
            key_overrides={"weight": stage.lm_head_weight_key},
            indent="    ",
        )
        lines.extend(w_lines)
        op_lines, head_rets = inline_torch_fragment(
            stage.lm_head_fragment,
            ssa_prefix="lm_head",
            param_bindings=w_bindings,
            user_bindings=["%h_last"],
            indent="    ",
        )
        lines.extend(op_lines)
        lines.append(f"    llm.return {head_rets[0]} : {logits_ty}")
        lines.append("  }")
        return lines

    def _emit_structured_causal_stage(self, stage: StageIRArtifact) -> list[str]:
        dtype = stage.hidden_dtype
        h_ty = f"!torch.vtensor<[?,{self.hidden_size}],{dtype}>"
        logits_ty = f"!torch.vtensor<[?,{self.vocab_size}],{dtype}>"
        id_ty = "!torch.vtensor<[?],si64>"
        pos_ty = (
            "!torch.vtensor<[3,?],si64>"
            if stage.position_dims == 3
            else "!torch.vtensor<[?],si64>"
        )
        offset_ty = "!torch.vtensor<[?],si32>"
        is_decode = stage.role == StageRole.DECODE

        all_states = [
            (layer_sg.layer_spec.index, st_idx, st)
            for layer_sg in stage.layer_subgraphs
            for st_idx, st in enumerate(layer_sg.layer_spec.states)
        ]

        arg_decls: list[str] = [
            f"    %input_ids : {id_ty} {{llm.port = #llm.port<input_ids>}}",
        ]
        stage.inputs = [
            {"index": 0, "type": id_ty, "port": "input_ids"},
        ]
        next_idx = 1

        if stage.accepts_modality_embeds:
            arg_decls.append(
                f"    %modality_embeds : {h_ty} {{llm.port = #llm.port<modality_embeds>}}"
            )
            stage.inputs.append(
                {"index": next_idx, "type": h_ty, "port": "modality_embeds"}
            )
            next_idx += 1

        arg_decls.extend(
            [
                f"    %pos_ids : {pos_ty} {{llm.port = #llm.port<position_ids, dims = {stage.position_dims}>}}",
                f"    %cu_seqlens : {offset_ty} {{llm.port = #llm.port<batch_offset>}}",
            ]
        )
        stage.inputs.extend(
            [
                {
                    "index": next_idx,
                    "type": pos_ty,
                    "port": "position_ids",
                    "dims": stage.position_dims,
                },
                {"index": next_idx + 1, "type": offset_ty, "port": "batch_offset"},
            ]
        )
        next_idx += 2

        if is_decode:
            arg_decls.append(
                f"    %slot_mapping : {offset_ty} {{llm.port = #llm.port<slot_mapping>}}"
            )
            stage.inputs.append(
                {"index": next_idx, "type": offset_ty, "port": "slot_mapping"}
            )
            next_idx += 1

        primary_out_ty = h_ty if stage.outputs_hidden_states else logits_ty
        primary_out_port = "hidden_states" if stage.outputs_hidden_states else "logits"

        state_in_ssas: dict[tuple[int, int], str] = {}
        res_decls: list[str] = [
            f"    {primary_out_ty} {{llm.port = #llm.port<{primary_out_port}>}}",
        ]
        stage.outputs = [
            {"index": 0, "type": primary_out_ty, "port": primary_out_port},
        ]
        for out_idx, (lidx, sidx, st) in enumerate(all_states, start=1):
            st_ty = st.to_mlir_type()
            ssa = f"%s{lidx}_{sidx}"
            state_in_ssas[(lidx, sidx)] = ssa
            arg_decls.append(f"    {ssa} : {st_ty}")
            stage.inputs.append({"index": next_idx, "type": st_ty})
            next_idx += 1
            res_decls.append(f"    {st_ty}")
            stage.outputs.append({"index": out_idx, "type": st_ty})

        lines: list[str] = [
            f"  llm.stage @{stage.name} role = #llm.role<{stage.role.value}> (",
            ",\n".join(arg_decls),
            "  ) -> (",
            ",\n".join(res_decls),
            "  ) {",
            f'    %w_emb = llm.weight_ref "{stage.embed_weight_key}" : !llm.weight<[{self.vocab_size}, {self.hidden_size}], {dtype}>',
            f"    %text_embeds = llm.embedding %input_ids, %w_emb : ({id_ty}, !llm.weight<[{self.vocab_size}, {self.hidden_size}], {dtype}>) -> {h_ty}",
        ]

        cur_hidden = "%text_embeds"
        if stage.accepts_modality_embeds and stage.modality_merge_fragment is not None:
            op_lines, merge_rets = inline_torch_fragment(
                stage.modality_merge_fragment,
                ssa_prefix="mm_merge",
                param_bindings={},
                user_bindings=["%input_ids", "%text_embeds", "%modality_embeds"],
                indent="    ",
            )
            lines.extend(op_lines)
            cur_hidden = merge_rets[0]

        state_out_ssas: list[tuple[str, str]] = []
        interleaved_str = "true" if stage.mrope_interleaved else "false"
        mrope_sec_str = (
            ", ".join(str(x) for x in stage.mrope_section)
            if stage.mrope_section
            else ""
        )

        for layer_sg in stage.layer_subgraphs:
            lspec = layer_sg.layer_spec
            lidx = lspec.index
            st = lspec.states[0]
            st_ty = st.to_mlir_type()
            st_in = state_in_ssas[(lidx, 0)]
            h_out = f"%h_l{lidx}"
            st_out = f"%s_l{lidx}_out"
            attn_mode = "gqa" if lspec.mixer.value == "gqa" else "dense"

            lines.append(
                f"    {h_out}, {st_out} = llm.layer ({cur_hidden}, {st_in}) <{{"
                f"index = {lidx} : i32, mixer = #llm.mixer<{lspec.mixer.value}>, "
                f"ffn_kind = #llm.ffn_kind<{lspec.ffn_kind.value}>"
                f"}}> : ({h_ty}, {st_ty}) -> ({h_ty}, {st_ty}) {{"
            )

            # 1. Input RMSNorm
            lines.append(
                f'      %l{lidx}_w_in_norm = llm.weight_ref "{layer_sg.input_norm_key}" : !llm.weight<[{self.hidden_size}], {dtype}>'
            )
            lines.append(
                f"      %l{lidx}_norm0 = llm.rms_norm {cur_hidden}, %l{lidx}_w_in_norm <{{eps = {_format_mlir_f64(layer_sg.rms_norm_eps)} : f64}}> : "
                f"({h_ty}, !llm.weight<[{self.hidden_size}], {dtype}>) -> {h_ty}"
            )

            # 2. Q/K/V Projections (+ optional QK-Norm) imported via torch-mlir
            w_lines, w_bindings = self._emit_weight_refs_and_casts(
                layer_sg.qkv_fragment,
                param_prefix=layer_sg.qkv_param_prefix,
                ssa_prefix=f"l{lidx}_qkv",
                indent="      ",
            )
            lines.extend(w_lines)
            op_lines, qkv_rets = inline_torch_fragment(
                layer_sg.qkv_fragment,
                ssa_prefix=f"l{lidx}_qkv",
                param_bindings=w_bindings,
                user_bindings=[f"%l{lidx}_norm0"],
                indent="      ",
            )
            lines.extend(op_lines)
            q_ssa, k_ssa, v_ssa = qkv_rets
            q_ty, k_ty, v_ty = layer_sg.qkv_fragment.result_types

            # 3. 3D MRoPE or 1D RoPE + KV Cache State Update + Attention
            if stage.position_dims == 3 and stage.mrope_section:
                lines.append(
                    f"      %l{lidx}_q_rot, %l{lidx}_k_rot = llm.mrope {q_ssa}, {k_ssa}, %pos_ids "
                    f"<{{interleaved = {interleaved_str}, mrope_section = array<i64: {mrope_sec_str}>}}> : "
                    f"({q_ty}, {k_ty}, {pos_ty}) -> ({q_ty}, {k_ty})"
                )
            else:
                lines.append(
                    f"      %l{lidx}_q_rot, %l{lidx}_k_rot = llm.rope {q_ssa}, {k_ssa}, %pos_ids "
                    f"<{{interleaved = false}}> : ({q_ty}, {k_ty}, {pos_ty}) -> ({q_ty}, {k_ty})"
                )

            lines.append(
                f"      %l{lidx}_kv_next = llm.state_update {st_in}, %l{lidx}_k_rot, {v_ssa}, %cu_seqlens : "
                f"({st_ty}, {k_ty}, {v_ty}, {offset_ty}) -> {st_ty}"
            )
            lines.append(
                f"      %l{lidx}_attn = llm.attention %l{lidx}_q_rot, %l{lidx}_kv_next, %cu_seqlens "
                f"<{{mode = #llm.attn_mode<{attn_mode}>, causal = true}}> : "
                f"({q_ty}, {st_ty}, {offset_ty}) -> {q_ty}"
            )

            # 4. O-proj + Residual Add imported via torch-mlir
            w_lines, w_bindings = self._emit_weight_refs_and_casts(
                layer_sg.o_proj_fragment,
                param_prefix=layer_sg.o_proj_param_prefix,
                ssa_prefix=f"l{lidx}_oproj",
                indent="      ",
            )
            lines.extend(w_lines)
            op_lines, oproj_rets = inline_torch_fragment(
                layer_sg.o_proj_fragment,
                ssa_prefix=f"l{lidx}_oproj",
                param_bindings=w_bindings,
                user_bindings=[f"%l{lidx}_attn", cur_hidden],
                indent="      ",
            )
            lines.extend(op_lines)
            res_attn = oproj_rets[0]

            # 5. Post-Attention RMSNorm
            lines.append(
                f'      %l{lidx}_w_post_norm = llm.weight_ref "{layer_sg.post_attn_norm_key}" : !llm.weight<[{self.hidden_size}], {dtype}>'
            )
            lines.append(
                f"      %l{lidx}_norm1 = llm.rms_norm {res_attn}, %l{lidx}_w_post_norm <{{eps = {_format_mlir_f64(layer_sg.rms_norm_eps)} : f64}}> : "
                f"({h_ty}, !llm.weight<[{self.hidden_size}], {dtype}>) -> {h_ty}"
            )

            # 6. MLP + Residual Add imported via torch-mlir
            w_lines, w_bindings = self._emit_weight_refs_and_casts(
                layer_sg.mlp_fragment,
                param_prefix=layer_sg.mlp_param_prefix,
                ssa_prefix=f"l{lidx}_mlp",
                indent="      ",
            )
            lines.extend(w_lines)
            op_lines, mlp_rets = inline_torch_fragment(
                layer_sg.mlp_fragment,
                ssa_prefix=f"l{lidx}_mlp",
                param_bindings=w_bindings,
                user_bindings=[f"%l{lidx}_norm1", res_attn],
                indent="      ",
            )
            lines.extend(op_lines)
            layer_out = mlp_rets[0]

            lines.append(
                f"      llm.yield {layer_out}, %l{lidx}_kv_next : {h_ty}, {st_ty}"
            )
            lines.append("    }")

            cur_hidden = h_out
            state_out_ssas.append((st_out, st_ty))

        # Final RMSNorm
        lines.append(
            f'    %w_final_norm = llm.weight_ref "{stage.final_norm_key}" : !llm.weight<[{self.hidden_size}], {dtype}>'
        )
        lines.append(
            f"    %h_norm = llm.rms_norm {cur_hidden}, %w_final_norm <{{eps = {_format_mlir_f64(stage.final_norm_eps)} : f64}}> : "
            f"({h_ty}, !llm.weight<[{self.hidden_size}], {dtype}>) -> {h_ty}"
        )

        if stage.outputs_hidden_states:
            primary_ret = "%h_norm"
        else:
            head_input = "%h_norm"
            if stage.role == StageRole.PREFILL:
                lines.append(
                    f'    %h_last = llm.token_select %h_norm, %cu_seqlens <{{mode = "last_per_request"}}> : '
                    f"({h_ty}, {offset_ty}) -> {h_ty}"
                )
                head_input = "%h_last"

            assert stage.lm_head_fragment is not None
            w_lines, w_bindings = self._emit_weight_refs_and_casts(
                stage.lm_head_fragment,
                param_prefix="",
                ssa_prefix="lm_head",
                key_overrides={"weight": stage.lm_head_weight_key},
                indent="    ",
            )
            lines.extend(w_lines)
            op_lines, head_rets = inline_torch_fragment(
                stage.lm_head_fragment,
                ssa_prefix="lm_head",
                param_bindings=w_bindings,
                user_bindings=[head_input],
                indent="    ",
            )
            lines.extend(op_lines)
            primary_ret = head_rets[0]

        ret_vals = ", ".join([primary_ret] + [s for s, _ in state_out_ssas])
        ret_tys = ", ".join([primary_out_ty] + [t for _, t in state_out_ssas])
        lines.append(f"    llm.return {ret_vals} : {ret_tys}")
        lines.append("  }")
        return lines

    def build_mlir(self) -> str:
        """Emits the top-level `llm.model` MLIR module wrapping nested `torch` payloads."""
        prefill_pipeline, decode_pipeline = self.build_pipeline_order()
        profiles_str = ", ".join(p.to_mlir_attr() for p in self.config.profiles)
        prefill_syms = ", ".join(f"@{name}" for name in prefill_pipeline)
        decode_syms = ", ".join(f"@{name}" for name in decode_pipeline)

        lines: list[str] = [
            f"llm.model @{self.config.model_name} <{{",
            f"  vocab_size = {self.vocab_size} : i64,",
            f"  hidden_size = {self.hidden_size} : i64,",
            f'  weights_index = "{self.config.weights_index}",',
            f"  profiles = [{profiles_str}]",
            "}> {",
            f"  llm.pipeline prefill = [{prefill_syms}] decode = [{decode_syms}]",
            "",
        ]

        for stage in self.stages:
            if stage.vision_payload is not None:
                lines.extend(self._emit_vision_encoder_stage(stage))
                lines.append("")
            elif stage.role == StageRole.LM_HEAD and stage.lm_head_fragment is not None:
                lines.extend(self._emit_lm_head_stage(stage))
                lines.append("")
            elif stage.layer_subgraphs:
                lines.extend(self._emit_structured_causal_stage(stage))
                lines.append("")
            else:
                modality_comment = (
                    f" // modality={stage.modality}" if stage.modality else ""
                )
                lines.append(
                    f"  // Stage @{stage.name} (role = #llm.role<{stage.role.value}>){modality_comment}"
                )
                for row in stage.torch_mlir_ir.splitlines():
                    lines.append(f"  // {row}" if row.strip() else "")
                lines.append("")

        lines.append("}")
        return "\n".join(lines) + "\n"

    def build_manifest(self) -> dict[str, Any]:
        """Generates the standardized `llm_manifest.json` compiler-runtime contract."""
        prefill_pipeline, decode_pipeline = self.build_pipeline_order()
        state_table = [
            state.to_dict() for layer in self.layers for state in layer.states
        ]
        stages_list: list[dict[str, Any]] = []
        for s in self.stages:
            entry: dict[str, Any] = {
                "name": s.name,
                "role": s.role.value,
            }
            if s.modality:
                entry["modality"] = s.modality
            if s.grid_merge_factor is not None:
                entry["grid_merge_factor"] = s.grid_merge_factor
            entry["inputs"] = s.inputs
            entry["outputs"] = s.outputs
            stages_list.append(entry)

        return {
            "spec_version": "0.4",
            "model_name": self.config.model_name,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "weights_index": self.config.weights_index,
            "profiles": [p.to_dict() for p in self.config.profiles],
            "pipeline": {
                "prefill_stages": prefill_pipeline,
                "decode_stages": decode_pipeline,
            },
            "stages": stages_list,
            "state_table": state_table,
        }

    def build_manifest_json(self) -> str:
        return json.dumps(self.build_manifest(), indent=2, ensure_ascii=False) + "\n"
