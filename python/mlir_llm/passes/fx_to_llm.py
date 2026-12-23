"""Graph-driven FX -> nested `llm` + `torch` Dialect MLIR converter.

Replaces hardcoded per-architecture module wrappers with a single model-agnostic
pipeline powered by:
  1. InferGen-style FX analysis (`analyze_exported_program`): discovers cross-token
     regions, minimal KV/conv/recurrent producers, producer-keyed state sharing,
     and `nn_module_stack` layer boundaries directly from `torch.export` FX graphs.
  2. Dead-code elimination of absorbed causal-mask subgraphs & export metadata asserts.
  3. Automatic partitioning of remaining token-local FX nodes into contiguous FX
     subgraphs converted verbatim via `torch-mlir` (`FxImporter.import_stateless_graph`).
  4. Automatic synthesis of BOTH `@prefill` and `@decode` `llm.stage`s sharing the
     exact derived state table, verified by `mlir-llm-opt` and Torch-MLIR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..analysis.region_extractor import (
    CrossTokenRegion,
    GraphAnalysisResult,
    StateContract,
    analyze_exported_program,
)
from ..config import LLMExportConfig, MixerKind
from ..frontend.torch_mlir_bridge import (
    TorchMLIRImportOptions,
    TorchMLIRImporter,
    inline_torch_fragment,
    parse_stateless_torch_mlir,
)
from ..frontend.transformers_bridge import mlir_dtype_from_str
from ..ir.builder import _format_mlir_f64, vtensor_to_weight_type


@dataclass
class SynthesizedLLMProgram:
    """Output of graph-driven FX -> nested `llm` + `torch` conversion."""

    mlir_ir: str
    manifest: dict[str, Any]
    analysis: GraphAnalysisResult


def _val_to_torch_mlir_type(val: Any) -> str:
    """Maps a PyTorch FakeTensor / SymInt / scalar `meta['val']` to its `!torch.*` MLIR type."""
    if val is None:
        return "!torch.none"
    if hasattr(val, "shape") and hasattr(val, "dtype"):
        dims = ",".join(str(d) if isinstance(d, int) else "?" for d in val.shape)
        dtype = mlir_dtype_from_str(val.dtype)
        return f"!torch.vtensor<[{dims}],{dtype}>"
    # torch.SymInt / int
    cls_name = type(val).__name__
    if isinstance(val, bool) or cls_name == "SymBool":
        return "!torch.bool"
    if isinstance(val, int) or cls_name == "SymInt":
        return "!torch.int"
    if isinstance(val, float) or cls_name == "SymFloat":
        return "!torch.float"
    return "!torch.any"


def _compute_live_nodes(
    graph: Any,
    regions: list[CrossTokenRegion],
    output_node: Any,
) -> tuple[set[Any], set[Any], dict[Any, CrossTokenRegion]]:
    """Computes live FX nodes after replacing cross-token regions with `llm` ops.

    Prunes absorbed nodes (e.g. `repeat_kv`, causal padding) and dead mask-construction
    or `_assert_tensor_metadata` subgraphs that have no remaining users.
    """
    absorbed: set[Any] = set()
    anchor_to_region: dict[Any, CrossTokenRegion] = {}
    for reg in regions:
        anchor_to_region[reg.anchor_node] = reg
        for n in reg.absorbed_nodes:
            if n is not reg.anchor_node:
                absorbed.add(n)

    live: set[Any] = set()
    stack: list[Any] = []

    def _mark(arg: Any) -> None:
        if hasattr(arg, "op") and arg not in live:
            live.add(arg)
            stack.append(arg)

    if output_node is not None:
        _mark(output_node)

    while stack:
        cur = stack.pop()
        if cur in anchor_to_region:
            reg = anchor_to_region[cur]
            for b_node in reg.boundary_inputs.values():
                _mark(b_node)
            continue
        for arg in cur.args:
            _walk_fx_arg(arg, _mark)
        for v in cur.kwargs.values():
            _walk_fx_arg(v, _mark)

    # Absorbed non-anchor nodes might still have external users (e.g. shared pad); keep if live
    absorbed -= live
    return live, absorbed, anchor_to_region


def _walk_fx_arg(arg: Any, fn: Any) -> None:
    if hasattr(arg, "op"):
        fn(arg)
    elif isinstance(arg, (list, tuple)):
        for item in arg:
            _walk_fx_arg(item, fn)
    elif isinstance(arg, dict):
        for v in arg.values():
            _walk_fx_arg(v, fn)


def _import_fx_slice(
    nodes: list[Any],
    *,
    live_outputs: list[Any],
    param_key_map: dict[Any, str],
    generic_op_form: bool = True,
    func_name: str = "fx_slice",
) -> tuple[Any, list[Any], list[Any]]:
    """Builds a standalone `torch.fx.Graph` from `nodes` and imports it via `torch-mlir`.

    Returns `(StatelessTorchMLIRFragment, ordered_param_nodes, ordered_user_input_nodes)`.
    """
    import torch
    from torch.fx import Graph
    from torch_mlir import ir as tm_ir
    from torch_mlir.dialects import torch as torch_dialect
    from torch_mlir.extras.fx_importer import FxImporter

    node_set = set(nodes)
    ext_params: list[Any] = []
    ext_users: list[Any] = []
    seen_ext: set[Any] = set()

    def _collect_ext(arg: Any) -> None:
        if hasattr(arg, "op") and arg not in node_set and arg not in seen_ext:
            seen_ext.add(arg)
            if arg in param_key_map:
                ext_params.append(arg)
            else:
                ext_users.append(arg)

    for n in nodes:
        for arg in n.args:
            _walk_fx_arg(arg, _collect_ext)
        for v in n.kwargs.values():
            _walk_fx_arg(v, _collect_ext)

    sub = Graph()
    env: dict[Any, Any] = {}
    for p_node in ext_params + ext_users:
        ph = sub.placeholder(p_node.name)
        ph.meta = dict(p_node.meta)
        env[p_node] = ph

    for n in nodes:
        new_n = sub.node_copy(n, lambda arg: env[arg])
        new_n.meta = dict(n.meta)
        env[n] = new_n

    if len(live_outputs) == 1:
        sub.output(env[live_outputs[0]])
    else:
        sub.output(tuple(env[o] for o in live_outputs))

    with tm_ir.Context() as ctx:
        torch_dialect.register_dialect(ctx)
        importer = FxImporter(context=ctx)
        importer.import_stateless_graph(sub, func_name=func_name)
        raw_mlir = importer.module.operation.get_asm(
            print_generic_op_form=generic_op_form
        )

    param_targets = [param_key_map[p] for p in ext_params]
    fragment = parse_stateless_torch_mlir(raw_mlir, param_targets)
    return fragment, ext_params, ext_users


def _infer_layer_mixer(layer_regions: list[CrossTokenRegion]) -> str:
    for reg in layer_regions:
        if reg.kind == "attention":
            mode = reg.attrs.get("mode", "dense")
            if mode == "gqa":
                return MixerKind.GQA.value
            if mode == "sliding_window":
                return MixerKind.SLIDING_WINDOW.value
            return MixerKind.DENSE_ATTN.value
        if reg.kind == "gdn":
            return MixerKind.GDN.value
        if reg.kind == "causal_conv1d":
            continue
        if reg.kind == "recurrent_scan":
            return MixerKind.LINEAR_ATTN.value
    for reg in layer_regions:
        if reg.kind == "causal_conv1d":
            return MixerKind.MAMBA.value
    return MixerKind.CUSTOM.value


def _infer_port_for_input(node: Any, idx: int) -> tuple[str, int | None]:
    name = node.name.lower()
    val = node.meta.get("val")
    if "input_ids" in name or (idx == 0 and hasattr(val, "dtype") and "int" in str(val.dtype)):
        return "input_ids", None
    if "position_ids" in name:
        if hasattr(val, "shape") and len(val.shape) >= 2 and val.shape[0] in (3, 4):
            return "position_ids", 3
        return "position_ids", 1
    if "pixel_values" in name:
        return "pixel_values", None
    if "inputs_embeds" in name or "hidden" in name:
        return "hidden_states", None
    return "hidden_states", None


class FXToLLMDialectConverter:
    """Converts a cache-free `ExportedProgram` into nested `llm` + `torch` MLIR & manifest."""

    def __init__(
        self,
        config: LLMExportConfig | None = None,
        *,
        generic_op_form: bool = True,
    ) -> None:
        self.config = config or LLMExportConfig()
        self.generic_op_form = generic_op_form

    def convert_stage(
        self,
        exported_program: Any,
        *,
        stage_name: str,
        stage_role: str,
        output_port: str = "logits",
        time_axis: int = 1,
        strip_param_prefix: str = "m.",
        add_param_prefix: str = "",
        param_key_overrides: dict[str, str] | None = None,
    ) -> tuple[str, dict[str, Any], GraphAnalysisResult]:
        """Converts one `ExportedProgram` into a single `llm.stage` MLIR block + metadata."""
        analysis = analyze_exported_program(
            exported_program,
            time_axis=time_axis,
            strip_param_prefix=strip_param_prefix,
            add_param_prefix=add_param_prefix,
        )
        if param_key_overrides:
            for p_node, k in list(analysis.param_key_map.items()):
                if k in param_key_overrides:
                    analysis.param_key_map[p_node] = param_key_overrides[k]

        graph = exported_program.graph
        live, _absorbed, anchor_to_region = _compute_live_nodes(
            graph, analysis.regions, analysis.output_node
        )
        out_arg = analysis.output_node.args[0]
        primary_out_node = out_arg[0] if isinstance(out_arg, (tuple, list)) else out_arg

        layer_indices = analysis.layer_indices
        layer_idx_set = set(layer_indices)
        has_layers = bool(layer_indices) and (
            layer_indices == list(range(len(layer_indices)))
        )

        preamble_nodes: list[Any] = []
        layer_nodes: dict[int, list[Any]] = {i: [] for i in layer_indices}
        epilogue_nodes: list[Any] = []

        max_layer_seen = -1
        for n in graph.nodes:
            if n.op != "call_function" or n not in live:
                continue
            lidx = analysis.node_info[n].layer_index if has_layers else None
            if lidx is not None and lidx in layer_idx_set:
                layer_nodes[lidx].append(n)
                if lidx > max_layer_seen:
                    max_layer_seen = lidx
            elif max_layer_seen < 0:
                preamble_nodes.append(n)
            else:
                epilogue_nodes.append(n)

        section_of: dict[Any, str] = {}
        for n in analysis.user_input_nodes:
            section_of[n] = "input"
        for n in analysis.param_key_map:
            section_of[n] = "param"
        for n in preamble_nodes:
            section_of[n] = "preamble"
        for lidx, nlist in layer_nodes.items():
            for n in nlist:
                section_of[n] = f"layer_{lidx}"
        for n in epilogue_nodes:
            section_of[n] = "epilogue"

        fixed_epilogue: list[Any] = []
        for n in epilogue_nodes:
            user_layers = [
                int(section_of[u].split("_")[1])
                for u in n.users
                if u in live and section_of.get(u, "").startswith("layer_")
            ]
            if user_layers:
                target_sec = min(user_layers)
                deps_in_layers = any(
                    section_of.get(a, "").startswith("layer_")
                    for a in n.args
                    if hasattr(a, "op")
                )
                if not deps_in_layers:
                    preamble_nodes.append(n)
                    section_of[n] = "preamble"
                else:
                    layer_nodes[target_sec].insert(0, n)
                    section_of[n] = f"layer_{target_sec}"
            else:
                fixed_epilogue.append(n)
        epilogue_nodes = fixed_epilogue

        contract_by_id = {c.state_id: c for c in analysis.state_contracts}
        stage_lines, stage_meta = self._emit_stage(
            stage_name=stage_name,
            stage_role=stage_role,
            output_port=output_port,
            analysis=analysis,
            contract_by_id=contract_by_id,
            anchor_to_region=anchor_to_region,
            live=live,
            preamble_nodes=preamble_nodes,
            layer_nodes=layer_nodes if has_layers else {},
            epilogue_nodes=epilogue_nodes,
            section_of=section_of,
            primary_out_node=primary_out_node,
        )
        return "\n".join(stage_lines), stage_meta, analysis

    def convert(
        self,
        exported_program: Any,
        *,
        vocab_size: int = 0,
        hidden_size: int = 0,
        time_axis: int = 1,
        strip_param_prefix: str = "m.",
        add_param_prefix: str = "",
    ) -> SynthesizedLLMProgram:
        prefill_mlir, prefill_meta, analysis = self.convert_stage(
            exported_program,
            stage_name="prefill",
            stage_role="prefill",
            output_port="logits",
            time_axis=time_axis,
            strip_param_prefix=strip_param_prefix,
            add_param_prefix=add_param_prefix,
        )
        decode_mlir, decode_meta, _ = self.convert_stage(
            exported_program,
            stage_name="decode",
            stage_role="decode",
            output_port="logits",
            time_axis=time_axis,
            strip_param_prefix=strip_param_prefix,
            add_param_prefix=add_param_prefix,
        )

        out_arg = analysis.output_node.args[0]
        primary_out_node = out_arg[0] if isinstance(out_arg, (tuple, list)) else out_arg
        out_shape = analysis.node_info[primary_out_node].shape
        if vocab_size == 0 and out_shape and isinstance(out_shape[-1], int):
            vocab_size = int(out_shape[-1])
        if hidden_size == 0:
            for p_node, key in analysis.param_key_map.items():
                sh = analysis.node_info[p_node].shape
                if "embed" in key and sh and len(sh) == 2 and isinstance(sh[1], int):
                    hidden_size = int(sh[1])
                    break
            if hidden_size == 0 and out_shape and isinstance(out_shape[-1], int):
                hidden_size = int(out_shape[-1])

        profiles_str = ", ".join(p.to_mlir_attr() for p in self.config.profiles)
        model_lines = [
            f"llm.model @{self.config.model_name} <{{",
            f"  vocab_size = {vocab_size} : i64,",
            f"  hidden_size = {hidden_size} : i64,",
            f'  weights_index = "{self.config.weights_index}",',
            f"  profiles = [{profiles_str}]",
            "}> {",
            "  llm.pipeline prefill = [@prefill] decode = [@decode]",
            "",
            prefill_mlir,
            "",
            decode_mlir,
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
                "prefill_stages": ["prefill"],
                "decode_stages": ["decode"],
            },
            "stages": [prefill_meta, decode_meta],
            "state_table": [c.state_spec.to_dict() for c in analysis.state_contracts],
            "state_contracts": {
                "joint_recoverability": analysis.joint_recoverability,
                "states": [c.to_dict() for c in analysis.state_contracts],
            },
        }
        return SynthesizedLLMProgram(
            mlir_ir=mlir_ir,
            manifest=manifest,
            analysis=analysis,
        )

    def _emit_stage(
        self,
        *,
        stage_name: str,
        stage_role: str,
        output_port: str = "logits",
        analysis: GraphAnalysisResult,
        contract_by_id: dict[str, StateContract],
        anchor_to_region: dict[Any, CrossTokenRegion],
        live: set[Any],
        preamble_nodes: list[Any],
        layer_nodes: dict[int, list[Any]],
        epilogue_nodes: list[Any],
        section_of: dict[Any, str],
        primary_out_node: Any,
    ) -> tuple[list[str], dict[str, Any]]:
        is_decode = stage_role == "decode"
        offset_ty = "!torch.vtensor<[?],si32>"

        arg_decls: list[str] = []
        stage_inputs_meta: list[dict[str, Any]] = []
        node_to_ssa: dict[Any, str] = {}
        node_to_ty: dict[Any, str] = {}

        # 1. User inputs from ExportedProgram
        next_idx = 0
        for idx, u_node in enumerate(analysis.user_input_nodes):
            ty = _val_to_torch_mlir_type(u_node.meta.get("val"))
            ssa = f"%in_{idx}"
            port_kind, port_dims = _infer_port_for_input(u_node, idx)
            port_attr = (
                f"#llm.port<{port_kind}, dims = {port_dims}>"
                if port_dims is not None
                else f"#llm.port<{port_kind}>"
            )
            arg_decls.append(f"    {ssa} : {ty} {{llm.port = {port_attr}}}")
            entry: dict[str, Any] = {"index": next_idx, "type": ty, "port": port_kind}
            if port_dims is not None:
                entry["dims"] = port_dims
            stage_inputs_meta.append(entry)
            node_to_ssa[u_node] = ssa
            node_to_ty[u_node] = ty
            next_idx += 1

        # 2. Continuous batching runtime ABI ports
        arg_decls.append(
            f"    %cu_seqlens : {offset_ty} {{llm.port = #llm.port<batch_offset>}}"
        )
        stage_inputs_meta.append(
            {"index": next_idx, "type": offset_ty, "port": "batch_offset"}
        )
        next_idx += 1

        if is_decode:
            arg_decls.append(
                f"    %slot_mapping : {offset_ty} {{llm.port = #llm.port<slot_mapping>}}"
            )
            stage_inputs_meta.append(
                {"index": next_idx, "type": offset_ty, "port": "slot_mapping"}
            )
            next_idx += 1

        # 3. Producer-keyed first-class state handle arguments & results
        primary_out_ty = _val_to_torch_mlir_type(primary_out_node.meta.get("val"))
        res_decls: list[str] = [
            f"    {primary_out_ty} {{llm.port = #llm.port<{output_port}>}}"
        ]
        stage_outputs_meta: list[dict[str, Any]] = [
            {"index": 0, "type": primary_out_ty, "port": output_port}
        ]

        state_ssa: dict[str, str] = {}
        state_ty: dict[str, str] = {}
        state_updated: set[str] = set()

        for s_idx, contract in enumerate(analysis.state_contracts):
            st_ty = contract.state_spec.to_mlir_type()
            ssa = f"%state_{s_idx}"
            arg_decls.append(f"    {ssa} : {st_ty}")
            stage_inputs_meta.append({"index": next_idx, "type": st_ty})
            next_idx += 1
            res_decls.append(f"    {st_ty}")
            stage_outputs_meta.append({"index": s_idx + 1, "type": st_ty})
            state_ssa[contract.state_id] = ssa
            state_ty[contract.state_id] = st_ty

        lines: list[str] = [
            f"  llm.stage @{stage_name} role = #llm.role<{stage_role}> (",
            ",\n".join(arg_decls),
            "  ) -> (",
            ",\n".join(res_decls),
            "  ) {",
        ]

        slice_counter = [0]
        weight_counter = [0]

        def _emit_token_local_run(
            run_nodes: list[Any],
            *,
            needed_outputs: list[Any],
            indent: str,
        ) -> None:
            if not run_nodes or not needed_outputs:
                return
            # Special-case single `aten.embedding` -> `llm.embedding`
            if (
                len(run_nodes) == 1
                and len(needed_outputs) == 1
                and "aten.embedding" in str(run_nodes[0].target)
                and run_nodes[0].args[0] in analysis.param_key_map
            ):
                emb_n = run_nodes[0]
                w_node, idx_node = emb_n.args[0], emb_n.args[1]
                w_key = analysis.param_key_map[w_node]
                w_vty = _val_to_torch_mlir_type(w_node.meta.get("val"))
                w_lty = vtensor_to_weight_type(w_vty)
                idx_ssa = node_to_ssa[idx_node]
                idx_ty = node_to_ty[idx_node]
                out_ty = _val_to_torch_mlir_type(emb_n.meta.get("val"))
                wid = weight_counter[0]
                weight_counter[0] += 1
                w_ssa = f"%w_emb_{wid}"
                out_ssa = f"%emb_{wid}"
                lines.append(f'{indent}{w_ssa} = llm.weight_ref "{w_key}" : {w_lty}')
                lines.append(
                    f"{indent}{out_ssa} = llm.embedding {idx_ssa}, {w_ssa} : "
                    f"({idx_ty}, {w_lty}) -> {out_ty}"
                )
                node_to_ssa[emb_n] = out_ssa
                node_to_ty[emb_n] = out_ty
                return

            sid = slice_counter[0]
            slice_counter[0] += 1
            frag, ext_params, ext_users = _import_fx_slice(
                run_nodes,
                live_outputs=needed_outputs,
                param_key_map=analysis.param_key_map,
                generic_op_form=self.generic_op_form,
                func_name=f"{stage_name}_slice_{sid}",
            )
            param_bindings: dict[str, str] = {}
            for p_idx, (p_node, vty) in enumerate(zip(ext_params, frag.param_types)):
                w_key = analysis.param_key_map[p_node]
                w_lty = vtensor_to_weight_type(vty)
                wid = weight_counter[0]
                weight_counter[0] += 1
                w_ssa = f"%w_{wid}"
                wt_ssa = f"%wt_{wid}"
                lines.append(f'{indent}{w_ssa} = llm.weight_ref "{w_key}" : {w_lty}')
                lines.append(
                    f"{indent}{wt_ssa} = builtin.unrealized_conversion_cast {w_ssa} : "
                    f"{w_lty} to {vty}"
                )
                param_bindings[w_key] = wt_ssa

            user_bindings = [node_to_ssa[u] for u in ext_users]
            op_lines, ret_vals = inline_torch_fragment(
                frag,
                ssa_prefix=f"s{sid}",
                param_bindings=param_bindings,
                user_bindings=user_bindings,
                indent=indent,
            )
            lines.extend(op_lines)
            for out_node, ssa, rty in zip(needed_outputs, ret_vals, frag.result_types):
                node_to_ssa[out_node] = ssa
                node_to_ty[out_node] = rty

        def _emit_region_op(reg: CrossTokenRegion, *, indent: str) -> None:
            st_id = reg.state_id
            st_in = state_ssa[st_id]
            st_t = state_ty[st_id]
            out_ty = _val_to_torch_mlir_type(reg.anchor_node.meta.get("val"))
            rid = reg.region_id

            if reg.kind == "attention":
                q_n = reg.boundary_inputs["query"]
                k_n = reg.boundary_inputs["key"]
                v_n = reg.boundary_inputs["value"]
                q_ssa, q_ty = node_to_ssa[q_n], node_to_ty[q_n]
                k_ssa, k_ty = node_to_ssa[k_n], node_to_ty[k_n]
                v_ssa, v_ty = node_to_ssa[v_n], node_to_ty[v_n]

                # Producer-keyed sharing: only emit state_update once per shared producer!
                if st_id not in state_updated:
                    st_next = f"%{rid}_kv_next"
                    lines.append(
                        f"{indent}{st_next} = llm.state_update {st_in}, {k_ssa}, {v_ssa}, %cu_seqlens : "
                        f"({st_t}, {k_ty}, {v_ty}, {offset_ty}) -> {st_t}"
                    )
                    state_ssa[st_id] = st_next
                    state_updated.add(st_id)
                cur_st = state_ssa[st_id]

                props = [
                    f"causal = true",
                    f"mode = #llm.attn_mode<{reg.attrs.get('mode', 'dense')}>",
                ]
                if reg.attrs.get("scale") is not None:
                    props.append(f"scale = {_format_mlir_f64(reg.attrs['scale'])} : f64")
                if reg.attrs.get("window_size") is not None:
                    props.append(f"window_size = {int(reg.attrs['window_size'])} : i64")

                out_ssa = f"%{rid}_attn"
                lines.append(
                    f"{indent}{out_ssa} = llm.attention {q_ssa}, {cur_st}, %cu_seqlens "
                    f"<{{{', '.join(props)}}}> : ({q_ty}, {st_t}, {offset_ty}) -> {out_ty}"
                )
                node_to_ssa[reg.anchor_node] = out_ssa
                node_to_ty[reg.anchor_node] = out_ty

            elif reg.kind == "causal_conv1d":
                x_n = reg.boundary_inputs["input"]
                x_ssa, x_ty = node_to_ssa[x_n], node_to_ty[x_n]
                w_n = reg.boundary_inputs.get("weight")
                out_ssa = f"%{rid}_conv"
                st_next = f"%{rid}_conv_st"
                if w_n is not None:
                    if w_n not in node_to_ssa and w_n in analysis.param_key_map:
                        w_key = analysis.param_key_map[w_n]
                        w_vty = _val_to_torch_mlir_type(w_n.meta.get("val"))
                        w_lty = vtensor_to_weight_type(w_vty)
                        wid = weight_counter[0]
                        weight_counter[0] += 1
                        w_ref = f"%w_{wid}"
                        wt_ssa = f"%wt_{wid}"
                        lines.append(f'{indent}{w_ref} = llm.weight_ref "{w_key}" : {w_lty}')
                        lines.append(
                            f"{indent}{wt_ssa} = builtin.unrealized_conversion_cast {w_ref} : "
                            f"{w_lty} to {w_vty}"
                        )
                        node_to_ssa[w_n] = wt_ssa
                        node_to_ty[w_n] = w_vty
                    w_ssa, w_ty = node_to_ssa[w_n], node_to_ty[w_n]
                    lines.append(
                        f"{indent}{out_ssa}, {st_next} = llm.causal_conv1d {x_ssa}, {w_ssa}, {st_in}, %cu_seqlens : "
                        f"({x_ty}, {w_ty}, {st_t}, {offset_ty}) -> ({out_ty}, {st_t})"
                    )
                else:
                    lines.append(
                        f"{indent}{out_ssa}, {st_next} = llm.causal_conv1d {x_ssa}, {st_in}, %cu_seqlens : "
                        f"({x_ty}, {st_t}, {offset_ty}) -> ({out_ty}, {st_t})"
                    )
                state_ssa[st_id] = st_next
                state_updated.add(st_id)
                node_to_ssa[reg.anchor_node] = out_ssa
                node_to_ty[reg.anchor_node] = out_ty

            elif reg.kind == "gdn":
                q_n = reg.boundary_inputs["query"]
                k_n = reg.boundary_inputs["key"]
                v_n = reg.boundary_inputs["value"]
                g_n = reg.boundary_inputs["g"]
                b_n = reg.boundary_inputs["beta"]
                in_ssas = [node_to_ssa[n] for n in (q_n, k_n, v_n, g_n, b_n)]
                in_tys = [node_to_ty[n] for n in (q_n, k_n, v_n, g_n, b_n)]
                op_name = "llm.gdn_recurrent" if is_decode else "llm.gdn_chunk"
                props: list[str] = []
                if not is_decode and reg.attrs.get("chunk_size") is not None:
                    props.append(f"chunk_size = {int(reg.attrs['chunk_size'])} : i64")
                if reg.attrs.get("use_qk_l2norm") is not None:
                    l2_lit = "true" if reg.attrs["use_qk_l2norm"] else "false"
                    props.append(f"use_qk_l2norm = {l2_lit}")
                if reg.attrs.get("eps") is not None:
                    props.append(f"eps = {_format_mlir_f64(reg.attrs['eps'])} : f64")
                prop_str = f" <{{{', '.join(props)}}}>" if props else ""
                out_ssa = f"%{rid}_gdn"
                st_next = f"%{rid}_gdn_st"
                lines.append(
                    f"{indent}{out_ssa}, {st_next} = {op_name} ({', '.join(in_ssas)}), {st_in}, %cu_seqlens{prop_str} : "
                    f"({', '.join(in_tys)}, {st_t}, {offset_ty}) -> ({out_ty}, {st_t})"
                )
                state_ssa[st_id] = st_next
                state_updated.add(st_id)
                node_to_ssa[reg.anchor_node] = out_ssa
                node_to_ty[reg.anchor_node] = out_ty

            elif reg.kind == "recurrent_scan":
                if "rerolled_loop" in reg.attrs:
                    # Generic rerolled scan loop -> `llm.recurrent_scan` with nested step body
                    sl = reg.attrs["rerolled_loop"]
                    scan_keys = sorted(reg.boundary_inputs.keys())
                    scan_nodes = [reg.boundary_inputs[k] for k in scan_keys]
                    scan_ssas = [node_to_ssa[n] for n in scan_nodes]
                    scan_tys = [node_to_ty[n] for n in scan_nodes]
                    scan_dim = int(reg.attrs.get("scan_dim", sl.scan_dim))
                    out_ssa = f"%{rid}_scan"
                    st_next = f"%{rid}_scan_st"
                    lines.append(
                        f"{indent}{out_ssa}, {st_next} = llm.recurrent_scan ({', '.join(scan_ssas)}) "
                        f"init({st_in}), %cu_seqlens <{{scan_dim = {scan_dim} : i64}}> : "
                        f"({', '.join(scan_tys)}, {st_t}, {offset_ty}) -> ({out_ty}, {st_t})"
                    )
                else:
                    x_n = reg.boundary_inputs["input"]
                    x_ssa, x_ty = node_to_ssa[x_n], node_to_ty[x_n]
                    op_name = "llm.gdn_recurrent" if is_decode else "llm.gdn_chunk"
                    out_ssa = f"%{rid}_rec"
                    st_next = f"%{rid}_rec_st"
                    lines.append(
                        f"{indent}{out_ssa}, {st_next} = {op_name} ({x_ssa}), {st_in}, %cu_seqlens : "
                        f"({x_ty}, {st_t}, {offset_ty}) -> ({out_ty}, {st_t})"
                    )
                state_ssa[st_id] = st_next
                state_updated.add(st_id)
                node_to_ssa[reg.anchor_node] = out_ssa
                node_to_ty[reg.anchor_node] = out_ty

        def _emit_node_sequence(
            seq_nodes: list[Any],
            *,
            external_live_outs: set[Any],
            indent: str,
        ) -> None:
            """Splits `seq_nodes` at CrossTokenRegion anchors and emits token-local + llm ops."""
            # Compute which nodes in `seq_nodes` are consumed by region boundaries or outside `seq_nodes`
            segments: list[tuple[str, Any]] = []
            cur_run: list[Any] = []
            for n in seq_nodes:
                if n in anchor_to_region:
                    if cur_run:
                        segments.append(("run", cur_run))
                        cur_run = []
                    segments.append(("region", anchor_to_region[n]))
                else:
                    cur_run.append(n)
            if cur_run:
                segments.append(("run", cur_run))

            for seg_idx, (seg_kind, payload) in enumerate(segments):
                if seg_kind == "region":
                    _emit_region_op(payload, indent=indent)
                    continue

                run_nodes: list[Any] = payload
                run_set = set(run_nodes)
                # Nodes produced in `run_nodes` needed by any later segment or external_live_outs
                future_needed: set[Any] = set()
                for f_kind, f_payload in segments[seg_idx + 1 :]:
                    if f_kind == "region":
                        for b_node in f_payload.boundary_inputs.values():
                            if b_node in run_set:
                                future_needed.add(b_node)
                    else:
                        for fn in f_payload:
                            for a in fn.args:
                                _walk_fx_arg(
                                    a, lambda x: future_needed.add(x) if x in run_set else None
                                )
                            for v in fn.kwargs.values():
                                _walk_fx_arg(
                                    v, lambda x: future_needed.add(x) if x in run_set else None
                                )
                needed = [
                    n for n in run_nodes if (n in future_needed or n in external_live_outs)
                ]
                _emit_token_local_run(run_nodes, needed_outputs=needed, indent=indent)

        # Helper to compute external live-out nodes for a section
        def _live_outs_of(sec_nodes: list[Any], sec_name: str) -> list[Any]:
            sec_set = set(sec_nodes)
            outs: list[Any] = []
            for n in sec_nodes:
                if n is primary_out_node:
                    outs.append(n)
                    continue
                for u in n.users:
                    if u in live and u not in sec_set:
                        outs.append(n)
                        break
            return outs

        # Emit preamble
        preamble_outs = set(_live_outs_of(preamble_nodes, "preamble"))
        _emit_node_sequence(preamble_nodes, external_live_outs=preamble_outs, indent="    ")

        # Emit each llm.layer (index = 0..N-1) discovered from nn_module_stack
        for lidx in sorted(layer_nodes.keys()):
            lnodes = layer_nodes[lidx]
            if not lnodes:
                continue
            lsec = f"layer_{lidx}"
            lset = set(lnodes)
            l_regions = [anchor_to_region[n] for n in lnodes if n in anchor_to_region]
            mixer = _infer_layer_mixer(l_regions)

            # Live-in tensors defined before this layer and used inside it
            live_in_nodes: list[Any] = []
            seen_in: set[Any] = set()

            def _add_in(x: Any) -> None:
                if (
                    hasattr(x, "op")
                    and x not in lset
                    and x not in analysis.param_key_map
                    and x in node_to_ssa
                    and x not in seen_in
                ):
                    seen_in.add(x)
                    live_in_nodes.append(x)

            for n in lnodes:
                if n in anchor_to_region:
                    for b_node in anchor_to_region[n].boundary_inputs.values():
                        _add_in(b_node)
                else:
                    for a in n.args:
                        _walk_fx_arg(a, _add_in)
                    for v in n.kwargs.values():
                        _walk_fx_arg(v, _add_in)

            live_out_nodes = _live_outs_of(lnodes, lsec)

            # Unique state IDs touched by regions in this layer (preserving order)
            layer_state_ids: list[str] = []
            for reg in l_regions:
                if reg.state_id not in layer_state_ids:
                    layer_state_ids.append(reg.state_id)

            in_ssas = [node_to_ssa[n] for n in live_in_nodes] + [
                state_ssa[sid] for sid in layer_state_ids
            ]
            in_tys = [node_to_ty[n] for n in live_in_nodes] + [
                state_ty[sid] for sid in layer_state_ids
            ]
            out_tys = [_val_to_torch_mlir_type(n.meta.get("val")) for n in live_out_nodes] + [
                state_ty[sid] for sid in layer_state_ids
            ]

            res_ssas = [f"%l{lidx}_out_{i}" for i in range(len(live_out_nodes))] + [
                f"%l{lidx}_st_{i}" for i in range(len(layer_state_ids))
            ]

            lhs = f"{', '.join(res_ssas)} = " if res_ssas else ""
            lines.append(
                f"    {lhs}llm.layer ({', '.join(in_ssas)}) <{{"
                f"index = {lidx} : i32, mixer = #llm.mixer<{mixer}>"
                f"}}> : ({', '.join(in_tys)}) -> ({', '.join(out_tys)}) {{"
            )

            _emit_node_sequence(
                lnodes, external_live_outs=set(live_out_nodes), indent="      "
            )

            yield_ssas = [node_to_ssa[n] for n in live_out_nodes] + [
                state_ssa[sid] for sid in layer_state_ids
            ]
            if yield_ssas:
                lines.append(
                    f"      llm.yield {', '.join(yield_ssas)} : {', '.join(out_tys)}"
                )
            lines.append("    }")

            # Bind layer result SSAs outside the layer scope
            for out_node, r_ssa, r_ty in zip(
                live_out_nodes, res_ssas[: len(live_out_nodes)], out_tys[: len(live_out_nodes)]
            ):
                node_to_ssa[out_node] = r_ssa
                node_to_ty[out_node] = r_ty
            for sid, r_ssa in zip(
                layer_state_ids, res_ssas[len(live_out_nodes) :]
            ):
                state_ssa[sid] = r_ssa

        # Emit epilogue
        epilogue_outs = {primary_out_node}
        _emit_node_sequence(epilogue_nodes, external_live_outs=epilogue_outs, indent="    ")

        ret_ssas = [node_to_ssa[primary_out_node]] + [
            state_ssa[c.state_id] for c in analysis.state_contracts
        ]
        ret_tys = [node_to_ty[primary_out_node]] + [
            state_ty[c.state_id] for c in analysis.state_contracts
        ]
        lines.append(f"    llm.return {', '.join(ret_ssas)} : {', '.join(ret_tys)}")
        lines.append("  }")

        stage_meta = {
            "name": stage_name,
            "role": stage_role,
            "inputs": stage_inputs_meta,
            "outputs": stage_outputs_meta,
        }
        return lines, stage_meta
