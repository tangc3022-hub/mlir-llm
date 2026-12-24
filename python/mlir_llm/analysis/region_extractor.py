"""InferGen-inspired BuildStep region extraction and state contract derivation.

Implements:
  - Cross-token region discovery (`scaled_dot_product_attention`, causal `conv1d`,
    causal `cumsum` / recurrent scan) directly from an ATen FX graph.
  - Backward KV-producer tracing past GQA `repeat_kv` (`reshape`/`expand`/`unsqueeze`)
    so true minimal KV head counts and cross-branch/cross-layer KV sharing are
    discovered automatically without `config.json`.
  - Producer-keyed state deduplication & union of consumer retention windows (§6.1).
  - Per-state recoverability & joint prefix recoverability `R(S) = ∩ R_i(S_i)` (§6.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import StateSpec
from ..frontend.transformers_bridge import mlir_dtype_from_str
from .loop_reroll import detect_unrolled_loops
from .time_coord import NodeTimeInfo, _is_causal_mask_node, analyze_time_and_stability


@dataclass(frozen=True)
class CrossTokenRegion:
    """A certified cross-token region extracted from the FX graph."""

    region_id: str
    kind: str  # "attention" | "causal_conv1d" | "recurrent_scan"
    anchor_node: Any
    absorbed_nodes: tuple[Any, ...]
    boundary_inputs: dict[str, Any]
    state_id: str
    layer_index: int | None
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class StateContract:
    """Producer-keyed persistent state contract derived from the computation graph."""

    state_id: str
    producer_key: str
    state_spec: StateSpec
    retention_window: int | None  # None => full prefix; int => bounded window w
    recoverability: str  # "any_prefix" | "snapshot_only" | "block_boundary"
    consumers: list[str] = field(default_factory=list)

    @property
    def is_truncatable(self) -> bool:
        return self.recoverability == "any_prefix"

    @property
    def infergen_recoverability(self) -> str:
        if self.recoverability == "any_prefix":
            return "truncatable"
        if self.recoverability == "block_boundary":
            return "block_truncatable"
        return "length_bound"

    @property
    def representation(self) -> str:
        if self.state_spec.kind == "kv_cache":
            return "kv_ring_window" if self.retention_window is not None else "kv_prefix"
        if self.state_spec.kind == "conv_state":
            return "conv_ring_window"
        return "recurrent"

    @property
    def eviction_policy(self) -> str:
        if self.state_spec.kind == "kv_cache":
            return "sliding_window_ring" if self.retention_window is not None else "none"
        if self.state_spec.kind == "conv_state":
            return "conv_shift_ring"
        return "in_place_overwrite"

    def to_dict(self) -> dict[str, Any]:
        d = self.state_spec.to_dict()
        d["state_id"] = self.state_id
        d["producer_key"] = self.producer_key
        d["representation"] = self.representation
        d["retention"] = (
            "prefix"
            if self.retention_window is None
            else ("window" if self.state_spec.kind in ("kv_cache", "conv_state") else "fixed")
        )
        d["retention_window"] = (
            "full_prefix" if self.retention_window is None else self.retention_window
        )
        d["recoverability"] = self.recoverability
        d["infergen_recoverability"] = self.infergen_recoverability
        d["truncatable"] = self.is_truncatable
        d["truncate"] = "slice_prefix" if self.is_truncatable else "reject"
        d["eviction_policy"] = self.eviction_policy
        d["token_axis"] = 3 if self.state_spec.kind == "kv_cache" else None
        d["consumers"] = list(self.consumers)
        return d


@dataclass
class GraphAnalysisResult:
    """Complete InferGen-style analysis of a captured FX `ExportedProgram`."""

    node_info: dict[Any, NodeTimeInfo]
    regions: list[CrossTokenRegion]
    state_contracts: list[StateContract]
    joint_recoverability: str
    layer_indices: list[int]
    param_key_map: dict[Any, str]
    user_input_nodes: list[Any]
    output_node: Any
    infergen_recoverability: str = "truncatable"
    truncatable: bool = True
    certifications: list[dict[str, Any]] = field(default_factory=list)


def _trace_past_repeat_kv(node: Any) -> tuple[Any, list[Any]]:
    """Traces backward past GQA repeat_kv (`reshape` <- `expand` <- `unsqueeze`).

    Returns `(canonical_producer, absorbed_repeat_nodes)`.
    Only absorbs pure single-use broadcast/view nodes introduced solely for GQA expansion.
    """
    absorbed: list[Any] = []
    cur = node
    while hasattr(cur, "op") and cur.op == "call_function":
        target = str(cur.target)
        if any(
            k in target
            for k in (
                "aten.reshape",
                "aten.view",
                "aten.expand",
                "aten.unsqueeze",
                "aten.repeat_interleave",
            )
        ):
            parent = cur.args[0]
            if not hasattr(parent, "op"):
                break
            p_val = parent.meta.get("val")
            c_val = cur.meta.get("val")
            if p_val is None or c_val is None or not hasattr(p_val, "shape"):
                break
            # Stop once we reach a 4D tensor [B, kv_heads, T, head_dim] whose parent is NOT 4D/5D expansion
            # Specifically: `reshape(1, H_q, T, D) <- expand(1, H_kv, G, T, D) <- unsqueeze(1, H_kv, 1, T, D)`
            # lands cleanly on the 4D `[1, H_kv, T, D]` producer!
            if len(c_val.shape) == 4 and len(p_val.shape) == 5:
                absorbed.append(cur)
                cur = parent
                continue
            if len(c_val.shape) == 5 and len(p_val.shape) in (4, 5):
                absorbed.append(cur)
                cur = parent
                continue
            if "repeat_interleave" in target and len(c_val.shape) == 4 and len(p_val.shape) == 4:
                absorbed.append(cur)
                cur = parent
                continue
        break
    return cur, absorbed


def _trace_causal_conv1d_pad(x_node: Any) -> tuple[Any, list[Any], int]:
    """Detects causal left-only padding (`aten.pad` / `aten.constant_pad_nd`) feeding `conv1d`."""
    absorbed: list[Any] = []
    cur = x_node
    left_pad = 0
    if hasattr(cur, "op") and cur.op == "call_function":
        target = str(cur.target)
        if ("aten.constant_pad_nd" in target or "aten.pad." in target) and len(cur.args) >= 2:
            pad = cur.args[1]
            if isinstance(pad, (list, tuple)) and len(pad) >= 2 and pad[0] > 0 and pad[1] == 0:
                left_pad = int(pad[0])
                absorbed.append(cur)
                cur = cur.args[0]
    return cur, absorbed, left_pad


def _merge_retention(
    existing: int | None, incoming: int | None
) -> int | None:
    """Producer-keyed retention union (InferGen §6.1): full prefix dominates bounded window."""
    if existing is None or incoming is None:
        return None
    return max(existing, incoming)


def analyze_exported_program(
    exported_program: Any,
    *,
    time_axis: int = 1,
    strip_param_prefix: str = "m.",
    add_param_prefix: str = "",
) -> GraphAnalysisResult:
    """Runs InferGen-style BuildStep analysis on a `torch.export.ExportedProgram`."""
    from torch.export.graph_signature import InputKind

    graph = exported_program.graph
    node_info = analyze_time_and_stability(exported_program, time_axis=time_axis)

    # Map placeholder nodes -> clean Safetensors weight keys
    target_by_name = {
        spec.arg.name: spec.target
        for spec in exported_program.graph_signature.input_specs
        if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER)
    }
    user_input_names = [
        spec.arg.name
        for spec in exported_program.graph_signature.input_specs
        if spec.kind == InputKind.USER_INPUT
    ]

    param_key_map: dict[Any, str] = {}
    constant_lookup: dict[Any, Any] = {}
    state_dict = getattr(exported_program, "state_dict", {}) or {}
    ep_constants = getattr(exported_program, "constants", {}) or {}
    const_targets = {
        spec.arg.name: spec.target
        for spec in exported_program.graph_signature.input_specs
        if spec.kind not in (InputKind.USER_INPUT,)
    }
    user_input_nodes: list[Any] = []
    output_node = None
    seen_layers: set[int] = set()

    for node in graph.nodes:
        lidx = node_info[node].layer_index
        if lidx is not None:
            seen_layers.add(lidx)
        if node.op == "placeholder":
            if node.name in const_targets:
                orig_target = const_targets[node.name]
                if orig_target in state_dict:
                    constant_lookup[node] = state_dict[orig_target]
                elif orig_target in ep_constants:
                    constant_lookup[node] = ep_constants[orig_target]
            if node.name in target_by_name:
                raw_key = target_by_name[node.name]
                if strip_param_prefix and raw_key.startswith(strip_param_prefix):
                    raw_key = raw_key[len(strip_param_prefix) :]
                if add_param_prefix and not raw_key.startswith(add_param_prefix):
                    raw_key = f"{add_param_prefix}{raw_key}"
                param_key_map[node] = raw_key
            elif node.name in user_input_names:
                user_input_nodes.append(node)
        elif node.op == "output":
            output_node = node

    from ..passes.certification import (
        certify_attention_region,
        certify_causal_conv1d_region,
    )

    regions: list[CrossTokenRegion] = []
    contracts_by_producer: dict[str, StateContract] = {}
    certifications: list[dict[str, Any]] = []
    region_counter = 0

    # Pass 1: Detect Attention & Causal Conv1d contractions first
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        target = str(node.target)
        ninfo = node_info[node]
        layer_idx = ninfo.layer_index if ninfo.layer_index is not None else len(regions)

        # 1. Attention contraction (`aten.scaled_dot_product_attention`)
        if "aten.scaled_dot_product_attention" in target:
            q_node, k_raw, v_raw = node.args[0], node.args[1], node.args[2]
            attn_mask = (
                node.args[3]
                if len(node.args) > 3
                else node.kwargs.get("attn_mask")
            )
            is_causal_kw = bool(node.kwargs.get("is_causal", False)) or (
                len(node.args) > 5 and bool(node.args[5])
            )
            mask_causal, window_size = (
                _is_causal_mask_node(attn_mask)
                if attn_mask is not None
                else (False, None)
            )
            is_causal = is_causal_kw or mask_causal
            if not is_causal:
                continue  # Non-causal attention (e.g. ViT) does not create KV cache state

            k_prod, k_abs = _trace_past_repeat_kv(k_raw)
            v_prod, v_abs = _trace_past_repeat_kv(v_raw)

            k_shape = node_info[k_prod].shape
            q_shape = node_info[q_node].shape
            k_dtype = node_info[k_prod].dtype or "bf16"
            kv_heads = int(k_shape[1]) if (k_shape and len(k_shape) == 4) else 1
            head_dim = int(k_shape[3]) if (k_shape and len(k_shape) == 4) else 64
            q_heads = int(q_shape[1]) if (q_shape and len(q_shape) == 4) else kv_heads

            if window_size is not None:
                kv_mode = "sliding_window"
                attn_mode = "sliding_window"
            elif q_heads != kv_heads:
                kv_mode = "dense"
                attn_mode = "gqa"
            else:
                kv_mode = "dense"
                attn_mode = "dense"

            # Producer-keyed sharing: identical (k_prod, v_prod) share one KV bank!
            producer_key = f"kv:{k_prod.name}:{v_prod.name}"
            region_id = f"region_{region_counter}"
            region_counter += 1

            if producer_key in contracts_by_producer:
                contract = contracts_by_producer[producer_key]
                contract.retention_window = _merge_retention(
                    contract.retention_window, window_size
                )
                # Upgrade mode to dense if any consumer requires full prefix
                if contract.retention_window is None and contract.state_spec.mode == "sliding_window":
                    contract.state_spec = StateSpec(
                        layer_index=contract.state_spec.layer_index,
                        kind="kv_cache",
                        mode="dense",
                        heads=kv_heads,
                        head_dim=head_dim,
                        dtype=k_dtype,
                    )
                    contract.recoverability = "any_prefix"
                contract.consumers.append(region_id)
                state_id = contract.state_id
            else:
                state_id = f"kv_state_{len(contracts_by_producer)}"
                spec = StateSpec(
                    layer_index=layer_idx,
                    kind="kv_cache",
                    mode=kv_mode,
                    heads=kv_heads,
                    head_dim=head_dim,
                    dtype=k_dtype,
                    window_size=window_size,
                )
                recoverability = (
                    "snapshot_only" if window_size is not None else "any_prefix"
                )
                contracts_by_producer[producer_key] = StateContract(
                    state_id=state_id,
                    producer_key=producer_key,
                    state_spec=spec,
                    retention_window=window_size,
                    recoverability=recoverability,
                    consumers=[region_id],
                )

            scale = node.kwargs.get("scale")
            attn_reg = CrossTokenRegion(
                region_id=region_id,
                kind="attention",
                anchor_node=node,
                absorbed_nodes=tuple(k_abs + v_abs + [node]),
                boundary_inputs={"query": q_node, "key": k_prod, "value": v_prod},
                state_id=state_id,
                layer_index=ninfo.layer_index,
                attrs={
                    "mode": attn_mode,
                    "causal": True,
                    "scale": float(scale) if scale is not None else None,
                    "window_size": window_size,
                    "q_heads": q_heads,
                    "kv_heads": kv_heads,
                    "head_dim": head_dim,
                },
            )
            attn_cert = certify_attention_region(attn_reg).to_dict()
            attn_cert["region_id"] = region_id
            attn_reg.attrs["certification"] = attn_cert
            certifications.append(attn_cert)
            regions.append(attn_reg)
            continue

        # 2. Causal Conv1d contraction (`aten.conv1d`)
        if "aten.conv1d" in target:
            x_raw = node.args[0]
            w_node = node.args[1]
            b_node = node.args[2] if len(node.args) > 2 else None
            w_shape = node_info[w_node].shape if w_node in node_info else None
            if not w_shape or len(w_shape) != 3:
                continue
            channels = int(w_shape[0])
            kernel_size = int(w_shape[2])
            if kernel_size <= 1:
                continue  # 1x1 conv is purely token-local

            x_prod, pad_abs, left_pad = _trace_causal_conv1d_pad(x_raw)
            padding_arg = node.args[4] if len(node.args) > 4 else [0]
            sym_pad = padding_arg[0] if isinstance(padding_arg, (list, tuple)) else int(padding_arg)
            is_causal_conv = (left_pad == kernel_size - 1) or (sym_pad == kernel_size - 1)
            if not is_causal_conv:
                continue

            # If symmetric padding was used followed by slice(..., :-pad), absorb the slice too
            anchor = node
            extra_abs: list[Any] = []
            if sym_pad == kernel_size - 1 and len(node.users) == 1:
                only_user = next(iter(node.users))
                if "aten.slice" in str(only_user.target):
                    anchor = only_user
                    extra_abs.append(only_user)

            x_dtype = node_info[x_prod].dtype or "bf16"
            producer_key = f"conv:{x_prod.name}:k{kernel_size}"
            region_id = f"region_{region_counter}"
            boundary = {"input": x_prod, "weight": w_node}
            if b_node is not None and hasattr(b_node, "op"):
                boundary["bias"] = b_node
            cand_conv_reg = CrossTokenRegion(
                region_id=region_id,
                kind="causal_conv1d",
                anchor_node=anchor,
                absorbed_nodes=tuple(pad_abs + [node] + extra_abs),
                boundary_inputs=boundary,
                state_id="",
                layer_index=ninfo.layer_index,
                attrs={"kernel_size": kernel_size, "channels": channels},
            )
            conv_verdict = certify_causal_conv1d_region(
                graph, cand_conv_reg, constant_lookup=constant_lookup
            )
            conv_cert = conv_verdict.to_dict()
            conv_cert["region_id"] = region_id
            certifications.append(conv_cert)
            if not conv_verdict.passed:
                # Fail-closed: preserve raw ATen pad + conv1d ops in graph
                continue

            region_counter += 1
            state_id = f"conv_state_{len(contracts_by_producer)}"
            spec = StateSpec(
                layer_index=layer_idx,
                kind="conv_state",
                kernel_size=kernel_size,
                channels=channels,
                dtype=x_dtype,
            )
            contracts_by_producer[producer_key] = StateContract(
                state_id=state_id,
                producer_key=producer_key,
                state_spec=spec,
                retention_window=kernel_size,
                recoverability="snapshot_only",
                consumers=[region_id],
            )
            regions.append(
                CrossTokenRegion(
                    region_id=region_id,
                    kind="causal_conv1d",
                    anchor_node=anchor,
                    absorbed_nodes=tuple(pad_abs + [node] + extra_abs),
                    boundary_inputs=boundary,
                    state_id=state_id,
                    layer_index=ninfo.layer_index,
                    attrs={
                        "kernel_size": kernel_size,
                        "channels": channels,
                        "certification": conv_cert,
                    },
                )
            )
            continue

    # Pass 1b: Strategy-2 Loop Rerolling & High-Level Pattern Lifting
    # Detects unrolled scan loops (`for i in range(K)`) and triangular loops (`for i in range(1, C)`),
    # lifting recognized GDN patterns (`kind="gdn"`) and preserving generic rerolled loops (`kind="recurrent_scan"`).
    from ..passes.pattern_lifting import lift_rerolled_loops

    reroll_result = detect_unrolled_loops(graph)
    lifted_loops = lift_rerolled_loops(
        reroll_result,
        graph=graph,
        constant_lookup=constant_lookup,
        certify=True,
    )
    reroll_absorbed_all: set[Any] = set()
    for ll in lifted_loops:
        ninfo = node_info.get(ll.anchor_node)
        layer_idx = (
            ninfo.layer_index
            if (ninfo is not None and ninfo.layer_index is not None)
            else len(regions)
        )
        region_id = f"region_{region_counter}"
        region_counter += 1
        if "certification" in ll.attrs:
            c_rec = dict(ll.attrs["certification"])
            c_rec["region_id"] = region_id
            certifications.append(c_rec)
        elif "certification_fallback" in ll.attrs:
            c_rec = dict(ll.attrs["certification_fallback"])
            c_rec["region_id"] = region_id
            c_rec["fallback_to"] = "llm.recurrent_scan"
            certifications.append(c_rec)
        state_id = f"rec_state_{len(contracts_by_producer)}"
        producer_key = f"{ll.kind}:{ll.anchor_node.name}"
        spec = StateSpec(
            layer_index=layer_idx,
            kind="recurrent_state",
            mode=ll.state_mode,
            shape=ll.carry_shape,
            dtype=ll.carry_dtype,
        )
        contracts_by_producer[producer_key] = StateContract(
            state_id=state_id,
            producer_key=producer_key,
            state_spec=spec,
            retention_window=1,
            recoverability="snapshot_only",
            consumers=[region_id],
        )
        reg_attrs = dict(ll.attrs)
        reg_attrs["rerolled_loop"] = ll.scan_loop
        if ll.triangular_loop is not None:
            reg_attrs["triangular_loop"] = ll.triangular_loop
        regions.append(
            CrossTokenRegion(
                region_id=region_id,
                kind=ll.kind,
                anchor_node=ll.anchor_node,
                absorbed_nodes=ll.absorbed_nodes,
                boundary_inputs=ll.boundary_inputs,
                state_id=state_id,
                layer_index=ninfo.layer_index if ninfo is not None else None,
                attrs=reg_attrs,
            )
        )
        reroll_absorbed_all.update(ll.absorbed_nodes)

    # Pass 1c: Symbolic `higher_order.scan` loops lifted by `lift_ast_recurrence_loops`
    import operator

    for node in graph.nodes:
        if node.op != "call_function" or (
            str(node.target) != "scan" and "higher_order.scan" not in str(node.target)
        ):
            continue
        if len(node.args) < 3:
            continue
        body_attr, init_list, xs_list = node.args[0], list(node.args[1]), list(node.args[2])
        extra_list = list(node.args[3]) if len(node.args) > 3 else []
        if not init_list or not xs_list or getattr(body_attr, "op", None) != "get_attr":
            continue
        owning_gm = getattr(exported_program, "graph_module", graph.owning_module)
        body_gm = getattr(owning_gm, body_attr.target, None)
        if body_gm is None or len(init_list) != 1:
            continue

        init_val = init_list[0].meta.get("val")
        if init_val is None or not hasattr(init_val, "shape"):
            continue
        carry_shape = tuple(int(d) for d in init_val.shape[1:]) or (1,)
        carry_dtype = mlir_dtype_from_str(init_val.dtype)

        # Unwrap leading `movedim(src, scan_dim, 0)` on each scanned stream
        scan_dim = time_axis
        hop_absorbed: list[Any] = [body_attr, node]
        stream_sources: list[Any] = []
        for x_n in xs_list:
            if (
                getattr(x_n, "op", None) == "call_function"
                and "aten.movedim" in str(x_n.target)
                and len(x_n.args) >= 3
                and x_n.args[2] == 0
            ):
                scan_dim = int(x_n.args[1])
                hop_absorbed.append(x_n)
                stream_sources.append(x_n.args[0])
            else:
                scan_dim = 0
                stream_sources.append(x_n)

        # Locate stacked output `getitem(scan, 1)` and optional `movedim(getitem_1, 0, out_dim)`
        out_getitem = None
        for u in node.users:
            if u.target is operator.getitem and len(u.args) == 2:
                hop_absorbed.append(u)
                if u.args[1] == len(init_list):
                    out_getitem = u
        if out_getitem is None:
            continue

        anchor = out_getitem
        if len(out_getitem.users) == 1:
            only_u = next(iter(out_getitem.users))
            if (
                only_u.op == "call_function"
                and "aten.movedim" in str(only_u.target)
                and len(only_u.args) >= 3
                and only_u.args[1] == 0
            ):
                anchor = only_u
                hop_absorbed.append(only_u)

        ninfo = node_info.get(anchor) or node_info.get(node)
        layer_idx = (
            ninfo.layer_index
            if (ninfo is not None and ninfo.layer_index is not None)
            else len(regions)
        )
        region_id = f"region_{region_counter}"
        region_counter += 1
        state_id = f"rec_state_{len(contracts_by_producer)}"
        producer_key = f"hop_scan:{anchor.name}"
        spec = StateSpec(
            layer_index=layer_idx,
            kind="recurrent_state",
            mode="linear_attn",
            shape=carry_shape,
            dtype=carry_dtype,
        )
        contracts_by_producer[producer_key] = StateContract(
            state_id=state_id,
            producer_key=producer_key,
            state_spec=spec,
            retention_window=1,
            recoverability="snapshot_only",
            consumers=[region_id],
        )
        boundary: dict[str, Any] = {
            f"stream_{i}": s_n for i, s_n in enumerate(stream_sources)
        }
        for e_i, e_n in enumerate(extra_list):
            if hasattr(e_n, "op") and e_n not in param_key_map:
                boundary[f"extra_{e_i}"] = e_n

        regions.append(
            CrossTokenRegion(
                region_id=region_id,
                kind="recurrent_scan",
                anchor_node=anchor,
                absorbed_nodes=tuple(hop_absorbed),
                boundary_inputs=boundary,
                state_id=state_id,
                layer_index=ninfo.layer_index if ninfo is not None else None,
                attrs={
                    "hop_scan_body": body_gm,
                    "hop_extra_nodes": tuple(extra_list),
                    "num_streams": len(stream_sources),
                    "scan_dim": scan_dim,
                    "carry_shape": carry_shape,
                },
            )
        )
        reroll_absorbed_all.update(hop_absorbed)

    # Compute nodes reachable from output after replacing Attention/Conv1d/Lifted-Loop boundaries
    # so mask-only helpers (e.g. packed-sequence document-ID cumsum) or intra-chunk cumsums
    # already absorbed into lifted GDN regions are not misclassified as duplicate recurrent states.
    anchor_map = {r.anchor_node: r for r in regions}
    live_after_attn: set[Any] = set()
    worklist: list[Any] = [output_node] if output_node is not None else []
    if output_node is not None:
        live_after_attn.add(output_node)
    while worklist:
        cur = worklist.pop()
        if cur in anchor_map:
            for bn in anchor_map[cur].boundary_inputs.values():
                if hasattr(bn, "op") and bn not in live_after_attn:
                    live_after_attn.add(bn)
                    worklist.append(bn)
            continue
        for arg in cur.args:
            if hasattr(arg, "op") and arg not in live_after_attn:
                live_after_attn.add(arg)
                worklist.append(arg)
            elif isinstance(arg, (list, tuple)):
                for sub in arg:
                    if hasattr(sub, "op") and sub not in live_after_attn:
                        live_after_attn.add(sub)
                        worklist.append(sub)

    # Pass 2: Explicit causal recurrence / scan (`aten.cumsum` along time axis) on live dataflow
    for node in graph.nodes:
        if node.op != "call_function" or node not in live_after_attn or node in reroll_absorbed_all:
            continue
        target = str(node.target)
        ninfo = node_info[node]
        if "aten.cumsum" in target and not ninfo.is_token_local:
            layer_idx = ninfo.layer_index if ninfo.layer_index is not None else len(regions)
            x_prod = node.args[0]
            x_shape = node_info[x_prod].shape
            x_dtype = node_info[x_prod].dtype or "f32"
            tdim = node_info[x_prod].time_dim
            # Fixed carry shape = tensor shape without batch (0) and time axis
            carry_dims = tuple(
                int(d)
                for i, d in enumerate(x_shape or ())
                if i != 0 and i != tdim and isinstance(d, int)
            )
            if not carry_dims:
                carry_dims = (1,)

            producer_key = f"rec:{x_prod.name}"
            region_id = f"region_{region_counter}"
            region_counter += 1
            state_id = f"rec_state_{len(contracts_by_producer)}"
            spec = StateSpec(
                layer_index=layer_idx,
                kind="recurrent_state",
                mode="linear_attn",
                shape=carry_dims,
                dtype=x_dtype,
            )
            contracts_by_producer[producer_key] = StateContract(
                state_id=state_id,
                producer_key=producer_key,
                state_spec=spec,
                retention_window=1,
                recoverability="snapshot_only",
                consumers=[region_id],
            )
            regions.append(
                CrossTokenRegion(
                    region_id=region_id,
                    kind="recurrent_scan",
                    anchor_node=node,
                    absorbed_nodes=(node,),
                    boundary_inputs={"input": x_prod},
                    state_id=state_id,
                    layer_index=ninfo.layer_index,
                    attrs={"mode": "linear_attn", "carry_shape": carry_dims},
                )
            )

    state_contracts = list(contracts_by_producer.values())
    all_truncatable = all(c.is_truncatable for c in state_contracts)
    joint_recoverability = "any_prefix" if all_truncatable else "snapshot_only"
    infergen_rec = "truncatable" if all_truncatable else "length_bound"

    return GraphAnalysisResult(
        node_info=node_info,
        regions=regions,
        state_contracts=state_contracts,
        joint_recoverability=joint_recoverability,
        layer_indices=sorted(seen_layers),
        param_key_map=param_key_map,
        user_input_nodes=user_input_nodes,
        output_node=output_node,
        infergen_recoverability=infergen_rec,
        truncatable=all_truncatable,
        certifications=certifications,
    )
