"""Logical time-axis propagation, module-stack layer tagging, and prefix stability analysis.

Borrows InferGen Section 5.1:
  - Propagates the logical sequence/time axis `T` through FX ATen ops without
    relying on model class names or attribute traversal.
  - Conservatively tracks prefix stability (`Val_v(x_{1:t+1})[i] == Val_v(x_{1:t})[i]`):
    token-local ops preserve stability; cross-token ops preserve stability only when
    causal structure (causal mask, causal left-padding, or causal scan) is verified.
  - Recovers `llm.layer` boundaries from `node.meta["nn_module_stack"]`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..frontend.transformers_bridge import mlir_dtype_from_str

_LAYER_STACK_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)(?:\.|$)")


@dataclass
class NodeTimeInfo:
    """Per-FX-node metadata derived from static graph analysis."""

    time_dim: int | None
    is_token_local: bool
    is_prefix_stable: bool
    layer_index: int | None
    shape: tuple[Any, ...] | None = None
    dtype: str | None = None


def extract_layer_index(node: Any) -> int | None:
    """Recovers `llm.layer` index from `torch.export` `nn_module_stack` metadata."""
    stack = node.meta.get("nn_module_stack")
    if not isinstance(stack, dict):
        return None
    for entry in reversed(list(stack.values())):
        path = entry[0] if isinstance(entry, tuple) and entry else str(entry)
        m = _LAYER_STACK_RE.search(path)
        if m:
            return int(m.group(1))
    return None


def _get_val_shape_dtype(node: Any) -> tuple[tuple[Any, ...] | None, str | None]:
    val = node.meta.get("val")
    if val is None:
        return None, None
    if hasattr(val, "shape") and hasattr(val, "dtype"):
        return tuple(val.shape), mlir_dtype_from_str(val.dtype)
    return None, None


def _is_symbolic_or_matches_seq(dim_val: Any, seq_sym: Any) -> bool:
    if seq_sym is None:
        return False
    if isinstance(dim_val, int) and isinstance(seq_sym, int):
        return dim_val == seq_sym
    if not isinstance(dim_val, int) and not isinstance(seq_sym, int):
        return str(dim_val) == str(seq_sym)
    return False


def _find_time_dim_by_sym(
    shape: tuple[Any, ...] | None,
    seq_sym: Any,
    fallback_dim: int | None = None,
) -> int | None:
    if shape is None:
        return fallback_dim
    if seq_sym is not None:
        matches = [
            i for i, d in enumerate(shape) if _is_symbolic_or_matches_seq(d, seq_sym)
        ]
        if len(matches) == 1:
            return matches[0]
        if fallback_dim is not None and fallback_dim in matches:
            return fallback_dim
        if matches:
            return matches[0]
    if fallback_dim is not None and 0 <= fallback_dim < len(shape):
        return fallback_dim
    return None


def _is_causal_mask_node(mask_node: Any, visited: set[Any] | None = None) -> tuple[bool, int | None]:
    """Checks whether an attention mask subgraph encodes a causal (or sliding-window) mask.

    Returns `(is_causal, window_size)` where `window_size=None` means full causal prefix.
    """
    if mask_node is None:
        return False, None
    if visited is None:
        visited = set()
    if mask_node in visited or not hasattr(mask_node, "op"):
        return False, None
    visited.add(mask_node)

    target = str(getattr(mask_node, "target", ""))
    # Direct causal mask constructors: tril / triu / masked_fill / where with arange comparisons
    if any(k in target for k in ("aten.tril", "aten.triu")):
        return True, None
    if any(k in target for k in ("aten.le", "aten.lt", "aten.ge", "aten.gt")):
        # Check for sliding window offset (`q_pos - k_pos < w` or `k_pos >= q_pos - w + 1`)
        window = _detect_window_constant(mask_node)
        return True, window
    if any(
        k in target
        for k in (
            "aten.where",
            "aten.masked_fill",
            "aten.expand",
            "aten.slice",
            "aten.unsqueeze",
            "aten.view",
            "aten.reshape",
            "aten.to",
            "aten.logical_and",
            "aten.bitwise_and",
            "aten.__and__",
            "aten.__or__",
            "aten.add",
            "aten.mul",
            "aten.index",
            "aten.copy",
            "aten.clone",
        )
    ):
        found_causal = False
        detected_window: int | None = None
        for arg in mask_node.args:
            if hasattr(arg, "op"):
                c, w = _is_causal_mask_node(arg, visited)
                if c:
                    found_causal = True
                if w is not None:
                    detected_window = w if detected_window is None else min(detected_window, w)
        return found_causal, detected_window
    return False, None


def _detect_window_constant(node: Any, depth: int = 0) -> int | None:
    if depth > 4 or not hasattr(node, "args"):
        return None
    target = str(getattr(node, "target", ""))
    if any(k in target for k in ("aten.sub", "aten.add", "aten.lt.Scalar", "aten.le.Scalar")):
        for arg in node.args:
            if isinstance(arg, int) and arg > 1:
                return arg
    for arg in node.args:
        if hasattr(arg, "op"):
            w = _detect_window_constant(arg, depth + 1)
            if w is not None:
                return w
    return None


def analyze_time_and_stability(
    exported_program: Any,
    *,
    time_axis: int = 1,
) -> dict[Any, NodeTimeInfo]:
    """Propagates logical time axis and prefix stability across an `ExportedProgram` FX graph."""
    from torch.export.graph_signature import InputKind

    graph = exported_program.graph
    user_input_names = {
        spec.arg.name
        for spec in exported_program.graph_signature.input_specs
        if spec.kind == InputKind.USER_INPUT
    }

    info: dict[Any, NodeTimeInfo] = {}
    seq_sym: Any = None

    # Pass 1: Identify sequence SymInt from primary user input
    for node in graph.nodes:
        if node.op == "placeholder" and node.name in user_input_names:
            shape, _ = _get_val_shape_dtype(node)
            if shape is not None and time_axis < len(shape):
                seq_sym = shape[time_axis]
                break

    # Pass 2: Topological forward propagation
    for node in graph.nodes:
        shape, dtype = _get_val_shape_dtype(node)
        layer_idx = extract_layer_index(node)

        if node.op == "placeholder":
            if node.name in user_input_names:
                tdim = _find_time_dim_by_sym(shape, seq_sym, fallback_dim=time_axis)
            else:
                tdim = None
            info[node] = NodeTimeInfo(
                time_dim=tdim,
                is_token_local=True,
                is_prefix_stable=True,
                layer_index=layer_idx,
                shape=shape,
                dtype=dtype,
            )
            continue

        if node.op != "call_function":
            info[node] = NodeTimeInfo(
                time_dim=None,
                is_token_local=True,
                is_prefix_stable=True,
                layer_index=layer_idx,
                shape=shape,
                dtype=dtype,
            )
            continue

        target = str(node.target)
        node_args = [a for a in node.args if hasattr(a, "op") and a in info]
        inputs_stable = all(info[a].is_prefix_stable for a in node_args)
        primary_tdim = info[node_args[0]].time_dim if node_args else None

        # Cross-token temporal contractions
        if "aten.scaled_dot_product_attention" in target:
            is_causal_kw = bool(node.kwargs.get("is_causal", False)) or (
                len(node.args) > 5 and bool(node.args[5])
            )
            attn_mask = node.args[3] if len(node.args) > 3 else node.kwargs.get("attn_mask")
            mask_causal, _ = _is_causal_mask_node(attn_mask) if attn_mask is not None else (False, None)
            # SDPA operates on [B, H, T, D] -> time dim is 2
            tdim = _find_time_dim_by_sym(shape, seq_sym, fallback_dim=2)
            info[node] = NodeTimeInfo(
                time_dim=tdim,
                is_token_local=False,
                is_prefix_stable=inputs_stable and (is_causal_kw or mask_causal),
                layer_index=layer_idx,
                shape=shape,
                dtype=dtype,
            )
            continue

        if "aten.conv1d" in target:
            # Standard 1D conv operates over last dim [B, C, T]
            tdim = _find_time_dim_by_sym(shape, seq_sym, fallback_dim=2)
            # Stability is verified during causal-padding check in region extractor;
            # mark conservative stable if input is stable and padded/causal.
            info[node] = NodeTimeInfo(
                time_dim=tdim,
                is_token_local=False,
                is_prefix_stable=inputs_stable,
                layer_index=layer_idx,
                shape=shape,
                dtype=dtype,
            )
            continue

        if "aten.cumsum" in target:
            dim_arg = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
            rank = len(shape) if shape is not None else 0
            norm_dim = dim_arg + rank if (isinstance(dim_arg, int) and dim_arg < 0) else dim_arg
            on_time = primary_tdim is not None and norm_dim == primary_tdim
            info[node] = NodeTimeInfo(
                time_dim=primary_tdim,
                is_token_local=not on_time,
                is_prefix_stable=inputs_stable,  # cumsum is inherently causal along dim
                layer_index=layer_idx,
                shape=shape,
                dtype=dtype,
            )
            continue

        # Reduction ops along the time axis break prefix stability!
        if any(k in target for k in ("aten.mean.dim", "aten.sum.dim_IntList", "aten.var_mean")):
            dims_arg = node.args[1] if len(node.args) > 1 else None
            rank = len(shape) if shape is not None else (len(info[node_args[0]].shape or ()) if node_args else 0)
            reduces_time = False
            if isinstance(dims_arg, (list, tuple)) and primary_tdim is not None:
                norm_dims = [d + rank if d < 0 else d for d in dims_arg if isinstance(d, int)]
                reduces_time = primary_tdim in norm_dims
            info[node] = NodeTimeInfo(
                time_dim=None if reduces_time else _find_time_dim_by_sym(shape, seq_sym, fallback_dim=primary_tdim),
                is_token_local=not reduces_time,
                is_prefix_stable=inputs_stable and not reduces_time,
                layer_index=layer_idx,
                shape=shape,
                dtype=dtype,
            )
            continue

        # Transpose / permute / unsqueeze / view / reshape: re-track time_dim
        if "aten.transpose.int" in target and len(node.args) >= 3 and primary_tdim is not None:
            rank = len(shape) if shape is not None else 0
            d0 = node.args[1] + rank if node.args[1] < 0 else node.args[1]
            d1 = node.args[2] + rank if node.args[2] < 0 else node.args[2]
            if primary_tdim == d0:
                tdim = d1
            elif primary_tdim == d1:
                tdim = d0
            else:
                tdim = primary_tdim
            info[node] = NodeTimeInfo(
                time_dim=tdim,
                is_token_local=True,
                is_prefix_stable=inputs_stable,
                layer_index=layer_idx,
                shape=shape,
                dtype=dtype,
            )
            continue

        if "aten.unsqueeze" in target and len(node.args) >= 2 and primary_tdim is not None:
            rank = len(shape) if shape is not None else 0
            u = node.args[1] + rank if node.args[1] < 0 else node.args[1]
            tdim = primary_tdim + 1 if u <= primary_tdim else primary_tdim
            info[node] = NodeTimeInfo(
                time_dim=tdim,
                is_token_local=True,
                is_prefix_stable=inputs_stable,
                layer_index=layer_idx,
                shape=shape,
                dtype=dtype,
            )
            continue

        # Default: token-local propagation via symbolic sequence dim matching
        tdim = _find_time_dim_by_sym(shape, seq_sym, fallback_dim=primary_tdim)
        info[node] = NodeTimeInfo(
            time_dim=tdim,
            is_token_local=True,
            is_prefix_stable=inputs_stable,
            layer_index=layer_idx,
            shape=shape,
            dtype=dtype,
        )

    return info
