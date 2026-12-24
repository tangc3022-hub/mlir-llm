"""High-level `llm.*` operator pattern lifting over rerolled FX loops.

Given the generic `LoopRerollResult` produced by Strategy-2 loop rerolling
(`analysis/loop_reroll.py`), this module inspects each verified `RerolledScanLoop`
(and any companion `RerolledTriangularLoop`) and lifts recognized mathematical
structures into high-level `llm` Dialect operators:

  - Chunked Gated Delta Rule (`llm.gdn_chunk` in prefill, `llm.gdn_recurrent` in decode):
    Automatically recovers the 5 canonical pre-chunk inputs `(query, key, value, g, beta)`
    and post-unpad output anchor `[B, seq, H_v, D_v]`, eliminating all static chunk padding,
    63-step triangular forward-substitution unrolling, and static K-chunk unrolling.
  - Generic unrecognized scan loops (`llm.recurrent_scan`):
    Preserves the verified steady-state iteration body (`steady_iter_nodes`) so any new
    recurrent architecture lowers automatically to MLIR `scf.for` with zero model code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..analysis.loop_reroll import (
    LoopRerollResult,
    RerolledScanLoop,
    RerolledTriangularLoop,
    _direct_inputs,
)


@dataclass(frozen=True)
class LiftedLoopRegion:
    """Result of lifting a rerolled scan loop into a high-level `llm` region."""

    kind: str  # "gdn" | "recurrent_scan"
    anchor_node: Any
    boundary_inputs: dict[str, Any]
    absorbed_nodes: tuple[Any, ...]
    carry_shape: tuple[int, ...]
    carry_dtype: str
    state_mode: str  # "gdn" | "linear_attn"
    scan_loop: RerolledScanLoop
    triangular_loop: RerolledTriangularLoop | None = None
    attrs: dict[str, Any] = field(default_factory=dict)


def _strip_single_input_ops(node: Any, allowed_substrings: tuple[str, ...]) -> Any:
    """Walks backward through single-operand view/cast/pad/transpose wrappers."""
    cur = node
    while hasattr(cur, "op") and cur.op == "call_function":
        tgt = str(cur.target)
        if any(s in tgt for s in allowed_substrings):
            if cur.args and hasattr(cur.args[0], "op"):
                cur = cur.args[0]
                continue
        break
    return cur


def _unwrap_l2norm_and_scale(node: Any) -> tuple[Any, bool, float]:
    """Traces backward past optional `q * scale` and L2 normalization `x * rsqrt(sum(x^2) + eps)`.

    Returns `(base_node, had_l2norm, eps)`.
    """
    cur = node
    # Optional scalar scaling `mul(x, scalar)` (e.g. `query * (head_dim ** -0.5)`)
    if hasattr(cur, "op") and cur.op == "call_function" and "aten.mul" in str(cur.target):
        if len(cur.args) >= 2 and hasattr(cur.args[0], "op") and isinstance(cur.args[1], (int, float)):
            cur = cur.args[0]

    # Optional L2 norm: `mul(x, rsqrt(add(sum(mul(x, x), [-1], True), eps)))`
    if hasattr(cur, "op") and cur.op == "call_function" and "aten.mul" in str(cur.target):
        if len(cur.args) >= 2 and hasattr(cur.args[0], "op") and hasattr(cur.args[1], "op"):
            a0, a1 = cur.args[0], cur.args[1]
            rsqrt_cand, base_cand = (a1, a0) if "aten.rsqrt" in str(a1.target) else (a0, a1)
            if "aten.rsqrt" in str(rsqrt_cand.target):
                eps = 1e-6
                add_n = rsqrt_cand.args[0]
                if hasattr(add_n, "op") and "aten.add" in str(add_n.target) and len(add_n.args) >= 2:
                    if isinstance(add_n.args[1], (int, float)):
                        eps = float(add_n.args[1])
                return base_cand, True, eps
    return cur, False, 1e-6


def _unwrap_to_transpose_gva(node: Any) -> Any:
    """Traces backward past `to.dtype`, `transpose(1, 2)`, and optional GVA `repeat_interleave`."""
    cur = _strip_single_input_ops(node, ("aten.to.", "aten.transpose", "aten.contiguous", "aten.clone"))
    if hasattr(cur, "op") and cur.op == "call_function" and "repeat_interleave" in str(cur.target):
        if cur.args and hasattr(cur.args[0], "op"):
            cur = cur.args[0]
    return cur


def _trace_forward_gdn_output(out_buf: Any) -> Any | None:
    """Traces forward from chunked `output_buf` past `reshape -> slice -> transpose -> to -> [cat]`."""
    # Find the post-loop reshape consuming `out_buf` (distinct from in-loop `select`s)
    reshape_users = [
        u for u in out_buf.users if u.op == "call_function" and ("aten.reshape" in str(u.target) or "aten.view" in str(u.target))
    ]
    if len(reshape_users) != 1:
        return None
    cur = reshape_users[0]

    # Walk forward through `slice` (unpad), `transpose(1, 2)`, `to.dtype`, and optional 1-arg `cat`
    for _ in range(6):
        live_users = [
            u for u in cur.users if u.op == "call_function" and "_assert_tensor_metadata" not in str(u.target)
        ]
        if len(live_users) != 1:
            break
        nxt = live_users[0]
        tgt = str(nxt.target)
        if any(k in tgt for k in ("aten.slice", "aten.transpose", "aten.to.", "aten.contiguous")):
            cur = nxt
            continue
        if "aten.cat" in tgt and nxt.args and isinstance(nxt.args[0], (list, tuple)) and len(nxt.args[0]) == 1:
            cur = nxt
            continue
        break
    return cur


def _collect_subgraph_between(
    anchor: Any,
    boundary_set: set[Any],
    extra_roots: list[Any],
) -> tuple[Any, ...]:
    """Collects all FX nodes reachable backward from `anchor` + `extra_roots` stopping at `boundary_set`."""
    visited: set[Any] = set()
    stack: list[Any] = [anchor] + list(extra_roots)
    while stack:
        cur = stack.pop()
        if cur in visited or cur in boundary_set:
            continue
        if not hasattr(cur, "op") or cur.op == "placeholder":
            continue
        visited.add(cur)
        for inp in _direct_inputs(cur):
            if inp not in visited and inp not in boundary_set and inp.op != "placeholder":
                stack.append(inp)
    return tuple(visited)


def _try_lift_gdn_chunk_loop(
    sl: RerolledScanLoop,
    tri_by_eye_add: dict[Any, RerolledTriangularLoop],
) -> LiftedLoopRegion | None:
    """Attempts to recognize and lift a chunked Gated Delta Rule scan loop into `llm.gdn_*`."""
    # 1. Verify steady-state loop body has the exact 4-matmul GDN chunk recurrence signature:
    #    v_new = new_values - k_cumdecay @ S
    #    out   = q @ S + intra_attn @ v_new
    #    S'    = S * chunk_decay + k^T @ v_new
    if len(sl.scanned_inputs) != 6 or len(sl.carry_shape) != 3:
        return None
    matmul_count = sum(1 for n in sl.steady_iter_nodes if "aten.matmul" in str(n.target))
    sub_count = sum(1 for n in sl.steady_iter_nodes if "aten.sub" in str(n.target))
    mul_count = sum(1 for n in sl.steady_iter_nodes if "aten.mul" in str(n.target))
    if matmul_count != 4 or sub_count < 1 or mul_count < 1:
        return None

    # 2. Classify the 6 scanned inputs by shape & producer structure:
    #    - 1 tensor with trailing (1, 1) -> `chunk_decay` (from `exp(select(cumsum, -1))`)
    #    - 1 tensor with trailing (C, C) -> `intra_chunk_attn` (from `matmul(q, k^T) * pairwise_decay`)
    #    - 4 tensors with trailing (C, D) -> `new_values`, `k_cumdecay`, `q_decayed`, `k_decayed`
    chunk_decay_node = None
    intra_attn_node = None
    cd_nodes: list[Any] = []
    non_scalar_srcs: list[Any] = []
    for src, _sdim in sl.scanned_inputs:
        val = src.meta.get("val")
        if not hasattr(val, "shape") or len(val.shape) != 5:
            return None
        d3, d4 = val.shape[3], val.shape[4]
        if d3 == 1 and d4 == 1:
            chunk_decay_node = src
        else:
            non_scalar_srcs.append(src)

    for src in non_scalar_srcs:
        val = src.meta["val"]
        d3, d4 = val.shape[3], val.shape[4]
        is_cc = isinstance(d3, int) and isinstance(d4, int) and d3 == d4 and d3 >= 4
        # Disambiguate `intra_chunk_attn = (q @ k^T) * pairwise_decay` even when `C == D`:
        # it is `aten.mul` with one `aten.matmul` input and no `aten.unsqueeze` input.
        is_intra_mul = (
            is_cc
            and "aten.mul" in str(src.target)
            and len(src.args) >= 2
            and any(hasattr(a, "target") and "aten.matmul" in str(a.target) for a in src.args[:2])
            and not any(
                hasattr(a, "target") and "aten.unsqueeze" in str(a.target) for a in src.args[:2]
            )
        )
        if is_intra_mul and intra_attn_node is None:
            intra_attn_node = src
        else:
            cd_nodes.append(src)

    if chunk_decay_node is None or intra_attn_node is None or len(cd_nodes) != 4:
        return None

    chunk_size = int(intra_attn_node.meta["val"].shape[3])

    # 3. Locate the companion triangular inverse `eye_add` feeding `new_values` & `k_cumdecay`
    tri_loop: RerolledTriangularLoop | None = None
    new_values_node = None
    k_cumdecay_node = None
    for n in cd_nodes:
        if "aten.matmul" in str(n.target) and len(n.args) >= 2:
            lhs, rhs = n.args[0], n.args[1]
            if lhs in tri_by_eye_add:
                tri_loop = tri_by_eye_add[lhs]
                # `new_values = inv @ v_beta` (rhs is reshape(mul(pad_v, unsqueeze(pad_beta))))
                # `k_cumdecay = inv @ decayed_k_beta` (rhs is mul(reshape(k_beta), exp(cumsum)))
                if "aten.reshape" in str(rhs.target):
                    new_values_node = n
                else:
                    k_cumdecay_node = n

    if tri_loop is None or new_values_node is None or k_cumdecay_node is None:
        return None

    # 4. Recover the 5 canonical pre-chunk inputs: (query, key, value, g, beta)
    # 4a. `g` from `chunk_decay -> unsqueeze -> unsqueeze -> exp -> select -> cumsum -> reshape -> pad -> to -> transpose`
    decay_pad = _strip_single_input_ops(
        chunk_decay_node,
        ("aten.unsqueeze", "aten.exp", "aten.select", "aten.cumsum", "aten.reshape", "aten.pad"),
    )
    g_node = _unwrap_to_transpose_gva(decay_pad)

    # 4b. `value` and `beta` from `new_values = inv @ reshape(mul(pad_v, unsqueeze(pad_beta)))`
    v_beta_mul = _strip_single_input_ops(new_values_node.args[1], ("aten.reshape",))
    if not (hasattr(v_beta_mul, "op") and "aten.mul" in str(v_beta_mul.target) and len(v_beta_mul.args) >= 2):
        return None
    m0, m1 = v_beta_mul.args[0], v_beta_mul.args[1]
    if "aten.unsqueeze" in str(m1.target):
        v_pad, beta_unsq = m0, m1
    elif "aten.unsqueeze" in str(m0.target):
        v_pad, beta_unsq = m1, m0
    else:
        return None
    v_node = _unwrap_to_transpose_gva(_strip_single_input_ops(v_pad, ("aten.pad",)))
    beta_node = _unwrap_to_transpose_gva(_strip_single_input_ops(beta_unsq, ("aten.unsqueeze", "aten.pad")))

    # 4c. `query` and `key` from `intra_chunk_attn = mul(matmul(reshape_q, transpose(reshape_k)), pairwise_decay)`
    if not ("aten.mul" in str(intra_attn_node.target) and len(intra_attn_node.args) >= 2):
        return None
    qk_mm = intra_attn_node.args[0] if "aten.matmul" in str(intra_attn_node.args[0].target) else intra_attn_node.args[1]
    if not (hasattr(qk_mm, "op") and "aten.matmul" in str(qk_mm.target) and len(qk_mm.args) >= 2):
        return None
    q_padded = _strip_single_input_ops(qk_mm.args[0], ("aten.reshape", "aten.pad"))
    k_padded = _strip_single_input_ops(qk_mm.args[1], ("aten.transpose", "aten.reshape", "aten.pad"))

    q_base, q_l2, q_eps = _unwrap_l2norm_and_scale(q_padded)
    k_base, k_l2, k_eps = _unwrap_l2norm_and_scale(k_padded)
    q_node = _unwrap_to_transpose_gva(q_base)
    k_node = _unwrap_to_transpose_gva(k_base)

    # 5. Trace forward from `sl.output_buf` to the post-unpad `[B, seq, H_v, D_v]` anchor node
    anchor = _trace_forward_gdn_output(sl.output_buf)
    if anchor is None:
        return None

    # Validate shapes of the 5 recovered inputs
    q_sh = getattr(q_node.meta.get("val"), "shape", None)
    k_sh = getattr(k_node.meta.get("val"), "shape", None)
    v_sh = getattr(v_node.meta.get("val"), "shape", None)
    if not (q_sh and k_sh and v_sh and len(q_sh) == 4 and len(k_sh) == 4 and len(v_sh) == 4):
        return None

    num_k_heads = int(k_sh[2])
    head_k_dim = int(k_sh[3])
    num_v_heads = int(v_sh[2])
    head_v_dim = int(v_sh[3])

    boundary = {
        "query": q_node,
        "key": k_node,
        "value": v_node,
        "g": g_node,
        "beta": beta_node,
    }
    absorbed = _collect_subgraph_between(
        anchor,
        boundary_set=set(boundary.values()),
        extra_roots=[sl.carry_final, sl.output_buf, *sl.copy_nodes, *tri_loop.copy_nodes],
    )

    return LiftedLoopRegion(
        kind="gdn",
        anchor_node=anchor,
        boundary_inputs=boundary,
        absorbed_nodes=absorbed,
        carry_shape=(num_v_heads, head_k_dim, head_v_dim),
        carry_dtype=sl.carry_dtype,
        state_mode="gdn",
        scan_loop=sl,
        triangular_loop=tri_loop,
        attrs={
            "chunk_size": chunk_size,
            "use_qk_l2norm": bool(q_l2 and k_l2),
            "eps": float(q_eps if q_l2 else k_eps),
            "num_k_heads": num_k_heads,
            "num_v_heads": num_v_heads,
            "head_k_dim": head_k_dim,
            "head_v_dim": head_v_dim,
        },
    )


def lift_rerolled_loops(
    reroll: LoopRerollResult,
    *,
    graph: Any = None,
    constant_lookup: dict[Any, Any] | None = None,
    certify: bool = True,
) -> list[LiftedLoopRegion]:
    """Lifts verified rerolled loops into high-level `llm` regions (GDN or generic scan).

    When `certify=True` and `graph` is provided, runs compile-time numerical
    certification against the captured FX subgraph and fails closed to generic
    `llm.recurrent_scan` on any semantic mismatch.
    """
    from .certification import certify_gdn_lifted_region

    tri_by_eye_add: dict[Any, RerolledTriangularLoop] = {
        tl.eye_add_node: tl for tl in reroll.triangular_loops if tl.eye_add_node is not None
    }

    lifted: list[LiftedLoopRegion] = []
    for sl in reroll.scan_loops:
        fallback_verdict: dict[str, Any] | None = None
        gdn = _try_lift_gdn_chunk_loop(sl, tri_by_eye_add)
        if gdn is not None:
            if certify and graph is not None:
                verdict = certify_gdn_lifted_region(
                    graph, gdn, constant_lookup=constant_lookup
                )
                if verdict.passed:
                    gdn.attrs["certification"] = verdict.to_dict()
                    lifted.append(gdn)
                    continue
                fallback_verdict = verdict.to_dict()
            else:
                lifted.append(gdn)
                continue

        # Generic fail-closed fallback: anchor at final `copy_` so all pre-loop scanned
        # inputs are already defined in topological order, aliasing `output_buf` to the scan result.
        boundary = {f"scan_in_{i}": src for i, (src, _) in enumerate(sl.scanned_inputs)}
        scan_anchor = sl.copy_nodes[-1] if sl.copy_nodes else sl.output_buf
        scan_attrs: dict[str, Any] = {
            "scan_dim": sl.scan_dim,
            "num_iters_traced": sl.num_iters,
            "output_buf_node": sl.output_buf,
        }
        if fallback_verdict is not None:
            scan_attrs["certification_fallback"] = fallback_verdict
        lifted.append(
            LiftedLoopRegion(
                kind="recurrent_scan",
                anchor_node=scan_anchor,
                boundary_inputs=boundary,
                absorbed_nodes=sl.absorbed_nodes,
                carry_shape=sl.carry_shape,
                carry_dtype=sl.carry_dtype,
                state_mode="linear_attn",
                scan_loop=sl,
                attrs=scan_attrs,
            )
        )
    return lifted
