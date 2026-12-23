"""General Strategy-2 FX Loop Rerolling & Static-to-Symbolic Generalization.

Recovers structured recurrence from arbitrary unmodified PyTorch models whose
Python `for` loops (e.g. Qwen3.5 Gated Delta Net chunk/token scans and triangular
forward substitution) cannot be traced directly with symbolic `seq_len`:

  1. Capture a fixed small-K static FX graph (e.g. K=3 chunks, T=130 with non-zero
     remainder pad=62) so `torch.export` succeeds with zero model code changes.
  2. `detect_unrolled_loops(graph)` discovers both:
     - Uniform-stride scan loops (`copy_(select(out_buf, dim, i), val_i)` for i=0..K-1)
       and automatically identifies the cross-iteration carry state chain
       (`carry_init -> carry_0 -> ... -> carry_{K-1}`), scanned inputs, and
       verifies steady-state structural isomorphism (`B_1 ≅ B_2`, immune to step-0
       zero-state constant folding).
     - Affine-indexed triangular in-place loops (`copy_(slice(select(buf, r, i), c, 0, i), val_i)`
       for i=1..C-1), collapsing 63+ unrolled steps into a single structured loop.
  3. `generalize_static_fx_graph(ep, trace_seq_len)` eliminates no-op splits,
     rewrites literal `trace_seq_len` reshapes/views to dynamic `-1`, and promotes
     concrete sequence dimensions in `FakeTensor` metadata to symbolic `SymInt`
     so `torch-mlir` `FxImporter` emits fully dynamic `?` MLIR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..frontend.transformers_bridge import mlir_dtype_from_str


@dataclass(frozen=True)
class RerolledTriangularLoop:
    """An unrolled affine-indexed triangular loop (`for i in range(start, end)`)."""

    target_buf: Any
    row_dim: int
    col_dim: int
    start: int
    end: int
    copy_nodes: tuple[Any, ...]
    absorbed_nodes: tuple[Any, ...]
    eye_add_node: Any | None = None  # `target_buf + eye(end)` if present


@dataclass(frozen=True)
class RerolledScanLoop:
    """An unrolled uniform-stride scan loop (`for i in range(K)`) with carry state."""

    output_buf: Any
    scan_dim: int
    num_iters: int
    scanned_inputs: tuple[tuple[Any, int], ...]  # ((tensor_node, slice_dim), ...)
    carry_init: Any
    carry_final: Any
    carry_shape: tuple[int, ...]  # without batch dim 0
    carry_dtype: str
    steady_iter_index: int
    steady_iter_nodes: tuple[Any, ...]
    steady_iter_carry_in: Any
    steady_iter_carry_out: Any
    steady_iter_out_val: Any
    steady_iter_select_nodes: tuple[Any, ...]
    copy_nodes: tuple[Any, ...]
    absorbed_nodes: tuple[Any, ...]
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoopRerollResult:
    """All unrolled loops discovered and verified on an FX graph."""

    scan_loops: list[RerolledScanLoop] = field(default_factory=list)
    triangular_loops: list[RerolledTriangularLoop] = field(default_factory=list)


def _walk_node_args(arg: Any, out: list[Any]) -> None:
    if hasattr(arg, "op"):
        out.append(arg)
    elif isinstance(arg, (list, tuple)):
        for x in arg:
            _walk_node_args(x, out)
    elif isinstance(arg, dict):
        for v in arg.values():
            _walk_node_args(v, out)


def _direct_inputs(node: Any) -> list[Any]:
    out: list[Any] = []
    for a in node.args:
        _walk_node_args(a, out)
    for v in node.kwargs.values():
        _walk_node_args(v, out)
    return out


def _match_select_view(node: Any) -> tuple[Any, int, int] | None:
    """Matches `aten.select.int(buf, dim, idx)` -> `(buf, dim, idx)`."""
    if not hasattr(node, "op") or node.op != "call_function":
        return None
    if "aten.select.int" not in str(node.target) or len(node.args) < 3:
        return None
    buf, dim, idx = node.args[0], node.args[1], node.args[2]
    if hasattr(buf, "op") and isinstance(dim, int) and isinstance(idx, int):
        return buf, dim, idx
    return None


def _match_triangular_dst(node: Any) -> tuple[Any, int, int, int] | None:
    """Matches `aten.slice.Tensor(aten.select.int(buf, row_dim, i), col_dim, 0, i)`."""
    if not hasattr(node, "op") or node.op != "call_function":
        return None
    if "aten.slice.Tensor" not in str(node.target) or len(node.args) < 4:
        return None
    sel_node, col_dim, start, end = node.args[0], node.args[1], node.args[2], node.args[3]
    if not (isinstance(col_dim, int) and start == 0 and isinstance(end, int)):
        return None
    sel = _match_select_view(sel_node)
    if sel is None:
        return None
    buf, row_dim, idx = sel
    if idx != end:
        return None
    return buf, row_dim, col_dim, idx


def _backward_cone_within(
    roots: list[Any],
    *,
    min_order: int,
    node_order: dict[Any, int],
    stop_at: set[Any] | None = None,
) -> set[Any]:
    """Collects all nodes in the backward dependency cone with topological index >= min_order."""
    stop = stop_at or set()
    visited: set[Any] = set()
    stack = list(roots)
    while stack:
        cur = stack.pop()
        if cur in visited or cur in stop:
            continue
        if node_order.get(cur, -1) < min_order:
            continue
        visited.add(cur)
        for inp in _direct_inputs(cur):
            if inp not in visited and inp not in stop and node_order.get(inp, -1) >= min_order:
                stack.append(inp)
    return visited


def _is_op_isomorphic(
    nodes_a: list[Any],
    nodes_b: list[Any],
    *,
    ignore_select_index: bool = True,
    ignore_slice_bounds: bool = False,
) -> bool:
    """Checks structural op-level and internal-wiring isomorphism between two iteration bodies."""
    if len(nodes_a) != len(nodes_b) or not nodes_a:
        return False
    idx_a = {n: i for i, n in enumerate(nodes_a)}
    idx_b = {n: i for i, n in enumerate(nodes_b)}

    for na, nb in zip(nodes_a, nodes_b):
        if na.op != nb.op or str(na.target) != str(nb.target):
            return False
        if len(na.args) != len(nb.args):
            return False
        tgt = str(na.target)
        for pos, (aa, ab) in enumerate(zip(na.args, nb.args)):
            if hasattr(aa, "op") and hasattr(ab, "op"):
                in_a = aa in idx_a
                in_b = ab in idx_b
                if in_a != in_b:
                    return False
                if in_a and idx_a[aa] != idx_b[ab]:
                    return False
            elif hasattr(aa, "op") != hasattr(ab, "op"):
                return False
            else:
                if ignore_select_index and "aten.select.int" in tgt and pos == 2:
                    continue
                if ignore_slice_bounds and "aten.slice.Tensor" in tgt and pos in (2, 3):
                    continue
                if aa != ab:
                    return False
    return True


def _detect_triangular_loops(
    all_nodes: list[Any],
    node_order: dict[Any, int],
) -> list[RerolledTriangularLoop]:
    """Detects unrolled affine-indexed triangular loops (`for i in range(1, C)`)."""
    by_buf: dict[tuple[Any, int, int], list[tuple[int, Any]]] = {}
    for n in all_nodes:
        if n.op == "call_function" and "aten.copy_" in str(n.target) and len(n.args) >= 2:
            m = _match_triangular_dst(n.args[0])
            if m is not None:
                buf, row_dim, col_dim, idx = m
                by_buf.setdefault((buf, row_dim, col_dim), []).append((idx, n))

    results: list[RerolledTriangularLoop] = []
    for (buf, row_dim, col_dim), entries in by_buf.items():
        entries.sort(key=lambda x: x[0])
        indices = [e[0] for e in entries]
        if len(indices) < 3:
            continue
        start = indices[0]
        expected = list(range(start, start + len(indices)))
        if indices != expected:
            continue

        end = start + len(indices)
        copy_nodes = tuple(e[1] for e in entries)
        buf_ord = node_order[buf]

        # Partition iteration bodies between consecutive copy_ nodes
        iter_bodies: list[list[Any]] = []
        prev_ord = buf_ord + 1
        for cp in copy_nodes:
            cp_ord = node_order[cp]
            cone = _backward_cone_within([cp], min_order=prev_ord, node_order=node_order, stop_at={buf})
            body = sorted(cone, key=lambda x: node_order[x])
            iter_bodies.append(body)
            prev_ord = cp_ord + 1

        # Verify steady-state isomorphism between iter 0 (i=1) and iter 1 (i=2)
        if not _is_op_isomorphic(
            iter_bodies[0],
            iter_bodies[1],
            ignore_select_index=True,
            ignore_slice_bounds=True,
        ):
            continue

        absorbed: list[Any] = []
        for body in iter_bodies:
            absorbed.extend(body)

        # Check for trailing `buf + eye(end)` unit lower-triangular inverse completion
        eye_add = None
        last_cp_ord = node_order[copy_nodes[-1]]
        for user in buf.users:
            if node_order.get(user, -1) > last_cp_ord and "aten.add" in str(user.target):
                other_inps = [a for a in _direct_inputs(user) if a is not buf]
                if other_inps and "aten.eye" in str(other_inps[0].target):
                    eye_add = user
                    break

        results.append(
            RerolledTriangularLoop(
                target_buf=buf,
                row_dim=row_dim,
                col_dim=col_dim,
                start=start,
                end=end,
                copy_nodes=copy_nodes,
                absorbed_nodes=tuple(absorbed),
                eye_add_node=eye_add,
            )
        )
    return results


def _detect_uniform_scan_loops(
    all_nodes: list[Any],
    node_order: dict[Any, int],
) -> list[RerolledScanLoop]:
    """Detects unrolled uniform-stride scan loops (`for i in range(K)`) with carry state."""
    by_out_buf: dict[tuple[Any, int], list[tuple[int, Any]]] = {}
    for n in all_nodes:
        if n.op == "call_function" and "aten.copy_" in str(n.target) and len(n.args) >= 2:
            sel = _match_select_view(n.args[0])
            if sel is not None:
                out_buf, scan_dim, idx = sel
                by_out_buf.setdefault((out_buf, scan_dim), []).append((idx, n))

    results: list[RerolledScanLoop] = []
    for (out_buf, scan_dim), entries in by_out_buf.items():
        entries.sort(key=lambda x: x[0])
        indices = [e[0] for e in entries]
        num_iters = len(indices)
        if num_iters < 2 or indices != list(range(num_iters)):
            continue

        copy_nodes = [e[1] for e in entries]
        out_buf_ord = node_order[out_buf]

        # 1. Identify iteration 0..K-1 ranges in topological order.
        # For iteration i, its `select(..., scan_dim, i)` inputs start right after
        # iteration i-1 completes. Find the first node after out_buf that selects idx=0
        # and feeds copy_0.
        iter_copy_cones: list[set[Any]] = []
        for i in range(num_iters):
            min_ord = out_buf_ord + 1 if i == 0 else node_order[copy_nodes[i - 1]] + 1
            cone = _backward_cone_within(
                [copy_nodes[i]], min_order=min_ord, node_order=node_order, stop_at={out_buf}
            )
            iter_copy_cones.append(cone)

        # Find the first node in iter 0 that selects index 0 along scan_dim
        # (so pre-loop tensors allocated after `out_buf` are excluded from iter 0!).
        iter0_sel_ords = [
            node_order[n]
            for n in iter_copy_cones[0]
            if (sv := _match_select_view(n)) is not None and sv[1] == scan_dim and sv[2] == 0
        ]
        if not iter0_sel_ords:
            continue
        iter0_start = min(iter0_sel_ords)

        # Find the first node in iter 1 that selects index 1 along scan_dim.
        carry_candidates_0_to_1: list[Any] = []
        iter1_sel_ords = [
            node_order[n]
            for n in iter_copy_cones[1]
            if (sv := _match_select_view(n)) is not None and sv[1] == scan_dim and sv[2] == 1
        ]
        if not iter1_sel_ords:
            continue
        iter1_start = min(iter1_sel_ords)

        # Now collect nodes in [iter1_start .. copy_1] that feed copy_1
        iter1_core = _backward_cone_within(
            [copy_nodes[1]], min_order=iter1_start, node_order=node_order, stop_at={out_buf}
        )
        # External inputs to iter1_core produced in [iter0_start .. iter1_start - 1] are carry_0!
        for n in sorted(iter1_core, key=lambda x: node_order[x]):
            for inp in _direct_inputs(n):
                if inp not in iter1_core and iter0_start <= node_order.get(inp, -1) < iter1_start:
                    if inp not in carry_candidates_0_to_1:
                        carry_candidates_0_to_1.append(inp)

        if len(carry_candidates_0_to_1) != 1:
            continue
        carry_0 = carry_candidates_0_to_1[0]

        # Build full iteration slices: iter i spans from iter_start[i] up to carry_i!
        # Find iter_start[i] for every i = 0..K-1 using select(..., scan_dim, i).
        iter_starts: list[int] = [iter0_start, iter1_start]
        for i in range(2, num_iters):
            min_ord = node_order[copy_nodes[i - 1]] + 1
            cone_i = _backward_cone_within(
                [copy_nodes[i]], min_order=min_ord, node_order=node_order, stop_at={out_buf}
            )
            sel_ords = [
                node_order[n]
                for n in cone_i
                if (sv := _match_select_view(n)) is not None and sv[1] == scan_dim and sv[2] == i
            ]
            if not sel_ords:
                break
            iter_starts.append(min(sel_ords))
        if len(iter_starts) != num_iters:
            continue

        # Recover carry_0, carry_1, ..., carry_{K-2} from inter-iteration boundaries
        carries: list[Any] = [carry_0]
        ok = True
        for i in range(1, num_iters - 1):
            core_next = _backward_cone_within(
                [copy_nodes[i + 1]],
                min_order=iter_starts[i + 1],
                node_order=node_order,
                stop_at={out_buf},
            )
            cands: list[Any] = []
            for n in sorted(core_next, key=lambda x: node_order[x]):
                for inp in _direct_inputs(n):
                    if (
                        inp not in core_next
                        and iter_starts[i] <= node_order.get(inp, -1) < iter_starts[i + 1]
                    ):
                        if inp not in cands:
                            cands.append(inp)
            if len(cands) != 1:
                ok = False
                break
            carries.append(cands[0])
        if not ok:
            continue

        # Build complete iteration bodies for i = 0 .. K-2 (from iter_starts[i] .. carries[i])
        iter_bodies: list[list[Any]] = []
        for i in range(num_iters - 1):
            body_set = _backward_cone_within(
                [copy_nodes[i], carries[i]],
                min_order=iter_starts[i],
                node_order=node_order,
                stop_at={out_buf},
            )
            iter_bodies.append(sorted(body_set, key=lambda x: node_order[x]))

        # For the final iteration K-1, match its tail length to steady iteration (iter 1 if K>=3 else iter 0)
        steady_ref_idx = 1 if num_iters >= 3 else 0
        ref_body = iter_bodies[steady_ref_idx]
        ref_len = len(ref_body)

        last_start = iter_starts[-1]
        # Candidate last iteration nodes: consecutive slice of length ref_len starting at last_start
        # (filter out metadata assertions if any)
        last_window = [
            n
            for n in all_nodes[last_start : last_start + ref_len + 4]
            if n.op == "call_function" and "_assert_tensor_metadata" not in str(n.target)
        ][:ref_len]
        if len(last_window) != ref_len:
            continue
        carry_final = last_window[-1]
        iter_bodies.append(last_window)

        # Verify steady-state isomorphism!
        # When K >= 3, check iter 1 ≅ iter 2 (immune to step-0 zero folding).
        # When K == 2, check iter 0 ≅ iter 1.
        cmp_a = iter_bodies[1] if num_iters >= 3 else iter_bodies[0]
        cmp_b = iter_bodies[2] if num_iters >= 3 else iter_bodies[1]
        if not _is_op_isomorphic(cmp_a, cmp_b, ignore_select_index=True, ignore_slice_bounds=False):
            continue

        # Recover carry_init from iter 0 (the external input at the exact slot where iter 1 reads carry_0)
        steady_idx = 1 if num_iters >= 3 else 0
        steady_body = iter_bodies[steady_idx]
        steady_carry_in = carries[steady_idx - 1] if steady_idx > 0 else None
        steady_carry_out = carries[steady_idx] if steady_idx < len(carries) else carry_final

        # Find carry_init: locate which (node_idx, arg_idx) in iter 1 consumes carry_0,
        # then look up the same slot in iter 0 (or fallback to any pre-loop node of same shape).
        carry_init = None
        if _is_op_isomorphic(iter_bodies[0], iter_bodies[1], ignore_select_index=True):
            for n0, n1 in zip(iter_bodies[0], iter_bodies[1]):
                for a0, a1 in zip(n0.args, n1.args):
                    if a1 is carry_0 and hasattr(a0, "op"):
                        carry_init = a0
                        break
                if carry_init is not None:
                    break
        if carry_init is None:
            # Fallback when step 0 folded away zeros: look for zeros/placeholder of carry shape before iter0_start
            c_val = carry_0.meta.get("val")
            c_sh = tuple(c_val.shape) if hasattr(c_val, "shape") else None
            for n in reversed(all_nodes[:iter0_start]):
                v = n.meta.get("val")
                if hasattr(v, "shape") and tuple(v.shape) == c_sh and "zeros" in str(n.target):
                    carry_init = n
                    break
        if carry_init is None:
            continue

        if steady_carry_in is None:
            steady_carry_in = carry_init

        # Collect scanned inputs from steady_body: every `select(X, scan_dim, steady_idx)` where X is outside loop
        body_set_all: set[Any] = set()
        for b in iter_bodies:
            body_set_all.update(b)
        body_set_all.add(out_buf)

        scanned_inputs: list[tuple[Any, int]] = []
        steady_select_nodes: list[Any] = []
        seen_scan_src: set[Any] = set()
        for n in steady_body:
            sv = _match_select_view(n)
            if sv is not None:
                src, sdim, sidx = sv
                if src is out_buf:
                    continue
                if sdim == scan_dim and sidx == steady_idx and src not in body_set_all:
                    steady_select_nodes.append(n)
                    if src not in seen_scan_src:
                        seen_scan_src.add(src)
                        scanned_inputs.append((src, sdim))

        # Extract carry shape & dtype
        c_val = steady_carry_out.meta.get("val")
        if not (hasattr(c_val, "shape") and hasattr(c_val, "dtype")):
            continue
        carry_shape = tuple(int(d) for d in c_val.shape[1:])
        carry_dtype = mlir_dtype_from_str(c_val.dtype)

        steady_cp = copy_nodes[steady_idx]
        steady_out_val = steady_cp.args[1]

        absorbed = list(body_set_all)
        if "zeros" in str(carry_init.target):
            absorbed.append(carry_init)

        results.append(
            RerolledScanLoop(
                output_buf=out_buf,
                scan_dim=scan_dim,
                num_iters=num_iters,
                scanned_inputs=tuple(scanned_inputs),
                carry_init=carry_init,
                carry_final=carry_final,
                carry_shape=carry_shape,
                carry_dtype=carry_dtype,
                steady_iter_index=steady_idx,
                steady_iter_nodes=tuple(steady_body),
                steady_iter_carry_in=steady_carry_in,
                steady_iter_carry_out=steady_carry_out,
                steady_iter_out_val=steady_out_val,
                steady_iter_select_nodes=tuple(steady_select_nodes),
                copy_nodes=tuple(copy_nodes),
                absorbed_nodes=tuple(absorbed),
            )
        )
    return results


def detect_unrolled_loops(graph: Any) -> LoopRerollResult:
    """Runs Strategy-2 loop rerolling detection over an FX `Graph`."""
    all_nodes = list(graph.nodes)
    node_order = {n: i for i, n in enumerate(all_nodes)}
    tri_loops = _detect_triangular_loops(all_nodes, node_order)
    scan_loops = _detect_uniform_scan_loops(all_nodes, node_order)
    return LoopRerollResult(scan_loops=scan_loops, triangular_loops=tri_loops)


def generalize_static_fx_graph(
    exported_program: Any,
    *,
    trace_seq_len: int,
    max_seq_len: int = 32768,
) -> Any:
    """Promotes a static `trace_seq_len` FX graph to dynamic symbolic sequence shapes.

    Performs three clean, general transformations on `exported_program.graph`:
      1. Eliminates no-op `aten.tensor_split.indices(x, [trace_seq_len], dim)` where
         part 0 is the full tensor `x` and part 1 has length 0.
      2. Rewrites `aten.view.default` / `aten.reshape.default` shape arguments that
         hardcoded `trace_seq_len`: replaces `trace_seq_len` with `-1` and fills any
         existing `-1` with the concrete non-seq dimension from `node.meta['val'].shape`.
      3. Replaces concrete `trace_seq_len` (and integer multiples `trace_seq_len * k`,
         e.g. flattened `[seq * num_heads, head_dim]`) in `FakeTensor` shapes with a
         real `torch.SymInt` (`s0`) from `ShapeEnv` so `torch-mlir` `FxImporter` emits
         genuinely dynamic `?` MLIR types.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    graph = exported_program.graph

    # 1. Eliminate no-op `tensor_split(x, [trace_seq_len], dim)` -> `getitem(..., 0)` == `x`
    to_erase: list[Any] = []
    for n in list(graph.nodes):
        if n.op == "call_function" and "aten.tensor_split.indices" in str(n.target):
            if len(n.args) >= 2 and isinstance(n.args[1], (list, tuple)) and list(n.args[1]) == [trace_seq_len]:
                src = n.args[0]
                users = list(n.users)
                # Only elide if getitem 0 returns full tensor and getitem 1 has 0-size dim (unused)
                can_elide = True
                g0_nodes: list[Any] = []
                g1_nodes: list[Any] = []
                for u in users:
                    if "getitem" in str(u.target) and len(u.args) >= 2:
                        if u.args[1] == 0:
                            g0_nodes.append(u)
                        elif u.args[1] == 1 and len(u.users) == 0:
                            g1_nodes.append(u)
                        else:
                            can_elide = False
                    else:
                        can_elide = False
                if can_elide and g0_nodes:
                    for g0 in g0_nodes:
                        g0.replace_all_uses_with(src)
                        to_erase.append(g0)
                    to_erase.extend(g1_nodes)
                    to_erase.append(n)
    for n in to_erase:
        if len(n.users) == 0:
            graph.erase_node(n)

    # 2. Rewrite literal `trace_seq_len` in `aten.view` / `aten.reshape` shape lists to `-1`
    for n in graph.nodes:
        if n.op != "call_function":
            continue
        tgt = str(n.target)
        if "aten.view" not in tgt and "aten.reshape" not in tgt:
            continue
        if len(n.args) < 2 or not isinstance(n.args[1], (list, tuple)):
            continue
        shape_arg = list(n.args[1])
        val = n.meta.get("val")
        if not hasattr(val, "shape") or len(val.shape) != len(shape_arg):
            continue
        if trace_seq_len not in shape_arg:
            continue
        # Only rewrite when exactly one axis equals `trace_seq_len`
        seq_positions = [i for i, d in enumerate(shape_arg) if d == trace_seq_len]
        if len(seq_positions) != 1:
            continue
        seq_pos = seq_positions[0]
        new_shape = list(shape_arg)
        # Replace any existing `-1` with its concrete static size from val.shape
        for i, d in enumerate(new_shape):
            if d == -1:
                concrete = val.shape[i]
                if isinstance(concrete, int):
                    new_shape[i] = concrete
        new_shape[seq_pos] = -1
        new_args = list(n.args)
        new_args[1] = new_shape
        n.args = tuple(new_args)

    # 3. Promote concrete `trace_seq_len` (and multiples `trace_seq_len * k`) in FakeTensor
    # metadata to a dynamic `LocalSource` `torch.SymInt` so FxImporter emits `?` dimensions!
    from torch._dynamo.source import LocalSource
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    fake_mode = FakeTensorMode(shape_env=shape_env)
    sym_expr = shape_env.create_symbol(trace_seq_len, source=LocalSource("seq"))
    seq_sym = shape_env.create_symintnode(sym_expr, hint=trace_seq_len)

    def _sym_dim(d: Any) -> Any:
        if not isinstance(d, int):
            return d
        if d == trace_seq_len:
            return seq_sym
        # Catch flattened `[seq * H, D]` (e.g. `130 * 16 = 2080`), avoiding tiny/power-of-two constants
        if trace_seq_len >= 17 and d > trace_seq_len and d % trace_seq_len == 0:
            mult = d // trace_seq_len
            if mult <= 128:
                return seq_sym * mult
        return d

    def _promote_val(val: Any) -> tuple[Any, bool]:
        if val is None:
            return val, False
        if isinstance(val, (list, tuple)):
            items: list[Any] = []
            changed = False
            for item in val:
                new_item, item_ch = _promote_val(item)
                items.append(new_item)
                changed = changed or item_ch
            if not changed:
                return val, False
            return (tuple(items) if isinstance(val, tuple) else items), True
        if hasattr(val, "shape") and hasattr(val, "dtype"):
            old_shape = tuple(val.shape)
            new_shape = tuple(_sym_dim(d) for d in old_shape)
            if any(ns is not os for ns, os in zip(new_shape, old_shape)):
                import torch

                return torch.empty(new_shape, dtype=val.dtype, device="meta"), True
        return val, False

    with fake_mode:
        for n in graph.nodes:
            val = n.meta.get("val")
            new_val, changed = _promote_val(val)
            if changed:
                n.meta["val"] = new_val
                n.meta.pop("tensor_meta", None)

    graph.lint()
    return exported_program
