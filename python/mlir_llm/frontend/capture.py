"""InferGen-inspired symbolic capture helpers:
  1. `size_oblivious_export_context`: suppresses spurious 0/1 length guards via
     `backed_size_oblivious` and flattens nested `torch.no_grad` wrappers.
  2. `lift_ast_recurrence_loops`: pre-export Python AST -> `torch._higher_order_ops.scan`
     rewriter (zero weight duplication) for dynamic `for t in range(seq_len)` loops.
  3. `functionalize_local_mutations`: pure-FX local functionalization for provably
     unaliased tensor mutations (`add_`, `mul_`, `detach_`, single-write `copy_`),
     preserving multi-step (`K >= 2`) unrolled buffers for Strategy-2 loop rerolling.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import inspect
import textwrap
import types
from typing import Any

_FORBIDDEN_ATTRS = frozenset(
    "stride is_contiguous storage untyped_storage storage_offset "
    "data_ptr as_strided as_strided_ empty_strided data".split()
)
_ALLOWED_BUILTINS = frozenset(
    "len int float bool tuple list range ValueError TypeError RuntimeError".split()
)
_DISALLOWED_LOOP_BODY_NODES = (
    ast.If,
    ast.For,
    ast.While,
    ast.Try,
    ast.With,
    ast.Return,
    ast.Break,
    ast.Continue,
    ast.AugAssign,
    ast.NamedExpr,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.Lambda,
)


@contextlib.contextmanager
def size_oblivious_export_context():
    """Enables `backed_size_oblivious` shape inference & flattens nested `no_grad`."""
    import torch

    fx_exp_cfg = getattr(getattr(torch, "fx", None), "experimental", None)
    cfg_mod = getattr(fx_exp_cfg, "_config", None) if fx_exp_cfg is not None else None
    had_bso = cfg_mod is not None and hasattr(cfg_mod, "backed_size_oblivious")
    prev_bso = getattr(cfg_mod, "backed_size_oblivious", False) if had_bso else False

    orig_enter = torch.no_grad.__enter__
    orig_exit = torch.no_grad.__exit__

    def _flat_enter(self: Any) -> None:
        self._ml_prev = torch.is_grad_enabled()
        if self._ml_prev:
            torch.set_grad_enabled(False)

    def _flat_exit(self: Any, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if getattr(self, "_ml_prev", False):
            torch.set_grad_enabled(True)

    if had_bso:
        cfg_mod.backed_size_oblivious = True
    torch.no_grad.__enter__ = _flat_enter
    torch.no_grad.__exit__ = _flat_exit
    try:
        yield
    finally:
        torch.no_grad.__enter__ = orig_enter
        torch.no_grad.__exit__ = orig_exit
        if had_bso:
            cfg_mod.backed_size_oblivious = prev_bso


def _clone_tensors(values: tuple[Any, ...]) -> tuple[Any, ...]:
    import torch

    return tuple(
        v.clone(memory_format=torch.contiguous_format) if isinstance(v, torch.Tensor) else v
        for v in values
    )


def _ast_names(tree: ast.AST, ctx_type: type) -> set[str]:
    return {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ctx_type)
    }


def _is_bare_slice(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Slice)
        and node.lower is None
        and node.upper is None
        and node.step is None
    )


def _is_call_name(node: ast.AST, name: str, n_args: int) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
        and len(node.args) == n_args
        and not node.keywords
    )


def _is_attr_call(node: ast.AST, obj: str | None = None, attr: str | None = None) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and (obj is None or node.func.value.id == obj)
        and (attr is None or node.func.attr == attr)
    )


def _slice_index_axes(slc: ast.AST, index_var: str) -> tuple[list[ast.AST], list[int]]:
    dims = list(slc.elts) if isinstance(slc, ast.Tuple) else [slc]
    axes = [
        i for i, d in enumerate(dims) if isinstance(d, ast.Name) and d.id == index_var
    ]
    return dims, axes


def _is_pure_value_body(tree: ast.AST, namespace: dict[str, Any]) -> bool:
    import torch

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS or node.attr.startswith("__"):
                return False
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            fn_id = node.func.id
            if fn_id in _ALLOWED_BUILTINS:
                continue
            val = namespace.get(fn_id)
            mod_name = getattr(val, "__module__", "") or ""
            if not mod_name.startswith("torch"):
                return False
        elif isinstance(node.func, ast.Attribute):
            root: ast.AST = node.func.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name):
                if root.id == "self":
                    return False
                val = namespace.get(root.id)
                if val is not None and not isinstance(val, torch.Tensor):
                    if not (
                        isinstance(val, types.ModuleType)
                        and val.__name__.startswith(("torch", "math"))
                    ):
                        return False
    return True


def _following_stmts(tree: ast.AST, lineno: int, suffix: tuple[ast.AST, ...] = ()) -> tuple[ast.AST, ...] | None:
    for _, value in ast.iter_fields(tree):
        if isinstance(value, list):
            for i, child in enumerate(value):
                if isinstance(child, ast.AST):
                    after = tuple(value[i + 1 :]) + suffix
                    if isinstance(child, ast.For) and child.lineno == lineno:
                        return after
                    found = _following_stmts(child, lineno, after)
                    if found is not None:
                        return found
    return None


class _ASTScanLifter(ast.NodeTransformer):
    """Lifts pure Python `for t in range(T):` recurrence loops to `torch._higher_order_ops.scan`."""

    def __init__(self, defn: ast.FunctionDef, namespace: dict[str, Any]) -> None:
        self.defn = copy.deepcopy(defn)
        self.namespace = namespace
        self.bound = {
            a.arg
            for a in (*defn.args.posonlyargs, *defn.args.args, *defn.args.kwonlyargs)
        }
        self.initializers: dict[str, ast.AST | None] = {}
        self.reads: set[str] = set()
        self.stacks: dict[str, str] = {}
        self.records: list[dict[str, Any]] = []

    def _record_init(self, target: ast.AST, val: ast.AST) -> None:
        if isinstance(target, ast.Name):
            prev = self.initializers.get(target.id, val)
            self.initializers[target.id] = (
                val if (prev is not None and ast.dump(prev) == ast.dump(val)) else None
            )

    def visit_Assign(self, node: ast.Assign) -> Any:
        self.reads |= _ast_names(node.value, ast.Load)
        self.bound |= _ast_names(node, ast.Store)
        for t in node.targets:
            self._record_init(t, node.value)
        return self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr) -> Any:
        self.reads |= _ast_names(node, ast.Load)
        return self.generic_visit(node)

    def _extract_outputs(
        self, body: ast.Module, index_var: str
    ) -> tuple[list[tuple[str, int, bool]], list[ast.stmt]] | None:
        outputs: list[tuple[str, int, bool]] = []
        stmts: list[ast.stmt] = []
        for stmt in body.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Subscript)
            ):
                sub = stmt.targets[0]
                if not isinstance(sub.value, ast.Name):
                    return None
                dims, axes = _slice_index_axes(sub.slice, index_var)
                if len(axes) != 1 or any(
                    not _is_bare_slice(d) for i, d in enumerate(dims) if i != axes[0]
                ):
                    return None
                out_name = sub.value.id
                outputs.append((out_name, axes[0], False))
                stmts.append(
                    ast.Assign(
                        [ast.Name(f"_ml_out_{out_name}", ast.Store())],
                        stmt.value,
                    )
                )
            elif (
                isinstance(stmt, ast.Expr)
                and _is_attr_call(stmt.value, attr="append")
                and len(stmt.value.args) == 1
                and not stmt.value.keywords
            ):
                out_name = stmt.value.func.value.id  # type: ignore[union-attr]
                outputs.append((out_name, 0, True))
                stmts.append(
                    ast.Assign(
                        [ast.Name(f"_ml_out_{out_name}", ast.Store())],
                        stmt.value.args[0],
                    )
                )
            elif not isinstance(stmt, ast.Assign) or any(
                not isinstance(n, (ast.Name, ast.Tuple, ast.List))
                for t in stmt.targets
                for n in ast.walk(t)
                if isinstance(n, ast.expr)
            ):
                return None
            else:
                stmts.append(stmt)
        if not outputs or len({o[0] for o in outputs}) != len(outputs):
            return None
        return outputs, stmts

    def _validate_outputs(
        self,
        node: ast.For,
        assigned: set[str],
        states: list[str],
        outputs: list[tuple[str, int, bool]],
        index_var: str,
    ) -> bool:
        forgotten = (assigned | {index_var}) - set(states) - {o[0] for o in outputs}
        for stmt in _following_stmts(self.defn, node.lineno) or ():
            if _ast_names(stmt, ast.Load) & forgotten:
                return False
            forgotten -= _ast_names(stmt, ast.Store)

        defn_nodes = list(ast.walk(self.defn))
        for out_name, _, is_list in outputs:
            init = self.initializers.get(out_name)
            if is_list:
                if not isinstance(init, ast.List) or init.elts:
                    return False
                end_ln = getattr(node, "end_lineno", node.lineno + 1000)
                permitted = {
                    id(p.func.value)  # type: ignore[attr-defined]
                    for p in defn_nodes
                    if _is_attr_call(p, out_name, "append")
                    and node.lineno <= getattr(p, "lineno", 0) <= end_ln
                } | {
                    id(p.args[0])  # type: ignore[attr-defined]
                    for p in defn_nodes
                    if _is_attr_call(p, "torch", "stack")
                    and p.args  # type: ignore[attr-defined]
                    and isinstance(p.args[0], ast.Name)  # type: ignore[attr-defined]
                    and p.args[0].id == out_name  # type: ignore[attr-defined]
                }
                for p in defn_nodes:
                    if isinstance(p, ast.Name) and isinstance(p.ctx, ast.Load) and p.id == out_name:
                        if id(p) not in permitted:
                            return False
            else:
                if (
                    not isinstance(init, ast.Call)
                    or not _is_attr_call(init, "torch")
                    or init.func.attr not in ("zeros", "zeros_like", "empty", "empty_like")  # type: ignore[attr-defined]
                    or out_name in self.reads
                ):
                    return False
        return True

    def _rewrite_body(
        self,
        stmts: list[ast.stmt],
        index_var: str,
        states: list[str],
        outputs: list[tuple[str, int, bool]],
    ) -> tuple[ast.Module, dict[tuple[str, int], str]] | None:
        streams: dict[tuple[str, int], str] = {}

        class _RowRewriter(ast.NodeTransformer):
            def visit_Subscript(self, sub: ast.Subscript) -> Any:
                dims, axes = _slice_index_axes(sub.slice, index_var)
                if len(axes) != 1 or not isinstance(sub.value, ast.Name):
                    return self.generic_visit(sub)
                ax = axes[0]
                if any(
                    not (
                        _is_bare_slice(d)
                        or (isinstance(d, ast.Constant) and d.value is None)
                    )
                    for i, d in enumerate(dims)
                    if i != ax
                ):
                    return sub
                phys_ax = sum(
                    not (isinstance(d, ast.Constant) and d.value is None)
                    for d in dims[:ax]
                )
                row_var = streams.setdefault(
                    (sub.value.id, phys_ax), f"_ml_row_{len(streams)}"
                )
                ref = ast.Name(row_var, ast.Load())
                rem = dims[:ax] + dims[ax + 1 :]
                if all(_is_bare_slice(d) for d in rem):
                    return ref
                return ast.Subscript(ref, ast.Tuple(rem, ast.Load()), ast.Load()) if rem else ref

        rewritten = _RowRewriter().visit(ast.Module(stmts, []))
        if index_var in _ast_names(rewritten, ast.Load) or not streams:
            return None
        stream_names = {s_name for (s_name, _) in streams}
        out_names = {o[0] for o in outputs}
        if stream_names & (_ast_names(rewritten, ast.Load) | set(states)):
            return None
        if out_names & _ast_names(rewritten, ast.Load):
            return None
        return rewritten, streams

    def visit_For(self, node: ast.For) -> Any:
        if (
            not isinstance(node.target, ast.Name)
            or node.orelse
            or not _is_call_name(node.iter, "range", 1)
        ):
            return node
        index_var = node.target.id
        body_copy = ast.Module(copy.deepcopy(node.body), [])
        if not _is_pure_value_body(body_copy, self.namespace) or any(
            isinstance(n, _DISALLOWED_LOOP_BODY_NODES) for n in ast.walk(body_copy)
        ):
            return node

        assigned = _ast_names(body_copy, ast.Store)
        written: set[str] = set()
        live_in: set[str] = set()
        for stmt in body_copy.body:
            rhs = stmt.value if isinstance(stmt, (ast.Assign, ast.Expr)) else stmt
            live_in |= _ast_names(rhs, ast.Load) - written
            written |= _ast_names(stmt, ast.Store)
        states = sorted(assigned & live_in & self.bound)
        if not states:
            return node

        extracted = self._extract_outputs(body_copy, index_var)
        if extracted is None:
            return node
        outputs, stmts = extracted
        if not self._validate_outputs(node, assigned, states, outputs, index_var):
            return node
        rewritten_pair = self._rewrite_body(stmts, index_var, states, outputs)
        if rewritten_pair is None:
            return node
        rewritten_body, streams = rewritten_pair

        idx = len(self.records)
        fn_name = f"_ml_scan_step_{idx}"
        state_tuple = ", ".join(states) + ","
        row_tuple = ", ".join(streams.values()) + ","
        out_tuple = ", ".join(f"_ml_out_{o[0]}" for o in outputs) + ","
        val_names = [f"_ml_vals_{idx}_{i}" for i in range(len(outputs))]
        streams_src = ", ".join(f"{name}.movedim({ax}, 0)" for (name, ax) in streams) + ","

        step_def = ast.parse(
            f"def {fn_name}(_carry, _rows):\n"
            f"    ({state_tuple}) = _carry\n"
            f"    ({row_tuple}) = _rows\n"
            f"    return (_ml_clone(({state_tuple})), _ml_clone(({out_tuple})))\n"
        ).body[0]
        assert isinstance(step_def, ast.FunctionDef)
        step_def.body[2:2] = rewritten_body.body

        scan_assign = ast.parse(
            f"(({state_tuple}), ({', '.join(val_names)},)) = "
            f"_ml_scan({fn_name}, _ml_clone(({state_tuple})), ({streams_src}))"
        ).body[0]

        post_stmts: list[ast.stmt] = []
        for (out_name, axis, is_list), vname in zip(outputs, val_names):
            if is_list:
                self.stacks[out_name] = vname
            else:
                post_stmts.append(
                    ast.parse(f"{out_name} = {vname}.movedim(0, {axis})").body[0]
                )

        self.records.append(
            {
                "line": node.lineno,
                "states": states,
                "streams": list(streams.keys()),
                "outputs": outputs,
            }
        )
        return [step_def, scan_assign, *post_stmts]

    def visit_Call(self, node: ast.Call) -> Any:
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "stack"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in self.stacks
        ):
            vname = self.stacks[node.args[0].id]
            dim_expr = next(
                (kw.value for kw in node.keywords if kw.arg == "dim"),
                node.args[1] if len(node.args) > 1 else ast.Constant(0),
            )
            return ast.Call(
                ast.Attribute(ast.Name(vname, ast.Load()), "movedim", ast.Load()),
                [ast.Constant(0), dim_expr],
                [],
            )
        return self.generic_visit(node)


def _try_lift_function(fn: types.FunctionType) -> tuple[ast.Module, list[dict[str, Any]]] | None:
    import torch

    if (
        not isinstance(fn, types.FunctionType)
        or fn.__closure__
        or fn.__globals__.get("torch") is not torch
    ):
        return None
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError, IndentationError):
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    defn = tree.body[0]
    if any(isinstance(n, ast.Name) and n.id.startswith("_ml_") for n in ast.walk(defn)):
        return None

    lifter = _ASTScanLifter(defn, fn.__globals__)
    new_tree = lifter.visit(tree)
    if not lifter.records:
        return None

    new_defn = new_tree.body[0]
    assert isinstance(new_defn, ast.FunctionDef)
    new_defn.decorator_list = []
    new_defn.returns = None
    for arg in ast.walk(new_defn.args):
        if isinstance(arg, ast.arg):
            arg.annotation = None
    new_defn.body[:0] = [
        ast.ImportFrom(
            "mlir_llm.frontend.capture",
            [ast.alias("_clone_tensors", "_ml_clone")],
            0,
        ),
        ast.ImportFrom(
            "torch._higher_order_ops.scan",
            [ast.alias("scan", "_ml_scan")],
            0,
        ),
    ]
    ast.fix_missing_locations(new_tree)
    return new_tree, lifter.records


def _clone_module_tree_sharing_tensors(module: Any) -> Any:
    """Clones `nn.Module` shells while sharing `Parameter` and buffer `Tensor` storage."""
    import torch

    memo: dict[int, Any] = {}
    for p in module.parameters():
        memo[id(p)] = p
    for b in module.buffers():
        memo[id(b)] = b
    for sub in module.modules():
        for v in vars(sub).values():
            if isinstance(v, torch.Tensor):
                memo[id(v)] = v
    return copy.deepcopy(module, memo)


def lift_ast_recurrence_loops(source_module: Any) -> tuple[Any, list[dict[str, Any]]]:
    """Rewrites pure Python `for t in range(T):` recurrence loops to `higher_order.scan`.

    Operates on a zero-weight-copy clone of `source_module`. If no liftable loops are
    found, returns `(source_module, [])` untouched.
    """
    methods_to_patch: list[tuple[str, str, types.FunctionType, ast.Module, list[dict[str, Any]]]] = []
    for path, submod in source_module.named_modules():
        seen_names: set[str] = set()
        for cls in type(submod).__mro__:
            if cls.__module__.startswith("torch."):
                break
            for attr_name, fn in vars(cls).items():
                if attr_name in seen_names or not isinstance(fn, types.FunctionType):
                    continue
                seen_names.add(attr_name)
                bound = getattr(submod, attr_name, None)
                if isinstance(bound, types.MethodType) and bound.__self__ is submod:
                    cand = _try_lift_function(bound.__func__)
                    if cand is not None:
                        methods_to_patch.append((path, attr_name, bound.__func__, cand[0], cand[1]))

    if not methods_to_patch:
        return source_module, []

    cloned = _clone_module_tree_sharing_tensors(source_module)
    submods = dict(cloned.named_modules())
    records: list[dict[str, Any]] = []
    for path, attr_name, orig_fn, ast_tree, loop_recs in methods_to_patch:
        ns = dict(orig_fn.__globals__)
        local_defs: dict[str, Any] = {}
        exec(compile(ast_tree, orig_fn.__code__.co_filename, "exec"), ns, local_defs)
        compiled_fn = local_defs[ast_tree.body[0].name]  # type: ignore[attr-defined]
        compiled_fn.__defaults__ = orig_fn.__defaults__
        compiled_fn.__kwdefaults__ = orig_fn.__kwdefaults__
        setattr(submods[path], attr_name, types.MethodType(compiled_fn, submods[path]))
        records.append(
            {
                "module_path": path,
                "method": attr_name,
                "loops": loop_recs,
            }
        )
    return cloned, records


# ---------------------------------------------------------------------------
# Pure-FX Local Functionalization (provably unaliased tensor mutations)
# ---------------------------------------------------------------------------


def _creates_fresh_storage(node: Any) -> bool:
    import torch

    if getattr(node, "op", None) != "call_function":
        return False
    name = str(node.target)
    if name in ("aten.to.dtype", "aten.to.dtype_layout", "aten.to.device", "aten.type_as.default"):
        src = node.args[0].meta.get("val") if node.args and hasattr(node.args[0], "meta") else None
        out = node.meta.get("val")
        return (
            isinstance(src, torch.Tensor)
            and isinstance(out, torch.Tensor)
            and (src.dtype != out.dtype or src.device != out.device)
        )
    schema = getattr(node.target, "_schema", None)
    return schema is not None and not any(ret.alias_info is not None for ret in schema.returns)


def functionalize_local_mutations(exported_program: Any) -> int:
    """Rewrites provably unaliased local in-place ops in `exported_program.graph`.

    Preserves multi-step (`K >= 2`) `copy_(select/slice(buf, ...))` patterns so
    Strategy-2 `detect_unrolled_loops` can reroll unrolled scan & triangular loops.
    Returns the number of rewritten FX nodes.
    """
    import torch

    graph = exported_program.graph
    inplace_arith = {
        f"aten.{op}_.{sfx}": getattr(getattr(torch.ops.aten, op), sfx)
        for op in ("add", "sub", "mul", "div")
        for sfx in ("Tensor", "Scalar")
    }
    passthrough_ops = frozenset(
        {
            "aten.permute.default",
            "aten.transpose.int",
            "aten.t.default",
            "aten.view.default",
            "aten.reshape.default",
            "aten._unsafe_view.default",
            "aten.unsqueeze.default",
            "aten.squeeze.dim",
            "aten.squeeze.default",
            "aten.alias.default",
            "aten.detach.default",
            "aten.contiguous.default",
        }
    )

    rewritten = 0
    for n in list(graph.nodes):
        if n.op == "call_function" and str(n.target) == "aten.lift_fresh_copy.default":
            n.target = torch.ops.aten.clone.default
            rewritten += 1

    exclusive: dict[Any, bool] = {}
    for n in graph.nodes:
        is_excl = _creates_fresh_storage(n) or (
            n.op == "call_function"
            and str(n.target) in passthrough_ops
            and bool(n.args)
            and hasattr(n.args[0], "op")
            and exclusive.get(n.args[0], False)
            and len(n.args[0].users) == 1
        )
        exclusive[n] = is_excl

    # Count `copy_` mutations per base buffer so we never touch K >= 2 loop buffers
    copy_counts: dict[Any, int] = {}
    for n in graph.nodes:
        if n.op == "call_function" and str(n.target) == "aten.copy_.default" and len(n.args) >= 2:
            dst = n.args[0]
            base = dst
            while hasattr(base, "op") and base.op == "call_function" and any(
                k in str(base.target) for k in ("aten.select", "aten.slice")
            ):
                base = base.args[0]
            copy_counts[base] = copy_counts.get(base, 0) + 1

    for n in list(graph.nodes):
        if n.op != "call_function":
            continue
        tname = str(n.target)
        if tname == "aten.detach_.default" and len(n.args) == 1 and hasattr(n.args[0], "op"):
            n.replace_all_uses_with(n.args[0])
            graph.erase_node(n)
            rewritten += 1
        elif tname in inplace_arith and len(n.args) >= 2 and hasattr(n.args[0], "op"):
            dst = n.args[0]
            if exclusive.get(dst, False) and len(dst.users) == 1:
                n.target = inplace_arith[tname]
                exclusive[n] = True
                rewritten += 1
        elif tname == "aten.copy_.default" and len(n.args) == 2 and not n.kwargs:
            dst, src = n.args
            if not hasattr(dst, "op") or not hasattr(src, "op"):
                continue
            if exclusive.get(dst, False) and copy_counts.get(dst, 0) == 1 and len(dst.users) == 1:
                n.replace_all_uses_with(src)
                graph.erase_node(n)
                rewritten += 1
            elif (
                dst.op == "call_function"
                and str(dst.target) == "aten.slice.Tensor"
                and len(dst.users) == 1
                and hasattr(dst.args[0], "op")
                and exclusive.get(dst.args[0], False)
                and copy_counts.get(dst.args[0], 0) == 1
            ):
                base = dst.args[0]
                slice_args = dst.args[1:]
                with graph.inserting_before(n):
                    scattered = graph.call_function(
                        torch.ops.aten.slice_scatter.default,
                        (base, src, *slice_args),
                    )
                    scattered.meta = dict(base.meta)
                # Replace downstream uses of `base` after `n` and `n` itself
                for user in list(base.users):
                    if user is not dst and user is not scattered:
                        user.replace_input_with(base, scattered)
                n.replace_all_uses_with(scattered)
                graph.erase_node(n)
                graph.erase_node(dst)
                rewritten += 1

    if rewritten > 0:
        graph.lint()
    return rewritten
