"""Bridge to Torch-MLIR (`torch_mlir`) for converting PyTorch FX graphs to `torch` Dialect.

Per the LLM Dialect v0.4 specification, PyTorch computation graphs inside
`llm.stage`, `llm.layer`, and optional `llm.<op>` reference regions are converted
into `torch` Dialect MLIR (`!torch.vtensor`, `torch.aten.*`) via `torch-mlir`:
  - `torch.export.export` -> `ExportedProgram` (with lifted parameters, zero dense blobs)
  - `torch_mlir.extras.fx_importer.FxImporter.import_stateless_graph` -> `torch` Dialect IR
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TorchMLIRImportOptions:
    """Options controlling PyTorch -> `torch` Dialect import via `torch-mlir`."""

    output_type: str = "torch"
    func_name: str = "main"
    import_symbolic_shape_expressions: bool = True
    enable_graph_printing: bool = False
    generic_op_form: bool = True


@dataclass(frozen=True)
class StatelessTorchMLIRFragment:
    """Parsed `torch` Dialect MLIR body produced by `torch-mlir` `FxImporter`.

    Separates lifted parameter inputs (to be bound to `llm.weight_ref` handles)
    from runtime activation inputs so the fragment can be embedded directly
    inside `llm.layer` or `llm.stage` regions.
    """

    func_name: str
    param_targets: tuple[str, ...]
    param_arg_names: tuple[str, ...]
    param_types: tuple[str, ...]
    user_arg_names: tuple[str, ...]
    user_arg_types: tuple[str, ...]
    result_types: tuple[str, ...]
    body_ops: tuple[str, ...]
    return_values: tuple[str, ...]
    raw_mlir: str


_FUNC_HEADER_RE = re.compile(
    r"^\s*func\.func\s+@(?P<name>[^\s(]+)\((?P<args>.*)\)\s*->\s*(?P<ret>.+?)\s*\{\s*$"
)
_GENERIC_FUNC_HEADER_RE = re.compile(
    r'^\s*"func\.func"\(\)\s*<\{.*function_type\s*=\s*\((?P<arg_tys>.*)\)\s*->\s*(?P<ret>.+?),\s*sym_name\s*=\s*"(?P<name>[^"]+)".*\}>\s*\(\{\s*$'
)
_BB0_HEADER_RE = re.compile(r"^\s*\^bb0\((?P<args>.*)\):\s*$")
_RETURN_RE = re.compile(
    r'^\s*(?:return\s+(?P<vals>.+?)\s*:\s*(?P<types>.+?)|"func\.return"\((?P<gvals>.*)\)\s*:\s*\((?P<gtypes>.*)\)\s*->\s*\(\))\s*$'
)
_SSA_TOKEN_RE = re.compile(r"(%[A-Za-z0-9_$.-]+)")


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Splits a string on `sep` only outside `<...>`, `[...]`, and `(...)`."""
    parts: list[str] = []
    depth_angle = depth_square = depth_paren = 0
    buf: list[str] = []
    for ch in text:
        if ch == "<":
            depth_angle += 1
        elif ch == ">":
            depth_angle -= 1
        elif ch == "[":
            depth_square += 1
        elif ch == "]":
            depth_square -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        if ch == sep and depth_angle == 0 and depth_square == 0 and depth_paren == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_stateless_torch_mlir(
    mlir_text: str,
    param_targets: list[str],
) -> StatelessTorchMLIRFragment:
    """Parses a `func.func` module emitted by `FxImporter.import_stateless_graph`."""
    lines = mlir_text.splitlines()
    func_name = ""
    all_arg_names: list[str] = []
    all_arg_types: list[str] = []
    result_types: list[str] = []
    body_ops: list[str] = []
    return_values: list[str] = []

    in_func = False
    for line in lines:
        if not in_func:
            m = _FUNC_HEADER_RE.match(line)
            if m:
                in_func = True
                func_name = m.group("name")
                args_str = m.group("args").strip()
                if args_str:
                    for item in _split_top_level(args_str):
                        name, ty = item.split(":", 1)
                        all_arg_names.append(name.strip())
                        all_arg_types.append(ty.strip())
                ret_str = m.group("ret").strip()
                if ret_str.startswith("(") and ret_str.endswith(")"):
                    result_types = _split_top_level(ret_str[1:-1])
                else:
                    result_types = [ret_str]
                continue
            gm = _GENERIC_FUNC_HEADER_RE.match(line)
            if gm:
                in_func = True
                func_name = gm.group("name")
                ret_str = gm.group("ret").strip()
                if ret_str.startswith("(") and ret_str.endswith(")"):
                    result_types = _split_top_level(ret_str[1:-1])
                else:
                    result_types = [ret_str]
                continue
            continue

        stripped = line.strip()
        bbm = _BB0_HEADER_RE.match(line)
        if bbm:
            args_str = bbm.group("args").strip()
            if args_str:
                for item in _split_top_level(args_str):
                    name, ty = item.split(":", 1)
                    all_arg_names.append(name.strip())
                    all_arg_types.append(ty.strip())
            continue
        if stripped == "}" or stripped.startswith("})"):
            break
        ret_m = _RETURN_RE.match(line)
        if ret_m:
            raw_vals = ret_m.group("vals") if ret_m.group("vals") is not None else ret_m.group("gvals")
            return_values = [v.strip() for v in _split_top_level(raw_vals or "")]
            continue
        if stripped:
            body_ops.append(stripped)

    num_params = len(param_targets)
    return StatelessTorchMLIRFragment(
        func_name=func_name,
        param_targets=tuple(param_targets),
        param_arg_names=tuple(all_arg_names[:num_params]),
        param_types=tuple(all_arg_types[:num_params]),
        user_arg_names=tuple(all_arg_names[num_params:]),
        user_arg_types=tuple(all_arg_types[num_params:]),
        result_types=tuple(result_types),
        body_ops=tuple(body_ops),
        return_values=tuple(return_values),
        raw_mlir=mlir_text,
    )


def inline_torch_fragment(
    fragment: StatelessTorchMLIRFragment,
    *,
    ssa_prefix: str,
    param_bindings: dict[str, str],
    user_bindings: list[str],
    indent: str = "      ",
) -> tuple[list[str], list[str]]:
    """Rewrites SSA names in a `torch-mlir` fragment so it can be inlined into `llm.layer`.

    Returns `(emitted_lines, remapped_return_values)`.
    """
    if len(user_bindings) != len(fragment.user_arg_names):
        raise ValueError(
            f"Expected {len(fragment.user_arg_names)} user inputs for "
            f"{fragment.func_name}, got {len(user_bindings)}"
        )

    mapping: dict[str, str] = {}
    for arg_name, target in zip(fragment.param_arg_names, fragment.param_targets):
        mapping[arg_name] = param_bindings[target]
    for arg_name, bound_val in zip(fragment.user_arg_names, user_bindings):
        mapping[arg_name] = bound_val

    def _remap(match: re.Match[str]) -> str:
        tok = match.group(1)
        if tok in mapping:
            return mapping[tok]
        local_name = f"%{ssa_prefix}_{tok[1:]}"
        mapping[tok] = local_name
        return local_name

    emitted = [f"{indent}{_SSA_TOKEN_RE.sub(_remap, op)}" for op in fragment.body_ops]
    ret_vals = [mapping.get(v, f"%{ssa_prefix}_{v[1:]}") for v in fragment.return_values]
    return emitted, ret_vals


class TorchMLIRImporter:
    """Converts `torch.nn.Module` or `torch.export.ExportedProgram` into `torch` Dialect IR.

    Uses `torch.export.export` + `torch_mlir.extras.fx_importer.FxImporter.import_stateless_graph`
    so parameters stay lifted (never embedded as dense blobs) and can be bound to external
    `llm.weight_ref` handles.
    """

    def __init__(self, options: TorchMLIRImportOptions | None = None) -> None:
        self.options = options or TorchMLIRImportOptions()
        self._fragment_cache: dict[tuple[Any, ...], StatelessTorchMLIRFragment] = {}

    @staticmethod
    def is_available() -> bool:
        try:
            from torch_mlir.extras.fx_importer import FxImporter  # noqa: F401

            return True
        except ImportError:
            return False

    def import_stateless_module(
        self,
        module: Any,
        args: tuple[Any, ...],
        *,
        dynamic_shapes: Any = None,
        func_name: str = "subgraph",
        cache_key: tuple[Any, ...] | None = None,
    ) -> StatelessTorchMLIRFragment:
        """Traces `module` with `torch.export` and imports its FX graph via `torch-mlir`."""
        if cache_key is not None and cache_key in self._fragment_cache:
            return self._fragment_cache[cache_key]

        try:
            import torch
            from torch.export.graph_signature import InputKind
            from torch_mlir import ir as tm_ir
            from torch_mlir.dialects import torch as torch_dialect
            from torch_mlir.extras.fx_importer import FxImporter
        except ImportError as exc:
            raise RuntimeError(
                "torch and torch-mlir are required to convert PyTorch computation graphs "
                "to `torch` Dialect MLIR."
            ) from exc

        ep = torch.export.export(
            module,
            args,
            dynamic_shapes=dynamic_shapes,
            strict=False,
        )

        param_targets = [
            spec.target
            for spec in ep.graph_signature.input_specs
            if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER)
        ]

        with tm_ir.Context() as context:
            torch_dialect.register_dialect(context)
            importer = FxImporter(context=context)
            importer.import_stateless_graph(ep.graph_module.graph, func_name=func_name)
            raw_mlir = importer.module.operation.get_asm(
                print_generic_op_form=self.options.generic_op_form
            )

        fragment = parse_stateless_torch_mlir(raw_mlir, param_targets)
        if cache_key is not None:
            self._fragment_cache[cache_key] = fragment
        return fragment

    def import_exported_program(
        self,
        exported_program: Any,
        *,
        func_name: str | None = None,
    ) -> str:
        """Imports a `torch.export.ExportedProgram` to `torch` Dialect MLIR via `FxImporter`."""
        try:
            from torch_mlir import ir as tm_ir
            from torch_mlir.dialects import torch as torch_dialect
            from torch_mlir.extras.fx_importer import FxImporter
        except ImportError as exc:
            raise RuntimeError(
                "torch-mlir is required to convert PyTorch ExportedProgram to "
                "`torch` Dialect MLIR."
            ) from exc

        target_name = func_name or self.options.func_name
        with tm_ir.Context() as context:
            torch_dialect.register_dialect(context)
            importer = FxImporter(context=context)
            importer.import_program(exported_program, func_name=target_name)
            return str(importer.module)

    def export_and_import_module(
        self,
        module: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        *,
        dynamic_shapes: Any = None,
        func_name: str | None = None,
    ) -> str:
        """Traces a PyTorch module with `torch.export` and imports it via `torch_mlir.fx`."""
        try:
            import torch_mlir.fx as tm_fx
        except ImportError as exc:
            raise RuntimeError(
                "torch-mlir is required to convert PyTorch computation graphs to "
                "`torch` Dialect MLIR."
            ) from exc

        target_name = func_name or self.options.func_name
        mlir_module = tm_fx.export_and_import(
            module,
            *args,
            kwargs=kwargs or {},
            output_type=self.options.output_type,
            dynamic_shapes=dynamic_shapes,
            func_name=target_name,
            import_symbolic_shape_expressions=self.options.import_symbolic_shape_expressions,
            enable_graph_printing=self.options.enable_graph_printing,
        )
        return str(mlir_module)
