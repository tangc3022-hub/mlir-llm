"""Bridge to Torch-MLIR (`torch_mlir`) for converting PyTorch FX graphs to `torch` Dialect.

Per the LLM Dialect v0.4 specification, PyTorch computation graphs inside
`llm.stage`, `llm.layer`, and optional `llm.<op>` reference regions are converted
into `torch` Dialect MLIR (`!torch.vtensor`, `torch.aten.*`) via `torch-mlir`:
  - `torch.export.export` -> `ExportedProgram`
  - `torch_mlir.fx.export_and_import` or `torch_mlir.extras.fx_importer.FxImporter`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TorchMLIRImportOptions:
    """Options controlling PyTorch -> `torch` Dialect import via `torch-mlir`."""

    output_type: str = "torch"
    func_name: str = "main"
    import_symbolic_shape_expressions: bool = True
    enable_graph_printing: bool = False


class TorchMLIRImporter:
    """Converts `torch.nn.Module` or `torch.export.ExportedProgram` into `torch` Dialect IR.

    Uses `torch_mlir.fx.export_and_import` (for `nn.Module` + sample inputs) and
    `torch_mlir.extras.fx_importer.FxImporter` (for pre-captured `ExportedProgram`
    with custom `llm.*` boundary interception hooks).
    """

    def __init__(self, options: TorchMLIRImportOptions | None = None) -> None:
        self.options = options or TorchMLIRImportOptions()

    @staticmethod
    def is_available() -> bool:
        try:
            import torch_mlir  # noqa: F401

            return True
        except ImportError:
            return False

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
                "`torch` Dialect MLIR. Install `torch-mlir` (e.g. `pip install torch-mlir`)."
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
                "`torch` Dialect MLIR. Install `torch-mlir` (e.g. `pip install torch-mlir`)."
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
