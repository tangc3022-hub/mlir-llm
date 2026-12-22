"""IREE multi-backend lowering and compilation support for MLIR-LLM."""

from .lowering import (
    IREELoweringOptions,
    compile_iree_mlir_to_vmfb,
    lower_and_compile_to_iree,
    lower_llm_mlir_to_iree,
)

__all__ = [
    "IREELoweringOptions",
    "compile_iree_mlir_to_vmfb",
    "lower_and_compile_to_iree",
    "lower_llm_mlir_to_iree",
]
