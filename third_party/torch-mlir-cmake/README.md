# Torch-MLIR Integration

`mlir-llm` integrates [llvm/torch-mlir](https://github.com/llvm/torch-mlir) in two complementary ways:

1. **Python Frontend (`python/mlir_llm/frontend/torch_mlir_bridge.py`)**:
   Uses `torch_mlir.fx.export_and_import` / `torch_mlir.extras.fx_importer.FxImporter` to convert PyTorch FX graphs and `torch.export.ExportedProgram` subgraphs (captured via Hugging Face Transformers `decompose_for_generation`) into `torch` Dialect MLIR IR (`!torch.vtensor`, `torch.aten.*`), which is nested inside `llm.stage`, `llm.layer`, and optional `llm.<op>` regions.

2. **C++ Compiler / Pass Pipeline (`-DMLIR_LLM_ENABLE_TORCH=ON`)**:
   Follows the `mlir-tensorrt/third_party/torch-mlir-cmake` pattern to compile `TorchDialect` and `TorchConversionDialect` directly against the project's LLVM/MLIR installation so `mlir-llm-opt` can parse, verify, and lower nested `llm` + `torch` hybrid IR (e.g., `--llm-lower-nested-torch`).
