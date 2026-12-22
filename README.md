# MLIR-LLM

开源、硬件无关、职责单一的高层嵌套混合 MLIR 方言（`llm` Dialect）及其面向 Hugging Face Transformers 与 **Torch-MLIR** 的前端导出库。

完整架构与规范请参见：[LLM Dialect 规范与架构设计文档.md](./LLM%20Dialect%20规范与架构设计文档.md)（v0.4）。

## 目录结构（参考 MLIR-TensorRT）

```text
mlir-llm/
├── CMakeLists.txt                       # 顶层 CMake 入口（LLVM/MLIR + 可选 Torch-MLIR）
├── CMakeOptions.cmake                   # 特性开关（MLIR_LLM_ENABLE_TORCH / TESTING / PYTHON 等）
├── CMakePresets.json                    # CMake 预设（local-llvm / debug / release / with-torch-mlir）
├── DependencyProvider.cmake             # 依赖管理（LLVM/MLIR、llvm/torch-mlir）
├── Version.cmake                        # 版本号（0.4.0）
├── pyproject.toml                       # Python 导出库包配置
├── build_tools/cmake/                   # 公共 CMake 辅助宏（AddMLIRLLM.cmake）
├── third_party/torch-mlir-cmake/        # Torch-MLIR C++ CMake 集成包装
├── mlir-llm/                            # [模块 1] C++/MLIR 方言、Pass、Manifest 导出器与工具
│   ├── include/
│   │   ├── mlir-llm/
│   │   │   ├── Dialect/LLM/IR/          # TableGen ODS (Dialect/Enums/Types/Attrs/Ops) 与头文件
│   │   │   ├── Dialect/LLM/Transforms/  # Passes.td（内层 torch 降级与可选 Region 内联回退）
│   │   │   └── Target/Manifest/         # llm_manifest.json 导出器接口
│   │   └── mlir-llm-c/                  # C API（供 Python 绑定使用）
│   ├── lib/                             # Dialect / Verifier / Transforms / Target / CAPI 实现
│   ├── tools/
│   │   ├── mlir-llm-opt/                # 方言优化与验证驱动工具
│   │   └── mlir-llm-translate/          # llm.model -> llm_manifest.json 转换驱动工具
│   └── test/                            # LLVM lit 回归测试集
└── python/                              # [模块 2] Python 导出库（Transformers + Torch-MLIR）
    ├── mlir_llm/
    │   ├── config.py                    # StageRole / PortKind / StateSpec / DynamicProfile
    │   ├── exporter.py                  # LLMExporter 与 mlir-llm-export CLI
    │   ├── frontend/
    │   │   ├── transformers_bridge.py   # 对接 transformers decompose_for_generation 与状态表推导
    │   │   └── torch_mlir_bridge.py     # 基于 torch-mlir (FxImporter / torch_mlir.fx) 转 torch Dialect
    │   ├── passes/interception.py       # Dynamo 扁平化前的高层算子/层边界拦截规则
    │   └── ir/builder.py                # 组装嵌套 llm + torch IR 与 llm_manifest.json
    └── tests/                           # Python 单元测试
```

## 核心模块与 Torch-MLIR 集成

1. **`mlir-llm/`（C++/MLIR 实现）**
   - 实现规范 v0.4 的全部核心类型（`!llm.kv_cache`、`!llm.recurrent_state`、`!llm.conv_state`、`!llm.weight`）、属性与枚举（`#llm.role`、`#llm.port`、`#llm.mixer`、`#llm.ffn_kind`、`#llm.attn_mode`、`#llm.profile`）以及高层算子与 Verifier。
   - 开启 `-DMLIR_LLM_ENABLE_TORCH=ON` 时通过 `DependencyProvider.cmake` 与 `third_party/torch-mlir-cmake/` 链接 `llvm/torch-mlir`，使 `mlir-llm-opt` 直接支持解析并降级嵌套 `llm` + `torch` 混合 IR。

2. **`python/mlir_llm/`（Transformers + Torch-MLIR Python 导出库）**
   - 通过 `transformers.exporters.utils.decompose_for_generation` 按原生生成阶段拆解模型（纯文本 `prefill` / `decode`；多模态 `<modality>_encoder` / 可选 `projector` / `language_model` / `lm_head` / `decode`）。
   - 在层与高层复合算子边界（`llm.layer`、`llm.moe`、`llm.attention`、`llm.gdn_*` 等）进行拦截，并使用 **`torch-mlir`**（`torch_mlir.fx.export_and_import` / `torch_mlir.extras.fx_importer.FxImporter`）将 PyTorch FX / `ExportedProgram` 计算图转换为 `torch` Dialect IR，组装外层 `llm` + 内层 `torch` 嵌套 IR 及 `llm_manifest.json`。

## 快速构建与验证

### C++/MLIR 构建（使用本地 LLVM/MLIR）

```bash
cmake --preset local-llvm
cmake --build build --target mlir-llm-opt mlir-llm-translate -j$(nproc)

# 验证 IR 解析与 Verifier
./build/bin/mlir-llm-opt mlir-llm/test/Dialect/LLM/ops.mlir

# 验证 llm_manifest.json 导出
./build/bin/mlir-llm-translate --llm-to-manifest mlir-llm/test/Dialect/LLM/ops.mlir
```

开启 C++ 侧 Torch-MLIR 集成（需提供本地 `torch-mlir` 源码或联网拉取）：

```bash
cmake --preset with-torch-mlir -DMLIR_LLM_TORCH_MLIR_SOURCE_DIR=/path/to/torch-mlir
```

### Python 导出库与 IREE 多后端编译推理

```bash
pip install -e ".[torch-mlir,iree,dev]"

# 1. 图驱动导出 LLM Dialect + Torch Dialect IR
mlir-llm-export --model /path/to/Qwen2.5-0.5B --capture-mode graph --output-dir out/qwen2_5

# 2. 降级为 IREE Input MLIR 并编译多后端 .vmfb（权重保持外部 Safetensors 零拷贝挂载）
mlir-llm-compile-iree --export-dir out/qwen2_5 --backend llvm-cpu --max-cache-len 512
mlir-llm-compile-iree --export-dir out/qwen2_5 --backend cuda --target-chip sm_80 --max-cache-len 512
mlir-llm-compile-iree --export-dir out/qwen2_5 --backend rocm --target-chip gfx942 --max-cache-len 512

# 3. 使用零模型定制代码的通用 IREELLMRuntime 执行自回归推理
mlir-llm-run-iree \
  --export-dir out/qwen2_5 \
  --vmfb out/qwen2_5/qwen2_5.llvm-cpu.vmfb \
  --tokenizer /path/to/Qwen2.5-0.5B \
  --prompt "The capital of France is" \
  --max-cache-len 512

# 4. 运行全量单元测试与 IREE 端到端对拍测试
PYTHONPATH=python python3 -m unittest discover -s python/tests -v
```
