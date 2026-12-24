# MLIR-LLM

开源、零模型硬编码、硬件无关的高层嵌套混合 MLIR 编译与推理框架（`llm` Dialect v0.4）：直接从普通无 Cache 的 PyTorch / Hugging Face Transformers 模型自动推导自回归增量状态、编译期认证数学原语，并通过 **Torch-MLIR + IREE** 降级编译为脱离 Python/PyTorch 的跨硬件原生 `.vmfb` 可执行产物（`llvm-cpu` / `cuda` / `rocm` / `vulkan-spirv` / `metal-spirv`），零拷贝直挂 `.safetensors` 权重执行生产推理。

完整方言与架构设计文档请参见：[LLM Dialect 规范与架构设计文档.md](./LLM%20Dialect%20规范与架构设计文档.md)（v0.4）。

---

## 核心特性

- **零模型名分发的纯图结构推导（Zero Model-Name Dispatch）**
  - 状态表、KV 头共享、滑动窗口与混合递推结构 100% 从捕获的 FX 计算图与张量拓扑自动推导，由 [`python/tests/test_no_arch_dispatch.py`](./python/tests/test_no_arch_dispatch.py) 静态 AST/C++ 扫描门禁与**匿名重命名不变性测试**机械化守护。
- **双引擎循环捕获与无特化符号导出**
  - **前端符号捕获（`frontend/capture.py`）**：开启 `backed_size_oblivious` 抑制 `0/1` 长度特化 Guard，内置零权重拷贝 Python AST `for t in range(seq): -> higher_order.scan` 自动提升与局部无别名 FX 函数化。
  - **静态展开循环重卷（`analysis/loop_reroll.py`）**：对含长度分支/分块 Padding 的复杂混合架构（如 Gated Delta Net 的 63 步下三角前向代换与 K-chunk 递推扫描），支持 `K=3` 小步长静态捕获 → 循环同构重卷 → 符号维度泛化。
- **编译期 Fail-Closed 数值等价认证（`passes/certification.py`）**
  - 遵循 *"Certify first, lower second, fail-closed"* 准则：所有高层原语提升（`llm.gdn_chunk`、`llm.causal_conv1d`、`llm.attention`）在编译期自动与原始捕获 FX 子图进行随机样本前向数值对拍；一旦语义偏离容差阈值自动安全降级为通用 `llm.recurrent_scan` / `torch` 子图。
- **显式状态恢复契约（`StateContract`）与 `O(w)` 环形窗口缓存**
  - C++ `mlir-llm-translate` 与 Python 导出器统一生成 `state_contracts`（区分 `truncatable` 前缀 KV 与 `length_bound` 环形窗口/卷积/递推状态）。
  - 滑动窗口注意力在 IREE 侧自动降级为容量 `min(max_cache_len, w)` 的 **`O(w)` 环形缓冲区**；`IREELLMRuntime` 原生提供 `O(1)` `truncate()`（对 `length_bound` 状态 Fail-Closed 拒绝）、COW `snapshot()` / `restore()` 与精确驻留字节审计 `retention_report()`。
- **多后端 AOT 原生编译与单步 Decode 特化（`backends/iree/`）**
  - 自动对 `@decode` 执行静态 `seq_len = 1`（`M = 1` GEMV）特化、消除因果掩码构造开销、通过 `iree.abi.tied` 原地绑定状态缓冲区消除 KV 拷贝，并默认开启横向收缩融合（Horizontal Contraction Fusion）与 CPU 微内核（`ukernels`）。

---

## 目录结构

```text
mlir-llm/
├── CMakeLists.txt                       # 顶层 CMake 入口（LLVM/MLIR + 可选 Torch-MLIR）
├── CMakeOptions.cmake                   # 特性开关（MLIR_LLM_ENABLE_TORCH / TESTING / PYTHON）
├── CMakePresets.json                    # CMake 预设（local-llvm / debug / release / with-torch-mlir）
├── DependencyProvider.cmake             # 依赖管理（LLVM/MLIR、llvm/torch-mlir）
├── Version.cmake                        # 版本号（0.4.0）
├── LICENSE                              # Apache-2.0 开源许可证
├── pyproject.toml                       # Python 包与 CLI 脚本配置
├── mlir-llm/                            # [模块 1] C++/MLIR 方言、Pass、Manifest 导出器与工具
│   ├── include/mlir-llm/Dialect/LLM/    # TableGen ODS (Dialect/Enums/Types/Attrs/Ops/Passes)
│   ├── lib/                             # Dialect / Verifier / Transforms / ManifestExporter / CAPI
│   ├── tools/
│   │   ├── mlir-llm-opt/                # 方言语法校验与 Pass 优化驱动工具
│   │   └── mlir-llm-translate/          # llm.model -> llm_manifest.json（含 state_contracts）
│   └── test/Dialect/LLM/ops.mlir        # MLIR 方言回归测试
└── python/                              # [模块 2] 图捕获前端、认证提升、IREE 编译后端与通用运行时
    ├── mlir_llm/
    │   ├── config.py                    # StageRole / PortKind / StateSpec / DynamicProfile
    │   ├── exporter.py                  # LLMExporter 与 mlir-llm-export CLI
    │   ├── cli_iree.py                  # mlir-llm-compile-iree 与 mlir-llm-run-iree CLI
    │   ├── frontend/
    │   │   ├── capture.py               # backed_size_oblivious、AST for->scan 提升、局部 FX 函数化
    │   │   ├── transformers_bridge.py   # 对接 decompose_for_generation 与零拷贝 Safetensors 索引
    │   │   └── torch_mlir_bridge.py     # Torch-MLIR FxImporter 桥接
    │   ├── analysis/
    │   │   ├── time_coord.py            # 时间轴传播与前缀坐标稳定性分析
    │   │   ├── loop_reroll.py           # K=3 静态循环同构重卷与符号泛化
    │   │   └── region_extractor.py      # 跨 Token 区域提取、生产者共享与 StateContract 推导
    │   ├── passes/
    │   │   ├── pattern_lifting.py       # GDN / RecurrentScan 高层算子提升
    │   │   ├── certification.py         # 编译期 Fail-Closed 数值等价认证器
    │   │   └── fx_to_llm.py             # FX -> 嵌套 llm + torch Dialect IR 合成器
    │   ├── backends/iree/lowering.py    # llm + torch -> IREE Input MLIR 降级与多后端 .vmfb 编译
    │   └── runtime/iree_runtime.py      # Manifest 驱动零模型代码通用推理运行时（LLM + 多模态 VLM）
    └── tests/                           # 单元测试、IREE 端到端对拍与零架构分发门禁
```

---

## 快速构建与使用

### 1. C++/MLIR 工具链构建

```bash
cmake --preset local-llvm
cmake --build build --target mlir-llm-opt mlir-llm-translate -j$(nproc)

# 验证方言解析与 Verifier
./build/bin/mlir-llm-opt mlir-llm/test/Dialect/LLM/ops.mlir

# 验证 C++ llm_manifest.json（含 state_contracts）导出
./build/bin/mlir-llm-translate --llm-to-manifest mlir-llm/test/Dialect/LLM/ops.mlir
```

### 2. Python 环境安装

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[torch-mlir,iree,dev]"
```

### 3. 导出、编译与原生推理（纯文本 LLM & 多模态 VLM）

```bash
# Step 1: 无 Cache 图驱动导出嵌套 llm + torch MLIR 与契约清单
.venv/bin/mlir-llm-export \
  --model /path/to/hf_checkpoint \
  --capture-mode graph \
  --output-dir out/my_model

# Step 2: 降级为 IREE Input MLIR 并编译多硬件后端 .vmfb（默认启用 Decode M=1 特化、原地状态绑定与 ukernels）
.venv/bin/mlir-llm-compile-iree --export-dir out/my_model --backend llvm-cpu --max-cache-len 256
.venv/bin/mlir-llm-compile-iree --export-dir out/my_model --backend cuda --target-chip sm_80 --max-cache-len 256
.venv/bin/mlir-llm-compile-iree --export-dir out/my_model --backend rocm --target-chip gfx942 --max-cache-len 256

# Step 3: 使用通用 IREELLMRuntime 直挂原始 .safetensors 执行自回归生成
.venv/bin/mlir-llm-run-iree \
  --export-dir out/my_model \
  --vmfb out/my_model/my_model.llvm-cpu.vmfb \
  --tokenizer /path/to/hf_checkpoint \
  --max-cache-len 256 \
  --prompt "The capital of France is" \
  --max-new-tokens 20
```

也可以完全脱离 Python，直接使用 IREE 官方纯 C 工具 `iree-run-module` / `iree-benchmark-module` 运行编译出的 `.vmfb`（注意 `@decode` 输入已特化为静态 `1x1xi64`）：

```bash
KV_IN=(); for i in $(seq 1 24); do KV_IN+=(--input="2x1x2x256x64xbf16=0"); done
.venv/bin/iree-benchmark-module \
  --device=local-task \
  --module=out/my_model/my_model.llvm-cpu.vmfb \
  --parameters=model=/path/to/hf_checkpoint/model.safetensors \
  --function=decode \
  --input="1x1xi64=[[12095]]" \
  --input="1x1xi64=[[5]]" \
  --input="5i64" \
  "${KV_IN[@]}" \
  --benchmark_repetitions=3
```

### 4. 运行全量测试与架构纯洁性门禁

```bash
PYTHONPATH=python .venv/bin/python -m unittest discover -s python/tests -v
```

---

## License

Apache License 2.0（详见 [LICENSE](./LICENSE)）。
