# MLIR-LLM

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/llm%20Dialect-v0.4.0-green.svg)](./Version.cmake)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](./pyproject.toml)
[![Backend](https://img.shields.io/badge/IREE-CPU%20%7C%20CUDA%20%7C%20ROCm%20%7C%20Vulkan%20%7C%20Metal-orange.svg)](#快速构建与使用)

开源、零模型硬编码、硬件无关的高层嵌套混合 MLIR 编译与推理框架（`llm` Dialect v0.4）：直接从普通无 Cache 的 PyTorch / Hugging Face Transformers 模型自动推导自回归增量状态、在编译期对数学原语进行 Fail-Closed 数值认证，并通过 **Torch-MLIR + IREE** 降级编译为脱离 Python/PyTorch 依赖的跨硬件原生 `.vmfb` 可执行产物（`llvm-cpu` / `cuda` / `rocm` / `vulkan-spirv` / `metal-spirv`），零拷贝直挂 `.safetensors` 权重执行生产级推理。

---

## 编译与推理流水线

```text
Hugging Face / PyTorch (无 Cache 普通模型)
        │
        ▼  [frontend/capture.py] backed_size_oblivious + AST for->scan + K=3 静态循环重卷
   动态符号 FX 图（无模型家族硬编码、无定长序列泄漏）
        │
        ▼  [analysis/ + passes/] 时间轴分析 + 异构状态推导 + Fail-Closed 数值等价认证
   嵌套 llm + torch Dialect MLIR + llm_manifest.json (含 StateContract)
        │
        ▼  [backends/iree/lowering.py] M=1 Decode 特化 + iree.abi.tied + O(w) Ring KV + 零循环静态 GDN
   跨硬件原生 .vmfb（< 2 MB） + 零拷贝直挂原始 .safetensors 权重
        │
        ▼  [runtime/iree_runtime.py 或纯 C++ iree-run-module]
   LLM / 多模态 VLM / 混合线性注意力模型生产推理
```

---

## 核心特性

- **零模型名分发的纯图结构推导（Zero Model-Name Dispatch）**
  - 状态表、KV 头共享、滑动窗口、卷积状态与线性注意力递推矩阵 100% 从捕获的 FX 计算图与张量拓扑自动推导，由 [`python/tests/test_no_arch_dispatch.py`](./python/tests/test_no_arch_dispatch.py) 的静态 AST/C++ 扫描门禁与**匿名重命名不变性测试**机械化守护。
- **双引擎循环捕获与无特化符号导出**
  - **前端符号捕获（`frontend/capture.py`）**：开启 `backed_size_oblivious` 抑制 `0/1` 长度特化 Guard，内置零权重拷贝 Python AST `for t in range(seq): -> higher_order.scan` 自动提升与局部无别名 FX 函数化。
  - **静态展开循环重卷（`analysis/loop_reroll.py`）**：对含长度分支/分块 Padding 的复杂混合架构（如 Gated Delta Net 的 63 步下三角前向代换与 K-chunk 递推扫描），支持 `K=3` 小步长静态捕获 → 循环同构重卷 → 符号维度泛化。
- **编译期 Fail-Closed 数值等价认证（`passes/certification.py`）**
  - 遵循 *"Certify first, lower second, fail-closed"* 准则：所有高层原语提升（`llm.gdn_chunk`、`llm.causal_conv1d`、`llm.attention`）在编译期自动与原始捕获 FX 子图进行随机样本前向数值对拍；一旦语义偏离容差阈值即自动安全降级为通用 `llm.recurrent_scan` / `torch` 子图。
- **显式状态恢复契约（`StateContract`）与 `O(w)` 环形窗口缓存**
  - C++ `mlir-llm-translate` 与 Python 导出器统一生成 `state_contracts`（区分 `truncatable` 前缀 KV 与 `length_bound` 环形窗口/卷积/递推状态）。
  - 滑动窗口注意力在 IREE 侧自动降级为容量 `min(max_cache_len, w)` 的 **`O(w)` 环形缓冲区**；`IREELLMRuntime` 原生提供 `O(1)` `truncate()`（对 `length_bound` 状态 Fail-Closed 拒绝）、COW `snapshot()` / `restore()` 与精确驻留字节审计 `retention_report()`。
- **多后端 AOT 原生编译与单步 Decode 深度特化（`backends/iree/`）**
  - 基于 SSA 形状传播自动对 `@decode` 执行静态 `seq_len = 1`（`M = 1` GEMV）特化（正确推导展平维度如 `[1, 1, 16, 128] -> [16, 128]`）；
  - 针对混合线性注意力生成零循环、全静态单步 GDN 辅助函数（`__gdn_step_m1_*`），并将 `exp(g)` 融合进 `kv_mem` 与 `st_next` 消除中间状态显存读写；
  - 通过 `iree.abi.tied` 原地绑定状态缓冲区消除状态拷贝，并默认开启横向收缩融合（Horizontal Contraction Fusion）与 CPU 微内核（`ukernels`）。

---

## 性能统计与精度验证

### 测试环境

- **GPU**：NVIDIA GeForce RTX 5080（16 GB VRAM，Blackwell `sm_120`，Driver 580.142，CUDA 13.0）
- **CPU**：Intel Core Ultra 7 265K（20 Cores），62 GiB RAM，Linux
- **软件栈**：Python `3.12`、`PyTorch 2.14.0`、`Transformers 5.27.1`、`Torch-MLIR 20261101`、`IREE 3.15.0`
- **默认编译参数**：`--backend cuda --target-chip sm_120 --opt-level O3 --max-cache-len 512`（`bf16` 权重零拷贝直挂）

### 1. 混合线性注意力多模态模型：`Qwen3.5-0.8B`

> 模型结构：24 层混合架构（18 层 Gated Delta Net 线性注意力 + 6 层 GQA 全注意力 + 12 层视觉编码器），框架**零模型硬编码自动推导出 42 个异构状态**（`18 conv_state + 18 recurrent_state + 6 kv_cache`）。
> 编译与资源开销：IREE `sm_120` 编译耗时 **`7.97 s`**，产物体积 **`1.8 MB`**（`.cuda.vmfb`），运行时初始化 **`0.95 s`**，峰值显存 **`1.90 GB`**。

#### RTX 5080 (`sm_120`) 推理吞吐与延迟（中位数，Decode 统计 63 步平均）

| 场景 | MLIR-LLM IREE `sm_120`<br>（O3 + M=1 + tied + 静态 GDN） | 优化前 IREE `sm_120`<br>（仅 O3 动态 Decode） | PyTorch CUDA<br>（Eager `bf16`） | Decode 相对加速 |
| :--- | :---: | :---: | :---: | :---: |
| **Short (5 tok) Prefill** | **12.89 ms** (387.9 tok/s) | 12.43 ms | 21.89 ms | — |
| **Short (5 tok) Decode** | **3.98 ms/tok (251.34 tok/s)** | 6.59 ms/tok (151.71 tok/s) | 14.03 ms/tok (71.25 tok/s) | **3.53×** vs PT / **1.66×** vs 优化前 |
| **Long (61 tok) Prefill** | 101.43 ms (601.4 tok/s) | — | 22.15 ms | — |
| **Long (61 tok) Decode** | **3.91 ms/tok (255.81 tok/s)** | — | 14.04 ms/tok (71.21 tok/s) | **3.59×** vs PT |
| **Cross-chunk (92 tok) Prefill** | 141.76 ms (649.0 tok/s) | 155.81 ms (590.5 tok/s) | 23.81 ms | — |
| **Cross-chunk (92 tok) Decode** | **4.16 ms/tok (240.21 tok/s)** | 6.59 ms/tok (151.71 tok/s) | 14.07 ms/tok (71.10 tok/s) | **3.38×** vs PT / **1.58×** vs 优化前 |
| **Long (256 tok) Prefill** | 391.85 ms (653.3 tok/s) | — | 26.85 ms | — |
| **Long (256 tok) Decode** | **4.18 ms/tok (239.01 tok/s)** | — | 13.97 ms/tok (71.57 tok/s) | **3.34×** vs PT |

> CPU 参考（同一份导出 IR 切换 `--backend llvm-cpu`）：在 Intel Core Ultra 7 265K 上无需修改一行模型代码即可达到 **`28.10 tok/s`** Decode。

#### 数值精度对齐（vs PyTorch CUDA `bf16`）

| 测试 Prompt | 首 Token 余弦相似度 (`cos_sim`) | 最大绝对误差 (`max_abs`) | 连续 32 步 Greedy 逐 Token 一致率 |
| :--- | :---: | :---: | :---: |
| Short (5 tok) | `0.999972` | `0.1875` | **32 / 32 (100%)** |
| Long (61 tok) | `0.999869` | `0.2031` | **32 / 32 (100%)**（Top-5 完全一致） |
| Cross-chunk (92 tok) | `0.999956` | `0.2188` | **32 / 32 (100%)**（Top-5 完全一致） |

### 2. 多模态 4 阶段视觉语言模型：`Qwen3-VL-2B-Instruct`

> 完整 4 阶段流水线：`@image_encoder` → `@language_model` → `@lm_head` → `@decode`（3D mRoPE + GQA KV Cache，单 `.vmfb` 产物体积 `1.3 MB`）。

#### RTX 5080 编译调优消融与对比（`bf16`，`max_cache_len=512`）

| 编译配置 | VMFB 大小 | Prefill 5 tok (TTFT) | Prefill 119 tok | Decode (63 steps) | 相对默认 `sm_80` 基线 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sm_80`（默认优化） | 1342 KB | 109.80 ms | 2506.03 ms (47.5 tok/s) | 29.96 ms/tok (33.38 tok/s) | 1.0× |
| `sm_120`（默认优化） | 1361 KB | 111.23 ms | 2505.52 ms (47.5 tok/s) | 29.76 ms/tok (33.60 tok/s) | 1.0× |
| `sm_80` + `O3` + 水平融合 | 1305 KB | 15.84 ms | 256.25 ms (464.4 tok/s) | 6.87 ms/tok (145.46 tok/s) | Decode **4.36×** / P119 **9.78×** |
| `sm_120` + `O3`（纯 `O3`） | 1322 KB | **15.09 ms** | 253.62 ms (469.2 tok/s) | 6.86 ms/tok (145.79 tok/s) | Decode **4.37×** / P119 **9.88×** |
| **`sm_120` + `O3` + 水平融合** | **1322 KB** | **15.31 ms** | **252.93 ms (470.5 tok/s)** | **6.64 ms/tok (150.6 tok/s)** | Decode **4.51×** / P119 **9.91×** |
| *参考：PyTorch CUDA (Eager `bf16`)* | — | 26.37 ms | 16.89 ms (7047.0 tok/s) | 10.78 ms/tok (92.75 tok/s) | *IREE Decode 领先 **1.62×*** |

> 图文多模态 4 阶段端到端实测（`sm_120` + `O3`）：80-token 语言 Prefill + `lm_head` 从 `1675 ms` 降至 **`178 ms`**（提速 **9.4×**），Decode 达 **`148.82 tok/s`**（`6.72 ms/tok`）。

### 3. 性能分析与优化观察

- **Decode 显著领先 PyTorch Eager**：得益于无 Python 调度开销、静态 `M=1` 形状特化、`iree.abi.tied` 原地状态更新、水平收缩融合以及零循环静态单步 GDN，在 `Qwen3.5-0.8B` 与 `Qwen3-VL-2B` 上分别达到 PyTorch Eager 的 **3.59×** 与 **1.62×**。
- **当前已知 Prefill 瓶颈（规划中）**：
  - `llm.gdn_chunk` 在 Prefill 阶段当前 lower 为逐 token 的 `scf.for` 串行递推（约 `1.5 ms/tok`），后续实现 **WY-form chunkwise parallel GEMM** lowering 后，长上下文 Prefill 吞吐可望提升一个数量级；
  - 视觉编码器动态 SDPA 尚受限于上游 IREE `Padding OnlineAttention without existing mask` 路径，后续将通过显式 mask 注入或分块注意力优化。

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

### 1. Python 环境安装（推荐 `uv`）

> 如只需使用导出、IREE 多后端编译与原生推理管线，仅安装 Python 工具链即可独立运行，无需预先构建 LLVM/MLIR。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[torch-mlir,iree,dev]"
```

### 2. C++/MLIR 工具链构建（可选）

```bash
cmake --preset local-llvm
cmake --build build --target mlir-llm-opt mlir-llm-translate -j$(nproc)

# 验证方言解析与 Verifier
./build/bin/mlir-llm-opt mlir-llm/test/Dialect/LLM/ops.mlir

# 验证 C++ llm_manifest.json（含 state_contracts）导出
./build/bin/mlir-llm-translate --llm-to-manifest mlir-llm/test/Dialect/LLM/ops.mlir
```

### 3. 导出、编译与原生推理（纯文本 LLM / 混合线性注意力 / 多模态 VLM）

```bash
# Step 1: 无 Cache 图驱动导出嵌套 llm + torch MLIR 与契约清单
.venv/bin/mlir-llm-export \
  --model /path/to/hf_checkpoint \
  --capture-mode graph \
  --output-dir out/my_model

# Step 2: 降级为 IREE Input MLIR 并编译多硬件后端 .vmfb
#         （默认开启 O3、Decode M=1 形状特化、iree.abi.tied 原地状态绑定、水平融合与静态单步 GDN）
.venv/bin/mlir-llm-compile-iree --export-dir out/my_model --backend llvm-cpu --max-cache-len 512
.venv/bin/mlir-llm-compile-iree --export-dir out/my_model --backend cuda --target-chip sm_120 --opt-level O3 --max-cache-len 512
.venv/bin/mlir-llm-compile-iree --export-dir out/my_model --backend cuda --target-chip sm_80  --opt-level O3 --max-cache-len 512
.venv/bin/mlir-llm-compile-iree --export-dir out/my_model --backend rocm --target-chip gfx942 --opt-level O3 --max-cache-len 512

# Step 3: 使用通用 IREELLMRuntime 直挂原始 .safetensors 执行推理（支持纯文本与 --image 图文多模态）
.venv/bin/mlir-llm-run-iree \
  --export-dir out/my_model \
  --vmfb out/my_model/my_model.cuda.vmfb \
  --device cuda \
  --tokenizer /path/to/hf_checkpoint \
  --max-cache-len 512 \
  --prompt "The capital of France is" \
  --max-new-tokens 32
```

也可以完全脱离 Python，直接使用 IREE 官方纯 C++ 工具 `iree-run-module` / `iree-benchmark-module` 运行编译出的 `.vmfb`（`@decode` 输入已特化为静态 `1x1xi64`）：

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

## 路线图（Roadmap）

- [ ] `llm.gdn_chunk` 的 WY-form Chunkwise Parallel GEMM Prefill Lowering（大幅加速长上下文 Prefill）
- [ ] 多模态视觉编码器动态 SDPA 显式 Mask / 分块优化
- [ ] PagedAttention / Continuous Batching 多请求调度（Tier 2 运行时契约）
- [ ] INT4 / FP8 权重量化原语与自定义 GPU Transform Dialect Tuning Spec

---

## License

Apache License 2.0（详见 [LICENSE](./LICENSE)）。
