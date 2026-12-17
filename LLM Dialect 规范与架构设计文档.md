# **LLM Dialect 规范与架构设计文档**

**文档版本：** v0.4 开源规格草案  •  **项目定位：** 位于 Torch Dialect 之上的高层嵌套混合 MLIR 方言与通用推理 Runtime 契约  •  **更新日期：** 2026-12-17

**TL;DR 核心摘要：** 本文档定义了一套开源、硬件无关、职责单一的高层嵌套混合 MLIR 方言——`llm` Dialect。遵循「方言降级必须严格从高层到低层单调推进」「正交关注点解耦」与「与权威模型生态对齐」原则，`llm` Dialect 位于 `torch` Dialect 之上：模块边界直接对齐 Hugging Face Transformers 原生导出器（`export_for_generation`）的组件拆分契约（公共核心模块 `prefill`、`decode`、可选 `lm_head`，外加多个 `modality_encoder` 与可选 `projector`）；在 PyTorch Dynamo 将模型拍扁为标准 ATen 算子之前，通过外层 `llm` 结构保留模块拓扑、层级结构（Layer Region）、异构状态管理（KV Cache / Recurrent State / Conv State）、高层不可逆复合算子（MoE / Attention / Linear Attention / MRoPE）、Continuous Batching Packed ABI 与外部权重引用；层内常规计算及 ATen 缺失原生对应 op 的高层算子内部（如 `llm.moe` Region）直接嵌套 `torch` Dialect 表示。`llm` Dialect 刻意不承载量化表示，将量化作为正交维度交由内层方言或下游平台方言处理，保证方言粒度收敛与长期工程可维护性。

# **一、设计背景、核心理念与分层定位**

## **1.1 现状痛点与设计动因**

当前大语言模型与多模态模型（Dense LLM、Routed MoE、混合线性注意力 / 状态空间模型、动态分辨率 VLM 等）的编译与部署面临两类根本性问题：

1. **高层语义过早丢失与「先拆散再还原」的反模式：** 当直接使用 PyTorch Dynamo 导出整图时，框架会将大量高层大模型结构与语义（如阶段边界、层归属、MoE 路由分发合并、线性注意力递推、多模态位置编码）降级并拍扁为细粒度的标准 ATen 算子。一旦语义在前端丢失，后续在 `torch` 或 `stablehlo` 层试图通过脆弱的模式匹配去逆向还原，不仅工程维护成本极高，而且面对快速演进的模型变体极易失效。  
2. **独立子图缺乏编译-Runtime 统一执行契约：** 即便上游生态（如 Hugging Face Transformers 原生导出器）已经能够按生成阶段拆解出独立子图，导出结果仍是彼此孤立的计算图，不包含跨组件编排拓扑、逐层异构缓存规格与动态批处理端口契约，导致调用方和 Runtime 侧仍停留在人工适配阶段，必须手写大量模型胶水代码。

## **1.2 核心理念：高层优先、嵌套混合、职责单一、生态对齐**

`llm` Dialect 遵循四项核心架构原则：

* **严格从高层到低层单调降级（Monotonic Top-Down Lowering）：** `llm` Dialect 位于 `torch` Dialect 之上，在模型进入 `torch` / ATen 扁平化之前就完整保留大模型高层语义，彻底告别「先降级丢失语义、再逆向模式匹配恢复」的脆弱路径。  
* **嵌套混合方言（Nested Hybrid Dialect）：**`llm` Dialect 不重复定义基础张量算子。它作为外层高层语义容器，其内部（`llm.stage`、`llm.layer` 以及 `llm.moe` 等高层复合算子的 Region 内部）直接嵌套 `torch` Dialect 表达细粒度计算。随着编译推进，内层载荷可单调降级（`torch` → `stablehlo` / `linalg`），而外层 `llm` 语义骨架保持稳定，直至最终进入目标平台降级。  
* **职责与粒度严格单一化（Single Responsibility）：**`llm` Dialect 只表达大模型的结构拓扑、状态生命周期与不可逆高层语义，**不承载量化表示**，也不耦合底层硬件排布。量化配方、低比特类型与反量化算子属于正交维度，由内层方言（如 `torch` / MLIR `quant`）或下游平台特定方言独立承载，避免方言产生组合爆炸、显著提升工程可维护性。  
* **对齐权威生态与 IR 即契约（Ecosystem Alignment & IR as Contract）：** 阶段划分与 Hugging Face Transformers 原生 `export_for_generation` 保持 1:1 兼容，并在此基础上补齐 Runtime 所需的一切结构元数据（阶段拓扑、端口 ABI、逐层异构状态表、多模态几何映射、动态 Profile 边界、权重索引），使通用 Runtime 按规格开发即可跨模型复用。

## **1.3 分层架构与单调降级路径**

在开源 AI 编译栈中，`llm` Dialect 处于最顶层，与下层方言构成清晰的单调降级层次：

| 编译层级 | IR 形态 | 核心职责 | 硬件相关性 |
| :---- | :---- | :---- | :---- |
| L0：模型前端拦截与导出 | Transformers 原生拆解（`decompose_for_generation`）+ `torch.export` / FX + **Torch-MLIR**（`FxImporter`） | 在模块、层与高层复合算子边界拦截，避免整图拍扁为 ATen；通过 `torch-mlir` 将局部 PyTorch 计算图转换为 `torch` Dialect，直接构造外层 `llm` + 内层 `torch` 的嵌套混合 IR | 完全无关 |
| L1：高层嵌套混合层（本文档） | `llm` Dialect（外层）+ 嵌套 `torch` Dialect（内层） | 完整保留模块拓扑、层 Region、异构状态类型、MoE 等高层语义算子（含内部 `torch` Region）、Packed ABI 与权重引用；导出通用 Runtime Manifest | 完全无关 |
| L2：内层张量规整层 | `llm` Dialect（外层）+ 嵌套 `stablehlo` / `linalg`（内层） | 保持外层 `llm` 语义与结构不变，将内层 `torch` Dialect 单调降级为规范化张量 IR，执行静态形状推导、常量折叠与层内通用图优化 | 完全无关 |
| L3：平台特定 LLM 方言层 | 各平台定制 LLM Dialect（如 `<vendor>_llm` / `npu_llm` / `gpu_llm`） | 通过 `--convert-llm-to-<target>` 将外层 `llm` 算子、层作用域与状态句柄映射为平台原生融合算子与内存协议，并结合平台能力处理量化与硬件优化；对不支持的高层算子直接内联其内层 Region 降级 | 强相关 |
| L4：目标引擎与通用 Runtime | 平台执行引擎 \+ 通用 LLM Runtime | 按 `llm_manifest.json` 契约加载多阶段产物、分配异构状态池、执行 Continuous Batching 调度与推理 | 强相关 |

## **1.4 Goals 与 Non-Goals**

* **Goals：** 与 Hugging Face Transformers 原生导出器组件拆分保持一致；在 `torch` Dialect 之前无损保留大模型模块、层、状态与高层复合算子语义；支持以嵌套混合方言形态包裹 `torch` Dialect（及后续降级的 `stablehlo`/`linalg`）；提供严格单调的渐进式 Lowering 路径对接任意平台特定 LLM 方言；驱动通用 Runtime 零定制代码复用。  
* **Non-Goals：**  
  * **不承载量化表示：** 不在 `llm` Dialect 中定义量化编码属性、量化张量类型或量化专用算子（量化作为正交能力交由内层方言或下游平台特定方言处理）；  
  * **不重复定义基础张量算子：** 不替代 `torch` / `stablehlo` / `linalg` 表达通用数学与线性代数算子（如 add/mul/linear/reshape 等）；  
  * **不绑定硬件细节：** 不在 `llm` 层绑定任何特定芯片的片上缓存大小、Tile 切分、指令集或私有权重二进制格式。

# **二、核心类型系统与属性体系（Types & Attributes）**

为使编译器优化和通用 Runtime 均能以强类型方式解析模型规格，`llm` Dialect 定义了极简且职责清晰的核心类型与属性。

## **2.1 一等公民状态类型（First-Class State Types）**

状态类型将原本退化为普通张量的缓存显式化，使混合架构中每层的缓存语义清晰可读：

| 类型语法 | 关键参数 | 适用算法与场景 |
| :---- | :---- | :---- |
| `!llm.kv_cache<mode, heads, head_dim, elem_type, window_size?, kv_lora_rank?>` | `mode`: `dense` / `sliding_window` / `sparse` / `mla`；`heads`: KV 头数；`head_dim`: 头维度；`elem_type`: 元素类型 | 标准 MHA/GQA、滑动窗口注意力、稀疏注意力、MLA 低秩压缩缓存 |
| `!llm.recurrent_state<mode, shape, elem_type>` | `mode`: `gdn` / `mamba` / `rwkv` / `linear_attn`；`shape`: 固定状态张量维度（如 `[num_heads, k_dim, v_dim]`） | 线性注意力与状态空间模型（Gated Delta Rule、Mamba/SSM、RWKV 等） |
| `!llm.conv_state<kernel_size, channels, elem_type>` | `kernel_size`: 卷积核宽；`channels`: 通道数 | 线性注意力 / SSM 中的因果深度卷积（Causal Conv1d）历史窗口状态 |

## **2.2 外部权重句柄类型**

为支持超大参数量模型的低内存编译与零拷贝权重加载，`llm` Dialect 禁止在 IR 中内联巨型权重常量，改由轻量外部权重句柄描述：

* **权重类型 `!llm.weight<shape, elem_type>`**：配合 `llm.weight_ref` 算子指向标准外部权重索引（如基于 Safetensors 的 `weights_index.json` 分片与 key），仅表达逻辑形状与元素类型，不耦合具体量化或存储打包格式。

## **2.3 阶段角色、端口 ABI 与混合器属性**

* **阶段角色 `#llm.role<...>`**：与 Transformers 原生导出器 1:1 对齐，枚举值包含 `modality_encoder`、`projector`、`prefill`、`decode`、`lm_head`。  
* **端口语义 `#llm.port<kind, ...>`**：标注函数参数的运行时角色，包括 `input_ids`、`pixel_values`、`audio_features`、`media_grid_thw`、`modality_embeds`、`hidden_states`、`position_ids`（可带 `dims = 1 | 3` 区分 1D RoPE 与 3D MRoPE）、`batch_offset`（Continuous Batching 累计序列边界）、`slot_mapping`、`seq_lens`、`token_indices`、`logits`。  
* **层类型与混合器 `#llm.mixer<...>`**：枚举 `dense_attn`、`gqa`、`mla`、`sparse_attn`、`sliding_window`、`gdn`、`mamba`、`linear_attn`、`custom`。  
* **动态 Profile 与符号约束 `#llm.profile<...>`**：声明 `prefill_max_batch`、`decode_max_batch`、`max_context_len`、`speculative_tokens` 以及跨端口符号等式（`llm.shape_equalities`），为中端形状推导与 Runtime 显存预估提供统一依据。

# **三、模块拓扑与执行图规范（Module & Stage Hierarchy）**

## **3.1 顶层容器 `llm.model`**

`llm.model` 是单个完整大模型的根容器，封装全部阶段子图、全局配置契约与执行管线定义：

* 持有全局属性：`vocab_size`、`hidden_size`、`weights_index`、`profiles`。  
* 包含若干 `llm.stage`（模块计算图）以及一个声明式 `llm.pipeline`（阶段调度拓扑）。

## **3.2 标准阶段定义 `llm.stage`（对齐 Hugging Face Transformers 原生导出器）**

为避免前端二次魔改模型结构，`llm.stage` 的模块拆分严格对齐 Hugging Face Transformers 原生导出器（`export_for_generation` / `decompose_for_generation`）的组件约定——**不单独拆出 `text_embedding` 或 `multimodal_merger`**，而是按纯文本与多模态两类形态收敛为以下标准阶段角色：

* **纯文本生成模型：** 包含 `prefill` 与 `decode` 两个核心阶段（词表嵌入与 `lm_head` 自然包含在各自图内，也可按需拆出独立 `lm_head`）。  
* **多模态生成模型：** 将预填充路径拆分为 1..N 个 `modality_encoder`（通过 `get_encoder(modality="image" | "audio")` 自动发现）、可选 `projector`（仅当模型暴露 `multi_modal_projector` / `connector` / `embed_vision` / `embed_audio` 时出现）、`prefill`（对应多模态拆分出的 `language_model` 主干，通过 `get_decoder()` 发现）以及独立 `lm_head`，再配合公共的 `decode` 阶段。

| 阶段角色（\#llm.role） | 对应 Transformers 组件 | 核心职责 | 典型输入端口（\#llm.port） | 典型输出端口 | 出现条件 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| `modality_encoder` | `image_encoder`、`audio_encoder` 等（0..N 个） | 视觉/音频等非文本模态特征编码（附 `modality = "image" | "audio"` 及网格几何属性） | `pixel_values` / `audio_features`、`media_grid_thw` | `modality_embeds` | 仅多模态模型 |
| `projector` | `multi_modal_projector`（及 `connector` 等别名） | 将编码器输出特征投影对齐至语言模型隐层维度 | `modality_embeds` | `modality_embeds` | 可选（模型显式暴露投影器时） |
| `prefill` | 纯文本 `prefill` / 多模态 `language_model` | 提示词并行前向计算（含图内词表嵌入及多模态特征融合），初始化各层状态 | `input_ids`（及可选 `modality_embeds`）、`position_ids`、`batch_offset`、逐层初始状态句柄 | `hidden_states`（或纯文本直接输出 `logits`）、逐层更新后状态 | 必选 |
| `decode` | `decode` | 自回归单步或多步（投机采样）解码，读取并增量更新各层状态 | `input_ids`、`position_ids`、`batch_offset`、`slot_mapping`、逐层状态 | `logits`（或 `hidden_states`）、逐层更新后状态 | 必选 |
| `lm_head` | `lm_head` | 输出侧词表投影头，可选内置 `token_select` 仅对有效末位 token 计算 logits | `hidden_states`、`token_indices`（可选） | `logits` | 多模态默认拆出；纯文本可选 |

## **3.3 执行拓扑 `llm.pipeline`**

Transformers 原生导出器仅输出彼此独立的子图，需要调用方手写编排逻辑。`llm.pipeline` 通过声明式图结构补齐这一缺口：

* **纯文本拓扑：**`prefill` → 循环执行 `decode`。  
* **多模态拓扑：** 并行执行各 `modality_encoder` →（可选 `projector`）→ `prefill`（`language_model`）→ `lm_head` → 循环执行 `decode`（若 `decode` 输出 `hidden_states` 则接 `lm_head`）。

通用 Runtime 读取 `llm.pipeline` 即可自动驱动完整生成循环，无需针对任何模型家族编写定制流程代码。

# **四、层级结构与状态管理规范（Layer Hierarchy & State Lifecycle）**

## **4.1 结构化层作用域 `llm.layer`（嵌套混合容器）**

`llm` Dialect 使用带 Region 的结构化算子 `llm.layer` 封装单个 Transformer / Hybrid Block 的全部计算：

* **核心属性：** `index`（层号，从 0 连续递增）、`mixer`（序列混合类型，如 `dense_attn` / `sparse_attn` / `gdn` / `mamba`）、`ffn_kind`（`dense_mlp` / `routed_moe` / `shared_plus_routed_moe`）、`layer_group`（可选，用于标识共享结构或流水线分组）。  
* **嵌套混合载荷：** 在 L1 阶段，`llm.layer` Region 内部直接混合包含高层 `llm.*` 算子（如 `llm.attention`、`llm.moe`、`llm.rms_norm`）与 `torch` Dialect 算子（如 `torch.aten.linear`、`torch.aten.add.Tensor` 等）；进入 L2 阶段后，内层 `torch` 算子被单调降级为 `stablehlo` / `linalg`，而 `llm.layer` 边界始终保持完整。  
* **显式状态边界与部署收益：** 每层显式声明消费和产出的状态句柄，通过 `llm.yield` 返回更新后的隐层张量与新状态。这既保证了中端优化不会跨层破坏边界，又让下游平台能够按层切分编译、执行逐层权重流式加载（Layer-wise Offloading）或流水线并行（PP）。

## **4.2 状态生命周期算子**

在 `llm.layer` 内部，模型计算与状态管理通过统一的状态算子解耦，屏蔽不同硬件对 Paged KV、连续缓冲或环形队列的内存布局差异：

* **`llm.state_read`**：按 `batch_offset` / `slot_mapping` / `seq_lens` 从 `!llm.kv_cache`、`!llm.recurrent_state` 或 `!llm.conv_state` 读取当前请求所需的历史状态视图。  
* **`llm.state_update`**：将本步新产生的 K/V、递推矩阵或卷积窗口写回状态句柄，并返回更新后的逻辑状态值（在 SSA 中保持纯函数式数据流语义，降级至平台特定方言时可按目标引擎契约合法化为原地更新、分页写入或显式 append 端口）。

## **4.3 异构混合模型状态总表（State Table）**

编译器在验证 `llm.model` 时，自动扫描所有 `llm.layer` 的状态签名，生成标准化的逐层状态表（例如在混合线性注意力与全注意力交替架构中，自动标注第 0、1、2 层为 `recurrent_state + conv_state`，第 3 层为 `dense_kv_cache`）。通用 Runtime 读取该状态表即可按层异构分配显存池，彻底消除针对特定模型架构的缓存硬编码。

# **五、高层语义算子体系（High-Level Semantic Ops）**

## **5.1 算子准入准则与「语义壳 \+ Torch 嵌套体」模式**

`llm` Dialect 严格收敛算子规模（核心集控制在 15～20 个以内），仅准入两类算子：

1. **Dynamo 导出后会丢失高层语义、且 ATen 中无原生对应 op 的复合算子**：如 MoE 路由分发合并、线性注意力分块与递推、多维 MRoPE、Paged/Flash Attention；  
2. **与 Runtime 契约或跨阶段调度强耦合的边界算子**：如状态读写更新、按请求抽取有效 token、外部权重引用。

常规线性投影（如 `torch.aten.linear`）、激活函数、逐点运算以及量化/反量化相关表示均不纳入 `llm` Dialect，直接留在内层 `torch` 或后续降级方言中处理。

对于第 1 类算子，`llm` Dialect 引入**可选嵌套 Region（Optional Reference Body）机制**：外层以 `llm.<op>` 精确标注高层语义与结构属性，内部允许携带一个 Region 并使用 `torch` Dialect 完整表达其精确数学逻辑（例如 `llm.moe` 内部用 `torch.aten.*` 表示门控路由、Top-K 选择、专家计算与加权求和）。这一设计带来双重优势：

* **原生融合直通**：支持该融合算子的目标平台直接匹配外层 `llm.<op>` 并降级为硬件原生算子（无需解析内部 `torch` 计算）；  
* **零漂移自动回退**：暂不支持该融合算子的平台或需要数值参考验证时，直接将内部嵌套的 `torch` Region 内联展开，沿标准 `torch` → `stablehlo`/`linalg` 路径降级，彻底消除手写分解 Pass 与原始模型语义漂移的风险。

## **5.2 核心算子目录**

| 算子分类 | 算子名称 | 核心语义、关键属性与嵌套特性 | 保留理由 |
| :---- | :---- | :---- | :---- |
| 序列混合类 | `llm.attention` | 统一注意力算子；属性含 `mode`（`dense`/`gqa`/`mla`/`sparse`/`sliding_window`）、`causal`、`scale`、`window_size`、`softcap`；支持可选嵌套 `torch` Region | 在 ATen 拆解前保留完整注意力与掩码语义，便于各后端映射 FlashAttention / PagedAttention / NPU 融合核 |
| 序列混合类 | `llm.gdn_chunk` / `llm.gdn_recurrent` | 门控 Delta Rule 分块并行（Prefill）与单步递推（Decode）；支持可选嵌套 `torch` Region | ATen 无对应原语，拍扁为循环或碎片张量后极难自动还原 |
| 序列混合类 | `llm.causal_conv1d` | 结合 `!llm.conv_state` 的因果一维深度卷积 | 保持线性注意力/SSM 架构的流式状态更新语义 |
| 专家路由类 | `llm.moe` | 封装 Router Gate、Top-K 选择、专家分发、专家计算与加权合并（含 `num_experts`、`top_k`、`shared_expert`、`norm_topk_prob`）；支持内部嵌套 `torch` Region 表达具体路由与专家计算 | ATen 中无原生 MoE 算子，外层保留 MoE 语义用于 Grouped GEMM 与专家并行，内层 `torch` 保证数学完备性与回退降级 |
| 位置与归一化 | `llm.rope` / `llm.mrope` | 标准旋转位置编码与多模态多维旋转位置编码（携带 `mrope_section`、`interleaved` 属性）；支持可选嵌套 `torch` Region | 避免复数/三角拆解碎片阻碍后端融合，同时显式保留多模态 3D 位置语义 |
| 位置与归一化 | `llm.rms_norm` | 均方根归一化（含 `eps`、`add_unit_offset` 等变体属性） | 大模型高频融合边界算子，常与残差连接融合 |
| 边界与状态 | `llm.embedding` | 词表嵌入查找（绑定外部权重句柄） | 隔离大词表内存映射访问策略 |
| 边界与状态 | `llm.state_read` / `llm.state_update` | 异构层状态读取与增量更新 | 统一表达 Continuous Batching 状态生命周期，解耦后端缓存排布 |
| 边界与状态 | `llm.token_select` | 按 `batch_offset` 或索引在 Prefill/Decode 输出中抽取有效 token | 支持在进入 `lm_head` 前提前裁减无效全序列计算 |
| 边界与状态 | `llm.weight_ref` | 按 `weight_id` 绑定外部 Safetensors 权重分片与张量 key（仅表达逻辑形状与元素类型，不承载量化编码） | 实现 IR 轻量化与零拷贝权重加载 |

## **5.3 关键算子 TableGen (ODS) 规格示例**

```tablegen
def LLM_LayerOp : LLM_Op<"layer", [
    SingleBlockImplicitTerminator<"YieldOp">,
    RecursiveMemoryEffects
]> {
  let summary = "大模型单个结构化层作用域（内部可嵌套 torch / stablehlo / linalg 混合算子）";
  let arguments = (ins
    I32Attr:$index,
    LLM_MixerAttr:$mixer,
    OptionalAttr<LLM_FFNKindAttr>:$ffn_kind,
    Variadic<AnyType>:$inputs
  );
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def LLM_MoEOp : LLM_Op<"moe", [
    SingleBlockImplicitTerminator<"YieldOp">,
    Pure
]> {
  let summary = "高层混合专家（MoE）语义算子，可选嵌套 torch Dialect 参考实现 Region";
  let arguments = (ins
    AnyType:$hidden_states,
    AnyType:$router_weight,
    AnyType:$gate_up_weights,
    AnyType:$down_weights,
    I32Attr:$num_experts,
    I32Attr:$top_k,
    DefaultValuedAttr<BoolAttr, "true">:$norm_topk_prob
  );
  let results = (outs AnyType:$output);
  // 可选 Region：ATen 无原生 MoE 算子时，内部可直接用 torch Dialect 保留完整数学语义
  let regions = (region MaxSizedRegion<1>:$body);
}
```

# **六、Runtime 通用复用规格（Compiler-Runtime Contract）**

为实现「有了方言规格约束，Runtime 即可按规格开发并跨模型复用」，编译器在完成 `llm` Dialect 验证后，除沿单调降级流水线生成目标平台可执行产物外，还自动导出标准化的 **`llm_manifest.json`**（编译器与 Runtime 之间的契约文件）。

## **6.1 `llm_manifest.json` 核心契约内容**

1. **模型与执行拓扑（`pipeline` & `stages`）**：声明所有阶段名称、角色（`#llm.role`）、对应目标平台可执行模块标识，以及多模态与自回归循环的调用顺序。  
2. **端口 ABI 描述（`io_contract`）**：逐阶段列出每个输入/输出张量的语义角色（`#llm.port`）、dtype、动态维度符号名、跨端口符号等式以及 Profile 上下界（如 `prefill_max_batch`、`decode_max_batch`、`max_context_len`）。  
3. **逐层异构状态表（`state_table`）**：列出 `0..N-1` 层各自的状态种类（`kv_cache` / `recurrent_state` / `conv_state`）、形状、精度、窗口大小及对应阶段端口映射。  
4. **多模态几何规则（`multimodal_spec`）**：记录视觉/音频输入的网格参数（如 `media_grid_thw`）到占位符 token 数量的确定性计算规则。  
5. **零拷贝权重索引（`weights_index`）**：指向 Safetensors 分片索引与派生权重分片，供 Runtime 按需 mmap 加载。

## **6.2 通用 Runtime 标准执行循环（零模型定制代码）**

任何符合本规格的通用 Runtime 只需实现以下固定主干逻辑，即可通吃 Dense LLM、MoE、混合线性注意力及动态分辨率 VLM：

1. **加载与校验**：读取 `llm_manifest.json`，校验目标硬件能力与 Profile 约束，通过 `weights_index` 懒加载权重。  
2. **异构状态池初始化**：严格依据 `state_table` 为不同层自动分配 Paged KV 池或固定大小 Recurrent/Conv 状态槽位。  
3. **请求组包（Packing）**：依据 `io_contract` 中的 `#llm.port` 语义，自动构造 `input_ids`、`batch_offset`、`slot_mapping` 以及 1D/3D `position_ids`。  
4. **多模态前置（按需触发）**：若 `stages` 中存在 `modality_encoder`，按 `pipeline` 依次执行各模态编码器及可选的 `projector`，产出 `modality_embeds`；纯文本模型直接跳过。  
5. **Prefill 与 Decode 调度**：按 `pipeline` 声明调用 `prefill`（若存在独立 `lm_head` 则衔接调用，采样首 Token），随后循环调用 `decode`（及可选 `lm_head`），每步由调度器自动维护请求槽位与异构状态句柄映射。  
6. **状态回收**：请求结束时按 `state_table` 统一释放该请求占用的全部异构层状态槽位。

# **七、渐进式单调 Lowering 与多平台扩展机制**

得益于 `llm` 位于 `torch` 之上且采用职责单一的嵌套混合表示，整个编译降级过程严格保持「自顶向下、逐层细化、语义无损」的单调性：

## **7.1 两阶段标准降级流水线**

1. **内层载荷降级（`--llm-lower-nested-torch`）**：保持外层 `llm.model`、`llm.stage`、`llm.layer` 及高层语义算子（如 `llm.moe`、`llm.attention`）边界完整，仅将嵌套在 Region 内部的 `torch` Dialect 算子通过 **Torch-MLIR** 既有流水线降级为 `stablehlo` 或 `linalg`，实现前端框架解耦与通用张量规整。  
2. **平台特定降级（`--convert-llm-to-<target>`）**：各硬件后端实现三项标准组件接入生态（量化等硬件敏感优化作为正交 Pass 在内层方言或平台特定方言阶段独立完成）：  
   * **TypeConverter**：将 `!llm.kv_cache`、`!llm.recurrent_state`、`!llm.conv_state` 与 `!llm.weight` 映射为目标平台物理张量或内存句柄。  
   * **Stage & Layer Lowering Pass**：按目标引擎需求保留独立子图、展开层作用域以支持按层编译，或切分为多设备流水线分片。  
   * **Op Conversion / Inline Fallback**：对平台原生支持的高层 `llm.<op>` 直接匹配替换为目标方言融合算子并丢弃其参考 Region；对平台不支持的高层算子，直接内联其内部嵌套的 `torch`（或已降级的 `stablehlo`/`linalg`）Region，无缝完成精确回退。

## **7.2 典型平台特定方言对接示例**

| 目标平台类别 | 下游平台方言形态 | 典型 Lowering 映射策略 |
| :---- | :---- | :---- |
| 端侧 / 专用 NPU 平台 | `<vendor>_llm` / `npu_llm` Dialect | 将 `llm.layer` 映射为按层编译作用域与片上 SRAM 生命周期规划；将 `!llm.kv_cache` 与 `llm.state_update` 降级为连续缓存或硬件 DMA 显式端口；将 `llm.attention` / `llm.moe` / `llm.gdn_*` 映射为 NPU 原生融合算子 |
| GPU 高性能推理平台 | `gpu_llm` / Triton / CUTLASS 后端 | 将 `llm.attention` \+ `llm.state_update` 融合降级为 PagedAttention / FlashAttention Kernel；将 `llm.moe` 降级为 Fused MoE Grouped GEMM；在固定低延迟场景下可基于 `llm.layer` 探索 Persistent Megakernel 融合调度 |
| 通用开放张量后端 | `linalg` / `tosa` / `vector` | 内联高层算子的嵌套 Region 并与外层常规计算统一降至标准结构化张量运算，复用 MLIR 社区的 Tiling、Vectorization 与 LLVM/SPIR-V 代码生成链路 |

# **八、端到端嵌套混合 MLIR 示例（`llm` \+ `torch`）**

以下示例展示了与 Transformers 多模态原生导出对齐的 L1 阶段混合 VLM \+ GDN \+ Dense GQA \+ MoE 模型 IR：包含 `image_encoder`、`multi_modal_projector`、`language_model`（role=`prefill`）、`lm_head` 与 `decode` 五个标准阶段，外层由 `llm` Dialect 保留模块、层、状态与高层算子语义，内部直接嵌套 `torch` Dialect：

```mlir
llm.model @hybrid_vlm_moe attributes {
  vocab_size = 152064 : i64,
  hidden_size = 3584 : i64,
  weights_index = "assets/weights_index.json",
  profiles = [
    #llm.profile<prefill_max_batch = 4, decode_max_batch = 16, max_context_len = 32768>
  ]
} {
  llm.stage @image_encoder role = #llm.role<modality_encoder> attributes {
    modality = "image",
    grid_merge_factor = 2 : i32
  } (
    %pixels   : !torch.vtensor<[?,1176],bf16> {llm.port = #llm.port<pixel_values>},
    %grid_thw : !torch.vtensor<[?,3],si64>    {llm.port = #llm.port<media_grid_thw>}
  ) -> (!torch.vtensor<[?,1152],bf16> {llm.port = #llm.port<modality_embeds>}) {
    // 内部直接嵌套 torch Dialect 表达视觉编码计算
    ...
    llm.return %raw_vis_embeds : !torch.vtensor<[?,1152],bf16>
  }

  llm.stage @multi_modal_projector role = #llm.role<projector> (
    %raw_vis_embeds : !torch.vtensor<[?,1152],bf16> {llm.port = #llm.port<modality_embeds>}
  ) -> (!torch.vtensor<[?,3584],bf16> {llm.port = #llm.port<modality_embeds>}) {
    // 可选投影阶段：将模态特征维度对齐至语言模型隐层维度
    ...
    llm.return %vis_embeds : !torch.vtensor<[?,3584],bf16>
  }

  llm.stage @language_model role = #llm.role<prefill> (
    %input_ids  : !torch.vtensor<[?],si64>      {llm.port = #llm.port<input_ids>},
    %vis_embeds : !torch.vtensor<[?,3584],bf16> {llm.port = #llm.port<modality_embeds>},
    %pos_ids    : !torch.vtensor<[3,?],si64>    {llm.port = #llm.port<position_ids, dims = 3>},
    %cu_seqlens : !torch.vtensor<[?],si32>      {llm.port = #llm.port<batch_offset>},
    %s0_rec     : !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
    %s0_conv    : !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
    %s1_kv      : !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  ) -> (
    !torch.vtensor<[?,3584],bf16> {llm.port = #llm.port<hidden_states>},
    !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
    !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
    !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  ) {
    // 词表嵌入与多模态特征占位符融合均保留在 language_model (prefill) 内部
    %w_emb = llm.weight_ref "model.embed_tokens.weight" : !llm.weight<[152064, 3584], bf16>
    %text_embeds = llm.embedding %input_ids, %w_emb : (!torch.vtensor<[?],si64>, !llm.weight<[152064, 3584], bf16>) -> !torch.vtensor<[?,3584],bf16>
    %hidden = ... // 使用 torch Dialect 将 %vis_embeds 按占位符融入 %text_embeds

    // 第 0 层：GDN 线性注意力 + Routed MoE（外层 llm + 内层嵌套 torch）
    %h0, %s0_rec_out, %s0_conv_out = llm.layer @layer_0 {
      index = 0 : i32,
      mixer = #llm.mixer<gdn>,
      ffn_kind = #llm.ffn_kind<routed_moe>
    } (%hidden, %s0_rec, %s0_conv) -> (
      !torch.vtensor<[?,3584],bf16>,
      !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
      !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>
    ) {
      %n0 = llm.rms_norm %hidden {eps = 1.0e-6 : f64} : !torch.vtensor<[?,3584],bf16>
      %conv_out, %new_conv = llm.causal_conv1d %n0, %s0_conv, %cu_seqlens : ...
      %gdn_out, %new_rec = llm.gdn_chunk %conv_out, %s0_rec, %cu_seqlens : ...
      %alpha = torch.constant.int 1
      %res0 = torch.aten.add.Tensor %hidden, %gdn_out, %alpha : !torch.vtensor<[?,3584],bf16>, !torch.vtensor<[?,3584],bf16>, !torch.int -> !torch.vtensor<[?,3584],bf16>

      // ATen 无原生 MoE 算子：外层保留 llm.moe 高层语义，内部嵌套 torch Dialect 表示完整计算逻辑
      %moe_out = llm.moe %res0, %w_router, %w_gate_up, %w_down {
        num_experts = 64 : i32, top_k = 8 : i32, norm_topk_prob = true
      } -> !torch.vtensor<[?,3584],bf16> {
        %router_logits = torch.aten.linear %res0, %w_router, %none : ...
        %topk_vals, %topk_idx = torch.aten.topk %router_logits, %k, %dim, %true, %true : ...
        ...
        llm.yield %expert_sum : !torch.vtensor<[?,3584],bf16>
      }

      %out0 = torch.aten.add.Tensor %res0, %moe_out, %alpha : !torch.vtensor<[?,3584],bf16>, !torch.vtensor<[?,3584],bf16>, !torch.int -> !torch.vtensor<[?,3584],bf16>
      llm.yield %out0, %new_rec, %new_conv : ...
    }

    // 第 1 层：Dense GQA 注意力 + 3D MRoPE + Dense MLP
    %h1, %s1_kv_out = llm.layer @layer_1 {
      index = 1 : i32,
      mixer = #llm.mixer<gqa>,
      ffn_kind = #llm.ffn_kind<dense_mlp>
    } (%h0, %s1_kv) -> (
      !torch.vtensor<[?,3584],bf16>,
      !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
    ) {
      ...
      %q_rot, %k_rot = llm.mrope %q, %k, %pos_ids {mrope_section = [16, 24, 24]} : ...
      %s1_updated = llm.state_update %s1_kv, %k_rot, %v, %cu_seqlens : ...
      %attn_out = llm.attention %q_rot, %s1_updated, %cu_seqlens {
        mode = #llm.attn_mode<gqa>, causal = true
      } : ...
      ...
      llm.yield %out1, %s1_updated : ...
    }

    llm.return %h1, %s0_rec_out, %s0_conv_out, %s1_kv_out : ...
  }

  llm.stage @lm_head role = #llm.role<lm_head> (
    %hidden     : !torch.vtensor<[?,3584],bf16> {llm.port = #llm.port<hidden_states>},
    %cu_seqlens : !torch.vtensor<[?],si32>      {llm.port = #llm.port<batch_offset>}
  ) -> (!torch.vtensor<[?,152064],bf16> {llm.port = #llm.port<logits>}) {
    %last_h = llm.token_select %hidden, %cu_seqlens {mode = "last_per_request"} : ...
    %w_head = llm.weight_ref "lm_head.weight" : !llm.weight<[152064, 3584], bf16>
    %none = torch.constant.none
    %logits = torch.aten.linear %last_h, %w_head, %none : !torch.vtensor<[?,3584],bf16>, !llm.weight<[152064, 3584], bf16>, !torch.none -> !torch.vtensor<[?,152064],bf16>
    llm.return %logits : !torch.vtensor<[?,152064],bf16>
  }

  llm.stage @decode role = #llm.role<decode> (
    %input_ids    : !torch.vtensor<[?],si64>   {llm.port = #llm.port<input_ids>},
    %pos_ids      : !torch.vtensor<[3,?],si64> {llm.port = #llm.port<position_ids, dims = 3>},
    %cu_seqlens   : !torch.vtensor<[?],si32>   {llm.port = #llm.port<batch_offset>},
    %slot_mapping : !torch.vtensor<[?],si32>   {llm.port = #llm.port<slot_mapping>},
    %s0_rec       : !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
    %s0_conv      : !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
    %s1_kv        : !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  ) -> (
    !torch.vtensor<[?,152064],bf16> {llm.port = #llm.port<logits>},
    !llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>,
    !llm.conv_state<kernel_size = 4, channels = 3584, dtype = bf16>,
    !llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>
  ) {
    // 与 prefill 共享完全一致的逐层状态总表（第 0 层 gdn_recurrent + causal_conv1d，第 1 层 dense kv_cache）
    ...
    llm.return %decode_logits, %s0_rec_next, %s0_conv_next, %s1_kv_next : ...
  }
}
```

# **九、方言级验证规范与开源演进路线图**

## **9.1 强制 Verifier 契约**

为确保任何通过 `llm` Dialect 的 IR 均可被安全降级与通用 Runtime 执行，方言内建以下强制校验规则：

1. **拓扑完备性校验**：`llm.model` 至少包含 `prefill` 与 `decode` 两个核心阶段；纯文本模型可省略独立 `lm_head`；若存在 `modality_encoder`，允许搭配 0..N 个 `projector` 与独立 `lm_head`，且各阶段端口必须在 `llm.pipeline` 中闭环衔接。  
2. **层索引与状态一致性校验**：同一 `llm.stage` 内的 `llm.layer` 必须具备连续且唯一的 `index`；每层输入与输出的状态类型（`!llm.kv_cache` / `!llm.recurrent_state` / `!llm.conv_state`）必须严格匹配，且 `prefill` 与 `decode` 两个阶段的逐层状态总表必须完全一致。  
3. **嵌套混合合法性校验**：`llm.layer` 及带可选 Region 的高层算子（如 `llm.moe`）内部仅允许嵌套规范声明的下层张量方言（如 `torch` / `stablehlo` / `linalg`），其 `llm.yield` 类型必须与外层算子结果类型兼容。  
4. **端口 ABI 与权重引用校验**：所有带 `#llm.port` 标注的端口维度必须满足动态符号等式与 Profile 边界；禁止内联超过阈值的 dense 权重常量，所有权重必须通过 `llm.weight_ref` 关联至 `weights_index`。

## **9.2 分阶段开源演进路线图**

* **Phase 1（核心规范与嵌套方言骨架）：** 完成 `llm` Dialect 的 TableGen（Types / Attrs / Core Ops 及可选嵌套 Region 定义）、Verifier 实现、LLVM lit 回归测试集，以及从 `llm.model` 自动导出 `llm_manifest.json` 的标准 Translation 工具。  
* **Phase 2（对接 Transformers 原生导出、Torch-MLIR 与单调 Lowering）：** 基于 Hugging Face Transformers `decompose_for_generation` 与 **Torch-MLIR**（`torch_mlir.fx` / `FxImporter`）提供在模块/层/高层算子边界直接产出 `llm + torch` 嵌套 IR 的 Python 导出库、内层载荷降级 Pass（`--llm-lower-nested-torch`），以及面向典型 NPU/GPU 平台特定方言的参考 Dialect Conversion 实现。  
* **Phase 3（通用开源 Runtime 与多模态生态）：** 基于 `llm_manifest.json` 发布模型无关的通用参考 Runtime，完整支持 Dense LLM、MoE、混合线性注意力及多模态 VLM/Audio 架构，并开放多厂商后端插件接口。

*Open-Source LLM Dialect Specification (v0.4) • Transformers-Aligned Nested Hybrid IR • 2026-12-17*