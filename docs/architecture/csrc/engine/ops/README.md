# 公开数学算子与后端单次分发架构（`csrc/engine/ops/`）

本文档定义 `csrc/engine/ops/` 的职责边界、按算子域聚堆的精简目录布局、依赖规则、算子语义契约与后端单次分发模型。`engine/ops/` 是 `engine/models/`、`engine/generation/` 与 `engine/state/` 执行全部数值计算与张量操作的**唯一公开出口**。

---

## 1. 职责边界

| 拥有 | 不拥有 |
| --- | --- |
| 后端无关的公开数学算子声明与显式形状/精度/别名/状态变更契约 | 具体设备 kernel 实现（CUDA/PTX、Metal Shader、HIP、CPU SIMD 归 `engine/backends/<device>/`） |
| 按域聚堆的高层融合算子接口（张量存储与基础数学、投影/归一化/残差/FFN/MoE、注意力/RoPE/KV/QSA/CSA/GDN、采样/约束/辅助层） | 模型家族拓扑装配、层循环编排与配置解析（归 `engine/models/`） |
| 按输入张量设备与权重编码执行**单次静态分发**至对应后端 `backends/<device>/ops/` | 通用算子注册框架、动态 Task IR、跨后端隐式回退或全模型反量化 |
| 可选数值覆盖回调点契约（`ProjectionOverride`、`ExpertSpec`）与执行作用域/性能区间薄门面（`scope.*`） | `Executor`、Stream/Event、CUDA Graph 捕获资源或设备驻留管理（归 `engine/backends/`） |

---

## 2. 目录与文件布局

禁止将 20+ 算子头平铺在 `ops/` 根目录；根目录仅保留轻量入口 `ops.h` 与 `scope.*`，其余全部按 4 个高内聚算子域聚堆并合并碎片小头（单头均远低于 300 行）：

```text
csrc/engine/ops/
  ops.h                    # 轻量总入口（仅按需包含核心子头，≤80 行，无实现体）
  scope.h / scope.cpp      # dense_scope、DeviceScope、ProfileRange、ProfileCapture 与 schedule/schedule_layer
  tensor/                  # 基础张量、存储、数学、归约与宿主机读回
    storage.h / .cpp       # zeros / empty / copy / copy_into / cast / cat / slice / reshape / expand / from_blob / state_copy
    math.h / .cpp          # 逐元素数学、归约、比较、gather/scatter、matmul、激活（gelu / silu / relu_squared）
    read.h / .cpp          # read_floats / read_integers / read_topk / unpack_topk / item
  linear/                  # 线性投影、归一化、残差、FFN 与 MoE
    project.h / .cpp       # embedding / project / linear / affine / project_group / low_rank / Override
    norm.h / .cpp          # rms_norm / layer_norm / qkv_norm / residual_norm / add_residual / mhc / independent_hc
    ffn.h / .cpp           # Ffn / FusedMoe / ExpertSpec / topk / hash_route / weighted_reduce / routed_geglu
  attention/               # 全部注意力、位置编码、KV 与线性循环机制
    rope.h / .cpp          # rope / make_rope / tail_rope / axial_rope / positions
    sdpa.h / .cpp          # attention / sparse_attention / mla_attention / segmented_attention / append_kv / kv_storage
    qsa.h / .cpp           # QSA 量化稀疏注意力（纯值配置，严禁依赖 generation/）
    csa.h / .cpp           # CSA 压缩稀疏注意力与潜空间注意力（latent）
    gdn.h / .cpp           # GDN 门控线性注意与循环预填充/解码/回放
  decode/                  # 采样、约束、投机树与轻量层辅助算子
    sampling.h / .cpp      # sample_greedy / sample_stochastic / penalties / constrain / decode_commit / compact / tree
    layers.h / .cpp        # ple / engram / loop / depthwise_conv2d 等轻量层辅助算子
```

> **调用方按域引入**：模型与状态模块按需包含对应子头（如 `ops/linear/ffn.h`、`ops/attention/gdn.h`），避免无关修改触发全仓重编。

---

## 3. 依赖白名单与黑名单

| 文件集合 | 允许 `#include` | 明确禁止（黑名单） |
| --- | --- | --- |
| **`ops/**/*.h`** | `engine/tensor/{types,tensor}.h`、`engine/memory/{host,policy}.h`（仅纯值结构）、`engine/executor.h`（仅 `scope.h` 需 `Executor::Scope`）、`engine/requests/constraint.h`（仅 `decode/sampling.h`）、`engine/state/kv/view.h`（仅 `attention/sdpa.h`）、`ops/` 内部头、对 `weights::ExpertBatch` / `weights::ExpertRows` / `state::RecurrentView` 的前向声明 | **`engine/backends/*`**（全部后端头与设备 SDK）、**`engine/models/*`**、**`engine/generation/*`**（如 `generation/prefill/budget.h`、`generation/sequence.h`）、**`engine/scheduler/*`**、`engine/requests/text/*`、`nlohmann/json*.hpp`、`<fstream>` |
| **`ops/**/*.cpp`** | 对应 `ops/**/*.h`、受 CMake 私有后端可用性标志保护的 `engine/backends/<device>/ops/**/*.h`（仅用于单次静态分发）、`engine/error.h` | `engine/models/*`、`engine/generation/*`、`engine/scheduler/*`、`transport/`、`host/`、`plugins/*` |

> **关键修复约束**：
> 1. `ops/attention/qsa.h` 严禁反向依赖 `engine/generation/`；跨 `ops` 与 `generation` 共享的分块几何或状态视图值类型统一归属 `engine/memory/policy.h` 或 `engine/ops/` 自身。
> 2. `engine/models/` 禁止绕过 `engine/ops/` 直接 `#include` `engine/backends/<device>/ops/*` 或 `kernels/*`；全部模型数值算子必须通过 `engine/ops/` 公开声明并单次分发。

---

## 4. 算子契约与分发模型

### 4.1 单次静态分发（No Framework / No Silent Fallback）
- 每个公开算子对应 `ops/**/*.cpp` 中唯一一处分发入口，按**输入张量所在设备**（以及权重算子的**编码表示、分片与放置状态**）直接路由至编译启用的 `backends/{cpu,cuda,metal,hip}/ops/` 实现。
- **不设通用注册表与运行时 IR**：不做字符串注册、虚函数算子图或二次包装运行时；同语义算子在 CUDA 与 Metal 上保持数值契约一致，但不要求共享相同 kernel 实现或同一次构建同时启用双后端。
- **显式失败**：不支持的设备、dtype、步幅布局、量化编码或融合组合必须显式抛出异常（或对文档明确标注为可选融合的接口返回 `std::nullopt` / 空 `Tensor`），严禁静默回退到 CPU 计算或静默反量化整张权重矩阵。

### 4.2 精度、别名与状态变更语义
- **参数传递**：只读输入传 `const Tensor&`，显式就地修改传 `Tensor&`，新输出按值返回；空句柄（`!defined()`）仅在接口注释明确允许为可选参数时合法。
- **确定性数学语义**：所有融合算子（如 `residual_norm`、`norm_rope_kv`、`Ffn::routed_shared`、`linear_decode`）必须显式规定计算范围、类型转换顺序、clamp 阈值与累加精度（通常 FP32 累加）；精度标志不得隐式切换为另一套模型算法，`Ffn::routed_shared` 接收已解析路由与显式 `gate_input` 精度，不接收模型标签或整层策略开关。
- **输出别名与就地语义**：`copy_into`、`fill`、`index_copy`、`append_kv`、`linear_conv`、`linear_recur` 等原地写操作必须明确说明是否允许重叠以及底层 backing 是否可被替换；不满足约束时显式拒绝。

### 4.3 执行作用域与权重借用
- 公开算子签名**不接收 `Executor&` 参数**（显式借用作用域辅助 `dense_scope` 除外）；后端算子实现通过当前线程绑定的 `Executor::Scope` 获取 stream、workspace 与设备库句柄。
- 算子在调用期间仅借用操作数张量；模型持有权重所有权，异步执行所需的 backing 寿命由后端算子通过 `Tensor::record_stream` 或 `weights::Loan` 显式延寿。
- **准备与图捕获分离**：权重准备（如 `Ffn::prepare_router`、`Ffn::prepare_moe`、`prepare_linear_kernels`）成功不代表支持 CUDA Graph 捕获，两者契约独立校验。

### 4.4 可选数值覆盖契约（插件接入接缝）
- `linear/project.h` 中的 `Override` 与 `linear/ffn.h` 中的 `ExpertSpec` 作为 `ops/` 暴露给 `engine/plugins/` 适配器的受控函数指针接缝，用于可选优化包注入数值核覆盖。
- 覆盖函数返回空 `Tensor` 或 `false` 表示拒绝覆盖，算子无缝退回默认后端核；驻留、专家搬运、路由调度与内存/流所有权始终留在 Core，覆盖函数仅借用缓冲区且不得暴露任何设备 SDK 类型到 `ops/**/*.h`。

---

## 5. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **O1. 头文件零后端与上层污染** | `csrc/engine/ops/**/*.h` 对 `engine/backends/*`、`engine/models/*`、`engine/generation/*`、`engine/scheduler/*`、`engine/requests/text/*`、`nlohmann/json*.hpp`、`<fstream>`、设备 SDK 头的 `#include` 数 = `0` |
| **O2. 模型不绕道门禁** | `csrc/engine/models/` 对 `engine/backends/<device>/ops/*` 与 `kernels/*` 的直接 `#include` 数逐步清零并由 C1 拦截回潮 |
| **O3. 头文件卫生与聚堆约束** | `csrc/engine/ops/**/*.h` 全部 ≤ 300 行（`ops.h` ≤ 80 行），无非平凡算法 `inline` 实现体，禁止新增平铺单算子碎头 |
| **O4. 数值与一致性单测** | 每个公开算子具备独立 CPU 公式或 `tests/numerics/` 离线参考比对，覆盖非连续输入、尾块、非法 dtype/设备显式报错与可选融合拒绝回退路径 |
