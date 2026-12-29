# 静态权重读取、装配、放置与纯策略架构（`csrc/engine/weights/`）

本文档定义 `csrc/engine/weights/` 的职责边界、精简聚堆后的目录布局、与 `engine/tensor/encoding/` 及 `Executor` 设备驻留体系的清晰切分、依赖约束与核心契约。

---

## 1. 职责边界

`csrc/engine/weights/` 聚焦于**设备无关的静态权重领域与纯算法策略**；所有动态设备显存驻留（专家缓存、Pinned/VRAM 借用、异步上传流水线与 Graph 地址协同）统一归属 `Executor` 所有权体系（见 [backends/README.md](../backends/README.md)），不再作为与 `Executor` 平级的第二套运行时缓存对象存在。

| 归属模块 | 拥有 | 明确不拥有 |
| --- | --- | --- |
| **`csrc/engine/tensor/encoding/`** | 全部量化/压缩格式的纯二进制布局、逻辑几何描述与无状态 CPU 编解码（GGML / Gyro / TQ / QSA / FP8 / MX / SQ / NVQ / NINT 元数据） | 容器文件读取、权重装配、驻留缓存或设备 kernel |
| **`csrc/engine/weights/`**（本模块） | 物理权重容器与字节范围读取（`source/`，供引擎与零模型常驻的 `tyloi-host` 共用）、统一装配与去重物理权重账本（`loader.*`、`memory.*`）、放置/分片与借用契约（`layout/`）、后端无关 MoE 纯策略/排序/成本模型/静态表与准备契约（`moe/`）、以及编码行表与 TQ 静态源（`tables/`） | 设备显存/Pinned 驻留池所有权、异步 DMA 上传流水线、Graph 地址绑定与设备排空（均归 `Executor` 及其 `backends/<device>/executor/`）；任何设备 SDK 调用；数值 forward 计算 |
| **`Executor`（`engine/residency.h` + `backends/<device>/executor/`）** | 独占拥有运行时设备权重驻留子系统（`Executor::residency()`），与同级 `graph/`、`kv/`、`qsa/` 共享设备生命周期并由 `Executor::drain()` / `clear()` 统一排空 | 物理容器格式解析、模型静态检查与跨后端公共策略算法 |

---

## 2. 目录与文件布局

根目录不平铺零碎小头，仅保留 `loader.*` 与 `memory.*` 两个顶层入口，其余全部按高内聚职责聚堆至 **4 个子目录**，去掉重复前缀与冗余二级套娃：

```text
csrc/engine/weights/
  loader.h / loader.cpp    # 统一装配门面（含 LoadProgress、BiasWeight 与权重句柄枚举；接收 Source + Executor::Residency&）
  memory.h / memory.cpp    # 物理权重去重账本（weights::Memory：按 TensorStorage / Backing 去重计量）
  layout/                  # 放置、并行分片与跨层借用值契约
    placement.h            # ParallelConfig、LayerPlacementConfig、TensorParallelAxis/Slice 与 ShardedTensor
    prefetch.h             # 预取策略描述符与 Loan / Workspace / KvRegion 借用契约
  source/                  # 容器读取（零 Executor / 零模型家族依赖）
    source.h / .cpp        # Source 抽象、张量/范围读取与映射/缓冲/自有视图
    formats.h              # MFQ / GGUF / Safetensors / HF 容器工厂声明（对应 mfq.cpp / gguf.cpp / safetensors.cpp / hf.cpp）
    meta.h / .cpp          # metadata 解析、checkpoint 身份识别与资产元数据（JSON 解析限 .cpp）
  moe/                     # MoE 后端无关纯策略、成本模型、配置表与准备契约
    spec.h / .cpp          # LoadOptions、CachePolicy、专家几何校验、ExpertBatch / PreparedExperts（不含任何后端声明）
    policy.h / .cpp        # LRU、路由容量放置、源标识、heat/routes、ranker、retention 纯算法
    cost.h / .cpp          # 异构 CPU/GPU 成本模型、校准与调度计划
    profile.h / .cpp       # 静态热力 profile 加载校验与内置静态表（JSON/IO 限 .cpp，替代 .inc）
    metrics.h              # 专家热力图快照与耗时值结构
  tables/                  # 编码行表与 TQ 静态源
    rows.h / .cpp          # 编码行表源、包描述符与有界读取接口
    tq.h / .cpp            # TQ 逻辑形状、行分片清单（tq_row_shards）、行拼接与对齐压缩镜像
```

> **归位与卫生约束**：
> - 原 `weights/encoding/` 中的纯格式布局头（如 `fp8_blob.h`、MX/SQ/NVQ/NINT 元数据）归属 `engine/tensor/encoding/`；`weights/` 不保留第二套平行编码目录。
> - 原 `weights/cache/{routed_*,metal.cpp}` 与 `weights/moe/residency/{expert_cache*,cached_source_internal.h,kv_expert_loan.h}` 等设备运行时驻留实现归入对应 `engine/backends/<device>/executor/residency/`，由 `Executor` 统一拥有并经 `engine/residency.h` 对外暴露。
> - 静态表统一编译进 `.cpp` 对外仅暴露 `std::span<const T>`，严禁 `.inc` 与 `*_internal.h`。

---

## 3. 依赖白名单与黑名单

| 文件集合 | 允许 `#include` | 明确禁止（黑名单） |
| --- | --- | --- |
| **`weights/**/*.h`** | C++ 标准库、`engine/tensor/{types,tensor}.h`、`engine/tensor/encoding/*`、`engine/memory/{host,policy}.h`、`engine/io/{reader,path}.h`、`engine/residency.h`（仅 `loader.h` 登记接口）、`engine/error.h`、`weights/` 内部头 | **`engine/backends/*`**（全部 CUDA/Metal/CPU/HIP 头与设备 SDK）、**`engine/models/*`**、**`engine/generation/*`**、**`engine/scheduler/*`**、**`engine/state/*`**、`engine/requests/text/*`、`nlohmann/json*.hpp`、`<fstream>`、`*_internal.h` |
| **`weights/**/*.cpp`** | 对应 `weights/**/*.h`、`engine/memory/{parallel,pool}.h`、`engine/io/*`、`mfq::json`（仅 `source/` 与 `moe/profile.cpp` 解析 `.cpp`）、`<fstream>`（仅指定读取 `.cpp`） | **`engine/backends/*`**（任何后端私有头与设备 SDK）、`engine/models/*`、`engine/generation/*`、`engine/scheduler/*`、`transport/`、`host/` |

> **严格单向依赖**：`engine/weights/` 对 `engine/backends/*` 的直接/间接 `#include` 数为 **0**；各设备后端 `backends/<device>/executor/` 单向向下复用 `engine/weights/` 中的容器 `source/`、纯策略（`moe/policy`、`moe/cost`、`moe/profile`）与 `PreparedExperts` 契约。

---

## 4. 核心契约与不变量

### 4.1 物理容器读取与模型源分离（`source/`）
- `source/` 仅理解容器格式（MFQ / GGUF / Safetensors / HF 分片目录）与字节范围读取，**对具体模型家族与 `Executor` 零依赖**，`tyloi-host` 可在未加载任何模型或无 GPU 上下文时直接调用其完成元数据与张量结构巡检。
- 模型语义解释、规范张量名映射与 `ModelGraph` 归属 `engine/models/source/`。
- 容器名称不等于数值编码（例如 HF 来源也可产出 GGML 量化块）；保留读取器（retained reader）必须维持底层 `RangeReader` 寿命直至最后一个异步读取方完成。
- `meta` 与 `profile` 的 JSON 解析和文件读取完全下沉 `.cpp`，头文件仅暴露纯 C++ 值结构与函数声明。

### 4.2 统一加载器与去重账本（`loader.*` / `memory.*`）
- `Loader` 接收 `source::Source`、目标 `Executor::Residency&`（加载本来即在 `Executor::Scope` 内执行）、`Options` 与 `Placement`，按模型声明的逻辑角色、形状和分组顺序构造 `Tensor` 或向 `Executor` 登记可流式/可驻留的专家与行表源。
- `weights::Memory` 仅通过弱引用跟踪已加载的 `TensorStorage` / `Backing` / `DenseProjections`，跨别名与共享视图严格去重，覆盖 scales/codebooks/corrections 等全部辅助 buffer 物理字节。

### 4.3 专家准备与纯策略契约（`moe/` / `tables/`）
- `ExpertBatch` 接收已选路由、源身份与放置策略，产出 `PreparedExperts`（只暴露可读镜像、CPU/GPU 工作切分、就绪栅栏与保留租约，不暴露任何后端缓存内部锁或槽位实现）。
- 数值投影算子只消费 `PreparedExperts` 并回写最近使用统计；kernel 不反向查询具体驻留类。
- `moe/policy`、`moe/cost`、`moe/profile` 与 `tables/{rows,tq}` 均为纯数据与无状态算法，不持有设备句柄或全局可变状态，可在纯 CPU 环境下直接完成全量确定性单测。

---

## 5. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **W1. 零后端反向依赖** | `csrc/engine/weights/`（含 `.h` 与 `.cpp`）对 `engine/backends/*` 的直接/间接 `#include` 数 = `0`（原 140 条 C1 清零） |
| **W2. 零设备 SDK 与重头泄漏** | `csrc/engine/weights/**/*.h` 中 `cuda*.h`、`cublas*.h`、`mlx/*`、`hip/*`、`nlohmann/json*.hpp`、`<fstream>` 出现次数 = `0`（原 43 条 C3 清零） |
| **W3. 头文件卫生与扇出预算** | `csrc/engine/weights/` 无 >500 行非模板头、无 `*_internal.h`、无 `.inc`（原 8 条 C4 清零）；纯格式布局头归入 `tensor/encoding/` 且 `fp8_blob.h` 扇出 ≤ `30 TU`（C5 清零） |
| **W4. 纯 CPU 独立编译与单测** | 无 GPU/后端配置下 `weights/source`、`loader`、去重账本、`moe/policy`、`moe/cost`、`moe/profile`、`tables/{rows,tq}` 全量编译并通过 CTest |
