# 设备后端统一架构与 `Executor` 契约（`csrc/engine/backends/`）

本文档定义全部原生设备后端（`cuda/`、`metal/`、`cpu/`、`hip/`）的统一目录规范、内部聚堆与命名约定、单向分层、`Executor`（含设备权重驻留子门面 `Residency`）与 `Scope` / `Graph` 生命周期契约、跨后端隔离规则及机器可校验门禁。具体设备特性详见各子后端文档（如 [cuda/README.md](cuda/README.md)）。

---

## 1. 职责边界

| 拥有 | 不拥有 |
| --- | --- |
| 全部设备原生原语：设备上下文、Stream/Event、显存/虚拟内存/Pinned 分配器、异步 DMA/拷贝批次、后端私有选项（`native/`） | 引擎调度、请求生命周期、分词/聊天模板与外部传输协议（归 `scheduler/`、`requests/`、`transport/`） |
| 面向 `engine/ops/` 公开算子契约的设备数值实现与底层设备核（`ops/`、`kernels/`） | 独立于引擎的第二套模型层（`models/` 唯一归属 `engine/models/`）或产品策略开关 |
| `Executor` 完整实现：线程局部执行作用域（`Scope`）、工作区复用、并行分支、完成同步（`drain`）、计时/剖析（`Timer`/`Profile`）、设备图捕获与重放（`Graph`）、设备侧 KV/QSA 存储后端，以及**运行时设备权重驻留子系统（`residency/`：专家显存/统一内存池、Pinned 回收、上传流水线、KV/Dense 借用与 Graph 地址协同）**（`executor/`） | 物理容器格式解析、静态模型巡检与跨后端纯策略算法（归 `engine/weights/`）；`Budget` 跨模块顶层协调策略（归 `engine/budget.*`） |
| 设备专属算子/内核/图/驻留/内存回归测试（`tests/`） | 后端无关的纯逻辑与契约测试（归 `csrc/tests/`） |

> **单一归属铁律**：
> 1. 所有设备后端统一归属 `csrc/engine/backends/<device>/`（历史顶层 `csrc/backends/{metal,hip}/` 均应归并至此）。
> 2. **后端下严禁设立 `weights/` 或 `models/` 子目录**：静态权重容器/加载/纯策略唯一归属 `engine/weights/`，模型拓扑与组合唯一归属 `engine/models/`；动态设备驻留与 `graph/`、`kv/`、`qsa/` 同属 `executor/`，由 `Executor` 独占拥有并统一排空，不与 `Executor` 拆成平级互绑的两个顶层对象。

---

## 2. 后端内部统一目录骨架与聚堆规范

每个设备后端 `<device>`（`cuda` / `metal` / `cpu` / `hip`）内部严格按同一 **4 生产层 + 1 验证层** 组织，并遵守以下聚堆与命名原则：
- **按域聚堆、禁止平铺**：`native/`、`kernels/`、`ops/`、`executor/` 内部按子主题聚堆成子目录（避免单目录平铺数十个文件）；`ops/` 子目录尽量与 `engine/ops/`（`tensor/`、`linear/`、`attention/`、`decode/`）镜像对齐。
- **文件命名去冗余**：目录路径已指明后端（如 `backends/cuda/`、`backends/metal/`），文件名不再重复 `cuda_`、`mlx_`、`mfq_`、`hip_` 等冗余前缀。

```text
csrc/engine/backends/<device>/
  CMakeLists.txt       # 本后端唯一构建与私有 SDK/编译选项配置入口（所有设备 SDK 均以 PRIVATE 链接）
  load.cpp             # 本后端 Executor 及其运行资源的装配入口（供 engine/load.cpp 在私有构建标志下调用）
  native/              # [第 1 层] 设备原生设施（按 context/、memory/、tensor/、transfer/ 聚堆，不平铺）
  kernels/             # [第 2 层] 原始设备核（按 attention/、projection/、ffn/、norm/、recurrent/、sampling/ 等聚堆）
  ops/                 # [第 3 层] 实现 engine/ops/ 公开契约（按 tensor/、linear/、attention/、decode/ 镜像聚堆）
  executor/            # [第 4 层] Executor 入口 + 4 个同级设备资源子目录：
    executor.h / .cpp  #   Executor / Scope / Work / Timer / Profile / MemoryLoan 核心实现
    graph/             #   设备图捕获、注册表、重放与失效（仅支持图的后端）
    kv/                #   设备侧 Raw KV / VMM / 热点缓存实现
    qsa/               #   设备侧 QSA 压缩注意存储与编解码协同
    residency/         #   运行时权重驻留池（专家缓存、Pinned/VRAM 借用、上传流水线、行暂存；实现 engine/residency.h）
  tests/               # [验证层] 本设备专属单元测试与硬件回归测试（不参与生产目标链接）
```

---

## 3. 依赖白名单与黑名单

### 3.1 跨后端与跨模块边界

| 方向 | 规则 | 说明 |
| --- | --- | --- |
| **`engine/backends/<A>/` → `engine/backends/<B>/`** | **严禁** | 后端之间零横向依赖（如 CUDA 严禁包含 CPU 或 HIP 头，Metal 严禁包含 CUDA 头）；所有跨后端共享的宿主机并行线程池与并行内存拷贝位于 `engine/memory/parallel.*` |
| **`engine/<非 backends>/` → `engine/backends/<device>/`** | **严禁**（仅 `ops/**/*.cpp` 与 `load.cpp` 单点静态分发除外） | 仅允许 `engine/ops/**/*.cpp` 与 `engine/load.cpp` 按 CMake 私有后端可用性标志静态分发到后端入口；任何公共头以及 `weights/`、`models/`、`state/`、`generation/`、`scheduler/`、`memory/`、`io/` 一律禁止直接包含后端头 |
| **`engine/backends/<device>/` → `csrc/plugins/`** | **严禁** | 设备内核与算子严禁反向 `#include` `csrc/plugins/`；可选优化包仅经 `engine/ops/` 提供的 `Override` / `ExpertSpec` 回调接缝注入 |
| **`engine/backends/<device>/` → `csrc/tests/`** | **严禁** | 后端生产代码与测试均不得反向包含顶层 `csrc/tests/` 私有测试夹具；跨目录共享纯测试夹具仅限测试目标使用，绝不进入生产头 |
| **设备 SDK 头**（`cuda*.h`、`cublas*.h`、`hip/*.h`、`mlx/*`、`Metal/*`） | **仅限本后端 `PRIVATE`** | 仅允许出现在对应 `engine/backends/<device>/` 内部文件（且仅在需要处引入，避免向无 SDK 需求的头传播） |

### 3.2 后端内部单向分层

```text
native/ ◄── kernels/ ◄── ops/ ◄── executor/ (graph / kv / qsa / residency)
                ▲                    │
                └────────────────────┘ (executor 可直接调用 native 与辅助传输核)
```

- `native/`：不依赖 `kernels/`、`ops/`、`executor/` 或任何上层引擎运行模块。
- `kernels/`：仅依赖 `engine/tensor/{types,tensor}.h`、`engine/tensor/encoding/*`、`native/` 与设备 SDK；**禁止依赖 `executor/*`、`models/*`、`plugins/*`**，且严禁保留未使用的编码头（如声明仅用 `DenseTensor` 却包含 `fp8_blob.h`）。
- `ops/`：实现 `engine/ops/` 契约，调用 `native/`、`kernels/` 及 `weights::PreparedExperts`（不侵入 `executor/residency/` 内部锁或槽位表）。
- `executor/`：编排 `native/` 及同级 `graph/`、`kv/`、`qsa/`、`residency/`，单向向下复用 `engine/weights/` 中的容器 `source/` 与纯策略（`moe/{policy,cost,profile}`、`tables/`），实现 `engine/executor.h` 与 `engine/residency.h`；不反向依赖 `models/`、`generation/`、`scheduler/`。

---

## 4. `Executor`、`Residency` 与 `Scope` / `Graph` 统一契约

`csrc/engine/executor.h` 与独立的薄子契约头 `csrc/engine/residency.h` 共同定义跨全部后端统一的运行设施契约：

### 4.1 `Executor` 独占所有权与子门面组合（`Executor::residency()`）
- `Executor` 独占拥有本设备的流、工作区、`Graph` 与运行时权重驻留子系统（`residency/`）；`Engine` 只需持有单个 `std::unique_ptr<Executor>`，`Budget` 只需协调 `Executor` 与 `state::Sessions` 两方，彻底消除 `Engine` / `Budget` / `Executor` / 独立缓存四方互相 `bind()` / `unbind()` 的循环引用。
- **组合而非平铺**：驻留控制接口（源登记事务、路由学习 `Routes`、预算缩容、工作区与密集/KV 借用、`PinnedRecovery`、热力快照）定义在独立薄头 `engine/residency.h`（`class Residency`），由 `Executor::residency()` 返回引用暴露，避免把数十个驻留方法平铺进 `class Executor` 导致公共头膨胀。
- 各后端按自身硬件最自然的方式实现 `Residency`（CUDA 用离散显存/Pinned/双流 DMA + 同级 `graph/` 协同；Metal 用统一内存 MLX 压缩字节池；纯 CPU 用极简内存实现），无需强行抽象出伪通用的跨硬件搬运层。

### 4.2 线程局部作用域（`Executor::Scope`）
- `enter()` 将当前线程绑定到该 `Executor` 的设备、流、工作区与库句柄状态；多个 `Scope` 在同一线程上必须严格**后进先出（LIFO）逆序析构**，并在异常展开时自动恢复先前上下文。
- **协程挂起约束**：每次加载与每次协程恢复（resume）重新建立 `Scope`，在协程挂起（suspend）或让出线程前**必须先释放 `Scope`**，严禁跨挂起点保留 `Scope`。
- **作用域退出 ≠ 设备完成**：退出 `Scope` 绝不隐式调用设备同步；所有异步执行资源的寿命由 `Tensor` 句柄、`weights::Loan` 与 `record_stream` 显式维系。

### 4.3 工作区、驻留与排空（`Work` / `submit` / `drain` / `clear`）
- **锁外 IO 与上传**：`residency/` 的磁盘读取与异步设备拷贝严禁持有驻留表互斥锁；驱逐槽位仅移除查找所有权，物理内存计账与显存/Pinned 地址保留持续至全部在途拷贝、读取租约与延迟反注册完成。
- **路由学习与租约**：仅使用实际执行并被接受的 token 路由更新热力统计；借出的工作区、KV 与密集权重在正常归还前拒绝仍有活跃借用者（或显式 detach 输出）。
- **单一确定性排空顺序**：模型重载、预算缩容、图销毁或进程关闭通过 `Executor` 一次完成：
  1. 停止新提交；
  2. 在 `Scope` 内调用 `Executor::drain()`（同步等待全部设备流、在途专家上传/换出与异步 offload 彻底完成）；
  3. 失效并销毁 `Graph`；
  4. 调用 `Executor::clear()` 清理执行缓存、驻留临时池与可回收工作区；
  5. 最后释放底层资源所有者。

### 4.4 图捕获与重放状态机（`Executor::Graph`）

```text
Empty ──prepare(recurrent)──► Prepared ──begin() / end(owners)──► Captured ◄──► Replaying (replay / wait)
  ▲                              │                                    │
  └──────────────────────────────┴──────────────invalidate()──────────┘
```

1. **身份匹配**：`end(owners)` 保留后端捕获暂存缓冲；`matches(owners)` 同时校验调用方传入的全部 `owners` 底层存储代际（storage + generation）与后端私有暂存（含同级 `residency/` 驻留表代际）一致性。
2. **准备与恢复**：首次准备或重建前必须先 `invalidate()`；每次预热（warmup）后执行 `restore()` 复原循环/位置状态，再 `begin()` / `end()` 完成捕获。
3. **重放输出寿命**：重放返回的句柄共享图内部输出缓冲，不保留历史步数据；跨步需要持久保存的值必须显式 `clone()`。
4. **安全失效与析构**：`invalidate()` 必须先等待全部在途消费者完成后再释放 `owners`；若等待/同步失败则保留所有权而非提前释放。**后端在析构期间严禁释放尚未证明设备已完成的在途所有权**。

### 4.5 内存查询与租借（`Executor::Memory` / `MemoryLoan`）
- `memory(devices)` 按请求顺序返回快照，区分三层口径：`allocated`/`reserved`（分配器账本）、`available`/`total`（物理设备观测）、`limit`/`resident`/`allocatable`/`workspace`/`wired`（进程限额与可复用空间）；统一内存设备的 CPU 与加速器视图指向同一规范 `pool`，严禁重复计账。
- `resource_memory(devices)` 仅用于状态上报与细粒度归属观测，不用于热路径准入裁决。
- `lend(device, bytes, contiguous_bytes)` 直接由 `Executor` 向同级 `residency/` 申请借用并返回 `MemoryLoan`；借出方在 `finish()` 归还前保持静默且存活，取消或异常走同一清理路径归还原址权重。

---

## 5. 跨后端能力边界与一致性准则

| 后端 | 目录 | 角色与边界 |
| --- | --- | --- |
| **CUDA** | `engine/backends/cuda/` | 主力高性能 GPU 后端：原生 Tensor/VMM/Pinned 分配、CUDA Graph、QSA/Raw KV、离散显存专家驻留与连续批处理（详见 [cuda/README.md](cuda/README.md)） |
| **Metal** | `engine/backends/metal/` | Apple Silicon MLX 后端：惰性图求值、异步设备线程管线、TQ/NAX 与 GGUF 算子、统一内存去重计量与压缩字节池驻留、无 Graph 路径 |
| **CPU** | `engine/backends/cpu/` | 纯 CPU 后端：基础算子、轻量内存驻留实现、纯 CPU 测试与异构 MoE 协同计算（不再承担跨后端通用的 `parallel.*` 归属） |
| **HIP** | `engine/backends/hip/` | AMD GPU 后端：与 CUDA 共享 `engine/` 公共契约，私有化全部 `hip*` / `hipblas*` SDK 头，消除独立旧运行时副本 |

- **语义一致、实现独立**：相同公开算子在已支持的后端间必须满足一致的数学语义、布局约定与数值容差，不要求共享相同 kernel 或驻留实现。
- **显式能力声明**：不支持的特性（如 Metal 无 CUDA Graph、CPU 不支持特定 GPU 融合算子）通过明确能力标志或异常显式拒绝，禁止静默降级。

---

## 6. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **B1. 后端单目录收口与禁止重复分层** | 全部设备后端位于 `csrc/engine/backends/<device>/`（历史顶层 `csrc/backends/{metal,hip}/` 归零）；后端内不设 `weights/` 或 `models/` 子目录；任意两后端之间 `#include` 数 = `0` |
| **B2. SDK 绝对私有** | 设备 SDK 头（`cuda*`/`cublas*`/`hip*`/`mlx/*`/`Metal/*`）仅出现在对应 `engine/backends/<device>/` 内部，向外泄漏（C3）= `0` |
| **B3. 内核层隔离与卫生** | `backends/<device>/kernels/` 零 `plugins/`、零 `executor/`、零未使用编码头；后端内非白名单 `.inc` 与 >500 行非模板实现头逐步清零 |
| **B4. 独立构建与双轨测试** | 纯 CPU 独立配置（关闭 CUDA/Metal/HIP）全目标编译且 CTest 全绿；启用 GPU 后端时全量设备单元、Graph/Residency 生命周期、OOM/取消恢复与数值参考回归通过 |
