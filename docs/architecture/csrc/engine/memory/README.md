# 内存计量、宿主机并发原语与预算协调架构（`csrc/engine/memory/`）

本文档定义引擎基础内存层 `csrc/engine/memory/` 的职责边界、精简文件布局、宿主机内存计量与池化契约、宿主机并发/拷贝原语，以及顶层预算协调器 `Budget` 的归属与依赖约束。

---

## 1. 职责边界

`engine/memory/` 位于引擎最底层基础（与 `engine/tensor/`、`engine/io/` 共同构成无上层依赖的底座），只承载**纯计量、纯几何/放置公式与宿主机基础内存/并发设施**；跨模块编排准入与回收的顶层协调器 `Budget` 归属引擎顶层（`engine/budget.*`，与 `engine/engine.*`、`engine/executor.h`、`engine/residency.h` 同级）。

| 模块 | 拥有 | 不拥有 |
| --- | --- | --- |
| **`csrc/engine/memory/`**（最底层底座） | 唯一 OS 宿主机内存采样、trim、`HostCache` 与线程局部宿主机分配诊断（`host.*`）；有界可分页存储复用与异步回收池（`pool.*`）；宿主机持久化工作池与并行拷贝原语（`parallel.*`）；纯 KV 分层放置公式、工作区保底常量、内存指标汇总与操作耗时值类型（`policy.*`） | 任何 `Engine` / `Executor` / `Residency` / `state::Sessions` / `generation` / `scheduler` / `requests` 实例或头文件；任何设备分配器、CUDA/Metal/HIP SDK 调用 |
| **`csrc/engine/budget.h/.cpp`**（引擎顶层协调器） | 协调 `Executor`（含其独占拥有的设备权重驻留 `Residency`、KV/QSA、Prefill 工作区与 CUDA Graph 暂存）与 `state::Sessions`（前缀快照）的准入/回收/借用编排（`tyloi::engine::Budget`） | 底层 OS 内存采样实现、具体设备显存分配器或文件持久化格式 |

---

## 2. 目录与文件布局

合并碎片小头、去掉冗余 `host_` / `pageable_storage_` 前缀，全部收口为 **4 对精简文件**：

```text
csrc/engine/memory/
  host.h / host.cpp        # 唯一 OS 内存采样（HostSample / sample_host）、headroom、trim、HostCache 接口与线程局部 HostProfile 诊断
  pool.h / pool.cpp        # 有界可分页存储复用与后台异步释放池（PageablePool，实现 HostCache）
  parallel.h / .cpp        # 宿主机持久化并行工作池（ParallelPool / parallel_for）与 DMA 友好并行拷贝原语（copy_range / copy_ranges）
  policy.h / policy.cpp    # 纯值 KvOffloadMode / KvOptions / KvDemand / KvPlacement、无状态 KV 分层放置公式、工作区保底常量、内存指标汇总与耗时记录

csrc/engine/
  budget.h / budget.cpp    # 引擎级跨模块资源协调器 Budget（仅协调 Executor/Residency 与 state::Sessions，消费 memory/ 与 weights/memory.h）
```

> **消除反向环的关键边界**：`parallel.*` 归属 `engine/memory/` 而非 `engine/backends/cpu/native/`；`Budget` 归属引擎顶层 `engine/budget.*` 而非最底层 `engine/memory/`；KV 卸载枚举与分块几何值类型归属 `policy.h`，严禁 `memory/` 反向包含 `state/`、`generation/`、`requests/`、`weights/` 或 `engine.h`。

---

## 3. 依赖白名单与黑名单

### 3.1 `csrc/engine/memory/`（最底层底座）

| 文件集合 | 允许 `#include` | 明确禁止（黑名单） |
| --- | --- | --- |
| **`memory/*.h`** | C++ 标准库、`engine/tensor/types.h`、`engine/metrics.h`、`engine/error.h`、`memory/` 同目录头 | `engine/engine.h`、`engine/config.h`、`engine/executor.h`、`engine/residency.h`、`engine/ops/*`、`engine/weights/*`、`engine/state/*`、`engine/models/*`、`engine/generation/*`、`engine/scheduler/*`、`engine/requests/*`、`engine/backends/*`、`nlohmann/json*.hpp`、`<fstream>`、设备 SDK 头 |
| **`memory/*.cpp`** | 对应 `memory/*.h`、OS 内存/线程原语（`/proc/meminfo`、`GlobalMemoryStatusEx`、macOS `mach`/`os_proc_available_memory`） | 上述全部引擎上层目录与设备后端目录、`transport/`、`host/` |

### 3.2 `csrc/engine/budget.h/.cpp`（引擎顶层协调器）

| 文件 | 允许 `#include` | 明确禁止（黑名单） |
| --- | --- | --- |
| **`engine/budget.h`** | `engine/tensor/types.h`、`engine/memory/{host,policy}.h`、`engine/executor.h`、`engine/residency.h`、`engine/requests/request.h`（仅 `SessionCommand`）与必要前向声明 | `engine/engine.h`、`engine/models/*`、`engine/backends/*`、`engine/requests/text/*`、`nlohmann/json*.hpp`、`<fstream>`、设备 SDK 头 |
| **`engine/budget.cpp`** | `engine/budget.h`、`engine/state/session/sessions.h`、`engine/weights/memory.h`、`engine/weights/layout/prefetch.h`、`engine/requests/policy.h` | `engine/backends/*` 私有头、`engine/models/*` 家族实现、`transport/`、`host/` |

---

## 4. 核心契约与不变量

### 4.1 宿主机内存计量（`host.*`）
- `engine/memory/host.*` 是全仓**唯一** OS 内存采样与 trim 设施，严禁在 `weights/`、`state/` 或 `backends/` 中另写系统内存探针。
- 平台计量口径：
  - **Linux**：基于 `MemAvailable`；
  - **Windows**：综合可用物理内存与可用提交空间（`commit_available_bytes`），缺失提交信息不得当作 `0`；
  - **macOS**：分别上报进程常驻（`resident_bytes`）与足迹（`footprint_bytes`），统一内存设备上与 Metal 共享计量不重复扣除。
- **不重复扣除原则**：系统/提交可用空间已排除当前活跃分配，仅当存在显式进程限额（`process_limit > 0`）时才从中扣除 `resident_bytes` 计算 `headroom`。
- **采样非预留**：单次内存采样失败必须显式报错（后台可选缓存可保守按 `0` 处理）；`trim` 属于尽力而为操作，执行后必须重新采样，一次观察结果绝不构成物理预留。

### 4.2 可分页存储复用池（`pool.*`）
- 通过函数指针回调（`Destroy` / `StartWorker`）与具体张量或设备后端彻底解耦。
- `release(Block)` 仅在最后一个读取方释放所有权后调用，且**绝不触发内存分配**；待释放队列中的内存仍计入物理占用，不提前计为可用准入空间。
- 池关闭或析构时必须排空并 join 后台释放线程，确保无悬空回调。

### 4.3 宿主机并发与拷贝原语（`parallel.*`）
- `ParallelPool` 支持独立工作组（允许磁盘读取与 CPU 专家计算重叠），`parallel_for` 对并发调用串行化并对嵌套调用在当前线程直接执行，杜绝线程池自死锁。
- `copy_ranges` 要求目标区间两两不相交，返回即保证所有并行工作线程同步完成；若回调抛异常，先等待全部在途工作线程退出后再向上传播原异常。

### 4.4 纯 KV 放置与度量策略（`policy.*`）
- `KvOptions`、`KvDemand`、`KvPlacement` 为纯值结构；放置决策以显式参数接收可用 VRAM/RAM 与可回收预算，不隐式访问全局单例或直接触发设备分配。
- `raw` / `index` / `reserve` / `stream_buffer` / `metadata` 分项计账；独立对齐空洞不得合并算作单块连续分配。

### 4.5 顶层预算协调（`engine/budget.*`）
- `Budget` 仅借用 `Executor`（含其独占拥有的 `Residency`）、`weights::Memory` 与 `state::Sessions` 引用，所有被引用对象生命周期严格长于 `Budget`；`bind()` 在执行作用域内建立，`unbind()` 在资源退役前解除，不再与独立权重缓存形成四方互绑。
- **准入先于分配**：KV 增长、Graph 捕获、Prefill 工作区与密集群借用必须先经 `Budget` 裁决（必要时触发前缀裁剪、空闲图释放或驻留回收），满足后再触碰设备分配；无法满足时显式抛出 `ResourceExhausted`，不静默降级精度或缩短上下文。
- **预算变更事务（`Budget::Change`）**：构造阶段先完成合法性校验，仅在调用方退清活跃 `State` 且处于同一静默执行作用域内时调用 `apply()` 生效；失败时回滚至变更前上限。

---

## 5. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **M1. 底层零反向依赖** | `csrc/engine/memory/` 对 `engine/engine.h`、`engine/executor.h`、`engine/residency.h`、`engine/ops/`、`engine/weights/`、`engine/state/`、`engine/models/`、`engine/generation/`、`engine/scheduler/`、`engine/requests/`、`engine/backends/` 的 `#include` 数 = `0` |
| **M2. 零重依赖与 SDK 泄漏** | `csrc/engine/memory/*.h` 与 `engine/budget.h` 中 `nlohmann/json*.hpp`、`<fstream>`、设备 SDK 头出现次数 = `0` |
| **M3. 单一 OS 计量源** | 除 `engine/memory/host.cpp` 外，其余引擎目录禁止直接读取 `/proc/meminfo` 或调用平台内存采样 API |
| **M4. 契约单测** | 覆盖 `HostSample::headroom`、`PageablePool` 并发回收与关闭排空、`ParallelPool` 嵌套防死锁与异常传播、`KvPlacement` 纯数学边界、`Budget` 准入与回滚事务 |
