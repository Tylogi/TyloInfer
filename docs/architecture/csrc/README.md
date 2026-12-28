# 原生 C++ 侧架构总纲（`csrc/`）

本文档定义 `csrc/` 的目录分层、依赖黑白名单、外部拉取依赖规则、头文件卫生硬规则、构建与宏隔离、运行时校验与离线数值验证边界。`csrc/` 下全部子目录均服从本文档约束。

---

## 1. 目录布局与职责边界

```text
csrc/
  cmake/             # 构建辅助脚本与未改源码外部库的 FetchContent 拉取定义
  apps/              # 可执行程序入口（main）与平台清单
  commands/          # CLI 参数解析、信号处理与库装配调用
  host/              # 常驻进程 tyloi-host（硬件采样、模型检查、预算预留、子进程托管）
  transport/         # 私有 NDJSON stdio / HTTP 传输与统一 protocol/ 编解码
  engine/            # 核心推理库（requests / scheduler / generation / state / weights / models / tensor / ops / memory / io / plugins / backends）
  plugins/           # 版本化 C ABI 头文件与插件加载器自测
  optimizations/     # 可选独立模型优化包动态库（<package>/）
  tools/             # 独立离线原生工具
  tests/             # 后端无关的原生单元与契约测试
```

| 目录 | 明确拥有 | 明确不拥有 |
| --- | --- | --- |
| `csrc/cmake/` | CMake 工具模块、未修改源码上游库的拉取声明（`deps.cmake`） | 任何 C/C++ 源码文件 |
| `csrc/apps/` | 可执行程序入口、平台启动清单 | 业务逻辑、参数解析、模型装配 |
| `csrc/commands/` | CLI 参数解析、信号处理、子命令分派与装配调用 | 推理引擎实现、模型家族白名单、协议状态机 |
| `csrc/host/` | 硬件采样、模型元数据检查、跨实例预算账本、`tyloi-engine` 进程托管与双通道转发 | 模型权重加载、逐 token 推理、产品数据库 |
| `csrc/transport/` | 私有 stdio NDJSON / HTTP 监听、`protocol/` 编解码、帧多路复用、背压与取消握手 | 引擎调度、模型家族选择、权重/KV 缓存 |
| `csrc/engine/` | 核心推理库及各设备后端实现 | 进程托管、HTTP 监听、鉴权、持久化会话数据库 |
| `csrc/plugins/` | 版本化 C ABI（仅指针、定宽标量、函数表）与加载器自测 | 具体模型算子 kernel、引擎内部状态类 |
| `csrc/optimizations/<pkg>/` | 可选独立动态库（DLL/SO），经 `csrc/plugins/` 覆盖特定算子或规划器 | 独立内存管理器、Stream/Graph 生命周期、核心库链接依赖 |
| `csrc/tools/` | 独立离线原生工具（如 `fit_residual`） | 生产运行时依赖 |
| `csrc/tests/` | 后端无关的原生单元测试（设备专属测试归 `engine/backends/<device>/tests/`） | 生产目标链接依赖 |

---

## 2. 目录级依赖黑白名单

### 2.1 单向依赖拓扑

```text
apps/ ──► commands/ ──► host/ ──► transport/ ──► engine/
                                                    │
             ┌──────────────────────────────────────┴──────────────────────────────┐
             ▼                                                                     ▼
   engine 核心层                                                             engine/plugins/
   (tensor / memory / io → weights / state / ops → models → generation → scheduler → requests)  │
             │                                                                     ▼
             └─────────────────────────► engine/backends/<device>/           csrc/plugins/ (C ABI)
                                                                                   ▲
                                                                         optimizations/<pkg>/
```

### 2.2 顶层目录依赖矩阵

| 源目录 | 允许直接 `#include` / 链接 | 明确禁止（黑名单） |
| --- | --- | --- |
| `apps/`、`commands/` | `host/`、`transport/include/`、`engine/` 公共入口 | `engine/backends/*` 内部实现、外部拉取库、`optimizations/*` |
| `host/` | `transport/include/`、`engine/` 公共入口、`engine/models/source/`（元数据检查）、`engine/memory/host.h`、`mfq::json`（仅 `.cpp`） | `engine/backends/*` 私有头、`engine/generation/*`、`engine/state/*`、`optimizations/*` |
| `transport/` | `engine/requests/{chat,request,result,capabilities}.h`、`engine/engine.h`（仅 `.cpp`）、`mfq::json` / `mfq::http`（仅 `.cpp`） | `engine/requests/text/` 私有头（含 Jinja/PEG 解析器）、`engine/models/*`、`engine/weights/*`、`engine/backends/*` |
| `engine/` | `engine/` 内部按子目录单向依赖、`csrc/plugins/`（仅 `engine/plugins/`）、`mfq::json`（仅指定解析 `.cpp`）、`mfq::mlx`（仅 `engine/backends/metal/`） | `apps/`、`commands/`、`host/`、`transport/`、`optimizations/*`、`mfq::http` |
| `plugins/` | 标准 C/C++ 基础头文件（`<cstdint>`、`<cstddef>` 等） | `engine/*`、`transport/*`、`host/*`、外部拉取库、任何设备 SDK 头 |
| `optimizations/<pkg>/` | `csrc/plugins/`、本包私有文件、目标设备原生 SDK | `engine/*` 内部头、`host/`、`transport/` |

### 2.3 引擎核心四条禁止环路

1. **`engine/weights/` 禁止反向依赖 `engine/backends/<device>/`**：`weights/` 只定义后端无关的权重描述、加载编排、放置/预算策略与抽象传输接缝；直接触碰设备原语（`cudaStream_t`、`cudaEvent_t`、`cudaMemcpyAsync`、pinned arena、DMA batch、Graph registry）的代码属于 `engine/backends/<device>/`。
2. **`engine/models/` 禁止直连后端具体算子实现头**：`models/` 只调用 `engine/ops/` 公开算子契约，禁止 `#include` 后端具体的量化投影聚合头（如 `backends/cuda/ops/projection/quant_linear.h`）或设备格式头。
3. **`engine/` 禁止任何方向引用 `transport/` 或 `host/`**：请求与事件契约由 `engine/requests/` 定义并单向提供给 `transport/` 消费。
4. **`engine/tensor/`、`engine/memory/`、`engine/io/` 构成最底层基础**：禁止反向依赖 `ops/`、`weights/`、`state/`、`models/`、`generation/`、`scheduler/`、`requests/` 或任何 `backends/`。

---

## 3. 外部依赖与上游改编代码规则

仓库不设 `dependencies/`、`components/` 或 `third_party/` 源码目录。所有外部来源代码严格按以下二分法归位：

### 3.1 未修改源码的上游库 → CMake 拉取（源码不入仓）

由 `csrc/cmake/deps.cmake` 统一通过 CMake `FetchContent` 管理：

| 上游库 | 唯一合法消费者（CMake `PRIVATE`） | 头文件暴露禁令 |
| --- | --- | --- |
| **`nlohmann/json`**（target `mfq::json`） | `host/*.cpp`、`transport/src/*.cpp`、`transport/protocol/*.cpp`、`engine/` 内负责元数据/配置/媒体解析的 `.cpp` | 全仓 `csrc/engine/` 公共头文件禁止 `#include <nlohmann/json.hpp>` 与 `json_fwd.hpp`；`host/`、`transport/` 头文件禁止 `#include <nlohmann/json.hpp>` |
| **`cpp-httplib`**（target `mfq::http`，通过 CMake 宏配置参数） | 仅 `csrc/transport/src/http.cpp` | 严禁出现在 `http.cpp` 以外的任何文件 |
| **`mlx`**（含其传递依赖 `metal-cpp`、`fmt`，target `mfq::mlx`，仅 macOS） | 仅 `csrc/engine/backends/metal/` | 严禁出现在任何非 Metal 目录或引擎公共头 |

拉取与复现硬契约：
- 每个 `FetchContent_Declare` 必须固定版本归档 `URL` + `URL_HASH SHA256=...`（`DOWNLOAD_EXTRACT_TIMESTAMP TRUE`），严禁裸分支或无哈希标签；同库全仓只存在单一版本（如 `mlx` 复用核心声明的 `nlohmann/json`，不拉取第二份）。
- 支持跨构建目录共享本地缓存（`TYLOINFER_DEPS_CACHE_DIR` → `FETCHCONTENT_BASE_DIR`）以及完全离线覆盖（`FETCHCONTENT_FULLY_DISCONNECTED=ON`、`FETCHCONTENT_SOURCE_DIR_<NAME>`、`TYLOINFER_MLX_ROOT`）。
- 网络拉取只允许发生在 `cmake` 配置阶段；编译阶段零网络访问。
- 全部外部目标头文件路径一律以 `SYSTEM` 暴露、以 `PRIVATE` 链接，彻底隔离外部编译警告与头文件传播。

### 3.2 经过修改/裁剪的上游代码 → 归属第一方模块

经过裁剪、接口改造或局部改写的代码即为 TyloInfer 自有代码，按职责直接放入消费它的模块目录，并服从所在目录的全部依赖与封装规则：

| 代码职责（上游来源） | 第一方归属目录 | 封装与归属规则 |
| --- | --- | --- |
| 分词器、词表、GBNF 语法、Jinja 模板与 PEG/自动工具调用解析（改编自 `llama.cpp`） | `csrc/engine/requests/text/` | 仅 `requests/text/` 内部可见；直接消费 `requests/chat.h` 原生值类型，对外仅暴露零重依赖公共契约与 `TextProcessor` / `InferenceOutput` 门面 |
| GGUF 容器元数据与 GGML 量化块基础编解码（裁剪自 `ggml`） | `csrc/engine/tensor/encoding/ggml/` | 位于最底层纯编码层，仅供 `weights/`、`backends/`、`requests/text/` 单向向下依赖；不包含未用的 `ggml-alloc` / `ggml-backend` 调度器 |
| Gyro Trellis 码本与纯解码定义（改编自 `agention-gyro`） | `csrc/engine/tensor/encoding/gyro/` | 位于最底层纯编码层，仅供编码、kernel 与离线拟合工具使用 |
| CUDA MMQ 与 FlashAttention 辅助设备核（裁剪自 `ggml-cuda`） | `csrc/engine/backends/cuda/kernels/ggml/` | 仅 CUDA 后端私有，不对外暴露 |
| Metal GGUF 原生算子与规划子集（裁剪自 `Splash`） | `csrc/engine/backends/metal/ops/gguf/` | 仅 Metal 后端私有，不对外暴露 |

契约、合规与告警约束：
- **单一原生 DTO（禁止孪生转换层）**：归入第一方的代码直接消费所在模块的原生值类型 DTO，不保留与上游并存的孪生结构体/枚举及逐字段互转 adapter 层；头文件边界仅隔离重实现（模板求值器、PEG 解析器、设备原语等），不隔离自有值契约。
- 上游版权与许可证统一登记在根目录 `NOTICE` 与 `LICENSES/`，必要时在对应子目录附简短许可证声明。
- 对少数大型上游改写 C/数据表源文件（如 `ggml.c`、`unicode-data.cpp`），在所属子目录 CMake target 内按目标/文件粒度配置编译告警隔离，不因此放宽其他第一方代码的 `-Wall -Wextra` 要求。

---

## 4. 头文件分层与卫生硬规则

| 规则 | 硬性约束 | 允许例外 |
| --- | --- | --- |
| **H1. 数据、解析/IO、算法三分离** | 领域头文件只放纯 C++ 值结构与函数声明；JSON 解析、`<fstream>` 磁盘读取、环境变量读取、复杂采样/排序/验证算法一律在 `.cpp` 中实现 | 1–5 行平凡 `constexpr` / getter / setter |
| **H2. 禁止头文件内重依赖与文件 IO** | `csrc/engine/` 下所有 `.h/.hpp` 禁止直接或间接 `#include <nlohmann/json.hpp>`、`<nlohmann/json_fwd.hpp>`、`<fstream>` | 无 |
| **H3. 禁止超厚非模板实现头文件** | `csrc/engine/` 下非模板头文件不得超过 **500 行**；禁止在头文件中编写非模板成员函数体或长 `inline` 实现 | 纯声明表或无重依赖/无 IO 的模板设备核头 |
| **H4. 高扇出基础头极致瘦身** | 扇出 >50 TU 的公共基础头（`tensor/types.h`、`requests/chat.h`、`requests/request.h`、`requests/result.h`、`requests/capabilities.h`）只包含 C++ 标准库基础头与值/枚举定义，零第三方头、零重算法 | 无 |
| **H5. 禁止 `.inc` 代码复制与大表内联** | 大型静态数据表必须编译进单个 `.cpp`，头文件仅暴露 `std::span<const T>`；模型变体通过配置结构与组合参数化表达，禁止跨家族复制 `.inc` 代码片段 | 单个纯码本常量表（如 `encoding/gyro/` 内受控常量） |
| **H6. 禁止以 `internal`/`detail`/`impl` 掩盖归属错位** | 不得以 `*_internal.h` 命名将后端实现放进后端无关目录；单文件辅助函数放本 `.cpp` 匿名命名空间，跨文件私有头仍受本目录依赖矩阵约束 | 类内 `struct Impl`（Pimpl）与表示层 `TensorImpl` |
| **H7. 文件与类型命名去冗余** | 目录路径与命名空间已表达模块上下文，文件名不再重复目录前缀或冗余后缀（如 `tensor/types.h`、`requests/chat.h`、`protocol/profile.h`），公开类型名同样去掉语境已清晰的冗余前缀（如 `ToolCall`、`Message`、`MessageDiff`、`ParserPlan`，仅在存在跨子系统歧义时保留限定词如 `ChatInput`） | 无 |

---

## 5. 构建、宏隔离与运行时错误规范

### 5.1 构建与宏隔离
- **CMake 选源而非宏切实现**：后端实现由 CMake target 选源编译；私有 `0/1` 后端可用性标志只用于分发/装配 `.cpp`，禁止改变公共类型内存布局或切换替代数学路径。
- **后端 SDK 绝对私有**：CUDA（`cuda_runtime*.h` / `cublas*.h`）、Metal/ObjC++、HIP SDK 头文件仅对 `engine/backends/<device>/`（及对应优化包）`PRIVATE` 可见；公共头消费者不需要任何设备 SDK 头或宏，严禁消费侧 `#undef` 补丁。
- **单一编译配置**：生产目标与测试目标共享一致的格式与特性编译配置；不存在 Torch/原生双分支切换宏。
- **零 Python/Torch 生产构建**：`csrc/` 的构建、链接与打包不依赖 LibTorch 或 Python 开发库。

### 5.2 运行时校验与错误边界
- **显式 `if` / `throw`**：输入、形状、设备与资源校验在责任归属处使用显式 `if (...) throw ...`；不使用通用校验宏框架，也不用仅在 Debug 生效的 `assert` 替代 Release 校验。
- **稳定异常语义**：异常类型（`std::runtime_error`、`std::invalid_argument`、`InferenceInputError`、`ResourceExhausted` 等）与错误码映射保持稳定；错误消息仅在失败分支构造。
- **设备状态检查私域化**：CUDA/HIP API 状态检查辅助函数仅存在于对应后端内部，用于翻译设备错误码并附加诊断上下文。
- **局部故障隔离**：单个请求的输入、配置、环境变量或配额错误收敛为该请求的 `Failed` 终态，不得逃逸导致 `Scheduler` 标为全局 `unhealthy`；仅不可恢复的设备损坏或清理失败触发全局不健康。

---

## 6. 离线数值正确性验证边界

数值正确性验证与生产运行时跨进程解耦，以**固定用例与结果文件**作为唯一接缝：

```text
固定用例（真实输入、权重内容标识、计算配置、观测点、容差标准）
  ├── 独立离线参考生成器（tests/numerics/，独立环境可引入 PyTorch / 上游参考）──► 固定参考结果
  └── 原生测试入口（csrc/tests/ 或 engine/backends/<device>/tests/）──────────────► 实际结果
                                                                                       │
固定参考结果 ──────────────────────────────────────────────────────────────────────────┴──► 比对报告
```

- **独立参考**：被测原生算子/kernel 不可用于生成自身期望值；原生多路径互比（chunked vs full prefill、Graph vs eager、snapshot restore）作为执行一致性测试补充，不替代独立参考。
- **单向隔离**：`csrc/engine/` 与生产目标不依赖 `tests/numerics/` 或任何外部参考框架；被测程序不得自动改写固定基线。
- **四级覆盖与严格判定**：覆盖 Op、Compute block、Model、Execution consistency；整数/索引精确相等，浮点按预设 `atol + rtol * |expected|` 逐元素判定，NaN 默认失败，缺失观测点或配置不一致直接判定失败；未执行用例显式记为 `not executed`，不得记作通过。

---

## 7. 机器可校验门禁

全部原生静态架构门禁由仓库根目录 [lint/cpp/](../lint/README.md#5-c-依赖与架构检验体系lintcpp) 统一执行，前置在 `clang-tidy` 之前作为 `make check cpp` 的快速失败阶段：

| 门禁项 | 校验内容 | 规则来源 | 验收标准 |
| --- | --- | --- | --- |
| **G1. Include 方向与环检测** | 目录级依赖黑白名单（C1）、跨目录 Tarjan SCC 环检测（C2）、头文件传递泄漏校验（C3） | [lint/README.md §5.2](../lint/README.md#52-五组-c-架构规则lintcpprulests) | 违规边数 = `0`，跨目录环数 = `0` |
| **G2. CMake 私有可见性** | `csrc/cmake/deps.cmake` 拉取目标与 `engine/backends/<device>/` 私有头默认 `PRIVATE` | CMake target 属性约束 | 跨层越权引用在编译期直接报错 |
| **G3. 拉取哈希强制** | `csrc/cmake/` 内全部 `FetchContent_Declare` 必须声明 `URL_HASH SHA256=...` 且无重复版本（C4） | [lint/README.md §5.2](../lint/README.md#52-五组-c-架构规则lintcpprulests) | 违规数 = `0` |
| **G4. 高扇出与头文件卫生预算** | 非模板头文件行数上限、`.inc` 禁令（C4）与关键重头文件的 TU 传递扇出预算（C5） | [lint/README.md §5.2](../lint/README.md#52-五组-c-架构规则lintcpprulests) | `jinja/runtime.h` ≤ 20 TU；`nlohmann/json.hpp` ≤ 45 TU；`fp8_blob.h` ≤ 30 TU；`csrc/engine/` 无 >500L 非模板实现头 |
| **G5. 编译与测试门禁** | Clang + NVCC（及对应后端）全目标编译、第一方 `-Wall -Wextra` 零新增告警、CPU 与设备测试 | `make check cpp` + `make test engine` | 0 error，0 新增 warning，全套测试通过 |
