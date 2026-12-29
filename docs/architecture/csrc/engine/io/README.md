# 物理文件 IO 与范围读取架构（`csrc/engine/io/`）

本文档定义引擎底层物理文件 IO 模块 `csrc/engine/io/` 的职责边界、精简目录布局、依赖约束、核心抽象与并发/平台不变量。

---

## 1. 职责边界

| 拥有 | 不拥有 |
| --- | --- |
| 跨平台 UTF-8 路径转换与 Windows 扩展长路径规范化（`path.*`） | 模型容器格式解析（MFQ / GGUF / Safetensors / HF 归 `engine/weights/source/`） |
| 拥有文件句柄的无状态位置范围读取、批量读取、重叠合并、异步调度与多文件联合读取（`reader.*`） | 权重张量构造、驻留缓存淘汰与业务预算裁决（归 `engine/weights/`、`Executor` 与 `engine/budget.*`） |
| 平台原生 Direct IO / Buffered IO 选择、Linux 原生 AIO 队列与 Windows 瞬时配额回退恢复 | 宿主机线程池与并行内存拷贝实现（由 `engine/memory/parallel.*` 提供） |
| 匿名独占临时文件抽象（`temp.*`，最后句柄关闭即自动删除） | 设备内存分配、Pinned 内存池、DMA 上传或任何设备 SDK 调用（归 `engine/backends/`） |

---

## 2. 目录与文件布局

命名遵循去冗余原则（目录 `io/` 已表达上下文，不再重复 `file_` 前缀），小文件合并，不平铺碎片头：

```text
csrc/engine/io/
  CMakeLists.txt       # 独立静态目标，仅链接底层 memory 基础目标与平台文件 IO 库
  path.h / path.cpp    # UTF-8 互转（from_utf8 / to_utf8）与 Windows \\?\ 长路径规范化（native_path / canonical_native_path）
  reader.h / .cpp      # ReadSpan、ReadMode、ReadStats、RangeReader（同步/批量/合并/多文件）与 AsyncReader；Windows 配额回退恢复下沉为 reader.cpp 内部实现
  temp.h / temp.cpp    # 匿名独占临时文件（TempFile），用于 KV/前缀/中间落盘存储
```

---

## 3. 依赖白名单与黑名单

`engine/io/` 处于引擎最底层基础（单向依赖同为最底层的 `engine/memory/`）：

| 文件集合 | 允许 `#include` | 明确禁止（黑名单） |
| --- | --- | --- |
| **`io/*.h`** | C++ 标准库基础头、`io/` 内部头、`engine/error.h` | `engine/backends/*`（含 `backends/cpu/native/*`）、`engine/weights/*`、`engine/state/*`、`engine/models/*`、`engine/generation/*`、`engine/scheduler/*`、`engine/requests/*`、`nlohmann/json*.hpp`、`<fstream>`、设备 SDK 头 |
| **`io/*.cpp`** | 对应 `io/*.h`、`engine/memory/{parallel,host}.h`、`engine/error.h`、平台 OS 文件 IO API（POSIX `pread`/`io_submit`、Win32 `CreateFileW`/`ReadFile`） | `engine/backends/*`、`engine/weights/*`、`engine/state/*`、`engine/models/*`、`engine/generation/*`、`engine/scheduler/*`、`engine/requests/*`、`transport/`、`host/`、`nlohmann/json*.hpp` |

> **关键解耦约束**：`reader.cpp` 所需的宿主机并行工作池与并行内存拷贝统一消费 `engine/memory/parallel.h`，严禁反向依赖 `engine/backends/cpu/native/`。

---

## 4. 核心契约与生命周期

### 4.1 路径与跨平台编码（`path.h`）
- 全仓第一方 C++ 路径文本在边界处统一为 UTF-8，禁止使用 C++20 废弃的 `std::filesystem::u8path`，一律通过 `path.h` 辅助函数转换。
- Windows 侧所有缓存路径、分片路径与临时文件路径必须经 `native_path` / `canonical_native_path` 保持 `\\?\` 扩展长路径前缀，避免超过 `MAX_PATH` 或规范化后丢失前缀。

### 4.2 位置范围读取（`reader.h`）
- **句柄所有权与保留**：每个 `RangeReader` 独占其底层 OS 文件句柄；多文件联合调度接口 `RangeReader::read_many` 通过 `std::shared_ptr<const RangeReader>` 保留文件句柄寿命，确保读取期间底层文件不被提前关闭。
- **无共享游标锁**：所有普通位置读取均使用显式 `offset`（`pread` / `OVERLAPPED`），并发调用方之间不竞争共享文件位置指针。
- **对齐暂存池有界**：Direct IO 面对非扇区对齐范围时使用对齐临时存储，跨 reader 共享有界空闲池（单 arena 上限 8 MiB）；仅复用存储空间，不缓存文件内容，避免与 OS 页缓存或业务缓存产生双份一致性问题。
- **合并与分散读取**：`read_coalesced` 与 `AsyncReader::read` 合并相邻或重叠区间，在单次对齐读取后按调用方顺序分散写入目标缓冲区，减少重复磁盘 IO 与二次拷贝。
- **Windows 配额恢复**：仅在最小分块 Direct IO 立即遭遇 OS 配额拒绝时，退回到独立位置加锁的缓冲恢复句柄，并通过 `ReadStats` 显式上报，绝不静默切换全局读取模式。

### 4.3 匿名独占临时文件（`temp.h`）
- 仅负责创建、位置读写、截断与析构删除；目录选择、磁盘空间校验与容量上限完全由调用方（如 `state/session/`、`state/kv/qsa/`）决策。
- 最后一个所有权对象析构时必须保证底层文件释放与清理，进程异常退出后不依赖手动扫盘来维持正确性。

---

## 5. 并发与错误边界

1. **同步完成语义**：`read` / `read_contiguous` / `read_batch` / `read_coalesced` / `read_many` 返回时，所有写入 `ReadSpan::destination` 的字节对调用线程可见；任何子区间读取失败必须等待本批在途 OS 请求全部结束再抛出异常，严禁在后台 IO 仍写入目标内存时提前返回。
2. **显式失败**：路径不存在、越界读、短读（short read）或平台 IO 错误一律抛出带上下文（路径/偏移/长度/系统错误码）的异常，不用 `0` 字节填充掩盖截断。
3. **无全局状态污染**：读取模式（`Buffered` / `Direct`）在构造时固定于实例内；单文件读取失败不影响其他独立 `RangeReader` 实例。

---

## 6. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **IO1. 零上层与后端依赖** | `csrc/engine/io/` 对 `engine/backends/*`、`engine/weights/*`、`engine/state/*`、`engine/models/*`、`engine/generation/*`、`engine/scheduler/*`、`engine/requests/*` 的 `#include` 数 = `0` |
| **IO2. 头文件卫生** | `csrc/engine/io/*.h` 零 `nlohmann/json*.hpp`、零 `<fstream>`、零设备 SDK 头、单头 ≤ 300 行 |
| **IO3. 纯 CPU 独立编译与测试** | 无 GPU/后端构建模式下 `engine/io` 独立编译通过，覆盖 Direct/Buffered 对齐边界、重叠合并、多文件并发 `read_many`、短读报错与 `TempFile` 析构清理单测 |
