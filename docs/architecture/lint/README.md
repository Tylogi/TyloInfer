# 统一架构与静态检验系统架构（`lint/`）

本文档定义仓库根目录 `lint/` 的结构与职责。`lint/` 是 TyloInfer 跨 TypeScript 与 C++ 的**统一架构门禁与静态检验系统**，直接依托根工作区 Node/TypeScript 运行时执行，将 `docs/architecture/` 中的依赖矩阵、头文件卫生、运行环境隔离与构建约束转化为机器可判定规则。

---

## 1. 职责边界

| 拥有 | 不拥有 |
| --- | --- |
| TypeScript 模块分层与前后端运行环境隔离 ESLint 规则（`lint/ts/`） | 通用语法/类型检查器本身（由根目录 `tsconfig.json`、`eslint.config.mjs`、`.prettierrc.json` 配置） |
| C++ 目录依赖黑白名单、跨目录循环依赖检测、头文件传递泄漏检验、头文件卫生、CMake 拉取哈希校验与高扇出预算检查（`lint/cpp/`） | C++ 编译器前端语义分析与代码风格格式化（由 `clang-tidy` 与 `clang-format` 负责） |
| 面向所有架构规则的自动化单元测试（`*.test.mts`），确保规则本身可验证 | 业务代码构建、运行期功能测试与数值正确性测试 |

---

## 2. 目录与文件布局

```text
lint/
  ts/
    layers.ts            # ESLint 架构分层与运行环境隔离规则（覆盖 {app,lint}/**/*.{ts,tsx,mts,cts}）
    layers.test.mts      # TS 分层与隔离规则自测
  cpp/
    rules.ts             # C++ 架构规则单一声明表（目录依赖矩阵、头文件禁令、卫生阈值、扇出预算）
    includes.ts          # C++ #include 词法提取、路径规范化、文件图/目录图构建与 Tarjan SCC 环检测
    hygiene.ts           # 头文件行数/实现体检查、.inc 禁令、*_internal.h 归属检查与 CMake FetchContent 哈希校验
    fanout.ts            # 关键重头文件的 TU 传递传播统计与最短扩散路径定位
    check.ts             # C++ 架构检验 CLI 入口（结构化诊断输出与非零退出码）
    check.test.mts       # C++ 依赖、环路、传递泄漏、卫生与扇出规则自测
```

---

## 3. 依赖白名单与黑名单

| 目录 | 允许导入 | 明确禁止（黑名单） |
| --- | --- | --- |
| `lint/ts/` | Node 内置模块、`@typescript-eslint/utils`、ESLint/TS 类型 | `app/`、`packaging/`、`scripts/` 内任何业务代码 |
| `lint/cpp/` | Node 内置模块（`node:fs`、`node:path` 等） | `app/`、`packaging/`、`scripts/`、外部网络或编译期重依赖 |

---

## 4. TypeScript 静态检验体系（`lint/ts/`）

### 4.1 分层与运行环境隔离规则（`lint/ts/layers.ts`）

分层规则通过 TypeScript 符号和相对路径解析 `import`、`export ... from`、`import()` 与 `require()` 的目标。动态加载必须使用可静态核对依赖白名单的字符串字面量或无插值模板。

1. **产品分层矩阵**（与 [app/README.md](../app/README.md#22-精确目录依赖矩阵) 一致）：
   - `app/contracts/` 禁止导入任何其他业务/工程目录及 React / DOM / `node:*`。
   - `app/ui/` 仅允许导入 `app/contracts/`，禁止导入 `app/inference/`、`app/server/`、`app/plugins/`、`app/web/`、`app/desktop/`、`packaging/`、`scripts/`。
   - `app/inference/` 仅允许导入 `app/contracts/`，禁止导入 `app/ui/`、`app/server/`、`app/plugins/`、`app/web/`、`app/desktop/`、`packaging/`、`scripts/`。
   - `app/server/` 禁止导入 `app/ui/`、`app/plugins/`、`app/web/`、`app/desktop/`、`packaging/`。
   - `app/desktop/` 禁止导入 `app/ui/`、`app/plugins/`、`app/web/`、`packaging/`。
   - `app/web/` 仅允许导入 `app/contracts/` 与 `app/ui/`，禁止导入 `app/inference/`、`app/server/`、`app/plugins/`、`app/desktop/`、`packaging/`。
   - `app/plugins/host/` 仅允许导入 `app/contracts/` 与 `app/inference/`；`app/plugins/client/` 仅允许导入 `app/contracts/` 与 `app/ui/`；两者严禁互导。DSH 客户端禁止直接导入 `react-dom` 及其子路径和 `@radix-ui/*`，包括类型导入。
   - `packaging/` 与 `scripts/` 禁止反向被 `app/*` 导入。
2. **前后端运行环境隔离**：
   - 浏览器侧代码（`app/ui/`、`app/web/`、`app/plugins/client/`）禁止直接或传递导入 `node:*` 内置模块、Node 专属第三方包（如 `fastify`、`onnxruntime-node`）及 Node 专属目录（`app/inference/`、`app/server/`、`app/plugins/host/`）。
   - `app/contracts/` 同时禁止导入 `node:*`、`react`、`react-dom`、`electron` 及浏览器 DOM 全局对象。
3. **测试归属与依赖方向**：
   - 测试和夹具放在 `tests/`、`__tests__/`、`fixtures/`、`__fixtures__/`、`__mocks__/`、`app/web/e2e/` 下，或就近使用 `*.test.*`、`*.spec.*`、`*.fixture.*`、`*.fixtures.*` 命名。
   - 生产代码禁止导入测试用例和夹具。测试沿用所属业务层的依赖与运行环境约束，测试代码和夹具仅供本层测试导入。模块别名、类型导入和测试替身的模块路径遵守相同约束。
   - 浏览器单测使用 Vitest 和 Testing Library，纯契约单测使用 Vitest，Web E2E 使用 Playwright。浏览器层测试禁止导入 Node 内置模块。DSH 产物测试归属 `app/plugins/host/tests/` 和 `packaging/tests/dsh-*.test.*`，客户端 DOM 测试归属 `app/plugins/client/tests/`。
4. **Studio 内部分层**：`api/`、`stores/`、`platform/` 禁止导入 `app/` 或 `features/`。`web/api/` 禁止导入 `ui/`。Web、共享 UI 与 DSH 客户端仅允许 `web/platform/studio.ts` 与 `web/platform/studio.test.ts` 直接访问或通过 `vi.stubGlobal` 替换 `window.tyloinferStudio`。

### 4.2 协同质量门禁
根目录 `eslint.config.mjs`、`.prettierrc.json`、`tsconfig.json` 与 `lint/ts/` 共同组成 `make check ts`：
- 格式化校验（Prettier）
- 严格类型检查（`tsc --noEmit`，禁止 `any`、不安全成员访问/调用/返回、悬空 Promise，强制 `consistent-type-imports`）
- React Hooks / DOM 安全 / 可访问性检查与 `architecture/layers` 分层校验
- 源码与测试均启用 `@typescript-eslint/unbound-method`，`pnpm lint` 要求零警告，禁止 ESLint 行内覆盖（含 global、globals、exported）及 `@ts-ignore`、`@ts-expect-error`、`@ts-nocheck` 压制指令

---

## 5. C++ 依赖与架构检验体系（`lint/cpp/`）

C++ 缺乏语言级模块导入隔离，单靠 `clang-tidy` 无法阻止跨目录循环 `#include`、第三方头泄漏与高扇出扩散。`lint/cpp/` 在 `clang-tidy` 之前以秒级静态扫描执行以下 **5 组硬校验**。

### 5.1 词法提取与路径解析模型（`lint/cpp/includes.ts`）

- 扫描 `csrc/` 下全部 `.h`、`.hpp`、`.cuh`、`.inc`、`.c`、`.cc`、`.cpp`、`.cu`、`.m`、`.mm`。
- 跳过 `//` 行注释、`/* ... */` 块注释与字符串字面量，精确提取每条 `#include "..."` / `#include <...>` 及其文件路径与行号。
- 将每条 include 目标归入 4 类：
  1. **仓库内第一方路径**：依次按当前文件所在目录、`csrc/`、`csrc/engine/` 解析为仓库相对路径，并映射到所属模块节点（如 `engine/tensor`、`engine/requests/text`、`engine/weights`、`engine/backends/cuda`、`transport/protocol` 等）。
  2. **外部拉取库头**：`nlohmann/json.hpp`、`nlohmann/json_fwd.hpp`、`httplib.h`、`mlx/*` 等。
  3. **设备原生 SDK 头**：`cuda_runtime*.h`、`cublas*.h`、`cublasLt.h`、`cudnn*.h`、`hip/*.h`、`Metal/*`、`AVFoundation/*` 等。
  4. **受控标准库头**：`<fstream>` 以及极薄基础头黑名单中的重标准库头（如 `<memory>`、`<vector>`、`<string>`、`<ostream>`、`<functional>`）。

### 5.2 五组 C++ 架构规则（`lint/cpp/rules.ts`）

#### 规则组 C1：目录级依赖黑白名单（Direct Edge Matrix）
校验每条第一方 `#include` 边是否符合 [csrc/README.md](../csrc/README.md#2-目录级依赖黑白名单) 及各子目录文档的依赖矩阵，重点拦截：
- `engine/` 任何文件 → `transport/`、`host/`、`apps/`、`commands/`、`optimizations/`
- `engine/weights/` → `engine/backends/*`
- `engine/models/` → `engine/backends/*`
- `engine/tensor/`、`engine/memory/`、`engine/io/` → 任何上层引擎目录或 `backends/`
- `transport/` → `engine/requests/text/`、`engine/models/`、`engine/weights/`、`engine/backends/`
- `plugins/` → `engine/`、`transport/`、`host/` 或任何外部库/设备 SDK
- `optimizations/<pkg>/` → `engine/` 内部头、`host/`、`transport/`

#### 规则组 C2：跨模块循环依赖检测（Directory-Level SCC）
- 将全部第一方文件级 `#include` 边投影为**模块目录有向图**（按 `rules.ts` 定义的模块粒度划分节点）。
- 运行 Tarjan 强连通分量（SCC）算法：任何节点数 ≥ 2 的强连通分量（包括 2 跳直接双向环与 ≥ 3 跳间接环）均为错误。
- 诊断输出该 SCC 内的**最短环路径**及对应触发的 `file:line` 证据边（例如 `engine/weights/a.h:12 → engine/backends/cuda/b.h:8 → engine/weights/c.h:4`）。

#### 规则组 C3：头文件隔离与传递泄漏检验（Header Transitive Closure）
不仅检查直接 `#include`，还沿 `.h → .h` 子图计算传递闭包，确保重依赖与私有实现不会通过中间头文件隐式泄漏：

| 校验作用域 | 禁止直接或传递包含 |
| --- | --- |
| `csrc/engine/**/*.h`（不含 `engine/backends/<device>/` 私有实现头与 `engine/requests/text/` 私有头） | `nlohmann/json.hpp`、`nlohmann/json_fwd.hpp`、`<fstream>`、设备原生 SDK 头（`cuda_runtime*.h`/`cublas*.h`/`hip/*.h`）、`httplib.h` |
| `csrc/engine/requests/*.h`、`csrc/engine/requests/media/*.h` | `engine/requests/text/` 私有头（含 Jinja/PEG 解析器） |
| `csrc/transport/**/*.h` | `engine/engine.h`、`engine/requests/processor.h`、`nlohmann/json.hpp`、`httplib.h`、`engine/requests/text/` 私有头 |
| `csrc/engine/tensor/types.h` | 除 `<array>`、`<cstddef>`、`<cstdint>` 外的任何头文件 |
| `csrc/engine/tensor/tensor.h` | `encoding/*` 及任何非 `types.h` 的其他引擎模块头 |
| `csrc/plugins/**/*.h` | 除 C/C++ 基础标准库外的任何头文件 |
| 全仓除 `csrc/transport/src/http.cpp` 外的所有文件 | `httplib.h` |

#### 规则组 C4：头文件卫生与 CMake 拉取约束（`lint/cpp/hygiene.ts`）
- **行数上限**：`csrc/engine/` 下非模板头文件 ≤ 500 行；`engine/tensor/types.h` ≤ 150 行；`engine/tensor/tensor.h` ≤ 300 行。
- **`.inc` 约束**：禁止新增跨模型/跨目录复用的 `.inc` 代码片段与大表内联（仅允许 `rules.ts` 显式声明的受控纯码本常量）。
- **私有命名归属**：禁止 `*_internal.h` 出现在不属于其后端实现层的目录。
- **头文件治理（非 HIP）**：
  - **包含守卫**：非空 `.h`/`.hpp`/`.cuh` 必须以 `#pragma once` 或 `#ifndef`+`#define` 守卫开头（豁免 Metal shader 与受控多次包含模板片段）。
  - **禁止重复包含**：同一文件顶层禁止无条件重复 `#include` 同一头路径（豁免上游 `ggml/` 与无守卫多次实例化片段）。
  - **禁止孤儿头**：从所有编译单元与 CMake 引用出发做传递可达性检查，禁止未被任何源码或构建脚本引用的死头文件。
  - **防过碎拆分**：`csrc/engine/` 非公开入口头禁止仅被同名源文件自引用（`header is only included by its own source`），且禁止新增 ≤ 35 行的单消费者微头文件（`single-consumer micro-header`）。
- **CMake 外部依赖约束**：扫描 `csrc/**/CMakeLists.txt` 与 `csrc/cmake/*.cmake`：
  - `FetchContent_Declare` 只允许出现在 `csrc/cmake/` 下；
  - 每个 `FetchContent_Declare` 必须同时具备固定归档 `URL` 与 `URL_HASH SHA256=...`；
  - 同一外部库禁止多版本重复声明。

#### 规则组 C5：高扇出预算与传播路径追踪（`lint/cpp/fanout.ts`）
- 从每个编译单元（`.cpp` / `.cu` / `.mm`；当构建目录存在 `compile_commands.json` 时按真实配置目标集合过滤，否则按全仓静态扫描）计算关键头文件的传递扇出 TU 数。
- 硬预算：
  - Jinja/PEG 模板运行时头（`jinja/runtime.h` 等）：≤ **20 TU**
  - `nlohmann/json.hpp`：≤ **45 TU**
  - 后端具体量化格式头（如 `fp8_blob.h`）：≤ **30 TU**
- 超出预算时按传播宽度排序，输出前 N 条**最短扩散链**（`unit.cpp → intermediate.h → target.h`），直接指向导致扩散的桥接头文件。

---

## 6. 执行契约、诊断格式与零绕过原则

1. **统一入口与快速失败**：
   - `make check` 串联执行 `make check ts` 与 `make check cpp`。
   - `make check cpp` 执行顺序：`clang-format` 校验 → **`lint/cpp` 架构与依赖检验（毫秒–秒级快速失败）** → `clang-tidy` 深度静态分析。
   - `pnpm test:lint` 运行 `lint/ts/*.test.mts` 与 `lint/cpp/*.test.mts`，检验规则引擎自身的正确性。
2. **确定性诊断格式**：每条违规输出固定结构 `[RULE_ID] <file>:<line> <violation summary>`，并在存在间接传递或环路时附带最短路径链；存在任何错误时进程返回非零退出码。
3. **零内联绕过**：禁止使用行内注释（如 `// lint-disable`、`// nolint-dep`）绕过 C1–C5 与 TS 分层规则；合法边界调整必须先修订对应 `docs/architecture/` 文档，再同步更新 `lint/` 规则表与测试用例。
