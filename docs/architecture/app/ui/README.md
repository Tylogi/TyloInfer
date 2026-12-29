# 浏览器共享 UI 库架构（`app/ui/`）

本文档定义 `app/ui/` 的职责边界、目录结构、设计系统隔离规则与传输无关的组件注入契约。`app/ui/` 专供 **`app/web/`（Studio）** 与 **`app/plugins/client/`（Agent）** 复用，消除两套产品前端的重复原语与重复管理页面。

---

## 1. 职责边界

| 拥有 | 不拥有 |
| --- | --- |
| 跨产品品牌静态资源与视觉设计令牌（`assets/`、`styles/`） | Studio 专属页面壳样式、DSH 宿主外壳样式覆盖（分别归 `app/web/styles/` 与 `app/plugins/client/`） |
| 统一基础交互原语：`Dialog`、`Switch`、`Toast`、`Tooltip`、`CompactSelect`、`ListToolbar`、`ModelVendorMark`、通用展示原语（`primitives/`） | 产品级全局状态 Store（如 Zustand store）、全局路由（`react-router`） |
| 传输无关的共享业务面板与纯展示子组件：`analysis/`、`models/`、`runtime/`、`connections/`、`jobs/`（`features/`） | HTTP/SSE/WS 请求实现（归 `app/web/api/`）与 DSH RPC 请求实现（归 `app/plugins/client/`） |
| 组件级无障碍（a11y）、键盘交互与响应式布局行为 | 任何 Node.js 模块、Electron API 或本地文件系统访问 |

---

## 2. 目录与文件布局

```text
app/ui/
  assets/
    tylogi-ai-lab-mark.svg   # 品牌矢量标识
  styles/
    tokens.css               # 颜色、间距、字号、圆角、层级等设计令牌
    base.css                 # 基础排版与数字等宽约定
    components.css           # 共享原语与通用容器样式
    dialogs.css / lists.css / selects.css / responsive.css
  primitives/
    Dialog.tsx               # Studio 弹窗原语（基于 Radix）
    ConfirmationDialog.tsx   # 共享确认表单，使用展示上下文提供的弹窗与焦点管理
    Switch.tsx               # 统一开关原语
    Toast.tsx                # 统一提示项与列表原语
    Tooltip.tsx              # 统一悬浮提示原语
    CompactSelect.tsx        # 紧凑下拉选择原语
    ListToolbar.tsx          # 列表搜索/筛选工具栏
    ModelVendorMark.tsx      # 模型厂商标识
    display.tsx              # 徽章、键值行、空态、加载态等基础展示原语
  features/
    analysis/                # 模型结构图、精度分布图、层投影与张量详情面板
    models/                  # 模型库概览、本地权重、加载上下文/KV 规划、内存压力、下载队列、仓库浏览与删除确认面板
    runtime/                 # 资源监控、内存层级、专家热力图、useServingFeed、PrefixCacheInventoryPanel、useLogFeed、requestRecords、LogConsole 容器、工具栏、分类列表与详情视图
    connections/             # 别名映射、推理策略、KV 量化、QSA 卸载、内存预算、远端节点、优化包与鉴权监听控件
    jobs/                    # 后台任务进度展示辅助
```

---

## 3. 依赖白名单与黑名单

| 允许导入 | 明确禁止（黑名单） |
| --- | --- |
| `app/contracts/`、`react`、`react-dom`、`@radix-ui/*`、`@phosphor-icons/react` 及浏览器安全渲染库 | `app/inference/`、`app/server/`、`app/plugins/`、`app/web/`、`app/desktop/`、`packaging/`、`scripts/`、`node:*`、`react-router`、`zustand`、全局 `fetch` 业务封装 |

---

## 4. 核心设计契约与不变量

### 4.1 依赖倒置：UI 面板与传输层解耦
- `app/ui/features/` 中的业务视图组件**只接受 props（数据快照 + `app/contracts/services.ts` 定义的动作回调或服务接口）**。
- `app/web/` 将 HTTP 客户端适配为服务接口传入；`app/plugins/client/` 将 DSH RPC 客户端（含 `outcome-unknown` 写阻塞状态）适配为同一套服务接口传入。
- 业务视图内部禁止直接调用 `fetch()`、读取 `window.location` 拼 API 路径，或判断当前宿主是 Studio 还是 DSH。

### 4.2 样式作用域隔离（兼顾独立应用与宿主嵌入）
- `app/ui/styles/` 所有样式规则必须通过统一令牌变量与命名空间前缀/作用域容器生效，**禁止污染全局 HTML 元素默认样式**（防止嵌入 DSH 浏览器宿主时破坏宿主导航、对话与设置页样式）。
- 主题亮/暗切换仅消费 CSS 自定义属性（`tokens.css`），由外层宿主（Studio 或 DSH）提供主题根类。

### 4.3 单一原语源（消除重复封装）
- `Dialog`、`Switch`、`Toast`、`Tooltip`、`CompactSelect`、`ListToolbar` 全部由 `app/ui/primitives/` 唯一提供；`app/web/` 与 `app/plugins/client/` 直接消费，不得在各自目录重新维护第二套同名原语。
- 表单选项（如 KV 精度列表、QSA 模式、placement 选项）必须直接读取 `app/contracts/rules/kv.ts` 驱动渲染与禁用态，不在组件内写死分支条件。

### 4.4 React 宿主版本一致性
- `app/ui/` 不绑定私有 React 运行时副本；由 `app/web/`（Vite 打包）与 `app/plugins/client/`（复用 DSH 宿主提供的 React 实例）共享根 `package.json` 声明的同一 React 主版本。

---

## 5. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **UI1. 边界与运行环境门禁** | `lint/ts/layers.ts` 校验 `app/ui/` 仅依赖 `app/contracts/`，零 `app/web/`、`app/plugins/`、`app/inference/`、`app/server/`、`node:*` 导入 |
| **UI2. React 与无障碍门禁** | ESLint `react-hooks`、`react-dom`（禁 `dangerouslySetInnerHTML`、禁缺 `type` 按钮）、`jsx-a11y-x` 全量零错误 |
| **UI3. 双宿主打包验证** | Studio（`pnpm build:studio`）与 Plugin Client（`pnpm build:plugins`）均能在不引入任何 Node polyfill 的前提下零警告构建通过 |
| **UI4. 组件单测** | `primitives/` 与 `features/` 关键面板在 jsdom + Testing Library 下测试通过（仅依赖 mock `contracts` 服务接口） |
