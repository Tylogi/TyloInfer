# Agent 安装与维护

[桌面 Agent 安装包](build.md#agent)自带 DSH Host、TyloInfer 插件、原生 engine 和模型适配程序。插件直接管理模型和调用 engine，不启动 TyloInfer Server。

[构建插件](#构建插件) · [启动 Host](#使用) · [DS Bot](#在-ds-bot-中使用) · [模型与输出预算](#模型登记和输出预算) · [升级与回退](#升级与回退)

本文其余步骤适用于直接使用官方 `dsh` CLI 的部署。profile 的创建、bundle 安装和 patch 叠加由官方 CLI 完成。

## 启动方式

使用 CLI 时，通过 `TYLOINFER_RUNTIME` 指定原生 engine，通过 `TYLOINFER_MODEL_ADAPTER` 指定构建好的模型适配程序。engine 使用 stdio 通信；`dsh --port` 只设置 DSH 网页端口。[Agent 架构](../architecture/agent.md#host)

## 构建插件

从仓库根目录安装依赖并构建 DSH 插件。

```sh
pnpm --dir app install --frozen-lockfile
pnpm --dir app build:plugins
```

DSH 产物位于 `app/plugins/dist/dsh/`。DS Bot 使用 `pnpm --dir app build:dsbot`，产物位于 `app/plugins/dist/dsbot/`。两个构建都会生成包含 Host 和 Client 入口的清单。

运行 `pnpm --dir app test:plugins` 可以构建并测试 DSH 插件。Studio、插件测试和插件清单使用应用清单里的 React 版本。DSH `0.2.3-alpha.3` 的官方前端提供 React `19.3.1`。[应用清单](../../app/package.json) · [Agent 架构](../architecture/agent.md)

## 安装布局与版本

插件包名为 `@tyloinfer/dsh-plugin`。`lib/host/index.js` 和 `lib/client.js` 分别是 Host 和 Client 的入口。用 `DSH_HOME` 指定私有 profile、缓存和临时目录。

启动前必须核对三项。官方 CLI 不做这些核对，会照常启动并给出难定位的失败（Web 空白或 bundle 未加载）：

1. `@deepseek-ai/dsh`、`@deepseek-ai/dsh-base`、`@deepseek-ai/dsh-web-app` 三个包版本完全一致：`(cd app && pnpm list --depth=0)`。
2. `app/plugins/dist/dsh/package.json` 的 `engines.dsh` 等于 CLI 版本：`./app/node_modules/.bin/dsh --version`。当前插件只声明已验证的 DSH `0.2.3-alpha.3`；模拟未来版本元数据只验证声明机制，不能当作真实新发行版的兼容证据。
3. `app/plugins/dist/dsh/lib/client.js` 已构建。缺失时不得从另一安装补读产物。

上游版本由 `app/package.json` 固定到官方 `0.2.3-alpha.3` 发布包，官方源码不随本仓库分发，无本地 Core 补丁；运行包仍来自官方发布产物，未验证从源码逐位重现二进制。

## 使用

构建插件后，从仓库根目录运行以下命令。按部署需要设置私有目录。

```sh
export DSH_HOME=$PWD/.tyloinfer/agent/home
export TYLOINFER_DATA_DIR=$PWD/.tyloinfer/agent/models
export TYLOINFER_RUNTIME=/absolute/path/to/mfq-decode-metal
export TYLOINFER_MODEL_ADAPTER=/absolute/path/to/model-adapter
./app/node_modules/.bin/dsh --profile tyloinfer-web --from-default-profile web --dump-config
./app/node_modules/.bin/dsh plugin --profile tyloinfer-web add file:$PWD/app/plugins/dist/dsh
./app/node_modules/.bin/dsh --profile tyloinfer-web --host 127.0.0.1 --port 8092
```

`--from-default-profile web` 只在需要新建 profile 时使用，它用官方 Web 模板替换同名 profile。`--dump-config` 只打印组合出来的 profile 树，不挂载、不写用户设置。`dsh plugin` 把其余参数原样转给 profile 目录里的 pnpm，上面一行把本仓库 `app/plugins/dist/dsh/` 作为 `file:` 依赖装入 profile；这一步需要网络和 pnpm。上面的命令形式来自 `dsh --help` 与 `dsh plugin --help`；本次文档改动没有执行过这一步安装。

已有独立官方安装时，把 `./app/node_modules/.bin/dsh` 换成该安装的 CLI 路径即可，`DSH_HOME` 仍决定 profile 落在哪里。不要复用你已有的 DS Bot profile 目录。

bundle 在 DSH 中注册 `tyloinfer-engine`。模型加载后可在对话的模型选择器中使用。它不需要 `llm-pi-ai` 的 `baseURL` 配置。Windows 的 engine 为 `mfq-runtime.exe`；macOS 为 `mfq-decode-metal`。模型适配程序及平台动态库由[桌面构建](build.md#agent)生成，桌面 Agent 会自动设置这些路径。

模型目录由 `TYLOINFER_DATA_DIR` 指定，CLI 默认值为 `~/.tyloinfer-ts`。桌面 Agent 沿用 Studio 的模型目录；两者不能同时打开同一个目录。切换前关闭另一个应用。现有目录中的模型、配置和下载记录会保留。

私有 profile、缓存与临时文件都落在 `DSH_HOME` 下。Web 首次连接的认证入口由官方 Web 输出提供，不得作为公开链接、日志或发布资源传播。

Host 插件的 `connectionFile` 是可选项。只有在 profile 或叠加层里显式给出 `tyloinfer-host` 的 `connectionFile`，Host 才把私有认证入口写到该路径；未给出时不写任何连接文件。检查兼容性与保留私有状态的方法见[升级说明](#升级与回退)。

## 在 DS Bot 中使用

使用同一套 Client 构建依赖，从仓库根目录生成 DS Bot 安装包，再将产物安装到现有的 DS Bot profile。将 `my-dsbot` 换成该 profile 的名称。

```sh
pnpm --dir app build:dsbot
dsh plugin --profile my-dsbot add "file:$PWD/app/plugins/dist/dsbot"
```

DS Bot 的侧栏会显示「推理引擎」入口。启动 DS Bot 前同样设置 engine、模型适配程序和数据目录。插件注册 `tyloinfer-engine`，保留 DS Bot 原有的默认模型选择。

## 模型登记和输出预算

Agent 和 DS Bot 通过公共模型代码读取模型列表。先在推理引擎页面登记并加载模型，再从对话的模型选择器中选用。模型加载页设置上下文大小；对话请求中的 `maxTokens` 和 `temperature` 直接交给 engine。

`tyloinfer-engine` 使用模型自身的加载配置。已有 profile 需要在模型选择器中选择 `tyloinfer-engine`；插件不读取或迁移旧 Server 提供方配置。

## 升级与回退

TyloInfer推理核心、完整官方DSH运行包、外部产品插件是三个独立更新单元。升级动作全部由官方 `dsh` CLI 和 npm/pnpm 完成：插件升级不搬移模型文件或会话数据。独立Studio继续使用自己的构建与设置，不因DSH升级而要求构建Agent Client。

### 更新前的只读预检

从项目根目录执行；下面的路径是使用者选择的安装与私有状态位置。预检只用只读入口：

```sh
DSH_HOME=<private-state>/home ./app/node_modules/.bin/dsh --version
DSH_HOME=<private-state>/home ./app/node_modules/.bin/dsh --profile tyloinfer-web --dump-config
(cd app && pnpm list --depth=0)
```

用这些输出核对 CLI、base 和 Web 的版本，再按上面的检查项确认 `engines.dsh` 和产物入口。官方 CLI 仍会启动版本不符或缺少 Client 产物的安装。核对失败时停止升级。缺少客户端产物时重新构建。[版本与产物检查](#安装布局与版本)


### 状态与回退

- 替换运行包前先停止对应Host；不得把活动服务的普通目录复制冒充一致的恢复快照。当前工具没有自动停止、快照或恢复入口。
- 私有状态独立于安装目录（`DSH_HOME`）。需要备份时应保留完整的原生会话、设置、凭据、媒体和工作区状态；仅保留浏览器连接文件不能恢复会话或授权。
- 升级前先复制一份私有状态，在副本上演练新运行包与新插件安装。核对不一致时回到原运行包与原插件安装；不需要为一次核对失败重建profile或清空用户设置。
- profile 已绑定某个插件安装、而你想改用另一个安装时，不要删掉旧链接来强行通过：先在私有副本里演练。跨插件安装的原子改绑／回退仍未实现。
- 真正的新发行版运行过后，是否能读回旧版本、是否需要恢复备份，必须由该发行版的数据兼容证据决定。升级前应在隔离状态副本中检查会话、设置和凭据能否恢复。
