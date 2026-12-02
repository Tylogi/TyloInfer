# Agent 安装与维护

[桌面 Agent 安装包](build.md#agent)自带 DSH Host、TyloInfer 插件和推理核心。使用本地地址时，Agent 会连接已运行的兼容推理核心，或自行启动包内的核心。

[构建插件](#构建插件) · [启动 Host](#使用) · [DS Bot](#在-ds-bot-中使用) · [模型与输出预算](#模型登记和输出预算) · [升级与回退](#升级与回退)

本文其余步骤适用于直接使用官方 `dsh` CLI 的部署。使用 CLI 时，TyloInfer 推理服务与 DSH Host 分别启动，profile 的创建、bundle 安装和 patch 叠加由官方 CLI 完成。

## 启动方式

使用 CLI 时，先启动 TypeScript Server。DSH Host 与推理核心使用不同端口，Host 端口由 `dsh --port` 选择。[启动 TypeScript Server](server.md) · [Agent Host 架构](../architecture/agent.md#host)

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
./app/node_modules/.bin/dsh --profile tyloinfer-web --from-default-profile web --dump-config
./app/node_modules/.bin/dsh plugin --profile tyloinfer-web add file:$PWD/app/plugins/dist/dsh
./app/node_modules/.bin/dsh --profile tyloinfer-web --host 127.0.0.1 --port 8092
```

`--from-default-profile web` 只在需要新建 profile 时使用，它用官方 Web 模板替换同名 profile。`--dump-config` 只打印组合出来的 profile 树，不挂载、不写用户设置。`dsh plugin` 把其余参数原样转给 profile 目录里的 pnpm，上面一行把本仓库 `app/plugins/dist/dsh/` 作为 `file:` 依赖装入 profile；这一步需要网络和 pnpm。上面的命令形式来自 `dsh --help` 与 `dsh plugin --help`；本次文档改动没有执行过这一步安装。

已有独立官方安装时，把 `./app/node_modules/.bin/dsh` 换成该安装的 CLI 路径即可，`DSH_HOME` 仍决定 profile 落在哪里。不要复用你已有的 DS Bot profile 目录。

Provider 配置只有一处：bundle 自带的 `app/plugins/cordis.patch.yml`。它声明 `tyloinfer` provider 的 `baseURL`（默认 `http://127.0.0.1:8090/v1`）与 `tyloinfer-host` 挂载。不存在第二层由脚本写入的 profile patch。要改核心端点或增加 Host 选项，在自己的 profile 或 `--patch <path>` 叠加层里覆盖。

上面的示例让 Agent 监听回环地址的 8092 端口。插件自带的 provider 地址使用 8090 端口。如果 TypeScript Server 以默认参数启动，请将 provider 的 `baseURL` 改为 `http://127.0.0.1:11435/v1`。OpenAI 和 Anthropic 接口共用 Server 的监听端口。

私有 profile、缓存与临时文件都落在 `DSH_HOME` 下。Web 首次连接的认证入口由官方 Web 输出提供，不得作为公开链接、日志或发布资源传播。

Host 插件的 `connectionFile` 是可选项。只有在 profile 或叠加层里显式给出 `tyloinfer-host` 的 `connectionFile`，Host 才把私有认证入口写到该路径；未给出时不写任何连接文件。检查兼容性与保留私有状态的方法见[升级说明](#升级与回退)。

## 在 DS Bot 中使用

使用同一套 Client 构建依赖，从仓库根目录生成 DS Bot 安装包，再将产物安装到现有的 DS Bot profile。将 `my-dsbot` 换成该 profile 的名称。

```sh
pnpm --dir app build:dsbot
dsh plugin --profile my-dsbot add "file:$PWD/app/plugins/dist/dsbot"
```

DS Bot 的侧栏会显示「推理引擎」入口。TyloInfer 提供方默认连接 `http://127.0.0.1:8090/v1`，可以在模型设置里修改。Web 对话已分别在独立 Agent 和 DS Bot `0.3.8` 中验证，使用的 DSH 版本均为 `0.2.2-rc.2`。

## 模型登记和输出预算

Agent 和 DS Bot 启动时会查询 TyloInfer，并定期同步已加载的模型。若有服务端别名，提供方使用别名作为模型 ID。同步保留相同 ID 的已有配置，新 ID 的初始记录只有 `id`。加载权重仍由推理引擎页面的加载操作或 Core API 发起。

直接调用 TypeScript Server 的 `/v1/chat/completions` 时，可以用 `max_completion_tokens` 或 `max_tokens` 指定输出上限。原生引擎按实际分词后的剩余上下文限制输出。

在 DSH 的模型设置或 profile 中，按模型加载时的上下文大小填写 `contextWindow`，再设置 `maxTokens`。下面的例子使用 32K 上下文和 4096 token 的单次输出预算。将 `MODEL_ID` 换成 TyloInfer 提供方登记的 ID。

```yaml
- id: llm-pi-ai
  config:
    providers:
      tyloinfer:
        models:
          - id: MODEL_ID
            contextWindow: 32768
            maxTokens: 4096
```

## 升级与回退

TyloInfer推理核心、完整官方DSH运行包、外部产品插件是三个独立更新单元。升级动作全部由官方 `dsh` CLI 和 npm/pnpm 完成：本仓库不下载、不安装、不重写Core，也不自动迁移用户数据。独立Studio继续使用自己的构建与设置，不因DSH升级而要求构建Agent Client。

### 更新前的只读预检

从项目根目录执行；下面的路径是使用者选择的安装与私有状态位置。预检只用只读入口：

```sh
DSH_HOME=<private-state>/home ./app/node_modules/.bin/dsh --version
DSH_HOME=<private-state>/home ./app/node_modules/.bin/dsh --profile tyloinfer-web --dump-config
(cd app && pnpm list --depth=0)
```

用这些输出核对 CLI、base 和 Web 的版本，再按上面的检查项确认 `engines.dsh` 和产物入口。官方 CLI 仍会启动版本不符或缺少 Client 产物的安装。核对失败时停止升级。缺少客户端产物时重新构建。[版本与产物检查](#安装布局与版本)

旧双包布局（`@tyloinfer/dsh-host`＋`@tyloinfer/dsh-studio`）的 Agent profile 不会自动迁移；当前产品是一个 bundle `@tyloinfer/dsh-plugin`。要保留旧 profile，可继续用旧版 checkout，或为新布局另建一个 profile 与私有状态目录。

### 状态与回退

- 替换运行包前先停止对应Host；不得把活动服务的普通目录复制冒充一致的恢复快照。当前工具没有自动停止、快照或恢复入口。
- 私有状态独立于安装目录（`DSH_HOME`）。需要备份时应保留完整的原生会话、设置、凭据、媒体和工作区状态；仅保留浏览器连接文件不能恢复会话或授权。
- 升级前先复制一份私有状态，在副本上演练新运行包与新插件安装。核对不一致时回到原运行包与原插件安装；不需要为一次核对失败重建profile或清空用户设置。
- profile 已绑定某个插件安装、而你想改用另一个安装时，不要删掉旧链接来强行通过：先在私有副本里演练。跨插件安装的原子改绑／回退仍未实现。
- 真正的新发行版运行过后，是否能读回旧版本、是否需要恢复备份，必须由该发行版的数据兼容证据决定。升级前应在隔离状态副本中检查会话、设置和凭据能否恢复。
