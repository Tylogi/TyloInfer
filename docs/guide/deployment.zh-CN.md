# 服务部署与性能设置

以下以 **Windows / Linux、单张 NVIDIA GPU、MFQ 权重**为例，推荐配置针对
Qwen3.8-Flash-Next 等需要 RAM 流式专家的模型。完整参数见 [TS Server](server.md)。

## 1. 构建当前版本

准备 Git、Node.js、pnpm、CMake 3.26+、CUDA Toolkit 和 C++ 编译器。Windows 使用安装了
“使用 C++ 的桌面开发”的 Visual Studio 2022，并在 **x64 Native Tools** 终端执行；
Linux 使用 GCC / Clang。详细要求见[构建说明](build.md#backend-requirements)。

```shell
git clone https://github.com/Tylogi/TyloInfer.git MFQ
cd MFQ
cmake -S csrc -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTYLOINFER_BUILD_CUDA_ENGINE=ON
cmake --build build --target tyloi-host --parallel 8
pnpm --dir app install --frozen-lockfile
pnpm --dir app build:server
```

原生 CUDA 推理无需安装 PyTorch。**更新源码后重新执行构建命令**；已有的托管二进制
会被 `serve` 直接使用，单独 `git pull` 不会更新它。编译是增量的。

## 2. 启动 API 服务

Linux：

```shell
node app/dist/server/main.js --runtime ./build/tyloi-host --models /models --max-models 1 --port 8090
```

Windows PowerShell：

```powershell
node app/dist/server/main.js --runtime ./build/tyloi-host.exe --models ./Models --max-models 1 --port 8090
```

指定模型目录后通过管理 API 加载模型。分片模型保留全部配套分片和共享表文件。需要网页界面时构建 Studio 并传入 `--web app/web/dist`。

客户端填写 OpenAI Base URL：`http://127.0.0.1:8090/v1`。
使用 `GET /v1/models` 返回的 `id` 作为模型名，分片序号不属于模型名。

默认只接受本机连接。在「服务 → 常用」中先启用 API Key 鉴权，再打开端口旁的「允许其他设备访问」。手动重启服务后，服务会监听所有 IPv4 网卡（`0.0.0.0`）。关闭开关并重启后恢复为 `127.0.0.1`。保存地址或端口时不会试绑，端口占用等问题会在启动时报告。

命令行也可以设置 `TYLOINFER_TOKEN` 并加上 `--host 0.0.0.0`。显式传入的 `--host` 和 `--port` 优先于页面设置。客户端使用服务器实际 IP 和对应 API Key。

```powershell
$env:TYLOINFER_TOKEN = 'replace-with-your-secret'
```

Linux 用 `export TYLOINFER_TOKEN='replace-with-your-secret'`。

## 3. 影响速度的几个设置

| 设置 | 当前默认行为 | 建议 |
| --- | --- | --- |
| 上下文 `--context-size` | `0`：采用已保存的模型策略，或模型声明的上下文上限；并非固定 32K | 从 `32768` 开始，按实际需求增大。过大的 KV 预算会减少专家缓存、增加 RAM 压力 |
| PP 分块 `--prefill-chunk-size` | 默认 `auto`；CUDA 按待处理输入和当前工作区预算选择，最大 `8192` | 通常省略。需要限制峰值时可设 `4096` 等较小上限；预算不足时仍会缩小 |
| GPU 专家缓存 `--moe-gpu-cache-gb` | 在受支持路径上按显存和模型自动规划 | 通常省略。`0` 表示专家全部常驻，并非关闭专家缓存；不要直接填显卡总容量 |
| 专家 RAM / SSD | CUDA TQ 专家优先进入显存，其余进入有界 RAM 缓存；两级都放不下的专家从 SSD 读取 | 通常保留自动预算。GPU / RAM 不长期保存同一专家的重复副本；SSD 模式优先使用本机 NVMe |
| KV | CUDA 默认预分配，KV 量化和 SSD KV 默认关闭 | 保持默认作为起点；需要长上下文时再配置[KV 内存策略](../runtime/cuda-kv-memory.md) |
| 并发 | CUDA 每个模型默认 1 个请求 | 有并发需求再加 `--max-requests-per-runtime 2`；更多并发会增加 KV 和工作区需求 |
| CUDA 确定性模式 | 默认关闭 | 在 Studio 的“驻留与设备”中开启，或在原生引擎启动时加 `--deterministic`，重新加载模型后生效 |
| 前缀缓存 | 默认开启 | 多轮对话保留它；SSD 前缀缓存与 SSD KV 是不同功能 |

需要复现贪心输出时，设置 `temperature=0`，保持模型、输入、GPU、KV 配置、批次和 MTP 深度相同。
确定性模式让 GPU 计算从 RAM 调入的专家，固定 GGUF 投影调度和 MTP 草稿深度，可能降低速度。
权重仍可存放在 RAM 中，KV 策略和采样参数保持原样。也可在加载模型时传入 `deterministic: true`，
或在启动前设置 `TYLOINFER_DETERMINISTIC=1`。切换 MTP 深度或改变并发组合仍可能改变输出。

Auto 会保留专家传输缓冲区，并在支持的整层路径中临时借用可归还的专家缓存。
8192 是单次计算块的上限，**不要求整段长输入一次放进显存**。Flash-Next 可以在内部按层
处理一个逻辑段，因此日志里的逻辑段长度可能更大。普通 decode 和 MTP 使用同一分块选择。

CUDA TQ 缓存将显存淘汰的专家优先移入 RAM；RAM 预算或物理内存不足时才丢弃缓存，
后续按需从 SSD 重读。RAM 预加载保留工作区和系统余量，不再固定空出一半可用内存。
TQ prefill 根据实际工作区请求回收专家缓存。CUDA 主机向加载规划器提供两档默认显存预留值。
打包 KV 和原始 QSA 预留 4 GiB，编码 QSA 和普通模型的工作区按至少 1 GiB 估算。
可用 `TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB` 覆盖这两个默认值。实际计算需要更多空间时，规划器按较大值估算。
直接设为 0 虽可提高加载时的权重驻留量，但可能增加后续换入换出和分配器碎片。
`TYLOINFER_MOE_HOST_CACHE_BYTES` 和 `TYLOINFER_MOE_HOST_PHYSICAL_BYTES` 的旧手工限制
可能阻止剩余专家进入 RAM；通常省略它们。不要用 `--moe-gpu-cache-gb 0` 表示
“显存 + 内存放全”：这个值要求专家全部进入显存。

以上 CLI 参数应用于 `--model` 的启动加载。如果先启动空服务、稍后通过 API 加载模型，
也要在加载请求中填写上下文；分块可省略，默认 Auto，例如保存为 `load.json`：

```json
{"model":"MODEL_ID","context_size":32768,"prefill_chunk_size":"auto"}
```

```shell
curl -H "Content-Type: application/json" --data-binary "@load.json" http://127.0.0.1:8090/api/v1/models/load
```

PowerShell 使用 `curl.exe`。加载返回 `202` 和操作 ID，通过
`GET /api/v1/runtime/instances` 查看模型是否进入 `ready`。

## 4. 快路径是否需要手工开启？

**通过 TS Server 加载受支持的 CUDA MoE 模型时，大部分已自动配置。**
服务会选择专家缓存、RAM 锁页、两阶段 FFN、传输复用、整层 prefill 和异步上传；
CUDA Graph、主要融合算子默认开启。通常不需要复制一长串环境变量。

直接执行 `tyloi-host` 会跳过 TS Server 的缓存和内存规划。部署时通过 `--runtime` 指定同版本的 Host。

旧的实验环境变量会覆盖服务默认配置。速度异常时，检查启动环境中是否遗留
`TYLOINFER_MOE_PREFILL_LAYER=0`、`TYLOINFER_MOE_PIPELINE=0`、`TYLOINFER_RUNTIME_CUDA_GRAPH=0`、
`TYLOINFER_MOE_RAM_PIN_GIB=0` 或各种 `TYLOINFER_DISABLE_*`，以及是否仍开启 `TYLOINFER_TRACE_*` /
`TYLOINFER_PROFILE_*`。只移除自己设置过的覆盖值，不要批量清空全部 `TYLOINFER_*`。

## 5. 检查服务和速度

```shell
curl http://127.0.0.1:8090/health
curl http://127.0.0.1:8090/v1/models
```

把实际模型 ID 填进下面的 `request.json`：

```json
{
  "model": "MODEL_ID",
  "messages": [{"role": "user", "content": "介绍一下月食形成的原因。"}],
  "max_tokens": 256,
  "temperature": 0.7,
  "enable_mtp": true,
  "mtp_max_draft_tokens": 3,
  "stream": false
}
```

```shell
curl -H "Content-Type: application/json" --data-binary "@request.json" http://127.0.0.1:8090/v1/chat/completions
```

响应中的 `mfq_metrics` 提供 `prefill_tps`、`decode_tps`、`ttft_ms`、`mtp_used` 和
`mtp_acceptance_rate`。流式请求加 `"stream_options":{"include_usage":true}`，在末尾获取指标。
MTP 在有对应权重的模型上默认允许使用，会自适应决定是否采用；示例把深度上限明确设为 3。
测试普通 decode 时设 `"enable_mtp":false`。

上面的短请求用于确认服务可用。比较 PP 时使用 **4K / 8K 的真实输入**，保持模型、上下文、
分块和 MTP 设置相同；记录前缀命中情况，分别看首轮和热轮。前缀复用减少了实际 PP 工作量，
不能与完整重算混为一项。PP 看 `prefill_tps`，首 token 等待看 `ttft_ms`，生成看 `decode_tps`。
PP 包含请求内的准备、计算和必要传输；恢复专家缓存及收尾仍计入 TTFT。
decode 不包含首 token 出来前的等待。

## 6. PP 明显偏慢时

按这个顺序检查：

1. **是否使用当前源码的 Release 运行时**，启动日志会打印选中的二进制路径。
2. **实际上下文和分块**是否为预期值，尤其是空服务后续加载时是否仍用了默认参数。
3. **专家是否转入 SSD 模式**：CUDA TQ 路径查看 `/api/v1/runtime/status` 中的
   `ssd_expert_payload_bytes`，为 `0` 表示当前所有专家均由 GPU / RAM 缓存覆盖；
   请求前后比较 `ssd_expert_bytes_read`，判断推理是否重读专家。预加载本身也计入累计读取量。
   旧专家路径使用 `moe_ssd_experts_ready` / `moe_residency_ready` 日志，
   `disk_reads_sealed=1` 表示该路径已封存专家读取。PLE 等独立流式表仍可读 SSD。
4. **显存 / RAM 是否紧张**：过大的上下文、固定专家缓存、额外模型和其他进程都会占用预算。
   `runtime_prefill_plan` 显示 Auto 实际选择的计算块和传输预算；
   `runtime_prefill_chunk_budget` 表示借用专家缓存后仍需进一步缩小；先查看资源占用。
5. **是否有旧的关闭快路径或 profiling 的环境变量**，以及是否存在持续磁盘读取、PCIe 带宽不足或系统换页。

这份指南参考了 [Strata 的部署说明](https://github.com/Niko1221/Strata/blob/main/docs/INSTALL.md)
和[分块、专家缓存说明](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)。
参数和默认值以 MFQ 自身为准；其他后端参见[支持矩阵](../runtime/support.md)和[构建说明](build.md)。
