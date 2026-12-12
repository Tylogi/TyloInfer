# 服务验收

使用独立服务和真实模型运行验收。复用生产配置中的加载参数、显存与内存预算、KV 精度及放置策略。速度对比使用相同模型、提示词、采样参数和输出上限。

```sh
python bench/live_api_test.py --url http://127.0.0.1:8090 --backend cuda --model benchmark-model --prefix-min 256 --concurrent 2
python bench/api_bench.py bench/api_bench.example.json --only 4k-vram-hot --output results.json
```

`live_api_test.py` 通过服务验证加载、普通生成、流式输出、前缀复用和合批。使用 `--kind d1` 或 `--kind jev` 验证决策请求。`--native-url` 可检查实际生成的推测草稿和视觉输入，`--dsh-url` 与 `--dsbot-url` 可检查 Agent 宿主连接。未提供的可选模型和宿主显示为跳过。

`api_bench.py` 使用运行中的引擎，按配置验证 KV 放置。每路记录首 token 延迟、预填充和稳定生成速度。并发合计使用所有请求共用的实测时间，扣除各路首个生成组的 token。已有同条件基线可写入 `accept`，每个条件独立判定。

| 场景 | 需要核验 |
| --- | --- |
| Windows、WSL2、Linux | 构建、真实模型加载、生成、进程退出。带 Agent 的部署另验宿主连接和流式对话 |
| Flash-Next GGUF、TQ、MFQ | 4K、8K 冷热轮，普通单路、双路、三路，受支持的 MTP 与 DFlash2 |
| 27B Dense GQA、QSA | 全显存、RAM KV、RAM + SSD KV。普通生成、推测解码和并发 |
| DeepSeek V4.1、Hy4、Inkling、SenseNova Loop | 单路和已支持的连续批处理。可用时验证视觉与预测器 |
| D1、Jev | 决策 API、权重流式放置和完整响应 |
| 128K、256K、1M | 复用已有前缀后追加与生成。1M 请求必须启用服务端缓存命中下限 |

长上下文用例提供已有前缀对应的提示词文件、会话 ID 和追加内容。发送长请求之前，脚本用短请求验证服务会在前缀未命中时拒绝，避免重新计算整段上下文。
