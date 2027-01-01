# Inference performance

## First-request baseline

Use the first inference request after loading the model. Send it as soon as
the model is ready, without an extra generation warm-up or an idle delay.
Use a fresh test prompt with no cached prefix. For comparison, use that same
prompt, output limit and sampling settings on every engine. Set input lengths
using token counts, not characters.

Start a single-model, single-request server:

```sh
node app/dist/server/main.js --runtime build/metal/tyloi-host --port 8090 --models /models --max-models 1 --max-requests 1
```

Get the loaded model's ID from `/v1/models`. Save a public or synthetic test
prompt in `request.json`, replacing the placeholders:

```json
{
  "model": "MODEL_ID",
  "messages": [{"role": "user", "content": "REPLACE_WITH_TEST_PROMPT"}],
  "max_tokens": 256,
  "temperature": 0,
  "seed": 42,
  "reasoning_effort": "none",
  "stream": false
}
```

Send one request:

```sh
curl --fail-with-body http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary '@request.json'
```

In PowerShell, use `curl.exe` and put the command on one line. Authentication
and curl compatibility are covered in the [serving guide](server.md#api-access).

For native MTP or DFlash2, configure a matching
[companion](../architecture/csrc/engine/runtime.md#speculative-decoding) before launch and use the
native `/api/models/{id}/generate` endpoint. Use the ID from `/api/models` and set
`options.enableMtp` and `options.mtpMaxDraftTokens`. Run each mode in a fresh process
and compare `metrics.mtp_drafted_tokens` with `metrics.mtp_accepted_tokens`.

## Timing

- **Prompt processing:** input tokens divided by full prefill wall time.
- **TTFT:** elapsed time from sending the request to receiving its first token.
- **Generation comparisons:** exclude the first complete decode round's time
  and tokens together, then divide the remaining tokens by elapsed wall time
  after that round. Apply the same rule to ordinary decode, native MTP and
  DFlash2; count all later CPU, GPU, I/O and scheduling delays.

Excluding the first round requires a per-round timeline. For OpenAI streams, set
`"stream_options":{"include_usage":true}` to receive final token counts.
The native generation endpoint reports timing in `metrics`.

For repeated samples, reload in a fresh process with an empty prefix-cache
directory and measure its first request again. Keep later requests and
prefix-hit measurements separate. Preserve each
sample and use a consistent summary, such as the median. Match expert residency,
KV settings and concurrency across engines; measure
[continuous batching](../runtime/cuda-continuous-batching.md) separately.
