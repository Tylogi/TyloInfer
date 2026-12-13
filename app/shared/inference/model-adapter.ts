import { readFile, realpath, stat } from "node:fs/promises";
import { join, dirname, basename, extname } from "node:path";
import { prepareMedia } from "./media/prepare.ts";
import { realtimeAudio } from "./realtime-audio.ts";
import { ServerError } from "./errors.ts";
import { analyzeInspection } from "./models/analysis.ts";
import { cacheProfile, decisionWeightMemory } from "./models/cache-profile.ts";
import { modelOutput, outputDialect } from "./model-output.ts";
import type { GenerationOptions, Message } from "./types.ts";
import type {
  ModelInputAdapter,
  ModelRecord,
  PreparedInput,
} from "./models/models.ts";
import type { CacheProfile, NativeRuntimeStatus } from "./models/types.ts";
import type { NativeHost } from "./native-host.ts";

const ggufPart = /\.gguf\.part-\d{1,5}-of-(\d{1,5})$/i;

function modelFormat(record: ModelRecord) {
  if (record.format) return record.format;
  const path = record.path ?? "";
  return ggufPart.test(path) ? "gguf" : extname(path).slice(1).toLowerCase();
}

async function directoryConfig(path: string) {
  const file = join(path, "config.json");
  const info = await stat(file).catch(() => null);
  if (!info?.isFile())
    throw new ServerError(422, "model_adapter", "Missing model configuration");
  if (info.size > 4 * 1024 * 1024)
    throw new ServerError(
      422,
      "model_adapter",
      "Model configuration exceeds 4 MiB",
    );
  try {
    return JSON.parse(await readFile(file, "utf8"));
  } catch {
    throw new ServerError(422, "model_adapter", "Cannot read model configuration");
  }
}

export class ModelAdapter implements ModelInputAdapter {
  readonly #host?: NativeHost;
  readonly #voiceAssets?: () => string;

  constructor(host?: NativeHost, voiceAssets?: () => string) {
    this.#host = host;
    this.#voiceAssets = voiceAssets;
  }

  async decode(record: ModelRecord, tokens: number[]): Promise<string> {
    if (this.#host && record.path) {
      const { text } = await this.#host.request("model.decode_tokens", { path: record.path, tokens });
      if (typeof text !== "string") throw new ServerError(502, "runtime_protocol", "Invalid cache text");
      return text;
    }
    throw new ServerError(503, "cache_decode_unavailable", "Cache decoding requires a native host and a local model");
  }
  async analysis(
    record: ModelRecord,
    inspection: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    return analyzeInspection(inspection);
  }
  async profile(
    record: ModelRecord,
    inspection: Record<string, unknown>,
  ): Promise<CacheProfile | null> {
    let { config } = inspection;
    if (
      !config ||
      (typeof config === "object" && !Object.keys(config).length)
    ) {
      const format = modelFormat(record);
      if (!record.path || format === "gguf" || format === "tq") return null;
      config = await directoryConfig(record.path);
    }
    const profile = cacheProfile(
      config,
      Object.keys(inspection.tensors ?? {}),
      process.platform !== "darwin",
    );
    if (profile && inspection.structured_decisions) {
      const memory = decisionWeightMemory(config, inspection);
      if (memory) profile.weight_memory = memory;
    }
    return profile;
  }

  async realtime(_record: ModelRecord, status: NativeRuntimeStatus) {
    if (!this.#voiceAssets)
      throw new ServerError(
        503,
        "voice_missing",
        "Install the voice component before starting audio",
      );
    if (!this.#host) throw new ServerError(503, "voice_unavailable", "Realtime audio requires the native host");
    const { Token2Wav } = await import("./token2wav.ts");
    return realtimeAudio(status, new Token2Wav(this.#host, this.#voiceAssets()));
  }

  async runtime(
    record: ModelRecord,
    executable: string,
  ): Promise<{ arguments?: string[]; environment?: Record<string, string> }> {
    if (!record.path) return {};
    const name = basename(executable).toLowerCase();
    const backend = name.match(/metal|hip|cuda/)?.[0] ??
      basename(dirname(executable)).toLowerCase();
    const hip = backend === "hip";
    const metal =
      backend === "metal" ||
      (process.platform === "darwin" && !hip && backend !== "cuda");
    const environment: Record<string, string> = {};
    if (metal) {
      const root = dirname(await realpath(executable).catch(() => executable));
      for (const [key, file] of [
        ["TYLOINFER_MLX_METALLIB", "mlx.metallib"],
        [
          "TYLOINFER_AVFOUNDATION_VIDEO_LIBRARY",
          "libmfq_avfoundation_video.dylib",
        ],
      ] as const) {
        if (process.env[key]) continue;
        for (const folder of [
          root,
          join(root, "lib"),
          join(root, "..", "Resources"),
          join(root, "..", "Frameworks"),
        ]) {
          const path = join(folder, file);
          if ((await stat(path).catch(() => null))?.isFile()) {
            environment[key] = path;
            break;
          }
        }
      }
    }
    const format = modelFormat(record);
    let tokenizer: string | undefined;
    if (format === "gguf") {
      const part = ggufPart.exec(record.path);
      if (!part || Number(part[1]) === 1) tokenizer = record.path;
    } else if (format === "safetensors") {
      const bundled = join(record.path, "tokenizer.gguf");
      if ((await stat(bundled).catch(() => null))?.isFile()) tokenizer = bundled;
    }
    return {
      arguments: tokenizer ? ["--tokenizer", tokenizer] : [],
      environment,
    };
  }

  async prepare(
    record: ModelRecord,
    messages: Message[],
    options: GenerationOptions,
  ): Promise<PreparedInput> {
    const hasMedia = messages.some(
      (message) =>
        Array.isArray(message.content) &&
        message.content.some((part) => part.type !== "text"),
    );
    options.signal?.throwIfAborted();
    const dialect = outputDialect(record.architecture);
    const output = dialect ? modelOutput(dialect, options) : {};
    if (hasMedia && options.enableVision === false && messages.some(message => Array.isArray(message.content) &&
      message.content.some(part => part.type === "image_url" || part.type === "video_url")))
      throw new ServerError(422, "media_invalid", "Vision is disabled for this request");
    if (!hasMedia) return { messages, ...output, async cleanup() {} };
    if (!this.#host) throw new ServerError(503, "media_unavailable", "Media input requires the native host");
    return { ...await prepareMedia(this.#host, record.architecture, messages, options.signal), ...output };
  }
}
