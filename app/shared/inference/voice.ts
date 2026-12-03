import { randomUUID } from "node:crypto";
import { join } from "node:path";
import type { Database } from "./db/database.ts";
import { ServerError } from "./errors.ts";
import type { Downloads } from "./models/downloads/index.ts";
import type { DownloadSnapshot, RecordData } from "./models/downloads/types.ts";

const repository = "openbmb/MiniCPM-o-4_5";
const revision = "503e754207c94da6bb26850b4469f367c9ea3582";
const manifest = [
  ["assets/system_ref_audio.wav", 539032],
  ["assets/token2wav/campplus.onnx", 28303423],
  ["assets/token2wav/flow.pt", 623466603],
  ["assets/token2wav/flow.yaml", 1099],
  ["assets/token2wav/hift.pt", 83390254],
  ["assets/token2wav/speech_tokenizer_v2_25hz.onnx", 496082973],
] as const;

export interface VoiceStatus {
  state: "missing" | "downloading" | "ready" | "failed";
  downloadId?: string;
  totalBytes: number;
  error?: string;
}

export class Voice {
  readonly #database: Database;
  readonly #downloads: Downloads;
  #installation?: Promise<DownloadSnapshot>;

  constructor(database: Database, downloads: Downloads) {
    this.#database = database;
    this.#downloads = downloads;
  }

  private downloadRecord(): RecordData | undefined {
    const id = this.#database.getSetting<string | null>("voice.download", null);
    if (!id) return;
    try {
      return this.#downloads.record(id);
    } catch (error) {
      if (error instanceof ServerError && error.status === 404) return;
      throw error;
    }
  }

  status(): VoiceStatus {
    const download = this.downloadRecord();
    const result: VoiceStatus = {
      state: "missing",
      totalBytes: manifest.reduce((sum, file) => sum + file[1], 0),
      downloadId: download?.id,
    };
    if (!download) return result;
    if (download.status === "queued" || download.status === "downloading")
      return { ...result, state: "downloading" };
    if (download.status === "failed")
      return {
        ...result,
        state: "failed",
        error: download.error ?? "Voice download failed",
      };
    if (download.status === "completed") return { ...result, state: "ready" };
    return result;
  }

  download(): Promise<DownloadSnapshot> {
    return (this.#installation ??= this.install().finally(() => {
      this.#installation = undefined;
    }));
  }

  private async install(): Promise<DownloadSnapshot> {
    const previous = this.downloadRecord();
    if (previous) {
      if (previous.status === "failed" || previous.status === "canceled")
        return this.#downloads.get(previous.id).retry();
      return this.#downloads.snapshot(previous);
    }
    const download = this.#downloads.create({
      directory: `voice/minicpmo45-${randomUUID()}`,
      source: { provider: "huggingface", repository, revision },
      files: manifest.map(([path, size]) => ({
        path,
        size,
        url: `https://huggingface.co/${repository}/resolve/${revision}/${path}`,
      })),
    });
    this.#database.setSetting("voice.download", download.id);
    return download.snapshot();
  }

  assets(): string {
    const download = this.downloadRecord();
    if (download?.status !== "completed")
      throw new ServerError(
        409,
        "voice_missing",
        "Install the voice component before starting audio",
      );
    return join(download.root, download.directory);
  }
}
