import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { once } from "node:events";
import { existsSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { join, basename } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { ServerError } from "./errors.ts";
import type { GenerationEvent, GenerationOptions, Message } from "./types.ts";
import type {
  ModelInputAdapter,
  ModelRecord,
  PreparedInput,
} from "./models/models.ts";
import type { CacheProfile, NativeRuntimeStatus } from "./models/types.ts";
import type { Hardware } from "./hardware.ts";

const repoRoot = new URL(import.meta.url.endsWith(".ts") ? "../../../" : "../../../../", import.meta.url);
const workerPath = fileURLToPath(new URL("app/python/adapters/model_worker.py", repoRoot));
const localPython = fileURLToPath(
  new URL(process.platform === "win32" ? "tyloinfer/.venv/Scripts/python.exe" : "tyloinfer/.venv/bin/python", repoRoot),
);

class AdapterProcess {
  readonly #child: ChildProcessWithoutNullStreams;
  readonly #directory: string;
  readonly #exit: Promise<void>;
  #pending?: { resolve(value: unknown): void; reject(error: Error): void };
  #buffer = "";
  #error?: Error;
  #closing = false;
  #queue: Promise<unknown> = Promise.resolve();

  constructor(python: string, directory: string, executable = false) {
    this.#directory = directory;
    this.#child = spawn(python, executable ? [] : ["-u", workerPath], {
      stdio: ["pipe", "pipe", "pipe"],
      env: {
        ...process.env,
        TMPDIR: directory,
        TEMP: directory,
        TMP: directory,
      },
    });
    this.#exit = new Promise((resolve) =>
      this.#child.once("close", () => resolve()),
    );
    this.#child.stdout.setEncoding("utf8");
    this.#child.stdout.on("data", (chunk: string) => {
      this.#buffer += chunk;
      if (this.#buffer.length > 64 * 1024 * 1024) {
        this.fail(
          new ServerError(
            502,
            "adapter_protocol",
            "Model adapter output exceeded its limit",
          ),
        );
        this.#child.kill("SIGKILL");
        return;
      }
      let index: number;
      while ((index = this.#buffer.indexOf("\n")) >= 0) {
        const line = this.#buffer.slice(0, index);
        this.#buffer = this.#buffer.slice(index + 1);
        try {
          const value = JSON.parse(line) as {
            ok: boolean;
            value?: unknown;
            error?: string;
          } | null;
          if (
            !value ||
            typeof value !== "object" ||
            Array.isArray(value) ||
            typeof value.ok !== "boolean" ||
            (value.error !== undefined && typeof value.error !== "string")
          )
            throw new Error("Invalid model adapter reply");
          const pending = this.#pending;
          this.#pending = undefined;
          if (!pending) throw new Error("Unexpected model adapter reply");
          if (value.ok === true) pending.resolve(value.value);
          else
            pending.reject(
              new ServerError(
                422,
                "model_adapter",
                value.error ?? "Model preparation failed",
              ),
            );
        } catch (error) {
          this.fail(new ServerError(502, "adapter_protocol", String(error)));
          this.#child.kill("SIGKILL");
        }
      }
    });
    this.#child.stderr.on("data", () => {
      /* Diagnostics must not leak prompt data or credentials through HTTP. */
    });
    this.#child.on("error", (error) =>
      this.fail(
        new ServerError(
          503,
          "adapter_unavailable",
          `Model adapter could not start: ${error.message}`,
        ),
      ),
    );
    this.#child.on("close", () => {
      if (!this.#closing || this.#pending)
        this.fail(
          new ServerError(
            502,
            "adapter_closed",
            "Model adapter exited before replying",
          ),
        );
    });
    this.#child.stdin.on("error", (error) => this.fail(error));
  }

  private fail(error: Error): void {
    this.#error = error;
    this.#pending?.reject(error);
    this.#pending = undefined;
  }

  call<T>(op: string, input?: unknown, signal?: AbortSignal): Promise<T> {
    const result = this.#queue.then(() => this.command<T>(op, input, signal));
    this.#queue = result.catch(() => {});
    return result;
  }

  private async command<T>(
    op: string,
    input?: unknown,
    signal?: AbortSignal,
  ): Promise<T> {
    signal?.throwIfAborted();
    if (this.#error) throw this.#error;
    if (this.#pending)
      throw new Error(
        "Concurrent commands on one model adapter are not permitted",
      );
    const abort = () => {
      this.fail(
        new ServerError(499, "cancelled", "Model preparation cancelled"),
      );
      this.#child.kill();
    };
    signal?.addEventListener("abort", abort, { once: true });
    const timer = setTimeout(() => {
      this.fail(
        new ServerError(504, "adapter_timeout", "Model preparation timed out"),
      );
      this.#child.kill("SIGKILL");
    }, 120000);
    timer.unref();
    try {
      const reply = new Promise<T>((resolve, reject) => {
        this.#pending = { resolve: (value) => resolve(value as T), reject };
      });
      const writable = (async () => {
        if (!this.#child.stdin.write(JSON.stringify({ op, input }) + "\n"))
          await once(this.#child.stdin, "drain", { signal });
      })();
      return (await Promise.all([reply, writable]))[0];
    } catch (error) {
      this.fail(error instanceof Error ? error : new Error(String(error)));
      this.#child.kill("SIGKILL");
      throw error;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", abort);
    }
  }

  async close(): Promise<void> {
    this.#closing = true;
    const timeout = setTimeout(() => this.#child.kill("SIGKILL"), 2000);
    timeout.unref();
    try {
      if (
        !this.#error &&
        this.#child.exitCode === null &&
        this.#child.signalCode === null
      )
        await this.call("close");
      this.#child.stdin.end();
      await this.#exit;
    } finally {
      clearTimeout(timeout);
      await rm(this.#directory, { recursive: true, force: true });
    }
  }
}

export class ModelAdapter implements ModelInputAdapter {
  readonly #python: string;
  readonly #executable: boolean;
  readonly #voiceAssets?: () => string;

  constructor(python?: string, voiceAssets?: () => string) {
    this.#executable = !python && !!process.env.TYLOINFER_MODEL_ADAPTER;
    this.#python =
      python ??
      process.env.TYLOINFER_MODEL_ADAPTER ??
      process.env.TYLOINFER_ADAPTER_PYTHON ??
      (existsSync(localPython) ? localPython : "python3");
    this.#voiceAssets = voiceAssets;
  }

  private async invoke<T>(op: string, input?: unknown): Promise<T> {
    const worker = new AdapterProcess(
      this.#python,
      await mkdtemp(join(tmpdir(), "tyloinfer-adapter-")),
      this.#executable,
    );
    try {
      return await worker.call<T>(op, input);
    } finally {
      await worker.close();
    }
  }

  decode(record: ModelRecord, tokens: number[]): Promise<string> {
    return this.invoke("decode", { model: record.path, tokens });
  }
  analysis(
    record: ModelRecord,
    inspection: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    return this.invoke("analysis", { model: record, inspection });
  }
  profile(
    record: ModelRecord,
    inspection: Record<string, unknown>,
  ): Promise<CacheProfile | null> {
    return this.invoke("profile", { model: record.path, inspection });
  }
  hardware(): Promise<Hardware> {
    return this.invoke("hardware");
  }

  async realtime(_record: ModelRecord, status: NativeRuntimeStatus) {
    if (!this.#voiceAssets)
      throw new ServerError(
        503,
        "voice_missing",
        "Install the voice component before starting audio",
      );
    const assets = this.#voiceAssets();
    const worker = new AdapterProcess(
      this.#python,
      await mkdtemp(join(tmpdir(), "tyloinfer-voice-")),
      this.#executable,
    );
    try {
      await worker.call("realtime.open", { assets, status });
      return {
        input: (frame: Record<string, unknown>) =>
          worker.call<Record<string, unknown>[]>("realtime.input", frame),
        output: (event: Record<string, unknown>) =>
          worker.call<Record<string, unknown>[]>("realtime.output", event),
        close: () => worker.close(),
      };
    } catch (error) {
      await worker.close();
      throw error;
    }
  }

  async runtime(
    record: ModelRecord,
    executable: string,
  ): Promise<{ arguments?: string[]; environment?: Record<string, string> }> {
    if (!record.path) return {};
    const worker = new AdapterProcess(
      this.#python,
      await mkdtemp(join(tmpdir(), "tyloinfer-adapter-")),
      this.#executable,
    );
    try {
      const name = basename(executable).toLowerCase();
      const backend = name.includes("metal")
        ? "metal"
        : name.includes("hip")
          ? "hip"
          : name.includes("cuda")
            ? "cuda"
            : process.platform === "darwin"
              ? "metal"
              : "cuda";
      return await worker.call("runtime", {
        model: record.path,
        executable,
        backend,
      });
    } finally {
      await worker.close();
    }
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
    const special = /^(deepseek_?v4|qwen(?:3[_.]?[568]|4)|glm_?5)/i.test(
      record.architecture ?? "",
    );
    if (!hasMedia && !special) return { messages, async cleanup() {} };
    const worker = new AdapterProcess(
      this.#python,
      await mkdtemp(join(tmpdir(), "tyloinfer-adapter-")),
      this.#executable,
    );
    try {
      const { signal, ...configuration } = options;
      const prepared = await worker.call<
        Omit<PreparedInput, "cleanup" | "transform">
      >(
        "prepare",
        { architecture: record.architecture, messages, options: configuration },
        signal,
      );
      return {
        ...prepared,
        transform: (event: GenerationEvent) =>
          worker.call<GenerationEvent[]>("transform", event, signal),
        cleanup: () => worker.close(),
      };
    } catch (error) {
      await worker.close();
      throw error;
    }
  }
}
