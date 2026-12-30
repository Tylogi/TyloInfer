import { basename, join, resolve } from 'node:path';
import { ResourceMonitor } from './monitor.ts';
import { modelReads } from './rpc/reads.ts';
import { HostRpcClient } from './rpc/client.ts';
import { hardwareFromSnapshot, standaloneHardware } from './hardware.ts';
import { NativeHost } from './native-host.ts';
import { CATALOG_FILE } from './data-dir.ts';
import { Database } from './db/database.ts';
import { DirectoryLock } from './db/lock.ts';
import { Models, type ModelsOptions } from './models/models.ts';
import { Downloads } from './models/downloads/index.ts';
import { Hub } from './models/hub.ts';
import { Media } from './media/media.ts';
import { profileFor } from './models/launch.ts';
import { openAudio } from './realtime-audio.ts';
import { Voice } from './voice.ts';

export interface InferenceOptions extends Partial<ModelsOptions> {
  directory: string;
}

/** Owns one catalog and its native workers, independently of HTTP or DSH. */
export class InferenceService {
  readonly database;
  readonly models;
  readonly downloads;
  readonly hub;
  readonly media;
  readonly voice;
  readonly hardware;
  readonly monitor = new ResourceMonitor();
  readonly #rpc?: HostRpcClient;
  private readonly lock;
  private readonly host?: NativeHost;
  private closing?: Promise<void>;

  private constructor(options: InferenceOptions) {
    const directory = resolve(options.directory);
    this.lock = new DirectoryLock(directory);
    let database: Database | undefined;
    try {
      this.database = database = new Database(join(directory, CATALOG_FILE));
      this.media = new Media(database, join(directory, 'media'));
      this.downloads = new Downloads(database, join(directory, 'models'), {
        onComplete: async (path) => {
          await this.models.discover(path);
        },
        reclaimSpace: (path, required): Promise<void> =>
          this.models.reclaimPrefixSpace(path, required),
      });
      this.voice = new Voice(database, this.downloads);
      if (options.executable && /^tyloi-host(?:\.exe)?$/i.test(basename(options.executable))) {
        this.#rpc = new HostRpcClient();
        // The legacy worker manager starts only when a model or media operation needs it.
        this.host = new NativeHost(options.executable, options.runtimeEnvironment);
      }
      const rpc = this.#rpc;
      let sequence = 0;
      this.hardware =
        options.hardware ??
        (async (signal?: AbortSignal) => {
          if (!rpc) return standaloneHardware();
          const snapshot = await rpc.getHardware(signal);
          return {
            ...hardwareFromSnapshot(snapshot),
            engines: this.host?.reservations.size ?? 0,
            sample_age_ms: Math.max(0, Date.now() - Number(snapshot.sampledAtUnixMs)),
            sequence: ++sequence,
            stale: false,
          };
        });
      this.models = new Models(database, {
        ...options,
        maxRequests:
          options.maxRequests ??
          (process.platform === 'darwin' ? 8 : /hip/i.test(options.executable ?? '') ? 1 : 4),
        roots: options.roots?.length ? options.roots : [join(directory, 'models')],
        cacheDirectory: options.cacheDirectory ?? join(directory, 'cache'),
        profile: options.profile ?? profileFor,
        realtime:
          options.realtime ?? ((status) => openAudio(this.host, () => this.voice.assets(), status)),
        host: this.host,
        rpc: rpc ? modelReads(rpc) : options.rpc,
        hardware: this.hardware,
        media: this.media,
      });
      this.hub = new Hub({ database });
    } catch (error) {
      try {
        database?.close();
      } finally {
        this.lock.release();
      }
      throw error;
    }
  }

  static async open(options: InferenceOptions, signal?: AbortSignal) {
    signal?.throwIfAborted();
    const inference = new InferenceService(options);
    try {
      if (inference.#rpc && options.executable) {
        await inference.#rpc.start(options.executable, options.runtimeEnvironment, signal);
        inference.monitor.start(inference.#rpc);
      }
      await inference.models.refresh(signal);
      signal?.throwIfAborted();
      inference.downloads.start();
      return inference;
    } catch (error) {
      await inference.close();
      throw error;
    }
  }

  close() {
    return (this.closing ??= (async () => {
      const results = await Promise.allSettled([this.models.close(), this.downloads.close()]);
      await this.monitor.close();
      results.push(...(await Promise.allSettled([this.host?.close(), this.#rpc?.close()])));
      try {
        this.database.close();
      } finally {
        this.lock.release();
      }
      const failures = results.filter((result) => result.status === 'rejected');
      if (failures.length)
        throw new AggregateError(
          failures.map((result) => result.reason as unknown),
          'Could not close inference service',
        );
    })());
  }
}
