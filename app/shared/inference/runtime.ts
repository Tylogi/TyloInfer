import { basename, join, resolve } from 'node:path';
import { standaloneHardware } from './hardware.ts';
import { NativeHost } from './native-host.ts';
import { Database } from './db/database.ts';
import { DirectoryLock } from './db/lock.ts';
import { Models, type ModelsOptions } from './models/models.ts';
import { Downloads } from './models/downloads/index.ts';
import { Hub } from './models/hub.ts';
import { Media } from './media/media.ts';
import { ModelAdapter } from './model-adapter.ts';
import { Voice } from './voice.ts';

export interface RuntimeOptions extends Partial<ModelsOptions> {
  directory: string;
}

/** Owns one catalog and its native workers, independently of HTTP or DSH. */
export class Runtime {
  readonly database;
  readonly models;
  readonly downloads;
  readonly hub;
  readonly media;
  readonly voice;
  readonly hardware;
  private readonly lock;
  private readonly host?: NativeHost;
  private closing?: Promise<void>;

  private constructor(options: RuntimeOptions) {
    const directory = resolve(options.directory);
    this.lock = new DirectoryLock(directory);
    let database: Database | undefined;
    try {
      this.database = database = new Database(join(directory, 'server.sqlite'));
      this.media = new Media(database, join(directory, 'media'));
      this.downloads = new Downloads(database, join(directory, 'models'), {
        onComplete: async path => { await this.models.discover(path); },
        reclaimSpace: (path, required): Promise<void> => this.models.reclaimPrefixSpace(path, required),
      });
      this.voice = new Voice(database, this.downloads);
      if (options.executable && /^tyloi-host(?:\.exe)?$/i.test(basename(options.executable)))
        this.host = new NativeHost();
      const adapter = new ModelAdapter(this.host, () => this.voice.assets());
      this.hardware = options.hardware ?? (() =>
        this.host?.hardware() ?? standaloneHardware(options.executable, options.runtimeEnvironment));
      this.models = new Models(database, {
        ...options,
        maxRequests: options.maxRequests ?? (process.platform === 'darwin' ? 8 : /hip/i.test(options.executable ?? '') ? 1 : 4),
        roots: options.roots?.length ? options.roots : [join(directory, 'models')],
        cacheDirectory: options.cacheDirectory ?? join(directory, 'cache'),
        inputAdapter: options.inputAdapter ?? adapter,
        host: this.host,
        hardware: this.hardware,
        media: this.media,
      });
      this.hub = new Hub({ database });
    } catch (error) {
      database?.close();
      this.lock.release();
      throw error;
    }
  }

  static async open(options: RuntimeOptions) {
    const runtime = new Runtime(options);
    try {
      await runtime.host?.start(options.executable!,options.runtimeEnvironment);
      await runtime.downloads.start();
      return runtime;
    } catch (error) {
      await runtime.close();
      throw error;
    }
  }

  close() {
    return this.closing ??= (async () => {
      const results = await Promise.allSettled([this.models.close(), this.downloads.close()]);
      if (this.host) results.push(...await Promise.allSettled([this.host.close()]));
      try { this.database.close(); }
      finally { this.lock.release(); }
      const failures = results.filter(result => result.status === 'rejected');
      if (failures.length) throw new AggregateError(failures.map(result => result.reason), 'Could not close inference runtime');
    })();
  }
}
