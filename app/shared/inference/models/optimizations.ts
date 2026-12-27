import { isRecord } from '../../../contracts/api/protocol.ts';
import { execFile } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, lstatSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { mkdir, mkdtemp, open, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { promisify } from 'node:util';
import { ServerError } from '../errors.ts';
import type { OptimizationJob } from '../../../contracts/api/optimizations.ts';
import type { ModelsOptions } from './models.ts';

interface Asset {
  name: string;
  url: string;
  sha256: string;
  size: number;
}
interface Manifest {
  schema: number;
  id: string;
  version: string;
  library: string;
  backend: string;
  abi: number;
  platform: string;
  architecture: string;
  cuda_runtime_major: number;
  files: Asset[];
}

const catalog =
  'https://github.com/Tylogi/TyloInfer/releases/latest/download/optimization-packages.json';
const validId = (id: string) => /^[a-z0-9-]{1,64}$/.test(id);
const library = (id: string) =>
  'tyloinfer-opt-' + id + (process.platform === 'win32' ? '.dll' : '.so');

async function download(
  url: string,
  limit: number,
  signal: AbortSignal,
  consume: (chunk: Uint8Array) => void | Promise<void>,
) {
  const response = await fetch(url, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(300_000)]),
  });
  if (!response.ok || !response.body || (response.url && !response.url.startsWith('https://')))
    throw new Error('Optimization package download failed');
  let received = 0;
  for await (const chunk of response.body) {
    received += chunk.length;
    if (received > limit) throw new Error('Optimization download exceeded its size limit');
    await consume(chunk);
  }
  return received;
}

function validateFiles(item: Manifest) {
  const names = new Set<string>();
  let total = 0;
  if (!Array.isArray(item.files) || item.files.length > 32)
    throw new Error('Invalid package files');
  for (const { name, size, url, sha256 } of item.files) {
    total += size;
    if (
      (name !== library(item.id) && name !== 'LICENSE' && !/^LICENSES\/[\w-][\w.-]*$/.test(name)) ||
      names.has(name) ||
      !Number.isSafeInteger(size) ||
      size < 1 ||
      total > 2 ** 31 ||
      !/^[a-f0-9]{64}$/.test(sha256) ||
      url.includes('..') ||
      !/^https:\/\/github\.com\/Tylogi\/TyloInfer\/releases\/download\/[\w.-]+\/[\w.-]+$/.test(url)
    )
      throw new Error('Invalid optimization package asset');
    names.add(name);
  }
  if (!names.has(library(item.id)) || !names.has('LICENSE'))
    throw new Error('Missing library or license');
  return total;
}

export class Optimizations {
  private readonly options: ModelsOptions;
  private readonly base: string;
  private readonly workers = new Map<symbol, ReadonlySet<string> | undefined>();
  private readonly externalUse: (id: string) => boolean;
  private readonly lifetime = new AbortController();
  private available = new Map<string, Manifest>();
  private job?: OptimizationJob;
  private installing?: Promise<void>;
  private info?: { backend: string; abi?: number; cuda_runtime_major?: number };

  constructor(options: ModelsOptions, inUse: (id: string) => boolean = () => false) {
    this.options = options;
    this.externalUse = inUse;
    const root =
      options.runtimeEnvironment?.TYLOINFER_PLUGIN_DIR || process.env.TYLOINFER_PLUGIN_DIR;
    this.base = join(root || join(dirname(options.executable ?? ''), 'plugins'), 'cuda');
  }

  // A starting or legacy worker may hold any module. Its state blocks replacement
  // without claiming that every installed package is actually loaded.
  trackWorker(finished: Promise<void>) {
    const key = Symbol();
    this.workers.set(key, undefined);
    void finished.then(() => {
      this.workers.delete(key);
    });
    return (ids: unknown) => {
      if (
        this.workers.has(key) &&
        Array.isArray(ids) &&
        ids.every((id) => typeof id === 'string' && validId(id))
      )
        this.workers.set(key, new Set<string>(ids));
    };
  }

  private usage(id: string) {
    let loaded = this.externalUse(id),
      pending = false;
    for (const packages of this.workers.values()) {
      if (!packages) pending = true;
      else if (packages.has(id)) loaded = true;
    }
    return { loaded, busy: loaded || pending };
  }

  private compatible(item: Manifest | Record<string, unknown>) {
    return (
      this.info?.backend === 'cuda' &&
      typeof item.abi === 'number' &&
      typeof item.cuda_runtime_major === 'number' &&
      typeof item.architecture === 'string' &&
      typeof item.id === 'string' &&
      item.schema === 1 &&
      item.backend === 'cuda' &&
      item.abi === this.info.abi &&
      item.cuda_runtime_major === this.info.cuda_runtime_major &&
      item.platform === (process.platform === 'win32' ? 'Windows' : 'Linux') &&
      (process.arch === 'arm64' ? ['aarch64', 'ARM64'] : ['x86_64', 'AMD64']).includes(
        item.architecture,
      ) &&
      item.library === library(item.id)
    );
  }

  async list(refresh: boolean) {
    const { executable, runtimeEnvironment, runtimeArguments } = this.options;
    if (!executable) return { data: [], backend: 'unconfigured' };
    if (!this.info) {
      try {
        const { stdout } = await promisify(execFile)(
          executable,
          [...(runtimeArguments ?? []), '--runtime-info-json'],
          {
            windowsHide: true,
            timeout: 5000,
            maxBuffer: 4096,
            env: { ...process.env, ...runtimeEnvironment },
          },
        );
        const info: unknown = JSON.parse(stdout);
        if (!isRecord(info) || typeof info.backend !== 'string') throw new Error('Invalid backend');
        this.info = {
          backend: info.backend,
          abi: typeof info.abi === 'number' ? info.abi : undefined,
          cuda_runtime_major:
            typeof info.cuda_runtime_major === 'number' ? info.cuda_runtime_major : undefined,
        };
      } catch {
        throw new ServerError(
          503,
          'runtime_unavailable',
          'Could not read the native runtime version',
        );
      }
    }
    if (this.info?.backend !== 'cuda') return { data: [], backend: this.info?.backend };
    let catalog_error;
    if (refresh) {
      try {
        const chunks: Uint8Array[] = [];
        await download(
          catalog,
          2 ** 20,
          AbortSignal.any([this.lifetime.signal, AbortSignal.timeout(15000)]),
          (chunk) => {
            chunks.push(chunk);
          },
        );
        const incoming: unknown = JSON.parse(Buffer.concat(chunks).toString());
        if (
          !isRecord(incoming) ||
          incoming.schema !== 1 ||
          !Array.isArray(incoming.packages) ||
          incoming.packages.length > 128
        )
          throw new Error('Invalid catalog');
        const entries = new Map<string, Manifest>();
        for (const item of incoming.packages as Manifest[]) {
          if (
            typeof item.id !== 'string' ||
            !validId(item.id) ||
            typeof item.version !== 'string' ||
            !item.version
          )
            throw new Error('Invalid package');
          if (!this.compatible(item)) continue;
          validateFiles(item);
          entries.set(item.id, item);
        }
        this.available = entries;
      } catch {
        catalog_error = 'Catalog unavailable';
      }
    }
    const installed = new Map<string, { version: string; compatible: boolean }>();
    const folders = await readdir(this.base, { withFileTypes: true }).catch(
      (error: NodeJS.ErrnoException) => {
        if (error.code === 'ENOENT') return [];
        throw error;
      },
    );
    for (const folder of folders) {
      const id = folder.name;
      if (!validId(id) || !folder.isDirectory()) continue;
      try {
        const path = join(this.base, id, 'plugin.json');
        if (
          !lstatSync(path).isFile() ||
          lstatSync(path).size > 2 ** 20 ||
          !lstatSync(join(this.base, id, library(id))).isFile()
        )
          continue;
        const metadata: unknown = JSON.parse(await readFile(path, 'utf8'));
        if (isRecord(metadata) && metadata.id === id && typeof metadata.version === 'string')
          installed.set(id, { version: metadata.version, compatible: this.compatible(metadata) });
      } catch {
        continue;
      }
    }
    const data = [...new Set([...installed.keys(), ...this.available.keys()])].map((id) => {
      const local = installed.get(id),
        update = this.available.get(id);
      return {
        id,
        installed: !!local,
        installed_version: local?.version,
        available_version: update?.version,
        enabled: !!local && !existsSync(join(this.base, id, '.disabled')),
        compatible: !local || local.compatible,
        ...this.usage(id),
        download_bytes: update && validateFiles(update),
      };
    });
    return {
      data,
      backend: 'cuda',
      catalog_error,
      active_install: this.installing ? this.job : undefined,
      globally_disabled:
        (runtimeEnvironment?.TYLOINFER_MODEL_OPTIMIZATIONS ??
          process.env.TYLOINFER_MODEL_OPTIMIZATIONS) === 'off',
    };
  }

  configure(id: string, enabled: boolean) {
    const folder = join(this.base, id);
    if (
      !this.info ||
      this.info.backend !== 'cuda' ||
      !validId(id) ||
      typeof enabled !== 'boolean' ||
      !existsSync(folder) ||
      !lstatSync(folder).isDirectory() ||
      !existsSync(join(folder, library(id)))
    )
      throw new ServerError(404, 'optimization_missing', 'Install the optimization package first');
    const flag = join(folder, '.disabled');
    if (enabled) rmSync(flag, { force: true });
    else if (!existsSync(flag)) writeFileSync(flag, '', { flag: 'wx' });
    return { id, enabled };
  }

  status(id: string) {
    if (!this.job || id !== this.job.id)
      throw new ServerError(404, 'job_missing', 'Unknown installation');
    return { ...this.job };
  }

  install(id: string, version: string) {
    const item = this.available.get(id);
    if (!item || item.version !== version)
      throw new ServerError(404, 'optimization_missing', 'Refresh the catalog first');
    if (this.installing || this.usage(id).busy)
      throw new ServerError(
        409,
        'optimization_busy',
        'Finish installation and unload models first',
      );
    const job: OptimizationJob = { id: randomUUID(), status: 'running', progress: 0 };
    this.job = job;
    this.installing = this.replace(item, job)
      .then(
        () => {
          job.status = 'succeeded';
        },
        () => {
          job.status = 'failed';
          job.error = {
            message:
              'Installation failed. Check the release, directory permissions and loaded models.',
          };
        },
      )
      .finally(() => {
        this.installing = undefined;
      });
    return { ...job };
  }

  private async replace(item: Manifest, job: OptimizationJob) {
    const total = validateFiles(item);
    const destination = join(this.base, item.id),
      previous = join(this.base, '.previous-' + item.id);
    await mkdir(this.base, { recursive: true });
    const stage = await mkdtemp(join(this.base, '.install-'));
    let received = 0;
    try {
      for (const file of item.files) {
        const path = join(stage, file.name);
        await mkdir(dirname(path), { recursive: true });
        const handle = await open(path, 'wx');
        const hash = createHash('sha256');
        try {
          const size = await download(file.url, file.size, this.lifetime.signal, async (chunk) => {
            hash.update(chunk);
            await handle.writeFile(chunk);
            received += chunk.length;
            job.progress = received / total;
          });
          if (size !== file.size || hash.digest('hex') !== file.sha256)
            throw new Error('Package checksum mismatch');
        } finally {
          await handle.close();
        }
      }
      const { files, ...manifest } = item;
      await writeFile(
        join(stage, 'plugin.json'),
        JSON.stringify({
          ...manifest,
          sha256: files.find((file) => file.name === item.library)!.sha256,
        }),
      );
      this.lifetime.signal.throwIfAborted();
      // Keep the last worker check and both renames in one event-loop turn.
      if (this.usage(item.id).busy || existsSync(previous))
        throw new Error('Package in use or unfinished update');
      const replacing = existsSync(destination);
      if (replacing) {
        const expected = new Set([item.library, 'plugin.json', 'LICENSE', 'LICENSES', '.disabled']);
        if (
          !lstatSync(destination).isDirectory() ||
          !lstatSync(join(destination, item.library)).isFile() ||
          !lstatSync(join(destination, 'plugin.json')).isFile() ||
          readdirSync(destination).some((name) => !expected.has(name))
        )
          throw new Error('Unexpected package directory');
        if (existsSync(join(destination, '.disabled'))) writeFileSync(join(stage, '.disabled'), '');
        renameSync(destination, previous);
      }
      try {
        renameSync(stage, destination);
      } catch (error) {
        if (replacing) renameSync(previous, destination);
        throw error;
      }
      if (replacing) await rm(previous, { recursive: true, force: true });
    } finally {
      await rm(stage, { recursive: true, force: true });
    }
  }

  async close() {
    this.lifetime.abort();
    await this.installing;
  }
}
