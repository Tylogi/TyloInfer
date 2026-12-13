import type { NativeHost } from '../native-host.ts';
import { createHash, randomUUID, timingSafeEqual } from 'node:crypto';
import { execFile } from 'node:child_process';
import { readdir, readFile, realpath, stat, lstat, rm, rmdir } from 'node:fs/promises';
import { basename, dirname, extname, isAbsolute, join, relative, resolve } from 'node:path';
import { promisify } from 'node:util';
import { Optimizations } from './optimizations.ts';
import { Database } from '../db/database.ts';
import { ServerError } from '../errors.ts';
import { Model, type LoadOptions, type ModelDescription } from './model.ts';
import { ModelPolicy } from './policy.ts';
import type { GenerationEvent, GenerationOptions, Message } from '../types.ts';
import type {
  CacheProfile,
  ModelsConfiguration,
  ModelResources,
  NativeRuntimeStatus,
} from './types.ts';
import type { Hardware } from '../hardware.ts';
import { ggufShard } from './gguf-shard.ts';
import { isNativeMtpHead } from './components.ts';

const execute = promisify(execFile);

export interface PreparedInput {
  messages: Message[];
  media?: Record<string, unknown>;
  prompt?: string;
  reasoningFormat?: string;
  transform?(event: GenerationEvent): Promise<GenerationEvent[]>;
  cleanup(): Promise<void>;
}

export interface ModelInputAdapter {
  decode?(record: ModelRecord, tokens: number[]): Promise<string>;
  profile?(record: ModelRecord, inspection: Record<string, unknown>): Promise<CacheProfile | null>;
  analysis?(
    record: ModelRecord,
    inspection: Record<string, unknown>,
  ): Promise<Record<string, unknown>>;
  realtime?(record: ModelRecord, status: NativeRuntimeStatus): Promise<RealtimeAdapter>;
  runtime?(
    record: ModelRecord,
    executable: string,
  ): Promise<{ arguments?: string[]; environment?: Record<string, string> }>;
  prepare(
    record: ModelRecord,
    messages: Message[],
    options: GenerationOptions,
  ): Promise<PreparedInput>;
}

export interface RealtimeAdapter {
  input(frame: Record<string, unknown>): Promise<Record<string, unknown>[]>;
  output(event: Record<string, unknown>): Promise<Record<string, unknown>[]>;
  close(): Promise<void>;
}

export interface ModelsOptions {
  roots: string[];
  inputAdapter?: ModelInputAdapter;
  media?: {
    get(id: string): { mimeType: string; size: number };
    read(id: string): Promise<Buffer>;
    extractDocument(id: string): Promise<{ text: string }>;
  };
  executable?: string;
  host?: NativeHost;
  runtimeArguments?: string[];
  runtimeEnvironment?: Record<string, string>;
  maxInstances?: number;
  maxRequests?: number;
  startupTimeoutMs?: number;
  cancelTimeoutMs?: number;
  memoryBudgetBytes?: number;
  cacheDirectory?: string;
  hardware?: () => Promise<Hardware>;
}

export interface ModelRecord {
  id: string;
  name: string;
  path?: string;
  source: 'local' | 'remote';
  format?: 'tq' | 'gguf' | 'safetensors';
  nodeId?: string;
  remoteId?: string;
  bytes: number;
  architecture?: string;
}

export interface RemoteNode {
  id: string;
  name: string;
  url: string;
  enabled: boolean;
  keyEnvironment?: string;
  models?: Record<string, string>;
}

interface FileEntry {
  path: string;
  bytes: number;
  modified: number;
  inode: number;
}

export class Models {
  readonly policy: ModelPolicy;
  readonly database: Database;
  readonly optimizations: Optimizations;
  readonly options: ModelsOptions;
  private instances = new Map<string, Model>();
  private localReservations = new Map<string, number | null>();
  private get reservations() {
    return this.options.host?.reservations ?? this.localReservations;
  }
  private refreshPromise: Promise<void> | undefined;
  private initialized = false;
  private closed = false;
  private remoteActive = new Map<string, number>();
  private remoteHealth = new Map<string, { healthy: boolean; error?: string; checkedAt: string }>();

  constructor(database: Database, options: ModelsOptions) {
    this.database = database;
    this.optimizations = new Optimizations(options, () => this.reservations.size > 0);
    this.options = {
      ...options,
      roots: [
        ...new Set(
          [...options.roots, ...database.getSetting<string[]>('modelRoots', [])].map((root) =>
            resolve(root),
          ),
        ),
      ],
    };
    for (const [name, value] of Object.entries({
      maxInstances: options.maxInstances,
      maxRequests: options.maxRequests,
    })) {
      if (value !== undefined && (!Number.isSafeInteger(value) || value < 1))
        throw new ServerError(400, 'invalid_configuration', `${name} must be a positive integer`);
    }
    if (
      options.maxRequests !== undefined && options.maxRequests > 32
    ) throw new ServerError(400, 'invalid_configuration', 'maxRequests must be 1–32');
    if (
      options.memoryBudgetBytes !== undefined &&
      (!Number.isSafeInteger(options.memoryBudgetBytes) || options.memoryBudgetBytes < 0)
    )
      throw new ServerError(
        400,
        'invalid_configuration',
        'memoryBudgetBytes must be a non-negative integer',
      );
    database.connection.exec(`
      CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY, record TEXT NOT NULL, settings TEXT NOT NULL DEFAULT '{}');
      CREATE TABLE IF NOT EXISTS model_aliases (alias TEXT PRIMARY KEY, model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE);
      CREATE TABLE IF NOT EXISTS model_nodes (id TEXT PRIMARY KEY, record TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS model_profiles (id TEXT PRIMARY KEY, name TEXT NOT NULL, model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE, options TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS model_metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT NOT NULL, created_at TEXT NOT NULL, usage TEXT, metrics TEXT);
      CREATE TABLE IF NOT EXISTS model_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT NOT NULL, time TEXT NOT NULL, message TEXT NOT NULL);
    `);
    this.policy = new ModelPolicy(this);
  }

  async list(options: { refresh?: boolean } = {}): Promise<ModelDescription[]> {
    this.assertOpen();
    if (!this.initialized || options.refresh) await this.refresh();
    return this.records()
      .map((record) => this.object(record).describe())
      .sort((a, b) => a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
  }

  assertOpen(): void {
    if (this.closed) throw new ServerError(503, 'models_closed', 'Models are shutting down');
  }

  async get(idOrAlias: string): Promise<Model> {
    if (this.closed) throw new ServerError(503, 'models_closed', 'Models are shutting down');
    if (!this.initialized) await this.refresh();
    let record = this.record(idOrAlias);
    if (!record) {
      const alias = this.database.connection
        .prepare('SELECT model_id FROM model_aliases WHERE alias=?')
        .get(idOrAlias) as { model_id: string } | undefined;
      if (alias) record = this.record(alias.model_id);
    }
    if (!record) {
      const matches = this.records().filter((item) => item.name === idOrAlias);
      if (matches.length > 1)
        throw new ServerError(409, 'ambiguous_model', 'Use a model ID or an unambiguous alias');
      record = matches[0];
    }
    if (!record) throw new ServerError(404, 'model_not_found', `Unknown model: ${idOrAlias}`);
    return this.object(record);
  }

  private object(record: ModelRecord): Model {
    let model = this.instances.get(record.id);
    if (!model) {
      model = new Model(this, record);
      this.instances.set(record.id, model);
    }
    return model;
  }

  private records(): ModelRecord[] {
    return (
      this.database.connection.prepare('SELECT record FROM models').all() as Array<{
        record: string;
      }>
    ).map((row) => JSON.parse(row.record) as ModelRecord);
  }

  private record(id: string): ModelRecord | undefined {
    const row = this.database.connection.prepare('SELECT record FROM models WHERE id=?').get(id) as
      { record: string } | undefined;
    return row ? (JSON.parse(row.record) as ModelRecord) : undefined;
  }

  refresh(): Promise<void> {
    if (this.closed)
      return Promise.reject(new ServerError(503, 'models_closed', 'Models are shutting down'));
    if (!this.refreshPromise)
      this.refreshPromise = this.scan().finally(() => {
        this.refreshPromise = undefined;
      });
    return this.refreshPromise;
  }

  private async scan(): Promise<void> {
    for (const root of this.options.roots) {
      try {
        await this.scanDirectory(await realpath(root), 0);
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      }
    }
    this.initialized = true;
  }

  async discover(directory: string): Promise<ModelDescription[]> {
    if (this.closed) throw new ServerError(503, 'models_closed', 'Models are shutting down');
    const canonical = await realpath(directory);
    if (!(await stat(canonical)).isDirectory())
      throw new ServerError(400, 'model_directory', 'Expected a model directory');
    await this.scanDirectory(canonical, 0);
    const roots = new Set([
      ...this.options.roots,
      ...this.database.getSetting<string[]>('modelRoots', []),
      canonical,
    ]);
    this.database.setSetting('modelRoots', [...roots]);
    this.options.roots = [...roots];
    return this.records()
      .filter((record) => record.path && inside(canonical, record.path))
      .map((record) => this.object(record).describe());
  }

  private async scanDirectory(directory: string, depth: number): Promise<void> {
    if (depth > 32)
      throw new ServerError(
        400,
        'model_directory_depth',
        'Model directory nesting exceeds 32 levels',
      );
    const entries = await readdir(directory, { withFileTypes: true });
    if (
      entries.some((entry) => entry.name === 'config.json') &&
      entries.some(
        (entry) =>
          entry.name.endsWith('.safetensors') || entry.name.endsWith('.safetensors.index.json'),
      )
    ) {
      await this.register(directory);
      return;
    }
    for (const entry of entries) {
      if (entry.name.startsWith('.') || entry.isSymbolicLink()) continue;
      const path = join(directory, entry.name);
      if (entry.isDirectory()) await this.scanDirectory(path, depth + 1);
      else if (entry.isFile() && ['.tq', '.gguf'].includes(extname(entry.name).toLowerCase())) {
        const shard = extname(entry.name).toLowerCase() === '.gguf' ? ggufShard(entry.name) : null;
        if (!shard || shard.index === 1) await this.register(path);
      }
    }
  }

  async register(path: string, name?: string): Promise<Model> {
    if (this.closed) throw new ServerError(503, 'models_closed', 'Models are shutting down');
    let canonical = await realpath(path);
    const info = await stat(canonical);
    let format: ModelRecord['format'];
    if (info.isDirectory()) {
      const config: unknown = JSON.parse(await readFile(join(canonical, 'config.json'), 'utf8'));
      if (!config || typeof config !== 'object' || Array.isArray(config))
        throw new ServerError(400, 'invalid_model', 'Model config must be an object');
      const files = await readdir(canonical);
      if (!files.some((file) => file.endsWith('.safetensors')))
        throw new ServerError(400, 'invalid_model', 'Model directory has no safetensors weights');
      format = 'safetensors';
    } else if (info.isFile() && extname(canonical).toLowerCase() === '.gguf') format = 'gguf';
    else if (info.isFile() && extname(canonical).toLowerCase() === '.tq') format = 'tq';
    else
      throw new ServerError(
        400,
        'invalid_model',
        'Expected a TQ/GGUF file or a safetensors model directory',
      );
    const manifest = await this.files(canonical);
    const shard = format === 'gguf' ? ggufShard(basename(canonical)) : null;
    if (shard) canonical = manifest[0]!.path;
    const id = createHash('sha256').update(`local:${canonical}`).digest('hex').slice(0, 24);
    const record: ModelRecord = {
      id,
      name: name?.trim() || shard?.stem || basename(canonical, extname(canonical)),
      path: canonical,
      source: 'local',
      format,
      bytes: manifest.reduce((sum, file) => sum + file.bytes, 0),
    };
    this.database.connection
      .prepare(
        'INSERT INTO models(id,record) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record',
      )
      .run(id, JSON.stringify(record));
    const existing = this.instances.get(id);
    if (existing) existing.updateRecord(record);
    return this.object(record);
  }

  aliases(): Array<{ alias: string; modelId: string }> {
    return this.database.connection
      .prepare('SELECT alias,model_id AS modelId FROM model_aliases ORDER BY alias')
      .all() as Array<{ alias: string; modelId: string }>;
  }

  async setAlias(alias: string, id: string): Promise<void> {
    if (!/^[\w][\w./:-]{0,127}$/.test(alias))
      throw new ServerError(
        400,
        'invalid_alias',
        'Alias must contain 1–128 letters, numbers, _, ., /, :, or -',
      );
    const model = await this.get(id);
    const conflict = this.records().find(
      (item) => (item.id === alias || item.name === alias) && item.id !== model.id,
    );
    if (conflict)
      throw new ServerError(409, 'alias_conflict', 'Alias conflicts with another model identity');
    const current = this.database.connection
      .prepare('SELECT model_id FROM model_aliases WHERE alias=?')
      .get(alias) as { model_id: string } | undefined;
    if (current && current.model_id !== model.id)
      throw new ServerError(409, 'alias_conflict', 'Alias already belongs to another model');
    this.database.connection
      .prepare(
        'INSERT INTO model_aliases(alias,model_id) VALUES(?,?) ON CONFLICT(alias) DO UPDATE SET model_id=excluded.model_id',
      )
      .run(alias, model.id);
  }

  removeAlias(alias: string): void {
    this.database.connection.prepare('DELETE FROM model_aliases WHERE alias=?').run(alias);
  }

  settings(id: string): LoadOptions {
    const row = this.database.connection
      .prepare('SELECT settings FROM models WHERE id=?')
      .get(id) as { settings: string } | undefined;
    if (!row) throw new ServerError(404, 'model_not_found', 'Model is no longer registered');
    return JSON.parse(row.settings) as LoadOptions;
  }

  saveSettings(id: string, settings: LoadOptions): void {
    this.database.connection
      .prepare('UPDATE models SET settings=? WHERE id=?')
      .run(JSON.stringify(settings), id);
  }

  configuration(): ModelsConfiguration {
    const settings = this.database.getSetting<ModelsConfiguration>('modelsConfiguration', {
      defaults: {},
      maxModels: this.options.maxInstances ?? 1,
      maxRequests: this.options.maxRequests ?? 1,
      memoryBudgetBytes: this.options.memoryBudgetBytes ?? null,
      preferRemote: true,
      localFallback: true,
    });
    return { ...settings, maxRequests: Math.min(32, settings.maxRequests) };
  }

  configure(input: Partial<ModelsConfiguration>): ModelsConfiguration {
    const allowed = new Set([
      'defaults',
      'maxModels',
      'maxRequests',
      'memoryBudgetBytes',
      'preferRemote',
      'localFallback',
    ]);
    for (const key of Object.keys(input))
      if (!allowed.has(key))
        throw new ServerError(400, 'unknown_configuration', `Unknown configuration: ${key}`);
    const next = { ...this.configuration(), ...input };
    if (!next.defaults || typeof next.defaults !== 'object' || Array.isArray(next.defaults))
      throw new ServerError(
        400,
        'invalid_configuration',
        'Defaults must be a model settings object',
      );
    new Model(this, { id: '', name: '', source: 'local', bytes: 0 }).validateSettings(
      next.defaults,
    );
    for (const key of ['maxModels', 'maxRequests'] as const)
      if (!Number.isSafeInteger(next[key]) || next[key] < 1 || next[key] > (key === 'maxRequests' ? 32 : 1024))
        throw new ServerError(400, 'invalid_configuration', `${key} must be 1–${key === 'maxRequests' ? 32 : 1024}`);
    if (
      next.memoryBudgetBytes !== null &&
      (!Number.isSafeInteger(next.memoryBudgetBytes) || next.memoryBudgetBytes < 1)
    )
      throw new ServerError(
        400,
        'invalid_configuration',
        'Memory budget must be a positive byte count or null',
      );
    for (const key of ['preferRemote', 'localFallback'] as const)
      if (typeof next[key] !== 'boolean')
        throw new ServerError(400, 'invalid_configuration', `${key} must be boolean`);
    if (
      this.reservations.size ||
      [...this.instances.values()].some(
        (model) => model.describe().activeRequests || model.transitioning,
      )
    )
      throw new ServerError(
        409,
        'models_busy',
        'Unload models before changing global model configuration',
      );
    this.database.setSetting('modelsConfiguration', next);
    return next;
  }

  effectiveSettings(id: string): LoadOptions {
    return { ...this.policy.defaults(), ...this.configuration().defaults, ...this.settings(id) };
  }

  plannedReservation(id: string, requested?: number): number | null {
    this.assertOpen();
    const policy = this.configuration();
    const others = [...this.reservations].filter(([modelId]) => modelId !== id);
    if (others.length >= policy.maxModels)
      throw new ServerError(409, 'model_capacity', 'Unload a model before loading another');
    const total = others.reduce<number>((sum, [, size]) => sum + (size ?? 0), 0);
    const bytes =
      requested ??
      (policy.memoryBudgetBytes === null
        ? null
        : Math.floor((policy.memoryBudgetBytes - total) / (policy.maxModels - others.length)));
    if (
      policy.memoryBudgetBytes !== null &&
      (bytes === null || bytes < 1 || total + bytes > policy.memoryBudgetBytes)
    )
      throw new ServerError(
        409,
        'model_memory_budget',
        'Model memory reservation exceeds the configured budget',
      );
    return bytes;
  }

  reserve(id: string, requested?: number): number | null {
    const bytes = this.plannedReservation(id, requested);
    if (!this.options.host) this.localReservations.set(id, bytes);
    return bytes;
  }

  release(id: string): void {
    this.localReservations.delete(id);
  }

  recordLog(id: string, entry: { time: string; message: string }): void {
    this.database.connection
      .prepare('INSERT INTO model_logs(model_id,time,message) VALUES(?,?,?)')
      .run(id, entry.time, entry.message);
    this.database.connection
      .prepare('DELETE FROM model_logs WHERE id <= (SELECT MAX(id)-10000 FROM model_logs)')
      .run();
  }

  logs(id: string): Array<{ time: string; message: string }> {
    const rows = this.database.connection
      .prepare('SELECT time,message FROM model_logs WHERE model_id=? ORDER BY id DESC LIMIT 1000')
      .all(id) as Array<{ time: string; message: string }>;
    return rows.reverse();
  }

  resources(): ModelResources {
    const policy = this.configuration();
    return {
      loadedModels: this.reservations.size,
      maxModels: policy.maxModels,
      reservedMemoryBytes: [...this.reservations.values()].reduce<number>(
        (sum, bytes) => sum + (bytes ?? 0),
        0,
      ),
      unbudgetedModels: [...this.reservations.values()].filter((bytes) => bytes === null).length,
      memoryBudgetBytes: policy.memoryBudgetBytes,
    };
  }

  async inspect(record: ModelRecord, analysis = false, settings = this.effectiveSettings(record.id)): Promise<Record<string, unknown>> {
    if (!record.path)
      throw new ServerError(409, 'remote_model', 'File analysis is available for local models');
    if (!this.options.executable)
      throw new ServerError(
        503,
        'engine_unconfigured',
        'Configure a native engine executable for model analysis',
      );
    try {
      const companions = await this.companionArguments(record, settings);
      if (this.options.host) {
        const args = this.options.runtimeArguments ?? [];
        const config = args.indexOf('--config');
        return await this.options.host.request('model.inspect', {
          path: record.path, include_tensors: true, analysis, companions: companions.filter((_,i) => i % 2 === 1),
          config: config >= 0 ? args[config + 1] : undefined,
        });
      }
      const result = await execute(
        this.options.executable,
        [
          ...(this.options.runtimeArguments ?? []),
          '--model',
          record.path,
          '--inspect-model-json',
          ...companions,
        ],
        {
          env: { ...process.env, ...this.options.runtimeEnvironment },
          maxBuffer: 16 * 1024 * 1024,
          timeout: 30_000,
          windowsHide: true,
        },
      );
      const value: unknown = JSON.parse(result.stdout);
      if (!value || typeof value !== 'object' || Array.isArray(value))
        throw new Error('Inspector returned invalid metadata');
      return value as Record<string, unknown>;
    } catch (error) {
      throw new ServerError(
        422,
        'model_inspection_failed',
        error instanceof Error ? error.message : String(error),
      );
    }
  }

  async companionArguments(record: ModelRecord, settings: LoadOptions): Promise<string[]> {
    if (!settings.companionPaths?.length && !settings.mtpModelId) return [];
    if (record.format !== 'gguf')
      throw new ServerError(
        422,
        'companion_unsupported',
        'External GGUF companions require a GGUF model',
      );
    const paths = new Set<string>();
    if (settings.mtpModelId) {
      if (settings.draftModelId)
        throw new ServerError(400, 'conflicting_drafts', 'Select either native MTP or an external draft model');
      const head = this.record(settings.mtpModelId);
      if (!head?.path || head.source !== 'local' || head.format !== 'gguf' || head.id === record.id)
        throw new ServerError(400, 'invalid_mtp_model', 'Native MTP requires a separate registered GGUF head');
      if (!isNativeMtpHead(await this.inspect(head, false, {})))
        throw new ServerError(422, 'invalid_mtp_model', 'The selected checkpoint is not a native MTP head');
      paths.add(await realpath(head.path));
    }
    for (const path of settings.companionPaths ?? []) {
      const canonical = await realpath(path),
        info = await stat(canonical);
      const registered = this.records().some(
        (item) => item.path && (item.path === canonical || inside(item.path, canonical)),
      );
      const rooted = await Promise.all(
        this.options.roots.map(async (root) => {
          const canonicalRoot = await realpath(root).catch(() => undefined);
          return canonicalRoot !== undefined && inside(canonicalRoot, canonical);
        }),
      );
      if (!registered && !rooted.some(Boolean))
        throw new ServerError(
          403,
          'companion_unregistered',
          'Register the table model or its directory before using it as a companion',
        );
      if (canonical === record.path)
        throw new ServerError(400, 'invalid_companion', 'Model cannot be its own table companion');
      if (info.isDirectory()) {
        if (!(await readdir(canonical)).some((name) => /\.(safetensors|tq)$/.test(name)))
          throw new ServerError(400, 'invalid_companion', 'Companion folder has no table files');
      } else if (!info.isFile() || !['.gguf', '.tq'].includes(extname(canonical).toLowerCase()))
        throw new ServerError(
          400,
          'invalid_companion',
          'Select a GGUF table, TQ shard, or table folder',
        );
      paths.add(canonical);
    }
    return [...paths].flatMap((path) => ['--gguf-companion', path]);
  }

  async files(path: string): Promise<FileEntry[]> {
    const info = await lstat(path);
    if (info.isSymbolicLink())
      throw new ServerError(409, 'model_symlink', 'Model deletion does not follow symbolic links');
    if (info.isDirectory()) {
      const result: FileEntry[] = [];
      for (const entry of await readdir(path))
        result.push(...(await this.files(join(path, entry))));
      return [...new Map(result.map((file) => [file.path, file])).values()];
    }
    if (!info.isFile())
      throw new ServerError(409, 'model_file_type', 'Model contains a non-regular file');
    const match = extname(path).toLowerCase() === '.gguf' ? ggufShard(basename(path)) : null;
    if (match) {
      const result: FileEntry[] = [];
      for (let index = 1; index <= match.count; index++) {
        const shard = join(
          dirname(path),
          `${match.stem}-${String(index).padStart(5, '0')}-of-${match.total}${match.extension}`,
        );
        const item = await lstat(shard).catch(error => {
          if ((error as NodeJS.ErrnoException).code === 'ENOENT')
            throw new ServerError(409, 'model_shard_missing', 'One or more GGUF shards are missing');
          throw error;
        });
        if (!item.isFile() || item.isSymbolicLink())
          throw new ServerError(
            409,
            'model_shard_missing',
            'Every GGUF shard must be a regular file',
          );
        result.push({ path: shard, bytes: item.size, modified: item.mtimeMs, inode: item.ino });
      }
      return result;
    }
    return [{ path, bytes: info.size, modified: info.mtimeMs, inode: info.ino }];
  }

  async deletion(
    record: ModelRecord,
  ): Promise<{ token: string; files: FileEntry[]; bytes: number }> {
    if (!record.path)
      throw new ServerError(409, 'remote_model', 'Remote model files cannot be deleted locally');
    const path = await realpath(record.path);
    if (path !== record.path)
      throw new ServerError(409, 'model_path_changed', 'Model path changed since registration');
    if (this.options.roots.some((root) => resolve(root) === path))
      throw new ServerError(409, 'model_root', 'Cannot delete a configured model root');
    const files = (await this.files(path)).sort((a, b) => a.path.localeCompare(b.path));
    const token = createHash('sha256')
      .update(JSON.stringify({ id: record.id, files }))
      .digest('hex');
    return { token, files, bytes: files.reduce((sum, file) => sum + file.bytes, 0) };
  }

  async delete(record: ModelRecord, token: string): Promise<void> {
    const plan = await this.deletion(record);
    const expected = Buffer.from(plan.token);
    const actual = Buffer.from(token);
    if (actual.length !== expected.length || !timingSafeEqual(expected, actual))
      throw new ServerError(409, 'deletion_changed', 'Deletion confirmation is stale');
    const overlap = this.records().filter(
      (other) =>
        other.id !== record.id &&
        other.path &&
        plan.files.some((file) => file.path === other.path || inside(other.path!, file.path)),
    );
    if (overlap.length)
      throw new ServerError(
        409,
        'model_files_shared',
        'Other registered models reference these files',
      );
    for (const other of this.records().filter((item) => item.id !== record.id)) {
      const settings = this.effectiveSettings(other.id);
      if (settings.jevModelId === record.id || settings.draftModelId === record.id || settings.mtpModelId === record.id)
        throw new ServerError(409, 'model_files_shared', 'Remove the model pairing before deleting these files');
      for (const companion of settings.companionPaths ?? []) {
        const path = await realpath(companion).catch(() => undefined);
        if (path && plan.files.some((file) => file.path === path || inside(path, file.path)))
          throw new ServerError(
            409,
            'model_files_shared',
            'Another model uses these companion tables',
          );
      }
    }
    const directory = (await lstat(record.path!)).isDirectory();
    for (const file of plan.files) {
      const current = await lstat(file.path);
      if (
        !current.isFile() ||
        current.isSymbolicLink() ||
        current.ino !== file.inode ||
        current.mtimeMs !== file.modified ||
        current.size !== file.bytes
      )
        throw new ServerError(409, 'deletion_changed', 'Model files changed during deletion');
      await rm(file.path);
    }
    if (directory) await this.removeEmptyDirectories(record.path!);
    this.database.connection.prepare('DELETE FROM models WHERE id=?').run(record.id);
    this.instances.delete(record.id);
  }

  private async removeEmptyDirectories(path: string): Promise<void> {
    for (const entry of await readdir(path, { withFileTypes: true })) {
      if (!entry.isDirectory() || entry.isSymbolicLink())
        throw new ServerError(409, 'deletion_changed', 'New files appeared during deletion');
      await this.removeEmptyDirectories(join(path, entry.name));
    }
    await rmdir(path);
  }

  async listNodes(
    refresh = false,
  ): Promise<
    Array<RemoteNode & { health?: { healthy: boolean; error?: string; checkedAt: string } }>
  > {
    const nodes = (
      this.database.connection.prepare('SELECT record FROM model_nodes').all() as Array<{
        record: string;
      }>
    ).map((row) => JSON.parse(row.record) as RemoteNode);
    if (refresh)
      await Promise.all(nodes.filter((node) => node.enabled).map((node) => this.refreshNode(node)));
    return nodes.map((node) => ({ ...node, health: this.remoteHealth.get(node.id) }));
  }

  saveNode(input: Omit<RemoteNode, 'id'> & { id?: string }): RemoteNode {
    if (
      typeof input.name !== 'string' ||
      !input.name.trim() ||
      input.name.length > 128 ||
      typeof input.enabled !== 'boolean'
    )
      throw new ServerError(
        400,
        'invalid_node',
        'Node requires a name and a boolean enabled setting',
      );
    if (
      input.id !== undefined &&
      (typeof input.id !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(input.id))
    )
      throw new ServerError(400, 'invalid_node', 'Invalid node ID');
    if (
      input.models !== undefined &&
      (!input.models ||
        typeof input.models !== 'object' ||
        Array.isArray(input.models) ||
        Object.entries(input.models).some(
          ([id, target]) =>
            !this.record(id) || typeof target !== 'string' || !target || target.length > 256,
        ))
    )
      throw new ServerError(
        400,
        'invalid_node_mapping',
        'Mappings must connect registered model IDs to remote model IDs',
      );
    let url: URL;
    try {
      url = new URL(input.url);
    } catch {
      throw new ServerError(400, 'invalid_node_url', 'Remote node URL is invalid');
    }
    if (
      !['http:', 'https:'].includes(url.protocol) ||
      url.username ||
      url.password ||
      url.search ||
      url.hash
    )
      throw new ServerError(
        400,
        'invalid_node_url',
        'Use an HTTP(S) node URL without credentials, query, or fragment',
      );
    if (input.keyEnvironment && !/^[A-Za-z_][A-Za-z0-9_]*$/.test(input.keyEnvironment))
      throw new ServerError(
        400,
        'invalid_key_environment',
        'Invalid credential environment variable',
      );
    const node: RemoteNode = {
      ...input,
      id: input.id ?? randomUUID(),
      url: url.href.replace(/\/$/, ''),
    };
    this.database.connection
      .prepare(
        'INSERT INTO model_nodes(id,record) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record',
      )
      .run(node.id, JSON.stringify(node));
    this.remoteHealth.delete(node.id);
    return node;
  }

  removeNode(id: string): void {
    if ((this.remoteActive.get(id) ?? 0) > 0)
      throw new ServerError(409, 'node_busy', 'Remote node has active requests');
    const modelIds = this.records()
      .filter((record) => record.nodeId === id)
      .map((record) => record.id);
    this.database.transaction(() => {
      for (const modelId of modelIds)
        this.database.connection.prepare('DELETE FROM models WHERE id=?').run(modelId);
      this.database.connection.prepare('DELETE FROM model_nodes WHERE id=?').run(id);
    });
    for (const modelId of modelIds) {
      this.instances.get(modelId)?.invalidate();
      this.instances.delete(modelId);
    }
    this.remoteHealth.delete(id);
  }

  node(id: string): RemoteNode {
    const row = this.database.connection
      .prepare('SELECT record FROM model_nodes WHERE id=?')
      .get(id) as { record: string } | undefined;
    if (!row) throw new ServerError(404, 'node_not_found', 'Remote node no longer exists');
    const node = JSON.parse(row.record) as RemoteNode;
    if (!node.enabled) throw new ServerError(503, 'node_disabled', 'Remote node is disabled');
    return node;
  }

  headers(node: RemoteNode): Record<string, string> {
    const headers: Record<string, string> = { 'content-type': 'application/json' };
    if (node.keyEnvironment) {
      const key = process.env[node.keyEnvironment];
      if (!key)
        throw new ServerError(
          503,
          'node_credentials_missing',
          `Missing remote credential environment variable: ${node.keyEnvironment}`,
        );
      headers.authorization = `Bearer ${key}`;
    }
    return headers;
  }

  private async refreshNode(node: RemoteNode): Promise<void> {
    try {
      const response = await fetch(`${node.url}/api/models`, {
        headers: this.headers(node),
        signal: AbortSignal.timeout(10_000),
        redirect: 'error',
      });
      if (!response.ok) throw new Error(`Remote models returned HTTP ${response.status}`);
      const value: unknown = await response.json();
      const items =
        value && typeof value === 'object' && !Array.isArray(value)
          ? (value as Record<string, unknown>).models
          : undefined;
      if (!Array.isArray(items)) throw new Error('Remote model list is invalid');
      if (items.length > 10000) throw new Error('Remote model list is too large');
      const current = new Set<string>();
      for (const item of items) {
        if (!item || typeof item.id !== 'string' || typeof item.name !== 'string')
          throw new Error('Remote model identity is invalid');
        const record: ModelRecord = {
          id: createHash('sha256')
            .update(`remote:${node.id}:${item.id}`)
            .digest('hex')
            .slice(0, 24),
          name: item.name,
          source: 'remote',
          nodeId: node.id,
          remoteId: item.id,
          bytes: 0,
        };
        if (current.has(record.id)) throw new Error('Remote model identities are duplicated');
        current.add(record.id);
        this.database.connection
          .prepare(
            'INSERT INTO models(id,record) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record',
          )
          .run(record.id, JSON.stringify(record));
        this.instances.get(record.id)?.updateRecord(record);
      }
      for (const record of this.records().filter(
        (item) => item.nodeId === node.id && !current.has(item.id),
      )) {
        if (this.instances.get(record.id)?.describe().activeRequests) continue;
        this.database.connection.prepare('DELETE FROM models WHERE id=?').run(record.id);
        this.instances.get(record.id)?.invalidate();
        this.instances.delete(record.id);
      }
      this.remoteHealth.set(node.id, { healthy: true, checkedAt: new Date().toISOString() });
    } catch (error) {
      this.remoteHealth.set(node.id, {
        healthy: false,
        error: error instanceof Error ? error.message : String(error),
        checkedAt: new Date().toISOString(),
      });
    }
  }

  async candidates(id: string): Promise<Array<{ node: RemoteNode; modelId: string }>> {
    if (!this.configuration().preferRemote) return [];
    return (await this.listNodes())
      .filter((node) => node.enabled && node.models?.[id] && node.health?.healthy !== false)
      .sort((a, b) => (this.remoteActive.get(a.id) ?? 0) - (this.remoteActive.get(b.id) ?? 0))
      .map((node) => ({ node, modelId: node.models![id]! }));
  }

  useNode(id: string): void {
    this.remoteActive.set(id, (this.remoteActive.get(id) ?? 0) + 1);
  }
  releaseNode(id: string): void {
    this.remoteActive.set(id, Math.max(0, (this.remoteActive.get(id) ?? 1) - 1));
  }

  profiles(): Array<{ id: string; name: string; modelId: string; options: LoadOptions }> {
    return (
      this.database.connection
        .prepare('SELECT id,name,model_id,options FROM model_profiles')
        .all() as Array<{ id: string; name: string; model_id: string; options: string }>
    ).map((row) => ({
      id: row.id,
      name: row.name,
      modelId: row.model_id,
      options: JSON.parse(row.options) as LoadOptions,
    }));
  }

  async saveProfile(input: {
    id?: string;
    name: string;
    modelId: string;
    options: LoadOptions;
  }): Promise<string> {
    const model = await this.get(input.modelId);
    model.validateSettings(input.options);
    const id = input.id ?? randomUUID();
    this.database.connection
      .prepare(
        'INSERT INTO model_profiles(id,name,model_id,options) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name,model_id=excluded.model_id,options=excluded.options',
      )
      .run(id, input.name, model.id, JSON.stringify(input.options));
    return id;
  }

  deleteProfile(id: string): void {
    this.database.connection.prepare('DELETE FROM model_profiles WHERE id=?').run(id);
  }

  recordMetrics(modelId: string, usage: unknown, metrics: unknown): void {
    this.database.connection
      .prepare('INSERT INTO model_metrics(model_id,created_at,usage,metrics) VALUES(?,?,?,?)')
      .run(
        modelId,
        new Date().toISOString(),
        JSON.stringify(usage ?? null),
        JSON.stringify(metrics ?? null),
      );
  }

  async reclaimPrefixSpace(directory: string, required: number): Promise<void> {
    const cache = this.options.cacheDirectory;
    if (!cache || required <= 0) return;
    const [target, source] = await Promise.all([stat(directory), stat(cache).catch(() => null)]);
    if (!source || target.dev !== source.dev) return;
    for (const entry of await this.list()) {
      if (required <= 0) break;
      if (entry.source !== 'local' || !['unloaded', 'failed'].includes(entry.state)) continue;
      try { required -= (await (await this.get(entry.id)).purgeCache(undefined, required)).releasedBytes; }
      catch (error) { if (!(error instanceof ServerError && error.code === 'model_busy')) throw error; }
    }
  }

  metricTotals(since?: string) {
    if (since !== undefined && !Number.isFinite(Date.parse(since))) throw new ServerError(400, 'invalid_since', 'Use an ISO timestamp');
    return this.database.connection.prepare(`SELECT COUNT(*) AS requests,
      MIN(created_at) AS startedAt,
      COALESCE(SUM(json_extract(usage, '$.prompt_tokens')), 0) AS promptTokens,
      COALESCE(SUM(json_extract(usage, '$.completion_tokens')), 0) AS completionTokens,
      COALESCE(SUM(MAX(0, COALESCE(json_extract(usage, '$.completion_tokens'), 0) - COALESCE(json_extract(metrics, '$.first_step_tokens'), 0))), 0) AS decodeTokens,
      COALESCE(SUM(COALESCE(json_extract(metrics, '$.prefill_tokens'), json_extract(usage, '$.prompt_tokens'))), 0) AS prefillTokens,
      COALESCE(SUM(json_extract(usage, '$.prompt_tokens_details.cached_tokens')), 0) AS cachedTokens,
      COALESCE(SUM(json_extract(metrics, '$.prefill_ms')), 0) AS prefillMs,
      COALESCE(SUM(json_extract(metrics, '$.decode_ms')), 0) AS decodeMs,
      AVG(json_extract(metrics, '$.ttft_ms')) AS ttftMs
      FROM model_metrics WHERE (? IS NULL OR created_at >= ?)`)
      .get(since ?? null, since ?? null);
  }

  metrics(modelId?: string, limit = 100): unknown[] {
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 1_000)
      throw new ServerError(400, 'invalid_limit', 'Metric limit must be between 1 and 1000');
    const rows = (
      modelId
        ? this.database.connection
            .prepare('SELECT * FROM model_metrics WHERE model_id=? ORDER BY id DESC LIMIT ?')
            .all(modelId, limit)
        : this.database.connection
            .prepare('SELECT * FROM model_metrics ORDER BY id DESC LIMIT ?')
            .all(limit)
    ) as Array<{
      id: number;
      model_id: string;
      created_at: string;
      usage: string;
      metrics: string;
    }>;
    return rows.map((row) => ({
      id: row.id,
      modelId: row.model_id,
      createdAt: row.created_at,
      usage: JSON.parse(row.usage),
      metrics: JSON.parse(row.metrics),
    }));
  }

  async close(): Promise<void> {
    this.closed = true;
    await this.optimizations.close();
    await Promise.all([...this.instances.values()].map((model) => model.unload({ force: true })));
  }
}

function inside(parent: string, child: string): boolean {
  const path = relative(parent, child);
  return (
    path === '' ||
    (!path.startsWith(`..${process.platform === 'win32' ? '\\' : '/'}`) &&
      path !== '..' &&
      !isAbsolute(path))
  );
}
