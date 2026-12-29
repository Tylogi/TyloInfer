import { isNodeUrl, isNodeId, isNodeName } from '../../contracts/rules/network.ts';
import { isRecord } from '../../contracts/api/protocol.ts';
import type { EngineLogEntry } from '../engine.ts';
import type { GenerationEvent } from '../types.ts';
import type { NativeHost } from '../native-host.ts';
import { createHash, randomUUID, timingSafeEqual } from 'node:crypto';
import { execFile } from 'node:child_process';
import { readdir, realpath, stat } from 'node:fs/promises';
import { basename, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { promisify } from 'node:util';
import { Optimizations } from './optimizations.ts';
import { RequestLifetime, waitWithSignal } from '../wait.ts';
import type { Database } from '../db/database.ts';
import { errorMessage, ServerError } from '../errors.ts';
import { Model, mergeLoadSettings, type LoadOptions, type ModelDescription } from './model.ts';
import {
  MAX_CONCURRENT_REQUESTS,
  supportsYarnArchitecture,
  validateLoadOptions,
} from '../../contracts/rules/load-context.ts';
import { InputBudget } from './admission.ts';
import { ModelPolicy } from './policy.ts';
import type {
  CacheProfile,
  DeletionPlan,
  ModelAlias,
  GgufDetails,
  ModelsConfiguration,
  ModelResources,
  NativeRuntimeStatus,
} from '../../contracts/api/native.ts';
import type { Hardware } from '../hardware.ts';
import {
  checkpoint,
  checkpointEntry,
  checkpointFile,
  missing,
  tqManifest,
  tqSources,
  modelFiles,
  removeModelFiles,
  storageUnavailable,
  validateConfig,
  type FileEntry,
} from './model-files.ts';
import { summarizeInspection } from './analysis.ts';
import type { ModelSummary } from '../../contracts/api/native.ts';

import { modelAliasPattern } from '../../contracts/format/model-aliases.ts';
import { modelComponents } from './components.ts';
import { companionCandidates } from './gguf-companions.ts';

const execute = promisify(execFile);

export interface RealtimeAdapter {
  input(frame: Record<string, unknown>): Promise<Record<string, unknown>[]>;
  output(event: Record<string, unknown>): Promise<Record<string, unknown>[]>;
  close(): Promise<void>;
}

export interface ModelsOptions {
  roots: string[];
  profile?(
    record: ModelRecord,
    inspection: Record<string, unknown>,
    cuda: boolean,
  ): Promise<CacheProfile | null>;
  realtime?(status: NativeRuntimeStatus): Promise<RealtimeAdapter>;
  media?: {
    get(id: string): { mimeType: string; size: number };
    read(id: string, signal?: AbortSignal): Promise<Buffer>;
    extractDocument(
      id: string,
      options?: { signal?: AbortSignal; verifyCached?: boolean },
    ): Promise<{ text: string }>;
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

type LocalProjector = ModelRecord & { path: string };

export interface ModelRecord {
  signature?: string;
  tqParts?: string[];
  summary?: ModelSummary;
  inspectionError?: string;
  projector?: { signature: string; summary: ModelSummary };
  gguf?: GgufDetails;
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

import type { RemoteNode } from '../../contracts/api/native.ts';
export type { RemoteNode } from '../../contracts/api/native.ts';

import type { ModelProfile } from '../../contracts/api/native.ts';
export type { ModelProfile } from '../../contracts/api/native.ts';

function localModelId(path: string) {
  return createHash('sha256')
    .update('local:' + path)
    .digest('hex')
    .slice(0, 24);
}

// Older catalogs registered shared tables and non-entry shards as models.
function secondaryShard(record: ModelRecord) {
  return record.format === 'tq' && !!record.path && !checkpointEntry(basename(record.path));
}

function isPublicRecord(record: ModelRecord) {
  return !secondaryShard(record) && !record.gguf?.component;
}

// A partial download or unreadable folder must not prevent startup.
function skipUnavailable(error: unknown) {
  if (storageUnavailable(error)) return;
  const code = (error as NodeJS.ErrnoException).code;
  if (
    code &&
    [
      'model_shard_missing',
      'model_component',
      'catalog_entry_removed',
      'model_directory_depth',
      'model_file_type',
      'model_symlink',
      'invalid_model',
    ].includes(code)
  )
    return;
  throw error;
}

function inspectionFailed(error: unknown) {
  return (
    error instanceof RangeError ||
    (error instanceof ServerError && error.code === 'model_inspection_failed')
  );
}

interface ModelListOptions {
  refresh?: boolean;
  includeComponents?: boolean;
}
type RemoteNodeInput = Omit<RemoteNode, 'id' | 'health'> & Partial<Pick<RemoteNode, 'id'>>;
const metricSums = [
  'requests',
  'promptTokens',
  'completionTokens',
  'decodeTokens',
  'prefillTokens',
  'cachedTokens',
  'timedPrefillTokens',
  'timedDecodeTokens',
  'prefillMs',
  'decodeMs',
  'ttftSum',
  'ttftCount',
] as const;
type MetricWindow = Record<(typeof metricSums)[number], number> & {
  startedAt: string | null;
  lastId: number;
};

export class Models {
  private readonly metricWindows: Partial<
    Record<'all' | 'since', MetricWindow & { since?: string }>
  > = {};
  readonly policy: ModelPolicy;
  readonly inputBudget = new InputBudget();
  readonly database: Database;
  readonly optimizations: Optimizations;
  readonly options: ModelsOptions;
  private readonly configuredRoots: Set<string>;
  private instances = new Map<string, Model>();
  private localReservations = new Map<string, number | null>();
  private get reservations() {
    return this.options.host?.reservations ?? this.localReservations;
  }
  private refreshJob?: { pending: Promise<void>; scope: RequestLifetime; readers: number };
  private readonly lifetime = new AbortController();
  private readonly catalogWrites = new Set<Promise<unknown>>();
  private initialized = false;
  private closed = false;
  private remoteActive = new Map<string, number>();
  private readonly nodeRefreshes = new Map<
    string,
    { scope: RequestLifetime; pending: Promise<void> }
  >();
  private remoteHealth = new Map<string, RemoteNode['health']>();

  constructor(database: Database, options: ModelsOptions) {
    this.database = database;
    this.configuredRoots = new Set(options.roots.map((root) => resolve(root)));
    this.optimizations = new Optimizations(options);
    this.options = {
      ...options,
      roots: [
        ...new Set([...this.configuredRoots, ...database.getSetting<string[]>('modelRoots', [])]),
      ],
    };
    for (const [name, value] of Object.entries({
      maxInstances: options.maxInstances,
      maxRequests: options.maxRequests,
    })) {
      if (value !== undefined && (!Number.isSafeInteger(value) || value < 1))
        throw new ServerError(400, 'invalid_configuration', `${name} must be a positive integer`);
    }
    if (options.maxRequests !== undefined && options.maxRequests > MAX_CONCURRENT_REQUESTS)
      throw new ServerError(400, 'invalid_configuration', 'maxRequests must be 1–32');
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

  async list(options: ModelListOptions = {}, signal?: AbortSignal): Promise<ModelDescription[]> {
    this.assertOpen();
    signal?.throwIfAborted();
    if (!this.initialized || options.refresh) await this.refresh(signal);
    signal?.throwIfAborted();
    return this.records()
      .filter((record) =>
        options.includeComponents ? !secondaryShard(record) : isPublicRecord(record),
      )
      .map((record) => this.object(record).describe())
      .sort((a, b) => a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
  }

  private publicCatalog() {
    const records = new Map(this.records().map((record) => [record.id, record]));
    // Null marks a selector claimed by different targets, including legacy or discovered records.
    const names = new Map<string, ModelRecord | null>();
    const add = (name: string, record?: ModelRecord) => {
      if (!record || records.has(name) || !isPublicRecord(record)) return;
      const existing = names.get(name);
      names.set(name, existing === undefined || existing?.id === record.id ? record : null);
    };
    for (const record of records.values()) add(record.name, record);
    for (const { alias, modelId } of this.aliases()) add(alias, records.get(modelId));
    return names;
  }

  async listPublicNames(signal?: AbortSignal): Promise<string[]> {
    this.assertOpen();
    signal?.throwIfAborted();
    if (!this.initialized) await this.refresh(signal);
    signal?.throwIfAborted();
    return [...this.publicCatalog()]
      .flatMap(([name, record]) => (record ? [name] : []))
      .sort((a, b) => a.localeCompare(b) || (a < b ? -1 : a > b ? 1 : 0));
  }

  assertOpen(): void {
    if (this.closed) throw new ServerError(503, 'models_closed', 'Models are shutting down');
  }

  async get(
    selector: string,
    signal?: AbortSignal,
    scope: 'internal' | 'public' = 'internal',
  ): Promise<Model> {
    this.assertOpen();
    signal?.throwIfAborted();
    if (!this.initialized) await this.refresh(signal);
    signal?.throwIfAborted();
    const exact = scope === 'internal' ? this.record(selector) : undefined;
    const record = exact ?? this.publicCatalog().get(selector);
    if (record === null)
      throw new ServerError(409, 'ambiguous_model', 'Use a unique model name or alias');
    if (!record) throw new ServerError(404, 'model_not_found', `Unknown model: ${selector}`);
    if (secondaryShard(record))
      throw new ServerError(422, 'model_component', 'Load the main checkpoint for this TQ shard');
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
    const rows = this.database.connection.prepare('SELECT record FROM models').all();
    return rows.map((row) => JSON.parse(row.record as string) as ModelRecord);
  }

  private writeRecord(record: ModelRecord): void {
    this.database.connection
      .prepare(
        'INSERT INTO models(id,record) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record',
      )
      .run(record.id, JSON.stringify(record));
  }

  private saveRecord(record: ModelRecord): void {
    this.writeRecord(record);
    this.instances.get(record.id)?.updateRecord(record);
  }

  private forget(id: string): void {
    this.instances.get(id)?.invalidate();
    this.instances.delete(id);
  }

  private record(id: string): ModelRecord | undefined {
    const row = this.database.connection.prepare('SELECT record FROM models WHERE id=?').get(id) as
      { record: string } | undefined;
    return row ? (JSON.parse(row.record) as ModelRecord) : undefined;
  }

  private async catalogWrite<T>(operation: () => Promise<T>): Promise<T> {
    this.assertOpen();
    const pending = operation();
    this.catalogWrites.add(pending);
    try {
      return await pending;
    } finally {
      this.catalogWrites.delete(pending);
    }
  }

  async refresh(signal?: AbortSignal): Promise<void> {
    this.assertOpen();
    signal?.throwIfAborted();
    while (this.refreshJob?.scope.signal.aborted) {
      // Let the abandoned scan finish its current write before retrying.
      await waitWithSignal(
        this.refreshJob.pending.catch(() => {}),
        signal,
      );
      this.assertOpen();
      signal?.throwIfAborted();
    }
    if (!this.refreshJob) {
      const scope = new RequestLifetime(this.lifetime.signal);
      const pending = this.catalogWrite(() => this.scan(scope.signal)).finally(() => {
        scope[Symbol.dispose]();
        this.refreshJob = undefined;
      });
      this.refreshJob = { pending, scope, readers: 0 };
    }
    const job = this.refreshJob;
    job.readers++;
    try {
      await waitWithSignal(job.pending, signal);
    } finally {
      if (!--job.readers && signal?.aborted && job === this.refreshJob)
        job.scope.abort(signal.reason);
    }
  }

  private saveRoots(roots: string[]): void {
    this.database.setSetting('modelRoots', roots);
    this.options.roots = [...new Set([...this.configuredRoots, ...roots])];
  }

  private async pruneMissing(): Promise<void> {
    const removed = new Set<string>();
    for (const root of this.database.getSetting<string[]>('modelRoots', [])) {
      if (await missing(root, 'directory')) removed.add(root);
    }
    if (removed.size) {
      this.saveRoots(
        this.database.getSetting<string[]>('modelRoots', []).filter((root) => !removed.has(root)),
      );
    }
    const removedRoots = [...removed];
    for (const record of this.records()) {
      const path = record.path;
      if (
        !path ||
        (!removedRoots.some((root) => inside(root, path)) &&
          !(await missing(path, record.format === 'safetensors' ? 'directory' : 'file')))
      )
        continue;
      const model = this.instances.get(record.id);
      const state = model?.describe();
      if (
        model?.transitioning ||
        state?.activeRequests ||
        (state && !['unloaded', 'failed'].includes(state.state))
      )
        continue;
      const result = this.database.connection
        .prepare('DELETE FROM models WHERE id=? AND record=?')
        .run(record.id, JSON.stringify(record));
      if (result.changes) this.forget(record.id);
    }
  }

  private async scan(signal: AbortSignal): Promise<void> {
    await this.pruneMissing();
    for (const root of this.options.roots) {
      if (this.closed) return;
      signal.throwIfAborted();
      try {
        await this.scanDirectory(await realpath(root), 0, true, signal);
      } catch (error) {
        skipUnavailable(error);
      }
    }
    // A file registered directly need not belong to a discovery root.
    for (const { path } of this.records()) {
      if (this.closed) return;
      if (!path || this.options.roots.some((root) => inside(root, path))) continue;
      signal.throwIfAborted();
      if ((await realpath(path).catch(() => null)) === path)
        await this.registerFile(path, undefined, signal).catch(skipUnavailable);
    }
    // A completed write may finish as shutdown begins. Do not start a new
    // companion scan or turn an already committed update into an error.
    if (this.closed) return;
    await this.linkCompanions(signal);
    signal.throwIfAborted();
    this.initialized = true;
  }

  discover(directory: string): Promise<ModelDescription[]> {
    return this.catalogWrite(() => this.discoverDirectory(directory));
  }

  private async discoverDirectory(directory: string): Promise<ModelDescription[]> {
    await this.pruneMissing();
    const canonical = await realpath(directory);
    if (!(await stat(canonical)).isDirectory())
      throw new ServerError(400, 'model_directory', 'Expected a model directory');
    await this.scanDirectory(canonical, 0);
    await this.linkCompanions();
    const roots = this.database.getSetting<string[]>('modelRoots', []);
    if (!roots.includes(canonical)) this.saveRoots([...roots, canonical]);
    return this.records()
      .filter((record) => record.path && inside(canonical, record.path) && !secondaryShard(record))
      .map((record) => this.object(record).describe());
  }

  private async scanDirectory(
    directory: string,
    depth: number,
    automatic = false,
    signal = this.lifetime.signal,
  ): Promise<void> {
    signal.throwIfAborted();
    if (depth > 32)
      throw new ServerError(
        400,
        'model_directory_depth',
        'Model directory nesting exceeds 32 levels',
      );
    const entries = await readdir(directory, { withFileTypes: true });
    if (
      entries.some((e) => e.isFile() && e.name === 'config.json') &&
      entries.some((e) => e.isFile() && e.name.endsWith('.safetensors'))
    ) {
      try {
        await this.registerFile(directory, undefined, signal);
      } catch (error) {
        if (!automatic) throw error;
        skipUnavailable(error);
      }
    }
    for (const entry of entries) {
      if (this.closed) return;
      signal.throwIfAborted();
      if (entry.name.startsWith('.') || entry.isSymbolicLink()) continue;
      const path = join(directory, entry.name);
      try {
        if (entry.isDirectory()) await this.scanDirectory(path, depth + 1, automatic, signal);
        else if (entry.isFile() && checkpointEntry(entry.name))
          await this.registerFile(path, undefined, signal);
      } catch (error) {
        // Incomplete shard sets can coexist with usable checkpoints during downloads.
        if (error instanceof ServerError && error.code === 'model_shard_missing') continue;
        if (!automatic) throw error;
        skipUnavailable(error);
      }
    }
  }

  register(path: string, name?: string): Promise<Model> {
    return this.catalogWrite(async () => {
      const model = await this.registerFile(path, name, this.lifetime.signal, { explicit: true });
      await this.linkCompanions();
      return model;
    });
  }

  private needsYarnInspection(summary: ModelSummary): boolean {
    return (
      !!this.options.executable &&
      !Object.hasOwn(summary, 'yarn') &&
      supportsYarnArchitecture(summary.architecture)
    );
  }

  private async registerFile(
    path: string,
    name: string | undefined,
    signal: AbortSignal,
    { explicit = false, retry = true }: { explicit?: boolean; retry?: boolean } = {},
  ): Promise<Model> {
    signal.throwIfAborted();
    const {
      path: canonical,
      name: defaultName,
      format,
      manifest,
      selectedPart,
    } = await checkpoint(path);
    const id = localModelId(canonical);
    const checkSelection = (record: ModelRecord) => {
      if (selectedPart && !record.tqParts?.includes(selectedPart))
        throw new ServerError(
          409,
          'model_shard_missing',
          'Selected shard does not belong to this TQ checkpoint',
        );
    };
    const previous = this.record(id);
    // Inspection can overlap a refresh, a manual registration or removal.
    // Compare and publish synchronously on the catalog owner, without holding
    // a transaction across filesystem or worker calls.
    const before = JSON.stringify(previous);
    const checkName = (record: ModelRecord) => {
      if (explicit && isPublicRecord(record) && (!previous || name?.trim()))
        this.checkIdentity(record.name, record.id, 'model_name_conflict');
    };
    const publish = (record: ModelRecord, save = true) => {
      const current = this.record(id);
      if (JSON.stringify(current) !== before) {
        if (!current)
          throw new ServerError(
            409,
            'catalog_entry_removed',
            'Model was removed during inspection',
          );
        // Reinspect a conflicting revision once. Companion-only updates belong to the current row.
        if (
          retry &&
          (current.signature !== record.signature ||
            JSON.stringify(current.summary) !== JSON.stringify(record.summary))
        )
          return this.registerFile(
            path,
            current.name === (previous?.name ?? defaultName) ? name : undefined,
            signal,
            { explicit, retry: false },
          );
        checkSelection(current);
        // A scan may have registered this same revision while the explicit
        // import was reading it. Preserve a concurrent manual rename.
        if (
          name?.trim() &&
          current.signature === record.signature &&
          current.name === (previous?.name ?? defaultName) &&
          current.name !== name.trim()
        ) {
          current.name = name.trim();
          checkName(current);
          this.saveRecord(current);
        }
        return this.object(current);
      }
      checkSelection(record);
      checkName(record);
      if (save) this.saveRecord(record);
      return this.object(record);
    };
    const digest = (files: FileEntry[]) =>
      createHash('sha256').update(JSON.stringify(files)).digest('hex');
    let signature = digest(manifest);
    let unavailablePart: Error | undefined;
    if (format === 'tq' && previous?.tqParts) {
      try {
        signature = digest(await tqManifest(manifest[0]!, previous.tqParts));
      } catch (error) {
        skipUnavailable(error);
        // Inspection can locate a moved shared table. Preserve the last complete
        // manifest if it cannot resolve all parts this time.
        unavailablePart =
          error instanceof Error ? error : new Error('Model part unavailable', { cause: error });
      }
    }
    const modelName = name?.trim() || previous?.name || defaultName;
    // Older inspectors classified D1 as a generative LFM3 despite unchanged files.
    const staleDecision =
      previous?.summary?.architecture === 'lfm3' &&
      !previous.summary.structuredDecisions &&
      !previous.summary.decisionInspected &&
      !!this.options.executable;
    if (
      previous?.signature === signature &&
      previous.summary &&
      !staleDecision &&
      !this.needsYarnInspection(previous.summary)
    ) {
      if (previous.name !== modelName) return publish({ ...previous, name: modelName });
      return publish(previous, false);
    }
    if (format === 'safetensors') await validateConfig(canonical);
    const record: ModelRecord = {
      id,
      signature,
      name: modelName,
      path: canonical,
      source: 'local',
      format,
      bytes: manifest.reduce((sum, file) => sum + file.bytes, 0),
    };
    if (unavailablePart && !this.options.executable) throw unavailablePart;
    if (this.options.executable) {
      try {
        const inspection = await this.inspect(record, false, {}, signal);
        if (format === 'gguf')
          record.gguf = { shards: manifest.length, ...modelComponents(inspection) };
        if (format === 'tq') {
          record.tqParts = tqSources(canonical, inspection.paths);
          if (record.tqParts) {
            const files = await tqManifest(manifest[0]!, record.tqParts);
            record.signature = digest(files);
            record.bytes = files.reduce((sum, file) => sum + file.bytes, 0);
          }
        }
        record.summary = summarizeInspection(inspection, format);
      } catch (error) {
        if (!inspectionFailed(error)) throw error;
        if (unavailablePart) throw unavailablePart;
        record.inspectionError = 'Model metadata could not be read';
      }
    } else record.inspectionError = 'No model inspector configured';
    return publish(record);
  }

  private async linkCompanions(signal = this.lifetime.signal) {
    signal.throwIfAborted();
    for (const { model, mtpIds, projectors } of companionCandidates(this.records())) {
      const candidate = projectors.length === 1 ? projectors[0] : undefined;
      const projector = candidate && (await this.projectorSummary(model, candidate, signal));
      const gguf = {
        ...model.gguf,
        mtpIds: mtpIds.length ? mtpIds : undefined,
        projectorId: projector ? candidate?.id : undefined,
      };
      const updated = { ...model, gguf, projector };
      const before = JSON.stringify(model);
      const after = JSON.stringify(updated);
      if (before === after) continue;
      const result = this.database.connection
        .prepare('UPDATE models SET record=? WHERE id=? AND record=?')
        .run(after, model.id, before);
      if (result.changes) this.instances.get(model.id)?.updateRecord(updated);
    }
  }

  private async projectorSummary(
    model: ModelRecord,
    projector: LocalProjector,
    signal: AbortSignal,
  ) {
    const signature = projector.signature;
    if (!signature || (await realpath(projector.path).catch(() => null)) !== projector.path) return;
    if (
      model.projector?.signature === signature &&
      !this.needsYarnInspection(model.projector.summary)
    )
      return model.projector;
    try {
      const inspection = await this.inspect(
        model,
        false,
        { companionPaths: [projector.path] },
        signal,
      );
      const config = inspection.config as Record<string, unknown> | undefined;
      if (config?.vision_config && model.gguf) {
        const summary = summarizeInspection(inspection, model.format);
        return { signature, summary: { ...summary, shards: model.gguf.shards } };
      }
    } catch (error) {
      // The optional projector may disappear during a rescan.
      if (
        !inspectionFailed(error) &&
        !(error instanceof ServerError && error.code === 'companion_missing')
      )
        throw error;
    }
  }

  aliases(): ModelAlias[] {
    return this.database.connection
      .prepare('SELECT alias,model_id AS modelId FROM model_aliases ORDER BY alias')
      .all()
      .map(({ alias, modelId }) => {
        if (typeof alias !== 'string' || typeof modelId !== 'string')
          throw new Error('Invalid stored model alias');
        return { alias, modelId };
      });
  }

  private checkIdentity(name: string, id: string, code: string) {
    const records = this.records();
    const publicIds = new Set(records.filter(isPublicRecord).map((item) => item.id));
    if (
      name === id ||
      records.some(
        (item) =>
          item.id === name || (publicIds.has(item.id) && item.name === name && item.id !== id),
      ) ||
      this.aliases().some(
        (item) => item.alias === name && item.modelId !== id && publicIds.has(item.modelId),
      )
    )
      throw new ServerError(409, code, 'Name or alias conflicts with a model identity');
  }

  async setAlias(alias: string, id: string): Promise<void> {
    if (!modelAliasPattern.test(alias))
      throw new ServerError(
        400,
        'invalid_alias',
        'Alias must contain 1–128 letters, numbers, _, ., /, :, or -',
      );
    const model = await this.get(id);
    model.assertStandalone();
    this.checkIdentity(alias, model.id, 'alias_conflict');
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
    return { ...settings, maxRequests: Math.min(MAX_CONCURRENT_REQUESTS, settings.maxRequests) };
  }

  // Only instantiated workers can own live cache budgets. Take the snapshot
  // synchronously so reconfiguration cannot start between validation and use.
  localPolicyTargets(): Model[] {
    const targets: Model[] = [];
    for (const model of this.instances.values()) {
      const state = model.describe();
      if (state.source !== 'local') continue;
      if (
        model.transitioning ||
        state.activeRequests ||
        state.state === 'loading' ||
        state.state === 'unloading'
      )
        throw new ServerError(
          409,
          'models_busy',
          'Wait for active model work before changing memory settings',
        );
      if (state.state === 'loaded') targets.push(model);
    }
    return targets;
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
    validateLoadOptions(next.defaults);
    for (const key of ['maxModels', 'maxRequests'] as const)
      if (
        !Number.isSafeInteger(next[key]) ||
        next[key] < 1 ||
        next[key] > (key === 'maxRequests' ? MAX_CONCURRENT_REQUESTS : 1024)
      )
        throw new ServerError(
          400,
          'invalid_configuration',
          `${key} must be 1–${key === 'maxRequests' ? MAX_CONCURRENT_REQUESTS : 1024}`,
        );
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

  effectiveSettings(
    id: string,
    saved: LoadOptions = this.settings(id),
    policyDefaults = this.policy.defaults(),
  ): LoadOptions {
    return mergeLoadSettings({ ...policyDefaults, ...this.configuration().defaults }, saved);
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

  recordLog(id: string, entry: EngineLogEntry): void {
    this.database.connection
      .prepare('INSERT INTO model_logs(model_id,time,message) VALUES(?,?,?)')
      .run(id, entry.time, entry.message);
    this.database.connection
      .prepare('DELETE FROM model_logs WHERE id <= (SELECT MAX(id)-10000 FROM model_logs)')
      .run();
  }

  logs(id: string) {
    const rows = this.database.connection
      .prepare('SELECT time,message FROM model_logs WHERE model_id=? ORDER BY id DESC LIMIT 1000')
      .all(id) as EngineLogEntry[];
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

  async inspect(
    record: ModelRecord,
    analysis = false,
    settings = this.effectiveSettings(record.id),
    cancel?: AbortSignal,
    resolved?: Awaited<ReturnType<Models['companionArguments']>>,
  ): Promise<Record<string, unknown>> {
    if (!record.path)
      throw new ServerError(409, 'remote_model', 'File analysis is available for local models');
    using inspection =
      cancel && cancel !== this.lifetime.signal
        ? new RequestLifetime(cancel, this.lifetime.signal)
        : undefined;
    const signal = inspection?.signal ?? this.lifetime.signal;
    signal.throwIfAborted();
    const { executable, host, runtimeArguments: args = [], runtimeEnvironment } = this.options;
    if (!executable)
      throw new ServerError(
        503,
        'engine_unconfigured',
        'Configure a native engine executable for model analysis',
      );
    try {
      const companions = resolved ?? (await this.companionArguments(record, settings, signal));
      if (host) {
        const config = args.indexOf('--config');
        return await host.request(
          'model.inspect',
          {
            path: record.path,
            include_tensors: true,
            analysis,
            companions: companions.paths,
            config: config >= 0 ? args[config + 1] : undefined,
          },
          undefined,
          undefined,
          signal,
        );
      }
      const { stdout } = await execute(
        executable,
        [...args, '--model', record.path, '--inspect-model-json', ...companions.args],
        {
          env: { ...process.env, ...runtimeEnvironment },
          maxBuffer: 16 * 1024 * 1024,
          signal,
          timeout: 30_000,
          windowsHide: true,
        },
      );
      const value: unknown = JSON.parse(stdout);
      if (!value || typeof value !== 'object' || Array.isArray(value))
        throw new Error('Inspector returned invalid metadata');
      return value as Record<string, unknown>;
    } catch (error) {
      signal?.throwIfAborted();
      if (error instanceof ServerError) throw error;
      throw new ServerError(422, 'model_inspection_failed', errorMessage(error));
    }
  }

  async companionArguments(record: ModelRecord, settings: LoadOptions, signal?: AbortSignal) {
    const { paths, detached } = await this.companionPaths(record, settings, signal);
    return { paths, args: paths.flatMap((path) => ['--gguf-companion', path]), detached };
  }

  private async companionPaths(record: ModelRecord, settings: LoadOptions, signal?: AbortSignal) {
    let detached: ModelRecord | undefined;
    const projector =
      record.gguf?.projectorId && settings.companionPaths === undefined
        ? this.record(record.gguf.projectorId)
        : undefined;
    const companions = settings.companionPaths ?? (projector?.path ? [projector.path] : []);
    if (!companions.length && !settings.mtpModelId) return { paths: [], detached };
    if (record.format !== 'gguf')
      throw new ServerError(
        422,
        'companion_unsupported',
        'External GGUF companions require a GGUF model',
      );
    const paths = new Set<string>();
    if (settings.mtpModelId) {
      if (settings.draftModelId)
        throw new ServerError(
          400,
          'conflicting_drafts',
          'Select either native MTP or an external draft model',
        );
      const head = this.record(settings.mtpModelId);
      if (!head?.path || head.source !== 'local' || head.format !== 'gguf' || head.id === record.id)
        throw new ServerError(
          400,
          'invalid_mtp_model',
          'Native MTP requires a separate registered GGUF head',
        );
      if (record.gguf?.hasNativeMtp)
        throw new ServerError(
          409,
          'conflicting_drafts',
          'This checkpoint already contains a native MTP head',
        );
      if (modelComponents(await this.inspect(head, false, {}, signal)).component !== 'mtp')
        throw new ServerError(
          422,
          'invalid_mtp_model',
          'The selected checkpoint is not a native MTP head',
        );
      paths.add(await realpath(head.path));
    }
    for (const path of companions) {
      let canonical: string;
      let info;
      try {
        canonical = await realpath(path);
        info = await stat(canonical);
      } catch (error) {
        if (!storageUnavailable(error)) throw error;
        if (!projector)
          throw new ServerError(
            404,
            'companion_missing',
            'Selected model companion is unavailable',
          );
        // Do not unlink a projector when the entire checkpoint volume disappeared.
        if (record.path) {
          try {
            await stat(record.path);
          } catch (cause) {
            if (!storageUnavailable(cause)) throw cause;
            throw new ServerError(404, 'model_file_missing', 'Model storage is unavailable');
          }
        }
        signal?.throwIfAborted();
        const current = this.record(record.id);
        if (
          current?.gguf?.projectorId === projector.id &&
          current.signature === record.signature &&
          current.projector?.signature === record.projector?.signature
        ) {
          detached = current;
          delete current.gguf.projectorId;
          delete current.projector;
          this.saveRecord(current);
        }
        continue;
      }
      const registered = this.records().find((item) => item.path && inside(item.path, canonical));
      if (!registered) {
        const roots = await Promise.all(
          this.options.roots.map((root) => realpath(root).catch(() => undefined)),
        );
        if (!roots.some((root) => root && inside(root, canonical)))
          throw new ServerError(
            403,
            'companion_unregistered',
            'Register the table model or its directory before using it as a companion',
          );
      }
      if (record.gguf?.hasNativeMtp && registered?.gguf?.component === 'mtp')
        throw new ServerError(
          409,
          'conflicting_drafts',
          'This checkpoint already contains a native MTP head',
        );
      if (canonical === record.path)
        throw new ServerError(400, 'invalid_companion', 'Model cannot be its own table companion');
      if (info.isDirectory()) {
        if (!(await readdir(canonical)).some((name) => /\.(safetensors|tq)$/.test(name)))
          throw new ServerError(400, 'invalid_companion', 'Companion folder has no table files');
      } else if (!info.isFile() || !checkpointFile(basename(canonical)))
        throw new ServerError(
          400,
          'invalid_companion',
          'Select a GGUF table, TQ shard, or table folder',
        );
      paths.add(canonical);
    }
    return { paths: [...paths], detached };
  }

  async files(path: string, removable = false) {
    const record = this.record(localModelId(path));
    // Deletion still needs the full list to protect sibling checkpoints.
    const files = await modelFiles(path, !removable && record?.format === 'safetensors');
    if (files.length !== 1 || !path.toLowerCase().endsWith('.tq')) return files;
    return tqManifest(files[0]!, record?.tqParts, removable);
  }

  async deletion(record: ModelRecord): Promise<DeletionPlan> {
    if (!record.path)
      throw new ServerError(409, 'remote_model', 'Remote model files cannot be deleted locally');
    const path = await realpath(record.path);
    if (path !== record.path)
      throw new ServerError(409, 'model_path_changed', 'Model path changed since registration');
    if (this.options.roots.some((root) => resolve(root) === path))
      throw new ServerError(409, 'model_root', 'Cannot delete a configured model root');
    const files = (await this.files(path, true)).sort((a, b) => a.path.localeCompare(b.path));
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
    const overlaps = (path: string) => plan.files.some((file) => inside(path, file.path));
    for (const other of this.records()) {
      if (other.id === record.id) continue;
      if ((other.path && overlaps(other.path)) || other.tqParts?.some(overlaps))
        throw new ServerError(
          409,
          'model_files_shared',
          'Other registered models reference these files',
        );
      const settings = this.effectiveSettings(other.id);
      if (
        [
          other.gguf?.projectorId,
          settings.jevModelId,
          settings.draftModelId,
          settings.mtpModelId,
        ].includes(record.id)
      )
        throw new ServerError(
          409,
          'model_files_shared',
          'Remove the model pairing before deleting these files',
        );
      for (const companion of settings.companionPaths ?? []) {
        const path = await realpath(companion).catch(() => undefined);
        if (path && overlaps(path))
          throw new ServerError(
            409,
            'model_files_shared',
            'Another model uses these companion tables',
          );
      }
    }
    await removeModelFiles(record.path!, plan.files);
    this.database.connection.prepare('DELETE FROM models WHERE id=?').run(record.id);
    this.forget(record.id);
  }

  private storedNodes(): RemoteNode[] {
    return (
      this.database.connection.prepare('SELECT record FROM model_nodes').all() as {
        record: string;
      }[]
    ).map((row) => JSON.parse(row.record) as RemoteNode);
  }

  async listNodes(
    refresh = false,
  ): Promise<
    Array<RemoteNode & { health?: { healthy: boolean; error?: string; checkedAt: string } }>
  > {
    this.assertOpen();
    if (refresh) {
      await Promise.all(
        this.storedNodes()
          .filter((node) => node.enabled)
          .map((node) => this.refreshNode(node)),
      );
      this.assertOpen();
    }
    const nodes = this.storedNodes();
    return nodes.map((node) => ({ ...node, health: this.remoteHealth.get(node.id) }));
  }

  saveNode(input: RemoteNodeInput): RemoteNode {
    if (!isNodeName(input.name) || typeof input.enabled !== 'boolean')
      throw new ServerError(
        400,
        'invalid_node',
        'Node requires a name and a boolean enabled setting',
      );
    if (input.id !== undefined && !isNodeId(input.id))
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
    if (!isNodeUrl(input.url))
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
    this.invalidateNode(node.id);
    return node;
  }

  private invalidateNode(id: string): void {
    const refresh = this.nodeRefreshes.get(id);
    this.nodeRefreshes.delete(id);
    refresh?.scope.abort();
    this.remoteHealth.delete(id);
  }

  removeNode(id: string): void {
    const modelIds = this.records()
      .filter((record) => record.nodeId === id)
      .map((record) => record.id);
    if (
      this.remoteActive.has(id) ||
      modelIds.some((key) => this.instances.get(key)?.describe().activeRequests)
    )
      throw new ServerError(409, 'node_busy', 'Remote node has active requests');
    this.database.transaction(() => {
      for (const modelId of modelIds)
        this.database.connection.prepare('DELETE FROM models WHERE id=?').run(modelId);
      this.database.connection.prepare('DELETE FROM model_nodes WHERE id=?').run(id);
    });
    for (const modelId of modelIds) this.forget(modelId);
    this.invalidateNode(id);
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

  private refreshNode(node: RemoteNode): Promise<void> {
    const running = this.nodeRefreshes.get(node.id);
    if (running) return running.pending;
    const scope = new RequestLifetime(this.lifetime.signal);
    const pending = this.catalogWrite(() => this.readNode(node, scope.signal)).finally(() => {
      scope[Symbol.dispose]();
      if (this.nodeRefreshes.get(node.id)?.scope === scope) this.nodeRefreshes.delete(node.id);
    });
    this.nodeRefreshes.set(node.id, { scope, pending });
    return pending;
  }

  private async readNode(node: RemoteNode, signal: AbortSignal): Promise<void> {
    try {
      const response = await fetch(`${node.url}/api/models`, {
        headers: this.headers(node),
        signal: AbortSignal.any([signal, AbortSignal.timeout(10_000)]),
        redirect: 'error',
      });
      if (signal.aborted || !response.ok) {
        await response.body?.cancel().catch(() => {});
        if (signal.aborted) return;
        throw new Error(`Remote models returned HTTP ${response.status}`);
      }
      const value: unknown = await response.json();
      if (signal.aborted) return;
      const items =
        value && typeof value === 'object' && !Array.isArray(value)
          ? (value as Record<string, unknown>).models
          : undefined;
      if (!Array.isArray(items)) throw new Error('Remote model list is invalid');
      if (items.length > 10000) throw new Error('Remote model list is too large');
      const current = new Map<string, ModelRecord>();
      for (const item of items as unknown[]) {
        if (!isRecord(item)) throw new Error('Remote model identity is invalid');
        // Peers also list their own imports. Only discover checkpoints they serve directly.
        if (item.source === 'remote') continue;
        if (typeof item.id !== 'string' || !item.id || typeof item.name !== 'string' || !item.name)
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
        current.set(record.id, record);
      }
      const removed = this.records().filter(
        (item) =>
          item.nodeId === node.id &&
          !current.has(item.id) &&
          !this.instances.get(item.id)?.describe().activeRequests,
      );
      this.database.transaction(() => {
        for (const record of current.values()) this.writeRecord(record);
        const remove = this.database.connection.prepare('DELETE FROM models WHERE id=?');
        for (const record of removed) remove.run(record.id);
      });
      for (const record of current.values()) this.instances.get(record.id)?.updateRecord(record);
      for (const record of removed) this.forget(record.id);
      this.remoteHealth.set(node.id, { healthy: true, checkedAt: new Date().toISOString() });
    } catch (error) {
      if (signal.aborted) return;
      this.remoteHealth.set(node.id, {
        healthy: false,
        error: errorMessage(error),
        checkedAt: new Date().toISOString(),
      });
    }
  }

  candidates(id: string): Array<{ node: RemoteNode; modelId: string }> {
    const { preferRemote, localFallback } = this.configuration();
    if (!preferRemote) return [];
    const mapped = this.storedNodes().filter((node) => node.enabled && node.models?.[id]);
    const available = mapped.filter((node) => this.remoteHealth.get(node.id)?.healthy !== false);
    if (mapped.length && !available.length && !localFallback)
      throw new ServerError(
        503,
        'no_healthy_node',
        'No configured node is available for this model',
      );
    return available
      .sort((a, b) => (this.remoteActive.get(a.id) ?? 0) - (this.remoteActive.get(b.id) ?? 0))
      .map((node) => ({ node, modelId: node.models![id]! }));
  }

  useNode(id: string): void {
    this.remoteActive.set(id, (this.remoteActive.get(id) ?? 0) + 1);
  }
  releaseNode(id: string): void {
    const count = this.remoteActive.get(id) ?? 0;
    if (count <= 1) this.remoteActive.delete(id);
    else this.remoteActive.set(id, count - 1);
  }

  profiles() {
    return (
      this.database.connection
        .prepare('SELECT id,name,model_id,options FROM model_profiles')
        .all() as { id: string; name: string; model_id: string; options: string }[]
    ).map((row) => ({
      id: row.id,
      name: row.name,
      modelId: row.model_id,
      options: JSON.parse(row.options) as LoadOptions,
    }));
  }

  async saveProfile(input: ModelProfile) {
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
      try {
        required -= (await (await this.get(entry.id)).purgeCache(undefined, required))
          .releasedBytes;
      } catch (error) {
        if (!(error instanceof ServerError && error.code === 'model_busy')) throw error;
      }
    }
  }

  metricTotals(since?: string) {
    if (since !== undefined) {
      const ms = Date.parse(since);
      if (!Number.isFinite(ms)) throw new ServerError(400, 'invalid_since', 'Use an ISO timestamp');
      since = new Date(ms).toISOString();
    }
    // The history is append-only. Keep one all-time window and one bounded
    // window so dashboard refreshes only parse newly recorded generations.
    const key = since === undefined ? 'all' : 'since';
    const cached = this.metricWindows[key];
    const previous = cached?.since === since ? cached : undefined;
    // Usage-only responses still count towards totals, but cannot contribute
    // tokens to a rate whose elapsed time came from other requests.
    const row = this.database.connection
      .prepare(
        `WITH samples AS (
      SELECT created_at,
        COALESCE(json_extract(usage, '$.prompt_tokens'), 0) AS prompt,
        COALESCE(json_extract(usage, '$.completion_tokens'), 0) AS completion,
        COALESCE(json_extract(usage, '$.prompt_tokens_details.cached_tokens'), json_extract(metrics, '$.cached_tokens'), 0) AS hits,
        json_extract(metrics, '$.prefill_tokens') AS processed,
        COALESCE(json_extract(metrics, '$.first_step_tokens'), 0) AS first_step,
        json_extract(metrics, '$.prefill_ms') AS pp,
        json_extract(metrics, '$.decode_ms') AS tg,
        json_extract(metrics, '$.ttft_ms') AS ttft
      FROM model_metrics WHERE id > ? AND (? IS NULL OR created_at >= ?)
    ), counts AS (
      SELECT *, MIN(prompt, MAX(0, hits)) AS cached,
        COALESCE(processed, MAX(0, prompt - MAX(0, hits))) AS prefill,
        MAX(0, completion - first_step) AS decoded
      FROM samples
    ) SELECT COUNT(*) AS requests, MIN(created_at) AS startedAt,
      COALESCE(SUM(prompt), 0) AS promptTokens,
      COALESCE(SUM(completion), 0) AS completionTokens,
      COALESCE(SUM(decoded), 0) AS decodeTokens,
      COALESCE(SUM(prefill), 0) AS prefillTokens,
      COALESCE(SUM(cached), 0) AS cachedTokens,
      COALESCE(SUM(prefill) FILTER (WHERE pp > 0), 0) AS timedPrefillTokens,
      COALESCE(SUM(decoded) FILTER (WHERE tg > 0), 0) AS timedDecodeTokens,
      COALESCE(SUM(pp) FILTER (WHERE pp > 0), 0) AS prefillMs,
      COALESCE(SUM(tg) FILTER (WHERE tg > 0), 0) AS decodeMs,
      COALESCE(SUM(ttft), 0) AS ttftSum, COUNT(ttft) AS ttftCount,
      (SELECT COALESCE(MAX(id),0) FROM model_metrics) AS lastId
      FROM counts`,
      )
      .get(previous?.lastId ?? 0, since ?? null, since ?? null) as MetricWindow;
    if (previous) {
      for (const field of metricSums) row[field] += previous[field];
      if (previous.startedAt && (!row.startedAt || previous.startedAt < row.startedAt))
        row.startedAt = previous.startedAt;
    }
    if (!this.database.connection.isTransaction) this.metricWindows[key] = { ...row, since };
    const { lastId: _lastId, ttftCount, ttftSum, ...totals } = row;
    return { ...totals, ttftMs: ttftCount ? ttftSum / ttftCount : null };
  }

  metrics(modelId?: string, limit = 100) {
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
    ) as {
      id: number;
      model_id: string;
      created_at: string;
      usage: string;
      metrics: string;
    }[];
    return rows.map((row) => ({
      id: row.id,
      modelId: row.model_id,
      createdAt: row.created_at,
      usage: JSON.parse(row.usage) as GenerationEvent['usage'] | null,
      metrics: JSON.parse(row.metrics) as GenerationEvent['metrics'] | null,
    }));
  }

  async close(): Promise<void> {
    this.closed = true;
    this.lifetime.abort(new ServerError(503, 'service_closed', 'Model service is closing'));
    // Let admitted inspections finish writing before the owner closes SQLite.
    const results = await Promise.allSettled([
      this.optimizations.close(),
      ...[...this.instances.values()].map((model) => model.unload({ force: true })),
    ]);
    await Promise.allSettled(this.catalogWrites);
    const failures = results.filter((result) => result.status === 'rejected');
    if (failures.length)
      throw new AggregateError(
        failures.map((result): unknown => result.reason),
        'Could not close models',
      );
  }
}

function inside(parent: string, child: string): boolean {
  const path = relative(parent, child);
  return path !== '..' && !path.startsWith(`..${sep}`) && !isAbsolute(path);
}
