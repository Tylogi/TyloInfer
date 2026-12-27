import { constants, lstatSync, mkdirSync, realpathSync, statfsSync } from 'node:fs';
import { link, lstat, open, unlink } from 'node:fs/promises';
import { createHash, randomUUID } from 'node:crypto';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import type { Database } from '../../db/database.ts';
import { ServerError, errorMessage } from '../../errors.ts';
import type { HubFile } from '../../../../contracts/api/hub.ts';

import type {
  DownloadStatus,
  DownloadInput,
  DownloadFile,
  DownloadSnapshot,
  DownloadEvent,
  RecordData,
  DownloadsOptions,
} from './types.ts';
export type {
  DownloadStatus,
  DownloadInput,
  DownloadSnapshot,
  DownloadEvent,
  DownloadsOptions,
} from './types.ts';

interface DownloadListOptions {
  status?: DownloadStatus;
  limit?: number;
  offset?: number;
}
export class Downloads {
  readonly database: Database;
  private root: string;
  private readonly concurrency: number;
  private readonly reserveBytes: number;
  readonly allowHttp: boolean;
  readonly onComplete?: (directory: string) => void | Promise<void>;
  private readonly reclaimSpace?: DownloadsOptions['reclaimSpace'];
  private reservationUpdate: Promise<void> = Promise.resolve();
  private readonly objects = new Map<string, Download>();
  private readonly running = new Set<string>();
  private readonly reservations = new Map<string, number>();
  private started = false;
  private closed = false;
  private scheduled = false;

  constructor(database: Database, root: string, options: DownloadsOptions = {}) {
    this.database = database;
    this.concurrency = options.concurrency ?? 2;
    this.reserveBytes = options.reserveBytes ?? 64 * 1024 * 1024;
    this.allowHttp = options.allowHttp ?? false;
    this.onComplete = options.onComplete;
    this.reclaimSpace = options.reclaimSpace;
    if (
      !Number.isSafeInteger(this.concurrency) ||
      this.concurrency < 1 ||
      this.concurrency > 16 ||
      !Number.isSafeInteger(this.reserveBytes) ||
      this.reserveBytes < 0
    )
      throw new ServerError(
        400,
        'download_configuration',
        'Download concurrency or free space reservation is invalid.',
      );
    this.root = this.rootDirectory(database.getSetting('downloads.directory', resolve(root)));
    database.connection.exec(`
      CREATE TABLE IF NOT EXISTS downloads (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, status TEXT NOT NULL, record TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS downloads_status ON downloads(status);
      CREATE TABLE IF NOT EXISTS download_events (download_id TEXT NOT NULL REFERENCES downloads(id) ON DELETE CASCADE, sequence INTEGER NOT NULL, event TEXT NOT NULL, PRIMARY KEY(download_id,sequence));
    `);
    const interrupted = database.connection
      .prepare("SELECT record FROM downloads WHERE status='downloading'")
      .all() as { record: string }[];
    for (const value of interrupted) {
      const record = JSON.parse(value.record) as RecordData;
      record.status = 'queued';
      record.error = null;
      this.save(record, 'queued');
    }
  }

  start(): void {
    if (this.closed) throw new ServerError(503, 'downloads_closed', 'Downloads have stopped.');
    this.started = true;
    this.schedule();
  }

  directory() {
    const volume = statfsSync(this.root);
    const reservedBytes = [...this.reservations.values()].reduce((sum, n) => sum + n, 0);
    return {
      path: this.root,
      availableBytes: Math.max(0, this.available(this.root) - reservedBytes),
      freeBytes: volume.bfree * volume.bsize,
      totalBytes: volume.blocks * volume.bsize,
      reservedBytes,
      evictPrefixCache: this.database.getSetting('downloads.evictPrefixCache', false),
    };
  }

  configureStorage(evictPrefixCache: boolean) {
    if (typeof evictPrefixCache !== 'boolean')
      throw new ServerError(400, 'invalid_configuration', 'evictPrefixCache must be boolean');
    this.database.setSetting('downloads.evictPrefixCache', evictPrefixCache);
    return this.directory();
  }

  setDirectory(path: string): { path: string; availableBytes: number } {
    if (
      this.list({ limit: 1, status: 'downloading' }).length ||
      this.list({ limit: 1, status: 'queued' }).length
    )
      throw new ServerError(
        409,
        'downloads_active',
        'Finish or cancel active downloads before changing the directory.',
      );
    const root = this.rootDirectory(path);
    this.database.setSetting('downloads.directory', root);
    this.root = root;
    return this.directory();
  }

  async reuse(input: DownloadInput): Promise<{ path: string; reusable: boolean; bytes: number }[]> {
    const directory = this.relativePath(input.directory);
    if (!Array.isArray(input.files) || input.files.length > 20_000)
      throw new ServerError(400, 'download_files', 'Select up to 20000 files.');
    const result = [];
    for (const file of input.files) {
      const path = this.relativePath(file.path);
      const target = join(this.root, directory, path);
      let reusable = false;
      let bytes = 0;
      try {
        const parent = realpathSync(dirname(target));
        if (parent !== dirname(target))
          throw new ServerError(
            400,
            'download_path',
            'Download directories cannot contain symbolic links.',
          );
        const handle = await open(target, constants.O_RDONLY | constants.O_NOFOLLOW);
        try {
          const info = await handle.stat();
          if (
            info.isFile() &&
            (file.size === undefined || info.size === file.size) &&
            file.sha256
          ) {
            const hash = createHash('sha256');
            for await (const chunk of handle.createReadStream({
              autoClose: false,
            }) as AsyncIterable<Uint8Array>)
              hash.update(chunk);
            reusable = hash.digest('hex') === file.sha256.toLowerCase();
            if (reusable) bytes = info.size;
          }
        } finally {
          await handle.close();
        }
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      }
      result.push({ path, reusable, bytes });
    }
    return result;
  }

  create(input: DownloadInput): Download {
    if (this.closed) throw new ServerError(503, 'downloads_closed', 'Downloads have stopped.');
    const directory = this.relativePath(input.directory);
    if (!Array.isArray(input.files) || input.files.length === 0 || input.files.length > 20_000)
      throw new ServerError(400, 'download_files', 'Select between 1 and 20000 files.');
    const seen = new Set<string>();
    const files = input.files.map((file) => {
      const path = this.relativePath(file.path);
      if (seen.has(path.toLowerCase()))
        throw new ServerError(400, 'duplicate_file', 'Each download file path must be unique.');
      seen.add(path.toLowerCase());
      this.fileUrl(file.url);
      if (file.size !== undefined && (!Number.isSafeInteger(file.size) || file.size < 0))
        throw new ServerError(400, 'download_size', 'File sizes must be non-negative integers.');
      if (file.sha256 !== undefined && !/^[a-f\d]{64}$/i.test(file.sha256))
        throw new ServerError(
          400,
          'download_checksum',
          'SHA-256 checksums must contain 64 hexadecimal digits.',
        );
      return {
        path,
        url: file.url,
        ...(file.size !== undefined ? { size: file.size } : {}),
        ...(file.sha256 ? { sha256: file.sha256.toLowerCase() } : {}),
        downloaded: 0,
        complete: false,
      } satisfies DownloadFile;
    });
    const fingerprint = createHash('sha256')
      .update(
        JSON.stringify([
          this.root,
          directory,
          [...files].sort((a, b) => a.path.localeCompare(b.path)),
        ]),
      )
      .digest('hex');
    const duplicate = this.database.connection
      .prepare(
        "SELECT id FROM downloads WHERE fingerprint=? AND status IN ('queued','downloading')",
      )
      .get(fingerprint) as { id: string } | undefined;
    if (duplicate) return this.get(duplicate.id);
    this.checkTargets(this.root, directory, files);
    const now = new Date().toISOString();
    const record: RecordData = {
      id: randomUUID(),
      root: this.root,
      directory,
      ...(input.source ? { source: structuredClone(input.source) } : {}),
      status: 'queued',
      createdAt: now,
      updatedAt: now,
      files,
      bytesPerSecond: 0,
      error: null,
    };
    this.database.transaction(() => {
      this.database.connection
        .prepare('INSERT INTO downloads(id,fingerprint,status,record) VALUES(?,?,?,?)')
        .run(record.id, fingerprint, record.status, JSON.stringify(record));
      this.event(record, 'created');
    });
    const result = this.get(record.id);
    this.schedule();
    return result;
  }

  get(id: string): Download {
    const cached = this.objects.get(id);
    if (cached) return cached;
    this.record(id);
    const object = new Download(this, id);
    this.objects.set(id, object);
    return object;
  }

  list(options: DownloadListOptions = {}): DownloadSnapshot[] {
    const limit = options.limit ?? 100;
    const offset = options.offset ?? 0;
    if (
      !Number.isSafeInteger(limit) ||
      limit < 1 ||
      limit > 1000 ||
      !Number.isSafeInteger(offset) ||
      offset < 0
    )
      throw new ServerError(400, 'download_pagination', 'Download pagination is invalid.');
    if (
      options.status &&
      !['queued', 'downloading', 'completed', 'canceled', 'failed'].includes(options.status)
    )
      throw new ServerError(400, 'download_status', 'The download status is invalid.');
    const rows = options.status
      ? this.database.connection
          .prepare(
            'SELECT record FROM downloads WHERE status=? ORDER BY rowid DESC LIMIT ? OFFSET ?',
          )
          .all(options.status, limit, offset)
      : this.database.connection
          .prepare('SELECT record FROM downloads ORDER BY rowid DESC LIMIT ? OFFSET ?')
          .all(limit, offset);
    return (rows as { record: string }[]).map((row) =>
      this.snapshot(JSON.parse(row.record) as RecordData),
    );
  }

  async close(): Promise<void> {
    this.closed = true;
    await Promise.all([...this.running].map((id) => this.get(id).pause()));
  }

  remove(id: string): void {
    const record = this.record(id);
    if (record.status === 'queued' || record.status === 'downloading' || this.running.has(id))
      throw new ServerError(
        409,
        'download_active',
        'Cancel the download before removing its record.',
      );
    this.database.connection.prepare('DELETE FROM downloads WHERE id=?').run(id);
    this.objects.delete(id);
  }

  record(id: string): RecordData {
    const row = this.database.connection
      .prepare('SELECT record FROM downloads WHERE id=?')
      .get(id) as { record: string } | undefined;
    if (!row) throw new ServerError(404, 'download_not_found', 'The download does not exist.');
    return JSON.parse(row.record) as RecordData;
  }

  snapshot(record: RecordData): DownloadSnapshot {
    return {
      id: record.id,
      directory: record.directory,
      ...(record.source ? { source: record.source } : {}),
      status: record.status,
      createdAt: record.createdAt,
      updatedAt: record.updatedAt,
      bytesDownloaded: record.files.reduce((sum, file) => sum + file.downloaded, 0),
      bytesPerSecond: record.status === 'downloading' ? record.bytesPerSecond : 0,
      totalBytes: record.files.every((file) => file.size !== undefined)
        ? record.files.reduce((sum, file) => sum + file.size!, 0)
        : null,
      files: record.files.map((file) => ({
        path: file.path,
        ...(file.size !== undefined ? { size: file.size } : {}),
        downloaded: file.downloaded,
        complete: file.complete,
        ...(file.checksum || file.sha256 ? { sha256: file.checksum ?? file.sha256 } : {}),
      })),
      error: record.error,
    };
  }

  save(record: RecordData, type?: DownloadEvent['type']): void {
    if ((!type || type === 'progress') && this.record(record.id).status === 'canceled')
      record.status = 'canceled';
    record.updatedAt = new Date().toISOString();
    this.database.transaction(() => {
      this.database.connection
        .prepare('UPDATE downloads SET status=?,record=? WHERE id=?')
        .run(record.status, JSON.stringify(record), record.id);
      if (type) this.event(record, type);
    });
    if (type) this.objects.get(record.id)?.notify();
  }

  schedule(): void {
    if (!this.started || this.closed || this.scheduled) return;
    this.scheduled = true;
    queueMicrotask(() => {
      this.scheduled = false;
      if (this.closed) return;
      const rows = this.database.connection
        .prepare("SELECT id FROM downloads WHERE status='queued' ORDER BY rowid")
        .all() as { id: string }[];
      for (const row of rows) {
        if (this.running.size >= this.concurrency) break;
        if (this.running.has(row.id)) continue;
        this.running.add(row.id);
        void this.get(row.id)
          .run()
          .finally(() => {
            this.running.delete(row.id);
            this.reservations.delete(row.id);
            this.schedule();
          });
      }
    });
  }

  checkTargets(root: string, directory: string, files: HubFile[], except?: string): void {
    const targets = new Set(files.map((file) => resolve(root, directory, file.path).toLowerCase()));
    const rows = this.database.connection
      .prepare("SELECT record FROM downloads WHERE status IN ('queued','downloading')")
      .all() as { record: string }[];
    for (const row of rows) {
      const record = JSON.parse(row.record) as RecordData;
      if (record.id === except) continue;
      if (
        record.files.some((file) =>
          targets.has(resolve(record.root, record.directory, file.path).toLowerCase()),
        )
      )
        throw new ServerError(
          409,
          'download_conflict',
          'Another download is already writing one of the selected files.',
        );
    }
  }

  target(record: RecordData, file: DownloadFile): string {
    if (this.rootDirectory(record.root) !== record.root)
      throw new ServerError(
        409,
        'download_directory_changed',
        'The download directory changed after the download was accepted.',
      );
    const target = join(record.root, record.directory, file.path);
    this.safeDirectory(record.root, dirname(target));
    return target;
  }

  async reserve(record: RecordData): Promise<void> {
    const update = this.reservationUpdate.then(() => this.updateReservation(record));
    this.reservationUpdate = update.catch(() => {});
    return update;
  }

  private async updateReservation(record: RecordData): Promise<void> {
    const remaining = record.files.reduce(
      (sum, file) => sum + Math.max(0, (file.size ?? 0) - file.downloaded),
      0,
    );
    const reserved = [...this.reservations.entries()].reduce(
      (sum, [id, bytes]) => sum + (id === record.id ? 0 : bytes),
      0,
    );
    const shortage = remaining - (this.available(record.root) - this.reserveBytes - reserved);
    if (shortage > 0 && this.database.getSetting('downloads.evictPrefixCache', false))
      await this.reclaimSpace?.(record.root, shortage);
    if (this.available(record.root) - this.reserveBytes - reserved < remaining)
      throw new ServerError(
        507,
        'disk_full',
        'There is not enough free disk space for the download.',
      );
    this.reservations.set(record.id, remaining);
  }

  checkSpace(record: RecordData, size: number): void {
    const others = [...this.reservations.entries()].reduce(
      (sum, [id, bytes]) => sum + (id === record.id ? 0 : bytes),
      0,
    );
    if (this.available(record.root) - others - this.reserveBytes < size)
      throw new ServerError(
        507,
        'disk_full',
        'There is not enough free disk space for the next download chunk.',
      );
    this.reservations.set(record.id, Math.max(0, (this.reservations.get(record.id) ?? 0) - size));
  }

  fileUrl(value: string): URL {
    let url: URL;
    try {
      url = new URL(value);
    } catch {
      throw new ServerError(
        400,
        'download_url',
        'Download URLs must be absolute HTTP or HTTPS URLs.',
      );
    }
    if (
      url.username ||
      url.password ||
      url.hash ||
      (url.protocol !== 'https:' && !(this.allowHttp && url.protocol === 'http:'))
    )
      throw new ServerError(
        400,
        'download_url',
        'Downloads require HTTPS URLs without credentials or fragments.',
      );
    return url;
  }

  private event(record: RecordData, type: DownloadEvent['type']): void {
    const sequence = this.database.connection
      .prepare(
        'SELECT COALESCE(MAX(sequence),0)+1 AS value FROM download_events WHERE download_id=?',
      )
      .get(record.id) as { value: number };
    const event: DownloadEvent = {
      sequence: sequence.value,
      type,
      time: record.updatedAt,
      download: this.snapshot(record),
    };
    this.database.connection
      .prepare('INSERT INTO download_events(download_id,sequence,event) VALUES(?,?,?)')
      .run(record.id, sequence.value, JSON.stringify(event));
  }

  private rootDirectory(path: string): string {
    if (typeof path !== 'string' || !path || !isAbsolute(path))
      throw new ServerError(
        400,
        'download_directory',
        'The download root must be an absolute path.',
      );
    mkdirSync(path, { recursive: true, mode: 0o700 });
    if (lstatSync(path).isSymbolicLink())
      throw new ServerError(
        400,
        'download_directory',
        'The download root cannot be a symbolic link.',
      );
    return realpathSync(path);
  }

  private safeDirectory(root: string, directory: string): void {
    const path = relative(root, directory);
    if (path.startsWith(`..${sep}`) || path === '..' || isAbsolute(path))
      throw new ServerError(
        400,
        'download_path',
        'Download files must stay inside their root directory.',
      );
    let current = root;
    for (const segment of path.split(sep).filter(Boolean)) {
      current = join(current, segment);
      try {
        mkdirSync(current, { mode: 0o700 });
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      }
      const info = lstatSync(current);
      if (!info.isDirectory() || info.isSymbolicLink())
        throw new ServerError(
          400,
          'download_path',
          'Download directories cannot contain symbolic links or files.',
        );
    }
  }

  private relativePath(path: string): string {
    if (
      typeof path !== 'string' ||
      !path ||
      path.length > 2000 ||
      isAbsolute(path) ||
      /[\\:[\p{ASCII}&&\p{Cc}]]/v.test(path) ||
      path
        .split('/')
        .some(
          (part) =>
            !part || part === '.' || part === '..' || part.endsWith('.') || part.endsWith(' '),
        )
    )
      throw new ServerError(
        400,
        'download_path',
        'Use a relative download path without traversal or special characters.',
      );
    return path;
  }

  private available(root: string): number {
    const stats = statfsSync(root);
    return stats.bavail * stats.bsize;
  }
}

export class Download {
  readonly id: string;
  private readonly downloads: Downloads;
  private controller?: AbortController;
  private execution?: Promise<void>;
  private readonly listeners = new Set<() => void>();
  private pausing = false;
  private lastProgress = 0;

  constructor(downloads: Downloads, id: string) {
    this.downloads = downloads;
    this.id = id;
  }

  snapshot(): DownloadSnapshot {
    return this.downloads.snapshot(this.downloads.record(this.id));
  }

  async cancel(): Promise<DownloadSnapshot> {
    const record = this.downloads.record(this.id);
    if (record.status === 'completed' || record.status === 'failed' || record.status === 'canceled')
      return this.snapshot();
    record.status = 'canceled';
    this.downloads.save(record, 'canceled');
    this.controller?.abort(new Error('Download canceled.'));
    await this.execution;
    return this.snapshot();
  }

  async retry(): Promise<DownloadSnapshot> {
    await this.execution;
    const record = this.downloads.record(this.id);
    if (record.status !== 'failed' && record.status !== 'canceled')
      throw new ServerError(
        409,
        'download_state',
        'Only a failed or canceled download can be retried.',
      );
    this.downloads.checkTargets(record.root, record.directory, record.files, this.id);
    record.status = 'queued';
    record.error = null;
    this.pausing = false;
    this.downloads.save(record, 'queued');
    this.downloads.schedule();
    return this.snapshot();
  }

  events(after = 0): DownloadEvent[] {
    if (!Number.isSafeInteger(after) || after < 0)
      throw new ServerError(
        400,
        'download_sequence',
        'The event sequence must be a non-negative integer.',
      );
    this.downloads.record(this.id);
    return (
      this.downloads.database.connection
        .prepare(
          'SELECT event FROM download_events WHERE download_id=? AND sequence>? ORDER BY sequence LIMIT 1000',
        )
        .all(this.id, after) as { event: string }[]
    ).map((row) => JSON.parse(row.event) as DownloadEvent);
  }

  async *watch(after = 0, signal?: AbortSignal): AsyncGenerator<DownloadEvent> {
    let sequence = after;
    while (!signal?.aborted) {
      let wake!: () => void;
      const waiting = new Promise<void>((resolve) => {
        wake = resolve;
      });
      this.listeners.add(wake);
      signal?.addEventListener('abort', wake, { once: true });
      try {
        const events = this.events(sequence);
        for (const event of events) {
          sequence = event.sequence;
          yield event;
        }
        if (events.length === 1000) continue;
        if (['completed', 'canceled', 'failed'].includes(this.snapshot().status)) return;
        await waiting;
      } finally {
        this.listeners.delete(wake);
        signal?.removeEventListener('abort', wake);
      }
    }
  }

  async wait(): Promise<DownloadSnapshot> {
    while (['queued', 'downloading'].includes(this.snapshot().status)) {
      for await (const _event of this.watch()) {
        /* Durable terminal events settle this wait. */
      }
    }
    return this.snapshot();
  }

  async pause(): Promise<void> {
    this.pausing = true;
    this.controller?.abort(new Error('Server stopping.'));
    await this.execution;
  }

  notify(): void {
    for (const listener of this.listeners) listener();
  }

  run(): Promise<void> {
    if (this.execution) return this.execution;
    this.execution = this.execute().finally(() => {
      this.execution = undefined;
    });
    return this.execution;
  }

  private async execute(): Promise<void> {
    const record = this.downloads.record(this.id);
    if (record.status !== 'queued') return;
    this.controller = new AbortController();
    this.pausing = false;
    record.status = 'downloading';
    record.error = null;
    record.bytesPerSecond = 0;
    this.downloads.save(record, 'started');
    try {
      await this.downloads.reserve(record);
      for (const file of record.files) {
        this.controller.signal.throwIfAborted();
        await this.file(record, file, this.controller.signal);
      }
      this.controller.signal.throwIfAborted();
      if (this.downloads.onComplete)
        await this.downloads.onComplete(join(record.root, record.directory));
      this.controller.signal.throwIfAborted();
      record.status = 'completed';
      this.downloads.save(record, 'completed');
    } catch (error) {
      record.status = this.pausing
        ? 'queued'
        : this.controller.signal.aborted
          ? 'canceled'
          : 'failed';
      record.error = record.status === 'failed' ? errorMessage(error) : null;
      this.downloads.save(record, record.status);
    } finally {
      this.controller = undefined;
    }
  }

  private async file(record: RecordData, file: DownloadFile, signal: AbortSignal): Promise<void> {
    const target = this.downloads.target(record, file);
    const temporary = `${target}.${this.id}.part`;
    try {
      const info = await lstat(target);
      if (!info.isFile() || info.isSymbolicLink())
        throw new ServerError(
          409,
          'download_existing_path',
          'The destination is not a regular file.',
        );
      const checksum = file.sha256 ?? file.checksum;
      if (
        !checksum ||
        (file.size !== undefined && info.size !== file.size) ||
        (await this.hash(target, signal)) !== checksum
      )
        throw new ServerError(
          409,
          'download_existing_file',
          'An existing destination file does not match the expected checksum.',
        );
      file.downloaded = info.size;
      file.size = info.size;
      file.complete = true;
      file.checksum = checksum;
      this.downloads.save(record, 'progress');
      return;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
    }
    file.complete = false;
    const handle = await open(
      temporary,
      constants.O_CREAT | constants.O_RDWR | constants.O_NOFOLLOW,
      0o600,
    );
    let response: Response | undefined;
    try {
      const info = await handle.stat();
      if (!info.isFile())
        throw new ServerError(
          409,
          'download_partial',
          'The partial download is not a regular file.',
        );
      let offset = info.size;
      if ((!file.sha256 && !file.etag) || (file.size !== undefined && offset > file.size)) {
        await handle.truncate(0);
        offset = 0;
      }
      file.downloaded = offset;
      const headers: Record<string, string> = { 'Accept-Encoding': 'identity' };
      if (offset) {
        headers.Range = `bytes=${offset}-`;
        if (file.etag) headers['If-Range'] = file.etag;
      }
      response = await this.response(file.url, headers, signal);
      if (
        response.status === 416 &&
        file.size !== undefined &&
        offset === file.size &&
        file.sha256
      ) {
        await response.body?.cancel();
      } else {
        if (!response.ok || (response.status !== 200 && response.status !== 206))
          throw new ServerError(
            502,
            'download_http',
            `Download source returned HTTP ${response.status}.`,
          );
        if (
          response.headers.has('content-encoding') &&
          response.headers.get('content-encoding') !== 'identity'
        )
          throw new ServerError(
            502,
            'download_encoding',
            'The download source ignored the identity encoding requirement.',
          );
        if (response.status === 206) {
          const range = response.headers.get('content-range')?.match(/^bytes (\d+)-(\d+)\/(\d+)$/);
          if (
            !range ||
            Number(range[1]) !== offset ||
            Number(range[2]) < offset ||
            Number(range[3]) <= Number(range[2]) ||
            (file.size !== undefined && Number(range[3]) !== file.size)
          )
            throw new ServerError(
              502,
              'download_range',
              'The download source returned an invalid byte range.',
            );
          if (
            file.etag &&
            response.headers.get('etag') &&
            file.etag !== response.headers.get('etag')
          )
            throw new ServerError(
              502,
              'download_changed',
              'The download source changed while resuming.',
            );
          file.size = Number(range[3]);
        } else if (offset) {
          await handle.truncate(0);
          offset = 0;
          file.downloaded = 0;
        }
        const length = response.headers.get('content-length');
        if (length !== null) {
          const expected = offset + Number(length);
          if (
            !Number.isSafeInteger(expected) ||
            expected < offset ||
            (file.size !== undefined && file.size !== expected)
          )
            throw new ServerError(
              502,
              'download_size',
              'The source file size does not match the selected file.',
            );
          file.size = expected;
        }
        const etag = response.headers.get('etag');
        file.etag = etag && !etag.startsWith('W/') ? etag : undefined;
        await this.downloads.reserve(record);
        this.downloads.save(record);
        if (!response.body)
          throw new ServerError(502, 'download_body', 'The download source returned no body.');
        const reader = response.body.getReader();
        const initialBytes = file.downloaded;
        const startedAt = Date.now();
        try {
          while (true) {
            signal.throwIfAborted();
            const chunk = await reader.read();
            if (chunk.done) break;
            signal.throwIfAborted();
            if (file.size !== undefined && file.downloaded + chunk.value.byteLength > file.size)
              throw new ServerError(
                502,
                'download_size',
                'The source sent more bytes than expected.',
              );
            this.downloads.checkSpace(record, chunk.value.byteLength);
            let written = 0;
            while (written < chunk.value.byteLength) {
              const result = await handle.write(
                chunk.value,
                written,
                chunk.value.byteLength - written,
                file.downloaded,
              );
              if (!result.bytesWritten) throw new Error('The download file could not be written.');
              written += result.bytesWritten;
              file.downloaded += result.bytesWritten;
            }
            record.bytesPerSecond = Math.round(
              ((file.downloaded - initialBytes) * 1000) / Math.max(1, Date.now() - startedAt),
            );
            if (Date.now() - this.lastProgress >= 250) {
              this.downloads.save(record, 'progress');
              this.lastProgress = Date.now();
            }
          }
        } finally {
          await reader.cancel().catch(() => {});
        }
      }
      signal.throwIfAborted();
      if (file.size !== undefined && file.size !== file.downloaded)
        throw new ServerError(502, 'download_truncated', 'The downloaded file is incomplete.');
      await handle.sync();
    } finally {
      await response?.body?.cancel().catch(() => {});
      await handle.close();
    }
    signal.throwIfAborted();
    const checksum = await this.hash(temporary, signal);
    if (file.sha256 && checksum !== file.sha256) {
      await unlink(temporary);
      file.downloaded = 0;
      file.etag = undefined;
      throw new ServerError(
        502,
        'download_checksum',
        'The downloaded file failed SHA-256 verification.',
      );
    }
    signal.throwIfAborted();
    this.downloads.target(record, file);
    await link(temporary, target);
    await unlink(temporary);
    file.checksum = checksum;
    file.size = file.downloaded;
    file.complete = true;
    this.downloads.save(record, 'progress');
  }

  private async response(
    value: string,
    headers: Record<string, string>,
    signal: AbortSignal,
  ): Promise<Response> {
    let url = this.downloads.fileUrl(value);
    const originalOrigin = url.origin;
    const source = this.downloads.record(this.id).source;
    const trustedOrigin =
      source?.provider === 'huggingface'
        ? new URL(process.env.HF_ENDPOINT ?? 'https://huggingface.co').origin
        : source?.provider === 'modelscope'
          ? new URL(process.env.MODELSCOPE_ENDPOINT ?? 'https://modelscope.cn').origin
          : undefined;
    const token =
      originalOrigin !== trustedOrigin
        ? undefined
        : source?.provider === 'huggingface'
          ? process.env.HF_TOKEN
          : source?.provider === 'modelscope'
            ? process.env.MODELSCOPE_API_TOKEN
            : undefined;
    for (let redirect = 0; redirect <= 5; redirect++) {
      const response = await fetch(url, {
        headers: {
          ...headers,
          ...(token && url.origin === originalOrigin ? { Authorization: `Bearer ${token}` } : {}),
        },
        redirect: 'manual',
        signal: AbortSignal.any([signal, AbortSignal.timeout(120_000)]),
      });
      if (![301, 302, 303, 307, 308].includes(response.status)) return response;
      await response.body?.cancel();
      const location = response.headers.get('location');
      if (!location || redirect === 5)
        throw new ServerError(
          502,
          'download_redirect',
          'The download source returned too many or invalid redirects.',
        );
      url = this.downloads.fileUrl(new URL(location, url).href);
    }
    throw new Error('Download redirect limit reached.');
  }

  private async hash(path: string, signal: AbortSignal): Promise<string> {
    const hash = createHash('sha256');
    const handle = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW);
    try {
      const input = handle.createReadStream({ signal, autoClose: false });
      for await (const chunk of input as AsyncIterable<Uint8Array>) hash.update(chunk);
      return hash.digest('hex');
    } finally {
      await handle.close();
    }
  }
}
