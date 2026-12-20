import { createHash, randomUUID } from 'node:crypto';
import { constants, mkdirSync, realpathSync } from 'node:fs';
import { lstat, open, rename, unlink, type FileHandle } from 'node:fs/promises';
import { basename, join } from 'node:path';
import { Database } from '../db/database.ts';
import { ServerError } from '../errors.ts';
import type { Message } from '../types.ts';
import { Documents, type DocumentRecord } from './documents.ts';

export const MAX_MEDIA_BYTES = 512 * 1024 * 1024;

export interface MediaRecord {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  createdAt: string;
}

interface MediaRow { id: string; name: string; mime_type: string; size: number; created_at: string }

export class Media {
  readonly directory: string;
  readonly documents: Documents;
  private readonly database: Database;

  constructor(database: Database, directory: string) {
    this.database = database;
    mkdirSync(directory, { recursive: true, mode: 0o700 });
    this.directory = realpathSync(directory);
    database.connection.exec(`CREATE TABLE IF NOT EXISTS media (
      id TEXT PRIMARY KEY, name TEXT NOT NULL, mime_type TEXT NOT NULL,
      size INTEGER NOT NULL CHECK(size >= 0), created_at TEXT NOT NULL
    );`);
    this.documents = new Documents(database, this);
  }

  async put(source: Uint8Array | AsyncIterable<Uint8Array>, details: Pick<MediaRecord, 'name' | 'mimeType'>): Promise<MediaRecord> {
    if (typeof details.name !== 'string' || !details.name.trim() || details.name.length > 1024 || /[\x00-\x1f\x7f]/.test(details.name)) {
      throw new ServerError(400, 'invalid_media_name', 'A valid media name is required.');
    }
    if (typeof details.mimeType !== 'string' || !/^[\w!#$&^.+-]+\/[\w!#$&^.+-]+$/.test(details.mimeType)) {
      throw new ServerError(400, 'invalid_media_type', 'A MIME type without parameters is required.');
    }
    const temporary = join(this.directory, `.upload-${randomUUID()}`);
    const handle = await open(temporary, 'wx', 0o600);
    const hash = createHash('sha256');
    let size = 0;
    try {
      const chunks = source instanceof Uint8Array ? [source] : source;
      for await (const chunk of chunks) {
        if (!(chunk instanceof Uint8Array)) throw new ServerError(400, 'invalid_media', 'Media chunks must contain bytes.');
        size += chunk.byteLength;
        if (size > MAX_MEDIA_BYTES) throw new ServerError(413, 'media_too_large', 'Media exceeds 512 MiB.');
        hash.update(chunk);
        let offset = 0;
        while (offset < chunk.byteLength) offset += (await handle.write(chunk, offset, chunk.byteLength - offset)).bytesWritten;
      }
      await handle.sync();
      await handle.close();
      const id = hash.digest('hex');
      await rename(temporary, this.path(id));
      this.database.connection.prepare('INSERT OR IGNORE INTO media(id,name,mime_type,size,created_at) VALUES(?,?,?,?,?)')
        .run(id, basename(details.name.replaceAll('\\', '/')), details.mimeType.toLowerCase(), size, new Date().toISOString());
      return this.get(id);
    } finally {
      await handle.close().catch(() => {});
      await unlink(temporary).catch((error: NodeJS.ErrnoException) => { if (error.code !== 'ENOENT') throw error; });
    }
  }

  get(id: string): MediaRecord {
    this.path(id);
    const row = this.database.connection.prepare('SELECT * FROM media WHERE id=?').get(id) as unknown as MediaRow | undefined;
    if (!row) throw new ServerError(404, 'media_not_found', 'Media does not exist.');
    return { id: row.id, name: row.name, mimeType: row.mime_type, size: row.size, createdAt: row.created_at };
  }

  async open(id: string): Promise<FileHandle> {
    const record = this.get(id);
    const path = this.path(id);
    let handle: FileHandle;
    let entry;
    try {
      if (!constants.O_NOFOLLOW) {
        entry = await lstat(path, { bigint: true });
        if (!entry.isFile()) throw new Error('Expected a regular media file.');
      }
      handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    } catch (error) {
      throw new ServerError(404, 'media_unavailable', `Media content is unavailable: ${(error as NodeJS.ErrnoException).code ?? 'read failed'}.`);
    }
    try {
      const stat = await handle.stat({ bigint: true });
      if (entry && (entry.dev !== stat.dev || entry.ino !== stat.ino)) {
        throw new ServerError(404, 'media_unavailable', 'Media file changed while opening.');
      }
      if (!stat.isFile() || stat.size !== BigInt(record.size)) throw new ServerError(409, 'media_corrupt', 'Media content no longer matches its record.');
      const hash = createHash('sha256');
      for await (const chunk of handle.createReadStream({ start: 0, autoClose: false })) hash.update(chunk);
      if (hash.digest('hex') !== id) throw new ServerError(409, 'media_corrupt', 'Media checksum verification failed.');
      return handle;
    } catch (error) {
      await handle.close();
      throw error;
    }
  }

  async read(id: string): Promise<Buffer> {
    const handle = await this.open(id);
    try {
      return await handle.readFile();
    } finally {
      await handle.close();
    }
  }

  async *stream(id: string): AsyncGenerator<Buffer> {
    const handle = await this.open(id);
    try {
      yield* handle.createReadStream({ start: 0, autoClose: false });
    } finally {
      await handle.close();
    }
  }

  requireReferences(messages: readonly Message[]): void {
    for (const id of this.references(messages)) this.get(id);
  }

  references(messages: readonly Message[]): string[] {
    const ids = new Set<string>();
    for (const message of messages) {
      if (!Array.isArray(message.content)) continue;
      for (const part of message.content) if (part.mediaId !== undefined) { this.path(part.mediaId); ids.add(part.mediaId); }
    }
    return [...ids];
  }

  extractDocument(id: string): Promise<DocumentRecord> { return this.documents.extract(id); }

  private path(id: string): string {
    if (typeof id !== 'string' || !/^[a-f0-9]{64}$/.test(id)) throw new ServerError(400, 'invalid_media_id', 'Invalid media ID.');
    return join(this.directory, id);
  }
}
