import { randomUUID } from 'node:crypto';
import { Readable } from 'node:stream';
import type { Database } from '../../shared/inference/db/database.ts';
import { ServerError } from '../../shared/inference/errors.ts';
import type { Media } from '../../shared/inference/media/media.ts';
import { MAX_MEDIA_BYTES } from '../../shared/inference/media/media.ts';
import { type SessionDetails, Session } from './session.ts';
import { Presets } from './presets.ts';
import type { SessionStorageArchive, SessionSummary } from '../../shared/contracts/api/sessions.ts';
import { json, messages, object, text } from './validation.ts';

export interface SessionRow {
  id: string;
  title: string;
  metadata: string;
  revision: number;
  archived: number;
  created_at: string;
  updated_at: string;
}

interface SessionListOptions {
  limit?: number;
  offset?: number;
  archived?: boolean;
}
interface ConnectionState {
  owners: Map<string, Session>;
  pendingInterruptions: Map<string, string>;
}

// Multiple listeners can share one open database. Recovery runs only once per connection.
const connections = new WeakMap<Database, ConnectionState>();

function* decodeAttachment(data: string) {
  // Decode complete base64 quartets one write at a time.
  const chunk = 256 * 1024;
  for (let offset = 0; offset < data.length; offset += chunk)
    yield Buffer.from(data.slice(offset, offset + chunk), 'base64');
}

export class Sessions {
  readonly presets: Presets;
  readonly database: Database;
  readonly media: Media;
  // Preserve handle identity while a caller holds it. Only running generations
  // need a strong reference for cancellation, cleanup and server shutdown.
  private readonly instances = new Map<string, WeakRef<Session>>();
  private readonly active = new Set<Session>();
  private readonly live: ConnectionState;
  private readonly retired = new FinalizationRegistry<string>((id) => {
    if (!this.instances.get(id)?.deref()) this.instances.delete(id);
  });

  constructor(database: Database, media: Media) {
    this.database = database;
    this.media = media;
    database.connection.exec(`
      CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, metadata TEXT NOT NULL,
        revision INTEGER NOT NULL DEFAULT 0 CHECK(revision >= 0), archived INTEGER NOT NULL DEFAULT 0 CHECK(archived IN (0,1)),
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY, message TEXT NOT NULL, created_at TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS session_messages (
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        message_id TEXT NOT NULL REFERENCES messages(id), position INTEGER NOT NULL,
        PRIMARY KEY(session_id, position), UNIQUE(session_id, message_id)
      );
      CREATE INDEX IF NOT EXISTS session_messages_message ON session_messages(message_id);
      CREATE TABLE IF NOT EXISTS session_requests (
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        request_id TEXT NOT NULL, fingerprint TEXT NOT NULL, model TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('running','completed','failed','cancelled','interrupted')),
        input_ids TEXT NOT NULL, output_ids TEXT NOT NULL DEFAULT '[]', snapshot TEXT NOT NULL,
        error TEXT, metrics TEXT, created_at TEXT NOT NULL, finished_at TEXT,
        PRIMARY KEY(session_id, request_id)
      );
      CREATE UNIQUE INDEX IF NOT EXISTS one_running_request ON session_requests(session_id) WHERE state='running';
    `);
    let live = connections.get(database);
    if (!live) {
      database.connection
        .prepare(
          "UPDATE session_requests SET state='interrupted',error='Server stopped before generation finished.',finished_at=? WHERE state='running'",
        )
        .run(new Date().toISOString());
      live = { owners: new Map(), pendingInterruptions: new Map() };
      connections.set(database, live);
    }
    this.live = live;
    this.presets = new Presets(database);
  }

  create(input: SessionDetails = {}): Session {
    object(input, 'Session');
    const title = input.title ?? 'New session';
    text(title, 'Session title', 1000);
    const metadata = input.metadata ?? {};
    object(metadata, 'Session metadata');
    const id = randomUUID();
    const now = new Date().toISOString();
    this.database.connection
      .prepare(
        'INSERT INTO sessions(id,title,metadata,revision,archived,created_at,updated_at) VALUES(?,?,?,0,0,?,?)',
      )
      .run(id, title, json(metadata, 64 * 1024), now, now);
    return this.get(id);
  }

  get(id: string): Session {
    text(id, 'Session ID', 128);
    if (!this.database.connection.prepare('SELECT 1 FROM sessions WHERE id=?').get(id))
      throw new ServerError(404, 'session_not_found', 'Session does not exist.');
    let session = this.instances.get(id)?.deref();
    if (!session) {
      session = new Session(this, id);
      this.instances.set(id, new WeakRef(session));
      this.retired.register(session, id);
    }
    return session;
  }

  list(options: SessionListOptions = {}): SessionSummary[] {
    const limit = options.limit ?? 50;
    const offset = options.offset ?? 0;
    if (
      !Number.isInteger(limit) ||
      limit < 1 ||
      limit > 200 ||
      !Number.isSafeInteger(offset) ||
      offset < 0
    )
      throw new ServerError(400, 'invalid_pagination', 'Invalid session pagination.');
    const rows =
      options.archived === undefined
        ? this.database.connection
            .prepare('SELECT * FROM sessions ORDER BY updated_at DESC,id LIMIT ? OFFSET ?')
            .all(limit, offset)
        : this.database.connection
            .prepare(
              'SELECT * FROM sessions WHERE archived=? ORDER BY updated_at DESC,id LIMIT ? OFFSET ?',
            )
            .all(Number(options.archived), limit, offset);
    return (rows as unknown as SessionRow[]).map((row) => this.summary(row));
  }

  summary(row: SessionRow): SessionSummary {
    const metadata: unknown = JSON.parse(row.metadata);
    object(metadata, 'Session metadata');
    return {
      id: row.id,
      title: row.title,
      metadata,
      revision: row.revision,
      archived: row.archived === 1,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    };
  }

  async import(archive: SessionStorageArchive, signal?: AbortSignal): Promise<Session> {
    signal?.throwIfAborted();
    object(archive, 'Session archive');
    if (archive.format !== 'tyloinfer.session' || archive.version !== 1)
      throw new ServerError(400, 'invalid_archive', 'Unsupported session archive.');
    object(archive.session, 'Archived session');
    text(archive.session.title, 'Session title', 1000);
    object(archive.session.metadata, 'Session metadata');
    json(archive.session.metadata, 64 * 1024);
    messages(archive.messages);
    if (!Array.isArray(archive.media) || archive.media.length > 1024)
      throw new ServerError(
        400,
        'invalid_archive',
        'Archive media must contain at most 1024 entries.',
      );
    const ids = new Set<string>();
    let size = 0;
    for (const item of archive.media) {
      object(item, 'Archived media');
      text(item.id, 'Media ID', 64);
      text(item.name, 'Media name', 1024);
      text(item.mimeType, 'Media MIME type', 128);
      if (
        typeof item.data !== 'string' ||
        item.data.length % 4 ||
        !/^[A-Za-z0-9+/]*={0,2}$/.test(item.data)
      )
        throw new ServerError(400, 'invalid_archive', 'Archive media must use base64 encoding.');
      size += Buffer.byteLength(item.data, 'base64');
      if (size > MAX_MEDIA_BYTES)
        throw new ServerError(413, 'archive_too_large', 'Archive media exceeds 512 MiB.');
      if (ids.has(item.id))
        throw new ServerError(400, 'invalid_archive', 'Archive media has a duplicate ID.');
      ids.add(item.id);
    }
    for (const id of this.media.references(archive.messages)) {
      if (!ids.has(id))
        throw new ServerError(400, 'invalid_archive', 'Archive is missing referenced media.');
    }
    const uploads = archive.media.map((details) => ({
      source: Readable.from(decodeAttachment(details.data)),
      details,
    }));
    let session: Session | undefined;
    try {
      return await this.media.putBatch(
        uploads,
        (records) => {
          if (records.some((record, index) => record.id !== archive.media[index]!.id))
            throw new ServerError(400, 'invalid_archive', 'Archive media has an invalid checksum.');
          session = this.create(archive.session);
          if (archive.messages.length) session.append(archive.messages, 0);
          return session;
        },
        signal,
      );
    } catch (error) {
      if (session) this.instances.delete(session.id);
      throw error;
    }
  }

  get pendingInterruptions() {
    return this.live.pendingInterruptions;
  }
  owner(id: string) {
    return this.live.owners.get(id);
  }

  retain(session: Session): void {
    this.live.owners.set(session.id, session);
    this.active.add(session);
  }

  release(session: Session): void {
    if (this.owner(session.id) === session) this.live.owners.delete(session.id);
    this.active.delete(session);
  }

  forget(id: string): void {
    this.instances.delete(id);
    this.pendingInterruptions.delete(id);
  }

  collectMessages() {
    this.database.connection.exec(
      'DELETE FROM messages WHERE NOT EXISTS(SELECT 1 FROM session_messages WHERE session_messages.message_id=messages.id)',
    );
  }

  close(): void {
    for (const session of this.active) session.interrupt();
  }
}
