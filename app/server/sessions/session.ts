import type { visionInputs } from '../../shared/contracts/rules/capabilities.ts';
import { validateMediaCapabilities } from '../../shared/contracts/rules/capabilities.ts';
import { validateMediaInput } from '../../shared/inference/media/validation.ts';
import { createHash, randomUUID } from 'node:crypto';
import { ServerError, errorMessage, storageFailure } from '../../shared/inference/errors.ts';
import type { Message } from '../../shared/inference/types.ts';
import type { Sessions, SessionRow } from './sessions.ts';
import type { BeginGeneration, PreparedGeneration } from './types.ts';
import type {
  GenerationRecord,
  SessionStorageArchive,
  SessionSummary,
  StoredMessage,
} from '../../shared/contracts/api/sessions.ts';
import {
  canonical,
  immutable,
  json,
  messages as validateMessages,
  object,
  revision,
  text,
} from './validation.ts';

interface GenerationRow {
  request_id: string;
  model: string;
  state: GenerationRecord['state'];
  input_ids: string;
  output_ids: string;
  error: string | null;
  metrics: string | null;
  created_at: string;
  finished_at: string | null;
}
interface RequestRow extends GenerationRow {
  fingerprint: string;
  snapshot: string;
}

export type SessionDetails = { title?: string; metadata?: Record<string, unknown> };
interface MediaPreparation {
  inputs?: ReturnType<typeof visionInputs>;
  deferMedia?: boolean;
  modelId?: string;
}
interface ForkOptions {
  title?: string;
  expectedRevision?: number;
}
export class Session {
  readonly id: string;
  private readonly sessions: Sessions;
  // The unique index on running requests allows one owner per session.
  private active?: { requestId: string; controller: AbortController; finished: boolean };

  constructor(sessions: Sessions, id: string) {
    this.sessions = sessions;
    this.id = id;
  }

  private storageError(error?: unknown) {
    return (
      storageFailure(error) ??
      new ServerError(
        503,
        'session_storage_unavailable',
        'Could not save the request state. Check session storage.',
      )
    );
  }

  private persistEnd<T>(requestId: string, write: () => T): T {
    try {
      return write();
    } catch (error) {
      if (
        this.active?.requestId !== requestId ||
        (error as NodeJS.ErrnoException)?.code !== 'ERR_SQLITE_ERROR'
      )
        throw error;
      const unavailable = this.storageError(error);
      this.sessions.pendingInterruptions.set(this.id, requestId);
      this.active.controller.abort(unavailable);
      throw unavailable;
    }
  }

  private recoverInterrupted(): void {
    const pending = this.sessions.pendingInterruptions;
    const requestId = pending.get(this.id);
    if (requestId === undefined) return;
    if (this.sessions.owner(this.id)) throw this.storageError();
    const db = this.sessions.database.connection;
    try {
      db.prepare(
        `UPDATE session_requests SET state='interrupted',error='Generation interrupted by a storage error.',finished_at=?
        WHERE session_id=? AND request_id=? AND state='running'`,
      ).run(new Date().toISOString(), this.id, requestId);
      // A surrounding transaction may still roll back.
      if (!db.isTransaction) pending.delete(this.id);
    } catch (error) {
      if ((error as NodeJS.ErrnoException)?.code !== 'ERR_SQLITE_ERROR') throw error;
      throw this.storageError(error);
    }
  }

  snapshot(): SessionSummary {
    this.recoverInterrupted();
    const row = this.sessions.database.connection
      .prepare('SELECT * FROM sessions WHERE id=?')
      .get(this.id) as unknown as SessionRow | undefined;
    if (!row) throw new ServerError(404, 'session_not_found', 'Session does not exist.');
    return this.sessions.summary(row);
  }

  messages(): StoredMessage[] {
    this.snapshot();
    const rows = this.sessions.database.connection
      .prepare(
        `SELECT messages.id,messages.message,messages.created_at FROM session_messages
      JOIN messages ON messages.id=session_messages.message_id WHERE session_id=? ORDER BY position`,
      )
      .all(this.id) as unknown as { id: string; message: string; created_at: string }[];
    return rows.map((row) => ({
      ...(JSON.parse(row.message) as Message),
      id: row.id,
      createdAt: row.created_at,
    }));
  }

  update(input: SessionDetails, expectedRevision?: number): SessionSummary {
    object(input, 'Session update');
    if (input.title !== undefined) text(input.title, 'Session title', 1000);
    if (input.metadata !== undefined) {
      object(input.metadata, 'Session metadata');
      json(input.metadata, 64 * 1024);
    }
    return this.sessions.database.transaction(() => {
      const current = this.writable(expectedRevision);
      this.sessions.database.connection
        .prepare(
          'UPDATE sessions SET title=?,metadata=?,revision=revision+1,updated_at=? WHERE id=?',
        )
        .run(
          input.title ?? current.title,
          json(input.metadata ?? current.metadata),
          new Date().toISOString(),
          this.id,
        );
      return this.snapshot();
    });
  }

  append(
    input: Message[],
    expectedRevision: number,
  ): { session: SessionSummary; messages: StoredMessage[] } {
    validateMessages(input);
    if (!input.length)
      throw new ServerError(400, 'empty_messages', 'At least one message is required.');
    this.sessions.media.requireReferences(input);
    return this.sessions.database.transaction(() => {
      this.writable(expectedRevision);
      if (
        input.some(
          (message) =>
            Array.isArray(message.content) && message.content.some((part) => part.type !== 'text'),
        )
      )
        validateMediaInput([...this.messages(), ...input], this.sessions.media);
      const messages = this.insertMessages(input);
      this.advance();
      return { session: this.snapshot(), messages };
    });
  }

  begin(
    input: BeginGeneration,
    inputs?: () => ReturnType<typeof visionInputs> | undefined,
  ): PreparedGeneration {
    const plan = this.prepare(input);
    if (plan.replay) return plan.replay;
    return plan.start({ inputs: plan.needsVision ? inputs?.() : undefined });
  }

  prepare(input: BeginGeneration) {
    this.recoverInterrupted();
    object(input, 'Generation request');
    text(input.requestId, 'Request ID', 128);
    text(input.model, 'Model ID', 512);
    revision(input.expectedRevision);
    validateMessages(input.messages);
    if (input.options !== undefined) {
      object(input.options, 'Generation options');
      json(input.options);
    }
    this.sessions.media.requireReferences(input.messages);
    const fingerprint = createHash('sha256').update(canonical(input)).digest('hex');
    const existing = this.requestRow(input.requestId);
    if (existing) return { replay: this.replay(existing, fingerprint, input.messages) };
    this.writable(input.expectedRevision);
    const history = this.history();
    history.push(...input.messages);
    if (!history.length)
      throw new ServerError(400, 'empty_messages', 'Generation requires at least one message.');
    const media = validateMediaInput(history, this.sessions.media, input.options?.enableVision);
    const hasMedia = Boolean(media.images || media.videos || media.audio || media.documents);
    return {
      needsVision: Boolean(media.images || media.videos),
      start: ({ inputs, deferMedia = false, modelId }: MediaPreparation = {}) => {
        if (inputs) validateMediaCapabilities(media, inputs);
        return this.start(input, fingerprint, history, deferMedia && hasMedia, modelId);
      },
    };
  }

  // Model resolution can yield. Recheck the request and revision before writing.
  private start(
    input: BeginGeneration,
    fingerprint: string,
    history: Message[],
    deferInput: boolean,
    modelId?: string,
  ): PreparedGeneration {
    const controller = new AbortController();
    const result: PreparedGeneration = this.sessions.database.transaction(() => {
      const duplicate = this.requestRow(input.requestId);
      if (duplicate) return this.replay(duplicate, fingerprint, input.messages);
      this.writable(input.expectedRevision);
      this.sessions.media.requireReferences(input.messages);
      const appended = deferInput ? [] : this.insertMessages(input.messages);
      if (appended.length) this.advance();
      // Session messages are immutable. Rewind invalidates requests crossing its boundary.
      // Keep the preceding message count; the fingerprint authenticates the input on retry.
      // The public model name can be reassigned before the session is closed.
      const snapshot = json({
        history: history.length - input.messages.length,
        ...(modelId && modelId !== input.model ? { modelId } : {}),
      });
      this.sessions.database.connection
        .prepare(
          `INSERT INTO session_requests
        (session_id,request_id,fingerprint,model,state,input_ids,output_ids,snapshot,created_at) VALUES(?,?,?,?,'running',?,'[]',?,?)`,
        )
        .run(
          this.id,
          input.requestId,
          fingerprint,
          input.model,
          json(appended.map((item) => item.id)),
          snapshot,
          new Date().toISOString(),
        );
      return {
        started: true,
        record: this.request(input.requestId),
        messages: immutable(history),
        signal: controller.signal,
      };
    });
    if (!result.started) return result;
    const { requestId } = input;
    this.active = { requestId, controller, finished: false };
    this.sessions.retain(this);
    // Reserve the request ID for cancellation while the media decoder runs.
    // A rejected attachment must never become part of the next turn.
    if (deferInput) {
      let pending = true;
      const ownsInput = () =>
        pending && this.active?.controller === controller && !this.active.finished;
      result.pendingInput = {
        commit: () => {
          controller.signal.throwIfAborted();
          if (!ownsInput()) return;
          this.sessions.database.transaction(() => {
            this.sessions.media.requireReferences(input.messages);
            const appended = this.insertMessages(input.messages);
            if (appended.length) this.advance();
            this.sessions.database.connection
              .prepare(
                "UPDATE session_requests SET input_ids=? WHERE session_id=? AND request_id=? AND state='running'",
              )
              .run(json(appended.map((item) => item.id)), this.id, requestId);
          });
          pending = false;
        },
        discard: () => {
          // A retry may already own the same public request ID.
          if (!ownsInput()) return;
          this.persistEnd(requestId, () => {
            this.sessions.database.connection
              .prepare(
                "DELETE FROM session_requests WHERE session_id=? AND request_id=? AND state='running'",
              )
              .run(this.id, requestId);
            pending = false;
            this.detach(requestId);
          });
        },
      };
    }
    return result;
  }

  complete(
    requestId: string,
    output: Message,
    metrics?: Record<string, unknown>,
  ): GenerationRecord {
    validateMessages([output]);
    if (output.role !== 'assistant')
      throw new ServerError(
        400,
        'invalid_output',
        'Generation output must be an assistant message.',
      );
    this.sessions.media.requireReferences([output]);
    if (metrics !== undefined) {
      object(metrics, 'Generation metrics');
      json(metrics);
    }
    return this.endTransaction(requestId, () => {
      const current = this.request(requestId);
      if (current.state !== 'running') return current;
      const messages = this.insertMessages([output]);
      this.sessions.database.connection
        .prepare(
          "UPDATE session_requests SET state='completed',output_ids=?,metrics=?,finished_at=? WHERE session_id=? AND request_id=? AND state='running'",
        )
        .run(
          json(messages.map((message) => message.id)),
          metrics === undefined ? null : json(metrics),
          new Date().toISOString(),
          this.id,
          requestId,
        );
      this.advance();
      return this.request(requestId);
    });
  }

  fail(requestId: string, error: unknown): GenerationRecord {
    return this.finish(requestId, 'failed', errorMessage(error));
  }

  cancel(requestId: string): GenerationRecord {
    const owner = this.sessions.owner(this.id);
    if (owner && owner !== this) return owner.cancel(requestId);
    const record = this.finish(requestId, 'cancelled', 'Generation was cancelled.');
    if (record.state === 'cancelled' && this.active?.requestId === requestId)
      this.active.controller.abort(
        new ServerError(499, 'generation_cancelled', 'Generation was cancelled.'),
      );
    return record;
  }

  release(requestId: string): void {
    if (this.active?.requestId !== requestId) return;
    if (
      !this.active.finished &&
      this.sessions.pendingInterruptions.get(this.id) !== requestId &&
      this.request(requestId).state === 'running'
    )
      throw new ServerError(
        409,
        'generation_active',
        'Finish the generation before releasing its handle.',
      );
    this.detach(requestId);
  }

  private detach(requestId: string): void {
    if (this.active?.requestId !== requestId) return;
    this.active = undefined;
    this.sessions.release(this);
  }

  request(requestId: string): GenerationRecord {
    this.snapshot();
    const row = this.requestRow(requestId);
    if (!row) throw new ServerError(404, 'generation_not_found', 'Generation does not exist.');
    return this.record(row);
  }

  contextModels(): string[] {
    this.snapshot();
    const rows = this.sessions.database.connection
      .prepare(
        `SELECT DISTINCT
      COALESCE(json_extract(snapshot, '$.modelId'), model) AS id FROM session_requests WHERE session_id=?`,
      )
      .all(this.id) as Array<{ id: string }>;
    return rows.map((row) => row.id);
  }

  requests(): GenerationRecord[] {
    this.snapshot();
    const rows = this.sessions.database.connection
      .prepare(
        `SELECT request_id,model,state,input_ids,output_ids,error,metrics,created_at,finished_at
      FROM session_requests WHERE session_id=? ORDER BY created_at DESC,request_id`,
      )
      .all(this.id) as unknown as GenerationRow[];
    return rows.map((row) => this.record(row));
  }

  fork(messageId: string, options: ForkOptions = {}): Session {
    let fork: Session | undefined;
    try {
      return this.sessions.database.transaction(() => {
        const current = this.writable(options.expectedRevision);
        const position = this.position(messageId);
        fork = this.sessions.create({
          title: options.title ?? current.title,
          metadata: current.metadata,
        });
        this.sessions.database.connection
          .prepare(
            `INSERT INTO session_messages(session_id,message_id,position)
          SELECT ?,message_id,position FROM session_messages WHERE session_id=? AND position<=?`,
          )
          .run(fork.id, this.id, position);
        this.sessions.database.connection
          .prepare('UPDATE sessions SET revision=1 WHERE id=?')
          .run(fork.id);
        return fork;
      });
    } catch (error) {
      if (fork) this.sessions.forget(fork.id);
      throw error;
    }
  }

  rewind(messageId: string | null, expectedRevision: number): SessionSummary {
    return this.sessions.database.transaction(() => {
      this.writable(expectedRevision);
      const position = messageId === null ? -1 : this.position(messageId);
      const db = this.sessions.database.connection;
      if (
        !db
          .prepare('SELECT 1 FROM session_messages WHERE session_id=? AND position>? LIMIT 1')
          .get(this.id, position)
      )
        return this.snapshot();
      // Filter on message IDs in SQLite. Reading every turn's metrics into the JS
      // heap makes rewinding a long session as expensive as exporting its history.
      db.prepare(
        `WITH removed AS MATERIALIZED (
          SELECT message_id FROM session_messages WHERE session_id=? AND position>?
        ) DELETE FROM session_requests WHERE session_id=? AND (
          (input_ids='[]' AND output_ids='[]'
            AND COALESCE(json_extract(snapshot,'$.history'),json_array_length(snapshot))>?)
          OR EXISTS (SELECT 1 FROM json_each(input_ids) WHERE value IN (SELECT message_id FROM removed))
          OR EXISTS (SELECT 1 FROM json_each(output_ids) WHERE value IN (SELECT message_id FROM removed))
        )`,
      ).run(this.id, position, this.id, position + 1);
      db.prepare('DELETE FROM session_messages WHERE session_id=? AND position>?').run(
        this.id,
        position,
      );
      this.sessions.collectMessages();
      this.advance();
      return this.snapshot();
    });
  }

  archive(archived = true): SessionSummary {
    if (typeof archived !== 'boolean')
      throw new ServerError(400, 'invalid_input', 'archived must be a boolean.');
    return this.sessions.database.transaction(() => {
      this.idle();
      this.sessions.database.connection
        .prepare('UPDATE sessions SET archived=?,revision=revision+1,updated_at=? WHERE id=?')
        .run(Number(archived), new Date().toISOString(), this.id);
      return this.snapshot();
    });
  }

  delete() {
    this.sessions.database.transaction(() => {
      this.idle();
      this.sessions.database.connection.prepare('DELETE FROM sessions WHERE id=?').run(this.id);
      this.sessions.collectMessages();
    });
    this.sessions.forget(this.id);
  }

  async export(signal?: AbortSignal): Promise<SessionStorageArchive> {
    signal?.throwIfAborted();
    const captured = this.sessions.database.transaction(() => {
      const summary = this.snapshot();
      const messages = this.messages().map(
        ({ id: _id, createdAt: _createdAt, ...message }) => message,
      );
      return { summary, messages };
    });
    const media = [];
    for (const id of this.sessions.media.references(captured.messages)) {
      const record = this.sessions.media.get(id);
      media.push({
        id,
        name: record.name,
        mimeType: record.mimeType,
        data: (await this.sessions.media.read(id, signal)).toString('base64'),
      });
    }
    return {
      format: 'tyloinfer.session',
      version: 1,
      session: { title: captured.summary.title, metadata: captured.summary.metadata },
      messages: captured.messages,
      media,
    };
  }

  interrupt(): void {
    if (!this.active || this.active.finished) return;
    const { requestId, controller } = this.active;
    try {
      this.finish(requestId, 'interrupted', 'Server is shutting down.');
    } catch (error) {
      if (this.sessions.pendingInterruptions.get(this.id) !== requestId) throw error;
    } finally {
      controller.abort(new ServerError(503, 'server_stopping', 'Server is shutting down.'));
    }
  }

  private insertMessages(input: Message[]): StoredMessage[] {
    const current = this.sessions.database.connection
      .prepare('SELECT COALESCE(MAX(position),-1) AS last FROM session_messages WHERE session_id=?')
      .get(this.id) as { last: number };
    let position = current.last + 1;
    const createdAt = new Date().toISOString();
    return input.map((message) => {
      const id = randomUUID();
      const encoded = json(message);
      this.sessions.database.connection
        .prepare('INSERT INTO messages(id,message,created_at) VALUES(?,?,?)')
        .run(id, encoded, createdAt);
      this.sessions.database.connection
        .prepare('INSERT INTO session_messages(session_id,message_id,position) VALUES(?,?,?)')
        .run(this.id, id, position++);
      return { ...(JSON.parse(encoded) as Message), id, createdAt };
    });
  }

  private endTransaction(requestId: string, write: () => GenerationRecord): GenerationRecord {
    const record = this.sessions.database.transaction(write);
    // Never re-read a committed turn during cleanup. A savepoint can still roll back.
    if (this.active?.requestId === requestId && !this.sessions.database.connection.isTransaction)
      this.active.finished = record.state !== 'running';
    return record;
  }

  private finish(
    requestId: string,
    state: 'failed' | 'cancelled' | 'interrupted',
    error: string,
  ): GenerationRecord {
    return this.persistEnd(requestId, () =>
      this.endTransaction(requestId, () => {
        const current = this.request(requestId);
        if (current.state !== 'running') return current;
        this.sessions.database.connection
          .prepare(
            "UPDATE session_requests SET state=?,error=?,finished_at=? WHERE session_id=? AND request_id=? AND state='running'",
          )
          .run(state, error.slice(0, 8192), new Date().toISOString(), this.id, requestId);
        return this.request(requestId);
      }),
    );
  }

  private requestRow(requestId: string) {
    return this.sessions.database.connection
      .prepare('SELECT * FROM session_requests WHERE session_id=? AND request_id=?')
      .get(this.id, requestId) as unknown as RequestRow | undefined;
  }

  private history(limit = -1): Message[] {
    const rows = this.sessions.database.connection
      .prepare(
        `SELECT messages.message FROM session_messages
      JOIN messages ON messages.id=session_messages.message_id WHERE session_id=? ORDER BY position LIMIT ?`,
      )
      .all(this.id, limit) as Array<{ message: string }>;
    return rows.map((row) => JSON.parse(row.message) as Message);
  }

  private replay(row: RequestRow, fingerprint: string, input: Message[]): PreparedGeneration {
    if (row.fingerprint !== fingerprint)
      throw new ServerError(
        409,
        'request_conflict',
        'Request ID was already used with different input.',
      );
    if (row.state === 'running')
      throw new ServerError(409, 'generation_active', 'This request is still running.');
    const snapshot = JSON.parse(row.snapshot) as Message[] | { history: number };
    // Older databases store the full message array.
    const messages = Array.isArray(snapshot)
      ? snapshot
      : this.history(snapshot.history).concat(input);
    return { started: false, record: this.record(row), messages: immutable(messages) };
  }

  private record(row: GenerationRow): GenerationRecord {
    return {
      requestId: row.request_id,
      model: row.model,
      state: row.state,
      inputMessageIds: JSON.parse(row.input_ids) as string[],
      outputMessageIds: JSON.parse(row.output_ids) as string[],
      ...(row.error === null ? {} : { error: row.error }),
      ...(row.metrics === null
        ? {}
        : { metrics: JSON.parse(row.metrics) as GenerationRecord['metrics'] }),
      createdAt: row.created_at,
      ...(row.finished_at === null ? {} : { finishedAt: row.finished_at }),
    };
  }

  private checkRevision(current: SessionSummary, expected: number) {
    revision(expected);
    if (current.revision !== expected)
      throw new ServerError(409, 'revision_conflict', `Session revision is ${current.revision}.`);
  }

  private idle(): SessionSummary {
    const current = this.snapshot();
    if (
      this.sessions.owner(this.id) ||
      this.sessions.database.connection
        .prepare("SELECT 1 FROM session_requests WHERE session_id=? AND state='running'")
        .get(this.id)
    ) {
      throw new ServerError(
        409,
        'session_busy',
        'Generation and resource cleanup must finish first.',
      );
    }
    return current;
  }

  private writable(expectedRevision?: number): SessionSummary {
    const current = this.idle();
    if (expectedRevision !== undefined) this.checkRevision(current, expectedRevision);
    if (current.archived)
      throw new ServerError(409, 'session_archived', 'An archived session cannot be changed.');
    return current;
  }

  private advance() {
    this.sessions.database.connection
      .prepare('UPDATE sessions SET revision=revision+1,updated_at=? WHERE id=?')
      .run(new Date().toISOString(), this.id);
  }

  private position(messageId: string) {
    text(messageId, 'Message ID', 128);
    const row = this.sessions.database.connection
      .prepare('SELECT position FROM session_messages WHERE session_id=? AND message_id=?')
      .get(this.id, messageId) as { position: number } | undefined;
    if (!row)
      throw new ServerError(404, 'message_not_found', 'Message does not belong to this session.');
    return row.position;
  }
}
