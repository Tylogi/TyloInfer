import { validateMediaCapabilities, visionInputs } from '../../shared/inference/media/capabilities.ts';
import { validateMediaInput } from '../../shared/inference/media/validation.ts';
import { createHash, randomUUID } from 'node:crypto';
import { ServerError, errorMessage } from '../../shared/inference/errors.ts';
import type { Message } from '../../shared/inference/types.ts';
import type { Sessions, SessionRow } from './sessions.ts';
import type { BeginGeneration, GenerationRecord, PreparedGeneration, SessionArchive, SessionSummary, StoredMessage } from './types.ts';
import { canonical, immutable, json, messages as validateMessages, object, revision, text } from './validation.ts';

interface RequestRow {
  request_id: string; fingerprint: string; model: string; state: GenerationRecord['state']; input_ids: string; output_ids: string;
  snapshot: string; error: string | null; metrics: string | null; created_at: string; finished_at: string | null;
}

export type SessionDetails = { title?: string; metadata?: Record<string, unknown> };
interface MediaPreparation { inputs?: ReturnType<typeof visionInputs>; deferMedia?: boolean }
interface ForkOptions { title?: string; expectedRevision?: number }
export class Session {
  readonly id: string;
  private readonly sessions: Sessions;
  private readonly active = new Map<string, AbortController>();

  constructor(sessions: Sessions, id: string) { this.sessions = sessions; this.id = id; }

  snapshot(): SessionSummary {
    const row = this.sessions.database.connection.prepare('SELECT * FROM sessions WHERE id=?').get(this.id) as unknown as SessionRow | undefined;
    if (!row) throw new ServerError(404, 'session_not_found', 'Session does not exist.');
    return this.sessions.summary(row);
  }

  messages(): StoredMessage[] {
    this.snapshot();
    const rows = this.sessions.database.connection.prepare(`SELECT messages.id,messages.message,messages.created_at FROM session_messages
      JOIN messages ON messages.id=session_messages.message_id WHERE session_id=? ORDER BY position`).all(this.id) as unknown as
      { id: string; message: string; created_at: string }[];
    return rows.map((row) => ({ ...JSON.parse(row.message) as Message, id: row.id, createdAt: row.created_at }));
  }

  update(input: SessionDetails, expectedRevision?: number): SessionSummary {
    object(input, 'Session update');
    if (input.title !== undefined) text(input.title, 'Session title', 1000);
    if (input.metadata !== undefined) { object(input.metadata, 'Session metadata'); json(input.metadata, 64 * 1024); }
    return this.sessions.database.transaction(() => {
      const current = this.writable(expectedRevision);
      this.sessions.database.connection.prepare('UPDATE sessions SET title=?,metadata=?,revision=revision+1,updated_at=? WHERE id=?')
        .run(input.title ?? current.title, json(input.metadata ?? current.metadata), new Date().toISOString(), this.id);
      return this.snapshot();
    });
  }

  append(input: Message[], expectedRevision: number): { session: SessionSummary; messages: StoredMessage[] } {
    validateMessages(input);
    if (!input.length) throw new ServerError(400, 'empty_messages', 'At least one message is required.');
    this.sessions.media.requireReferences(input);
    return this.sessions.database.transaction(() => {
      this.writable(expectedRevision);
      if (input.some(message => Array.isArray(message.content) && message.content.some(part => part.type !== 'text')))
        validateMediaInput([...this.messages(), ...input], this.sessions.media);
      const messages = this.insertMessages(input);
      this.advance();
      return { session: this.snapshot(), messages };
    });
  }

  begin(input: BeginGeneration, inputs?: () => ReturnType<typeof visionInputs> | undefined): PreparedGeneration {
    const plan = this.prepare(input);
    if (plan.replay) return plan.replay;
    return plan.start({ inputs: plan.needsVision ? inputs?.() : undefined });
  }

  prepare(input: BeginGeneration) {
    object(input, 'Generation request');
    text(input.requestId, 'Request ID', 128);
    text(input.model, 'Model ID', 512);
    revision(input.expectedRevision);
    validateMessages(input.messages);
    if (input.options !== undefined) { object(input.options, 'Generation options'); json(input.options); }
    this.sessions.media.requireReferences(input.messages);
    const fingerprint = createHash('sha256').update(canonical(input)).digest('hex');
    const existing = this.requestRow(input.requestId);
    if (existing) return { replay: this.replay(existing, fingerprint) };
    this.writable(input.expectedRevision);
    const history = this.messages().map(({ id: _id, createdAt: _createdAt, ...message }) => message);
    history.push(...input.messages);
    if (!history.length) throw new ServerError(400, 'empty_messages', 'Generation requires at least one message.');
    const media = validateMediaInput(history, this.sessions.media, input.options?.enableVision);
    const hasMedia = Boolean(media.images || media.videos || media.audio || media.documents);
    return {
      needsVision: Boolean(media.images || media.videos),
      start: ({ inputs, deferMedia = false }: MediaPreparation = {}) => {
        if (inputs) validateMediaCapabilities(media, inputs);
        return this.start(input, fingerprint, history, deferMedia && hasMedia);
      },
    };
  }

  // Model resolution can yield. Recheck the request and revision before writing.
  private start(input: BeginGeneration, fingerprint: string, history: Message[], deferInput: boolean): PreparedGeneration {
    const controller = new AbortController();
    const result: PreparedGeneration = this.sessions.database.transaction(() => {
      const duplicate = this.requestRow(input.requestId);
      if (duplicate) return this.replay(duplicate, fingerprint);
      this.writable(input.expectedRevision);
      this.sessions.media.requireReferences(input.messages);
      const appended = deferInput ? [] : this.insertMessages(input.messages);
      if (appended.length) this.advance();
      this.sessions.database.connection.prepare(`INSERT INTO session_requests
        (session_id,request_id,fingerprint,model,state,input_ids,output_ids,snapshot,created_at) VALUES(?,?,?,?,'running',?,'[]',?,?)`)
        .run(this.id, input.requestId, fingerprint, input.model, json(appended.map((item) => item.id)), json(history), new Date().toISOString());
      return { started: true, record: this.request(input.requestId), messages: immutable(history), signal: controller.signal };
    });
    if (!result.started) return result;
    const { requestId } = input;
    this.active.set(requestId, controller);
    // Reserve the request ID for cancellation while the media decoder runs.
    // A rejected attachment must never become part of the next turn.
    if (deferInput) result.pendingInput = {
      commit: () => { this.sessions.database.transaction(() => {
        controller.signal.throwIfAborted();
        this.sessions.media.requireReferences(input.messages);
        const appended = this.insertMessages(input.messages);
        if (appended.length) this.advance();
        this.sessions.database.connection.prepare("UPDATE session_requests SET input_ids=? WHERE session_id=? AND request_id=? AND state='running'")
          .run(json(appended.map(item => item.id)), this.id, requestId);
      }); },
      discard: () => {
        this.sessions.database.connection.prepare("DELETE FROM session_requests WHERE session_id=? AND request_id=? AND state='running'")
          .run(this.id, requestId);
        this.active.delete(requestId);
      },
    };
    return result;
  }

  complete(requestId: string, output: Message, metrics?: Record<string, unknown>): GenerationRecord {
    validateMessages([output]);
    if (output.role !== 'assistant') throw new ServerError(400, 'invalid_output', 'Generation output must be an assistant message.');
    this.sessions.media.requireReferences([output]);
    if (metrics !== undefined) { object(metrics, 'Generation metrics'); json(metrics); }
    return this.sessions.database.transaction(() => {
      const current = this.request(requestId);
      if (current.state !== 'running') return current;
      const messages = this.insertMessages([output]);
      this.sessions.database.connection.prepare("UPDATE session_requests SET state='completed',output_ids=?,metrics=?,finished_at=? WHERE session_id=? AND request_id=? AND state='running'")
        .run(json(messages.map((message) => message.id)), metrics === undefined ? null : json(metrics), new Date().toISOString(), this.id, requestId);
      this.advance();
      return this.request(requestId);
    });
  }

  fail(requestId: string, error: unknown): GenerationRecord {
    return this.finish(requestId, 'failed', errorMessage(error));
  }

  cancel(requestId: string): GenerationRecord {
    const record = this.finish(requestId, 'cancelled', 'Generation was cancelled.');
    if (record.state === 'cancelled') this.active.get(requestId)?.abort(new ServerError(499, 'generation_cancelled', 'Generation was cancelled.'));
    return record;
  }

  release(requestId: string) {
    if (!this.active.has(requestId)) return;
    if (this.request(requestId).state === 'running') throw new ServerError(409, 'generation_active', 'Finish the generation before releasing its handle.');
    this.active.delete(requestId);
  }

  request(requestId: string): GenerationRecord {
    this.snapshot();
    const row = this.requestRow(requestId);
    if (!row) throw new ServerError(404, 'generation_not_found', 'Generation does not exist.');
    return this.record(row);
  }

  requests(): GenerationRecord[] {
    this.snapshot();
    const rows = this.sessions.database.connection.prepare('SELECT * FROM session_requests WHERE session_id=? ORDER BY created_at DESC,request_id').all(this.id) as unknown as RequestRow[];
    return rows.map((row) => this.record(row));
  }

  fork(messageId: string, options: ForkOptions = {}): Session {
    let fork: Session | undefined;
    try {
      return this.sessions.database.transaction(() => {
        const current = this.writable(options.expectedRevision);
        const position = this.position(messageId);
        fork = this.sessions.create({ title: options.title ?? current.title, metadata: current.metadata });
        this.sessions.database.connection.prepare(`INSERT INTO session_messages(session_id,message_id,position)
          SELECT ?,message_id,position FROM session_messages WHERE session_id=? AND position<=?`).run(fork.id, this.id, position);
        this.sessions.database.connection.prepare('UPDATE sessions SET revision=1 WHERE id=?').run(fork.id);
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
      const removed = this.sessions.database.connection.prepare('SELECT message_id FROM session_messages WHERE session_id=? AND position>?').all(this.id, position) as { message_id: string }[];
      const removedIds = new Set(removed.map((row) => row.message_id));
      if (!removedIds.size) return this.snapshot();
      for (const record of this.requests()) {
        if ([...record.inputMessageIds, ...record.outputMessageIds].some((id) => removedIds.has(id))) {
          this.sessions.database.connection.prepare('DELETE FROM session_requests WHERE session_id=? AND request_id=?').run(this.id, record.requestId);
        }
      }
      this.sessions.database.connection.prepare('DELETE FROM session_messages WHERE session_id=? AND position>?').run(this.id, position);
      this.sessions.collectMessages();
      this.advance();
      return this.snapshot();
    });
  }

  archive(archived = true): SessionSummary {
    if (typeof archived !== 'boolean') throw new ServerError(400, 'invalid_input', 'archived must be a boolean.');
    return this.sessions.database.transaction(() => {
      this.idle();
      this.sessions.database.connection.prepare('UPDATE sessions SET archived=?,revision=revision+1,updated_at=? WHERE id=?').run(Number(archived), new Date().toISOString(), this.id);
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

  async export(): Promise<SessionArchive> {
    const captured = this.sessions.database.transaction(() => {
      const summary = this.snapshot();
      const messages = this.messages().map(({ id: _id, createdAt: _createdAt, ...message }) => message);
      return { summary, messages };
    });
    const media = [];
    for (const id of this.sessions.media.references(captured.messages)) {
      const record = this.sessions.media.get(id);
      media.push({ id, name: record.name, mimeType: record.mimeType, data: (await this.sessions.media.read(id)).toString('base64') });
    }
    return { format: 'tyloinfer.session', version: 1, session: { title: captured.summary.title, metadata: captured.summary.metadata }, messages: captured.messages, media };
  }

  interrupt() {
    for (const [requestId, controller] of this.active) {
      this.finish(requestId, 'interrupted', 'Server is shutting down.');
      controller.abort(new ServerError(503, 'server_stopping', 'Server is shutting down.'));
    }
  }

  private insertMessages(input: Message[]): StoredMessage[] {
    const current = this.sessions.database.connection.prepare('SELECT COALESCE(MAX(position),-1) AS last FROM session_messages WHERE session_id=?').get(this.id) as { last: number };
    let position = current.last + 1;
    const createdAt = new Date().toISOString();
    return input.map((message) => {
      const id = randomUUID();
      const encoded = json(message);
      this.sessions.database.connection.prepare('INSERT INTO messages(id,message,created_at) VALUES(?,?,?)').run(id, encoded, createdAt);
      this.sessions.database.connection.prepare('INSERT INTO session_messages(session_id,message_id,position) VALUES(?,?,?)').run(this.id, id, position++);
      return { ...JSON.parse(encoded) as Message, id, createdAt };
    });
  }

  private finish(requestId: string, state: 'failed' | 'cancelled' | 'interrupted', error: string): GenerationRecord {
    return this.sessions.database.transaction(() => {
      const current = this.request(requestId);
      if (current.state !== 'running') return current;
      this.sessions.database.connection.prepare('UPDATE session_requests SET state=?,error=?,finished_at=? WHERE session_id=? AND request_id=? AND state=\'running\'')
        .run(state, error.slice(0, 8192), new Date().toISOString(), this.id, requestId);
      return this.request(requestId);
    });
  }

  private requestRow(requestId: string) {
    return this.sessions.database.connection.prepare('SELECT * FROM session_requests WHERE session_id=? AND request_id=?').get(this.id, requestId) as unknown as RequestRow | undefined;
  }

  private replay(row: RequestRow, fingerprint: string): PreparedGeneration {
    if (row.fingerprint !== fingerprint) throw new ServerError(409, 'request_conflict', 'Request ID was already used with different input.');
    if (row.state === 'running') throw new ServerError(409, 'generation_active', 'This request is still running.');
    return { started: false, record: this.record(row), messages: immutable(JSON.parse(row.snapshot) as Message[]) };
  }

  private record(row: RequestRow): GenerationRecord {
    return {
      requestId: row.request_id, model: row.model, state: row.state,
      inputMessageIds: JSON.parse(row.input_ids), outputMessageIds: JSON.parse(row.output_ids),
      ...(row.error === null ? {} : { error: row.error }), ...(row.metrics === null ? {} : { metrics: JSON.parse(row.metrics) }),
      createdAt: row.created_at, ...(row.finished_at === null ? {} : { finishedAt: row.finished_at }),
    };
  }

  private checkRevision(current: SessionSummary, expected: number) {
    revision(expected);
    if (current.revision !== expected) throw new ServerError(409, 'revision_conflict', `Session revision is ${current.revision}.`);
  }

  private idle(): SessionSummary {
    const current = this.snapshot();
    if (this.active.size || this.sessions.database.connection.prepare("SELECT 1 FROM session_requests WHERE session_id=? AND state='running'").get(this.id)) {
      throw new ServerError(409, 'session_busy', 'Generation and resource cleanup must finish first.');
    }
    return current;
  }

  private writable(expectedRevision?: number): SessionSummary {
    const current = this.idle();
    if (expectedRevision !== undefined) this.checkRevision(current, expectedRevision);
    if (current.archived) throw new ServerError(409, 'session_archived', 'An archived session cannot be changed.');
    return current;
  }

  private advance() {
    this.sessions.database.connection.prepare('UPDATE sessions SET revision=revision+1,updated_at=? WHERE id=?').run(new Date().toISOString(), this.id);
  }

  private position(messageId: string) {
    text(messageId, 'Message ID', 128);
    const row = this.sessions.database.connection.prepare('SELECT position FROM session_messages WHERE session_id=? AND message_id=?').get(this.id, messageId) as { position: number } | undefined;
    if (!row) throw new ServerError(404, 'message_not_found', 'Message does not belong to this session.');
    return row.position;
  }
}
