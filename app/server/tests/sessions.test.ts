import { itemAt } from './itemAt.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test, type TestContext } from 'node:test';
import { Database } from '../../shared/inference/db/database.ts';
import { Media } from '../../shared/inference/media/media.ts';
import { Sessions } from '../sessions/sessions.ts';
import { generationOptions, messages as apiMessages } from '../api/validation.ts';
import type { BeginGeneration } from '../sessions/types.ts';

async function fixture(t: TestContext) {
  const directory = await mkdtemp(join(tmpdir(), 'tyloinfer-sessions-'));
  const database = new Database(join(directory, 'server.sqlite'));
  const media = new Media(database, join(directory, 'media'));
  const sessions = new Sessions(database, media);
  t.after(async () => {
    try {
      // The restart test closes SQLite while a request is still running.
      if (database.connection.isOpen) {
        try {
          sessions.close();
        } finally {
          database.close();
        }
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
  return { directory, database, media, sessions };
}

function request(overrides: Partial<BeginGeneration> = {}): BeginGeneration {
  return {
    requestId: 'first',
    expectedRevision: 0,
    messages: [{ role: 'user', content: 'hello' }],
    model: 'test-model',
    ...overrides,
  };
}

void test('an automatic SQLite rollback preserves the original write failure', async (t) => {
  const { database } = await fixture(t);
  database.connection.exec(`CREATE TEMP TRIGGER unavailable BEFORE INSERT ON settings
    BEGIN SELECT RAISE(ROLLBACK,'storage unavailable'); END`);
  assert.throws(
    () =>
      database.transaction(() =>
        database.transaction(() => {
          database.setSetting('write', 1);
        }),
      ),
    /storage unavailable/,
  );
  assert.equal(database.connection.isTransaction, false);
  database.connection.exec('DROP TRIGGER unavailable');
  database.transaction(() => database.setSetting('write', 2));
  assert.equal(database.getSetting('write', 0), 2);
});

void test('a second API on the same connection preserves live turns and cancels the owning request', async (t) => {
  const { database, media, sessions } = await fixture(t);
  const first = sessions.create();
  const active = first.begin(request());
  const sibling = new Sessions(database, media);
  const mirror = sibling.get(first.id);
  assert.equal(mirror.request('first').state, 'running');
  const other = sibling.create();
  const pending = other.begin(request());
  assert.equal(mirror.cancel('first').state, 'cancelled');
  assert.equal(active.signal?.aborted, true);
  assert.throws(() => mirror.append([{ role: 'user', content: 'early' }], 1), {
    code: 'session_busy',
  });
  first.release('first');
  const next = first.begin(request({ requestId: 'next', expectedRevision: 1 }));
  sibling.close();
  assert.equal(pending.signal?.aborted, true);
  assert.equal(next.signal?.aborted, false);
  other.release('first');
  first.complete('next', { role: 'assistant', content: 'done' });
  first.release('next');
  assert.equal(mirror.request('next').state, 'completed');
});

void test('cleanup after a committed turn works even if SQLite becomes unavailable', async (t) => {
  const { database, sessions } = await fixture(t);
  for (const state of ['completed', 'cancelled', 'failed'] as const) {
    const session = sessions.create();
    session.begin(request());
    assert.throws(() => session.release('first'), { code: 'generation_active' });
    if (state === 'completed') session.complete('first', { role: 'assistant', content: 'answer' });
    else if (state === 'cancelled') session.cancel('first');
    else session.fail('first', 'turn failed');
    const unavailable = t.mock.method(database.connection, 'prepare', () => {
      throw Object.assign(new Error('read failure'), { code: 'ERR_SQLITE_ERROR', errcode: 10 });
    });
    try {
      session.release('first');
    } finally {
      unavailable.mock.restore();
    }
    assert.equal(session.request('first').state, state);
    assert.equal(
      session.begin(request({ requestId: 'retry', expectedRevision: session.snapshot().revision }))
        .started,
      true,
    );
    session.cancel('retry');
    session.release('retry');
  }
});

void test('failed cancellation storage cannot strand an active request after space returns', async (t) => {
  const { database, sessions } = await fixture(t);
  const session = sessions.create({});
  const started = session.begin(request());
  database.connection
    .exec(`CREATE TEMP TRIGGER unavailable BEFORE UPDATE OF state ON session_requests
    BEGIN SELECT RAISE(ABORT,'storage unavailable'); END`);
  assert.throws(() => session.cancel('first'), {
    status: 503,
    code: 'session_storage_unavailable',
  });
  assert.equal(started.signal?.aborted, true);
  assert.throws(() => session.complete('first', { role: 'assistant', content: 'late' }), {
    code: 'session_storage_unavailable',
  });
  session.release('first');
  assert.throws(() => session.begin(request()), { code: 'session_storage_unavailable' });
  database.connection.exec('DROP TRIGGER unavailable');
  const recovered = sessions.get(session.id);
  assert.equal(recovered.request('first').state, 'interrupted');
  assert.equal(recovered.begin(request()).started, false);
  assert.equal(recovered.messages().length, 1);
  const next = recovered.begin(request({ requestId: 'retry', expectedRevision: 1 }));
  assert.equal(next.started, true);
  recovered.complete('retry', { role: 'assistant', content: 'ok' });
  recovered.release('retry');
  assert.equal(recovered.request('retry').state, 'completed');
});

void test('shutdown interrupts every active stream even while SQLite refuses updates', async (t) => {
  const { database, sessions } = await fixture(t);
  const turns = Array.from({ length: 3 }, () => sessions.create({}));
  const work = turns.map((session) => session.begin(request()));
  database.connection
    .exec(`CREATE TEMP TRIGGER unavailable BEFORE UPDATE OF state ON session_requests
    BEGIN SELECT RAISE(ROLLBACK,'storage unavailable'); END`);
  sessions.close();
  for (const task of work) assert.equal(task.signal?.aborted, true);
  for (const session of turns) session.release('first');
  database.connection.exec('DROP TRIGGER unavailable');
  for (const session of turns) assert.equal(session.request('first').state, 'interrupted');
});

void test('identity, transaction rollback, and revisions protect session state', async (t) => {
  const { database, sessions } = await fixture(t);
  const session = sessions.create({ title: 'Example' });
  assert.equal(sessions.get(session.id), session);
  database.connection.exec(
    "CREATE TRIGGER reject_request BEFORE INSERT ON session_requests BEGIN SELECT RAISE(ABORT,'reject request'); END;",
  );
  assert.throws(() => session.begin(request()), /reject request/);
  assert.deepEqual(session.messages(), []);
  assert.equal(session.snapshot().revision, 0);
  database.connection.exec('DROP TRIGGER reject_request');
  const prepared = session.begin(request());
  assert.equal(prepared.started, true);
  assert.equal(prepared.signal?.aborted, false);
  assert.ok(Object.isFrozen(prepared.messages));
  assert.ok(Object.isFrozen(prepared.messages[0]));
  assert.throws(() => session.append([{ role: 'user', content: 'racing input' }], 1), {
    code: 'session_busy',
  });
  assert.throws(() => session.begin(request()), { code: 'generation_active' });
  assert.equal(
    session.complete('first', { role: 'assistant', content: 'world' }).state,
    'completed',
  );
  assert.throws(() => session.append([{ role: 'user', content: 'still cleaning' }], 2), {
    code: 'session_busy',
  });
  session.release('first');
  assert.equal(session.snapshot().revision, 2);
  assert.throws(() => session.append([{ role: 'user', content: 'stale' }], 0), {
    code: 'revision_conflict',
  });
  assert.deepEqual(
    session.messages().map((message) => message.content),
    ['hello', 'world'],
  );
});

void test('media preflight cannot overwrite a newer turn or repeat a completed request', async (t) => {
  const { sessions } = await fixture(t);
  const session = sessions.create();
  const first = session.prepare(request());
  const retry = session.prepare(request());
  const stale = session.prepare(request({ requestId: 'different' }));
  assert.ok(first.start && retry.start && stale.start);
  assert.equal(first.start().started, true);
  assert.throws(() => retry.start(), { code: 'generation_active' });
  session.complete('first', { role: 'assistant', content: 'ok' });
  session.release('first');
  assert.equal(retry.start().started, false);
  assert.throws(() => stale.start(), { code: 'revision_conflict' });
  assert.equal(session.messages().length, 2);
  assert.equal(session.requests().length, 1);
});

void test('deferred input callbacks cannot duplicate messages or discard a retry with the same ID', async (t) => {
  const { sessions, media } = await fixture(t);
  const file = await media.put(Buffer.from('video'), { name: 'video.mp4', mimeType: 'video/mp4' });
  const session = sessions.create();
  const start = () =>
    session.prepare(
      request({
        messages: [{ role: 'user', content: [{ type: 'video', mediaId: file.id }] }],
      }),
    ).start!({ deferMedia: true }).pendingInput!;
  const first = start();
  first.discard();
  const retry = start();
  first.commit();
  first.discard();
  assert.equal(session.request('first').state, 'running');
  assert.equal(session.messages().length, 0);
  retry.commit();
  retry.commit();
  retry.discard();
  assert.equal(session.messages().length, 1);
  assert.equal(session.snapshot().revision, 1);
  assert.equal(
    session.complete('first', { role: 'assistant', content: 'done' }).state,
    'completed',
  );
  session.release('first');
});

void test('replays completed requests and rejects reuse with a different payload', async (t) => {
  const { sessions } = await fixture(t);
  const session = sessions.create();
  session.begin(request());
  session.complete('first', { role: 'assistant', content: 'answer' }, { tokens: 2 });
  session.release('first');
  const replay = session.begin(request());
  assert.equal(replay.started, false);
  assert.equal(replay.record.state, 'completed');
  assert.equal(replay.signal, undefined);
  assert.deepEqual(replay.record.metrics, { tokens: 2 });
  assert.equal(session.messages().length, 2);
  assert.throws(() => session.begin(request({ model: 'another-model' })), {
    code: 'request_conflict',
  });
});

void test('replaying a long session uses its original history without storing a copy per turn', async (t) => {
  const { sessions, database } = await fixture(t);
  const session = sessions.create();
  const inputs: BeginGeneration[] = [];
  const body = 'x'.repeat(4096);
  for (let i = 0; i < 64; ++i) {
    const input = request({
      requestId: String(i),
      expectedRevision: 2 * i,
      messages: [{ role: 'user', content: 'input ' + i + body }],
    });
    inputs.push(input);
    session.begin(input);
    session.complete(input.requestId, { role: 'assistant', content: 'output ' + i });
    session.release(input.requestId);
  }
  for (const index of [0, 31, 63]) {
    const replay = session.begin(inputs[index]!);
    assert.equal(replay.started, false);
    assert.equal(replay.messages.length, index * 2 + 1);
    assert.equal(replay.messages.at(-1)?.content, 'input ' + index + body);
    if (index) assert.equal(replay.messages.at(-2)?.content, 'output ' + (index - 1));
    assert.ok(Object.isFrozen(replay.messages));
  }
  const { bytes } = database.connection
    .prepare(
      'SELECT SUM(length(CAST(snapshot AS BLOB))) AS bytes FROM session_requests WHERE session_id=?',
    )
    .get(session.id) as { bytes: number };
  assert.ok(bytes < 128 * inputs.length, 'snapshot bytes: ' + bytes);
  assert.equal(session.requests().length, inputs.length);

  const original = session.messages();
  session.rewind(original[63]!.id, session.snapshot().revision);
  assert.equal(session.requests().length, 32);
  assert.equal(session.begin(inputs[31]!).messages.length, 63);
  assert.throws(() => session.request('32'), { code: 'generation_not_found' });
  database.connection
    .prepare('UPDATE session_requests SET snapshot=? WHERE session_id=? AND request_id=?')
    .run(JSON.stringify(inputs[0]!.messages), session.id, '0');
  assert.deepEqual(session.begin(inputs[0]!).messages, inputs[0]!.messages);
});

void test('rewinding removes an empty-input cancelled turn that depended on removed history', async (t) => {
  const { sessions } = await fixture(t);
  const session = sessions.create();
  const { messages } = session.append(
    [
      { role: 'user', content: 'before' },
      { role: 'assistant', content: 'after' },
    ],
    0,
  );
  const input = request({ messages: [], expectedRevision: 1 });
  session.begin(input);
  session.cancel('first');
  session.release('first');
  assert.equal(session.begin(input).messages.length, 2);
  session.rewind(messages[0]!.id, 1);
  session.append([{ role: 'assistant', content: 'new' }], session.snapshot().revision);
  assert.throws(() => session.request('first'), { code: 'generation_not_found' });
});

void test('cancellation is available immediately and prevents a late output commit', async (t) => {
  const { sessions } = await fixture(t);
  const session = sessions.create();
  const prepared = session.begin(request());
  let signalled = false;
  prepared.signal!.addEventListener('abort', () => {
    signalled = true;
    assert.equal(session.request('first').state, 'cancelled');
  });
  assert.equal(session.cancel('first').state, 'cancelled');
  assert.equal(signalled, true);
  assert.equal(prepared.signal!.aborted, true);
  assert.equal(
    session.complete('first', { role: 'assistant', content: 'late output' }).state,
    'cancelled',
  );
  assert.equal(session.fail('first', new Error('late error')).state, 'cancelled');
  assert.deepEqual(
    session.messages().map((message) => message.content),
    ['hello'],
  );
  assert.throws(() => session.begin(request({ requestId: 'next', expectedRevision: 1 })), {
    code: 'session_busy',
  });
  session.release('first');
  const next = session.begin(request({ requestId: 'next', expectedRevision: 1 }));
  session.complete('next', { role: 'assistant', content: 'second answer' });
  assert.equal(session.cancel('next').state, 'completed');
  assert.equal(next.signal!.aborted, false);
  session.release('next');
});

void test('forks share historical messages while rewind and delete preserve other sessions', async (t) => {
  const { sessions } = await fixture(t);
  const original = sessions.create();
  const added = original.append(
    [
      { role: 'user', content: 'one' },
      { role: 'assistant', content: 'two' },
    ],
    0,
  ).messages;
  const fork = original.fork(itemAt(added, 1).id, { title: 'Branch', expectedRevision: 1 });
  assert.deepEqual(
    fork.messages().map((message) => message.id),
    added.map((message) => message.id),
  );
  original.rewind(itemAt(added, 0).id, 1);
  assert.deepEqual(
    original.messages().map((message) => message.content),
    ['one'],
  );
  assert.deepEqual(
    fork.messages().map((message) => message.content),
    ['one', 'two'],
  );
  original.delete();
  assert.throws(() => original.snapshot(), { code: 'session_not_found' });
  assert.equal(fork.messages().length, 2);
  fork.archive();
  assert.throws(() => fork.append([{ role: 'user', content: 'blocked' }], 2), {
    code: 'session_archived',
  });
  assert.equal(itemAt(sessions.list({ archived: true }), 0).id, fork.id);
  fork.archive(false);
  fork.append([{ role: 'user', content: 'three' }], fork.snapshot().revision);
  assert.equal(fork.messages().length, 3);
  fork.rewind(null, fork.snapshot().revision);
  assert.deepEqual(fork.messages(), []);
});

void test('exports and imports referenced media with a new session identity', async (t) => {
  const { media, sessions } = await fixture(t);
  const file = await media.put(Buffer.from('attachment'), {
    name: 'notes.txt',
    mimeType: 'text/plain',
  });
  const original = sessions.create({ title: 'With media', metadata: { topic: 'test' } });
  original.append([{ role: 'user', content: [{ type: 'document', mediaId: file.id }] }], 0);
  const archive = await original.export();
  const imported = await sessions.import(archive);
  assert.notEqual(imported.id, original.id);
  assert.deepEqual(imported.snapshot().metadata, { topic: 'test' });
  assert.deepEqual(itemAt(imported.messages(), 0).content, itemAt(original.messages(), 0).content);
  assert.notEqual(itemAt(imported.messages(), 0).id, itemAt(original.messages(), 0).id);
  await assert.rejects(sessions.import({ ...archive, media: [] }), { code: 'invalid_archive' });
  await assert.rejects(
    sessions.import({
      ...archive,
      media: [{ ...itemAt(archive.media, 0), data: Buffer.from('tampered').toString('base64') }],
    }),
    { code: 'invalid_archive' },
  );
  assert.equal(sessions.list().length, 2);
});

void test('imports large attachments without retaining partial files or overwriting shared records on failure', async (t) => {
  const { database, sessions, media } = await fixture(t);
  const details = { name: 'sample.bin', mimeType: 'application/octet-stream' };
  const shared = await media.put(Buffer.from('shared'), details);
  const bytes = Buffer.alloc(4 * 1024 * 1024 + 1, 0x37);
  const id = createHash('sha256').update(bytes).digest('hex');
  const original = sessions.create();
  original.append([{ role: 'user', content: [{ type: 'document', mediaId: shared.id }] }], 0);
  const archive = await original.export();
  archive.media.push({ ...details, id, data: bytes.toString('base64') });
  archive.messages.push({ role: 'user', content: [{ type: 'document', mediaId: id }] });
  for (const data of ['a', 'a===', '==ab', 'ab=c', 'abc!']) {
    await assert.rejects(sessions.import({ ...archive, media: [{ ...archive.media[1]!, data }] }), {
      code: 'invalid_archive',
    });
  }
  database.connection.exec(
    "CREATE TRIGGER reject_import BEFORE INSERT ON messages BEGIN SELECT RAISE(ABORT,'reject import'); END;",
  );
  await assert.rejects(sessions.import(archive), /reject import/);
  assert.deepEqual(await readdir(media.directory), [shared.id]);
  assert.throws(() => media.get(id), { code: 'media_not_found' });
  assert.equal(sessions.list().length, 1);
  database.connection.exec('DROP TRIGGER reject_import');
  const restored = await sessions.import(archive);
  assert.deepEqual((await restored.export()).media, archive.media);
  assert.equal((await media.read(shared.id)).toString(), 'shared');
});

void test('visual history is checked before a new turn and preserved across replay, import and rewind', async (t) => {
  const { media, sessions } = await fixture(t);
  const session = sessions.create();
  const file = await media.put(Buffer.from('video'), { name: 'video.mp4', mimeType: 'video/mp4' });
  const video = { type: 'video' as const, mediaId: file.id };
  const [first] = session.append([{ role: 'user', content: [video] }], 0).messages;
  const input = request({ expectedRevision: 1, messages: [{ role: 'user', content: [video] }] });
  const capabilities = {
    architecture: 'minicpmo',
    image_input: true,
    video_input: true,
    interleaved_vision: false,
  };
  assert.throws(() => session.begin(input, () => capabilities), { code: 'multiple_videos' });
  assert.equal(session.snapshot().revision, 1);
  assert.equal(session.messages().length, 1);
  session.begin(input, () => ({
    ...capabilities,
    architecture: 'qwen4',
    interleaved_vision: true,
  }));
  session.complete('first', { role: 'assistant', content: 'same video' }, {});
  session.release('first');
  assert.equal(
    session.begin(input, () => assert.fail('replay consulted the model')).started,
    false,
  );
  const imported = await sessions.import(await session.export());
  assert.deepEqual(
    imported.messages().map((m) => m.content),
    [[video], [video], 'same video'],
  );
  assert.ok(first);
  session.rewind(first.id, session.snapshot().revision);
  assert.deepEqual(
    session.messages().map((m) => m.content),
    [[video]],
  );
});

void test('import rolls back the session and messages when an append fails', async (t) => {
  const { database, sessions } = await fixture(t);
  database.connection.exec(
    "CREATE TRIGGER reject_message BEFORE INSERT ON messages BEGIN SELECT RAISE(ABORT,'reject message'); END;",
  );
  await assert.rejects(
    sessions.import({
      format: 'tyloinfer.session',
      version: 1,
      session: { title: 'Broken import', metadata: {} },
      messages: [{ role: 'user', content: 'hello' }],
      media: [],
    }),
    /reject message/,
  );
  assert.deepEqual(sessions.list(), []);
  assert.equal(
    database.connection.prepare('SELECT COUNT(*) AS count FROM messages').get()!.count,
    0,
  );
  database.connection.exec('DROP TRIGGER reject_message');
  const session = sessions.create();
  session.append([{ role: 'user', content: 'still usable' }], 0);
  assert.equal(session.messages().length, 1);
});

void test('restart marks unfinished requests interrupted without replaying them', async (t) => {
  const { directory, database, sessions } = await fixture(t);
  const original = sessions.create();
  original.begin(request());
  database.close();
  const reopened = new Database(join(directory, 'server.sqlite'));
  try {
    const restored = new Sessions(reopened, new Media(reopened, join(directory, 'media')));
    const session = restored.get(original.id);
    assert.equal(session.request('first').state, 'interrupted');
    assert.equal(session.begin(request()).started, false);
    assert.deepEqual(
      session.messages().map((message) => message.content),
      ['hello'],
    );
    const next = session.begin(request({ requestId: 'next', expectedRevision: 1 }));
    assert.equal(next.started, true);
    restored.close();
    assert.equal(next.signal?.aborted, true);
  } finally {
    reopened.close();
  }
});

void test('presets persist and validation rejects unknown media and invalid data', async (t) => {
  const { sessions } = await fixture(t);
  const preset = sessions.presets.create({
    name: 'Careful',
    model: 'example',
    options: { temperature: 0.2 },
  });
  assert.equal(sessions.presets.get(preset.id).options.temperature, 0.2);
  sessions.presets.update(preset.id, { name: 'Quick', options: { temperature: 0.8 } });
  assert.equal(itemAt(sessions.presets.list(), 0).name, 'Quick');
  sessions.presets.delete(preset.id);
  assert.throws(() => sessions.presets.get(preset.id), { code: 'preset_not_found' });
  const session = sessions.create();
  assert.throws(
    () =>
      session.append(
        [{ role: 'user', content: [{ type: 'document', mediaId: '0'.repeat(64) }] }],
        0,
      ),
    { code: 'media_not_found' },
  );
  assert.throws(() => session.begin(request({ expectedRevision: -1 })), {
    code: 'invalid_revision',
  });
  assert.equal(session.snapshot().revision, 0);
});

void test('new messages reject old envelopes and malformed content before persistence', async (t) => {
  const { sessions } = await fixture(t);
  const session = sessions.create();
  for (const message of [
    { role: 'user', content: 'text', parts: [] },
    { role: 'user', content: [{ type: 'image', media: { id: 'old-reference' } }] },
    { role: 'user', content: [{ type: 'text' }] },
    { role: 'user', content: [{ type: 'unknown' }] },
    {
      role: 'user',
      content: [{ type: 'image_url', image_url: { url: 'https://example.invalid/image.png' } }],
    },
    {
      role: 'user',
      content: [{ type: 'video_url', video_url: { url: 'file:///private/video.mp4' } }],
    },
    {
      role: 'user',
      content: [
        { type: 'image_url', image_url: { url: 'data:image/png;base64,YQ==', path: '/private' } },
      ],
    },
    {
      role: 'user',
      content: [
        { type: 'input_audio', input_audio: { data: 'YQ==', format: 'wav', path: '/private' } },
      ],
    },
    {
      role: 'assistant',
      content: null,
      tool_calls: [{ id: 'call', type: 'function', function: { name: 'example', arguments: {} } }],
    },
  ]) {
    assert.throws(() => session.append([message as never], 0));
    assert.throws(() => apiMessages([message]));
  }
  assert.equal(
    apiMessages([
      {
        role: 'user',
        content: [
          { type: 'image_url', image_url: { url: 'data:image/png;base64,YQ==', detail: 'low' } },
        ],
      },
    ]).length,
    1,
  );
  assert.equal(session.snapshot().revision, 0);
  assert.deepEqual(session.messages(), []);
});

void test('OpenAI message and option validation keeps private media internal', () => {
  const input = [
    {
      role: 'developer',
      content: null,
      name: null,
      reasoning_content: null,
      refusal: null,
      annotations: null,
      audio: null,
      tool_calls: [
        {
          index: 0,
          id: 'call-1',
          type: 'function',
          function: { name: 'lookup', arguments: '{}' },
        },
      ],
    },
    { role: 'assistant', content: undefined, name: 'assistant' },
    {
      role: 'user',
      content: [
        { type: 'video_url', video_url: null },
        { type: 'text', text: 'kept' },
      ],
    },
  ] as unknown[];
  assert.doesNotThrow(() => apiMessages(input));
  assert.deepEqual(input[0], {
    role: 'developer',
    content: null,
    tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'lookup', arguments: '{}' } }],
  });
  assert.deepEqual(input[1], { role: 'assistant', content: null, name: 'assistant' });
  assert.deepEqual(input[2], {
    role: 'user',
    content: [{ type: 'text', text: 'kept' }],
  });
  assert.throws(
    () =>
      apiMessages([{ role: 'user', content: [{ type: 'image', mediaId: 'a'.repeat(64) }] }], {
        allowMediaId: false,
      }),
    { code: 'invalid_media_id' },
  );
  assert.deepEqual(
    generationOptions({
      stop: 'DONE',
      topK: null,
      tools: [
        {
          type: 'function',
          function: { name: 'lookup' },
        },
      ],
    }),
    {
      stop: ['DONE'],
      tools: [
        {
          type: 'function',
          function: { name: 'lookup' },
        },
      ],
    },
  );
  assert.throws(() => generationOptions({ stop: Array.from({ length: 17 }, () => 'x') }), {
    code: 'invalid_field',
  });
  assert.throws(() => generationOptions({ stop: '' }), { code: 'invalid_field' });
  assert.doesNotThrow(() => generationOptions({ stop: [' ', '\n'] }));
});
