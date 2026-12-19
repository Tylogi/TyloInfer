import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test, type TestContext } from 'node:test';
import { Database } from '../../shared/inference/db/database.ts';
import { Media } from '../../shared/inference/media/media.ts';
import { Sessions } from '../sessions/sessions.ts';
import { messages as apiMessages } from '../api/validation.ts';
import type { BeginGeneration } from '../sessions/types.ts';

async function fixture(t: TestContext) {
  const directory = await mkdtemp(join(tmpdir(), 'tyloinfer-sessions-'));
  const database = new Database(join(directory, 'server.sqlite'));
  const media = new Media(database, join(directory, 'media'));
  const sessions = new Sessions(database, media);
  t.after(async () => { try { sessions.close(); database.close(); } catch {} await rm(directory, { recursive: true, force: true }); });
  return { directory, database, media, sessions };
}

function request(overrides: Partial<BeginGeneration> = {}): BeginGeneration {
  return { requestId: 'first', expectedRevision: 0, messages: [{ role: 'user', content: 'hello' }], model: 'test-model', ...overrides };
}

test('identity, transaction rollback, and revisions protect session state', async (t) => {
  const { database, sessions } = await fixture(t);
  const session = sessions.create({ title: 'Example' });
  assert.equal(sessions.get(session.id), session);
  database.connection.exec("CREATE TRIGGER reject_request BEFORE INSERT ON session_requests BEGIN SELECT RAISE(ABORT,'reject request'); END;");
  assert.throws(() => session.begin(request()), /reject request/);
  assert.deepEqual(session.messages(), []);
  assert.equal(session.snapshot().revision, 0);
  database.connection.exec('DROP TRIGGER reject_request');
  const prepared = session.begin(request());
  assert.equal(prepared.started, true);
  assert.equal(prepared.signal?.aborted, false);
  assert.ok(Object.isFrozen(prepared.messages));
  assert.ok(Object.isFrozen(prepared.messages[0]));
  assert.throws(() => session.append([{ role: 'user', content: 'racing input' }], 1), { code: 'session_busy' });
  assert.throws(() => session.begin(request()), { code: 'generation_active' });
  assert.equal(session.complete('first', { role: 'assistant', content: 'world' }).state, 'completed');
  assert.throws(() => session.append([{ role: 'user', content: 'still cleaning' }], 2), { code: 'session_busy' });
  session.release('first');
  assert.equal(session.snapshot().revision, 2);
  assert.throws(() => session.append([{ role: 'user', content: 'stale' }], 0), { code: 'revision_conflict' });
  assert.deepEqual(session.messages().map((message) => message.content), ['hello', 'world']);
});

test('media preflight cannot overwrite a newer turn or repeat a completed request', async t => {
  const { sessions } = await fixture(t);
  const session = sessions.create();
  const first = session.prepare(request());
  const retry = session.prepare(request());
  const stale = session.prepare(request({ requestId: 'different' }));
  assert.ok(first.start && retry.start && stale.start);
  assert.equal(first.start().started, true);
  assert.throws(() => retry.start!(), { code: 'generation_active' });
  session.complete('first', { role: 'assistant', content: 'ok' });
  session.release('first');
  assert.equal(retry.start().started, false);
  assert.throws(() => stale.start!(), { code: 'revision_conflict' });
  assert.equal(session.messages().length, 2);
  assert.equal(session.requests().length, 1);
});

test('replays completed requests and rejects reuse with a different payload', async (t) => {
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
  assert.throws(() => session.begin(request({ model: 'another-model' })), { code: 'request_conflict' });
});

test('cancellation is available immediately and prevents a late output commit', async (t) => {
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
  assert.equal(session.complete('first', { role: 'assistant', content: 'late output' }).state, 'cancelled');
  assert.equal(session.fail('first', new Error('late error')).state, 'cancelled');
  assert.deepEqual(session.messages().map((message) => message.content), ['hello']);
  assert.throws(() => session.begin(request({ requestId: 'next', expectedRevision: 1 })), { code: 'session_busy' });
  session.release('first');
  const next = session.begin(request({ requestId: 'next', expectedRevision: 1 }));
  session.complete('next', { role: 'assistant', content: 'second answer' });
  assert.equal(session.cancel('next').state, 'completed');
  assert.equal(next.signal!.aborted, false);
  session.release('next');
});

test('forks share historical messages while rewind and delete preserve other sessions', async (t) => {
  const { sessions } = await fixture(t);
  const original = sessions.create();
  const added = original.append([{ role: 'user', content: 'one' }, { role: 'assistant', content: 'two' }], 0).messages;
  const fork = original.fork(added[1]!.id, { title: 'Branch', expectedRevision: 1 });
  assert.deepEqual(fork.messages().map((message) => message.id), added.map((message) => message.id));
  original.rewind(added[0]!.id, 1);
  assert.deepEqual(original.messages().map((message) => message.content), ['one']);
  assert.deepEqual(fork.messages().map((message) => message.content), ['one', 'two']);
  original.delete();
  assert.throws(() => original.snapshot(), { code: 'session_not_found' });
  assert.equal(fork.messages().length, 2);
  fork.archive();
  assert.throws(() => fork.append([{ role: 'user', content: 'blocked' }], 2), { code: 'session_archived' });
  assert.equal(sessions.list({ archived: true })[0]!.id, fork.id);
  fork.archive(false);
  fork.append([{ role: 'user', content: 'three' }], fork.snapshot().revision);
  assert.equal(fork.messages().length, 3);
  fork.rewind(null, fork.snapshot().revision);
  assert.deepEqual(fork.messages(), []);
});

test('exports and imports referenced media with a new session identity', async (t) => {
  const { media, sessions } = await fixture(t);
  const file = await media.put(Buffer.from('attachment'), { name: 'notes.txt', mimeType: 'text/plain' });
  const original = sessions.create({ title: 'With media', metadata: { topic: 'test' } });
  original.append([{ role: 'user', content: [{ type: 'document', mediaId: file.id }] }], 0);
  const archive = await original.export();
  const imported = await sessions.import(archive);
  assert.notEqual(imported.id, original.id);
  assert.deepEqual(imported.snapshot().metadata, { topic: 'test' });
  assert.deepEqual(imported.messages()[0]!.content, original.messages()[0]!.content);
  assert.notEqual(imported.messages()[0]!.id, original.messages()[0]!.id);
  await assert.rejects(sessions.import({ ...archive, media: [] }), { code: 'invalid_archive' });
  await assert.rejects(sessions.import({ ...archive, media: [{ ...archive.media[0]!, data: Buffer.from('tampered').toString('base64') }] }), { code: 'invalid_archive' });
  assert.equal(sessions.list().length, 2);
});

test('visual history is checked before a new turn and preserved across replay, import and rewind', async t => {
  const { media, sessions } = await fixture(t);
  const session = sessions.create();
  const file = await media.put(Buffer.from('video'), { name: 'video.mp4', mimeType: 'video/mp4' });
  const video = { type: 'video', mediaId: file.id };
  const [first] = session.append([{ role: 'user', content: [video] }], 0).messages;
  const input = request({ expectedRevision: 1, messages: [{ role: 'user', content: [video] }] });
  const capabilities = { architecture: 'minicpmo', image_input: true, video_input: true, interleaved_vision: false };
  assert.throws(() => session.begin(input, () => capabilities), { code: 'multiple_videos' });
  assert.equal(session.snapshot().revision, 1);
  assert.equal(session.messages().length, 1);
  session.begin(input, () => ({ ...capabilities, architecture: 'qwen4', interleaved_vision: true }));
  session.complete('first', { role: 'assistant', content: 'same video' }, {});
  session.release('first');
  assert.equal(session.begin(input, () => assert.fail('replay consulted the model')).started, false);
  const imported = await sessions.import(await session.export());
  assert.deepEqual(imported.messages().map(m => m.content), [[video], [video], 'same video']);
  session.rewind(first!.id, session.snapshot().revision);
  assert.deepEqual(session.messages().map(m => m.content), [[video]]);
});

test('import rolls back the session and messages when an append fails', async (t) => {
  const { database, sessions } = await fixture(t);
  database.connection.exec("CREATE TRIGGER reject_message BEFORE INSERT ON messages BEGIN SELECT RAISE(ABORT,'reject message'); END;");
  await assert.rejects(sessions.import({
    format: 'tyloinfer.session', version: 1,
    session: { title: 'Broken import', metadata: {} },
    messages: [{ role: 'user', content: 'hello' }], media: [],
  }), /reject message/);
  assert.deepEqual(sessions.list(), []);
  assert.equal(database.connection.prepare('SELECT COUNT(*) AS count FROM messages').get()!.count, 0);
  database.connection.exec('DROP TRIGGER reject_message');
  const session = sessions.create();
  session.append([{ role: 'user', content: 'still usable' }], 0);
  assert.equal(session.messages().length, 1);
});

test('restart marks unfinished requests interrupted without replaying them', async (t) => {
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
    assert.deepEqual(session.messages().map((message) => message.content), ['hello']);
    const next = session.begin(request({ requestId: 'next', expectedRevision: 1 }));
    assert.equal(next.started, true);
    restored.close();
    assert.equal(next.signal?.aborted, true);
  } finally {
    reopened.close();
  }
});

test('presets persist and validation rejects unknown media and invalid data', async (t) => {
  const { sessions } = await fixture(t);
  const preset = sessions.presets.create({ name: 'Careful', model: 'example', options: { temperature: 0.2 } });
  assert.equal(sessions.presets.get(preset.id).options.temperature, 0.2);
  sessions.presets.update(preset.id, { name: 'Quick', options: { temperature: 0.8 } });
  assert.equal(sessions.presets.list()[0]!.name, 'Quick');
  sessions.presets.delete(preset.id);
  assert.throws(() => sessions.presets.get(preset.id), { code: 'preset_not_found' });
  const session = sessions.create();
  assert.throws(() => session.append([{ role: 'user', content: [{ type: 'document', mediaId: '0'.repeat(64) }] }], 0), { code: 'media_not_found' });
  assert.throws(() => session.begin(request({ expectedRevision: -1 })), { code: 'invalid_revision' });
  assert.equal(session.snapshot().revision, 0);
});

test('new messages reject old envelopes and malformed content before persistence', async (t) => {
  const { sessions } = await fixture(t);
  const session = sessions.create();
  for (const message of [
    { role: 'user', content: 'text', parts: [] },
    { role: 'user', content: [{ type: 'image', media: { id: 'old-reference' } }] },
    { role: 'user', content: [{ type: 'text' }] },
    { role: 'user', content: [{ type: 'unknown' }] },
    { role: 'user', content: [{ type: 'image_url', image_url: { url: 'https://example.invalid/image.png' } }] },
    { role: 'user', content: [{ type: 'video_url', video_url: { url: 'file:///private/video.mp4' } }] },
    { role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,YQ==', path: '/private' } }] },
    { role: 'user', content: [{ type: 'input_audio', input_audio: { data: 'YQ==', format: 'wav', path: '/private' } }] },
    { role: 'assistant', content: null, tool_calls: [{ id: 'call', type: 'function', function: { name: 'example', arguments: {} } }] },
  ]) {
    assert.throws(() => session.append([message as never], 0));
    assert.throws(() => apiMessages([message]));
  }
  assert.equal(apiMessages([{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,YQ==', detail: 'low' } }] }]).length, 1);
  assert.equal(session.snapshot().revision, 0);
  assert.deepEqual(session.messages(), []);
});
