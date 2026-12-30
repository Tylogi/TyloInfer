import { Readable } from 'node:stream';
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';
import { text } from 'node:stream/consumers';
import { mkdirSync, unlinkSync } from 'node:fs';
import { mkdtemp, readdir, rm, symlink, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test, type TestContext } from 'node:test';
import { zipSync, strToU8 } from 'fflate';
import { Database } from '../db/database.ts';
import { validateMediaCapabilities, visionInputs } from '../../contracts/rules/capabilities.ts';
import { Media } from '../media/media.ts';
import { validateMediaInput } from '../media/validation.ts';
import { prepareMedia } from '../media/prepare.ts';

async function fixture(t: TestContext) {
  const directory = await mkdtemp(join(tmpdir(), 'tyloinfer-media-'));
  const database = new Database(join(directory, 'server.sqlite'));
  const media = new Media(database, join(directory, 'media'));
  t.after(async () => {
    database.close();
    await rm(directory, { recursive: true, force: true });
  });
  return { directory, database, media };
}

void test('media availability follows loaded components even when the model family supports more', () => {
  const health = {
    model_type: 'qwen4_text',
    model_capabilities: {
      architecture_family: 'qwen4',
      features: { image_input: true, video_input: true },
    },
  };
  assert.deepEqual(visionInputs({ ...health, vision_available: false, video_available: false }), {
    architecture: 'qwen4_text',
    image_input: false,
    video_input: false,
    interleaved_vision: false,
  });
  assert.deepEqual(visionInputs({ ...health, vision_available: 1 }), {
    architecture: 'qwen4',
    image_input: true,
    video_input: false,
    interleaved_vision: false,
  });
  assert.deepEqual(visionInputs({ ...health, vision_available: true, video_available: true }), {
    architecture: 'qwen4',
    image_input: true,
    video_input: true,
    interleaved_vision: false,
  });
});

void test('media validation counts mixed inputs and applies interleaved capability', () => {
  const messages = [
    {
      role: 'user' as const,
      content: [
        { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
        { type: 'video_url', video_url: { url: 'data:video/mp4;base64,AAAA' } },
      ],
    },
  ];
  const summary = validateMediaInput(messages);
  assert.deepEqual(summary, { images: 1, videos: 1, audio: 0, documents: 0 });
  const legacy = visionInputs({
    model_type: 'minicpmo45',
    vision_available: true,
    video_available: true,
    model_capabilities: { features: { image_input: true, video_input: true } },
  });
  assert.throws(
    () => {
      validateMediaCapabilities(summary, legacy);
    },
    { code: 'mixed_video' },
  );
  const interleaved = visionInputs({
    model_type: 'qwen4',
    vision_available: true,
    video_available: true,
    model_capabilities: {
      features: { image_input: true, video_input: true, interleaved_vision: true },
    },
  });
  assert.doesNotThrow(() => {
    validateMediaCapabilities(summary, interleaved);
  });
});

void test('history limits count repeated references and inline bytes together', () => {
  const video = { type: 'video', mediaId: 'clip' };
  const storage = {
    get: () => ({ mimeType: 'video/mp4', size: 256 << 20 }),
    read: () => assert.fail('validation read a file'),
    extractDocument: () => assert.fail('validation extracted a document'),
  };
  const inline = { type: 'video_url', video_url: { url: 'data:video/mp4;base64,YQ==' } };
  assert.equal(validateMediaInput([{ role: 'user', content: [video, video] }], storage).videos, 2);
  assert.throws(
    () => validateMediaInput([{ role: 'user', content: [video, video, inline] }], storage),
    { code: 'media_too_large' },
  );
  assert.throws(() => validateMediaInput([{ role: 'user', content: Array(65).fill(inline) }]), {
    code: 'too_many_media',
  });
});

async function tinyVideo(): Promise<Buffer> {
  const child = spawn(
    'ffmpeg',
    [
      '-loglevel',
      'error',
      '-f',
      'lavfi',
      '-i',
      'color=c=red:s=2x2:r=1',
      '-frames:v',
      '1',
      '-f',
      'mp4',
      '-movflags',
      'frag_keyframe+empty_moov',
      'pipe:1',
    ],
    { stdio: ['ignore', 'pipe', 'ignore'] },
  );
  const chunks: Buffer[] = [];
  child.stdout.on('data', (chunk: Buffer) => chunks.push(chunk));
  return await new Promise<Buffer>((resolve, reject) => {
    child.once('error', reject);
    child.once('close', (code) =>
      code === 0 ? resolve(Buffer.concat(chunks)) : reject(new Error()),
    );
  });
}

void test('video prepare without a session cache accepts returned hashes', async () => {
  const video = await tinyVideo();
  const calls: { planOnly?: boolean; bytes: number }[] = [];
  const host = {
    async prepareMedia(
      chunks: AsyncIterable<{ data: Uint8Array; input?: { planOnly?: boolean } }>,
    ) {
      let first: { planOnly?: boolean } | undefined;
      let bytes = 0;
      for await (const chunk of chunks) {
        first ??= chunk.input;
        bytes += chunk.data.byteLength;
      }
      calls.push({ planOnly: first?.planOnly, bytes });
      return {
        separator: '\n',
        placeholders: ['<video>'],
        videoHashes: first?.planOnly ? [] : ['a'.repeat(64)],
        mediaHandle: first?.planOnly ? 'plan' : 'prepared',
        sha256: 'b'.repeat(64),
        indices: first?.planOnly ? [0] : [],
      };
    },
  };
  const prepared = await prepareMedia(host, 'fixture', [
    {
      role: 'user',
      content: [
        {
          type: 'video_url',
          video_url: { url: `data:video/mp4;base64,${video.toString('base64')}` },
        },
      ],
    },
  ]);
  assert.equal(prepared.mediaHandle, 'prepared');
  assert.equal(prepared.messages[0]?.content, '<video>');
  assert.ok(calls.length >= 2);
  assert.equal(calls[0]?.planOnly, true);
  assert.equal(calls.at(-1)?.planOnly, false);
  assert.ok((calls.at(-1)?.bytes ?? 0) > 0);
});

void test('failed temporary cleanup leaves the original error and cleans later files', async (t) => {
  const { media } = await fixture(t);
  const warn = t.mock.method(console, 'warn', () => {});
  const failure = new Error('failed commit');
  const uploads = ['a', 'b'].map((name) => ({
    source: Buffer.from(name),
    details: { name, mimeType: 'text/plain' },
  }));
  const staging = media as unknown as { stage: Media['stage'] };
  const stage = staging.stage.bind(media);
  const temporary: string[] = [];
  t.mock.method(staging, 'stage', async (...args: Parameters<typeof stage>) => {
    const item = await stage(...args);
    temporary.push(item.temporary);
    return item;
  });
  await assert.rejects(
    media.putBatch(uploads, () => {
      // A directory in the first file's place makes unlink fail even as root.
      unlinkSync(temporary[0]!);
      mkdirSync(temporary[0]!);
      throw failure;
    }),
    (error) => error === failure,
  );
  assert.equal(warn.mock.callCount(), 1);
  assert.equal((await readdir(media.directory)).length, 1);
});

void test('rollback continues when a published file cannot be removed', async (t) => {
  const { media, database } = await fixture(t);
  const warn = t.mock.method(console, 'warn', () => {});
  const failure = new Error('commit failed');
  const uploads = ['a', 'b'].map((name) => ({
    source: Buffer.from(name),
    details: { name, mimeType: 'text/plain' },
  }));
  const transact = database.transaction.bind(database);
  let first: string;
  t.mock.method(database, 'transaction', (run: () => unknown) =>
    transact(() => {
      run();
      unlinkSync(first);
      mkdirSync(first);
      throw failure;
    }),
  );
  await assert.rejects(
    media.putBatch(uploads, (records) => {
      first = join(media.directory, records[0]!.id);
    }),
    (error) => error === failure,
  );
  assert.equal(warn.mock.callCount(), 1);
  assert.equal((await readdir(media.directory)).length, 1);
});

void test('uploads are content addressed, streamed, and bounded', async (t) => {
  const { media } = await fixture(t);
  const input = Readable.from([Buffer.from('hello '), Buffer.from('world')]);
  const record = await media.put(input, { name: '../note.txt', mimeType: 'text/plain' });
  assert.equal(record.name, 'note.txt');
  assert.equal(record.size, 11);
  assert.equal(record.id, 'b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9');
  assert.equal((await media.read(record.id)).toString(), 'hello world');
  assert.equal(await text(media.stream(record.id)), 'hello world');
  assert.equal(
    (await media.put(Buffer.from('hello world'), { name: 'same.txt', mimeType: 'text/plain' })).id,
    record.id,
  );
  const tooLarge = Readable.from(Array<Buffer>(65).fill(Buffer.alloc(8 * 1024 * 1024)));
  await assert.rejects(
    media.put(tooLarge, { name: 'large.bin', mimeType: 'application/octet-stream' }),
    { code: 'media_too_large' },
  );
  assert.deepEqual(await readdir(media.directory), [record.id]);
});

void test('failed media registration removes the new file and keeps earlier attachments usable', async (t) => {
  const { database, media } = await fixture(t);
  const details = { name: 'sample.txt', mimeType: 'text/plain' };
  const old = await media.put(Buffer.from('saved'), details);
  database.connection.exec(`CREATE TEMP TRIGGER unavailable BEFORE INSERT ON media
    BEGIN SELECT RAISE(ROLLBACK,'registration failed'); END`);
  await assert.rejects(media.put(Buffer.from('lost'), details), /registration failed/);
  assert.deepEqual(await readdir(media.directory), [old.id]);
  assert.equal((await media.read(old.id)).toString(), 'saved');
  database.connection.exec(`
    DROP TRIGGER unavailable;
    CREATE TABLE media_receipts(id TEXT REFERENCES media(id) DEFERRABLE INITIALLY DEFERRED);
    CREATE TRIGGER reject_commit AFTER INSERT ON media BEGIN INSERT INTO media_receipts VALUES('missing'); END;
  `);
  await assert.rejects(media.put(Buffer.from('lost'), details), /FOREIGN KEY/);
  assert.deepEqual(await readdir(media.directory), [old.id]);
  database.connection.exec('DROP TRIGGER reject_commit');
  const attempts = await Promise.all(
    Array.from({ length: 4 }, () => media.put(Buffer.from('lost'), details)),
  );
  assert.equal(new Set(attempts.map((m) => m.id)).size, 1);
  assert.equal((await readdir(media.directory)).length, 2);
});

void test('media rejects paths, symlinks, and changed contents', async (t) => {
  const { directory, media } = await fixture(t);
  assert.throws(() => media.get('../server.sqlite'), { code: 'invalid_media_id' });
  const record = await media.put(Buffer.from('safe'), { name: 'safe.txt', mimeType: 'text/plain' });
  await writeFile(join(media.directory, record.id), 'evil');
  await assert.rejects(media.open(record.id), { code: 'media_corrupt' });
  await assert.rejects(media.read(record.id), { code: 'media_corrupt' });
  await unlink(join(media.directory, record.id));
  await writeFile(join(directory, 'private.txt'), 'safe');
  await t.test('symbolic links are rejected', async (t) => {
    try {
      await symlink(join(directory, 'private.txt'), join(media.directory, record.id));
    } catch (error) {
      if (process.platform === 'win32' && (error as NodeJS.ErrnoException).code === 'EPERM') {
        t.skip('Creating file symlinks requires Windows developer mode or elevated privileges');
        return;
      }
      throw error;
    }
    await assert.rejects(media.read(record.id), { code: 'media_unavailable' });
  });
});

void test('extracts UTF-8, UTF-16, and DOCX text with safe XML handling', async (t) => {
  const { media } = await fixture(t);
  const plain = await media.put(Buffer.from(' hello\0 world '), {
    name: 'test.md',
    mimeType: 'text/markdown',
  });
  assert.equal((await media.extractDocument(plain.id)).text, 'hello world');
  assert.equal(media.documents.get(plain.id).extractor, 'text');
  const utf16 = await media.put(
    Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('你好', 'utf16le')]),
    { name: 'utf16.txt', mimeType: 'text/plain' },
  );
  assert.equal((await media.extractDocument(utf16.id)).text, '你好');
  const xml =
    '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>first &amp; second</w:t><w:tab/><w:t>end</w:t></w:r></w:p><w:p><w:r><w:t>next</w:t></w:r></w:p></w:body></w:document>';
  const docx = await media.put(zipSync({ 'word/document.xml': strToU8(xml) }), {
    name: 'sample.docx',
    mimeType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  });
  assert.equal((await media.extractDocument(docx.id)).text, 'first & second\tend\n\nnext');
  const malicious = await media.put(
    zipSync({ 'word/document.xml': strToU8('<!DOCTYPE a SYSTEM "file:///private"><a/>') }),
    { name: 'bad.docx', mimeType: 'application/zip' },
  );
  await assert.rejects(media.extractDocument(malicious.id), { code: 'invalid_docx' });
  const malformed = await media.put(Buffer.from([0xff]), {
    name: 'bad.txt',
    mimeType: 'text/plain',
  });
  await assert.rejects(media.extractDocument(malformed.id), { code: 'invalid_document' });
});

function simplePdf(): Buffer {
  const stream = 'BT /F1 12 Tf 72 720 Td (Hello PDF) Tj ET';
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>',
    `<< /Length ${Buffer.byteLength(stream)} >>\nstream\n${stream}\nendstream`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
  ];
  let result = '%PDF-1.4\n';
  const offsets = [0];
  for (let i = 0; i < objects.length; i++) {
    offsets.push(Buffer.byteLength(result));
    result += `${i + 1} 0 obj\n${objects[i]}\nendobj\n`;
  }
  const xref = Buffer.byteLength(result);
  result += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const offset of offsets.slice(1)) result += `${String(offset).padStart(10, '0')} 00000 n \n`;
  result += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`;
  return Buffer.from(result);
}

void test('extracts PDF text and rejects invalid PDF documents', async (t) => {
  const { media } = await fixture(t);
  const file = await media.put(simplePdf(), { name: 'sample.pdf', mimeType: 'application/pdf' });
  const document = await media.extractDocument(file.id);
  assert.equal(document.text, 'Hello PDF');
  assert.equal(document.pages, 1);
  const invalid = await media.put(Buffer.from('not a PDF'), {
    name: 'invalid.pdf',
    mimeType: 'application/pdf',
  });
  await assert.rejects(media.extractDocument(invalid.id), { code: 'invalid_document' });
});
