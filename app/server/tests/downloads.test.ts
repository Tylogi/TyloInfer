import { itemAt } from '../../contracts/tests/itemAt.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import { mkdtemp, readFile, readdir, realpath, rm, symlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import type { AddressInfo } from 'node:net';
import { Database } from '../../shared/inference/db/database.ts';
import { Downloads } from '../../shared/inference/models/downloads/index.ts';
import type { Download } from '../../shared/inference/models/downloads/index.ts';

const payload = Buffer.alloc(128 * 1024, 42);
const checksum = createHash('sha256').update(payload).digest('hex');

interface DownloadFixtureOptions {
  slow?: boolean;
  ignoreRange?: boolean;
  invalidRange?: boolean;
  corrupt?: boolean;
}

async function fixture(t: TestContext, options: DownloadFixtureOptions = {}) {
  const root = await mkdtemp(join(tmpdir(), 'tylo-download-'));
  const requests: string[] = [];
  const authorizations: (string | undefined)[] = [];
  const server = createServer((request, response) => {
    requests.push(request.headers.range ?? '');
    authorizations.push(request.headers.authorization);
    const offset = options.ignoreRange
      ? 0
      : Number(request.headers.range?.match(/^bytes=(\d+)-$/)?.[1] ?? 0);
    response.writeHead(offset ? 206 : 200, {
      'Content-Length': payload.length - offset,
      ETag: '"fixed-file"',
      ...(offset
        ? {
            'Content-Range': `bytes ${options.invalidRange ? offset + 1 : offset}-${payload.length - 1}/${payload.length}`,
          }
        : {}),
    });
    const content = options.corrupt ? Buffer.alloc(payload.length, 17) : payload;
    if (!options.slow) {
      response.end(content.subarray(offset));
      return;
    }
    let position = offset;
    const interval = setInterval(() => {
      if (position >= content.length) {
        clearInterval(interval);
        response.end();
        return;
      }
      response.write(content.subarray(position, position + 4096));
      position += 4096;
    }, 5);
    response.on('close', () => {
      clearInterval(interval);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/weights`;
  const db = new Database(join(root, 'server.sqlite'));
  const downloads = new Downloads(db, join(root, 'models'), { allowHttp: true, reserveBytes: 0 });
  t.after(async () => {
    await downloads.close();
    db.close();
    server.closeAllConnections();
    await new Promise<void>((resolve) =>
      server.close(() => {
        resolve();
      }),
    );
    await rm(root, { recursive: true, force: true });
  });
  return { root, db, downloads, requests, authorizations, url, options };
}

async function firstBytes(download: Download) {
  for await (const event of download.watch()) if (event.download.bytesDownloaded > 0) return;
  throw new Error('Download ended before writing bytes.');
}

function input(url: string, path = 'weights.gguf') {
  return {
    directory: 'owner/model',
    files: [{ path, url, size: payload.length, sha256: checksum }],
  };
}

void test(
  'downloads publish verified files, preserve event sequence and reuse object identity',
  { timeout: 5000 },
  async (t) => {
    const { downloads, root, url } = await fixture(t);
    const first = downloads.create(input(url));
    assert.equal(downloads.create(input(url)), first);
    assert.equal(downloads.get(first.id), first);
    downloads.start();
    assert.equal((await first.wait()).status, 'completed');
    assert.deepEqual(await readFile(join(root, 'models/owner/model/weights.gguf')), payload);
    assert.equal((await readdir(join(root, 'models/owner/model'))).length, 1);
    assert.deepEqual(
      first.events().map((event) => event.sequence),
      first.events().map((_event, index) => index + 1),
    );
    assert.equal(first.events().at(-1)?.type, 'completed');
    assert.ok(first.events(2).every((event) => event.sequence > 2));
    const reused = downloads.create(input(url));
    assert.equal((await reused.wait()).status, 'completed');
  },
);

void test(
  'same directory permits distinct files but rejects overlapping active writes',
  { timeout: 5000 },
  async (t) => {
    const { downloads, url } = await fixture(t);
    const first = downloads.create(input(url));
    const second = downloads.create(input(url, 'config.json'));
    assert.throws(() => downloads.create(input(`${url}?different`)), /already writing/);
    downloads.start();
    assert.equal((await first.wait()).status, 'completed');
    assert.equal((await second.wait()).status, 'completed');
  },
);

void test(
  'cancel preserves partial bytes and explicit retry resumes with Range under same ID',
  { timeout: 5000 },
  async (t) => {
    const { downloads, url, requests, root } = await fixture(t, { slow: true });
    const download = downloads.create(input(url));
    downloads.start();
    await firstBytes(download);
    const canceled = await download.cancel();
    assert.equal(canceled.status, 'canceled');
    assert.ok(canceled.bytesDownloaded > 0 && canceled.bytesDownloaded < payload.length);
    assert.equal(
      (await readdir(join(root, 'models/owner/model'))).filter((name) => name.endsWith('.part'))
        .length,
      1,
    );
    await download.retry();
    assert.equal((await download.wait()).status, 'completed');
    assert.ok(requests.some((range) => /^bytes=[1-9]\d*-$/.test(range)));
    assert.deepEqual(await readFile(join(root, 'models/owner/model/weights.gguf')), payload);
  },
);

void test(
  'shutdown queues unfinished downloads and restart resumes, while canceled downloads remain stopped',
  { timeout: 5000 },
  async (t) => {
    const { downloads, db, url, requests, root } = await fixture(t, { slow: true });
    const canceled = downloads.create(input(url, 'canceled.gguf'));
    const interrupted = downloads.create(input(url));
    downloads.start();
    await Promise.all([firstBytes(canceled), firstBytes(interrupted)]);
    await canceled.cancel();
    await downloads.close();
    assert.equal(interrupted.snapshot().status, 'queued');
    const restarted = new Downloads(db, join(root, 'models'), { allowHttp: true, reserveBytes: 0 });
    t.after(() => restarted.close());
    restarted.start();
    assert.equal((await restarted.get(interrupted.id).wait()).status, 'completed');
    assert.equal(restarted.get(canceled.id).snapshot().status, 'canceled');
    assert.ok(requests.some((range) => /^bytes=[1-9]\d*-$/.test(range)));
    await restarted.close();
  },
);

void test(
  'source ignoring a resumed Range restarts the partial file rather than appending',
  { timeout: 5000 },
  async (t) => {
    const { downloads, url, options, root } = await fixture(t, { slow: true });
    const download = downloads.create(input(url));
    downloads.start();
    await firstBytes(download);
    await download.cancel();
    options.ignoreRange = true;
    await download.retry();
    assert.equal((await download.wait()).status, 'completed');
    assert.deepEqual(await readFile(join(root, 'models/owner/model/weights.gguf')), payload);
  },
);

void test(
  'bad range and checksum failures never publish corrupt models',
  { timeout: 5000 },
  async (t) => {
    const { downloads, url, options, root } = await fixture(t, { slow: true });
    const download = downloads.create(input(url));
    downloads.start();
    await firstBytes(download);
    await download.cancel();
    options.invalidRange = true;
    await download.retry();
    assert.equal((await download.wait()).status, 'failed');
    assert.match(download.snapshot().error!, /byte range/);
    await assert.rejects(readFile(join(root, 'models/owner/model/weights.gguf')), {
      code: 'ENOENT',
    });
    options.invalidRange = false;
    options.ignoreRange = true;
    options.corrupt = true;
    await download.retry();
    assert.equal((await download.wait()).status, 'failed');
    assert.match(download.snapshot().error!, /SHA-256/);
    assert.equal((await readdir(join(root, 'models/owner/model'))).length, 0);
    options.corrupt = false;
    await download.retry();
    assert.equal((await download.wait()).status, 'completed');
  },
);

void test(
  'path traversal, duplicate paths and symbolic-link directories are rejected',
  { timeout: 5000 },
  async (t) => {
    const { downloads, url, root } = await fixture(t);
    assert.throws(() => downloads.create({ ...input(url), directory: '../escape' }), /relative/);
    assert.throws(() => downloads.create(input(url, 'x/../../escape')), /relative/);
    assert.throws(
      () =>
        downloads.create({
          ...input(url),
          files: [itemAt(input(url).files, 0), itemAt(input(url).files, 0)],
        }),
      /unique/,
    );
    await symlink(
      root,
      join(root, 'models/link'),
      process.platform === 'win32' ? 'junction' : 'dir',
    );
    const download = downloads.create({ ...input(url), directory: 'link/escape' });
    downloads.start();
    assert.equal((await download.wait()).status, 'failed');
    assert.match(download.snapshot().error!, /symbolic links/);
  },
);

void test('changing the download directory publishes only persisted settings', async (t) => {
  const { downloads, db, root } = await fixture(t);
  const original = downloads.directory().path;
  const next = join(root, 'new-models');
  const persist = t.mock.method(db, 'setSetting', () => {
    throw new Error('disk full');
  });
  assert.throws(() => downloads.setDirectory(next), /disk full/);
  assert.equal(downloads.directory().path, original);
  persist.mock.restore();
  const canonical = await realpath(next);
  const selected = downloads.setDirectory(next).path;
  assert.equal(await realpath(selected), canonical);
  assert.equal(db.getSetting('downloads.directory', ''), selected);
});

void test(
  'existing unverified destination files are never overwritten',
  { timeout: 5000 },
  async (t) => {
    const { downloads, url, root } = await fixture(t);
    const directory = downloads.directory().path;
    await writeFile(join(directory, 'weights.gguf'), 'my file');
    const download = downloads.create({ directory: 'another', files: input(url).files });
    // A competing path is created after acceptance, before the download starts.
    await symlink(
      directory,
      join(directory, 'another'),
      process.platform === 'win32' ? 'junction' : 'dir',
    );
    downloads.start();
    assert.equal((await download.wait()).status, 'failed');
    assert.equal(await readFile(join(root, 'models/weights.gguf'), 'utf8'), 'my file');
  },
);

void test(
  'insufficient disk reservation fails before making a network request',
  { timeout: 5000 },
  async (t) => {
    const { db, root, requests, url } = await fixture(t);
    const downloads = new Downloads(db, join(root, 'models'), {
      allowHttp: true,
      reserveBytes: Number.MAX_SAFE_INTEGER,
    });
    const download = downloads.create(input(url));
    downloads.start();
    assert.equal((await download.wait()).status, 'failed');
    assert.match(download.snapshot().error!, /disk space/);
    assert.equal(requests.length, 0);
    await downloads.close();
  },
);

void test('HTTP is disabled by default and event watching can be aborted without changing the download', async (t) => {
  const { db, root, url, downloads } = await fixture(t);
  const strict = new Downloads(db, join(root, 'models'));
  assert.throws(() => strict.create(input(url)), /HTTPS/);
  const download = downloads.create(input(url));
  const controller = new AbortController();
  const iterator = download.watch(100, controller.signal);
  const next = iterator.next();
  controller.abort();
  assert.equal((await next).done, true);
  assert.equal(download.snapshot().status, 'queued');
});

void test(
  'repository credentials are not sent to arbitrary download hosts',
  { timeout: 5000 },
  async (t) => {
    const { downloads, url, authorizations } = await fixture(t);
    const original = process.env.HF_TOKEN;
    process.env.HF_TOKEN = 'private-test-token';
    t.after(() => {
      if (original === undefined) delete process.env.HF_TOKEN;
      else process.env.HF_TOKEN = original;
    });
    const download = downloads.create({
      ...input(url),
      source: { provider: 'huggingface', repository: 'owner/model' },
    });
    downloads.start();
    assert.equal((await download.wait()).status, 'completed');
    assert.deepEqual(authorizations, [undefined]);
  },
);

void test(
  'reuse checks content rather than trusting matching file size',
  { timeout: 5000 },
  async (t) => {
    const { downloads, url, root } = await fixture(t);
    const download = downloads.create(input(url));
    downloads.start();
    await download.wait();
    assert.deepEqual(await downloads.reuse(input(url)), [
      { path: 'weights.gguf', reusable: true, bytes: payload.length },
    ]);
    await writeFile(
      join(root, 'models/owner/model/weights.gguf'),
      Buffer.alloc(payload.length, 99),
    );
    assert.deepEqual(await downloads.reuse(input(url)), [
      { path: 'weights.gguf', reusable: false, bytes: 0 },
    ]);
  },
);
