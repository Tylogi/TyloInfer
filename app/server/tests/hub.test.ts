import { itemAt } from '../../contracts/tests/itemAt.ts';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Database } from '../../shared/inference/db/database.ts';
import { Hub } from '../../shared/inference/models/hub.ts';

const sha = 'a'.repeat(64);
const commit = 'b'.repeat(40);

function response(value: unknown, status = 200, headers?: Record<string, string>) {
  return new Response(JSON.stringify(value), {
    status,
    headers: { 'Content-Type': 'application/json', ...headers },
  });
}

void test('Hub resolves supported repository URLs and rejects credentials and foreign hosts', () => {
  const hub = new Hub();
  assert.deepEqual(hub.resolve('owner/model'), {
    provider: 'huggingface',
    repository: 'owner/model',
  });
  assert.deepEqual(hub.resolve('https://modelscope.cn/models/owner/model/tree/release'), {
    provider: 'modelscope',
    repository: 'owner/model',
    revision: 'release',
  });
  assert.deepEqual(hub.resolve('https://huggingface.co/owner/model/tree/release%2Fbranch'), {
    provider: 'huggingface',
    repository: 'owner/model',
    revision: 'release/branch',
  });
  assert.throws(() => hub.resolve('https://user:secret@huggingface.co/owner/model'), /credentials/);
  assert.throws(() => hub.resolve('https://example.com/owner/model'), /host/);
  assert.throws(() => hub.resolve('../model'), /identifier/);
  assert.throws(() => hub.resolve('file:///owner/model'), /HTTP/);
});

void test('Hugging Face metadata pins file downloads to a commit and includes checksums', async () => {
  const urls: string[] = [];
  const hub = new Hub({
    fetch: (input) => {
      urls.push(input instanceof Request ? input.url : input.toString());
      return Promise.resolve(
        response({
          sha: commit,
          siblings: [
            { rfilename: 'quant/model.gguf', size: 42, lfs: { sha256: sha } },
            { rfilename: 'config.json', size: 10 },
          ],
          tags: ['gguf'],
          downloads: 22,
        }),
      );
    },
  });
  const model = await hub.get('huggingface', 'owner/model', 'branch/name');
  assert.equal(new URL(itemAt(urls, 0)).pathname, '/api/models/owner/model/revision/branch%2Fname');
  assert.equal(new URL(itemAt(urls, 0)).searchParams.get('blobs'), 'true');
  assert.equal(model.revision, commit);
  assert.deepEqual(model.files[0], {
    path: 'quant/model.gguf',
    url: `https://huggingface.co/owner/model/resolve/${commit}/quant/model.gguf`,
    size: 42,
    sha256: sha,
  });
});

void test('Hub rejects unsafe paths provided by a repository', async () => {
  const hub = new Hub({
    fetch: () => Promise.resolve(response({ siblings: [{ rfilename: '../../secret' }] })),
  });
  await assert.rejects(hub.get('huggingface', 'owner/model'), /unsafe file path/);
});

void test('ModelScope metadata and files use their current provider endpoints', async () => {
  const urls: URL[] = [];
  const hub = new Hub({
    fetch: (input) => {
      const url = new URL(input instanceof Request ? input.url : input.toString());
      urls.push(url);
      return Promise.resolve(
        url.pathname.includes('/repo/files')
          ? response({
              Code: 200,
              Data: {
                Files: [
                  { Type: 'tree', Path: 'directory' },
                  { Type: 'blob', Path: 'directory/model.gguf', Size: 128, Sha256: sha },
                ],
              },
            })
          : response({ data: { description: 'Model card', tags: ['gguf'] } }),
      );
    },
  });
  const model = await hub.get('modelscope', 'owner/model');
  assert.equal(itemAt(urls, 0).pathname, '/openapi/v1/models/owner/model');
  assert.equal(itemAt(urls, 1).searchParams.get('Revision'), 'master');
  assert.equal(model.files.length, 1);
  const url = new URL(itemAt(model.files, 0).url);
  assert.equal(url.pathname, '/api/v1/models/owner/model/repo');
  assert.equal(url.searchParams.get('FilePath'), 'directory/model.gguf');
  assert.equal(itemAt(model.files, 0).sha256, sha);
});

void test('search returns safe cursors without following provider-supplied pagination URLs', async () => {
  let requestUrl: URL | undefined;
  const hub = new Hub({
    fetch: (input) => {
      requestUrl = new URL(input instanceof Request ? input.url : input.toString());
      return Promise.resolve(
        response([{ id: 'owner/model', downloads: 5 }], 200, {
          link: '<https://huggingface.co/api/models?cursor=next-page>; rel="next"',
        }),
      );
    },
  });
  const page = await hub.search('huggingface', 'model', { limit: 5, cursor: 'previous-page' });
  assert.equal(page.next, 'next-page');
  assert.equal(itemAt(page.models, 0).repository, 'owner/model');
  assert.equal(requestUrl!.searchParams.get('cursor'), 'previous-page');
  const foreign = new Hub({
    fetch: () =>
      Promise.resolve(
        response([], 200, { link: '<https://attacker.invalid/models?cursor=secret>; rel="next"' }),
      ),
  });
  assert.equal((await foreign.search('huggingface', '')).next, null);
});

void test('readme distinguishes absent files and enforces the size limit', async () => {
  const absent = new Hub({ fetch: () => Promise.resolve(new Response('', { status: 404 })) });
  assert.equal(await absent.readme('huggingface', 'owner/model'), null);
  const huge = new Hub({ fetch: () => Promise.resolve(new Response('x'.repeat(512 * 1024 + 1))) });
  await assert.rejects(huge.readme('huggingface', 'owner/model'), /size limit/);
  const present = new Hub({ fetch: () => Promise.resolve(new Response('# Model')) });
  assert.equal(await present.readme('huggingface', 'owner/model'), '# Model');
});

void test('provider errors and invalid JSON fail explicitly', async () => {
  const unavailable = new Hub({ fetch: () => Promise.resolve(new Response('', { status: 503 })) });
  await assert.rejects(unavailable.get('huggingface', 'owner/model'), /HTTP 503/);
  const invalid = new Hub({ fetch: () => Promise.resolve(new Response('<html>')) });
  await assert.rejects(invalid.search('huggingface', ''), /invalid JSON/);
  await assert.rejects(invalid.search('modelscope', '', { cursor: '-1' }), /positive integer/);
});

void test('source probing reads headers and reports file availability', async () => {
  const methods: string[] = [];
  const hub = new Hub({
    fetch: (_input, init) => {
      methods.push(init?.method ?? 'GET');
      return Promise.resolve(
        init?.method === 'HEAD'
          ? new Response(null, {
              status: 200,
              headers: { 'Content-Length': '42', 'Accept-Ranges': 'bytes' },
            })
          : response({ siblings: [{ rfilename: 'model.gguf', size: 42 }] }),
      );
    },
  });
  assert.deepEqual(await hub.probe('huggingface', 'owner/model'), [
    { path: 'model.gguf', reachable: true, status: 200, size: 42, ranges: true },
  ]);
  assert.deepEqual(methods, ['GET', 'HEAD']);
});

void test('official catalog caches successful providers and preserves a failed provider snapshot', async () => {
  const database = new Database(':memory:');
  let calls = 0;
  let failModelscope = false;
  const request: typeof fetch = (input) => {
    calls++;
    const url = new URL(input instanceof Request ? input.url : input.toString());
    if (url.hostname === 'huggingface.co') {
      assert.equal(url.searchParams.get('author'), 'Tylogi');
      return Promise.resolve(
        response([
          { id: 'Tylogi/New-TQ', downloads: 10 },
          { id: 'other/NotOfficial-TQ' },
          { id: 'Tylogi/NotQuantized' },
        ]),
      );
    }
    assert.equal(url.searchParams.get('owner'), 'Tylogi');
    if (failModelscope) return Promise.resolve(response({ error: 'Unavailable' }, 503));
    return Promise.resolve(
      response({ data: { models: [{ id: 'Tylogi/Cached-TQ' }], total_count: 1 } }),
    );
  };
  try {
    const hub = new Hub({ database, fetch: request });
    assert.deepEqual(hub.officialLocal(), { models: [], fetchedAt: null, errors: [] });
    assert.equal(calls, 0);
    const [first, concurrent] = await Promise.all([hub.official(), hub.official()]);
    assert.deepEqual(first, concurrent);
    assert.equal(calls, 2);
    assert.equal(first.models.length, 2);
    await hub.official();
    assert.equal(calls, 2);
    failModelscope = true;
    const next = await hub.official(true);
    assert.deepEqual(next.errors, ['modelscope']);
    assert.equal(next.models.length, 2);
    const restored = new Hub({ database, fetch: request });
    assert.deepEqual(restored.officialLocal(), next);
    assert.equal(calls, 4);
  } finally {
    database.close();
  }
});

void test('repository cache isolates revisions, retries failures and preserves GGUF metadata', async () => {
  let calls = 0;
  const hub = new Hub({
    fetch: () =>
      Promise.resolve(
        ++calls === 1
          ? new Response('', { status: 503 })
          : response({ siblings: [], gguf: { architecture: 'qwen4', total: 35000000000 } }),
      ),
  });
  await assert.rejects(hub.get('huggingface', 'owner/model'));
  const [first, second] = await Promise.all([
    hub.get('huggingface', 'owner/model'),
    hub.get('huggingface', 'owner/model', 'main'),
  ]);
  first.files.push({ path: 'bad', url: '' });
  assert.equal(second.files.length, 0);
  assert.equal(second.architecture, 'qwen4');
  assert.equal(second.parameters, 35000000000);
  await hub.get('huggingface', 'owner/model', 'next');
  assert.equal(calls, 3);
});
