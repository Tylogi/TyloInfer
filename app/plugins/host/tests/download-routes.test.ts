import assert from 'node:assert/strict';
import { test } from 'node:test';
import { resolveDownloadCall } from '#plugin-host/download-routes';

const id = '8f164f16-1a21-4ea8-88ae-1dd6e2c324d2';
const input = {
  provider: 'huggingface',
  repository: 'owner/model',
  directory: 'owner/model',
  files: ['model.gguf'],
};

test('downloads use dedicated endpoints and exact new payloads', () => {
  const created = resolveDownloadCall('downloads/create', input)!;
  assert.equal(created.kind, 'write');
  for (const action of ['cancel', 'retry', 'delete'])
    assert.equal(
      resolveDownloadCall('downloads/' + action, {
        id,
        ...(action === 'cancel' ? {} : { confirmed: true }),
      })?.kind,
      'write',
    );
  assert.equal(resolveDownloadCall('downloads/get', { operation_id: id }), null);
  assert.equal(
    resolveDownloadCall('downloads/create', {
      provider: 'huggingface',
      request: { repo_id: 'owner/model', destination: 'owner/model' },
    }),
    null,
  );
});

test('download RPC rejects unsafe paths and unconfirmed writes', () => {
  assert.equal(resolveDownloadCall('downloads/create', { ...input, directory: '../escape' }), null);
  assert.equal(resolveDownloadCall('downloads/create', { ...input, files: ['/etc/passwd'] }), null);
  assert.equal(
    resolveDownloadCall('downloads/create', { ...input, url: 'https://attacker.invalid' }),
    null,
  );
  assert.equal(resolveDownloadCall('downloads/retry', { id }), null);
  assert.equal(
    resolveDownloadCall('downloads/configure-directory', { path: '/tmp', confirmed: false }),
    null,
  );
});

test('Hub lookup validates repository identity', () => {
  const info = resolveDownloadCall('hub/info', {
    provider: 'modelscope',
    repository: 'owner/model',
    revision: 'branch/name',
  })!;
  assert.equal(info.kind, 'read');
  assert.equal(
    info.validResult({ provider: 'modelscope', repository: 'wrong/model', files: [] }),
    false,
  );
  assert.equal(
    info.validResult({ provider: 'modelscope', repository: 'owner/model', files: [] }),
    true,
  );
  assert.equal(
    resolveDownloadCall('hub/info', { provider: 'other', repository: 'owner/model' }),
    null,
  );
  assert.equal(
    resolveDownloadCall('hub/info', { provider: 'huggingface', repository: '../secret' }),
    null,
  );
  assert.equal(resolveDownloadCall('hub/official-local', {})!.kind, 'read');
});
