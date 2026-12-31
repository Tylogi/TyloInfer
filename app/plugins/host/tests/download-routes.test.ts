import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isRpcMethod, resolveRpc } from '../../../shared/contracts/rpc/schema.ts';
const resolve = (method: string, payload: unknown) =>
  isRpcMethod(method) ? resolveRpc(method, payload) : null;

const id = '8f164f16-1a21-4ea8-88ae-1dd6e2c324d2';
const input = {
  provider: 'huggingface',
  repository: 'owner/model',
  directory: 'owner/model',
  files: ['model.gguf'],
};

await test('downloads use dedicated endpoints and exact new payloads', () => {
  const created = resolve('downloads/create', input)!;
  assert.equal(created.kind, 'write');
  for (const action of ['cancel', 'retry', 'delete'])
    assert.equal(
      resolve('downloads/' + action, {
        id,
        ...(action === 'cancel' ? {} : { confirmed: true }),
      })?.kind,
      'write',
    );
  assert.equal(resolve('downloads/get', { operation_id: id }), null);
  assert.equal(
    resolve('downloads/create', {
      provider: 'huggingface',
      request: { repo_id: 'owner/model', destination: 'owner/model' },
    }),
    null,
  );
});

await test('download RPC rejects unsafe paths and unconfirmed writes', () => {
  assert.equal(resolve('downloads/create', { ...input, directory: '../escape' }), null);
  assert.equal(resolve('downloads/create', { ...input, files: ['/etc/passwd'] }), null);
  assert.equal(resolve('downloads/create', { ...input, url: 'https://attacker.invalid' }), null);
  assert.equal(resolve('downloads/retry', { id }), null);
  assert.equal(resolve('downloads/configure-directory', { path: '/tmp', confirmed: false }), null);
});

await test('Hub lookup validates repository identity', () => {
  const info = resolve('hub/info', {
    provider: 'modelscope',
    repository: 'owner/model',
    revision: 'branch/name',
  })!;
  assert.equal(info.kind, 'read');
  const model = {
    provider: 'modelscope',
    revision: 'branch/name',
    description: '',
    tags: [],
    likes: 0,
    downloads: 0,
    files: [],
  };
  assert.equal(info.validResult({ ...model, repository: 'wrong/model' }), false);
  assert.equal(info.validResult({ ...model, repository: 'owner/model' }), true);
  assert.equal(resolve('hub/info', { provider: 'other', repository: 'owner/model' }), null);
  assert.equal(resolve('hub/info', { provider: 'huggingface', repository: '../secret' }), null);
  assert.equal(resolve('hub/official-local', {})!.kind, 'read');
});
