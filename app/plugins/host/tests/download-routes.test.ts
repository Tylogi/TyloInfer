import assert from 'node:assert/strict';
import { test } from 'node:test';
import { resolveDownloadCall } from '../download-routes.ts';

const id = '8f164f16-1a21-4ea8-88ae-1dd6e2c324d2';
const input = { provider: 'huggingface', repository: 'owner/model', directory: 'owner/model', files: ['model.gguf'] };

test('downloads use dedicated endpoints and exact new payloads', () => {
  const created = resolveDownloadCall('downloads/create', input)!;
  assert.equal(created.path, '/api/downloads');
  assert.equal(created.status, 202);
  assert.deepEqual(JSON.parse(created.body!), input);
  assert.equal(resolveDownloadCall('downloads/cancel', { id })!.path, `/api/downloads/${id}/cancel`);
  assert.equal(resolveDownloadCall('downloads/retry', { id, confirmed: true })!.path, `/api/downloads/${id}/retry`);
  assert.equal(resolveDownloadCall('downloads/delete', { id, confirmed: true })!.method, 'DELETE');
  assert.equal(resolveDownloadCall('downloads/get', { operation_id: id }), null);
  assert.equal(resolveDownloadCall('downloads/create', { provider: 'huggingface', request: { repo_id: 'owner/model', destination: 'owner/model' } }), null);
});

test('download bridge rejects unsafe paths and unconfirmed writes', () => {
  assert.equal(resolveDownloadCall('downloads/create', { ...input, directory: '../escape' }), null);
  assert.equal(resolveDownloadCall('downloads/create', { ...input, files: ['/etc/passwd'] }), null);
  assert.equal(resolveDownloadCall('downloads/create', { ...input, url: 'https://attacker.invalid' }), null);
  assert.equal(resolveDownloadCall('downloads/retry', { id }), null);
  assert.equal(resolveDownloadCall('downloads/configure-directory', { path: '/tmp', confirmed: false }), null);
});

test('Hub lookup encodes repository identity into a fixed route', () => {
  const info = resolveDownloadCall('hub/info', { provider: 'modelscope', repository: 'owner/model', revision: 'branch/name' })!;
  assert.equal(info.path, '/api/hub/modelscope/owner%2Fmodel');
  assert.equal(new URLSearchParams(info.query).get('revision'), 'branch/name');
  assert.equal(resolveDownloadCall('hub/info', { provider: 'other', repository: 'owner/model' }), null);
  assert.equal(resolveDownloadCall('hub/info', { provider: 'huggingface', repository: '../secret' }), null);
  assert.equal(resolveDownloadCall('hub/official-local', {})!.path, '/api/hub/official/local');
});
