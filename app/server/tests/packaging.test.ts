import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { newContext, desktopConfig, portablePayload } from '../../../packaging/build.mjs';

for (const target of ['macos', 'windows']) {
  test(`${target} Agent ships DSH, engine and model adapter without Server`, () => {
    const context = newContext({ app: 'agent', target, clean: false }, {});
    const config = desktopConfig(context, '45.5.0');
    const resources = new Map(config.extraResources.map(item => [item.to, item.from]));
    assert.equal(resources.get('agent-runtime'), join(context.desktopBuild, 'runtime'));
    assert.equal(resources.get('model-adapter'), dirname(context.modelAdapter));
    assert.equal(resources.has('tyloinfer-server'), false);
    assert.equal(resources.has('web-ui'), false);
    if (target === 'macos') assert.ok(config.extraFiles.some(item => item.to === 'MacOS/tyloi-host'));
    assert.ok(target === 'windows' ? resources.has('runtime') : config.extraFiles.some(item => item.to.endsWith('tyloi-engine')));
  });
  test(`${target} Studio retains its Server and web UI`, () => {
    const context = newContext({ app: 'studio', target, clean: false }, {});
    const config = desktopConfig(context, '45.5.0');
    const resources = new Map(config.extraResources.map(item => [item.to, item.from]));
    assert.equal(resources.get('tyloinfer-server'), context.serverDir);
    assert.ok(resources.has('web-ui'));
    if (target === 'macos') assert.equal(resources.get('mfq-metal'), join(context.resources, 'mfq-metal'));
    assert.equal(resources.has('agent-runtime'), false);
  });
}

test('portable Studio requires the native engine alongside the Node server and web UI', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tyloinfer-portable-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const files = ['tyloinfer.exe', 'resources/app.asar', 'resources/tyloinfer-server/node.exe',
    'resources/tyloinfer-server/dist/main.js', 'resources/tyloinfer-server/model-adapter/model-adapter.exe',
    'resources/web-ui/index.html', 'resources/runtime/tyloi-host.exe', 'resources/runtime/tyloi-engine.exe'];
  for (const file of files) {
    await mkdir(dirname(join(root, file)), { recursive: true });
    await writeFile(join(root, file), '');
  }
  assert.deepEqual([...portablePayload(root).keys()].sort(), [...files].sort());
  await rm(join(root, 'resources/runtime/tyloi-engine.exe'));
  assert.throws(() => portablePayload(root), /missing portable resource: resources\/runtime\/tyloi-engine\.exe/);
});
