import assert from 'node:assert/strict';
import test from 'node:test';
import { dirname, join } from 'node:path';
import { newContext, desktopConfig } from '../../../packaging/build.mjs';

for (const target of ['macos', 'windows']) {
  test(`${target} Agent ships DSH, engine and model adapter without Server`, () => {
    const context = newContext({ app: 'agent', target, clean: false }, {});
    const config = desktopConfig(context, '45.5.0');
    const resources = new Map(config.extraResources.map(item => [item.to, item.from]));
    assert.equal(resources.get('agent-runtime'), join(context.desktopBuild, 'runtime'));
    assert.equal(resources.get('model-adapter'), dirname(context.modelAdapter));
    assert.equal(resources.has('tyloinfer-server'), false);
    assert.equal(resources.has('web-ui'), false);
    assert.ok(target === 'windows' ? resources.has('runtime') : config.extraFiles.some(item => item.to.endsWith('mfq-decode-metal')));
  });
  test(`${target} Studio retains its Server and web UI`, () => {
    const context = newContext({ app: 'studio', target, clean: false }, {});
    const config = desktopConfig(context, '45.5.0');
    const resources = new Map(config.extraResources.map(item => [item.to, item.from]));
    assert.equal(resources.get('tyloinfer-server'), context.serverDir);
    assert.ok(resources.has('web-ui'));
    assert.equal(resources.has('agent-runtime'), false);
  });
}
