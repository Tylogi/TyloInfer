import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

void test('the built Studio bridge runs in the Electron sandbox without CommonJS globals', () => {
  const preloadCode = readFileSync('dist/desktop/studio/studio-preload.cjs', 'utf8');
  const exposed: string[] = [];
  function mockRequire(name: string) {
    assert.equal(name, 'electron');
    return {
      contextBridge: {
        exposeInMainWorld(key: string, bridge: Record<string, unknown>) {
          assert.equal(typeof bridge.studioStatus, 'function');
          exposed.push(key);
        },
      },
      ipcRenderer: {},
    };
  }
  vm.runInNewContext(preloadCode, { require: mockRequire });
  assert.deepEqual(exposed, ['tyloinferStudio']);
});
