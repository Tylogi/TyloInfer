import test from 'node:test';
import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { dataPaths } from '../../shared/inference/data-dir.ts';
import { InferenceService } from '../../shared/inference/service.ts';

for (const platform of ['win32', 'darwin', 'linux'] as const) {
  void test(
    platform + ' upgrades reuse existing catalogs and keep desktop state separate',
    async (t) => {
      const home = await mkdtemp(join(tmpdir(), 'tylo-upgrade-'));
      t.after(() => rm(home, { recursive: true, force: true }));
      const env = {
        APPDATA: join(home, 'roaming'),
        LOCALAPPDATA: join(home, 'local'),
        XDG_DATA_HOME: join(home, 'share'),
        XDG_CONFIG_HOME: join(home, 'config'),
      };
      const paths = () => dataPaths(home, platform, env);
      const root = join(home, '.tyloinfer');
      assert.deepEqual(paths(), {
        root,
        serverDir: root,
        cliDir: root,
        settingsDir: root,
        dshDir: join(root, 'dsh'),
      });
      const mac = join(home, 'Library', 'Application Support');
      const desktop = join(
        platform === 'win32' ? env.LOCALAPPDATA : platform === 'darwin' ? mac : env.XDG_DATA_HOME,
        'com.tylogi.tyloinfer',
      );
      const dshDir = join(
        platform === 'win32' ? env.APPDATA : platform === 'darwin' ? mac : env.XDG_CONFIG_HOME,
        'com.tylogi.tyloinfer.agent',
        'dsh',
      );
      const serverDir = join(desktop, 'ts');
      const cliDir = join(home, '.tyloinfer-ts');
      await mkdir(dshDir, { recursive: true });
      const service = await InferenceService.open({ directory: serverDir });
      try {
        service.database.setSetting('upgrade-test', 'preserved');
        await writeFile(join(desktop, 'studio.json'), '{}');
        assert.deepEqual(paths(), {
          root,
          serverDir,
          cliDir: serverDir,
          settingsDir: desktop,
          dshDir,
        });
        await assert.rejects(InferenceService.open({ directory: paths().cliDir }), {
          code: 'data_directory_locked',
        });
      } finally {
        await service.close();
      }
      const reopened = await InferenceService.open({ directory: paths().serverDir });
      try {
        assert.equal(reopened.database.getSetting('upgrade-test', ''), 'preserved');
      } finally {
        await reopened.close();
      }
      await mkdir(cliDir);
      await writeFile(join(cliDir, 'server.sqlite'), '');
      assert.deepEqual(paths(), { root, serverDir, cliDir, settingsDir: desktop, dshDir });
      await mkdir(join(root, 'dsh'), { recursive: true });
      await writeFile(join(root, 'server.sqlite'), '');
      await writeFile(join(root, 'studio.json'), '{}');
      assert.deepEqual(paths(), {
        root,
        serverDir: root,
        cliDir: root,
        settingsDir: root,
        dshDir: join(root, 'dsh'),
      });
    },
  );
}

void test('a standalone installation can be opened from Studio without copying the database', async (t) => {
  const home = await mkdtemp(join(tmpdir(), 'tylo-upgrade-'));
  t.after(() => rm(home, { recursive: true, force: true }));
  const directory = join(home, '.tyloinfer-ts');
  await mkdir(directory);
  await writeFile(join(directory, 'server.sqlite'), '');
  const defaults = dataPaths(home, 'linux', {});
  assert.equal(defaults.serverDir, directory);
  assert.equal(defaults.cliDir, directory);
});

void test('a damaged catalog releases both SQLite handles before the next startup', async (t) => {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-catalog-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const path = join(directory, 'server.sqlite');
  await writeFile(path, 'invalid catalog header'.repeat(64));
  const closing = t.mock.method(DatabaseSync.prototype, 'close');
  await assert.rejects(InferenceService.open({ directory }), { code: 'ERR_SQLITE_ERROR' });
  assert.equal(closing.mock.callCount(), 2);
  assert.ok(
    closing.mock.calls.every((call) => call.this instanceof DatabaseSync && !call.this.isOpen),
  );
  await rm(path);
  const next = await InferenceService.open({ directory });
  await next.close();
});
