import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import { Database } from '../../shared/inference/db/database.ts';
import { DirectoryLock } from '../../shared/inference/db/lock.ts';

void test('nested object transactions roll back with their outer operation', () => {
  const db = new Database(':memory:');
  try {
    assert.throws(
      () =>
        db.transaction(() => {
          db.setSetting('outer', true);
          db.transaction(() => {
            db.setSetting('inner', true);
          });
          throw new Error('rollback');
        }),
      /rollback/,
    );
    assert.equal(db.getSetting('inner', false), false);
    assert.equal(db.getSetting('outer', false), false);
    db.transaction(() => {
      db.setSetting('outer', true);
      assert.throws(() =>
        db.transaction(() => {
          db.setSetting('inner', true);
          throw new Error('rollback');
        }),
      );
    });
    assert.equal(db.getSetting('outer', false), true);
    assert.equal(db.getSetting('inner', false), false);
  } finally {
    db.close();
  }
});

void test('existing foreign databases are refused without migration or table changes', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'tylo-db-'));
  const path = join(dir, 'old.sqlite');
  try {
    const old = new DatabaseSync(path);
    old.exec("CREATE TABLE jobs (id TEXT); INSERT INTO jobs VALUES ('keep');");
    old.close();
    assert.throws(() => new Database(path), /new TS Server data directory/);
    const checked = new DatabaseSync(path);
    assert.equal(checked.prepare('SELECT id FROM jobs').get()!.id, 'keep');
    assert.equal(
      checked.prepare("SELECT count(*) AS n FROM sqlite_master WHERE type='table'").get()!.n,
      1,
    );
    checked.close();
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

void test('one data directory has one owner and release permits the next owner', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-lock-'));
  try {
    const first = new DirectoryLock(directory);
    assert.throws(() => new DirectoryLock(directory), /Another TyloInfer process/);
    first.release();
    const second = new DirectoryLock(directory);
    first.release();
    assert.throws(() => new DirectoryLock(directory));
    second.release();
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

void test('busy timeout is installed before the first catalog read', (t) => {
  const prepare = Object.getOwnPropertyDescriptors(DatabaseSync.prototype).prepare.value!;
  let timeout;
  t.mock.method(DatabaseSync.prototype, 'prepare', function (this: DatabaseSync, sql: string) {
    if (sql === 'PRAGMA application_id')
      timeout = prepare.call(this, 'PRAGMA busy_timeout').get()?.timeout;
    return prepare.call(this, sql);
  });
  const db = new Database(':memory:');
  try {
    assert.equal(timeout, 5000);
  } finally {
    db.close();
  }
});
