import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { readyUrl, startHost } from './host.mjs';

test('only the authenticated loopback announcement is accepted', () => {
  const prefix = 'tyloinfer-agent ready: ';
  const valid = 'http://127.0.0.1:4321/?token=fixture';
  assert.equal(readyUrl(prefix + valid)?.href, valid);
  assert.equal(readyUrl(valid), undefined);
  for (const invalid of [
    valid.replace('127.0.0.1', '127.1'),
    valid.replace('127.0.0.1', '127.0.0.2'),
    valid.replace('127.0.0.1', 'user@127.0.0.1'),
    valid.replace(':4321', ':0'),
    valid.replace(':4321', ':65536'),
    valid.replace('/?', '/other?'),
    valid.replace('fixture', ''),
    valid + '&token=other',
    valid + '#fragment',
    valid + '\n',
  ]) assert.equal(readyUrl(prefix + invalid), undefined, invalid);
});

test('closing the host sends EOF and waits for a graceful exit', { skip: process.platform === 'win32' }, async () => {
  const runtime = await mkdtemp(join(tmpdir(), 'tyloinfer agent '));
  let host;
  try {
    await symlink(process.execPath, join(runtime, 'node'));
    await writeFile(join(runtime, 'boot.mjs'), `
      import { writeFileSync } from 'node:fs';
      process.stdin.once('end', () => writeFileSync(process.env.DSH_HOME + '/stopped', 'closed'));
      process.stdin.resume();
      console.log('tyloinfer-agent ready: http://127.0.0.1:4321/?token=fixture');
    `);
    const home = join(runtime, 'profile');
    host = startHost(runtime, home, runtime);
    assert.equal((await host.ready).port, '4321');
    await host.stop();
    assert.equal(await readFile(join(home, 'stopped'), 'utf8'), 'closed');
  } finally {
    await host?.stop();
    await rm(runtime, { recursive: true, force: true });
  }
});
