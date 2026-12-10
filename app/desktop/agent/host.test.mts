import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { readyMessage, startHost } from './host.mts';

test('only the authenticated loopback announcement is accepted', () => {
  const prefix = 'tyloinfer-agent ready: ';
  const valid = 'http://127.0.0.1:4321/?token=fixture';
  const announcement = (url: string) => prefix + JSON.stringify({ url });
  assert.equal(readyMessage(announcement(valid))?.url.href, valid);
  assert.equal(readyMessage(valid), undefined);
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
  ]) assert.equal(readyMessage(announcement(invalid)), undefined, invalid);
});

test('closing the host sends EOF and waits for a graceful exit', { skip: process.platform === 'win32' }, async () => {
  const runtime = await mkdtemp(join(tmpdir(), 'tyloinfer agent '));
  let host: ReturnType<typeof startHost> | undefined;
  try {
    await symlink(process.execPath, join(runtime, 'node'));
    await writeFile(join(runtime, 'boot.mjs'), `
      import { writeFileSync } from 'node:fs';
      if (process.env.TYLOINFER_RUNTIME !== '/fixture/engine') throw new Error('Missing engine environment');
      process.stdin.once('end', () => writeFileSync(process.env.DSH_HOME + '/stopped', 'closed'));
      process.stdin.resume();
      console.error('host diagnostics');
      console.log('tyloinfer-agent ready: {"url":"http://127.0.0.1:4321/?token=fixture"}');
    `);
    const home = join(runtime, 'profile');
    host = startHost(runtime, home, runtime, { ...process.env, TYLOINFER_RUNTIME: '/fixture/engine' });
    assert.equal((await host.ready).url.port, '4321');
    await host.stop();
    assert.equal(await readFile(join(home, 'stopped'), 'utf8'), 'closed');
    assert.equal((await readFile(join(home, 'agent-startup.log'), 'utf8')).trim(), 'host diagnostics');
  } finally {
    await host?.stop();
    await rm(runtime, { recursive: true, force: true });
  }
});
