import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { isRecord } from '../../contracts/api/protocol.ts';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createInterface } from 'node:readline';

function whenClosed(child: ChildProcess) {
  return new Promise<[number | null, NodeJS.Signals | null]>((resolve) => {
    child.once('close', (code, signal) => resolve([code, signal]));
  });
}

const main = fileURLToPath(new URL('../main.ts', import.meta.url));
async function start(directory: string) {
  const child = spawn(
    process.execPath,
    [main, '--data-dir', directory, '--port', '0', '--exit-on-stdin-close'],
    { stdio: 'pipe' },
  );
  const closed = whenClosed(child);
  const lines = createInterface({ input: child.stdout });
  let error = '';
  child.stderr.on('data', (chunk) => {
    error += chunk;
  });
  const listening = await new Promise<{
    host: string;
    port: number;
    server: string;
  }>((resolve, reject) => {
    const timeout = setTimeout(() => {
      child.kill('SIGKILL');
      reject(new Error('Server startup timed out'));
    }, 10000);
    child.once('error', reject);
    child.once('close', (code) => {
      clearTimeout(timeout);
      reject(new Error(`Server exited ${code}: ${error}`));
    });
    lines.once('line', (line) => {
      clearTimeout(timeout);
      try {
        const message: unknown = JSON.parse(line);
        assert.ok(
          isRecord(message) &&
            typeof message.host === 'string' &&
            typeof message.port === 'number' &&
            typeof message.server === 'string',
        );
        resolve({ host: message.host, port: message.port, server: message.server });
      } catch (e) {
        reject(new Error('Invalid server startup message', { cause: e }));
      }
    });
  });
  lines.close();
  return { child, closed, listening };
}

void test('CLI starts TS Server, refuses another owner, and recovers after process exit', async () => {
  const home = await mkdtemp(join(tmpdir(), 'tylo-cli-'));
  const directory = join(home, '.tyloinfer');
  let running: Awaited<ReturnType<typeof start>> | undefined;
  try {
    const help = spawnSync(process.execPath, [main, '--help'], {
      encoding: 'utf8',
    });
    assert.equal(help.status, 0);
    assert.match(help.stdout, /TyloInfer TS Server/);
    assert.notEqual(spawnSync(process.execPath, [main, '--downloads', 'disabled']).status, 0);
    running = await start(directory);
    const health = await fetch(`http://${running.listening.host}:${running.listening.port}/health`);
    const identity: unknown = await health.json();
    assert.ok(isRecord(identity));
    assert.equal(identity.server, running.listening.server);
    assert.equal(identity.pid, running.child.pid);
    const duplicate = spawnSync(process.execPath, [main, '--port', '0'], {
      env: { ...process.env, HOME: home, USERPROFILE: home },
      encoding: 'utf8',
      timeout: 10000,
    });
    assert.notEqual(duplicate.status, 0);
    assert.match(duplicate.stderr, /Another TyloInfer process/);
    running.child.kill('SIGKILL');
    await running.closed;
    running = await start(directory);
    running.child.kill('SIGTERM');
    const terminated = await running.closed;
    if (process.platform === 'win32') assert.equal(terminated[1], 'SIGTERM');
    else assert.equal(terminated[0], 0);
    running = await start(directory);
    running.child.stdin.end();
    const [code] = await running.closed;
    assert.equal(code, 0);
  } finally {
    if (running?.child.exitCode === null && running.child.signalCode === null) {
      running.child.kill('SIGKILL');
      await running.closed;
    }
    await rm(home, { recursive: true, force: true });
  }
});

void test(
  'CLI stops during the initial scan without opening a listener or retaining the data directory',
  { timeout: 15_000 },
  async (t) => {
    const directory = await mkdtemp(join(tmpdir(), 'tylo-cli-early-'));
    const models = join(directory, 'models');
    await mkdir(models);
    await writeFile(join(models, 'fixture.tq'), 'weights');
    const inspector = join(directory, 'inspect.mjs');
    await writeFile(inspector, "setTimeout(() => console.log('{}'), 4000);");
    const child = spawn(
      process.execPath,
      [
        main,
        '--data-dir',
        directory,
        '--port',
        '0',
        '--runtime',
        process.execPath,
        '--runtime-argument',
        inspector,
        '--exit-on-stdin-close',
      ],
      { stdio: 'pipe' },
    );
    const closed = whenClosed(child);
    t.after(async () => {
      if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
      await closed;
      await rm(directory, { recursive: true, force: true });
    });
    let output = '',
      error = '';
    child.stdout.on('data', (data) => {
      output += data;
    });
    child.stderr.on('data', (data) => {
      error += data;
    });
    child.stdin.end();
    const [code] = await closed;
    assert.equal(code, 0, error);
    assert.equal(output, '');
    const next = await start(directory);
    next.child.stdin.end();
    assert.equal((await next.closed)[0], 0);
  },
);
