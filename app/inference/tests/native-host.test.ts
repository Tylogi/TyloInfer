import assert from 'node:assert/strict';
import { test } from 'node:test';
import { NativeHost } from '../native-host.ts';

type FakeSession = {
  reservations: Map<string, number | null>;
  pid?: number;
  failed?: Error;
  start: (...args: unknown[]) => Promise<void>;
  request: (...args: unknown[]) => Promise<Record<string, unknown>>;
  sendToInstance: (...args: unknown[]) => Promise<void>;
  forgetReply: (...args: unknown[]) => void;
  close: () => Promise<void>;
};

type HostInternals = {
  session: FakeSession;
  restart: () => Promise<void>;
};

function session(): FakeSession {
  return {
    reservations: new Map(),
    start: () => Promise.resolve(),
    request: () => Promise.resolve({}),
    sendToInstance: () => Promise.resolve(),
    forgetReply: () => {},
    close: () => Promise.resolve(),
  };
}

void test('concurrent requests wait for one explicit host start', async () => {
  const host = new NativeHost();
  const internals = host as unknown as HostInternals;
  const current = session();
  const started = Promise.withResolvers<void>();
  let starts = 0;
  let requests = 0;
  current.start = async () => {
    starts++;
    await started.promise;
    current.pid = 1;
  };
  current.request = () => {
    requests++;
    assert.equal(current.pid, 1);
    return Promise.resolve({ ok: true });
  };
  internals.session = current;

  const starting = host.start('tyloi-host');
  const requestsPending = [host.request('hardware.status'), host.request('hardware.status')];
  await Promise.resolve();
  assert.equal(starts, 1);
  started.resolve();

  await starting;
  assert.deepEqual(await Promise.all(requestsPending), [{ ok: true }, { ok: true }]);
  assert.equal(requests, 2);
  await host.close();
});

void test('close waits for a shared lazy restart', async () => {
  const host = new NativeHost('tyloi-host');
  const internals = host as unknown as HostInternals;
  const current = session();
  const restarted = Promise.withResolvers<void>();
  let restarts = 0;
  current.failed = new Error('lost host');
  current.pid = 1;
  internals.session = current;
  internals.restart = async () => {
    restarts++;
    await restarted.promise;
  };

  const requestsPending = [host.request('hardware.status'), host.request('hardware.status')];
  await Promise.resolve();
  assert.equal(restarts, 1);
  const closing = host.close();
  let closed = false;
  void closing.then(
    () => {
      closed = true;
    },
    () => {
      closed = true;
    },
  );
  await Promise.resolve();
  assert.equal(closed, false);

  restarted.resolve();
  await closing;
  await Promise.all(
    requestsPending.map((request) => assert.rejects(request, { code: 'host_connection' })),
  );
});
