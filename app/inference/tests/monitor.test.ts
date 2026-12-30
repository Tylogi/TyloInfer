import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';
import { ResourceMonitor } from '../monitor.ts';

async function waitFor(predicate: () => boolean) {
  const deadline = Date.now() + 1_000;
  while (!predicate()) {
    if (Date.now() >= deadline) throw new Error('Timed out waiting for monitor');
    await delay(10);
  }
}

void test('reconnects telemetry with exponential backoff and index fallback', async () => {
  const monitor = new ResourceMonitor();
  const attemptsAt: number[] = [];
  let stopped = false;
  const client: Parameters<ResourceMonitor['start']>[0] = {
    watchTelemetry: (push, signal) => {
      attemptsAt.push(Date.now());
      if (attemptsAt.length < 3) return Promise.reject(new Error('offline'));
      push({
        event: {
          $case: 'dynamicMetrics',
          value: {
            sampledAtUnixMs: BigInt(Date.now()),
            instances: [],
            devices: [
              {
                device: { uuid: '' },
                utilizationPercent: 76,
                usedVramBytes: 0n,
                kvCacheBytes: 0n,
                prefixCacheBytes: 0n,
              },
            ],
          },
        },
      });
      return new Promise<void>((resolve) =>
        signal.addEventListener(
          'abort',
          () => {
            stopped = true;
            resolve();
          },
          { once: true },
        ),
      );
    },
  };

  try {
    monitor.start(client);
    await waitFor(() => attemptsAt.length === 3);
    const [first, second, third] = attemptsAt;
    assert.ok(first !== undefined && second !== undefined && third !== undefined);
    assert.ok(second - first >= 75);
    assert.ok(third - second >= 150);
    assert.deepEqual(monitor.sample().gpuPercent, { '0': 76 });
  } finally {
    await monitor.close();
  }
  assert.equal(stopped, true);
});

void test('close cancels a pending reconnect', async () => {
  const monitor = new ResourceMonitor();
  let attempts = 0;
  const client: Parameters<ResourceMonitor['start']>[0] = {
    watchTelemetry: () => {
      attempts++;
      return Promise.reject(new Error('offline'));
    },
  };

  monitor.start(client);
  await delay(0);
  await monitor.close();
  await delay(125);
  assert.equal(attempts, 1);
});
