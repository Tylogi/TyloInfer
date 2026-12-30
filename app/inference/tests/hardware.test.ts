import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { HardwareSnapshot } from '../../contracts/generated/plan.ts';
import { ResourceMonitor } from '../monitor.ts';
import { hardwareFromSnapshot } from '../hardware.ts';

void test('hardware snapshots retain host, workspace and device metadata', () => {
  const snapshot: HardwareSnapshot = {
    os: 'linux',
    cpuModel: 'fixture cpu',
    cpuPhysicalCores: 4,
    cpuLogicalCores: 8,
    totalRamBytes: 16n * 2n ** 30n,
    availableRamBytes: 8n * 2n ** 30n,
    devices: [
      {
        id: { index: 2 },
        name: 'fixture gpu',
        architecture: 'x86_64',
        totalVramBytes: 12n * 2n ** 30n,
        freeVramBytes: 10n * 2n ** 30n,
        reservedByHostBytes: 0n,
        utilizationPercent: 3,
        unifiedMemory: false,
      },
    ],
    sampledAtUnixMs: 1n,
    backend: 'cuda',
    pluginAbi: 7,
    cudaRuntimeMajor: 12,
    cudaRuntimeMinor: 8,
    driverVersion: 'fixture',
    metalFeatureSet: '',
    hipRuntimeVersion: '',
    commitLimitBytes: 20n * 2n ** 30n,
    commitAvailableBytes: 14n * 2n ** 30n,
    cudaManagedKvBytes: 4n * 2n ** 30n,
    cudaStagingBytes: 2n * 2n ** 30n,
    memoryArchitecture: 'discrete',
  };
  assert.deepEqual(hardwareFromSnapshot(snapshot), {
    backend: 'cuda',
    cpuName: 'fixture cpu',
    cpuCores: 4,
    memoryArchitecture: 'discrete',
    host: {
      totalBytes: 16 * 2 ** 30,
      availableBytes: 8 * 2 ** 30,
      commitLimitBytes: 20 * 2 ** 30,
      commitAvailableBytes: 14 * 2 ** 30,
    },
    cudaWorkspace: { managedKvBytes: 4 * 2 ** 30, stagingBytes: 2 * 2 ** 30 },
    devices: [
      {
        id: '2',
        name: 'fixture gpu',
        totalBytes: 12 * 2 ** 30,
        availableBytes: 10 * 2 ** 30,
        unified: false,
      },
    ],
  });
});

void test('resource readers share one telemetry stream until shutdown', async () => {
  const monitor = new ResourceMonitor();
  let subscriptions = 0;
  let stopped = false;
  const client: Parameters<ResourceMonitor['start']>[0] = {
    watchTelemetry: (push, signal) => {
      subscriptions++;
      push({
        event: {
          $case: 'dynamicMetrics',
          value: {
            sampledAtUnixMs: BigInt(Date.now()),
            instances: [],
            devices: [
              {
                device: { index: 2 },
                utilizationPercent: 76,
                usedVramBytes: 20n,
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
  monitor.start(client);
  monitor.start(client);
  const sample = monitor.sample();
  assert.deepEqual(sample.gpuPercent, { '2': 76 });
  assert.equal(monitor.sample(), sample);
  assert.equal(subscriptions, 1);
  await monitor.close();
  assert.equal(stopped, true);
});
