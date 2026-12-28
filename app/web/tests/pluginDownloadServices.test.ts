import { describe, expect, it, vi } from 'vitest';
import * as fixture from '../../plugins/client/tests/page-fixtures';
import type { Download } from '@contracts/api/downloads';
import { downloadServices } from '../../plugins/client/download-services';
import { createPageApi } from '../../plugins/client/page-api';
import { downloadJob } from '@contracts/catalog/downloads';

const model = {
  provider: 'huggingface' as const,
  repository: 'example/checkpoint',
  revision: 'main',
  tags: ['gguf'],
  description: '',
  downloads: 0,
  likes: 0,
  files: [
    { path: 'Sample-Q4_K_M-00001-of-00002.gguf', size: 12 },
    { path: 'Sample-Q4_K_M-00002-of-00002.gguf', size: 15 },
    { path: 'Sample-Q8_0.gguf', size: 40 },
  ],
};
const snapshot: Download = {
  id: 'download',
  source: model,
  directory: 'checkpoint',
  status: 'downloading',
  files: model.files
    .slice(0, 2)
    .map((file, i) => ({ ...file, downloaded: i === 0 ? 9 : 0, complete: false })),
  bytesDownloaded: 9,
  totalBytes: 27,
  bytesPerSecond: 3,
  createdAt: '2026-01-01',
  updatedAt: '2026-01-01',
  error: null,
};

describe('DSH download presentation adapter', () => {
  it('groups shards and submits the selected files through the confirmation callback', async () => {
    const api = { ...fixture.api, info: vi.fn().mockResolvedValue(model) };
    const create = vi.fn().mockResolvedValue(snapshot);
    const services = downloadServices(api, create);
    const info = await services.modelsApi.hubModelInfo('huggingface', model.repository, 'main');
    expect(info.variants[0]).toMatchObject({
      label: 'Sample-Q4_K_M',
      byte_size: 27,
      files: model.files.slice(0, 2).map((file) => file.path),
    });
    const result = await services.createJob('download.huggingface', {
      repo_id: model.repository,
      revision: 'main',
      destination: 'checkpoint',
      include: ['*Q4_K_M*.gguf'],
    });
    expect(create).toHaveBeenCalledWith({
      provider: 'huggingface',
      repository: model.repository,
      revision: 'main',
      directory: 'checkpoint',
      files: model.files.slice(0, 2).map((file) => file.path),
    });
    expect(result).toMatchObject({ id: 'download', status: 'running', progress: 1 / 3 });
  });
  it('reuses repository metadata only within the same plugin instance', async () => {
    const api = { ...fixture.api, info: vi.fn().mockResolvedValue(model) };
    const source = { provider: model.provider, repo_id: model.repository, revision: 'main' };
    const first = downloadServices(api, vi.fn()).repositoryCache!;
    await first.read(source);
    first.cancelPending();
    await downloadServices(api, vi.fn()).repositoryCache!.read(source);
    expect(api.info).toHaveBeenCalledOnce();
    expect(downloadServices({ ...api }, vi.fn()).repositoryCache!.peek(source)).toBeUndefined();
  });
  it('does not start a download when confirmation is cancelled', async () => {
    const services = downloadServices(
      { ...fixture.api, info: vi.fn().mockResolvedValue(model) },
      vi.fn().mockResolvedValue(null),
    );
    expect(
      await services.createJob('download.huggingface', {
        repo_id: model.repository,
        include: ['*.gguf'],
      }),
    ).toBeNull();
  });
  it('maps native download progress and completion for the shared queue', () => {
    expect(downloadJob(snapshot)).toMatchObject({
      status: 'running',
      progress_data: { downloaded_bytes: 9, total_bytes: 27, bytes_per_second: 3 },
    });
    expect(downloadJob({ ...snapshot, status: 'completed' }).status).toBe('succeeded');
  });
  it('rejects invalid external URLs instead of throwing synchronously', async () => {
    const services = downloadServices(fixture.api, vi.fn());

    await expect(services.openExternal('not a URL')).rejects.toThrow('Invalid URL');
    await expect(services.openExternal('ftp://example.com')).rejects.toThrow(
      'Invalid repository URL',
    );
  });
  it('includes local hardware on entry and after a catalog refresh', async () => {
    const hardware = {
      cpuName: 'Test CPU',
      cpuCores: 8,
      memoryArchitecture: 'discrete',
      host: { totalBytes: 32 * 2 ** 30 },
      devices: [{ id: '0', name: 'Test GPU', totalBytes: 12 * 2 ** 30 }],
    };
    const call = vi.fn((_channel: string, method: string) =>
      Promise.resolve({
        ok: true as const,
        value: method === 'studio/read' ? hardware : { models: [], errors: [], fetchedAt: null },
      }),
    );
    const { modelsApi } = downloadServices(createPageApi({ rpc: { call } }), vi.fn());
    const signal = new AbortController().signal;
    const result = await modelsApi.localOfficialHubModels!(signal);
    expect(result.data.length).toBeGreaterThan(0);
    expect(call).toHaveBeenCalledWith('/tyloinfer', 'hub/official-local', {}, signal);
    expect(call).toHaveBeenCalledWith(
      '/tyloinfer',
      'studio/read',
      { resource: 'hardware' },
      signal,
    );
    expect(call).toHaveBeenCalledTimes(2);
    expect(result.system).toMatchObject({
      cpu_name: 'Test CPU',
      gpu_names: ['Test GPU'],
      memory_pools: [
        { kind: 'ram', capacity_bytes: 32 * 2 ** 30 },
        { kind: 'vram', capacity_bytes: 12 * 2 ** 30 },
      ],
    });
    const refreshed = await modelsApi.officialHubModels(true, signal);
    expect(call).toHaveBeenCalledWith('/tyloinfer', 'hub/official', { refresh: true }, signal);
    expect(refreshed.system).toEqual(result.system);
  });
  it('keeps the catalog available if the hardware query fails', async () => {
    const api = createPageApi({
      rpc: {
        call: (_channel: string, method: string) => {
          if (method === 'studio/read') throw new Error('Hardware unavailable');
          return Promise.resolve({ ok: true, value: { models: [], errors: [], fetchedAt: null } });
        },
      },
    });
    const result = await downloadServices(api, vi.fn()).modelsApi.localOfficialHubModels!();
    expect(result.data.length).toBeGreaterThan(0);
    expect(result.system.cpu_name).toBeUndefined();
  });
});
