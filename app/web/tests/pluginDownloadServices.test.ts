import { describe, expect, it, vi } from 'vitest';
import { downloadServices } from '../../plugins/client/download-services';
import { downloadJob } from '@shared/catalog/downloadPresentation';

const model = { provider: 'huggingface', repository: 'example/checkpoint', revision: 'main', tags: ['gguf'],
  description: '', downloads: 0, likes: 0, files: [
    { path: 'Sample-Q4_K_M-00001-of-00002.gguf', size: 12 },
    { path: 'Sample-Q4_K_M-00002-of-00002.gguf', size: 15 },
    { path: 'Sample-Q8_0.gguf', size: 40 },
  ] };
const snapshot = { id: 'download', source: model, directory: 'checkpoint', status: 'downloading',
  files: model.files.slice(0, 2), bytesDownloaded: 9, totalBytes: 27, bytesPerSecond: 3,
  createdAt: '2026-01-01', updatedAt: '2026-01-01', error: null };

describe('DSH download presentation adapter', () => {
  it('groups shards and submits the selected files through the confirmation callback', async () => {
    const api = { info: vi.fn().mockResolvedValue(model) };
    const create = vi.fn().mockResolvedValue(snapshot);
    const services = downloadServices(api as never, create);
    const info = await services.modelsApi.hubModelInfo('huggingface', model.repository, 'main');
    expect(info.variants[0]).toMatchObject({ label: 'Sample-Q4_K_M', byte_size: 27,
      files: model.files.slice(0, 2).map(file => file.path) });
    const result = await services.createJob('download.huggingface', { repo_id: model.repository,
      revision: 'main', destination: 'checkpoint', include: ['*Q4_K_M*.gguf'] });
    expect(create).toHaveBeenCalledWith({ provider: 'huggingface', repository: model.repository,
      revision: 'main', directory: 'checkpoint', files: model.files.slice(0, 2).map(file => file.path) });
    expect(result).toMatchObject({ id: 'download', status: 'running', progress: 1 / 3 });
  });
  it('does not start a download when confirmation is cancelled', async () => {
    const services = downloadServices({ info: vi.fn().mockResolvedValue(model) } as never, vi.fn().mockResolvedValue(null));
    expect(await services.createJob('download.huggingface', { repo_id: model.repository, include: ['*.gguf'] })).toBeNull();
  });
  it('maps native download progress and completion for the shared queue', () => {
    expect(downloadJob(snapshot as never)).toMatchObject({ status: 'running',
      progress_data: { downloaded_bytes: 9, total_bytes: 27, bytes_per_second: 3 } });
    expect(downloadJob({ ...snapshot, status: 'completed' } as never).status).toBe('succeeded');
  });
  it('maps the local catalog without requesting a remote refresh', async () => {
    const api = { officialLocal: vi.fn().mockResolvedValue({ models: [], errors: [], fetchedAt: null }), official: vi.fn() };
    const services = downloadServices(api as never, vi.fn());
    const result = await services.modelsApi.localOfficialHubModels!();
    expect(result.data.length).toBeGreaterThan(0);
    expect(api.officialLocal).toHaveBeenCalledOnce();
    expect(api.official).not.toHaveBeenCalled();
  });
});
