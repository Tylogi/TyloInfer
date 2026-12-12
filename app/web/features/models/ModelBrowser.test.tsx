import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { useState } from 'react';
import { beforeEach, expect, it, vi } from 'vitest';
import { ModelBrowserView, type ModelBrowserServices, type ModelBrowserTab } from '@shared/features/models/ModelBrowserView';
import type { HubModel } from '@shared/types/contracts/hub';
import type { Download } from '@shared/types/contracts/downloads';

const model: HubModel = { provider: 'huggingface', repository: 'Tylogi/Test-TQ', revision: 'commit-1', description: 'Model description', downloads: 10, likes: 2, tags: ['tq'], files: [{ path: 'Q4/weights.tq', url: 'https://huggingface.co/weights', size: 100 }, { path: 'Q8/weights.tq', url: 'https://huggingface.co/weights8', size: 200 }, { path: 'config.json', url: 'https://huggingface.co/config', size: 10 }] };
const download: Download = { id: 'download-1', directory: 'huggingface/Tylogi/Test-TQ', source: { provider: model.provider, repository: model.repository }, status: 'queued', bytesDownloaded: 0, bytesPerSecond: 0, totalBytes: 110, createdAt: '2026-01-01', updatedAt: '2026-01-01', files: [{ path: 'Q4/weights.tq', size: 100, downloaded: 0, complete: false }], error: null };
const services: ModelBrowserServices = {
  hub: { search: vi.fn(), get: vi.fn(), readme: vi.fn(), resolve: vi.fn(), official: vi.fn(), officialLocal: vi.fn(), probe: vi.fn() },
  createDownload: vi.fn(), reuse: vi.fn(), openExternal: vi.fn(),
};
const created = vi.fn();
function Browser() {
  const [tab, setTab] = useState<ModelBrowserTab>('official');
  return <ModelBrowserView onError={vi.fn()} onDownloadCreated={created} tab={tab} onTabChange={setTab} tr={(_zh, en) => en} services={services} />;
}
beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(services.hub.official).mockResolvedValue({ models: [model], fetchedAt: '2026-01-01', errors: [] });
  vi.mocked(services.hub.get).mockResolvedValue(model);
  vi.mocked(services.hub.search).mockResolvedValue({ models: [model], next: null });
  vi.mocked(services.reuse).mockResolvedValue([]);
  vi.mocked(services.createDownload).mockResolvedValue(download);
  vi.mocked(services.hub.readme).mockResolvedValue('# Model\n<script>alert(1)</script>');
  vi.mocked(services.hub.probe).mockResolvedValue({ files: [{ path: 'Q4/weights.tq', reachable: true, status: 200, size: 100, ranges: true }] });
});

it('submits only the selected precision and its support files through Download', async () => {
  render(<Browser />);
  fireEvent.click(await screen.findByRole('button', { name: /Test-TQ.*Hugging Face/ }));
  const variants = await screen.findByLabelText('Precision and weights');
  expect(screen.getByRole('button', { name: 'Download' })).toBeDisabled();
  fireEvent.change(variants, { target: { value: 'Q4' } });
  fireEvent.click(screen.getByRole('button', { name: 'Download' }));
  await waitFor(() => expect(services.createDownload).toHaveBeenCalledExactlyOnceWith({ provider: 'huggingface', repository: 'Tylogi/Test-TQ', revision: 'commit-1', directory: 'huggingface/Tylogi/Test-TQ', files: ['Q4/weights.tq', 'config.json'] }));
  expect(created).toHaveBeenCalledWith(download, expect.objectContaining({ x: expect.any(Number), y: expect.any(Number) }));
});

it('shows sanitized repository documentation without executing model-provided HTML', async () => {
  render(<Browser />);
  fireEvent.click(await screen.findByRole('button', { name: /Test-TQ.*Hugging Face/ }));
  fireEvent.click(await screen.findByRole('button', { name: 'Model card' }));
  expect(await screen.findByRole('heading', { name: 'Model' })).toBeVisible();
  expect(document.querySelector('.community-readme script')).toBeNull();
});

it('allows explicit source and existing-file verification', async () => {
  render(<Browser />);
  fireEvent.click(await screen.findByRole('button', { name: /Test-TQ.*Hugging Face/ }));
  fireEvent.change(await screen.findByLabelText('Precision and weights'), { target: { value: 'Q4' } });
  fireEvent.click(screen.getByRole('button', { name: 'Check download source' }));
  expect(await screen.findByText('Download source is available')).toBeVisible();
  expect(services.hub.probe).toHaveBeenCalledWith(model, ['Q4/weights.tq', 'config.json']);
});

it('does not add a download to a departed page after submission resolves', async () => {
  let resolve!: (value: Download) => void;
  vi.mocked(services.createDownload).mockReturnValue(new Promise(accept => { resolve = accept; }));
  const view = render(<Browser />);
  fireEvent.click(await screen.findByRole('button', { name: /Test-TQ.*Hugging Face/ }));
  fireEvent.change(await screen.findByLabelText('Precision and weights'), { target: { value: 'Q4' } });
  fireEvent.click(screen.getByRole('button', { name: 'Download' }));
  view.unmount(); resolve(download);
  await Promise.resolve();
  expect(created).not.toHaveBeenCalled();
});
