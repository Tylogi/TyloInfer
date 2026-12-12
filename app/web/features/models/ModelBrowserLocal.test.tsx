import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { ModelBrowserView, type ModelBrowserServices } from '@shared/features/models/ModelBrowserView';

it('keeps plugin catalog browsing local until the user requests a refresh', async () => {
  const local = { models: [], fetchedAt: null, errors: [] };
  const services: ModelBrowserServices = { hub: { search: vi.fn(), get: vi.fn(), readme: vi.fn(), resolve: vi.fn(), official: vi.fn().mockResolvedValue(local), officialLocal: vi.fn().mockResolvedValue(local), probe: vi.fn() }, createDownload: vi.fn(), reuse: vi.fn(), openExternal: vi.fn() };
  render(<ModelBrowserView tab="official" onTabChange={vi.fn()} onError={vi.fn()} onDownloadCreated={vi.fn()} tr={(_zh, en) => en} services={services} autoLoadCatalog={false} autoSearch={false} manualMetadataActions />);
  await waitFor(() => expect(services.hub.officialLocal).toHaveBeenCalledOnce());
  expect(services.hub.official).not.toHaveBeenCalled();
  expect(services.hub.search).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Refresh official catalog' }));
  await waitFor(() => expect(services.hub.official).toHaveBeenCalledWith(true, expect.any(AbortSignal)));
});
