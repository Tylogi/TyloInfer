import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { ModelBrowserView, type ModelBrowserServices } from './ModelBrowserView';
import type { HubModelInfo } from '../../shared/api/types';

vi.mock('../settings/SettingsProvider', () => ({ useSettings: () => ({ tr: (_zh: string, en: string) => en }) }));
const tr = (_zh: string, en: string) => en;
const first = 'unsloth/Qwen3.5-9B-GGUF';
const gyro = 'agentionai/Qwen4-35B-A3B-Gyro-GGUF';
function info(repo: string): HubModelInfo {
  return { provider: 'huggingface', repo_id: repo, revision: 'resolved-version', source_url: `https://huggingface.co/${repo}`,
    files: [{ name: 'Q4/model.gguf', byte_size: 100 }], architectures: [], modalities: ['text'], tags: [], formats: ['gguf'],
    variants: [{ id: 'Q4', label: 'Q4', files: ['Q4/model.gguf'], byte_size: 100, format: 'gguf', configuration: { status: 'unknown', recommendation: 'unknown', reasons: [] } }],
  } as HubModelInfo;
}
function services(): ModelBrowserServices {
  return { modelsApi: {
    officialHubModels: vi.fn().mockResolvedValue({ system: { backend: 'cuda' }, data: [] }),
    hubModelInfo: vi.fn().mockImplementation((provider, repo) => Promise.resolve({ ...info(repo), provider })),
    probeDownloadSources: vi.fn().mockResolvedValue({ data: [] }), browseHubModels: vi.fn().mockResolvedValue({ data: [] }), resolveHubModel: vi.fn(), hubModelReadme: vi.fn(),
  }, createJob: vi.fn().mockResolvedValue(null), openExternal: vi.fn(), useDownloadReuse: () => ({ checking: false, reusableFiles: {} }) };
}
function browser(api: ModelBrowserServices, kinds = [{ kind: 'download.huggingface' }]) {
  return <ModelBrowserView services={api} tr={tr} onError={vi.fn()} onJobCreated={vi.fn()} tab="official" onTabChange={vi.fn()}
    jobKinds={kinds} downloadDirectory="models" allowSourceProbe={false} />;
}

it('preloads community results and files before opening the tab and retains them across tab changes', async () => {
  const api = services();
  vi.mocked(api.modelsApi.browseHubModels).mockResolvedValue({ data: [info('example/First-GGUF'), info('example/Second-GGUF')] });
  const props = { services: api, tr, onError: vi.fn(), onJobCreated: vi.fn(), onTabChange: vi.fn(), allowSourceProbe: false };
  const view = render(<ModelBrowserView {...props} tab="official" />);
  await waitFor(() => expect(api.modelsApi.browseHubModels).toHaveBeenLastCalledWith('huggingface', '', expect.objectContaining({ formats: ['tq', 'gguf'] })));
  await waitFor(() => expect(api.modelsApi.hubModelInfo).toHaveBeenCalledWith('huggingface', 'example/Second-GGUF', undefined, expect.any(AbortSignal)));
  await act(async () => {});
  expect(screen.queryByRole('button', { name: /Second-GGUF/ })).not.toBeInTheDocument();
  const searches = vi.mocked(api.modelsApi.browseHubModels).mock.calls.length;
  view.rerender(<ModelBrowserView {...props} tab="community" />);
  fireEvent.click(screen.getByRole('button', { name: /Second-GGUF/ }));
  await waitFor(() => expect(document.querySelector('.community-inspector-header h3')?.textContent).toBe('Second-GGUF'));
  view.rerender(<ModelBrowserView {...props} tab="official" />);
  view.rerender(<ModelBrowserView {...props} tab="community" />);
  expect(document.querySelector('.community-inspector-header h3')).toHaveTextContent('Second-GGUF');
  expect(document.querySelector('.community-browser')).toBeVisible();
  expect(api.modelsApi.browseHubModels).toHaveBeenCalledTimes(searches);
  expect(vi.mocked(api.modelsApi.hubModelInfo).mock.calls.filter(([, repo]) => repo === 'example/Second-GGUF')).toHaveLength(1);
});

it('downloads the selected publisher at its resolved revision and keeps files when selected again', async () => {
  const api = services();
  render(browser(api));
  const download = await screen.findByRole('button', { name: 'Download', exact: true });
  fireEvent.click(download);
  expect(api.createJob).toHaveBeenCalledWith('download.huggingface', expect.objectContaining({ repo_id: first, revision: 'resolved-version', include: expect.arrayContaining(['Q4/model.gguf']) }));
  fireEvent.click(screen.getByRole('button', { name: `Unsloth · ${first}` }));
  expect(screen.getByRole('button', { name: 'Download', exact: true })).toBeVisible();
  expect(vi.mocked(api.modelsApi.hubModelInfo).mock.calls.filter(([provider, repo]) => provider === 'huggingface' && repo === first)).toHaveLength(1);
  expect(screen.getByRole('heading', { name: 'Model information' })).toBeVisible();
  expect(screen.getByText('Model information').closest('details')).toBeNull();
  expect(screen.getByText(/Files and folders/).closest('details')).toHaveAttribute('open');
});

it('ignores a late response from the previous repository', async () => {
  const api = services();
  let finish!: (value: HubModelInfo) => void;
  vi.mocked(api.modelsApi.hubModelInfo).mockImplementation((provider, repo) => provider === 'huggingface' && repo === first ? new Promise(resolve => { finish = resolve; }) : Promise.resolve({ ...info(repo), provider }));
  render(browser(api));
  await waitFor(() => expect(api.modelsApi.hubModelInfo).toHaveBeenCalled());
  fireEvent.click(screen.getByText('Qwen4-35B-A3B').closest('button')!);
  fireEvent.click(screen.getByRole('button', { name: `Gyro · ${gyro}` }));
  await screen.findByRole('button', { name: 'Download', exact: true });
  await act(async () => finish(info(first)));
  fireEvent.click(screen.getByRole('button', { name: 'Download', exact: true }));
  expect(api.createJob).toHaveBeenCalledWith('download.huggingface', expect.objectContaining({ repo_id: gyro }));
});

it('keeps downloads disabled when the connected service has no matching executor', async () => {
  const api = services();
  render(browser(api, []));
  expect(await screen.findByRole('button', { name: 'Download', exact: true })).toBeDisabled();
  expect(api.createJob).not.toHaveBeenCalled();
});

it('automatically opens precisions and files for the initial repository in the plugin browser', async () => {
  const api = services();
  render(<ModelBrowserView services={api} tr={tr} onError={vi.fn()} onJobCreated={vi.fn()} tab="official" onTabChange={vi.fn()}
    jobKinds={[]} manualMetadataActions />);
  await screen.findByRole('button', { name: 'Download', exact: true });
  expect(vi.mocked(api.modelsApi.hubModelInfo).mock.calls.filter(([provider, repo]) => provider === 'huggingface' && repo === first)).toHaveLength(1);
  expect(screen.queryByRole('button', { name: 'View precisions and files' })).not.toBeInTheDocument();
  expect(screen.getByText(/Files and folders/).closest('details')).toHaveAttribute('open');
  expect(api.modelsApi.probeDownloadSources).not.toHaveBeenCalled();
  expect(api.createJob).not.toHaveBeenCalled();
});

it('preloads unselected repositories and reuses them when switching models', async () => {
  const api = services();
  render(browser(api));
  await screen.findByRole('button', { name: 'Download', exact: true });
  await waitFor(() => expect(api.modelsApi.hubModelInfo).toHaveBeenCalledWith('huggingface', gyro, undefined, expect.any(AbortSignal)));
  fireEvent.click(screen.getByText('Qwen4-35B-A3B').closest('button')!);
  fireEvent.click(screen.getByRole('button', { name: `Gyro · ${gyro}` }));
  await screen.findByRole('button', { name: 'Download', exact: true });
  fireEvent.click(screen.getByText('Qwen3.5-9B').closest('button')!);
  fireEvent.click(screen.getByRole('button', { name: `Unsloth · ${first}` }));
  await screen.findByRole('button', { name: 'Download', exact: true });
  for (const repo of [first, gyro]) expect(vi.mocked(api.modelsApi.hubModelInfo).mock.calls.filter(([provider, name]) => provider === 'huggingface' && name === repo)).toHaveLength(1);
});

it('shows metadata and estimated pressure from either source at its resolved revision', async () => {
  const api = services();
  vi.mocked(api.modelsApi.officialHubModels).mockResolvedValue({ system: { backend: 'cuda', memory_pools: [
    { kind: 'vram', capacity_bytes: 1000 }, { kind: 'ram', capacity_bytes: 3000 },
  ] }, data: [] } as never);
  vi.mocked(api.modelsApi.hubModelInfo).mockImplementation(async (provider, repo) => ({ ...info(repo), provider,
    architectures: ['ExampleDense'], parameter_count: 8.9e9, mtp_supported: true,
    attention_profile: { sparse: false, compressed: false, hybrid: true },
    variants: info(repo).variants.map(variant => ({ ...variant, estimated_resident_weight_bytes: 100 })),
  }));
  render(browser(api, [{ kind: 'download.huggingface' }, { kind: 'download.modelscope' }]));
  expect(await screen.findByRole('progressbar', { name: 'VRAM pressure: 10.0%' })).toBeVisible();
  expect(screen.getByText('ExampleDense')).toBeVisible();
  expect(screen.getByText('8.9B')).toBeVisible();
  expect(screen.getByText('MTP support').nextElementSibling).toHaveTextContent('Yes');
  fireEvent.change(screen.getByLabelText('Download source'), { target: { value: '1' } });
  await screen.findByRole('progressbar', { name: 'VRAM pressure: 10.0%' });
  fireEvent.click(screen.getByRole('button', { name: 'Download', exact: true }));
  await waitFor(() => expect(api.createJob).toHaveBeenCalledWith('download.modelscope', expect.objectContaining({ revision: 'resolved-version' })));
});
