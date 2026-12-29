import type * as recommendedModelsModule from '@ui/features/models/recommendedModels';
import { itemAt } from '../../tests/itemAt.ts';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import type {
  HubDownloadReuseResponse,
  HubModelInfo,
  HubSystemProfile,
  OfficialModelList,
} from '@contracts/api';
import { modelsApi } from '../../api/models';
import { jobsApi } from '../../api/jobs';
import { ModelBrowser } from './ModelBrowser';
import { useJobStore } from '../../stores/jobStore';
import { serverCapabilities } from '@contracts/api/capabilities';

// Curated repository selection has separate coverage. These tests supply
// synthetic repositories to exercise downloads, metadata and cache reuse.
vi.mock('@ui/features/models/recommendedModels', async (original) => ({
  ...(await original<typeof recommendedModelsModule>()),
  recommendedCatalog: (models: OfficialModelList['data']) => models,
}));

it('resolves a native repository and submits a download without keyword search requests', async () => {
  // Use the minimal native repository fields without assuming recommendation or memory analysis support.
  const info = {
    provider: 'huggingface',
    repo_id: 'owner/native',
    revision: 'main',
    source_url: 'https://huggingface.co/owner/native',
    downloads: null,
    likes: null,
    total_bytes: 42,
    files: [{ name: 'Engram/native.tq', byte_size: 42 }],
    tags: [],
    architectures: [],
    modalities: [],
    gated: null,
    runtime_compatible: null,
    variants: [
      {
        id: 'native',
        label: 'native',
        format: 'tq',
        files: ['Engram/native.tq'],
        byte_size: 42,
        configuration: { status: 'unknown', recommendation: 'unknown', reasons: [] },
      },
    ],
  } as unknown as HubModelInfo;
  vi.mocked(modelsApi.resolveHubModel).mockResolvedValue(info);
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue({
    refreshing: false,
    system: { platform: 'test', machine: 'test', backend: 'unknown' },
    data: [],
  });
  const created = {
    id: 'native-download',
    kind: 'download.huggingface',
    status: 'queued' as const,
    progress: 0,
    cancel_requested: false,
    payload: {},
    created_at: '',
    updated_at: '',
  };
  vi.mocked(jobsApi.createJob).mockResolvedValue(created);
  const onJobCreated = vi.fn();
  const onError = vi.fn();
  render(
    <ModelBrowser
      capabilities={serverCapabilities()}
      tab="community"
      onTabChange={vi.fn()}
      onError={onError}
      onJobCreated={onJobCreated}
      tr={(_, en) => en}
    />,
  );
  fireEvent.change(screen.getByRole('textbox', { name: 'Search models' }), {
    target: { value: 'https://huggingface.co/owner/native/tree/main' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Search' }));
  await waitFor(() => {
    expect(modelsApi.resolveHubModel).toHaveBeenCalledWith(
      'https://huggingface.co/owner/native/tree/main',
      'huggingface',
      expect.any(AbortSignal),
    );
  });
  expect(await screen.findByRole('tab', { name: 'Model card' })).toBeEnabled();
  fireEvent.click(await screen.findByRole('button', { name: 'Download' }));
  await waitFor(() => {
    expect(onJobCreated).toHaveBeenCalledWith(created, expect.any(Object));
  });
  expect(jobsApi.createJob).toHaveBeenCalledWith(
    'download.huggingface',
    expect.objectContaining({
      repo_id: 'owner/native',
      revision: 'main',
    }),
  );
  const nativePayload = itemAt(vi.mocked(jobsApi.createJob).mock.calls, 0)[1] as {
    include: string[];
  };
  expect(nativePayload.include).toContain('Engram/native.tq');
  expect(modelsApi.browseHubModels).not.toHaveBeenCalled();
  expect(modelsApi.downloadReuse).toHaveBeenCalledOnce();
  expect(onError).not.toHaveBeenCalled();
});

vi.mock('../../api/models', () => ({
  modelsApi: {
    officialHubModels: vi.fn(),
    hubModelInfo: vi.fn(),
    hubModelReadme: vi.fn(),
    resolveHubModel: vi.fn(),
    browseHubModels: vi.fn().mockResolvedValue({ data: [] }),
    probeDownloadSources: vi.fn().mockResolvedValue({ data: [] }),
    downloadReuse: vi.fn().mockResolvedValue({ reusable_files: {} }),
  },
}));
vi.mock('../../api/jobs', () => ({ jobsApi: { createJob: vi.fn() } }));

function selectRepository(name: string) {
  const heading = screen.getByRole('button', { name: new RegExp('^' + name + '(?:GGUF|TQ)') });
  if (heading.getAttribute('aria-expanded') !== 'true') fireEvent.click(heading);
  fireEvent.click(heading.closest('section')!.querySelector('.recommended-repository')!);
}

const configuration = {
  status: 'unknown' as const,
  recommendation: 'unknown' as const,
  reasons: [],
};

it.each([3, 60])(
  'downloads all shared Engram dependencies into one repository directory (%i shards)',
  async (count) => {
    const data = catalog(false, true);
    const table = 'Engram/model-EW-Engram-MXFP8-00002-of-00060.tq';
    const first = data.data[0];
    first.variants[0] = {
      ...itemAt(first.variants, 0),
      label: 'Q3/model-EW-Q3',
      files: [
        table,
        ...Array.from(
          { length: count },
          (_, index) => `Q3/model-EW-Q3-${String(index + 1).padStart(5, '0')}-of-00060.tq`,
        ),
      ],
    };
    vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
    vi.mocked(jobsApi.createJob).mockResolvedValue({
      id: 'engram-download',
      kind: 'download.modelscope',
      status: 'queued',
      progress: 0,
      cancel_requested: false,
      payload: {},
      created_at: '',
      updated_at: '',
    });
    render(
      <ModelBrowser
        tab="official"
        onTabChange={vi.fn()}
        onError={vi.fn()}
        onJobCreated={vi.fn()}
        tr={(_, en) => en}
      />,
    );
    const button = await screen.findByRole('button', { name: 'Download' });
    await waitFor(() => {
      expect(button).toBeEnabled();
    });
    fireEvent.click(button);
    await waitFor(() => {
      expect(jobsApi.createJob).toHaveBeenCalledWith(
        'download.modelscope',
        expect.objectContaining({
          destination: 'models/modelscope/owner/first',
        }),
      );
    });
    const include = (itemAt(vi.mocked(jobsApi.createJob).mock.calls, 0)[1] as { include: string[] })
      .include;
    expect(include).toContain(table);
    expect(include[0]).toMatch(/^Q3\//);
  },
);

it('uses one combined MoE pressure bar and includes applied KV in its total', async () => {
  const data = catalog(false, true);
  const GiB = 2 ** 30;
  data.system = {
    ...data.system,
    backend: 'cuda',
    physical_memory_bytes: 64 * GiB,
    memory_pools: [
      { kind: 'vram', capacity_bytes: 24 * GiB },
      { kind: 'ram', capacity_bytes: 64 * GiB },
    ],
  };
  const first = data.data[0];
  first.capabilities = ['MoE'];
  first.cache_profile = {
    max_context: 32768,
    fixed_bytes: 0,
    components: [
      { bytes_per_row: 2 ** 20, tokens_per_row: 1, minimum_rows: 0, allocation: 'exact' },
    ],
  };
  first.variants[0] = {
    ...itemAt(first.variants, 0),
    estimated_resident_weight_bytes: 83 * GiB,
    estimated_weight_bytes_by_role: { dense: 2 * GiB, experts: 80 * GiB, embedding: GiB },
  };
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
  render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  expect(
    await screen.findByRole('progressbar', { name: 'VRAM + RAM pressure: 94.3%' }),
  ).toBeInTheDocument();
  expect(screen.getAllByRole('progressbar')).toHaveLength(1);
  expect(screen.getByText('83.0 GiB / 88.0 GiB')).toBeInTheDocument();
  fireEvent.click(screen.getByText('KV Cache curve & calculator'));
  fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  expect(
    screen.getByRole('progressbar', { name: 'VRAM + RAM pressure: 98.9%' }),
  ).toBeInTheDocument();
  expect(screen.getByText('87.0 GiB / 88.0 GiB')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
  expect(
    screen.getByRole('progressbar', { name: 'VRAM + RAM pressure: 94.3%' }),
  ).toBeInTheDocument();
});

type CatalogModel = OfficialModelList['data'][number];

function catalog(
  refreshing: boolean,
  available: boolean,
): OfficialModelList & { data: [CatalogModel, CatalogModel] } {
  function model(id: string): CatalogModel {
    const source = {
      provider: 'modelscope' as const,
      repo_id: `owner/${id}`,
      revision: 'master',
      url: `https://modelscope.cn/models/owner/${id}`,
      available,
    };
    return {
      id,
      name: id,
      family: 'Test',
      architecture: 'test',
      description: '',
      description_zh: '',
      modalities: [],
      capabilities: [],
      precision_options: [],
      supports_ssd_streaming: false,
      sources: [source],
      selected_source: source,
      revision: 'master',
      downloads: 0,
      likes: 0,
      configuration,
      variants: available
        ? [
            {
              id: 'S4',
              label: `${id}-S4`,
              format: 'tq' as const,
              files: ['S4.tq'],
              byte_size: 42,
              configuration,
            },
          ]
        : [],
    };
  }
  return {
    refreshing,
    system: { platform: 'test', machine: 'test', backend: 'unknown' },
    data: [model('first'), model('second')],
  };
}

afterEach(() => {
  vi.useRealTimers();
  vi.resetAllMocks();
  vi.mocked(modelsApi.browseHubModels).mockResolvedValue({ data: [], next_cursor: null });
  vi.mocked(modelsApi.probeDownloadSources).mockResolvedValue({ data: [] });
  vi.mocked(modelsApi.downloadReuse).mockResolvedValue({ reusable_files: {} });
  useJobStore.getState().setJobs([]);
});

const tableA = 'Engram/model-EW-Engram-MXFP8-00002-of-00003.tq';
const tableB = 'Engram/model-EW-Engram-MXFP8-00003-of-00003.tq';
const primary = 'Q3/model-EW-Q3-00001-of-00003.tq';
function engramCatalog() {
  const data = catalog(false, true);
  data.data[0].variants[0] = {
    ...itemAt(data.data[0].variants, 0),
    files: [primary, tableA, tableB],
    byte_size: 70 * 2 ** 30,
    ssd_ple_bytes: 50 * 2 ** 30,
  };
  return data;
}

it.each([25, 50])(
  'shows reusable Engram and reduces download size for %i GiB already present',
  async (size) => {
    vi.mocked(modelsApi.officialHubModels).mockResolvedValue(engramCatalog());
    vi.mocked(modelsApi.downloadReuse).mockResolvedValue({
      reusable_files: {
        [tableA]: 25 * 2 ** 30,
        ...(size === 50 ? { [tableB]: 25 * 2 ** 30 } : {}),
      },
    });
    render(
      <ModelBrowser
        tab="official"
        onTabChange={vi.fn()}
        onError={vi.fn()}
        onJobCreated={vi.fn()}
        tr={(_, en) => en}
      />,
    );
    expect(await screen.findByText(`Engram reusable · ${size}.0 GiB`)).toBeInTheDocument();
    expect(screen.getByText(`Download needed ${70 - size}.0 GiB`)).toBeInTheDocument();
    expect(document.querySelector('.model-variant small')).toHaveTextContent('file 70.0 GiB');
  },
);

it('clears previous-directory reuse immediately and ignores late responses', async () => {
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(engramCatalog());
  let resolveOld!: (value: HubDownloadReuseResponse) => void;
  vi.mocked(modelsApi.downloadReuse).mockImplementation((payload) =>
    payload.download_directory === '/old'
      ? new Promise((resolve) => {
          resolveOld = resolve;
        })
      : Promise.resolve({ reusable_files: {} }),
  );
  const props = {
    tab: 'official' as const,
    onTabChange: vi.fn(),
    onError: vi.fn(),
    onJobCreated: vi.fn(),
    tr: (_: string, en: string) => en,
  };
  const view = render(<ModelBrowser {...props} downloadDirectory="/old" />);
  await waitFor(() => {
    expect(resolveOld).toBeDefined();
  });
  view.rerender(<ModelBrowser {...props} downloadDirectory="/new" />);
  expect(await screen.findByText('Download needed 70.0 GiB')).toBeInTheDocument();
  await act(() => {
    resolveOld({ reusable_files: { [tableA]: 25 * 2 ** 30 } });
    return Promise.resolve();
  });
  expect(screen.queryByText(/Engram reusable/)).not.toBeInTheDocument();
});

it('refreshes reuse after a download completes and marks complete tiers downloaded', async () => {
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(engramCatalog());
  vi.mocked(modelsApi.downloadReuse)
    .mockResolvedValueOnce({ reusable_files: {} })
    .mockResolvedValue({
      reusable_files: {
        [primary]: 20 * 2 ** 30,
        [tableA]: 25 * 2 ** 30,
        [tableB]: 25 * 2 ** 30,
      },
    });
  render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  await screen.findByText('Download needed 70.0 GiB');
  act(() => {
    useJobStore.getState().setJobs([
      {
        id: 'new-table',
        kind: 'download.modelscope',
        status: 'succeeded',
        progress: 1,
        cancel_requested: false,
        payload: {},
        created_at: '',
        updated_at: '',
      },
    ]);
  });
  expect(await screen.findByText('Engram reusable · 50.0 GiB')).toBeInTheDocument();
  expect(screen.getByText('Download needed 0 B')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Downloaded' })).toBeDisabled();
});

it('automatically selects the faster measured source without overriding a manual choice', async () => {
  const data = catalog(false, true);
  const first = data.data[0];
  const hf = {
    ...itemAt(first.sources, 0),
    provider: 'huggingface' as const,
    url: 'https://huggingface.co/owner/first',
  };
  first.sources = [hf, itemAt(first.sources, 0)];
  first.selected_source = hf;
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
  vi.mocked(modelsApi.probeDownloadSources).mockResolvedValue({
    data: [
      { provider: 'huggingface', repo_id: hf.repo_id, bytes_per_second: 10 },
      { provider: 'modelscope', repo_id: hf.repo_id, bytes_per_second: 100 },
    ],
  });
  vi.mocked(modelsApi.hubModelInfo).mockImplementation((provider, repo_id, revision) =>
    Promise.resolve({
      provider,
      repo_id,
      revision: revision || 'master',
      downloads: 0,
      likes: 0,
      total_bytes: 42,
      files: [],
      tags: [],
      architectures: [],
      modalities: [],
      gated: false,
      variants: first.variants,
    }),
  );
  render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  await waitFor(() => {
    expect(screen.getByRole('option', { name: 'Auto · ModelScope' })).toBeInTheDocument();
  });
  expect(screen.getByRole('combobox', { name: 'Download source' })).toHaveValue('auto');
  fireEvent.change(screen.getByRole('combobox', { name: 'Download source' }), {
    target: { value: '0' },
  });
  await act(() => Promise.resolve());
  expect(screen.getByRole('combobox', { name: 'Download source' })).toHaveValue('0');
  expect(modelsApi.probeDownloadSources).toHaveBeenCalledTimes(1);
});

it.each(['zh', 'en'])(
  'shows file minus PLE as resident weights rather than runtime estimates: %s',
  async (language) => {
    const data = catalog(false, true);
    const variant = itemAt(data.data[0].variants, 0);
    variant.byte_size = 110 * 2 ** 30;
    variant.resident_weight_bytes = 84 * 2 ** 30;
    variant.estimated_resident_weight_bytes = 88 * 2 ** 30;
    variant.ssd_ple_bytes = 30 * 2 ** 30;
    variant.configuration = {
      status: 'warning',
      recommendation: 'caution',
      required_memory_bytes: 88 * 2 ** 30,
      available_memory_bytes: 80 * 2 ** 30,
      reasons: [],
    };
    data.data[0].configuration = variant.configuration;
    vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
    render(
      <ModelBrowser
        tab="official"
        onTabChange={vi.fn()}
        onError={vi.fn()}
        onJobCreated={vi.fn()}
        tr={(zh, en) => (language === 'zh' ? zh : en)}
      />,
    );
    expect(
      await screen.findByText(
        language === 'zh'
          ? 'TQ · 文件 110.0 GiB · 常驻 80.0 GiB · SSD PLE 30.0 GiB'
          : 'TQ · file 110.0 GiB · resident 80.0 GiB · SSD PLE 30.0 GiB',
      ),
    ).toBeInTheDocument();
    if (language === 'en') expect(screen.getByText('Smallest tier weights')).toBeInTheDocument();
    expect(screen.queryByText(/est\. resident weights/)).not.toBeInTheDocument();
    expect(screen.queryByText(/resident weight baseline 80.0 GiB/)).not.toBeInTheDocument();
  },
);

it.each([undefined, null, 0])(
  'does not repeat resident size when no PLE is streamed: %s',
  async (ple) => {
    const data = catalog(false, true);
    const variant = itemAt(data.data[0].variants, 0);
    variant.resident_weight_bytes = 80 * 2 ** 30;
    variant.ssd_ple_bytes = ple;
    variant.configuration.required_memory_bytes = 80 * 2 ** 30;
    vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
    render(
      <ModelBrowser
        tab="official"
        onTabChange={vi.fn()}
        onError={vi.fn()}
        onJobCreated={vi.fn()}
        tr={(_, en) => en}
      />,
    );
    expect(await screen.findByText('first-S4')).toBeInTheDocument();
    expect(document.querySelector('.model-variant small')).toHaveTextContent('TQ · file');
    expect(screen.queryByText(/resident weight baseline/)).not.toBeInTheDocument();
    expect(document.querySelector('.model-variant small')).not.toHaveTextContent(' · resident ');
    expect(document.querySelector('.model-variant small')).not.toHaveTextContent(' · SSD PLE ');
  },
);

it('does not show negative resident weights for inconsistent PLE metadata', async () => {
  const data = catalog(false, true);
  const variant = itemAt(data.data[0].variants, 0);
  variant.byte_size = 10 * 2 ** 30;
  variant.ssd_ple_bytes = 12 * 2 ** 30;
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
  render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  expect(
    await screen.findByText('TQ · file 10.0 GiB · resident — · SSD PLE 12.0 GiB'),
  ).toBeInTheDocument();
});

it.each([true, false])(
  'shows logical parameter components and the six recommended-model properties: PLE=%s',
  async (ple) => {
    const data = catalog(false, true);
    data.data[0].parameter_breakdown = {
      total: (ple ? 176.2 : 125) * 1e9,
      dense: 4.2e9,
      routed_experts: 120.8e9,
      ple: ple ? 51.2e9 : 0,
      active: 6e9,
    };
    data.data[0].mtp_supported = true;
    data.data[0].capabilities = ['MTP', 'MoE', 'SSD streaming'];
    data.data[0].supports_ssd_streaming = true;
    data.data[0].attention_profile = { sparse: true, compressed: !ple, hybrid: ple };
    vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
    render(
      <ModelBrowser
        tab="official"
        onTabChange={vi.fn()}
        onError={vi.fn()}
        onJobCreated={vi.fn()}
        tr={(zh) => zh}
      />,
    );
    expect(
      await screen.findByText(
        ple
          ? '176.2B（4.2B 稠密 + 120.8B 路由专家 + 51.2B PLE）'
          : '125B（4.2B 稠密 + 120.8B 路由专家）',
      ),
    ).toBeInTheDocument();
    expect(document.querySelector('.model-mtp-support dd')).toHaveTextContent('是');
    expect(
      [...document.querySelectorAll('.model-metadata-grid > div > dt')].map(
        (item) => item.textContent,
      ),
    ).toEqual(['架构', '参数', '激活参数', '模态', 'MTP支持', '注意力类型']);
    expect(screen.getByText(ple ? '稀疏·混合' : '稀疏·压缩·非混合')).toBeInTheDocument();
    expect(document.querySelector('.model-metadata-grid')!.children).toHaveLength(6);
    expect(screen.queryByText('内存压力')).not.toBeInTheDocument();
    expect(document.querySelector('.configuration-badge')).toBeNull();
    expect(document.querySelector('.memory-pressure-guide')).toBeNull();
    expect(screen.queryByText('功能')).not.toBeInTheDocument();
    expect(screen.queryByText(/SSD streaming/)).not.toBeInTheDocument();
    expect(document.querySelector('.streaming-note')).toBeNull();
  },
);

it('keeps exactly one MTP property and calculator after repeated model switches', async () => {
  const data = catalog(false, true);
  data.data[0].mtp_supported = true;
  data.data[1].mtp_supported = false;
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
  const view = render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  await screen.findByText('first-S4');
  for (let index = 0; index < 8; index += 1) {
    fireEvent.click(screen.getByText('KV Cache curve & calculator'));
    selectRepository(index % 2 === 0 ? 'second' : 'first');
    expect(view.container.querySelectorAll('.model-mtp-support')).toHaveLength(1);
    expect(view.container.querySelectorAll('.kv-cache-planner')).toHaveLength(1);
    expect(screen.getAllByText('MTP support')).toHaveLength(1);
    expect(screen.getByText('KV Cache curve & calculator').closest('details')!.open).toBe(false);
    expect(view.container.querySelector('.model-mtp-support dd')).toHaveTextContent(
      index % 2 === 0 ? 'No' : 'Yes',
    );
    expect(view.container.querySelector('.model-metadata-grid')!.children).toHaveLength(6);
  }
});

it('keeps one MTP property with the selected source metadata after repeated source switches', async () => {
  const data = catalog(false, true);
  const first = data.data[0];
  first.mtp_supported = true;
  first.sources.push({
    provider: 'huggingface',
    repo_id: 'owner/first',
    revision: 'master',
    url: 'https://huggingface.co/owner/first',
    available: true,
  });
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
  vi.mocked(modelsApi.hubModelInfo).mockImplementation((provider, repo_id, revision) =>
    Promise.resolve({
      provider,
      repo_id,
      revision: revision || 'master',
      mtp_supported: provider === 'modelscope',
      downloads: 0,
      likes: 0,
      total_bytes: 42,
      files: [],
      tags: [],
      architectures: [],
      modalities: [],
      gated: false,
      variants: first.variants,
    }),
  );
  const view = render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  await screen.findByText('first-S4');
  for (let index = 0; index < 8; index += 1) {
    await act(() => {
      fireEvent.change(screen.getByRole('combobox', { name: 'Download source' }), {
        target: { value: index % 2 === 0 ? '1' : '0' },
      });
      return Promise.resolve();
    });
    expect(view.container.querySelectorAll('.model-mtp-support')).toHaveLength(1);
    expect(view.container.querySelectorAll('.kv-cache-planner')).toHaveLength(1);
    expect(screen.getAllByText('MTP support')).toHaveLength(1);
    await waitFor(() => {
      expect(view.container.querySelector('.model-mtp-support dd')).toHaveTextContent(
        index % 2 === 0 ? 'No' : 'Yes',
      );
    });
  }
});

it.each(['zh', 'en'])(
  'translates model modalities for the current language: %s',
  async (language) => {
    const data = catalog(false, true);
    data.data[0].modalities = ['text', 'image', 'video', 'audio'];
    vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
    render(
      <ModelBrowser
        tab="official"
        onTabChange={vi.fn()}
        onError={vi.fn()}
        onJobCreated={vi.fn()}
        tr={(zh, en) => (language === 'zh' ? zh : en)}
      />,
    );
    expect(
      await screen.findByText(
        language === 'zh' ? '文本 · 图像 · 视频 · 音频' : 'text · image · video · audio',
      ),
    ).toBeInTheDocument();
  },
);

async function openCommunityRepository() {
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(catalog(false, true));
  vi.mocked(modelsApi.resolveHubModel).mockResolvedValue({
    provider: 'huggingface',
    repo_id: 'owner/model',
    revision: 'master',
    downloads: 1234,
    likes: 56,
    total_bytes: 42,
    files: [],
    tags: [],
    architectures: ['test'],
    modalities: ['text'],
    mtp_supported: false,
    gated: false,
    variants: [],
    published_at: '2026-10-01T00:00:00Z',
  });
  const view = render(
    <ModelBrowser
      tab="community"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(zh) => zh}
    />,
  );
  fireEvent.change(screen.getByPlaceholderText('模型名称、owner/repo 或仓库链接'), {
    target: { value: 'owner/model' },
  });
  await act(() => {
    fireEvent.click(screen.getByRole('button', { name: '查找' }));
    return Promise.resolve();
  });
  return view;
}

it('sanitizes repository cards and resolves relative assets in the active browser', async () => {
  vi.mocked(modelsApi.hubModelReadme).mockResolvedValue({
    content:
      '---\nprivate: metadata\n---\n# Documentation\n\n[Guide](guide.md)\n\n![Chart](chart.png)\n\n<svg><image href="https://invalid.test/track"/><a href="https://invalid.test/link"><text>SVG</text></a></svg><script>dangerous()</script><iframe src="https://invalid.test"></iframe><a href="javascript:alert(1)">Unsafe link</a>',
  });
  const { container } = await openCommunityRepository();
  fireEvent.click(await screen.findByRole('tab', { name: '模型卡' }));
  await screen.findByRole('heading', { name: 'Documentation' });
  expect(
    container.querySelector(
      '.community-model-card :is(script, iframe, svg, image, a[href*="invalid.test"])',
    ),
  ).toBeNull();
  expect(screen.queryByText('private: metadata')).not.toBeInTheDocument();
  expect(screen.getByText('Unsafe link')).not.toHaveAttribute('href');
  expect(screen.getByRole('link', { name: 'Guide' })).toHaveAttribute(
    'href',
    'https://huggingface.co/owner/model/blob/master/guide.md',
  );
  expect(screen.getByRole('img', { name: 'Chart' })).toHaveAttribute(
    'src',
    'https://huggingface.co/owner/model/resolve/master/chart.png',
  );
});

it('uses the same nine-cell layout for third-party models', async () => {
  const view = await openCommunityRepository();
  expect(
    [...view.container.querySelectorAll('.model-metadata-grid > div > dt')].map(
      (item) => item.textContent,
    ),
  ).toEqual([
    '架构',
    '参数',
    '激活参数',
    '模态',
    'MTP支持',
    '注意力类型',
    '下载',
    '收藏',
    '发布时间',
  ]);
  expect(view.container.querySelector('.model-mtp-support dd')).toHaveTextContent('否');
});

it('applies KV planning to every precision tier and recommendations without changing weight estimates', async () => {
  const data = catalog(false, true);
  data.system.physical_memory_bytes = 10 * 2 ** 30;
  const first = data.data[0];
  first.cache_profile = {
    max_context: 32768,
    fixed_bytes: 0,
    components: [
      { bytes_per_row: 2 ** 20, tokens_per_row: 1, minimum_rows: 0, allocation: 'exact' },
    ],
  };
  first.variants = [8, 9].map((gib) => ({
    ...itemAt(first.variants, 0),
    id: String(gib),
    label: `S${gib}`,
    estimated_resident_weight_bytes: gib * 2 ** 30,
    configuration: {
      status: 'recommended',
      recommendation: 'three_stars',
      reasons: [],
      required_memory_bytes: gib * 2 ** 30,
      available_memory_bytes: 10 * 2 ** 30,
    },
  }));
  first.configuration = itemAt(first.variants, 0).configuration;
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
  render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  await screen.findByText('S8');
  expect(
    screen.getByRole('progressbar', { name: 'Estimated share of hardware capacity: 80.0%' }),
  ).toBeInTheDocument();
  fireEvent.click(screen.getByText('KV Cache curve & calculator'));
  fireEvent.change(screen.getByRole('spinbutton', { name: 'Expected ctx' }), {
    target: { value: '4096' },
  });
  expect(
    screen.getByRole('progressbar', { name: 'Estimated share of hardware capacity: 80.0%' }),
  ).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  expect(
    screen.getByRole('progressbar', { name: 'Estimated share of hardware capacity: 120.0%' }),
  ).toHaveAttribute('aria-valuenow', '100');
  expect(
    screen.getByRole('progressbar', { name: 'Estimated share of hardware capacity: 130.0%' }),
  ).toBeInTheDocument();
  expect(screen.queryByText(/est\. resident weights/)).not.toBeInTheDocument();
  expect(
    screen.getByText('Planned KV/recurrent state 4.0 GiB · Est. total residency 12.0 GiB'),
  ).toBeInTheDocument();
  expect(
    screen.getByText('Resident weights + planned KV/recurrent state: 0/2 tiers fit the budget.'),
  ).toBeInTheDocument();
  selectRepository('second');
  expect(screen.queryByText(/Planned KV\/recurrent state/)).not.toBeInTheDocument();
  expect(screen.getByText('KV Cache curve & calculator').closest('details')!.open).toBe(false);
  selectRepository('first');
  expect(
    screen.getByRole('progressbar', { name: 'Estimated share of hardware capacity: 120.0%' }),
  ).toBeInTheDocument();
  fireEvent.click(screen.getByText('KV Cache curve & calculator'));
  fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
  expect(
    screen.getByRole('progressbar', { name: 'Estimated share of hardware capacity: 80.0%' }),
  ).toBeInTheDocument();
  expect(modelsApi.hubModelInfo).toHaveBeenCalled();
});

it('renders immediately and preserves the chosen card while metadata arrives', async () => {
  vi.useFakeTimers();
  vi.mocked(modelsApi.officialHubModels)
    .mockResolvedValueOnce(catalog(true, false))
    .mockResolvedValueOnce(catalog(false, true));
  const view = render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  await act(async () => {});
  expect(screen.getByRole('button', { name: 'Refreshing' })).toBeDisabled();
  selectRepository('second');
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(screen.getByRole('heading', { name: 'second' })).toBeInTheDocument();
  expect(screen.getByText('second-S4')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Refresh' })).toBeEnabled();
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000);
  });
  expect(modelsApi.officialHubModels).toHaveBeenCalledTimes(2);
  view.unmount();
});

it('refreshes a renamed repository into one card with both current sources', async () => {
  const data = catalog(false, true);
  const currentRepo = 'Tylogi/Qwen3.8-Flash-Next-EW-MFQ';
  const oldRepo = 'Tylogi/Qwen3.8-Flash-Next-EWQ-V1-MFQ';
  const hf = {
    provider: 'huggingface' as const,
    repo_id: currentRepo,
    revision: 'master',
    url: `https://huggingface.co/${currentRepo}`,
    available: true,
  };
  const oldMs = {
    provider: 'modelscope' as const,
    repo_id: oldRepo,
    revision: 'master',
    url: `https://modelscope.cn/models/${oldRepo}`,
    available: true,
  };
  data.data[0] = { ...data.data[0], sources: [hf], selected_source: hf };
  data.data[1] = { ...data.data[1], sources: [oldMs], selected_source: oldMs };
  const ms = { ...oldMs, repo_id: currentRepo, url: `https://modelscope.cn/models/${currentRepo}` };
  vi.mocked(modelsApi.officialHubModels)
    .mockResolvedValueOnce(data)
    .mockResolvedValueOnce({
      ...data,
      data: [{ ...data.data[0], sources: [hf, ms] }],
    });
  render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  await screen.findByText('first-S4');
  selectRepository('second');
  expect(screen.getByRole('button', { name: oldRepo })).toBeInTheDocument();
  await act(() => {
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    return Promise.resolve();
  });
  expect(screen.queryByRole('button', { name: oldRepo })).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: currentRepo })).toBeInTheDocument();
  expect(
    screen.getByRole('combobox', { name: 'Download source' }).querySelectorAll('option'),
  ).toHaveLength(3);
  expect(document.querySelectorAll('.recommended-model')).toHaveLength(1);
});

it('cancels catalog requests and polling on unmount', async () => {
  vi.useFakeTimers();
  vi.mocked(modelsApi.officialHubModels).mockResolvedValue(catalog(true, false));
  const onError = vi.fn();
  const view = render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={onError}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  await act(async () => {});
  const signal = itemAt(vi.mocked(modelsApi.officialHubModels).mock.calls, 0)[1]!;
  view.unmount();
  expect(signal.aborted).toBe(true);
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000);
  });
  expect(modelsApi.officialHubModels).toHaveBeenCalledTimes(1);
  expect(onError).not.toHaveBeenCalled();
});

it('does not discard a source detail request when the catalog is updated', async () => {
  vi.useFakeTimers();
  const initial = catalog(true, true);
  const alternate = {
    provider: 'huggingface' as const,
    repo_id: 'owner/first',
    revision: 'revision',
    url: 'https://huggingface.co/owner/first',
    available: true,
  };
  initial.data[0].sources.push(alternate);
  const completed = { ...initial, refreshing: false };
  vi.mocked(modelsApi.officialHubModels)
    .mockResolvedValueOnce(initial)
    .mockResolvedValueOnce(completed);
  let finish!: (info: HubModelInfo) => void;
  vi.mocked(modelsApi.hubModelInfo).mockImplementation(
    (provider, repo) =>
      new Promise((resolve) => {
        if (provider === alternate.provider && repo === alternate.repo_id) finish = resolve;
      }),
  );
  const view = render(
    <ModelBrowser
      tab="official"
      onTabChange={vi.fn()}
      onError={vi.fn()}
      onJobCreated={vi.fn()}
      tr={(_, en) => en}
    />,
  );
  await act(async () => {});
  fireEvent.change(screen.getByRole('combobox', { name: 'Download source' }), {
    target: { value: '1' },
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  await act(() => {
    finish({
      provider: 'huggingface',
      repo_id: alternate.repo_id,
      revision: alternate.revision,
      downloads: 0,
      likes: 0,
      total_bytes: 42,
      files: [],
      tags: [],
      architectures: [],
      modalities: [],
      gated: false,
      variants: [{ ...itemAt(initial.data[0].variants, 0), label: 'Alternate S4' }],
    });
    return Promise.resolve();
  });
  expect(screen.getByRole('combobox', { name: 'Download source' })).toHaveValue('1');
  expect(screen.getByText('Alternate S4')).toBeInTheDocument();
  view.unmount();
});

it.each([
  [
    {
      backend: 'metal',
      cpu_name: 'Apple M5 Max',
      cpu_cores: 18,
      gpu_names: ['Apple M5 Max'],
      gpu_cores: 40,
      physical_memory_bytes: 128 * 2 ** 30,
    },
    'Apple M5 Max · 18 CPU / 40 GPU · 128 GiB URAM',
    'Apple · METAL',
  ],
  [
    {
      backend: 'cuda',
      cpu_name: 'AMD Ryzen 5 9600X',
      gpu_names: ['NVIDIA GeForce RTX 5090'],
      physical_memory_bytes: 64 * 2 ** 30,
    },
    'NVIDIA GeForce RTX 5090 · 64 GiB RAM · AMD Ryzen 5 9600X',
    'NVIDIA · CUDA',
  ],
  [
    {
      backend: 'rocm',
      cpu_name: 'AMD Ryzen 9',
      gpu_names: ['AMD Radeon'],
      physical_memory_bytes: 64 * 2 ** 30,
    },
    'AMD Radeon · 64 GiB RAM · AMD Ryzen 9',
    'AMD · ROCM',
  ],
] as [Partial<HubSystemProfile>, string, string][])(
  'shows concrete hardware and a monochrome backend vendor badge: %s',
  async (hardware, summary, badge) => {
    const data = catalog(false, false);
    data.system = { ...data.system, ...hardware };
    vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
    render(
      <ModelBrowser
        tab="official"
        onTabChange={vi.fn()}
        onError={vi.fn()}
        onJobCreated={vi.fn()}
        tr={(_, en) => en}
      />,
    );
    expect(await screen.findByText(summary)).toBeInTheDocument();
    expect(screen.getByRole('img', { name: badge }).querySelector('svg')).toHaveAttribute(
      'fill',
      'none',
    );
    expect(screen.queryByText(/test · test/)).not.toBeInTheDocument();
  },
);

it.each([
  [
    [{ kind: 'uma', capacity_bytes: 128 * 2 ** 30, bandwidth_bytes_per_second: 614e9 }],
    ['128 GiB URAM'],
    ['571.8 GiB/s'],
  ],
  [
    [
      { kind: 'vram', capacity_bytes: 32 * 2 ** 30, bandwidth_bytes_per_second: 1726 * 2 ** 30 },
      { kind: 'ram', capacity_bytes: 64 * 2 ** 30, bandwidth_bytes_per_second: 104 * 2 ** 30 },
    ],
    ['32 GiB VRAM', '64 GiB RAM'],
    ['1,726 GiB/s', '104 GiB/s'],
  ],
  [[{ kind: 'ram', capacity_bytes: 64 * 2 ** 30 }], ['64 GiB RAM'], ['Bandwidth unavailable']],
  [
    [{ kind: 'vram' }, { kind: 'ram', capacity_bytes: 64 * 2 ** 30 }],
    ['— VRAM', '64 GiB RAM'],
    ['Bandwidth unavailable', 'Bandwidth unavailable'],
  ],
] as [NonNullable<HubSystemProfile['memory_pools']>, string[], string[]][])(
  'shows each memory capacity with its own bandwidth underneath: %s',
  async (pools, capacities, bandwidths) => {
    const data = catalog(false, false);
    data.system = {
      ...data.system,
      memory_pools: pools,
      runtime_memory_budget_bytes: 96 * 2 ** 30,
    };
    vi.mocked(modelsApi.officialHubModels).mockResolvedValue(data);
    render(
      <ModelBrowser
        tab="official"
        onTabChange={vi.fn()}
        onError={vi.fn()}
        onJobCreated={vi.fn()}
        tr={(_, en) => en}
      />,
    );
    await screen.findByText(itemAt(capacities, 0));
    const rows = document.querySelectorAll('.detected-memory-pool');
    expect(rows).toHaveLength(capacities.length);
    rows.forEach((row, index) => {
      expect(row.querySelector('strong')).toHaveTextContent(itemAt(capacities, index));
      expect(row.querySelector('small')).toHaveTextContent(itemAt(bandwidths, index));
    });
    expect(screen.queryByText('96.0 GiB')).not.toBeInTheDocument();
    expect(screen.queryByText('614 GiB/s')).not.toBeInTheDocument();
  },
);
