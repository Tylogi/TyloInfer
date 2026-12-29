import type * as Studio from '../../platform/studio';
import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import type { StudioUpdateStatus } from '@contracts/desktop/studio';
import { UpdateManager, useStudioUpdates } from './UpdateManager';

const tr = (_zh: string, en: string) => en;
const release = {
  version: '0.3.3',
  tag: 'v0.3.3',
  name: 'Release title',
  notes:
    '# Improvements\n\n- Faster inference\n<script>alert(1)</script><img src=x onerror=alert(1)><svg><image href="https://invalid.test/track"/><a href="https://invalid.test/link"><text>SVG</text></a></svg><a href="https://github.com/">Guide</a>',
  published_at: '2026-10-10T00:00:00Z',
  page_url: 'https://github.com/Tylogi/TyloInfer/releases/tag/v0.3.3',
  prerelease: false,
  asset: {
    name: 'MFQ.dmg',
    byte_size: 128,
    download_url: 'https://github.com/Tylogi/TyloInfer/releases/download/v0.3.3/MFQ.dmg',
    sha256: 'a'.repeat(64),
  },
};
const status: StudioUpdateStatus = {
  current_version: '0.3.2',
  current_release: true,
  automatic_check: true,
  automatic_download: false,
  update_available: true,
  platform_supported: true,
  releases_page: 'https://github.com/Tylogi/TyloInfer/releases',
  latest: release,
  releases: [release],
  installed_versions: [
    {
      version: '0.3.2',
      tag: 'v0.3.2',
      current: true,
      ready: true,
      byte_size: 0,
      installed_at_epoch_seconds: 0,
    },
  ],
};

beforeEach(() => {
  localStorage.clear();
  native.isStudio.mockReturnValue(false);
});
const native = vi.hoisted(() => ({
  isStudio: vi.fn(() => false),
  openStudioExternal: vi.fn(() => Promise.resolve()),
  studioUpdateStatus: vi.fn<(force?: boolean) => Promise<StudioUpdateStatus>>(),
  studioUpdateProgress: vi.fn(() => Promise.resolve(null)),
  downloadStudioVersion: vi.fn(() => Promise.resolve()),
  installStudioVersion: vi.fn(() => Promise.resolve()),
  studioConfirm: vi.fn(() => Promise.resolve(false)),
}));
vi.mock('../../platform/studio', async (importOriginal) => ({
  ...(await importOriginal<typeof Studio>()),
  ...native,
}));
function bridge(snapshot = status) {
  native.isStudio.mockReturnValue(true);
  native.studioUpdateStatus.mockResolvedValue(snapshot);
}
const actions = () => ({
  busy: null,
  progress: null,
  download: vi.fn(),
  install: vi.fn(),
  refresh: vi.fn(),
  remove: vi.fn(),
  setAutomatic: vi.fn(),
  setAutomaticDownload: vi.fn(),
});

it.each(['zh-CN', 'en'])('localizes Release labels without changing English (%s)', (language) => {
  bridge();
  const en = language === 'en';
  const translate = (zh: string, english: string) => (en ? english : zh);
  const snapshot = {
    ...status,
    releases: [{ ...release, name: 'TyloInfer 0.3.3', notes: 'Version notes' }],
  };
  const { container, rerender } = render(
    <UpdateManager {...actions()} status={snapshot} tr={translate} />,
  );
  expect(screen.getByRole('heading', { name: en ? /^Release$/ : /^正式版$/ })).toBeInTheDocument();
  expect(container.querySelector('.update-current-row small')).toHaveTextContent(
    en ? 'Release' : '正式版',
  );
  expect(container.querySelector('.local-version.current small')).toHaveTextContent(
    en ? 'Running · Release' : '正在运行 · 正式版',
  );
  expect(
    screen.getByRole('switch', {
      name: en ? 'Automatically download Release updates' : '自动下载正式版更新',
    }),
  ).toBeInTheDocument();
  expect(
    screen.getByRole('button', { name: en ? 'View v0.3.3 Release' : '查看 v0.3.3 正式版' }),
  ).toBeInTheDocument();
  expect(
    screen.getByRole('button', { name: en ? 'View all Releases' : '查看全部正式版' }),
  ).toBeInTheDocument();
  if (!en) expect(container.textContent).not.toContain('Release');
  rerender(
    <UpdateManager
      {...actions()}
      status={{ ...snapshot, current_release: false, releases: [] }}
      tr={translate}
    />,
  );
  expect(
    screen.getByText(
      en
        ? 'Development builds do not auto-download updates; choose a Release manually.'
        : '开发构建不参与自动下载；可手动选择正式版。',
    ),
  ).toBeInTheDocument();
  expect(
    screen.getByText(
      en
        ? 'No Release information yet. Check for updates when online.'
        : '暂无正式版信息，联网后检查更新。',
    ),
  ).toBeInTheDocument();
  if (!en) expect(container.textContent).not.toContain('Release');
});

it('shows Release notes without executable markup, and filters experimental entries', () => {
  bridge();
  const callbacks = actions();
  const { container } = render(
    <UpdateManager
      {...callbacks}
      status={{
        ...status,
        releases: [release, { ...release, tag: 'v0.4.0rc1', version: '0.4.0', prerelease: true }],
      }}
      tr={tr}
    />,
  );
  expect(screen.getByRole('heading', { name: 'Improvements' })).toBeInTheDocument();
  expect(screen.getByText('Faster inference')).toBeInTheDocument();
  expect(screen.queryByText('v0.4.0')).not.toBeInTheDocument();
  expect(
    container.querySelectorAll('.release-notes :is(script,img,svg,image,a[href*="invalid.test"])'),
  ).toHaveLength(0);
  const icon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  screen.getByRole('link', { name: 'Guide' }).append(icon);
  expect(fireEvent.click(icon)).toBe(false);
  expect(native.openStudioExternal).toHaveBeenCalledWith('https://github.com/');
  fireEvent.click(screen.getByRole('button', { name: 'Download' }));
  expect(callbacks.download).toHaveBeenCalledWith('v0.3.3');
});

it('browsers can read notes without offering installation or downloads', () => {
  render(
    <UpdateManager {...actions()} status={{ ...status, platform_supported: false }} tr={tr} />,
  );
  expect(screen.getByText('Faster inference')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Download' })).not.toBeInTheDocument();
  expect(
    screen.queryByRole('switch', { name: 'Automatically download Release updates' }),
  ).not.toBeInTheDocument();
});

it('auto-downloads a newer Release once but never silently installs or restarts', async () => {
  bridge({ ...status, automatic_download: true });
  const onError = vi.fn();
  renderHook(() => useStudioUpdates(onError));
  await waitFor(() => {
    expect(native.downloadStudioVersion).toHaveBeenCalledOnce();
  });
  await waitFor(() => {
    expect(native.studioUpdateStatus).toHaveBeenCalledTimes(2);
  });
  expect(native.installStudioVersion).not.toHaveBeenCalled();
});

it('development builds never auto-download even when the preference was saved', async () => {
  bridge({
    ...status,
    current_version: '0.3.2+dev.12345678.modified',
    current_release: false,
    automatic_download: true,
  });
  const onError = vi.fn();
  const { result } = renderHook(() => useStudioUpdates(onError));
  await waitFor(() => {
    expect(result.current.status).not.toBeNull();
  });
  expect(native.downloadStudioVersion).not.toHaveBeenCalled();
});

it('does not download an already-cached update', async () => {
  bridge({
    ...status,
    automatic_download: true,
    installed_versions: [
      ...status.installed_versions,
      {
        version: '0.3.3',
        tag: 'v0.3.3',
        current: false,
        ready: true,
        byte_size: 128,
        installed_at_epoch_seconds: 0,
      },
    ],
  });
  const onError = vi.fn();
  const { result } = renderHook(() => useStudioUpdates(onError));
  await waitFor(() => {
    expect(result.current.status).not.toBeNull();
  });
  expect(native.downloadStudioVersion).not.toHaveBeenCalled();
});

it('rechecks immediately when the connection comes back online', async () => {
  bridge();
  const onError = vi.fn();
  const { result } = renderHook(() => useStudioUpdates(onError));
  await waitFor(() => {
    expect(result.current.status).not.toBeNull();
  });
  await act(() => {
    window.dispatchEvent(new Event('online'));
    return Promise.resolve();
  });
  await waitFor(() => {
    expect(native.studioUpdateStatus).toHaveBeenLastCalledWith(true);
  });
});

it('declining installation never switches a version', async () => {
  bridge();
  const onError = vi.fn();
  const { result } = renderHook(() => useStudioUpdates(onError));
  await waitFor(() => {
    expect(result.current.status).not.toBeNull();
  });
  await act(() => result.current.install('0.3.3', tr));
  expect(native.installStudioVersion).not.toHaveBeenCalled();
});

it('disabled automatic checks do not retry on online events', async () => {
  bridge({ ...status, automatic_check: false });
  const onError = vi.fn();
  const { result } = renderHook(() => useStudioUpdates(onError));
  await waitFor(() => {
    expect(result.current.status).not.toBeNull();
  });
  await act(() => {
    window.dispatchEvent(new Event('online'));
    return Promise.resolve();
  });
  expect(native.studioUpdateStatus).toHaveBeenCalledOnce();
});
