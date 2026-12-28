import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { ConnectionsPage } from './ConnectionsPage';
import { runtimeApi } from '../../api/resources/runtime';
import { setApiBaseUrl, setBrowserServiceUrl } from '../../api/client';
import type { StudioStatus } from '@contracts/desktop/studio';
import { configureStudio } from '../../platform/studio';
import type { RuntimeStatus } from '@contracts/api';

const { reloadService, connection } = vi.hoisted(() => {
  const runtime: RuntimeStatus = { model: 'model' };
  return {
    reloadService: vi.fn(),
    connection: { desktop: false, runtime, studio: null as StudioStatus | null },
  };
});
vi.mock('../../app/RuntimeProvider', () => ({
  useRuntime: () => ({
    runtime: connection.runtime,
    models: [],
    instances: [],
    studio: connection.studio,
    selectedModel: '',
    setStudio: vi.fn(),
    setSelectedModel: vi.fn(),
    reloadService,
  }),
}));
vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
vi.mock('./MemorySettingsPanel', () => ({
  MemorySettingsPanel: () => <div className="section-label">Memory plan</div>,
}));
vi.mock('./ContextManagementPanel', () => ({
  ContextManagementPanel: () => <div className="section-label">Context management</div>,
}));
vi.mock('./PrefixCacheSettingsPanel', () => ({
  PrefixCacheSettingsPanel: () => <div className="section-label">Persistent prefix cache</div>,
}));
vi.mock('./InferenceDefaultsPanel', () => ({ InferenceDefaultsPanel: () => null }));
vi.mock('./InferencePolicyPanel', () => ({
  InferencePolicyPanel: () => <div>Inference settings</div>,
}));
vi.mock('./RemoteRoutingPanel', () => ({ RemoteRoutingPanel: () => null }));
vi.mock('../../platform/studio', () => ({
  isStudio: () => connection.desktop,
  studioCredential: () => Promise.resolve(''),
  configureStudio: vi.fn(),
}));

beforeEach(() => {
  vi.spyOn(runtimeApi, 'modelAliases').mockResolvedValue({ aliases: {} });
  vi.spyOn(runtimeApi, 'runtimeListener').mockResolvedValue({
    host: '127.0.0.1',
    configuredHost: '127.0.0.1',
    hostOverride: undefined,
    port: 8090,
    configuredPort: 8090,
    configurable: true,
    anthropic_port: 8090,
    shared_protocol_port: true,
  });
  vi.spyOn(runtimeApi, 'authenticationPolicy').mockResolvedValue({ enabled: true, has_key: true });
  connection.desktop = false;
  connection.runtime = { model: 'model' };
  connection.studio = null;
  localStorage.clear();
  setBrowserServiceUrl('');
  setApiBaseUrl('');
  reloadService.mockResolvedValue(true);
});

it('exposes native inference and cache settings independently of listener configuration', () => {
  connection.runtime = { source: 'native-instances' };
  render(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  expect(screen.getByText('Inference settings')).toBeVisible();
  fireEvent.click(screen.getByRole('tab', { name: 'Cache' }));
  expect(screen.getByText('Persistent prefix cache')).toBeVisible();
  expect(screen.queryByText(/unavailable on/)).toBeNull();
  expect(screen.getByRole('tab', { name: 'Advanced' })).toBeVisible();
});

it('saves a managed port through the launcher without reloading Studio', async () => {
  connection.desktop = true;
  connection.runtime = { source: 'native-instances' };
  connection.studio = {
    config: { mode: 'local', local_service_port: 8090, remote_url: 'http://127.0.0.1:8090' },
    service_url: 'http://127.0.0.1:8090',
    reachable: true,
    connection: 'managed',
    managed_pid: 123,
  };
  setApiBaseUrl(connection.studio.service_url);
  vi.mocked(configureStudio).mockResolvedValue(connection.studio);
  render(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  const port = screen.getByRole('spinbutton', { name: 'OpenAI port' });
  expect(port).toBeEnabled();
  fireEvent.change(port, { target: { value: '8092' } });
  fireEvent.blur(port);
  await waitFor(() => {
    expect(configureStudio).toHaveBeenCalledWith({
      ...connection.studio!.config,
      local_service_port: 8092,
    });
  });
  expect(await screen.findByText(/Port saved/)).toBeInTheDocument();
  expect(reloadService).not.toHaveBeenCalled();
});

it('keeps the live browser address and can undo a pending port change', async () => {
  vi.mocked(runtimeApi.runtimeListener).mockResolvedValue({
    host: '127.0.0.1',
    configuredHost: '127.0.0.1',
    hostOverride: undefined,
    port: 8090,
    configuredPort: 8092,
    configurable: true,
    anthropic_port: 8090,
    shared_protocol_port: true,
  });
  const save = vi
    .spyOn(runtimeApi, 'configureRuntimeListener')
    .mockResolvedValue({ host: '127.0.0.1', port: 8090 });
  render(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  const port = screen.getByRole('spinbutton', { name: 'OpenAI port' });
  await waitFor(() => {
    expect(port).toHaveValue(8092);
  });
  expect(screen.getByText('http://127.0.0.1:8090/v1')).toBeVisible();
  fireEvent.change(port, { target: { value: '8090' } });
  fireEvent.keyDown(port, { key: 'Enter' });
  expect(await screen.findByText(/current port is retained/)).toBeVisible();
  fireEvent.blur(port);
  expect(port).toHaveValue(8090);
  expect(save).toHaveBeenCalledExactlyOnceWith(8090);
  expect(reloadService).not.toHaveBeenCalled();
  expect(localStorage.getItem('tyloinfer.studio.service-url')).toBeNull();
});
it('uses the port confirmed by the browser listener when saving', async () => {
  const save = vi
    .spyOn(runtimeApi, 'configureRuntimeListener')
    .mockResolvedValue({ host: '127.0.0.1', port: 8093 });
  render(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  const port = screen.getByRole('spinbutton', { name: 'OpenAI port' });
  await waitFor(() => expect(port).toBeEnabled());
  fireEvent.change(port, { target: { value: '8092' } });
  fireEvent.blur(port);
  await waitFor(() => expect(port).toHaveValue(8093));
  fireEvent.blur(port);
  expect(save).toHaveBeenCalledExactlyOnceWith(8092);
});

afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
  setApiBaseUrl('');
});

it('rejects an invalid OpenAI port without restarting the managed service', async () => {
  connection.desktop = true;
  connection.runtime = { source: 'native-instances' };
  connection.studio = {
    config: { mode: 'local', local_service_port: 8090, remote_url: 'http://127.0.0.1:8090' },
    service_url: 'http://127.0.0.1:8090',
    reachable: true,
    connection: 'managed',
    managed_pid: 123,
  };
  setApiBaseUrl(connection.studio.service_url);
  render(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  const port = screen.getByRole('spinbutton', { name: 'OpenAI port' });
  fireEvent.change(port, { target: { value: '65536' } });
  fireEvent.blur(port);
  expect(await screen.findByRole('alert')).toHaveTextContent(
    'Port must be an integer between 1 and 65535',
  );
  expect(configureStudio).not.toHaveBeenCalled();
});

it('saves a managed host without reconfiguring Studio and allows undo before restart', async () => {
  connection.desktop = true;
  connection.studio = {
    config: { mode: 'local', local_service_port: 8090, remote_url: 'http://127.0.0.1:8090' },
    service_url: 'http://127.0.0.1:8090',
    reachable: true,
    connection: 'managed',
    managed_pid: 123,
  };
  const changeAuth = vi.spyOn(runtimeApi, 'configureAuthenticationPolicy');
  const save = vi
    .spyOn(runtimeApi, 'configureRuntimeListener')
    .mockResolvedValueOnce({ host: '0.0.0.0', port: 8090 })
    .mockResolvedValueOnce({ host: '127.0.0.1', port: 8090 });
  render(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  const toggle = await screen.findByRole('switch', { name: 'Allow access from other devices' });
  fireEvent.click(toggle);
  expect(await screen.findByText(/Address saved/)).toHaveTextContent(
    'Restart the service manually',
  );
  expect(save).toHaveBeenCalledWith({ host: '0.0.0.0' });
  expect(toggle).toBeChecked();
  expect(screen.getByLabelText('Authentication')).toHaveValue('api-key');
  expect(changeAuth).not.toHaveBeenCalled();
  expect(screen.getByText('http://127.0.0.1:8090/v1')).toBeVisible();
  fireEvent.click(toggle);
  expect(await screen.findByText(/current address is retained/)).toBeVisible();
  expect(save).toHaveBeenLastCalledWith({ host: '127.0.0.1' });
  expect(toggle).not.toBeChecked();
  expect(configureStudio).not.toHaveBeenCalled();
  expect(reloadService).not.toHaveBeenCalled();
});

it('shows a saved network listener on reload and keeps it on failed undo', async () => {
  vi.mocked(runtimeApi.runtimeListener).mockResolvedValue({
    ...(await runtimeApi.runtimeListener()),
    configuredHost: '0.0.0.0',
  });
  vi.spyOn(runtimeApi, 'configureRuntimeListener').mockRejectedValue(new Error('save failed'));
  render(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  const toggle = await screen.findByRole('switch', { name: 'Allow access from other devices' });
  expect(toggle).toBeChecked();
  expect(screen.getByText(/Listening on 127.0.0.1. Saved 0.0.0.0/)).toBeVisible();
  fireEvent.click(toggle);
  expect(await screen.findByRole('alert')).toHaveTextContent('save failed');
  const port = screen.getByRole('spinbutton', { name: 'OpenAI port' });
  fireEvent.focus(port);
  fireEvent.blur(port);
  expect(screen.getByRole('alert')).toHaveTextContent('save failed');
  expect(toggle).toBeChecked();
});

it.each(['offline', 'incompatible', 'external', 'confirmation_required'] as const)(
  'handles port recovery while %s',
  async (connectionType) => {
    connection.desktop = true;
    connection.studio = {
      config: { mode: 'local', local_service_port: 8090, remote_url: 'http://127.0.0.1:8090' },
      service_url: 'http://[::1]:8090',
      reachable: false,
      connection: connectionType,
      managed_pid: null,
    };
    vi.mocked(runtimeApi.runtimeListener).mockRejectedValue(new Error('offline'));
    render(
      <MemoryRouter>
        <ConnectionsPage />
      </MemoryRouter>,
    );
    const port = screen.getByRole('spinbutton', { name: 'OpenAI port' });
    if (connectionType === 'external' || connectionType === 'confirmation_required') {
      expect(port).toBeDisabled();
      return;
    }
    expect(port).toBeEnabled();
    vi.mocked(configureStudio).mockResolvedValue({
      ...connection.studio,
      connection: 'managed',
      reachable: true,
      service_url: 'http://[::1]:8092',
      config: { ...connection.studio.config, local_service_port: 8092 },
    });
    fireEvent.change(port, { target: { value: '8092' } });
    fireEvent.blur(port);
    await waitFor(() => expect(reloadService).toHaveBeenCalledOnce());
  },
);

it('retries the same failed remote endpoint on Enter and blur even after studio transitions offline', async () => {
  connection.desktop = true;
  connection.studio = {
    config: { mode: 'remote', local_service_port: 8090, remote_url: 'https://old.example' },
    service_url: 'https://old.example',
    reachable: true,
    connection: 'external',
    managed_pid: null,
  };
  vi.mocked(configureStudio).mockImplementation((next) =>
    Promise.resolve({
      config: next,
      service_url: next.remote_url,
      reachable: false,
      connection: 'offline',
      managed_pid: null,
    }),
  );
  const view = render(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  reloadService.mockImplementationOnce(() => {
    connection.studio = {
      config: { mode: 'remote', local_service_port: 8090, remote_url: 'https://new.example' },
      service_url: 'https://new.example',
      reachable: false,
      connection: 'offline',
      managed_pid: null,
    };
    return Promise.resolve(false);
  });
  const address = screen.getByLabelText('Remote endpoint');
  fireEvent.change(address, { target: { value: 'https://new.example' } });
  fireEvent.keyDown(address, { key: 'Enter' });
  expect(await screen.findByText(/reconnection failed/)).toBeVisible();
  view.rerender(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  fireEvent.blur(address);
  expect(await screen.findByText(/Applied without reloading/)).toBeVisible();
  expect(reloadService).toHaveBeenCalledTimes(2);
});

it('surfaces incompatible local server errors instead of falsely succeeding when switching from remote to local', async () => {
  connection.desktop = true;
  const previous = {
    mode: 'remote' as const,
    local_service_port: 8090,
    remote_url: 'https://remote.example',
  };
  connection.studio = {
    config: previous,
    service_url: 'https://remote.example',
    reachable: true,
    connection: 'external',
    managed_pid: null,
  };
  vi.mocked(configureStudio).mockResolvedValue({
    config: previous,
    service_url: 'http://127.0.0.1:8090',
    reachable: false,
    connection: 'incompatible',
    managed_pid: null,
    connection_error: 'Incompatible local server',
  });
  render(
    <MemoryRouter>
      <ConnectionsPage />
    </MemoryRouter>,
  );
  const mode = screen.getByLabelText('Service connection');
  fireEvent.change(mode, { target: { value: 'local' } });
  expect(await screen.findByText('Incompatible local server')).toBeVisible();
  expect(reloadService).not.toHaveBeenCalled();
  expect(mode).toHaveValue('remote');
});

it.each(['replacement', 'incompatible'])(
  'uses the new identity and error after port recovery with a %s server',
  async (outcome) => {
    connection.desktop = true;
    const server = { version: '1', server: 'first', pid: 123, status: 'ok' as const };
    connection.studio = {
      config: { mode: 'local', local_service_port: 8090, remote_url: 'http://127.0.0.1:8090' },
      service_url: 'http://127.0.0.1:8090',
      reachable: true,
      connection: 'managed',
      managed_pid: 123,
      server,
    };
    vi.mocked(configureStudio).mockResolvedValue(
      outcome === 'replacement'
        ? { ...connection.studio, server: { ...server, server: 'replacement' } }
        : {
            ...connection.studio,
            server: null,
            connection: 'incompatible',
            reachable: false,
            connection_error: 'Wrong server version',
          },
    );
    render(
      <MemoryRouter>
        <ConnectionsPage />
      </MemoryRouter>,
    );
    const port = screen.getByRole('spinbutton', { name: 'OpenAI port' });
    fireEvent.change(port, { target: { value: '8092' } });
    fireEvent.blur(port);
    if (outcome === 'replacement')
      await waitFor(() => expect(reloadService).toHaveBeenCalledOnce());
    else {
      expect(await screen.findByText('Wrong server version')).toBeVisible();
      expect(reloadService).not.toHaveBeenCalled();
    }
  },
);
