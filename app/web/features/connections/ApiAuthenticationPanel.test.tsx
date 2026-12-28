import { useLayoutEffect } from 'react';
import { ApiAuthenticationControls } from '@ui/features/connections/ApiAuthenticationControls';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { ApiAuthenticationPanel } from './ApiAuthenticationPanel';
import { runtimeApi } from '../../api/resources/runtime';
import { getApiToken, setApiBaseUrl, setApiToken } from '../../api/client';
import { saveStudioCredential } from '../../platform/studio';

vi.mock('../../app/RuntimeProvider', () => ({ useRuntime: () => ({ connectionRevision: 0 }) }));
vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
vi.mock('../../platform/studio', () => ({
  saveStudioCredential: vi.fn().mockResolvedValue(undefined),
}));

beforeEach(() => {
  vi.restoreAllMocks();
  vi.mocked(saveStudioCredential).mockReset().mockResolvedValue(undefined);
  setApiBaseUrl('');
  setApiToken('');
  vi.spyOn(runtimeApi, 'authenticationPolicy').mockResolvedValue({
    enabled: false,
    has_key: false,
  });
  vi.spyOn(runtimeApi, 'configureAuthenticationPolicy').mockResolvedValue({
    enabled: true,
    has_key: true,
    token: 'example-test-key',
  });
});

async function mount() {
  render(<ApiAuthenticationPanel />);
  await waitFor(() => {
    expect(screen.getByLabelText('Authentication')).toBeEnabled();
  });
}

it('defaults to no authentication without writing server settings', async () => {
  await mount();
  expect(screen.getByLabelText('Authentication')).toHaveValue('none');
  expect(screen.queryByLabelText('API Key')).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Apply authentication' })).toBeDisabled();
  expect(runtimeApi.configureAuthenticationPolicy).not.toHaveBeenCalled();
});

it('enables authentication and follows the accepted credential without double submission', async () => {
  await mount();
  fireEvent.change(screen.getByLabelText('Authentication'), { target: { value: 'api-key' } });
  expect(screen.getByLabelText('API Key')).toHaveAttribute('type', 'password');
  const applyButton = screen.getByRole('button', { name: 'Apply authentication' });
  fireEvent.keyDown(screen.getByLabelText('API Key'), { key: 'Enter' });
  fireEvent.click(applyButton);
  await waitFor(() => {
    expect(runtimeApi.configureAuthenticationPolicy).toHaveBeenCalledExactlyOnceWith(
      true,
      undefined,
    );
  });
  expect(getApiToken()).toBe('example-test-key');
  expect(saveStudioCredential).toHaveBeenCalledWith('example-test-key');
  expect(screen.getByLabelText('API Key')).toHaveValue('example-test-key');
});

it('disables authentication using the previous key and clears the client credential', async () => {
  setApiToken('example-old-key');
  vi.mocked(runtimeApi.authenticationPolicy).mockResolvedValue({ enabled: true, has_key: true });
  vi.mocked(runtimeApi.configureAuthenticationPolicy).mockImplementation(() => {
    expect(getApiToken()).toBe('example-old-key');
    return Promise.resolve({ enabled: false, has_key: true });
  });
  await mount();
  fireEvent.change(screen.getByLabelText('Authentication'), { target: { value: 'none' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply authentication' }));
  await waitFor(() => {
    expect(getApiToken()).toBe('');
  });
  expect(runtimeApi.configureAuthenticationPolicy).toHaveBeenCalledWith(false, undefined);
  expect(saveStudioCredential).toHaveBeenCalledWith('');
});

it('does not rotate an active key on unchanged Enter', async () => {
  vi.mocked(runtimeApi.authenticationPolicy).mockResolvedValue({ enabled: true, has_key: true });
  await mount();
  fireEvent.keyDown(screen.getByLabelText('API Key'), { key: 'Enter' });
  expect(runtimeApi.configureAuthenticationPolicy).not.toHaveBeenCalled();
});

it('restores the client vault after the server rejects a change', async () => {
  setApiToken('example-old-key');
  vi.mocked(runtimeApi.authenticationPolicy).mockResolvedValue({ enabled: true, has_key: true });
  vi.mocked(runtimeApi.configureAuthenticationPolicy).mockRejectedValue(new Error('save failed'));
  await mount();
  fireEvent.change(screen.getByLabelText('Authentication'), { target: { value: 'none' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply authentication' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('save failed');
  expect(getApiToken()).toBe('example-old-key');
  expect(screen.getByLabelText('API Key')).toHaveValue('');
  expect(saveStudioCredential).not.toHaveBeenCalled();
});

it('does not overwrite a different service after a delayed response', async () => {
  const { promise, resolve: finish } =
    Promise.withResolvers<Awaited<ReturnType<typeof runtimeApi.configureAuthenticationPolicy>>>();
  vi.mocked(runtimeApi.configureAuthenticationPolicy).mockReturnValue(promise);
  await mount();
  fireEvent.change(screen.getByLabelText('Authentication'), { target: { value: 'api-key' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply authentication' }));
  await waitFor(() => {
    expect(runtimeApi.configureAuthenticationPolicy).toHaveBeenCalled();
  });
  setApiBaseUrl('https://other.invalid');
  setApiToken('example-other-key');
  await act(() => {
    finish({ enabled: true, has_key: true });
    return Promise.resolve();
  });
  expect(getApiToken()).toBe('example-other-key');
});

it('replaces a configured key using the current credential, then uses the replacement', async () => {
  setApiToken('old-key');
  vi.mocked(runtimeApi.authenticationPolicy).mockResolvedValue({ enabled: true, has_key: true });
  vi.mocked(runtimeApi.configureAuthenticationPolicy).mockImplementation(() => {
    expect(getApiToken()).toBe('old-key');
    return Promise.resolve({ enabled: true, has_key: true });
  });
  await mount();
  const input = await screen.findByLabelText('API Key');
  fireEvent.change(input, { target: { value: 'custom-key' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply authentication' }));
  await waitFor(() => {
    expect(saveStudioCredential).toHaveBeenCalledWith('custom-key');
  });
  expect(runtimeApi.configureAuthenticationPolicy).toHaveBeenCalledExactlyOnceWith(
    true,
    'custom-key',
  );
  expect(getApiToken()).toBe('custom-key');
  expect(input).toHaveValue('');
  expect(screen.getByRole('button', { name: 'Apply authentication' })).toBeDisabled();
});

it('locks authentication controlled by the server environment', async () => {
  vi.mocked(runtimeApi.authenticationPolicy).mockResolvedValue({
    enabled: true,
    has_key: true,
    environment: true,
  });
  render(<ApiAuthenticationPanel />);
  expect(await screen.findByText(/server environment/)).toBeVisible();
  expect(screen.getByLabelText('Authentication')).toBeDisabled();
  expect(screen.queryByLabelText('API Key')).toBeNull();
});

it('keeps the first change when the authentication policy has just enabled the control', () => {
  function ImmediateSelection({ ready }: { ready: boolean }) {
    useLayoutEffect(() => {
      if (ready)
        fireEvent.change(screen.getByLabelText('Authentication'), { target: { value: 'api-key' } });
    }, [ready]);
    return (
      <ApiAuthenticationControls
        policy={ready ? { enabled: false } : null}
        configure={vi.fn()}
        tr={(_zh, en) => en}
      />
    );
  }
  const view = render(<ImmediateSelection ready={false} />);
  view.rerender(<ImmediateSelection ready />);
  expect(screen.getByLabelText('Authentication')).toHaveValue('api-key');
  expect(screen.getByLabelText('API Key')).toBeEnabled();
});
