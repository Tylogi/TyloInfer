import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import type { RuntimeStatus } from '@contracts/api';
import { runtimeApi } from '../../shared/api/resources/runtime';
import { InferencePolicyPanel } from './InferencePolicyPanel';

const context = vi.hoisted(() => ({
  runtime: null as RuntimeStatus | null,
  ready: true,
  connectionRevision: 1,
  refreshRuntime: vi.fn(),
  settings: { enableVision: true },
  updateSettings: vi.fn(),
}));
const notify = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));
vi.mock('../../app/RuntimeProvider', () => ({ useRuntime: () => context }));
vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({
    settings: context.settings,
    updateSettings: context.updateSettings,
    tr: (_zh: string, en: string) => en,
  }),
}));
vi.mock('../../stores/toastStore', () => ({ toast: notify }));

beforeEach(() => {
  vi.restoreAllMocks();
  vi.clearAllMocks();
  context.runtime = { source: 'native-instances' };
  vi.spyOn(runtimeApi, 'inferencePolicy').mockResolvedValue({ mtp_enabled: true });
  context.ready = true;
  context.connectionRevision = 1;
  context.refreshRuntime.mockResolvedValue(true);
  context.settings = { enableVision: true };
});

it('saves the service switch remotely without reloading a model', async () => {
  const save = vi
    .spyOn(runtimeApi, 'configureInferencePolicy')
    .mockResolvedValue({ mtp_enabled: false });
  context.refreshRuntime.mockImplementation(() => {
    context.runtime = { mtp_service_enabled: false };
    return Promise.resolve(true);
  });
  render(<InferencePolicyPanel />);
  const control = screen.getByRole('switch', { name: 'Service MTP' });
  await waitFor(() => {
    expect(control).toHaveAttribute('aria-checked', 'true');
  });
  fireEvent.click(control);
  await waitFor(() => {
    expect(save).toHaveBeenCalledExactlyOnceWith(false);
  });
  await waitFor(() => {
    expect(control).toHaveAttribute('aria-checked', 'false');
  });
  expect(context.refreshRuntime).toHaveBeenCalledOnce();
  expect(notify.success).toHaveBeenCalledOnce();
});

it('places the vision switch below MTP and immediately persists its existing preference', () => {
  render(<InferencePolicyPanel />);
  const mtp = screen.getByRole('switch', { name: 'Service MTP' });
  const vision = screen.getByRole('switch', { name: 'Vision input' });
  expect(mtp.compareDocumentPosition(vision) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(vision).toHaveAttribute('aria-checked', 'true');
  fireEvent.click(vision);
  expect(context.updateSettings).toHaveBeenCalledExactlyOnceWith({
    enableVision: false,
    inheritModelDefaults: false,
  });
});

it('does not fake a changed switch when the server rejects the save', async () => {
  vi.spyOn(runtimeApi, 'configureInferencePolicy').mockRejectedValue(new Error('save failed'));
  render(<InferencePolicyPanel />);
  const control = screen.getByRole('switch', { name: 'Service MTP' });
  await waitFor(() => {
    expect(control).toBeEnabled();
  });
  fireEvent.click(control);
  await waitFor(() => {
    expect(notify.error).toHaveBeenCalledWith('save failed');
  });
  expect(control).toHaveAttribute('aria-checked', 'true');
  expect(notify.success).not.toHaveBeenCalled();
});

it('reads the native policy and reloads it when switching servers', async () => {
  context.runtime = null;
  const view = render(<InferencePolicyPanel />);
  expect(screen.getByRole('switch', { name: 'Service MTP' })).toBeDisabled();
  await waitFor(() => {
    expect(screen.getByRole('switch', { name: 'Service MTP' })).toHaveAttribute(
      'aria-checked',
      'true',
    );
  });
  vi.mocked(runtimeApi.inferencePolicy).mockResolvedValue({ mtp_enabled: false });
  context.connectionRevision = 2;
  view.rerender(<InferencePolicyPanel />);
  await waitFor(() => {
    expect(screen.getByRole('switch', { name: 'Service MTP' })).toHaveAttribute(
      'aria-checked',
      'false',
    );
  });
});

it('ignores a late save reply after switching servers', async () => {
  const { promise, resolve: finish } =
    Promise.withResolvers<Awaited<ReturnType<typeof runtimeApi.configureInferencePolicy>>>();
  vi.spyOn(runtimeApi, 'configureInferencePolicy').mockReturnValue(promise);
  const view = render(<InferencePolicyPanel />);
  await waitFor(() => {
    expect(screen.getByRole('switch', { name: 'Service MTP' })).toBeEnabled();
  });
  fireEvent.click(screen.getByRole('switch', { name: 'Service MTP' }));
  context.connectionRevision = 2;
  view.rerender(<InferencePolicyPanel />);
  finish({ mtp_enabled: false });
  await waitFor(() => {
    expect(screen.getByRole('switch', { name: 'Service MTP' })).not.toBeDisabled();
  });
  expect(context.refreshRuntime).not.toHaveBeenCalled();
  expect(notify.success).not.toHaveBeenCalled();
});
