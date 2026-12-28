import type * as Studio from '../platform/studio';
import { itemAt } from '../tests/itemAt.ts';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useEffect } from 'react';
import { beforeEach, expect, it, vi } from 'vitest';
import { SettingsProvider, useSettings } from '../features/settings/SettingsProvider';
import { DesktopWindowFrame } from './DesktopWindowFrame';

const native = {
  studioCustomTitlebar: vi.fn<() => Promise<boolean>>(),
  windowIsMaximized: vi.fn(),
  windowMinimize: vi.fn(),
  windowToggleMaximize: vi.fn(),
  windowClose: vi.fn(),
  windowSetTheme: vi.fn(),
  onWindowMaximizedChanged: vi.fn<(listener: (maximized: boolean) => void) => () => void>(),
};

beforeEach(() => {
  vi.clearAllMocks();
  native.studioCustomTitlebar.mockResolvedValue(true);
  native.windowIsMaximized.mockResolvedValue(false);
  native.windowMinimize.mockResolvedValue(undefined);
  native.windowToggleMaximize.mockResolvedValue(undefined);
  native.windowClose.mockResolvedValue(undefined);
  native.windowSetTheme.mockResolvedValue(undefined);
  native.onWindowMaximizedChanged.mockReturnValue(vi.fn());
});
vi.mock('../platform/studio', async (importOriginal) => ({
  ...(await importOriginal<typeof Studio>()),
  studioWindowControls: () => native,
  studioCustomTitlebar: () => native.studioCustomTitlebar(),
}));

function mount() {
  return render(
    <SettingsProvider>
      <DesktopWindowFrame>
        <main>Workspace</main>
      </DesktopWindowFrame>
    </SettingsProvider>,
  );
}

it('keeps browser and other desktop platforms free of custom controls', async () => {
  native.studioCustomTitlebar.mockResolvedValue(false);
  mount();
  await waitFor(() => {
    expect(native.studioCustomTitlebar).toHaveBeenCalled();
  });
  expect(screen.getByRole('main')).toHaveTextContent('Workspace');
  expect(screen.queryByRole('banner')).not.toBeInTheDocument();
  expect(native.onWindowMaximizedChanged).not.toHaveBeenCalled();
});

it('minimizes, maximizes, restores and closes through the native window', async () => {
  const user = userEvent.setup();
  mount();
  await user.click(await screen.findByRole('button', { name: 'Minimize' }));
  expect(native.windowMinimize).toHaveBeenCalledOnce();
  native.windowIsMaximized.mockResolvedValue(true);
  await user.click(screen.getByRole('button', { name: 'Maximize' }));
  expect(native.windowToggleMaximize).toHaveBeenCalledOnce();
  await screen.findByRole('button', { name: 'Restore window' });
  native.windowIsMaximized.mockResolvedValue(false);
  await user.click(screen.getByRole('button', { name: 'Restore window' }));
  await screen.findByRole('button', { name: 'Maximize' });
  await user.click(screen.getByRole('button', { name: 'Close window' }));
  expect(native.windowClose).toHaveBeenCalledOnce();
});

it('does not restart the workspace when native window detection completes', async () => {
  let resolve: (value: boolean) => void = () => {};
  native.studioCustomTitlebar.mockImplementation(
    () =>
      new Promise((done) => {
        resolve = done;
      }),
  );
  const started = vi.fn();
  function Workspace() {
    useEffect(started, []);
    return <main>Workspace</main>;
  }
  render(
    <SettingsProvider>
      <DesktopWindowFrame>
        <Workspace />
      </DesktopWindowFrame>
    </SettingsProvider>,
  );
  expect(started).toHaveBeenCalledOnce();
  await act(() => {
    resolve(true);
    return Promise.resolve();
  });
  await screen.findByRole('button', { name: 'Minimize' });
  expect(started).toHaveBeenCalledOnce();
});

it('tracks maximize and focus changes and releases its listener', async () => {
  const unsubscribe = vi.fn();
  native.onWindowMaximizedChanged.mockReturnValue(unsubscribe);
  const view = mount();
  await waitFor(() => {
    expect(native.onWindowMaximizedChanged).toHaveBeenCalledOnce();
  });
  act(() => {
    itemAt(native.onWindowMaximizedChanged.mock.calls, 0)[0](true);
  });
  await screen.findByRole('button', { name: 'Restore window' });
  act(() => {
    window.dispatchEvent(new Event('blur'));
  });
  expect(view.container.querySelector('.desktop-window')).toHaveAttribute(
    'data-window-focused',
    'false',
  );
  view.unmount();
  expect(unsubscribe).toHaveBeenCalledOnce();
});

it('synchronizes the native window theme with the application preference', async () => {
  function Preference() {
    const { updateSettings } = useSettings();
    return (
      <button
        type="button"
        onClick={() => {
          updateSettings({ theme: 'dark' });
        }}
      >
        Dark theme
      </button>
    );
  }
  render(
    <SettingsProvider>
      <DesktopWindowFrame>
        <Preference />
      </DesktopWindowFrame>
    </SettingsProvider>,
  );
  await waitFor(() => {
    expect(native.windowSetTheme).toHaveBeenCalledWith('system');
  });
  await userEvent.click(screen.getByRole('button', { name: 'Dark theme' }));
  await waitFor(() => {
    expect(native.windowSetTheme).toHaveBeenLastCalledWith('dark');
  });
});

it('skips subscribing when desktop detection finishes after unmount', async () => {
  let resolve: (enabled: boolean) => void = () => {};
  native.studioCustomTitlebar.mockImplementation(
    () =>
      new Promise((done) => {
        resolve = done;
      }),
  );
  const view = mount();
  view.unmount();
  await act(() => {
    resolve(true);
    return Promise.resolve();
  });
  expect(native.onWindowMaximizedChanged).not.toHaveBeenCalled();
});
