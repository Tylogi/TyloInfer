import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { runInNewContext } from 'node:vm';
import * as React from 'react';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';

interface Store {
  subscribe: (listener: () => void) => () => void;
  getSnapshot: () => unknown;
}
interface Slot {
  name: string;
  key?: string;
  priority?: number;
  inject?: () => { hooks: Record<string, Store> };
}
interface Definition {
  id: string;
  factory(load: (name: string) => unknown): {
    inject?: string[];
    apply(context: unknown): void;
  };
}

// DSH exposes each injected store as a selector hook on the registered component.
function bindings(slot: Slot) {
  const { hooks, ...props } = slot.inject!();
  const selectors = Object.entries(hooks).map(([name, store]) => {
    function useValue(select: (value: unknown) => unknown) {
      return select(React.useSyncExternalStore(store.subscribe, store.getSnapshot));
    }
    return ['use' + name[0]!.toUpperCase() + name.slice(1), useValue] as const;
  });
  return { ...props, ...Object.fromEntries(selectors) };
}

it('renders the packaged DSH brand, navigates from chat through inference and releases host effects', async () => {
  const artifact = await readFile(
    resolve(import.meta.dirname, '../../app/plugins/dist/dsh/lib/client.js'),
    'utf8',
  );
  const definitions: Definition[] = [];
  vi.stubGlobal('__ModuleLoader__', {
    load: (definition: Definition) => definitions.push(definition),
  });
  runInNewContext(artifact, {
    window,
    document,
    AbortController,
    AbortSignal,
    setTimeout,
    clearTimeout,
  });
  expect(definitions).toHaveLength(1);
  const definition = definitions[0]!;
  expect(definition.id).toBe('@tyloinfer/dsh-plugin');
  const style = 'style[data-tyloinfer-studio]';
  const icon = 'link[rel="icon"]';
  expect(document.querySelector(style)).toBeNull();
  expect(artifact).not.toMatch(/\b(?:fetch|createRoot|getApiToken|setApiBaseUrl)\s*\(|\/api\/v1\//);
  const load = vi.fn((name: string) => {
    expect(name).toBe('react');
    return React;
  });
  const plugin = definition.factory(load);
  expect(load).toHaveBeenCalledOnce();
  const slots = new Map<Slot, React.ComponentType<Record<string, unknown>>>();
  function slot(name: string) {
    for (const [options, Component] of slots)
      if (options.name === name) return { options, Component };
    throw new Error('Missing DSH slot ' + name);
  }
  const cleanups: Array<() => void> = [];
  function effect(start: () => void | (() => void)) {
    const stop = start();
    if (stop) cleanups.push(stop);
  }
  const selectPanel = vi.fn<(id: string | null) => void>();
  // Keep reads pending while the user changes pages.
  const call = vi.fn(() => new Promise<never>(() => {}));
  const releaseTheme = vi.fn();
  const openSettings = vi.fn();
  const catalog = vi.fn(() =>
    Promise.resolve({
      ok: true,
      value: {
        groups: [
          {
            id: 'tyloinfer-engine',
            name: 'TyloInfer',
            models: [{ id: 'local-model', name: 'Local Model' }],
          },
        ],
        failures: [],
      },
    }),
  );
  const settingsSnapshot = {
    status: 'ready',
    writable: true,
    revision: 1,
    value: { generation: {} },
  };
  const settingsForm = {
    subscribe: () => () => {},
    getSnapshot: () => settingsSnapshot,
    mutate: vi.fn(() => Promise.resolve(true)),
  };
  const theme = { preference: 'light' };
  const needsScroll = !('scrollTo' in HTMLElement.prototype);
  expect(plugin.inject).toContain('remote:models');
  expect(plugin.inject).not.toContain('remote.session');
  plugin.apply({
    effect,
    configForms: { get: () => settingsForm },
    connection: { rpc: { call } },
    layout: { selectPanel },
    modules: { manifest: { release: { version: '9.8.7-test' } } },
    locale: { register: () => {} },
    on: () => () => {},
    remote: { models: { catalog }, $on: () => () => {} },
    theme: { getTheme: () => theme, overrideTokens: () => releaseTheme },
    slots: {
      inject: (_name: string, register: () => () => void) => effect(register),
      register: (options: Slot, Component: React.ComponentType<Record<string, unknown>>) => {
        slots.set(options, Component);
        return () => slots.delete(options);
      },
    },
  });
  try {
    expect(call).not.toHaveBeenCalled();
    expect([...slots.keys()].map((s) => s.name).sort()).toEqual([
      'conversation.hero.brand.mark',
      'main',
      'settings.launcher',
      'settings.models.provider-card',
      'shell.overlay',
      'shell.overlay',
      'sidebar.brand.mark',
      'sidebar.brand.name',
    ]);
    const launcher = slot('settings.launcher');
    const main = slot('main');
    expect(main.options.key).toBe('tyloinfer.inference');
    expect(launcher.options.priority).toBe(-100);
    const providerCard = slot('settings.models.provider-card');
    expect(providerCard.options.key).toBe('tyloinfer-host');
    expect(document.body.classList.contains('tylo-studio-product')).toBe(true);
    const href = document.querySelector<HTMLLinkElement>(icon)?.href;
    expect(href).toMatch(/^data:image\/svg\+xml/);
    expect(document.querySelector(style)?.textContent).toContain(
      '.tylo-studio-inference .metric-grid',
    );

    const Mark = slot('sidebar.brand.mark').Component;
    const Name = slot('sidebar.brand.name').Component;
    const Hero = slot('conversation.hero.brand.mark').Component;
    const t = (key: string) => key;
    const { container } = render(
      <>
        <Mark size={24} />
        <Name />
        <Hero size={48} />
        <launcher.Component
          {...bindings(launcher.options)}
          t={t}
          wide
          openSettings={openSettings}
          usePanelInfo={(select: (info: { activePanelId: string | null }) => unknown) =>
            select({ activePanelId: selectPanel.mock.lastCall?.[0] ?? null })
          }
        />
      </>,
    );
    expect(screen.getByText('TyloInfer', { exact: true })).toBeTruthy();
    expect([...container.querySelectorAll('img')].map((img) => [img.src, img.width])).toEqual([
      [href, 24],
      [href, 48],
    ]);
    expect(screen.getByText('based on DSH 9.8.7-test')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'settings' }));
    expect(openSettings).toHaveBeenCalledOnce();
    const nav = within(screen.getByRole('navigation'));
    fireEvent.click(nav.getByRole('button', { name: 'models' }));
    expect(selectPanel).toHaveBeenCalledWith(main.options.key);

    if (needsScroll) {
      Object.defineProperty(HTMLElement.prototype, 'scrollTo', {
        configurable: true,
        value: vi.fn(),
      });
    }
    render(<main.Component {...bindings(main.options)} t={t} />);
    const panel = screen.getByRole('region', { name: 'engine' });
    expect(panel.getAttribute('data-inference-page')).toBe('models');
    expect(within(panel).getByRole('button', { name: 'Add model' })).toBeTruthy();
    for (const [name, content] of Object.entries({
      overview: 'Serving statistics',
      service: 'Inference controls',
      resources: 'Resource breakdown',
      downloads: 'Recommended models',
      analysis: 'Reading model metadata',
      logs: 'Service events',
    })) {
      const button = nav.getByRole('button', { name });
      fireEvent.click(button);
      expect(button.getAttribute('aria-current')).toBe('page');
      expect(panel.getAttribute('data-inference-page')).toBe(name);
      expect(panel.textContent).toContain(content);
      expect(selectPanel).toHaveBeenLastCalledWith(main.options.key);
    }
    fireEvent.click(within(panel).getByRole('button', { name: 'back' }));
    expect(selectPanel).toHaveBeenLastCalledWith(null);

    render(
      <providerCard.Component
        {...bindings(providerCard.options)}
        provider={{ provider: 'tyloinfer-engine' }}
        t={t}
      />,
    );
    await waitFor(() => {
      expect(catalog).toHaveBeenCalledOnce();
      expect(screen.getByRole('option', { name: 'Local Model' })).toBeTruthy();
    });
  } finally {
    cleanup();
    if (needsScroll) Reflect.deleteProperty(HTMLElement.prototype, 'scrollTo');
    for (const stop of cleanups.reverse()) stop();
  }
  expect(slots.size).toBe(0);
  expect(document.querySelector(style)).toBeNull();
  expect(document.querySelector(icon)).toBeNull();
  expect(document.body.classList.contains('tylo-studio-product')).toBe(false);
  expect(releaseTheme).toHaveBeenCalledOnce();
});
