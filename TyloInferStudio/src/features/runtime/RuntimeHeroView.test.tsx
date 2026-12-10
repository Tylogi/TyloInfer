import { render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { RuntimeHeroView } from './RuntimeHeroView';
import { adaptNativeInstance, projectNativeRuntime } from '../../shared/api/nativeRuntime';
import type { NativeRuntimeInstance } from '../../shared/api/nativeRuntime';

vi.mock('../settings/SettingsProvider', () => ({ useSettings: () => ({ tr: (zh: string) => zh }) }));
it('carries GGUF identity from the native instance into the shared overview', () => {
  const instance = adaptNativeInstance({ instance_id: 'instance', artifact_id: 'artifact', model: 'Model-Q4_K_XL',
    format: 'gguf', backend: 'cuda', state: 'loaded', context_size: 262144, active_requests: 0,
    policy: { pin: false, idle_ttl_seconds: null }, metrics: {}, session_metrics: {} } as NativeRuntimeInstance);
  const { runtime } = projectNativeRuntime([instance], instance.model, 'cuda');
  render(<RuntimeHeroView runtime={runtime} modelHero={{ name: instance.model, state: 'ready' }}
    modelHeroStatus="Ready" onModels={() => {}} tr={(zh) => zh} />);
  expect(screen.getByText('GGUF · 262,144 上下文')).toBeInTheDocument();
  expect(screen.queryByText(/TQ/)).not.toBeInTheDocument();
});
