import { renderHook } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import type { NativeRuntimeStatus } from '../../../shared/api/resources/modelObjects';
import { DEFAULT_SETTINGS } from '../../settings/configuration';
import { useChatInference } from './useChatInference';

const context = vi.hoisted(() => ({
  runtime: {} as NativeRuntimeStatus,
  selectedModel: 'model', models: [{ id: 'model', state: 'loaded' }],
  capabilities: { mtp_available: true, model_capabilities: { features: { mtp: true } } }, realtime: null,
}));
const settings = { ...DEFAULT_SETTINGS };
vi.mock('../../../app/RuntimeProvider', () => ({ useRuntime: () => context }));
vi.mock('../../settings/SettingsProvider', () => ({ useSettings: () => ({ settings, updateSettings: vi.fn() }) }));

beforeEach(() => {
  Object.assign(settings, DEFAULT_SETTINGS);
  context.runtime = { sampling_defaults: { enable_mtp: true } };
  context.capabilities.mtp_available = true;
});

it('原生模型没有可用 MTP 时禁止请求，但保留用户偏好', () => {
  context.capabilities.mtp_available = false;
  const view = renderHook(() => useChatInference('text'));
  expect(view.result.current.mtpAvailable).toBe(false);
  expect(view.result.current.sampling.enable_mtp).toBe(false);
  expect(view.result.current.effectiveSettings.enableMtp).toBe(true);
  context.capabilities.mtp_available = true;
  view.rerender();
  expect(view.result.current.mtpAvailable).toBe(true);
  expect(view.result.current.sampling.enable_mtp).toBe(true);
});

it('原生模型支持 MTP 时仍遵守对话中的关闭偏好', () => {
  settings.inheritModelDefaults = false;
  settings.enableMtp = false;
  const view = renderHook(() => useChatInference('text'));
  expect(view.result.current.mtpAvailable).toBe(true);
  expect(view.result.current.sampling.enable_mtp).toBe(false);
});
