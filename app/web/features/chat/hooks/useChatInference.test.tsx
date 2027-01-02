import { renderHook } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import type { RuntimeStatus } from '@contracts/api';
import { DEFAULT_SETTINGS } from '../../settings/configuration';
import { useChatInference } from './useChatInference';

const context = vi.hoisted(() => {
  const runtime: RuntimeStatus = {};
  return {
    runtime,
    instances: [{ model: 'model', state: 'ready', mtp_supported: true, mtp_available: true }],
    selectedModel: 'model',
    models: [],
    capabilities: null,
    realtime: null,
  };
});
const settings = { ...DEFAULT_SETTINGS };
vi.mock('../../../app/RuntimeProvider', () => ({ useRuntime: () => context }));
vi.mock('../../settings/SettingsProvider', () => ({
  useSettings: () => ({ settings, updateSettings: vi.fn() }),
}));

beforeEach(() => {
  Object.assign(settings, DEFAULT_SETTINGS);
  context.runtime = { mtp_service_enabled: true, sampling_defaults: { enable_mtp: true } };
});

it('disables chat MTP when the service forbids it without overwriting the chat preference', () => {
  context.runtime.mtp_service_enabled = false;
  const view = renderHook(() => useChatInference('text'));
  expect(view.result.current.mtpServiceEnabled).toBe(false);
  expect(view.result.current.mtpAvailable).toBe(false);
  expect(view.result.current.options.enableMtp).toBe(false);
  expect(view.result.current.effectiveSettings.enableMtp).toBe(true);
  context.runtime.mtp_service_enabled = true;
  view.rerender();
  expect(view.result.current.mtpAvailable).toBe(true);
  expect(view.result.current.options.enableMtp).toBe(true);
});

it('still honors a disabled per-chat preference when the service permits MTP', () => {
  settings.inheritModelDefaults = false;
  settings.enableMtp = false;
  const view = renderHook(() => useChatInference('text'));
  expect(view.result.current.mtpAvailable).toBe(true);
  expect(view.result.current.options.enableMtp).toBe(false);
});

it('never forwards an unavailable or hidden effort after switching models', () => {
  settings.inheritModelDefaults = false;
  settings.reasoningEffort = 'max';
  context.runtime = {
    model: 'model',
    thinking: { levels: ['high', 'max'], default_level: 'high' },
  };
  const view = renderHook(() => useChatInference('text'));
  expect(view.result.current.options.reasoningEffort).toBe('max');
  context.runtime = { ...context.runtime, model: 'previous' };
  view.rerender();
  expect(view.result.current.options.reasoningEffort).toBeUndefined();
  context.runtime = {
    model: 'model',
    thinking: { levels: ['medium', 'high'], default_level: 'medium' },
  };
  view.rerender();
  expect(view.result.current.options.reasoningEffort).toBe('medium');
  expect(settings.reasoningEffort).toBe('max');
  settings.reasoningEffort = 'medium';
  view.rerender();
  expect(view.result.current.options.reasoningEffort).toBe('medium');
});

it('forces thinking off for voice requests', () => {
  settings.inheritModelDefaults = false;
  settings.reasoningEffort = 'on';
  context.runtime = {
    model: 'model',
    thinking: { levels: ['none', 'on'], default_level: 'on' },
  };
  const view = renderHook(() => useChatInference('voice'));
  expect(view.result.current.options.reasoningEffort).toBe('none');
});

it('builds native generation options without a sampling translation', () => {
  settings.inheritModelDefaults = false;
  settings.systemPrompt = '  Be concise.  ';
  settings.excludeReasoning = true;
  settings.seed = 7;
  const view = renderHook(() => useChatInference('text'));
  expect(view.result.current.options).toMatchObject({
    maxTokens: settings.maxTokens,
    topP: settings.topP,
    seed: 7,
    systemPrompt: 'Be concise.',
    includeReasoningHistory: false,
    tools: [],
    toolChoice: 'none',
  });
});
