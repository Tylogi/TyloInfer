import { itemAt } from './itemAt.ts';
import type { JobState } from '../stores/jobStore';

import { act, render, renderHook, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { useRuntime } from '../app/RuntimeProvider';
import { useSettings } from '../features/settings/SettingsProvider';
import { DEFAULT_SETTINGS } from '../features/settings/configuration';
import { useChat } from '../features/chat/ChatProvider';
import { useChatInference } from '../features/chat/hooks/useChatInference';
import { ChatToolbar } from '../features/chat/components/ChatToolbar';
import { useConversationSelector } from '../features/chat/state/conversationStore';
import { DOCUMENT_ACCEPT } from '../features/chat/attachments';
import type { Message, RuntimeCapabilities, RuntimeInstance } from '@contracts/api';
import type { GenerationSettings } from '../features/settings/configuration';
import type { PendingAttachment } from '../features/chat/attachments';

vi.mock('../app/RuntimeProvider', () => ({ useRuntime: vi.fn() }));
vi.mock('../features/settings/SettingsProvider', () => ({ useSettings: vi.fn() }));
vi.mock('../features/chat/ChatProvider', () => ({ useChat: vi.fn() }));
vi.mock('../features/chat/state/conversationStore', () => ({ useConversationSelector: vi.fn() }));
vi.mock('../features/voice/voiceLevelStore', () => ({ useVoiceLevel: () => 0 }));
vi.mock('../stores/jobStore', () => ({
  useJobStore: (selector: (state: Pick<JobState, 'jobs'>) => unknown) => selector({ jobs: [] }),
}));

let runtime: ReturnType<typeof useRuntime>;
let settings: ReturnType<typeof useSettings>['settings'];
const updateSettings = vi.fn<(patch: Partial<GenerationSettings>) => void>();
const selectInteractionMode = vi.fn();

function capabilities(
  features: Partial<RuntimeCapabilities['model_capabilities']['features']> = {},
): RuntimeCapabilities {
  return {
    model: 'selected',
    model_type: 'test',
    vision_available: false,
    mtp_available: false,
    duplex_available: false,
    model_capabilities: {
      architecture_family: 'test',
      source: 'test',
      features: {
        text: true,
        image_input: false,
        video_input: false,
        audio_input: false,
        audio_output: false,
        full_duplex: false,
        mtp: false,
        ...features,
      },
    },
  };
}

function instance(overrides: Partial<RuntimeInstance> = {}): RuntimeInstance {
  return {
    id: 'selected-instance',
    model: 'selected',
    state: 'ready',
    devices: [],
    active_sessions: 0,
    queued_requests: 0,
    ...overrides,
  };
}

function ToolbarHarness() {
  const inference = useChatInference('text');
  vi.mocked(useChat).mockReturnValue({
    inference,
    conversation: { conversationReady: true },
    voice: { voiceState: 'idle' },
    busy: false,
    selectInteractionMode,
    toggleVoice: vi.fn(),
  } as unknown as ReturnType<typeof useChat>);
  return <ChatToolbar />;
}

beforeEach(() => {
  vi.clearAllMocks();
  settings = { ...DEFAULT_SETTINGS, inheritModelDefaults: false };
  runtime = {
    runtime: { instance_id: 'selected-instance' },
    realtime: null,
    selectedModel: 'selected',
    instances: [],
    models: [],
    capabilities: capabilities(),
  } as unknown as ReturnType<typeof useRuntime>;
  vi.mocked(useRuntime).mockImplementation(() => runtime);
  updateSettings.mockImplementation((patch) => {
    settings = { ...settings, ...patch };
  });
  vi.mocked(useSettings).mockImplementation(() => ({
    settings,
    updateSettings,
    english: true,
    tr: (_zh: string, en: string) => en,
    replaceSettings: vi.fn(),
    contextSize: 32768,
    setContextSize: vi.fn(),
    persistenceError: false,
  }));
  vi.mocked(useConversationSelector).mockImplementation((selector) =>
    selector({
      activeId: 'session',
      sessions: [{ id: 'session', mode: 'text' }],
    } as never),
  );
});

describe('useChatInference', () => {
  it('思考能力随运行时变化，并只发送 reasoning_effort', () => {
    const { result, rerender } = renderHook(() => useChatInference('text'));
    expect(result.current.reasoningValues).toEqual([]);
    expect(result.current.sampling.reasoning_effort).toBeNull();
    runtime.runtime = { thinking: { levels: ['none', 'on'], default_level: 'on' } };
    rerender();
    expect(result.current.reasoningValues).toEqual(['none', 'on']);
    expect(result.current.sampling.reasoning_effort).toBe('on');
    settings = { ...settings, reasoningEffort: 'none' };
    rerender();
    expect(result.current.sampling.reasoning_effort).toBe('none');
  });

  it('返回 reasoning 档位并将所选档位或模型默认值写入采样参数', () => {
    runtime.runtime = {
      thinking: { levels: ['low', 'high'], default_level: 'low' },
    };
    settings = { ...settings, reasoningEffort: 'high' };
    const { result, rerender } = renderHook(() => useChatInference('text'));
    expect(result.current.reasoningValues).toEqual(['low', 'high']);
    expect(result.current.sampling.reasoning_effort).toBe('high');
    settings = { ...settings, reasoningEffort: '' };
    runtime.runtime = {};
    rerender();
    expect(result.current.reasoningValues).toEqual([]);
    expect(result.current.sampling.reasoning_effort).toBeNull();
  });

  it.each([
    [true, true, true, true],
    [false, true, true, false],
    [true, false, true, false],
    [true, true, false, false],
  ])(
    '选中实例 MTP supported=%s available=%s enabled=%s 时请求为 %s',
    (supported, available, enabled, expected) => {
      runtime.capabilities = { ...capabilities({ mtp: !supported }), mtp_available: !available };
      runtime.instances = [
        instance({ model: 'other', mtp_supported: true, mtp_available: true }),
        instance({ state: 'failed', mtp_supported: true, mtp_available: true }),
        instance({ mtp_supported: supported, mtp_available: available }),
      ];
      settings = { ...settings, enableMtp: enabled };
      const { result } = renderHook(() => useChatInference('text'));
      expect(result.current.mtpSupported).toBe(supported);
      expect(result.current.mtpAvailable).toBe(available);
      expect(result.current.sampling.enable_mtp).toBe(expected);
    },
  );

  it('MTP 字段缺失时回退到选中模型能力，切换后不借用其他模型能力', () => {
    runtime.instances = [instance()];
    runtime.capabilities = { ...capabilities({ mtp: true }), mtp_available: true };
    const { result, rerender } = renderHook(() => useChatInference('text'));
    expect(result.current.sampling.enable_mtp).toBe(true);
    runtime.selectedModel = 'other';
    rerender();
    expect(result.current.mtpSupported).toBe(false);
    expect(result.current.mtpAvailable).toBe(false);
    expect(result.current.sampling.enable_mtp).toBe(false);
  });

  it.each([
    [true, true, true, true, ['image/*', 'video/*', 'audio/*']],
    [true, false, false, true, ['image/*']],
    [false, true, false, true, ['video/*']],
    [true, true, true, false, ['audio/*']],
    [false, false, false, true, []],
  ] as const)(
    '附件过滤 image=%s video=%s audio=%s visionEnabled=%s',
    (image, video, audio, enabled, media) => {
      runtime.capabilities = capabilities({
        image_input: image,
        video_input: video,
        audio_input: audio,
      });
      settings = { ...settings, enableVision: enabled };
      const { result } = renderHook(() => useChatInference('text'));
      expect(result.current.attachmentAccept.split(',')).toEqual([
        ...media,
        ...DOCUMENT_ACCEPT.split(','),
      ]);
    },
  );

  it('更新推理设置保留有效参数并退出模型默认值继承', () => {
    settings = { ...settings, inheritModelDefaults: true };
    runtime.runtime = { sampling_defaults: { temperature: 0.25 } };
    const { result } = renderHook(() => useChatInference('text'));
    act(() => {
      result.current.updateGlobalInference({ enableVision: false });
    });
    expect(updateSettings).toHaveBeenCalledWith(
      expect.objectContaining({
        temperature: 0.25,
        enableVision: false,
        inheritModelDefaults: false,
        preset: 'custom',
      }),
    );
  });

  it('上传前按历史与待发附件校验视频组合能力', () => {
    runtime.capabilities = capabilities({ image_input: true, video_input: true });
    const history: Message[] = [
      {
        id: 'old',
        role: 'user',
        parent_id: null,
        created_at: '',
        parts: [
          { type: 'video', media: { id: 'a', sha256: 'a', mime_type: 'video/mp4', byte_size: 1 } },
        ],
      },
    ];
    const pending: PendingAttachment[] = [
      {
        id: 'new',
        kind: 'video',
        file: new File([], 'new.mp4', { type: 'video/mp4' }),
        previewUrl: '',
      },
    ];
    const { result, rerender } = renderHook(() => useChatInference('text'));
    expect(result.current.mediaCombinationError(history, pending)).toContain('one video');
    runtime.capabilities = capabilities({
      image_input: true,
      video_input: true,
      interleaved_vision: true,
    });
    rerender();
    expect(result.current.mediaCombinationError(history, pending)).toBeUndefined();
    runtime.selectedModel = 'unloaded';
    rerender();
    expect(result.current.attachmentAccept).not.toContain('video/*');
    itemAt(history, 0).parts.push({
      type: 'generated_audio',
      channels: 1,
      sample_rate_hz: 16000,
      media: { id: 'b', sha256: 'b', mime_type: 'audio/wav', byte_size: 1 },
    });
    expect(result.current.mediaCombinationError(history, pending)).toContain('text or images');
  });
});

describe('ChatToolbar', () => {
  it('无音频能力时不显示交互模式', () => {
    render(<ToolbarHarness />);
    expect(screen.queryByRole('combobox', { name: 'Interaction mode' })).not.toBeInTheDocument();
  });

  it('有 audio 无 duplex 时禁用 full_duplex，选择 voice 更新模式', async () => {
    runtime.capabilities = capabilities({ audio_input: true });
    const user = userEvent.setup();
    render(<ToolbarHarness />);
    expect(screen.getByRole('option', { name: 'Full duplex' })).toBeDisabled();
    expect(screen.getByRole('option', { name: 'Voice' })).toBeEnabled();
    await user.selectOptions(screen.getByRole('combobox', { name: 'Interaction mode' }), 'voice');
    expect(selectInteractionMode).toHaveBeenCalledWith('voice');
  });

  it('点击视觉和 MTP 更新设置并反映开关状态', async () => {
    runtime.capabilities = capabilities({ image_input: true });
    runtime.instances = [instance({ mtp_supported: true, mtp_available: true })];
    const user = userEvent.setup();
    const view = render(<ToolbarHarness />);
    for (const [name, key] of [
      ['Vision input', 'enableVision'],
      ['MTP', 'enableMtp'],
    ] as const) {
      expect(screen.getByRole('button', { name })).toHaveAttribute('aria-pressed', 'true');
      await user.click(screen.getByRole('button', { name }));
      expect(updateSettings).toHaveBeenLastCalledWith(expect.objectContaining({ [key]: false }));
      view.rerender(<ToolbarHarness />);
      expect(screen.getByRole('button', { name })).toHaveAttribute('aria-pressed', 'false');
      await user.click(screen.getByRole('button', { name }));
      expect(updateSettings).toHaveBeenLastCalledWith(expect.objectContaining({ [key]: true }));
      view.rerender(<ToolbarHarness />);
      expect(screen.getByRole('button', { name })).toHaveAttribute('aria-pressed', 'true');
    }
  });

  it('MTP 缺少可用权重时禁用按钮且点击不更新设置', async () => {
    runtime.instances = [instance({ mtp_supported: true, mtp_available: false })];
    const user = userEvent.setup();
    render(<ToolbarHarness />);
    expect(screen.getByRole('button', { name: 'MTP' })).toBeDisabled();
    await user.click(screen.getByRole('button', { name: 'MTP' }));
    expect(updateSettings).not.toHaveBeenCalled();
  });

  it('keeps an independent effort scale and falls back to the model default', () => {
    runtime.runtime = {
      thinking: { levels: ['none', 'high'], default_level: 'none' },
    };
    settings = { ...settings, reasoningEffort: 'max' };
    const view = render(<ToolbarHarness />);
    const select = screen.getByRole('combobox', { name: 'Reasoning effort' });
    const control = select.closest('.composer-reasoning-control');
    expect(control).toHaveTextContent('Thinking');
    expect(control).not.toHaveAttribute('data-active');
    expect(select).toHaveValue('none');
    expect(screen.getByRole('option', { name: 'Off' })).toHaveValue('none');
    expect(screen.getByRole('option', { name: 'High' })).toHaveValue('high');
    settings = { ...settings, reasoningEffort: 'high' };
    view.rerender(<ToolbarHarness />);
    expect(select).toHaveValue('high');
    expect(control).toHaveAttribute('data-active', 'true');
  });

  it.each([
    { levels: [], visible: false },
    { levels: ['none', 'on'], visible: false },
    { levels: ['low', 'high'], visible: true },
  ])('reasoning levels=$levels 时档位下拉可见=$visible', ({ levels, visible }) => {
    runtime.runtime = {
      thinking: { levels, default_level: levels[0] ?? '' },
    };
    render(<ToolbarHarness />);
    const select = screen.queryByRole('combobox', { name: 'Reasoning effort' });
    const toggle = screen.queryByRole('button', { name: 'Thinking' });
    if (levels.includes('on')) expect(toggle).toHaveAttribute('aria-pressed', 'false');
    else expect(toggle).not.toBeInTheDocument();
    if (visible) expect(select).toBeInTheDocument();
    else expect(select).not.toBeInTheDocument();
  });

  it('选择 reasoning 档位更新设置', async () => {
    runtime.runtime = {
      thinking: { levels: ['low', 'high'], default_level: 'low' },
    };
    const user = userEvent.setup();
    const view = render(<ToolbarHarness />);
    await user.selectOptions(screen.getByRole('combobox', { name: 'Reasoning effort' }), 'high');
    expect(updateSettings).toHaveBeenLastCalledWith(
      expect.objectContaining({ reasoningEffort: 'high' }),
    );
    view.rerender(<ToolbarHarness />);
    expect(screen.getByRole('combobox', { name: 'Reasoning effort' })).toHaveValue('high');
  });

  it('开关型思考模型直接切换 none 与 on', async () => {
    runtime.runtime = { thinking: { levels: ['none', 'on'], default_level: 'on' } };
    const user = userEvent.setup();
    render(<ToolbarHarness />);
    const button = screen.getByRole('button', { name: 'Thinking' });
    expect(button).toHaveAttribute('aria-pressed', 'true');
    await user.click(button);
    expect(updateSettings).toHaveBeenLastCalledWith(
      expect.objectContaining({ reasoningEffort: 'none' }),
    );
  });
});
