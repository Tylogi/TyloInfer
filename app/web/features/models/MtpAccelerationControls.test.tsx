import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { MtpAccelerationControls } from '@shared/features/models/MtpAccelerationControls';
import type { ModelArtifact } from '@shared/types/api';

const model = {
  id: 'model',
  name: 'Flash-Next',
  architecture: 'qwen4_exp_text',
  format: 'gguf',
  shard_count: 1,
  total_bytes: 1024,
  tensor_count: 1,
  record_count: 1,
  dtypes: [],
  complete: true,
  loadable: true,
  modified_at: '',
} as ModelArtifact;
const props = {
  model,
  artifacts: [model],
  selection: { mtpId: null, draftId: null },
  backend: 'cuda',
  tr: (_zh: string, en: string) => en,
  onDownload: vi.fn(),
  onChange: vi.fn(),
};

it('defaults to built-in and offers a distinct no-head option without loading', () => {
  const change = vi.fn();
  render(<MtpAccelerationControls {...props} onChange={change} />);
  expect(screen.getByRole('combobox', { name: 'Draft head' })).toHaveValue('builtin');
  fireEvent.change(screen.getByRole('combobox', { name: 'Draft head' }), {
    target: { value: 'none' },
  });
  expect(change).toHaveBeenCalledExactlyOnceWith({ enabled: false, mtpId: null, draftId: null });
  expect(screen.queryByRole('button', { name: /load model/i })).toBeNull();
});

it('combines native and external heads in the same selector', () => {
  const head = { ...model, id: 'head', asset_kind: 'mtp' as const };
  const draft = {
    ...model,
    id: 'external',
    asset_kind: 'dflash2' as const,
    dflash2_target: 'Qwen3.8-Flash-Next',
  };
  const change = vi.fn();
  render(<MtpAccelerationControls {...props} artifacts={[model, head, draft]} onChange={change} />);
  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'mtp:head' } });
  expect(change).toHaveBeenLastCalledWith({ enabled: true, mtpId: 'head', draftId: null });
  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'draft:external' } });
  expect(change).toHaveBeenLastCalledWith({ enabled: true, mtpId: null, draftId: 'external' });
});

it('routes download clicks through the download queue action', async () => {
  const download = vi.fn().mockResolvedValue({ id: 'download' });
  render(<MtpAccelerationControls {...props} onDownload={download} />);
  fireEvent.click(screen.getByRole('button', { name: 'Download DFlash2' }));
  await waitFor(() => {
    expect(download).toHaveBeenCalledOnce();
  });
});

it('keeps the loaded model head fixed and allows pausing acceleration', async () => {
  const toggle = vi.fn().mockResolvedValue(true);
  render(
    <MtpAccelerationControls
      {...props}
      onToggle={toggle}
      instance={{
        id: 'loaded',
        model: model.name,
        state: 'ready',
        active_sessions: 0,
        queued_requests: 0,
        devices: [],
        mtp_available: true,
        mtp_enabled: true,
      }}
    />,
  );
  expect(screen.getByRole('combobox')).toBeDisabled();
  fireEvent.click(screen.getByRole('switch', { name: 'Enable MTP acceleration' }));
  await waitFor(() => {
    expect(toggle).toHaveBeenCalledWith(false);
  });
});

it('does not offer a second native predictor for a model with an embedded head', () => {
  const head = { ...model, id: 'head', name: 'External head', asset_kind: 'mtp' as const };
  render(
    <MtpAccelerationControls
      {...props}
      model={{ ...model, has_native_mtp: true }}
      artifacts={[model, head]}
    />,
  );
  expect(screen.queryByRole('option', { name: head.name })).toBeNull();
  expect(screen.getByRole('combobox')).toHaveValue('builtin');
});
