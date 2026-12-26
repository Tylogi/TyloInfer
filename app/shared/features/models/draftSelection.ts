import type { ModelDraftSelection } from '@shared/types/catalog';
import type { LoadOptions } from '@shared/inference/models/types';

export function draftSelectionValue(selection: ModelDraftSelection): string {
  return selection.enabled === false
    ? 'none'
    : selection.draftId
      ? `draft:${selection.draftId}`
      : selection.mtpId
        ? `mtp:${selection.mtpId}`
        : 'builtin';
}

export function draftSelectionFromValue(value: string): ModelDraftSelection {
  return {
    enabled: value !== 'none',
    mtpId: value.startsWith('mtp:') ? value.slice(4) : null,
    draftId: value.startsWith('draft:') ? value.slice(6) : null,
  };
}

export function draftLoadOptions(selection: ModelDraftSelection): LoadOptions {
  const enabled = selection.enabled !== false;
  return {
    draftEnabled: enabled,
    loadNativeMtp: enabled && !selection.draftId,
    mtpModelId: enabled ? selection.mtpId : null,
    draftModelId: enabled ? selection.draftId : null,
  };
}
