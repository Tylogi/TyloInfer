import { isRecord } from '@contracts/api/protocol';
import { loadContextDefaults } from '@contracts/rules/load-context';
import { getApiBaseUrl } from '../../api/client';

import type { LoadContextDefaults } from '@contracts/rules/load-context';
export type { LoadContextDefaults } from '@contracts/rules/load-context';

function key(model?: string) {
  return `tyloinfer.studio.load-context.v1:${getApiBaseUrl() || window.location.origin}${model ? `:model:${model}` : ''}`;
}

export function readLoadContext(model?: string, legacyName?: string): LoadContextDefaults {
  return readStoredLoadContext(model, legacyName) ?? loadContextDefaults(null);
}

export function readStoredLoadContext(model?: string, legacyName?: string) {
  try {
    const raw =
      localStorage.getItem(key(model)) ??
      (legacyName ? localStorage.getItem(key(legacyName)) : null);
    if (!raw) return;
    const value: unknown = JSON.parse(raw);
    if (isRecord(value)) return loadContextDefaults(value);
  } catch {
    return undefined;
  }
}

export function saveLoadContext(value: LoadContextDefaults, model?: string) {
  try {
    localStorage.setItem(key(model), JSON.stringify(value));
  } catch {
    /* The current page remains usable without storage. */
  }
}
