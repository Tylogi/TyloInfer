import { loadContextDefaults } from '@contracts/rules/load-context';
import { getApiBaseUrl } from '../../shared/api/client';

import type { LoadContextDefaults } from '@contracts/rules/load-context';
export type { LoadContextDefaults } from '@contracts/rules/load-context';

function key(model?: string) {
  return `tyloinfer.studio.load-context.v1:${getApiBaseUrl() || window.location.origin}${model ? `:model:${model}` : ''}`;
}

export function readLoadContext(model?: string, legacyName?: string): LoadContextDefaults {
  try {
    return loadContextDefaults(
      JSON.parse(
        localStorage.getItem(key(model)) ??
          (legacyName ? localStorage.getItem(key(legacyName)) : null) ??
          '{}',
      ),
    );
  } catch {
    return loadContextDefaults(null);
  }
}

export function saveLoadContext(value: LoadContextDefaults, model?: string) {
  try {
    localStorage.setItem(key(model), JSON.stringify(value));
  } catch {
    /* The current page remains usable without storage. */
  }
}
