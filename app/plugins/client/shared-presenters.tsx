import React, { useMemo } from 'react';
import { PresentationProvider, useSharedDisplay } from '@shared/presentation';
import { Dialog, Switch, Tooltip } from './shared-primitives.tsx';
export function SharedPresenters({ tr, children }) {
  const value = useMemo(() => ({ tr, primitives: { Dialog, Switch, Tooltip } }), [tr]);
  return <PresentationProvider value={value}>{children}</PresentationProvider>;
}
export function useSettings() { return { tr: useSharedDisplay().tr }; }
