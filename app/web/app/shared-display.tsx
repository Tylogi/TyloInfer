import { useMemo } from 'react';
import {
  type ChildrenProps,
  PresentationProvider,
  type SharedPresentation,
} from '@ui/primitives/presentation';
import { useSettings } from '../features/settings/SettingsProvider';
import { useJobStore } from '../stores/jobStore';
import { readLoadContext } from '../features/models/loadContextDefaults';
import { Dialog } from '@ui/primitives/Dialog';
import { Tooltip } from '@ui/primitives/Tooltip';

// Studio hands the shared display layer what it needs: the active translation,
// its own job store, the persisted load-context defaults and these controls.
export function SharedDisplay({ children }: ChildrenProps) {
  const { tr } = useSettings();
  const value = useMemo<SharedPresentation>(
    () => ({
      tr,
      useJobStore: (selector) => useJobStore(selector),
      readLoadContext,
      Dialog,
      Tooltip,
    }),
    [tr],
  );
  return <PresentationProvider value={value}>{children}</PresentationProvider>;
}
