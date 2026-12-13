import React, { useMemo } from 'react';
import { PresentationProvider, useSharedDisplay } from '@shared/presentation';
import { Dialog, Switch, Tooltip } from './shared-primitives.tsx';
import { loadContext } from './model-presentation.ts';
const emptyJobs = [];
export function SharedPresenters({ tr, children, jobs = emptyJobs, readLoadContext = loadContext }) {
  const value = useMemo(() => ({ tr, readLoadContext, useJobStore: selector => selector({ jobs }), primitives: { Dialog, Switch, Tooltip } }), [tr, jobs, readLoadContext]);
  return <PresentationProvider value={value}>{children}</PresentationProvider>;
}
export function useSettings() { return { tr: useSharedDisplay().tr }; }
