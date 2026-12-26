import type {
  ChildrenProps,
  SharedJobState,
  SharedPresentation,
  Translate,
} from '@shared/presentation';
import { useMemo } from 'react';
import { PresentationProvider } from '@shared/presentation';
import { Dialog, Switch, Tooltip } from './shared-primitives.tsx';
import { loadContext } from './model-presentation.ts';

const emptyJobs: SharedJobState['jobs'] = [];
const defaultContext = () => loadContext();

type SharedPresentersProps = ChildrenProps & {
  tr: Translate;
  jobs?: SharedJobState['jobs'];
  readLoadContext?: SharedPresentation['readLoadContext'];
};

export function SharedPresenters({
  tr,
  children,
  jobs = emptyJobs,
  readLoadContext = defaultContext,
}: SharedPresentersProps) {
  const value = useMemo<SharedPresentation>(
    () => ({
      tr,
      readLoadContext,
      useJobStore: (selector) => selector({ jobs }),
      primitives: { Dialog, Switch, Tooltip },
    }),
    [tr, jobs, readLoadContext],
  );
  return <PresentationProvider value={value}>{children}</PresentationProvider>;
}
