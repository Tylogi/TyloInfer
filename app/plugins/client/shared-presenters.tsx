import type {
  ChildrenProps,
  SharedJobState,
  SharedPresentation,
  Translate,
} from '@ui/primitives/presentation';
import { useMemo } from 'react';
import { PresentationProvider } from '@ui/primitives/presentation';
import { EmbeddedDialog, InlineTooltip } from '@ui/primitives/embedded';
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
      Dialog: EmbeddedDialog,
      Tooltip: InlineTooltip,
    }),
    [tr, jobs, readLoadContext],
  );
  return <PresentationProvider value={value}>{children}</PresentationProvider>;
}
