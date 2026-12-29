import '@testing-library/jest-dom/vitest';
import { cleanup } from '@testing-library/react';
import { afterEach } from 'vitest';

import { Dialog } from '../primitives/Dialog';
import { Tooltip } from '../primitives/Tooltip';
import { setSharedPresentationTestDefault } from '../primitives/presentation';

setSharedPresentationTestDefault({
  tr: (_zh, en) => en,
  Dialog,
  Tooltip,
  useJobStore: (selector) => selector({ jobs: [] }),
  readLoadContext: () => {
    throw new Error('Expected a model-specific load context fixture');
  },
});
afterEach(cleanup);
