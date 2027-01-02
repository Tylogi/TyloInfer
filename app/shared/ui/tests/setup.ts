import { afterEach } from 'vitest';

if (typeof document !== 'undefined') {
  const [{ cleanup }, { Dialog }, { Tooltip }, { setSharedPresentationTestDefault }] =
    await Promise.all([
      import('@testing-library/react'),
      import('../primitives/Dialog'),
      import('../primitives/Tooltip'),
      import('../primitives/presentation'),
      import('@testing-library/jest-dom/vitest'),
    ]);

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
}
