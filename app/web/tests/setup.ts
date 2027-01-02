import { afterEach } from 'vitest';

if (typeof document !== 'undefined') {
  const [{ cleanup }, { installStudioSharedPresentation }] = await Promise.all([
    import('@testing-library/react'),
    import('./shared-presentation'),
    import('@testing-library/jest-dom/vitest'),
  ]);

  // Tests that mock SettingsProvider get English labels by default; a test that
  // checks Chinese copy installs its own presentation next to its mock.
  installStudioSharedPresentation((_chinese, english) => english);

  afterEach(() => {
    cleanup();
    localStorage.clear();
    sessionStorage.clear();
  });
}
