import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './app/web/e2e',
  outputDir: './app/web/artifacts/playwright',
  fullyParallel: false,
  workers: 1,
  timeout: 30_000,
  expect: { timeout: 10_000 },
  reporter: 'list',
  use: {
    baseURL: 'http://127.0.0.1:5187',
    locale: 'en-US',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [
    { name: 'desktop', use: { browserName: 'chromium', viewport: { width: 1440, height: 1000 } } },
    {
      name: 'mobile',
      use: {
        browserName: 'chromium',
        viewport: { width: 390, height: 844 },
        isMobile: true,
        hasTouch: true,
      },
    },
  ],
  webServer: [
    {
      command: 'pnpm run preview:studio --host 127.0.0.1 --port 5187 --strictPort',
      url: 'http://127.0.0.1:5187',
      reuseExistingServer: false,
      timeout: 60_000,
    },
    {
      command: 'node app/server/tests/fixtures/studio.ts',
      url: 'http://127.0.0.1:5188/health',
      reuseExistingServer: false,
      gracefulShutdown: { signal: 'SIGTERM', timeout: 5000 },
      env: {
        TYLOINFER_SMOKE_TOKEN: '',
        HF_ENDPOINT: 'http://127.0.0.1:1',
        MODELSCOPE_ENDPOINT: 'http://127.0.0.1:1',
      },
    },
  ],
});
