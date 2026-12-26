import { expect, test } from '@playwright/test';
import { mockStudioServer, checkpoint } from './mockServer';
test('overview shares statistics scope with the compact footer and keeps concurrency live', async ({
  page,
}) => {
  const state = await mockStudioServer(page, {
    models: [{ ...checkpoint, activeRequests: 1 }],
    runtime: {
      queued_requests: 2,
      activity: {
        requests: [
          {
            id: 'request-one',
            phase: 'prefilling',
            processed_tokens: 2048,
            generated_tokens: 0,
            prefill_tps: 2400,
            decode_tps: 0,
            elapsed_seconds: 1,
            updated_at: 1,
          },
        ],
      },
    },
  });
  let polls = 0;
  await page.route('**/api/metrics/summary?*', async (route) => {
    polls++;
    const historical = new URL(route.request().url()).searchParams.get('scope') === 'alltime';
    await route.fulfill({
      json: {
        sessionStartedAt: new Date(Date.now() - 125000).toISOString(),
        requests: historical ? 5 : 1,
        promptTokens: historical ? 20000 : 4096,
        completionTokens: historical ? 640 : 128,
        prefillTokens: 4096,
        prefillMs: historical ? 2048 : 1638.4,
        decodeTokens: 100,
        decodeMs: 1000,
        ttftMs: 1600,
      },
    });
  });
  await page.goto('/inference');
  const footer = page.locator('.overview-footer-grid');
  const summary = footer.locator('.overview-session-panel');
  await expect(footer.locator('.overview-endpoint-panel')).toBeVisible();
  await expect(summary.getByRole('heading', { name: 'Session' })).toBeVisible();
  await expect(summary.locator('.overview-session-stats')).toContainText('4,096');
  await expect(summary.getByTitle('Session uptime')).toHaveText(/2m [56]s/);
  await expect(summary.locator('.overview-session-status')).toContainText('1 active');
  await expect(page.locator('.throughput-prefill-value')).toContainText('2,400');
  await expect(page.locator('.metric-tile').filter({ hasText: 'Concurrency' })).toContainText('1');
  await expect(page.locator('.metric-tile').filter({ hasText: 'Concurrency' })).toContainText(
    '2 queued',
  );
  await expect(page.locator('.serving-request')).toContainText('2,048 tokens');
  await expect(page.locator('.serving-request')).toContainText('2,400 tok/s');
  await expect(page.getByText('Processed tokens / total prefill time')).toHaveCount(0);
  await expect(page.getByText('Generated tokens / total decode time')).toHaveCount(0);
  await expect.poll(() => polls).toBeGreaterThan(1);
  await page.getByRole('button', { name: 'All time', exact: true }).click();
  await expect(summary.getByRole('heading', { name: 'All time' })).toBeVisible();
  await expect(summary.locator('.overview-session-stats')).toContainText('20,000');
  await expect(page.locator('.throughput-prefill-value')).toContainText('2,400');
  await expect(page.locator('.metric-tile').filter({ hasText: 'Concurrency' })).toContainText('1');
  expect(state.unexpected).toEqual([]);
});
