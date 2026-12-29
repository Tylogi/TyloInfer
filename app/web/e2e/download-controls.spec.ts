import { expect, test } from '@playwright/test';
import { mockRepository } from './catalogFixtures';
import { postData, mockStudioServer } from './mockServer';

test('checked prefix control retains its paint and state across focus and a failed poll', async ({
  page,
  context,
}) => {
  await mockStudioServer(page);
  let calls = 0;
  await page.route('**/api/downloads/directory', (route) => {
    calls += 1;
    return calls === 1
      ? route.fulfill({
          json: {
            directory: {
              path: '/downloads',
              evictPrefixCache: true,
              totalBytes: 2048 * 2 ** 30,
              freeBytes: 200 * 2 ** 30,
              availableBytes: 200 * 2 ** 30,
            },
          },
        })
      : route.fulfill({
          status: 503,
          json: {
            error: { code: 'unavailable', message: 'offline', retryable: true, details: {} },
          },
        });
  });
  await page.goto('/model-hub');
  const checkbox = page.locator('.download-prefix-reclaim input');
  await expect(checkbox).toBeChecked();
  const paint = await checkbox.evaluate((node) => {
    const style = getComputedStyle(node);
    return {
      appearance: style.appearance,
      background: style.backgroundColor,
      border: style.borderTopColor,
    };
  });
  expect(paint.appearance).toBe('none');
  expect(paint.background).toBe(paint.border);
  expect(paint.background).not.toBe('rgba(0, 0, 0, 0)');
  const other = await context.newPage();
  await other.bringToFront();
  await page.bringToFront();
  await expect.poll(() => calls).toBeGreaterThan(1);
  await expect(checkbox).toBeChecked();
  expect(await checkbox.evaluate((node) => getComputedStyle(node).backgroundColor)).toBe(
    paint.background,
  );
  await other.close();
});

test('switching the repository source keeps existing files out of the download queue', async ({
  page,
}) => {
  await mockStudioServer(page);
  await mockRepository(page, ['model-Q4_K_M.gguf']);
  const requests: unknown[] = [];
  await page.route('**/api/downloads', (route) => {
    if (route.request().method() !== 'POST') return route.fallback();
    requests.push(postData(route.request()).provider);
    return route.fulfill({
      status: 409,
      json: { error: { code: 'download_already_exists', message: 'already exists' } },
    });
  });
  await page.goto('/model-hub');
  await page
    .getByRole('combobox', { name: 'Download source' })
    .selectOption({ label: 'ModelScope' });
  await page.locator('.model-variant button').first().click();
  await expect.poll(() => requests).toEqual(['modelscope']);
  await expect(page.getByText(/already exist/i).first()).toBeVisible();
  await expect(page.locator('.download-circle-count')).toHaveCount(0);
});
