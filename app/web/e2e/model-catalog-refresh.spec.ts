import { expect, test } from '@playwright/test';
import { mockStudioServer, localModel } from './mockServer';

test('updates deleted and added checkpoints on explicit refresh without rescanning on focus', async ({
  page,
}) => {
  await mockStudioServer(page);
  const artifact = localModel('Local deletion fixture', 'local-deletion');
  let exists = true;
  const scans: URL[] = [];
  await page.route(/\/api\/models(?:\?.*)?$/, (route) => {
    const url = new URL(route.request().url());
    if (url.searchParams.get('refresh') === 'true') scans.push(url);
    return route.fulfill({ json: { models: exists ? [artifact] : [] } });
  });
  await page.goto('/models');
  const checkpoint = page
    .locator('.model-library-panel .model-row')
    .getByText(artifact.name, { exact: true });
  await expect(checkpoint).toBeVisible();
  exists = false;
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(checkpoint).toBeVisible();
  expect(scans).toHaveLength(0);
  const refresh = page.getByRole('button', { name: 'Refresh models' });
  await refresh.click();
  await expect(checkpoint).toHaveCount(0);
  exists = true;
  await refresh.click();
  await expect(checkpoint).toBeVisible();
  expect(scans).toHaveLength(2);
  expect(scans.every((url) => url.searchParams.get('components') === 'true')).toBe(true);
});
