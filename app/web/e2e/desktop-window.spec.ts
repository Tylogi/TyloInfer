import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';

test('browser windows keep the original layout without desktop controls', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await mockStudioServer(page);
  await page.goto('/');
  await expect(page.locator('.app-shell')).toBeVisible();
  await expect(page.locator('.desktop-titlebar')).toHaveCount(0);
  await expect(page.locator('.app-shell')).toHaveCSS('height', '900px');
});
