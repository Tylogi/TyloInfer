import { expect, test } from '@playwright/test';
import { mockRepository } from './catalogFixtures';
import { mockStudioServer } from './mockServer';

for (const language of ['zh-CN', 'en'] as const) {
  test(`download storage and weight-budget explanation fit the page (${language})`, async ({
    page,
  }, testInfo) => {
    const state = await mockStudioServer(page, { language });
    await mockRepository(page, ['model-Q4_K_M.gguf']);
    await page.route('**/api/downloads/directory', (route) =>
      route.fulfill({
        json: {
          directory: {
            path: '/downloads/models',
            totalBytes: 2048 * 2 ** 30,
            freeBytes: 200 * 2 ** 30,
            availableBytes: 200 * 2 ** 30,
          },
        },
      }),
    );
    await page.goto('/model-hub');
    const disk = page.locator('.download-storage');
    await expect(disk).toContainText('200.0 / 2048.0 GiB');
    await expect(disk).toContainText('9.8%');
    await expect(disk.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '9.765625');
    expect(
      await disk
        .locator('.download-storage-summary > span:last-child')
        .evaluate((node) => getComputedStyle(node).fontFamily),
    ).not.toContain('MFQ Small Numerals');
    const directory = await page.locator('.download-directory-control').boundingBox();
    const storage = await disk.boundingBox();
    if (testInfo.project.name === 'desktop')
      expect(storage!.x).toBeGreaterThanOrEqual(directory!.x + directory!.width);
    const weight = page.locator('.model-variant .variant-memory-pressure').first();
    await expect(weight).toBeVisible();
    await expect(weight).not.toContainText('9.8%');
    await expect(page.locator('.detected-memory-pools')).toContainText('24 GiB');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
    expect(state.unexpected).toEqual([]);
  });
}
