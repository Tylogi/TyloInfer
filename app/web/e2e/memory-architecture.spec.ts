import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
import { device, memory } from './resourceFixtures';

for (const architecture of ['discrete', 'unified'] as const) {
  test(`physical ${architecture} memory controls allocation and hierarchy (${architecture})`, async ({
    page,
  }) => {
    const shared = architecture === 'unified';
    await mockStudioServer(page, { hardware: device(shared), runtime: memory });
    for (const path of ['/inference', '/resources']) {
      await page.goto(path);
      await expect(page.locator('.memory-tier')).toHaveCount(shared ? 5 : 8);
      await expect(page.locator('[data-storage="vram"]')).toHaveCount(shared ? 0 : 1);
      await expect(page.locator('[data-memory-group="SSD"] [data-tier]')).toHaveCount(3);
      await expect(page.locator('[data-tier="weights"]')).toContainText(/9 GiB|10 GiB/);
      await expect(page.locator('[data-tier="kv"]')).toContainText('2 GiB');
      await expect(page.locator('.memory-tier-track > span').first()).toBeVisible();
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
        true,
      );
    }
    await page.goto('/model-hub');
    await expect(page.locator('.detected-memory-pools')).toContainText('128 GiB');
    await expect(page.locator('.detected-memory-pool')).toHaveCount(shared ? 1 : 2);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  });
}
