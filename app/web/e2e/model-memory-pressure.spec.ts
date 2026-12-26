import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
import { device, weights } from './resourceFixtures';

for (const moe of [true, false]) {
  test(`local ${moe ? 'MoE' : 'dense PLE'} memory estimates exclude streamed PLE tables`, async ({
    page,
  }) => {
    const model = weights('Mixed model', 8, moe ? 16 : 0, 50);
    await mockStudioServer(page, { models: [model], hardware: device(false, 16, 32) });
    await page.goto('/models');
    const row = page.locator('.model-row');
    await expect(row).toContainText(moe ? '74 GiB' : '58 GiB');
    await expect(row).toContainText(moe ? '24 GiB' : '8 GiB');
    await expect(row.getByRole('progressbar')).toHaveCount(1);
    await expect(row.locator('.variant-memory-pressure')).toContainText('50.0%');
    await expect(row.getByRole('button', { name: 'Load', exact: true })).toBeEnabled();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  });
}
