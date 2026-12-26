import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
for (const language of ['zh-CN', 'en'] as const) {
  const zh = language === 'zh-CN';
  test(`RAM and SSD budgets are editable independently and fit the cache panel (${language})`, async ({
    page,
  }, testInfo) => {
    const state = await mockStudioServer(page, { language });
    await page.goto('/runtime');
    await page.getByRole('tab', { name: zh ? '缓存' : 'Cache', exact: true }).click();
    const panel = page.getByRole('tabpanel');
    const ram = panel.getByRole('combobox', { name: /RAM/ });
    const disk = panel.getByRole('combobox', { name: /SSD/ });
    await ram.selectOption({ index: 1 });
    await expect(panel.getByRole('spinbutton')).toHaveCount(1);
    await panel.getByRole('spinbutton').fill('2');
    await disk.selectOption({ index: 1 });
    await expect(panel.getByRole('spinbutton')).toHaveCount(2);
    await panel.getByRole('spinbutton').last().fill('8');
    await expect(panel.getByRole('spinbutton').first()).toHaveValue('2');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
    await page.screenshot({ path: testInfo.outputPath('cache-budgets.png'), fullPage: true });
    await panel.getByRole('button', { name: zh ? '应用' : 'Apply', exact: true }).click();
    await expect
      .poll(() => state.writes.find((w) => w.path === '/api/server/policy')?.body)
      .toMatchObject({ prefixRamBytes: 2 * 2 ** 30, prefixDiskBytes: 8 * 2 ** 30 });
  });
}
