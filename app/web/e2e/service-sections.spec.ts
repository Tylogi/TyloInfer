import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
for (const language of ['zh-CN', 'en'] as const) {
  const zh = language === 'zh-CN';
  test(`service separates connection, inference and persistent cache settings (${language})`, async ({
    page,
  }, testInfo) => {
    const state = await mockStudioServer(page, { language });
    await page.goto('/runtime');
    const panel = page.getByRole('tabpanel');
    await expect(
      panel.getByRole('switch', { name: zh ? '服务 MTP' : 'Service MTP' }),
    ).toBeChecked();
    await expect(panel.getByRole('spinbutton', { name: /OpenAI/ })).toBeEnabled();
    await expect(panel.getByRole('combobox', { name: /RAM/ })).toHaveCount(0);
    await page.getByRole('tab', { name: zh ? '缓存' : 'Cache', exact: true }).click();
    await expect(panel.getByRole('combobox', { name: /RAM/ })).toBeEnabled();
    await expect(panel.getByRole('checkbox', { name: /SSD/ })).toBeChecked();
    await expect(panel.getByRole('spinbutton', { name: /OpenAI/ })).toHaveCount(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
    await page.screenshot({
      path: testInfo.outputPath('service-cache-section.png'),
      animations: 'disabled',
      fullPage: true,
    });
    await page.getByRole('tab', { name: zh ? '常用' : 'General', exact: true }).click();
    await expect(panel.getByRole('spinbutton', { name: /OpenAI/ })).toHaveValue('8090');
    expect(state.requests.filter((request) => /^(POST|PUT|DELETE) /.test(request))).toEqual([]);
  });
}
