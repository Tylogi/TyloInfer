import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
for (const language of ['zh-CN', 'en'] as const) {
  test(`service and download numeric controls keep the system font and fit their panels (${language})`, async ({
    page,
  }) => {
    await mockStudioServer(page, { language });
    for (const [path, selector] of [
      ['/runtime', 'input[type="number"]'],
      ['/model-hub', '.download-concurrency select'],
      ['/models', '.model-library-summary strong'],
      ['/resources', '.resource-monitor-metric strong'],
    ] as const) {
      await page.goto(path);
      const numeric = page.locator(selector).first();
      await expect(numeric).toBeVisible();
      const style = await numeric.evaluate((element) => ({
        font: getComputedStyle(element).fontFamily,
        size: parseFloat(getComputedStyle(element).fontSize),
        fits: element.scrollWidth <= element.clientWidth + 1,
      }));
      expect(style.font).not.toContain('MFQ Small Numerals');
      expect(style.size).toBeGreaterThanOrEqual(10);
      expect(style.fits).toBe(true);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
        true,
      );
    }
  });
}
