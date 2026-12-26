import { expect, test } from '@playwright/test';
import { mockStudioServer, checkpoint } from './mockServer';
for (const language of ['zh-CN', 'en'] as const) {
  const zh = language === 'zh-CN';
  test(`service layout keeps the model, port, authentication and switches accessible (${language})`, async ({
    page,
  }, testInfo) => {
    const longName = 'Qwen3.8-Flash-Next-EWQ-MFQ-S4-L-MHC-NINT-LMHead8-MTP8';
    await mockStudioServer(page, { language, models: [{ ...checkpoint, name: longName }] });
    await page.goto('/runtime');
    const panel = page.getByRole('tabpanel');
    await expect(panel.getByText(longName, { exact: true })).toBeVisible();
    await expect(panel.getByRole('switch')).toHaveCount(3);
    await expect(panel.getByRole('combobox')).toHaveCount(2);
    for (const width of testInfo.project.name === 'mobile' ? [390] : [1440, 1024]) {
      await page.setViewportSize({ width, height: 900 });
      for (const control of await panel.locator('input, select, button').all()) {
        const rect = await control.boundingBox();
        expect(rect).toBeTruthy();
        expect(rect!.x).toBeGreaterThanOrEqual(0);
        expect(rect!.x + rect!.width).toBeLessThanOrEqual(width);
      }
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
        true,
      );
    }
    await panel.getByRole('button', { name: zh ? '别名映射' : 'Alias mapping' }).click();
    await expect(page.getByRole('dialog')).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog')).toHaveCount(0);
  });
}
