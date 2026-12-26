import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
import { analysisModels, nativeAnalysis } from './catalogFixtures';
for (const language of ['zh-CN', 'en'] as const) {
  test(`analysis numeric data stays legible at both viewport sizes (${language})`, async ({
    page,
  }, testInfo) => {
    const state = await mockStudioServer(page, {
      language,
      models: analysisModels(),
      analysis: nativeAnalysis(),
    });
    await page.goto('/analysis');
    const fact = page.locator('.analysis-facts dd').nth(1);
    await expect(fact).toContainText('2,560');
    await page.locator('.analysis-advanced > summary').click();
    await page.locator('.kv-cache-planner > summary').click();
    await page.locator('.analysis-tensor-details > summary').click();
    await page.locator('.layer-budget rect[role="button"]').first().focus();
    for (const selector of [
      '.analysis-facts dd',
      '.analysis-advanced-body dd',
      '.analysis-projection-table td',
      '.precision-chart-average',
      '.layer-budget svg text',
      '.kv-cache-planner input',
      '.analysis-tensor-details td',
    ]) {
      const element = page.locator(selector).first();
      await expect(element).toBeVisible();
      const font = await element.evaluate((node) => getComputedStyle(node).font);
      expect(font).not.toContain('MFQ Small Numerals');
      expect(
        await element.evaluate((node) => parseFloat(getComputedStyle(node).fontSize)),
      ).toBeGreaterThanOrEqual(9);
    }
    await page.locator('.architecture-expand').click();
    await expect(page.locator('.architecture-dialog svg text').first()).toBeVisible();
    await page.keyboard.press('Escape');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
    expect(state.unexpected).toEqual([]);
    await page.screenshot({ path: testInfo.outputPath('analysis-numerals.png') });
  });
}
