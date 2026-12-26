import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
import { device, weights } from './resourceFixtures';
import { mockRepository } from './catalogFixtures';

for (const theme of ['light', 'dark'] as const) {
  test(`memory pressure bars and numbers are neutral (${theme})`, async ({ page }, testInfo) => {
    const state = await mockStudioServer(page, {
      theme,
      hardware: device(true, 16, 100),
      models: [25, 75, 150].map((size, i) => weights('Pressure ' + i, size, 0)),
    });
    await mockRepository(page, ['model-Q3_K_M.gguf', 'model-Q4_K_M.gguf', 'model-Q5_K_M.gguf']);
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto('/models');
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
    await expect(page.locator('.variant-memory-pressure > strong')).toHaveText([
      '25.0%',
      '75.0%',
      '150.0%',
    ]);
    for (const path of ['/models', '/model-hub']) {
      if (path !== '/models') await page.goto(path);
      const bars = page.locator(
        path === '/model-hub'
          ? '.model-variant-list .variant-memory-pressure'
          : '.variant-memory-pressure',
      );
      await expect(bars).toHaveCount(3);
      const pressure = await bars.evaluateAll((elements) =>
        elements.map((element) => {
          const fill = getComputedStyle(element.querySelector('.variant-memory-track > span')!);
          return {
            bar: fill.backgroundColor,
            image: fill.backgroundImage,
            text: getComputedStyle(element.querySelector('strong')!).color,
          };
        }),
      );
      expect(new Set(pressure.map((item) => item.bar)).size).toBe(1);
      for (const item of pressure) {
        expect(item.image).toBe('none');
        for (const color of [item.bar, item.text]) {
          const rgb = color
            .match(/[\d.]+/g)!
            .slice(0, 3)
            .map(Number);
          expect(Math.max(...rgb) - Math.min(...rgb)).toBeLessThanOrEqual(6);
        }
      }
      await page.screenshot({
        path: testInfo.outputPath(`${path.slice(1)}-${theme}.png`),
        animations: 'disabled',
        fullPage: true,
      });
    }
    expect(errors).toEqual([]);
    expect(state.unexpected).toEqual([]);
  });
}
