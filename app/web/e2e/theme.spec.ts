import { itemAt } from '../../contracts/tests/itemAt.ts';
import { expect, test } from '@playwright/test';
import { mockStudioServer, checkpoint } from './mockServer';
import { device, memory } from './resourceFixtures';
import { download, mockTransfer, nativeAnalysis } from './catalogFixtures';

function contrast(foreground: string, background: string) {
  const luminance = (color: string) => {
    const channels = color
      .match(/[\d.]+/g)!
      .slice(0, 3)
      .map(Number)
      .map((value) => {
        const channel = value / 255;
        return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
      });
    return (
      itemAt(channels, 0) * 0.2126 + itemAt(channels, 1) * 0.7152 + itemAt(channels, 2) * 0.0722
    );
  };
  const a = luminance(foreground),
    b = luminance(background);
  return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
}

for (const mode of ['light', 'dark', 'system-light', 'system-dark'] as const) {
  test(`workspace accent covers controls and charts (${mode})`, async ({ page }, testInfo) => {
    const dark = mode.endsWith('dark');
    const theme = mode.startsWith('system') ? 'system' : mode;
    const expected = dark ? 'rgb(214, 170, 115)' : 'rgb(159, 98, 50)';
    const expectedBar = dark ? 'rgb(153, 157, 158)' : 'rgb(95, 98, 100)';
    const state = await mockStudioServer(page, {
      hardware: device(true),
      analysis: nativeAnalysis(),
      runtime: memory,
      models: Array.from({ length: 4 }, (_, i) => ({
        ...checkpoint,
        id: 'instance-' + i,
        name: 'Model ' + i,
      })),
    });
    await mockTransfer(page, { ...download(), bytesDownloaded: 4096 });
    await page.emulateMedia({ colorScheme: dark ? 'dark' : 'light' });
    await page.addInitScript(
      (value) =>
        localStorage.setItem(
          'tyloinfer.studio.generation.v1',
          JSON.stringify({ language: 'en', theme: value }),
        ),
      theme,
    );
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));

    await page.goto('/inference');
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
    await expect(page.getByRole('switch', { name: 'Vision input', exact: true })).toHaveCount(0);
    await page.goto('/runtime');
    const vision = page.getByRole('switch', { name: 'Vision input', exact: true });
    await expect(vision).toBeChecked();
    await expect(vision).toHaveCSS('background-color', expected);
    const thumb = vision.locator('.studio-switch-thumb');
    const thumbColor = await thumb.evaluate((element) => getComputedStyle(element).backgroundColor);
    expect(contrast(thumbColor, expected)).toBeGreaterThanOrEqual(3);
    await vision.click();
    await expect(vision).not.toBeChecked();
    await expect(thumb).toHaveCSS('background-color', 'rgb(255, 255, 255)');

    await page.goto('/inference');
    await expect(page.locator('main h1')).toBeVisible();
    const modelColors = Array(4).fill(expectedBar);
    await expect(page.locator('.memory-model-legend i')).toHaveCount(4);
    await expect(page.locator('.memory-tier-track')).toHaveCount(5);
    expect(
      await page
        .locator('.memory-model-legend i')
        .evaluateAll((elements) =>
          elements.map((element) => getComputedStyle(element).backgroundColor),
        ),
    ).toEqual(modelColors);
    for (const tier of await page.locator('.memory-tier-track').all()) {
      expect(
        await tier
          .locator(':scope > span')
          .evaluateAll((elements) =>
            elements.map((element) => getComputedStyle(element).backgroundColor),
          ),
      ).toEqual(modelColors);
    }
    const actionColors = await page
      .locator('.runtime-hero-actions button')
      .first()
      .evaluate((element) => {
        const style = getComputedStyle(element);
        const probe = document.createElement('span');
        probe.style.backgroundColor = 'var(--surface)';
        element.appendChild(probe);
        const surface = getComputedStyle(probe).backgroundColor;
        probe.remove();
        return { foreground: style.color, background: style.backgroundColor, surface };
      });
    expect(actionColors.background).toBe(actionColors.surface);
    expect(contrast(actionColors.foreground, actionColors.background)).toBeGreaterThanOrEqual(4.5);
    for (const monogram of await page
      .locator('.runtime-hero .model-monogram.ready, .overview-model-card .model-monogram.ready')
      .all()) {
      const color = await monogram.evaluate((element) => getComputedStyle(element).color);
      const rgb = color.match(/[\d.]+/g)!.map(Number);
      expect(Math.max(...rgb) - Math.min(...rgb)).toBeLessThanOrEqual(4);
      expect(color).toBe(dark ? 'rgb(206, 208, 208)' : 'rgb(69, 71, 72)');
    }
    await expect(page.locator('.runtime-hero .runtime-status-pill')).toHaveCSS(
      'color',
      dark ? 'rgb(87, 209, 132)' : 'rgb(20, 122, 67)',
    );
    await page.screenshot({
      path: testInfo.outputPath(`overview-${mode}.png`),
      fullPage: true,
      animations: 'disabled',
    });

    await page.goto('/resources');
    await expect(page.locator('.resource-allocation-panel')).toBeVisible();
    await expect(page.locator('.memory-model-legend i')).toHaveCount(4);
    expect(
      await page
        .locator('.memory-model-legend i')
        .evaluateAll((elements) =>
          elements.map((element) => getComputedStyle(element).backgroundColor),
        ),
    ).toEqual(modelColors);
    await expect(page.locator('.resource-utilization-track i').first()).toHaveCSS(
      'background-color',
      expectedBar,
    );

    await page.goto('/model-hub');
    await expect(page.locator('.download-ring-progress')).toHaveCSS('stroke', expectedBar);
    await page.getByRole('tab', { name: 'Download queue', exact: true }).click();
    const progress = page.getByRole('progressbar', { name: 'Download progress', exact: true });
    await expect(progress).toBeVisible();
    await expect(progress).toHaveAttribute('value', '0.5');
    await expect(progress).toHaveCSS('accent-color', expectedBar);
    await page.screenshot({
      path: testInfo.outputPath(`download-bars-${mode}.png`),
      fullPage: true,
      animations: 'disabled',
    });

    await page.goto('/analysis');
    const canvas = page.locator('.expert-heatmap canvas').first();
    await expect(canvas).toBeVisible();
    expect(
      await canvas.evaluate((element: HTMLCanvasElement) => {
        const pixels = element
          .getContext('2d')!
          .getImageData(0, 0, element.width, element.height).data;
        for (let i = 0; i < pixels.length; i += 4) {
          if (pixels[i] !== pixels[i + 1] || pixels[i + 1] !== pixels[i + 2]) return false;
        }
        return true;
      }),
    ).toBe(true);
    await expect(page.locator('.attention-qsa').first()).toHaveCSS('background-color', expected);
    await expect(page.locator('.budget-series-ffn .budget-line')).toHaveCSS(
      'stroke',
      dark ? 'rgb(223, 138, 135)' : 'rgb(189, 85, 85)',
    );
    await expect(page.locator('.budget-series-attention .budget-line')).toHaveCSS(
      'stroke',
      dark ? 'rgb(120, 171, 223)' : 'rgb(57, 121, 186)',
    );
    await expect(page.locator('.budget-series-total .budget-line')).toHaveCSS(
      'stroke',
      dark ? 'rgb(185, 155, 224)' : 'rgb(134, 96, 176)',
    );
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
    await page.screenshot({
      path: testInfo.outputPath(`analysis-${mode}.png`),
      fullPage: true,
      animations: 'disabled',
    });
    expect(errors).toEqual([]);
    expect(state.unexpected).toEqual([]);
  });
}
