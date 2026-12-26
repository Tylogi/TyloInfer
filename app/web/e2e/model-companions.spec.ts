import { expect, test } from '@playwright/test';
import { mockStudioServer, localModel } from './mockServer';
for (const language of ['zh-CN', 'en'] as const) {
  test(`independent tables are visible without model-loading UI (${language})`, async ({
    page,
  }) => {
    const assets = ['model', 'ple', 'engram'].map((kind, i) => {
      const name = 'Qwen3.8-Flash-Next-' + ['S2-L', 'PLE', 'Engram'][i];
      const m = localModel(name, kind, 2 ** 30, 'qwen4_exp_text');
      return { ...m, summary: { ...m.summary!, assetKind: kind } };
    });
    await mockStudioServer(page, { language, models: assets });
    const requests: string[] = [];
    page.on('request', (req) => {
      if (req.url().includes('components=true')) requests.push(req.url());
    });
    await page.goto('/models');
    await expect(page.locator('.component-asset-row')).toHaveCount(2);
    expect(requests.length).toBeGreaterThan(0);
    await expect(page.locator('.checkpoint-model-heading')).toHaveText(['Qwen3.8-Flash-Next']);
    await expect(page.locator('.model-library-summary strong')).toHaveText(['0', '1', '3 GiB']);
    for (const kind of ['PLE', 'Engram']) {
      const row = page.locator('.component-asset-row').filter({
        hasText: language === 'en' ? `Independently usable ${kind}` : `可独立使用的${kind}`,
      });
      await expect(row).toBeVisible();
      await expect(
        row.locator('.local-checkpoint-resources, .model-load-action, .model-settings-action'),
      ).toHaveCount(0);
      await expect(row.getByRole('button')).toHaveCount(1);
      const bounds = await row.boundingBox();
      expect(bounds!.x).toBeGreaterThanOrEqual(0);
      expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(page.viewportSize()!.width);
    }
    await expect(page.locator('.model-load-action')).toHaveCount(1);
    const directoryRequests: string[] = [];
    await page.route('**/api/models/engram/directory', (route) => {
      directoryRequests.push(route.request().url());
      return route.fulfill({
        json: {
          path: '/models/Engram',
          parent: '/models',
          directories: [],
          shortcuts: [],
          files: [{ name: 'table.tq', bytes: 2 ** 30 }],
          modelCount: 0,
        },
      });
    });
    await page
      .locator('.component-asset-row')
      .filter({ hasText: 'Engram' })
      .getByRole('button')
      .click();
    await expect(page.getByRole('dialog')).toBeVisible();
    await expect(page.getByRole('dialog')).toContainText('table.tq');
    expect(directoryRequests).toHaveLength(1);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  });
}
