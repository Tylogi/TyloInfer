import { expect, test } from '@playwright/test';
import { mockStudioServer, localModel, hardware, checkpoint } from './mockServer';
import { GiB, memory } from './resourceFixtures';
import { openModelSettings } from './modelSettings';
for (const language of ['zh-CN', 'en'] as const) {
  test(`per-GPU allocations and device selection (${language})`, async ({ page }, testInfo) => {
    const devices = [0, 2, 3].map((id) => ({
      id: String(id),
      name: 'Test GPU ' + id,
      totalBytes: 24 * GiB,
      availableBytes: 8 * GiB,
      unified: false,
    }));
    await mockStudioServer(page, {
      language,
      hardware: { ...hardware, devices },
      models: [
        { ...checkpoint, settings: { deviceIds: ['0', '2'] } },
        localModel('Device selection model'),
      ],
      runtime: {
        ...memory,
        resident_weight_bytes: 18 * GiB,
        resident_buffer_bytes: 2 * GiB,
        ...Object.fromEntries(
          [0, 2].flatMap((id) =>
            Object.entries({
              resident_bytes: (10 + id) * GiB,
              resident_weight_bytes: (8 + id) * GiB,
              resident_buffer_bytes: GiB,
              kv_bytes: GiB,
              prefix_cache_bytes: 0,
            }).map(([key, value]) => ['gpu_' + id + '_' + key, value]),
          ),
        ),
      },
    });
    for (const route of ['/inference', '/resources']) {
      await page.goto(route);
      await expect(page.locator('[data-storage="vram"]')).toHaveCount(3);
      await expect(page.locator('[data-storage="ram"]')).toHaveCount(1);
      await expect(page.locator('[data-gpu-id="0"] h3')).toContainText('GPU 0');
      await expect(page.locator('[data-gpu-id="2"] h3')).toContainText('GPU 2');
      await expect(
        page.locator('[data-gpu-id="0"] [data-tier="weights"] .memory-tier-heading > span'),
      ).toHaveText('9 GiB / 18 GiB');
      await expect(
        page.locator('[data-gpu-id="2"] [data-tier="weights"] .memory-tier-heading > span'),
      ).toHaveText('11 GiB / 20 GiB');
      await expect(page.locator('[data-gpu-id="3"] [data-model-id]')).toHaveCount(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
        true,
      );
    }
    await page.screenshot({ path: testInfo.outputPath('multi-gpu-resources.png'), fullPage: true });
    const settings = await openModelSettings(page, 'Device selection model', language);
    await settings
      .getByRole('tab', { name: language === 'zh-CN' ? '驻留与设备' : 'Residency and device' })
      .click();
    const gpu = settings.getByRole('combobox', {
      name: language === 'zh-CN' ? '计算设备' : 'Compute device',
    });
    await gpu.selectOption('2');
    await expect(gpu).toHaveValue('2');
    await gpu.selectOption('0');
    await expect(gpu).toHaveValue('0');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  });
}
