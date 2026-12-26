import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
import { GiB, memory } from './resourceFixtures';
for (const language of ['zh-CN', 'en'] as const) {
  const zh = language === 'zh-CN';
  test(`SSD and RAM KV readings agree between overview and resources (${language})`, async ({
    page,
  }) => {
    const runtime = { ...memory };
    await mockStudioServer(page, { language, runtime });
    for (const path of ['/inference', '/resources']) {
      await page.goto(path);
      const tiers = page.locator('.overview-memory-tiers');
      const disk = tiers
        .locator('[data-memory-group="SSD"] .memory-tier')
        .filter({ hasText: /KV/ });
      await expect(disk).toContainText(zh ? 'SSD 流式 KV' : 'SSD-streamed KV');
      await expect(disk).toContainText('4 GiB');
      await expect(tiers.locator('[data-tier="kv"]')).toContainText('2 GiB');
      await expect(
        tiers.locator('[data-memory-group="RAM"] .memory-tier').filter({ hasText: /KV/ }),
      ).toContainText('2 GiB');
      await expect(tiers.getByRole('switch')).toHaveCount(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
        true,
      );
    }
    runtime.qsa_kv_ssd_bytes = 7 * GiB;
    await page.reload();
    await expect(page.locator('[data-memory-group="SSD"]')).toContainText('7 GiB');
  });
}
