import { expect, test } from '@playwright/test';
import { mockStudioServer, localModel } from './mockServer';
import { openModelSettings } from './modelSettings';
for (const language of ['zh-CN', 'en'] as const) {
  const zh = language === 'zh-CN';
  test(`per-model KV precision is preserved with residency and concurrency (${language})`, async ({
    page,
  }) => {
    const state = await mockStudioServer(page, {
      language,
      models: [localModel('Alpha', 'alpha'), localModel('Beta', 'beta')],
    });
    const dialog = await openModelSettings(page, 'Alpha', language);
    const precision = dialog.getByRole('region').getByRole('combobox');
    await expect(precision).toHaveValue('automatic');
    await precision.selectOption('4');
    await dialog.getByRole('tab').last().click();
    await dialog.getByRole('spinbutton').fill('3');
    await dialog
      .getByRole('combobox', { name: zh ? 'KV 分配模式' : 'KV allocation' })
      .selectOption('safe');
    await dialog.getByRole('tab').first().click();
    await expect(precision).toHaveValue('4');
    await dialog.getByRole('button', { name: zh ? '保存设置' : 'Save settings' }).click();
    await expect
      .poll(() => state.writes.filter((w) => w.path.endsWith('/configuration')))
      .toMatchObject([
        {
          path: '/api/models/alpha/configuration',
          body: { kvQuantizationBits: 4, kvAllocation: 'safe', maxConcurrentRequests: 3 },
        },
      ]);
    const beta = await openModelSettings(page, 'Beta', language);
    await expect(beta.getByRole('region').getByRole('combobox')).toHaveValue('automatic');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  });
}
