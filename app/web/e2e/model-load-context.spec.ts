import { expect, test } from '@playwright/test';
import { mockStudioServer, localModel } from './mockServer';
import { openModelSettings } from './modelSettings';

test('context and KV precision persist across reload and reach the native load request', async ({
  page,
}, testInfo) => {
  const state = await mockStudioServer(page, {
    language: 'zh-CN',
    models: [localModel('Qwen3.5', 'local')],
  });
  const dialog = await openModelSettings(page, 'Qwen3.5', 'zh-CN');
  const panel = dialog.getByRole('region', { name: '加载选项' });
  const context = panel.getByRole('spinbutton');
  await expect(context).toHaveValue('');
  await expect(context).toHaveAttribute('placeholder', /32768/);
  await expect(panel.getByRole('combobox', { name: 'KV 精度' })).toHaveValue('automatic');
  await context.fill('511');
  await expect(dialog.getByRole('alert')).toBeVisible();
  await expect(dialog.getByRole('button', { name: '加载模型' })).toBeDisabled();
  await context.fill('65536');
  await panel.getByRole('combobox', { name: 'KV 精度' }).selectOption('4');

  for (const theme of ['light', 'dark']) {
    await page.evaluate((value) => {
      document.documentElement.dataset.theme = value;
    }, theme);
    await panel.scrollIntoViewIfNeeded();
    await page.screenshot({ path: testInfo.outputPath(`context-${theme}.png`), fullPage: true });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
    ).toBe(true);
  }
  await page.reload();
  await openModelSettings(page, 'Qwen3.5', 'zh-CN');
  await expect(panel.getByRole('spinbutton')).toHaveValue('65536');
  await page.keyboard.press('Escape');
  await page.getByRole('button', { name: '加载', exact: true }).click();
  await expect
    .poll(() => state.writes.find((w) => w.path === '/api/models/local/load')?.body)
    .toMatchObject({ contextSize: 65536, automaticContext: false, kvQuantizationBits: 4 });
});
