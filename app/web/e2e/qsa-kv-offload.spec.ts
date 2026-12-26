import { expect, test } from '@playwright/test';
import { mockStudioServer, localModel } from './mockServer';
import { openModelSettings } from './modelSettings';
import { inspection } from './mockServer';
for (const language of ['zh-CN', 'en'] as const) {
  const zh = language === 'zh-CN';
  test(`QSA cache mode and SSD spill are saved for the selected checkpoint (${language})`, async ({
    page,
  }) => {
    const model = localModel('Sparse', 'sparse', 2 ** 30, 'qwen4_exp', true);
    const state = await mockStudioServer(page, {
      language,
      models: [model, localModel('Dense')],
      analysis: {
        ...inspection,
        config: { ...inspection.config, model_type: 'qwen4_exp' },
        sparse_attention: true,
        qsa_cache_layout: { tokens_per_block: 4 },
      },
    });
    const dialog = await openModelSettings(page, model.name, language);
    const options = dialog.getByRole('region');
    const spill = options.getByRole('switch', { name: /SSD/ });
    await expect(spill).toBeChecked();
    await options.getByRole('combobox').selectOption('tq4');
    await options.getByRole('spinbutton').fill('98304');
    await spill.click();
    await expect(spill).not.toBeChecked();
    await spill.click();
    await expect(options.getByRole('combobox')).toHaveValue('tq4');
    await dialog.getByRole('button', { name: zh ? '保存设置' : 'Save settings' }).click();
    await expect
      .poll(() => state.writes.find((w) => w.path === '/api/models/sparse/configuration')?.body)
      .toMatchObject({ contextSize: 98304, qsaMode: 'tq4', kvPlacement: 'auto_ssd' });
    const other = await openModelSettings(page, 'Dense', language);
    await expect(other.getByRole('switch', { name: /SSD/ })).toHaveCount(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  });
}
