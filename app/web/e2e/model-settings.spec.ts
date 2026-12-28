import { itemAt } from '../../contracts/tests/itemAt.ts';
import { expect, test } from '@playwright/test';
import { mockStudioServer, localModel, hardware } from './mockServer';
import { openModelSettings } from './modelSettings';

const models = ['Model A', 'Model B'].map((name, i) => localModel(name, 'asset-' + i));
for (const language of ['zh-CN', 'en'] as const) {
  test(`available memory follows the active device on the model dialog (${language})`, async ({
    page,
  }) => {
    const device = structuredClone(hardware);
    device.host.availableBytes = 0;
    await mockStudioServer(page, { language, models, hardware: device });
    for (const size of [16, 8, 0]) {
      itemAt(device.devices, 0).availableBytes = size * 2 ** 30;
      const dialog = await openModelSettings(page, 'Model A', language);
      const memory = dialog.locator('.model-load-memory-available');
      await expect(memory).toHaveCount(1);
      await expect(memory).toContainText(size + ' GiB');
      await expect(page.locator('.model-row .model-load-memory-available')).toHaveCount(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
        true,
      );
      await page.keyboard.press('Escape');
    }
  });

  test(`model summary uses three compact rounded cards (${language})`, async ({ page }) => {
    await mockStudioServer(page, { language });
    await page.goto('/models');
    const cards = page.locator('.model-library-summary > span');
    await expect(cards).toHaveCount(3);
    for (const card of await cards.all()) {
      await expect(card).toHaveCSS('border-radius', '10px');
      await expect(card).toHaveCSS('border-top-width', '1px');
      await expect(card.locator('strong')).toBeVisible();
    }
    const bounds = await cards.evaluateAll((elements) =>
      elements.map((element) => {
        const box = element.getBoundingClientRect();
        return { y: box.y, height: box.height, fits: element.scrollWidth <= element.clientWidth };
      }),
    );
    expect(new Set(bounds.map((box) => box.y)).size).toBe(1);
    expect(bounds.every((box) => box.height >= 64 && box.height <= 90 && box.fits)).toBe(true);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  });

  test(`local models group by architecture and model identity, preserving filtering (${language})`, async ({
    page,
  }) => {
    const items = [
      {
        ...models[0],
        id: 'flash-s2',
        name: 'Qwen3.8-Flash-Next-EW-S2-L',
        architecture: 'qwen4_exp_text',
      },
      {
        ...models[0],
        id: 'flash-iq3',
        name: 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS',
        architecture: 'qwen4_exp_text',
        format: 'gguf',
      },
      { ...models[0], id: 'dense', name: 'Qwen3.8-27B-V1_M', architecture: 'qwen3_5_text' },
      {
        ...models[0],
        id: 'deepseek',
        name: 'DeepSeek-V4.1-Flash-1017-Q3',
        architecture: 'deepseek_v41_text',
      },
    ];
    await mockStudioServer(page, {
      language,
      models: items.map((m) => ({
        ...localModel(m.name, m.id, m.bytes, m.architecture),
        format: m.format,
      })),
    });
    await page.goto('/models');
    await expect(page.locator('.checkpoint-family-heading h3')).toHaveText(['Qwen', 'DeepSeek']);
    await expect(page.locator('.checkpoint-model-heading')).toHaveText([
      'Qwen3.8-Flash-Next',
      'Qwen3.8-27B',
      'DeepSeek-V4.1-Flash-1017',
    ]);
    await expect(
      page.getByRole('region', { name: 'Qwen3.8-Flash-Next', exact: true }).locator('.model-row'),
    ).toHaveCount(2);
    await expect(
      page.getByRole('region', { name: 'Qwen3.8-27B', exact: true }).locator('.model-row'),
    ).toHaveCount(1);
    const search = page.getByRole('searchbox', {
      name: language === 'en' ? 'Search local checkpoints' : '搜索本地检查点',
    });
    await search.fill('GSQ');
    await expect(page.locator('.checkpoint-family-heading h3')).toHaveText(['Qwen']);
    await expect(page.locator('.checkpoint-model-heading')).toHaveText(['Qwen3.8-Flash-Next']);
    await expect(page.locator('.model-library-panel .model-row')).toHaveCount(1);
    await search.fill('');
    await page.locator('.list-filters > summary').click();
    await page
      .getByRole('combobox', { name: language === 'en' ? 'Filter format' : '筛选格式' })
      .selectOption('gguf');
    await expect(page.locator('.checkpoint-family-heading h3')).toHaveText(['Qwen']);
    await expect(page.locator('.checkpoint-model-heading')).toHaveText(['Qwen3.8-Flash-Next']);
    await page
      .getByRole('button', { name: language === 'en' ? 'Reset' : '重置', exact: true })
      .click();
    await expect(page.locator('.checkpoint-family-panel')).toHaveCount(2);
    await expect(page.locator('.model-library-panel .model-row')).toHaveCount(4);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  });
}

test('model library keeps context and residency scoped to the chosen model', async ({ page }) => {
  const state = await mockStudioServer(page, { models });
  const dialog = await openModelSettings(page, 'Model A');
  const trigger = page.getByRole('button', { name: 'Configure model: Model A' });
  await dialog.getByRole('spinbutton', { name: 'Context length' }).fill('65536');
  await dialog.getByRole('tab', { name: 'Residency and device' }).click();
  await dialog.getByRole('switch', { name: 'Pin in memory' }).click();
  await dialog.getByRole('tab', { name: 'Context and KV' }).click();
  await expect(dialog.getByRole('spinbutton', { name: 'Context length' })).toHaveValue('65536');
  await page.keyboard.press('Escape');
  await expect(trigger).toBeFocused();
  await page.getByRole('button', { name: 'Configure model: Model B' }).click();
  const other = page.getByRole('dialog', { name: 'Model B' });
  await expect(other.getByRole('spinbutton', { name: 'Context length' })).toHaveValue('');
  await other.getByRole('tab', { name: 'Residency and device' }).click();
  await expect(other.getByRole('switch', { name: 'Pin in memory' })).not.toBeChecked();
  await page.keyboard.press('Escape');
  for (const [i, model] of models.entries()) {
    await page
      .locator('.model-row')
      .filter({ hasText: model.name })
      .getByRole('button', { name: 'Load', exact: true })
      .click();
    await expect
      .poll(() => state.writes.find((w) => w.path === '/api/models/' + model.id + '/load')?.body)
      .toMatchObject({ contextSize: i ? 32768 : 65536, pinned: !i });
  }
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test('running model residency applies only to that instance without reloading', async ({
  page,
}) => {
  const state = await mockStudioServer(page, {
    models: models.map((m) => ({ ...m, state: 'loaded' })),
  });
  const dialog = await openModelSettings(page, 'Model B');
  await expect(dialog.getByRole('spinbutton', { name: 'Global context cap' })).toHaveCount(0);
  await dialog.getByRole('tab', { name: 'Residency and device' }).click();
  await expect(dialog.getByRole('button', { name: 'Apply', exact: true })).toBeDisabled();
  await dialog.getByRole('combobox', { name: 'Idle unload' }).selectOption('300');
  await dialog.getByRole('button', { name: 'Apply', exact: true }).click();
  await expect
    .poll(() => state.writes.filter((w) => w.path.endsWith('/configuration')))
    .toMatchObject([
      {
        path: '/api/models/asset-1/configuration',
        body: { pinned: false, idleTimeoutSeconds: 300 },
      },
    ]);
  await expect(dialog.getByRole('status').filter({ hasText: 'Applied' })).toHaveText('Applied');
  expect(state.writes.filter((w) => w.path.endsWith('/load'))).toEqual([]);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});
