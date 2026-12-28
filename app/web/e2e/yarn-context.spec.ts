import { expect, test } from '@playwright/test';
import { mockStudioServer, localModel } from './mockServer';
import { openModelSettings } from './modelSettings';
for (const language of ['zh-CN', 'en'] as const) {
  const zh = language === 'zh-CN';
  test(`YaRN limits follow checkpoint metadata and disabling it clamps the context (${language})`, async ({
    page,
  }) => {
    const qwen = localModel('Qwen', 'qwen');
    qwen.summary!.yarn = { supported: true, native: 131072, maximum: 524288, factor: 4 };
    const state = await mockStudioServer(page, {
      language,
      models: [qwen, localModel('Other', 'other', 1024, 'llama')],
    });
    const dialog = await openModelSettings(page, 'Qwen', language);
    const context = dialog.getByRole('region').getByRole('spinbutton');
    const extend = dialog.getByRole('switch', { name: zh ? '扩展上下文' : 'Extended context' });
    await expect(extend).not.toBeChecked();
    await expect(context).toHaveAttribute('max', '131072');
    await extend.click();
    await expect(context).toHaveAttribute('max', '524288');
    await context.fill('524289');
    await expect(dialog.getByRole('alert')).toContainText('524288');
    await context.fill('262144');
    await extend.click();
    await expect(context).toHaveValue('131072');
    await extend.click();
    await context.fill('262144');
    await dialog.getByRole('button', { name: zh ? '保存设置' : 'Save settings' }).click();
    await expect
      .poll(() => state.writes.find((w) => w.path === '/api/models/qwen/configuration')?.body)
      .toMatchObject({ contextSize: 262144, yarn: true });
    const other = await openModelSettings(page, 'Other', language);
    await expect(
      other.getByRole('switch', { name: zh ? '扩展上下文' : 'Extended context' }),
    ).toHaveCount(0);
  });
}
