import { expect, type Page } from '@playwright/test';

export async function openModelSettings(page: Page, name: string, language = 'en') {
  await page.goto('/models');
  const library = page.getByRole('button', {
    name: language === 'zh-CN' ? `配置模型：${name}` : `Configure model: ${name}`,
    exact: true,
  });
  await expect(library).toBeVisible();
  await library.click();
  return page.getByRole('dialog', { name, exact: true });
}
