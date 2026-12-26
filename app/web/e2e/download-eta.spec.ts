import { expect, test } from '@playwright/test';
import { download, mockTransfer } from './catalogFixtures';
import { mockStudioServer } from './mockServer';

for (const language of ['en', 'zh-CN'] as const) {
  test(`download ETA updates without touching the transfer (${language})`, async ({ page }) => {
    await mockStudioServer(page, { language });
    const job = download();
    const writes: string[] = [];
    page.on('request', (req) => {
      if (req.method() !== 'GET' && req.url().includes('/api/downloads')) writes.push(req.url());
    });
    await mockTransfer(page, job);
    await page.goto('/model-hub');
    await page.locator('.download-circle').click();
    const eta = page.getByLabel(language === 'en' ? 'Estimated time remaining' : '预计剩余时间');
    await expect(eta).toContainText(language === 'en' ? '7s remaining' : '预计剩余 7s');
    job.bytesDownloaded = 4096;
    job.bytesPerSecond = 2048;
    job.updatedAt = '2026-10-15T00:00:05Z';
    await expect(eta).toContainText(language === 'en' ? '2s remaining' : '预计剩余 2s');
    job.bytesDownloaded = 8192;
    job.updatedAt = '2026-10-15T00:00:10Z';
    await expect(eta).toContainText(language === 'en' ? 'Finishing download' : '正在收尾');
    expect(writes).toEqual([]);
  });
}
