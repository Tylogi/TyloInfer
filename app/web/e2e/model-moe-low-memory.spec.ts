import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';
import { device, weights } from './resourceFixtures';
const notice =
  'Insufficient remaining memory. Experts that do not fit will be streamed from SSD during inference.';

for (const architecture of ['unified', 'discrete'] as const) {
  test(`low-memory MoE on ${architecture} memory explains SSD streaming and still loads`, async ({
    page,
  }) => {
    const state = await mockStudioServer(page, {
      hardware: device(architecture === 'unified', 8, 16),
      models: [weights('Low Memory MoE', 4, 76, 20), weights('Low Memory Dense', 80, 0, 20)],
    });
    await page.goto('/models');
    const moe = page.locator('.model-row', { hasText: 'Low Memory MoE' });
    const load = moe.getByRole('button', { name: 'Load', exact: true });
    await expect(moe.locator('.model-streaming-notice')).toHaveText(notice);
    await expect(load).toBeEnabled();
    await expect(load).toHaveAccessibleDescription(notice);
    const dense = page.locator('.model-row', { hasText: 'Low Memory Dense' });
    await expect(dense.locator('.model-streaming-notice')).toHaveCount(0);
    await expect(dense.getByRole('button', { name: 'Load', exact: true })).toBeEnabled();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );

    await load.click();
    await expect
      .poll(() => state.writes.filter((w) => w.path.endsWith('/load')))
      .toMatchObject([
        {
          path: '/api/models/Low-Memory-MoE/load',
          body: { pinned: false, automaticContext: true },
        },
      ]);
  });
}

test('checkpoint warnings stay separate from pressure bars and actions', async ({
  page,
}, testInfo) => {
  await mockStudioServer(page, {
    hardware: device(true, 16, 16),
    models: [
      weights('Fitting model', 4, 0),
      weights('Streamed model', 4, 76),
      { ...weights('Incomplete model', 4, 0), inspectionError: 'Incomplete shards' },
      { ...weights('Conversion model', 2, 0), format: 'safetensors' },
    ],
  });
  await page.goto('/models');
  const rows = page.locator('.model-library-panel .model-row');
  await expect(rows).toHaveCount(4);
  const unavailableLoad = page
    .locator('.model-row', { hasText: 'Incomplete model' })
    .getByRole('button', { name: 'Load', exact: true });
  await expect(unavailableLoad).toBeVisible();
  await expect(unavailableLoad).toBeDisabled();
  await expect(page.locator('.model-row', { hasText: 'Incomplete model' })).toContainText(
    'Invalid',
  );
  const widths = testInfo.project.name === 'desktop' ? [1440, 1024] : [390];
  for (const width of widths) {
    await page.setViewportSize({ width, height: 1000 });
    const layout = await rows.evaluateAll((elements) =>
      elements.map((element) => {
        const row = element.getBoundingClientRect();
        const pressure = element.querySelector('.local-checkpoint-memory')!.getBoundingClientRect();
        const resources = element
          .querySelector('.local-checkpoint-resources')!
          .getBoundingClientRect();
        const notice = element.querySelector('.local-checkpoint-notice')!.getBoundingClientRect();
        const files = element.querySelector('.model-files-action')!.getBoundingClientRect();
        return {
          height: row.height,
          pressureLeft: pressure.left,
          pressureRight: pressure.right,
          noticeRight: notice.right,
          noticeCenter: notice.y + notice.height / 2,
          resourcesCenter: resources.y + resources.height / 2,
          filesLeft: files.left,
          rowRight: row.right,
          actionWarnings:
            element
              .querySelector('.model-row-controls')!
              .textContent.includes('Incomplete shards') ||
            element
              .querySelector('.model-row-controls')!
              .textContent.includes('Insufficient remaining memory.'),
        };
      }),
    );
    expect(
      Math.max(...layout.map((row) => row.height)) - Math.min(...layout.map((row) => row.height)),
      JSON.stringify({ width, layout }),
    ).toBeLessThanOrEqual(1);
    const message = page.locator('.model-streaming-notice');
    await expect(message).toHaveCSS('white-space', 'normal');
    await expect(message).not.toHaveCSS('text-overflow', 'ellipsis');
    expect(
      await message.evaluate(
        (element) =>
          element.scrollHeight <= element.clientHeight &&
          element.scrollWidth <= element.clientWidth,
      ),
    ).toBe(true);
    expect(
      Math.max(...layout.map((row) => row.pressureLeft)) -
        Math.min(...layout.map((row) => row.pressureLeft)),
    ).toBeLessThanOrEqual(1);
    expect(
      Math.max(...layout.map((row) => row.filesLeft)) -
        Math.min(...layout.map((row) => row.filesLeft)),
    ).toBeLessThanOrEqual(1);
    for (const row of layout) {
      expect(row.noticeRight).toBeLessThan(row.pressureLeft);
      expect(row.pressureRight).toBeLessThanOrEqual(row.rowRight + 1);
      expect(Math.abs(row.noticeCenter - row.resourcesCenter)).toBeLessThanOrEqual(1);
      expect(row.actionWarnings).toBe(false);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  }
});
