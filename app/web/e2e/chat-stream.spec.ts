import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';

test('a streamed reply keeps its formatting after session history is read again', async ({
  page,
}) => {
  const state = await mockStudioServer(page);
  await page.goto('/chat');
  await page.getByRole('textbox', { name: 'Message', exact: true }).fill('Test prompt');
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  await expect(page.getByText('formatted content', { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByText('Test prompt', { exact: true })).toBeVisible();
  await expect(page.getByText('formatted content', { exact: true })).toHaveCount(1);
  expect(state.submissions).toBe(1);
  expect(state.unexpected).toEqual([]);
});

test('stopping a stream cancels the submitted request and restores the composer', async ({
  page,
}) => {
  const state = await mockStudioServer(page, { waitForCancel: true });
  await page.goto('/chat');
  const input = page.getByRole('textbox', { name: 'Message', exact: true });
  await input.fill('Cancel this');
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  try {
    await expect.poll(() => state.submissions).toBe(1);
    await page.getByRole('button', { name: /Stop/ }).click();
    await expect.poll(() => state.cancellations).toBe(1);
    const request = state.writes.find((w) => w.path.endsWith('/generate'))!;
    if (typeof request.body.requestId !== 'string') throw new Error('Missing request id');
    expect(state.requests).toContain(
      'POST /api/sessions/session-1/requests/' + request.body.requestId + '/cancel',
    );
    await expect(input).toBeEnabled();
    await page.reload();
    await expect(page.getByText('Cancel this', { exact: true })).toBeVisible();
    await expect(page.getByText('formatted content', { exact: true })).toHaveCount(0);
  } finally {
    state.releaseResponse();
  }
});
