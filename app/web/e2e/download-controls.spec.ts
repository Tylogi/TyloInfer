import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';

test('repository selection starts a Download with files, progress, cancel and retry', async ({page}) => {
  const state = await mockStudioServer(page);
  await page.goto('/model-hub');
  await page.getByRole('button',{name:/Studio-Test.*Hugging Face/}).click();
  await page.getByRole('combobox',{name:'Precision and weights',exact:true}).selectOption('Q4');
  await page.getByRole('button',{name:'Model card',exact:true}).click();
  await expect(page.getByRole('heading',{name:'Studio Test',exact:true})).toBeVisible();
  await page.getByRole('button',{name:'Download',exact:true}).click();
  await expect.poll(()=>state.downloads.length).toBe(1);
  expect(state.writes.find(item=>item.path==='/api/downloads')?.body).toMatchObject({provider:'huggingface',repository:'example/Studio-Test',files:['model-Q4.tq','config.json']});
  await page.getByRole('tab',{name:'Download queue',exact:true}).click();
  await expect(page.getByRole('progressbar',{name:'Download progress'})).toHaveAttribute('value',String(512/1124));
  await page.getByRole('button',{name:'Cancel',exact:true}).click();
  await expect(page.getByText('Canceled',{exact:true})).toBeVisible();
  await page.getByRole('button',{name:'Retry',exact:true}).click();
  await expect(page.getByText('Queued',{exact:true})).toBeVisible();
  expect(state.requests.some(item=>item.includes('/jobs'))).toBe(false);
  expect(state.unexpected).toEqual([]);
});

test('download storage changes through the Downloads resource', async ({page}) => {
  const state = await mockStudioServer(page);
  await page.goto('/model-hub');
  await page.getByRole('button',{name:'Change',exact:true}).click();
  await page.getByLabel('Download directory',{exact:true}).fill('/tmp/new-models');
  await page.getByRole('button',{name:'Save',exact:true}).click();
  await expect(page.locator('.download-directory-control')).toContainText('/tmp/new-models');
  expect(state.writes.find(item=>item.path==='/api/downloads/directory')?.body).toEqual({path:'/tmp/new-models'});
});
