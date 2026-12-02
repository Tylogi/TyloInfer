import { expect, test } from '@playwright/test';
import { mockStudioServer } from './mockServer';

test('new server pages remain usable without old private resources', async ({page}) => {
  const state = await mockStudioServer(page);
  const errors:string[]=[];page.on('pageerror',error=>errors.push(error.message));
  for (const [path,heading] of [['/inference','Overview'],['/models','Models'],['/runtime','Service'],['/resources','Resources'],['/logs','Logs'],['/analysis','Model analysis'],['/model-hub','Model browser']] as const) {
    await page.goto(path);
    await expect(page.getByRole('heading',{name:heading,exact:true}).first()).toBeVisible();
    expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
  }
  expect(errors).toEqual([]);expect(state.unexpected).toEqual([]);
});
