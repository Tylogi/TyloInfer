import { fireEvent,render,screen } from '@testing-library/react';
import { expect,it,vi } from 'vitest';
import { LogsPage } from './LogsPage';
vi.mock('../../app/RuntimeProvider',()=>({useRuntime:()=>({models:[{id:'one',name:'Example'}],selectedModel:'one',setSelectedModel:vi.fn(),connectionRevision:1})}));
vi.mock('../settings/SettingsProvider',()=>({useSettings:()=>({tr:(_zh:string,en:string)=>en})}));
vi.mock('../../shared/api/resources/modelObjects',()=>({modelObjects:{logs:vi.fn().mockResolvedValue([{time:'2026-12-01T00:00:00Z',message:'model loaded'},{time:'2026-12-01T00:00:01Z',message:'allocation failed'}]),metrics:vi.fn().mockResolvedValue([])}}));
it('shows and filters model-owned logs',async()=>{
 render(<LogsPage/>);expect(await screen.findByText(/model loaded/)).toBeVisible();
 fireEvent.change(screen.getByLabelText('Search'),{target:{value:'allocation'}});
 expect(screen.getByText(/allocation failed/)).toBeVisible();expect(screen.queryByText(/model loaded/)).toBeNull();
 expect(screen.queryByText('Jobs')).toBeNull();
});
