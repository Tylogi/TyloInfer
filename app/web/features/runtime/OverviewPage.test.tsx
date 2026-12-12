import { render, screen } from '@testing-library/react';
import { expect,it,vi } from 'vitest';
import { OverviewPage } from './OverviewPage';
vi.mock('../../app/RuntimeProvider',()=>({useRuntime:()=>({models:[{id:'one',name:'Example',state:'loaded'}],selected:{id:'one',name:'Example',state:'loaded',activeRequests:2},selectedModel:'one',setSelectedModel:vi.fn(),runtime:{max_context:4096,total_prompt_tokens:10,total_completion_tokens:20},studio:null,refreshRuntime:vi.fn(),connectionRevision:1,loading:false})}));
vi.mock('../settings/SettingsProvider',()=>({useSettings:()=>({tr:(_zh:string,en:string)=>en})}));
vi.mock('../../app/AppearanceControls',()=>({AppearanceControls:()=>null}));
vi.mock('../../shared/api/resources/modelObjects',()=>({modelObjects:{status:vi.fn().mockResolvedValue({id:'one'}),metrics:vi.fn().mockResolvedValue([{id:1,modelId:'one',createdAt:'2026-12-01T00:00:00Z',usage:{prompt_tokens:10,completion_tokens:20,total_tokens:30}}])}}));
it('shows model identity and its new generation endpoint',async()=>{
 render(<OverviewPage/>);
 expect(screen.getByRole('status')).toHaveTextContent('Example · loaded');
 expect(screen.getByText(/\/api\/models\/one\/generate/)).toBeVisible();
 expect(await screen.findByText('Recent completed generations')).toBeVisible();
});
