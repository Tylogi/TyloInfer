import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { modelObjects, type ModelDescription } from '../shared/api/resources/modelObjects';
import { ApiError, request } from '../shared/api/client';
import { studioStatus, startLocalStudio } from '../studio';
import { RuntimeProvider, useRuntime } from './RuntimeProvider';

vi.mock('../studio',()=>({studioStatus:vi.fn(),studioCredential:vi.fn().mockResolvedValue(''),startLocalStudio:vi.fn(),connectExistingStudio:vi.fn()}));
vi.mock('../shared/api/resources/modelObjects',()=>({modelObjects:{list:vi.fn(),status:vi.fn(),capabilities:vi.fn()}}));
vi.mock('../shared/api/client',async importOriginal=>({...await importOriginal<typeof import('../shared/api/client')>(),request:vi.fn()}));
const model:ModelDescription={id:'stable-id',name:'Display name',source:'local',bytes:10,state:'loaded',activeRequests:0,settings:{}};
function Fixture(){const value=useRuntime();return <><span data-testid="ready">{String(value.ready)}</span><span data-testid="selected">{value.selectedModel}</span><span data-testid="error">{value.connectionError??value.refreshError}</span><span data-testid="auth">{String(value.authenticationRequired)}</span><button onClick={()=>void value.reloadService()}>Reconnect</button><button onClick={()=>void value.refreshRuntime()}>Refresh</button></>;}
beforeEach(()=>{
 vi.clearAllMocks();vi.mocked(studioStatus).mockResolvedValue(null);vi.mocked(request).mockImplementation(async path=>(path==='/health'?{server:'server-id'}:{id:'server-id'}) as never);
 vi.mocked(modelObjects.list).mockResolvedValue([model]);vi.mocked(modelObjects.status).mockResolvedValue({...model,runtime:{max_context:4096}});vi.mocked(modelObjects.capabilities).mockResolvedValue({status:'ok',duplex_available:false});
});
it('selects model IDs and reads the model object status',async()=>{
 render(<RuntimeProvider><Fixture/></RuntimeProvider>);
 await waitFor(()=>expect(screen.getByTestId('ready')).toHaveTextContent('true'));
 expect(screen.getByTestId('selected')).toHaveTextContent('stable-id');
 expect(modelObjects.status).toHaveBeenCalledWith('stable-id');
 expect(request).toHaveBeenCalledWith('/api/server');
});
it('shows failed initial refresh and recovers on reconnect',async()=>{
 vi.mocked(modelObjects.list).mockRejectedValueOnce(new Error('server offline'));
 render(<RuntimeProvider><Fixture/></RuntimeProvider>);
 await waitFor(()=>expect(screen.getByTestId('error')).toHaveTextContent('server offline'));
 expect(screen.getByTestId('ready')).toHaveTextContent('false');
 fireEvent.click(screen.getByRole('button',{name:'Reconnect'}));
 await waitFor(()=>expect(screen.getByTestId('ready')).toHaveTextContent('true'));
 expect(screen.getByTestId('error')).toBeEmptyDOMElement();
});
it('preserves the current model list when a later refresh fails',async()=>{
 render(<RuntimeProvider><Fixture/></RuntimeProvider>);
 await waitFor(()=>expect(screen.getByTestId('ready')).toHaveTextContent('true'));
 vi.mocked(modelObjects.list).mockRejectedValueOnce(new Error('temporary failure'));
 fireEvent.click(screen.getByRole('button',{name:'Refresh'}));
 await waitFor(()=>expect(screen.getByTestId('error')).toHaveTextContent('temporary failure'));
 expect(screen.getByTestId('selected')).toHaveTextContent('stable-id');
});
it('requires sign-in when the new server rejects the credential',async()=>{
 vi.mocked(request).mockRejectedValueOnce(new ApiError(401,{error:{code:'unauthorized',message:'Sign in'}}));
 render(<RuntimeProvider><Fixture/></RuntimeProvider>);
 await waitFor(()=>expect(screen.getByTestId('auth')).toHaveTextContent('true'));
 expect(screen.getByTestId('ready')).toHaveTextContent('false');
});
it('surfaces native startup errors',async()=>{
 vi.mocked(studioStatus).mockResolvedValue({config:{mode:'local',remote_url:'http://127.0.0.1:8090',local_service_port:8090},service_url:'http://127.0.0.1:8090',reachable:false,managed_pid:null});
 vi.mocked(startLocalStudio).mockRejectedValueOnce(new Error('Engine executable missing'));
 render(<RuntimeProvider><Fixture/></RuntimeProvider>);
 await waitFor(()=>expect(screen.getByTestId('error')).toHaveTextContent('Engine executable missing'));
});

it('rejects a replacement after the native desktop confirmed a server', async()=>{
 vi.mocked(studioStatus).mockResolvedValue({config:{mode:'remote',remote_url:'http://127.0.0.1:8090',local_service_port:8090},service_url:'http://127.0.0.1:8090',reachable:true,managed_pid:null,connection:'external',server:{status:'ok',server:'previous-id',version:'0.1.0',pid:123}});
 render(<RuntimeProvider><Fixture/></RuntimeProvider>);
 await waitFor(()=>expect(screen.getByTestId('error')).toHaveTextContent('The server changed'));
 expect(modelObjects.list).not.toHaveBeenCalled();
 expect(screen.getByTestId('ready')).toHaveTextContent('false');
});
