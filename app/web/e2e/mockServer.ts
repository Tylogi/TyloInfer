import type { Page } from '@playwright/test';
import type { Message, GenerationRecord, Session, GenerationRequest } from '@shared/types/api';
import type { ModelDescription } from '../shared/api/resources/modelObjects';
import type { Download } from '@shared/types/contracts/downloads';
import type { HubModel, OfficialModels } from '@shared/types/contracts/hub';

const createdAt = '2026-09-23T00:00:00Z';
export const fixtureModel: ModelDescription = { id: 'model-1', name: 'Studio Test Model', source: 'local', format: 'tq', bytes: 1024 ** 3, state: 'loaded', activeRequests: 0, settings: { contextSize: 8192 } };
export const repository: HubModel = { provider: 'huggingface', repository: 'example/Studio-Test', revision: 'test-revision', description: 'A deterministic model repository', downloads: 1000, likes: 20, tags: ['text-generation'], files: [{ path: 'model-Q4.tq', url: 'https://example.invalid/model-Q4.tq', size: 1024 }, { path: 'config.json', url: 'https://example.invalid/config.json', size: 100 }] };
export const officialCatalog: OfficialModels = { models: [repository], fetchedAt: createdAt, errors: [] };
interface MockOptions { language?: 'zh-CN' | 'en'; theme?: 'light' | 'dark'; preserveSettings?: boolean; failFirstSync?: boolean; rejectFirstSubmission?: boolean }

export async function mockStudioServer(page: Page, options: MockOptions = {}) {
  const state = { submissions: 0, cancellations: 0, unexpected: [] as string[], requests: [] as string[], writes: [] as { method: string; path: string; body: unknown }[], models: [structuredClone(fixtureModel)], downloads: [] as Download[] };
  const sessions: Session[] = [{ id: 'session-1', title: 'Regression conversation', revision: 0, archived: false, createdAt, updatedAt: createdAt, metadata: { mode: 'text' } }];
  const histories = new Map<string, Message[]>([['session-1', []]]);
  const generations = new Map<string, GenerationRecord[]>([['session-1', []]]);
  let failedSync = false;
  let directory = '/tmp/studio/models';
  let configuration = { defaults: {}, maxModels: 2, maxRequests: 8, memoryBudgetBytes: null, preferRemote: false, localFallback: false };
  await page.addInitScript(({ language, theme, preserveSettings }) => {
    if (preserveSettings && localStorage.getItem('tyloinfer.studio.generation.v1')) return;
    localStorage.setItem('tyloinfer.studio.generation.v1', JSON.stringify({ language, theme }));
  }, { language: options.language ?? 'en', theme: options.theme ?? 'light', preserveSettings: options.preserveSettings ?? false });
  await page.route('**/health', route => route.fulfill({ json: { status: 'ok', server: 'server-id', version: '0.1.0', pid: 1 } }));
  await page.route('**/api/**', async route => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    const method = route.request().method();
    const raw = route.request().postData();
    let body: Record<string, any> = {};
    if (raw && route.request().headers()['content-type']?.includes('application/json')) body = JSON.parse(raw);
    state.requests.push(`${method} ${path}`);
    if (method !== 'GET') state.writes.push({ method, path, body });
    const json = (value: unknown) => route.fulfill({ json: value });
    if (path === '/api/server') return json({ id: 'server-id', version: '0.1.0', listener: { host: '127.0.0.1', port: 5187 }, authentication: false });
    if (path === '/api/voice') return json({ state: 'missing', totalBytes: 1000 });
    if (path === '/api/models/configuration') { if (method === 'PUT') configuration = { ...configuration, ...body }; return json(configuration); }
    if (path === '/api/models' && method === 'GET') return json({ models: state.models });
    if (path === '/api/models' && method === 'POST') { const model = { ...fixtureModel, id: `model-${state.models.length + 1}`, name: body.path.split('/').pop(), state: 'unloaded' as const, settings: {} }; state.models.push(model); return json(model); }
    const modelMatch = /^\/api\/models\/([^/]+)(?:\/(.+))?$/.exec(path);
    if (modelMatch) {
      const model = state.models.find(item => item.id === modelMatch[1]);
      if (!model) return route.fulfill({status:404,json:{error:{code:'model_not_found',message:'Missing model'}}});
      const action = modelMatch[2];
      const runtime = { model: model.id, status: 'ok', max_context: model.settings.contextSize ?? 8192, total_requests: state.submissions, total_prompt_tokens: 40, total_completion_tokens: 10, sampling_defaults: {} };
      if (action === 'status') return json({ ...model, runtime });
      if (action === 'capabilities') return json({ model: model.id, status: 'ok', model_capabilities: { features: { text: true, image_input: false, video_input: false, audio_input: false, audio_output: false, full_duplex: false, mtp: false } }, vision_available: false, mtp_available: false, duplex_available: false });
      if (action === 'configuration') { model.settings = body; return json(model); }
      if (action === 'load' || action === 'unload') { model.state = action === 'load' ? 'loaded' : 'unloaded'; return json(model); }
      if (action === 'deletion') return json({ token: 'deletion-token', bytes: model.bytes, files: [{ path: '/models/model.tq', bytes: model.bytes, modified: 1, inode: 1 }] });
      if (!action && method === 'DELETE') { state.models = state.models.filter(item => item.id !== model.id); return json({ deleted: model.id }); }
      if (action === 'analysis') return json({ config: { model_type: 'fixture' }, tensors: { 'embedding.weight': { shape: [64, 128], dtype: 'F16' } } });
      if (action === 'logs') return json({ logs: [{ time: createdAt, message: 'Model ready' }] });
      if (action === 'cache') return json({ entries: [], bytes: 0 });
      if (action === 'cache/entries') return json({ entries: [], bytes: 0, count: 0, namespaces: [], matched: 0, offset: 0, limit: 50, textSearchUnavailable: false });
      if (!action) return json(model);
    }
    if (path === '/api/resources') return json({ loadedModels: state.models.filter(item => item.state === 'loaded').length, maxModels: 2, reservedMemoryBytes: fixtureModel.bytes, unbudgetedModels: 0, memoryBudgetBytes: null });
    if (path === '/api/metrics') return json({ metrics: [] });
    for (const name of ['nodes', 'aliases', 'profiles', 'keys', 'presets']) if (path === `/api/${name}`) return json({ [name]: [] });
    if (path === '/api/hub/official') return json(officialCatalog);
    if (/^\/api\/hub\/(huggingface|modelscope)$/.test(path)) return json({ models: [repository], next: null });
    if (/^\/api\/hub\/(huggingface|modelscope)\/[^/]+$/.test(path)) return json(repository);
    if (path.startsWith('/api/hub/') && path.endsWith('/readme')) return json({ text: '# Studio Test\n\nA model card.' });
    if (path === '/api/hub/resolve') return json({ provider: repository.provider, repository: repository.repository });
    if (path === '/api/hub/probe') return json({ files: repository.files.map(file => ({path:file.path,reachable:true,status:200,size:file.size,ranges:true})) });
    if (path === '/api/downloads/directory') { if (method === 'PUT') directory = body.path; return json({ directory: { path: directory, availableBytes: 100 * 1024 ** 3 } }); }
    if (path === '/api/downloads/reuse') return json({ files: [] });
    if (path === '/api/downloads') {
      if (method === 'GET') return json({ downloads: state.downloads });
      const download: Download = { id: `download-${state.downloads.length + 1}`, directory: `${directory}/${body.directory}`, source: { provider: body.provider, repository: body.repository, revision: body.revision }, status: 'downloading', bytesDownloaded: 512, totalBytes: 1124, bytesPerSecond: 128, files: repository.files.map(file => ({path:file.path,size:file.size,downloaded:0,complete:false})), error: null, createdAt, updatedAt: createdAt };
      state.downloads.push(download); return json(download);
    }
    const downloadMatch = /^\/api\/downloads\/([^/]+)(?:\/(.+))?$/.exec(path);
    if (downloadMatch) {
      const download = state.downloads.find(item => item.id === downloadMatch[1])!;
      if (downloadMatch[2] === 'events') return route.fulfill({contentType:'text/event-stream',body:`data: ${JSON.stringify({sequence:1,type:'progress',time:createdAt,download})}\n\n`});
      if (downloadMatch[2] === 'cancel') download.status = 'canceled';
      if (downloadMatch[2] === 'retry') download.status = 'queued';
      if (method === 'DELETE') state.downloads = state.downloads.filter(item => item.id !== download.id);
      return json(download);
    }
    if (path === '/api/sessions') {
      if (method === 'GET') return json({sessions});
      const session: Session = { id: `session-${sessions.length + 1}`, title: body.title ?? 'New session', metadata: body.metadata ?? {}, revision: 0, archived: false, createdAt, updatedAt: createdAt };
      sessions.unshift(session); histories.set(session.id,[]); generations.set(session.id,[]); return json(session);
    }
    const sessionMatch = /^\/api\/sessions\/([^/]+)(?:\/(.+))?$/.exec(path);
    if (sessionMatch) {
      const session = sessions.find(item => item.id === sessionMatch[1])!;
      const action = sessionMatch[2];
      if (!action) { if (method === 'PATCH') Object.assign(session,body); if (method === 'DELETE') sessions.splice(sessions.indexOf(session),1); return json(session); }
      if (action === 'messages') {
        if (options.failFirstSync && state.submissions > 0 && !failedSync) { failedSync = true; return route.fulfill({status:503,json:{error:{code:'sync_unavailable',message:'History temporarily unavailable'}}}); }
        return json({messages:histories.get(session.id)});
      }
      if (action === 'requests') return json({requests:generations.get(session.id)});
      if (action === 'rewind') { const messages = histories.get(session.id)!; const position = body.messageId === null ? -1 : messages.findIndex(item => item.id === body.messageId); histories.set(session.id,messages.slice(0,position+1));session.revision++;return json(session); }
      if (action === 'generate') {
        state.submissions++;
        if (options.rejectFirstSubmission && state.submissions === 1) return route.fulfill({status:503,json:{error:{code:'rejected',message:'Request rejected'}}});
        const input = body as GenerationRequest;
        const messages = histories.get(session.id)!;
        const added = input.messages.map((message,index) => ({...message,id:`input-${state.submissions}-${index}`,createdAt}));
        messages.push(...added);session.revision++;
        const accepted = {requestId:input.requestId,session:{...session}};
        const answer: Message = {id:`answer-${state.submissions}`,role:'assistant',content:'A streamed answer with **formatted content**.',createdAt};
        messages.push(answer);session.revision++;
        const request: GenerationRecord = {requestId:input.requestId,model:input.model,state:'completed',inputMessageIds:added.map(item=>item.id),outputMessageIds:[answer.id],createdAt,finishedAt:createdAt};
        generations.get(session.id)!.push(request);
        const events = [['accepted',accepted],['delta',{event:'delta',delta:{content:'A streamed answer with **formatted content**.'}}],['complete',{request,session,messages,result:{output:answer,finishReason:'stop'}}]];
        return route.fulfill({contentType:'text/event-stream',body:events.map(([name,data])=>`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join('')});
      }
    }
    if (path === '/api/media' && method === 'POST') return json({id:'media-1',name:decodeURIComponent(route.request().headers()['x-file-name']??'notes.txt'),mimeType:'text/plain',size:4,createdAt});
    if (path === '/api/media/media-1/metadata') return json({id:'media-1',name:'notes.txt',mimeType:'text/plain',size:4,createdAt});
    if (path === '/api/documents') return json({mediaId:'media-1',text:'note',extractor:'text',pages:null});
    state.unexpected.push(`${method} ${path}`);
    return route.fulfill({status:404,json:{error:{code:'not_mocked',message:path}}});
  });
  return state;
}
