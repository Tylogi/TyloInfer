import { ModelActivity } from '@shared/features/runtime/ModelActivity';
import { useEffect, useState } from 'react';
import { useRuntime } from '../../app/RuntimeProvider';
import { useSettings } from '../settings/SettingsProvider';
import { ScreenHeader } from '@shared/ui/display';
import { errorMessage, formatNumber } from '@shared/formatters';
import { modelObjects, type ModelMetric } from '../../shared/api/resources/modelObjects';
import { getApiBaseUrl } from '../../shared/api/client';
import { AppearanceControls } from '../../app/AppearanceControls';

export function OverviewPage(){
  const {models,selected,selectedModel,setSelectedModel,runtime,studio,refreshRuntime,connectionRevision,loading}=useRuntime();
  const {tr}=useSettings();
  const [metrics,setMetrics]=useState<ModelMetric[]>([]);
  const [error,setError]=useState('');
  useEffect(()=>{let current=true;void modelObjects.metrics(selectedModel).then(value=>{if(current){setMetrics(value);setError('');}}).catch(cause=>{if(current)setError(errorMessage(cause));});return()=>{current=false;};},[selectedModel,connectionRevision,runtime?.total_requests]);
  const base=(studio?.service_url||getApiBaseUrl()||window.location.origin).replace(/\/$/,'');
  const endpoints=[['OpenAI',`${base}/v1/chat/completions`],['Anthropic',`${base}/v1/messages`],['Model',selectedModel?`${base}/api/models/${encodeURIComponent(selectedModel)}/generate`:'']].filter(([,url])=>url);
  return <section id="dashboard-overview" className="dashboard-view"><ScreenHeader title={tr('概览','Overview')} subtitle={tr('模型状态和生成记录。','Model status and generation history.')} trailing={<><button disabled={loading} onClick={()=>void refreshRuntime(false)}>{tr('刷新','Refresh')}</button><AppearanceControls/></>}/>
    <label className="setting-row"><span>{tr('当前模型','Current model')}</span><select value={selectedModel} onChange={event=>setSelectedModel(event.target.value)}><option value="">{tr('选择模型','Select model')}</option>{models.map(model=><option key={model.id} value={model.id}>{model.name}</option>)}</select></label>
    <p role="status">{selected?`${selected.name} · ${selected.state}`:tr('尚未选择模型','No model selected')}</p>
    {selected?.error&&<p role="alert">{selected.error}</p>}
    <dl className="summary-grid"><div><dt>{tr('活动请求','Active requests')}</dt><dd>{selected?.activeRequests??0}</dd></div><div><dt>{tr('上下文长度','Context length')}</dt><dd>{formatNumber(runtime?.max_context??0)}</dd></div><div><dt>{tr('输入 token','Input tokens')}</dt><dd>{formatNumber(Number(runtime?.total_prompt_tokens??0))}</dd></div><div><dt>{tr('输出 token','Output tokens')}</dt><dd>{formatNumber(Number(runtime?.total_completion_tokens??0))}</dd></div></dl>
    {selected?.state === 'loaded' && <ModelActivity key={`${connectionRevision}:${selectedModel}`} id={selectedModel} read={modelObjects.status} />}
    <h2>{tr('调用地址','Endpoints')}</h2><dl>{endpoints.map(([name,url])=><div className="setting-row" key={name}><dt>{name}</dt><dd className="server-endpoint"><code>{url}</code><button onClick={()=>void navigator.clipboard.writeText(url!).catch(cause=>setError(errorMessage(cause)))}>{tr('复制','Copy')}</button></dd></div>)}</dl>
    <h2>{tr('最近完成的生成','Recent completed generations')}</h2>{error&&<p role="alert">{error}</p>}<table><thead><tr><th>{tr('时间','Time')}</th><th>{tr('输入 token','Input tokens')}</th><th>{tr('输出 token','Output tokens')}</th></tr></thead><tbody>{metrics.map(item=><tr key={item.id}><td>{new Date(item.createdAt).toLocaleString()}</td><td>{item.usage?.prompt_tokens??'—'}</td><td>{item.usage?.completion_tokens??'—'}</td></tr>)}</tbody></table>
  </section>;
}
