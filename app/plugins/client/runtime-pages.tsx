import { CacheBrowser } from './cache-browser.tsx';
import React, { useEffect, useState } from 'react';
import { bytes, CoreError, Facts, ResourceDetails } from './page-kit.tsx';
import { ConfirmationDialog } from './shared-primitives.tsx';
function useModelRead(api, method, id, refreshKey, paused = false) {
  const [state, setState] = useState({ value: null, error: null });
  useEffect(() => {
    const controller = new AbortController(); let timer;
    setState({ value: null, error: null });
    async function read() { if (!id || paused) return; try { const value = await api[method](id, controller.signal); if (!controller.signal.aborted) setState({ value, error: null }); } catch (error) { if (!controller.signal.aborted) setState(current => ({ ...current, error })); } finally { if (!controller.signal.aborted) timer = setTimeout(read, 5000); } }
    void read(); return () => { controller.abort(); clearTimeout(timer); };
  }, [api, method, id, refreshKey, paused]);
  return state;
}
export function ModelSelection({ models, selected, onSelect, tr }) {
  return <label>{tr('模型', 'Model')}<select value={selected} onChange={event => onSelect(event.target.value)}><option value="">{tr('选择模型', 'Choose model')}</option>{models.map(model => <option key={model.id} value={model.id}>{model.name} · {model.state}</option>)}</select></label>;
}
export function OverviewContent({ values, models, api, tr, go, refreshKey, selectedModel, selectModel }) {
  const [connection, setConnection] = useState(null); const [error, setError] = useState(null); const [copied, setCopied] = useState('');
  const status = useModelRead(api, 'modelStatus', selectedModel, refreshKey);
  useEffect(() => { const controller = new AbortController(); setConnection(null); void api.connectionInfo(controller.signal).then(value => { if (!controller.signal.aborted) { setConnection(value); setError(null); } }).catch(error => { if (!controller.signal.aborted) setError(error); }); return () => controller.abort(); }, [api, refreshKey]);
  const loaded = models.filter(model => model.state === 'loaded');
  return <><section className="tylo-page-section"><h2>{tr('推理服务', 'Inference service')}</h2><Facts entries={[[tr('已加载模型', 'Loaded models'), loaded.length], [tr('活动请求', 'Active requests'), models.reduce((sum, model) => sum + model.activeRequests, 0)], [tr('服务器版本', 'Server version'), values.server?.value?.version]]} /><button onClick={() => go('models')}>{tr('管理模型', 'Manage models')}</button></section>
    <ModelSelection models={models} selected={selectedModel} onSelect={selectModel} tr={tr} />{status.error && <CoreError error={status.error} />}{status.value && <ResourceDetails value={status.value} />}
    <section className="tylo-page-section"><h2>{tr('请求统计', 'Request statistics')}</h2>{values.metrics?.error ? <CoreError error={values.metrics.error} /> : <ResourceDetails value={values.metrics?.value?.metrics} />}</section>
    {error && <CoreError error={error} />}{connection && <section className="tylo-page-section"><h2>{tr('API 地址', 'API addresses')}</h2>{[['OpenAI', connection.openaiUrl], ['Anthropic', connection.anthropicUrl]].map(([name, url]) => <div key={name}><strong>{name}</strong><code>{url}</code><button onClick={() => void navigator.clipboard.writeText(url).then(() => setCopied(name)).catch(setError)}>{copied === name ? tr('已复制', 'Copied') : tr('复制', 'Copy')}</button></div>)}</section>}
  </>;
}
export function ResourcesContent({ values, models, selectedModel, selectModel, api, write, tr, refreshKey }) {
  const status = useModelRead(api, 'modelStatus', selectedModel, refreshKey);
  const [action, setAction] = useState(null); const [target, setTarget] = useState('0'); const [parameters, setParameters] = useState('{}'); const [error, setError] = useState(null);
  const selected = models.find(model => model.id === selectedModel); const blocked = write.busy || write.unknown || selected?.state !== 'loaded';
  async function submit() { let input = {}; try { input = action === 'trim' ? { target_bytes: Number(target) } : action === 'budget' ? JSON.parse(parameters) : {}; if (!input || typeof input !== 'object' || Array.isArray(input)) throw new Error('Expected a JSON object'); } catch (error) { setError(error); return; } const result = await write.run(() => api.cache(selectedModel, action, input)); if (result) setAction(null); }
  return <><h2>{tr('服务器容量', 'Server capacity')}</h2>{values.resources?.error ? <CoreError error={values.resources.error} /> : <ResourceDetails value={values.resources?.value} />}<ModelSelection models={models} selected={selectedModel} onSelect={selectModel} tr={tr} />{status.error && <CoreError error={status.error} />}{status.value && <ResourceDetails value={status.value.runtime} />}
    <section className="tylo-page-section"><h2>{tr('模型缓存', 'Model cache')}</h2><div className="server-row-actions">{[['clear', '清空缓存', 'Clear cache'], ['trim', '缩减缓存', 'Trim cache'], ['budget', '缓存预算', 'Cache budget'], ['refresh', '刷新缓存', 'Refresh cache']].map(([key, zh, en]) => <button key={key} disabled={blocked} onClick={() => setAction(key)}>{tr(zh, en)}</button>)}</div><p>{tr('预算和上下文配置也可在模型页修改。', 'Budget and context settings are also available on Models.')}</p></section>
    {selected?.source === 'local' && <CacheBrowser api={api} model={selected} write={write} tr={tr} refreshKey={refreshKey} />}
    <ConfirmationDialog open={Boolean(action)} tr={tr} title={tr('修改模型缓存', 'Update model cache')} confirmLabel={tr('确认', 'Confirm')} onCancel={() => setAction(null)} onConfirm={submit} disabled={blocked} danger={action === 'clear'}><p>{selected?.name} · {action}</p>{action === 'trim' && <label>{tr('目标容量（字节）', 'Target size (bytes)')}<input type="number" min="0" value={target} onChange={event => setTarget(event.target.value)} /></label>}{action === 'budget' && <label>{tr('原生缓存预算参数（JSON）', 'Native cache budget parameters (JSON)')}<textarea value={parameters} onChange={event => setParameters(event.target.value)} /></label>}{error && <CoreError error={error} />}</ConfirmationDialog>
  </>;
}
export function LogsContent({ values, models, selectedModel, selectModel, api, tr, refreshKey, logsPaused }) {
  const snapshot = useModelRead(api, 'logs', selectedModel, refreshKey, logsPaused);
  const [tab, setTab] = useState('logs'); const [query, setQuery] = useState(''); const [level, setLevel] = useState(''); const [selected, setSelected] = useState(null); const [error, setError] = useState(null);
  const rows = tab === 'logs' ? snapshot.value?.logs ?? [] : values.metrics?.value?.metrics ?? [];
  const filtered = rows.filter(row => (!level || row.level === level) && JSON.stringify(row).toLowerCase().includes(query.toLowerCase()));
  const exportRows = () => { try { const url = URL.createObjectURL(new Blob([JSON.stringify(filtered, null, 2)], { type: 'application/json' })); const link = document.createElement('a'); link.href = url; link.download = `tyloinfer-${tab}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); } catch (error) { setError(error); } };
  return <><ModelSelection models={models} selected={selectedModel} onSelect={selectModel} tr={tr} /><div className="server-row-actions"><button aria-pressed={tab === 'logs'} onClick={() => { setTab('logs'); setSelected(null); }}>{tr('模型日志', 'Model logs')}</button><button aria-pressed={tab === 'metrics'} onClick={() => { setTab('metrics'); setSelected(null); }}>{tr('请求性能', 'Request metrics')}</button></div><label>{tr('筛选', 'Filter')}<input value={query} onChange={event => setQuery(event.target.value)} /></label><label>{tr('级别', 'Level')}<select value={level} onChange={event => setLevel(event.target.value)}><option value="">{tr('全部', 'All')}</option>{[...new Set(rows.map(row => row.level).filter(Boolean))].map(item => <option key={item}>{item}</option>)}</select></label><button disabled={!filtered.length} onClick={exportRows}>{tr('导出筛选结果', 'Export filtered records')}</button>{snapshot.error && <CoreError error={snapshot.error} />}{values.metrics?.error && <CoreError error={values.metrics.error} />}{error && <CoreError error={error} />}
    <ol className="logs-list">{filtered.map((row, index) => <li key={index}><button onClick={() => setSelected(row)}><span>{row.time ?? row.createdAt ?? row.created_at ?? ''}</span> {row.level ?? ''} {row.message ?? row.text ?? row.modelId ?? row.model_id ?? tr('请求记录', 'Request record')}</button></li>)}</ol>{!filtered.length && <p>{tr('没有记录', 'No records')}</p>}{selected && <section><button onClick={() => setSelected(null)}>{tr('关闭详情', 'Close details')}</button><ResourceDetails value={selected} /></section>}
  </>;
}
