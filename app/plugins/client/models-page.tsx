import { ModelActivity } from '@shared/features/runtime/ModelActivity';
import React, { useEffect, useState } from 'react';
import { ConfirmationDialog, Dialog } from './shared-primitives.tsx';
import { ModelSettings } from './model-settings.tsx';
import { bytes, CoreError, ResourceDetails } from './page-kit.tsx';
export function ModelsContent({ state, actions, api, write, refresh, tr, directoryOpen, onDirectoryChange, values }) {
  const [discover, setDiscover] = useState(false); const [plan, setPlan] = useState(null); const [planning, setPlanning] = useState(false);
  const [query, setQuery] = useState(''); const [path, setPath] = useState(''); const [selection, setSelection] = useState(null);
  const [options, setOptions] = useState({}); const [force, setForce] = useState(false); const [details, setDetails] = useState(null); const [error, setError] = useState(null); const [reading, setReading] = useState(false);
  const blocked = Boolean(state.pending || state.uncertainty || write.busy || write.unknown);
  const models = state.models.filter(model => `${model.name} ${model.id}`.toLowerCase().includes(query.toLowerCase()));
  const select = (model, action) => { setOptions({ ...model.settings }); setPlan(null); setSelection({ model, action }); setForce(false); };
  async function inspect(model, kind) { setReading(true); setError(null); try { const value = await api[kind](model.id); setDetails({ model, kind, value }); } catch (error) { setError(error); } finally { setReading(false); } }
  async function submit() { const result = await (selection.action === 'load' ? actions.load(selection.model.id, options) : selection.action === 'unload' ? actions.unload(selection.model.id, force) : actions.configure(selection.model.id, options)); if (result) { setSelection(null); refresh(); } }
  async function register() { const result = await write.run(() => discover ? api.discover(path) : api.register(path)); if (result) { onDirectoryChange(false); setPath(''); } }
  async function remove() { const result = await write.run(() => api.deleteModel(details.model.id, details.value.token)); if (result) setDetails(null); }
  async function estimate() { if (!selection) return; setPlanning(true); setError(null); try { setPlan(await api.loadPlan(selection.model.id, options)); } catch (error) { setError(error); } finally { setPlanning(false); } }
  const profiles = values.profiles?.value?.profiles ?? [];
  return <>
    <label>{tr('筛选模型', 'Filter models')}<input value={query} onChange={event => setQuery(event.target.value)} /></label>
    {state.writeError && <CoreError error={state.writeError} />}{error && <CoreError error={error} />}
    {state.pending && <p role="status">{tr('模型正在更新，正在等待结果…', 'The model is updating. Waiting for the result…')}</p>}
    {state.uncertainty && <div role="alert"><p>{tr('模型请求结果未知。请刷新并核实模型状态。', 'The model request outcome is unknown. Refresh and verify the model state.')}</p><button disabled={!state.uncertainty.reviewed || state.loading} onClick={actions.acknowledge}>{tr('已核实状态', 'I verified the state')}</button></div>}
    <section className="model-list">{models.map(model => <article className="model-row" key={model.id}><div className="checkpoint-row-details"><strong>{model.name}</strong><small>{model.id} · {model.source} · {model.format || '—'} · {bytes(model.bytes)}</small><span>{model.state} · {tr('活动请求', 'Active requests')}: {model.activeRequests}</span>{model.error && <p role="alert">{model.error}</p>}</div><div className="server-row-actions">
      <button disabled={blocked || !['unloaded', 'failed'].includes(model.state)} onClick={() => select(model, 'load')}>{tr('加载', 'Load')}</button>
      <button disabled={blocked || model.state !== 'loaded'} onClick={() => select(model, 'unload')}>{tr('卸载', 'Unload')}</button>
      <button disabled={blocked} onClick={() => select(model, 'configure')}>{tr('配置', 'Configure')}</button>
      <button disabled={reading} onClick={() => void inspect(model, 'files')}>{tr('文件', 'Files')}</button>
      <button disabled={reading} onClick={() => void inspect(model, 'capabilities')}>{tr('能力', 'Capabilities')}</button>
      <button disabled={blocked || reading || model.source !== 'local' || model.state === 'loaded'} onClick={() => void inspect(model, 'deletion')}>{tr('删除', 'Delete')}</button>
    </div></article>)}</section>{!models.length && <p>{tr('没有已登记模型。添加本地路径，或打开下载页。', 'No registered model. Add a local path or open Downloads.')}</p>}
    <ConfirmationDialog open={directoryOpen} tr={tr} title={tr('添加模型', 'Add model')} description={tr('输入模型文件或目录路径。', 'Enter a model file or directory path.')} confirmLabel={tr('登记', 'Register')} onCancel={() => onDirectoryChange(false)} onConfirm={register} disabled={blocked || !path.trim()}><input aria-label={tr('模型路径', 'Model path')} value={path} onChange={event => setPath(event.target.value)} /><label><input type="checkbox" checked={discover} onChange={event => setDiscover(event.target.checked)} />{tr('扫描目录中的全部模型', 'Discover all models in the directory')}</label></ConfirmationDialog>
    <ConfirmationDialog open={Boolean(selection)} tr={tr} title={selection?.model.name || ''} confirmLabel={selection?.action === 'load' ? tr('加载', 'Load') : selection?.action === 'unload' ? tr('卸载', 'Unload') : tr('保存配置', 'Save configuration')} onCancel={() => setSelection(null)} onConfirm={submit} disabled={blocked || planning || selection?.action === 'load' && plan?.usable === false}>
      {state.pending && selection?.action === 'load' && <ModelActivity id={state.pending} read={api.modelStatus} loading />}
      {selection?.action === 'unload' ? <label><input type="checkbox" checked={force} onChange={event => setForce(event.target.checked)} />{tr('中止活动请求并卸载', 'Cancel active requests and unload')}</label> : <><label>{tr('预设', 'Profile')}<select defaultValue="" onChange={event => { const profile = profiles.find(item => item.id === event.target.value); if (profile) setOptions({ ...profile.options }); }}><option value="">{tr('当前配置', 'Current configuration')}</option>{profiles.filter(item => item.modelId === selection?.model.id).map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label><ModelSettings value={options} onChange={value => { setOptions(value); setPlan(null); }} models={state.models.filter(model => model.id !== selection?.model.id)} tr={tr} disabled={blocked} /><button type="button" disabled={planning || blocked} onClick={() => void estimate()}>{tr('估算加载容量', 'Estimate loading memory')}</button>{plan && <ResourceDetails value={plan} />}</>}
    </ConfirmationDialog>
    <Dialog open={Boolean(details)} title={details?.model.name || ''} closeLabel={tr('关闭', 'Close')} onOpenChange={open => { if (!open) setDetails(null); }}><ResourceDetails value={details?.value} />{details?.kind === 'deletion' && <button className="danger" disabled={blocked || !details.value.token} onClick={() => void remove()}>{tr('确认删除以上文件', 'Confirm deletion of these files')}</button>}</Dialog>
  </>;
}
