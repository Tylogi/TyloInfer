import React from 'react';
export const numericSettings = [
  ['contextSize', '上下文长度', 'Context length'], ['prefillChunkSize', '预填充块长度', 'Prefill chunk size'],
  ['moeGpuCacheGb', 'MoE 显存缓存（GB）', 'MoE GPU cache (GB)'], ['kvQuantizationBits', 'KV 精度（位）', 'KV precision (bits)'],
  ['kvGpuBudgetBytes', 'KV 显存预算（字节）', 'KV GPU budget (bytes)'], ['kvRamBudgetBytes', 'KV 内存预算（字节）', 'KV RAM budget (bytes)'],
  ['prefixCacheRamBytes', '前缀内存预算（字节）', 'Prefix RAM budget (bytes)'], ['prefixCacheDiskBytes', '前缀磁盘预算（字节）', 'Prefix disk budget (bytes)'],
  ['qsaKvBudgetBytes', 'QSA KV 预算（字节）', 'QSA KV budget (bytes)'], ['qsaKvRamBudgetBytes', 'QSA KV 内存预算（字节）', 'QSA KV RAM budget (bytes)'],
  ['idleTimeoutSeconds', '空闲卸载时间（秒）', 'Idle timeout (seconds)'], ['residentMemoryBytes', '驻留内存预算（字节）', 'Resident memory budget (bytes)'], ['maxContextSize', '上下文上限', 'Maximum context length'], ['reservePercent', '内存保留比例（%）', 'Memory reserve (%)'],
];
export function ModelSettings({ value, onChange, models, tr, disabled }) {
  const set = (key, next) => { const options = { ...value }; if (next === undefined) delete options[key]; else options[key] = next; onChange(options); };
  return <fieldset disabled={disabled} className="tylo-action-body"><legend>{tr('模型配置', 'Model configuration')}</legend>
    {numericSettings.map(([key, zh, en]) => <label key={key}>{tr(zh, en)}<input type="number" min="0" step={['moeGpuCacheGb', 'kvQuantizationBits'].includes(key) ? 'any' : '1'} value={value[key] ?? ''} onChange={event => set(key, event.target.value === '' ? undefined : Number(event.target.value))} placeholder={tr('自动', 'Automatic')} /></label>)}
    <label>{tr('设备 ID（逗号分隔）', 'Device IDs (comma separated)')}<input value={value.deviceIds?.join(', ') || ''} onChange={event => set('deviceIds', event.target.value ? event.target.value.split(',').map(item => item.trim()).filter(Boolean) : undefined)} /></label>
    <label>{tr('KV 存储位置', 'KV placement')}<select value={value.kvPlacement || ''} onChange={event => set('kvPlacement', event.target.value || undefined)}><option value="">{tr('默认', 'Default')}</option>{['auto', 'vram', 'ram', 'auto_ssd'].map(item => <option key={item}>{item}</option>)}</select></label>
    <label>{tr('Engram GGUF 伴随文件（每行一个服务器绝对路径）', 'Engram GGUF companions (one absolute server path per line)')}<textarea value={value.companionPaths?.join('\n') || ''} onChange={event => set('companionPaths', event.target.value.trim() ? event.target.value.split('\n').map(item => item.trim()).filter(Boolean) : undefined)} /></label>
    <label>{tr('草稿模型', 'Draft model')}<select value={value.draftModelId || ''} onChange={event => set('draftModelId', event.target.value || undefined)}><option value="">{tr('无', 'None')}</option>{models.filter(model => model.source === 'local').map(model => <option key={model.id} value={model.id}>{model.name}</option>)}</select></label>
    {[['yarn', 'YaRN 上下文扩展', 'YaRN context extension'], ['prefixCache', '前缀缓存', 'Prefix cache'], ['pinned', '常驻内存', 'Keep loaded'], ['automaticContext', '自动计算上下文', 'Automatic context'], ['kvRamPreallocated', '预分配 KV 内存', 'Preallocate KV RAM'], ['kvVramPreallocated', '预分配 KV 显存', 'Preallocate KV VRAM']].map(([key, zh, en]) => <label key={key}>{tr(zh, en)}<select value={value[key] === undefined ? '' : String(value[key])} onChange={event => set(key, event.target.value === '' ? undefined : event.target.value === 'true')}><option value="">{tr('默认', 'Default')}</option><option value="true">{tr('开启', 'Enabled')}</option><option value="false">{tr('关闭', 'Disabled')}</option></select></label>)}
    {[['kvAllocation', 'KV 分配方式', 'KV allocation', ['dynamic', 'preallocated']], ['qsaMode', 'QSA 模式', 'QSA mode', ['auto', 'legacy', 'fp16', 'affine8', 'tq4']]].map(([key, zh, en, choices]) => <label key={key}>{tr(zh, en)}<select value={value[key] || ''} onChange={event => set(key, event.target.value || undefined)}><option value="">{tr('默认', 'Default')}</option>{choices.map(choice => <option key={choice}>{choice}</option>)}</select></label>)}
  </fieldset>;
}
