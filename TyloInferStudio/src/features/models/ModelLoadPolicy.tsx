
import { useSettings } from '../settings/SettingsProvider';
import { TMPanel, SettingRow } from '../../app/display';
import { Switch } from '../../shared/ui/Switch';
import type { useModelCatalog } from './useModelCatalog';


export function ModelLoadPolicy({ catalog }: { catalog: ReturnType<typeof useModelCatalog> }) {
  const { tr } = useSettings();
  const { loadPinned, setLoadPinned, loadIdleTtl, setLoadIdleTtl } = catalog;
  const artifact = catalog.artifacts.find(item => item.name === catalog.settingsModel);
  return (
    <TMPanel className="model-catalog-panel model-load-policy">
      <div className="panel-heading">
        <div>
          <h2>{tr('加载策略', 'Load policy')}</h2>
          <p>{tr('控制模型的驻留与自动卸载。', 'Control model residency and automatic unloading.')}</p>
        </div>
      </div>
      <div className="setting-list model-policy-panel">
        {!!catalog.runtime?.gpu_devices?.length && <SettingRow
          title={tr('计算设备', 'Compute device')}
          detail={tr('选择加载此模型的 GPU。', 'Choose the GPU for this model.')}
          trailing={<select aria-label={tr('计算设备', 'Compute device')}
            value={catalog.loadDeviceIds[0] ?? ''}
            onChange={event => catalog.setLoadDeviceIds(event.target.value ? [event.target.value] : [])}>
            <option value="">{tr('默认 GPU', 'Default GPU')}</option>
            {catalog.runtime.gpu_devices.map(device => <option key={device.id} value={device.id}>
              {`GPU ${device.id} · ${device.name}`}
            </option>)}
          </select>}
        />}
        {(artifact?.jev_weight_policy ?? (catalog.runtime?.backend === 'cuda' && artifact?.structured_decisions)) && <SettingRow
          title={tr('全部载入显存', 'Load all Jev weights into VRAM')}
          detail={tr('默认仅保留两层权重缓冲，按层从 RAM 传入显存。开启后全部权重常驻显存，需要足够的空余显存。',
            'By default, two layer buffers stream weights from RAM. Enable to keep all weights in VRAM; sufficient free VRAM is required.')}
          trailing={<Switch label={tr('全部载入显存', 'Load all Jev weights into VRAM')}
            checked={catalog.loadContext.jev_weights === 'vram'}
            onCheckedChange={checked => catalog.setLoadContext({ ...catalog.loadContext, jev_weights: checked ? 'vram' : 'stream' })} />}
        />}
        {artifact?.manual_kv_settings && <SettingRow
          title={tr('批处理并发数', 'Batch concurrency')}
          detail={tr('当前版本在加载时设置同时生成的请求上限，多余请求排队。留空或填 0 时每次处理一个请求；修改上限需重新加载。', 'Sets the concurrent generation limit at load time; additional requests wait in the queue. Empty or 0 processes one request at a time. Changing the limit requires reloading.')}
          trailing={<input type="number" aria-label={tr('批处理并发数', 'Batch concurrency')}
            min={0} max={2147483647} step={1} value={catalog.loadContext.continuous_batching ?? ''} placeholder={tr('默认 · 单请求', 'Default · Single request')}
            onChange={event => {
              const received = event.currentTarget.value;
              const count = Number(received);
              if (received === '' || Number.isInteger(count) && count >= 0 && count <= 2147483647)
                catalog.setLoadContext({ ...catalog.loadContext, continuous_batching: received === '' ? undefined : count });
            }} />}
        />}
        <SettingRow
          title={tr('固定到内存', 'Pin in memory')}
          detail={tr('跳过 LRU 与空闲卸载', 'Skip LRU and idle eviction')}
          trailing={<Switch label={tr('固定到内存', 'Pin in memory')}
            checked={loadPinned} onCheckedChange={setLoadPinned} />}
        />
        <SettingRow
          title={tr('空闲卸载', 'Idle unload')}
          detail={loadPinned
            ? tr('固定模型不使用 TTL', 'Ignored while pinned')
            : tr('每次使用后重新计时', 'Resets after each use')}
          trailing={
            <select aria-label={tr('空闲卸载', 'Idle unload')} disabled={loadPinned}
              onChange={(event) => setLoadIdleTtl(event.target.value ? Number(event.target.value) : null)}
              value={loadIdleTtl ?? ''}>
              <option value="">{tr('永不', 'Never')}</option>
              <option value="300">5 min</option>
              <option value="900">15 min</option>
              <option value="3600">1 h</option>
            </select>
          }
        />
      </div>
    </TMPanel>
  );
}
