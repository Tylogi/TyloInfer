import { kvBackend, supportsKvAllocation } from '@contracts/rules/kv';
import { Switch } from '../../primitives/Switch';
import { useSharedDisplay } from '../../primitives/presentation';
import { TMPanel, SettingRow } from '../../primitives/display';
import type { ModelCatalogProps } from './catalog';

export function ModelLoadPolicy({ catalog }: ModelCatalogProps) {
  const { tr } = useSharedDisplay();
  const backend = kvBackend(catalog.runtime?.backend);
  const { loadPinned, setLoadPinned, loadIdleTtl, setLoadIdleTtl } = catalog;
  const artifact = catalog.artifacts.find((item) => item.id === catalog.settingsModel);
  return (
    <TMPanel className="model-catalog-panel model-load-policy">
      <div className="panel-heading">
        <div>
          <h2>{tr('加载策略', 'Load policy')}</h2>
          <p>
            {tr('控制模型的驻留与自动卸载。', 'Control model residency and automatic unloading.')}
          </p>
        </div>
      </div>
      <div className="setting-list model-policy-panel">
        {!!catalog.runtime?.gpu_devices?.length && (
          <SettingRow
            title={tr('计算设备', 'Compute device')}
            detail={tr('选择加载此模型的 GPU。', 'Choose the GPU for this model.')}
            trailing={
              <select
                aria-label={tr('计算设备', 'Compute device')}
                value={catalog.loadDeviceIds[0] ?? ''}
                onChange={(event) => {
                  catalog.setLoadDeviceIds(event.target.value ? [event.target.value] : []);
                }}
              >
                <option value="">{tr('默认 GPU', 'Default GPU')}</option>
                {catalog.runtime.gpu_devices.map((device) => (
                  <option key={device.id} value={device.id}>
                    {`GPU ${device.id} · ${device.name}`}
                  </option>
                ))}
              </select>
            }
          />
        )}
        {(artifact?.jev_weight_policy ??
          (catalog.runtime?.backend === 'cuda' && artifact?.structured_decisions)) && (
          <SettingRow
            title={tr('全部载入显存', 'Load all Jev weights into VRAM')}
            detail={tr(
              '默认在请求期间分配最多两层缓冲，使用空余内存缓存权重，其余从 SSD 读取。开启后全部权重常驻显存。',
              'By default, requests allocate up to two layer buffers, caching weights in spare RAM and reading the rest from SSD. Enable to keep all weights in VRAM.',
            )}
            trailing={
              <Switch
                label={tr('全部载入显存', 'Load all Jev weights into VRAM')}
                checked={catalog.loadContext.jev_weights === 'vram'}
                onCheckedChange={(checked) => {
                  catalog.setLoadContext({
                    ...catalog.loadContext,
                    jev_weights: checked ? 'vram' : 'stream',
                  });
                }}
              />
            }
          />
        )}
        {catalog.runtime?.backend === 'cuda' && artifact?.structured_decisions && (
          <SettingRow
            title={tr('执行优先级', 'Execution priority')}
            detail={tr(
              '主模型优先时，Jev 等待主模型请求完成；Jev 优先时，主模型暂停，Jev 完成后继续。',
              'Primary priority queues Jev until primary requests finish. Jev priority pauses primary requests and resumes them afterward.',
            )}
            trailing={
              <select
                aria-label={tr('执行优先级', 'Execution priority')}
                value={catalog.loadContext.jev_priority ?? 'primary'}
                onChange={(event) => {
                  catalog.setLoadContext({
                    ...catalog.loadContext,
                    jev_priority: event.target.value as 'primary' | 'jev',
                  });
                }}
              >
                <option value="primary">{tr('主模型优先', 'Primary model first')}</option>
                <option value="jev">{tr('Jev 优先', 'Jev first')}</option>
              </select>
            }
          />
        )}
        {artifact?.manual_kv_settings &&
          !artifact.structured_decisions &&
          supportsKvAllocation(backend, 'safe') && (
            <SettingRow
              title={tr('并发上限', 'Concurrent request limit')}
              detail={tr(
                '自动合并同时到达的请求，默认最多 4 路，多余请求排队。',
                'Requests batch automatically, with up to 4 active requests by default. Additional requests wait.',
              )}
              trailing={
                <input
                  type="number"
                  aria-label={tr('并发上限', 'Concurrent request limit')}
                  min={1}
                  max={32}
                  step={1}
                  value={catalog.loadContext.continuous_batching ?? ''}
                  placeholder={tr('默认 4', 'Default 4')}
                  onChange={(event) => {
                    const received = event.currentTarget.value;
                    const count = Number(received);
                    if (received === '' || (Number.isInteger(count) && count >= 1 && count <= 32))
                      catalog.setLoadContext({
                        ...catalog.loadContext,
                        continuous_batching: received === '' ? undefined : count,
                      });
                  }}
                />
              }
            />
          )}
        {artifact?.manual_kv_settings &&
          !artifact.structured_decisions &&
          supportsKvAllocation(backend, 'safe') && (
            <SettingRow
              title={tr('KV 分配模式', 'KV allocation')}
              detail={
                catalog.loadContext.kv_allocation === 'safe'
                  ? tr(
                      '加载时为并发上限预留 KV 空间。稀疏注意力使用 RAM 和显存缓存，其它模型使用显存。',
                      'Reserve KV capacity for the request limit at load. Sparse attention uses RAM and a VRAM cache; other models use VRAM.',
                    )
                  : tr('KV 随实际上下文按需增长。', 'KV grows with the actual context.')
              }
              trailing={
                <select
                  aria-label={tr('KV 分配模式', 'KV allocation')}
                  value={catalog.loadContext.kv_allocation ?? 'streaming'}
                  onChange={(event) => {
                    const value = event.target.value;
                    if (value === 'safe' || value === 'streaming')
                      catalog.setLoadContext({ ...catalog.loadContext, kv_allocation: value });
                  }}
                >
                  <option value="streaming">{tr('流式模式', 'Streaming')}</option>
                  <option value="safe">{tr('安全模式', 'Safe')}</option>
                </select>
              }
            />
          )}
        {catalog.runtime?.backend === 'cuda' && !artifact?.structured_decisions && (
          <SettingRow
            title={tr('确定性模式', 'Deterministic mode')}
            detail={tr(
              '专家计算固定在 GPU 上，MTP 使用固定草稿深度。相同配置下更容易复现贪心输出，速度可能降低。',
              'Run experts on the GPU and fix MTP draft depth for repeatable greedy output with the same settings. This may reduce speed.',
            )}
            trailing={
              <Switch
                label={tr('确定性模式', 'Deterministic mode')}
                checked={catalog.loadContext.deterministic ?? artifact?.deterministic ?? false}
                onCheckedChange={(checked) =>
                  catalog.setLoadContext({ ...catalog.loadContext, deterministic: checked })
                }
              />
            }
          />
        )}
        <SettingRow
          title={tr('固定到内存', 'Pin in memory')}
          detail={tr('跳过 LRU 与空闲卸载', 'Skip LRU and idle eviction')}
          trailing={
            <Switch
              label={tr('固定到内存', 'Pin in memory')}
              checked={loadPinned}
              onCheckedChange={setLoadPinned}
            />
          }
        />
        <SettingRow
          title={tr('空闲卸载', 'Idle unload')}
          detail={
            loadPinned
              ? tr('固定模型不使用 TTL', 'Ignored while pinned')
              : tr('每次使用后重新计时', 'Resets after each use')
          }
          trailing={
            <select
              aria-label={tr('空闲卸载', 'Idle unload')}
              disabled={loadPinned}
              onChange={(event) => {
                setLoadIdleTtl(event.target.value ? Number(event.target.value) : null);
              }}
              value={loadIdleTtl ?? ''}
            >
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
