import { useSharedDisplay } from '@shared/presentation';
import { Icon, SectionLabel, TMPanel, EmptyPanel } from '@shared/ui/display';
import { formatNumber } from '@shared/formatters';
import type { ModelCatalog } from '@shared/types/catalog';
import { ModelVendorMark } from '@shared/ui/ModelVendorMark';
import { ModelLoadProgress } from '@shared/features/models/ModelLoadProgress';

/** List adapted runtime instances with their actual residency and load state. */
export function LoadedModels({ catalog, unlistedOnly = false }: { catalog: ModelCatalog; unlistedOnly?: boolean }) {
  const { tr } = useSharedDisplay();
  const { busy, artifacts, availableModelNames, modelFilter, filteredInstances,
    unloadInstance, chooseModelDirectory } = catalog;
  const visible = unlistedOnly ? filteredInstances.filter(instance => !artifacts.some(artifact => artifact.name === instance.model)) : filteredInstances;
  return (
    <>
      <SectionLabel
        title={tr('已加载模型', 'Loaded models')}
        subtitle={tr(`${availableModelNames.length} 个可用于推理`,
          `${availableModelNames.length} available for inference`)}
      />
      {visible.length > 0 ? (
        <TMPanel className="model-catalog-panel loaded-model-panel">
          <div className="model-list">
            {visible.map((instance) => {
              const ready = instance.state === 'ready' || instance.state === 'busy';
              const stateLabel = instance.state === 'loading'
                ? tr('加载中', 'Loading')
                : instance.state === 'unloading'
                  ? tr('卸载中', 'Unloading')
                  : instance.state === 'failed'
                    ? tr('失败', 'Failed')
                    : instance.state === 'busy'
                      ? tr('使用中', 'Busy')
                      : tr('就绪', 'Ready');
              return (
                <div className="model-row" key={instance.id}>
                  <span className={instance.state === 'failed'
                    ? 'model-state failed' : ready ? 'model-state active' : 'model-state'} />
                  <div>
                    <strong>{instance.model}</strong>
                    <small>
                      {stateLabel} · {formatNumber(instance.context_size)} ctx
                      {instance.pinned
                        ? ` · ${tr('固定', 'Pinned')}`
                        : instance.idle_ttl_seconds != null
                          ? ` · TTL ${instance.idle_ttl_seconds}s` : ''}
                    </small>
                    {instance.state === 'loading' && <ModelLoadProgress model={instance.model} artifactId={instance.artifact_id} />}
                  </div>
                  <div className="model-row-actions">
                    <ModelVendorMark name={instance.model} architecture={artifacts.find((item) => item.name === instance.model)?.architecture} />
                    <button type="button" disabled={!ready} onClick={() => catalog.openModelSettings(instance.model)}>
                      {tr('配置', 'Configure')}
                    </button>
                    <button
                      disabled={busy || !ready}
                      onClick={() => void unloadInstance(instance.id)}
                      type="button"
                    >
                      {tr('卸载', 'Unload')}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </TMPanel>
      ) : (
        <EmptyPanel
          icon="memory"
          title={tr(modelFilter ? '没有匹配的已加载模型' : '当前没有已加载模型',
            modelFilter ? 'No loaded model matches' : 'No models loaded')}
          message={tr('从本地检查点加载一个模型后即可开始对话。',
            'Load a local checkpoint to start chatting.')}
          action={
            <button className="primary screen-header-action" disabled={busy}
              onClick={() => void chooseModelDirectory()} type="button">
              <Icon name="folder" size={14} />{tr('添加模型', 'Add model')}
            </button>
          }
        />
      )}
    </>
  );
}
