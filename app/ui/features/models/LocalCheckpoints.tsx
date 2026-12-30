import { useId, useState, type CSSProperties } from 'react';
import { useSharedDisplay, useSharedJobStore } from '../../primitives/presentation';
import { ListToolbar } from '../../primitives/ListToolbar';
import { Icon, SectionLabel, TMPanel, EmptyPanel } from '../../primitives/display';
import type { ModelCatalog } from './catalog';
import { ModelVendorMark } from '../../primitives/ModelVendorMark';
import { modelLoadState } from './ModelLoadProgress';
import { ModelLoadProgressView } from './ModelLoadProgressView';
import { formatNumber } from '@contracts/format/numbers';
import { ModelPressureBars } from './ModelMemoryPressure';
import { availableResidentMemory, hasSeparateVram } from '../runtime/memoryArchitecture';
import { ModelDeleteDialog } from './ModelDeleteDialog';
import { availableLoadPools } from '@contracts/rules/memory';
import { serverCapabilities } from '@contracts/api/capabilities';
import { groupCheckpoints } from './checkpointGroups';
import { ggufShard } from '@contracts/catalog/checkpoint';

function countLabel(count: number, noun: string) {
  return `${count} ${noun}${count === 1 ? '' : 's'}`;
}

/** Render catalog artifacts and identify lifecycle actions by artifact ID. */
interface LocalCheckpointsProps {
  catalog: ModelCatalog;
  capabilities?: {
    files?: boolean;
    settings?: boolean;
    deletion?: boolean;
    modelDeletion?: boolean;
    companions?: boolean;
  };
  companionMode?: 'path' | 'registered-id' | 'both';
}

export function LocalCheckpoints({
  catalog,
  capabilities: suppliedCapabilities = {},
  companionMode = 'both',
}: LocalCheckpointsProps) {
  const { tr, readLoadContext } = useSharedDisplay();
  const jobs = useSharedJobStore((state) => state.jobs);
  const {
    runtime,
    artifacts,
    busy,
    instances,
    modelFilter,
    setModelFilter,
    filteredArtifacts,
    unloadInstance,
    loadArtifact,
    chooseModelDirectory,
    openModelFiles,
    prepareModelDeletion,
  } = catalog;
  const capabilities = { ...serverCapabilities(), ...suppliedCapabilities };
  const [status, setStatus] = useState('all');
  const [architecture, setArchitecture] = useState('all');
  const [format, setFormat] = useState('all');
  const [sort, setSort] = useState('recent');
  const [companions, setCompanions] = useState<{
    revision: number;
    values: Record<string, string>;
  }>({
    revision: catalog.connectionRevision,
    values: {},
  });
  const headingId = useId();
  const isComponent = (item: (typeof artifacts)[number]) =>
    !!item.asset_kind && item.asset_kind !== 'model';
  const components = artifacts.filter(isComponent).length;
  const modelCount = artifacts.length - components;
  const companionValues =
    companions.revision === catalog.connectionRevision ? companions.values : {};
  const updateCompanion = (id: string, value: string) => {
    setCompanions((previous) => ({
      revision: catalog.connectionRevision,
      values: {
        ...(previous.revision === catalog.connectionRevision ? previous.values : {}),
        [id]: value,
      },
    }));
  };
  const activeInstances = new Map(
    instances
      .filter((item) => item.state !== 'failed')
      .map((item) => [item.artifact_id ?? item.id, item]),
  );
  const visibleArtifacts = filteredArtifacts
    .filter(
      (item) =>
        (architecture === 'all' || item.architecture === architecture) &&
        (format === 'all' || item.format === format) &&
        (status === 'all' ||
          (status === 'loaded' && activeInstances.has(item.id)) ||
          (status === 'loadable' && item.loadable) ||
          (status === 'incomplete' && !item.complete) ||
          (status === 'components' && isComponent(item)) ||
          (status === 'unavailable' && !item.loadable && !isComponent(item))),
    )
    .sort((a, b) =>
      sort === 'name'
        ? a.name.localeCompare(b.name)
        : sort === 'size'
          ? b.total_bytes - a.total_bytes
          : (Date.parse(b.modified_at) || 0) - (Date.parse(a.modified_at) || 0),
    );
  const families = groupCheckpoints(visibleArtifacts, artifacts);
  const filterCount = [status, architecture, format].filter((value) => value !== 'all').length;
  const separate = hasSeparateVram(runtime);
  const available = availableResidentMemory(runtime);
  const { vram, ram } = availableLoadPools(runtime, catalog.loadDeviceIds);
  const loadMemory = separate ? (vram == null || ram == null ? null : vram + ram) : available;
  const system = separate
    ? {
        memory_pools: [
          { kind: 'vram' as const, capacity_bytes: vram },
          { kind: 'ram' as const, capacity_bytes: ram },
        ],
      }
    : undefined;
  const gib = (bytes?: number | null) =>
    bytes == null ? '—' : `${formatNumber(bytes / 2 ** 30, 1)} GiB`;
  return (
    <>
      <SectionLabel
        title={tr('本地检查点', 'Local checkpoints')}
        subtitle={tr(
          `${modelCount} 个本地模型${components ? ` · ${components} 个配套资产` : ''}`,
          `${countLabel(modelCount, 'local model')}${components ? ` · ${countLabel(components, 'companion asset')}` : ''}`,
        )}
      />
      <ListToolbar
        label={tr('搜索本地检查点', 'Search local checkpoints')}
        placeholder={tr('按模型名称搜索', 'Search model names')}
        query={modelFilter}
        onQueryChange={setModelFilter}
        count={visibleArtifacts.length}
        total={artifacts.length}
        afterFilters={
          !separate && (
            <small className="checkpoint-available-memory">
              {tr('剩余可用内存', 'Remaining available memory')} <span>{gib(available)}</span>
            </small>
          )
        }
        activeFilters={filterCount}
        onReset={() => {
          setModelFilter('');
          setStatus('all');
          setArchitecture('all');
          setFormat('all');
          setSort('recent');
        }}
      >
        <label>
          {tr('模型状态', 'Model status')}
          <select
            aria-label={tr('模型状态', 'Model status')}
            value={status}
            onChange={(event) => {
              setStatus(event.target.value);
            }}
          >
            <option value="all">{tr('全部', 'All')}</option>
            <option value="loaded">{tr('已加载', 'Loaded')}</option>
            <option value="loadable">{tr('可直接加载', 'Loadable')}</option>
            <option value="incomplete">{tr('分片不全', 'Incomplete shards')}</option>
            <option value="unavailable">{tr('不可直接加载', 'Not loadable')}</option>
            <option value="components">{tr('配套资产', 'Companion assets')}</option>
          </select>
        </label>
        <label>
          {tr('架构', 'Architecture')}
          <select
            aria-label={tr('筛选架构', 'Filter architecture')}
            value={architecture}
            onChange={(event) => {
              setArchitecture(event.target.value);
            }}
          >
            <option value="all">{tr('全部', 'All')}</option>
            {[...new Set(artifacts.map((item) => item.architecture).filter(Boolean))]
              .sort()
              .map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
          </select>
        </label>
        <label>
          {tr('格式', 'Format')}
          <select
            aria-label={tr('筛选格式', 'Filter format')}
            value={format}
            onChange={(event) => {
              setFormat(event.target.value);
            }}
          >
            <option value="all">{tr('全部', 'All')}</option>
            <option value="tq">TQ</option>
            <option value="hf">HuggingFace / MLX</option>
            <option value="gguf">GGUF</option>
          </select>
        </label>
        <label>
          {tr('排序', 'Sort')}
          <select
            aria-label={tr('检查点排序', 'Checkpoint sort')}
            value={sort}
            onChange={(event) => {
              setSort(event.target.value);
            }}
          >
            <option value="recent">{tr('最近修改', 'Recently modified')}</option>
            <option value="name">{tr('模型名称', 'Model name')}</option>
            <option value="size">{tr('文件大小', 'File size')}</option>
          </select>
        </label>
      </ListToolbar>
      {visibleArtifacts.length > 0 ? (
        <div className="checkpoint-family-groups">
          {families.map((family, familyIndex) => (
            <TMPanel
              className="model-catalog-panel model-library-panel checkpoint-family-panel"
              key={family.key}
            >
              <header className="checkpoint-family-heading">
                <h3>
                  {family.key === 'jev'
                    ? tr('Jev 决策模型', 'Jev decision models')
                    : family.name || tr('其它', 'Other')}
                </h3>
                <span>
                  {(() => {
                    const count = family.models.reduce(
                      (sum, group) => sum + group.artifacts.filter(isComponent).length,
                      0,
                    );
                    return tr(
                      `${family.count - count} 个版本${count ? ` · ${count} 个配套资产` : ''}`,
                      `${countLabel(family.count - count, 'variant')}${count ? ` · ${countLabel(count, 'companion asset')}` : ''}`,
                    );
                  })()}
                </span>
              </header>
              <div
                className="model-list"
                style={
                  {
                    '--checkpoint-group-rows': family.models
                      .map((group) => `auto repeat(${group.artifacts.length}, minmax(0, 1fr))`)
                      .join(' '),
                  } as CSSProperties
                }
              >
                {family.models.map((group, modelIndex) => (
                  <section
                    className="checkpoint-model-group"
                    key={group.key}
                    aria-labelledby={`${headingId}-${familyIndex}-${modelIndex}`}
                  >
                    <h4
                      className="checkpoint-model-heading"
                      id={`${headingId}-${familyIndex}-${modelIndex}`}
                    >
                      {group.name}
                    </h4>
                    {group.artifacts.map((item) => {
                      const component = isComponent(item);
                      const companion = companionValues[item.id]?.trim();
                      const isCompanionId = artifacts.some(
                        (candidate) => candidate.id === companion,
                      );
                      const linked =
                        component &&
                        group.artifacts.some(
                          (model) =>
                            model.projector_id === item.id || model.mtp_ids?.includes(item.id),
                        );
                      const componentLabel =
                        item.asset_kind === 'mmproj'
                          ? tr('视觉投影', 'Vision projector')
                          : item.asset_kind === 'mtp'
                            ? tr('外置 MTP 头', 'External MTP head')
                            : item.asset_kind === 'engram'
                              ? tr('可独立使用的Engram', 'Independently usable Engram')
                              : item.asset_kind === 'dflash2'
                                ? item.architecture === 'dfly2'
                                  ? tr('DFly2 草稿', 'DFly2 draft')
                                  : item.architecture === 'dspark'
                                    ? tr('DSpark 草稿', 'DSpark draft')
                                    : item.dflash2_target
                                      ? tr('DFlash2 草稿', 'DFlash2 draft')
                                      : tr(
                                          'DFlash2 草稿 · 目标未知',
                                          'DFlash2 draft · Target unknown',
                                        )
                                : tr('可独立使用的PLE', 'Independently usable PLE');
                      const instance = activeInstances.get(item.id);
                      const loaded = Boolean(instance);
                      const { loadJob, loading, preparing } = modelLoadState(
                        jobs,
                        catalog,
                        item,
                        instance,
                      );
                      const showMemory = !loaded && !loading;
                      const placement =
                        instance?.memory?.ram_weight_bytes != null
                          ? instance.memory.ram_weight_bytes > 0
                            ? 'stream'
                            : 'vram'
                          : ((catalog.loadContextForModel?.(item) ?? readLoadContext(item.name))
                              .jev_weights ?? 'stream');
                      const memory = item.structured_decisions
                        ? item.jev_weight_memory
                          ? {
                              total:
                                placement === 'stream'
                                  ? item.jev_weight_memory.stream_vram_bytes +
                                    item.jev_weight_memory.stream_ram_bytes
                                  : item.jev_weight_memory.resident_vram_bytes,
                              vram:
                                placement === 'stream'
                                  ? item.jev_weight_memory.stream_vram_bytes
                                  : item.jev_weight_memory.resident_vram_bytes,
                              ram:
                                placement === 'stream'
                                  ? item.jev_weight_memory.stream_ram_bytes
                                  : 0,
                            }
                          : null
                        : item.estimated_resident_weight_bytes == null
                          ? null
                          : {
                              total: item.estimated_resident_weight_bytes,
                              vram: null,
                              ram: null,
                            };
                      const streamsExperts =
                        showMemory &&
                        item.loadable &&
                        (item.estimated_weight_bytes_by_role?.experts ?? 0) > 0 &&
                        loadMemory != null &&
                        item.estimated_resident_weight_bytes != null &&
                        item.estimated_resident_weight_bytes > loadMemory;
                      const unavailableLabel = item.support_error
                        ? tr('后端暂不支持', 'Backend unsupported')
                        : item.complete && item.format === 'hf'
                          ? tr('需先转换', 'Convert first')
                          : item.missing_shards
                            ? tr('分片不全', 'Incomplete shards')
                            : tr('不可用', 'Invalid');
                      const streamingNotice = tr(
                        '剩余内存不足，超出部分专家会被放入 SSD 进行流式加载推理。',
                        'Insufficient remaining memory. Experts that do not fit will be streamed from SSD during inference.',
                      );
                      return (
                        <div
                          className={component ? 'model-row component-asset-row' : 'model-row'}
                          data-linked={linked || undefined}
                          key={item.id}
                        >
                          <span
                            className={
                              component
                                ? 'model-state'
                                : loaded
                                  ? 'model-state active'
                                  : item.loadable
                                    ? 'model-state'
                                    : 'model-state failed'
                            }
                          />
                          <div className="checkpoint-row-details">
                            <strong>
                              {item.format === 'gguf'
                                ? (ggufShard(item.name)?.stem ?? item.name)
                                : item.name}
                            </strong>
                            {component && (
                              <small className="component-asset-label">
                                <span>{componentLabel}</span>
                                {linked &&
                                  item.asset_kind === 'mmproj' &&
                                  tr(' · 默认随主模型加载', ' · Loads with the model by default')}
                                {linked &&
                                  item.asset_kind === 'mtp' &&
                                  tr(
                                    ' · 仅在主模型没有内置 MTP 时可选',
                                    ' · Optional when no built-in head is present',
                                  )}
                              </small>
                            )}
                            {item.has_native_mtp && <small>{tr('内置 MTP', 'Built-in MTP')}</small>}
                            <small>
                              {gib(item.total_bytes)} ·{' '}
                              {item.missing_shards
                                ? tr(
                                    `${item.shard_count} 个分片，缺 ${item.missing_shards} 片`,
                                    `${item.shard_count} shards, ${item.missing_shards} missing`,
                                  )
                                : tr(
                                    `${item.shard_count} 个分片`,
                                    countLabel(item.shard_count, 'shard'),
                                  )}
                            </small>
                            {!component && (
                              <small>
                                {item.structured_decisions ? (
                                  placement === 'stream' ? (
                                    <>
                                      {tr(
                                        '按需使用 RAM 与 SSD 流式加载',
                                        'Streams from RAM and SSD on demand',
                                      )}
                                    </>
                                  ) : (
                                    <>
                                      {tr('预计显存常驻', 'Estimated resident VRAM')}{' '}
                                      {gib(memory?.vram)}
                                    </>
                                  )
                                ) : (
                                  <>
                                    {tr('预计常驻内存', 'Estimated resident memory')}{' '}
                                    {gib(item.estimated_resident_weight_bytes)}
                                  </>
                                )}
                                {(item.ssd_ple_bytes ?? 0) > 0 &&
                                  ` · SSD PLE ${gib(item.ssd_ple_bytes)}`}
                              </small>
                            )}
                            {instance && (
                              <small className="model-library-runtime">
                                {instance.state === 'busy'
                                  ? tr('使用中', 'Busy')
                                  : instance.state === 'loading'
                                    ? tr('加载中', 'Loading')
                                    : instance.state === 'unloading'
                                      ? tr('卸载中', 'Unloading')
                                      : tr('就绪', 'Ready')}
                                {instance.context_size != null &&
                                  ` · ${formatNumber(instance.context_size)} ctx`}
                                {instance.pinned
                                  ? ` · ${tr('固定', 'Pinned')}`
                                  : instance.idle_ttl_seconds != null
                                    ? ` · TTL ${instance.idle_ttl_seconds}s`
                                    : ''}
                              </small>
                            )}
                            {!loaded && item.gguf_companion_required && (
                              <details className="model-companion-picker">
                                <summary>{tr('Engram 配套文件', 'Engram companion')}</summary>
                                {companionMode !== 'path' && (
                                  <select
                                    aria-label={tr(
                                      `Engram 配套资产：${item.name}`,
                                      `Engram companion: ${item.name}`,
                                    )}
                                    disabled={busy || loading}
                                    value={isCompanionId ? companion : ''}
                                    onChange={(event) => {
                                      updateCompanion(item.id, event.target.value);
                                    }}
                                  >
                                    <option value="">
                                      {tr(
                                        '选择已登记 GGUF 配套资产',
                                        'Select a registered GGUF companion',
                                      )}
                                    </option>
                                    {artifacts
                                      .filter(
                                        (candidate) =>
                                          candidate.id !== item.id &&
                                          candidate.format === 'gguf' &&
                                          candidate.complete === true &&
                                          /^[0-9a-f]{32}$/.test(candidate.id),
                                      )
                                      .map((candidate) => (
                                        <option key={candidate.id} value={candidate.id}>
                                          {candidate.name}
                                        </option>
                                      ))}
                                  </select>
                                )}
                                {companionMode !== 'registered-id' && (
                                  <input
                                    aria-label={tr(
                                      `Engram 路径：${item.name}`,
                                      `Engram path: ${item.name}`,
                                    )}
                                    disabled={busy || loading}
                                    value={
                                      companionMode === 'both' && isCompanionId
                                        ? ''
                                        : (companionValues[item.id] ?? '')
                                    }
                                    placeholder={tr(
                                      '服务端的 GGUF/TQ/MFQ 表文件或 Engram 文件夹',
                                      'Server-side GGUF/TQ/MFQ table file or Engram folder',
                                    )}
                                    onChange={(event) => {
                                      updateCompanion(item.id, event.target.value);
                                    }}
                                  />
                                )}
                              </details>
                            )}
                          </div>
                          {!component && (
                            <div className="local-checkpoint-resources">
                              {!loading && (
                                <div className="local-checkpoint-notice">
                                  {!loaded && !item.loadable && (
                                    <em
                                      className="failed"
                                      id={`checkpoint-unavailable-${item.id}`}
                                      title={item.support_error || item.error || unavailableLabel}
                                    >
                                      {unavailableLabel}
                                    </em>
                                  )}
                                  {streamsExperts && (
                                    <small
                                      className="model-streaming-notice"
                                      id={`expert-streaming-${item.id}`}
                                      title={streamingNotice}
                                    >
                                      {streamingNotice}
                                    </small>
                                  )}
                                </div>
                              )}
                              {loadJob && !preparing && (
                                <ModelLoadProgressView job={loadJob} model={item.name} tr={tr} />
                              )}
                              {showMemory &&
                                !(item.structured_decisions && placement === 'stream') && (
                                  <div className="local-checkpoint-memory">
                                    <ModelPressureBars
                                      weights={memory?.total}
                                      roles={item.estimated_weight_bytes_by_role}
                                      combineMemory={
                                        item.structured_decisions && placement === 'stream'
                                      }
                                      system={system}
                                      available={available}
                                      combineMoe
                                      showDetails={false}
                                      label={tr(
                                        '预计占剩余可用内存',
                                        'Estimated share of remaining available memory',
                                      )}
                                      tr={tr}
                                    />
                                  </div>
                                )}
                            </div>
                          )}
                          <div className="model-row-controls">
                            <div className="model-row-actions">
                              <ModelVendorMark name={item.name} architecture={item.architecture} />
                              {capabilities.files !== false && (
                                <button
                                  className="model-files-action"
                                  disabled={busy}
                                  onClick={() => void openModelFiles(item.id)}
                                  type="button"
                                >
                                  <Icon name="folder" size={13} />
                                  {tr('模型文件', 'Model files')}
                                </button>
                              )}
                              {!component && (
                                <>
                                  {capabilities.settings !== false && (
                                    <button
                                      className="model-settings-action"
                                      aria-label={tr(
                                        `配置模型：${item.name}`,
                                        `Configure model: ${item.name}`,
                                      )}
                                      title={tr('模型设置', 'Model settings')}
                                      disabled={busy || (!item.loadable && !loaded)}
                                      onClick={() => {
                                        catalog.openModelSettings(item.id);
                                      }}
                                      type="button"
                                    >
                                      <Icon name="settings" size={14} />
                                    </button>
                                  )}
                                  {loading ? (
                                    <button
                                      className="model-load-action"
                                      disabled
                                      type="button"
                                      aria-live="polite"
                                    >
                                      {preparing
                                        ? tr('准备中', 'Preparing')
                                        : tr('加载中', 'Loading')}
                                    </button>
                                  ) : instance ? (
                                    <button
                                      className="model-load-action"
                                      disabled={busy || !['ready', 'busy'].includes(instance.state)}
                                      onClick={() => void unloadInstance(instance.id)}
                                      type="button"
                                    >
                                      {tr('卸载', 'Unload')}
                                    </button>
                                  ) : (
                                    <button
                                      className="model-load-action"
                                      disabled={
                                        busy ||
                                        !item.loadable ||
                                        (item.gguf_companion_required &&
                                          !companionValues[item.id]?.trim())
                                      }
                                      title={
                                        !item.loadable
                                          ? item.support_error || item.error || unavailableLabel
                                          : undefined
                                      }
                                      aria-describedby={
                                        !item.loadable
                                          ? `checkpoint-unavailable-${item.id}`
                                          : streamsExperts
                                            ? `expert-streaming-${item.id}`
                                            : undefined
                                      }
                                      onClick={() =>
                                        void (companionValues[item.id]?.trim()
                                          ? loadArtifact(item.id, [
                                              companionValues[item.id]!.trim(),
                                            ])
                                          : loadArtifact(item.id))
                                      }
                                      type="button"
                                    >
                                      {tr('加载', 'Load')}
                                    </button>
                                  )}
                                  <button
                                    className="model-delete-action"
                                    aria-label={tr(
                                      `删除模型：${item.name}`,
                                      `Delete model: ${item.name}`,
                                    )}
                                    disabled={
                                      !capabilities.modelDeletion || busy || loaded || loading
                                    }
                                    title={
                                      !capabilities.modelDeletion
                                        ? tr(
                                            '当前原生服务暂不支持删除模型文件。',
                                            'Deleting model files is unavailable on the native server.',
                                          )
                                        : loaded
                                          ? tr(
                                              '请先卸载模型再删除',
                                              'Unload the model before deleting it',
                                            )
                                          : tr('删除模型', 'Delete model')
                                    }
                                    onClick={() => void prepareModelDeletion(item.id)}
                                    type="button"
                                  >
                                    <Icon name="trash" size={14} />
                                  </button>
                                </>
                              )}
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </section>
                ))}
              </div>
            </TMPanel>
          ))}
        </div>
      ) : (
        <EmptyPanel
          icon="folder"
          title={tr(
            modelFilter || filterCount ? '没有匹配的本地模型' : '还没有本地模型',
            modelFilter || filterCount ? 'No local model matches' : 'No local models yet',
          )}
          message={tr('添加一个模型文件夹即可开始。', 'Add a model folder to get started.')}
          action={
            <button
              className="primary screen-header-action"
              disabled={busy}
              onClick={() => void chooseModelDirectory()}
              type="button"
            >
              <Icon name="folder" size={14} />
              {tr('选择模型文件夹', 'Choose model folder')}
            </button>
          }
        />
      )}
      <ModelDeleteDialog catalog={catalog} />
    </>
  );
}
