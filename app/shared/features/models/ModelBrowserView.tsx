import type { ModelBrowserServices } from '@contracts/services';
import type { Translate } from '@shared/presentation';
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react';

import type {
  HubModelInfo,
  HubMemoryPool,
  HubModelSummary,
  HubModelVariant,
  HubSystemProfile,
  JobResource,
  ModelConfigurationStatus,
  ModelParameterBreakdown,
  ModelAttentionProfile,
  OfficialModelInfo,
  OfficialModelList,
  OfficialModelSource,
} from '@contracts/api';

import { errorMessage } from '@contracts/format/numbers';

import { BackendBadge } from '@shared/features/models/BackendBadge';
import { ModelVendorMark } from '@shared/ui/ModelVendorMark';
import { ModelPressureBars } from '@shared/features/models/ModelMemoryPressure';
import { variantMemoryPressureRows, type PressureRow } from '@contracts/rules/memory';
import { RepositoryFiles } from '@shared/features/models/RepositoryFiles';
import { CommunityModelBrowserView } from '@shared/features/models/CommunityModelBrowserView';
import {
  estimateCacheBytes,
  KvCachePlanner,
  plannedConfiguration,
  withCacheMemory,
} from '@shared/features/models/KvCachePlanner';
import { useSharedJobStore as useJobStore } from '@shared/presentation';
import type { DownloadReuse } from '@contracts/services';
import { downloadPatterns, isSharedEngram } from '@shared/features/models/downloadPatterns';
import type { ServerCapabilities } from '@contracts/api/capabilities';
import { RecommendedModelsView } from '@shared/features/models/RecommendedModelsView';
import { recommendedCatalog } from '@shared/features/models/recommendedModels';
import { repositoryLabel } from '@contracts/catalog/recommended';
import { repositoryKey } from '@contracts/catalog/repository';
import { RepositoryMetadata } from '@shared/repositoryMetadata';

/** The download sources this build can submit jobs for; mirrors the server's submittable kinds. */
const DOWNLOAD_PROVIDERS = ['huggingface', 'modelscope'] as const;

function attentionLabel(profile: ModelAttentionProfile | null | undefined, tr: Translate): string {
  if (!profile) return '--';
  return [
    profile.sparse ? tr('稀疏', 'Sparse') : tr('稠密', 'Dense'),
    ...(profile.compressed ? [tr('压缩', 'Compressed')] : []),
    profile.hybrid ? tr('混合', 'Hybrid') : tr('非混合', 'Non-hybrid'),
  ].join('·');
}
export type ModelBrowserTab = 'official' | 'community' | 'downloads' | 'optimizations';
export interface DownloadOrigin {
  x: number;
  y: number;
}

export interface ModelBrowserProps {
  /** Limits optional browsing resources to those implemented by the connected service. */
  capabilities?: ServerCapabilities;
  jobKinds?: { kind: string }[];
  onError: (message: string) => void;
  onJobCreated: (job: JobResource, origin: DownloadOrigin) => void;
  tab: ModelBrowserTab;
  onTabChange: (tab: ModelBrowserTab) => void;
  downloadQueue?: ReactNode;
  optimizationDownloads?: ReactNode;
  downloadDirectory?: string;
  downloadDirectoryControl?: ReactNode;
  tr: Translate;
}

function formatBytes(value?: number | null): string {
  if (!value) return '—';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let amount = value;
  let unit = 0;
  while (amount >= 1024 && unit < units.length - 1) {
    amount /= 1024;
    unit += 1;
  }
  return `${amount.toFixed(unit < 2 ? 0 : 1)} ${units[unit]}`;
}

function formatCount(value: number | null | undefined): string {
  return value == null
    ? '—'
    : new Intl.NumberFormat(undefined, { notation: 'compact' }).format(value);
}

function formatParameters(value: number): string {
  if (value >= 1e9) return `${(value / 1e9).toFixed(1).replace(/\.0$/, '')}B`;
  if (value >= 1e6) return `${(value / 1e6).toFixed(1).replace(/\.0$/, '')}M`;
  return new Intl.NumberFormat().format(value);
}

function modalityLabels(values: string[], tr: Translate): string {
  const labels: Record<string, string> = {
    text: tr('文本', 'text'),
    image: tr('图像', 'image'),
    video: tr('视频', 'video'),
    audio: tr('音频', 'audio'),
  };
  return values.map((value) => labels[value] || value).join(' · ');
}

interface ParameterValueProps {
  parameters?: ModelParameterBreakdown | null;
  label?: string | null;
  tr: Translate;
}

function ParameterValue({ parameters, label, tr }: ParameterValueProps) {
  if (!parameters) return <>{label || '—'}</>;
  return (
    <>
      {formatParameters(parameters.total)}
      {tr('（', ' (')}
      {formatParameters(parameters.dense)} {tr('稠密', 'dense')}
      {parameters.routed_experts > 0 && (
        <>
          {' '}
          + {formatParameters(parameters.routed_experts)} {tr('路由专家', 'routed experts')}
        </>
      )}
      {parameters.ple > 0 && <> + {formatParameters(parameters.ple)} PLE</>}
      {tr('）', ')')}
    </>
  );
}

interface MtpSupportProps {
  supported?: boolean | null;
  tr: Translate;
}

function MtpSupport({ supported, tr }: MtpSupportProps) {
  return (
    <div className="model-mtp-support">
      <dt>{tr('MTP支持', 'MTP support')}</dt>
      <dd>
        {supported == null ? tr('未确认', 'Unknown') : supported ? tr('是', 'Yes') : tr('否', 'No')}
      </dd>
    </div>
  );
}

function hardwareSummary(system: HubSystemProfile, tr: Translate): string {
  const unified =
    system.memory_pools?.some((pool) => pool.kind === 'uma') ||
    /^Apple M\d+(?: (?:Pro|Max|Ultra))?$/.test(system.cpu_name || '');
  const ram = system.physical_memory_bytes
    ? `${formatBytes(system.physical_memory_bytes).replace(/\.0 /, ' ')} ${unified ? 'URAM' : 'RAM'}`
    : null;
  const gpu = system.gpu_names?.join(' + ');
  if (system.backend === 'metal') {
    const cores = [
      system.cpu_cores && `${system.cpu_cores} CPU`,
      system.gpu_cores && `${system.gpu_cores} GPU`,
    ]
      .filter(Boolean)
      .join(' / ');
    return (
      [system.cpu_name || gpu, cores, ram].filter(Boolean).join(' · ') ||
      tr('硬件信息未上报', 'Hardware details unavailable')
    );
  }
  return (
    [gpu, ram, system.cpu_name].filter(Boolean).join(' · ') ||
    tr('硬件信息未上报', 'Hardware details unavailable')
  );
}

interface MemoryBudgetProps {
  system: HubSystemProfile | undefined;
  tr: Translate;
}

function MemoryBudget({ system, tr }: MemoryBudgetProps) {
  const pools: HubMemoryPool[] = system?.memory_pools?.length
    ? system.memory_pools
    : system
      ? [
          {
            kind: /^Apple M\d+(?: (?:Pro|Max|Ultra))?$/.test(system.cpu_name || '') ? 'uma' : 'ram',
            capacity_bytes: system.physical_memory_bytes,
          },
        ]
      : [];
  return (
    <div className="detected-memory-pools">
      {pools.length ? (
        pools.map((pool, index) => (
          <div
            className="detected-memory-pool"
            key={`${pool.kind}:${index}`}
            title={pool.device || undefined}
          >
            <strong>
              {pool.capacity_bytes
                ? `${(pool.capacity_bytes / 2 ** 30).toFixed(1).replace(/\.0$/, '')} GiB`
                : '—'}{' '}
              {pool.kind === 'uma' ? 'URAM' : pool.kind.toUpperCase()}
            </strong>
            <small
              title={
                pool.bandwidth_bytes_per_second
                  ? tr('规格带宽，非实测吞吐', 'Specified bandwidth, not measured throughput')
                  : undefined
              }
            >
              {pool.bandwidth_bytes_per_second
                ? `${new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 }).format(pool.bandwidth_bytes_per_second / 2 ** 30)} GiB/s`
                : tr('带宽未上报', 'Bandwidth unavailable')}
            </small>
          </div>
        ))
      ) : (
        <strong>—</strong>
      )}
    </div>
  );
}

function formatDate(value?: string | null): string {
  if (!value) return '—';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleDateString();
}

function configurationReasons(status: ModelConfigurationStatus, tr: Translate): string[] {
  return status.reasons.map((reason) => {
    if (reason === 'Configuration requirements could not be determined.')
      return tr('无法确定此配置的资源需求。', reason);
    if (reason === 'Estimated memory requirement exceeds the detected runtime budget.')
      return tr('预计内存需求超出检测到的推理预算。', reason);
    if (
      reason ===
      'Estimated memory requirement exceeds the detected runtime budget, but at least 70% is available.'
    )
      return tr('预计内存需求超出检测到的推理预算，但当前预算已达到需求的 70%。', reason);
    if (reason === 'The detected runtime budget is below 70% of the estimated memory requirement.')
      return tr('检测到的推理预算不足预计内存需求的 70%。', reason);
    if (reason === 'Fits within the detected runtime memory budget.')
      return tr('符合检测到的推理内存预算。', reason);
    if (reason === 'Close other memory-heavy applications before loading.')
      return tr('加载前建议关闭其他占用大量内存的应用。', reason);
    if (reason === 'All published precision tiers fit within the detected runtime memory budget.')
      return tr('所有已发布精度档都符合检测到的推理内存预算。', reason);
    if (
      reason ===
      'More than half of the published precision tiers fit within the detected runtime memory budget.'
    )
      return tr('超过一半的已发布精度档符合检测到的推理内存预算。', reason);
    if (
      reason ===
      'At most half of the published precision tiers fit within the detected runtime memory budget.'
    )
      return tr('不超过一半的已发布精度档符合检测到的推理内存预算。', reason);
    if (
      reason ===
      'The detected runtime memory budget covers at least 70% of the smallest published precision tier.'
    )
      return tr('检测到的推理预算已达到最小精度档内存需求的 70%，请谨慎加载。', reason);
    if (
      reason ===
      'The detected runtime memory budget is below 70% of the smallest published precision tier.'
    )
      return tr('检测到的推理预算不足最小精度档内存需求的 70%。', reason);
    if (
      reason ===
      'All published precision tiers fit fully within the detected runtime memory budget.'
    )
      return tr('所有已发布精度档都可完整常驻于当前推理内存预算。', reason);
    if (
      reason ===
      'More than half of the published precision tiers fit fully within the detected runtime memory budget.'
    )
      return tr('超过一半的已发布精度档可完整常驻于当前推理内存预算。', reason);
    if (
      reason ===
      'At most half of the published precision tiers fit fully within the detected runtime memory budget.'
    )
      return tr('不超过一半的已发布精度档可完整常驻于当前推理内存预算。', reason);
    if (
      reason ===
      'The detected runtime memory budget covers at least 70% of the full-residency requirement for the smallest published precision tier.'
    )
      return tr('当前推理预算已达到最小精度档完整常驻需求的 70%，处于临界区间。', reason);
    if (
      reason ===
      'The detected runtime memory budget is below 70% of the full-residency requirement for the smallest published precision tier.'
    )
      return tr('当前推理预算不足最小精度档完整常驻需求的 70%。', reason);
    if (reason === 'The catalog is available offline; repository metadata could not be refreshed.')
      return tr('官方目录仍可离线浏览，但仓库元数据暂未刷新。', reason);
    if (
      reason === 'GGUF must be converted before the MFQ runtime can load it.' ||
      reason === 'GGUF must be converted before the TyloInfer runtime can load it.'
    )
      return tr(
        'TyloInfer Runtime 加载前需要先转换 GGUF。',
        'GGUF must be converted before the TyloInfer runtime can load it.',
      );
    if (
      reason ===
      'The repository can be downloaded, but direct runtime compatibility has not been verified.'
    )
      return tr('可以下载此仓库，但尚未验证能否由 TyloInfer Runtime 直接加载。', reason);
    if (
      reason === 'This format is not directly loadable by MFQ.' ||
      reason === 'This format is not directly loadable by TyloInfer.'
    )
      return tr(
        'TyloInfer 无法直接加载此格式。',
        'This format is not directly loadable by TyloInfer.',
      );
    if (
      reason === 'This model architecture is not registered in MFQ.' ||
      reason === 'This model architecture is not registered in TyloInfer.'
    )
      return tr(
        'TyloInfer 尚未注册此模型架构。',
        'This model architecture is not registered in TyloInfer.',
      );
    if (reason === 'Runtime compatibility could not be verified from repository metadata.')
      return tr('无法根据仓库元数据验证 TyloInfer Runtime 兼容性。', reason);
    if (
      reason === 'Tensor payload baseline; excludes streamed PLE, KV cache and runtime repacking.'
    )
      return tr(
        '按张量载荷计算权重常驻基线，已扣除流式 PLE；不包含 KV 缓存和运行时重排开销。',
        reason,
      );
    if (
      reason ===
      'Estimated resident weights include a 10% allowance on packed or unclassified weights; exclude streamed PLE, KV, prefix caches and temporary workspaces.'
    )
      return tr(
        '量化或未知布局权重暂加 10% 存储余量，已扣除流式 PLE；KV、前缀缓存和临时工作区另计。',
        reason,
      );
    if (reason === 'File-size estimate with a 10% allowance; tensor metadata is unavailable.')
      return tr('暂按文件大小加 10% 余量估计，尚未取得张量元数据，未扣除 PLE。', reason);
    if (
      reason ===
      "All published precision tiers' estimated resident weights fit within the detected runtime memory budget."
    )
      return tr('所有已发布精度档的预计权重常驻均在当前推理预算以内。', reason);
    if (
      reason ===
      "More than half of the published precision tiers' estimated resident weights fit within the detected runtime memory budget."
    )
      return tr('超过一半的已发布精度档预计权重常驻在当前推理预算以内。', reason);
    if (
      reason ===
      "At most half of the published precision tiers' estimated resident weights fit within the detected runtime memory budget."
    )
      return tr('仅部分已发布精度档的预计权重常驻在当前推理预算以内。', reason);
    if (
      reason ===
      'The detected runtime memory budget covers at least 70% of the estimated resident weight requirement for the smallest published precision tier.'
    )
      return tr('当前推理预算达到最低档预计权重常驻的 70%，处于临界区间。', reason);
    if (
      reason ===
      'The detected runtime memory budget is below 70% of the estimated resident weight requirement for the smallest published precision tier.'
    )
      return tr('当前推理预算不足最低档预计权重常驻的 70%。', reason);
    if (reason === 'File-size estimate; tensor metadata is unavailable.')
      return tr('未读取到张量元数据，暂按文件大小估计权重占用。', reason);
    if (
      reason ===
      "All published precision tiers' weight baselines fit within the detected runtime memory budget."
    )
      return tr('所有已发布精度档的权重基线均在当前推理预算以内。', reason);
    if (
      reason ===
      "More than half of the published precision tiers' weight baselines fit within the detected runtime memory budget."
    )
      return tr('超过一半的已发布精度档权重基线在当前推理预算以内。', reason);
    if (
      reason ===
      "At most half of the published precision tiers' weight baselines fit within the detected runtime memory budget."
    )
      return tr('仅部分已发布精度档的权重基线在当前推理预算以内。', reason);
    if (
      reason ===
      'The detected runtime memory budget covers at least 70% of the weight baseline requirement for the smallest published precision tier.'
    )
      return tr('当前推理预算达到最低档权重基线的 70%，处于临界区间。', reason);
    if (
      reason ===
      'The detected runtime memory budget is below 70% of the weight baseline requirement for the smallest published precision tier.'
    )
      return tr('当前推理预算不足最低档权重基线的 70%。', reason);
    return reason;
  });
}

function safeSegment(value: string): string {
  return value.replace(/[^A-Za-z0-9_.-]+/g, '-').replace(/^-+|-+$/g, '') || 'model';
}

function repositoryDownloadPath(source: Pick<HubModelSummary, 'provider' | 'repo_id'>): string {
  return `models/${source.provider}/${source.repo_id.split('/').map(safeSegment).join('/')}`;
}

interface ConfigurationDetailsProps {
  status: ModelConfigurationStatus;
  planned?: boolean;
  rows?: PressureRow[];
  tr: Translate;
}

function ConfigurationDetails({ status, planned = false, rows, tr }: ConfigurationDetailsProps) {
  if (status.reasons.includes('File-size estimate; tensor metadata is unavailable.')) {
    return (
      <p
        className="model-estimate-note"
        title={tr(
          '尚未扣除文件内的 SSD 流式表，不含运行缓冲区。',
          'Embedded SSD-streamed tables have not been deducted; runtime buffers are excluded.',
        )}
      >
        {tr('占比暂按权重文件大小估算。', 'Share estimated from weight file sizes.')}
      </p>
    );
  }
  if (rows?.some((row) => row.kind !== 'shared')) {
    return (
      <div className="configuration-details">
        {rows.map((row) => (
          <div key={row.kind}>
            <span>
              {row.kind === 'combined'
                ? tr(
                    '最低档预计常驻 / 显存 + 内存容量',
                    'Smallest tier residency / VRAM + RAM capacity',
                  )
                : row.kind === 'vram'
                  ? tr('最低档预计显存常驻 / 显存容量', 'Smallest tier VRAM residency / capacity')
                  : tr('最低档预计 RAM 常驻 / RAM 容量', 'Smallest tier RAM residency / capacity')}
            </span>
            <strong>
              {formatBytes(row.required)} / {formatBytes(row.available)}
            </strong>
          </div>
        ))}
        <p>
          {rows.some((row) => row.kind === 'combined')
            ? tr(
                '常驻权重和已应用的 KV 按显存 + 内存合计容量计算，已扣除 SSD PLE。',
                'Resident weights and applied KV use the combined VRAM + RAM capacity, excluding SSD PLE.',
              )
            : rows.length > 1
              ? tr(
                  '显存按稠密权重和已应用的 KV 计算；RAM 按路由专家和 Embedding 计算。SSD PLE 单独计算。',
                  'VRAM includes dense weights and applied KV; RAM includes routed experts and embedding. SSD PLE is separate.',
                )
              : tr(
                  '显存按整模权重和已应用的 KV 计算，已扣除 SSD PLE。',
                  'VRAM includes model weights and applied KV, excluding SSD PLE.',
                )}
        </p>
      </div>
    );
  }
  return (
    <div
      className={`configuration-details ${status.status} ${status.recommendation.replaceAll('_', '-')}`}
    >
      <div>
        <span>
          {planned
            ? tr('最低档权重 + KV/递推状态', 'Smallest tier weights + KV/recurrent state')
            : tr('最低档权重', 'Smallest tier weights')}
        </span>
        <strong>{formatBytes(status.required_memory_bytes)}</strong>
      </div>
      <div>
        <span>{tr('当前推理预算', 'Detected runtime budget')}</span>
        <strong>{formatBytes(status.available_memory_bytes)}</strong>
      </div>
      <p>{configurationReasons(status, tr).join(' ')}</p>
    </div>
  );
}

interface VariantListProps {
  disabled: boolean;
  onDownload: (variant: HubModelVariant, origin: DownloadOrigin) => void;
  tr: Translate;
  variants: HubModelVariant[];
  cacheBytes?: number;
  system?: HubSystemProfile;
  moe?: boolean;
  reuse?: DownloadReuse;
}

function VariantList({
  disabled,
  onDownload,
  tr,
  variants,
  cacheBytes = 0,
  system,
  moe = false,
  reuse,
}: VariantListProps) {
  if (!variants.length) {
    return (
      <div className="model-browser-empty compact">
        {tr(
          '仓库暂未返回可下载权重。',
          'No downloadable weights were returned by this repository.',
        )}
      </div>
    );
  }
  return (
    <div className="model-variant-list">
      {variants.map((variant) => {
        const hasEngram = variant.files.some(isSharedEngram);
        const reused = variant.files.reduce(
          (total, name) => total + (reuse?.reusableFiles[name] ?? 0),
          0,
        );
        const reusedEngram = variant.files
          .filter(isSharedEngram)
          .reduce((total, name) => total + (reuse?.reusableFiles[name] ?? 0), 0);
        const downloadBytes = Math.max(0, variant.byte_size - reused);
        const downloaded =
          hasEngram && !reuse?.checking && downloadBytes === 0 && variant.byte_size > 0;
        return (
          <div className="model-variant" key={variant.id}>
            <div>
              <strong>{variant.label}</strong>
              <small>
                {variant.precision || variant.format.toUpperCase()} · {tr('文件', 'file')}{' '}
                {formatBytes(variant.byte_size)}
                {(variant.ssd_ple_bytes ?? 0) > 0 &&
                  ` · ${tr('常驻', 'resident')} ${formatBytes(Math.max(0, variant.byte_size - (variant.ssd_ple_bytes ?? 0)))} · SSD PLE ${formatBytes(variant.ssd_ple_bytes)}`}
              </small>
              {hasEngram &&
                (reuse?.checking ? (
                  <small>{tr('正在检查本地文件…', 'Checking local files…')}</small>
                ) : (
                  <div className="model-download-reuse" aria-live="polite">
                    <span>
                      {tr('本次需下载', 'Download needed')}{' '}
                      {downloadBytes === 0 ? '0 B' : formatBytes(downloadBytes)}
                    </span>
                    {reusedEngram > 0 && (
                      <span className="model-engram-reuse">
                        {tr('Engram 可复用', 'Engram reusable')} · {formatBytes(reusedEngram)}
                      </span>
                    )}
                  </div>
                ))}
              {cacheBytes > 0 && (
                <small>
                  {tr('规划 KV/递推状态', 'Planned KV/recurrent state')} {formatBytes(cacheBytes)} ·{' '}
                  {tr('预计总常驻', 'Est. total residency')}{' '}
                  {formatBytes(variant.configuration.required_memory_bytes)}
                </small>
              )}
            </div>
            <ModelPressureBars
              weights={
                variant.estimated_resident_weight_bytes ??
                variant.resident_weight_bytes ??
                (variant.configuration.required_memory_bytes == null
                  ? null
                  : variant.configuration.required_memory_bytes - cacheBytes)
              }
              roles={variant.estimated_weight_bytes_by_role}
              system={system}
              cacheBytes={cacheBytes}
              moe={moe}
              combineMoe
              useTotalCapacity
              showDetails={false}
              available={variant.configuration.available_memory_bytes}
              label={tr('预计占硬件容量', 'Estimated share of hardware capacity')}
              tr={tr}
            />
            <button
              disabled={disabled || downloaded}
              onClick={(event) => {
                const rect = event.currentTarget.getBoundingClientRect();
                onDownload(variant, {
                  x: rect.left + rect.width / 2,
                  y: rect.top + rect.height / 2,
                });
              }}
              type="button"
            >
              {downloaded ? tr('已下载', 'Downloaded') : tr('下载', 'Download')}
            </button>
          </div>
        );
      })}
    </div>
  );
}

type ModelBrowserViewProps = ModelBrowserProps & {
  services: ModelBrowserServices<AbortSignal>;
  autoLoadCatalog?: boolean;
  autoSearch?: boolean;
  allowSourceProbe?: boolean;
  allowRemoteImages?: boolean;
  manualMetadataActions?: boolean;
  actionRevision?: number;
  initialLocalStateReady?: boolean;
};

interface DownloadSource {
  provider: HubModelSummary['provider'];
  repo_id: string;
  revision: string;
}

export function ModelBrowserView({
  capabilities,
  jobKinds,
  onError,
  onJobCreated,
  tab,
  onTabChange,
  downloadQueue,
  optimizationDownloads,
  downloadDirectory,
  downloadDirectoryControl,
  tr,
  services,
  autoLoadCatalog = true,
  autoSearch = true,
  allowSourceProbe = true,
  allowRemoteImages = true,
  manualMetadataActions = false,
  actionRevision = 0,
  initialLocalStateReady = true,
}: ModelBrowserViewProps) {
  const { modelsApi, createJob, useDownloadReuse, openExternal: openStudioExternal } = services;
  const [official, setOfficial] = useState<OfficialModelList | null>(null);
  const [approvals, setApprovals] = useState({
    revision: actionRevision,
    probe: '',
    reuse: { key: '', version: 0 },
  });
  const currentApprovals =
    approvals.revision === actionRevision
      ? approvals
      : { revision: actionRevision, probe: '', reuse: { key: '', version: 0 } };
  const probeApproval = currentApprovals.probe;
  const reuseApproval = currentApprovals.reuse;
  const setProbeApproval = (probe: string) => {
    setApprovals((previous) => ({
      revision: actionRevision,
      probe,
      reuse: previous.revision === actionRevision ? previous.reuse : { key: '', version: 0 },
    }));
  };
  const setReuseApproval = (
    update: (current: { key: string; version: number }) => { key: string; version: number },
  ) => {
    setApprovals((previous) => {
      const current =
        previous.revision === actionRevision ? previous.reuse : { key: '', version: 0 };
      return {
        revision: actionRevision,
        probe: previous.revision === actionRevision ? previous.probe : '',
        reuse: update(current),
      };
    });
  };
  const [probeVersion, setProbeVersion] = useState(0);
  const [officialSelection, setOfficialSelection] = useState<string | null>(
    () => recommendedCatalog([])[0]?.id ?? null,
  );
  const [officialSource, setOfficialSource] = useState<OfficialModelSource | null>(null);
  const [officialSourceInfo, setOfficialSourceInfo] = useState<HubModelInfo | null>(null);
  const [sourceInfoKey, setSourceInfoKey] = useState('');
  const repositoryCache = useMemo(
    () => services.repositoryCache ?? new RepositoryMetadata(modelsApi.hubModelInfo),
    [services.repositoryCache, modelsApi.hubModelInfo],
  );
  const [automaticSource, setAutomaticSource] = useState<OfficialModelSource | null>(null);
  const [communityModel, setCommunityModel] = useState<HubModelInfo | null>(null);
  const [officialLoading, setOfficialLoading] = useState(false);
  const [repositoryError, setRepositoryError] = useState('');
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [catalogError, setCatalogError] = useState('');
  const [downloading, setDownloading] = useState<string | null>(null);
  const [maxWorkers, setMaxWorkers] = useState(8);
  const [plannedContexts, setPlannedContexts] = useState<Record<string, number | undefined>>({});
  const officialRequest = useRef(0);
  const catalogRequest = useRef(0);
  const catalogTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const catalogController = useRef<AbortController | null>(null);
  const sourceProbeRequest = useRef(0);
  const sourceProbePending = useRef(false);
  const repositoryController = useRef<AbortController | null>(null);
  const officialData = official?.data;
  const catalogModels = useMemo(() => recommendedCatalog(officialData ?? []), [officialData]);
  const catalogModelsRef = useRef(catalogModels);
  useEffect(() => {
    catalogModelsRef.current = catalogModels;
  }, [catalogModels]);

  useEffect(
    () => () => {
      repositoryCache.cancelPending();
    },
    [repositoryCache],
  );
  useEffect(() => {
    if (initialLocalStateReady && capabilities?.officialCatalog !== false)
      repositoryCache.preload(catalogModels.flatMap((model) => model.sources));
  }, [catalogModels, repositoryCache, initialLocalStateReady, capabilities?.officialCatalog]);

  const selectedOfficial = useMemo(
    () => catalogModels.find((item) => item.id === officialSelection) ?? catalogModels[0] ?? null,
    [officialSelection, catalogModels],
  );
  const selectedOfficialId = selectedOfficial?.id ?? '';
  const selectedOfficialRef = useRef(selectedOfficial);
  useEffect(() => {
    selectedOfficialRef.current = selectedOfficial;
  }, [selectedOfficial]);
  const selectedSource =
    selectedOfficial?.sources.find(
      (source) =>
        source.provider === officialSource?.provider && source.repo_id === officialSource.repo_id,
    ) ??
    selectedOfficial?.sources.find(
      (source) =>
        source.provider === automaticSource?.provider && source.repo_id === automaticSource.repo_id,
    ) ??
    selectedOfficial?.selected_source ??
    null;
  const sourceProbeKey =
    selectedOfficial?.sources
      .filter((source) => source.available)
      .map((source) => `${source.provider}:${source.repo_id}:${source.revision ?? ''}`)
      .join('|') ?? '';
  const availableOfficialSources = useMemo(
    () => selectedOfficial?.sources.filter((source) => source.available) ?? [],
    [selectedOfficial],
  );
  const hasOfficialSource = officialSource !== null;
  const chooseOfficialSource = useCallback(
    async (source: OfficialModelSource, automatic = false) => {
      const request = ++officialRequest.current;
      repositoryController.current?.abort();
      const controller = new AbortController();
      repositoryController.current = controller;
      if (!automatic) {
        sourceProbeRequest.current += 1;
        setRepositoryError('');
        setOfficialSource(source);
        setOfficialSourceInfo(null);
        setOfficialLoading(true);
      }
      const key = repositoryKey(source);
      const cached = repositoryCache.peek(source);
      if (!source.available) {
        if (!automatic) setOfficialLoading(false);
        return;
      }
      try {
        const info = cached ?? (await repositoryCache.read(source));
        if (request === officialRequest.current) {
          if (automatic) setAutomaticSource(source);
          setOfficialSourceInfo(info);
          setSourceInfoKey(key);
        }
      } catch (cause) {
        if (request === officialRequest.current && !controller.signal.aborted) {
          if (automatic) setAutomaticSource(null);
          setRepositoryError(cause instanceof Error ? cause.message : String(cause));
        }
      } finally {
        if (request === officialRequest.current) setOfficialLoading(false);
      }
    },
    [repositoryCache],
  );

  useEffect(() => {
    const request = ++sourceProbeRequest.current;
    const controller = new AbortController();
    const sources =
      tab === 'official' &&
      allowSourceProbe &&
      (!manualMetadataActions || probeApproval === sourceProbeKey)
        ? availableOfficialSources
        : [];
    sourceProbePending.current = !hasOfficialSource && sources.length >= 2;
    if (hasOfficialSource || sources.length < 2) return;
    void modelsApi
      .probeDownloadSources(
        sources.map(({ provider, repo_id, revision }) => ({ provider, repo_id, revision })),
        controller.signal,
      )
      .then(async (result) => {
        if (request !== sourceProbeRequest.current) return;
        const fastest = result.data
          .filter((item) => item.bytes_per_second > 0)
          .sort((a, b) => b.bytes_per_second - a.bytes_per_second)[0];
        const source = sources.find(
          (item) => item.provider === fastest?.provider && item.repo_id === fastest.repo_id,
        );
        if (source) await chooseOfficialSource(source, true);
      })
      .catch(() => {
        if (request !== sourceProbeRequest.current) return;
        sourceProbePending.current = false;
        const source = selectedOfficialRef.current?.selected_source;
        if (source) void chooseOfficialSource(source, true);
      })
      .finally(() => {
        if (request === sourceProbeRequest.current) {
          sourceProbePending.current = false;
        }
      });
    return () => {
      controller.abort();
      sourceProbePending.current = false;
      sourceProbeRequest.current += 1;
    };
  }, [
    allowSourceProbe,
    availableOfficialSources,
    chooseOfficialSource,
    hasOfficialSource,
    manualMetadataActions,
    modelsApi,
    probeApproval,
    probeVersion,
    sourceProbeKey,
    tab,
  ]);
  const sourceInfoMatches =
    !!officialSourceInfo &&
    officialSourceInfo.provider === selectedSource?.provider &&
    officialSourceInfo?.repo_id === selectedSource?.repo_id &&
    !!selectedSource &&
    sourceInfoKey === repositoryKey(selectedSource);
  const sourceInfoMatchesRef = useRef(sourceInfoMatches);
  const repositoryErrorRef = useRef(repositoryError);
  useEffect(() => {
    sourceInfoMatchesRef.current = sourceInfoMatches;
  }, [sourceInfoMatches]);
  useEffect(() => {
    repositoryErrorRef.current = repositoryError;
  }, [repositoryError]);
  const officialVariants = sourceInfoMatches
    ? officialSourceInfo.variants
    : selectedSource?.provider === selectedOfficial?.selected_source.provider &&
        selectedSource?.repo_id === selectedOfficial?.selected_source.repo_id
      ? (selectedOfficial?.variants ?? [])
      : [];
  const selectedMetadata = sourceInfoMatches
    ? officialSourceInfo
    : selectedSource?.provider === selectedOfficial?.selected_source.provider &&
        selectedSource?.repo_id === selectedOfficial?.selected_source.repo_id
      ? selectedOfficial
      : null;
  const parameters = selectedMetadata?.parameter_breakdown;
  const officialMoe =
    (parameters?.routed_experts ?? 0) > 0 ||
    selectedMetadata?.capabilities?.includes('MoE') === true ||
    selectedOfficial?.capabilities.includes('MoE') === true;
  const mtpSupported = selectedMetadata?.mtp_supported;
  const officialPlanKey = `official:${selectedOfficial?.id}:${selectedSource?.provider}:${selectedSource?.repo_id}`;
  const officialContext = plannedContexts[officialPlanKey];
  const officialCacheBytes =
    selectedMetadata?.cache_profile && officialContext != null
      ? estimateCacheBytes(selectedMetadata.cache_profile, officialContext)
      : 0;
  const plannedOfficialVariants = withCacheMemory(officialVariants, officialCacheBytes);
  const sourceConfiguration = officialVariants[0]?.configuration ?? selectedOfficial?.configuration;
  const officialConfiguration =
    sourceConfiguration && officialCacheBytes > 0
      ? plannedConfiguration(plannedOfficialVariants, sourceConfiguration, tr)
      : sourceConfiguration;
  const communityPlanKey = `community:${communityModel?.provider}:${communityModel?.repo_id}`;
  const communityContext = plannedContexts[communityPlanKey];
  const communityCacheBytes =
    communityModel?.cache_profile && communityContext != null
      ? estimateCacheBytes(communityModel.cache_profile, communityContext)
      : 0;
  const applyPlan = (key: string, context: number | undefined) => {
    setPlannedContexts((current) => ({ ...current, [key]: context }));
  };
  const canDownload = (targetProvider: HubModelSummary['provider']) =>
    (!downloadDirectoryControl || downloadDirectory !== undefined) &&
    DOWNLOAD_PROVIDERS.includes(targetProvider) &&
    (!jobKinds || jobKinds.some((item) => item.kind === `download.${targetProvider}`));
  const downloadRevision = useJobStore((state) =>
    state.jobs
      .filter((job) => job.kind.startsWith('download.'))
      .map((job) => `${job.id}:${job.status}`)
      .join('|'),
  );
  const localDownloadRevision = modelsApi.localOfficialHubModels ? downloadRevision : '';
  const directoryReady = !downloadDirectoryControl || downloadDirectory !== undefined;
  const officialReuseKey = `${officialPlanKey}:${selectedSource?.revision}:${downloadDirectory}`;
  const communityReuseKey = `${communityPlanKey}:${communityModel?.revision}:${downloadDirectory}`;
  const reuseRevision = manualMetadataActions ? String(reuseApproval.version) : downloadRevision;
  const officialReuse = useDownloadReuse(
    capabilities?.downloadReuse !== false &&
      directoryReady &&
      (!manualMetadataActions || reuseApproval.key === officialReuseKey) &&
      selectedSource &&
      officialVariants.some((variant) => variant.files.some(isSharedEngram))
      ? {
          provider: selectedSource.provider,
          repo_id: selectedSource.repo_id,
          revision: selectedSource.revision,
          destination: repositoryDownloadPath(selectedSource),
          download_directory: downloadDirectory,
        }
      : null,
    reuseRevision,
  );
  const communityReuse = useDownloadReuse(
    capabilities?.downloadReuse !== false &&
      directoryReady &&
      (!manualMetadataActions || reuseApproval.key === communityReuseKey) &&
      communityModel &&
      communityModel.variants.some((variant) => variant.files.some(isSharedEngram))
      ? {
          provider: communityModel.provider,
          repo_id: communityModel.repo_id,
          revision: communityModel.revision,
          destination: repositoryDownloadPath(communityModel),
          download_directory: downloadDirectory,
        }
      : null,
    reuseRevision,
  );

  const loadOfficial = useCallback(
    async (refresh = false, localOnly = false) => {
      const request = ++catalogRequest.current;
      if (catalogTimer.current !== null) clearTimeout(catalogTimer.current);
      catalogController.current?.abort();
      const controller = new AbortController();
      catalogController.current = controller;
      async function readCatalog(force: boolean) {
        try {
          const catalog = localOnly
            ? await modelsApi.localOfficialHubModels!(controller.signal)
            : await modelsApi.officialHubModels(force, controller.signal);
          if (request !== catalogRequest.current) return;
          setOfficial(catalog);
          setCatalogError('');
          setOfficialSelection((current) => {
            const next = recommendedCatalog(catalog.data);
            if (next.some((item) => item.id === current)) return current;
            const previous = catalogModelsRef.current.find((item) => item.id === current)
              ?.selected_source.repo_id;
            return (
              next.find((item) => item.sources.some((source) => source.repo_id === previous))?.id ??
              next[0]?.id ??
              null
            );
          });
          if (catalog.refreshing) {
            catalogTimer.current = setTimeout(() => void readCatalog(false), 1000);
          }
        } catch (cause) {
          if (request === catalogRequest.current && !controller.signal.aborted) {
            const message = cause instanceof Error ? cause.message : String(cause);
            setCatalogError(message);
          }
        } finally {
          if (request === catalogRequest.current) setCatalogLoading(false);
        }
      }
      await readCatalog(refresh);
    },
    [modelsApi],
  );

  useEffect(() => {
    if (capabilities?.officialCatalog === false) return;
    if (modelsApi.localOfficialHubModels) {
      if (initialLocalStateReady) void loadOfficial(false, true);
    } else if (autoLoadCatalog) void loadOfficial(false);
  }, [
    actionRevision,
    autoLoadCatalog,
    capabilities?.officialCatalog,
    initialLocalStateReady,
    loadOfficial,
    localDownloadRevision,
    modelsApi.localOfficialHubModels,
  ]);
  useEffect(() => {
    return () => {
      catalogRequest.current += 1;
      officialRequest.current += 1;
      catalogController.current?.abort();
      repositoryController.current?.abort();
      if (catalogTimer.current !== null) clearTimeout(catalogTimer.current);
    };
  }, [capabilities?.officialCatalog]);

  function chooseOfficial(item: OfficialModelInfo) {
    if (item.id === selectedOfficial?.id) return;
    officialRequest.current += 1;
    setOfficialSelection(item.id);
    setOfficialSource(null);
    setAutomaticSource(null);
    setOfficialSourceInfo(null);
    setOfficialLoading(false);
    setRepositoryError('');
  }

  const hasOfficialData = official !== null || Boolean(catalogError);
  useEffect(() => {
    const current = selectedOfficialRef.current;
    if (
      tab === 'official' &&
      hasOfficialData &&
      current &&
      !sourceProbePending.current &&
      !sourceInfoMatchesRef.current &&
      !repositoryErrorRef.current
    ) {
      const source = selectedOfficialRef.current?.selected_source;
      if (source) void chooseOfficialSource(source, true);
    }
    return () => {
      repositoryController.current?.abort();
      officialRequest.current += 1;
    };
  }, [chooseOfficialSource, hasOfficialData, selectedOfficialId, tab]);

  async function download(
    source: DownloadSource,
    variant: HubModelVariant,
    origin: DownloadOrigin,
  ) {
    const marker = `${source.provider}:${source.repo_id}:${variant.id}`;
    setDownloading(marker);
    try {
      const variantPath = safeSegment(variant.label);
      const sharedEngram = variant.files.some(isSharedEngram);
      const created = await createJob(`download.${source.provider}`, {
        repo_id: source.repo_id,
        destination: `${repositoryDownloadPath(source)}${sharedEngram ? '' : `/${variantPath}`}`,
        ...(downloadDirectory ? { download_directory: downloadDirectory } : {}),
        revision: source.revision,
        include: downloadPatterns(variant),
        expected_bytes: variant.byte_size || null,
        max_workers: maxWorkers,
      });
      if (created) onJobCreated(created, origin);
    } catch (cause) {
      onError(errorMessage(cause, tr));
    } finally {
      setDownloading(null);
    }
  }

  const system = official?.system;
  return (
    <section className="model-browser">
      <header className="model-browser-header">
        <h2>{tr('模型浏览器', 'Model browser')}</h2>
        <label className="download-concurrency">
          {tr('最大并发下载上限', 'Maximum concurrent downloads')}
          <select
            aria-label={tr('最大并发下载上限', 'Maximum concurrent downloads')}
            value={maxWorkers}
            onChange={(event) => {
              setMaxWorkers(Number(event.target.value));
            }}
          >
            {[1, 2, 4, 8, 16].map((count) => (
              <option key={count} value={count}>
                {count}
              </option>
            ))}
          </select>
        </label>
        <div className="model-browser-description">
          <p>
            {tr(
              '查找推荐模型或浏览模型仓库。',
              'Find recommended models or browse model repositories.',
            )}
          </p>
          {downloadDirectoryControl}
        </div>
        <div className="model-browser-tabs" role="tablist">
          <button
            aria-selected={tab === 'official'}
            onClick={() => {
              onTabChange('official');
            }}
            role="tab"
            type="button"
          >
            {tr('推荐模型', 'Recommended models')}
          </button>
          <button
            aria-selected={tab === 'community'}
            onClick={() => {
              onTabChange('community');
            }}
            role="tab"
            type="button"
          >
            {tr('模型浏览器', 'Model browser')}
          </button>
          {optimizationDownloads && (
            <button
              aria-selected={tab === 'optimizations'}
              onClick={() => {
                onTabChange('optimizations');
              }}
              role="tab"
              type="button"
            >
              {tr('优化包', 'Optimization packages')}
            </button>
          )}
          <button
            aria-selected={tab === 'downloads'}
            onClick={() => {
              onTabChange('downloads');
            }}
            role="tab"
            type="button"
          >
            {tr('下载队列', 'Download queue')}
          </button>
        </div>
      </header>

      {tab === 'official' && capabilities?.officialCatalog === false ? (
        <p className="model-browser-empty" role="status">
          {tr(
            '当前原生服务暂不提供推荐目录。可在模型浏览器中输入 owner/repo 或仓库链接并下载。',
            'The native server does not provide recommendations. Enter owner/repo or a repository URL in Model browser to download.',
          )}
        </p>
      ) : tab === 'official' ? (
        <>
          <div className="detected-configuration">
            <div>
              <span>{tr('检测到的配置', 'Detected configuration')}</span>
              <div className="detected-hardware-summary">
                <strong>
                  {system ? hardwareSummary(system, tr) : tr('正在检测', 'Detecting')}
                </strong>
                {system && <BackendBadge backend={system.backend} />}
              </div>
            </div>
            <div>
              <span>{tr('硬件容量', 'Hardware capacity')}</span>
              <MemoryBudget system={system || undefined} tr={tr} />
            </div>
            <button
              title={
                manualMetadataActions
                  ? tr(
                      '刷新推荐目录会联网读取模型站点元数据，不会下载权重。',
                      'Refreshing the recommended catalog contacts model hubs for metadata, not weight downloads.',
                    )
                  : undefined
              }
              disabled={catalogLoading || official?.refreshing}
              onClick={() => {
                setCatalogLoading(true);
                setCatalogError('');
                void loadOfficial(true);
              }}
              type="button"
            >
              {catalogLoading || official?.refreshing
                ? tr('刷新中', 'Refreshing')
                : tr('刷新目录', 'Refresh')}
            </button>
          </div>
          <div className="model-browser-layout">
            {catalogError && (
              <p className="recommended-catalog-error" role="alert">
                {catalogError}
              </p>
            )}
            <RecommendedModelsView
              models={catalogModels}
              selected={selectedOfficial?.id}
              onSelect={chooseOfficial}
              tr={tr}
            />
            {selectedOfficial && selectedSource && (
              <aside className="model-detail-panel">
                <div className="model-detail-heading">
                  <div>
                    <small>
                      {repositoryLabel(selectedOfficial) === 'TQ'
                        ? tr('官方 TQ', 'Official TQ')
                        : `GGUF · ${repositoryLabel(selectedOfficial)}`}
                    </small>
                    <h3>{selectedOfficial.name}</h3>
                  </div>
                  <div className="model-identity-trailing">
                    <ModelVendorMark
                      name={selectedOfficial.name}
                      architecture={selectedOfficial.architecture}
                      size={30}
                    />
                  </div>
                </div>
                {officialLoading && (
                  <p className="repository-loading" role="status">
                    {tr('正在读取精度版本与文件大小…', 'Loading precisions and file sizes…')}
                  </p>
                )}
                {repositoryError && (
                  <div className="repository-error" role="alert">
                    <p>{repositoryError}</p>
                    <button type="button" onClick={() => void chooseOfficialSource(selectedSource)}>
                      {tr('重试', 'Retry')}
                    </button>
                  </div>
                )}
                {(selectedOfficial.description_zh || selectedOfficial.description) && (
                  <p>{tr(selectedOfficial.description_zh, selectedOfficial.description)}</p>
                )}
                <section className="recommended-model-info">
                  <h4>{tr('模型信息', 'Model information')}</h4>
                  <dl className="model-metadata-grid">
                    <div>
                      <dt>{tr('架构', 'Architecture')}</dt>
                      <dd>
                        {sourceInfoMatches
                          ? officialSourceInfo.architectures.join(', ') || '—'
                          : selectedOfficial.architecture === 'unknown'
                            ? '—'
                            : selectedOfficial.architecture}
                      </dd>
                    </div>
                    <div className="model-parameter-row">
                      <dt>{tr('参数', 'Parameters')}</dt>
                      <dd>
                        <ParameterValue
                          parameters={parameters}
                          label={
                            sourceInfoMatches && officialSourceInfo?.parameter_count
                              ? formatParameters(officialSourceInfo.parameter_count)
                              : selectedOfficial.parameter_label
                          }
                          tr={tr}
                        />
                      </dd>
                    </div>
                    <div>
                      <dt>{tr('激活参数', 'Active parameters')}</dt>
                      <dd
                        title={tr(
                          '主干每 token 的逻辑激活参数，不含词嵌入、输出词表、视觉编码器与 PLE 查表。',
                          'Logical backbone parameters active per token; excludes vocabulary embeddings/output, vision encoder and PLE lookups.',
                        )}
                      >
                        {parameters?.active != null
                          ? formatParameters(parameters.active)
                          : selectedOfficial.active_parameter_label || '—'}
                      </dd>
                    </div>
                    <div>
                      <dt>{tr('模态', 'Modalities')}</dt>
                      <dd>
                        {modalityLabels(
                          selectedMetadata?.modalities?.length
                            ? selectedMetadata.modalities
                            : selectedOfficial.modalities,
                          tr,
                        )}
                      </dd>
                    </div>
                    <MtpSupport supported={mtpSupported} tr={tr} />
                    <div>
                      <dt>{tr('注意力类型', 'Attention type')}</dt>
                      <dd>{attentionLabel(selectedMetadata?.attention_profile, tr)}</dd>
                    </div>
                  </dl>
                </section>
                <KvCachePlanner
                  key={`kv:${officialPlanKey}`}
                  profile={selectedMetadata?.cache_profile}
                  appliedContext={officialContext}
                  onApply={(context) => {
                    applyPlan(officialPlanKey, context);
                  }}
                  tr={tr}
                />
                <div className="model-download-source-row">
                  <label className="model-source-picker">
                    <span>{tr('下载来源', 'Download source')}</span>
                    <select
                      onChange={(event) => {
                        if (event.target.value === 'auto') {
                          setOfficialSource(null);
                          return;
                        }
                        const source = selectedOfficial.sources[Number(event.target.value)];
                        if (source) void chooseOfficialSource(source);
                      }}
                      value={
                        officialSource
                          ? String(
                              Math.max(
                                0,
                                selectedOfficial.sources.findIndex(
                                  (item) =>
                                    item.provider === selectedSource.provider &&
                                    item.repo_id === selectedSource.repo_id,
                                ),
                              ),
                            )
                          : 'auto'
                      }
                    >
                      <option value="auto">
                        {`${tr('自动', 'Auto')} · ${selectedSource.provider === 'huggingface' ? 'Hugging Face' : 'ModelScope'}`}
                      </option>
                      {selectedOfficial.sources.map((source, index) => (
                        <option
                          disabled={!source.available}
                          key={`${source.provider}:${source.repo_id}`}
                          value={index}
                        >
                          {source.provider === 'huggingface' ? 'Hugging Face' : 'ModelScope'}
                          {source.available ? '' : ` · ${tr('离线', 'unavailable')}`}
                        </option>
                      ))}
                    </select>
                  </label>
                  {manualMetadataActions &&
                    ((allowSourceProbe &&
                      selectedOfficial.sources.filter((source) => source.available).length > 1) ||
                      officialVariants.some((variant) => variant.files.some(isSharedEngram))) && (
                      <div className="server-row-actions">
                        {allowSourceProbe &&
                          selectedOfficial.sources.filter((source) => source.available).length >
                            1 && (
                            <button
                              type="button"
                              disabled={officialLoading}
                              onClick={() => {
                                setOfficialSource(null);
                                setProbeApproval(sourceProbeKey);
                                setProbeVersion((value) => value + 1);
                              }}
                            >
                              {tr('检测下载来源速度', 'Test download sources')}
                            </button>
                          )}
                        {officialVariants.some((variant) => variant.files.some(isSharedEngram)) && (
                          <button
                            type="button"
                            disabled={!directoryReady || officialReuse.checking}
                            onClick={() => {
                              setReuseApproval((current) => ({
                                key: officialReuseKey,
                                version: current.version + 1,
                              }));
                            }}
                          >
                            {tr('检查本地文件复用', 'Check local file reuse')}
                          </button>
                        )}
                      </div>
                    )}
                </div>
                <div className="repository-line">
                  <button
                    onClick={() =>
                      void openStudioExternal(selectedSource.url).catch((cause) => {
                        onError(cause instanceof Error ? cause.message : String(cause));
                      })
                    }
                    type="button"
                  >
                    {selectedSource.repo_id}
                  </button>
                  <span>
                    {officialVariants.length} {tr('个精度版本', 'variants')}
                  </span>
                </div>
                {(!officialLoading || officialVariants.length > 0) &&
                  (!repositoryError || officialVariants.length > 0) && (
                    <VariantList
                      disabled={
                        !selectedSource.available ||
                        !canDownload(selectedSource.provider) ||
                        downloading !== null
                      }
                      onDownload={(variant, origin) =>
                        void download(
                          {
                            provider: selectedSource.provider,
                            repo_id: selectedSource.repo_id,
                            revision: sourceInfoMatches
                              ? officialSourceInfo.revision
                              : selectedSource.revision || selectedOfficial.revision,
                          },
                          variant,
                          origin,
                        )
                      }
                      tr={tr}
                      reuse={officialReuse}
                      variants={plannedOfficialVariants}
                      cacheBytes={officialCacheBytes}
                      system={official?.system}
                      moe={officialMoe}
                    />
                  )}
                {officialConfiguration &&
                  plannedOfficialVariants.some(
                    (variant) =>
                      variant.resident_weight_bytes != null ||
                      variant.estimated_resident_weight_bytes != null ||
                      variant.configuration.required_memory_bytes != null,
                  ) && (
                    <ConfigurationDetails
                      status={officialConfiguration}
                      planned={officialCacheBytes > 0}
                      tr={tr}
                      rows={variantMemoryPressureRows(
                        plannedOfficialVariants[0],
                        official?.system,
                        officialCacheBytes,
                        officialMoe,
                      )}
                    />
                  )}
                {sourceInfoMatches && (
                  <RepositoryFiles
                    key={`${selectedSource.provider}:${selectedSource.repo_id}:${officialSourceInfo.revision}`}
                    expanded
                    files={officialSourceInfo.files}
                    variants={officialSourceInfo.variants}
                    disabled={
                      officialLoading ||
                      !canDownload(selectedSource.provider) ||
                      downloading !== null
                    }
                    tr={tr}
                    onDownload={(files, label, origin) =>
                      void download(
                        officialSourceInfo,
                        {
                          id: label,
                          label,
                          format: 'unknown',
                          files: files.map((file) => file.name),
                          byte_size: files.reduce((sum, file) => sum + file.byte_size, 0),
                          configuration: {
                            status: 'unknown',
                            recommendation: 'unknown',
                            reasons: [],
                          },
                        },
                        origin,
                      )
                    }
                  />
                )}
              </aside>
            )}
          </div>
        </>
      ) : tab === 'optimizations' ? (
        optimizationDownloads
      ) : tab === 'downloads' ? (
        downloadQueue
      ) : null}
      {initialLocalStateReady && (
        <div hidden={tab !== 'community'}>
          <CommunityModelBrowserView
            services={services}
            repositoryCache={repositoryCache}
            autoSearch={autoSearch}
            allowRemoteImages={allowRemoteImages}
            model={communityModel}
            onSelect={setCommunityModel}
            tr={tr}
            backend={system?.backend}
            searchAvailable={capabilities?.hubSearch}
            readmeAvailable={capabilities?.hubReadme}
            variants={
              communityModel ? withCacheMemory(communityModel.variants, communityCacheBytes) : []
            }
            details={
              communityModel && (
                <>
                  <dl className="model-metadata-grid">
                    <div>
                      <dt>{tr('架构', 'Architecture')}</dt>
                      <dd>
                        {communityModel.architectures.join(', ') || tr('未声明', 'Not declared')}
                      </dd>
                    </div>
                    <div className="model-parameter-row">
                      <dt>{tr('参数', 'Parameters')}</dt>
                      <dd>
                        <ParameterValue
                          parameters={communityModel.parameter_breakdown}
                          label={
                            communityModel.parameter_count
                              ? formatParameters(communityModel.parameter_count)
                              : null
                          }
                          tr={tr}
                        />
                      </dd>
                    </div>
                    <div>
                      <dt>{tr('激活参数', 'Active parameters')}</dt>
                      <dd>
                        {communityModel.parameter_breakdown?.active != null
                          ? formatParameters(communityModel.parameter_breakdown.active)
                          : '—'}
                      </dd>
                    </div>
                    <div>
                      <dt>{tr('模态', 'Modalities')}</dt>
                      <dd>
                        {modalityLabels(communityModel.modalities, tr) ||
                          tr('未声明', 'Not declared')}
                      </dd>
                    </div>
                    <MtpSupport supported={communityModel.mtp_supported} tr={tr} />
                    <div>
                      <dt>{tr('注意力类型', 'Attention type')}</dt>
                      <dd>{attentionLabel(communityModel.attention_profile, tr)}</dd>
                    </div>
                    <div>
                      <dt>{tr('下载', 'Downloads')}</dt>
                      <dd>{formatCount(communityModel.downloads)}</dd>
                    </div>
                    <div>
                      <dt>{tr('收藏', 'Likes')}</dt>
                      <dd>{formatCount(communityModel.likes)}</dd>
                    </div>
                    <div>
                      <dt>{tr('发布时间', 'Published')}</dt>
                      <dd>
                        {formatDate(communityModel.published_at || communityModel.updated_at)}
                      </dd>
                    </div>
                  </dl>
                  <KvCachePlanner
                    key={`kv:${communityPlanKey}`}
                    profile={communityModel.cache_profile}
                    appliedContext={communityContext}
                    onApply={(context) => {
                      applyPlan(communityPlanKey, context);
                    }}
                    tr={tr}
                  />
                </>
              )
            }
            renderDownload={(variant) =>
              communityModel && (
                <>
                  {manualMetadataActions &&
                    communityModel.variants.some((item) => item.files.some(isSharedEngram)) && (
                      <button
                        type="button"
                        disabled={!directoryReady || communityReuse.checking}
                        onClick={() => {
                          setReuseApproval((current) => ({
                            key: communityReuseKey,
                            version: current.version + 1,
                          }));
                        }}
                      >
                        {tr('检查本地文件复用', 'Check local file reuse')}
                      </button>
                    )}
                  <VariantList
                    disabled={!canDownload(communityModel.provider) || downloading !== null}
                    onDownload={(selected, origin) =>
                      void download(communityModel, selected, origin)
                    }
                    tr={tr}
                    reuse={communityReuse}
                    variants={[variant]}
                    cacheBytes={communityCacheBytes}
                    system={official?.system}
                    moe={(communityModel.parameter_breakdown?.routed_experts ?? 0) > 0}
                  />
                </>
              )
            }
            files={
              communityModel && (
                <RepositoryFiles
                  key={`${communityModel.provider}:${communityModel.repo_id}:${communityModel.revision}`}
                  files={communityModel.files}
                  variants={communityModel.variants}
                  expanded
                  disabled={!canDownload(communityModel.provider) || downloading !== null}
                  tr={tr}
                  onDownload={(files, label, origin) =>
                    void download(
                      communityModel,
                      {
                        id: label,
                        label,
                        format: 'unknown',
                        files: files.map((file) => file.name),
                        byte_size: files.reduce((sum, file) => sum + file.byte_size, 0),
                        configuration: {
                          status: 'unknown',
                          recommendation: 'unknown',
                          reasons: [],
                        },
                      },
                      origin,
                    )
                  }
                />
              )
            }
          />
        </div>
      )}
    </section>
  );
}
