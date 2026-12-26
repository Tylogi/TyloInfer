import { freemem, totalmem } from 'node:os';
import { ServerError } from '../errors.ts';
import { nativeKvPrecisions } from './cache-profile.ts';
import { checkpointFile } from './model-files.ts';
import type { Hardware } from '../hardware.ts';
import {
  fixedKvBytes,
  KvBudget,
  rawKvRowBytes,
  validateKvSettings,
  type KvTierBudget,
} from './kv-budget.ts';
import type { CacheProfile, LoadOptions, LoadPlan } from './types.ts';

export class LoadPlanner {
  private inspection: Record<string, unknown>;
  private profile: CacheProfile | null;
  private hardware: Hardware;
  private cuda: boolean;
  private ssdAvailable: number | null;
  private streamExperts: boolean;
  private expertHostLimit: number;
  private streamLayers: boolean;
  private rawInt8: boolean;
  private readonly workspaceOverride?: number;
  constructor(
    inspection: Record<string, unknown>,
    profile: CacheProfile | null,
    hardware: Hardware | undefined,
    cuda: boolean,
    ssdAvailableBytes: number | null = null,
    environment: NodeJS.ProcessEnv = process.env,
  ) {
    this.inspection = inspection;
    this.profile = profile;
    this.cuda = cuda;
    const reserve = cuda ? environment.TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB : undefined;
    if (reserve !== undefined) {
      this.workspaceOverride = Math.floor(Number(reserve) * 1024 ** 3);
      if (
        !reserve.trim() ||
        !Number.isSafeInteger(this.workspaceOverride) ||
        this.workspaceOverride < 0
      )
        throw new ServerError(
          400,
          'invalid_configuration',
          'TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB must be finite and non-negative',
        );
    }
    this.rawInt8 =
      cuda &&
      !environment.TYLOINFER_KV_TURBOQUANT_BITS &&
      ['q8', 'int8'].includes(environment.TYLOINFER_KV_DTYPE ?? '');
    this.ssdAvailable = ssdAvailableBytes;
    // Routed CUDA weights can be read from the checkpoint independently of KV spill.
    this.streamExperts =
      cuda &&
      Array.isArray(inspection.paths) &&
      inspection.paths.some((path) => typeof path === 'string' && checkpointFile(path)) &&
      environment.TYLOINFER_MOE_SSD_EXPERTS !== '0' &&
      !Number(environment.TYLOINFER_MOE_ASSERT_RESIDENT);
    const limit = Number(environment.TYLOINFER_MOE_HOST_CACHE_BYTES);
    this.expertHostLimit = limit > 0 ? limit : Infinity;
    this.streamLayers = cuda && environment.TYLOINFER_LAYER_WEIGHT_STREAMING !== '0';
    this.hardware = hardware ?? {
      cpuName: null,
      cpuCores: null,
      memoryArchitecture: 'unknown',
      host: { totalBytes: totalmem(), availableBytes: freemem() },
      devices: [],
    };
  }
  plan(settings: LoadOptions): LoadPlan {
    if (this.hardware.stale)
      throw new ServerError(503, 'hardware_stale', 'Device memory sample expired');
    const profile = this.profile,
      config = this.object(this.inspection.config),
      text = this.object(config.text_config ?? config),
      budget = new KvBudget(this.inspection, profile);
    const safe = settings.kvAllocation === 'safe';
    if ((safe || settings.kvAllocation === 'streaming') && !this.cuda)
      throw new ServerError(422, 'kv_allocation_unsupported', 'Safe and streaming KV require CUDA');
    const slots = safe ? (settings.maxConcurrentRequests ?? 4) : 1;
    if (safe) {
      const sparse =
        this.inspection.sparse_attention === true ||
        !!text.indexer_head_dim ||
        !!text.index_head_dim;
      settings = { ...settings, kvPlacement: sparse ? 'ram' : 'vram', kvRamPreallocated: true };
    }
    // QSA has its own cache encodings and does not report TurboQuant support.
    const mode = budget.mode(settings, this.cuda);
    const rawKv = profile?.components.filter((item) => item.name === 'raw_kv');
    const packed =
      rawKv?.length &&
      rawKv.every(
        (item) => item.group === 'GQA' && item.head_dimension && item.kv_heads && item.layers,
      );
    const kind = text.model_type ?? config.model_type;
    const decision = this.inspection.structured_decisions === true;
    if (
      mode === 'legacy' &&
      settings.kvQuantizationBits === undefined &&
      nativeKvPrecisions(kind, decision, this.cuda).includes(8) &&
      (!settings.qsaMode || settings.qsaMode === 'legacy') &&
      ((settings.automaticContext && profile?.packed_kv_group) ||
        ((settings.automaticContext || this.rawInt8) && packed))
    )
      settings = { ...settings, kvQuantizationBits: 8 };
    validateKvSettings(kind, settings, this.cuda, decision);
    if (!this.cuda && mode !== 'legacy')
      throw new ServerError(
        422,
        'qsa_cache_unsupported',
        'Encoded QSA cache requires a CUDA runtime',
      );
    // Validate layout before searching: missing metadata is not a low-memory result.
    if (mode !== 'legacy') budget.qsa(1, { ...settings, kvGpuBudgetBytes: undefined }, mode);
    const nativeMaximum = this.number(profile?.max_context ?? text.max_position_embeddings);
    const maximum =
      nativeMaximum === null
        ? (settings.maxContextSize ?? null)
        : Math.min(nativeMaximum, settings.maxContextSize ?? nativeMaximum);
    const precision =
      mode === 'affine8' || mode === 'auto'
        ? 8
        : mode === 'tq4'
          ? 4
          : settings.kvQuantizationBits || 16;
    const storage = this.object(this.inspection.tensors);
    const tensors = Object.entries(storage);
    let weights: number | null = tensors.length ? 0 : null,
      experts = 0;
    for (const [name, value] of tensors) {
      const member = /^(.*\.mlp\.experts\.)\d+\.(.+)$/.exec(name);
      if (member && Object.hasOwn(storage, member[1]! + member[2]!)) continue;
      if (
        /(?:\.associative_memory\.embedding\.weight|\.engram\.embed\.weight|\.position_embedding\.ngram\.shard\.\d+\.(?:weight|scales|biases))$/.test(
          name,
        )
      )
        continue;
      const bytes = this.number(this.object(value).nbytes);
      if (bytes === null) {
        weights = null;
        break;
      }
      weights = (weights ?? 0) + bytes;
      if (/(?:^|\.)(?:experts?[._]|ffn_\w+_exps)/.test(name)) experts += bytes;
    }
    const unified = this.hardware.memoryArchitecture === 'unified';
    const gpu = this.hardware.devices.find(
      (device) => device.id === (settings.deviceIds?.[0] ?? '0'),
    );
    let available = unified ? this.hardware.host.availableBytes : (gpu?.availableBytes ?? null);
    if (settings.residentMemoryBytes !== undefined)
      available =
        available === null
          ? settings.residentMemoryBytes
          : Math.min(available, settings.residentMemoryBytes);
    const reserve = (bytes: number) =>
      Math.max(0, Math.floor((bytes * (100 - (settings.reservePercent ?? 10))) / 100));
    if (available !== null) available = reserve(available);
    const hostAvailable = reserve(this.hardware.host.availableBytes ?? 0);
    const routed = this.hardware.memoryArchitecture === 'discrete' ? experts : 0;
    const gpuExpertCache = Math.min(routed, Math.floor((settings.moeGpuCacheGb ?? 0) * 1024 ** 3));
    const coldExperts = routed - gpuExpertCache;
    const weightMemory = this.cuda ? profile?.weight_memory : undefined;
    if (
      weightMemory &&
      [
        weightMemory.stream_vram_bytes,
        weightMemory.stream_ram_bytes,
        weightMemory.resident_vram_bytes,
      ].some((value) => !Number.isSafeInteger(value) || value < 0)
    )
      throw new ServerError(
        422,
        'weight_memory_unsupported',
        'Invalid streamed weight memory estimate',
      );
    const streamed = this.streamLayers ? weightMemory : undefined;
    const workingWeights =
      weights === null
        ? null
        : (streamed?.stream_vram_bytes ??
          weightMemory?.resident_vram_bytes ??
          weights - coldExperts);
    // Only packed KV and raw QSA go through KvMemoryManager.finalize.
    // Older hosts do not report their defaults. Preserve their previous estimate.
    const managedKv =
      profile?.packed_kv_group ||
      (mode === 'legacy' && rawKv?.some((item) => item.group === 'QSA'));
    const defaults = this.hardware.cudaWorkspace;
    const floor = this.cuda
      ? (this.workspaceOverride ??
        (managedKv ? defaults?.managedKvBytes : defaults?.stagingBytes) ??
        1024 ** 3)
      : 0;
    if (!Number.isSafeInteger(floor) || floor < 0)
      throw new ServerError(422, 'kv_memory_unsupported', 'Invalid native workspace size');
    const workspace = (tokens: number) => {
      if (!this.cuda) return 0;
      const transient = profile?.transient_attention;
      if (!transient) return floor;
      const attention = transient.projection + Math.min(transient.tile, tokens) * transient.score;
      const bytes = tokens * (Math.max(attention, transient.ffn) + transient.output);
      if (!Number.isSafeInteger(bytes))
        throw new ServerError(422, 'kv_memory_unsupported', 'Invalid workspace geometry');
      return Math.max(floor, bytes);
    };
    const deviceState = (context: number) =>
      mode !== 'legacy'
        ? (profile?.fixed_bytes ?? 0) * slots
        : profile?.packed_kv_group
          ? slots *
            profile.fixed_components.reduce(
              (sum, item) => sum + fixedKvBytes(item, precision, context),
              0,
            )
          : 0;
    // File-backed layer images are reclaimable; reserve the bounded staging set.
    const layerStaging = streamed
      ? Math.min(streamed.stream_ram_bytes, streamed.stream_vram_bytes)
      : 0;
    const prefixRam = settings.prefixCache === false ? 0 : (settings.prefixCacheRamBytes ?? 0);
    const reservedRam = layerStaging + (this.streamExperts ? 0 : coldExperts) + prefixRam;
    const ssd = settings.kvPlacement === 'auto_ssd';
    if (settings.kvRamPreallocated === false && !ssd)
      throw new ServerError(422, 'kv_ssd_required', 'Disabling RAM preallocation requires SSD KV');

    const evaluate = (context: number, lowerBound?: KvTierBudget) => {
      let tier: KvTierBudget;
      if (lowerBound) tier = lowerBound;
      else if (mode !== 'legacy') tier = budget.qsa(context, settings, mode);
      else if (this.cuda) tier = budget.checkpoint(context, settings);
      else {
        const bytes = this.components(context, precision).reduce(
          (sum, item) => sum + item.bytes,
          0,
        );
        tier = {
          indexerBytes: 0,
          rawBytes: bytes,
          gpuBudgetBytes: bytes,
          ramRequiredBytes: 0,
          ramWorkingSetBytes: 0,
          ssdCapacityBytes: 0,
          fraction: 1,
          cacheMode: 'legacy',
        };
      }
      if (slots > 1) {
        tier = {
          ...tier,
          indexerBytes: tier.indexerBytes * slots,
          rawBytes: tier.rawBytes * slots,
          gpuBudgetBytes: tier.gpuBudgetBytes * slots,
          ramRequiredBytes: tier.ramRequiredBytes * slots,
          ramWorkingSetBytes: tier.ramWorkingSetBytes * slots,
        };
      }
      const gpuResident =
        (workingWeights ?? 0) + workspace(context) + deviceState(context) + tier.gpuBudgetBytes;
      const hostRoom = Math.max(
        0,
        (unified ? (available ?? 0) - gpuResident : hostAvailable) - reservedRam,
      );
      const ramCap = Math.min(settings.kvRamBudgetBytes ?? hostRoom, hostRoom);
      const ramResident =
        ssd && mode === 'legacy' ? Math.min(tier.ramRequiredBytes, ramCap) : tier.ramRequiredBytes;
      const ssdCapacity = !ssd
        ? 0
        : mode !== 'legacy'
          ? tier.ssdCapacityBytes
          : settings.kvRamPreallocated === false
            ? tier.ramRequiredBytes
            : Math.max(0, tier.ramRequiredBytes - ramResident);
      const ssdRequired =
        ssdCapacity +
        (!ssd ? 0 : mode === 'legacy' ? Math.min(64 * 2 ** 20, tier.rawBytes) : 64 * 2 ** 20);
      const resident = gpuResident + (unified ? ramResident + reservedRam : 0);
      let reason: string | undefined;
      if (available === null) reason = 'device_memory_unavailable';
      else if (resident > available) reason = 'memory_limit';
      else if (
        !unified &&
        this.hardware.host.availableBytes === null &&
        (ramResident + reservedRam > 0 || coldExperts > 0)
      )
        reason = 'host_memory_unavailable';
      else if (!this.streamExperts && coldExperts > Math.min(hostAvailable, this.expertHostLimit))
        reason = 'memory_limit';
      else if (ramResident > ramCap || reservedRam > hostAvailable)
        reason = 'kv_memory_insufficient';
      else if (ssd && this.ssdAvailable === null) reason = 'kv_ssd_unavailable';
      else if (ssd && ssdRequired > this.ssdAvailable!) reason = 'kv_ssd_insufficient';
      // KV and prefix allocations take precedence over reclaimable expert images.
      const expertRamBytes = this.streamExperts
        ? Math.min(coldExperts, this.expertHostLimit, Math.max(0, hostRoom - ramResident))
        : coldExperts;
      return {
        tier,
        resident,
        ramResident,
        ramCap,
        ssdCapacity,
        ssdRequired,
        expertRamBytes,
        reason,
      };
    };
    const capacityErrors = new Set([
      'kv_budget_below_indexer',
      'kv_vram_insufficient',
      'kv_dynamic_unavailable',
    ]);
    const attempt = (context: number) => {
      try {
        return evaluate(context);
      } catch (error) {
        if (error instanceof ServerError && capacityErrors.has(error.code))
          return { reason: error.code };
        throw error;
      }
    };
    const nativeDefault = this.number(this.inspection.default_context_size);
    let context =
        settings.contextSize ??
        (nativeDefault && !settings.automaticContext
          ? Math.min(nativeDefault, maximum ?? nativeDefault)
          : maximum),
      fitted = maximum;
    if (maximum !== null && profile && weights !== null && available !== null) {
      const curved =
        this.cuda &&
        mode === 'legacy' &&
        settings.kvGpuBudgetBytes === undefined &&
        settings.kvAllocation !== 'dynamic' &&
        ['auto', 'auto_ssd'].includes(settings.kvPlacement ?? 'auto');
      if (curved && maximum > 0) {
        const rawComponents = profile.components.filter(
          (item) => item.subgroup !== 'indexer' && !item.name?.startsWith('indexer'),
        );
        const fixedIndexer = profile.fixed_components
          .filter((item) => item.name.startsWith('indexer'))
          .reduce((sum, item) => sum + item.bytes, 0);
        const fixedRaw = profile.packed_kv_group
          ? 0
          : profile.fixed_components.reduce(
              (sum, item) => sum + fixedKvBytes(item, precision) - item.bytes,
              profile.fixed_bytes - fixedIndexer,
            );
        const rowBytes = budget.checkpoint(1, settings).rawBytes - fixedRaw;
        const minimumRow = Math.floor(
          rowBytes / Math.max(1, ...rawComponents.map((item) => item.tokens_per_row)),
        );
        // The resident fraction decreases, but context × fraction has turning points.
        // Interval bounds preserve that policy while discarding ranges that cannot fit.
        const search = (lo: number, hi: number): number => {
          if (!attempt(hi).reason) return hi;
          if (lo === hi) return 0;
          const low = budget.checkpoint(lo, settings);
          const lower = {
            ...low,
            gpuBudgetBytes:
              low.indexerBytes + Math.ceil(low.rawBytes * budget.residentFraction(hi)),
            ramRequiredBytes:
              minimumRow > 0 || low.rawBytes >= hi
                ? Math.max(0, low.rawBytes - Math.ceil(low.rawBytes * low.fraction))
                : 0,
          };
          if (evaluate(lo, lower).reason) return 0;
          const mid = Math.floor((lo + hi) / 2);
          return search(mid + 1, hi) || search(lo, mid);
        };
        fitted = search(1, maximum);
      } else {
        let lo = 0,
          hi = maximum;
        while (lo < hi) {
          const mid = Math.floor((lo + hi + 1) / 2);
          if (!attempt(mid).reason) lo = mid;
          else hi = mid - 1;
        }
        fitted = lo;
      }
      if (settings.automaticContext && settings.contextSize === undefined) context = fitted;
    }
    const estimate =
      context !== null && context > 0 && profile && weights !== null ? attempt(context) : null;
    const values = estimate && 'tier' in estimate ? estimate : null;
    const reason =
      context === null || profile === null || weights === null
        ? 'metadata_unavailable'
        : maximum !== null && context > maximum
          ? 'model_context_limit'
          : context < 1
            ? profile && weights !== null
              ? (attempt(1).reason ?? 'memory_limit')
              : 'memory_limit'
            : estimate?.reason;
    const tier = values?.tier;
    const fixed = context ? deviceState(context) : 0;
    const planned = { ...settings };
    if (tier && this.cuda) {
      // Encoded QSA admits live sessions in the native runtime. A one-session
      // estimate must not become a shared limit for warmup and concurrent requests.
      if (!safe && (mode === 'legacy' || settings.kvGpuBudgetBytes !== undefined))
        planned.kvGpuBudgetBytes = tier.gpuBudgetBytes;
      if (mode === 'legacy' || safe || settings.kvRamBudgetBytes !== undefined)
        planned.kvRamBudgetBytes = Math.min(
          settings.kvRamBudgetBytes ?? values.ramResident,
          values.ramCap,
        );
      if (settings.qsaMode !== undefined) planned.qsaMode = mode;
    }
    return {
      contextSize: context,
      maxContext: fitted,
      precision,
      weightsBytes: weights,
      expertRamBytes: values?.expertRamBytes ?? null,
      expertSsdBytes: values ? coldExperts - values.expertRamBytes : null,
      kvBytes: tier
        ? mode === 'legacy'
          ? fixed + tier.indexerBytes + tier.rawBytes
          : fixed + tier.gpuBudgetBytes + tier.ramRequiredBytes + values.ssdCapacity
        : null,
      gpuBudgetBytes: tier?.gpuBudgetBytes ?? null,
      ramRequiredBytes: tier?.ramRequiredBytes ?? null,
      ramWorkingSetBytes: tier
        ? mode === 'legacy'
          ? values.ramResident
          : tier.ramWorkingSetBytes
        : null,
      ramBudgetBytes: tier ? (planned.kvRamBudgetBytes ?? values.ramResident) : null,
      ssdCapacityBytes: values?.ssdCapacity ?? null,
      ssdRequiredBytes: values?.ssdRequired ?? null,
      ssdAvailableBytes: this.ssdAvailable,
      cacheMode: mode,
      residentBytes: values?.resident ?? null,
      availableBytes: available,
      usable: !reason,
      ...(reason ? { reason } : {}),
      components: !tier
        ? []
        : mode === 'legacy'
          ? this.components(context!, precision).map((item) => ({
              ...item,
              bytes: item.bytes * slots,
            }))
          : [
              { name: 'Fixed state', bytes: fixed },
              { name: 'QSA GPU', bytes: tier.gpuBudgetBytes },
              { name: 'QSA RAM', bytes: tier.ramRequiredBytes },
              { name: 'QSA SSD', bytes: values.ssdCapacity },
            ],
      settings: planned,
    };
  }
  private components(context: number, precision: number): { name: string; bytes: number }[] {
    const profile = this.profile;
    if (!profile) return [];
    const result = profile.fixed_components.map((item) => ({
      name: [item.group, item.name].filter(Boolean).join(' '),
      bytes: fixedKvBytes(item, precision, context),
    }));
    for (const item of profile.components) {
      let rows = this.cuda
        ? Math.ceil(context / item.tokens_per_row)
        : context <= item.active_after
          ? 0
          : context / item.tokens_per_row;
      if (!this.cuda) {
        rows = item.row_rounding === 'floor' ? Math.floor(rows) : Math.ceil(rows);
        rows = Math.max(rows, item.minimum_rows);
        if (item.allocation === 'power_of_two' && rows) rows = 2 ** Math.ceil(Math.log2(rows));
      }
      const width = rawKvRowBytes(item, precision);
      result.push({
        name: [item.group, item.name].filter(Boolean).join(' '),
        bytes: Math.ceil(rows * width),
      });
    }
    return result;
  }
  private object(value: unknown): Record<string, unknown> {
    return value && typeof value === 'object' && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : {};
  }
  private number(value: unknown): number | null {
    return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
  }
}
