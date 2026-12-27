import { dirname } from 'node:path';
import { SharedRead } from '../../shared/inference/wait.ts';
import type { Model } from '../../shared/inference/models/model.ts';
import type { InferenceService } from '../../shared/inference/service.ts';
import { Directories } from '../../shared/inference/directories.ts';
import { ResourceMonitor } from '../../shared/inference/monitor.ts';
import {
  analysisView,
  artifactView,
  nativeCacheProfile,
  record,
} from '../../contracts/format/native.ts';
import {
  hasRuntime,
  instanceView,
  selectRuntime,
  statusView,
} from '../../contracts/format/runtime.ts';
import { servingView, resourceView } from '../../contracts/format/telemetry.ts';
import { directoryView } from '../../contracts/format/directories.ts';
import { memoryPolicyView } from '../../contracts/format/policy.ts';
import { RuntimeCapabilityCache } from '../../shared/inference/runtime-capability-cache.ts';
import type { StudioValues, StudioParams } from '../../contracts/rpc/schema.ts';

export function studioReads(inference: InferenceService) {
  const startedAt = new Date().toISOString();
  const directories = new Directories(() => inference.models.options.roots);
  const monitor = new ResourceMonitor();
  // Share a scan between the analysis and profile panels. Do not retain every
  // checkpoint's tensor table and expert list for the lifetime of the plugin.
  const pending = new Map<string, SharedRead<Record<string, unknown>>>();
  let recent: { id: string; details: Record<string, unknown> } | undefined;
  let expires: ReturnType<typeof setTimeout> | undefined;
  const inspection = (model: Model, signal?: AbortSignal, refresh = false) => {
    signal?.throwIfAborted();
    const id = model.id;
    if (!refresh && recent?.id === id) return recent.details;
    let sample = pending.get(id);
    if (!sample) {
      if (recent?.id === id) recent = undefined;
      const release = () => {
        if (pending.get(id) === sample) pending.delete(id);
      };
      sample = new SharedRead(async (shared) => {
        const details = await model.analysis(shared);
        shared.throwIfAborted();
        release();
        recent = { id, details };
        clearTimeout(expires);
        expires = setTimeout(() => {
          recent = undefined;
        }, 60_000);
        expires.unref();
        return details;
      }, release);
      pending.set(id, sample);
    }
    return sample.wait(signal);
  };
  let hw: { until: number; value: ReturnType<InferenceService['hardware']> } | undefined;
  const hardware = () => {
    if (inference.models.options.host) return inference.hardware();
    if (!hw || hw.until < Date.now()) {
      const value = inference.hardware();
      hw = { until: Date.now() + 1000, value };
      value.catch(() => {
        if (hw?.value === value) hw = undefined;
      });
    }
    return hw.value;
  };
  const capabilities = new RuntimeCapabilityCache();
  const statuses = async (signal?: AbortSignal) => {
    const list = await inference.models.list({}, signal);
    const states = await Promise.all(
      list.filter(hasRuntime).map(async (m) => {
        const model = await inference.models.get(m.id, signal);
        return capabilities.merge(
          await model.status(signal),
          (shared) => model.capabilities(shared),
          signal,
        );
      }),
    );
    return states.filter(hasRuntime);
  };
  return {
    hardware,
    policy: () => inference.models.policy.snapshot(),
    memory_policy: async (_p, signal) =>
      memoryPolicyView(
        inference.models.policy.snapshot(),
        await hardware(),
        await statuses(signal),
      ),
    status: async (p, signal) => {
      const [models, h] = await Promise.all([statuses(signal), hardware()]);
      const selected = selectRuntime(models, p.model);
      return {
        ...statusView(selected, h),
        source: 'native-instances' as const,
        active_requests: models.reduce((n, m) => n + m.activeRequests, 0),
        mtp_service_enabled: inference.models.policy.mtpEnabled,
      };
    },
    instances: async (_p, signal) => ({ data: (await statuses(signal)).map(instanceView) }),
    resources: async () => resourceView(await hardware(), await monitor.sample()),
    serving: async (p, signal) =>
      servingView(
        inference.models.metricTotals(p.scope === 'alltime' ? undefined : startedAt) ?? {},
        (await statuses(signal)).filter((m) => !p.model || m.id === p.model),
        p.scope ?? 'session',
        startedAt,
        Date.now() / 1000,
      ),
    catalog: async (_p, signal) => ({
      directory: inference.models.options.roots.at(-1) ?? '',
      data: (await inference.models.list({ includeComponents: true }, signal))
        .filter((m) => m.source === 'local')
        .map(artifactView),
    }),
    analysis: async (p, signal) => {
      const model = await inference.models.get(p.model!, signal);
      const details = await inspection(model, signal, true);
      return analysisView(model.describe(), details, (await hardware()).backend === 'cuda');
    },
    cache_profile: async (p, signal) => {
      const model = await inference.models.get(p.model!, signal);
      const details = await inspection(model, signal);
      return { profile: nativeCacheProfile(details, (await hardware()).backend === 'cuda') };
    },
    directory: async (p, signal) => {
      const file = p.model
        ? record((await (await inference.models.get(p.model, signal)).files())[0]).path
        : undefined;
      const path = typeof file === 'string' ? dirname(file) : p.path;
      return directoryView(await directories.browse(path));
    },
  } satisfies {
    [K in keyof StudioValues]: (
      p: StudioParams,
      signal?: AbortSignal,
    ) => StudioValues[K] | Promise<StudioValues[K]>;
  };
}
