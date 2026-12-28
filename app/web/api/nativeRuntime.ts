import { applyModelAliases } from '@ui/services/applyModelAliases';
import { modelAliasMap } from '@contracts/format/model-aliases';
import type { InstancePolicy, ListenerChange } from '@contracts/services';
import { visionInputs } from '@contracts/rules/capabilities';
import { servingView, resourceView } from '@contracts/format/telemetry';
import type {
  RuntimeCapabilities,
  RuntimeInstance,
  RuntimeStatus,
  RuntimeResources,
  ServingStatistics,
} from '@contracts/api';
import { request, apiConnectionRevision, assertApiConnection } from './client';
import {
  hardware,
  nativeModels,
  nativeStatus,
  selectModel,
  invalidateNativeState,
} from './nativeState';
import { modelObjects } from './resources/modelObjects';
import { hasRuntime, instanceView, selectRuntime, statusView } from '@contracts/format/runtime';
import { record, text } from '@contracts/format/native';
import { serverPolicy } from './nativePolicy';

export async function runtimeInstances(): Promise<RuntimeInstance[]> {
  const list = (await nativeModels()).filter(hasRuntime);
  const statuses = await Promise.all(list.map((m) => nativeStatus(m.id)));
  return statuses.filter(hasRuntime).map(instanceView);
}
export async function runtimeStatus(id?: string | null): Promise<RuntimeStatus> {
  const [list, hw, policy] = await Promise.all([nativeModels(), hardware(), serverPolicy()]);
  const m = selectRuntime(list, id);
  return {
    ...statusView(m ? await nativeStatus(m.id) : undefined, hw),
    mtp_service_enabled: policy.mtpEnabled,
    active_requests: list.reduce((n, m) => n + m.activeRequests, 0),
  };
}
export async function runtimeCapabilities(id?: string | null): Promise<RuntimeCapabilities> {
  const models = await nativeModels();
  const model = id
    ? (models.find((m) => m.id === id) ?? models.find((m) => m.name === id))
    : models.find((m) => m.state === 'loaded');
  const c = model ? await modelObjects.capabilities(model.id) : {};
  const capability = record(c.model_capabilities);
  const { image_input, video_input, interleaved_vision } = visionInputs(c);
  return {
    ...c,
    model: model?.name ?? '',
    model_type: text(c.model_type),
    vision_available: image_input,
    mtp_available: !!c.mtp_available,
    duplex_available: !!c.duplex_available,
    model_capabilities: {
      architecture_family: '',
      source: '',
      ...capability,
      features: {
        text: true,
        audio_input: !!c.duplex_available,
        audio_output: !!c.duplex_available,
        full_duplex: !!c.duplex_available,
        mtp: !!c.mtp_available,
        ...record(capability.features),
        image_input,
        video_input,
        interleaved_vision,
      },
    },
  };
}
export async function runtimeResources(signal?: AbortSignal): Promise<RuntimeResources> {
  const [h, sample] = await Promise.all([
    hardware(),
    request<{
      sampledAt: number;
      intervalMs: number;
      cpuPercent: number | null;
      gpuPercent: Record<string, number>;
    }>('/api/resources/monitor', { signal }),
  ]);
  return resourceView(h, sample);
}
export async function servingStatistics(
  scope: 'session' | 'alltime',
  _signal?: AbortSignal,
): Promise<ServingStatistics> {
  const totals = await request<Record<string, number | string | null>>(
    `/api/metrics/summary?scope=${scope}`,
  );
  const statuses = await Promise.all(
    (await nativeModels()).filter((m) => m.state === 'loaded').map((m) => nativeStatus(m.id)),
  );
  return servingView(totals, statuses, scope, String(totals.sessionStartedAt), Date.now() / 1000);
}
export async function runtimeListener() {
  const s = await request<{
    listener: { host: string; port: number };
    configuredPort?: number;
    configuredHost?: string;
    hostOverride?: string;
  }>('/api/server');
  return {
    ...s.listener,
    configuredHost: s.configuredHost ?? s.listener.host,
    hostOverride: s.hostOverride,
    configuredPort: s.configuredPort ?? s.listener.port,
    configurable: true,
    anthropic_port: s.listener.port,
    shared_protocol_port: true,
  };
}
export async function configureRuntimeListener(
  change: ListenerChange,
  _protocol: 'openai' | 'anthropic' = 'openai',
) {
  const body = typeof change === 'number' ? { port: change } : change;
  return request<{ host: string; port: number }>('/api/server/listener', {
    method: 'PUT',
    body: JSON.stringify(body),
  });
}
export async function modelAliases() {
  const [aliases, models] = await Promise.all([modelObjects.aliases(), nativeModels()]);
  return { aliases: modelAliasMap(models, aliases) };
}
export async function configureModelAliases(aliases: Record<string, string>) {
  const revision = apiConnectionRevision();
  return applyModelAliases(await nativeModels(), aliases, modelObjects, () =>
    assertApiConnection(revision),
  );
}
export async function configureInstance(id: string, p: InstancePolicy) {
  const m = await selectModel(id);
  const settings = {
    ...m.settings,
    ...(p.pinned !== undefined ? { pinned: p.pinned } : {}),
    ...(p.idle_ttl_seconds !== undefined
      ? { idleTimeoutSeconds: p.idle_ttl_seconds ?? undefined }
      : {}),
  };
  if (p.dflash2_enabled !== undefined) Object.assign(settings, { draftEnabled: p.dflash2_enabled });
  if (p.mtp_enabled !== undefined) Object.assign(settings, { draftEnabled: p.mtp_enabled });
  await modelObjects.configure(m.id, settings);
  invalidateNativeState();
  return instanceView(await modelObjects.status(m.id));
}
