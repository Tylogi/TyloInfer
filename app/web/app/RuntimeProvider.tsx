import type { StudioStatus } from '@contracts/desktop/studio';
import type { ChildrenProps } from '@ui/primitives/presentation';
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import type {
  QsaKvStorageSettings,
  KvQuantizationSettings,
  KvMemorySettings,
} from '@contracts/api/runtime-settings';
import { runtimeApi } from '../api/runtime';
import { jobsApi } from '../api/jobs';
import {
  ApiError,
  browserServiceUrl,
  getApiToken,
  onAuthenticationRequired,
  onServerInstanceChanged,
  setApiBaseUrl,
  setApiToken,
  setApiServerInstance,
} from '../api/client';
import type {
  JobResource,
  RuntimeStatus,
  RuntimeModel,
  RuntimeInstance,
  RuntimeCapabilities,
  RealtimeCapabilities,
  VoiceOutputComponentStatus,
} from '@contracts/api';
import {
  studioStatus,
  studioCredential,
  startLocalStudio,
  connectExistingStudio,
} from '../platform/studio';
import { isRuntimeReady, runtimeSelectionNames } from '@ui/features/runtime/modelSelection';
import { errorMessage } from '@contracts/format/numbers';
import { useJobStore } from '../stores/jobStore';

interface RuntimeContextValue {
  runtime: RuntimeStatus | null;
  models: RuntimeModel[];
  instances: RuntimeInstance[];
  capabilities: RuntimeCapabilities | null;
  realtime: RealtimeCapabilities | null;
  voiceComponent: VoiceOutputComponentStatus | null;
  studio: StudioStatus | null;
  setStudio: (status: StudioStatus) => void;
  selectedModel: string;
  setSelectedModel: (model: string) => void;
  refreshRuntime: (quiet?: boolean) => Promise<boolean>;
  addJob: (job: JobResource) => void;
  reloadService: () => Promise<boolean>;
  connectExistingServer: () => Promise<boolean>;
  retryJobStreams: () => void;
  connectionRevision: number;
  ready: boolean;
  loading: boolean;
  authenticationRequired: boolean;
  connectionError: string | null;
  refreshError: string | null;
  jobStreamErrors: Record<string, string>;
  reloadingInstances: Record<string, number>;
  reloadModelContext: (
    instanceId: string,
    contextSize: number | null,
    yarnEnabled?: boolean,
    qsaKvOffload?: QsaKvStorageSettings,
    kvQuantization?: KvQuantizationSettings,
    kvMemory?: KvMemorySettings,
  ) => Promise<JobResource>;
}

const RuntimeContext = createContext<RuntimeContextValue | null>(null);

export function RuntimeProvider({ children }: ChildrenProps) {
  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null);
  const [models, setModels] = useState<RuntimeModel[]>([]);
  const [instances, setInstances] = useState<RuntimeInstance[]>([]);
  const [capabilities, setCapabilities] = useState<RuntimeCapabilities | null>(null);
  const [realtime, setRealtime] = useState<RealtimeCapabilities | null>(null);
  const [voiceComponent, setVoiceComponent] = useState<VoiceOutputComponentStatus | null>(null);
  const [studio, setStudio] = useState<StudioStatus | null>(null);
  const [selectedModel, setSelectedModel] = useState('');
  const [ready, setReady] = useState(false);
  const [loading, setLoading] = useState(true);
  const [authenticationRequired, setAuthenticationRequired] = useState(false);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const [streamErrors, setJobStreamErrors] = useState<Record<string, string>>({});
  const [connectionRevision, setConnectionRevision] = useState(0);
  const [reloadingInstances, setReloadingInstances] = useState<Record<string, number>>({});
  const reloads = useRef(new Set<string>());
  const mounted = useRef(false);
  const requestVersion = useRef(0);
  const jobRequestVersion = useRef(0);
  const initializationVersion = useRef(0);
  const connectionRevisionRef = useRef(connectionRevision);
  useEffect(() => {
    connectionRevisionRef.current = connectionRevision;
  }, [connectionRevision]);
  const selectedRef = useRef(selectedModel);
  const transientRuntime = useRef(false);
  const invalidateRequests = useCallback(() => {
    ++requestVersion.current;
    ++initializationVersion.current;
  }, []);
  useEffect(() => {
    selectedRef.current = selectedModel;
    transientRuntime.current = Boolean(
      runtime?.reloading ||
      runtime?.runtime_state === 'loading' ||
      instances.some((instance) => instance.state === 'loading' || instance.state === 'unloading'),
    );
  }, [instances, runtime, selectedModel]);

  const requireAuthentication = useCallback(() => {
    ++requestVersion.current;
    ++jobRequestVersion.current;
    setAuthenticationRequired(true);
    setReady(false);
    setLoading(false);
    setConnectionError(null);
    setRefreshError(null);
    setJobStreamErrors({});
    useJobStore.getState().clearJobStreams();
  }, []);

  useEffect(() => onAuthenticationRequired(requireAuthentication), [requireAuthentication]);

  const refreshOnce = useCallback(
    async (quiet = true): Promise<boolean> => {
      const version = ++requestVersion.current;
      const jobVersion = ++jobRequestVersion.current;
      const token = getApiToken();
      if (!quiet) setLoading(true);
      try {
        const [nextInstances, nextJobs] = await Promise.all([
          runtimeApi.runtimeInstances(),
          jobsApi.jobs(100),
        ]);
        if (!mounted.current || version !== requestVersion.current) return false;
        const instance = nextInstances.find(
          (item) => item.model === selectedRef.current && item.state !== 'failed',
        );
        const [statusResult, voiceResult] = await Promise.allSettled([
          runtimeApi.runtimeStatus(instance?.id),
          runtimeApi.voiceOutputComponent(),
        ]);
        if (statusResult.status !== 'fulfilled') throw statusResult.reason;
        const status = statusResult.value;
        if (!mounted.current || version !== requestVersion.current) return false;
        const [modelResult, capabilityResult, realtimeResult] = await Promise.allSettled([
          isRuntimeReady(status.runtime_state)
            ? runtimeApi.runtimeModels()
            : Promise.resolve<RuntimeModel[]>([]),
          isRuntimeReady(status.runtime_state)
            ? runtimeApi.runtimeCapabilities(instance?.id)
            : Promise.resolve(null),
          isRuntimeReady(status.runtime_state)
            ? runtimeApi.realtimeCapabilities()
            : Promise.resolve(null),
        ]);
        if (!mounted.current || version !== requestVersion.current) return false;
        const nextModels = modelResult.status === 'fulfilled' ? modelResult.value : [];
        setInstances(nextInstances);
        if (jobVersion === jobRequestVersion.current) useJobStore.getState().setJobs(nextJobs);
        setRuntime(status);
        setModels(nextModels);
        setCapabilities(capabilityResult.status === 'fulfilled' ? capabilityResult.value : null);
        setRealtime(realtimeResult.status === 'fulfilled' ? realtimeResult.value : null);
        if (voiceResult.status === 'fulfilled') setVoiceComponent(voiceResult.value);
        const names = runtimeSelectionNames(nextModels, nextInstances, useJobStore.getState().jobs);
        setSelectedModel((current) =>
          names.includes(current)
            ? current
            : typeof status.model === 'string' && names.includes(status.model)
              ? status.model
              : (names[0] ?? ''),
        );
        setAuthenticationRequired(false);
        setRefreshError(null);
        return true;
      } catch (cause) {
        if (mounted.current && version === requestVersion.current) {
          if (cause instanceof ApiError && cause.status === 401) {
            if (token !== getApiToken()) return refreshOnce(quiet);
            requireAuthentication();
          } else setRefreshError(errorMessage(cause));
        }
        return false;
      } finally {
        if (mounted.current && version === requestVersion.current) setLoading(false);
      }
    },
    [requireAuthentication],
  );

  const latestRefresh = useRef<Promise<boolean> | null>(null);
  const refreshRuntime = useCallback(
    async (quiet = true) => {
      const connection = initializationVersion.current;
      let pending = (latestRefresh.current = refreshOnce(quiet));
      // A superseded read finishes before the replacement has published its instances.
      for (;;) {
        const refreshed = await pending;
        if (connection !== initializationVersion.current) return false;
        if (pending === latestRefresh.current || latestRefresh.current === null) return refreshed;
        pending = latestRefresh.current;
      }
    },
    [refreshOnce],
  );

  const reloadModelContext = useCallback(
    async (
      instanceId: string,
      contextSize: number | null,
      yarnEnabled?: boolean,
      qsaKvOffload?: QsaKvStorageSettings,
      kvQuantization?: KvQuantizationSettings,
      kvMemory?: KvMemorySettings,
    ) => {
      const version = initializationVersion.current;
      if (reloads.current.has(instanceId)) throw new Error('Model reload is already in progress');
      reloads.current.add(instanceId);
      setReloadingInstances((current) => ({ ...current, [instanceId]: contextSize ?? 0 }));
      try {
        const result = await runtimeApi.configureContext(
          contextSize,
          instanceId,
          yarnEnabled,
          qsaKvOffload,
          kvQuantization,
          kvMemory,
        );
        if (mounted.current && version === initializationVersion.current) {
          ++jobRequestVersion.current;
          useJobStore.getState().addJob(result);
        }
        return result;
      } finally {
        if (version === initializationVersion.current) {
          reloads.current.delete(instanceId);
          if (mounted.current)
            setReloadingInstances((current) => {
              const next = { ...current };
              delete next[instanceId];
              return next;
            });
        }
      }
    },
    [],
  );

  const initialize = useCallback(() => {
    const version = ++initializationVersion.current;
    ++requestVersion.current;
    ++jobRequestVersion.current;
    return studioStatus()
      .then(async (status) => {
        if (!mounted.current || version !== initializationVersion.current) return false;
        setStudio(status);
        if (
          status?.connection === 'incompatible' ||
          status?.connection === 'confirmation_required'
        ) {
          setConnectionError(status.connection_error ?? null);
          setLoading(false);
          return false;
        }
        if (status?.config.mode === 'local' && !status.reachable) {
          await startLocalStudio();
          status = await studioStatus();
        }
        if (status && !status.reachable)
          throw new Error(
            status.connection_error || 'The server is not ready. Refresh and try again.',
          );
        const token = status ? await studioCredential().catch(() => '') : getApiToken();
        if (!mounted.current || version !== initializationVersion.current) return false;
        setApiBaseUrl(status?.service_url ?? browserServiceUrl());
        setApiServerInstance(status?.server?.server ?? '');
        setApiToken(token);
        setStudio(status);
        setSelectedModel('');
        selectedRef.current = '';
        useJobStore.getState().setJobs([]);
        setInstances([]);
        setModels([]);
        setRuntime(null);
        setCapabilities(null);
        setRealtime(null);
        setVoiceComponent(null);
        setConnectionRevision((current) => current + 1);
        const refreshed = await refreshRuntime();
        if (mounted.current && version === initializationVersion.current && refreshed)
          setReady(true);
        return refreshed && mounted.current && version === initializationVersion.current;
      })
      .catch((cause: unknown) => {
        if (mounted.current && version === initializationVersion.current) {
          if (cause instanceof ApiError && cause.status === 401) requireAuthentication();
          else setConnectionError(errorMessage(cause));
          setLoading(false);
        }
        return false;
      });
  }, [refreshRuntime, requireAuthentication]);

  const reloadService = useCallback(() => {
    setReady(false);
    setLoading(true);
    setConnectionError(null);
    setRefreshError(null);
    setJobStreamErrors({});
    reloads.current.clear();
    setReloadingInstances({});
    useJobStore.getState().clearJobStreams();
    return initialize();
  }, [initialize]);

  const connectExistingServer = useCallback(async () => {
    if (!studio?.server) return false;
    setLoading(true);
    try {
      await connectExistingStudio(studio.server.server, studio.server.pid);
      return await reloadService();
    } catch (cause) {
      setConnectionError(errorMessage(cause));
      setLoading(false);
      return false;
    }
  }, [studio, reloadService]);

  useEffect(
    () =>
      onServerInstanceChanged(() => {
        void reloadService();
      }),
    [reloadService],
  );

  useEffect(() => {
    mounted.current = true;
    void initialize();
    return () => {
      mounted.current = false;
      invalidateRequests();
    };
  }, [initialize, invalidateRequests]);

  useEffect(() => {
    if (ready && selectedModel) void refreshRuntime();
  }, [ready, selectedModel, refreshRuntime]);

  const activeJobIds = useJobStore((state) => state.activeJobIds.slice().sort().join(','));
  const retryJobStreams = useCallback(() => {
    if (!ready) return;
    useJobStore.getState().watchActiveJobs({
      onTerminal: () => {
        void refreshRuntime();
      },
      onEvent: (id) => {
        setJobStreamErrors((current) => {
          if (!(id in current)) return current;
          const next = { ...current };
          delete next[id];
          return next;
        });
      },
      onError: (id, cause) => {
        setJobStreamErrors((current) => ({ ...current, [id]: errorMessage(cause) }));
      },
    });
  }, [ready, refreshRuntime]);
  useEffect(() => {
    if (!ready) return;
    retryJobStreams();
  }, [ready, activeJobIds, connectionRevision, retryJobStreams]);
  const jobStreamErrors = useMemo(() => {
    const active = new Set(activeJobIds ? activeJobIds.split(',') : []);
    return Object.fromEntries(Object.entries(streamErrors).filter(([id]) => active.has(id)));
  }, [streamErrors, activeJobIds]);
  useEffect(() => {
    return () => {
      useJobStore.getState().clearJobStreams();
    };
  }, [connectionRevision]);

  useEffect(() => {
    if (!ready) return;
    let disposed = false;
    let running = false;
    let timer: ReturnType<typeof setTimeout>;
    const syncJobs = async () => {
      if (running || disposed) return;
      running = true;
      clearTimeout(timer);
      const version = ++jobRequestVersion.current;
      try {
        const jobs = await jobsApi.jobs(100);
        if (disposed || version !== jobRequestVersion.current) return;
        const previous = useJobStore.getState().activeJobIds;
        useJobStore.getState().setJobs(jobs);
        retryJobStreams();
        const active = useJobStore.getState().activeJobIds;
        if (
          previous.slice().sort().join(',') !== active.slice().sort().join(',') ||
          transientRuntime.current
        )
          await refreshRuntime();
      } catch {
        if (!disposed) retryJobStreams();
      } finally {
        running = false;
        if (!disposed)
          timer = setTimeout(
            () => void syncJobs(),
            useJobStore.getState().activeJobIds.length || transientRuntime.current ? 1000 : 5000,
          );
      }
    };
    const resume = () => {
      if (document.visibilityState === 'hidden') return;
      useJobStore.getState().clearJobStreams();
      void refreshRuntime();
      void syncJobs();
    };
    timer = setTimeout(() => void syncJobs(), 1000);
    window.addEventListener('focus', resume);
    document.addEventListener('visibilitychange', resume);
    return () => {
      disposed = true;
      clearTimeout(timer);
      window.removeEventListener('focus', resume);
      document.removeEventListener('visibilitychange', resume);
    };
  }, [ready, connectionRevision, refreshRuntime, retryJobStreams]);

  const addJob = useCallback(
    (job: JobResource) => {
      const revision = connectionRevision;
      if (mounted.current && revision === connectionRevisionRef.current) {
        ++jobRequestVersion.current;
        useJobStore.getState().addJob(job);
      }
    },
    [connectionRevision],
  );
  const value = useMemo(
    () => ({
      runtime,
      models,
      instances,
      capabilities,
      realtime,
      voiceComponent,
      studio,
      setStudio,
      selectedModel,
      setSelectedModel,
      refreshRuntime,
      addJob,
      reloadService,
      connectExistingServer,
      retryJobStreams,
      connectionRevision,
      ready,
      loading,
      authenticationRequired,
      connectionError,
      refreshError,
      jobStreamErrors,
      reloadingInstances,
      reloadModelContext,
    }),
    [
      runtime,
      models,
      instances,
      capabilities,
      realtime,
      voiceComponent,
      studio,
      selectedModel,
      setSelectedModel,
      refreshRuntime,
      addJob,
      reloadService,
      connectExistingServer,
      retryJobStreams,
      connectionRevision,
      ready,
      loading,
      authenticationRequired,
      connectionError,
      refreshError,
      jobStreamErrors,
      reloadingInstances,
      reloadModelContext,
    ],
  );
  return <RuntimeContext.Provider value={value}>{children}</RuntimeContext.Provider>;
}

export function useRuntime(): RuntimeContextValue {
  const value = useContext(RuntimeContext);
  if (!value) throw new Error('RuntimeProvider is missing');
  return value;
}
