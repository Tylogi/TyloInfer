import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { modelObjects, type ModelDescription, type ModelStatus, type NativeRuntimeStatus } from '../shared/api/resources/modelObjects';
import { ApiError, browserServiceUrl, getApiToken, onAuthenticationRequired, onServerInstanceChanged, request, setApiBaseUrl, setApiToken, setApiServerInstance } from '../shared/api/client';
import { studioStatus, studioCredential, startLocalStudio, connectExistingStudio, type StudioStatus } from '../studio';
import { errorMessage } from '@shared/formatters';

interface RuntimeContextValue {
  models: ModelDescription[];
  selected: ModelDescription | null;
  status: ModelStatus | null;
  runtime: NativeRuntimeStatus | null;
  capabilities: NativeRuntimeStatus | null;
  realtime: { available: boolean; modes: string[] } | null;
  studio: StudioStatus | null;
  selectedModel: string;
  setSelectedModel: (id: string) => void;
  refreshRuntime: (quiet?: boolean) => Promise<boolean>;
  reloadService: () => Promise<boolean>;
  connectExistingServer: () => Promise<boolean>;
  connectionRevision: number;
  ready: boolean;
  loading: boolean;
  authenticationRequired: boolean;
  connectionError: string | null;
  refreshError: string | null;
}

const RuntimeContext = createContext<RuntimeContextValue | null>(null);

export function RuntimeProvider({ children }: { children: ReactNode }) {
  const [models,setModels]=useState<ModelDescription[]>([]);
  const [status,setStatus]=useState<ModelStatus|null>(null);
  const [capabilities,setCapabilities]=useState<NativeRuntimeStatus|null>(null);
  const [studio,setStudio]=useState<StudioStatus|null>(null);
  const [selectedModel,setSelectedModel]=useState('');
  const [ready,setReady]=useState(false);
  const [loading,setLoading]=useState(true);
  const [authenticationRequired,setAuthenticationRequired]=useState(false);
  const [connectionError,setConnectionError]=useState<string|null>(null);
  const [refreshError,setRefreshError]=useState<string|null>(null);
  const [connectionRevision,setConnectionRevision]=useState(0);
  const mounted=useRef(false);
  const requestVersion=useRef(0);
  const initializationVersion=useRef(0);
  const selectedRef=useRef(selectedModel);
  selectedRef.current=selectedModel;

  const requireAuthentication=useCallback(()=>{
    ++requestVersion.current;
    setAuthenticationRequired(true);setReady(false);setLoading(false);setConnectionError(null);
  },[]);
  useEffect(()=>onAuthenticationRequired(requireAuthentication),[requireAuthentication]);

  const refreshRuntime=useCallback(async(quiet=true):Promise<boolean>=>{
    const version=++requestVersion.current;
    if(!quiet)setLoading(true);
    try{
      const next=await modelObjects.list();
      const selected=next.find(model=>model.id===selectedRef.current)??next[0];
      const [nextStatus,nextCapabilities]=selected?await Promise.all([modelObjects.status(selected.id),modelObjects.capabilities(selected.id)]):[null,null];
      if(!mounted.current||version!==requestVersion.current)return false;
      setModels(next);setSelectedModel(selected?.id??'');setStatus(nextStatus);setCapabilities(nextCapabilities);
      setAuthenticationRequired(false);setRefreshError(null);return true;
    }catch(error){
      if(mounted.current&&version===requestVersion.current){
        if(error instanceof ApiError&&error.status===401)requireAuthentication();else setRefreshError(errorMessage(error));
      }
      return false;
    }finally{if(mounted.current&&version===requestVersion.current)setLoading(false);}
  },[requireAuthentication]);

  const reloadService=useCallback(async():Promise<boolean>=>{
    const version=++initializationVersion.current;
    ++requestVersion.current;setReady(false);setLoading(true);setConnectionError(null);setRefreshError(null);
    try{
      let current=await studioStatus();
      if(!mounted.current||version!==initializationVersion.current)return false;
      setStudio(current);
      if(current?.connection==='incompatible'||current?.connection==='confirmation_required'){
        setConnectionError(current.connection_error??null);setLoading(false);return false;
      }
      if(current?.config.mode==='local'&&!current.reachable){await startLocalStudio();current=await studioStatus();}
      if(current&&!current.reachable)throw new Error(current.connection_error||'The server is not ready.');
      const token=current?await studioCredential():getApiToken();
      if(!mounted.current||version!==initializationVersion.current)return false;
      setApiBaseUrl(current?.service_url??browserServiceUrl());setApiToken(token);setApiServerInstance('');
      const health=await request<{server:string}>('/health');
      if(!mounted.current||version!==initializationVersion.current)return false;
      if(current?.server&&current.server.server!==health.server)throw new Error('The server changed. Refresh and confirm the new server.');
      setApiServerInstance(health.server);
      await request('/api/server');
      if(!mounted.current||version!==initializationVersion.current)return false;
      setStudio(current);setSelectedModel('');selectedRef.current='';
      setModels([]);setStatus(null);setCapabilities(null);setConnectionRevision(value=>value+1);
      const refreshed=await refreshRuntime();
      if(mounted.current&&version===initializationVersion.current&&refreshed)setReady(true);
      return refreshed&&mounted.current&&version===initializationVersion.current;
    }catch(error){
      if(mounted.current&&version===initializationVersion.current){
        if(error instanceof ApiError&&error.status===401)requireAuthentication();else setConnectionError(errorMessage(error));
        setLoading(false);
      }
      return false;
    }
  },[refreshRuntime,requireAuthentication]);

  const connectExistingServer=useCallback(async()=>{
    if(!studio?.server)return false;
    try{await connectExistingStudio(studio.server.server,studio.server.pid);return await reloadService();}
    catch(error){setConnectionError(errorMessage(error));return false;}
  },[studio,reloadService]);
  useEffect(()=>onServerInstanceChanged(()=>{void reloadService();}),[reloadService]);
  useEffect(()=>{mounted.current=true;void reloadService();return()=>{mounted.current=false;++requestVersion.current;++initializationVersion.current;};},[reloadService]);
  useEffect(()=>{if(ready&&selectedModel)void refreshRuntime();},[ready,selectedModel,refreshRuntime]);
  useEffect(()=>{
    if(!ready)return;
    let disposed=false;
    let timer:ReturnType<typeof setTimeout>;
    const refresh=async()=>{
      if(disposed)return;
      await refreshRuntime();
      if(!disposed)timer=setTimeout(()=>void refresh(),2000);
    };
    timer=setTimeout(()=>void refresh(),2000);
    return()=>{disposed=true;clearTimeout(timer);};
  },[ready,connectionRevision,refreshRuntime]);

  const currentStatus=status?.id===selectedModel?status:null;
  const currentCapabilities=capabilities?.model===selectedModel?capabilities:null;
  const value=useMemo(()=>({models,selected:models.find(model=>model.id===selectedModel)??null,status:currentStatus,runtime:currentStatus?.runtime??null,capabilities:currentCapabilities,
    realtime:currentCapabilities?{available:currentCapabilities.duplex_available===true,modes:currentCapabilities.duplex_available?['audio']:[]}:null,
    studio,selectedModel,setSelectedModel,refreshRuntime,reloadService,connectExistingServer,connectionRevision,ready,loading,authenticationRequired,connectionError,refreshError,
  }),[models,selectedModel,currentStatus,currentCapabilities,studio,refreshRuntime,reloadService,connectExistingServer,connectionRevision,ready,loading,authenticationRequired,connectionError,refreshError]);
  return <RuntimeContext.Provider value={value}>{children}</RuntimeContext.Provider>;
}

export function useRuntime():RuntimeContextValue{
  const context=useContext(RuntimeContext);
  if(!context)throw new Error('RuntimeProvider is missing');
  return context;
}
