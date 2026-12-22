export type OptimizationPackage = { id: string; installed: boolean; installed_version?: string; available_version?: string;
  enabled: boolean; compatible: boolean; loaded: boolean; busy?: boolean; download_bytes?: number };
export type OptimizationCatalog = { data: OptimizationPackage[]; globally_disabled?: boolean; catalog_error?: string | null; backend?: string; active_install?: OptimizationJob };
export type OptimizationJob = { id: string; status: string; progress?: number; phase?: string; error?: { message?: string } };
export type OptimizationServices = {
  optimizations(refresh: boolean, signal?: AbortSignal): Promise<OptimizationCatalog>;
  installOptimization(id: string, version: string, signal?: AbortSignal): Promise<OptimizationJob>;
  configureOptimization(id: string, enabled: boolean, signal?: AbortSignal): Promise<unknown>;
  optimizationJob(id: string, signal?: AbortSignal): Promise<OptimizationJob>;
};
