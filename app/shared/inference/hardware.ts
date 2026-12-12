export interface Hardware {
  sample_age_ms?: number;
  sequence?: number;
  stale?: boolean;
  engines?: number;
  cpuName: string | null;
  cpuCores: number | null;
  memoryArchitecture: "unified" | "discrete" | "unknown";
  host: {
    totalBytes: number | null;
    availableBytes: number | null;
    commitLimitBytes?: number | null;
    commitAvailableBytes?: number | null;
  };
  devices: Array<{
    id: string;
    name: string;
    totalBytes: number | null;
    availableBytes: number | null;
    unified: boolean;
  }>;
}
