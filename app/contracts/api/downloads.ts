import type { HubReference, HubProvider } from './hub.ts';
export type DownloadStatus = 'queued' | 'downloading' | 'completed' | 'canceled' | 'failed';
export interface DownloadSnapshot {
  id: string;
  directory: string;
  source?: HubReference;
  status: DownloadStatus;
  createdAt: string;
  updatedAt: string;
  bytesDownloaded: number;
  bytesPerSecond: number;
  totalBytes: number | null;
  files: { path: string; size?: number; downloaded: number; complete: boolean; sha256?: string }[];
  error: string | null;
}
export interface DownloadEvent {
  sequence: number;
  type: 'created' | 'started' | 'progress' | 'completed' | 'canceled' | 'failed' | 'queued';
  time: string;
  download: DownloadSnapshot;
}
export type Download = DownloadSnapshot;
export interface DownloadRequest {
  provider: HubProvider;
  repository: string;
  revision?: string;
  directory: string;
  files?: string[];
}
