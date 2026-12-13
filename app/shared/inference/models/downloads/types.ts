import type { HubFile, HubReference } from '../hub-types.ts';

export type DownloadStatus = 'queued' | 'downloading' | 'completed' | 'canceled' | 'failed';
export interface DownloadInput {
  directory: string;
  files: HubFile[];
  source?: HubReference;
}
export interface DownloadFile extends HubFile {
  downloaded: number;
  complete: boolean;
  etag?: string;
  checksum?: string;
}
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
export interface RecordData {
  id: string;
  root: string;
  directory: string;
  source?: HubReference;
  status: DownloadStatus;
  createdAt: string;
  updatedAt: string;
  files: DownloadFile[];
  bytesPerSecond: number;
  error: string | null;
}
export interface DownloadsOptions {
  concurrency?: number;
  reserveBytes?: number;
  allowHttp?: boolean;
  onComplete?: (directory: string) => void | Promise<void>;
  reclaimSpace?: (directory: string, required: number) => Promise<void>;
}

