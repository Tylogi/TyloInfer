import type { HubFile, HubReference } from '../../../../contracts/api/hub.ts';

import type { DownloadStatus } from '../../../../contracts/api/downloads.ts';
export type {
  DownloadStatus,
  DownloadSnapshot,
  DownloadEvent,
} from '../../../../contracts/api/downloads.ts';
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
