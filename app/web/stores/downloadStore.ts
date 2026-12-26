import { create } from 'zustand';
import type { Download } from '@shared/types/contracts/downloads';

export interface DownloadState {
  downloads: Download[];
  setDownloads(downloads: Download[]): void;
  addDownload(download: Download): void;
  removeDownload(id: string): void;
}

export const useDownloadStore = create<DownloadState>()((set) => ({
  downloads: [],
  setDownloads: (downloads) => {
    set((state) => ({
      downloads: downloads.map((download) => {
        const previous = state.downloads.find((value) => value.id === download.id);
        return previous && previous.updatedAt > download.updatedAt ? previous : download;
      }),
    }));
  },
  addDownload: (download) => {
    set((state) => {
      const previous = state.downloads.find((value) => value.id === download.id);
      if (previous && previous.updatedAt > download.updatedAt) return state;
      return {
        downloads: [download, ...state.downloads.filter((value) => value.id !== download.id)],
      };
    });
  },
  removeDownload: (id) => {
    set((state) => ({ downloads: state.downloads.filter((value) => value.id !== id) }));
  },
}));
