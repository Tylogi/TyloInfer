export interface MediaRecord {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  createdAt: string;
}

export interface MediaInputSummary {
  images: number;
  videos: number;
  audio: number;
  documents: number;
}
