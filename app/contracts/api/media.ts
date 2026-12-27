export interface MediaRef {
  id: string;
  sha256: string;
  mime_type: string;
  byte_size: number;
  inline?: { data: string; detail?: string };
}

export interface MediaResource {
  media: MediaRef;
  created_at: string;
}

export interface DocumentResource {
  media: MediaRef;
  name: string;
  text: string;
  page_count?: number | null;
  extractor: string;
  created_at: string;
}

export interface MediaInputSummary {
  images: number;
  videos: number;
  audio: number;
  documents: number;
}
