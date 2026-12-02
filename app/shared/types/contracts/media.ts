export interface MediaRecord {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  createdAt: string;
}

export interface DocumentRecord {
  mediaId: string;
  text: string;
  pages: number | null;
  extractor: 'text' | 'docx' | 'pdf';
}
