import { extname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { unzipSync } from 'fflate';
import { SaxesParser } from 'saxes';
import type { Database } from '../db/database.ts';
import { ServerError } from '../errors.ts';
import type { Media } from './media.ts';

const MAX_EXTRACTION_BYTES = 32 * 1024 * 1024;
const MAX_CHARACTERS = 2_000_000;
const WORD_NAMESPACE = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';

export interface DocumentRecord {
  mediaId: string;
  text: string;
  pages: number | null;
  extractor: 'text' | 'docx' | 'pdf';
}

export class Documents {
  private readonly database: Database;
  private readonly media: Media;

  constructor(database: Database, media: Media) {
    this.database = database;
    this.media = media;
    database.connection.exec(`CREATE TABLE IF NOT EXISTS documents (
      media_id TEXT PRIMARY KEY REFERENCES media(id) ON DELETE CASCADE,
      text TEXT NOT NULL, pages INTEGER, extractor TEXT NOT NULL
    );`);
  }

  get(mediaId: string): DocumentRecord {
    this.media.get(mediaId);
    const row = this.database.connection
      .prepare('SELECT media_id,text,pages,extractor FROM documents WHERE media_id=?')
      .get(mediaId) as
      | {
          media_id: string;
          text: string;
          pages: number | null;
          extractor: DocumentRecord['extractor'];
        }
      | undefined;
    if (!row)
      throw new ServerError(404, 'document_not_found', 'Document text has not been extracted.');
    return { mediaId: row.media_id, text: row.text, pages: row.pages, extractor: row.extractor };
  }

  async extract(
    mediaId: string,
    { signal, verifyCached }: { signal?: AbortSignal; verifyCached?: boolean } = {},
  ): Promise<DocumentRecord> {
    signal?.throwIfAborted();
    const record = this.media.get(mediaId);
    const existing = this.database.connection
      .prepare('SELECT 1 FROM documents WHERE media_id=?')
      .get(mediaId);
    if (existing) {
      if (verifyCached) await (await this.media.open(mediaId, signal)).close();
      signal?.throwIfAborted();
      return this.get(mediaId);
    }
    if (record.size > MAX_EXTRACTION_BYTES)
      throw new ServerError(413, 'document_too_large', 'Document extraction is limited to 32 MiB.');
    const data = await this.media.read(mediaId, signal);
    signal?.throwIfAborted();
    const suffix = extname(record.name).toLowerCase();
    let result: Omit<DocumentRecord, 'mediaId'>;
    try {
      if (record.mimeType === 'application/pdf' || suffix === '.pdf')
        result = await this.pdf(data, signal);
      else if (
        record.mimeType ===
          'application/vnd.openxmlformats-officedocument.wordprocessingml.document' ||
        suffix === '.docx'
      )
        result = this.docx(data);
      else if (
        record.mimeType.startsWith('text/') ||
        ['application/json', 'application/xml', 'application/yaml'].includes(record.mimeType) ||
        /\.(?:csv|css|h|hpp|html|ini|java|js|json|jsonl|jsx|log|md|markdown|py|rs|sh|toml|ts|tsx|tsv|xml|yaml|yml)$/.test(
          suffix,
        )
      ) {
        const encoding =
          data[0] === 0xff && data[1] === 0xfe
            ? 'utf-16le'
            : data[0] === 0xfe && data[1] === 0xff
              ? 'utf-16be'
              : 'utf-8';
        result = {
          text: this.bounded(new TextDecoder(encoding, { fatal: true }).decode(data)),
          pages: null,
          extractor: 'text',
        };
      } else
        throw new ServerError(
          415,
          'unsupported_document',
          'This document type does not support text extraction.',
        );
    } catch (error) {
      signal?.throwIfAborted();
      if (error instanceof ServerError) throw error;
      throw new ServerError(
        422,
        'invalid_document',
        'The document is invalid or cannot be decoded.',
      );
    }
    signal?.throwIfAborted();
    this.database.connection
      .prepare('INSERT OR REPLACE INTO documents(media_id,text,pages,extractor) VALUES(?,?,?,?)')
      .run(mediaId, result.text, result.pages, result.extractor);
    return { mediaId, ...result };
  }

  private bounded(text: string): string {
    const normalized = text.replaceAll('\0', '').trim();
    if (!normalized)
      throw new ServerError(422, 'empty_document', 'Document contains no extractable text.');
    if (normalized.length > MAX_CHARACTERS)
      throw new ServerError(
        413,
        'document_text_too_large',
        'Extracted text exceeds two million characters.',
      );
    return normalized;
  }

  private docx(data: Uint8Array): Omit<DocumentRecord, 'mediaId'> {
    const files = unzipSync(data, {
      filter: (file) => {
        if (file.name !== 'word/document.xml') return false;
        if (file.originalSize > MAX_EXTRACTION_BYTES)
          throw new ServerError(
            413,
            'document_too_large',
            'DOCX content exceeds the extraction limit.',
          );
        return true;
      },
    });
    const document = files['word/document.xml'];
    if (!document || document.byteLength > MAX_EXTRACTION_BYTES)
      throw new ServerError(422, 'invalid_docx', 'DOCX has no valid document body.');
    const parser = new SaxesParser({ xmlns: true });
    let text = '';
    let inText = false;
    const append = (value: string): void => {
      text += value;
      if (text.length > MAX_CHARACTERS)
        throw new ServerError(
          413,
          'document_text_too_large',
          'Extracted text exceeds two million characters.',
        );
    };
    parser.on('doctype', () => {
      throw new ServerError(422, 'invalid_docx', 'DOCX document types are not permitted.');
    });
    parser.on('opentag', (tag) => {
      if (tag.uri !== WORD_NAMESPACE) return;
      if (tag.local === 't') inText = true;
      if (tag.local === 'tab') append('\t');
      if (tag.local === 'br') append('\n');
    });
    parser.on('text', (value) => {
      if (inText) append(value);
    });
    parser.on('closetag', (tag) => {
      if (tag.uri !== WORD_NAMESPACE) return;
      if (tag.local === 't') inText = false;
      if (tag.local === 'p') append('\n\n');
    });
    parser.write(new TextDecoder('utf-8', { fatal: true }).decode(document)).close();
    return { text: this.bounded(text), pages: null, extractor: 'docx' };
  }

  private async pdf(data: Buffer, signal?: AbortSignal): Promise<Omit<DocumentRecord, 'mediaId'>> {
    if (!data.subarray(0, 1024).includes('%PDF-')) {
      throw new ServerError(422, 'invalid_document', 'Missing PDF header.');
    }
    const { getDocument } = await import('pdfjs-dist/legacy/build/pdf.mjs');
    signal?.throwIfAborted();
    const packageUrl = import.meta.resolve('pdfjs-dist/package.json');
    const assetDirectory = (name: string) =>
      fileURLToPath(new URL(`./${name}/`, packageUrl)).replaceAll('\\', '/');
    const task = getDocument({
      data: new Uint8Array(data),
      disableFontFace: true,
      useSystemFonts: false,
      useWorkerFetch: false,
      standardFontDataUrl: assetDirectory('standard_fonts'),
      cMapUrl: assetDirectory('cmaps'),
      wasmUrl: assetDirectory('wasm'),
    });
    try {
      const document = await task.promise;
      if (document.numPages > 10_000)
        throw new ServerError(413, 'document_too_large', 'PDF exceeds the page limit.');
      let text = '';
      for (let i = 1; i <= document.numPages; i++) {
        signal?.throwIfAborted();
        const page = await document.getPage(i);
        signal?.throwIfAborted();
        const content = await page.getTextContent();
        for (const item of content.items) {
          if ('str' in item) text += item.str + (item.hasEOL ? '\n' : ' ');
          if (text.length > MAX_CHARACTERS)
            throw new ServerError(
              413,
              'document_text_too_large',
              'Extracted text exceeds two million characters.',
            );
        }
        text += '\n\n';
        page.cleanup();
      }
      return { text: this.bounded(text), pages: document.numPages, extractor: 'pdf' };
    } finally {
      await task.destroy();
    }
  }
}
