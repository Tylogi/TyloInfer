


export interface PendingAttachment {
  id: string;
  file: File;
  previewUrl: string;
  kind: "image" | "video" | "audio" | "document";
}

export const DOCUMENT_ACCEPT = [
  ".txt",
  ".md",
  ".markdown",
  ".json",
  ".jsonl",
  ".csv",
  ".tsv",
  ".yaml",
  ".yml",
  ".xml",
  ".html",
  ".css",
  ".py",
  ".js",
  ".jsx",
  ".ts",
  ".tsx",
  ".c",
  ".cc",
  ".cpp",
  ".h",
  ".hpp",
  ".rs",
  ".go",
  ".java",
  ".sh",
  ".toml",
  ".ini",
  ".log",
  ".pdf",
  ".docx",
].join(",");

export const MAX_DOCUMENT_BYTES = 32 * 1024 * 1024;


export function isTextDocument(file: File): boolean {
  const extension = file.name.toLowerCase().match(/\.[^.]+$/)?.[0] ?? "";
  return (
    file.type.startsWith("text/") ||
    ["application/json", "application/xml", "application/yaml"].includes(file.type) ||
    DOCUMENT_ACCEPT.split(",").includes(extension)
  );
}


export function documentMimeType(file: File): string {
  if (file.type) return file.type;
  const extension = file.name.toLowerCase().match(/\.[^.]+$/)?.[0] ?? "";
  if (extension === ".pdf") return "application/pdf";
  if (extension === ".docx") {
    return "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
  }
  if (extension === ".json" || extension === ".jsonl") return "application/json";
  if (extension === ".xml") return "application/xml";
  return "text/plain";
}
