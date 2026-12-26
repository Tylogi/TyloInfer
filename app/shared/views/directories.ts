import type { ModelDirectoryList } from '@shared/types/api';
export interface Listing {
  path: string | null;
  parent: string | null;
  modelCount: number;
  files: { name: string; bytes: number }[];
  directories: { path: string; name: string }[];
  shortcuts: { path: string; name: string }[];
}
export function directoryView(value: Listing): ModelDirectoryList {
  return {
    current_id: value.path,
    current_path: value.path,
    current_name: value.path?.split(/[\\/]/).filter(Boolean).at(-1) ?? null,
    parent_id: value.parent,
    model_file_count: value.modelCount,
    can_open_directory: !!value.path,
    data: value.directories.map((d) => ({ id: d.path, name: d.name, model_file_count: 0 })),
    shortcuts: value.shortcuts.map((d) => ({ id: d.path, name: d.name, model_file_count: 0 })),
    files: value.files.map((f) => ({ name: f.name, byte_size: f.bytes })),
  };
}
