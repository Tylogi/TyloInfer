/** Identify predictor-only checkpoints from the native tensor namespace. */
export function isNativeMtpHead(inspection: Record<string, unknown>): boolean {
  const tensors = inspection.tensors;
  if (!tensors || typeof tensors !== 'object' || Array.isArray(tensors)) return false;
  const names = Object.keys(tensors);
  return names.some(name => /^predictor\.block\.\d+\./.test(name)) &&
    !names.some(name => /^model\.block\.\d+\./.test(name));
}
