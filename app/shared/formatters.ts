
import { ApiError } from '@shared/types/ApiError';


export function errorMessage(error: unknown, tr?: (chinese: string, english: string) => string): string {
  if (error instanceof ApiError) {
    if (tr) {
      const messages: Record<string, [string, string]> = {
        server_changed: ['服务已更换。请重新连接。', 'The server changed. Connect again.'],
        unauthorized: ['访问密钥无效。请重新登录。', 'The access key is invalid. Sign in again.'],
        session_busy: ['会话正在处理请求。请等待完成。', 'The session is processing a request. Wait for it to finish.'],
        revision_conflict: ['会话已被修改。请刷新后重试。', 'The session changed. Refresh and try again.'],
        model_busy: ['模型正在处理请求。请稍后重试。', 'The model is processing a request. Try again shortly.'],
        model_capacity: ['已达到模型数量上限。请先卸载一个模型。', 'The model limit was reached. Unload a model first.'],
        model_not_found: ['找不到此模型。请刷新模型列表。', 'The model could not be found. Refresh the model list.'],
        alias_conflict: ['此别名已被使用。请选择另一个名称。', 'This alias is already in use. Choose another name.'],
      };
      const message = messages[error.code];
      if (message) return tr(...message);
    }
    return `${error.code}: ${error.message}`;
  }
  if (error instanceof Error) return error.message;
  if (typeof error === 'string' && error.trim()) return error;
  if (error && typeof error === 'object' && 'message' in error && typeof error.message === 'string' && error.message.trim()) return error.message;
  return "Unknown error";
}


export function formatNumber(value: unknown, digits = 0): string {
  const number = Number(value);
  return Number.isFinite(number)
    ? new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(number)
    : "--";
}


export function formatBytes(value: unknown): string {
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes <= 0) return "--";
  if (bytes >= 2 ** 40) return `${formatNumber(bytes / 2 ** 40, 1)} TB`;
  if (bytes >= 2 ** 30) return `${formatNumber(bytes / 2 ** 30, 1)} GB`;
  if (bytes >= 2 ** 20) return `${formatNumber(bytes / 2 ** 20, 0)} MB`;
  return `${formatNumber(bytes / 2 ** 10, 0)} KB`;
}


export function formatDuration(value: unknown): string {
  const seconds = Math.max(0, Math.floor(Number(value) || 0));
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor((seconds % 86400) / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (days) return `${days}d ${hours}h`;
  if (hours) return `${hours}h ${minutes}m`;
  return `${minutes}m ${seconds % 60}s`;
}
