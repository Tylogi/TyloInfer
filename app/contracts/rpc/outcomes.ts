import type { JobProgress } from '../api/jobs.ts';

export interface Operation extends JobProgress {
  created_at: string;
  updated_at: string;
  error?: { message: string } | null;
}

export const OUTCOME_UNKNOWN = 'tyloinfer/outcome-unknown';

export interface RpcErrorDetails {
  core_error?: {
    code: string;
    message: string;
    details?: Record<string, unknown>;
    retryable?: boolean;
  };
  http_status?: number;
  mayHaveBeenApplied?: boolean;
  retryable?: boolean;
}
export type RpcErrorCode =
  | typeof OUTCOME_UNKNOWN
  | 'tyloinfer/bad-request'
  | 'tyloinfer/core-invalid-response'
  | 'tyloinfer/core-rejected'
  | 'tyloinfer/core-unavailable'
  | 'tyloinfer/forbidden';

export type RpcResult<T> =
  | { ok: true; value: T }
  | {
      ok: false;
      error: { code: RpcErrorCode; message: string; details: RpcErrorDetails };
    };

export function incompleteWrite() {
  return {
    code: OUTCOME_UNKNOWN,
    message: 'The write may have completed; refresh before retrying',
    details: { mayHaveBeenApplied: true, retryable: false },
  } as const;
}
