import type { ApiErrorBody } from './index.ts';

export class ApiError extends Error {
  readonly statusCode: number;
  get status() {
    return this.statusCode;
  }
  readonly code: string;
  readonly retryable: boolean;
  readonly details: Record<string, unknown>;

  constructor(status: number, body: ApiErrorBody) {
    super(body.error.message);
    this.name = 'ApiError';
    this.statusCode = status;
    this.code = body.error.code;
    this.retryable = body.error.retryable;
    this.details = body.error.details;
  }
}

export class ServerError extends Error {
  readonly status: number;
  readonly code: string;
  readonly param?: string;

  constructor(status: number, code: string, message: string, param?: string) {
    super(message);
    this.name = 'ServerError';
    this.status = status;
    this.code = code;
    this.param = param;
  }
}
