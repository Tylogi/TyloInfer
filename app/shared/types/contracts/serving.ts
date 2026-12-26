export interface ServingRequestActivity {
  id: string;
  phase: string;
  processed_tokens: number;
  generated_tokens: number;
  prefill_tps: number;
  decode_tps: number;
  elapsed_seconds: number;
  updated_at: number;
  prompt_tokens?: number;
  cached_tokens?: number;
  first_step_tokens?: number;
  average_decode_tps?: number;
  peak_decode_tps?: number;
}

export interface ServingStatistics {
  scope?: 'session' | 'alltime';
  started_at: number;
  sampled_at?: number;
  totals?: {
    completed_requests: number;
    prompt_tokens: number;
    prefill_tokens: number;
    completion_tokens: number;
    cached_tokens: number;
    prefill_tps: number | null;
    decode_tps: number | null;
    ttft_ms: number | null;
    cache_hit_rate: number | null;
  };
  activity: {
    instance_id: string;
    model: string;
    state: string;
    active_requests: number;
    queued_requests: number;
    sample_age_seconds: number | null;
    requests: ServingRequestActivity[];
    last_request?: ServingRequestActivity | null;
    experts?: {
      id: string;
      layer: number;
      device: number;
      sampled: boolean;
      heat: number[];
      resident: number[];
    }[];
  }[];
}
