export type DatasetUploadResponse = {
  id: string;
  filename: string;
  preview: Record<string, unknown>[];
  inferred_datetime_col?: string;
  inferred_target_col?: string;
};

type RunCreateResponse = {
  run_id: string;
  status: string;
};

export type ModelMetrics = {
  model_name: string;
  mae: number;
  rmse: number;
  mape: number;
};

export type SeriesPoint = {
  timestamp: string;
  value: number;
};

export type ForecastPoint = {
  timestamp: string;
  value: number;
  lower?: number;
  upper?: number;
};

export type RunResult = {
  best_model: string;
  selected_model: string;
  metrics: ModelMetrics[];
  history: SeriesPoint[];
  test_predictions: Record<string, SeriesPoint[]>;
  forecast: ForecastPoint[];
};

export type RunError = {
  error: string | { error_code?: string; detail?: string };
};

export type RunResponse = {
  id: string;
  dataset_id: string;
  status: string;
  model_name?: string;
  frequency?: string;
  horizon?: number;
  metrics?: ModelMetrics[];
  result?: RunResult | RunError;
  created_at: string;
};

const baseUrl = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export async function uploadDataset(file: File): Promise<DatasetUploadResponse> {
  const form = new FormData();
  form.append('file', file);
  const resp = await fetch(`${baseUrl}/api/datasets/upload`, {
    method: 'POST',
    body: form,
  });
  if (!resp.ok) {
    throw await resp.json();
  }
  return resp.json();
}

export async function createRun(payload: {
  dataset_id: string;
  datetime_col: string;
  target_col: string;
  frequency?: string;
  horizon?: number;
  model_override?: string;
}): Promise<RunCreateResponse> {
  const resp = await fetch(`${baseUrl}/api/runs`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw await resp.json();
  }
  return resp.json();
}

export async function fetchRun(runId: string): Promise<RunResponse> {
  const resp = await fetch(`${baseUrl}/api/runs/${runId}`);
  if (!resp.ok) {
    throw await resp.json();
  }
  return resp.json();
}
