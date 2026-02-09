import { useEffect, useMemo, useRef, useState } from 'react';
import {
  createRun,
  fetchRun,
  uploadDataset,
  DatasetUploadResponse,
  RunError,
  RunResponse,
  RunResult,
} from './api';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
  Area,
  CartesianGrid,
} from 'recharts';

const frequencies = ['daily', 'weekly', 'monthly'];
const models = ['ets', 'sarima', 'gbrt'];

function formatDateAxis(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleDateString(undefined, { year: 'numeric' });
}

function formatDateTooltip(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleDateString(undefined, { month: 'short', year: 'numeric' });
}

function formatYAxisTick(value: number) {
  if (!Number.isFinite(value)) return '';
  return new Intl.NumberFormat(undefined, {
    notation: 'compact',
    maximumFractionDigits: 0,
  }).format(value);
}

function toYear(value: string) {
  const year = new Date(value).getFullYear();
  return Number.isNaN(year) ? null : year;
}

function formatRunError(error: RunError | null) {
  if (!error) return null;
  if (typeof error.error === 'string') {
    return { message: error.error, raw: null };
  }
  const code = error.error?.error_code;
  const detail = error.error?.detail;
  const friendly: Record<string, string> = {
    datetime_parse:
      'We could not parse the date column. Check the column format (e.g. 2023-01-31 or Jan-2023) and try again.',
    invalid_columns: 'Selected columns are missing from the dataset. Please reselect them.',
    missing_target: 'Target column has no usable values after resampling.',
    too_few_rows: 'Not enough rows to train a model.',
  };
  return {
    message: detail || (code ? friendly[code] || `Run failed (${code})` : 'Run failed'),
    raw: error.error,
  };
}

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [uploadData, setUploadData] = useState<DatasetUploadResponse | null>(null);
  const [datetimeCol, setDatetimeCol] = useState('');
  const [targetCol, setTargetCol] = useState('');
  const [frequency, setFrequency] = useState('monthly');
  const [frequencyTouched, setFrequencyTouched] = useState(false);
  const [horizon, setHorizon] = useState<number>(60);
  const [horizonInput, setHorizonInput] = useState('60');
  const [modelOverride, setModelOverride] = useState('');
  const [formErrors, setFormErrors] = useState<{
    datetimeCol?: string;
    targetCol?: string;
    frequency?: string;
    horizon?: string;
  }>({});
  const [run, setRun] = useState<RunResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [yearRange, setYearRange] = useState<[number, number] | null>(null);
  const sliderRef = useRef<HTMLDivElement | null>(null);
  const [draggingHandle, setDraggingHandle] = useState<'min' | 'max' | null>(null);
  const trackPadding = 12;
  const handleSize = 22;
  const trackInset = trackPadding + handleSize / 2;

  const runError = useMemo(() => {
    if (!run?.result) return null;
    if ('error' in run.result) return run.result as RunError;
    return null;
  }, [run]);

  const runErrorDisplay = useMemo(() => formatRunError(runError), [runError]);

  const runResult = useMemo(() => {
    if (!run?.result) return null;
    if ('error' in run.result) return null;
    return run.result as RunResult;
  }, [run]);

  const columns = useMemo(() => {
    if (!uploadData?.preview?.length) return [];
    return Object.keys(uploadData.preview[0]);
  }, [uploadData]);

  const inferFrequency = (
    preview: Record<string, unknown>[],
    col: string,
  ): 'daily' | 'weekly' | 'monthly' | null => {
    const dates = preview
      .map((row) => row[col])
      .filter((value): value is string => typeof value === 'string')
      .map((value) => new Date(value))
      .filter((date) => !Number.isNaN(date.getTime()))
      .sort((a, b) => a.getTime() - b.getTime());
    if (dates.length < 2) return null;
    const diffs = [];
    for (let i = 1; i < dates.length; i += 1) {
      const diffDays = (dates[i].getTime() - dates[i - 1].getTime()) / 86400000;
      if (diffDays > 0) diffs.push(diffDays);
    }
    if (!diffs.length) return null;
    diffs.sort((a, b) => a - b);
    const median = diffs[Math.floor(diffs.length / 2)];
    if (median <= 2) return 'daily';
    if (median <= 10) return 'weekly';
    return 'monthly';
  };

  const chartData = useMemo(() => {
    if (!runResult) return [];
    const history = new Map<string, any>();
    runResult.history.forEach((point) => {
      history.set(point.timestamp, { timestamp: point.timestamp, actual: point.value });
    });

    const selected = runResult.selected_model;
    const testPreds = runResult.test_predictions[selected] || [];
    testPreds.forEach((point) => {
      if (!history.has(point.timestamp)) {
        history.set(point.timestamp, { timestamp: point.timestamp });
      }
      history.get(point.timestamp).test = point.value;
    });

    runResult.forecast.forEach((point) => {
      history.set(point.timestamp, {
        timestamp: point.timestamp,
        forecast: point.value,
        lower: point.lower,
        upper: point.upper,
      });
    });

    return Array.from(history.values()).sort(
      (a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime(),
    );
  }, [runResult]);

  const yearBounds = useMemo(() => {
    if (!chartData.length) return null;
    const years = chartData
      .map((point) => toYear(point.timestamp))
      .filter((value): value is number => value !== null);
    if (!years.length) return null;
    return [Math.min(...years), Math.max(...years)] as [number, number];
  }, [chartData]);

  useEffect(() => {
    if (!yearBounds) return;
    setYearRange(yearBounds);
  }, [yearBounds, run?.id]);

  useEffect(() => {
    setHorizonInput(String(horizon));
  }, [horizon]);

  useEffect(() => {
    if (!uploadData) return;
    setFrequencyTouched(false);
    setFormErrors({});
  }, [uploadData]);

  useEffect(() => {
    if (!uploadData || !datetimeCol || frequencyTouched) return;
    const inferred = inferFrequency(uploadData.preview, datetimeCol);
    if (inferred) {
      setFrequency(inferred);
    }
  }, [uploadData, datetimeCol, frequencyTouched]);

  const rangePositions = useMemo(() => {
    if (!yearBounds || !yearRange) return null;
    const [minYear, maxYear] = yearBounds;
    const [startYear, endYear] = yearRange;
    const span = maxYear - minYear || 1;
    const startPct = ((startYear - minYear) / span) * 100;
    const endPct = ((endYear - minYear) / span) * 100;
    return { startPct, endPct };
  }, [yearBounds, yearRange]);

  const filteredChartData = useMemo(() => {
    if (!yearRange) return chartData;
    const [startYear, endYear] = yearRange;
    return chartData.filter((point) => {
      const year = toYear(point.timestamp);
      if (year === null) return false;
      return year >= startYear && year <= endYear;
    });
  }, [chartData, yearRange]);

  const clampYear = (value: number, bounds: [number, number]) =>
    Math.min(Math.max(value, bounds[0]), bounds[1]);

  const updateRange = (handle: 'min' | 'max', nextYear: number) => {
    if (!yearBounds) return;
    const clamped = clampYear(nextYear, yearBounds);
    setYearRange((current) => {
      if (!current) return [clamped, clamped];
      const [start, end] = current;
      if (handle === 'min') return [Math.min(clamped, end), end];
      return [start, Math.max(clamped, start)];
    });
  };

  const yearFromClientX = (clientX: number) => {
    if (!sliderRef.current || !yearBounds) return null;
    const rect = sliderRef.current.getBoundingClientRect();
    const innerLeft = rect.left + trackInset;
    const innerRight = rect.right - trackInset;
    const clamped = Math.min(Math.max(clientX, innerLeft), innerRight);
    const pct = (clamped - innerLeft) / Math.max(innerRight - innerLeft, 1);
    const [minYear, maxYear] = yearBounds;
    const year = Math.round(minYear + pct * (maxYear - minYear));
    return clampYear(year, yearBounds);
  };

  const pickNearestHandle = (value: number) => {
    if (!yearRange) return 'min';
    const [start, end] = yearRange;
    return Math.abs(value - start) <= Math.abs(value - end) ? 'min' : 'max';
  };

  const onTrackPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!yearBounds) return;
    const value = yearFromClientX(event.clientX);
    if (value === null) return;
    const handle = pickNearestHandle(value);
    setDraggingHandle(handle);
    updateRange(handle, value);
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const onHandlePointerDown =
    (handle: 'min' | 'max') => (event: React.PointerEvent<HTMLDivElement>) => {
      event.stopPropagation();
      setDraggingHandle(handle);
      event.currentTarget.setPointerCapture(event.pointerId);
    };

  useEffect(() => {
    if (!draggingHandle) return;
    const onMove = (event: PointerEvent) => {
      const value = yearFromClientX(event.clientX);
      if (value === null) return;
      updateRange(draggingHandle, value);
    };
    const onUp = () => setDraggingHandle(null);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [draggingHandle, yearBounds]);

  const onHandleKeyDown =
    (handle: 'min' | 'max') => (event: React.KeyboardEvent<HTMLDivElement>) => {
      if (!yearBounds || !yearRange) return;
      const [minYear, maxYear] = yearBounds;
      const [start, end] = yearRange;
      const current = handle === 'min' ? start : end;
      let next = current;
      if (event.key === 'ArrowLeft' || event.key === 'ArrowDown') next = current - 1;
      if (event.key === 'ArrowRight' || event.key === 'ArrowUp') next = current + 1;
      if (event.key === 'PageDown') next = current - 5;
      if (event.key === 'PageUp') next = current + 5;
      if (event.key === 'Home') next = handle === 'min' ? minYear : start;
      if (event.key === 'End') next = handle === 'max' ? maxYear : end;
      if (next !== current) {
        event.preventDefault();
        updateRange(handle, next);
      }
    };

  const yDomain = useMemo<[string, string] | [number, number]>(() => {
    if (!filteredChartData.length) return ['dataMin', 'dataMax'];
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    filteredChartData.forEach((point) => {
      const values = [point.actual, point.test, point.forecast, point.lower, point.upper]
        .filter((v): v is number => typeof v === 'number' && !Number.isNaN(v));
      values.forEach((value) => {
        if (value < min) min = value;
        if (value > max) max = value;
      });
    });
    if (!Number.isFinite(min) || !Number.isFinite(max)) {
      return ['dataMin', 'dataMax'];
    }
    if (min === max) {
      return [min - 1, max + 1];
    }
    const pad = (max - min) * 0.08;
    return [min - pad, max + pad];
  }, [filteredChartData]);

  async function handleUpload() {
    if (!file) return;
    setError(null);
    setLoading(true);
    try {
      const resp = await uploadDataset(file);
      setUploadData(resp);
      setDatetimeCol(resp.inferred_datetime_col || '');
      setTargetCol(resp.inferred_target_col || '');
    } catch (err: any) {
      setError(err.message || err.error_code || 'Upload failed');
    } finally {
      setLoading(false);
    }
  }

  async function handleRun() {
    if (!uploadData) return;
    const nextErrors: typeof formErrors = {};
    if (!datetimeCol) nextErrors.datetimeCol = 'Select a date column.';
    if (!targetCol) nextErrors.targetCol = 'Select a target column.';
    if (!frequencies.includes(frequency)) nextErrors.frequency = 'Select a frequency.';
    if (!horizonInput || !/^\d+$/.test(horizonInput) || Number(horizonInput) < 1) {
      nextErrors.horizon = 'Enter a positive whole number.';
    }
    setFormErrors(nextErrors);
    if (Object.keys(nextErrors).length > 0) return;
    setLoading(true);
    setError(null);
    setRun(null);
    try {
      const horizonValue = Math.max(1, Number(horizonInput) || horizon);
      const created = await createRun({
        dataset_id: uploadData.id,
        datetime_col: datetimeCol,
        target_col: targetCol,
        frequency: frequency || undefined,
        horizon: horizonValue,
        model_override: modelOverride || undefined,
      });
      const runId = created.run_id;
      let current = await fetchRun(runId);
      const startedAt = Date.now();
      const maxWaitMs = 300000;
      while (current.status === 'pending' && Date.now() - startedAt < maxWaitMs) {
        await new Promise((resolve) => setTimeout(resolve, 800));
        current = await fetchRun(runId);
      }
      setRun(current);
    } catch (err: any) {
      setError(err.message || err.error_code || 'Run failed');
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <header>
        <h1>Time Series Forecast Lab</h1>
        <p>Upload a CSV, confirm schema, and compare forecasting models with metrics and plots.</p>
      </header>

      <section className="section">
        <h2>1. Upload Dataset</h2>
        <div className="grid">
          <input
            type="file"
            accept=".csv,.xlsx,.xls"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
          />
          <button onClick={handleUpload} disabled={!file || loading}>
            {loading ? 'Uploading...' : 'Upload File'}
          </button>
        </div>
        {error && <div className="error">{error}</div>}
        {uploadData && (
          <div style={{ marginTop: 16 }}>
            <strong>Preview ({uploadData.filename})</strong>
            <table className="table" style={{ marginTop: 12 }}>
              <thead>
                <tr>
                  {columns.map((col) => (
                    <th key={col}>{col}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {uploadData.preview.slice(0, 6).map((row, idx) => (
                  <tr key={idx}>
                    {columns.map((col) => (
                      <td key={col}>{String(row[col] ?? '')}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {uploadData && (
        <section className="section">
          <h2>2. Configure Training</h2>
          <div className="grid">
            <label>
              Datetime column
              <select
                value={datetimeCol}
                onChange={(e) => {
                  setDatetimeCol(e.target.value);
                  setFormErrors((prev) => ({ ...prev, datetimeCol: undefined }));
                }}
              >
                <option value="">Select column</option>
                {columns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>
              {formErrors.datetimeCol && <div className="field-error">{formErrors.datetimeCol}</div>}
            </label>
            <label>
              Target column
              <select
                value={targetCol}
                onChange={(e) => {
                  setTargetCol(e.target.value);
                  setFormErrors((prev) => ({ ...prev, targetCol: undefined }));
                }}
              >
                <option value="">Select column</option>
                {columns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>
              {formErrors.targetCol && <div className="field-error">{formErrors.targetCol}</div>}
            </label>
            <label>
              Frequency override
              <select
                value={frequency}
                onChange={(e) => {
                  setFrequency(e.target.value);
                  setFrequencyTouched(true);
                  setFormErrors((prev) => ({ ...prev, frequency: undefined }));
                }}
              >
                {frequencies.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
              {formErrors.frequency && <div className="field-error">{formErrors.frequency}</div>}
            </label>
            <label>
              Forecast horizon
              <input
                type="number"
                min={1}
                value={horizonInput}
                inputMode="numeric"
                onChange={(e) => {
                  const next = e.target.value;
                  if (next === '' || /^\d+$/.test(next)) {
                    setHorizonInput(next);
                    setFormErrors((prev) => ({ ...prev, horizon: undefined }));
                  }
                }}
                onBlur={() => {
                  if (!horizonInput) return;
                  const nextValue = Math.max(1, Number(horizonInput) || horizon);
                  setHorizon(nextValue);
                  setHorizonInput(String(nextValue));
                }}
              />
              {formErrors.horizon && <div className="field-error">{formErrors.horizon}</div>}
            </label>
            <label>
              Model override
              <select value={modelOverride} onChange={(e) => setModelOverride(e.target.value)}>
                <option value="">Best by RMSE</option>
                {models.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </label>
            <button onClick={handleRun} disabled={loading}>
              {loading ? 'Running...' : 'Train & Forecast'}
            </button>
          </div>
        </section>
      )}

      {run && (
        <section className="section">
          <h2>3. Results</h2>
          <div>
            <p>
              Status: <strong>{run.status}</strong>
            </p>
            {run.status === 'pending' && <p>This can take a few minutes depending on dataset size.</p>}
            {run.status === 'failed' && (
              <div className="error">Training failed. Check the server logs for details.</div>
            )}
            {runErrorDisplay && (
              <div className="error" style={{ marginTop: 8 }}>
                {runErrorDisplay.message}
                {runErrorDisplay.raw && (
                  <details style={{ marginTop: 8 }}>
                    <summary>Show technical details</summary>
                    <pre style={{ marginTop: 8, whiteSpace: 'pre-wrap' }}>
                      {JSON.stringify(runErrorDisplay.raw, null, 2)}
                    </pre>
                  </details>
                )}
              </div>
            )}
          </div>

          {runResult && (
            <>
              <div className="grid">
                <div>
                  <p>
                    Best model: <strong>{runResult.best_model}</strong>
                  </p>
                  <p>
                    Selected model: <strong>{runResult.selected_model}</strong>
                  </p>
                </div>
                <div>
                  <p>
                    Frequency: <strong>{run.frequency}</strong>
                  </p>
                  <p>
                    Horizon: <strong>{run.horizon}</strong>
                  </p>
                </div>
              </div>

              <div className="metrics">
                {runResult.metrics.map((m) => (
                  <div className="metric-card" key={m.model_name}>
                    <strong>{m.model_name}</strong>
                    <div>MAE: {m.mae.toFixed(2)}</div>
                    <div>RMSE: {m.rmse.toFixed(2)}</div>
                    <div>MAPE: {m.mape.toFixed(2)}%</div>
                  </div>
                ))}
              </div>

              {yearBounds && yearRange && (
                <div className="range-group" style={{ marginTop: 16 }}>
                  <div className="range-values">
                    <span>
                      Year range: {yearRange[0]} - {yearRange[1]}
                    </span>
                    <span>
                      Available: {yearBounds[0]} - {yearBounds[1]}
                    </span>
                  </div>
                  <div className="range-slider">
                    <div
                      className="range-track"
                      ref={sliderRef}
                      onPointerDown={onTrackPointerDown}
                      role="presentation"
                      style={{ ['--track-inset' as any]: `${trackInset}px` }}
                    >
                      {rangePositions && (
                        <div className="range-rail">
                          <div
                            className="range-fill"
                            style={{
                              left: `${rangePositions.startPct}%`,
                              width: `${Math.max(rangePositions.endPct - rangePositions.startPct, 0)}%`,
                            }}
                          />
                          <div
                            className="range-handle range-handle--min"
                            style={{
                              left: `${rangePositions.startPct}%`,
                            }}
                            aria-label="Minimum year"
                            aria-valuemin={yearBounds[0]}
                            aria-valuemax={yearBounds[1]}
                            aria-valuenow={yearRange[0]}
                            role="slider"
                            tabIndex={0}
                            onPointerDown={onHandlePointerDown('min')}
                            onKeyDown={onHandleKeyDown('min')}
                          />
                          <div
                            className="range-handle range-handle--max"
                            style={{
                              left: `${rangePositions.endPct}%`,
                            }}
                            aria-label="Maximum year"
                            aria-valuemin={yearBounds[0]}
                            aria-valuemax={yearBounds[1]}
                            aria-valuenow={yearRange[1]}
                            role="slider"
                            tabIndex={0}
                            onPointerDown={onHandlePointerDown('max')}
                            onKeyDown={onHandleKeyDown('max')}
                          />
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              <div className="chart-container" style={{ marginTop: 24 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={filteredChartData}>
                    <CartesianGrid stroke="rgba(255,255,255,0.08)" strokeDasharray="4 6" />
                    <XAxis dataKey="timestamp" tickFormatter={formatDateAxis} tickMargin={8} />
                    <YAxis
                      domain={yDomain}
                      tickFormatter={formatYAxisTick}
                      tick={{ fill: 'rgba(245, 247, 255, 0.85)', fontSize: 12 }}
                      width={64}
                    />
                    <Tooltip
                      labelFormatter={formatDateTooltip}
                      cursor={{ stroke: 'rgba(255,183,3,0.4)', strokeDasharray: '4 6' }}
                      contentStyle={{
                        background: 'rgba(14,20,36,0.95)',
                        border: '1px solid rgba(255,255,255,0.08)',
                        borderRadius: 10,
                      }}
                    />
                    <Legend />
                    <Line type="monotone" dataKey="actual" stroke="#8ecae6" dot={false} activeDot={{ r: 3 }} />
                    <Line type="monotone" dataKey="test" stroke="#ffb703" dot={false} activeDot={{ r: 3 }} />
                    <Line type="monotone" dataKey="forecast" stroke="#fb8500" dot={false} activeDot={{ r: 3 }} />
                    <Area type="monotone" dataKey="upper" stroke="none" fill="rgba(255,183,3,0.15)" />
                    <Area type="monotone" dataKey="lower" stroke="none" fill="rgba(255,183,3,0.15)" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </>
          )}
        </section>
      )}
    </main>
  );
}
