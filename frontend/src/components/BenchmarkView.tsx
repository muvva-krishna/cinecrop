import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { getBenchmarkLatest, getModelCard, runBenchmark } from "../api";
import type {
  BenchmarkClipRow,
  BenchmarkReport,
  BenchmarkSummaryRow,
  HealthStatus,
  ModelCard,
} from "../types";

interface BenchmarkViewProps {
  health: HealthStatus | null;
}

export const BenchmarkView: React.FC<BenchmarkViewProps> = ({ health }) => {
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [modelCard, setModelCard] = useState<ModelCard | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [bench, card] = await Promise.all([
        getBenchmarkLatest(),
        getModelCard(),
      ]);
      setReport(bench);
      setModelCard(card);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load benchmark data");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadData();
  }, []);

  const handleRunBenchmark = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await runBenchmark(false);
      setReport(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Benchmark run failed");
    } finally {
      setRunning(false);
    }
  };

  const summaryRows: BenchmarkSummaryRow[] = report?.summary ?? [];
  const clipRows: BenchmarkClipRow[] = report?.clips ?? [];

  // Aggregate stage timings from first available summary row (or l1_optimal)
  const primarySummary =
    summaryRows.find((r) => r.planner === "l1_optimal") ?? summaryRows[0];
  const stageEntries = Object.entries(primarySummary?.stage_timings_ms ?? {});
  const maxStageMs = Math.max(1, ...stageEntries.map(([, v]) => v));

  // Light-ASD vs Heuristic comparison
  const lightAsdRows = summaryRows.filter((r) => r.asd_mode === "light_asd");
  const heuristicRows = summaryRows.filter((r) => r.asd_mode === "heuristic");

  const avgField = (
    rows: BenchmarkSummaryRow[],
    field: keyof BenchmarkSummaryRow
  ): number | null => {
    if (rows.length === 0) return null;
    const sum = rows.reduce((acc, r) => acc + Number(r[field] ?? 0), 0);
    return sum / rows.length;
  };

  return (
    <div className="space-y-4">
      {/* Header / Actions */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-amber-400" />
            4-Planner Ablation & CPU Profiling Lab
          </h2>
          <p className="text-xs text-zinc-400 mt-0.5">
            Real-video benchmark across sample clips, Light-ASD vs Heuristic ASD, and stage latency breakdown.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void loadData()}
            disabled={loading || running}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 hover:bg-zinc-700 px-3 py-1.5 text-xs text-zinc-200 transition-colors cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => void handleRunBenchmark()}
            disabled={running}
            className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-50 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition-colors cursor-pointer"
          >
            {running ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                Running Suite...
              </>
            ) : (
              <>
                <Activity className="w-3.5 h-3.5" />
                Run Benchmark
              </>
            )}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* 4-Planner Ablation Summary Table */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            Planner Ablation Summary
          </h3>
          {report?.generated_at && (
            <span className="text-[11px] font-mono text-zinc-500">
              Generated: {report.generated_at}
            </span>
          )}
        </div>

        {summaryRows.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-800 text-zinc-400">
                  <th className="py-2 pr-3 font-medium">Planner</th>
                  <th className="py-2 px-3 font-medium">ASD Mode</th>
                  <th className="py-2 px-3 font-medium">Containment</th>
                  <th className="py-2 px-3 font-medium">Face Clip</th>
                  <th className="py-2 px-3 font-medium">Speaker Capture</th>
                  <th className="py-2 px-3 font-medium">Jerk RMS</th>
                  <th className="py-2 px-3 font-medium">Static Hold</th>
                  <th className="py-2 px-3 font-medium">Cut Latency (f)</th>
                  <th className="py-2 pl-3 font-medium text-right">FPS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/60 font-mono">
                {summaryRows.map((row, idx) => (
                  <tr
                    key={`${row.planner}-${row.asd_mode}-${idx}`}
                    className={
                      row.planner === "l1_optimal"
                        ? "bg-amber-500/5 text-zinc-100"
                        : "text-zinc-300"
                    }
                  >
                    <td className="py-2.5 pr-3 font-sans font-medium">
                      {row.planner}
                    </td>
                    <td className="py-2.5 px-3 font-sans text-zinc-400">
                      {row.asd_mode}
                    </td>
                    <td className="py-2.5 px-3 text-emerald-400">
                      {(row.subject_containment_rate * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3">
                      {(row.face_clip_rate * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-sky-400">
                      {(row.active_speaker_capture_rate * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3">{row.camera_jerk_rms.toFixed(4)}</td>
                    <td className="py-2.5 px-3">
                      {(row.static_hold_ratio * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3">
                      {row.cut_reset_latency_frames.toFixed(1)}
                    </td>
                    <td className="py-2.5 pl-3 text-right">
                      {row.processing_fps.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="py-6 text-center text-xs text-zinc-500">
            {loading
              ? "Loading benchmark report..."
              : "No benchmark report found yet. Click 'Run Benchmark' to generate data/benchmarks/latest.json."}
          </div>
        )}
      </div>

      {/* Per-Clip Breakdown (if available) */}
      {clipRows.length > 0 && (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            Per-Clip Ablation Results ({clipRows.length} runs)
          </h3>
          <div className="overflow-x-auto max-h-72 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-zinc-900">
                <tr className="border-b border-zinc-800 text-zinc-400">
                  <th className="py-2 pr-3 font-medium">Clip</th>
                  <th className="py-2 px-3 font-medium">Planner</th>
                  <th className="py-2 px-3 font-medium">ASD</th>
                  <th className="py-2 px-3 font-medium">Containment</th>
                  <th className="py-2 px-3 font-medium">Face Clip</th>
                  <th className="py-2 px-3 font-medium">Speaker</th>
                  <th className="py-2 px-3 font-medium">Jerk RMS</th>
                  <th className="py-2 pl-3 font-medium text-right">FPS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/60 font-mono">
                {clipRows.map((c, i) => (
                  <tr key={`${c.sample_id}-${c.planner}-${c.asd_mode}-${i}`} className="text-zinc-300">
                    <td className="py-2 pr-3 font-sans">{c.title || c.sample_id}</td>
                    <td className="py-2 px-3 font-sans">{c.planner}</td>
                    <td className="py-2 px-3 font-sans text-zinc-400">{c.asd_mode}</td>
                    <td className="py-2 px-3">
                      {(c.metrics.subject_containment_rate * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 px-3">
                      {(c.metrics.face_clip_rate * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 px-3">
                      {(c.metrics.active_speaker_capture_rate * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 px-3">{c.metrics.camera_jerk_rms.toFixed(4)}</td>
                    <td className="py-2 pl-3 text-right">
                      {c.metrics.processing_fps.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Middle Row: ASD Comparison + Stage Latency Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Light-ASD vs Heuristic ASD */}
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            Light-ASD ONNX vs Heuristic AV Comparison
          </h3>
          {lightAsdRows.length > 0 || heuristicRows.length > 0 ? (
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-3 space-y-1.5">
                <div className="font-semibold text-emerald-300">Light-ASD ONNX</div>
                <div className="flex justify-between text-zinc-300">
                  <span>Speaker Capture:</span>
                  <span className="font-mono">
                    {((avgField(lightAsdRows, "active_speaker_capture_rate") ?? 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between text-zinc-300">
                  <span>Containment:</span>
                  <span className="font-mono">
                    {((avgField(lightAsdRows, "subject_containment_rate") ?? 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between text-zinc-300">
                  <span>Avg FPS:</span>
                  <span className="font-mono">
                    {(avgField(lightAsdRows, "processing_fps") ?? 0).toFixed(1)}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border border-zinc-700 bg-zinc-950/60 p-3 space-y-1.5">
                <div className="font-semibold text-zinc-200">Heuristic AV</div>
                <div className="flex justify-between text-zinc-300">
                  <span>Speaker Capture:</span>
                  <span className="font-mono">
                    {((avgField(heuristicRows, "active_speaker_capture_rate") ?? 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between text-zinc-300">
                  <span>Containment:</span>
                  <span className="font-mono">
                    {((avgField(heuristicRows, "subject_containment_rate") ?? 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between text-zinc-300">
                  <span>Avg FPS:</span>
                  <span className="font-mono">
                    {(avgField(heuristicRows, "processing_fps") ?? 0).toFixed(1)}
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <p className="text-xs text-zinc-500">
              Run the benchmark suite to compare Light-ASD ONNX against Heuristic AV.
            </p>
          )}
        </div>

        {/* Per-Stage CPU Latency Breakdown */}
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-sky-400" />
              Per-Stage CPU Latency (ms)
            </h3>
            {primarySummary && (
              <span className="text-xs font-mono text-sky-300">
                {primarySummary.processing_fps.toFixed(1)} FPS overall
              </span>
            )}
          </div>

          {stageEntries.length > 0 ? (
            <div className="space-y-2">
              {stageEntries.map(([stage, ms]) => (
                <div key={stage} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-300">{stage}</span>
                    <span className="font-mono text-zinc-400">{ms.toFixed(1)} ms</span>
                  </div>
                  <div className="h-2 rounded-full bg-zinc-800 overflow-hidden">
                    <div
                      className="h-full bg-sky-500 rounded-full"
                      style={{ width: `${Math.max(3, (ms / maxStageMs) * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-zinc-500">
              Stage timings will appear after running the benchmark.
            </p>
          )}
        </div>
      </div>

      {/* Bottom Row: Model Card + Vertex ADC / VLM Judge */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Light-ASD ONNX Model Card */}
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
            <ShieldCheck className="w-3.5 h-3.5 text-amber-400" />
            Light-ASD ONNX Model Card
          </h3>
          {modelCard ? (
            <div className="grid grid-cols-2 gap-2 text-xs">
              {Object.entries(modelCard).map(([k, v]) => (
                <div key={k} className="rounded bg-zinc-950/70 px-2.5 py-1.5 border border-zinc-800/70">
                  <span className="text-[10px] uppercase text-zinc-500 block">{k}</span>
                  <span className="font-mono text-zinc-200 break-all">
                    {typeof v === "object" ? JSON.stringify(v) : String(v)}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-zinc-500">
              Model card not found at backend/weights/asd_model_card.json.
            </p>
          )}
        </div>

        {/* Vertex ADC / Gemini VLM Judge Status & Critiques */}
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
            Vertex ADC & Gemini VLM Judge
          </h3>
          <div className="flex flex-wrap gap-2 text-xs">
            <span
              className={`px-2 py-0.5 rounded border ${
                health?.vertex_adc
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : "border-zinc-700 bg-zinc-800 text-zinc-400"
              }`}
            >
              Vertex ADC: {health?.vertex_adc ? "Ready" : "Not configured"}
            </span>
            <span
              className={`px-2 py-0.5 rounded border ${
                health?.gemini_api_key
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : "border-zinc-700 bg-zinc-800 text-zinc-400"
              }`}
            >
              API Key: {health?.gemini_api_key ? "Present" : "Absent"}
            </span>
            {health?.gemini_vlm_model && (
              <span className="px-2 py-0.5 rounded border border-zinc-700 bg-zinc-950 font-mono text-zinc-300">
                {health.gemini_vlm_model}
              </span>
            )}
          </div>

          {report?.vlm_summary ? (
            <div className="space-y-2 text-xs">
              <div className="text-zinc-300">
                Status: <span className="font-mono">{report.vlm_summary.status}</span>
                {report.vlm_summary.composite_score != null && (
                  <span className="ml-3 text-emerald-300 font-mono">
                    Composite: {report.vlm_summary.composite_score.toFixed(2)} / 5
                  </span>
                )}
              </div>
              {report.vlm_summary.critiques?.length > 0 && (
                <div className="space-y-1 max-h-36 overflow-y-auto">
                  {report.vlm_summary.critiques.map((cr, idx) => (
                    <div
                      key={idx}
                      className="rounded border border-zinc-800 bg-zinc-950/70 p-2 text-zinc-300"
                    >
                      {cr.frame_idx != null && (
                        <span className="font-mono text-amber-400 mr-2">
                          f{cr.frame_idx}
                        </span>
                      )}
                      <span>{cr.note || cr.issue || JSON.stringify(cr)}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <p className="text-xs text-zinc-500">
              Enable Gemini VLM Judge in Reframing Studio or benchmark runner to inspect frame critiques.
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
