import React, { useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Download,
  Film,
  Flame,
  Loader2,
  Pin,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import {
  createJob,
  exportHighlightClip,
  getJob,
  getJobAnalysis,
  replanJob,
} from "../api";
import type {
  AnalysisPayload,
  AsdMode,
  AspectRatio,
  DirectorMode,
  ExportResolution,
  HighlightClip,
  JobEvent,
  JobStatus,
  PlannerConfig,
  PlannerName,
  SampleClip,
  SubjectPriority,
  ZoomStyle,
} from "../types";
import { CinematographyTimeline } from "./CinematographyTimeline";
import { DualPanePlayer } from "./DualPanePlayer";

interface StudioViewProps {
  samples: SampleClip[];
}

export const StudioView: React.FC<StudioViewProps> = ({ samples }) => {
  const [selectedSampleId, setSelectedSampleId] = useState<string>("");
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);

  const [config, setConfig] = useState<PlannerConfig>({
    planner: "l1_optimal",
    asd_mode: "light_asd",
    aspect_ratio: "9:16",
    enable_split_screen: true,
    enable_vlm_judge: false,
    director_mode: "auto_director",
    zoom_style: "smooth_cinematic",
    max_zoom: 1.35,
    subject_priority: "auto_hoi",
    dominance_bias: 0.6,
    reaction_sensitivity: 0.65,
    split_tendency: 0.55,
    wide_fallback: true,
    split_active_border: true,
    export_resolution: "standard",
    pinned_track_id: null,
    segment_overrides: [],
  });

  const [showTuning, setShowTuning] = useState(false);
  const [isReplanning, setIsReplanning] = useState(false);
  const [exportingClipId, setExportingClipId] = useState<string | null>(null);
  const [exportedClipUrls, setExportedClipUrls] = useState<Record<string, string>>({});
  const [reframedVersionUrl, setReframedVersionUrl] = useState<string | null>(null);

  const [job, setJob] = useState<JobStatus | null>(null);
  const [jobEvent, setJobEvent] = useState<JobEvent | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisPayload | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [currentTime, setCurrentTime] = useState(0);
  const [seekTime, setSeekTime] = useState<number | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  // Default to first sample when samples load
  useEffect(() => {
    if (samples.length > 0 && !selectedSampleId && !uploadedFile) {
      setSelectedSampleId(samples[0].id);
    }
  }, [samples, selectedSampleId, uploadedFile]);

  // Revoke object URL on cleanup
  useEffect(() => {
    return () => {
      if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
      if (eventSourceRef.current) eventSourceRef.current.close();
    };
  }, [localPreviewUrl]);

  const handleFileSelect = (file: File | undefined) => {
    if (!file) return;
    if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    setUploadedFile(file);
    setSelectedSampleId("");
    setLocalPreviewUrl(URL.createObjectURL(file));
    setAnalysis(null);
    setJob(null);
    setErrorMsg(null);
  };

  const handleSampleSelect = (sampleId: string) => {
    if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    setUploadedFile(null);
    setLocalPreviewUrl(null);
    setSelectedSampleId(sampleId);
    setAnalysis(null);
    setJob(null);
    setErrorMsg(null);
  };

  const activeSample = samples.find((s) => s.id === selectedSampleId);
  const originalUrl =
    job?.original_url ?? localPreviewUrl ?? activeSample?.video_url ?? null;
  const reframedUrl =
    reframedVersionUrl ?? (job?.status === "completed" ? job.reframed_url : null);

  const handleReplan = async (overrideCfg?: PlannerConfig) => {
    if (!job?.job_id || !analysis) return;
    setIsReplanning(true);
    setErrorMsg(null);
    try {
      const targetCfg = overrideCfg ?? config;
      const res = await replanJob(job.job_id, targetCfg);
      setAnalysis(res.analysis);
      setReframedVersionUrl(res.reframed_url);
      setExportedClipUrls({});
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Re-plan failed");
    } finally {
      setIsReplanning(false);
    }
  };

  const handleExportClip = async (clip: HighlightClip) => {
    if (!job?.job_id) return;
    setExportingClipId(clip.clip_id);
    setErrorMsg(null);
    try {
      const res = await exportHighlightClip(job.job_id, {
        start_sec: clip.start_sec,
        end_sec: clip.end_sec,
        clip_id: clip.clip_id,
      });
      setExportedClipUrls((prev) => ({ ...prev, [clip.clip_id]: res.download_url }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Clip export failed");
    } finally {
      setExportingClipId(null);
    }
  };

  const finalizeJob = async (jobId: string) => {
    try {
      const updated = await getJob(jobId);
      setJob(updated);
      if (updated.status === "completed") {
        const payload = await getJobAnalysis(jobId);
        setAnalysis(payload);
      } else if (updated.status === "failed") {
        setErrorMsg(updated.error || updated.message || "Job failed");
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load results");
    } finally {
      setIsRunning(false);
    }
  };

  const handleRun = async () => {
    if (!uploadedFile && !selectedSampleId) return;
    setErrorMsg(null);
    setIsRunning(true);
    setAnalysis(null);
    setReframedVersionUrl(null);
    setExportedClipUrls({});
    setJobEvent({
      job_id: "",
      status: "queued",
      stage: "queued",
      progress: 0.02,
      message: "Submitting reframing job...",
    });

    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }

    try {
      const created = await createJob({
        sampleId: uploadedFile ? undefined : selectedSampleId,
        file: uploadedFile || undefined,
        config,
      });
      setJob(created);

      const es = new EventSource(`/api/jobs/${encodeURIComponent(created.job_id)}/events`);
      eventSourceRef.current = es;

      es.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data) as JobEvent;
          setJobEvent(parsed);
          if (parsed.status === "completed" || parsed.status === "failed") {
            es.close();
            eventSourceRef.current = null;
            void finalizeJob(created.job_id);
          }
        } catch {
          // ignore malformed SSE chunk
        }
      };

      es.onerror = () => {
        es.close();
        eventSourceRef.current = null;
        // Fallback poll until done
        const poll = setInterval(async () => {
          try {
            const st = await getJob(created.job_id);
            setJobEvent({
              job_id: st.job_id,
              status: st.status,
              stage: st.stage,
              progress: st.progress,
              message: st.message,
              error: st.error,
            });
            if (st.status === "completed" || st.status === "failed") {
              clearInterval(poll);
              void finalizeJob(created.job_id);
            }
          } catch {
            clearInterval(poll);
            setIsRunning(false);
          }
        }, 700);
      };
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to start job");
      setIsRunning(false);
    }
  };

  const activeTrajectory = analysis?.trajectories[analysis.config.planner];

  return (
    <div className="space-y-4">
      {/* Control Bar */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-4">
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-end">
          {/* Sample Picker */}
          <div className="xl:col-span-3 space-y-1.5">
            <label className="flex items-center gap-1.5 text-xs font-medium text-zinc-400">
              <Film className="w-3.5 h-3.5 text-amber-400" />
              Built-in Sample Clip
            </label>
            <select
              value={selectedSampleId}
              onChange={(e) => handleSampleSelect(e.target.value)}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
            >
              {samples.length === 0 && <option value="">Loading samples...</option>}
              {samples.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title} {s.duration_sec ? `(${s.duration_sec.toFixed(1)}s)` : ""}
                </option>
              ))}
            </select>
          </div>

          {/* Upload Dropzone */}
          <div className="xl:col-span-3 space-y-1.5">
            <label className="flex items-center gap-1.5 text-xs font-medium text-zinc-400">
              <Upload className="w-3.5 h-3.5 text-sky-400" />
              Or Upload Custom Video
            </label>
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleFileSelect(e.dataTransfer.files?.[0]);
              }}
              onClick={() => fileInputRef.current?.click()}
              className="cursor-pointer rounded-lg border border-dashed border-zinc-700 hover:border-amber-500/60 bg-zinc-950/70 px-3 py-2 text-xs text-zinc-300 truncate transition-colors"
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="video/*"
                className="hidden"
                onChange={(e) => handleFileSelect(e.target.files?.[0])}
              />
              {uploadedFile ? (
                <span className="text-sky-300 font-medium">{uploadedFile.name}</span>
              ) : (
                <span className="text-zinc-500">Drop MP4/MOV or click to browse</span>
              )}
            </div>
          </div>

          {/* Director Mode, Zoom Style, Subject Priority, Aspect & Quality */}
          <div className="xl:col-span-4 grid grid-cols-2 sm:grid-cols-4 gap-2">
            <div className="space-y-1.5">
              <label className="flex items-center gap-1 text-xs font-medium text-zinc-400">
                <Sliders className="w-3 h-3 text-amber-400" /> Director Mode
              </label>
              <select
                value={config.director_mode}
                onChange={(e) =>
                  setConfig((c) => ({
                    ...c,
                    director_mode: e.target.value as DirectorMode,
                    enable_split_screen: e.target.value !== "pan_zoom_only",
                  }))
                }
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-2 text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
              >
                <option value="auto_director">Auto Smart Director</option>
                <option value="pan_zoom_only">Pan & Zoom Only</option>
                <option value="split_screen_only">Split-Screen Only</option>
                <option value="speaker_lock">Speaker Lock</option>
                <option value="reaction_aware">Reaction-Aware</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-medium text-zinc-400 block">Zoom Style</label>
              <select
                value={config.zoom_style}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, zoom_style: e.target.value as ZoomStyle }))
                }
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-2 text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
              >
                <option value="smooth_cinematic">Smooth L1 Zoom</option>
                <option value="creator_punch_in">Creator Punch-In</option>
                <option value="off">Off (Pan Only)</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-medium text-zinc-400 block">Human + Object</label>
              <select
                value={config.subject_priority}
                onChange={(e) =>
                  setConfig((c) => ({
                    ...c,
                    subject_priority: e.target.value as SubjectPriority,
                  }))
                }
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-2 text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
              >
                <option value="auto_hoi">Auto HOI</option>
                <option value="human_only">Human Only</option>
                <option value="object_focus">Object / Product</option>
                <option value="human_object_split">Human + Object Split</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-medium text-zinc-400 block">Format / Quality</label>
              <div className="grid grid-cols-2 gap-1">
                <select
                  value={config.aspect_ratio}
                  onChange={(e) =>
                    setConfig((c) => ({
                      ...c,
                      aspect_ratio: e.target.value as AspectRatio,
                    }))
                  }
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-1.5 py-2 text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
                >
                  <option value="9:16">9:16</option>
                  <option value="4:5">4:5</option>
                  <option value="1:1">1:1</option>
                </select>
                <select
                  value={config.export_resolution}
                  onChange={(e) =>
                    setConfig((c) => ({
                      ...c,
                      export_resolution: e.target.value as ExportResolution,
                    }))
                  }
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-1.5 py-2 text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
                >
                  <option value="standard">720p</option>
                  <option value="hd_1080p">1080p</option>
                </select>
              </div>
            </div>
          </div>

          {/* Run & Instant Re-plan Buttons */}
          <div className="xl:col-span-2 flex flex-col gap-1.5">
            <button
              type="button"
              onClick={handleRun}
              disabled={isRunning || (!uploadedFile && !selectedSampleId)}
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-zinc-950 font-semibold text-xs px-4 py-2.5 transition-colors cursor-pointer"
            >
              {isRunning ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Running...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 fill-current" />
                  Run Reframing
                </>
              )}
            </button>
            {analysis && job?.job_id && (
              <button
                type="button"
                onClick={() => void handleReplan()}
                disabled={isReplanning || isRunning}
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-sky-500/50 bg-sky-500/15 hover:bg-sky-500/25 disabled:opacity-50 text-sky-200 font-medium text-[11px] px-3 py-1.5 transition-colors cursor-pointer"
              >
                {isReplanning ? (
                  <>
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    Re-rendering...
                  </>
                ) : (
                  <>
                    <RefreshCw className="w-3.5 h-3.5" />
                    Apply & Re-render (~2s)
                  </>
                )}
              </button>
            )}
          </div>
        </div>

        {/* Toggles + Collapsible Director Tuning Drawer + Progress Bar */}
        <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-zinc-800/80">
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <button
              type="button"
              onClick={() => setShowTuning((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-zinc-200 hover:border-amber-500/60 cursor-pointer"
            >
              <Sliders className="w-3.5 h-3.5 text-amber-400" />
              Director Tuning
              {showTuning ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            </button>

            {config.pinned_track_id !== null && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-yellow-500/40 bg-yellow-500/15 px-2.5 py-0.5 text-yellow-200 font-mono">
                <Pin className="w-3 h-3" /> Pinned #{config.pinned_track_id}
                <button
                  type="button"
                  onClick={() => {
                    const next = { ...config, pinned_track_id: null };
                    setConfig(next);
                  }}
                  className="hover:text-white"
                  title="Clear pin"
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            )}

            <label className="inline-flex items-center gap-1.5 cursor-pointer text-zinc-300">
              <input
                type="checkbox"
                checked={config.wide_fallback}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, wide_fallback: e.target.checked }))
                }
                className="accent-purple-500 rounded"
              />
              <span>Wide Blur Fallback</span>
            </label>

            <label className="inline-flex items-center gap-1.5 cursor-pointer text-zinc-300">
              <input
                type="checkbox"
                checked={config.enable_vlm_judge}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, enable_vlm_judge: e.target.checked }))
                }
                className="accent-emerald-500 rounded"
              />
              <span className="inline-flex items-center gap-1">
                <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
                Gemini VLM Judge
              </span>
            </label>
          </div>

          {jobEvent && (
            <div className="flex items-center gap-3 min-w-[260px] flex-1 max-w-md">
              <div className="flex-1 h-2 rounded-full bg-zinc-800 overflow-hidden">
                <div
                  className={`h-full transition-all duration-300 ${
                    jobEvent.status === "failed"
                      ? "bg-rose-500"
                      : jobEvent.status === "completed"
                        ? "bg-emerald-500"
                        : "bg-amber-500"
                  }`}
                  style={{ width: `${Math.round((jobEvent.progress || 0) * 100)}%` }}
                />
              </div>
              <span className="text-[11px] font-mono text-zinc-300 truncate max-w-[200px]">
                {jobEvent.stage}: {jobEvent.message}
              </span>
            </div>
          )}
        </div>

        {showTuning && (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3 pt-3 border-t border-zinc-800/80 text-xs">
            <div className="space-y-1">
              <label className="text-zinc-400 block">Planner</label>
              <select
                value={config.planner}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, planner: e.target.value as PlannerName }))
                }
                className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
              >
                <option value="l1_optimal">L1-Optimal (Smart)</option>
                <option value="kalman_deadband">Kalman + Deadband</option>
                <option value="raw_tracker">Raw Tracker</option>
                <option value="center_crop">Center Crop</option>
              </select>
            </div>

            <div className="space-y-1">
              <label className="text-zinc-400 block">ASD Engine</label>
              <select
                value={config.asd_mode}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, asd_mode: e.target.value as AsdMode }))
                }
                className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
              >
                <option value="light_asd">Light-ASD ONNX</option>
                <option value="heuristic">Heuristic AV</option>
              </select>
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-zinc-400">
                <span>Dominance Bias</span>
                <span className="font-mono">{(config.dominance_bias * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={config.dominance_bias}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, dominance_bias: parseFloat(e.target.value) }))
                }
                className="w-full accent-amber-500"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-zinc-400">
                <span>Reaction Sensitivity</span>
                <span className="font-mono">{(config.reaction_sensitivity * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={config.reaction_sensitivity}
                onChange={(e) =>
                  setConfig((c) => ({
                    ...c,
                    reaction_sensitivity: parseFloat(e.target.value),
                  }))
                }
                className="w-full accent-fuchsia-500"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-zinc-400">
                <span>Split Tendency</span>
                <span className="font-mono">{(config.split_tendency * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={config.split_tendency}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, split_tendency: parseFloat(e.target.value) }))
                }
                className="w-full accent-sky-500"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-zinc-400">
                <span>Max Zoom</span>
                <span className="font-mono">{config.max_zoom.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min={1.0}
                max={1.55}
                step={0.05}
                value={config.max_zoom}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, max_zoom: parseFloat(e.target.value) }))
                }
                className="w-full accent-emerald-500"
              />
              <label className="inline-flex items-center gap-1.5 text-[11px] text-zinc-400 cursor-pointer pt-0.5">
                <input
                  type="checkbox"
                  checked={config.split_active_border}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, split_active_border: e.target.checked }))
                  }
                  className="accent-emerald-500"
                />
                Split Active Border
              </label>
            </div>
          </div>
        )}

        {errorMsg && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Synchronized Dual-Pane Player */}
      <DualPanePlayer
        originalUrl={originalUrl}
        reframedUrl={reframedUrl}
        analysis={analysis}
        aspectRatio={config.aspect_ratio}
        seekTime={seekTime}
        pinnedTrackId={config.pinned_track_id}
        onPinTrack={(tid) => {
          const next = { ...config, pinned_track_id: tid };
          setConfig(next);
          if (job?.job_id && analysis) {
            void handleReplan(next);
          }
        }}
        onTimeUpdate={(t) => setCurrentTime(t)}
      />

      {/* Interactive Cinematography Timeline */}
      {analysis && (
        <CinematographyTimeline
          analysis={analysis}
          currentTime={currentTime}
          overrides={config.segment_overrides}
          onChangeOverrides={(nextOv) =>
            setConfig((c) => ({ ...c, segment_overrides: nextOv }))
          }
          onSeek={(t) => {
            setSeekTime(t);
            setCurrentTime(t);
          }}
        />
      )}

      {/* Viral Hook / Highlight Clips */}
      {analysis && analysis.highlights && analysis.highlights.length > 0 && (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-amber-400">
              <Flame className="w-4 h-4" />
              Auto Viral Hook / Highlight Clips
            </span>
            <span className="text-[11px] text-zinc-400">
              Scored by audio energy, expression spikes, speaker turns & HOI
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {analysis.highlights.map((clip) => (
              <div
                key={clip.clip_id}
                className="rounded-lg border border-zinc-800 bg-zinc-950/80 p-3 space-y-2"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-zinc-100">{clip.title}</div>
                    <div className="text-[11px] font-mono text-zinc-400">
                      {clip.start_sec.toFixed(1)}s – {clip.end_sec.toFixed(1)}s (
                      {(clip.end_sec - clip.start_sec).toFixed(1)}s)
                    </div>
                  </div>
                  <span className="rounded-full bg-amber-500/20 border border-amber-500/40 px-2 py-0.5 text-[11px] font-mono font-semibold text-amber-300">
                    {clip.score.toFixed(0)}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {clip.reasons.map((r) => (
                    <span
                      key={r}
                      className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-300"
                    >
                      {r}
                    </span>
                  ))}
                </div>
                <div className="flex items-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => {
                      setSeekTime(clip.start_sec);
                      setCurrentTime(clip.start_sec);
                    }}
                    className="flex-1 inline-flex items-center justify-center gap-1 rounded bg-zinc-800 hover:bg-zinc-700 px-2.5 py-1.5 text-[11px] font-medium text-zinc-200 cursor-pointer"
                  >
                    <Play className="w-3 h-3" /> Preview
                  </button>
                  {exportedClipUrls[clip.clip_id] ? (
                    <a
                      href={exportedClipUrls[clip.clip_id]}
                      download
                      className="flex-1 inline-flex items-center justify-center gap-1 rounded bg-emerald-600 hover:bg-emerald-500 px-2.5 py-1.5 text-[11px] font-semibold text-white"
                    >
                      <Download className="w-3 h-3" /> Download MP4
                    </a>
                  ) : (
                    <button
                      type="button"
                      onClick={() => void handleExportClip(clip)}
                      disabled={exportingClipId === clip.clip_id}
                      className="flex-1 inline-flex items-center justify-center gap-1 rounded bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 px-2.5 py-1.5 text-[11px] font-medium text-amber-200 cursor-pointer disabled:opacity-50"
                    >
                      {exportingClipId === clip.clip_id ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <Download className="w-3 h-3" />
                      )}
                      Export Clip
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Selected Run Metrics & VLM Judge Strip */}
      {analysis && activeTrajectory && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {[
            {
              label: "Subject Containment",
              val: `${(activeTrajectory.metrics.subject_containment_rate * 100).toFixed(1)}%`,
            },
            {
              label: "Face Clip Rate",
              val: `${(activeTrajectory.metrics.face_clip_rate * 100).toFixed(1)}%`,
            },
            {
              label: "Speaker Capture",
              val: `${(activeTrajectory.metrics.active_speaker_capture_rate * 100).toFixed(1)}%`,
            },
            {
              label: "Camera Jerk RMS",
              val: activeTrajectory.metrics.camera_jerk_rms.toFixed(4),
            },
            {
              label: "Static Hold Ratio",
              val: `${(activeTrajectory.metrics.static_hold_ratio * 100).toFixed(1)}%`,
            },
            {
              label: "Pipeline FPS",
              val: `${activeTrajectory.metrics.processing_fps.toFixed(1)} fps`,
            },
          ].map((m) => (
            <div
              key={m.label}
              className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3"
            >
              <div className="text-[11px] text-zinc-400">{m.label}</div>
              <div className="text-lg font-semibold font-mono text-zinc-100 mt-0.5">
                {m.val}
              </div>
            </div>
          ))}
        </div>
      )}

      {analysis?.vlm_judge && (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
              Gemini VLM Judge ({analysis.vlm_judge.status})
            </span>
            {analysis.vlm_judge.model && (
              <span className="text-xs font-mono text-zinc-400">
                {analysis.vlm_judge.model}
              </span>
            )}
          </div>
          {analysis.vlm_judge.status === "ok" ? (
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
              <div>
                <span className="text-zinc-400 block">Composite</span>
                <span className="font-mono text-base font-semibold text-emerald-300">
                  {analysis.vlm_judge.composite_score?.toFixed(2) ?? "—"} / 5
                </span>
              </div>
              <div>
                <span className="text-zinc-400 block">Subject Framing</span>
                <span className="font-mono text-sm text-zinc-100">
                  {analysis.vlm_judge.subject_framing?.toFixed(2) ?? "—"}
                </span>
              </div>
              <div>
                <span className="text-zinc-400 block">Headroom / Clip</span>
                <span className="font-mono text-sm text-zinc-100">
                  {analysis.vlm_judge.headroom_and_clipping?.toFixed(2) ?? "—"}
                </span>
              </div>
              <div>
                <span className="text-zinc-400 block">Aesthetics</span>
                <span className="font-mono text-sm text-zinc-100">
                  {analysis.vlm_judge.composition_aesthetics?.toFixed(2) ?? "—"}
                </span>
              </div>
              <div>
                <span className="text-zinc-400 block">Context</span>
                <span className="font-mono text-sm text-zinc-100">
                  {analysis.vlm_judge.context_preservation?.toFixed(2) ?? "—"}
                </span>
              </div>
            </div>
          ) : (
            <p className="text-xs text-zinc-400">
              {analysis.vlm_judge.reason || "VLM Judge skipped or unavailable."}
            </p>
          )}
        </div>
      )}
    </div>
  );
};
