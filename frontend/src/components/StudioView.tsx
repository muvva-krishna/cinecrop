import React, { useEffect, useRef, useState } from "react";
import {
  Check,
  Download,
  Film,
  Flame,
  Loader2,
  Pin,
  Play,
  Plus,
  RefreshCw,
  Scissors,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import {
  createJob,
  deleteJob,
  exportHighlightClip,
  getJob,
  getJobAnalysis,
  getPresets,
  listJobs,
  replanJob,
} from "../api";
import type {
  AnalysisPayload,
  AspectRatio,
  ClipMode,
  ClipModeMeta,
  ExportResolution,
  HighlightClip,
  JobEvent,
  JobStatus,
  JobSummary,
  PlannerConfig,
  PresetMeta,
  PresetMode,
} from "../types";
import { CinematographyTimeline } from "./CinematographyTimeline";
import { DualPanePlayer } from "./DualPanePlayer";

const ACTIVE_JOB_STORAGE_KEY = "cinecrop_active_job_id";

const DEFAULT_PRESETS: PresetMeta[] = [
  {
    id: "podcast_smart",
    name: "Podcast Smart Cut",
    tagline: "Auto speaker focus + debate split-screen",
    description:
      "Follows whoever is actively speaking and automatically switches to 2-person split-screen during debates or rapid back-and-forth.",
  },
  {
    id: "speaker_focus",
    name: "Speaker Focus",
    tagline: "Full-screen single speaker + punch-in zoom",
    description:
      "Always stays full-screen on the active speaker with smooth panning and punch-ins on vocal peaks. Never splits the screen.",
  },
  {
    id: "split_cohost",
    name: "Split-Screen Co-Host",
    tagline: "Always-on 2-panel podcast layout",
    description:
      "Stacks the top 2 speakers vertically (top & bottom) with an active-speaker border so both hosts stay visible.",
  },
  {
    id: "product_demo",
    name: "Product & Demo",
    tagline: "Presenter + held object framing",
    description:
      "Tracks hands and foreground items while ignoring background furniture, framing both the presenter and the product.",
  },
];

const DEFAULT_CLIP_MODES: ClipModeMeta[] = [
  {
    id: "full",
    name: "Full Video",
    description: "Reframe the entire uploaded video from start to finish.",
  },
  {
    id: "remove_silence",
    name: "Remove Silence",
    description: "Automatically cut dead-air pauses (>0.65s) for tight-paced Reels.",
  },
  {
    id: "best_moments",
    name: "Best Viral Moments",
    description: "Surface the top high-energy debate & hook clips for 1-click export.",
  },
  {
    id: "custom_trim",
    name: "Custom Trim",
    description: "Render only your chosen Start and End timestamps.",
  },
];

export const StudioView: React.FC = () => {
  const [presets, setPresets] = useState<PresetMeta[]>(DEFAULT_PRESETS);
  const [clipModes, setClipModes] = useState<ClipModeMeta[]>(DEFAULT_CLIP_MODES);
  const [savedJobs, setSavedJobs] = useState<JobSummary[]>([]);

  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [showUploadBox, setShowUploadBox] = useState(false);

  const [config, setConfig] = useState<PlannerConfig>({
    planner: "l1_optimal",
    asd_mode: "light_asd",
    aspect_ratio: "9:16",
    preset_mode: "podcast_smart",
    clip_mode: "full",
    clip_start_sec: null,
    clip_end_sec: null,
    export_resolution: "standard",
    pinned_track_id: null,
  });

  const [job, setJob] = useState<JobStatus | null>(null);
  const [jobEvent, setJobEvent] = useState<JobEvent | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisPayload | null>(null);
  const [reframedVersionUrl, setReframedVersionUrl] = useState<string | null>(null);

  const [isRunning, setIsRunning] = useState(false);
  const [isReplanning, setIsReplanning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [currentTime, setCurrentTime] = useState(0);
  const [seekTime, setSeekTime] = useState<number | null>(null);
  const [exportingClipId, setExportingClipId] = useState<string | null>(null);
  const [exportedClipUrls, setExportedClipUrls] = useState<Record<string, string>>({});

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  const loadPersistedJob = async (jobId: string) => {
    try {
      const [st, payload] = await Promise.all([
        getJob(jobId),
        getJobAnalysis(jobId),
      ]);
      setJob(st);
      setAnalysis(payload);
      setConfig(payload.config);
      setReframedVersionUrl(st.reframed_url);
      setUploadedFile(null);
      setShowUploadBox(false);
      setExportedClipUrls({});
      localStorage.setItem(ACTIVE_JOB_STORAGE_KEY, jobId);
    } catch {
      localStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
    }
  };

  const refreshSavedJobs = async () => {
    try {
      const jobs = await listJobs();
      setSavedJobs(jobs);
      return jobs;
    } catch {
      return [];
    }
  };

  useEffect(() => {
    void getPresets()
      .then((res) => {
        if (res.presets?.length) setPresets(res.presets);
        if (res.clip_modes?.length) setClipModes(res.clip_modes);
      })
      .catch(() => {});

    void refreshSavedJobs().then((jobs) => {
      const storedId = localStorage.getItem(ACTIVE_JOB_STORAGE_KEY);
      const target =
        jobs.find((j) => j.job_id === storedId && j.status === "completed") ||
        jobs.find((j) => j.status === "completed");
      if (target) {
        void loadPersistedJob(target.job_id);
      } else {
        setShowUploadBox(true);
      }
    });
  }, []);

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
    setLocalPreviewUrl(URL.createObjectURL(file));
    setAnalysis(null);
    setJob(null);
    setReframedVersionUrl(null);
    setExportedClipUrls({});
    setErrorMsg(null);
    setShowUploadBox(false);
  };

  const originalUrl = job?.original_url ?? localPreviewUrl ?? null;
  const reframedUrl =
    reframedVersionUrl ?? (job?.status === "completed" ? job.reframed_url : null);

  const isDirty =
    Boolean(analysis) &&
    (analysis!.config.preset_mode !== config.preset_mode ||
      analysis!.config.clip_mode !== config.clip_mode ||
      analysis!.config.aspect_ratio !== config.aspect_ratio ||
      analysis!.config.export_resolution !== config.export_resolution ||
      analysis!.config.pinned_track_id !== config.pinned_track_id ||
      analysis!.config.clip_start_sec !== config.clip_start_sec ||
      analysis!.config.clip_end_sec !== config.clip_end_sec);

  const finalizeJob = async (jobId: string) => {
    try {
      const updated = await getJob(jobId);
      setJob(updated);
      if (updated.status === "completed") {
        const payload = await getJobAnalysis(jobId);
        setAnalysis(payload);
        setConfig(payload.config);
        setReframedVersionUrl(updated.reframed_url);
        setUploadedFile(null);
        if (localPreviewUrl) {
          URL.revokeObjectURL(localPreviewUrl);
          setLocalPreviewUrl(null);
        }
        localStorage.setItem(ACTIVE_JOB_STORAGE_KEY, jobId);
        await refreshSavedJobs();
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
    if (!uploadedFile) return;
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
      message: "Uploading & starting...",
    });

    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }

    try {
      const created = await createJob({ file: uploadedFile, config });
      setJob(created);

      const es = new EventSource(
        `/api/jobs/${encodeURIComponent(created.job_id)}/events`
      );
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
          // ignore malformed chunk
        }
      };

      es.onerror = () => {
        es.close();
        eventSourceRef.current = null;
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

  const handleReplan = async (overrideCfg?: PlannerConfig) => {
    if (!job?.job_id || !analysis) return;
    setIsReplanning(true);
    setErrorMsg(null);
    try {
      const targetCfg = overrideCfg ?? config;
      const res = await replanJob(job.job_id, targetCfg);
      setAnalysis(res.analysis);
      setConfig(res.analysis.config);
      setReframedVersionUrl(res.reframed_url);
      setExportedClipUrls({});
      await refreshSavedJobs();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Re-render failed");
    } finally {
      setIsReplanning(false);
    }
  };

  const handleDeleteJob = async (jobId: string) => {
    try {
      await deleteJob(jobId);
      const next = await refreshSavedJobs();
      if (job?.job_id === jobId) {
        localStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
        setJob(null);
        setAnalysis(null);
        setReframedVersionUrl(null);
        if (next.length > 0) {
          void loadPersistedJob(next[0].job_id);
        } else {
          setShowUploadBox(true);
        }
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Delete failed");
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
        aspect_ratio: config.aspect_ratio,
        export_resolution: config.export_resolution,
      });
      setExportedClipUrls((prev) => ({
        ...prev,
        [clip.clip_id]: res.download_url,
      }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Clip export failed");
    } finally {
      setExportingClipId(null);
    }
  };

  const activeClipMeta = clipModes.find((c) => c.id === config.clip_mode);
  const silenceSavedSec =
    analysis?.config.clip_mode === "remove_silence" &&
    analysis.trimmed_duration_sec != null
      ? Math.max(0, analysis.meta.duration_sec - analysis.trimmed_duration_sec)
      : 0;

  return (
    <div className="space-y-4">
      {/* Saved / Recent Videos Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-zinc-800 bg-zinc-900/60 px-3 py-2.5">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1.5 font-medium text-zinc-400 mr-1">
            <Film className="w-3.5 h-3.5 text-amber-400" />
            My Videos:
          </span>
          {savedJobs.length === 0 && !uploadedFile && (
            <span className="text-zinc-500">No rendered videos yet</span>
          )}
          {savedJobs.map((j) => {
            const active = job?.job_id === j.job_id && !uploadedFile;
            return (
              <div
                key={j.job_id}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition-colors ${
                  active
                    ? "border-amber-500/60 bg-amber-500/15 text-amber-200"
                    : "border-zinc-700 bg-zinc-950 text-zinc-300 hover:border-zinc-500"
                }`}
              >
                <button
                  type="button"
                  onClick={() => void loadPersistedJob(j.job_id)}
                  className="truncate max-w-[180px] text-left cursor-pointer"
                >
                  {j.original_filename}{" "}
                  <span className="text-zinc-400 font-mono">
                    ({(j.trimmed_duration_sec ?? j.duration_sec).toFixed(0)}s)
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => void handleDeleteJob(j.job_id)}
                  className="text-zinc-500 hover:text-rose-400 cursor-pointer"
                  title="Delete video"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>
            );
          })}
        </div>

        <button
          type="button"
          onClick={() => {
            setShowUploadBox((v) => !v);
            if (!showUploadBox) fileInputRef.current?.click();
          }}
          className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-100 cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5 text-amber-400" />
          Upload New Video
        </button>
      </div>

      {/* Upload Dropzone */}
      {(showUploadBox || (!originalUrl && !uploadedFile)) && (
        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            handleFileSelect(e.dataTransfer.files?.[0]);
          }}
          onClick={() => fileInputRef.current?.click()}
          className="cursor-pointer rounded-xl border-2 border-dashed border-zinc-700 hover:border-amber-500/70 bg-zinc-900/50 p-8 text-center space-y-2 transition-colors"
        >
          <Upload className="w-8 h-8 text-amber-400 mx-auto" />
          <div className="text-sm font-medium text-zinc-200">
            Drop your podcast, interview, or product video here (MP4 / MOV / WebM)
          </div>
          <div className="text-xs text-zinc-400">
            Runs 100% locally on your machine — click to browse
          </div>
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        accept="video/*"
        className="hidden"
        onChange={(e) => handleFileSelect(e.target.files?.[0])}
      />

      {/* Simple 4-Mode Selector + Clipping + Export Controls */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-4">
        {/* Step 1: Framing Mode Cards */}
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              1. Choose Framing Mode
            </div>
            {analysis && !uploadedFile && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] text-emerald-300">
                {isReplanning ? (
                  <>
                    <Loader2 className="w-3 h-3 animate-spin" />
                    Adjusting camera & rendering...
                  </>
                ) : (
                  "Video analyzed ✓ — mode & quality switches only adjust framing (no re-processing)"
                )}
              </span>
            )}
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
            {presets.map((p) => {
              const selected = config.preset_mode === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  disabled={isReplanning || isRunning}
                  onClick={() => {
                    const next = { ...config, preset_mode: p.id as PresetMode };
                    setConfig(next);
                    if (analysis && job?.job_id && !uploadedFile) {
                      void handleReplan(next);
                    }
                  }}
                  className={`text-left rounded-xl border p-3 transition-all cursor-pointer space-y-1 disabled:opacity-60 ${
                    selected
                      ? "border-amber-500 bg-amber-500/10"
                      : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-600"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`text-xs font-semibold ${
                        selected ? "text-amber-300" : "text-zinc-100"
                      }`}
                    >
                      {p.name}
                    </span>
                    {selected && <Check className="w-3.5 h-3.5 text-amber-400" />}
                  </div>
                  <div className="text-[11px] font-medium text-zinc-400">
                    {p.tagline}
                  </div>
                  <p className="text-[11px] leading-relaxed text-zinc-500">
                    {p.description}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Step 2: Podcast Clipping Style & Format/Quality */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 pt-3 border-t border-zinc-800/80 items-start">
          {/* Clipping Style */}
          <div className="lg:col-span-7 space-y-2">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-zinc-400">
              <Scissors className="w-3.5 h-3.5 text-sky-400" />
              2. Clipping Style
            </div>
            <div className="flex flex-wrap gap-2">
              {clipModes.map((cm) => {
                const selected = config.clip_mode === cm.id;
                return (
                  <button
                    key={cm.id}
                    type="button"
                    disabled={isReplanning || isRunning}
                    onClick={() => {
                      const next: PlannerConfig = {
                        ...config,
                        clip_mode: cm.id as ClipMode,
                        clip_start_sec:
                          cm.id === "custom_trim"
                            ? config.clip_start_sec ?? 0
                            : config.clip_start_sec,
                        clip_end_sec:
                          cm.id === "custom_trim"
                            ? config.clip_end_sec ??
                              (analysis?.meta.duration_sec ?? 15)
                            : config.clip_end_sec,
                      };
                      setConfig(next);
                      if (
                        analysis &&
                        job?.job_id &&
                        !uploadedFile &&
                        cm.id !== "custom_trim"
                      ) {
                        void handleReplan(next);
                      }
                    }}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors disabled:opacity-60 ${
                      selected
                        ? "border-sky-500 bg-sky-500/15 text-sky-200"
                        : "border-zinc-700 bg-zinc-950 text-zinc-300 hover:border-zinc-500"
                    }`}
                  >
                    {cm.name}
                  </button>
                );
              })}
            </div>
            {activeClipMeta && (
              <p className="text-[11px] text-zinc-400">
                {activeClipMeta.description}
              </p>
            )}

            {config.clip_mode === "custom_trim" && (
              <div className="flex flex-wrap items-center gap-2 text-xs pt-1">
                <span className="text-zinc-400">Start (s):</span>
                <input
                  type="number"
                  step="0.5"
                  min="0"
                  value={config.clip_start_sec ?? 0}
                  onChange={(e) =>
                    setConfig((c) => ({
                      ...c,
                      clip_start_sec: parseFloat(e.target.value) || 0,
                    }))
                  }
                  className="w-20 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 font-mono"
                />
                <button
                  type="button"
                  onClick={() =>
                    setConfig((c) => ({
                      ...c,
                      clip_start_sec: Number(currentTime.toFixed(1)),
                    }))
                  }
                  className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-[11px] text-zinc-300 cursor-pointer"
                >
                  Use Playhead
                </button>
                <span className="text-zinc-400 ml-2">End (s):</span>
                <input
                  type="number"
                  step="0.5"
                  min="0.5"
                  value={config.clip_end_sec ?? 15}
                  onChange={(e) =>
                    setConfig((c) => ({
                      ...c,
                      clip_end_sec: parseFloat(e.target.value) || 1,
                    }))
                  }
                  className="w-20 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 font-mono"
                />
                <button
                  type="button"
                  onClick={() =>
                    setConfig((c) => ({
                      ...c,
                      clip_end_sec: Number(currentTime.toFixed(1)),
                    }))
                  }
                  className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-[11px] text-zinc-300 cursor-pointer"
                >
                  Use Playhead
                </button>
              </div>
            )}

            {silenceSavedSec > 0.2 && (
              <div className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] text-emerald-300">
                Cut {silenceSavedSec.toFixed(1)}s of dead air (
                {analysis!.meta.duration_sec.toFixed(1)}s →{" "}
                {analysis!.trimmed_duration_sec!.toFixed(1)}s)
              </div>
            )}
          </div>

          {/* Aspect Ratio, Resolution (changeable post-render!) & Render Action */}
          <div className="lg:col-span-5 space-y-2">
            <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              3. Format & Resolution (Change Anytime)
            </div>
            <div className="grid grid-cols-2 gap-2">
              <select
                value={config.aspect_ratio}
                disabled={isReplanning || isRunning}
                onChange={(e) => {
                  const next = {
                    ...config,
                    aspect_ratio: e.target.value as AspectRatio,
                  };
                  setConfig(next);
                  if (analysis && job?.job_id && !uploadedFile) {
                    void handleReplan(next);
                  }
                }}
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-xs text-zinc-100 disabled:opacity-60"
              >
                <option value="9:16">9:16 Reels / Shorts</option>
                <option value="4:5">4:5 Portrait Feed</option>
                <option value="1:1">1:1 Square</option>
              </select>

              <select
                value={config.export_resolution}
                disabled={isReplanning || isRunning}
                onChange={(e) => {
                  const next = {
                    ...config,
                    export_resolution: e.target.value as ExportResolution,
                  };
                  setConfig(next);
                  if (analysis && job?.job_id && !uploadedFile) {
                    void handleReplan(next);
                  }
                }}
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-xs text-zinc-100 disabled:opacity-60"
              >
                <option value="standard">720p Fast</option>
                <option value="hd_1080p">1080p Full HD</option>
              </select>
            </div>

            <div className="flex flex-wrap items-center gap-2 pt-1">
              {uploadedFile && (
                <button
                  type="button"
                  onClick={handleRun}
                  disabled={isRunning}
                  className="flex-1 inline-flex items-center justify-center gap-2 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-zinc-950 font-semibold text-xs px-4 py-2.5 cursor-pointer"
                >
                  {isRunning ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Processing...
                    </>
                  ) : (
                    <>
                      <Play className="w-4 h-4 fill-current" />
                      Render Video
                    </>
                  )}
                </button>
              )}

              {analysis && job?.job_id && !uploadedFile && (
                <button
                  type="button"
                  onClick={() => void handleReplan()}
                  disabled={isReplanning || isRunning}
                  className={`flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg font-semibold text-xs px-4 py-2.5 cursor-pointer transition-colors ${
                    isDirty
                      ? "bg-amber-500 hover:bg-amber-400 text-zinc-950"
                      : "border border-zinc-700 bg-zinc-800 hover:bg-zinc-700 text-zinc-200"
                  }`}
                >
                  {isReplanning ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      Re-rendering...
                    </>
                  ) : (
                    <>
                      <RefreshCw className="w-3.5 h-3.5" />
                      {isDirty ? "Apply Changes (~2s)" : "Re-render (~2s)"}
                    </>
                  )}
                </button>
              )}

              {config.pinned_track_id !== null && (
                <button
                  type="button"
                  onClick={() => {
                    const next = { ...config, pinned_track_id: null };
                    setConfig(next);
                    if (job?.job_id && analysis) void handleReplan(next);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-yellow-500/40 bg-yellow-500/15 px-2.5 py-2 text-xs text-yellow-200 cursor-pointer"
                  title="Clear subject lock"
                >
                  <Pin className="w-3 h-3" /> #{config.pinned_track_id}
                  <X className="w-3 h-3" />
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Live Progress */}
        {isRunning && jobEvent && (
          <div className="flex items-center gap-3 pt-2 border-t border-zinc-800/80">
            <div className="flex-1 h-2 rounded-full bg-zinc-800 overflow-hidden">
              <div
                className="h-full bg-amber-500 transition-all duration-300"
                style={{ width: `${Math.round((jobEvent.progress || 0) * 100)}%` }}
              />
            </div>
            <span className="text-[11px] font-mono text-zinc-300">
              {jobEvent.message}
            </span>
          </div>
        )}

        {errorMsg && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Dual-Pane Video Player */}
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

      {/* Timeline */}
      {analysis && (
        <CinematographyTimeline
          analysis={analysis}
          currentTime={currentTime}
          onSeek={(t) => {
            setSeekTime(t);
            setCurrentTime(t);
          }}
        />
      )}

      {/* Best Viral Moments (always available after analysis, highlighted when best_moments selected) */}
      {analysis && analysis.highlights && analysis.highlights.length > 0 && (
        <div
          className={`rounded-xl border p-4 space-y-3 ${
            config.clip_mode === "best_moments"
              ? "border-amber-500/60 bg-amber-500/5"
              : "border-zinc-800 bg-zinc-900/70"
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-amber-400">
              <Flame className="w-4 h-4" />
              Best Viral Moments (Ready to Export)
            </span>
            <span className="text-[11px] text-zinc-400">
              Exported in {config.aspect_ratio} ·{" "}
              {config.export_resolution === "hd_1080p" ? "1080p HD" : "720p"}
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
                    <div className="text-xs font-semibold text-zinc-100">
                      {clip.title}
                    </div>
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
    </div>
  );
};
