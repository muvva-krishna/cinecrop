import React, { useEffect, useRef, useState } from "react";
import {
  Download,
  Eye,
  Pause,
  Play,
  RotateCcw,
  Smartphone,
} from "lucide-react";
import type {
  AnalysisPayload,
  AspectRatio,
  CameraFrameDecision,
  FramePerception,
} from "../types";

interface DualPanePlayerProps {
  originalUrl: string | null;
  reframedUrl: string | null;
  analysis: AnalysisPayload | null;
  aspectRatio: AspectRatio;
  seekTime: number | null;
  pinnedTrackId?: number | null;
  onPinTrack?: (trackId: number | null) => void;
  onTimeUpdate: (timeSec: number, frameIdx: number) => void;
}

const ASPECT_CLASS: Record<AspectRatio, string> = {
  "9:16": "aspect-[9/16] max-h-[430px]",
  "4:5": "aspect-[4/5] max-h-[430px]",
  "1:1": "aspect-square max-h-[430px]",
};

function findNearestFrame<T extends { frame_idx: number }>(
  items: T[],
  frameIdx: number
): T | undefined {
  if (items.length === 0) return undefined;
  let lo = 0;
  let hi = items.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (items[mid].frame_idx < frameIdx) lo = mid + 1;
    else hi = mid;
  }
  if (
    lo > 0 &&
    Math.abs(items[lo - 1].frame_idx - frameIdx) <
      Math.abs(items[lo].frame_idx - frameIdx)
  ) {
    return items[lo - 1];
  }
  return items[lo];
}

export const DualPanePlayer: React.FC<DualPanePlayerProps> = ({
  originalUrl,
  reframedUrl,
  analysis,
  aspectRatio,
  seekTime,
  pinnedTrackId = null,
  onPinTrack,
  onTimeUpdate,
}) => {
  const origRef = useRef<HTMLVideoElement | null>(null);
  const reframedRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showCrop, setShowCrop] = useState(true);
  const [showSafeZone, setShowSafeZone] = useState(false);

  const fps = analysis?.meta.fps || 25;
  const isTrimmedOutput =
    analysis?.config.clip_mode === "remove_silence" ||
    analysis?.config.clip_mode === "custom_trim";

  useEffect(() => {
    if (seekTime === null) return;
    if (origRef.current) {
      origRef.current.currentTime = seekTime;
    }
    if (reframedRef.current && reframedUrl && !isTrimmedOutput) {
      reframedRef.current.currentTime = seekTime;
    }
    setCurrentTime(seekTime);
  }, [seekTime, reframedUrl, isTrimmedOutput]);

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
  }, [originalUrl, reframedUrl]);

  useEffect(() => {
    let rafId = 0;

    const drawOverlay = () => {
      const video = origRef.current;
      const canvas = canvasRef.current;
      if (video && canvas) {
        const rect = video.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          if (
            canvas.width !== Math.round(rect.width) ||
            canvas.height !== Math.round(rect.height)
          ) {
            canvas.width = Math.round(rect.width);
            canvas.height = Math.round(rect.height);
          }
          const ctx = canvas.getContext("2d");
          if (ctx) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            const t = video.currentTime;
            const frameIdx = Math.round(t * fps);

            if (analysis) {
              const frame: FramePerception | undefined = findNearestFrame(
                analysis.frames,
                frameIdx
              );
              const selectedDecisions =
                analysis.trajectories[analysis.config.planner]?.decisions ?? [];
              const decision: CameraFrameDecision | undefined = findNearestFrame(
                selectedDecisions,
                frameIdx
              );

              const w = canvas.width;
              const h = canvas.height;

              if (showCrop && decision) {
                if (decision.mode === "wide_blur") {
                  ctx.strokeStyle = "#a855f7";
                  ctx.lineWidth = 2.5;
                  ctx.strokeRect(2, 2, w - 4, h - 4);
                  ctx.fillStyle = "rgba(168, 85, 247, 0.9)";
                  ctx.fillRect(8, 8, 150, 20);
                  ctx.fillStyle = "#ffffff";
                  ctx.font = "600 11px Inter, sans-serif";
                  ctx.fillText("WIDE BLUR", 14, 22);
                } else {
                  ctx.fillStyle = "rgba(0, 0, 0, 0.42)";
                  ctx.fillRect(0, 0, w, h);

                  decision.crops.forEach((crop, idx) => {
                    const cx1 = crop.x1 * w;
                    const cy1 = crop.y1 * h;
                    const cw = (crop.x2 - crop.x1) * w;
                    const ch = (crop.y2 - crop.y1) * h;

                    ctx.clearRect(cx1, cy1, cw, ch);
                    ctx.strokeStyle =
                      decision.mode === "split" ? "#38bdf8" : "#f59e0b";
                    ctx.lineWidth = 2.5;
                    ctx.strokeRect(cx1, cy1, cw, ch);

                    ctx.fillStyle =
                      decision.mode === "split" ? "#38bdf8" : "#f59e0b";
                    ctx.font = "600 11px Inter, sans-serif";
                    const zoomTag =
                      decision.zoom_scale && decision.zoom_scale > 1.03
                        ? ` · ${decision.zoom_scale.toFixed(2)}x`
                        : "";
                    const label =
                      decision.mode === "split"
                        ? `PANEL ${idx + 1}`
                        : `FRAME${zoomTag}`;
                    ctx.fillText(label, cx1 + 6, Math.max(14, cy1 + 15));
                  });
                }
              }

              if (showBoxes && frame) {
                for (const trk of frame.tracks) {
                  const x1 = trk.bbox.x1 * w;
                  const y1 = trk.bbox.y1 * h;
                  const bw = (trk.bbox.x2 - trk.bbox.x1) * w;
                  const bh = (trk.bbox.y2 - trk.bbox.y1) * h;
                  const isPinned =
                    pinnedTrackId !== null && trk.track_id === pinnedTrackId;
                  const hasHoi = (trk.hoi_score ?? 0) >= 0.32;

                  ctx.strokeStyle = isPinned
                    ? "#facc15"
                    : trk.is_speaking
                      ? "#10b981"
                      : hasHoi
                        ? "#06b6d4"
                        : "#60a5fa";
                  ctx.lineWidth = isPinned || trk.is_speaking ? 2.5 : 1.5;
                  ctx.strokeRect(x1, y1, bw, bh);

                  const tag = isPinned
                    ? `PINNED #${trk.track_id}`
                    : trk.is_speaking
                      ? `#${trk.track_id} Speaking`
                      : trk.label !== "person"
                        ? `#${trk.track_id} ${trk.label}`
                        : `#${trk.track_id}`;
                  ctx.font = "600 11px Inter, sans-serif";
                  const tw = ctx.measureText(tag).width + 10;
                  const ty = Math.max(16, y1 - 4);
                  ctx.fillStyle = isPinned
                    ? "rgba(250, 204, 21, 0.92)"
                    : trk.is_speaking
                      ? "rgba(16, 185, 129, 0.9)"
                      : "rgba(24, 24, 27, 0.85)";
                  ctx.fillRect(x1, ty - 14, tw, 17);
                  ctx.fillStyle =
                    isPinned || trk.is_speaking ? "#022c22" : "#f4f4f5";
                  ctx.fillText(tag, x1 + 5, ty - 2);
                }
              }
            }
          }
        }

        const refVid = reframedRef.current;
        if (refVid && reframedUrl && !isTrimmedOutput && !video.paused) {
          const drift = Math.abs(refVid.currentTime - video.currentTime);
          if (drift > 0.09) {
            refVid.currentTime = video.currentTime;
          }
          if (refVid.paused) {
            refVid.play().catch(() => {});
          }
        }
      }
      rafId = requestAnimationFrame(drawOverlay);
    };

    rafId = requestAnimationFrame(drawOverlay);
    return () => cancelAnimationFrame(rafId);
  }, [analysis, fps, showBoxes, showCrop, pinnedTrackId, reframedUrl, isTrimmedOutput]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!analysis || !onPinTrack || !canvasRef.current || !origRef.current)
      return;
    const rect = canvasRef.current.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / Math.max(1, rect.width);
    const ny = (e.clientY - rect.top) / Math.max(1, rect.height);
    const frameIdx = Math.round(origRef.current.currentTime * fps);
    const frame = findNearestFrame(analysis.frames, frameIdx);
    if (!frame) return;

    const hits = frame.tracks
      .filter(
        (t) =>
          nx >= t.bbox.x1 &&
          nx <= t.bbox.x2 &&
          ny >= t.bbox.y1 &&
          ny <= t.bbox.y2
      )
      .sort(
        (a, b) =>
          (a.bbox.x2 - a.bbox.x1) * (a.bbox.y2 - a.bbox.y1) -
          (b.bbox.x2 - b.bbox.x1) * (b.bbox.y2 - b.bbox.y1)
      );
    if (hits.length > 0) {
      const targetId = hits[0].track_id;
      onPinTrack(pinnedTrackId === targetId ? null : targetId);
    }
  };

  const togglePlay = () => {
    const orig = origRef.current;
    const refVid = reframedRef.current;
    if (!orig) return;
    if (orig.paused) {
      orig.play().catch(() => {});
      if (refVid && reframedUrl && !isTrimmedOutput) {
        refVid.currentTime = orig.currentTime;
        refVid.play().catch(() => {});
      }
      setIsPlaying(true);
    } else {
      orig.pause();
      if (refVid) refVid.pause();
      setIsPlaying(false);
    }
  };

  const handleScrub = (e: React.ChangeEvent<HTMLInputElement>) => {
    const t = parseFloat(e.target.value);
    if (origRef.current) origRef.current.currentTime = t;
    if (reframedRef.current && reframedUrl && !isTrimmedOutput) {
      reframedRef.current.currentTime = t;
    }
    setCurrentTime(t);
    onTimeUpdate(t, Math.round(t * fps));
  };

  const handleRestart = () => {
    if (origRef.current) origRef.current.currentTime = 0;
    if (reframedRef.current && reframedUrl && !isTrimmedOutput) {
      reframedRef.current.currentTime = 0;
    }
    setCurrentTime(0);
    onTimeUpdate(0, 0);
  };

  const formatTime = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    const ms = Math.floor((sec % 1) * 10);
    return `${m}:${s.toString().padStart(2, "0")}.${ms}`;
  };

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
      {/* Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-1 border-b border-zinc-800/80">
        <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-400">
          <Eye className="w-3.5 h-3.5 text-amber-400" />
          <button
            type="button"
            onClick={() => setShowBoxes((v) => !v)}
            className={`px-2 py-0.5 rounded border text-xs cursor-pointer ${
              showBoxes
                ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
                : "bg-zinc-800 text-zinc-400 border-zinc-700"
            }`}
          >
            Subject Boxes
          </button>
          <button
            type="button"
            onClick={() => setShowCrop((v) => !v)}
            className={`px-2 py-0.5 rounded border text-xs cursor-pointer ${
              showCrop
                ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
                : "bg-zinc-800 text-zinc-400 border-zinc-700"
            }`}
          >
            Crop Frame
          </button>
          <button
            type="button"
            onClick={() => setShowSafeZone((v) => !v)}
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-xs cursor-pointer ${
              showSafeZone
                ? "bg-sky-500/20 text-sky-300 border-sky-500/40"
                : "bg-zinc-800 text-zinc-400 border-zinc-700"
            }`}
          >
            <Smartphone className="w-3 h-3" />
            Reels Safe Zone
          </button>
          {analysis && onPinTrack && (
            <span className="text-[11px] text-zinc-500 hidden sm:inline">
              Tip: Click any person or object to lock focus
            </span>
          )}
        </div>

        {reframedUrl && (
          <a
            href={`${reframedUrl}${reframedUrl.includes("?") ? "&" : "?"}download=1`}
            download="cinecrop_reframed.mp4"
            className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            Download MP4
          </a>
        )}
      </div>

      {/* Dual-Pane Video Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
        {/* Left: 16:9 Original */}
        <div className="lg:col-span-8 space-y-1.5">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span className="font-medium text-zinc-200">
              Original Video {analysis ? `— ${analysis.original_filename}` : ""}
            </span>
            {analysis && (
              <span className="font-mono text-[11px] text-zinc-400">
                {analysis.meta.width}x{analysis.meta.height} ·{" "}
                {analysis.meta.duration_sec.toFixed(1)}s
              </span>
            )}
          </div>
          <div className="relative w-full aspect-video bg-black rounded-lg overflow-hidden border border-zinc-800">
            {originalUrl ? (
              <>
                <video
                  ref={origRef}
                  src={originalUrl}
                  playsInline
                  className="w-full h-full object-contain"
                  onLoadedMetadata={(e) => {
                    setDuration(e.currentTarget.duration || 0);
                  }}
                  onTimeUpdate={(e) => {
                    const t = e.currentTarget.currentTime;
                    setCurrentTime(t);
                    onTimeUpdate(t, Math.round(t * fps));
                  }}
                  onEnded={() => {
                    setIsPlaying(false);
                    if (reframedRef.current && !isTrimmedOutput) {
                      reframedRef.current.pause();
                    }
                  }}
                />
                <canvas
                  ref={canvasRef}
                  onClick={handleCanvasClick}
                  className={`absolute inset-0 w-full h-full ${
                    analysis && onPinTrack
                      ? "pointer-events-auto cursor-pointer"
                      : "pointer-events-none"
                  }`}
                />
              </>
            ) : (
              <div className="flex items-center justify-center h-full text-sm text-zinc-500">
                Upload a video to begin
              </div>
            )}
          </div>
        </div>

        {/* Right: Reframed Output */}
        <div className="lg:col-span-4 space-y-1.5 flex flex-col items-center">
          <div className="w-full flex items-center justify-between text-xs text-zinc-400">
            <span className="font-medium text-zinc-200">
              Output ({aspectRatio} ·{" "}
              {analysis?.config.export_resolution === "hd_1080p" ? "1080p HD" : "720p"})
            </span>
            {isTrimmedOutput && analysis?.trimmed_duration_sec && (
              <span className="font-mono text-[11px] text-emerald-400">
                {analysis.trimmed_duration_sec.toFixed(1)}s
              </span>
            )}
          </div>
          <div
            className={`relative w-full ${ASPECT_CLASS[aspectRatio]} bg-black rounded-lg overflow-hidden border border-zinc-800 flex items-center justify-center`}
          >
            {reframedUrl ? (
              <>
                <video
                  ref={reframedRef}
                  src={reframedUrl}
                  muted={!isTrimmedOutput}
                  controls={isTrimmedOutput}
                  playsInline
                  className="w-full h-full object-contain"
                />
                {showSafeZone && (
                  <div className="absolute inset-0 pointer-events-none">
                    {/* Right-side Reels/TikTok icon bar zone */}
                    <div className="absolute right-1.5 bottom-16 w-10 h-44 rounded-lg border border-rose-400/60 bg-rose-500/15 flex items-center justify-center">
                      <span className="text-[9px] font-semibold text-rose-200 -rotate-90 whitespace-nowrap">
                        UI ICONS
                      </span>
                    </div>
                    {/* Bottom caption danger zone */}
                    <div className="absolute left-0 right-0 bottom-0 h-16 border-t border-rose-400/60 bg-rose-500/15 flex items-center justify-center">
                      <span className="text-[10px] font-semibold text-rose-200">
                        CAPTION / BUTTON SAFE ZONE
                      </span>
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="p-4 text-center text-xs text-zinc-500">
                Click Render Video to preview your {aspectRatio} output
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Unified Transport & Scrub Bar */}
      <div className="flex items-center gap-3 pt-1">
        <button
          type="button"
          onClick={togglePlay}
          disabled={!originalUrl}
          className="p-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-100 transition-colors cursor-pointer"
        >
          {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
        </button>
        <button
          type="button"
          onClick={handleRestart}
          disabled={!originalUrl}
          className="p-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-300 transition-colors cursor-pointer"
        >
          <RotateCcw className="w-4 h-4" />
        </button>

        <input
          type="range"
          min={0}
          max={duration || 0.01}
          step={0.01}
          value={currentTime}
          onChange={handleScrub}
          disabled={!originalUrl}
          className="flex-1 accent-amber-500 cursor-pointer"
        />

        <div className="font-mono text-xs text-zinc-400 min-w-[110px] text-right">
          {formatTime(currentTime)} / {formatTime(duration)}
        </div>
      </div>
    </div>
  );
};
