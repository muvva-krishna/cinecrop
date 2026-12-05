import React, { useEffect, useRef, useState } from "react";
import {
  Download,
  Eye,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import type {
  AnalysisPayload,
  AspectRatio,
  CameraFrameDecision,
  FramePerception,
} from "../types";

interface OverlayToggles {
  boxes: boolean;
  trackIds: boolean;
  speakerRing: boolean;
  attentionGrid: boolean;
  cropRect: boolean;
}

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
  "9:16": "aspect-[9/16] max-h-[420px]",
  "4:5": "aspect-[4/5] max-h-[420px]",
  "1:1": "aspect-square max-h-[420px]",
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
  if (lo > 0 && Math.abs(items[lo - 1].frame_idx - frameIdx) < Math.abs(items[lo].frame_idx - frameIdx)) {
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
  const [overlays, setOverlays] = useState<OverlayToggles>({
    boxes: true,
    trackIds: true,
    speakerRing: true,
    attentionGrid: false,
    cropRect: true,
  });

  const fps = analysis?.meta.fps || 30;

  // Handle external seek requests (e.g. from timeline click)
  useEffect(() => {
    if (seekTime === null) return;
    if (origRef.current) {
      origRef.current.currentTime = seekTime;
    }
    if (reframedRef.current && reframedUrl) {
      reframedRef.current.currentTime = seekTime;
    }
    setCurrentTime(seekTime);
  }, [seekTime, reframedUrl]);

  // Reset play state when video URL changes
  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
  }, [originalUrl, reframedUrl]);

  // requestAnimationFrame loop for canvas overlay + dual-pane sync
  useEffect(() => {
    let rafId = 0;

    const drawOverlay = () => {
      const video = origRef.current;
      const canvas = canvasRef.current;
      if (video && canvas) {
        const rect = video.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          if (canvas.width !== Math.round(rect.width) || canvas.height !== Math.round(rect.height)) {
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

              // 1. Attention / Motion Grid
              if (overlays.attentionGrid && frame?.attention_grid && frame.attention_grid.length > 0) {
                const grid = frame.attention_grid;
                const rows = grid.length;
                const cols = grid[0]?.length || 1;
                const cellW = w / cols;
                const cellH = h / rows;
                for (let r = 0; r < rows; r++) {
                  for (let c = 0; c < cols; c++) {
                    const val = Math.max(0, Math.min(1, grid[r][c] || 0));
                    if (val > 0.05) {
                      ctx.fillStyle = `rgba(245, 158, 11, ${val * 0.35})`;
                      ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
                    }
                  }
                }
                if (frame.motion_centroid) {
                  const [mx, my] = frame.motion_centroid;
                  ctx.beginPath();
                  ctx.arc(mx * w, my * h, 6, 0, Math.PI * 2);
                  ctx.fillStyle = "rgba(245, 158, 11, 0.9)";
                  ctx.fill();
                }
              }

              // 2. Virtual Crop Rectangles
              if (overlays.cropRect && decision) {
                if (decision.mode === "wide_blur") {
                  ctx.strokeStyle = "#a855f7";
                  ctx.lineWidth = 2.5;
                  ctx.strokeRect(2, 2, w - 4, h - 4);
                  ctx.fillStyle = "rgba(168, 85, 247, 0.92)";
                  ctx.fillRect(8, 8, 185, 20);
                  ctx.fillStyle = "#ffffff";
                  ctx.font = "600 11px Inter, sans-serif";
                  ctx.fillText(
                    `WIDE BLUR (${decision.director_reason || "Multi-Subject"})`,
                    14,
                    22
                  );
                } else {
                  // Dim outside crop
                  ctx.fillStyle = "rgba(0, 0, 0, 0.42)";
                  ctx.fillRect(0, 0, w, h);

                  decision.crops.forEach((crop, idx) => {
                    const cx1 = crop.x1 * w;
                    const cy1 = crop.y1 * h;
                    const cw = (crop.x2 - crop.x1) * w;
                    const ch = (crop.y2 - crop.y1) * h;

                    ctx.clearRect(cx1, cy1, cw, ch);
                    ctx.strokeStyle = decision.mode === "split" ? "#38bdf8" : "#f59e0b";
                    ctx.lineWidth = 2.5;
                    ctx.strokeRect(cx1, cy1, cw, ch);

                    // Rule of thirds guides inside crop
                    ctx.strokeStyle = "rgba(255,255,255,0.18)";
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(cx1 + cw / 3, cy1);
                    ctx.lineTo(cx1 + cw / 3, cy1 + ch);
                    ctx.moveTo(cx1 + (2 * cw) / 3, cy1);
                    ctx.lineTo(cx1 + (2 * cw) / 3, cy1 + ch);
                    ctx.stroke();

                    // Label
                    ctx.fillStyle = decision.mode === "split" ? "#38bdf8" : "#f59e0b";
                    ctx.font = "600 11px Inter, sans-serif";
                    const zoomTag =
                      decision.zoom_scale && decision.zoom_scale > 1.03
                        ? ` · ${decision.zoom_scale.toFixed(2)}x`
                        : "";
                    const reasonTag = decision.director_reason
                      ? ` · ${decision.director_reason}`
                      : "";
                    const label =
                      decision.mode === "split"
                        ? `SPLIT ${idx + 1}${reasonTag}`
                        : `CROP${zoomTag}${reasonTag}`;
                    ctx.fillText(label, cx1 + 6, Math.max(14, cy1 + 15));
                  });
                }
              }

              // 3. Tracked Subjects (Boxes, Track IDs, Active Speaker Ring, Expression, HOI, Pin)
              if (frame && (overlays.boxes || overlays.trackIds || overlays.speakerRing)) {
                for (const trk of frame.tracks) {
                  const x1 = trk.bbox.x1 * w;
                  const y1 = trk.bbox.y1 * h;
                  const bw = (trk.bbox.x2 - trk.bbox.x1) * w;
                  const bh = (trk.bbox.y2 - trk.bbox.y1) * h;
                  const isPinned = pinnedTrackId !== null && trk.track_id === pinnedTrackId;
                  const hasExpr = (trk.expression_score ?? 0) >= 0.42;
                  const hasHoi = (trk.hoi_score ?? 0) >= 0.32;

                  if (overlays.boxes) {
                    ctx.strokeStyle = isPinned
                      ? "#facc15"
                      : trk.is_speaking
                        ? "#10b981"
                        : hasHoi
                          ? "#06b6d4"
                          : "#60a5fa";
                    ctx.lineWidth = isPinned || trk.is_speaking ? 2.5 : 1.5;
                    ctx.strokeRect(x1, y1, bw, bh);

                    if (trk.face_bbox) {
                      const fx1 = trk.face_bbox.x1 * w;
                      const fy1 = trk.face_bbox.y1 * h;
                      const fw = (trk.face_bbox.x2 - trk.face_bbox.x1) * w;
                      const fh = (trk.face_bbox.y2 - trk.face_bbox.y1) * h;
                      ctx.strokeStyle = hasExpr
                        ? "#e879f9"
                        : trk.is_speaking
                          ? "#34d399"
                          : "#93c5fd";
                      ctx.lineWidth = hasExpr ? 2.2 : 1.5;
                      ctx.strokeRect(fx1, fy1, fw, fh);
                    }
                  }

                  if (overlays.speakerRing && (trk.is_speaking || hasExpr)) {
                    const anchor = trk.face_bbox || trk.bbox;
                    const cx = ((anchor.x1 + anchor.x2) / 2) * w;
                    const cy = ((anchor.y1 + anchor.y2) / 2) * h;
                    const r = Math.max(18, ((anchor.x2 - anchor.x1) * w) * 0.65);
                    ctx.beginPath();
                    ctx.arc(cx, cy, r, 0, Math.PI * 2);
                    ctx.strokeStyle = hasExpr && !trk.is_speaking
                      ? "rgba(232, 121, 249, 0.9)"
                      : "rgba(16, 185, 129, 0.85)";
                    ctx.lineWidth = 2.5;
                    ctx.stroke();
                  }

                  if (overlays.trackIds) {
                    const parts: string[] = [];
                    if (isPinned) parts.push("PIN");
                    parts.push(`#${trk.track_id}`);
                    if (trk.is_speaking) parts.push(`SPK ${(trk.asd_score * 100).toFixed(0)}%`);
                    else if (trk.label !== "person") parts.push(`${trk.label}`);
                    else parts.push(`ASD ${(trk.asd_score * 100).toFixed(0)}%`);
                    if (hasExpr) parts.push(`⚡${trk.expression_label || "react"}`);
                    if (hasHoi) parts.push(`✋HOI ${(100 * (trk.hoi_score ?? 0)).toFixed(0)}%`);

                    const tag = parts.join(" · ");
                    ctx.font = "600 11px Inter, sans-serif";
                    const tw = ctx.measureText(tag).width + 10;
                    const ty = Math.max(16, y1 - 4);
                    ctx.fillStyle = isPinned
                      ? "rgba(250, 204, 21, 0.92)"
                      : trk.is_speaking
                        ? "rgba(16, 185, 129, 0.9)"
                        : hasExpr
                          ? "rgba(192, 38, 211, 0.9)"
                          : hasHoi
                            ? "rgba(8, 145, 178, 0.9)"
                            : "rgba(24, 24, 27, 0.85)";
                    ctx.fillRect(x1, ty - 14, tw, 17);
                    ctx.fillStyle = isPinned || trk.is_speaking ? "#022c22" : "#f4f4f5";
                    ctx.fillText(tag, x1 + 5, ty - 2);
                  }
                }
              }
            }
          }
        }

        // Keep reframed video synced to original video
        const refVid = reframedRef.current;
        if (refVid && reframedUrl && !video.paused) {
          const drift = Math.abs(refVid.currentTime - video.currentTime);
          if (drift > 0.08) {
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
  }, [analysis, fps, overlays, pinnedTrackId, reframedUrl]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!analysis || !onPinTrack || !canvasRef.current || !origRef.current) return;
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
      if (refVid && reframedUrl) {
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
    if (reframedRef.current && reframedUrl) reframedRef.current.currentTime = t;
    setCurrentTime(t);
    onTimeUpdate(t, Math.round(t * fps));
  };

  const handleRestart = () => {
    if (origRef.current) origRef.current.currentTime = 0;
    if (reframedRef.current && reframedUrl) reframedRef.current.currentTime = 0;
    setCurrentTime(0);
    onTimeUpdate(0, 0);
  };

  const toggleOverlay = (key: keyof OverlayToggles) => {
    setOverlays((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const formatTime = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    const ms = Math.floor((sec % 1) * 10);
    return `${m}:${s.toString().padStart(2, "0")}.${ms}`;
  };

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
      {/* Overlay toggles bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-1 border-b border-zinc-800/80">
        <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-400">
          <Eye className="w-3.5 h-3.5 text-amber-400" />
          <span>Telemetry Overlays:</span>
          {(
            [
              ["boxes", "Face/Person Boxes"],
              ["trackIds", "Track IDs"],
              ["speakerRing", "Speaker Ring"],
              ["attentionGrid", "Attention Grid"],
              ["cropRect", "Crop Window"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => toggleOverlay(key)}
              className={`px-2 py-0.5 rounded text-xs transition-colors ${
                overlays[key]
                  ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                  : "bg-zinc-800 text-zinc-400 border border-zinc-700 hover:text-zinc-200"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {reframedUrl && (
          <a
            href={`${reframedUrl}?download=1`}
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
        {/* Left: 16:9 Original + Canvas */}
        <div className="lg:col-span-8 space-y-1.5">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span className="font-medium text-zinc-200">Original Source (16:9)</span>
            {analysis && (
              <span className="font-mono text-[11px] text-zinc-400">
                {analysis.meta.width}x{analysis.meta.height} @ {analysis.meta.fps.toFixed(1)} fps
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
                    if (reframedRef.current) reframedRef.current.pause();
                  }}
                />
                <canvas
                  ref={canvasRef}
                  onClick={handleCanvasClick}
                  title={analysis && onPinTrack ? "Click any person or object to Pin/Unpin focus" : undefined}
                  className={`absolute inset-0 w-full h-full ${
                    analysis && onPinTrack ? "pointer-events-auto cursor-pointer" : "pointer-events-none"
                  }`}
                />
              </>
            ) : (
              <div className="flex items-center justify-center h-full text-sm text-zinc-500">
                Select a sample clip or upload a video to begin
              </div>
            )}
          </div>
        </div>

        {/* Right: Reframed Output */}
        <div className="lg:col-span-4 space-y-1.5 flex flex-col items-center">
          <div className="w-full flex items-center justify-between text-xs text-zinc-400">
            <span className="font-medium text-zinc-200">
              Reframed Output ({aspectRatio})
            </span>
            {analysis?.config.enable_split_screen && (
              <span className="inline-flex items-center gap-1 text-[11px] text-sky-400">
                <Sparkles className="w-3 h-3" /> Auto-Split
              </span>
            )}
          </div>
          <div
            className={`relative w-full ${ASPECT_CLASS[aspectRatio]} bg-black rounded-lg overflow-hidden border border-zinc-800 flex items-center justify-center`}
          >
            {reframedUrl ? (
              <video
                ref={reframedRef}
                src={reframedUrl}
                muted
                playsInline
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="p-4 text-center text-xs text-zinc-500">
                Run the reframing pipeline to preview the {aspectRatio} output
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
          className="p-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-100 transition-colors"
          title={isPlaying ? "Pause" : "Play"}
        >
          {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
        </button>
        <button
          type="button"
          onClick={handleRestart}
          disabled={!originalUrl}
          className="p-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-300 transition-colors"
          title="Restart"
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

        <div className="font-mono text-xs text-zinc-400 min-w-[115px] text-right">
          {formatTime(currentTime)} / {formatTime(duration)}
        </div>
      </div>
    </div>
  );
};
