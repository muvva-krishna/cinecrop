import React, { useMemo, useRef } from "react";
import type { AnalysisPayload } from "../types";

interface CinematographyTimelineProps {
  analysis: AnalysisPayload;
  currentTime: number;
  onSeek: (timeSec: number) => void;
}

export const CinematographyTimeline: React.FC<CinematographyTimelineProps> = ({
  analysis,
  currentTime,
  onSeek,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const width = 960;
  const ribbonHeight = 16;
  const energyHeight = 56;
  const totalHeight = ribbonHeight + energyHeight + 16;

  const numFrames = Math.max(1, analysis.meta.num_frames);
  const duration = Math.max(0.1, analysis.meta.duration_sec);

  const modeBlocks = useMemo(() => {
    const activeDecs =
      analysis.trajectories[analysis.config.planner]?.decisions ?? [];
    if (activeDecs.length === 0) return [];
    const blocks: { x: number; w: number; color: string }[] = [];
    let curStart = 0;
    const colorOf = (mode: string) => {
      if (mode === "wide_blur") return "#a855f7";
      if (mode === "split") return "#38bdf8";
      return "#f59e0b";
    };
    for (let i = 1; i <= activeDecs.length; i++) {
      const prev = activeDecs[curStart];
      const curr = activeDecs[i];
      const prevColor = colorOf(prev.mode);
      const currColor = curr ? colorOf(curr.mode) : "";
      if (!curr || currColor !== prevColor) {
        const x = (prev.frame_idx / numFrames) * width;
        const endF = curr ? curr.frame_idx : numFrames;
        const w = Math.max(1, ((endF - prev.frame_idx) / numFrames) * width);
        blocks.push({ x, w, color: prevColor });
        curStart = i;
      }
    }
    return blocks;
  }, [analysis, numFrames]);

  const asdPath = useMemo(() => {
    if (analysis.frames.length === 0) return "";
    const step = Math.max(1, Math.floor(analysis.frames.length / 300));
    const base = ribbonHeight + energyHeight + 8;
    const pts: string[] = [`M0,${base}`];
    for (let i = 0; i < analysis.frames.length; i += step) {
      const f = analysis.frames[i];
      const maxAsd = f.tracks.reduce((acc, t) => Math.max(acc, t.asd_score), 0);
      const val = Math.max(maxAsd, f.vad_prob * 0.65);
      const x = (f.frame_idx / numFrames) * width;
      const y = base - Math.max(0, Math.min(1, val)) * (energyHeight - 8);
      pts.push(`L${x.toFixed(1)},${y.toFixed(1)}`);
    }
    pts.push(`L${width},${base} Z`);
    return pts.join(" ");
  }, [analysis.frames, numFrames]);

  const silenceBands = useMemo(() => {
    if (
      analysis.config.clip_mode !== "remove_silence" ||
      !analysis.keep_segments ||
      analysis.keep_segments.length === 0
    ) {
      return [];
    }
    const gaps: { x: number; w: number }[] = [];
    let cursor = 0;
    for (const seg of analysis.keep_segments) {
      if (seg.start_sec > cursor + 0.05) {
        gaps.push({
          x: (cursor / duration) * width,
          w: ((seg.start_sec - cursor) / duration) * width,
        });
      }
      cursor = Math.max(cursor, seg.end_sec);
    }
    if (duration > cursor + 0.05) {
      gaps.push({
        x: (cursor / duration) * width,
        w: ((duration - cursor) / duration) * width,
      });
    }
    return gaps;
  }, [analysis.config.clip_mode, analysis.keep_segments, duration]);

  const handleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(frac * duration);
  };

  const playheadX = Math.max(
    0,
    Math.min(width, (currentTime / duration) * width)
  );

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
          Timeline (Click to Seek)
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <span className="inline-flex items-center gap-1.5 text-amber-300">
            <span className="w-2.5 h-2.5 rounded-sm bg-amber-500" />
            Speaker
          </span>
          <span className="inline-flex items-center gap-1.5 text-sky-300">
            <span className="w-2.5 h-2.5 rounded-sm bg-sky-400" />
            Split-Screen
          </span>
          <span className="inline-flex items-center gap-1.5 text-purple-300">
            <span className="w-2.5 h-2.5 rounded-sm bg-purple-500" />
            Wide Blur
          </span>
          <span className="inline-flex items-center gap-1.5 text-emerald-400">
            <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500/40 border border-emerald-400" />
            Speech Activity
          </span>
          {silenceBands.length > 0 && (
            <span className="inline-flex items-center gap-1.5 text-rose-300">
              <span className="w-2.5 h-2.5 rounded-sm bg-rose-500/35 border border-rose-400/50" />
              Cut Silence
            </span>
          )}
        </div>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${totalHeight}`}
        onClick={handleClick}
        className="w-full h-auto cursor-crosshair rounded-lg bg-zinc-950 border border-zinc-800/80 select-none"
      >
        {/* Framing Mode Ribbon */}
        {modeBlocks.map((b, idx) => (
          <rect
            key={idx}
            x={b.x}
            y={0}
            width={b.w}
            height={ribbonHeight - 2}
            fill={b.color}
            fillOpacity={0.85}
          />
        ))}

        {/* Viral Moment Highlight Spans */}
        {(analysis.highlights ?? []).map((clip) => {
          const x = (clip.start_sec / duration) * width;
          const w = Math.max(2, ((clip.end_sec - clip.start_sec) / duration) * width);
          return (
            <rect
              key={clip.clip_id}
              x={x}
              y={ribbonHeight}
              width={w}
              height={totalHeight - ribbonHeight}
              fill="rgba(245, 158, 11, 0.08)"
              stroke="rgba(245, 158, 11, 0.35)"
              strokeDasharray="3 3"
            />
          );
        })}

        {/* Removed Silence Bands */}
        {silenceBands.map((g, idx) => (
          <rect
            key={idx}
            x={g.x}
            y={ribbonHeight}
            width={g.w}
            height={totalHeight - ribbonHeight}
            fill="rgba(244, 63, 94, 0.22)"
          />
        ))}

        {/* Speech / ASD Activity */}
        {asdPath && (
          <path
            d={asdPath}
            fill="rgba(16, 185, 129, 0.30)"
            stroke="#10b981"
            strokeWidth={1.3}
          />
        )}

        {/* Playhead */}
        <line
          x1={playheadX}
          y1={0}
          x2={playheadX}
          y2={totalHeight}
          stroke="#ffffff"
          strokeWidth={1.6}
        />
      </svg>
    </div>
  );
};
