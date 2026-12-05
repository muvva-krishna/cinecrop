import React, { useMemo, useRef, useState } from "react";
import { Plus, Trash2 } from "lucide-react";
import type { AnalysisPayload, SegmentOverride } from "../types";

interface CinematographyTimelineProps {
  analysis: AnalysisPayload;
  currentTime: number;
  onSeek: (timeSec: number) => void;
  overrides?: SegmentOverride[];
  onChangeOverrides?: (next: SegmentOverride[]) => void;
}

const PLANNER_COLORS: Record<string, string> = {
  l1_optimal: "#f59e0b",
  kalman_deadband: "#38bdf8",
  raw_tracker: "#f43f5e",
  center_crop: "#a1a1aa",
};

const PLANNER_LABELS: Record<string, string> = {
  l1_optimal: "L1-Optimal",
  kalman_deadband: "Kalman + Deadband",
  raw_tracker: "Raw Tracker",
  center_crop: "Center Crop",
};

export const CinematographyTimeline: React.FC<CinematographyTimelineProps> = ({
  analysis,
  currentTime,
  onSeek,
  overrides = [],
  onChangeOverrides,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const width = 960;
  const ribbonHeight = 14;
  const trajHeight = 130;
  const asdHeight = 56;
  const totalHeight = ribbonHeight + trajHeight + asdHeight + 28;

  const numFrames = Math.max(1, analysis.meta.num_frames);
  const duration = Math.max(0.1, analysis.meta.duration_sec);

  const [ovStart, setOvStart] = useState<string>("0.0");
  const [ovEnd, setOvEnd] = useState<string>(Math.min(3.0, duration).toFixed(1));
  const [ovMode, setOvMode] = useState<SegmentOverride["mode"]>("split");
  const [ovPin, setOvPin] = useState<string>("");

  const trajectoryList = useMemo(
    () => Object.values(analysis.trajectories),
    [analysis.trajectories]
  );

  const trajectoryPaths = useMemo(() => {
    return trajectoryList.map((traj) => {
      if (traj.decisions.length === 0) {
        return { planner: traj.planner, d: "" };
      }
      // Downsample if > 400 points for crisp SVG rendering
      const step = Math.max(1, Math.floor(traj.decisions.length / 400));
      const pts: string[] = [];
      for (let i = 0; i < traj.decisions.length; i += step) {
        const dec = traj.decisions[i];
        const x = (dec.frame_idx / numFrames) * width;
        const y =
          ribbonHeight + (1 - Math.max(0, Math.min(1, dec.center_x))) * (trajHeight - 16) + 8;
        pts.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
      }
      return { planner: traj.planner, d: pts.join(" ") };
    });
  }, [trajectoryList, numFrames]);

  const modeBlocks = useMemo(() => {
    const activeDecs = analysis.trajectories[analysis.config.planner]?.decisions ?? [];
    if (activeDecs.length === 0) return [];
    const blocks: { x: number; w: number; color: string; mode: string }[] = [];
    let curStart = 0;
    const colorOf = (mode: string, reason?: string | null) => {
      if (mode === "wide_blur") return "#a855f7";
      if (mode === "split") return "#38bdf8";
      if (reason && reason.includes("Reaction")) return "#e879f9";
      return "#f59e0b";
    };
    for (let i = 1; i <= activeDecs.length; i++) {
      const prev = activeDecs[curStart];
      const curr = activeDecs[i];
      const prevColor = colorOf(prev.mode, prev.director_reason);
      const currColor = curr ? colorOf(curr.mode, curr.director_reason) : "";
      if (!curr || currColor !== prevColor) {
        const x = (prev.frame_idx / numFrames) * width;
        const endF = curr ? curr.frame_idx : numFrames;
        const w = Math.max(1, ((endF - prev.frame_idx) / numFrames) * width);
        blocks.push({ x, w, color: prevColor, mode: prev.mode });
        curStart = i;
      }
    }
    return blocks;
  }, [analysis, numFrames]);

  const { asdPath, exprPath } = useMemo(() => {
    if (analysis.frames.length === 0) return { asdPath: "", exprPath: "" };
    const step = Math.max(1, Math.floor(analysis.frames.length / 300));
    const base = ribbonHeight + trajHeight + 16 + asdHeight - 6;
    const pts: string[] = [`M0,${base}`];
    const ePts: string[] = [];
    for (let i = 0; i < analysis.frames.length; i += step) {
      const f = analysis.frames[i];
      const maxAsd = f.tracks.reduce((acc, t) => Math.max(acc, t.asd_score), 0);
      const maxExpr = f.tracks.reduce((acc, t) => Math.max(acc, t.expression_score ?? 0), 0);
      const val = Math.max(maxAsd, f.vad_prob * 0.5);
      const x = (f.frame_idx / numFrames) * width;
      const y = base - Math.max(0, Math.min(1, val)) * (asdHeight - 10);
      const ey = base - Math.max(0, Math.min(1, maxExpr)) * (asdHeight - 10);
      pts.push(`L${x.toFixed(1)},${y.toFixed(1)}`);
      ePts.push(`${ePts.length === 0 ? "M" : "L"}${x.toFixed(1)},${ey.toFixed(1)}`);
    }
    pts.push(`L${width},${base} Z`);
    return { asdPath: pts.join(" "), exprPath: ePts.join(" ") };
  }, [analysis.frames, numFrames]);

  const handleAddOverride = () => {
    if (!onChangeOverrides) return;
    const s = Math.max(0, parseFloat(ovStart) || 0);
    const e = Math.min(duration, Math.max(s + 0.2, parseFloat(ovEnd) || s + 1.0));
    const pin = ovPin.trim() ? parseInt(ovPin.trim(), 10) : null;
    onChangeOverrides([
      ...overrides,
      {
        start_sec: Number(s.toFixed(2)),
        end_sec: Number(e.toFixed(2)),
        mode: ovMode,
        pin_track_id: Number.isFinite(pin) ? pin : null,
      },
    ]);
  };

  const handleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(frac * duration);
  };

  const playheadX = Math.max(0, Math.min(width, (currentTime / duration) * width));

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
          Interactive Cinematography Timeline (Click to Seek)
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs">
          {trajectoryList.map((t) => (
            <span key={t.planner} className="inline-flex items-center gap-1.5 text-zinc-300">
              <span
                className="w-2.5 h-2.5 rounded-full"
                style={{ backgroundColor: PLANNER_COLORS[t.planner] || "#e4e4e7" }}
              />
              {PLANNER_LABELS[t.planner] || t.planner}
            </span>
          ))}
          <span className="inline-flex items-center gap-1.5 text-emerald-400">
            <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500/50 border border-emerald-400" />
            ASD
          </span>
          <span className="inline-flex items-center gap-1.5 text-fuchsia-400">
            <span className="w-2.5 h-0.5 bg-fuchsia-400" />
            Expression
          </span>
          <span className="inline-flex items-center gap-1.5 text-sky-400">
            <span className="w-2.5 h-2.5 rounded-sm bg-sky-400" />
            Split
          </span>
          <span className="inline-flex items-center gap-1.5 text-purple-400">
            <span className="w-2.5 h-2.5 rounded-sm bg-purple-500" />
            Wide Blur
          </span>
        </div>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${totalHeight}`}
        onClick={handleClick}
        className="w-full h-auto cursor-crosshair rounded-lg bg-zinc-950 border border-zinc-800/80 select-none"
      >
        {/* Director Mode Ribbon */}
        {modeBlocks.map((b, idx) => (
          <rect
            key={idx}
            x={b.x}
            y={0}
            width={b.w}
            height={ribbonHeight - 2}
            fill={b.color}
            fillOpacity={0.75}
          />
        ))}

        {/* Horizontal center reference line */}
        <line
          x1={0}
          y1={ribbonHeight + trajHeight / 2}
          x2={width}
          y2={ribbonHeight + trajHeight / 2}
          stroke="#27272a"
          strokeDasharray="4 4"
        />

        {/* Shot Cut Markers */}
        {analysis.shots.map((shot) => {
          if (shot.start_frame <= 0) return null;
          const x = (shot.start_frame / numFrames) * width;
          return (
            <g key={shot.shot_id}>
              <line
                x1={x}
                y1={0}
                x2={x}
                y2={totalHeight}
                stroke="#f59e0b"
                strokeOpacity={0.45}
                strokeDasharray="3 3"
              />
              <text
                x={x + 4}
                y={ribbonHeight + 12}
                fill="#fbbf24"
                fontSize={10}
                fontFamily="monospace"
              >
                CUT #{shot.shot_id}
              </text>
            </g>
          );
        })}

        {/* Planner X-trajectories */}
        {trajectoryPaths.map((tp) => (
          <path
            key={tp.planner}
            d={tp.d}
            fill="none"
            stroke={PLANNER_COLORS[tp.planner] || "#e4e4e7"}
            strokeWidth={tp.planner === analysis.config.planner ? 2.4 : 1.3}
            strokeOpacity={tp.planner === analysis.config.planner ? 1 : 0.6}
          />
        ))}

        {/* Divider between trajectories and ASD lane */}
        <line
          x1={0}
          y1={ribbonHeight + trajHeight + 8}
          x2={width}
          y2={ribbonHeight + trajHeight + 8}
          stroke="#27272a"
        />
        <text x={8} y={ribbonHeight + trajHeight + 22} fill="#71717a" fontSize={10}>
          ACTIVE SPEAKER / EXPRESSION SPIKES
        </text>

        {/* ASD Score Lane */}
        {asdPath && (
          <path
            d={asdPath}
            fill="rgba(16, 185, 129, 0.28)"
            stroke="#10b981"
            strokeWidth={1.2}
          />
        )}

        {/* Expression Deviation Spike Curve */}
        {exprPath && (
          <path
            d={exprPath}
            fill="none"
            stroke="#e879f9"
            strokeWidth={1.6}
          />
        )}

        {/* Playhead */}
        <line
          x1={playheadX}
          y1={0}
          x2={playheadX}
          y2={totalHeight}
          stroke="#ffffff"
          strokeWidth={1.5}
        />
      </svg>

      {/* Segment Overrides Controls */}
      {onChangeOverrides && (
        <div className="pt-2 border-t border-zinc-800/80 space-y-2">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="font-medium text-zinc-400">Timeline Override:</span>
            <input
              type="number"
              step="0.1"
              min="0"
              value={ovStart}
              onChange={(e) => setOvStart(e.target.value)}
              className="w-16 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 font-mono"
              title="Start (sec)"
            />
            <button
              type="button"
              onClick={() => setOvStart(currentTime.toFixed(1))}
              className="px-1.5 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-[10px] text-zinc-300"
            >
              Set Start
            </button>
            <span className="text-zinc-500">→</span>
            <input
              type="number"
              step="0.1"
              min="0.1"
              value={ovEnd}
              onChange={(e) => setOvEnd(e.target.value)}
              className="w-16 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 font-mono"
              title="End (sec)"
            />
            <button
              type="button"
              onClick={() => setOvEnd(currentTime.toFixed(1))}
              className="px-1.5 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-[10px] text-zinc-300"
            >
              Set End
            </button>
            <select
              value={ovMode}
              onChange={(e) => setOvMode(e.target.value as SegmentOverride["mode"])}
              className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100"
            >
              <option value="split">Force Split-Screen</option>
              <option value="single">Force Single Speaker</option>
              <option value="wide_blur">Force Wide Blur</option>
              <option value="auto">Auto</option>
            </select>
            <input
              type="text"
              placeholder="Track ID (opt)"
              value={ovPin}
              onChange={(e) => setOvPin(e.target.value)}
              className="w-24 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100 font-mono"
            />
            <button
              type="button"
              onClick={handleAddOverride}
              className="inline-flex items-center gap-1 rounded bg-sky-600 hover:bg-sky-500 text-white px-2.5 py-1 font-medium cursor-pointer"
            >
              <Plus className="w-3 h-3" /> Add Override
            </button>
          </div>

          {overrides.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {overrides.map((ov, idx) => (
                <span
                  key={idx}
                  className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/40 bg-sky-500/10 px-2.5 py-0.5 text-[11px] text-sky-200 font-mono"
                >
                  {ov.start_sec.toFixed(1)}s–{ov.end_sec.toFixed(1)}s · {ov.mode}
                  {ov.pin_track_id !== null ? ` · #${ov.pin_track_id}` : ""}
                  <button
                    type="button"
                    onClick={() =>
                      onChangeOverrides(overrides.filter((_, j) => j !== idx))
                    }
                    className="text-rose-400 hover:text-rose-300 ml-0.5"
                    title="Remove override"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
