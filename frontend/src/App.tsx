import React, { useEffect, useState } from "react";
import { BarChart3, Clapperboard, Film } from "lucide-react";
import { getHealth, getSamples } from "./api";
import { BenchmarkView } from "./components/BenchmarkView";
import { StudioView } from "./components/StudioView";
import type { HealthStatus, SampleClip } from "./types";

type Tab = "studio" | "benchmark";

export const App: React.FC = () => {
  const [tab, setTab] = useState<Tab>("studio");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [samples, setSamples] = useState<SampleClip[]>([]);

  useEffect(() => {
    void getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
    void getSamples()
      .then(setSamples)
      .catch(() => setSamples([]));
  }, []);

  const healthBadges = health
    ? [
        { label: "FFmpeg", ok: health.ffmpeg },
        { label: "YuNet", ok: health.yunet_onnx },
        { label: "YOLO", ok: health.yolo_onnx },
        { label: "Light-ASD", ok: health.light_asd_onnx },
        { label: "Vertex ADC", ok: health.vertex_adc },
      ]
    : [];

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col">
      {/* Top Navigation */}
      <header className="border-b border-zinc-800 bg-zinc-950/90 backdrop-blur sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-amber-500/15 border border-amber-500/40 flex items-center justify-center">
              <Clapperboard className="w-4 h-4 text-amber-400" />
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-zinc-100">
                CineCrop Studio
              </h1>
              <p className="text-[11px] text-zinc-400">
                L1-Optimal Video Reframing & Light-ASD Active Speaker Detection
              </p>
            </div>
          </div>

          {/* Health Pills */}
          {healthBadges.length > 0 && (
            <div className="hidden md:flex items-center gap-1.5">
              {healthBadges.map((b) => (
                <span
                  key={b.label}
                  className={`px-2 py-0.5 rounded-full text-[11px] font-medium border ${
                    b.ok
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      : "border-zinc-700 bg-zinc-900 text-zinc-500"
                  }`}
                >
                  {b.label}
                </span>
              ))}
            </div>
          )}

          {/* 2-View Switcher */}
          <nav className="flex items-center rounded-lg bg-zinc-900 border border-zinc-800 p-0.5">
            <button
              type="button"
              onClick={() => setTab("studio")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                tab === "studio"
                  ? "bg-amber-500 text-zinc-950"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              <Film className="w-3.5 h-3.5" />
              Reframing Studio
            </button>
            <button
              type="button"
              onClick={() => setTab("benchmark")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                tab === "benchmark"
                  ? "bg-amber-500 text-zinc-950"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" />
              Benchmark & Profiling Lab
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-5">
        {tab === "studio" ? (
          <StudioView samples={samples} />
        ) : (
          <BenchmarkView health={health} />
        )}
      </main>
    </div>
  );
};

export default App;
