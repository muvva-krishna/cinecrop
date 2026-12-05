import React, { useEffect, useState } from "react";
import { Clapperboard } from "lucide-react";
import { getHealth } from "./api";
import { StudioView } from "./components/StudioView";
import type { HealthStatus } from "./types";

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthStatus | null>(null);

  useEffect(() => {
    void getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const engineReady = Boolean(
    health?.ffmpeg && health?.yunet_onnx && health?.yolo_onnx && health?.light_asd_onnx
  );

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col">
      <header className="border-b border-zinc-800 bg-zinc-950/90 backdrop-blur sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-amber-500/15 border border-amber-500/40 flex items-center justify-center">
              <Clapperboard className="w-4 h-4 text-amber-400" />
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-zinc-100">
                CineCrop
              </h1>
              <p className="text-[11px] text-zinc-400">
                Podcast & Video to Vertical Reels Studio
              </p>
            </div>
          </div>

          <span
            className={`px-2.5 py-1 rounded-full text-[11px] font-medium border ${
              engineReady
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-zinc-700 bg-zinc-900 text-zinc-400"
            }`}
          >
            {engineReady ? "Engine Ready (Local CPU)" : "Checking Engine..."}
          </span>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-5">
        <StudioView />
      </main>
    </div>
  );
};

export default App;
