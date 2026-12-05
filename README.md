# CineCrop

**AI Video Reframing, Active Speaker Detection & Smart Director Studio.**

CineCrop automatically transforms `16:9` widescreen videos into creator-ready vertical & social formats (`9:16`, `4:5`, `1:1`) — running **100% locally on CPU** with an interactive React Studio, instant trajectory re-planning, and viral hook clip export.

---

## Key Features

- **Smart Multi-Speaker Director (Viterbi / HMM)**:
  - Continuously tracks and ranks all faces (`2, 3+`) by Active Speaker Detection (`Light-ASD`), rolling speech dominance, facial expression deviation, and visual prominence.
  - Holds steady on the dominant speaker, triggers **Reaction Cutaways** or **2-Speaker Split-Screen** on listener facial expression spikes or overlapping speech, and falls back to **Blurred-Background Wide (`Wide Blur`)** when 3+ active speakers span wide.
  - **5 Director Modes**: `Auto Smart Director`, `Pan & Zoom Only`, `Split-Screen Only`, `Speaker Lock`, and `Reaction-Aware`.
- **Dynamic Pan & Zoom (`2D + Scale` L1-Optimal)**:
  - `Smooth L1 Zoom`: Jointly optimizes `(x, y, zoom_scale)` via sparse linear programming (`scipy.optimize.linprog` HiGHS) with zero face clipping.
  - `Creator Punch-In`: Snappy `1.18x–1.28x` emphasis zooms on vocal peaks and reactions.
  - `Off (Pan Only)`: Classic horizontal reframing.
- **Smart Human–Object Interaction (HOI)**:
  - Filters static background furniture (`chair`, `couch`, `dining table`, `tv`) and uses conditional **MediaPipe Hands** + object motion/prominence to score actively demonstrated items.
  - Supports `Auto HOI`, `Human Only`, `Object / Product Focus`, and `Human + Object Split`, plus **Click-to-Pin** on any tracked person or object directly in the video canvas.
- **Content Creator / Reels Tools**:
  - **Auto Viral Hook / Highlight Detector**: Scores the timeline by audio energy, expression spikes, speaker turns, and HOI activity to surface non-overlapping highlight clips with one-click trimmed MP4 export.
  - **Pro Export & Split-Screen Polish**: `720p` (`540×960`) and `1080p HD` (`1080×1920`) exports, active-speaker highlight borders in split-screen, and interactive **Timeline Segment Overrides**.
  - **Instant Re-Plan (`~2s`)**: Tweak Director Mode, tuning sliders, pins, or timeline overrides and re-render from cached perception data without re-running CV/ASD.

---

## Algorithms & Research Foundations

| Stage | Algorithm / Model | Role in CineCrop |
| :--- | :--- | :--- |
| **Shot Detection** | PySceneDetect `AdaptiveDetector` | Splits video at hard cuts so tracking and camera paths reset cleanly |
| **Detection** | YuNet + YOLO11n (`onnxruntime`) | Dual-stage face, person, and 80-class COCO object detection |
| **Tracking** | ByteTrack (8-state Kalman + Hungarian) | Preserves `track_id` across occlusions via IoU + HSV appearance |
| **Active Speaker** | **Light-ASD** (CVPR 2023, ONNX) | Audio-visual sync scoring (`asd_score`) from face crops + 16 kHz MFCCs |
| **Expression Spikes** | **MediaPipe Face Landmarker** (52 ARKit blendshapes) | Rolling z-score deviation detects `surprise`, `smile`, `skeptic` reactions |
| **HOI Saliency** | **MediaPipe Hand Landmarker** + Clutter Filter | Scores hand-to-object proximity, motion, and presenter torso overlap |
| **Shot Director** | **Viterbi / HMM Decoder** *(Leake et al., SIGGRAPH 2017)* | Smooth state transitions across single, reaction, split, HOI, and wide-blur |
| **Camera Path** | **Sparse L1-Optimal LP** *(Grundmann et al., CVPR 2011)* | Minimizes velocity, acceleration, and jerk with soft box-inclusion bounds |
| **Highlight Hooks** | Sliding-Window Engagement Scorer + NMS | Extracts top non-overlapping Reels segments |

---

## Tech Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn, ONNX Runtime, MediaPipe (`0.10.x`), OpenCV, SciPy (`highs-ds`), PySceneDetect, FFmpeg
- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS, Lucide Icons

---

## Quick Start

### 1. Setup & Weights
```bash
# Create backend venv, install CPU dependencies, and fetch sample clips
make setup

# Export Light-ASD ONNX weights
make export-asd

# Build frontend production bundle
make build-frontend
```

### 2. Run Tests
```bash
cd backend && .venv/bin/pytest -v
```

### 3. Launch Dev Servers

**Bash / Zsh:**
```bash
(cd backend && .venv/bin/uvicorn cinecrop.api.app:app --host 0.0.0.0 --port 8472 --reload) & \
(cd frontend && npm --userconfig=/dev/null run dev) & \
wait
```

**Fish Shell:**
```fish
fish -c "cd backend; and .venv/bin/uvicorn cinecrop.api.app:app --host 0.0.0.0 --port 8472 --reload" &
fish -c "cd frontend; and npm --userconfig=/dev/null run dev" &
wait
```

Open **http://localhost:5173** in your browser (FastAPI backend runs on **http://localhost:8472**).

---

## Key API Endpoints

- `GET /api/health` — FFmpeg, ONNX weights, MediaPipe, and optional VLM Judge availability
- `GET /api/samples` — List built-in sample clips from `data/samples/manifest.json`
- `POST /api/jobs` — Upload a video or select `sample_id` to run perception, ASD, Smart Director, and rendering
- `GET /api/jobs/{job_id}/events` — SSE live progress stream
- `POST /api/jobs/{job_id}/replan` — Instant re-plan & re-render from cached `analysis.json`
- `POST /api/jobs/{job_id}/export-clip` — Render and download a trimmed Viral Hook MP4 clip
- `POST /api/benchmark/run` — Run the multi-planner benchmark suite

---

## Configuration

Copy `.env.example` to `.env` if you want to enable the optional **Gemini VLM Judge** (`GCP_PROJECT_ID` / `GEMINI_API_KEY`). All core CV perception, Light-ASD, MediaPipe expression/HOI analysis, L1 planning, and FFmpeg rendering run **100% locally on CPU** without cloud credentials.
