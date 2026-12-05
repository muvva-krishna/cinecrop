# CineCrop

**AI Video Reframing, Active Speaker Detection & Podcast-to-Reels Studio.**

CineCrop turns widescreen (`16:9`) podcasts, interviews, and product videos into vertical & social formats (`9:16`, `4:5`, `1:1`) — running **100% locally on CPU** with simple preset modes, automatic silence removal, viral moment clipping, and post-render quality switching.

---

## Before & After Demo

![CineCrop Before and After Reframing](docs/assets/before_after.gif)

- **Before (`16:9` widescreen input):** [docs/assets/before.mp4](docs/assets/before.mp4)
- **After (`9:16` Podcast Smart Cut output):** [docs/assets/after.mp4](docs/assets/after.mp4)

---

## Simple Framing Modes (Fixed & Tuned)

- **Podcast Smart Cut**: Follows whoever is actively speaking with smooth cinematic framing, and automatically switches to 2-person split-screen during debates or rapid back-and-forth.
- **Speaker Focus**: Always stays full-screen on the active speaker with smooth panning and punch-ins on vocal peaks. Never splits the screen.
- **Split-Screen Co-Host**: Stacks the top 2 speakers vertically (top & bottom) with an active-speaker border so both hosts stay visible at all times.
- **Product & Demo**: Tracks hands and foreground items while ignoring background furniture, framing both the presenter and the item being shown.

## Intelligent Podcast Clipping Styles

- **Full Video**: Reframe the entire uploaded video from start to finish.
- **Remove Silence**: Automatically detects and jump-cuts dead-air pauses (`>0.65s`) with smooth audio micro-fades for high-retention Reels.
- **Best Viral Moments**: Scores the video by vocal energy, turn-taking, and debate overlap to surface the top moments for 1-click MP4 export.
- **Custom Trim**: Render only your chosen Start and End timestamps.

## Post-Render Control & Persistence

- Change **Resolution (`720p` ↔ `1080p Full HD`)**, **Aspect Ratio (`9:16`, `4:5`, `1:1`)**, **Framing Mode**, **Clipping Style**, or **Click-to-Pin** subject *after* rendering and apply in ~2 seconds without re-running CV.
- Rendered videos stay saved per job on disk and auto-restore across browser refreshes.

---

## Algorithms & Architecture

| Stage | Algorithm / Model | Role |
| :--- | :--- | :--- |
| **Shot Detection** | PySceneDetect `AdaptiveDetector` | Resets tracking & camera paths cleanly at hard cuts |
| **Detection** | YuNet + YOLO11n (`onnxruntime`) | Face, person, and 80-class COCO object detection |
| **Tracking** | ByteTrack (8-state Kalman + Hungarian) | Preserves `track_id` across occlusions via IoU + HSV |
| **Active Speaker** | **Light-ASD** (CVPR 2023, ONNX) | Audio-visual sync scoring (`asd_score`) with 0.4s smoothing |
| **HOI Saliency** | **MediaPipe Hand Landmarker** + Clutter Filter | Scores hand-to-object proximity (active in `Product & Demo`) |
| **Shot Director** | **Viterbi / HMM Decoder** *(Leake et al., SIGGRAPH 2017)* | Smooth state transitions across single, split, HOI, and wide-blur |
| **Camera Path** | **Sparse L1-Optimal LP** *(Grundmann et al., CVPR 2011)* | Joint `(x, y, zoom)` optimization with zero face clipping |
| **Silence & Hooks** | Adaptive Noise Floor + Sliding-Window NMS | Cuts dead air and surfaces top podcast moments |

---

## Quick Start

### 1. Setup & Weights
```bash
make setup
make export-asd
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

Open **http://localhost:5842** in your browser (FastAPI backend runs on **http://localhost:8472**).
