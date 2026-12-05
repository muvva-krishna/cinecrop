# CineCrop Real-Video Benchmark & Ablation Report

Generated: `2026-12-05T13:58:30.382666+00:00`

## 1. 4-Planner Ablation Summary (`light_asd`, 9:16)

| Planner | Containment | Face Clip | Speaker Capture | Thirds | Accel RMS | Jerk RMS | Static Hold | Cut Latency (f) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `center_crop` | 0.427 | 0.421 | 0.442 | 0.385 | 0.00000 | 0.00000 | 1.000 | 4.7 | 6.9 |
| `raw_tracker` | 0.970 | 0.000 | 0.970 | 0.533 | 0.08013 | 0.14176 | 0.506 | 0.0 | 6.9 |
| `kalman_deadband` | 0.962 | 0.000 | 0.939 | 0.679 | 0.05244 | 0.08992 | 0.775 | 0.0 | 6.9 |
| `l1_optimal` | 0.970 | 0.000 | 0.970 | 0.571 | 0.01229 | 0.01685 | 0.778 | 0.0 | 6.9 |

## 2. Light-ASD vs Heuristic ASD Ablation (`l1_optimal`)

| ASD Mode | Containment | Face Clip | Speaker Capture | ASD Latency (ms) |
|---|---:|---:|---:|---:|
| `light_asd` | 0.970 | 0.000 | 0.970 | 3108.4 |
| `heuristic` | 0.970 | 0.000 | 0.951 | 23.7 |

## 3. Per-Stage CPU Latency Breakdown (`l1_optimal` + `light_asd`)

| Stage | Avg Latency (ms) |
|---|---:|
| `asd_ms` | 3108.39 |
| `bytetrack_ms` | 587.41 |
| `detect_onnx_ms` | 39168.12 |
| `optical_flow_ms` | 2673.15 |
| `planner_ms` | 80.47 |
| `probe_audio_ms` | 282.78 |
| `shot_detect_ms` | 460.11 |

## 4. Per-Clip Results (`light_asd`)

| Sample | Planner | Containment | Face Clip | Speaker Capture | Jerk RMS | FPS |
|---|---|---:|---:|---:|---:|---:|
| `two_speaker_talk` | `center_crop` | 0.488 | 0.512 | 0.385 | 0.00000 | 9.0 |
| `two_speaker_talk` | `raw_tracker` | 1.000 | 0.000 | 1.000 | 0.00521 | 9.0 |
| `two_speaker_talk` | `kalman_deadband` | 1.000 | 0.000 | 1.000 | 0.00000 | 9.0 |
| `two_speaker_talk` | `l1_optimal` | 1.000 | 0.000 | 1.000 | 0.00002 | 9.0 |
| `single_presenter` | `center_crop` | 0.017 | 1.000 | 0.179 | 0.00000 | 7.1 |
| `single_presenter` | `raw_tracker` | 1.000 | 0.000 | 1.000 | 0.06292 | 7.1 |
| `single_presenter` | `kalman_deadband` | 1.000 | 0.000 | 0.905 | 0.06437 | 7.1 |
| `single_presenter` | `l1_optimal` | 1.000 | 0.000 | 1.000 | 0.01028 | 7.1 |
| `multi_person_scene` | `center_crop` | 0.268 | 0.172 | 0.268 | 0.00000 | 7.0 |
| `multi_person_scene` | `raw_tracker` | 0.943 | 0.000 | 0.943 | 0.18016 | 7.0 |
| `multi_person_scene` | `kalman_deadband` | 0.943 | 0.000 | 0.943 | 0.15621 | 7.0 |
| `multi_person_scene` | `l1_optimal` | 0.943 | 0.000 | 0.943 | 0.05706 | 6.9 |
| `broll_action` | `center_crop` | 0.938 | 0.000 | 0.938 | 0.00000 | 4.5 |
| `broll_action` | `raw_tracker` | 0.938 | 0.000 | 0.938 | 0.31876 | 4.5 |
| `broll_action` | `kalman_deadband` | 0.906 | 0.000 | 0.906 | 0.13911 | 4.5 |
| `broll_action` | `l1_optimal` | 0.938 | 0.000 | 0.938 | 0.00002 | 4.5 |
