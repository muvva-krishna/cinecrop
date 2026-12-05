"""Real-video 4-planner & ASD ablation benchmark runner."""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cinecrop.config import BENCHMARKS_DIR, SAMPLES_DIR
from cinecrop.eval.metrics import compute_trajectory_metrics
from cinecrop.eval.vlm_judge import GeminiVLMJudge
from cinecrop.media.video_io import render_reframed_video
from cinecrop.pipeline import ReframingPipeline
from cinecrop.planners import get_all_planners
from cinecrop.schemas import PlannerConfig, VLMJudgeResult


def _load_sample_entries() -> list[dict[str, Any]]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = data.get("samples", data) if isinstance(data, dict) else data
        if isinstance(entries, list):
            resolved: list[dict[str, Any]] = []
            for item in entries:
                fname = item.get("filename") or f"{item.get('id', '')}.mp4"
                fpath = SAMPLES_DIR / fname
                if fpath.is_file():
                    resolved.append(
                        {
                            "id": str(item.get("id") or fpath.stem),
                            "title": str(item.get("title") or fpath.stem),
                            "path": fpath,
                        }
                    )
            if resolved:
                return resolved

    return [
        {"id": p.stem, "title": p.stem.replace("_", " ").title(), "path": p}
        for p in sorted(SAMPLES_DIR.glob("*.mp4"))
    ]


def _average_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = [
        "subject_containment_rate",
        "face_clip_rate",
        "active_speaker_capture_rate",
        "rule_of_thirds_alignment",
        "camera_accel_rms",
        "camera_jerk_rms",
        "static_hold_ratio",
        "cut_reset_latency_frames",
        "processing_fps",
    ]
    out: dict[str, Any] = {}
    for k in metric_keys:
        vals = [float(r["metrics"][k]) for r in rows]
        out[k] = round(float(np.mean(vals)), 4 if "rms" not in k else 6)

    timing_keys = sorted({tk for r in rows for tk in r["metrics"].get("stage_timings_ms", {})})
    out["stage_timings_ms"] = {
        tk: round(float(np.mean([float(r["metrics"]["stage_timings_ms"].get(tk, 0.0)) for r in rows])), 2)
        for tk in timing_keys
    }
    return out


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# CineCrop Real-Video Benchmark & Ablation Report",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "## 1. 4-Planner Ablation Summary (`light_asd`, 9:16)",
        "",
        "| Planner | Containment | Face Clip | Speaker Capture | Thirds | Accel RMS | Jerk RMS | Static Hold | Cut Latency (f) | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("summary", []):
        if row["asd_mode"] != "light_asd":
            continue
        lines.append(
            f"| `{row['planner']}` | {row['subject_containment_rate']:.3f} | "
            f"{row['face_clip_rate']:.3f} | {row['active_speaker_capture_rate']:.3f} | "
            f"{row['rule_of_thirds_alignment']:.3f} | {row['camera_accel_rms']:.5f} | "
            f"{row['camera_jerk_rms']:.5f} | {row['static_hold_ratio']:.3f} | "
            f"{row['cut_reset_latency_frames']:.1f} | {row['processing_fps']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Light-ASD vs Heuristic ASD Ablation (`l1_optimal`)",
            "",
            "| ASD Mode | Containment | Face Clip | Speaker Capture | ASD Latency (ms) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in report.get("summary", []):
        if row["planner"] != "l1_optimal":
            continue
        asd_ms = row.get("stage_timings_ms", {}).get("asd_ms", 0.0)
        lines.append(
            f"| `{row['asd_mode']}` | {row['subject_containment_rate']:.3f} | "
            f"{row['face_clip_rate']:.3f} | {row['active_speaker_capture_rate']:.3f} | {asd_ms:.1f} |"
        )

    lines.extend(["", "## 3. Per-Stage CPU Latency Breakdown (`l1_optimal` + `light_asd`)", ""])
    l1_row = next(
        (r for r in report.get("summary", []) if r["planner"] == "l1_optimal" and r["asd_mode"] == "light_asd"),
        None,
    )
    if l1_row:
        lines.append("| Stage | Avg Latency (ms) |")
        lines.append("|---|---:|")
        for st_name, val in l1_row.get("stage_timings_ms", {}).items():
            lines.append(f"| `{st_name}` | {val:.2f} |")

    lines.extend(["", "## 4. Per-Clip Results (`light_asd`)", ""])
    lines.append("| Sample | Planner | Containment | Face Clip | Speaker Capture | Jerk RMS | FPS |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for c in report.get("clips", []):
        if c["asd_mode"] != "light_asd":
            continue
        m = c["metrics"]
        lines.append(
            f"| `{c['sample_id']}` | `{c['planner']}` | {m['subject_containment_rate']:.3f} | "
            f"{m['face_clip_rate']:.3f} | {m['active_speaker_capture_rate']:.3f} | "
            f"{m['camera_jerk_rms']:.5f} | {m['processing_fps']:.1f} |"
        )

    return "\n".join(lines) + "\n"


def run_benchmark(enable_vlm_judge: bool = False) -> dict[str, Any]:
    """Run 4-planner and Light-ASD vs Heuristic ASD benchmark across all clips in data/samples/."""
    samples = _load_sample_entries()
    if not samples:
        raise RuntimeError(f"No sample MP4 files found in {SAMPLES_DIR}")

    pipeline = ReframingPipeline()
    planners = get_all_planners()
    judge = GeminiVLMJudge()

    clip_rows: list[dict[str, Any]] = []
    vlm_results: list[VLMJudgeResult] = []

    for sample in samples:
        sample_id = sample["id"]
        title = sample["title"]
        video_path = sample["path"]

        meta, shots, base_frames, video_frames_bgr, audio_16k, base_timings = pipeline.run_perception(
            video_path
        )
        perc_ms = sum(base_timings.values())

        frames_by_asd: dict[str, tuple[list[Any], float]] = {}
        for asd_mode in ("light_asd", "heuristic"):
            cloned_frames = copy.deepcopy(base_frames)
            scored_frames, asd_ms = pipeline.score_asd(
                frames=cloned_frames,
                video_frames_bgr=video_frames_bgr,
                audio_16k=audio_16k,
                fps=meta.fps,
                asd_mode=asd_mode,
            )
            frames_by_asd[asd_mode] = (scored_frames, asd_ms)

        video_frames_bgr.clear()

        for asd_mode, (scored_frames, asd_ms) in frames_by_asd.items():
            cfg = PlannerConfig(
                planner="l1_optimal",
                asd_mode=asd_mode,  # type: ignore[arg-type]
                aspect_ratio="9:16",
                enable_split_screen=True,
                enable_vlm_judge=enable_vlm_judge,
            )

            for p_name, planner in planners.items():
                tp0 = time.perf_counter()
                decisions = planner.plan(frames=scored_frames, shots=shots, meta=meta, config=cfg)
                p_ms = round((time.perf_counter() - tp0) * 1000.0, 2)

                timings = dict(base_timings)
                timings["asd_ms"] = asd_ms
                timings["planner_ms"] = p_ms

                total_sec = max(1e-6, (perc_ms + asd_ms + p_ms) / 1000.0)
                fps = round(len(scored_frames) / total_sec, 2) if scored_frames else 0.0

                metrics = compute_trajectory_metrics(
                    frames=scored_frames,
                    decisions=decisions,
                    shots=shots,
                    processing_fps=fps,
                    stage_timings_ms=timings,
                )

                vlm_res: VLMJudgeResult | None = None
                if enable_vlm_judge and asd_mode == "light_asd" and p_name == "l1_optimal":
                    with tempfile.TemporaryDirectory() as tmpdir:
                        out_mp4 = Path(tmpdir) / f"{sample_id}_l1.mp4"
                        render_reframed_video(
                            video_path=video_path,
                            decisions=decisions,
                            out_path=out_mp4,
                            aspect_ratio="9:16",
                        )
                        vlm_res = judge.evaluate(video_path, out_mp4)
                        vlm_results.append(vlm_res)

                clip_rows.append(
                    {
                        "sample_id": sample_id,
                        "title": title,
                        "planner": p_name,
                        "asd_mode": asd_mode,
                        "metrics": metrics.model_dump(),
                        "vlm_judge": vlm_res.model_dump() if vlm_res is not None else None,
                    }
                )

    summary_rows: list[dict[str, Any]] = []
    for asd_mode in ("light_asd", "heuristic"):
        for p_name in planners:
            matched = [
                r for r in clip_rows if r["asd_mode"] == asd_mode and r["planner"] == p_name
            ]
            if matched:
                agg = _average_metrics(matched)
                summary_rows.append({"planner": p_name, "asd_mode": asd_mode, **agg})

    l1_light = next(
        (r for r in summary_rows if r["planner"] == "l1_optimal" and r["asd_mode"] == "light_asd"),
        None,
    )
    l1_heur = next(
        (r for r in summary_rows if r["planner"] == "l1_optimal" and r["asd_mode"] == "heuristic"),
        None,
    )
    asd_comparison: dict[str, Any] = {}
    if l1_light and l1_heur:
        asd_comparison = {
            "light_asd_speaker_capture": l1_light["active_speaker_capture_rate"],
            "heuristic_speaker_capture": l1_heur["active_speaker_capture_rate"],
            "speaker_capture_delta": round(
                l1_light["active_speaker_capture_rate"] - l1_heur["active_speaker_capture_rate"], 4
            ),
            "light_asd_ms": l1_light["stage_timings_ms"].get("asd_ms", 0.0),
            "heuristic_asd_ms": l1_heur["stage_timings_ms"].get("asd_ms", 0.0),
        }

    vlm_summary: dict[str, Any] | None = None
    if vlm_results:
        ok_res = [v for v in vlm_results if v.status == "ok" and v.composite_score is not None]
        if ok_res:
            vlm_summary = {
                "status": "ok",
                "model": ok_res[0].model,
                "project_id": ok_res[0].project_id,
                "composite_score": round(float(np.mean([v.composite_score for v in ok_res])), 2),  # type: ignore[arg-type]
                "subject_framing": round(float(np.mean([v.subject_framing or 0.0 for v in ok_res])), 2),
                "headroom_and_clipping": round(float(np.mean([v.headroom_and_clipping or 0.0 for v in ok_res])), 2),
                "composition_aesthetics": round(float(np.mean([v.composition_aesthetics or 0.0 for v in ok_res])), 2),
                "context_preservation": round(float(np.mean([v.context_preservation or 0.0 for v in ok_res])), 2),
            }
        else:
            vlm_summary = vlm_results[0].model_dump()

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "num_clips": len(samples),
        "clips": clip_rows,
        "summary": summary_rows,
        "asd_comparison": asd_comparison,
        "vlm_summary": vlm_summary,
    }

    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    (BENCHMARKS_DIR / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (BENCHMARKS_DIR / "report.md").write_text(_render_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CineCrop 4-planner & ASD benchmark.")
    parser.add_argument("--vlm", action="store_true", help="Enable Gemini VLM Judge evaluation.")
    args = parser.parse_args()
    report = run_benchmark(enable_vlm_judge=args.vlm)
    print(f"Benchmark complete across {report['num_clips']} clips.")
    print(f"Saved: {BENCHMARKS_DIR / 'latest.json'} and {BENCHMARKS_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
