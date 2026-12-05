#!/usr/bin/env python3
"""Fetch and transcode 4 real Creative Commons / Public Domain 16:9 sample clips.

Outputs 960x540 @ 25fps H.264/AAC MP4 clips (10-16s each) into data/samples/
and writes data/samples/manifest.json with source URLs, licenses, and ffprobe metadata.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"

SAMPLES = [
    {
        "id": "two_speaker_talk",
        "filename": "two_speaker_talk.mp4",
        "title": "Two-Speaker Interview",
        "category": "two_speaker_talk",
        "source_url": "https://upload.wikimedia.org/wikipedia/commons/8/83/Bernard_Mabille_-_Interview_par_Marc_Delomez.webm",
        "commons_page": "https://commons.wikimedia.org/wiki/File:Bernard_Mabille_-_Interview_par_Marc_Delomez.webm",
        "license": "CC BY-SA 3.0",
        "attribution": "Marc Delomez / Wikimedia Commons",
        "start_sec": 30,
        "duration_sec": 12,
        "description": "Two-person interview conversation with alternating speakers.",
    },
    {
        "id": "single_presenter",
        "filename": "single_presenter.mp4",
        "title": "Single Presenter (TEDx Talk)",
        "category": "single_presenter",
        "source_url": "https://upload.wikimedia.org/wikipedia/commons/e/eb/Happiness_is_all_in_your_mind_Gen_Kelsang_Nyema_at_TEDxGreenville_2014.webm",
        "commons_page": "https://commons.wikimedia.org/wiki/File:Happiness_is_all_in_your_mind_Gen_Kelsang_Nyema_at_TEDxGreenville_2014.webm",
        "license": "CC BY 3.0",
        "attribution": "TEDxGreenville / Wikimedia Commons",
        "start_sec": 60,
        "duration_sec": 12,
        "description": "Single speaker presenting on stage.",
    },
    {
        "id": "multi_person_scene",
        "filename": "multi_person_scene.mp4",
        "title": "Multi-Person Seminar Discussion",
        "category": "multi_person_scene",
        "source_url": "https://archive.org/download/CypriotsforCyprusFindingasolutionbyCypriotsforCypriotsSeminar/20081014_CypriotsforCyprus_SolutionbyCypriotsforCypriots_512kb.mp4",
        "commons_page": "https://archive.org/details/CypriotsforCyprusFindingasolutionbyCypriotsforCypriotsSeminar",
        "license": "CC BY 2.5",
        "attribution": "Internet Archive / CC BY 2.5",
        "start_sec": 60,
        "duration_sec": 12,
        "description": "Multi-person seminar discussion with several participants.",
    },
    {
        "id": "broll_action",
        "filename": "broll_action.mp4",
        "title": "NASA Wallops Rocket Launch B-Roll",
        "category": "broll_action",
        "source_url": "https://archive.org/download/Flickr-5817695085/Rocket_Launch_Completed_from_NASA_Wallops_video-5817695085.mp4",
        "commons_page": "https://archive.org/details/Flickr-5817695085",
        "license": "CC BY 2.0",
        "attribution": "NASA Wallops / Internet Archive",
        "start_sec": 5,
        "duration_sec": 12,
        "description": "NASA Wallops rocket launch B-roll with dynamic motion.",
    },
]


def ffprobe_clip(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    v_stream = next(s for s in data["streams"] if s["codec_type"] == "video")
    a_stream = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "video_codec": v_stream.get("codec_name"),
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "duration_sec": round(float(data["format"]["duration"]), 3),
        "size_bytes": path.stat().st_size,
    }


def fetch_and_transcode(sample: dict, force: bool = False) -> dict:
    out_path = SAMPLES_DIR / sample["filename"]
    if out_path.exists() and not force:
        try:
            meta = ffprobe_clip(out_path)
            if meta["width"] == 960 and meta["height"] == 540 and meta["duration_sec"] >= 9.0:
                print(f"[skip] {sample['filename']} already exists and is valid.")
                return {**sample, "meta": meta}
        except Exception:
            pass

    print(f"[fetch] {sample['filename']} from {sample['source_url']} ...")
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "warning",
        "-headers",
        "User-Agent: CineCropSampleFetcher/1.0\r\n",
        "-ss",
        str(sample["start_sec"]),
        "-i",
        sample["source_url"],
        "-t",
        str(sample["duration_sec"]),
        "-vf",
        "scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2,fps=25",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {sample['filename']}: {res.stderr.strip()}")

    meta = ffprobe_clip(out_path)
    if meta["width"] != 960 or meta["height"] != 540:
        raise RuntimeError(f"Unexpected resolution for {sample['filename']}: {meta}")
    print(f"[ok] {sample['filename']} -> {meta['width']}x{meta['height']} @ {meta['r_frame_rate']} ({meta['duration_sec']}s, audio={meta['audio_codec']})")
    return {**sample, "meta": meta}


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch real CC/PD sample clips for CineCrop.")
    parser.add_argument("--force", action="store_true", help="Re-download and transcode existing clips.")
    args = parser.parse_args()

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries = []
    for sample in SAMPLES:
        entry = fetch_and_transcode(sample, force=args.force)
        manifest_entries.append(entry)

    MANIFEST_PATH.write_text(json.dumps({"samples": manifest_entries}, indent=2) + "\n")
    print(f"[done] Wrote manifest to {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
