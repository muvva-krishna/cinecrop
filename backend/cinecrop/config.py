"""Configuration and path resolution for CineCrop."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# backend/cinecrop/config.py -> parents[2] is the repository root
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
BACKEND_DIR: Path = PROJECT_ROOT / "backend"
WEIGHTS_DIR: Path = BACKEND_DIR / "weights"
DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLES_DIR: Path = DATA_DIR / "samples"
JOBS_DIR: Path = DATA_DIR / "jobs"
BENCHMARKS_DIR: Path = DATA_DIR / "benchmarks"

# Load .env from project root if present (without overriding explicit env vars)
load_dotenv(PROJECT_ROOT / ".env", override=False)


def resolve_gcloud_bin() -> str | None:
    """Resolve gcloud CLI binary path: PATH first, then GCLOUD_BIN env var."""
    on_path = shutil.which("gcloud")
    if on_path:
        return on_path
    env_bin = os.getenv("GCLOUD_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    return None


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    project_root: Path = PROJECT_ROOT
    backend_dir: Path = BACKEND_DIR
    weights_dir: Path = WEIGHTS_DIR
    samples_dir: Path = SAMPLES_DIR
    jobs_dir: Path = JOBS_DIR
    benchmarks_dir: Path = BENCHMARKS_DIR

    gcp_project_id: str = os.getenv("GCP_PROJECT_ID", "")
    gcp_location: str = os.getenv("GCP_LOCATION", "global")
    gemini_vlm_model: str = os.getenv("GEMINI_VLM_MODEL", "gemini-4-hydrogen")
    gemini_fallback_models: tuple[str, ...] = tuple(
        m.strip()
        for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.8-flash,gemini-2.5-flash").split(",")
        if m.strip()
    )
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gcloud_bin: str | None = resolve_gcloud_bin()


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from the current environment."""
    return Settings(
        gcp_project_id=os.getenv("GCP_PROJECT_ID", ""),
        gcp_location=os.getenv("GCP_LOCATION", "global"),
        gemini_vlm_model=os.getenv("GEMINI_VLM_MODEL", "gemini-4-hydrogen"),
        gemini_fallback_models=tuple(
            m.strip()
            for m in os.getenv(
                "GEMINI_FALLBACK_MODELS", "gemini-3.8-flash,gemini-2.5-flash"
            ).split(",")
            if m.strip()
        ),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gcloud_bin=resolve_gcloud_bin(),
    )


GCP_PROJECT_ID: str = os.getenv("GCP_PROJECT_ID", "")
GCP_LOCATION: str = os.getenv("GCP_LOCATION", "global")
GEMINI_VLM_MODEL: str = os.getenv("GEMINI_VLM_MODEL", "gemini-4-hydrogen")
GEMINI_FALLBACK_MODELS: list[str] = [
    m.strip()
    for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.8-flash,gemini-2.5-flash").split(",")
    if m.strip()
]
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GCLOUD_BIN: str | None = resolve_gcloud_bin()
