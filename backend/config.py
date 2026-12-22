"""Application paths and runtime configuration for ClipTrial."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CLIPTRIAL_DATA_DIR", str(ROOT_DIR / "data")))
JOBS_DIR = DATA_DIR / "jobs"
SETTINGS_FILE = DATA_DIR / "settings.json"
COOKIES_FILE = DATA_DIR / "youtube_cookies.txt"
FRONTEND_DIR = ROOT_DIR / "frontend"

DATA_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)

# Optional automatic expiration of old completed job folders (hours). 0 disables TTL pruning.
CLIP_TTL_HOURS = float(os.environ.get("CLIPTRIAL_CLIP_TTL_HOURS", "0") or "0")

# Comma-separated allowed CORS origins (e.g. "https://cliptrial.vercel.app,http://localhost:3000").
# Defaults to "*" so any Vercel preview/production deployment can connect seamlessly.
_RAW_ORIGINS = os.environ.get("CLIPTRIAL_ALLOWED_ORIGINS", "*").strip()
ALLOWED_ORIGINS = (
    ["*"]
    if not _RAW_ORIGINS or _RAW_ORIGINS == "*"
    else [o.strip().rstrip("/") for o in _RAW_ORIGINS.split(",") if o.strip()]
)

DEFAULT_SETTINGS: dict[str, Any] = {
    "llm_provider": "auto",  # auto | gemini | openai | local
    "gemini_api_key": "",
    "openai_api_key": "",
    "default_whisper_model": "base",  # tiny | base
    "render_resolution": "720p",  # 720p (720x1280) | 1080p (1080x1920)
}


def load_settings() -> dict[str, Any]:
    data = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                data.update(saved)
        except Exception:
            pass
    # Allow environment variables to supply defaults if not set in file
    if not data.get("gemini_api_key") and os.environ.get("GEMINI_API_KEY"):
        data["gemini_api_key"] = os.environ["GEMINI_API_KEY"]
    if not data.get("openai_api_key") and os.environ.get("OPENAI_API_KEY"):
        data["openai_api_key"] = os.environ["OPENAI_API_KEY"]
    return data


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    current = load_settings()
    for key, val in updates.items():
        if key in DEFAULT_SETTINGS and val is not None:
            current[key] = val
    SETTINGS_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def get_cookies_path() -> Path | None:
    env_path = os.environ.get("YTDLP_COOKIES_FILE")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    if COOKIES_FILE.is_file() and COOKIES_FILE.stat().st_size > 0:
        return COOKIES_FILE
    return None
