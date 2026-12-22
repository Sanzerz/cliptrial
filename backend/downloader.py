"""YouTube metadata extraction, video downloading, and media probing."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from .config import get_cookies_path

YOUTUBE_URL_RE = re.compile(
    r"^(https?://)?(www\.|m\.)?(youtube\.com/(watch\?.*v=|shorts/|live/|embed/)|youtu\.be/)[A-Za-z0-9_-]{6,}",
    re.IGNORECASE,
)
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
PROGRESS_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")


class DownloadError(RuntimeError):
    """Raised when downloading or inspecting a YouTube video fails."""


def normalize_youtube_url(raw: str) -> str:
    url = raw.strip()
    if VIDEO_ID_RE.match(url):
        return f"https://www.youtube.com/watch?v={url}"
    if not YOUTUBE_URL_RE.match(url):
        raise DownloadError(
            "Please enter a valid YouTube video URL (youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/...)."
        )
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url


def _base_ytdlp_cmd() -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--js-runtimes",
        "node",
        "--no-warnings",
    ]
    cookies = get_cookies_path()
    if cookies is not None:
        cmd.extend(["--cookies", str(cookies)])
    return cmd


def fetch_youtube_metadata(url: str) -> dict[str, Any]:
    """Fetch video metadata (title, channel, duration, thumbnail, heatmap) without downloading media."""
    normalized = normalize_youtube_url(url)
    cmd = _base_ytdlp_cmd() + ["--dump-single-json", "--skip-download", normalized]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise DownloadError(_friendly_ytdlp_error(err))
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise DownloadError(f"Could not parse YouTube metadata: {exc}") from exc

    duration = float(info.get("duration") or 0.0)
    heatmap_raw = info.get("heatmap") or []
    heatmap_curve = _extract_heatmap_curve(heatmap_raw, duration)

    return {
        "id": info.get("id", ""),
        "url": info.get("webpage_url") or normalized,
        "title": info.get("title") or "Untitled YouTube Video",
        "channel": info.get("channel") or info.get("uploader") or "",
        "duration": duration,
        "thumbnail": info.get("thumbnail") or "",
        "description": (info.get("description") or "")[:2000],
        "chapters": info.get("chapters") or [],
        "heatmap_curve": heatmap_curve,
    }


def _extract_heatmap_curve(heatmap: list[dict[str, Any]], duration: float) -> list[float]:
    if not heatmap or duration <= 0:
        return []
    bins = max(10, min(120, int(duration)))
    curve = [0.0] * bins
    for point in heatmap:
        start = float(point.get("start_time") or 0.0)
        end = float(point.get("end_time") or start)
        val = float(point.get("value") or 0.0)
        idx_start = max(0, min(bins - 1, int((start / duration) * bins)))
        idx_end = max(idx_start, min(bins - 1, int((end / duration) * bins)))
        for idx in range(idx_start, idx_end + 1):
            curve[idx] = max(curve[idx], val)
    peak = max(curve) if curve else 0.0
    if peak > 0:
        curve = [round(v / peak, 3) for v in curve]
    return curve


def download_youtube_video(
    url: str,
    output_dir: Path,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Download a YouTube video internally as an MP4 file."""
    normalized = normalize_youtube_url(url)
    output_dir.mkdir(parents=True, exist_ok=True)
    target_template = str(output_dir / "source.%(ext)s")

    # Try preferred high-res MP4 first, then progressive MP4 fallback
    format_strategies = [
        (
            "bestvideo[height<=1080][vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/"
            "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
            "best[height<=1080][ext=mp4]/best"
        ),
        "best[ext=mp4]/18/best",
    ]

    last_error = ""
    for attempt_idx, fmt in enumerate(format_strategies):
        for stale in output_dir.glob("source.*"):
            stale.unlink(missing_ok=True)

        cmd = _base_ytdlp_cmd() + [
            "--newline",
            "--progress",
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "-o",
            target_template,
            normalized,
        ]
        if attempt_idx == 1:
            cmd.insert(3, "--force-ipv4")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            stripped = line.strip()
            if stripped:
                lines.append(stripped)
            match = PROGRESS_RE.search(stripped)
            if match and progress_cb:
                pct = float(match.group(1))
                progress_cb(pct, f"Downloading YouTube video ({pct:.0f}%)")

        returncode = proc.wait()
        merged_mp4 = output_dir / "source.mp4"
        if returncode == 0 and merged_mp4.is_file() and merged_mp4.stat().st_size > 1024:
            return merged_mp4

        # Check if yt-dlp produced another video extension (mkv/webm) and remux/keep it
        candidates = [
            p
            for p in output_dir.glob("source.*")
            if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
            and p.stat().st_size > 1024
        ]
        if returncode == 0 and candidates:
            return candidates[0]

        last_error = "\n".join(lines[-8:])

    raise DownloadError(_friendly_ytdlp_error(last_error))


def download_youtube_section(
    url: str,
    start: float,
    end: float,
    output_dir: Path,
) -> tuple[Path, float]:
    """Download only a bounded time section of a YouTube video for temporary re-rendering.

    Returns (downloaded_file_path, actual_section_start_offset_seconds).
    """
    normalized = normalize_youtube_url(url)
    output_dir.mkdir(parents=True, exist_ok=True)
    pad_start = max(0.0, start - 1.0)
    pad_end = max(pad_start + 3.0, end + 1.0)
    section_spec = f"*{pad_start:.2f}-{pad_end:.2f}"
    target_template = str(output_dir / "section.%(ext)s")

    cmd = _base_ytdlp_cmd() + [
        "--download-sections",
        section_spec,
        "--force-keyframes-at-cuts",
        "-f",
        (
            "bestvideo[height<=1080][vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/"
            "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
            "best[height<=1080][ext=mp4]/best"
        ),
        "--merge-output-format",
        "mp4",
        "-o",
        target_template,
        normalized,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    candidates = [
        p
        for p in output_dir.glob("section.*")
        if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"} and p.stat().st_size > 1024
    ]
    if proc.returncode == 0 and candidates:
        return candidates[0], pad_start

    # Fallback to full temporary download if section cutting fails on a given format
    full_path = download_youtube_video(normalized, output_dir)
    return full_path, 0.0


def _friendly_ytdlp_error(raw: str) -> str:
    lower = raw.lower()
    if "403" in lower or "forbidden" in lower:
        return (
            "YouTube blocked the direct media download (HTTP 403 Forbidden). "
            "This commonly happens on cloud/datacenter IP addresses without browser cookies. "
            "Open Settings to upload a YouTube cookies.txt file, run ClipTrial locally on your machine, "
            "or use the Upload Video tab to process a local file directly."
        )
    if "sign in to confirm" in lower or "bot" in lower or "cookies" in lower:
        return (
            "YouTube requested sign-in verification for this video. "
            "Upload a YouTube cookies.txt file in Settings (or use the Upload Video tab)."
        )
    if "private video" in lower or "unavailable" in lower:
        return "This YouTube video is private or unavailable."
    if "drm" in lower:
        return "This video is DRM-protected and cannot be downloaded."
    snippet = raw.strip().splitlines()[-1] if raw.strip() else "Unknown download failure"
    return f"YouTube download failed: {snippet}"


def probe_video(video_path: Path) -> dict[str, Any]:
    """Return duration, width, height, fps, and audio presence via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,r_frame_rate",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path.name}: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    width, height, fps, has_audio = 1920, 1080, 30.0, False
    for stream in data.get("streams", []):
        ctype = stream.get("codec_type")
        if ctype == "video":
            width = int(stream.get("width") or width)
            height = int(stream.get("height") or height)
            r_fps = stream.get("r_frame_rate") or "30/1"
            try:
                num, den = r_fps.split("/")
                if float(den) > 0:
                    fps = round(float(num) / float(den), 2)
            except Exception:
                fps = 30.0
        elif ctype == "audio":
            has_audio = True
    return {
        "duration": duration,
        "width": width,
        "height": height,
        "fps": fps,
        "has_audio": has_audio,
    }


def extract_video_thumbnail(video_path: Path, out_jpg: Path, timestamp: float = 2.0) -> Path | None:
    """Extract a representative poster image from a local video file."""
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{max(0.0, timestamp):.2f}",
        "-i",
        str(video_path),
        "-vframes",
        "1",
        "-vf",
        "scale=640:-2",
        "-q:v",
        "3",
        str(out_jpg),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode == 0 and out_jpg.is_file():
        return out_jpg
    return None
