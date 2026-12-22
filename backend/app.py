"""FastAPI server for ClipTrial: API, SSE progress stream, cross-origin range streaming, and UI serving."""
from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import (
    ALLOWED_ORIGINS,
    COOKIES_FILE,
    FRONTEND_DIR,
    JOBS_DIR,
    get_cookies_path,
    load_settings,
    save_settings,
)
from .downloader import DownloadError, fetch_youtube_metadata
from .jobs import job_manager
from .models import (
    CaptionStyle,
    CreateJobRequest,
    FramingMode,
    RerenderClipRequest,
    SettingsUpdateRequest,
)

app = FastAPI(title="ClipTrial Studio", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "Content-Length", "Accept-Ranges", "Content-Range"],
)


def _safe_filename(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return cleaned[:64] or fallback


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "cliptrial", "auto_cleanup_source": True}


@app.get("/api/config")
def runtime_config() -> dict:
    """Returned in full-stack local/self-hosted mode so the frontend uses same-origin API routes."""
    return {"apiBase": "", "mode": "fullstack"}


@app.get("/api/inspect")
def inspect_youtube(url: str) -> dict:
    """Quickly fetch YouTube metadata before starting a full download/analysis job."""
    try:
        return fetch_youtube_metadata(url)
    except DownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inspection failed: {exc}") from exc


@app.post("/api/jobs")
def create_youtube_job(req: CreateJobRequest):
    if req.min_duration >= req.max_duration:
        raise HTTPException(status_code=400, detail="Minimum clip duration must be shorter than maximum duration.")
    try:
        return job_manager.create_youtube_job(req)
    except DownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/upload")
async def create_upload_job(
    file: UploadFile = File(...),
    clip_count: int = Form(4),
    min_duration: int = Form(18),
    max_duration: int = Form(50),
    framing: FramingMode = Form("smart_face"),
    caption_style: CaptionStyle = Form("kinetic"),
    whisper_model: str = Form("base"),
    language: str | None = Form(None),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Please choose a video file to upload.")
    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}:
        raise HTTPException(status_code=400, detail="Unsupported video format. Use MP4, MOV, WebM, or MKV.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp_path = Path(tmp.name)
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            tmp.write(chunk)

    return job_manager.create_upload_job(
        uploaded_path=tmp_path,
        original_filename=file.filename,
        clip_count=max(1, min(8, clip_count)),
        min_duration=max(8, min(90, min_duration)),
        max_duration=max(15, min(120, max_duration)),
        framing=framing,
        caption_style=caption_style,
        whisper_model=whisper_model if whisper_model in {"tiny", "base"} else "base",
        language=language or None,
    )


@app.get("/api/jobs")
def list_jobs():
    return job_manager.list_jobs()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if not job_manager.delete_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return {"deleted": True, "id": job_id}


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    loop = asyncio.get_running_loop()
    queue = job_manager.subscribe(job_id, loop)

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            current = job_manager.get_job(job_id)
            if current:
                yield f"data: {current.model_dump_json()}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {data}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            job_manager.unsubscribe(job_id, queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/jobs/{job_id}/clips/{clip_id}/rerender")
def rerender_clip(job_id: str, clip_id: str, req: RerenderClipRequest):
    try:
        return job_manager.rerender_clip(job_id, clip_id, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Re-render failed: {exc}") from exc


@app.get("/api/jobs/{job_id}/clips/{clip_id}/video")
def stream_or_download_clip(job_id: str, clip_id: str, download: int = 0):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    mp4_path = JOBS_DIR / job_id / "clips" / f"{clip_id}.mp4"
    if not mp4_path.is_file():
        raise HTTPException(status_code=404, detail="Rendered clip not found")

    clip = next((c for c in job.clips if c.id == clip_id), None)
    filename = _safe_filename(clip.title if clip else clip_id, clip_id) + ".mp4"
    headers = {
        "Accept-Ranges": "bytes",
        "Cross-Origin-Resource-Policy": "cross-origin",
    }
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return FileResponse(mp4_path, media_type="video/mp4", headers=headers)


@app.get("/api/jobs/{job_id}/clips/{clip_id}/subtitles.srt")
def download_srt(job_id: str, clip_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    srt_path = JOBS_DIR / job_id / "clips" / f"{clip_id}.srt"
    if not srt_path.is_file():
        raise HTTPException(status_code=404, detail="SRT subtitle file not found")
    clip = next((c for c in job.clips if c.id == clip_id), None)
    filename = _safe_filename(clip.title if clip else clip_id, clip_id) + ".srt"
    return FileResponse(
        srt_path,
        media_type="application/x-subrip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cross-Origin-Resource-Policy": "cross-origin",
        },
    )


@app.get("/api/jobs/{job_id}/clips/{clip_id}/thumb.jpg")
def get_clip_thumb(job_id: str, clip_id: str):
    thumb_path = JOBS_DIR / job_id / "clips" / f"{clip_id}.jpg"
    if not thumb_path.is_file():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return FileResponse(
        thumb_path,
        media_type="image/jpeg",
        headers={"Cross-Origin-Resource-Policy": "cross-origin"},
    )


@app.get("/api/jobs/{job_id}/media/{filename}")
def get_job_media(job_id: str, filename: str):
    if "/" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = JOBS_DIR / job_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    media_type = "image/jpeg" if filename.endswith(".jpg") else "application/octet-stream"
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cross-Origin-Resource-Policy": "cross-origin"},
    )


@app.get("/api/settings")
def get_settings():
    s = load_settings()
    return {
        "llm_provider": s.get("llm_provider", "auto"),
        "has_gemini_key": bool(s.get("gemini_api_key")),
        "has_openai_key": bool(s.get("openai_api_key")),
        "has_cookies": get_cookies_path() is not None,
        "default_whisper_model": s.get("default_whisper_model", "base"),
        "render_resolution": s.get("render_resolution", "720p"),
    }


@app.post("/api/settings")
def update_settings(req: SettingsUpdateRequest):
    updates = req.model_dump(exclude_none=True)
    save_settings(updates)
    return get_settings()


@app.post("/api/settings/cookies")
async def upload_cookies(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Cookies file is empty.")
    COOKIES_FILE.write_bytes(content)
    return {"uploaded": True, "has_cookies": True}


@app.delete("/api/settings/cookies")
def delete_cookies():
    COOKIES_FILE.unlink(missing_ok=True)
    return {"deleted": True, "has_cookies": get_cookies_path() is not None}


# Serve static frontend assets (works identically with both local FastAPI and Vercel outputDirectory="frontend")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/styles.css")
def root_styles():
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")


@app.get("/app.js")
def root_script():
    return FileResponse(FRONTEND_DIR / "app.js", media_type="application/javascript")


@app.get("/")
def index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.is_file():
        return JSONResponse({"message": "ClipTrial API is running. Frontend not built yet."})
    return FileResponse(index_file, media_type="text/html")
