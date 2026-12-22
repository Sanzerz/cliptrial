"""Background job orchestration, automatic source-video cleanup, disk persistence, and SSE dispatch."""
from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .analyzer import analyze_highlights, flatten_words, slice_words
from .config import CLIP_TTL_HOURS, JOBS_DIR
from .downloader import (
    download_youtube_section,
    download_youtube_video,
    extract_video_thumbnail,
    fetch_youtube_metadata,
    normalize_youtube_url,
    probe_video,
)
from .models import (
    CaptionStyle,
    ClipInfo,
    CreateJobRequest,
    FramingMode,
    JobInfo,
    RerenderClipRequest,
    TranscriptSegment,
    WordTiming,
)
from .renderer import render_vertical_clip
from .transcriber import compute_audio_energy_curve, extract_mono_wav, transcribe_audio


def cleanup_source_artifacts(job_dir: Path, keep_video: bool = False) -> bool:
    """Remove bulky downloaded source videos, partial downloads, and temp WAV audio to save disk space."""
    removed_any = False
    if not job_dir.exists():
        return False

    audio_wav = job_dir / "audio.wav"
    if audio_wav.exists():
        audio_wav.unlink(missing_ok=True)
        removed_any = True

    if not keep_video:
        for pattern in ("source.*", "*.part", "*.ytdl", "*.temp.*", "section.*"):
            for path in job_dir.glob(pattern):
                if path.is_file():
                    path.unlink(missing_ok=True)
                    removed_any = True

    tmp_rerender = job_dir / "rerender_tmp"
    if tmp_rerender.exists():
        shutil.rmtree(tmp_rerender, ignore_errors=True)
        removed_any = True

    return removed_any


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, JobInfo] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}
        self._load_existing_jobs()
        self._prune_expired_jobs()

    def _job_dir(self, job_id: str) -> Path:
        return JOBS_DIR / job_id

    def _save_job(self, job: JobInfo) -> None:
        job_dir = self._job_dir(job.id)
        job_dir.mkdir(parents=True, exist_ok=True)
        target = job_dir / "job.json"
        tmp = job_dir / "job.json.tmp"
        tmp.write_text(job.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(target)

    def _load_existing_jobs(self) -> None:
        if not JOBS_DIR.exists():
            return
        for sub in sorted(JOBS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            job_file = sub / "job.json"
            if not job_file.is_file():
                continue
            try:
                job = JobInfo.model_validate_json(job_file.read_text(encoding="utf-8"))
                changed = False
                # Any job interrupted mid-run by a server restart should be marked failed cleanly
                if job.status not in {"completed", "failed"}:
                    job.status = "failed"
                    job.step_label = "Interrupted by server restart"
                    job.error = "Processing was interrupted when the server restarted. Please retry."
                    changed = True
                # Always purge leftover full source video / wav files from finished or interrupted jobs
                if cleanup_source_artifacts(sub, keep_video=False) or not job.source_cleaned_up:
                    job.source_cleaned_up = True
                    changed = True
                if changed:
                    self._save_job(job)
                self._jobs[job.id] = job
            except Exception:
                continue

    def _prune_expired_jobs(self) -> None:
        """Delete rendered job directories older than CLIP_TTL_HOURS when configured."""
        if CLIP_TTL_HOURS <= 0:
            return
        cutoff = time.time() - (CLIP_TTL_HOURS * 3600.0)
        to_remove: list[str] = []
        with self._lock:
            for job_id, job in self._jobs.items():
                if job.status not in {"completed", "failed"}:
                    continue
                job_dir = self._job_dir(job_id)
                try:
                    mtime = job_dir.stat().st_mtime
                except OSError:
                    continue
                if mtime < cutoff:
                    to_remove.append(job_id)
        for job_id in to_remove:
            self.delete_job(job_id)

    def _broadcast(self, job: JobInfo) -> None:
        payload = job.model_dump_json()
        with self._lock:
            subs = list(self._subscribers.get(job.id, []))
        for loop, queue in subs:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, payload)
            except Exception:
                pass

    def _update(self, job_id: str, **changes: Any) -> JobInfo:
        with self._lock:
            job = self._jobs[job_id]
            for k, v in changes.items():
                setattr(job, k, v)
            self._save_job(job)
        self._broadcast(job)
        return job

    def list_jobs(self) -> list[JobInfo]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get_job(self, job_id: str) -> JobInfo | None:
        with self._lock:
            return self._jobs.get(job_id)

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            existed = self._jobs.pop(job_id, None) is not None
        job_dir = self._job_dir(job_id)
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
        return existed

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, q))
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [(l, item) for (l, item) in subs if item is not q]

    def create_youtube_job(self, req: CreateJobRequest) -> JobInfo:
        self._prune_expired_jobs()
        normalized_url = normalize_youtube_url(req.youtube_url)
        job_id = uuid.uuid4().hex[:10]
        now = datetime.now(timezone.utc).isoformat()
        job = JobInfo(
            id=job_id,
            source_type="youtube",
            source_url=normalized_url,
            title="Inspecting YouTube link...",
            status="queued",
            progress=2,
            step_label="Queued for analysis",
            created_at=now,
            settings=req.model_dump(),
        )
        with self._lock:
            self._jobs[job_id] = job
            self._save_job(job)

        thread = threading.Thread(
            target=self._run_youtube_pipeline,
            args=(job_id, normalized_url, req),
            daemon=True,
        )
        thread.start()
        return job

    def create_upload_job(
        self,
        uploaded_path: Path,
        original_filename: str,
        clip_count: int,
        min_duration: int,
        max_duration: int,
        framing: FramingMode,
        caption_style: CaptionStyle,
        whisper_model: str,
        language: str | None,
    ) -> JobInfo:
        self._prune_expired_jobs()
        job_id = uuid.uuid4().hex[:10]
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        ext = uploaded_path.suffix.lower() or ".mp4"
        dest_path = job_dir / f"source{ext}"
        shutil.move(str(uploaded_path), str(dest_path))

        title = Path(original_filename).stem.replace("_", " ").replace("-", " ").strip() or "Uploaded Video"
        now = datetime.now(timezone.utc).isoformat()
        settings = {
            "clip_count": clip_count,
            "min_duration": min_duration,
            "max_duration": max_duration,
            "framing": framing,
            "caption_style": caption_style,
            "whisper_model": whisper_model,
            "language": language,
        }
        job = JobInfo(
            id=job_id,
            source_type="upload",
            source_url=original_filename,
            title=title,
            channel="Local Upload",
            status="queued",
            progress=5,
            step_label="Preparing uploaded video",
            created_at=now,
            settings=settings,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._save_job(job)

        thread = threading.Thread(
            target=self._run_local_pipeline,
            args=(job_id, dest_path, settings, []),
            daemon=True,
        )
        thread.start()
        return job

    def _run_youtube_pipeline(self, job_id: str, url: str, req: CreateJobRequest) -> None:
        job_dir = self._job_dir(job_id)
        handed_off = False
        try:
            self._update(job_id, status="downloading", progress=5, step_label="Fetching YouTube video details")
            meta = fetch_youtube_metadata(url)
            self._update(
                job_id,
                title=meta["title"],
                channel=meta["channel"],
                duration=meta["duration"],
                thumbnail_url=meta["thumbnail"] or None,
                heatmap_curve=meta["heatmap_curve"],
                progress=12,
                step_label="Downloading YouTube video internally",
            )

            def on_dl_progress(pct: float, label: str) -> None:
                mapped = int(12 + (pct / 100.0) * 26)  # 12% -> 38%
                self._update(job_id, progress=min(38, mapped), step_label=label)

            source_path = download_youtube_video(url, job_dir, progress_cb=on_dl_progress)
            handed_off = True
            self._run_local_pipeline(job_id, source_path, req.model_dump(), meta["heatmap_curve"])

        except Exception as exc:
            self._update(
                job_id,
                status="failed",
                step_label="Failed",
                error=str(exc),
            )
        finally:
            if not handed_off:
                cleanup_source_artifacts(job_dir, keep_video=False)
                if self.get_job(job_id) is not None:
                    self._update(job_id, source_cleaned_up=True)

    def _run_local_pipeline(
        self,
        job_id: str,
        source_path: Path,
        settings: dict[str, Any],
        heatmap_curve: list[float],
    ) -> None:
        job_dir = self._job_dir(job_id)
        clips_dir = job_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._update(job_id, status="transcribing", progress=40, step_label="Inspecting video stream")
            info = probe_video(source_path)
            duration = info["duration"]
            src_w = info["width"]
            src_h = info["height"]

            # Extract local source thumbnail if none yet
            job = self.get_job(job_id)
            thumb_url = job.thumbnail_url if job else None
            if not thumb_url:
                thumb_file = job_dir / "source_thumb.jpg"
                if extract_video_thumbnail(source_path, thumb_file, timestamp=min(3.0, duration * 0.15)):
                    thumb_url = f"/api/jobs/{job_id}/media/source_thumb.jpg"

            self._update(
                job_id,
                duration=duration,
                width=src_w,
                height=src_h,
                thumbnail_url=thumb_url,
                progress=44,
                step_label="Extracting audio track & loudness profile",
            )

            wav_path = job_dir / "audio.wav"
            energy_curve: list[float] = []
            segments: list[TranscriptSegment] = []
            detected_lang = settings.get("language") or "en"

            if info["has_audio"]:
                extract_mono_wav(source_path, wav_path)
                energy_curve = compute_audio_energy_curve(wav_path)
                self._update(
                    job_id,
                    audio_energy_curve=energy_curve,
                    progress=48,
                    step_label="Transcribing speech with word-level timing",
                )

                def on_whisper_progress(pct: float, label: str) -> None:
                    mapped = int(48 + (pct / 100.0) * 24)  # 48% -> 72%
                    self._update(job_id, progress=min(72, mapped), step_label=label)

                try:
                    segments, detected_lang = transcribe_audio(
                        wav_path,
                        duration=duration,
                        model_size=str(settings.get("whisper_model") or "base"),
                        language=settings.get("language"),
                        progress_cb=on_whisper_progress,
                    )
                finally:
                    # Delete extracted PCM WAV as soon as transcription finishes
                    wav_path.unlink(missing_ok=True)
            else:
                self._update(
                    job_id,
                    warnings=["Source video has no audio track; generated visual highlight segments."],
                )

            # Persist transcript for later clip trimming & re-rendering
            transcript_path = job_dir / "transcript.json"
            transcript_path.write_text(
                json.dumps([s.model_dump() for s in segments], indent=2),
                encoding="utf-8",
            )

            self._update(
                job_id,
                status="analyzing",
                transcript_language=detected_lang,
                progress=75,
                step_label="Analyzing hooks, pacing, and highlight peaks",
            )

            current_job = self.get_job(job_id)
            video_title = current_job.title if current_job else "Video"
            analyzed, engine_used, analysis_warnings = analyze_highlights(
                segments=segments,
                duration=duration,
                video_title=video_title,
                energy_curve=energy_curve,
                heatmap_curve=heatmap_curve,
                clip_count=int(settings.get("clip_count", 4)),
                min_duration=int(settings.get("min_duration", 18)),
                max_duration=int(settings.get("max_duration", 50)),
            )

            if not analyzed:
                raise RuntimeError("Could not identify valid clips from this video.")

            framing: FramingMode = settings.get("framing", "smart_face")
            caption_style: CaptionStyle = settings.get("caption_style", "kinetic")

            clip_models: list[ClipInfo] = []
            for idx, item in enumerate(analyzed, start=1):
                clip_id = f"clip_{idx}"
                clip_models.append(
                    ClipInfo(
                        id=clip_id,
                        index=idx,
                        title=item.title,
                        hook_line=item.hook_line,
                        rationale=item.rationale,
                        start=item.start,
                        end=item.end,
                        duration=round(max(0.5, item.end - item.start), 2),
                        score=item.score,
                        score_breakdown=item.score_breakdown,
                        framing=framing,
                        caption_style=caption_style,
                        transcript_text=item.transcript_text,
                        words=item.words,
                        status="pending",
                    )
                )

            existing_warnings = list(current_job.warnings) if current_job else []
            self._update(
                job_id,
                status="rendering",
                analysis_engine=engine_used,
                warnings=existing_warnings + analysis_warnings,
                clips=clip_models,
                progress=78,
                step_label=f"Rendering {len(clip_models)} vertical clips with subtitles",
            )

            total = len(clip_models)
            for idx, clip in enumerate(clip_models):
                clip.status = "rendering"
                self._update(
                    job_id,
                    clips=clip_models,
                    step_label=f"Rendering clip {idx + 1} of {total}: {clip.title[:36]}",
                )

                out_mp4 = clips_dir / f"{clip.id}.mp4"
                out_srt = clips_dir / f"{clip.id}.srt"
                out_ass = clips_dir / f"{clip.id}.ass"
                out_thumb = clips_dir / f"{clip.id}.jpg"

                try:
                    render_vertical_clip(
                        source_video=source_path,
                        src_w=src_w,
                        src_h=src_h,
                        start=clip.start,
                        end=clip.end,
                        words=clip.words,
                        framing=clip.framing,
                        caption_style=clip.caption_style,
                        out_mp4=out_mp4,
                        out_srt=out_srt,
                        out_ass=out_ass,
                        out_thumb=out_thumb,
                    )
                    ts = int(time.time())
                    clip.video_url = f"/api/jobs/{job_id}/clips/{clip.id}/video?v={ts}"
                    clip.srt_url = f"/api/jobs/{job_id}/clips/{clip.id}/subtitles.srt?v={ts}"
                    if out_thumb.is_file():
                        clip.thumbnail_url = f"/api/jobs/{job_id}/clips/{clip.id}/thumb.jpg?v={ts}"
                    clip.file_size_bytes = out_mp4.stat().st_size
                    clip.status = "ready"
                except Exception as clip_err:
                    clip.status = "failed"
                    clip.error = str(clip_err)

                pct = int(78 + ((idx + 1) / max(1, total)) * 21)
                self._update(job_id, clips=clip_models, progress=min(99, pct))

            ready_count = sum(1 for c in clip_models if c.status == "ready")
            if ready_count == 0:
                raise RuntimeError("All clip renders failed. Check FFmpeg logs.")

            # Delete full downloaded/uploaded source video now that clips are rendered
            cleanup_source_artifacts(job_dir, keep_video=False)

            self._update(
                job_id,
                status="completed",
                progress=100,
                source_cleaned_up=True,
                step_label=f"{ready_count} short-form clip{'s' if ready_count != 1 else ''} ready to preview & download",
            )

        except Exception as exc:
            self._update(
                job_id,
                status="failed",
                step_label="Failed",
                error=str(exc),
            )
        finally:
            # Always guarantee downloaded source video & temp audio are removed even on failure
            cleanup_source_artifacts(job_dir, keep_video=False)
            if self.get_job(job_id) is not None and not self.get_job(job_id).source_cleaned_up:
                self._update(job_id, source_cleaned_up=True)

    def rerender_clip(self, job_id: str, clip_id: str, req: RerenderClipRequest) -> ClipInfo:
        job = self.get_job(job_id)
        if not job:
            raise KeyError("Job not found")
        clip = next((c for c in job.clips if c.id == clip_id), None)
        if not clip:
            raise KeyError("Clip not found")

        start = max(0.0, min(req.start, max(0.0, job.duration - 2.0)))
        end = min(job.duration, max(start + 2.0, req.end))

        # Title-only edit does not require source video re-encoding
        video_unchanged = (
            abs(start - clip.start) < 0.05
            and abs(end - clip.end) < 0.05
            and req.framing == clip.framing
            and req.caption_style == clip.caption_style
        )
        if video_unchanged:
            if req.title and req.title.strip():
                clip.title = req.title.strip()[:80]
                self._update(job_id, clips=job.clips)
            return clip

        job_dir = self._job_dir(job_id)
        source_candidates = [
            p for p in job_dir.glob("source.*") if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
        ]
        temp_dir: Path | None = None
        section_offset = 0.0

        try:
            if source_candidates:
                source_path = source_candidates[0]
            elif job.source_type == "youtube" and job.source_url:
                # Full source video was auto-deleted to save space; fetch only this clip section temporarily
                temp_dir = Path(tempfile.mkdtemp(prefix="cliptrial_rerender_"))
                source_path, section_offset = download_youtube_section(
                    job.source_url, start, end, temp_dir
                )
            else:
                raise FileNotFoundError(
                    "The original uploaded video was automatically deleted after rendering to save space. "
                    "You can still rename, preview, and download the generated clips."
                )

            # Re-slice words from saved transcript
            transcript_path = job_dir / "transcript.json"
            all_words: list[WordTiming] = []
            if transcript_path.is_file():
                raw_segs = json.loads(transcript_path.read_text(encoding="utf-8"))
                segs = [TranscriptSegment.model_validate(s) for s in raw_segs]
                all_words = flatten_words(segs)
            words = slice_words(all_words, start, end)

            # If we fetched only a trimmed section starting at section_offset, shift clip coords & word timings
            render_start = max(0.0, start - section_offset)
            render_end = max(render_start + 1.0, end - section_offset)
            render_words = (
                [
                    WordTiming(
                        word=w.word,
                        start=max(0.0, w.start - section_offset),
                        end=max(0.04, w.end - section_offset),
                    )
                    for w in words
                ]
                if section_offset > 0
                else words
            )

            clips_dir = job_dir / "clips"
            clips_dir.mkdir(parents=True, exist_ok=True)
            out_mp4 = clips_dir / f"{clip.id}.mp4"
            out_srt = clips_dir / f"{clip.id}.srt"
            out_ass = clips_dir / f"{clip.id}.ass"
            out_thumb = clips_dir / f"{clip.id}.jpg"

            clip.status = "rendering"
            self._update(job_id, clips=job.clips)

            render_vertical_clip(
                source_video=source_path,
                src_w=job.width or 1920,
                src_h=job.height or 1080,
                start=render_start,
                end=render_end,
                words=render_words,
                framing=req.framing,
                caption_style=req.caption_style,
                out_mp4=out_mp4,
                out_srt=out_srt,
                out_ass=out_ass,
                out_thumb=out_thumb,
            )

            ts = int(time.time())
            clip.start = round(start, 2)
            clip.end = round(end, 2)
            clip.duration = round(end - start, 2)
            clip.framing = req.framing
            clip.caption_style = req.caption_style
            if req.title and req.title.strip():
                clip.title = req.title.strip()[:80]
            clip.words = words
            clip.transcript_text = " ".join(w.word for w in words).strip()
            clip.video_url = f"/api/jobs/{job_id}/clips/{clip.id}/video?v={ts}"
            clip.srt_url = f"/api/jobs/{job_id}/clips/{clip.id}/subtitles.srt?v={ts}"
            if out_thumb.is_file():
                clip.thumbnail_url = f"/api/jobs/{job_id}/clips/{clip.id}/thumb.jpg?v={ts}"
            clip.file_size_bytes = out_mp4.stat().st_size
            clip.status = "ready"
            clip.error = None

            self._update(job_id, clips=job.clips)
            return clip
        finally:
            if temp_dir is not None and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            cleanup_source_artifacts(job_dir, keep_video=False)


job_manager = JobManager()
