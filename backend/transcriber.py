"""Audio extraction, energy analysis, and word-level Whisper transcription."""
from __future__ import annotations

import subprocess
import threading
import wave
from pathlib import Path
from typing import Callable

import numpy as np
from faster_whisper import WhisperModel

from .models import TranscriptSegment, WordTiming

_MODEL_LOCK = threading.Lock()
_MODELS: dict[str, WhisperModel] = {}


def _get_whisper_model(model_size: str = "base") -> WhisperModel:
    size = model_size if model_size in {"tiny", "base", "small"} else "base"
    with _MODEL_LOCK:
        if size not in _MODELS:
            _MODELS[size] = WhisperModel(size, device="cpu", compute_type="int8")
        return _MODELS[size]


def extract_mono_wav(video_path: Path, wav_path: Path) -> Path:
    """Extract 16kHz mono 16-bit PCM WAV audio from the source video."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not wav_path.is_file():
        raise RuntimeError(f"Audio extraction failed: {proc.stderr.strip()[-400:]}")
    return wav_path


def compute_audio_energy_curve(wav_path: Path, bins_per_second: int = 1) -> list[float]:
    """Compute a normalized [0.0, 1.0] RMS audio energy curve from 16kHz PCM WAV."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        if not raw:
            return []
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        chunk_size = max(1, int(sample_rate / bins_per_second))
        n_chunks = max(1, len(samples) // chunk_size)
        trimmed = samples[: n_chunks * chunk_size].reshape(n_chunks, chunk_size)
        rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-10)
        # Robust normalization using 95th percentile so one loud pop doesn't flatten the curve
        scale = float(np.percentile(rms, 95)) or float(np.max(rms)) or 1.0
        normalized = np.clip(rms / scale, 0.0, 1.0)
        return [round(float(v), 3) for v in normalized.tolist()]
    except Exception:
        return []


def load_wav_float32(wav_path: Path) -> np.ndarray:
    """Load a 16kHz mono 16-bit PCM WAV file into a float32 numpy array in [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_audio(
    wav_path: Path,
    duration: float,
    model_size: str = "base",
    language: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """Transcribe WAV audio with word-level timestamps using faster-whisper."""
    if progress_cb:
        progress_cb(5.0, f"Loading Whisper ({model_size}) speech model")
    model = _get_whisper_model(model_size)

    if progress_cb:
        progress_cb(12.0, "Transcribing speech with word-level timestamps")

    audio_samples = load_wav_float32(wav_path)
    if audio_samples.size == 0:
        if progress_cb:
            progress_cb(100.0, "No audio samples found")
        return [], language or "en"

    segments_iter, info = model.transcribe(
        audio_samples,
        language=language or None,
        beam_size=1,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 450},
    )

    detected_lang = getattr(info, "language", None) or language or "en"
    results: list[TranscriptSegment] = []

    for idx, seg in enumerate(segments_iter):
        words: list[WordTiming] = []
        if seg.words:
            for w in seg.words:
                cleaned = (w.word or "").strip()
                if not cleaned:
                    continue
                w_start = max(0.0, float(w.start))
                w_end = max(w_start + 0.04, float(w.end))
                words.append(WordTiming(word=cleaned, start=round(w_start, 3), end=round(w_end, 3)))

        text = (seg.text or "").strip()
        if not text and words:
            text = " ".join(w.word for w in words)
        if not text:
            continue

        # Fallback word timing interpolation if Whisper omitted word list on a segment
        if not words:
            tokens = text.split()
            span = max(0.2, float(seg.end) - float(seg.start))
            step = span / max(1, len(tokens))
            for t_idx, token in enumerate(tokens):
                ws = float(seg.start) + t_idx * step
                we = ws + step
                words.append(WordTiming(word=token, start=round(ws, 3), end=round(we, 3)))

        results.append(
            TranscriptSegment(
                id=idx,
                start=round(max(0.0, float(seg.start)), 3),
                end=round(max(float(seg.start) + 0.1, float(seg.end)), 3),
                text=text,
                words=words,
            )
        )
        if progress_cb and duration > 0:
            pct = min(98.0, 15.0 + (float(seg.end) / duration) * 82.0)
            progress_cb(pct, f"Transcribing audio ({int(seg.end)}s / {int(duration)}s)")

    if progress_cb:
        progress_cb(100.0, "Transcription complete")
    return results, detected_lang
