"""Pydantic data models for ClipTrial API and job state."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

FramingMode = Literal["smart_face", "center", "blur_fit"]
CaptionStyle = Literal["kinetic", "editorial", "minimal"]
JobStatus = Literal[
    "queued",
    "downloading",
    "transcribing",
    "analyzing",
    "rendering",
    "completed",
    "failed",
]


class CreateJobRequest(BaseModel):
    youtube_url: str = Field(..., min_length=4, description="YouTube video URL or ID")
    clip_count: int = Field(default=4, ge=1, le=8)
    min_duration: int = Field(default=18, ge=8, le=90)
    max_duration: int = Field(default=50, ge=15, le=120)
    framing: FramingMode = Field(default="smart_face")
    caption_style: CaptionStyle = Field(default="kinetic")
    whisper_model: Literal["tiny", "base"] = Field(default="base")
    language: str | None = Field(default=None)


class RerenderClipRequest(BaseModel):
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    framing: FramingMode = Field(default="smart_face")
    caption_style: CaptionStyle = Field(default="kinetic")
    title: str | None = None


class SettingsUpdateRequest(BaseModel):
    llm_provider: Literal["auto", "gemini", "openai", "local"] | None = None
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    default_whisper_model: Literal["tiny", "base"] | None = None
    render_resolution: Literal["720p", "1080p"] | None = None


class WordTiming(BaseModel):
    word: str
    start: float
    end: float


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[WordTiming] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    hook: int = Field(..., ge=0, le=100)
    pacing: int = Field(..., ge=0, le=100)
    energy: int = Field(..., ge=0, le=100)
    clarity: int = Field(..., ge=0, le=100)


class ClipInfo(BaseModel):
    id: str
    index: int
    title: str
    hook_line: str
    rationale: str
    start: float
    end: float
    duration: float
    score: int = Field(..., ge=0, le=100)
    score_breakdown: ScoreBreakdown
    framing: FramingMode
    caption_style: CaptionStyle
    transcript_text: str
    words: list[WordTiming] = Field(default_factory=list)
    video_url: str | None = None
    srt_url: str | None = None
    thumbnail_url: str | None = None
    file_size_bytes: int | None = None
    status: Literal["pending", "rendering", "ready", "failed"] = "pending"
    error: str | None = None


class JobInfo(BaseModel):
    id: str
    source_type: Literal["youtube", "upload"] = "youtube"
    source_url: str | None = None
    title: str = "Untitled Video"
    channel: str = ""
    duration: float = 0.0
    width: int = 0
    height: int = 0
    thumbnail_url: str | None = None
    status: JobStatus = "queued"
    progress: int = 0
    step_label: str = "Queued"
    analysis_engine: str = "local"
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    audio_energy_curve: list[float] = Field(default_factory=list)
    heatmap_curve: list[float] = Field(default_factory=list)
    transcript_language: str | None = None
    source_cleaned_up: bool = False
    clips: list[ClipInfo] = Field(default_factory=list)
    created_at: str = ""
    settings: dict = Field(default_factory=dict)
