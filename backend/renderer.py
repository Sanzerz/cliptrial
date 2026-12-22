"""9:16 vertical clip rendering, smart subject framing, and animated ASS/SRT subtitle burning."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .config import load_settings
from .models import CaptionStyle, FramingMode, WordTiming


def _ass_time(seconds: float) -> str:
    s = max(0.0, seconds)
    hours = int(s // 3600)
    minutes = int((s % 3600) // 60)
    secs = int(s % 60)
    centis = int(round((s - int(s)) * 100))
    if centis >= 100:
        centis = 99
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _srt_time(seconds: float) -> str:
    s = max(0.0, seconds)
    hours = int(s // 3600)
    minutes = int((s % 3600) // 60)
    secs = int(s % 60)
    millis = int(round((s - int(s)) * 1000))
    if millis >= 1000:
        millis = 999
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def _chunk_words(words: list[WordTiming], clip_start: float, clip_end: float) -> list[list[WordTiming]]:
    """Group clip words into crisp 2-4 word short-form caption lines."""
    rel_words: list[WordTiming] = []
    clip_dur = max(0.2, clip_end - clip_start)
    for w in words:
        rs = max(0.0, w.start - clip_start)
        re_ = min(clip_dur, w.end - clip_start)
        if re_ <= rs + 0.02:
            re_ = min(clip_dur, rs + 0.14)
        if rs < clip_dur:
            rel_words.append(WordTiming(word=w.word.strip(), start=rs, end=re_))

    chunks: list[list[WordTiming]] = []
    cur: list[WordTiming] = []
    cur_chars = 0

    for idx, w in enumerate(rel_words):
        gap = (w.start - cur[-1].end) if cur else 0.0
        span = (w.end - cur[0].start) if cur else 0.0
        would_exceed = (
            len(cur) >= 4
            or (cur_chars + len(w.word) + 1 > 22 and len(cur) >= 2)
            or gap > 0.55
            or span > 1.9
        )
        if cur and would_exceed:
            chunks.append(cur)
            cur = []
            cur_chars = 0

        cur.append(w)
        cur_chars += len(w.word) + 1

        if w.word.endswith((".", "!", "?")) and len(cur) >= 2:
            chunks.append(cur)
            cur = []
            cur_chars = 0

    if cur:
        chunks.append(cur)
    return chunks


def write_srt_file(words: list[WordTiming], clip_start: float, clip_end: float, srt_path: Path) -> Path:
    chunks = _chunk_words(words, clip_start, clip_end)
    lines: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        c_start = chunk[0].start
        c_end = max(c_start + 0.2, chunk[-1].end)
        text = " ".join(w.word for w in chunk)
        lines.append(f"{idx}\n{_srt_time(c_start)} --> {_srt_time(c_end)}\n{text}\n")
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return srt_path


def write_ass_file(
    words: list[WordTiming],
    clip_start: float,
    clip_end: float,
    ass_path: Path,
    style: CaptionStyle,
    out_w: int,
    out_h: int,
) -> Path:
    """Generate a styled ASS subtitle file with word-by-word active highlighting."""
    scale = out_w / 720.0
    margin_v = int(round(235 * scale))
    margin_lr = int(round(48 * scale))

    # ASS colors use &HAABBGGRR& (BGR order!)
    if style == "editorial":
        font_name = "DejaVu Sans"
        font_size = int(round(38 * scale))
        border_style = 3  # opaque/translucent box behind text
        outline = int(round(12 * scale))
        shadow = 0
        primary_col = "&H00F4F3EE&"  # warm ivory
        back_col = "&H64111214&"     # dark slate pill
        outline_col = "&H64111214&"
        active_tag = r"{\c&H003F5DE8&\b1}"  # warm vermilion accent
        normal_tag = r"{\c&H00F4F3EE&\b1}"
        uppercase = False
    elif style == "minimal":
        font_name = "Liberation Sans"
        font_size = int(round(34 * scale))
        border_style = 1
        outline = int(round(3 * scale))
        shadow = int(round(3 * scale))
        primary_col = "&H00F8F7F4&"
        back_col = "&H96000000&"
        outline_col = "&H200D0E10&"
        active_tag = r"{\c&H0041B8F5&\b1}"  # warm cinema amber
        normal_tag = r"{\c&H00D0D3DA&\b0}"
        uppercase = True
    else:  # kinetic (default)
        font_name = "DejaVu Sans"
        font_size = int(round(44 * scale))
        border_style = 1
        outline = int(round(5 * scale))
        shadow = int(round(4 * scale))
        primary_col = "&H00FFFFFF&"
        back_col = "&H80000000&"
        outline_col = "&H00101114&"
        active_tag = r"{\c&H003BB2F5&\fscx108\fscy108\b1}"  # gold-amber + subtle pop
        normal_tag = r"{\c&H00FFFFFF&\fscx100\fscy100\b1}"
        uppercase = False

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {out_w}
PlayResY: {out_h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{primary_col},{primary_col},{outline_col},{back_col},-1,0,0,0,100,100,0.5,0,{border_style},{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    chunks = _chunk_words(words, clip_start, clip_end)
    events: list[str] = []

    for chunk in chunks:
        for active_idx, active_word in enumerate(chunk):
            ev_start = active_word.start
            if active_idx + 1 < len(chunk):
                ev_end = max(ev_start + 0.06, chunk[active_idx + 1].start)
            else:
                ev_end = max(ev_start + 0.12, active_word.end)

            parts: list[str] = []
            for j, w in enumerate(chunk):
                raw_text = w.word.upper() if uppercase else w.word
                safe_text = _escape_ass(raw_text)
                if j == active_idx:
                    parts.append(f"{active_tag}{safe_text}{{\\r}}")
                else:
                    parts.append(f"{normal_tag}{safe_text}{{\\r}}")

            line_text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{_ass_time(ev_start)},{_ass_time(ev_end)},Default,,0,0,0,,{line_text}"
            )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def detect_subject_center_x(video_path: Path, start: float, end: float, src_w: int, src_h: int) -> float:
    """Detect the horizontal focal point [0.0, 1.0] across a clip using face, motion, and saliency cues."""
    if src_w <= 0 or src_h <= 0:
        return 0.5
    # Already vertical/square: keep centered
    if src_w / max(1, src_h) <= 0.72:
        return 0.5

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.5

    frontal_cascade = None
    profile_cascade = None
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    haarcascades_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if cascade_cls is not None and haarcascades_dir:
        try:
            f_path = Path(haarcascades_dir) / "haarcascade_frontalface_default.xml"
            p_path = Path(haarcascades_dir) / "haarcascade_profileface.xml"
            if f_path.is_file():
                frontal_cascade = cascade_cls(str(f_path))
            if p_path.is_file():
                profile_cascade = cascade_cls(str(p_path))
        except Exception:
            frontal_cascade = None
            profile_cascade = None

    duration = max(1.0, end - start)
    sample_count = min(10, max(4, int(duration // 4)))
    timestamps = np.linspace(start + 0.3, max(start + 0.4, end - 0.3), sample_count)

    face_centers: list[float] = []
    saliency_centers: list[float] = []
    prev_gray: np.ndarray | None = None

    try:
        for ts in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            scale = 480.0 / max(1, w)
            small = cv2.resize(frame, (int(w * scale), int(h * scale)))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            sh, sw = gray.shape[:2]

            faces = ()
            if frontal_cascade is not None:
                faces = frontal_cascade.detectMultiScale(
                    gray, scaleFactor=1.12, minNeighbors=4, minSize=(28, 28)
                )
                if len(faces) == 0 and profile_cascade is not None:
                    faces = profile_cascade.detectMultiScale(
                        gray, scaleFactor=1.12, minNeighbors=4, minSize=(28, 28)
                    )

            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                face_centers.append((fx + fw * 0.5) / max(1, sw))
            else:
                # OpenCV 5 / non-face fallback: combine edge density, upper-frame skin-chroma, and motion
                edges = cv2.Canny(gray, 60, 150).astype(np.float64)
                col_weights = edges.sum(axis=0)

                ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
                skin_mask = cv2.inRange(ycrcb, (40, 133, 77), (235, 173, 127))
                # Weight upper 65% of frame where speaker heads appear
                upper_h = max(1, int(sh * 0.65))
                skin_cols = skin_mask[:upper_h, :].sum(axis=0).astype(np.float64)
                col_weights = col_weights + skin_cols * 0.8

                if prev_gray is not None and prev_gray.shape == gray.shape:
                    diff = cv2.absdiff(gray, prev_gray).astype(np.float64)
                    col_weights = col_weights + diff.sum(axis=0) * 1.4
                prev_gray = gray

                total = float(col_weights.sum())
                if total > 0:
                    xs = np.linspace(0.0, 1.0, len(col_weights))
                    saliency_centers.append(float((xs * col_weights).sum() / total))
    finally:
        cap.release()

    if face_centers:
        cx = float(np.median(face_centers))
        return max(0.18, min(0.82, cx))
    if saliency_centers:
        cx = float(np.median(saliency_centers))
        blended = cx * 0.55 + 0.5 * 0.45
        return max(0.25, min(0.75, blended))
    return 0.5


def _escape_ffmpeg_filter_path(path: Path) -> str:
    raw = str(path.resolve())
    return (
        raw.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def render_vertical_clip(
    source_video: Path,
    src_w: int,
    src_h: int,
    start: float,
    end: float,
    words: list[WordTiming],
    framing: FramingMode,
    caption_style: CaptionStyle,
    out_mp4: Path,
    out_srt: Path,
    out_ass: Path,
    out_thumb: Path,
) -> tuple[Path, Path, Path | None]:
    """Render a 9:16 vertical short-form MP4 clip with burned-in subtitles and poster thumbnail."""
    settings = load_settings()
    if settings.get("render_resolution") == "1080p":
        out_w, out_h = 1080, 1920
    else:
        out_w, out_h = 720, 1280

    clip_dur = max(1.0, end - start)
    write_srt_file(words, start, end, out_srt)
    write_ass_file(words, start, end, out_ass, caption_style, out_w, out_h)

    has_subtitles = len(words) > 0
    ass_escaped = _escape_ffmpeg_filter_path(out_ass)
    sub_suffix = f",ass='{ass_escaped}'" if has_subtitles else ""

    target_aspect = out_w / out_h  # 0.5625
    src_aspect = src_w / max(1, src_h)

    if framing == "blur_fit":
        # Fit full horizontal video centered over a blurred darkened 9:16 backdrop
        filter_complex = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},gblur=sigma=24,eq=brightness=-0.16:saturation=0.9[bgblur];"
            f"[fg]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[fgscaled];"
            f"[bgblur][fgscaled]overlay=(W-w)/2:(H-h)/2,setsar=1{sub_suffix}[vout]"
        )
        vf_args = ["-filter_complex", filter_complex, "-map", "[vout]", "-map", "0:a?"]
    else:
        if src_aspect > target_aspect + 0.02:
            # Landscape or square -> crop horizontally to 9:16
            crop_h = src_h
            crop_w = int(round(src_h * target_aspect))
            crop_w = max(2, min(src_w, crop_w - (crop_w % 2)))
            if framing == "smart_face":
                center_ratio = detect_subject_center_x(source_video, start, end, src_w, src_h)
            else:
                center_ratio = 0.5
            crop_x = int(round(center_ratio * src_w - crop_w / 2))
            crop_x = max(0, min(src_w - crop_w, crop_x))
            vf = f"crop={crop_w}:{crop_h}:{crop_x}:0,scale={out_w}:{out_h}:flags=lanczos,setsar=1{sub_suffix}"
        else:
            # Source is already tall/vertical
            vf = (
                f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
                f"crop={out_w}:{out_h},setsar=1{sub_suffix}"
            )
        vf_args = ["-vf", vf]

    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-i",
        str(source_video),
        "-t",
        f"{clip_dur:.3f}",
        *vf_args,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not out_mp4.is_file():
        raise RuntimeError(f"FFmpeg render failed: {proc.stderr.strip()[-500:]}")

    # Extract crisp vertical poster thumbnail from the rendered clip (at ~20% in so subtitles are visible!)
    thumb_ts = min(max(0.4, clip_dur * 0.22), max(0.4, clip_dur - 0.4))
    thumb_cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{thumb_ts:.2f}",
        "-i",
        str(out_mp4),
        "-vframes",
        "1",
        "-vf",
        "scale=360:-2",
        "-q:v",
        "3",
        str(out_thumb),
    ]
    t_proc = subprocess.run(thumb_cmd, capture_output=True, text=True, timeout=30)
    thumb_result = out_thumb if (t_proc.returncode == 0 and out_thumb.is_file()) else None

    return out_mp4, out_srt, thumb_result
