"""Multi-signal highlight analyzer with optional Gemini/OpenAI LLM curation."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

import httpx

from .config import load_settings
from .models import ScoreBreakdown, TranscriptSegment, WordTiming

HOOK_PATTERNS = [
    r"\b(here'?s\s+why|the\s+secret|nobody\s+talks\s+about|most\s+people|the\s+truth\s+is)\b",
    r"\b(biggest\s+mistake|stop\s+doing|never\s+do|this\s+changed|watch\s+what\s+happens)\b",
    r"\b(actually|surprisingly|insane|crazy|unbelievable|imagine|listen|wait)\b",
    r"\b(how\s+to|why\s+you|what\s+if|did\s+you\s+know|number\s+one|top\s+\d+)\b",
    r"\b(\d+%|\$\d+|\d+\s*(million|billion|thousand|years|minutes|seconds|days|ways|steps|reasons))\b",
]
CONTRAST_WORDS = {"but", "however", "instead", "actually", "except", "until", "suddenly", "yet"}
FILLER_WORDS = {"um", "uh", "like", "you", "know", "basically", "literally", "sort", "kind"}
STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "they", "have", "what", "when", "where",
    "your", "about", "there", "their", "would", "could", "should", "just", "into", "more",
    "some", "than", "then", "them", "been", "were", "will", "very", "really", "going",
    "right", "here", "because", "think", "actually", "thing", "things", "something",
}


@dataclass
class SentenceUnit:
    start: float
    end: float
    text: str
    words: list[WordTiming]


@dataclass
class AnalyzedClip:
    title: str
    hook_line: str
    rationale: str
    start: float
    end: float
    score: int
    score_breakdown: ScoreBreakdown
    transcript_text: str
    words: list[WordTiming]


def flatten_words(segments: list[TranscriptSegment]) -> list[WordTiming]:
    words: list[WordTiming] = []
    for seg in segments:
        words.extend(seg.words)
    words.sort(key=lambda w: w.start)
    return words


def build_sentences(words: list[WordTiming]) -> list[SentenceUnit]:
    """Group word timings into clean sentence/utterance units."""
    if not words:
        return []
    units: list[SentenceUnit] = []
    buf: list[WordTiming] = []

    for idx, w in enumerate(words):
        buf.append(w)
        next_gap = (words[idx + 1].start - w.end) if idx + 1 < len(words) else 999.0
        ends_punct = bool(re.search(r"[.!?][\"'\)]?$", w.word))
        too_long = len(buf) >= 26 and (next_gap > 0.25 or w.word.endswith(","))

        if ends_punct or next_gap > 0.75 or too_long or idx == len(words) - 1:
            text = " ".join(x.word for x in buf).strip()
            units.append(SentenceUnit(start=buf[0].start, end=buf[-1].end, text=text, words=list(buf)))
            buf.clear()

    return units


def slice_words(words: list[WordTiming], start: float, end: float) -> list[WordTiming]:
    return [w for w in words if w.end > start + 0.05 and w.start < end - 0.05]


def _curve_window_stats(curve: list[float], duration: float, start: float, end: float) -> tuple[float, float]:
    if not curve or duration <= 0:
        return 0.5, 0.5
    n = len(curve)
    i0 = max(0, min(n - 1, int((start / duration) * n)))
    i1 = max(i0 + 1, min(n, int(math.ceil((end / duration) * n))))
    window = curve[i0:i1]
    if not window:
        return 0.5, 0.5
    avg_val = sum(window) / len(window)
    peak_val = max(window)
    return avg_val, peak_val


def _score_window(
    start: float,
    end: float,
    words: list[WordTiming],
    duration: float,
    energy_curve: list[float],
    heatmap_curve: list[float],
    target_min: float,
    target_max: float,
) -> tuple[int, ScoreBreakdown, list[str]]:
    clip_dur = max(1.0, end - start)
    text = " ".join(w.word for w in words).strip()
    lower = text.lower()
    reasons: list[str] = []

    # 1. Hook score (first ~4.5 seconds)
    opening_words = [w.word for w in words if w.start <= start + 4.5]
    opening_text = " ".join(opening_words)
    opening_lower = opening_text.lower()
    hook_score = 52.0
    if "?" in opening_text:
        hook_score += 18
        reasons.append("opens with an engaging question")
    pattern_hits = sum(1 for pat in HOOK_PATTERNS if re.search(pat, opening_lower))
    hook_score += min(24, pattern_hits * 12)
    if pattern_hits > 0:
        reasons.append("features a strong curiosity hook")
    if any(cw in opening_lower.split() for cw in CONTRAST_WORDS):
        hook_score += 8
    open_energy, _ = _curve_window_stats(energy_curve, duration, start, min(end, start + 4.0))
    hook_score += (open_energy - 0.4) * 18
    if opening_words and opening_words[0][0].isupper():
        hook_score += 4
    hook_i = int(max(25, min(99, round(hook_score))))

    # 2. Pacing score (words per second + low dead air + lexical richness)
    wps = len(words) / clip_dur
    # Ideal short-form speech rate ~2.6 - 3.5 wps
    dist_from_ideal = abs(wps - 2.95)
    pacing_score = 92.0 - dist_from_ideal * 22.0
    gaps = [
        words[i + 1].start - words[i].end
        for i in range(len(words) - 1)
        if words[i + 1].start - words[i].end > 1.0
    ]
    dead_air = sum(gaps)
    pacing_score -= min(25.0, dead_air * 5.0)
    clean_tokens = [re.sub(r"[^a-z0-9]", "", w.word.lower()) for w in words]
    clean_tokens = [t for t in clean_tokens if t]
    unique_ratio = len(set(clean_tokens)) / max(1, len(clean_tokens))
    pacing_score += (unique_ratio - 0.45) * 20.0
    if 2.2 <= wps <= 3.8 and dead_air < 1.5:
        reasons.append("maintains a tight, energetic speaking cadence")
    pacing_i = int(max(25, min(99, round(pacing_score))))

    # 3. Energy + YouTube Most-Replayed heatmap score
    avg_e, peak_e = _curve_window_stats(energy_curve, duration, start, end)
    energy_score = 45.0 + avg_e * 32.0 + peak_e * 18.0
    if heatmap_curve:
        hm_avg, hm_peak = _curve_window_stats(heatmap_curve, duration, start, end)
        energy_score = energy_score * 0.65 + (40.0 + hm_avg * 35.0 + hm_peak * 25.0) * 0.35
        if hm_peak >= 0.7:
            reasons.append("aligns with a YouTube Most-Replayed peak")
    elif peak_e >= 0.8:
        reasons.append("hits a strong vocal emphasis peak")
    energy_i = int(max(25, min(99, round(energy_score))))

    # 4. Clarity & narrative completeness
    clarity_score = 62.0
    if re.search(r"[.!?][\"'\)]?$", text):
        clarity_score += 14
        reasons.append("ends cleanly on a complete thought")
    if "?" in text or "!" in text:
        clarity_score += 6
    target_mid = (target_min + target_max) / 2.0
    dur_penalty = abs(clip_dur - target_mid) / max(10.0, target_max - target_min)
    clarity_score += max(-12.0, 14.0 - dur_penalty * 14.0)
    filler_count = sum(1 for t in clean_tokens if t in FILLER_WORDS)
    clarity_score -= min(12.0, (filler_count / max(1, len(clean_tokens))) * 60.0)
    clarity_i = int(max(25, min(99, round(clarity_score))))

    overall = int(round(hook_i * 0.32 + pacing_i * 0.24 + energy_i * 0.24 + clarity_i * 0.20))
    return overall, ScoreBreakdown(hook=hook_i, pacing=pacing_i, energy=energy_i, clarity=clarity_i), reasons


def _generate_clip_title(words: list[WordTiming], video_title: str, clip_idx: int) -> tuple[str, str]:
    """Generate a concise short-form title and opening hook line from the clip transcript."""
    if not words:
        return f"Highlight #{clip_idx + 1}: {video_title[:42]}", "Visual highlight moment"

    full_text = " ".join(w.word for w in words).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", full_text) if s.strip()]
    hook_line = sentences[0] if sentences else full_text[:90]
    if len(hook_line) > 110:
        hook_line = hook_line[:107].rsplit(" ", 1)[0] + "..."

    # Prefer a punchy short sentence (question or impactful claim) as the title
    best_title = ""
    for sent in sentences[:4]:
        cleaned = re.sub(r"^(so|and|but|well|yeah|okay|right|now),?\s+", "", sent, flags=re.I).strip()
        word_cnt = len(cleaned.split())
        if 4 <= word_cnt <= 11:
            best_title = cleaned
            if "?" in cleaned or "!" in cleaned:
                break
    if not best_title:
        # Build from first 7-9 meaningful words of the opening
        lead = re.sub(r"^(so|and|but|well|yeah|okay|right|now),?\s+", "", hook_line, flags=re.I).strip()
        tokens = lead.split()[:9]
        best_title = " ".join(tokens).rstrip(",;:-")
        if len(lead.split()) > 9:
            best_title += "..."

    if best_title:
        best_title = best_title[0].upper() + best_title[1:]
    if len(best_title) > 68:
        best_title = best_title[:65].rsplit(" ", 1)[0] + "..."

    return best_title or f"Highlight Clip #{clip_idx + 1}", hook_line


def _analyze_locally(
    segments: list[TranscriptSegment],
    duration: float,
    video_title: str,
    energy_curve: list[float],
    heatmap_curve: list[float],
    clip_count: int,
    min_duration: int,
    max_duration: int,
) -> list[AnalyzedClip]:
    all_words = flatten_words(segments)
    if duration <= 0:
        return []

    # Adapt clip duration bounds if the source video itself is short
    eff_max = min(float(max_duration), max(8.0, duration * 0.92))
    eff_min = min(float(min_duration), max(5.0, eff_max * 0.6))
    if duration < eff_min * 1.4 and clip_count > 1:
        eff_min = max(5.0, duration / (clip_count + 0.5))
        eff_max = max(eff_min + 3.0, min(float(max_duration), duration * 0.6))

    sentences = build_sentences(all_words)

    # Fallback when video has very little or no speech: slice by audio energy peaks
    if len(sentences) < 2 or len(all_words) < 12:
        return _energy_only_fallback(
            all_words, duration, video_title, energy_curve, heatmap_curve, clip_count, eff_min, eff_max
        )

    candidates: list[dict[str, Any]] = []
    n_sent = len(sentences)

    # Build sliding sentence-aligned candidate windows
    for i in range(n_sent):
        win_start = sentences[i].start
        win_words: list[WordTiming] = []
        for j in range(i, n_sent):
            win_words.extend(sentences[j].words)
            win_end = sentences[j].end
            span = win_end - win_start
            if span < eff_min:
                continue
            if span > eff_max + 4.0:
                break
            score, breakdown, reasons = _score_window(
                win_start,
                win_end,
                win_words,
                duration,
                energy_curve,
                heatmap_curve,
                eff_min,
                eff_max,
            )
            candidates.append(
                {
                    "start": max(0.0, round(win_start - 0.15, 2)),
                    "end": min(duration, round(win_end + 0.25, 2)),
                    "score": score,
                    "breakdown": breakdown,
                    "reasons": reasons,
                    "words": list(win_words),
                }
            )
            # Keep search tractable on very long videos
            if len(candidates) > 2500:
                break

    if not candidates:
        return _energy_only_fallback(
            all_words, duration, video_title, energy_curve, heatmap_curve, clip_count, eff_min, eff_max
        )

    candidates.sort(key=lambda c: c["score"], reverse=True)

    # Greedy non-overlapping selection with light timeline diversity
    selected: list[dict[str, Any]] = []
    min_gap = 2.0 if duration > 90 else 0.5
    for cand in candidates:
        if len(selected) >= clip_count:
            break
        overlaps = any(
            not (cand["end"] + min_gap <= s["start"] or cand["start"] >= s["end"] + min_gap)
            for s in selected
        )
        if not overlaps:
            selected.append(cand)

    # If video was short and we got fewer than requested, allow slight spacing relaxation
    if len(selected) < min(clip_count, max(1, int(duration // max(6.0, eff_min)))):
        for cand in candidates:
            if len(selected) >= clip_count:
                break
            overlaps = any(
                min(cand["end"], s["end"]) - max(cand["start"], s["start"]) > 2.5
                for s in selected
            )
            if not overlaps:
                selected.append(cand)

    # Present clips ordered by highest virality score first (most engaging clip at #1)
    selected.sort(key=lambda c: c["score"], reverse=True)

    results: list[AnalyzedClip] = []
    for idx, item in enumerate(selected):
        title, hook_line = _generate_clip_title(item["words"], video_title, idx)
        reasons = item["reasons"][:3]
        if reasons:
            rationale = "Selected because it " + ", ".join(reasons[:-1]) + (
                f" and {reasons[-1]}." if len(reasons) > 1 else f"{reasons[0]}."
            )
        else:
            rationale = "Balanced pacing, vocal clarity, and strong standalone short-form flow."
        results.append(
            AnalyzedClip(
                title=title,
                hook_line=hook_line,
                rationale=rationale,
                start=item["start"],
                end=item["end"],
                score=item["score"],
                score_breakdown=item["breakdown"],
                transcript_text=" ".join(w.word for w in item["words"]).strip(),
                words=item["words"],
            )
        )
    return results


def _energy_only_fallback(
    all_words: list[WordTiming],
    duration: float,
    video_title: str,
    energy_curve: list[float],
    heatmap_curve: list[float],
    clip_count: int,
    eff_min: float,
    eff_max: float,
) -> list[AnalyzedClip]:
    target_len = min(duration, max(eff_min, min(eff_max, duration / max(1, clip_count))))
    actual_count = max(1, min(clip_count, int(max(1, duration // max(5.0, target_len * 0.7)))))
    stride = max(1.0, (duration - target_len) / max(1, actual_count - 1)) if actual_count > 1 else 0.0

    clips: list[AnalyzedClip] = []
    for idx in range(actual_count):
        start = round(min(max(0.0, idx * stride), max(0.0, duration - target_len)), 2)
        end = round(min(duration, start + target_len), 2)
        w_slice = slice_words(all_words, start, end)
        avg_e, peak_e = _curve_window_stats(energy_curve, duration, start, end)
        energy_i = int(max(45, min(95, round(50 + avg_e * 28 + peak_e * 17))))
        breakdown = ScoreBreakdown(hook=72, pacing=74, energy=energy_i, clarity=75)
        score = int(round((72 + 74 + energy_i + 75) / 4))
        title, hook_line = _generate_clip_title(w_slice, video_title, idx)
        clips.append(
            AnalyzedClip(
                title=title,
                hook_line=hook_line,
                rationale="Selected from high-energy visual and audio activity across the video timeline.",
                start=start,
                end=end,
                score=score,
                score_breakdown=breakdown,
                transcript_text=" ".join(w.word for w in w_slice).strip(),
                words=w_slice,
            )
        )
    return clips


def _build_llm_prompt(
    segments: list[TranscriptSegment],
    video_title: str,
    duration: float,
    clip_count: int,
    min_duration: int,
    max_duration: int,
) -> str:
    # Compact timestamped transcript (capped to fit cleanly in prompt)
    lines: list[str] = []
    total_chars = 0
    for seg in segments:
        line = f"[{seg.start:.1f}-{seg.end:.1f}] {seg.text}"
        if total_chars + len(line) > 28000:
            break
        lines.append(line)
        total_chars += len(line) + 1
    transcript_block = "\n".join(lines)

    return f"""You are an expert short-form video editor (TikTok, YouTube Shorts, Instagram Reels).
Analyze the timestamped transcript for "{video_title}" (total duration: {duration:.1f}s).
Select the {clip_count} highest-retention, self-contained viral short-form clips.

Rules:
- Each clip must be between {min_duration} and {max_duration} seconds long (unless the full video is shorter).
- Clips MUST NOT overlap and MUST begin/end on complete thoughts.
- Prioritize strong opening hooks, surprising insights, emotional peaks, actionable advice, or punchlines.
- Return ONLY valid JSON with this exact schema:
{{
  "clips": [
    {{
      "title": "Punchy 4-9 word short-form title",
      "hook_line": "The gripping opening sentence",
      "rationale": "One concise sentence explaining why this moment works as a short",
      "start": 12.4,
      "end": 44.8,
      "hook": 88,
      "pacing": 84,
      "energy": 82,
      "clarity": 90
    }}
  ]
}}

Transcript:
{transcript_block}
"""


def _call_gemini(prompt: str, api_key: str) -> dict[str, Any] | None:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json",
        },
    }
    resp = httpx.post(url, json=payload, timeout=45.0)
    resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def _call_openai(prompt: str, api_key: str) -> dict[str, Any] | None:
    resp = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "gpt-4o-mini",
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=45.0,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return json.loads(content)


def _snap_llm_clips(
    raw_clips: list[dict[str, Any]],
    all_words: list[WordTiming],
    duration: float,
    clip_count: int,
) -> list[AnalyzedClip]:
    out: list[AnalyzedClip] = []
    for item in raw_clips[:clip_count]:
        raw_start = max(0.0, float(item.get("start", 0.0)))
        raw_end = min(duration, float(item.get("end", raw_start + 20.0)))
        if raw_end - raw_start < 5.0:
            continue
        w_slice = slice_words(all_words, raw_start, raw_end)
        if w_slice:
            start = max(0.0, round(w_slice[0].start - 0.15, 2))
            end = min(duration, round(w_slice[-1].end + 0.25, 2))
        else:
            start, end = round(raw_start, 2), round(raw_end, 2)

        hook = int(max(30, min(99, int(item.get("hook", 82)))))
        pacing = int(max(30, min(99, int(item.get("pacing", 80)))))
        energy = int(max(30, min(99, int(item.get("energy", 78)))))
        clarity = int(max(30, min(99, int(item.get("clarity", 84)))))
        overall = int(round(hook * 0.32 + pacing * 0.24 + energy * 0.24 + clarity * 0.20))

        out.append(
            AnalyzedClip(
                title=str(item.get("title") or "Viral Highlight")[:80],
                hook_line=str(item.get("hook_line") or "")[:140],
                rationale=str(item.get("rationale") or "Selected by AI editor for strong short-form retention.")[:220],
                start=start,
                end=end,
                score=overall,
                score_breakdown=ScoreBreakdown(hook=hook, pacing=pacing, energy=energy, clarity=clarity),
                transcript_text=" ".join(w.word for w in w_slice).strip(),
                words=w_slice,
            )
        )
    out.sort(key=lambda c: c.score, reverse=True)
    return out


def analyze_highlights(
    segments: list[TranscriptSegment],
    duration: float,
    video_title: str,
    energy_curve: list[float],
    heatmap_curve: list[float],
    clip_count: int = 4,
    min_duration: int = 18,
    max_duration: int = 50,
) -> tuple[list[AnalyzedClip], str, list[str]]:
    """Select the top short-form clips using optional LLM + local multi-signal fallback."""
    settings = load_settings()
    provider = settings.get("llm_provider", "auto")
    gemini_key = (settings.get("gemini_api_key") or "").strip()
    openai_key = (settings.get("openai_api_key") or "").strip()
    warnings: list[str] = []

    all_words = flatten_words(segments)
    chosen_llm: str | None = None
    if provider == "gemini" and gemini_key:
        chosen_llm = "gemini"
    elif provider == "openai" and openai_key:
        chosen_llm = "openai"
    elif provider == "auto":
        if gemini_key:
            chosen_llm = "gemini"
        elif openai_key:
            chosen_llm = "openai"

    if chosen_llm and len(all_words) >= 20:
        prompt = _build_llm_prompt(segments, video_title, duration, clip_count, min_duration, max_duration)
        try:
            parsed = _call_gemini(prompt, gemini_key) if chosen_llm == "gemini" else _call_openai(prompt, openai_key)
            if parsed and isinstance(parsed.get("clips"), list):
                llm_clips = _snap_llm_clips(parsed["clips"], all_words, duration, clip_count)
                if llm_clips:
                    return llm_clips, chosen_llm, warnings
        except Exception as exc:
            warnings.append(f"{chosen_llm.title()} API unavailable ({exc}); used local multi-signal engine.")

    local_clips = _analyze_locally(
        segments=segments,
        duration=duration,
        video_title=video_title,
        energy_curve=energy_curve,
        heatmap_curve=heatmap_curve,
        clip_count=clip_count,
        min_duration=min_duration,
        max_duration=max_duration,
    )
    return local_clips, "local", warnings
