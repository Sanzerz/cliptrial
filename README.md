# ClipTrial — 9:16 Short-Form YouTube Clip Studio

ClipTrial is a full-stack web application that downloads linked YouTube videos internally, transcribes speech with word-level timestamps (`faster-whisper`), scores high-retention moments, reframes horizontal video into 9:16 vertical short-form clips (`OpenCV` + `FFmpeg`), burns in animated word-highlighted subtitles, and **automatically deletes downloaded source videos and temporary audio as soon as clips are rendered** to save disk space.

## Features

- **Internal YouTube Download (`yt-dlp` + `yt-dlp-ejs`)**: Paste any YouTube link for instant metadata verification, Most-Replayed heatmap inspection, and automatic internal MP4 download (plus a Local Video Upload tab for direct file processing).
- **Automatic Disk Space Cleanup**:
  - Extracted PCM audio (`audio.wav`) is deleted immediately after transcription completes.
  - Full downloaded/uploaded source videos (`source.*`) and temporary download fragments are deleted automatically as soon as vertical clips finish rendering (or if a job fails), keeping only the compact rendered short-form clips.
  - Optional `CLIPTRIAL_CLIP_TTL_HOURS` environment variable automatically prunes old rendered clip folders (defaults to `24` hours in Docker).
- **Word-Level Speech Transcription (`faster-whisper`)**: Local CPU-friendly transcription (`int8`) with accurate word timings and per-second RMS vocal energy curves.
- **Multi-Signal Highlight Analysis + Optional LLM Upgrade**:
  - Works **100% locally with zero API keys** by scoring sentence-aligned windows across **Hook**, **Pacing**, **Vocal Energy / YouTube Heatmap**, and **Clarity**.
  - Optionally plug in a **Google Gemini** or **OpenAI** API key in Settings for LLM-powered viral moment curation and title copywriting.
- **9:16 Vertical Reframing & Burned-In Dynamic Subtitles**:
  - **Smart Face/Subject Track**, **Center Crop**, and **Blur-Fit Full Frame**.
  - Word-by-word active highlighting in **Kinetic Pop**, **Editorial Pill**, and **Cinema Minimal** styles + downloadable `.srt` files.

---

## Running Locally (All-in-One)

### Prerequisites
- Python 3.10+
- Node.js 18+ (used by `yt-dlp` for YouTube JS challenge solving)
- `ffmpeg` and `ffprobe` on `PATH`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Open `http://localhost:8000` in your browser.

---

## Deploying with Vercel

Because `ffmpeg`, `yt-dlp`, `OpenCV`, and `faster-whisper` exceed Vercel Serverless Function bundle/timeout/4.5 MB payload limits, ClipTrial is pre-configured for the standard **Vercel Frontend + Docker Video Worker** setup from this single repository:

### 1. Deploy the Video-Processing Worker (`Dockerfile`)
Deploy this repo's [`Dockerfile`](./Dockerfile) to any container host (Railway, Render using [`render.yaml`](./render.yaml), Fly.io, or Google Cloud Run):
- Set optional env vars:
  - `CLIPTRIAL_ALLOWED_ORIGINS` = `https://your-site.vercel.app` (or `*`)
  - `CLIPTRIAL_CLIP_TTL_HOURS` = `24` (auto-deletes rendered clips after 24h; source videos are always deleted immediately after rendering)
  - Optional: `GEMINI_API_KEY` or `OPENAI_API_KEY`
- Copy your worker's public HTTPS URL (e.g., `https://cliptrial-worker.onrender.com`).

### 2. Deploy the Frontend on Vercel
Import `Sanzerz/cliptrial` directly into [Vercel](https://vercel.com):
- [`vercel.json`](./vercel.json) and [`.vercelignore`](./.vercelignore) automatically serve the `frontend/` studio UI on Vercel's CDN alongside [`api/config.js`](./api/config.js).
- In **Vercel Project Settings → Environment Variables**, add:
  - `CLIPTRIAL_BACKEND_URL` = `https://your-worker-url` (no trailing slash)
- Redeploy — the Vercel site automatically connects to your worker for YouTube downloading, transcription, SSE progress streaming, 9:16 video playback, and direct MP4/SRT downloads.
- You can also switch or test a backend URL directly from the **Settings** modal in the UI.

---

## Optional Resources

| Resource | Required? | When to use |
| --- | --- | --- |
| **Video Worker Host (Docker)** | Required for Vercel | Runs `ffmpeg`, `yt-dlp`, and `faster-whisper` behind your Vercel site (included `Dockerfile` & `render.yaml`). Not needed when running locally via `python run.py`. |
| **YouTube `cookies.txt`** | Optional | Usually not needed on home connections. Upload Netscape-format cookies in **Settings** if running on a cloud server where YouTube returns HTTP 403 or for age-restricted videos. |
| **Gemini or OpenAI API Key** | Optional | Enables semantic LLM highlight selection & viral title generation (`gemini-2.5-flash` or `gpt-4o-mini`). Configure in **Settings** or set `GEMINI_API_KEY` / `OPENAI_API_KEY`. |
