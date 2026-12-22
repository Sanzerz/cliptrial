FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CLIPTRIAL_HOST=0.0.0.0 \
    CLIPTRIAL_PORT=8000 \
    CLIPTRIAL_CLIP_TTL_HOURS=24 \
    CLIPTRIAL_ALLOWED_ORIGINS=*

# Install ffmpeg, Node.js (for yt-dlp JS challenge solving), and subtitle fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    nodejs \
    fonts-dejavu-core \
    fonts-liberation \
    fonts-noto-core \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY run.py ./

EXPOSE 8000

CMD ["python", "run.py"]
