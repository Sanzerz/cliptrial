/* ClipTrial Studio Frontend Logic — Works Locally & on Vercel */

const STORAGE_API_KEY = 'cliptrial_api_base';

const state = {
  apiBase: '',
  runtimeMode: 'fullstack', // 'fullstack' | 'vercel'
  backendReady: false,
  sourceMode: 'youtube', // 'youtube' | 'upload'
  selectedFile: null,
  jobs: [],
  currentJob: null,
  selectedClipId: null,
  eventSource: null,
  pollTimer: null,
  inspectTimer: null,
  settings: null,
};

const el = (id) => document.getElementById(id);

const views = {
  ingest: el('ingest-view'),
  progress: el('progress-view'),
  studio: el('studio-view'),
};

function normalizeBase(url) {
  return String(url || '').trim().replace(/\/+$/, '');
}

function apiUrl(path) {
  if (!path) return '';
  if (/^https?:\/\//i.test(path)) return path;
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  return state.apiBase ? `${state.apiBase}${normalizedPath}` : normalizedPath;
}

function mediaUrl(path) {
  return apiUrl(path);
}

function fmtTime(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(s / 60);
  const secs = Math.floor(s % 60);
  const tenths = Math.floor((s - Math.floor(s)) * 10);
  if (mins >= 60) {
    const hrs = Math.floor(mins / 60);
    const remM = mins % 60;
    return `${hrs}:${String(remM).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${tenths}`;
}

function fmtDurationShort(seconds) {
  const s = Math.round(Number(seconds) || 0);
  const m = Math.floor(s / 60);
  const r = s % 60;
  return m > 0 ? `${m}m ${r}s` : `${r}s`;
}

function fmtBytes(bytes) {
  if (!bytes) return '';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function showView(name) {
  Object.entries(views).forEach(([k, node]) => {
    node.classList.toggle('hidden', k !== name);
  });
  el('nav-new-video-btn').classList.toggle('hidden', name === 'ingest');
}

function stopLiveTracking() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function showFormError(msg) {
  const box = el('form-error-banner');
  if (!msg) {
    box.classList.add('hidden');
    box.textContent = '';
    return;
  }
  box.textContent = msg;
  box.classList.remove('hidden');
}

/* ---------- Runtime Config & Backend Connection (Local + Vercel) ---------- */

async function resolveRuntimeConfig() {
  let envBase = '';
  try {
    const res = await fetch('/api/config', { cache: 'no-store' });
    if (res.ok) {
      const cfg = await res.json();
      envBase = normalizeBase(cfg.apiBase);
      state.runtimeMode = cfg.mode || 'fullstack';
    }
  } catch {
    // Fallback to same-origin
  }

  const savedOverride = normalizeBase(localStorage.getItem(STORAGE_API_KEY) || '');
  state.apiBase = savedOverride || envBase;
  el('set-api-base').value = state.apiBase;

  await checkBackendHealth();
}

async function checkBackendHealth() {
  const banner = el('worker-setup-banner');
  const pill = el('backend-status-pill');

  if (state.runtimeMode === 'vercel' && !state.apiBase) {
    state.backendReady = false;
    banner.classList.remove('hidden');
    pill.textContent = 'Not connected';
    pill.classList.remove('active');
    return false;
  }

  try {
    const res = await fetch(apiUrl('/api/health'), { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data && data.status === 'ok') {
      state.backendReady = true;
      banner.classList.add('hidden');
      pill.textContent = state.apiBase ? 'Connected' : 'Local Server';
      pill.classList.add('active');
      return true;
    }
  } catch {
    // Backend unreachable
  }

  state.backendReady = false;
  if (state.runtimeMode === 'vercel' || state.apiBase) {
    banner.classList.remove('hidden');
  }
  pill.textContent = 'Unreachable';
  pill.classList.remove('active');
  return false;
}

/* ---------- Settings ---------- */

async function loadSettings() {
  el('set-api-base').value = state.apiBase;
  if (!state.backendReady && state.runtimeMode === 'vercel' && !state.apiBase) return;
  try {
    const res = await fetch(apiUrl('/api/settings'));
    if (!res.ok) return;
    const s = await res.json();
    state.settings = s;
    renderSettingsUI(s);
  } catch (err) {
    console.error('Failed to load settings', err);
  }
}

function renderSettingsUI(s) {
  el('set-llm-provider').value = s.llm_provider || 'auto';
  el('set-whisper-model').value = s.default_whisper_model || 'base';
  el('set-resolution').value = s.render_resolution || '720p';

  const gPill = el('gemini-key-pill');
  gPill.textContent = s.has_gemini_key ? 'Configured' : 'Not set';
  gPill.classList.toggle('active', !!s.has_gemini_key);

  const oPill = el('openai-key-pill');
  oPill.textContent = s.has_openai_key ? 'Configured' : 'Not set';
  oPill.classList.toggle('active', !!s.has_openai_key);

  const cPill = el('cookies-status-pill');
  cPill.textContent = s.has_cookies ? 'Uploaded' : 'Not uploaded';
  cPill.classList.toggle('active', !!s.has_cookies);
  el('remove-cookies-btn').classList.toggle('hidden', !s.has_cookies);

  let engineLabel = 'Engine: Local Multi-Signal';
  if (s.llm_provider === 'gemini' && s.has_gemini_key) engineLabel = 'Engine: Gemini 2.5 Flash';
  else if (s.llm_provider === 'openai' && s.has_openai_key) engineLabel = 'Engine: OpenAI GPT-4o Mini';
  else if (s.llm_provider === 'auto') {
    if (s.has_gemini_key) engineLabel = 'Engine: Gemini 2.5 Flash';
    else if (s.has_openai_key) engineLabel = 'Engine: OpenAI GPT-4o Mini';
  }
  el('engine-status-badge').textContent = engineLabel;
}

/* ---------- Jobs List ---------- */

async function loadJobs() {
  if (!state.backendReady && state.runtimeMode === 'vercel' && !state.apiBase) return;
  try {
    const res = await fetch(apiUrl('/api/jobs'));
    if (!res.ok) return;
    state.jobs = await res.json();
    el('projects-count-chip').textContent = String(state.jobs.length);
    renderRecentProjects();
    renderModalProjects();
  } catch (err) {
    console.error('Failed to load jobs', err);
  }
}

function renderRecentProjects() {
  const section = el('recent-projects-section');
  const grid = el('recent-projects-grid');
  if (!state.jobs.length) {
    section.classList.add('hidden');
    return;
  }
  section.classList.remove('hidden');
  grid.innerHTML = '';

  state.jobs.slice(0, 6).forEach((job) => {
    grid.appendChild(buildProjectCard(job));
  });
}

function renderModalProjects() {
  const list = el('modal-projects-list');
  if (!state.jobs.length) {
    list.innerHTML = '<div class="empty-state">No analyzed videos yet. Paste a YouTube link to create your first clips.</div>';
    return;
  }
  list.innerHTML = '';
  state.jobs.forEach((job) => {
    const card = buildProjectCard(job);
    card.addEventListener('click', () => closeModal('projects-modal'));
    list.appendChild(card);
  });
}

function buildProjectCard(job) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'recent-card';

  const readyCount = (job.clips || []).filter((c) => c.status === 'ready').length;
  const dotClass = job.status === 'completed' ? 'completed' : job.status === 'failed' ? 'failed' : 'active';
  const statusText =
    job.status === 'completed'
      ? `${readyCount} clip${readyCount === 1 ? '' : 's'} ready`
      : job.status === 'failed'
      ? 'Failed'
      : `${job.progress}% · ${job.status}`;

  const thumbSrc = job.thumbnail_url ? mediaUrl(job.thumbnail_url) : '';
  const thumb = thumbSrc
    ? `<img class="recent-thumb" src="${escapeHtml(thumbSrc)}" alt="" />`
    : `<div class="recent-thumb"></div>`;

  btn.innerHTML = `
    ${thumb}
    <div class="recent-info">
      <div class="recent-title">${escapeHtml(job.title || 'Untitled Video')}</div>
      <div class="recent-meta">
        <span class="status-dot ${dotClass}"></span>
        <span>${escapeHtml(statusText)}</span>
        ${job.duration ? `<span class="mono">${fmtDurationShort(job.duration)}</span>` : ''}
      </div>
    </div>
  `;
  btn.addEventListener('click', () => openJob(job.id));
  return btn;
}

/* ---------- YouTube Inspection ---------- */

function scheduleYoutubeInspect(rawUrl) {
  clearTimeout(state.inspectTimer);
  const preview = el('yt-preview-card');
  const trimmed = rawUrl.trim();
  if (!trimmed || trimmed.length < 11) {
    preview.classList.add('hidden');
    return;
  }
  if (!/(youtube\.com|youtu\.be)/i.test(trimmed)) {
    preview.classList.add('hidden');
    return;
  }
  if (!state.backendReady && state.runtimeMode === 'vercel' && !state.apiBase) {
    return;
  }
  state.inspectTimer = setTimeout(async () => {
    try {
      const res = await fetch(apiUrl(`/api/inspect?url=${encodeURIComponent(trimmed)}`));
      if (!res.ok) {
        preview.classList.add('hidden');
        return;
      }
      const meta = await res.json();
      el('yt-preview-thumb').src = meta.thumbnail || '';
      el('yt-preview-title').textContent = meta.title || 'YouTube Video';
      el('yt-preview-channel').textContent = meta.channel || 'YouTube';
      el('yt-preview-duration').textContent = fmtDurationShort(meta.duration || 0);
      preview.classList.remove('hidden');
      showFormError('');
    } catch {
      preview.classList.add('hidden');
    }
  }, 500);
}

/* ---------- Job Opening & Live Pipeline Tracking ---------- */

async function openJob(jobId) {
  stopLiveTracking();
  try {
    const res = await fetch(apiUrl(`/api/jobs/${jobId}`));
    if (!res.ok) return;
    const job = await res.json();
    handleJobUpdate(job);
    if (job.status !== 'completed' && job.status !== 'failed') {
      startLiveTracking(jobId);
    }
  } catch (err) {
    console.error('Failed to open job', err);
  }
}

function startLiveTracking(jobId) {
  stopLiveTracking();
  const poll = () => {
    if (state.pollTimer) return;
    state.pollTimer = setInterval(async () => {
      try {
        const res = await fetch(apiUrl(`/api/jobs/${jobId}`));
        if (!res.ok) return;
        const job = await res.json();
        handleJobUpdate(job);
        if (job.status === 'completed' || job.status === 'failed') {
          stopLiveTracking();
          loadJobs();
        }
      } catch {
        // Retry on next interval
      }
    }, 2000);
  };

  try {
    const es = new EventSource(apiUrl(`/api/jobs/${jobId}/events`));
    state.eventSource = es;
    es.onmessage = (evt) => {
      try {
        const job = JSON.parse(evt.data);
        handleJobUpdate(job);
        if (job.status === 'completed' || job.status === 'failed') {
          stopLiveTracking();
          loadJobs();
        }
      } catch (e) {
        console.error('SSE parse error', e);
      }
    };
    es.onerror = () => poll();
  } catch {
    poll();
  }
}

function handleJobUpdate(job) {
  state.currentJob = job;
  if (job.status === 'completed') {
    showView('studio');
    renderStudio(job);
  } else {
    showView('progress');
    renderProgress(job);
  }
}

function renderProgress(job) {
  el('prog-title').textContent = job.title || 'Analyzing video...';
  const subParts = [];
  if (job.channel) subParts.push(job.channel);
  if (job.duration) subParts.push(fmtDurationShort(job.duration));
  el('prog-sub').textContent = subParts.join(' · ') || (job.source_url || '');

  const thumb = el('prog-thumb');
  if (job.thumbnail_url) {
    thumb.src = mediaUrl(job.thumbnail_url);
    thumb.classList.remove('hidden');
  } else {
    thumb.classList.add('hidden');
  }

  el('prog-step-label').textContent = job.step_label || 'Working...';
  el('prog-pct').textContent = `${job.progress || 0}%`;
  el('prog-fill').style.width = `${Math.max(2, job.progress || 0)}%`;

  const pill = el('prog-status-pill');
  pill.textContent = job.status === 'failed' ? 'FAILED' : 'PROCESSING PIPELINE';
  pill.style.color = job.status === 'failed' ? 'var(--accent-danger)' : 'var(--accent-amber)';

  const order = ['downloading', 'transcribing', 'analyzing', 'rendering'];
  const activeIdx = order.indexOf(job.status);
  document.querySelectorAll('#pipeline-steps .pipe-step').forEach((node) => {
    const step = node.dataset.step;
    const idx = order.indexOf(step);
    node.classList.remove('active', 'done');
    if (job.source_type === 'upload' && step === 'downloading') {
      node.classList.add('done');
      return;
    }
    if (activeIdx >= 0) {
      if (idx < activeIdx) node.classList.add('done');
      else if (idx === activeIdx) node.classList.add('active');
    }
  });

  const errBox = el('prog-error-box');
  if (job.status === 'failed') {
    errBox.classList.remove('hidden');
    el('prog-error-msg').textContent = job.error || 'An unexpected error occurred during processing.';
  } else {
    errBox.classList.add('hidden');
  }
}

/* ---------- Clip Studio View ---------- */

function renderStudio(job) {
  el('studio-video-title').textContent = job.title || 'Untitled Video';
  const metaParts = [];
  if (job.channel) metaParts.push(job.channel);
  if (job.duration) metaParts.push(`Source ${fmtDurationShort(job.duration)}`);
  if (job.width && job.height) metaParts.push(`${job.width}×${job.height}`);
  if (job.transcript_language) metaParts.push(`Lang: ${job.transcript_language.toUpperCase()}`);
  el('studio-video-meta').textContent = metaParts.join(' · ');

  el('studio-cleanup-chip').classList.toggle('hidden', !job.source_cleaned_up);

  const engineNames = {
    local: 'Local Multi-Signal Engine',
    gemini: 'Gemini 2.5 Flash',
    openai: 'OpenAI GPT-4o Mini',
  };
  el('studio-engine-chip').textContent = engineNames[job.analysis_engine] || 'Local Engine';

  const warnBox = el('studio-warnings');
  if (job.warnings && job.warnings.length) {
    warnBox.textContent = job.warnings.join(' ');
    warnBox.classList.remove('hidden');
  } else {
    warnBox.classList.add('hidden');
  }

  const readyClips = (job.clips || []).filter((c) => c.status === 'ready');
  el('rail-clip-count').textContent = String(readyClips.length);

  if (!state.selectedClipId || !job.clips.some((c) => c.id === state.selectedClipId)) {
    state.selectedClipId = (readyClips[0] || job.clips[0] || {}).id || null;
  }

  renderSourceTimeline(job);
  renderClipsRail(job);

  const activeClip = job.clips.find((c) => c.id === state.selectedClipId);
  if (activeClip) {
    loadClipIntoMonitor(activeClip, false);
  }
}

function renderSourceTimeline(job) {
  const barsEl = el('timeline-energy-bars');
  const markersEl = el('timeline-clip-markers');
  barsEl.innerHTML = '';
  markersEl.innerHTML = '';

  const curve = (job.heatmap_curve && job.heatmap_curve.length)
    ? job.heatmap_curve
    : (job.audio_energy_curve || []);

  if (curve.length) {
    const sampleN = Math.min(80, curve.length);
    for (let i = 0; i < sampleN; i++) {
      const idx = Math.floor((i / sampleN) * curve.length);
      const val = Math.max(0.08, curve[idx] || 0.08);
      const bar = document.createElement('div');
      bar.className = 'timeline-bar';
      bar.style.height = `${Math.round(val * 100)}%`;
      barsEl.appendChild(bar);
    }
  }

  const totalDur = Math.max(1, job.duration || 1);
  (job.clips || []).forEach((clip) => {
    const leftPct = Math.max(0, Math.min(98, (clip.start / totalDur) * 100));
    const widthPct = Math.max(2, Math.min(100 - leftPct, ((clip.end - clip.start) / totalDur) * 100));
    const marker = document.createElement('button');
    marker.type = 'button';
    marker.className = `timeline-marker${clip.id === state.selectedClipId ? ' active' : ''}`;
    marker.style.left = `${leftPct}%`;
    marker.style.width = `${widthPct}%`;
    marker.title = `#${clip.index} ${clip.title} (${fmtTime(clip.start)} – ${fmtTime(clip.end)})`;
    marker.innerHTML = `<span class="timeline-marker-label">#${clip.index}</span>`;
    marker.addEventListener('click', () => selectClip(clip.id, true));
    markersEl.appendChild(marker);
  });
}

function renderClipsRail(job) {
  const rail = el('clips-rail-list');
  rail.innerHTML = '';

  const framingLabels = {
    smart_face: 'Smart Face',
    center: 'Center 9:16',
    blur_fit: 'Blur-Fit',
  };
  const styleLabels = {
    kinetic: 'Kinetic Pop',
    editorial: 'Editorial Pill',
    minimal: 'Cinema Minimal',
  };

  (job.clips || []).forEach((clip) => {
    const card = document.createElement('article');
    card.className = `clip-card${clip.id === state.selectedClipId ? ' selected' : ''}`;
    card.dataset.clipId = clip.id;

    const sb = clip.score_breakdown || { hook: 75, pacing: 75, energy: 75, clarity: 75 };
    const dlHref = clip.video_url ? `${mediaUrl(clip.video_url)}&download=1` : '#';
    const thumbSrc = clip.thumbnail_url ? mediaUrl(clip.thumbnail_url) : '';
    const thumbHtml = thumbSrc
      ? `<img src="${escapeHtml(thumbSrc)}" alt="${escapeHtml(clip.title)}" loading="lazy" />`
      : '';

    card.innerHTML = `
      <div class="clip-card-top">
        <div class="clip-thumb-wrap">
          ${thumbHtml}
          <span class="clip-rank">#${clip.index}</span>
        </div>
        <div class="clip-body">
          <div class="clip-title-row">
            <h4 class="clip-title">${escapeHtml(clip.title)}</h4>
            <span class="score-badge">${clip.score}/100</span>
          </div>
          <div class="clip-meta-row">
            <span>${fmtTime(clip.start)} – ${fmtTime(clip.end)}</span>
            <span>·</span>
            <span>${clip.duration.toFixed(1)}s</span>
          </div>
          <p class="clip-rationale">${escapeHtml(clip.rationale || clip.hook_line || '')}</p>
          <div class="score-bars">
            ${miniMetric('Hook', sb.hook)}
            ${miniMetric('Pacing', sb.pacing)}
            ${miniMetric('Energy', sb.energy)}
            ${miniMetric('Clarity', sb.clarity)}
          </div>
        </div>
      </div>
      <div class="clip-card-footer">
        <div class="clip-tags">
          <span class="clip-tag">${framingLabels[clip.framing] || clip.framing}</span>
          <span class="clip-tag">${styleLabels[clip.caption_style] || clip.caption_style}</span>
        </div>
        <div class="clip-quick-actions">
          <button type="button" class="btn btn-ghost btn-sm js-preview-clip">Preview</button>
          ${
            clip.status === 'ready'
              ? `<a class="btn btn-secondary btn-sm" href="${escapeHtml(dlHref)}" download onclick="event.stopPropagation()">Download</a>`
              : `<span class="section-hint">${escapeHtml(clip.status)}</span>`
          }
        </div>
      </div>
    `;

    card.addEventListener('click', () => selectClip(clip.id, true));
    card.querySelector('.js-preview-clip').addEventListener('click', (e) => {
      e.stopPropagation();
      selectClip(clip.id, true);
    });
    rail.appendChild(card);
  });
}

function miniMetric(label, value) {
  const v = Math.max(0, Math.min(100, Number(value) || 0));
  return `
    <div class="metric-mini">
      <div class="metric-mini-top"><span>${label}</span><span class="mono">${v}</span></div>
      <div class="metric-track"><div class="metric-fill" style="width:${v}%"></div></div>
    </div>
  `;
}

function selectClip(clipId, autoplay = false) {
  if (!state.currentJob) return;
  state.selectedClipId = clipId;
  const clip = state.currentJob.clips.find((c) => c.id === clipId);
  if (!clip) return;

  renderSourceTimeline(state.currentJob);
  renderClipsRail(state.currentJob);
  loadClipIntoMonitor(clip, autoplay);
}

function loadClipIntoMonitor(clip, autoplay = false) {
  const video = el('clip-video-player');
  const overlay = el('player-rendering-overlay');
  overlay.classList.toggle('hidden', clip.status !== 'rendering');

  const resolvedVideoUrl = clip.video_url ? mediaUrl(clip.video_url) : '';
  if (resolvedVideoUrl && video.getAttribute('src') !== resolvedVideoUrl) {
    video.src = resolvedVideoUrl;
    video.load();
    if (autoplay) {
      video.play().catch(() => {});
    }
  }

  const mp4Btn = el('download-mp4-btn');
  mp4Btn.href = resolvedVideoUrl ? `${resolvedVideoUrl}&download=1` : '#';
  const srtBtn = el('download-srt-btn');
  srtBtn.href = clip.srt_url ? mediaUrl(clip.srt_url) : '#';

  const sizeStr = clip.file_size_bytes ? ` · ${fmtBytes(clip.file_size_bytes)}` : '';
  el('clip-file-meta').textContent = `9:16 MP4 · ${clip.duration.toFixed(1)}s${sizeStr}`;

  // Populate Fine-Tune Controls
  el('inspector-timecode').textContent = `${fmtTime(clip.start)} — ${fmtTime(clip.end)}`;
  el('trim-title-input').value = clip.title || '';
  el('trim-start-input').value = Number(clip.start).toFixed(1);
  el('trim-end-input').value = Number(clip.end).toFixed(1);
  el('trim-framing-select').value = clip.framing || 'smart_face';
  el('trim-caption-select').value = clip.caption_style || 'kinetic';

  const uploadSourceDeleted =
    state.currentJob &&
    state.currentJob.source_type === 'upload' &&
    state.currentJob.source_cleaned_up;

  ['trim-start-input', 'trim-end-input', 'trim-framing-select', 'trim-caption-select'].forEach((id) => {
    el(id).disabled = !!uploadSourceDeleted;
  });
  document.querySelectorAll('.nudge-btn').forEach((b) => {
    b.disabled = !!uploadSourceDeleted;
  });
  el('rerender-clip-btn').textContent = uploadSourceDeleted ? 'Save Title' : 'Apply & Re-render Clip';
  el('rerender-status').textContent = uploadSourceDeleted
    ? 'Source video auto-deleted to save space.'
    : '';
  el('rerender-status').style.color = 'var(--text-muted)';

  renderTranscriptWords(clip);
}

function renderTranscriptWords(clip) {
  const container = el('clip-transcript-words');
  container.innerHTML = '';
  const words = clip.words || [];
  if (!words.length) {
    container.innerHTML = '<span class="section-hint">No spoken words detected in this clip segment.</span>';
    return;
  }
  words.forEach((w) => {
    const relStart = Math.max(0, w.start - clip.start);
    const relEnd = Math.max(relStart + 0.05, w.end - clip.start);
    const span = document.createElement('span');
    span.className = 't-word';
    span.textContent = w.word;
    span.dataset.start = String(relStart);
    span.dataset.end = String(relEnd);
    span.addEventListener('click', () => {
      const video = el('clip-video-player');
      video.currentTime = relStart;
      video.play().catch(() => {});
    });
    container.appendChild(span);
  });
}

function syncTranscriptHighlight() {
  const video = el('clip-video-player');
  const t = video.currentTime;
  const nodes = el('clip-transcript-words').querySelectorAll('.t-word');
  nodes.forEach((node) => {
    const s = parseFloat(node.dataset.start);
    const e = parseFloat(node.dataset.end);
    const isActive = t >= s && t <= e + 0.08;
    const isSpoken = t > e + 0.08;
    node.classList.toggle('active', isActive);
    node.classList.toggle('spoken', isSpoken);
  });
}

/* ---------- Actions ---------- */

async function submitCreateJob(e) {
  e.preventDefault();
  showFormError('');

  if (state.runtimeMode === 'vercel' && !state.apiBase) {
    showFormError('Please connect your video-processing backend URL in Settings first.');
    openModal('settings-modal');
    return;
  }

  const clipCount = parseInt(el('cfg-clip-count').value, 10) || 4;
  const [minDur, maxDur] = el('cfg-length').value.split('-').map((n) => parseInt(n, 10));
  const framing = el('cfg-framing').value;
  const captionStyle = el('cfg-caption-style').value;
  const whisperModel = (state.settings && state.settings.default_whisper_model) || 'base';

  if (state.sourceMode === 'youtube') {
    const url = el('youtube-url-input').value.trim();
    if (!url) {
      showFormError('Please paste a YouTube video link first.');
      el('youtube-url-input').focus();
      return;
    }
    const btn = el('generate-clips-btn');
    btn.disabled = true;
    btn.textContent = 'Starting...';
    try {
      const res = await fetch(apiUrl('/api/jobs'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          youtube_url: url,
          clip_count: clipCount,
          min_duration: minDur,
          max_duration: maxDur,
          framing,
          caption_style: captionStyle,
          whisper_model: whisperModel,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        showFormError(data.detail || 'Could not start YouTube processing.');
        return;
      }
      handleJobUpdate(data);
      startLiveTracking(data.id);
      loadJobs();
    } catch (err) {
      showFormError(`Could not reach video backend: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = 'Analyze & Create Clips';
    }
  } else {
    if (!state.selectedFile) {
      showFormError('Please select a local video file to upload.');
      return;
    }
    const btn = el('upload-generate-btn');
    btn.disabled = true;
    btn.textContent = 'Uploading...';
    try {
      const fd = new FormData();
      fd.append('file', state.selectedFile);
      fd.append('clip_count', String(clipCount));
      fd.append('min_duration', String(minDur));
      fd.append('max_duration', String(maxDur));
      fd.append('framing', framing);
      fd.append('caption_style', captionStyle);
      fd.append('whisper_model', whisperModel);

      const res = await fetch(apiUrl('/api/jobs/upload'), { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) {
        showFormError(data.detail || 'Video upload failed.');
        return;
      }
      handleJobUpdate(data);
      startLiveTracking(data.id);
      loadJobs();
    } catch (err) {
      showFormError(`Upload failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = 'Analyze Uploaded Video';
    }
  }
}

async function handleRerenderClip() {
  if (!state.currentJob || !state.selectedClipId) return;
  const start = parseFloat(el('trim-start-input').value);
  const end = parseFloat(el('trim-end-input').value);
  const framing = el('trim-framing-select').value;
  const captionStyle = el('trim-caption-select').value;
  const title = el('trim-title-input').value.trim();

  if (isNaN(start) || isNaN(end) || end - start < 2.0) {
    el('rerender-status').textContent = 'Clip must be at least 2 seconds long.';
    el('rerender-status').style.color = 'var(--accent-danger)';
    return;
  }

  const btn = el('rerender-clip-btn');
  const overlay = el('player-rendering-overlay');
  btn.disabled = true;
  overlay.classList.remove('hidden');
  el('rerender-status').textContent = 'Updating clip...';
  el('rerender-status').style.color = 'var(--text-secondary)';

  try {
    const res = await fetch(apiUrl(`/api/jobs/${state.currentJob.id}/clips/${state.selectedClipId}/rerender`), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ start, end, framing, caption_style: captionStyle, title }),
    });
    const updated = await res.json();
    if (!res.ok) {
      throw new Error(updated.detail || 'Re-render failed');
    }
    const idx = state.currentJob.clips.findIndex((c) => c.id === updated.id);
    if (idx >= 0) state.currentJob.clips[idx] = updated;
    renderStudio(state.currentJob);
    el('rerender-status').textContent = 'Clip updated!';
    el('rerender-status').style.color = 'var(--accent-emerald)';
  } catch (err) {
    el('rerender-status').textContent = err.message;
    el('rerender-status').style.color = 'var(--accent-danger)';
  } finally {
    btn.disabled = false;
    overlay.classList.add('hidden');
  }
}

async function handleDeleteCurrentJob() {
  if (!state.currentJob) return;
  if (!confirm(`Delete "${state.currentJob.title}" and all its rendered clips?`)) return;
  await fetch(apiUrl(`/api/jobs/${state.currentJob.id}`), { method: 'DELETE' });
  state.currentJob = null;
  state.selectedClipId = null;
  stopLiveTracking();
  await loadJobs();
  showView('ingest');
}

/* ---------- Modals ---------- */

function openModal(id) {
  el(id).classList.remove('hidden');
}

function closeModal(id) {
  el(id).classList.add('hidden');
}

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/* ---------- Source Tab Switching ---------- */

function setSourceMode(mode) {
  state.sourceMode = mode;
  document.querySelectorAll('.source-tab').forEach((t) => {
    const active = t.dataset.source === mode;
    t.classList.toggle('active', active);
    t.setAttribute('aria-selected', String(active));
  });
  el('youtube-input-pane').classList.toggle('hidden', mode !== 'youtube');
  el('upload-input-pane').classList.toggle('hidden', mode !== 'upload');
  showFormError('');
}

/* ---------- Event Wiring ---------- */

function initEvents() {
  // Navigation
  el('brand-home-btn').addEventListener('click', (e) => {
    e.preventDefault();
    stopLiveTracking();
    showView('ingest');
  });
  el('nav-new-video-btn').addEventListener('click', () => {
    stopLiveTracking();
    showView('ingest');
  });
  el('nav-projects-btn').addEventListener('click', () => {
    loadJobs();
    openModal('projects-modal');
  });
  el('nav-settings-btn').addEventListener('click', () => {
    loadSettings();
    el('settings-save-feedback').textContent = '';
    openModal('settings-modal');
  });
  el('banner-open-settings-btn').addEventListener('click', () => {
    el('settings-save-feedback').textContent = '';
    openModal('settings-modal');
    el('set-api-base').focus();
  });

  // Close modals
  document.querySelectorAll('[data-close-modal]').forEach((btn) => {
    btn.addEventListener('click', () => closeModal(btn.dataset.closeModal));
  });
  document.querySelectorAll('.modal-backdrop').forEach((backdrop) => {
    backdrop.addEventListener('click', (e) => {
      if (e.target === backdrop) backdrop.classList.add('hidden');
    });
  });

  // Source mode tabs
  document.querySelectorAll('.source-tab').forEach((tab) => {
    tab.addEventListener('click', () => setSourceMode(tab.dataset.source));
  });

  // Live YouTube URL inspection
  el('youtube-url-input').addEventListener('input', (e) => {
    scheduleYoutubeInspect(e.target.value);
  });

  // Caption style swatch preview
  el('cfg-caption-style').addEventListener('change', (e) => {
    const sample = el('caption-style-sample');
    sample.className = `caption-sample ${e.target.value}`;
  });

  // File dropzone
  const dropzone = el('video-dropzone');
  const fileInput = el('video-file-input');
  dropzone.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    if (fileInput.files && fileInput.files[0]) {
      state.selectedFile = fileInput.files[0];
      el('dropzone-label').textContent = `${state.selectedFile.name} (${fmtBytes(state.selectedFile.size)})`;
      showFormError('');
    }
  });
  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      state.selectedFile = e.dataTransfer.files[0];
      el('dropzone-label').textContent = `${state.selectedFile.name} (${fmtBytes(state.selectedFile.size)})`;
      showFormError('');
    }
  });

  // Form submit
  el('create-job-form').addEventListener('submit', submitCreateJob);

  // Progress error actions
  el('prog-open-settings-btn').addEventListener('click', () => {
    loadSettings();
    openModal('settings-modal');
  });
  el('prog-try-upload-btn').addEventListener('click', () => {
    stopLiveTracking();
    showView('ingest');
    setSourceMode('upload');
  });
  el('prog-back-btn').addEventListener('click', () => {
    stopLiveTracking();
    showView('ingest');
  });

  // Studio actions
  el('clip-video-player').addEventListener('timeupdate', syncTranscriptHighlight);
  el('rerender-clip-btn').addEventListener('click', handleRerenderClip);
  el('studio-delete-job-btn').addEventListener('click', handleDeleteCurrentJob);

  // Trim nudge buttons
  document.querySelectorAll('.nudge-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = el(btn.dataset.target);
      const delta = parseFloat(btn.dataset.delta);
      const cur = parseFloat(target.value) || 0;
      const maxDur = (state.currentJob && state.currentJob.duration) || 9999;
      const next = Math.max(0, Math.min(maxDur, cur + delta));
      target.value = next.toFixed(1);
    });
  });

  // Settings form
  el('settings-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const feedback = el('settings-save-feedback');
    const newBase = normalizeBase(el('set-api-base').value);
    if (newBase) {
      localStorage.setItem(STORAGE_API_KEY, newBase);
    } else {
      localStorage.removeItem(STORAGE_API_KEY);
    }
    state.apiBase = newBase;
    const ok = await checkBackendHealth();
    if (!ok) {
      feedback.textContent = 'Backend URL unreachable';
      feedback.style.color = 'var(--accent-danger)';
      return;
    }

    const payload = {
      llm_provider: el('set-llm-provider').value,
      default_whisper_model: el('set-whisper-model').value,
      render_resolution: el('set-resolution').value,
    };
    const gKey = el('set-gemini-key').value.trim();
    const oKey = el('set-openai-key').value.trim();
    if (gKey) payload.gemini_api_key = gKey;
    if (oKey) payload.openai_api_key = oKey;

    const res = await fetch(apiUrl('/api/settings'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const updated = await res.json();
      state.settings = updated;
      renderSettingsUI(updated);
      el('set-gemini-key').value = '';
      el('set-openai-key').value = '';
      feedback.textContent = 'Saved';
      feedback.style.color = 'var(--accent-emerald)';
      loadJobs();
    }
  });

  // Cookies upload
  el('cookies-file-input').addEventListener('change', async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch(apiUrl('/api/settings/cookies'), { method: 'POST', body: fd });
    if (res.ok) {
      await loadSettings();
      el('settings-save-feedback').textContent = 'Cookies uploaded';
    }
  });

  el('remove-cookies-btn').addEventListener('click', async () => {
    await fetch(apiUrl('/api/settings/cookies'), { method: 'DELETE' });
    el('cookies-file-input').value = '';
    await loadSettings();
    el('settings-save-feedback').textContent = 'Cookies removed';
  });
}

/* ---------- Boot ---------- */
async function boot() {
  initEvents();
  await resolveRuntimeConfig();
  await Promise.all([loadSettings(), loadJobs()]);
}

boot();
