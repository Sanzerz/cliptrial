export default function handler(req, res) {
  const raw = (process.env.CLIPTRIAL_BACKEND_URL || '').trim().replace(/\/+$/, '');
  res.setHeader('Cache-Control', 'no-store');
  res.status(200).json({
    apiBase: raw,
    mode: 'vercel',
  });
}
