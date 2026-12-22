/**
 * Off-main-thread chunk WebP/PNG encoder & optional alpha-emptiness check.
 * Uses a reusable Blob-URL Web Worker + OffscreenCanvas + transferable ImageBitmap
 * so main-thread save slices skip both getImageData() stalls and canvas.toBlob() encoding.
 * Falls back cleanly to main-thread encoding when Worker/OffscreenCanvas are unavailable.
 */

let _worker = null;
let _workerFailed = false;
let _nextId = 1;
const _pending = new Map();

const WORKER_SOURCE = `
let off = null;
let ctx = null;

function isOffscreenEmpty(w, h) {
  const img = ctx.getImageData(0, 0, w, h);
  const u32 = new Uint32Array(img.data.buffer);
  const len = u32.length;
  const len8 = len & ~7;
  let i = 0;
  while (i < len8) {
    if (
      (u32[i] & 0xFF000000) !== 0 ||
      (u32[i + 1] & 0xFF000000) !== 0 ||
      (u32[i + 2] & 0xFF000000) !== 0 ||
      (u32[i + 3] & 0xFF000000) !== 0 ||
      (u32[i + 4] & 0xFF000000) !== 0 ||
      (u32[i + 5] & 0xFF000000) !== 0 ||
      (u32[i + 6] & 0xFF000000) !== 0 ||
      (u32[i + 7] & 0xFF000000) !== 0
    ) {
      return false;
    }
    i += 8;
  }
  while (i < len) {
    if ((u32[i] & 0xFF000000) !== 0) return false;
    i++;
  }
  return true;
}

self.onmessage = async (ev) => {
  const { id, bitmap, type, quality, checkEmpty } = ev.data || {};
  try {
    if (!bitmap) {
      self.postMessage({ id, empty: true, blob: null });
      return;
    }
    const w = bitmap.width | 0;
    const h = bitmap.height | 0;
    if (w <= 0 || h <= 0) {
      bitmap.close?.();
      self.postMessage({ id, empty: true, blob: null });
      return;
    }
    if (!off || off.width !== w || off.height !== h) {
      off = new OffscreenCanvas(w, h);
      ctx = off.getContext('2d', { alpha: true, willReadFrequently: !!checkEmpty });
    }
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close?.();

    if (checkEmpty && isOffscreenEmpty(w, h)) {
      self.postMessage({ id, empty: true, blob: null });
      return;
    }

    const blob = await off.convertToBlob({ type: type || 'image/webp', quality: quality ?? 0.95 });
    self.postMessage({ id, empty: false, blob });
  } catch (err) {
    try { bitmap?.close?.(); } catch (_) {}
    self.postMessage({ id, error: String(err && err.message || err || 'encode_failed') });
  }
};
`;

function _canUseWorker() {
  if (_workerFailed) return false;
  return (
    typeof Worker !== 'undefined' &&
    typeof OffscreenCanvas !== 'undefined' &&
    typeof createImageBitmap === 'function' &&
    typeof Blob !== 'undefined' &&
    typeof URL !== 'undefined' &&
    typeof URL.createObjectURL === 'function'
  );
}

function _ensureWorker() {
  if (_worker) return _worker;
  if (!_canUseWorker()) return null;
  try {
    const blob = new Blob([WORKER_SOURCE], { type: 'application/javascript' });
    const url = URL.createObjectURL(blob);
    const w = new Worker(url);
    URL.revokeObjectURL(url);
    w.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      const entry = _pending.get(msg.id);
      if (!entry) return;
      _pending.delete(msg.id);
      if (msg.error) {
        entry.resolve(null);
      } else {
        entry.resolve({ empty: !!msg.empty, blob: msg.blob || null });
      }
    };
    w.onerror = () => {
      _workerFailed = true;
      _worker = null;
      _pending.forEach((entry) => entry.resolve(null));
      _pending.clear();
    };
    _worker = w;
    return w;
  } catch (_) {
    _workerFailed = true;
    return null;
  }
}

/**
 * Transfers a GPU-accelerated ImageBitmap copy of `canvas` to the encode Worker.
 * Resolves to `{ empty: boolean, blob: Blob | null }`, or `null` if unavailable/failed
 * (caller falls back to main-thread encoding).
 */
export async function encodeCanvasInWorker(canvas, options = {}) {
  const w = _ensureWorker();
  if (!w || !canvas || canvas.width <= 0 || canvas.height <= 0) return null;
  let bitmap = null;
  try {
    bitmap = await createImageBitmap(canvas);
  } catch (_) {
    return null;
  }
  const id = _nextId++;
  return new Promise((resolve) => {
    _pending.set(id, { resolve });
    try {
      w.postMessage(
        {
          id,
          bitmap,
          type: options.type || 'image/webp',
          quality: options.quality ?? 0.95,
          checkEmpty: !!options.checkEmpty
        },
        [bitmap]
      );
    } catch (_) {
      _pending.delete(id);
      try { bitmap.close?.(); } catch (__) {}
      resolve(null);
    }
  });
}

export function disposeSaveEncodeWorker() {
  if (_worker) {
    try { _worker.terminate(); } catch (_) {}
    _worker = null;
  }
  _pending.forEach((entry) => entry.resolve(null));
  _pending.clear();
}
