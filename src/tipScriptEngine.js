import { hexToRgb, rgbToHsl, hslToRgb, rgbToHex, clamp } from './colorUtils.js';

export const TIP_STUDIO_SLOT_COUNT = 8;

// ============================================================================
// Pure-JS Binary GIF87a/GIF89a Multi-Frame Decoder (with ImageDecoder fast-path)
// ============================================================================
function _lzwDecode(minCodeSize, data, pixelCount) {
  const clearCode = 1 << minCodeSize;
  const endCode = clearCode + 1;
  let codeSize = minCodeSize + 1;
  let codeMask = (1 << codeSize) - 1;
  let nextCode = clearCode + 2;

  const prefix = new Int32Array(4096);
  const suffix = new Uint8Array(4096);
  const stack = new Uint8Array(4096);
  for (let i = 0; i < clearCode; i++) {
    prefix[i] = -1;
    suffix[i] = i;
  }

  const out = new Uint8Array(pixelCount);
  let outPos = 0;
  let bitBuf = 0;
  let bitCount = 0;
  let bytePos = 0;
  let oldCode = -1;
  let firstChar = 0;

  while (outPos < pixelCount) {
    while (bitCount < codeSize && bytePos < data.length) {
      bitBuf |= data[bytePos++] << bitCount;
      bitCount += 8;
    }
    if (bitCount < codeSize) break;
    const code = bitBuf & codeMask;
    bitBuf >>= codeSize;
    bitCount -= codeSize;

    if (code === clearCode) {
      codeSize = minCodeSize + 1;
      codeMask = (1 << codeSize) - 1;
      nextCode = clearCode + 2;
      oldCode = -1;
      continue;
    }
    if (code === endCode) break;

    let stackTop = 0;
    let cur = code;
    if (cur >= nextCode) {
      if (oldCode === -1) break;
      stack[stackTop++] = firstChar;
      cur = oldCode;
    }
    while (cur >= clearCode) {
      if (stackTop >= 4095) break;
      stack[stackTop++] = suffix[cur];
      cur = prefix[cur];
    }
    firstChar = suffix[cur];
    stack[stackTop++] = firstChar;

    while (stackTop > 0 && outPos < pixelCount) {
      out[outPos++] = stack[--stackTop];
    }

    if (oldCode !== -1 && nextCode < 4096) {
      prefix[nextCode] = oldCode;
      suffix[nextCode] = firstChar;
      nextCode++;
      if (nextCode >= (1 << codeSize) && codeSize < 12) {
        codeSize++;
        codeMask = (1 << codeSize) - 1;
      }
    }
    oldCode = code;
  }
  return out;
}

function _decodeGifBinaryFallback(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.length < 14) return null;
  const sig = String.fromCharCode(bytes[0], bytes[1], bytes[2]);
  if (sig !== 'GIF') return null;

  const width = bytes[6] | (bytes[7] << 8);
  const height = bytes[8] | (bytes[9] << 8);
  if (width <= 0 || height <= 0) return null;

  let pos = 10;
  const packed = bytes[pos++];
  const hasGCT = (packed & 0x80) !== 0;
  const gctSize = 1 << ((packed & 0x07) + 1);
  pos += 2; // bgColorIdx, pixelAspectRatio

  let gct = null;
  if (hasGCT) {
    gct = bytes.subarray(pos, pos + gctSize * 3);
    pos += gctSize * 3;
  }

  const readSubBlocks = () => {
    const chunks = [];
    let total = 0;
    while (pos < bytes.length) {
      const sz = bytes[pos++];
      if (sz === 0) break;
      const end = Math.min(bytes.length, pos + sz);
      chunks.push(bytes.subarray(pos, end));
      total += end - pos;
      pos = end;
    }
    const merged = new Uint8Array(total);
    let offset = 0;
    for (let i = 0; i < chunks.length; i++) {
      merged.set(chunks[i], offset);
      offset += chunks[i].length;
    }
    return merged;
  };

  const fullCanvas = document.createElement('canvas');
  fullCanvas.width = width;
  fullCanvas.height = height;
  const fullCtx = fullCanvas.getContext('2d', { willReadFrequently: true });

  const frameCanvas = document.createElement('canvas');
  frameCanvas.width = width;
  frameCanvas.height = height;
  const frameCtx = frameCanvas.getContext('2d', { willReadFrequently: true });

  const frames = [];
  const delaysMs = [];
  let gceDelay = 100;
  let gceDisposal = 0;
  let gceHasTrans = false;
  let gceTransIdx = 0;
  let prevBackup = null;

  while (pos < bytes.length) {
    const block = bytes[pos++];
    if (block === 0x3b) break; // Trailer
    if (block === 0x21) { // Extension
      const label = bytes[pos++];
      if (label === 0xf9) {
        const blkSz = bytes[pos++];
        if (blkSz === 4 && pos + 4 <= bytes.length) {
          const gPacked = bytes[pos];
          gceDisposal = (gPacked >> 2) & 0x07;
          gceHasTrans = (gPacked & 0x01) !== 0;
          const d = bytes[pos + 1] | (bytes[pos + 2] << 8);
          gceDelay = Math.max(20, (d <= 1 ? 10 : d) * 10);
          gceTransIdx = bytes[pos + 3];
        }
        pos += blkSz;
        while (pos < bytes.length && bytes[pos] !== 0) pos += bytes[pos] + 1;
        pos++;
      } else {
        readSubBlocks();
      }
    } else if (block === 0x2c) { // Image Descriptor
      if (pos + 9 > bytes.length) break;
      const ix = bytes[pos] | (bytes[pos + 1] << 8);
      const iy = bytes[pos + 2] | (bytes[pos + 3] << 8);
      const iw = bytes[pos + 4] | (bytes[pos + 5] << 8);
      const ih = bytes[pos + 6] | (bytes[pos + 7] << 8);
      const lPacked = bytes[pos + 8];
      pos += 9;

      const hasLCT = (lPacked & 0x80) !== 0;
      const interlaced = (lPacked & 0x40) !== 0;
      const lctSize = 1 << ((lPacked & 0x07) + 1);
      let palette = gct;
      if (hasLCT) {
        palette = bytes.subarray(pos, pos + lctSize * 3);
        pos += lctSize * 3;
      }

      const minCodeSize = bytes[pos++];
      const lzwBytes = readSubBlocks();
      if (!palette || iw <= 0 || ih <= 0) continue;

      if (gceDisposal === 3) {
        prevBackup = fullCtx.getImageData(0, 0, width, height);
      }

      const indices = _lzwDecode(minCodeSize, lzwBytes, iw * ih);
      const imgData = frameCtx.createImageData(iw, ih);
      const dst = imgData.data;

      const writeRow = (rowDst, rowSrc) => {
        const srcBase = rowSrc * iw;
        const dstBase = rowDst * iw * 4;
        for (let x = 0; x < iw; x++) {
          const ci = indices[srcBase + x];
          const p = dstBase + x * 4;
          if (gceHasTrans && ci === gceTransIdx) {
            dst[p + 3] = 0;
          } else {
            const cOff = ci * 3;
            dst[p] = palette[cOff] || 0;
            dst[p + 1] = palette[cOff + 1] || 0;
            dst[p + 2] = palette[cOff + 2] || 0;
            dst[p + 3] = 255;
          }
        }
      };

      if (!interlaced) {
        for (let y = 0; y < ih; y++) writeRow(y, y);
      } else {
        const starts = [0, 4, 2, 1];
        const steps = [8, 8, 4, 2];
        let srcRow = 0;
        for (let pass = 0; pass < 4; pass++) {
          for (let y = starts[pass]; y < ih; y += steps[pass]) {
            if (srcRow < ih) writeRow(y, srcRow++);
          }
        }
      }

      frameCtx.clearRect(0, 0, iw, ih);
      frameCtx.putImageData(imgData, 0, 0);
      fullCtx.drawImage(frameCanvas, 0, 0, iw, ih, ix, iy, iw, ih);

      const snapshot = document.createElement('canvas');
      snapshot.width = width;
      snapshot.height = height;
      snapshot.getContext('2d').drawImage(fullCanvas, 0, 0);
      frames.push(snapshot);
      delaysMs.push(gceDelay || 100);

      if (gceDisposal === 2) {
        fullCtx.clearRect(ix, iy, iw, ih);
      } else if (gceDisposal === 3 && prevBackup) {
        fullCtx.putImageData(prevBackup, 0, 0);
        prevBackup = null;
      }
      gceDelay = 100;
      gceDisposal = 0;
      gceHasTrans = false;
    } else {
      break;
    }
  }
  return frames.length > 0 ? { frames, delaysMs } : null;
}

export function normalizeCanvasToTipMask(src) {
  if (!src) return null;
  const sw = src.width || src.naturalWidth || src.displayWidth || 0;
  const sh = src.height || src.naturalHeight || src.displayHeight || 0;
  if (sw <= 0 || sh <= 0) return null;

  const size = 128;
  const scale = Math.min(size / sw, size / sh);
  const dw = Math.max(1, Math.round(sw * scale));
  const dh = Math.max(1, Math.round(sh * scale));
  const dx = Math.floor((size - dw) / 2);
  const dy = Math.floor((size - dh) / 2);

  const out = document.createElement('canvas');
  out.width = size;
  out.height = size;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.clearRect(0, 0, size, size);
  ctx.drawImage(src, 0, 0, sw, sh, dx, dy, dw, dh);

  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  let transCount = 0;
  const total = dw * dh;
  for (let y = dy; y < dy + dh; y++) {
    for (let x = dx; x < dx + dw; x++) {
      if (d[(y * size + x) * 4 + 3] < 245) transCount++;
    }
  }
  const hasAlpha = transCount > total * 0.02;
  let darkBg = false;
  if (!hasAlpha) {
    const corner = (px, py) => {
      const i = (clamp(py, 0, size - 1) * size + clamp(px, 0, size - 1)) * 4;
      return 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    };
    const avg = (corner(dx, dy) + corner(dx + dw - 1, dy) + corner(dx, dy + dh - 1) + corner(dx + dw - 1, dy + dh - 1)) * 0.25;
    darkBg = avg < 128;
  }

  for (let i = 0; i < d.length; i += 4) {
    const a = d[i + 3];
    if (a === 0) {
      d[i] = d[i + 1] = d[i + 2] = 0;
      continue;
    }
    if (hasAlpha) {
      d[i] = d[i + 1] = d[i + 2] = 0;
    } else {
      const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      const str = darkBg ? lum : (255 - lum);
      d[i] = d[i + 1] = d[i + 2] = 0;
      d[i + 3] = clamp(Math.round((str * a) / 255), 0, 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  return out;
}

export async function decodeGifOrImageFile(file) {
  if (!file) return null;
  const isGif = file.type === 'image/gif' || /\.gif$/i.test(file.name || '');
  if (isGif) {
    const buf = await file.arrayBuffer();
    if (typeof window.ImageDecoder === 'function') {
      try {
        const decoder = new window.ImageDecoder({ data: buf, type: 'image/gif' });
        await decoder.tracks.ready;
        const track = decoder.tracks.selectedTrack;
        const count = Math.min(64, Math.max(1, track?.frameCount || 1));
        const frames = [];
        const delaysMs = [];
        for (let i = 0; i < count; i++) {
          const res = await decoder.decode({ frameIndex: i });
          const c = normalizeCanvasToTipMask(res.image);
          const durMs = res.image?.duration ? Math.max(20, Math.round(res.image.duration / 1000)) : 80;
          res.image?.close?.();
          if (c) {
            frames.push(c);
            delaysMs.push(durMs);
          }
        }
        decoder.close?.();
        if (frames.length > 0) return { frames, delaysMs, isGif: frames.length > 1 };
      } catch (_) {}
    }
    const parsed = _decodeGifBinaryFallback(buf);
    if (parsed && parsed.frames.length > 0) {
      const normFrames = [];
      const delaysMs = [];
      const cap = Math.min(64, parsed.frames.length);
      for (let i = 0; i < cap; i++) {
        const c = normalizeCanvasToTipMask(parsed.frames[i]);
        if (c) {
          normFrames.push(c);
          delaysMs.push(parsed.delaysMs[i] || 80);
        }
      }
      if (normFrames.length > 0) return { frames: normFrames, delaysMs, isGif: normFrames.length > 1 };
    }
  }

  // Fallback single static image (PNG, JPG, WebP, SVG)
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Image load failed'));
      el.src = url;
    });
    const c = normalizeCanvasToTipMask(img);
    return c ? { frames: [c], delaysMs: [100], isGif: false } : null;
  } finally {
    URL.revokeObjectURL(url);
  }
}

// ============================================================================
// Procedural Noise / Artistic Pattern Brush Mask Generator
// ============================================================================
function _hash2(x, y, seed) {
  let h = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function _valueNoise2D(x, y, seed) {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const fx = x - xi;
  const fy = y - yi;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = _hash2(xi, yi, seed);
  const b = _hash2(xi + 1, yi, seed);
  const c = _hash2(xi, yi + 1, seed);
  const d = _hash2(xi + 1, yi + 1, seed);
  return (a + (b - a) * ux) * (1 - uy) + (c + (d - c) * ux) * uy;
}

export function generateProceduralTipCanvas(cfg = {}) {
  const kind = cfg.kind || 'fbm'; // fbm | grain | cells | halftone | hatch | ripple
  const scale = clamp(Number(cfg.scale ?? 4.5), 1, 24);
  const contrast = clamp(Number(cfg.contrast ?? 1.4), 0.3, 4.0);
  const seed = Math.round(Number(cfg.seed ?? 1337));
  const invert = Boolean(cfg.invert);
  const radialFade = cfg.radialFade !== undefined ? Boolean(cfg.radialFade) : true;

  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  const img = ctx.createImageData(size, size);
  const data = img.data;

  for (let y = 0; y < size; y++) {
    const ny = (y / size) * 2 - 1;
    for (let x = 0; x < size; x++) {
      const nx = (x / size) * 2 - 1;
      const dist = Math.hypot(nx, ny);
      if (radialFade && dist >= 1.0) continue;

      let v = 0;
      if (kind === 'fbm') {
        let amp = 0.5;
        let freq = scale;
        for (let o = 0; o < 4; o++) {
          v += amp * _valueNoise2D((x / size) * freq + 17, (y / size) * freq + 31, seed + o * 79);
          freq *= 2.02;
          amp *= 0.5;
        }
      } else if (kind === 'grain') {
        const base = _valueNoise2D((x / size) * scale, (y / size) * scale, seed);
        const hi = _hash2(x, y, seed + 17);
        v = base * 0.45 + hi * 0.55;
      } else if (kind === 'cells') {
        const gx = (x / size) * scale;
        const gy = (y / size) * scale;
        const ix = Math.floor(gx);
        const iy = Math.floor(gy);
        let minD = 9;
        for (let oy = -1; oy <= 1; oy++) {
          for (let ox = -1; ox <= 1; ox++) {
            const px = ix + ox + _hash2(ix + ox, iy + oy, seed);
            const py = iy + oy + _hash2(ix + ox, iy + oy, seed + 911);
            const dd = Math.hypot(px - gx, py - gy);
            if (dd < minD) minD = dd;
          }
        }
        v = 1.0 - clamp(minD * 1.15, 0, 1);
      } else if (kind === 'halftone') {
        const freq = scale * 2.2;
        const cx = ((x / size) * freq) % 1 - 0.5;
        const cy = ((y / size) * freq) % 1 - 0.5;
        const r = Math.hypot(cx, cy);
        const rad = 0.42 * (1.0 - dist * 0.55);
        v = r <= rad ? 1.0 : Math.max(0, 1 - (r - rad) * 6);
      } else if (kind === 'hatch') {
        const angle = ((seed % 180) * Math.PI) / 180;
        const rx = nx * Math.cos(angle) - ny * Math.sin(angle);
        const ry = nx * Math.sin(angle) + ny * Math.cos(angle);
        const wave1 = Math.abs(Math.sin(rx * scale * 5.2));
        const wave2 = Math.abs(Math.sin(ry * scale * 3.1));
        const n = _valueNoise2D((x / size) * scale, (y / size) * scale, seed);
        v = (wave1 > 0.72 || wave2 > 0.85) ? (0.55 + n * 0.45) : n * 0.25;
      } else if (kind === 'ripple') {
        const wobble = _valueNoise2D((x / size) * 4, (y / size) * 4, seed) * 0.22;
        v = 0.5 + 0.5 * Math.sin((dist + wobble) * scale * Math.PI * 2.2);
      }

      if (invert) v = 1 - v;
      v = clamp((v - 0.5) * contrast + 0.5, 0, 1);
      if (radialFade) {
        const edge = clamp((1.0 - dist) * 4.5, 0, 1);
        v *= edge * edge * (3 - 2 * edge);
      }
      const idx = (y * size + x) * 4;
      data[idx] = 0;
      data[idx + 1] = 0;
      data[idx + 2] = 0;
      data[idx + 3] = clamp(Math.round(v * 255), 0, 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

// ============================================================================
// Scratch Block DSL Definitions, Tweens & Starter Presets
// ============================================================================
let _blockSeq = 1;
export function nextBlockId(prefix = 'blk') {
  return `${prefix}_${Date.now().toString(36)}_${(_blockSeq++).toString(36)}`;
}

export const BLOCK_CATALOG = [
  // Hat / Event Triggers
  { kind: 'hat', type: 'always', label: 'ALWAYS (AUTOBRUSH)', color: '#facc15', desc: 'Runs continuously even when idle (spin/cycle/breath)' },
  { kind: 'hat', type: 'on_draw', label: 'WHILE DRAWING', color: '#eab308', desc: 'Runs continuously while painting strokes' },
  { kind: 'hat', type: 'on_down', label: 'ON POINTER DOWN', color: '#ca8a04', desc: 'Pulses when pen/mouse presses down' },

  // Condition C-Blocks (Nestable!)
  { kind: 'cond', type: 'if_pressure', label: 'IF PRESSURE', color: '#fb923c', cmp: '>', val: 25, ease: 'inOut', tweenSpeed: 'med', elseMode: 'glide' },
  { kind: 'cond', type: 'if_speed', label: 'IF SPEED', color: '#f97316', cmp: '>', val: 20, ease: 'out', tweenSpeed: 'med', elseMode: 'glide' },
  { kind: 'cond', type: 'if_angle_change', label: 'IF TURN ANGLE >', color: '#ea580c', cmp: '>', val: 12, ease: 'out', tweenSpeed: 'fast', elseMode: 'glide' },
  { kind: 'cond', type: 'if_distance', label: 'PULSE DISTANCE', color: '#fdba74', cmp: '>', val: 40, ease: 'inOut', tweenSpeed: 'fast', elseMode: 'glide' },
  { kind: 'cond', type: 'if_random', label: 'RANDOM CHANCE %', color: '#fb7185', cmp: '>', val: 35, ease: 'linear', tweenSpeed: 'fast', elseMode: 'glide' },

  // Shape & Tip Flow Actions
  { kind: 'act', category: 'shape', type: 'switch_tip', label: 'SWITCH TO TIP', color: '#38bdf8', mode: 'set', targetSlot: 1 },
  { kind: 'act', category: 'shape', type: 'next_frame', label: 'NEXT GIF FRAME', color: '#0ea5e9', mode: 'add', val: 1 },
  { kind: 'act', category: 'shape', type: 'rotate', label: 'ROTATE °', color: '#0284c7', mode: 'add', val: 4 },
  { kind: 'act', category: 'shape', type: 'scale', label: 'SCALE %', color: '#22d3ee', mode: 'set', val: 135 },
  { kind: 'act', category: 'shape', type: 'alpha_trim', label: 'ALPHA TRIM/EXPAND', color: '#06b6d4', mode: 'set', val: -25 },
  { kind: 'act', category: 'shape', type: 'noise_blend', label: 'NOISE ERODE %', color: '#0891b2', mode: 'set', val: 30 },
  { kind: 'act', category: 'shape', type: 'pos_jitter', label: 'POS SCATTER %', color: '#67e8f9', mode: 'set', val: 40 },

  // Color & Chroma Actions
  { kind: 'act', category: 'color', type: 'hue', label: 'HUE SHIFT °', color: '#e879f9', mode: 'add', val: 6, val2: 20 },
  { kind: 'act', category: 'color', type: 'chroma', label: 'CHROMA / SAT %', color: '#d946ef', mode: 'set', val: 25, val2: 40 },
  { kind: 'act', category: 'color', type: 'value', label: 'VALUE / LIGHT %', color: '#c084fc', mode: 'rand', val: -15, val2: 10 },

  // Paint Actions
  { kind: 'act', category: 'paint', type: 'opacity', label: 'OPACITY %', color: '#4ade80', mode: 'set', val: 65, val2: 100 },
  { kind: 'act', category: 'paint', type: 'flow', label: 'FLOW %', color: '#22c55e', mode: 'set', val: 80, val2: 100 }
];

export function createBlockFromType(type, overrides = {}) {
  const def = BLOCK_CATALOG.find((b) => b.type === type) || BLOCK_CATALOG[0];
  const blk = {
    id: nextBlockId(def.kind),
    kind: def.kind,
    type: def.type
  };
  if (def.kind === 'hat') {
    blk.children = [];
  } else if (def.kind === 'cond') {
    blk.cmp = def.cmp || '>';
    blk.val = def.val ?? 20;
    blk.ease = def.ease || 'inOut';
    blk.tweenSpeed = def.tweenSpeed || 'med';
    blk.elseMode = def.elseMode || 'glide';
    blk.children = [];
  } else {
    blk.mode = def.mode || 'set';
    if (def.val !== undefined) blk.val = def.val;
    if (def.val2 !== undefined) blk.val2 = def.val2;
    if (def.targetSlot !== undefined) blk.targetSlot = def.targetSlot;
  }
  return Object.assign(blk, overrides);
}

export const INTERACTIVE_RECIPES = [
  {
    id: 'spinning_drill',
    name: 'SPINNING ROTOR',
    desc: 'Always spins continuously, scaling & gently shifting hue when pressing canvas.',
    buildBlocks: () => [
      createBlockFromType('always', {
        children: [
          createBlockFromType('rotate', { mode: 'add', val: 7 }),
          createBlockFromType('if_pressure', {
            cmp: '>',
            val: 35,
            ease: 'inOut',
            tweenSpeed: 'fast',
            elseMode: 'glide',
            children: [
              createBlockFromType('scale', { mode: 'set', val: 145 }),
              createBlockFromType('hue', { mode: 'add', val: 4 })
            ]
          })
        ]
      })
    ]
  },
  {
    id: 'pressure_morph',
    name: 'PRESSURE -> TIP 2',
    desc: 'Light pressure uses Tip 1; pressing above 25% eases smoothly into Tip 2 + expands alpha.',
    buildBlocks: () => [
      createBlockFromType('on_draw', {
        children: [
          createBlockFromType('if_pressure', {
            cmp: '>',
            val: 25,
            ease: 'inOut',
            tweenSpeed: 'med',
            elseMode: 'glide',
            children: [
              createBlockFromType('switch_tip', { targetSlot: 1 }),
              createBlockFromType('scale', { mode: 'set', val: 135 }),
              createBlockFromType('alpha_trim', { mode: 'set', val: 18 })
            ]
          })
        ]
      })
    ]
  },
  {
    id: 'corner_chroma',
    name: 'TURN ANGLE CHROMA',
    desc: 'Nested rule: Pressure > 10% AND sharp direction turn pops hue + chroma and fades gently back.',
    buildBlocks: () => [
      createBlockFromType('on_draw', {
        children: [
          createBlockFromType('if_pressure', {
            cmp: '>',
            val: 10,
            ease: 'out',
            tweenSpeed: 'med',
            elseMode: 'glide',
            children: [
              createBlockFromType('if_angle_change', {
                cmp: '>',
                val: 10,
                ease: 'out',
                tweenSpeed: 'fast',
                elseMode: 'glide',
                children: [
                  createBlockFromType('hue', { mode: 'set', val: 38 }),
                  createBlockFromType('chroma', { mode: 'set', val: 35 }),
                  createBlockFromType('value', { mode: 'rand', val: -12, val2: 8 })
                ]
              })
            ]
          })
        ]
      })
    ]
  },
  {
    id: 'speed_vortex',
    name: 'SPEED EROSION',
    desc: 'Faster strokes spin faster, scatter dabs, and trim alpha edges while keeping color dynamic.',
    buildBlocks: () => [
      createBlockFromType('on_draw', {
        children: [
          createBlockFromType('if_speed', {
            cmp: '>',
            val: 15,
            ease: 'inOut',
            tweenSpeed: 'fast',
            elseMode: 'glide',
            children: [
              createBlockFromType('rotate', { mode: 'mul_speed', val: 6 }),
              createBlockFromType('alpha_trim', { mode: 'set', val: -30 }),
              createBlockFromType('pos_jitter', { mode: 'set', val: 45 }),
              createBlockFromType('value', { mode: 'rand', val: -18, val2: 12 })
            ]
          })
        ]
      })
    ]
  },
  {
    id: 'gif_animator',
    name: 'ANIMATED GIF BRUSH',
    desc: 'Cycles through GIF frames on Draw/Always with gentle organic scale breath.',
    buildBlocks: () => [
      createBlockFromType('always', {
        children: [
          createBlockFromType('next_frame', { mode: 'add', val: 1 }),
          createBlockFromType('if_pressure', {
            cmp: '>',
            val: 40,
            ease: 'inOut',
            tweenSpeed: 'med',
            elseMode: 'glide',
            children: [
              createBlockFromType('scale', { mode: 'set', val: 140 })
            ]
          })
        ]
      })
    ]
  }
];

function _applyEaseCurve(t, ease) {
  const x = clamp(t, 0, 1);
  if (ease === 'in') return x * x;
  if (ease === 'out') return 1 - (1 - x) * (1 - x);
  if (ease === 'inOut') return x * x * (3 - 2 * x);
  if (ease === 'bounce') {
    if (x < 0.7) return (x / 0.7) * (x / 0.7) * 1.08;
    return 1.08 - Math.sin(((x - 0.7) / 0.3) * Math.PI) * 0.08;
  }
  return x; // linear / snap
}

function _applyTweenApproach(cur, target, dtSec, speedMode, elseMode, condTrue) {
  if (!condTrue && elseMode === 'hold') return cur;
  if (!condTrue && elseMode === 'reset') return 0;
  if (speedMode === 'snap') return target;
  const rate = speedMode === 'fast' ? 14.0 : (speedMode === 'slow' ? 2.4 : 6.2);
  const step = Math.min(1, dtSec * rate);
  if (Math.abs(target - cur) < 0.001) return target;
  return cur + (target - cur) * step;
}

// ============================================================================
// Pixel Morphology Alpha Trim/Expand + Live Noise Erode Cache (Pooled Canvases)
// ============================================================================
const _morphPoolCanvases = [null, null];
let _morphPoolIdx = 0;

function _acquireMorphCanvas() {
  _morphPoolIdx = (_morphPoolIdx + 1) & 1;
  let c = _morphPoolCanvases[_morphPoolIdx];
  if (!c) {
    c = document.createElement('canvas');
    c.width = 128;
    c.height = 128;
    _morphPoolCanvases[_morphPoolIdx] = c;
  }
  return c;
}

function _applyAlphaPostProcess(srcCanvas, trimPct, noisePct, timePhase) {
  const trim = clamp(Math.round(trimPct), -100, 100);
  const noise = clamp(Math.round(noisePct), 0, 100);
  if (!srcCanvas || (Math.abs(trim) < 2 && noise < 2)) return srcCanvas;

  const size = 128;
  const out = _acquireMorphCanvas();
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, size, size);

  if (trim > 3) {
    // Expand / thicken edges softly using multi-offset stamp dilation
    const rad = Math.min(5.0, (trim / 100) * 5.0);
    const dirs = 8;
    for (let i = 0; i < dirs; i++) {
      const a = (i / dirs) * Math.PI * 2;
      ctx.globalAlpha = 0.75;
      ctx.drawImage(srcCanvas, Math.cos(a) * rad, Math.sin(a) * rad);
    }
    ctx.globalAlpha = 1.0;
    ctx.drawImage(srcCanvas, 0, 0);
  } else {
    ctx.drawImage(srcCanvas, 0, 0);
  }

  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  const trimNorm = trim < 0 ? Math.abs(trim) / 100 : 0; // erode / choke threshold 0..1
  const expandBoost = trim > 0 ? (trim / 100) * 1.4 : 0;
  const noiseAmt = noise / 100;
  const seedOff = Math.floor(timePhase * 8) * 13;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      let a = d[idx + 3] / 255;
      if (a <= 0.002) continue;

      if (trimNorm > 0) {
        const thresh = trimNorm * 0.88;
        a = clamp((a - thresh) / Math.max(0.08, 1 - thresh), 0, 1);
      } else if (expandBoost > 0) {
        a = clamp(a * (1 + expandBoost), 0, 1);
      }

      if (noiseAmt > 0.01 && a > 0) {
        const n = _valueNoise2D(x * 0.14 + seedOff * 0.17, y * 0.14 - seedOff * 0.11, 701);
        const gate = n * noiseAmt;
        a = clamp((a - gate * 0.85) / Math.max(0.15, 1 - gate * 0.5), 0, 1);
      }

      d[idx] = 0;
      d[idx + 1] = 0;
      d[idx + 2] = 0;
      d[idx + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  return out;
}

// ============================================================================
// TipSlot + TipScriptEngine OOP Core
// ============================================================================
function _makeEmptySlot(id) {
  return {
    id,
    name: `TIP ${id + 1}`,
    sourceKind: 'empty', // 'empty' | 'static' | 'gif' | 'noise'
    frames: [],
    delaysMs: [],
    fps: 12,
    playMode: 'loop', // 'loop' | 'pingpong' | 'manual'
    noiseConfig: {
      kind: 'fbm',
      scale: 4.5,
      contrast: 1.4,
      seed: 1337 + id * 97,
      invert: false,
      radialFade: true
    },
    script: {
      blocks: []
    }
  };
}

function _cloneBlocks(blocks) {
  if (!Array.isArray(blocks)) return [];
  return blocks
    .filter((b) => b && b.type !== 'auto_stamp')
    .map((b) => ({
      ...b,
      id: b.id || nextBlockId(b.kind || 'blk'),
      children: Array.isArray(b.children) ? _cloneBlocks(b.children) : undefined
    }));
}

export class TipScriptEngine {
  constructor(app) {
    this.app = app;
    this.enabled = false;
    this.boundTipKey = null; // e.g. 'main-0' or 'gen-0'
    this.studiosByTip = new Map(); // tipKey -> { interactiveEnabled, activeEditSlot, slots }
    this.slots = [];
    for (let i = 0; i < TIP_STUDIO_SLOT_COUNT; i++) {
      this.slots.push(_makeEmptySlot(i));
    }

    // Live runtime state (completely self-contained)
    this.runtime = {
      activeSlotIdx: 0,
      frameIdx: 0,
      frameTimerMs: 0,
      pingPongDir: 1,
      accumRotDeg: 0,
      accumHueDeg: 0,
      accumSatPct: 0,
      accumValPct: 0,
      rotDeg: 0,
      scaleMult: 1.0,
      opacityMult: 1.0,
      flowMult: 1.0,
      hueDeg: 0,
      satPct: 0,
      valPct: 0,
      alphaTrim: 0,
      noiseBlend: 0,
      posJitterPct: 0,
      lastTimeMs: performance.now(),
      distAccum: 0,
      pulseDistAccum: 0,
      prevAngleRad: null,
      angleDeltaDeg: 0,
      downPulseTimerMs: 0,
      condWeights: new Map(), // block.id -> { raw: 0..1, eased: 0..1 }
      randHoldMap: new Map(), // block.id -> bool
      timeSec: 0
    };

    this._liveOutputCacheKey = '';
    this._liveOutputCanvas = null;
    this._liveOutputVersion = 1;
    this._lastMorphGenMs = 0;
    this._colorModCacheKey = '';
    this._colorModCacheHex = '';
    this._lastMoveStepMs = 0;
    this._rafId = null;
    this._onRuntimeTick = null;
    this._saveTimer = null;
  }

  getActiveTipKey() {
    const tm = this.app?.tipManager;
    if (!tm) return 'main-0';
    if (tm.activeBankIndex >= 0) return `main-${tm.activeBankIndex}`;
    if (tm.activeGeneratedIndex >= 0) return `gen-${tm.activeGeneratedIndex}`;
    return 'main-0';
  }

  isActive() {
    return Boolean(this.enabled);
  }

  hasAlwaysBehavior() {
    if (!this.enabled) return false;
    const slot = this.slots[this.runtime.activeSlotIdx] || this.slots[0];
    const activeBlocks = (slot?.script?.blocks?.length > 0)
      ? slot.script.blocks
      : (this.slots[0]?.script?.blocks || []);
    if (activeBlocks.some((b) => b.type === 'always')) return true;
    return this.slots.some((s) => Array.isArray(s.script?.blocks) && s.script.blocks.some((b) => b.type === 'always'));
  }

  _ensureStudioForTip(tipKey, fallbackCanvas = null) {
    if (!this.studiosByTip.has(tipKey)) {
      const slots = [];
      for (let i = 0; i < TIP_STUDIO_SLOT_COUNT; i++) {
        slots.push(_makeEmptySlot(i));
      }
      if (fallbackCanvas) {
        const clone = document.createElement('canvas');
        clone.width = 128;
        clone.height = 128;
        clone.getContext('2d').drawImage(fallbackCanvas, 0, 0, 128, 128);
        clone._tipVersion = fallbackCanvas._tipVersion || 1;
        slots[0].frames = [clone];
        slots[0].delaysMs = [100];
        slots[0].sourceKind = 'static';
      }
      this.studiosByTip.set(tipKey, {
        interactiveEnabled: false,
        activeEditSlot: 0,
        slots
      });
    }
    return this.studiosByTip.get(tipKey);
  }

  syncWithActiveTip(tipObj) {
    const key = this.getActiveTipKey();
    const fallbackCanvas = tipObj?.canvas || this.app?.tipManager?.selectedTipCanvas || null;
    const rec = this._ensureStudioForTip(key, fallbackCanvas);

    // Ensure Slot 1 reflects current tip bitmap if Slot 1 is still empty
    if (rec.slots[0] && rec.slots[0].frames.length === 0 && fallbackCanvas) {
      const clone = document.createElement('canvas');
      clone.width = 128;
      clone.height = 128;
      clone.getContext('2d').drawImage(fallbackCanvas, 0, 0, 128, 128);
      clone._tipVersion = fallbackCanvas._tipVersion || 1;
      rec.slots[0].frames = [clone];
      rec.slots[0].delaysMs = [100];
      rec.slots[0].sourceKind = 'static';
    }

    this.boundTipKey = key;
    this.slots = rec.slots;
    this.enabled = Boolean(rec.interactiveEnabled);
    this.resetRuntimeState();
    this._refreshTipBadgeFlag();
    this._ensureAlwaysLoop();
  }

  setEnabled(flag) {
    const next = Boolean(flag);
    const key = this.boundTipKey || this.getActiveTipKey();
    const rec = this._ensureStudioForTip(key, this.app?.tipManager?.selectedTipCanvas);
    rec.interactiveEnabled = next;
    this.enabled = next;
    if (next) {
      this.resetRuntimeState();
    } else {
      this._stopAlwaysLoop();
      this.app?.tipManager?.refreshTip?.(true);
    }
    this._refreshTipBadgeFlag();
    this._ensureAlwaysLoop();
    this.scheduleSave();
  }

  _refreshTipBadgeFlag() {
    const tm = this.app?.tipManager;
    if (!tm) return;
    const applyBadge = (arr, prefix) => {
      for (let i = 0; i < arr.length; i++) {
        const t = arr[i];
        if (!t) continue;
        const k = `${prefix}-${i}`;
        const rec = this.studiosByTip.get(k);
        const isInteractive = Boolean(rec && rec.interactiveEnabled);
        const isAnimated = Boolean(rec && rec.slots.some((s) => s.frames.length > 1));
        t.interactiveEnabled = isInteractive;
        t.hasGifFrames = isAnimated;
      }
    };
    applyBadge(tm.tips, 'main');
    applyBadge(tm.generatedTips, 'gen');
    tm._renderPalette?.(false);
  }

  resetRuntimeState() {
    const r = this.runtime;
    r.activeSlotIdx = 0;
    r.frameIdx = 0;
    r.frameTimerMs = 0;
    r.pingPongDir = 1;
    r.accumRotDeg = 0;
    r.accumHueDeg = 0;
    r.accumSatPct = 0;
    r.accumValPct = 0;
    r.rotDeg = 0;
    r.scaleMult = 1.0;
    r.opacityMult = 1.0;
    r.flowMult = 1.0;
    r.hueDeg = 0;
    r.satPct = 0;
    r.valPct = 0;
    r.alphaTrim = 0;
    r.noiseBlend = 0;
    r.posJitterPct = 0;
    r.lastTimeMs = performance.now();
    r.distAccum = 0;
    r.pulseDistAccum = 0;
    r.prevAngleRad = null;
    r.angleDeltaDeg = 0;
    r.downPulseTimerMs = 0;
    r.condWeights.clear();
    r.randHoldMap.clear();
    this._liveOutputCacheKey = '';
  }

  _buildProceduralAutomationBlocks(pushedSlots) {
    const validSlots = (Array.isArray(pushedSlots) && pushedSlots.length > 0) ? pushedSlots : [1];
    const randInt = (lo, hi) => Math.floor(lo + Math.random() * (hi - lo + 1));
    const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
    const pickSlot = (exclude = -1) => {
      const pool = validSlots.length > 1 ? validSlots.filter((s) => s !== exclude) : validSlots;
      return pick(pool);
    };

    const slotA = pickSlot();
    const slotB = pickSlot(slotA);
    const archetype = Math.floor(Math.random() * 4);
    const rotMode = Math.random() < 0.5 ? 'add' : 'sub';
    const children = [];

    if (archetype === 0) {
      // Rhythmic pulse distance tip swap + gentle spin + corner scatter
      children.push(createBlockFromType('rotate', { mode: rotMode, val: randInt(2, 5) }));
      const distChildren = [
        createBlockFromType('switch_tip', { targetSlot: slotA })
      ];
      if (Math.random() < 0.5) {
        distChildren.push(createBlockFromType('scale', { mode: 'set', val: pick([84, 88, 114, 122]) }));
      }
      children.push(createBlockFromType('if_distance', {
        cmp: '>',
        val: randInt(36, 78),
        ease: 'inOut',
        tweenSpeed: 'fast',
        elseMode: 'glide',
        children: distChildren
      }));
      children.push(createBlockFromType('if_angle_change', {
        cmp: '>',
        val: randInt(12, 22),
        ease: 'out',
        tweenSpeed: 'fast',
        elseMode: 'glide',
        children: [
          createBlockFromType('pos_jitter', { mode: 'set', val: randInt(12, 26) })
        ]
      }));
    } else if (archetype === 1) {
      // Speed-reactive tip swap + scatter + speed spin
      children.push(createBlockFromType('rotate', { mode: 'mul_speed', val: randInt(2, 4) }));
      const spdChildren = [
        createBlockFromType('switch_tip', { targetSlot: slotA }),
        createBlockFromType('pos_jitter', { mode: 'set', val: randInt(10, 24) })
      ];
      if (Math.random() < 0.45) {
        spdChildren.push(createBlockFromType('opacity', { mode: 'set', val: randInt(78, 92) }));
      }
      children.push(createBlockFromType('if_speed', {
        cmp: '>',
        val: randInt(10, 20),
        ease: 'inOut',
        tweenSpeed: 'med',
        elseMode: 'glide',
        children: spdChildren
      }));
    } else if (archetype === 2) {
      // Probabilistic tip flicker + gentle turn scatter (with optional nested dual-tip)
      children.push(createBlockFromType('if_random', {
        cmp: '>',
        val: randInt(26, 46),
        ease: 'inOut',
        tweenSpeed: 'med',
        elseMode: 'glide',
        children: [
          createBlockFromType('switch_tip', { targetSlot: slotA }),
          createBlockFromType('rotate', { mode: 'rand', val: -randInt(14, 28), val2: randInt(14, 28) })
        ]
      }));
      const spdChildren = [
        createBlockFromType('pos_jitter', { mode: 'set', val: randInt(12, 24) })
      ];
      if (validSlots.length > 1 && Math.random() < 0.55) {
        spdChildren.push(createBlockFromType('if_angle_change', {
          cmp: '>',
          val: randInt(14, 24),
          ease: 'out',
          tweenSpeed: 'fast',
          elseMode: 'glide',
          children: [
            createBlockFromType('switch_tip', { targetSlot: slotB })
          ]
        }));
      }
      children.push(createBlockFromType('if_speed', {
        cmp: '>',
        val: randInt(12, 22),
        ease: 'out',
        tweenSpeed: 'fast',
        elseMode: 'glide',
        children: spdChildren
      }));
    } else {
      // Corner pivot tip swap + scatter + gentle pressure breathe
      children.push(createBlockFromType('rotate', { mode: rotMode, val: randInt(1, 3) }));
      children.push(createBlockFromType('if_angle_change', {
        cmp: '>',
        val: randInt(10, 18),
        ease: 'out',
        tweenSpeed: 'fast',
        elseMode: 'glide',
        children: [
          createBlockFromType('switch_tip', { targetSlot: slotA }),
          createBlockFromType('pos_jitter', { mode: 'set', val: randInt(14, 28) }),
          createBlockFromType('rotate', { mode: 'set', val: randInt(18, 48) })
        ]
      }));
      const prsChildren = [
        createBlockFromType('scale', { mode: 'set', val: randInt(110, 124) })
      ];
      if (Math.random() < 0.35) {
        prsChildren.push(createBlockFromType('alpha_trim', { mode: 'set', val: pick([-14, -10, 10, 14]) }));
      }
      children.push(createBlockFromType('if_pressure', {
        cmp: '>',
        val: randInt(35, 55),
        ease: 'inOut',
        tweenSpeed: 'med',
        elseMode: 'glide',
        children: prsChildren
      }));
    }

    // Very low chance of a subtle value/hue whisper (never overpowering user's chosen color)
    if (Math.random() < 0.07) {
      const condTarget = children.find((b) => b.kind === 'cond' && Array.isArray(b.children));
      if (condTarget) {
        if (Math.random() < 0.5) {
          condTarget.children.push(createBlockFromType('value', { mode: 'rand', val: -6, val2: 6 }));
        } else {
          condTarget.children.push(createBlockFromType('hue', { mode: 'set', val: pick([-5, -3, 3, 5]) }));
        }
      }
    }

    return [
      createBlockFromType('on_draw', { children })
    ];
  }

  setupProceduralAutomationForGeneratedTip(genIdx, enableAutomation, mainTips = [], genCanvas = null, save = true) {
    const key = `gen-${genIdx}`;
    if (!enableAutomation) {
      this.studiosByTip.delete(key);
      if (this.boundTipKey === key) {
        this.enabled = false;
        this.slots = [];
        for (let i = 0; i < TIP_STUDIO_SLOT_COUNT; i++) {
          this.slots.push(_makeEmptySlot(i));
        }
        this.resetRuntimeState();
        this._stopAlwaysLoop();
      }
      this._refreshTipBadgeFlag();
      if (save) this.scheduleSave();
      return;
    }

    const slots = [];
    for (let i = 0; i < TIP_STUDIO_SLOT_COUNT; i++) {
      slots.push(_makeEmptySlot(i));
    }

    if (genCanvas) {
      const c0 = document.createElement('canvas');
      c0.width = 128;
      c0.height = 128;
      c0.getContext('2d').drawImage(genCanvas, 0, 0, 128, 128);
      c0._tipVersion = genCanvas._tipVersion || Date.now();
      slots[0].frames = [c0];
      slots[0].delaysMs = [100];
      slots[0].sourceKind = 'static';
    }

    const pushedSlots = [];
    if (Array.isArray(mainTips)) {
      const limit = Math.min(6, mainTips.length);
      for (let m = 0; m < limit; m++) {
        const srcCanvas = mainTips[m]?.canvas;
        if (!srcCanvas) continue;
        const dstIdx = m + 1; // TIP 2..TIP 7 hold the 6 main tips from above
        const cm = document.createElement('canvas');
        cm.width = 128;
        cm.height = 128;
        cm.getContext('2d').drawImage(srcCanvas, 0, 0, 128, 128);
        cm._tipVersion = srcCanvas._tipVersion || (Date.now() + dstIdx);
        slots[dstIdx].name = `MAIN ${m + 1}`;
        slots[dstIdx].frames = [cm];
        slots[dstIdx].delaysMs = [100];
        slots[dstIdx].sourceKind = 'static';
        pushedSlots.push(dstIdx);
      }
    }

    slots[0].script.blocks = this._buildProceduralAutomationBlocks(pushedSlots);

    const rec = {
      interactiveEnabled: true,
      activeEditSlot: 0,
      slots
    };
    this.studiosByTip.set(key, rec);

    if (this.boundTipKey === key) {
      this.slots = rec.slots;
      this.enabled = true;
      this.resetRuntimeState();
      this._ensureAlwaysLoop();
    }
    this._refreshTipBadgeFlag();
    if (save) this.scheduleSave();
  }

  _ensureAlwaysLoop() {
    if (!this.hasAlwaysBehavior()) {
      this._stopAlwaysLoop();
      return;
    }
    if (this._rafId) return;
    const tick = () => {
      if (!this.hasAlwaysBehavior()) {
        this._rafId = null;
        return;
      }
      const now = performance.now();
      const modalOpen = Boolean(this.app?.tipBranchesUI?.isOpen);
      if (!modalOpen) {
        const dtMs = Math.min(80, Math.max(4, now - (this.runtime.lastTimeMs || now)));
        const eng = this.app?.engine;
        const isDrawing = Boolean(eng && eng.isDrawing && eng.brush?.type !== 'liquify' && eng.brush?.type !== 'lasso' && eng.brush?.type !== 'picker');
        const isIdle = !isDrawing;

        // During active drag strokes, _moveStroke drives stepRuntime cleanly
        const moveSteppedRecently = isDrawing && (now - this._lastMoveStepMs < 48);
        if (!moveSteppedRecently) {
          this.stepRuntime(dtMs, {
            isDrawing,
            isIdle,
            pressure: eng?.lastPressure ?? 0.5,
            speed: 0,
            angleRad: null
          });
        }

        // Push live tip & animated cursor refresh when idle on canvas
        if (eng && !eng.isDrawing && eng.lastMousePos) {
          const liveTip = this.getLiveTipCanvas(eng.brush?.tip);
          if (liveTip && eng.brush) {
            eng.brush.tip = liveTip;
            eng._updateBrushCursor?.();
          }
        }

        if (typeof this._onRuntimeTick === 'function') {
          this._onRuntimeTick(this.runtime);
        }
      }

      this._rafId = requestAnimationFrame(tick);
    };
    this.runtime.lastTimeMs = performance.now();
    this._rafId = requestAnimationFrame(tick);
  }

  _stopAlwaysLoop() {
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  onStrokeStart(info = {}) {
    if (!this.enabled) return;
    const r = this.runtime;
    r.downPulseTimerMs = 260;
    r.distAccum = 0;
    r.pulseDistAccum = 0;
    r.prevAngleRad = null;
    r.angleDeltaDeg = 0;
    r.lastTimeMs = performance.now();
    // Reset incremental accumulators cleanly if starting fresh stroke without ALWAYS mode
    if (!this.hasAlwaysBehavior()) {
      r.accumRotDeg = 0;
      r.accumHueDeg = 0;
      r.accumSatPct = 0;
      r.accumValPct = 0;
      r.activeSlotIdx = 0;
      r.condWeights.clear();
    }
    this.stepRuntime(16, {
      isDrawing: true,
      isIdle: false,
      isDownPulse: true,
      pressure: info.pressure ?? 0.5,
      speed: 0,
      angleRad: null
    });
  }

  onStrokeEnd() {
    if (!this.enabled) return;
    const r = this.runtime;
    r.downPulseTimerMs = 0;
    r.prevAngleRad = null;
    r.angleDeltaDeg = 0;
    if (!this.hasAlwaysBehavior()) {
      r.activeSlotIdx = 0;
      r.accumRotDeg = 0;
      r.accumHueDeg = 0;
      r.accumSatPct = 0;
      r.accumValPct = 0;
      r.rotDeg = 0;
      r.scaleMult = 1.0;
      r.opacityMult = 1.0;
      r.flowMult = 1.0;
      r.hueDeg = 0;
      r.satPct = 0;
      r.valPct = 0;
      r.alphaTrim = 0;
      r.noiseBlend = 0;
      r.posJitterPct = 0;
      r.condWeights.clear();
      r.randHoldMap.clear();
      this._liveOutputCacheKey = '';
      const eng = this.app?.engine;
      const baseTip = this.slots[0]?.frames?.[0] || this.app?.tipManager?.selectedTipCanvas;
      if (eng?.brush && baseTip) {
        eng.brush.tip = baseTip;
      }
    }
  }

  stepRuntime(dtMs, ctx = {}) {
    const r = this.runtime;
    const now = performance.now();
    if (ctx._fromMove) this._lastMoveStepMs = now;
    const dt = clamp(dtMs || (now - (r.lastTimeMs || now)), 1, 100);
    r.lastTimeMs = now;
    const dtSec = dt / 1000;
    r.timeSec += dtSec;

    if (r.downPulseTimerMs > 0) {
      r.downPulseTimerMs = Math.max(0, r.downPulseTimerMs - dt);
    }

    const pressurePct = clamp((ctx.pressure ?? 0.5) * 100, 0, 100);
    const speedVal = clamp(ctx.speed ?? 0, 0, 200);
    const moveDist = ctx.dist || 0;
    r.distAccum += moveDist;
    r.pulseDistAccum += moveDist;

    let angleDelta = 0;
    if (ctx.angleRad !== null && ctx.angleRad !== undefined && Number.isFinite(ctx.angleRad)) {
      if (r.prevAngleRad !== null) {
        let diff = ((ctx.angleRad - r.prevAngleRad) * 180) / Math.PI;
        while (diff > 180) diff -= 360;
        while (diff < -180) diff += 360;
        angleDelta = Math.abs(diff);
      }
      r.prevAngleRad = ctx.angleRad;
    }
    // Smooth peak angle turn so corner detections feel readable rather than 1-tick spikes
    r.angleDeltaDeg = Math.max(angleDelta, r.angleDeltaDeg * Math.pow(0.08, dtSec));

    // Advance automatic GIF playback if enabled on current slot (or manual triggered)
    let slot = this.slots[r.activeSlotIdx] || this.slots[0];
    if (!slot || slot.frames.length === 0) {
      slot = this.slots[0];
      r.activeSlotIdx = 0;
    }

    // Per-frame reset of target overrides (accumulators keep += values unless reset!)
    let targetSlot = 0;
    let hasSwitchSlot = false;
    let switchWeight = 0;
    let targetScaleMult = 1.0;
    let targetOpacityMult = 1.0;
    let targetFlowMult = 1.0;
    let targetAlphaTrim = 0;
    let targetNoiseBlend = 0;
    let targetPosJitter = 0;
    let targetHueOffset = 0;
    let targetSatOffset = 0;
    let targetValOffset = 0;
    let targetRotOffset = 0;
    let manualFrameAdv = 0;

    const evalCondition = (blk) => {
      const v = Number(blk.val) || 0;
      const cmp = blk.cmp || '>';
      if (blk.type === 'if_pressure') return cmp === '<' ? pressurePct < v : pressurePct > v;
      if (blk.type === 'if_speed') return cmp === '<' ? speedVal < v : speedVal > v;
      if (blk.type === 'if_angle_change') return r.angleDeltaDeg > v;
      if (blk.type === 'if_distance') {
        const period = Math.max(4, v);
        return (r.pulseDistAccum % (period * 2)) < period;
      }
      if (blk.type === 'if_random') {
        if (Math.random() < 0.25) {
          r.randHoldMap.set(blk.id, Math.random() * 100 < v);
        }
        return Boolean(r.randHoldMap.get(blk.id));
      }
      return true;
    };

    const sampleNum = (blk, scaleMul = 1) => {
      const a = Number(blk.val) || 0;
      const b = Number(blk.val2 ?? a);
      if (blk.mode === 'rand') {
        const lo = Math.min(a, b);
        const hi = Math.max(a, b);
        return lo + Math.random() * (hi - lo);
      }
      if (blk.mode === 'mul_speed') return a * (speedVal / 25) * scaleMul;
      if (blk.mode === 'mul_press') return a * (pressurePct / 100) * scaleMul;
      return a * scaleMul;
    };

    const runAction = (blk, w) => {
      if (w <= 0.002) return;
      const t = blk.type;
      if (t === 'switch_tip') {
        const idx = clamp(Math.round(blk.targetSlot ?? 0), 0, TIP_STUDIO_SLOT_COUNT - 1);
        if (this.slots[idx]?.frames?.length > 0 && w >= switchWeight) {
          hasSwitchSlot = true;
          switchWeight = w;
          if (w > 0.35) targetSlot = idx;
        }
      } else if (t === 'next_frame') {
        manualFrameAdv += Math.max(1, Math.round(sampleNum(blk))) * w;
      } else if (t === 'rotate') {
        const amt = sampleNum(blk);
        if (blk.mode === 'add' || blk.mode === 'sub' || blk.mode === 'mul_speed' || blk.mode === 'mul_press') {
          const sign = blk.mode === 'sub' ? -1 : 1;
          r.accumRotDeg = (r.accumRotDeg + sign * amt * w * (dt / 16.67)) % 360;
        } else {
          targetRotOffset += amt * w;
        }
      } else if (t === 'scale') {
        const amt = sampleNum(blk);
        if (blk.mode === 'add' || blk.mode === 'sub') {
          const sign = blk.mode === 'sub' ? -1 : 1;
          targetScaleMult *= (1 + (sign * amt * 0.01) * w);
        } else {
          const goal = Math.max(0.1, amt / 100);
          targetScaleMult *= (1 + (goal - 1) * w);
        }
      } else if (t === 'opacity') {
        const amt = sampleNum(blk);
        if (blk.mode === 'add' || blk.mode === 'sub') {
          const sign = blk.mode === 'sub' ? -1 : 1;
          targetOpacityMult = clamp(targetOpacityMult + (sign * amt * 0.01) * w, 0.02, 2.0);
        } else {
          const goal = clamp(amt / 100, 0.02, 2.0);
          targetOpacityMult *= (1 + (goal - 1) * w);
        }
      } else if (t === 'flow') {
        const amt = sampleNum(blk);
        const goal = clamp(amt / 100, 0.02, 2.0);
        targetFlowMult *= (1 + (goal - 1) * w);
      } else if (t === 'alpha_trim') {
        targetAlphaTrim += sampleNum(blk) * w;
      } else if (t === 'noise_blend') {
        targetNoiseBlend += sampleNum(blk) * w;
      } else if (t === 'pos_jitter') {
        targetPosJitter += Math.abs(sampleNum(blk)) * w;
      } else if (t === 'hue') {
        const amt = sampleNum(blk);
        if (blk.mode === 'add' || blk.mode === 'sub') {
          const sign = blk.mode === 'sub' ? -1 : 1;
          r.accumHueDeg = (r.accumHueDeg + sign * amt * w * (dt / 16.67)) % 360;
        } else {
          targetHueOffset += amt * w;
        }
      } else if (t === 'chroma') {
        const amt = sampleNum(blk);
        if (blk.mode === 'add' || blk.mode === 'sub') {
          const sign = blk.mode === 'sub' ? -1 : 1;
          r.accumSatPct = clamp(r.accumSatPct + sign * amt * w * 0.25, -100, 100);
        } else {
          targetSatOffset += amt * w;
        }
      } else if (t === 'value') {
        const amt = sampleNum(blk);
        if (blk.mode === 'add' || blk.mode === 'sub') {
          const sign = blk.mode === 'sub' ? -1 : 1;
          r.accumValPct = clamp(r.accumValPct + sign * amt * w * 0.25, -100, 100);
        } else {
          targetValOffset += amt * w;
        }
      }
    };

    const walkBlocks = (blocks, parentWeight) => {
      if (!Array.isArray(blocks) || parentWeight <= 0.001) return;
      for (let i = 0; i < blocks.length; i++) {
        const blk = blocks[i];
        if (!blk) continue;
        if (blk.kind === 'cond') {
          const matched = evalCondition(blk);
          let st = r.condWeights.get(blk.id);
          if (!st) {
            st = { raw: matched ? 1 : 0, eased: matched ? 1 : 0 };
            r.condWeights.set(blk.id, st);
          }
          const rawNext = _applyTweenApproach(st.raw, matched ? 1 : 0, dtSec, blk.tweenSpeed || 'med', blk.elseMode || 'glide', matched);
          st.raw = rawNext;
          st.eased = _applyEaseCurve(rawNext, blk.ease || 'inOut');
          const effectiveW = parentWeight * st.eased;
          if (effectiveW > 0.002 && Array.isArray(blk.children)) {
            walkBlocks(blk.children, effectiveW);
          }
        } else if (blk.kind === 'act') {
          runAction(blk, parentWeight);
        }
      }
    };

    const activeBlocks = (slot?.script?.blocks?.length > 0)
      ? slot.script.blocks
      : (this.slots[0]?.script?.blocks || []);
    for (let i = 0; i < activeBlocks.length; i++) {
      const hat = activeBlocks[i];
      if (!hat || hat.kind !== 'hat') continue;
      let activeHat = false;
      if (hat.type === 'always') activeHat = true;
      else if (hat.type === 'on_draw') activeHat = Boolean(ctx.isDrawing);
      else if (hat.type === 'on_down') activeHat = Boolean(ctx.isDownPulse || r.downPulseTimerMs > 0);
      if (activeHat && Array.isArray(hat.children)) {
        walkBlocks(hat.children, 1.0);
      }
    }

    r.activeSlotIdx = hasSwitchSlot ? targetSlot : 0;
    const nextSlot = this.slots[r.activeSlotIdx] || this.slots[0];
    if (nextSlot && nextSlot.frames.length > 1) {
      const frameCount = nextSlot.frames.length;
      const shouldAutoPlay = nextSlot.playMode !== 'manual' && (ctx.isDrawing || this.hasAlwaysBehavior());
      if (manualFrameAdv >= 0.45) {
        r.frameTimerMs += dt * (nextSlot.fps / 12);
        const stepDelay = nextSlot.delaysMs[r.frameIdx] || (1000 / Math.max(1, nextSlot.fps || 12));
        if (r.frameTimerMs >= stepDelay || ctx.isStep) {
          r.frameTimerMs = 0;
          r.frameIdx = (r.frameIdx + Math.max(1, Math.round(manualFrameAdv))) % frameCount;
        }
      } else if (shouldAutoPlay) {
        r.frameTimerMs += dt;
        const stepDelay = nextSlot.delaysMs[r.frameIdx] || (1000 / Math.max(1, nextSlot.fps || 12));
        if (r.frameTimerMs >= stepDelay) {
          r.frameTimerMs = 0;
          if (nextSlot.playMode === 'pingpong') {
            let nf = r.frameIdx + r.pingPongDir;
            if (nf >= frameCount) { r.pingPongDir = -1; nf = Math.max(0, frameCount - 2); }
            else if (nf < 0) { r.pingPongDir = 1; nf = Math.min(frameCount - 1, 1); }
            r.frameIdx = nf;
          } else {
            r.frameIdx = (r.frameIdx + 1) % frameCount;
          }
        }
      }
      r.frameIdx = clamp(r.frameIdx, 0, frameCount - 1);
    } else {
      r.frameIdx = 0;
    }

    r.rotDeg = (r.accumRotDeg + targetRotOffset) % 360;
    r.scaleMult = clamp(targetScaleMult, 0.15, 4.0);
    r.opacityMult = clamp(targetOpacityMult, 0.02, 2.0);
    r.flowMult = clamp(targetFlowMult, 0.02, 2.0);
    r.alphaTrim = clamp(targetAlphaTrim, -100, 100);
    r.noiseBlend = clamp(targetNoiseBlend, 0, 100);
    r.posJitterPct = clamp(targetPosJitter, 0, 200);
    r.hueDeg = r.accumHueDeg + targetHueOffset;
    r.satPct = clamp(r.accumSatPct + targetSatOffset, -100, 100);
    r.valPct = clamp(r.accumValPct + targetValOffset, -100, 100);
  }

  getLiveTipCanvas(fallbackCanvas = null) {
    if (!this.enabled) return fallbackCanvas;
    const slot = this.slots[this.runtime.activeSlotIdx] || this.slots[0];
    const base = (slot && slot.frames[this.runtime.frameIdx]) || (slot && slot.frames[0]) || fallbackCanvas;
    if (!base) return null;
    if (!base._tipVersion) base._tipVersion = 1;

    const r = this.runtime;
    const trimBucket = Math.round(r.alphaTrim / 4) * 4;
    const noiseBucket = Math.round(r.noiseBlend / 5) * 5;
    if (Math.abs(trimBucket) < 2 && noiseBucket < 2) {
      return base;
    }

    const animTick = noiseBucket > 1 ? Math.floor(r.timeSec * 8) : 0;
    const cacheKey = `${r.activeSlotIdx}:${r.frameIdx}:${trimBucket}:${noiseBucket}:${animTick}:${base._tipVersion}`;

    if (this._liveOutputCacheKey === cacheKey && this._liveOutputCanvas) {
      return this._liveOutputCanvas;
    }

    // Throttle morphology rebuilds during fast stroke batches (~32ms) so GPU batches never thrash per coalesced move
    const now = performance.now();
    if (this._liveOutputCanvas && (now - this._lastMorphGenMs) < 32 && this._lastMorphBase === base) {
      return this._liveOutputCanvas;
    }

    const out = _applyAlphaPostProcess(base, trimBucket, noiseBucket, r.timeSec);
    if (out && out !== base) {
      this._liveOutputVersion++;
      out._tipVersion = this._liveOutputVersion;
      this._liveOutputCacheKey = cacheKey;
      this._liveOutputCanvas = out;
      this._lastMorphBase = base;
      this._lastMorphGenMs = now;
      return out;
    }
    return base;
  }

  applyColorModifiers(baseHex) {
    if (!this.enabled || !baseHex) return baseHex;
    const r = this.runtime;
    if (Math.abs(r.hueDeg) < 0.25 && Math.abs(r.satPct) < 0.5 && Math.abs(r.valPct) < 0.5) {
      return baseHex;
    }
    const hQ = Math.round(r.hueDeg * 2);
    const sQ = Math.round(r.satPct * 2);
    const vQ = Math.round(r.valPct * 2);
    const ck = `${baseHex}|${hQ}|${sQ}|${vQ}`;
    if (this._colorModCacheKey === ck && this._colorModCacheHex) {
      return this._colorModCacheHex;
    }
    const rgb = hexToRgb(baseHex);
    const hsl = rgbToHsl(rgb.r, rgb.g, rgb.b);
    hsl.h = ((hsl.h + r.hueDeg) % 360 + 360) % 360;
    hsl.s = clamp(hsl.s + r.satPct, 0, 100);
    hsl.l = clamp(hsl.l + r.valPct, 0, 100);
    const next = hslToRgb(hsl.h, hsl.s, hsl.l);
    const hex = rgbToHex(next.r, next.g, next.b);
    this._colorModCacheKey = ck;
    this._colorModCacheHex = hex;
    return hex;
  }

  applyStampModifiers(stamp) {
    if (!this.enabled || !stamp) return stamp;
    const r = this.runtime;
    if (r.scaleMult !== 1.0) {
      stamp.size = Math.max(0.5, stamp.size * r.scaleMult);
    }
    if (Math.abs(r.rotDeg) > 0.05) {
      stamp.angle = (stamp.angle || 0) + (r.rotDeg * Math.PI) / 180;
    }
    if (r.opacityMult !== 1.0) {
      stamp.opacity = clamp((stamp.opacity ?? 1.0) * r.opacityMult, 0.01, 1.0);
    }
    if (r.posJitterPct > 0.5) {
      const range = stamp.size * (r.posJitterPct / 100) * 1.4;
      stamp.x += (Math.random() - 0.5) * range;
      stamp.y += (Math.random() - 0.5) * range;
    }
    stamp.color = this.applyColorModifiers(stamp.color);
    return stamp;
  }

  // Export & Import JSON (Shareable Full 8-Slot Interactive Brush Package!)
  exportStudioJson(tipKey = null) {
    const key = tipKey || this.boundTipKey || this.getActiveTipKey();
    const rec = this._ensureStudioForTip(key);
    const outSlots = rec.slots.map((s) => ({
      id: s.id,
      name: s.name,
      sourceKind: s.sourceKind,
      fps: s.fps,
      playMode: s.playMode,
      noiseConfig: { ...s.noiseConfig },
      delaysMs: [...s.delaysMs],
      framesDataUrl: s.frames.map((c) => {
        try { return c.toDataURL('image/png'); } catch (_) { return ''; }
      }).filter(Boolean),
      script: {
        blocks: _cloneBlocks(s.script?.blocks || [])
      }
    }));
    return {
      format: 'concept_brute_interactive_tip_v1',
      interactiveEnabled: Boolean(rec.interactiveEnabled),
      slots: outSlots
    };
  }

  async importStudioJson(rawObj, tipKey = null) {
    if (!rawObj || typeof rawObj !== 'object' || !Array.isArray(rawObj.slots)) {
      throw new Error('Invalid interactive brushtip JSON');
    }
    const key = tipKey || this.boundTipKey || this.getActiveTipKey();
    const nextSlots = [];
    for (let i = 0; i < TIP_STUDIO_SLOT_COUNT; i++) {
      const src = rawObj.slots[i];
      const slot = _makeEmptySlot(i);
      if (src) {
        slot.name = typeof src.name === 'string' ? src.name : `TIP ${i + 1}`;
        slot.sourceKind = src.sourceKind || 'static';
        slot.fps = clamp(Number(src.fps ?? 12), 1, 60);
        slot.playMode = src.playMode || 'loop';
        if (src.noiseConfig) slot.noiseConfig = { ...slot.noiseConfig, ...src.noiseConfig };
        slot.delaysMs = Array.isArray(src.delaysMs) ? src.delaysMs.map((n) => clamp(Number(n) || 80, 20, 2000)) : [];
        slot.script = { blocks: _cloneBlocks(src.script?.blocks || []) };
        if (Array.isArray(src.framesDataUrl)) {
          for (let f = 0; f < src.framesDataUrl.length; f++) {
            const url = src.framesDataUrl[f];
            if (!url || !url.startsWith('data:image/')) continue;
            try {
              const c = await new Promise((resolve, reject) => {
                const img = new Image();
                img.onload = () => {
                  const cv = document.createElement('canvas');
                  cv.width = 128;
                  cv.height = 128;
                  cv.getContext('2d').drawImage(img, 0, 0, 128, 128);
                  resolve(cv);
                };
                img.onerror = () => reject(new Error('Frame decode fail'));
                img.src = url;
              });
              slot.frames.push(c);
            } catch (_) {}
          }
        }
      }
      nextSlots.push(slot);
    }

    const rec = {
      interactiveEnabled: rawObj.interactiveEnabled !== undefined ? Boolean(rawObj.interactiveEnabled) : true,
      activeEditSlot: 0,
      slots: nextSlots
    };
    this.studiosByTip.set(key, rec);
    if (key === (this.boundTipKey || this.getActiveTipKey())) {
      this.slots = rec.slots;
      this.enabled = rec.interactiveEnabled;
      this.resetRuntimeState();
    }
    this._refreshTipBadgeFlag();
    this._ensureAlwaysLoop();
    this.scheduleSave();
  }

  scheduleSave() {
    clearTimeout(this._saveTimer);
    this._saveTimer = setTimeout(() => {
      this.saveToStorage().catch(() => {});
    }, 350);
  }

  async saveToStorage() {
    const storage = this.app?.storage;
    if (!storage || typeof storage.saveUiState !== 'function') return;
    const bundle = {};
    this.studiosByTip.forEach((rec, k) => {
      const hasContent = rec.interactiveEnabled || rec.slots.some((s, idx) => (idx > 0 && s.frames.length > 0) || s.frames.length > 1 || (s.script?.blocks?.length || 0) > 0);
      if (hasContent) {
        bundle[k] = this.exportStudioJson(k);
      }
    });
    await storage.saveUiState('tip_studios_v1', bundle);
  }

  async loadFromStorage() {
    const storage = this.app?.storage;
    if (!storage || typeof storage.loadUiState !== 'function') return;
    let loadedKeys = 0;
    try {
      const bundle = await storage.loadUiState('tip_studios_v1');
      if (bundle && typeof bundle === 'object') {
        const keys = Object.keys(bundle);
        for (let i = 0; i < keys.length; i++) {
          const k = keys[i];
          if (bundle[k]) {
            await this.importStudioJson(bundle[k], k).catch(() => {});
            loadedKeys++;
          }
        }
      }
    } catch (_) {}
    this.syncWithActiveTip(this.app?.tipManager?.getActiveTip?.());
    this._refreshTipBadgeFlag();
    // If TipManager created procedural automation studios on initial boot before storage had them, persist them now
    if (this.studiosByTip.size > loadedKeys) {
      this.scheduleSave();
    }
  }
}
