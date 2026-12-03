/**
 * Procedural Canvas & Surface Creator Engine (4-Layer Thread-Level Synthesizer)
 *
 * Synthesizes 512x512 (or preview-res) seamlessly toroidal surface tiles:
 *   - Layer 1: Interlocking Thread Grid (Warp & Weft, Plain/Twill/Basket/Burlap/Slub/Felt)
 *   - Layer 2: Organic Tension Wobble, Lengthwise Slubs & Loom Mistakes (Skips, Snags, Seams)
 *   - Layer 3: Micro-Fibers, Fuzz Halos & Botanical Chaff Flecks
 *   - Layer 4: Gesso Primer Fill, Distressed Wear, Toroidal Sobel Normals & Open-Pore Maps
 */

export function clamp01(v) {
  return v < 0 ? 0 : (v > 1 ? 1 : v);
}

export function clampByte(v) {
  return v < 0 ? 0 : (v > 255 ? 255 : (v + 0.5) | 0);
}

export function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0 || 1e-6));
  return t * t * (3.0 - 2.0 * t);
}

function hash2i(ix, iy, seed) {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) * 2.3283064365386963e-10;
}

function hash1(i, seed) {
  let h = (Math.imul(i, 1597334677) + Math.imul(seed, 3812015801)) | 0;
  h = Math.imul(h ^ (h >>> 15), 2246822519);
  h = h ^ (h >>> 13);
  return (h >>> 0) * 2.3283064365386963e-10;
}

function buildNoiseGrid(perX, perY, seed) {
  const px = Math.max(1, perX | 0);
  const py = Math.max(1, perY | 0);
  const g = new Float32Array(px * py);
  let idx = 0;
  for (let iy = 0; iy < py; iy++) {
    for (let ix = 0; ix < px; ix++) {
      g[idx++] = hash2i(ix, iy, seed);
    }
  }
  return g;
}

function sampleGridToroidal(grid, u, v, perX, perY) {
  const px = (u + 32.0) * perX;
  const py = (v + 32.0) * perY;
  const x0 = px | 0;
  const y0 = py | 0;
  const fx = px - x0;
  const fy = py - y0;
  const sx = fx * fx * (3.0 - 2.0 * fx);
  const sy = fy * fy * (3.0 - 2.0 * fy);

  const ix0 = x0 % perX;
  const iy0 = y0 % perY;
  const ix1 = ix0 + 1 >= perX ? 0 : ix0 + 1;
  const iy1 = iy0 + 1 >= perY ? 0 : iy0 + 1;

  const r0 = iy0 * perX;
  const r1 = iy1 * perX;
  const n00 = grid[r0 + ix0];
  const n10 = grid[r0 + ix1];
  const n01 = grid[r1 + ix0];
  const n11 = grid[r1 + ix1];

  const nx0 = n00 + (n10 - n00) * sx;
  const nx1 = n01 + (n11 - n01) * sx;
  return nx0 + (nx1 - nx0) * sy;
}

function boxBlurToroidal(src, dst, tmp, w, h, radius) {
  if (radius <= 0) {
    dst.set(src);
    return;
  }
  const win = radius * 2 + 1;
  const invW = 1.0 / win;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0.0;
    for (let dx = -radius; dx <= radius; dx++) {
      sum += src[row + (((dx % w) + w) % w)];
    }
    tmp[row] = sum * invW;
    for (let x = 1; x < w; x++) {
      const addX = (x + radius) % w;
      const remX = ((x - radius - 1) % w + w) % w;
      sum += src[row + addX] - src[row + remX];
      tmp[row + x] = sum * invW;
    }
  }

  for (let x = 0; x < w; x++) {
    let sum = 0.0;
    for (let dy = -radius; dy <= radius; dy++) {
      const sy = ((dy % h) + h) % h;
      sum += tmp[sy * w + x];
    }
    dst[x] = sum * invW;
    for (let y = 1; y < h; y++) {
      const addY = (y + radius) % h;
      const remY = ((y - radius - 1) % h + h) % h;
      sum += tmp[addY * w + x] - tmp[remY * w + x];
      dst[y * w + x] = sum * invW;
    }
  }
}

export function hexToRgbArray(hex) {
  if (typeof hex !== 'string') return [242, 236, 224];
  let clean = hex.trim().replace(/^#/, '');
  if (clean.length === 3) {
    clean = clean[0] + clean[0] + clean[1] + clean[1] + clean[2] + clean[2];
  }
  if (clean.length !== 6) return [242, 236, 224];
  const n = parseInt(clean, 16);
  if (!Number.isFinite(n)) return [242, 236, 224];
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function rgbArrayToHex(rgb) {
  if (!Array.isArray(rgb) || rgb.length < 3) return '#f2ece0';
  const toH = (v) => clampByte(v).toString(16).padStart(2, '0');
  return `#${toH(rgb[0])}${toH(rgb[1])}${toH(rgb[2])}`;
}

export const DEFAULT_CREATOR_RECIPE = {
  weaveType: 'plain',      // 'plain' | 'linen_slub' | 'twill' | 'twill_31' | 'basket' | 'burlap' | 'primed_gesso' | 'weathered' | 'felt_paper'
  warpFreq: 30,            // cycles per tile (quantized to weave period for seamless wrap)
  weftFreq: 30,            // cycles per tile
  lockFreq: true,
  threadWidth: 0.78,       // 0.22..1.04 (controls thread gap/pinholes)
  threadProfile: 0.58,     // 0.25..1.40 (cylinder fullness)
  overUnderDepth: 0.58,    // 0..1 (crossing tuck shadow & rise)
  warpWeftBias: 0.04,      // -0.5..0.5
  twistPly: 0.28,          // 0..1 (helical yarn ply strands)

  wobbleAmp: 0.22,         // 0..1 (domain warping)
  slubWarp: 0.26,          // 0..1 (lengthwise warp thickness variation)
  slubWeft: 0.18,          // 0..1 (lengthwise weft thickness variation)
  spacingJitter: 0.16,     // 0..1 (organic reed spacing variation)
  skipFlaws: 1,            // 0..10 (missed/doubled float weave mistakes)
  snagThreads: 1,          // 0..8 (pulled/loose snagged yarn)
  loomSeam: 0.12,          // 0..1 (subtle reed beat / seam line)
  strayFibers: 0.26,       // 0..1 (curved stray cotton/flax hairs)
  napFuzz: 0.28,           // 0..1 (soft surface fuzz halo)
  chaffFlecks: 0.18,       // 0..1 (subtle organic seed/hull flecks)

  gessoFill: 0.24,         // 0..1 (valley primer fill & bead preservation)
  gessoUneven: 0.08,       // 0..1 (distressed patchy primer wear)
  valleyDepth: 0.52,       // 0.1..1 (cavity occlusion & deep gap contrast)
  toothGrain: 0.28,        // 0..1 (micro gesso pebble & stipple grit)
  baseColor: '#efe9dc',
  colorVar: 0.28,          // 0..1 (per-thread warm/cool yarn variation)
  reliefGain: 1.05,        // 0.25..2.0 (normal slope & highlight depth)
  invertHeight: false,

  slip: 0.28,
  relief: 0.68,
  channel: 0.44,
  absorb: 0.52,
  sizing: 0.58,
  scale: 240,
  bgOpacity: 0.70,
  biomeMix: 0.34,
  allowRotate: 0.0,
  seed: 2049
};

export const CREATOR_TEMPLATES = {
  cotton_duck: {
    id: 'cotton_duck',
    category: 'canvas',
    label: 'COTTON DUCK 8OZ',
    hint: 'Uniform tight 1x1 cotton duck portrait weave with light matte primer and subtle reed mark.',
    recipe: {
      weaveType: 'plain',
      warpFreq: 36,
      weftFreq: 36,
      lockFreq: true,
      threadWidth: 0.88,
      threadProfile: 0.48,
      overUnderDepth: 0.52,
      warpWeftBias: 0.05,
      twistPly: 0.22,
      wobbleAmp: 0.12,
      slubWarp: 0.12,
      slubWeft: 0.10,
      spacingJitter: 0.08,
      skipFlaws: 0,
      snagThreads: 0,
      loomSeam: 0.24,
      strayFibers: 0.14,
      napFuzz: 0.18,
      chaffFlecks: 0.06,
      gessoFill: 0.34,
      gessoUneven: 0.04,
      valleyDepth: 0.42,
      toothGrain: 0.32,
      baseColor: '#f3f1ec',
      colorVar: 0.14,
      reliefGain: 0.95,
      invertHeight: false,
      slip: 0.36,
      relief: 0.58,
      channel: 0.38,
      absorb: 0.44,
      sizing: 0.72,
      scale: 210,
      bgOpacity: 0.66,
      biomeMix: 0.28,
      allowRotate: 0.0,
      seed: 1408
    }
  },
  primed_gesso: {
    id: 'primed_gesso',
    category: 'canvas',
    label: 'HEAVY GESSO 14OZ',
    hint: 'Double-primed acrylic gesso canvas: filled deep valleys, crisp beaded crowns, chalky tooth.',
    recipe: {
      weaveType: 'primed_gesso',
      warpFreq: 24,
      weftFreq: 24,
      lockFreq: true,
      threadWidth: 0.90,
      threadProfile: 0.42,
      overUnderDepth: 0.46,
      warpWeftBias: 0.10,
      twistPly: 0.14,
      wobbleAmp: 0.14,
      slubWarp: 0.16,
      slubWeft: 0.12,
      spacingJitter: 0.10,
      skipFlaws: 0,
      snagThreads: 0,
      loomSeam: 0.08,
      strayFibers: 0.08,
      napFuzz: 0.12,
      chaffFlecks: 0.08,
      gessoFill: 0.68,
      gessoUneven: 0.10,
      valleyDepth: 0.36,
      toothGrain: 0.64,
      baseColor: '#f7f6f2',
      colorVar: 0.08,
      reliefGain: 1.28,
      invertHeight: false,
      slip: 0.38,
      relief: 0.72,
      channel: 0.34,
      absorb: 0.36,
      sizing: 0.82,
      scale: 256,
      bgOpacity: 0.68,
      biomeMix: 0.24,
      allowRotate: 0.0,
      seed: 3114
    }
  },
  slub_linen: {
    id: 'slub_linen',
    category: 'canvas',
    label: 'SLUBBED BELGIAN LINEN',
    hint: 'Hand-loomed ecru Belgian flax with irregular slubs, pulled loose yarn, and crisp natural tooth.',
    recipe: {
      weaveType: 'linen_slub',
      warpFreq: 28,
      weftFreq: 28,
      lockFreq: true,
      threadWidth: 0.76,
      threadProfile: 0.62,
      overUnderDepth: 0.68,
      warpWeftBias: 0.08,
      twistPly: 0.42,
      wobbleAmp: 0.28,
      slubWarp: 0.72,
      slubWeft: 0.38,
      spacingJitter: 0.28,
      skipFlaws: 2,
      snagThreads: 2,
      loomSeam: 0.18,
      strayFibers: 0.42,
      napFuzz: 0.38,
      chaffFlecks: 0.44,
      gessoFill: 0.14,
      gessoUneven: 0.06,
      valleyDepth: 0.62,
      toothGrain: 0.22,
      baseColor: '#e8e0cf',
      colorVar: 0.44,
      reliefGain: 1.18,
      invertHeight: false,
      slip: 0.22,
      relief: 0.78,
      channel: 0.56,
      absorb: 0.66,
      sizing: 0.48,
      scale: 248,
      bgOpacity: 0.74,
      biomeMix: 0.36,
      allowRotate: 0.0,
      seed: 4209
    }
  },
  basket_panama: {
    id: 'basket_panama',
    category: 'canvas',
    label: 'PANAMA BASKET 2X2',
    hint: 'Double-thread 2x2 gallery basket duck with deep checkered pockets that hold thick impasto.',
    recipe: {
      weaveType: 'basket',
      warpFreq: 32,
      weftFreq: 32,
      lockFreq: true,
      threadWidth: 0.84,
      threadProfile: 0.56,
      overUnderDepth: 0.74,
      warpWeftBias: 0.00,
      twistPly: 0.34,
      wobbleAmp: 0.18,
      slubWarp: 0.22,
      slubWeft: 0.20,
      spacingJitter: 0.14,
      skipFlaws: 1,
      snagThreads: 0,
      loomSeam: 0.06,
      strayFibers: 0.22,
      napFuzz: 0.28,
      chaffFlecks: 0.12,
      gessoFill: 0.22,
      gessoUneven: 0.05,
      valleyDepth: 0.64,
      toothGrain: 0.26,
      baseColor: '#ede7d9',
      colorVar: 0.22,
      reliefGain: 1.24,
      invertHeight: false,
      slip: 0.24,
      relief: 0.80,
      channel: 0.54,
      absorb: 0.58,
      sizing: 0.56,
      scale: 236,
      bgOpacity: 0.72,
      biomeMix: 0.28,
      allowRotate: 0.0,
      seed: 5512
    }
  },
  burlap: {
    id: 'burlap',
    category: 'canvas',
    label: 'COARSE BURLAP / JUTE',
    hint: 'Heavy coarse jute fibers with wide open pinholes, stray hairs, and rugged absorbent snag.',
    recipe: {
      weaveType: 'burlap',
      warpFreq: 16,
      weftFreq: 16,
      lockFreq: true,
      threadWidth: 0.56,
      threadProfile: 0.74,
      overUnderDepth: 0.84,
      warpWeftBias: 0.02,
      twistPly: 0.76,
      wobbleAmp: 0.42,
      slubWarp: 0.64,
      slubWeft: 0.60,
      spacingJitter: 0.48,
      skipFlaws: 3,
      snagThreads: 2,
      loomSeam: 0.10,
      strayFibers: 0.78,
      napFuzz: 0.72,
      chaffFlecks: 0.64,
      gessoFill: 0.02,
      gessoUneven: 0.04,
      valleyDepth: 0.92,
      toothGrain: 0.30,
      baseColor: '#cbb792',
      colorVar: 0.58,
      reliefGain: 1.48,
      invertHeight: false,
      slip: 0.12,
      relief: 0.92,
      channel: 0.72,
      absorb: 0.90,
      sizing: 0.22,
      scale: 280,
      bgOpacity: 0.78,
      biomeMix: 0.42,
      allowRotate: 0.0,
      seed: 6781
    }
  },
  weathered_canvas: {
    id: 'weathered_canvas',
    category: 'canvas',
    label: 'DISTRESSED GESSO',
    hint: 'Patchy worn primer over raw grey-ochre weave; uneven absorbency & dramatic dry-brush breakup.',
    recipe: {
      weaveType: 'weathered',
      warpFreq: 32,
      weftFreq: 32,
      lockFreq: true,
      threadWidth: 0.82,
      threadProfile: 0.54,
      overUnderDepth: 0.62,
      warpWeftBias: 0.02,
      twistPly: 0.30,
      wobbleAmp: 0.32,
      slubWarp: 0.34,
      slubWeft: 0.30,
      spacingJitter: 0.24,
      skipFlaws: 2,
      snagThreads: 1,
      loomSeam: 0.34,
      strayFibers: 0.34,
      napFuzz: 0.30,
      chaffFlecks: 0.30,
      gessoFill: 0.38,
      gessoUneven: 0.82,
      valleyDepth: 0.78,
      toothGrain: 0.52,
      baseColor: '#dedad2',
      colorVar: 0.36,
      reliefGain: 1.32,
      invertHeight: false,
      slip: 0.26,
      relief: 0.76,
      channel: 0.52,
      absorb: 0.62,
      sizing: 0.46,
      scale: 288,
      bgOpacity: 0.76,
      biomeMix: 0.55,
      allowRotate: 0.0,
      seed: 7823
    }
  },
  twill_custom: {
    id: 'twill_custom',
    category: 'canvas',
    label: 'HEAVY TWILL 2/2',
    hint: 'Crisp diagonal 2/2 herringbone/twill weave with strong directional wicking ribs.',
    recipe: {
      weaveType: 'twill',
      warpFreq: 28,
      weftFreq: 28,
      lockFreq: true,
      threadWidth: 0.86,
      threadProfile: 0.58,
      overUnderDepth: 0.68,
      warpWeftBias: 0.06,
      twistPly: 0.36,
      wobbleAmp: 0.16,
      slubWarp: 0.20,
      slubWeft: 0.18,
      spacingJitter: 0.12,
      skipFlaws: 1,
      snagThreads: 0,
      loomSeam: 0.10,
      strayFibers: 0.26,
      napFuzz: 0.36,
      chaffFlecks: 0.14,
      gessoFill: 0.18,
      gessoUneven: 0.06,
      valleyDepth: 0.58,
      toothGrain: 0.24,
      baseColor: '#e5dfd2',
      colorVar: 0.26,
      reliefGain: 1.15,
      invertHeight: false,
      slip: 0.20,
      relief: 0.76,
      channel: 0.62,
      absorb: 0.82,
      sizing: 0.30,
      scale: 224,
      bgOpacity: 0.72,
      biomeMix: 0.32,
      allowRotate: 0.0,
      seed: 8911
    }
  },
  felt_paper_custom: {
    id: 'felt_paper_custom',
    category: 'paper',
    label: 'PRESSED FELT PAPER',
    hint: 'Organic non-woven cotton felt paper with subtle mold pattern and rich wet tooth.',
    recipe: {
      weaveType: 'felt_paper',
      warpFreq: 24,
      weftFreq: 24,
      lockFreq: true,
      threadWidth: 0.88,
      threadProfile: 0.44,
      overUnderDepth: 0.22,
      warpWeftBias: 0.00,
      twistPly: 0.12,
      wobbleAmp: 0.64,
      slubWarp: 0.32,
      slubWeft: 0.32,
      spacingJitter: 0.36,
      skipFlaws: 0,
      snagThreads: 0,
      loomSeam: 0.0,
      strayFibers: 0.56,
      napFuzz: 0.62,
      chaffFlecks: 0.34,
      gessoFill: 0.26,
      gessoUneven: 0.24,
      valleyDepth: 0.44,
      toothGrain: 0.72,
      baseColor: '#f3ede0',
      colorVar: 0.24,
      reliefGain: 1.00,
      invertHeight: false,
      slip: 0.24,
      relief: 0.60,
      channel: 0.26,
      absorb: 0.78,
      sizing: 0.38,
      scale: 340,
      bgOpacity: 0.64,
      biomeMix: 0.84,
      allowRotate: 1.0,
      seed: 9321
    }
  }
};

export function normalizeCreatorRecipe(raw) {
  const base = { ...DEFAULT_CREATOR_RECIPE };
  if (!raw || typeof raw !== 'object') return base;
  const num = (k, min, max, isInt = false) => {
    if (raw[k] !== undefined && Number.isFinite(Number(raw[k]))) {
      let v = Math.max(min, Math.min(max, Number(raw[k])));
      if (isInt) v = Math.round(v);
      base[k] = v;
    }
  };
  if (typeof raw.weaveType === 'string') base.weaveType = raw.weaveType;
  if (typeof raw.baseColor === 'string' && /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(raw.baseColor.trim())) {
    base.baseColor = raw.baseColor.trim();
  }
  if (raw.lockFreq !== undefined) base.lockFreq = !!raw.lockFreq;
  if (raw.invertHeight !== undefined) base.invertHeight = !!raw.invertHeight;

  num('warpFreq', 8, 72, true);
  num('weftFreq', 8, 72, true);
  if (base.lockFreq) base.weftFreq = base.warpFreq;
  num('threadWidth', 0.20, 1.05);
  num('threadProfile', 0.20, 1.50);
  num('overUnderDepth', 0.0, 1.0);
  num('warpWeftBias', -0.5, 0.5);
  num('twistPly', 0.0, 1.0);

  num('wobbleAmp', 0.0, 1.0);
  num('slubWarp', 0.0, 1.0);
  num('slubWeft', 0.0, 1.0);
  num('spacingJitter', 0.0, 1.0);
  num('skipFlaws', 0, 10, true);
  num('snagThreads', 0, 8, true);
  num('loomSeam', 0.0, 1.0);
  num('strayFibers', 0.0, 1.0);
  num('napFuzz', 0.0, 1.0);
  num('chaffFlecks', 0.0, 1.0);

  num('gessoFill', 0.0, 1.0);
  num('gessoUneven', 0.0, 1.0);
  num('valleyDepth', 0.08, 1.0);
  num('toothGrain', 0.0, 1.0);
  num('colorVar', 0.0, 1.0);
  num('reliefGain', 0.25, 2.0);

  num('slip', 0.0, 1.0);
  num('relief', 0.0, 1.0);
  num('channel', 0.0, 1.0);
  num('absorb', 0.0, 1.0);
  num('sizing', 0.0, 1.0);
  num('scale', 64, 800, true);
  num('bgOpacity', 0.0, 1.0);
  num('biomeMix', 0.0, 1.0);
  num('allowRotate', 0.0, 1.0);
  num('seed', 1, 999999, true);
  return base;
}

export function recipeToPhysicsPreset(recipeRaw, meta = {}) {
  const r = normalizeCreatorRecipe(recipeRaw);
  const tint = hexToRgbArray(r.baseColor);
  const absorb = clamp01(r.absorb);
  const sizing = clamp01(r.sizing);
  const relief = clamp01(r.relief);
  const channel = clamp01(r.channel);
  const slip = clamp01(r.slip);
  return {
    id: meta.id || 'created',
    category: meta.category || 'canvas',
    label: meta.label || 'CUSTOM CANVAS',
    hint: meta.hint || 'Procedural thread-level surface baked in Surface Creator.',
    slip,
    resist: clamp01(relief * 0.94),
    channel,
    relief,
    absorb,
    sizing,
    seepRate: clamp01(0.18 + absorb * 0.78 - sizing * 0.34),
    coarseness: clamp01(0.16 + relief * 0.72 + (1.0 - r.threadWidth) * 0.14),
    capillarity: clamp01(0.22 + absorb * 0.45 + channel * 0.35),
    sootSnag: clamp01(0.18 + relief * 0.68 + r.toothGrain * 0.16),
    backrun: clamp01(0.40 + sizing * 0.44),
    scale: r.scale,
    bgOpacity: r.bgOpacity,
    biomeMix: r.biomeMix,
    patchMix: meta.patchMix !== undefined ? meta.patchMix : 0.36,
    allowRotate: r.weaveType === 'felt_paper' ? 1.0 : (r.allowRotate || 0.0),
    scaleSpread: r.weaveType === 'felt_paper' ? 0.85 : 0.08,
    tint
  };
}

function quantizeFreqToPeriod(freq, period) {
  const p = Math.max(1, period | 0);
  const q = Math.max(p, Math.round(freq / p) * p);
  return q;
}

function getWeavePatternPeriod(weaveType) {
  if (weaveType === 'twill' || weaveType === 'twill_31' || weaveType === 'basket') return 4;
  return 2;
}

function sampleOverUnderPattern(weaveType, ix, iy) {
  switch (weaveType) {
    case 'twill':
      return (((ix + iy) & 3) < 2) ? 1.0 : 0.0;
    case 'twill_31':
      return (((ix + iy) & 3) < 3) ? 1.0 : 0.0;
    case 'basket':
      return ((((ix >> 1) + (iy >> 1)) & 1) === 0) ? 1.0 : 0.0;
    default:
      return (((ix + iy) & 1) === 0) ? 1.0 : 0.0;
  }
}

/**
 * Generates seamless toroidal Color (Albedo), Map (Height/Normals/Cavity), and Pore (Fibers/OpenPores/Matrix/Relief) RGBA buffers.
 */
export function synthesizeCreatorSurface(recipeInput, opts = {}) {
  const tStart = performance.now();
  const r = normalizeCreatorRecipe(recipeInput);
  const res = opts.res || 512;
  const len = res * res;
  const invRes = 1.0 / res;
  const seed = ((opts.seed !== undefined ? opts.seed : r.seed) | 0) || 2049;

  const period = getWeavePatternPeriod(r.weaveType);
  const nWarp = quantizeFreqToPeriod(r.warpFreq, period);
  const nWeft = quantizeFreqToPeriod(r.lockFreq ? r.warpFreq : r.weftFreq, period);
  const isFeltPaper = r.weaveType === 'felt_paper';

  const heightBuf = new Float32Array(len);
  const crackBuf = new Float32Array(len);
  const fiberBuf = new Float32Array(len);
  const poreBuf = new Float32Array(len);
  const rawAlR = new Float32Array(len);
  const rawAlG = new Float32Array(len);
  const rawAlB = new Float32Array(len);

  // Per-thread arrays (zero-sum spacing offsets for seamless toroidal wrapping)
  const buildThreadArrays = (count, tSeed, jitAmt, slubAmt, skipCount) => {
    const offset = new Float32Array(count);
    const widthMul = new Float32Array(count);
    const tone = new Float32Array(count);
    const skipMode = new Uint8Array(count); // 0=normal, 1=float over, 2=double/bunched

    let meanOff = 0;
    for (let i = 0; i < count; i++) {
      const o = (hash1(i * 5 + 1, tSeed) - 0.5) * jitAmt * 0.44;
      offset[i] = o;
      meanOff += o;
      widthMul[i] = 1.0 + (hash1(i * 5 + 2, tSeed) - 0.5) * (0.14 + slubAmt * 0.52);
      tone[i] = (hash1(i * 5 + 3, tSeed) - 0.5);
    }
    meanOff /= Math.max(1, count);
    for (let i = 0; i < count; i++) offset[i] -= meanOff;

    for (let k = 0; k < skipCount; k++) {
      const ti = Math.floor(hash1(k * 13 + 7, tSeed + 911) * count) % count;
      skipMode[ti] = (hash1(k * 13 + 9, tSeed + 911) < 0.55) ? 1 : 2;
      if (skipMode[ti] === 2) {
        widthMul[ti] *= 1.32;
      }
    }
    return { offset, widthMul, tone, skipMode };
  };

  const halfFlaws = r.skipFlaws;
  const warpFlaws = Math.ceil(halfFlaws * 0.55);
  const weftFlaws = Math.floor(halfFlaws * 0.45);
  const warpArr = buildThreadArrays(nWarp, seed + 101, r.spacingJitter, r.slubWarp, warpFlaws);
  const weftArr = buildThreadArrays(nWeft, seed + 203, r.spacingJitter, r.slubWeft, weftFlaws);

  // Seamless toroidal noise fields
  const gWarpU = buildNoiseGrid(4, 4, seed + 17);
  const gWarpV = buildNoiseGrid(4, 4, seed + 37);
  const gMidWobble = buildNoiseGrid(10, 10, seed + 59);
  const slubWarpCols = Math.max(4, Math.round(nWarp * 0.22));
  const slubWeftCols = Math.max(4, Math.round(nWeft * 0.22));
  const gSlubWarp = buildNoiseGrid(nWarp, slubWarpCols, seed + 73);
  const gSlubWeft = buildNoiseGrid(slubWeftCols, nWeft, seed + 89);
  const gGessoPatchA = buildNoiseGrid(4, 4, seed + 127);
  const gGessoPatchB = buildNoiseGrid(8, 8, seed + 149);
  const gToothA = buildNoiseGrid(48, 48, seed + 193);
  const gToothB = buildNoiseGrid(96, 96, seed + 223);
  const gFuzz = buildNoiseGrid(64, 64, seed + 257);

  // Reed / seam location
  const seamPos = 0.18 + hash1(3, seed + 409) * 0.64;
  const seamWidth = 0.016 + (1.0 - r.loomSeam) * 0.01;
  const [baseR, baseG, baseB] = hexToRgbArray(r.baseColor);
  const bR01 = baseR / 255.0;
  const bG01 = baseG / 255.0;
  const bB01 = baseB / 255.0;

  const wobbleScale = (isFeltPaper ? 0.060 : 0.014) * r.wobbleAmp;
  const hasWobble = wobbleScale > 1e-5;
  const hasSeam = r.loomSeam > 0.01;
  const hasSlubWarp = r.slubWarp > 0.01;
  const hasSlubWeft = r.slubWeft > 0.01;
  const hasFuzz = r.napFuzz > 0.01;
  const hasPly = r.twistPly > 0.01;
  const hasUneven = r.gessoUneven > 0.01;
  const hasWarpFlaw = warpFlaws > 0;
  const hasWeftFlaw = weftFlaws > 0;
  const profExp = Math.max(0.22, r.threadProfile * 0.65);
  const twoPi = Math.PI * 2.0;
  const halfWBase = r.threadWidth * 0.50;
  const invNWarp = 1.0 / nWarp;
  const invNWeft = 1.0 / nWeft;
  const fuzzGain = r.napFuzz * 0.26;
  const plyAmp = r.twistPly * 0.22;
  const underDepth = r.overUnderDepth * 0.58;
  const warpBiasPos = 1.0 + r.warpWeftBias * 0.45;
  const warpBiasNeg = 1.0 - r.warpWeftBias * 0.45;
  const warpOff = warpArr.offset;
  const warpWM = warpArr.widthMul;
  const warpTone = warpArr.tone;
  const warpSkip = warpArr.skipMode;
  const weftOff = weftArr.offset;
  const weftWM = weftArr.widthMul;
  const weftTone = weftArr.tone;
  const weftSkip = weftArr.skipMode;

  for (let y = 0; y < res; y++) {
    const v = y * invRes;
    const row = y * res;

    for (let x = 0; x < res; x++) {
      const u = x * invRes;
      const idx = row + x;

      const macroPatch = (hasUneven || isFeltPaper)
        ? (sampleGridToroidal(gGessoPatchA, u, v, 4, 4) * 0.64 + sampleGridToroidal(gGessoPatchB, u, v, 8, 8) * 0.36)
        : 0.5;

      const midWob = (hasWobble || hasUneven || isFeltPaper)
        ? sampleGridToroidal(gMidWobble, u, v, 10, 10)
        : 0.5;

      let wu = u;
      let wv = v;
      if (hasWobble) {
        const duWob = (sampleGridToroidal(gWarpU, u, v, 4, 4) - 0.5) * 0.72 + (midWob - 0.5) * 0.28;
        const dvWob = (sampleGridToroidal(gWarpV, u, v, 4, 4) - 0.5) * 0.72 + (midWob - 0.5) * 0.28;
        wu = u + duWob * wobbleScale;
        if (wu < 0) wu += 1.0; else if (wu >= 1.0) wu -= 1.0;
        wv = v + dvWob * wobbleScale;
        if (wv < 0) wv += 1.0; else if (wv >= 1.0) wv -= 1.0;
      }

      // Subtle vertical loom reed / tension seam
      let seamMask = 0.0;
      if (hasSeam) {
        let dSeam = Math.abs(wu - seamPos);
        if (dSeam > 0.5) dSeam = 1.0 - dSeam;
        if (dSeam < seamWidth) {
          seamMask = smoothstep(seamWidth, 0.0, dSeam) * r.loomSeam;
          const sign = (wu - seamPos) >= 0 ? 1.0 : -1.0;
          wu -= sign * seamMask * 0.0045;
          if (wu < 0) wu += 1.0; else if (wu >= 1.0) wu -= 1.0;
        }
      }

      const gx = wu * nWarp;
      const gy = wv * nWeft;
      const ix0 = gx | 0;
      const iy0 = gy | 0;
      const ix = ix0 >= nWarp ? ix0 % nWarp : ix0;
      const iy = iy0 >= nWeft ? iy0 % nWeft : iy0;

      const fx = (gx - ix0) - 0.5 + warpOff[ix];
      const fy = (gy - iy0) - 0.5 + weftOff[iy];

      let halfW_x = halfWBase * warpWM[ix];
      if (hasSlubWarp) {
        halfW_x *= 1.0 + (sampleGridToroidal(gSlubWarp, ix * invNWarp, wv, nWarp, slubWarpCols) - 0.5) * r.slubWarp * 0.85;
      }
      if (halfW_x < 0.14) halfW_x = 0.14; else if (halfW_x > 0.62) halfW_x = 0.62;

      let halfW_y = halfWBase * weftWM[iy];
      if (hasSlubWeft) {
        halfW_y *= 1.0 + (sampleGridToroidal(gSlubWeft, wu, iy * invNWeft, slubWeftCols, nWeft) - 0.5) * r.slubWeft * 0.85;
      }
      if (halfW_y < 0.14) halfW_y = 0.14; else if (halfW_y > 0.62) halfW_y = 0.62;

      const dx = (fx < 0 ? -fx : fx) / halfW_x;
      const dy = (fy < 0 ? -fy : fy) / halfW_y;

      let cx = dx < 1.0 ? Math.pow(1.0 - dx * dx, profExp) : 0.0;
      let cy = dy < 1.0 ? Math.pow(1.0 - dy * dy, profExp) : 0.0;

      const tooth = sampleGridToroidal(gToothA, u, v, 48, 48) * 0.62 + sampleGridToroidal(gToothB, u, v, 96, 96) * 0.38;
      const fuzzN = (hasFuzz || isFeltPaper || r.colorVar > 0.01) ? sampleGridToroidal(gFuzz, wu, wv, 64, 64) : 0.5;

      if (hasFuzz) {
        if (dx > 0.72 && dx < 1.45) {
          const haloX = Math.exp(-(dx - 0.72) * 3.8) * fuzzN * fuzzGain;
          if (haloX > cx) cx = haloX;
        }
        if (dy > 0.72 && dy < 1.45) {
          const haloY = Math.exp(-(dy - 0.72) * 3.8) * fuzzN * fuzzGain;
          if (haloY > cy) cy = haloY;
        }
      }

      if (hasPly && (cx > 0.005 || cy > 0.005)) {
        if (cx > 0.005) {
          const plyX = Math.sin((wv * nWeft * 1.45 + fx * 2.2) * twoPi) * 0.5 + 0.5;
          cx *= (1.0 - plyAmp) + plyX * plyAmp;
        }
        if (cy > 0.005) {
          const plyY = Math.sin((wu * nWarp * 1.45 - fy * 2.2) * twoPi) * 0.5 + 0.5;
          cy *= (1.0 - plyAmp) + plyY * plyAmp;
        }
      }

      let isWarpOver = sampleOverUnderPattern(r.weaveType, ix, iy);
      if (hasWarpFlaw && warpSkip[ix] === 1) {
        if ((((iy / 3) | 0) + ix) & 1 ^ 1) isWarpOver = 1.0;
      } else if (hasWeftFlaw && weftSkip[iy] === 1) {
        if ((((ix / 3) | 0) + iy) & 1 ^ 1) isWarpOver = 0.0;
      }

      const dipWarp = 1.0 - underDepth * (1.0 - isWarpOver) * smoothstep(0.0, 0.85, cy);
      const dipWeft = 1.0 - underDepth * isWarpOver * smoothstep(0.0, 0.85, cx);

      const hWarp = cx * dipWarp * warpBiasPos;
      const hWeft = cy * dipWeft * warpBiasNeg;

      let weaveH;
      let threadCover;
      if (isFeltPaper) {
        const feltBase = macroPatch * 0.28 + midWob * 0.34 + fuzzN * 0.24 + tooth * 0.14;
        const subtleWeave = (hWarp > hWeft ? hWarp : hWeft) * 0.26 + (hWarp * hWeft) * 0.10;
        weaveH = feltBase * 0.72 + subtleWeave;
        threadCover = clamp01(0.42 + weaveH * 0.58);
      } else {
        weaveH = (hWarp > hWeft ? hWarp : hWeft) * 0.82 + (hWarp * hWeft) * 0.18;
        threadCover = clamp01(cx > cy ? cx : cy);
      }

      // Open pinhole / valley gap between warp & weft
      const pinhole = 1.0 - threadCover;

      // Layer 4: Gesso Primer Valley Fill & Distressed Patch Wear
      let gessoCover = r.gessoFill;
      if (hasUneven) {
        const wornMask = smoothstep(0.28, 0.74, macroPatch + (midWob - 0.5) * 0.32);
        gessoCover = clamp01(gessoCover * (1.0 - r.gessoUneven * 0.82) + wornMask * r.gessoUneven * 0.92);
      }

      // Gesso fills valleys upward without erasing proud bead crowns
      const gessoFloor = gessoCover * 0.56;
      let h = weaveH + (gessoFloor > weaveH ? (gessoFloor - weaveH) * 0.84 : 0.0);

      // Seam depression/compression
      h -= seamMask * 0.08;

      // Micro tooth grain & gesso stipple
      const crownMask = smoothstep(0.22, 0.85, h);
      h += (tooth - 0.5) * (0.08 + r.toothGrain * 0.22) * (0.35 + 0.65 * crownMask);
      if (hasFuzz) h += (fuzzN - 0.5) * r.napFuzz * 0.09;

      // Valley AO / dark shadow crevices
      const valleyShadow = smoothstep(0.55, 0.02, weaveH) * r.valleyDepth;
      const openPore = clamp01(pinhole * (1.0 - gessoCover * 0.82) * 0.85 + valleyShadow * 0.25);

      // Yarn color shading (thread tone + slub warmth + gesso chalk whitening)
      const domTone = hWarp >= hWeft ? warpTone[ix] : weftTone[iy];
      const yarnToneShift = domTone * r.colorVar * 0.16 + (fuzzN - 0.5) * r.colorVar * 0.06;
      const warmTint = domTone * r.colorVar * 0.04;

      // Gesso mixes brighter matte chalk on high/filled spots; weathered patches darken valleys
      const gessoLift = gessoCover * 0.11;
      const patchShade = 1.0 - (hasUneven ? r.gessoUneven * (1.0 - macroPatch) * 0.18 : 0.0) + gessoLift;
      const creviceDarken = 1.0 - valleyShadow * (0.28 * (1.0 - gessoCover * 0.55)) - seamMask * 0.08;

      const alMul = patchShade * creviceDarken + yarnToneShift;
      rawAlR[idx] = clamp01(bR01 * alMul + warmTint * 0.6);
      rawAlG[idx] = clamp01(bG01 * alMul + warmTint * 0.15);
      rawAlB[idx] = clamp01(bB01 * alMul - warmTint * 0.5);

      heightBuf[idx] = h;
      crackBuf[idx] = clamp01(valleyShadow * 0.85 * (1.0 - gessoCover * 0.62));
      fiberBuf[idx] = clamp01(threadCover * 0.68 + h * 0.22 + fuzzN * r.napFuzz * 0.25);
      poreBuf[idx] = openPore;
    }
  }

  // Layer 2B: Snagged / Pulled Loose Threads (wavy proud filaments across weave)
  if (r.snagThreads > 0 && !isFeltPaper) {
    const snagSeed = seed + 617;
    for (let s = 0; s < r.snagThreads; s++) {
      const vertical = hash1(s * 9 + 1, snagSeed) < 0.72;
      const baseCoord = hash1(s * 9 + 2, snagSeed) * res;
      const startT = hash1(s * 9 + 3, snagSeed) * res;
      const spanPx = res * (0.24 + hash1(s * 9 + 4, snagSeed) * 0.36);
      const ampPx = 1.5 + hash1(s * 9 + 5, snagSeed) * 4.5;
      const freqWave = 1.0 + hash1(s * 9 + 6, snagSeed) * 2.5;
      const thick = Math.max(0.9, (res / 512.0) * (1.45 + hash1(s * 9 + 7, snagSeed) * 1.1));
      const steps = Math.max(24, Math.round(spanPx * 1.3));

      for (let k = 0; k <= steps; k++) {
        const uStep = k / steps;
        const taper = Math.sin(uStep * Math.PI);
        const wobble = Math.sin(uStep * Math.PI * 2.0 * freqWave + s * 1.7) * ampPx * taper
          + Math.sin(uStep * Math.PI * 5.0 * freqWave) * (ampPx * 0.28) * taper;
        const mainPos = startT + uStep * spanPx;
        const crossPos = baseCoord + wobble;
        const cx = vertical ? crossPos : mainPos;
        const cy = vertical ? mainPos : crossPos;

        const radBound = Math.ceil(thick + 2.2);
        const icx = Math.round(cx);
        const icy = Math.round(cy);

        for (let oy = -radBound; oy <= radBound; oy++) {
          let py = (icy + oy) % res;
          if (py < 0) py += res;
          const pRow = py * res;
          for (let ox = -radBound; ox <= radBound; ox++) {
            const dist = Math.hypot(ox, oy);
            // Cast subtle drop-shadow offset down-right
            const shDist = Math.hypot(ox - thick * 0.85, oy - thick * 0.85);
            let px = (icx + ox) % res;
            if (px < 0) px += res;
            const idx = pRow + px;

            if (shDist < thick + 0.9) {
              const shMask = smoothstep(thick + 0.9, thick * 0.1, shDist) * 0.18 * taper;
              rawAlR[idx] *= (1.0 - shMask);
              rawAlG[idx] *= (1.0 - shMask);
              rawAlB[idx] *= (1.0 - shMask);
            }
            if (dist <= thick + 0.8) {
              const m = smoothstep(thick + 0.8, 0.0, dist) * (0.65 + 0.35 * taper);
              heightBuf[idx] = Math.max(heightBuf[idx], 0.92 * m + heightBuf[idx] * (1.0 - m) + 0.16 * m);
              const yarnBright = Math.min(1.0, bR01 * 1.07);
              const yarnBrightG = Math.min(1.0, bG01 * 1.06);
              const yarnBrightB = Math.min(1.0, bB01 * 1.04);
              rawAlR[idx] = rawAlR[idx] * (1.0 - m * 0.82) + yarnBright * (m * 0.82);
              rawAlG[idx] = rawAlG[idx] * (1.0 - m * 0.82) + yarnBrightG * (m * 0.82);
              rawAlB[idx] = rawAlB[idx] * (1.0 - m * 0.82) + yarnBrightB * (m * 0.82);
              fiberBuf[idx] = Math.max(fiberBuf[idx], 0.92 * m);
            }
          }
        }
      }
    }
  }

  // Layer 3A: Stray Micro-Fibers / Fuzzy Lint Hairs
  if (r.strayFibers > 0.02) {
    const fibSeed = seed + 733;
    const count = Math.round(r.strayFibers * (res >= 512 ? 95 : 55));
    const scalePx = res / 512.0;
    for (let i = 0; i < count; i++) {
      const sx = hash1(i * 7 + 1, fibSeed) * res;
      const sy = hash1(i * 7 + 2, fibSeed) * res;
      const ang = hash1(i * 7 + 3, fibSeed) * twoPi;
      const fibLen = (6.0 + hash1(i * 7 + 4, fibSeed) * 14.0) * scalePx;
      const curve = (hash1(i * 7 + 5, fibSeed) - 0.5) * 6.0 * scalePx;
      const tone = hash1(i * 7 + 6, fibSeed);
      const isLight = tone > 0.42;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const nx = -sa;
      const ny = ca;
      const steps = Math.max(6, Math.round(fibLen));

      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const arc = Math.sin(t * Math.PI) * curve;
        const fx = sx + ca * fibLen * t + nx * arc;
        const fy = sy + sa * fibLen * t + ny * arc;
        let px = Math.round(fx) % res;
        if (px < 0) px += res;
        let py = Math.round(fy) % res;
        if (py < 0) py += res;
        const idx = py * res + px;
        const taper = Math.sin(t * Math.PI);
        const alpha = (0.28 + 0.34 * taper) * Math.min(1.0, r.strayFibers * 1.15);
        if (isLight) {
          rawAlR[idx] = rawAlR[idx] * (1.0 - alpha) + Math.min(1.0, bR01 * 1.10) * alpha;
          rawAlG[idx] = rawAlG[idx] * (1.0 - alpha) + Math.min(1.0, bG01 * 1.09) * alpha;
          rawAlB[idx] = rawAlB[idx] * (1.0 - alpha) + Math.min(1.0, bB01 * 1.07) * alpha;
          heightBuf[idx] += 0.045 * alpha;
        } else {
          rawAlR[idx] = rawAlR[idx] * (1.0 - alpha) + (bR01 * 0.56) * alpha;
          rawAlG[idx] = rawAlG[idx] * (1.0 - alpha) + (bG01 * 0.52) * alpha;
          rawAlB[idx] = rawAlB[idx] * (1.0 - alpha) + (bB01 * 0.48) * alpha;
          heightBuf[idx] += 0.025 * alpha;
        }
        fiberBuf[idx] = Math.min(1.0, fiberBuf[idx] + 0.35 * alpha);
      }
    }
  }

  // Layer 3B: Botanical Flax Chaff / Seed Hull Flecks
  if (r.chaffFlecks > 0.02) {
    const chSeed = seed + 887;
    const count = Math.round(r.chaffFlecks * (res >= 512 ? 110 : 60));
    const scalePx = res / 512.0;
    for (let i = 0; i < count; i++) {
      const cx = Math.round(hash1(i * 6 + 1, chSeed) * res) % res;
      const cy = Math.round(hash1(i * 6 + 2, chSeed) * res) % res;
      const rad = Math.max(0.7, (0.75 + hash1(i * 6 + 3, chSeed) * 1.25) * scalePx);
      const tone = hash1(i * 6 + 4, chSeed);
      const fr = tone < 0.65 ? 0.36 + tone * 0.25 : 0.64;
      const fg = tone < 0.65 ? 0.28 + tone * 0.20 : 0.48;
      const fb = tone < 0.65 ? 0.20 + tone * 0.14 : 0.30;
      const rb = Math.ceil(rad);
      for (let dy = -rb; dy <= rb; dy++) {
        let py = (cy + dy) % res;
        if (py < 0) py += res;
        for (let dx = -rb; dx <= rb; dx++) {
          const d = Math.hypot(dx, dy);
          if (d > rad + 0.4) continue;
          let px = (cx + dx) % res;
          if (px < 0) px += res;
          const idx = py * res + px;
          const m = smoothstep(rad + 0.4, 0.0, d) * 0.68;
          rawAlR[idx] = rawAlR[idx] * (1.0 - m) + fr * m;
          rawAlG[idx] = rawAlG[idx] * (1.0 - m) + fg * m;
          rawAlB[idx] = rawAlB[idx] * (1.0 - m) + fb * m;
          heightBuf[idx] += 0.03 * m;
        }
      }
    }
  }

  // Normalize heightbuf smoothly using percentile clip (1.2% .. 98.8%)
  const hist = new Uint32Array(256);
  let hMin = 1e9;
  let hMax = -1e9;
  for (let i = 0; i < len; i++) {
    const h = heightBuf[i];
    if (h < hMin) hMin = h;
    if (h > hMax) hMax = h;
  }
  const rawSpan = Math.max(1e-5, hMax - hMin);
  const scaleHist = 255.0 / rawSpan;
  for (let i = 0; i < len; i++) {
    hist[clampByte((heightBuf[i] - hMin) * scaleHist)]++;
  }
  const lowCut = Math.floor(len * 0.012);
  const highCut = Math.floor(len * 0.988);
  let acc = 0, bLow = 0, bHigh = 255;
  for (let b = 0; b < 256; b++) {
    acc += hist[b];
    if (acc >= lowCut) { bLow = b; break; }
  }
  acc = 0;
  for (let b = 255; b >= 0; b--) {
    acc += hist[b];
    if (acc >= (len - highCut)) { bHigh = b; break; }
  }
  const pLow = hMin + (bLow / 255.0) * rawSpan;
  const pHigh = Math.max(pLow + 1e-4, hMin + (bHigh / 255.0) * rawSpan);
  const invNorm = 1.0 / (pHigh - pLow);
  const invert = !!opts.invertHeight || !!r.invertHeight;
  for (let i = 0; i < len; i++) {
    let hn = clamp01((heightBuf[i] - pLow) * invNorm);
    if (invert) hn = 1.0 - hn;
    heightBuf[i] = hn;
  }

  // Compute Toroidal Sobel Normals & Pack All Three Maps
  const macroHeight = new Float32Array(len);
  const blurTmp = new Float32Array(len);
  boxBlurToroidal(heightBuf, macroHeight, blurTmp, res, res, Math.max(4, Math.round(res * 0.045)));

  const colorRgba = new Uint8Array(len * 4);
  const mapRgba = new Uint8Array(len * 4);
  const poreRgba = new Uint8Array(len * 4);
  const slopeGain = (2.4 * r.reliefGain) * (res < 512 ? 0.85 : 1.0);
  const shadeStrength = 0.22 * r.reliefGain;

  for (let y = 0; y < res; y++) {
    const yUp = y === 0 ? res - 1 : y - 1;
    const yDn = y === res - 1 ? 0 : y + 1;
    const rUp = yUp * res;
    const rMd = y * res;
    const rDn = yDn * res;

    for (let x = 0; x < res; x++) {
      const xL = x === 0 ? res - 1 : x - 1;
      const xR = x === res - 1 ? 0 : x + 1;
      const idx = rMd + x;
      const idx4 = idx * 4;

      const h = heightBuf[idx];
      const tl = heightBuf[rUp + xL];
      const tc = heightBuf[rUp + x];
      const trH = heightBuf[rUp + xR];
      const ml = heightBuf[rMd + xL];
      const mr = heightBuf[rMd + xR];
      const bl = heightBuf[rDn + xL];
      const bc = heightBuf[rDn + x];
      const br = heightBuf[rDn + xR];

      const gx = ((trH + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * 0.25 * slopeGain;
      const gy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + trH)) * 0.25 * slopeGain;

      const cavity = clamp01(Math.max(crackBuf[idx], smoothstep(0.46, 0.06, h) * 0.80));

      mapRgba[idx4] = clampByte(h * 255.0);
      mapRgba[idx4 + 1] = clampByte(clamp01(gx * 0.5 + 0.5) * 255.0);
      mapRgba[idx4 + 2] = clampByte(clamp01(gy * 0.5 + 0.5) * 255.0);
      mapRgba[idx4 + 3] = clampByte(cavity * 255.0);

      const fib = clamp01(fiberBuf[idx]);
      const openPore = clamp01(poreBuf[idx]);
      poreRgba[idx4] = clampByte(fib * 255.0);
      poreRgba[idx4 + 1] = clampByte(openPore * 255.0);
      poreRgba[idx4 + 2] = clampByte(clamp01(fib * 0.72 + (1.0 - openPore) * 0.28) * 255.0);
      poreRgba[idx4 + 3] = clampByte(clamp01(0.45 + (fib - 0.5) * 0.65 - cavity * 0.12) * 255.0);

      const ndotl = -gx * 0.65 - gy * 0.76;
      const hDetail = h - macroHeight[idx];
      const shade = clamp01(0.98 + ndotl * shadeStrength + hDetail * shadeStrength * 0.50 - cavity * 0.18 * r.valleyDepth);

      colorRgba[idx4] = clampByte(rawAlR[idx] * 255.0 * shade);
      colorRgba[idx4 + 1] = clampByte(rawAlG[idx] * 255.0 * shade);
      colorRgba[idx4 + 2] = clampByte(rawAlB[idx] * 255.0 * shade);
      colorRgba[idx4 + 3] = 255;
    }
  }

  const tEnd = performance.now();
  return {
    width: res,
    height: res,
    colorRgba,
    mapRgba,
    poreRgba,
    genMs: Math.round((tEnd - tStart) * 10) / 10
  };
}
