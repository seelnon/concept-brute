/**
 * Procedural Canvas, Paper & Panel/Mineral Surface Creator Engine
 *
 * Synthesizes 512x512 (or preview-res) seamlessly toroidal surface tiles:
 *   - Canvas Loom Mode: Warp/Weft weave + slubs, loom flaws, micro-fibers & gesso primer
 *   - Paper Mill Mode: Raw pulp blend (bast/cotton/bamboo/wood-chips/straw) -> Mold & Press
 *     -> Extraction (toroidal Sobel normals, open pores & sizing physics)
 *   - Panel & Stone Mode: Timber/Mineral/Glass Core Slab -> Trowel Gesso/Quartzite/Glaze
 *     Coating -> Crazing Cracks & Extraction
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

const _f32HalfBuf = new Float32Array(1);
const _u32HalfBuf = new Uint32Array(_f32HalfBuf.buffer);

function floatToHalfBits(val) {
  _f32HalfBuf[0] = val;
  const x = _u32HalfBuf[0];
  const sign = (x >>> 16) & 0x8000;
  let mantissa = x & 0x007fffff;
  const exp = (x >>> 23) & 0xff;
  if (exp === 0xff) {
    return mantissa ? (sign | 0x7e00) : (sign | 0x7c00);
  }
  const newExp = exp - 112;
  if (newExp >= 31) {
    return sign | 0x7c00;
  }
  if (newExp <= 0) {
    if (newExp < -10) return sign;
    mantissa = (mantissa | 0x00800000) >>> (1 - newExp);
    if (mantissa & 0x00001000) mantissa += 0x00002000;
    return sign | (mantissa >>> 13);
  }
  if (mantissa & 0x00001000) {
    mantissa += 0x00002000;
    if (mantissa & 0x00800000) {
      return sign | ((newExp + 1) << 10);
    }
  }
  return sign | (newExp << 10) | (mantissa >>> 13);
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

function buildVoronoiGrid(cells, seed) {
  const c = Math.max(4, cells | 0);
  const ptsX = new Float32Array(c * c);
  const ptsY = new Float32Array(c * c);
  const ptsTone = new Float32Array(c * c);
  for (let cy = 0; cy < c; cy++) {
    for (let cx = 0; cx < c; cx++) {
      const idx = cy * c + cx;
      ptsX[idx] = cx + 0.14 + hash2i(cx, cy, seed) * 0.72;
      ptsY[idx] = cy + 0.14 + hash2i(cx, cy, seed + 53) * 0.72;
      ptsTone[idx] = hash2i(cx, cy, seed + 131);
    }
  }
  return { cells: c, ptsX, ptsY, ptsTone };
}

function sampleVoronoiToroidal(grid, u, v) {
  const c = grid.cells;
  const px = ((u + 8.0) % 1.0) * c;
  const py = ((v + 8.0) % 1.0) * c;
  const gx = px | 0;
  const gy = py | 0;

  let d1Sq = 1e9;
  let d2Sq = 1e9;
  let cellTone = 0.5;
  const ptsX = grid.ptsX;
  const ptsY = grid.ptsY;
  const ptsTone = grid.ptsTone;

  for (let oy = -1; oy <= 1; oy++) {
    const wy = gy + oy;
    let ny = wy % c;
    if (ny < 0) ny += c;
    const shiftY = wy - ny;
    const rowOff = ny * c;
    for (let ox = -1; ox <= 1; ox++) {
      const wx = gx + ox;
      let nx = wx % c;
      if (nx < 0) nx += c;
      const shiftX = wx - nx;
      const idx = rowOff + nx;
      const dx = (ptsX[idx] + shiftX) - px;
      const dy = (ptsY[idx] + shiftY) - py;
      const dSq = dx * dx + dy * dy;
      if (dSq < d1Sq) {
        d2Sq = d1Sq;
        d1Sq = dSq;
        cellTone = ptsTone[idx];
      } else if (dSq < d2Sq) {
        d2Sq = dSq;
      }
    }
  }
  const f1 = Math.sqrt(d1Sq);
  return { f1, edge: Math.sqrt(d2Sq) - f1, tone: cellTone };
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
  surfaceFamily: 'canvas', // 'canvas' | 'paper' | 'other'

  // Canvas Loom Architecture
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

  // Paper Mill Architecture (Blend -> Mold & Press -> Extract)
  paperProcess: 'laid_su', // 'laid_su' | 'cold_press' | 'hot_press' | 'felt_blanket' | 'deckle_handmade'
  longBastFiber: 0.64,     // 0..1 (kozo / hemp / lokta silky curved fibers)
  finePulpCloud: 0.44,     // 0..1 (cotton / gampi / bamboo organic pulp flocculation)
  fiberCoarseness: 0.36,   // 0..1 (silky fine strands <-> chunky hemp/wood fiber gauge)
  fiberCurl: 0.42,         // 0..1 (vat-flow alignment <-> isotropic curl & tangle)
  strawChips: 0.14,        // 0..1 (straw, wood chips, bark & cardboard splinters)
  fleckSpecks: 0.22,       // 0..1 (botanical seed hulls & recycled rag flecks)
  pressPressure: 0.34,     // 0..1 (fluffy unpressed mat <-> hot-press calendered plate)
  toothDepth: 0.48,        // 0..1 (mold / cold-press / felt dimple depth)
  toothScale: 32,          // 12..68 (mold dimple & tuft grain frequency)
  laidRibs: 0.56,          // 0..1 (bamboo sugeta laid screen lines & chain marks)
  laidFreq: 38,            // 12..72 (screen rib count per tile)
  creaseWrinkles: 0.12,    // 0..1 (air-drying shrinkage crinkles & folds)
  pinholePores: 0.42,      // 0..1 (open micro-pores between matted fibers)

  // Panel / Wood / Stone / Glaze Architecture (Core Slab -> Coat & Crack -> Finish)
  panelCore: 'wood_grain', // 'wood_grain' | 'stone_slab' | 'cast_glass'
  woodRingFreq: 11,        // 4..36 (growth rings / mineral strata / ripple frequency)
  grainWarp: 0.44,         // 0..1 (cathedral arch swirl / marble vein distortion)
  woodFibers: 0.72,        // 0..1 (longitudinal timber vessels / schist streaks)
  vesselPores: 0.56,       // 0..1 (oak/walnut vessel pits / travertine pores)
  knotCount: 1,            // 0..6 (toroidal burl knots / mineral concretions)
  stoneFracture: 0.08,     // 0..1 (Voronoi stone cleavage & fractured mineral plates)
  coatThickness: 0.0,      // 0..1 (0 = raw slab, 0.4 = worn primer over grain, 1.0 = full trowel/glaze coat)
  coatColor: '#f1ede4',    // coating tint (chalk gesso / quartzite paste / celadon glaze)
  trowelStrokes: 0.24,     // 0..1 (sweeping spatula & palette knife impasto ridges)
  quartzGrit: 0.14,        // 0..1 (quartzite sand aggregate & chalk tooth)
  glazePolish: 0.18,       // 0..1 (self-leveling glaze smoothing & glass reflection)
  crackleWeb: 0.08,        // 0..1 (ceramic crazing / dried plaster fissures)
  crackleScale: 12,        // 6..34 (crazing crack cell density)

  baseColor: '#efe9dc',
  colorVar: 0.28,          // 0..1 (per-thread / fiber / grain warm-cool variation)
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
    hiddenFromMenu: true,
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
  },
  washi_kozo: {
    id: 'washi_kozo',
    category: 'paper',
    label: 'WASHI (KOZO BARK)',
    hint: 'Traditional Japanese mulberry paper with sweeping silky bast fibers on subtle bamboo su screen.',
    recipe: {
      surfaceFamily: 'paper',
      paperProcess: 'laid_su',
      longBastFiber: 0.78,
      finePulpCloud: 0.46,
      fiberCoarseness: 0.32,
      fiberCurl: 0.30,
      strawChips: 0.08,
      fleckSpecks: 0.18,
      pressPressure: 0.28,
      toothDepth: 0.34,
      toothScale: 26,
      laidRibs: 0.52,
      laidFreq: 42,
      creaseWrinkles: 0.10,
      pinholePores: 0.54,
      baseColor: '#f3ede0',
      colorVar: 0.30,
      valleyDepth: 0.38,
      reliefGain: 0.96,
      invertHeight: false,
      slip: 0.28,
      relief: 0.48,
      channel: 0.44,
      absorb: 0.80,
      sizing: 0.34,
      scale: 320,
      bgOpacity: 0.64,
      biomeMix: 0.78,
      allowRotate: 1.0,
      seed: 1011
    }
  },
  gampi_silk: {
    id: 'gampi_silk',
    category: 'paper',
    label: 'GAMPI SILK PAPER',
    hint: 'Fine-fibered, naturally crisp & translucent bast paper with tight silky satin tooth.',
    recipe: {
      surfaceFamily: 'paper',
      paperProcess: 'hot_press',
      longBastFiber: 0.44,
      finePulpCloud: 0.24,
      fiberCoarseness: 0.16,
      fiberCurl: 0.24,
      strawChips: 0.02,
      fleckSpecks: 0.08,
      pressPressure: 0.78,
      toothDepth: 0.18,
      toothScale: 44,
      laidRibs: 0.18,
      laidFreq: 54,
      creaseWrinkles: 0.06,
      pinholePores: 0.20,
      baseColor: '#f4efe2',
      colorVar: 0.18,
      valleyDepth: 0.26,
      reliefGain: 0.78,
      invertHeight: false,
      slip: 0.58,
      relief: 0.28,
      channel: 0.26,
      absorb: 0.38,
      sizing: 0.76,
      scale: 280,
      bgOpacity: 0.58,
      biomeMix: 0.74,
      allowRotate: 1.0,
      seed: 1129
    }
  },
  xuan_sheng: {
    id: 'xuan_sheng',
    category: 'paper',
    label: 'RAW XUAN (SHENG)',
    hint: 'Unsized Chinese wingceltis & straw laid sheet: bamboo screen ribs, cloudy soft pulp & rapid bleed.',
    recipe: {
      surfaceFamily: 'paper',
      paperProcess: 'laid_su',
      longBastFiber: 0.54,
      finePulpCloud: 0.64,
      fiberCoarseness: 0.28,
      fiberCurl: 0.48,
      strawChips: 0.10,
      fleckSpecks: 0.14,
      pressPressure: 0.22,
      toothDepth: 0.36,
      toothScale: 30,
      laidRibs: 0.74,
      laidFreq: 38,
      creaseWrinkles: 0.08,
      pinholePores: 0.68,
      baseColor: '#f5f0e4',
      colorVar: 0.24,
      valleyDepth: 0.42,
      reliefGain: 1.04,
      invertHeight: false,
      slip: 0.22,
      relief: 0.52,
      channel: 0.48,
      absorb: 0.92,
      sizing: 0.18,
      scale: 330,
      bgOpacity: 0.66,
      biomeMix: 0.84,
      allowRotate: 1.0,
      seed: 1247
    }
  },
  hot_press_archival: {
    id: 'hot_press_archival',
    category: 'paper',
    label: 'HOT-PRESSED ARCHIVAL',
    hint: 'Calendered 100% cotton archival rag: flattened satin peaks, minimal grain & sharp ink edge control.',
    recipe: {
      surfaceFamily: 'paper',
      paperProcess: 'hot_press',
      longBastFiber: 0.18,
      finePulpCloud: 0.22,
      fiberCoarseness: 0.14,
      fiberCurl: 0.68,
      strawChips: 0.0,
      fleckSpecks: 0.04,
      pressPressure: 0.90,
      toothDepth: 0.16,
      toothScale: 52,
      laidRibs: 0.0,
      laidFreq: 48,
      creaseWrinkles: 0.0,
      pinholePores: 0.14,
      baseColor: '#f8f6f0',
      colorVar: 0.08,
      valleyDepth: 0.22,
      reliefGain: 0.72,
      invertHeight: false,
      slip: 0.68,
      relief: 0.22,
      channel: 0.16,
      absorb: 0.28,
      sizing: 0.84,
      scale: 260,
      bgOpacity: 0.54,
      biomeMix: 0.62,
      allowRotate: 1.0,
      seed: 1381
    }
  },
  cold_press_rag: {
    id: 'cold_press_rag',
    category: 'paper',
    label: 'COLD-PRESSED COTTON RAG',
    hint: 'Classic 300gsm textured cotton watercolor paper with rounded mold dimples for vivid granulation.',
    recipe: {
      surfaceFamily: 'paper',
      paperProcess: 'cold_press',
      longBastFiber: 0.34,
      finePulpCloud: 0.48,
      fiberCoarseness: 0.34,
      fiberCurl: 0.78,
      strawChips: 0.02,
      fleckSpecks: 0.10,
      pressPressure: 0.36,
      toothDepth: 0.74,
      toothScale: 34,
      laidRibs: 0.14,
      laidFreq: 40,
      creaseWrinkles: 0.04,
      pinholePores: 0.46,
      baseColor: '#f3eee4',
      colorVar: 0.16,
      valleyDepth: 0.52,
      reliefGain: 1.18,
      invertHeight: false,
      slip: 0.24,
      relief: 0.62,
      channel: 0.26,
      absorb: 0.74,
      sizing: 0.42,
      scale: 340,
      bgOpacity: 0.64,
      biomeMix: 0.86,
      allowRotate: 1.0,
      seed: 1499
    }
  },
  handmade_lokta: {
    id: 'handmade_lokta',
    category: 'paper',
    label: 'HANDMADE LOKTA / HEMP',
    hint: 'Hand-scooped Himalayan bast bark sheet: cloudy slurry, drying creases, long fibers & bark flecks.',
    recipe: {
      surfaceFamily: 'paper',
      paperProcess: 'deckle_handmade',
      longBastFiber: 0.84,
      finePulpCloud: 0.72,
      fiberCoarseness: 0.54,
      fiberCurl: 0.62,
      strawChips: 0.24,
      fleckSpecks: 0.52,
      pressPressure: 0.18,
      toothDepth: 0.58,
      toothScale: 24,
      laidRibs: 0.16,
      laidFreq: 32,
      creaseWrinkles: 0.50,
      pinholePores: 0.62,
      baseColor: '#e2d7c0',
      colorVar: 0.48,
      valleyDepth: 0.62,
      reliefGain: 1.26,
      invertHeight: false,
      slip: 0.18,
      relief: 0.78,
      channel: 0.52,
      absorb: 0.84,
      sizing: 0.28,
      scale: 380,
      bgOpacity: 0.72,
      biomeMix: 0.90,
      allowRotate: 1.0,
      seed: 1623
    }
  },
  felt_blanket: {
    id: 'felt_blanket',
    category: 'paper',
    label: 'PRESSED FELT (WOOL MAT)',
    hint: 'Couched on wool felt blankets: lofty non-woven matted nap, tangled hair tufts & rich dry snag.',
    recipe: {
      surfaceFamily: 'paper',
      paperProcess: 'felt_blanket',
      longBastFiber: 0.66,
      finePulpCloud: 0.52,
      fiberCoarseness: 0.64,
      fiberCurl: 0.92,
      strawChips: 0.12,
      fleckSpecks: 0.26,
      pressPressure: 0.16,
      toothDepth: 0.68,
      toothScale: 38,
      laidRibs: 0.0,
      laidFreq: 34,
      creaseWrinkles: 0.08,
      pinholePores: 0.58,
      baseColor: '#efe8d8',
      colorVar: 0.34,
      valleyDepth: 0.56,
      reliefGain: 1.14,
      invertHeight: false,
      slip: 0.18,
      relief: 0.70,
      channel: 0.24,
      absorb: 0.86,
      sizing: 0.26,
      scale: 350,
      bgOpacity: 0.70,
      biomeMix: 0.88,
      allowRotate: 1.0,
      seed: 1759
    }
  },
  bamboo_straw: {
    id: 'bamboo_straw',
    category: 'paper',
    label: 'BAMBOO & STRAW PULP',
    hint: 'Rustic handmade bamboo & rice-straw paper studded with golden stalk splinters and coarse bast.',
    recipe: {
      surfaceFamily: 'paper',
      paperProcess: 'laid_su',
      longBastFiber: 0.62,
      finePulpCloud: 0.56,
      fiberCoarseness: 0.60,
      fiberCurl: 0.46,
      strawChips: 0.70,
      fleckSpecks: 0.58,
      pressPressure: 0.30,
      toothDepth: 0.50,
      toothScale: 28,
      laidRibs: 0.50,
      laidFreq: 30,
      creaseWrinkles: 0.18,
      pinholePores: 0.54,
      baseColor: '#e6d8bc',
      colorVar: 0.52,
      valleyDepth: 0.56,
      reliefGain: 1.22,
      invertHeight: false,
      slip: 0.22,
      relief: 0.72,
      channel: 0.54,
      absorb: 0.82,
      sizing: 0.32,
      scale: 360,
      bgOpacity: 0.74,
      biomeMix: 0.86,
      allowRotate: 1.0,
      seed: 1889
    }
  },
  cardboard_kraft: {
    id: 'cardboard_kraft',
    category: 'paper',
    label: 'KRAFT / WOOD-CHIP BOARD',
    hint: 'Pressed recycled cardboard & wood-chip mill board with coarse brown pulp & mixed rag flecks.',
    recipe: {
      surfaceFamily: 'paper',
      paperProcess: 'cold_press',
      longBastFiber: 0.42,
      finePulpCloud: 0.50,
      fiberCoarseness: 0.78,
      fiberCurl: 0.82,
      strawChips: 0.84,
      fleckSpecks: 0.76,
      pressPressure: 0.54,
      toothDepth: 0.56,
      toothScale: 40,
      laidRibs: 0.08,
      laidFreq: 36,
      creaseWrinkles: 0.14,
      pinholePores: 0.44,
      baseColor: '#b9956c',
      colorVar: 0.56,
      valleyDepth: 0.60,
      reliefGain: 1.24,
      invertHeight: false,
      slip: 0.26,
      relief: 0.68,
      channel: 0.36,
      absorb: 0.76,
      sizing: 0.44,
      scale: 340,
      bgOpacity: 0.80,
      biomeMix: 0.84,
      allowRotate: 1.0,
      seed: 2017
    }
  },
  wood_oak: {
    id: 'wood_oak',
    category: 'other',
    label: 'OAK WOOD PANEL',
    hint: 'Quarter-sawn white oak board: vertical cathedral rings, crisp wood fibers & open vessel pores.',
    recipe: {
      surfaceFamily: 'other',
      panelCore: 'wood_grain',
      woodRingFreq: 11,
      grainWarp: 0.42,
      woodFibers: 0.76,
      vesselPores: 0.62,
      knotCount: 1,
      stoneFracture: 0.0,
      coatThickness: 0.0,
      coatColor: '#f1ede4',
      trowelStrokes: 0.08,
      quartzGrit: 0.08,
      glazePolish: 0.16,
      crackleWeb: 0.0,
      crackleScale: 12,
      baseColor: '#dfc296',
      colorVar: 0.46,
      valleyDepth: 0.64,
      reliefGain: 1.18,
      invertHeight: false,
      slip: 0.48,
      relief: 0.64,
      channel: 0.88,
      absorb: 0.36,
      sizing: 0.68,
      scale: 380,
      bgOpacity: 0.72,
      biomeMix: 0.44,
      allowRotate: 0.0,
      seed: 3101
    }
  },
  wood_walnut: {
    id: 'wood_walnut',
    category: 'other',
    label: 'SMOKED WALNUT / JATOBA',
    hint: 'Deep smoked walnut timber with tight burl knots, pronounced vessel channels & warm grain contrast.',
    recipe: {
      surfaceFamily: 'other',
      panelCore: 'wood_grain',
      woodRingFreq: 14,
      grainWarp: 0.56,
      woodFibers: 0.84,
      vesselPores: 0.78,
      knotCount: 2,
      stoneFracture: 0.04,
      coatThickness: 0.06,
      coatColor: '#cbbba4',
      trowelStrokes: 0.06,
      quartzGrit: 0.06,
      glazePolish: 0.22,
      crackleWeb: 0.04,
      crackleScale: 14,
      baseColor: '#c49d76',
      colorVar: 0.62,
      valleyDepth: 0.76,
      reliefGain: 1.30,
      invertHeight: false,
      slip: 0.44,
      relief: 0.70,
      channel: 0.90,
      absorb: 0.40,
      sizing: 0.64,
      scale: 380,
      bgOpacity: 0.76,
      biomeMix: 0.50,
      allowRotate: 0.0,
      seed: 3257
    }
  },
  wood_bamboo: {
    id: 'wood_bamboo',
    category: 'other',
    label: 'BAMBOO STRIP BOARD',
    hint: 'Dense parallel laminated bamboo culm strips with crisp straight channels and satin oil seal.',
    recipe: {
      surfaceFamily: 'other',
      panelCore: 'wood_grain',
      woodRingFreq: 20,
      grainWarp: 0.14,
      woodFibers: 0.88,
      vesselPores: 0.42,
      knotCount: 0,
      stoneFracture: 0.0,
      coatThickness: 0.0,
      coatColor: '#f3ebd8',
      trowelStrokes: 0.04,
      quartzGrit: 0.04,
      glazePolish: 0.34,
      crackleWeb: 0.0,
      crackleScale: 10,
      baseColor: '#d7af7c',
      colorVar: 0.48,
      valleyDepth: 0.54,
      reliefGain: 1.12,
      invertHeight: false,
      slip: 0.60,
      relief: 0.50,
      channel: 0.92,
      absorb: 0.26,
      sizing: 0.78,
      scale: 360,
      bgOpacity: 0.72,
      biomeMix: 0.38,
      allowRotate: 0.0,
      seed: 3389
    }
  },
  gesso_rough: {
    id: 'gesso_rough',
    category: 'other',
    label: 'ROUGH TROWEL GESSO',
    hint: 'Heavy palette-knife gesso & modeling paste spread over timber; thick drag ridges grab dry pigment.',
    recipe: {
      surfaceFamily: 'other',
      panelCore: 'wood_grain',
      woodRingFreq: 12,
      grainWarp: 0.30,
      woodFibers: 0.58,
      vesselPores: 0.34,
      knotCount: 1,
      stoneFracture: 0.08,
      coatThickness: 0.88,
      coatColor: '#efece4',
      trowelStrokes: 0.90,
      quartzGrit: 0.48,
      glazePolish: 0.06,
      crackleWeb: 0.16,
      crackleScale: 10,
      baseColor: '#cbb28c',
      colorVar: 0.24,
      valleyDepth: 0.62,
      reliefGain: 1.42,
      invertHeight: false,
      slip: 0.22,
      relief: 0.84,
      channel: 0.48,
      absorb: 0.54,
      sizing: 0.58,
      scale: 320,
      bgOpacity: 0.70,
      biomeMix: 0.60,
      allowRotate: 1.0,
      seed: 3517
    }
  },
  gesso_quartzite: {
    id: 'gesso_quartzite',
    category: 'other',
    label: 'QUARTZITE CHALK BOARD',
    hint: 'Mineral chalk & ground quartzite sand gesso with crystalline grit tooth and hairline age crazing.',
    recipe: {
      surfaceFamily: 'other',
      panelCore: 'stone_slab',
      woodRingFreq: 9,
      grainWarp: 0.52,
      woodFibers: 0.28,
      vesselPores: 0.26,
      knotCount: 0,
      stoneFracture: 0.32,
      coatThickness: 0.94,
      coatColor: '#e7ddd1',
      trowelStrokes: 0.56,
      quartzGrit: 0.92,
      glazePolish: 0.04,
      crackleWeb: 0.28,
      crackleScale: 13,
      baseColor: '#d9cfc2',
      colorVar: 0.30,
      valleyDepth: 0.58,
      reliefGain: 1.38,
      invertHeight: false,
      slip: 0.14,
      relief: 0.86,
      channel: 0.26,
      absorb: 0.66,
      sizing: 0.44,
      scale: 340,
      bgOpacity: 0.72,
      biomeMix: 0.68,
      allowRotate: 1.0,
      seed: 3643
    }
  },
  slate_stone: {
    id: 'slate_stone',
    category: 'other',
    label: 'FRACTURED SLATE / STONE',
    hint: 'Split mineral slate slab with tectonic Voronoi fractures, pitted pockets & raw rock cleavage.',
    recipe: {
      surfaceFamily: 'other',
      panelCore: 'stone_slab',
      woodRingFreq: 10,
      grainWarp: 0.68,
      woodFibers: 0.38,
      vesselPores: 0.52,
      knotCount: 2,
      stoneFracture: 0.86,
      coatThickness: 0.08,
      coatColor: '#d8d4cb',
      trowelStrokes: 0.12,
      quartzGrit: 0.68,
      glazePolish: 0.06,
      crackleWeb: 0.74,
      crackleScale: 11,
      baseColor: '#c9c6be',
      colorVar: 0.44,
      valleyDepth: 0.82,
      reliefGain: 1.44,
      invertHeight: false,
      slip: 0.16,
      relief: 0.88,
      channel: 0.60,
      absorb: 0.58,
      sizing: 0.54,
      scale: 380,
      bgOpacity: 0.74,
      biomeMix: 0.74,
      allowRotate: 1.0,
      seed: 3779
    }
  },
  glazed_ceramic: {
    id: 'glazed_ceramic',
    category: 'other',
    label: 'CRACKLE GLAZE CERAMIC',
    hint: 'Kiln-glazed stoneware tile: glassy leveled glaze polish cut by crisp thermal crazing fissures.',
    recipe: {
      surfaceFamily: 'other',
      panelCore: 'stone_slab',
      woodRingFreq: 8,
      grainWarp: 0.40,
      woodFibers: 0.10,
      vesselPores: 0.06,
      knotCount: 0,
      stoneFracture: 0.24,
      coatThickness: 0.96,
      coatColor: '#edf1ec',
      trowelStrokes: 0.22,
      quartzGrit: 0.08,
      glazePolish: 0.88,
      crackleWeb: 0.84,
      crackleScale: 9,
      baseColor: '#cfc8bc',
      colorVar: 0.22,
      valleyDepth: 0.68,
      reliefGain: 0.92,
      invertHeight: false,
      slip: 0.86,
      relief: 0.26,
      channel: 0.18,
      absorb: 0.08,
      sizing: 0.94,
      scale: 360,
      bgOpacity: 0.58,
      biomeMix: 0.52,
      allowRotate: 1.0,
      seed: 3911
    }
  },
  studio_glass: {
    id: 'studio_glass',
    category: 'other',
    label: 'RIPPLED STUDIO GLASS',
    hint: 'Cast & fire-polished studio glass plate: ultra-slick pigment hydroplaning with subtle slumped waves.',
    recipe: {
      surfaceFamily: 'other',
      panelCore: 'cast_glass',
      woodRingFreq: 7,
      grainWarp: 0.36,
      woodFibers: 0.08,
      vesselPores: 0.02,
      knotCount: 0,
      stoneFracture: 0.0,
      coatThickness: 0.84,
      coatColor: '#e4eff4',
      trowelStrokes: 0.06,
      quartzGrit: 0.02,
      glazePolish: 0.98,
      crackleWeb: 0.0,
      crackleScale: 8,
      baseColor: '#d9e8ef',
      colorVar: 0.12,
      valleyDepth: 0.18,
      reliefGain: 0.44,
      invertHeight: false,
      slip: 0.96,
      relief: 0.08,
      channel: 0.04,
      absorb: 0.02,
      sizing: 0.98,
      scale: 400,
      bgOpacity: 0.46,
      biomeMix: 0.34,
      allowRotate: 1.0,
      seed: 4051
    }
  }
};

const PAPER_PROCESS_IDS = new Set(['laid_su', 'cold_press', 'hot_press', 'felt_blanket', 'deckle_handmade']);
const PANEL_CORE_IDS = new Set(['wood_grain', 'stone_slab', 'cast_glass']);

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
  if (raw.surfaceFamily === 'paper' || raw.surfaceFamily === 'canvas' || raw.surfaceFamily === 'other') {
    base.surfaceFamily = raw.surfaceFamily;
  }
  if (typeof raw.paperProcess === 'string' && PAPER_PROCESS_IDS.has(raw.paperProcess)) {
    base.paperProcess = raw.paperProcess;
  }
  if (typeof raw.panelCore === 'string' && PANEL_CORE_IDS.has(raw.panelCore)) {
    base.panelCore = raw.panelCore;
  }
  if (typeof raw.weaveType === 'string') base.weaveType = raw.weaveType;
  if (typeof raw.baseColor === 'string' && /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(raw.baseColor.trim())) {
    base.baseColor = raw.baseColor.trim();
  }
  if (typeof raw.coatColor === 'string' && /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(raw.coatColor.trim())) {
    base.coatColor = raw.coatColor.trim();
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

  // Paper parameters
  num('longBastFiber', 0.0, 1.0);
  num('finePulpCloud', 0.0, 1.0);
  num('fiberCoarseness', 0.0, 1.0);
  num('fiberCurl', 0.0, 1.0);
  num('strawChips', 0.0, 1.0);
  num('fleckSpecks', 0.0, 1.0);
  num('pressPressure', 0.0, 1.0);
  num('toothDepth', 0.0, 1.0);
  num('toothScale', 12, 68, true);
  num('laidRibs', 0.0, 1.0);
  num('laidFreq', 12, 72, true);
  num('creaseWrinkles', 0.0, 1.0);
  num('pinholePores', 0.0, 1.0);

  // Panel / Wood / Stone / Glaze parameters
  num('woodRingFreq', 4, 36, true);
  num('grainWarp', 0.0, 1.0);
  num('woodFibers', 0.0, 1.0);
  num('vesselPores', 0.0, 1.0);
  num('knotCount', 0, 6, true);
  num('stoneFracture', 0.0, 1.0);
  num('coatThickness', 0.0, 1.0);
  num('trowelStrokes', 0.0, 1.0);
  num('quartzGrit', 0.0, 1.0);
  num('glazePolish', 0.0, 1.0);
  num('crackleWeb', 0.0, 1.0);
  num('crackleScale', 6, 34, true);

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
  const isOther = r.surfaceFamily === 'other';
  const isPaper = r.surfaceFamily === 'paper' || (!isOther && r.weaveType === 'felt_paper');

  const coreTint = hexToRgbArray(r.baseColor);
  const coatTint = hexToRgbArray(r.coatColor);
  const tint = isOther && r.coatThickness > 0.05
    ? [
        Math.round(coreTint[0] * (1.0 - r.coatThickness * 0.85) + coatTint[0] * (r.coatThickness * 0.85)),
        Math.round(coreTint[1] * (1.0 - r.coatThickness * 0.85) + coatTint[1] * (r.coatThickness * 0.85)),
        Math.round(coreTint[2] * (1.0 - r.coatThickness * 0.85) + coatTint[2] * (r.coatThickness * 0.85))
      ]
    : coreTint;

  const absorb = clamp01(r.absorb);
  const sizing = clamp01(r.sizing);
  const relief = clamp01(r.relief);
  const channel = clamp01(r.channel);
  const slip = clamp01(r.slip);

  const toothBonus = isPaper
    ? (r.toothDepth * 0.22 + r.fiberCoarseness * 0.14)
    : (isOther ? (r.quartzGrit * 0.22 + r.trowelStrokes * 0.14 - r.glazePolish * 0.14) : r.toothGrain * 0.16);
  const openGap = isPaper
    ? r.pinholePores * 0.12
    : (isOther ? (r.vesselPores * 0.10 + r.crackleWeb * 0.12) : (1.0 - r.threadWidth) * 0.14);

  const cat = meta.category || (isPaper ? 'paper' : (isOther ? 'other' : 'canvas'));
  const isDirectionalWood = isOther && r.panelCore === 'wood_grain' && r.coatThickness < 0.72 && r.stoneFracture < 0.50;
  const rotAllowed = isPaper
    ? 1.0
    : (isOther ? (isDirectionalWood ? (r.allowRotate || 0.0) : 1.0) : (r.allowRotate || 0.0));
  const spread = isPaper ? 0.85 : (isOther ? (isDirectionalWood ? 0.18 : 0.78) : 0.08);

  return {
    id: meta.id || 'created',
    category: cat,
    label: meta.label || (isPaper ? 'CUSTOM PAPER' : (isOther ? 'CUSTOM PANEL' : 'CUSTOM CANVAS')),
    hint: meta.hint || (isPaper
      ? 'Procedural milled & pressed paper sheet baked in Paper Creator.'
      : (isOther
        ? 'Procedural wood, mineral stone, gesso & glaze slab baked in Surface Creator.'
        : 'Procedural thread-level surface baked in Surface Creator.')),
    slip,
    resist: clamp01(relief * 0.94),
    channel,
    relief,
    absorb,
    sizing,
    seepRate: clamp01(0.18 + absorb * 0.78 - sizing * 0.34),
    coarseness: clamp01(0.16 + relief * 0.70 + openGap),
    capillarity: clamp01(0.22 + absorb * 0.45 + channel * 0.35),
    sootSnag: clamp01(0.18 + relief * 0.66 + toothBonus),
    backrun: clamp01(0.40 + sizing * 0.44),
    scale: r.scale,
    bgOpacity: r.bgOpacity,
    biomeMix: r.biomeMix,
    patchMix: meta.patchMix !== undefined ? meta.patchMix : (isPaper ? 0.56 : (isOther ? 0.52 : 0.36)),
    allowRotate: rotAllowed,
    scaleSpread: spread,
    tint
  };
}

/**
 * Generates an adventurous, tasteful randomized recipe within the requested mode
 * ('canvas' | 'paper' | 'other') so pressing RANDOM gives instant playable variety.
 */
export function randomizeCreatorRecipe(family = 'canvas', prevSeed = 2049) {
  const fam = (family === 'paper' || family === 'other') ? family : 'canvas';
  const seed = ((((prevSeed | 0) * 1664525 + 1013904223) >>> 0) % 99997) + 1;
  let step = 1;
  const rnd = () => hash1(step++, seed + 513);
  const range = (min, max) => min + (max - min) * rnd();
  const rInt = (min, max) => Math.round(range(min, max));
  const pick = (arr) => arr[Math.min(arr.length - 1, Math.floor(rnd() * arr.length))];

  const r = { ...DEFAULT_CREATOR_RECIPE, surfaceFamily: fam, seed };
  let tag = 'MIX';

  if (fam === 'canvas') {
    const weave = pick(['plain', 'linen_slub', 'twill', 'twill_31', 'basket', 'burlap', 'primed_gesso', 'weathered']);
    r.weaveType = weave;
    r.lockFreq = rnd() > 0.22;
    r.warpFreq = rInt(14, 52) & ~1;
    r.weftFreq = r.lockFreq ? r.warpFreq : (rInt(14, 52) & ~1);
    r.threadWidth = range(0.52, 0.96);
    r.threadProfile = range(0.38, 0.92);
    r.overUnderDepth = range(0.32, 0.92);
    r.warpWeftBias = range(-0.22, 0.22);
    r.twistPly = range(0.10, 0.80);
    r.wobbleAmp = range(0.08, 0.55);
    r.slubWarp = range(0.08, 0.78);
    r.slubWeft = range(0.06, 0.68);
    r.spacingJitter = range(0.04, 0.45);
    r.skipFlaws = rnd() < 0.4 ? rInt(1, 5) : 0;
    r.snagThreads = rnd() < 0.35 ? rInt(1, 4) : 0;
    r.loomSeam = range(0.0, 0.36);
    r.strayFibers = range(0.08, 0.72);
    r.napFuzz = range(0.10, 0.68);
    r.chaffFlecks = range(0.04, 0.62);
    r.gessoFill = (weave === 'primed_gesso' || weave === 'weathered') ? range(0.32, 0.78) : range(0.04, 0.48);
    r.gessoUneven = weave === 'weathered' ? range(0.45, 0.90) : range(0.0, 0.34);
    r.toothGrain = range(0.15, 0.72);
    r.valleyDepth = range(0.34, 0.88);
    r.colorVar = range(0.10, 0.58);
    r.reliefGain = range(0.85, 1.48);
    r.baseColor = pick(['#f5f2eb', '#eee8d8', '#e5dcc8', '#d5c19c', '#dcd7cd', '#c8b89b', '#eceae4']);
    r.scale = rInt(180, 320);
    r.slip = clamp01(0.16 + r.gessoFill * 0.32 - r.napFuzz * 0.12);
    r.relief = clamp01(0.42 + r.overUnderDepth * 0.34 + (1.0 - r.gessoFill) * 0.22);
    r.channel = clamp01(0.28 + r.overUnderDepth * 0.36);
    r.absorb = clamp01(0.28 + (1.0 - r.gessoFill) * 0.52);
    r.sizing = clamp01(0.24 + r.gessoFill * 0.64);
    tag = weave.replace(/_/g, ' ').toUpperCase();
  } else if (fam === 'paper') {
    const proc = pick(['laid_su', 'cold_press', 'hot_press', 'felt_blanket', 'deckle_handmade']);
    r.paperProcess = proc;
    r.longBastFiber = range(0.18, 0.92);
    r.finePulpCloud = range(0.22, 0.82);
    r.fiberCoarseness = range(0.14, 0.84);
    r.fiberCurl = proc === 'felt_blanket' ? range(0.62, 0.96) : range(0.20, 0.88);
    r.strawChips = rnd() < 0.45 ? range(0.12, 0.85) : range(0.0, 0.14);
    r.fleckSpecks = range(0.06, 0.76);
    r.pressPressure = proc === 'hot_press' ? range(0.65, 0.95) : range(0.10, 0.58);
    r.toothDepth = proc === 'hot_press' ? range(0.10, 0.36) : range(0.32, 0.86);
    r.toothScale = rInt(18, 56) & ~1;
    r.laidRibs = proc === 'laid_su' ? range(0.38, 0.88) : (rnd() < 0.35 ? range(0.12, 0.52) : 0.0);
    r.laidFreq = rInt(20, 62) & ~1;
    r.creaseWrinkles = proc === 'deckle_handmade' ? range(0.22, 0.72) : range(0.0, 0.36);
    r.pinholePores = range(0.16, 0.78);
    r.valleyDepth = range(0.24, 0.68);
    r.colorVar = range(0.10, 0.56);
    r.reliefGain = range(0.74, 1.34);
    r.baseColor = pick(['#f7f3ea', '#f2ebdc', '#eadec7', '#dfd2b8', '#cbb08a', '#e8e4da', '#d8cebc']);
    r.scale = rInt(260, 420);
    r.slip = clamp01(0.14 + r.pressPressure * 0.56);
    r.relief = clamp01(0.24 + r.toothDepth * 0.52 + r.strawChips * 0.18);
    r.channel = clamp01(0.16 + r.laidRibs * 0.44 + (1.0 - r.fiberCurl) * 0.22);
    r.absorb = clamp01(0.28 + r.pinholePores * 0.54 - r.pressPressure * 0.24);
    r.sizing = clamp01(0.18 + r.pressPressure * 0.62 - r.pinholePores * 0.18);
    tag = proc.replace(/_/g, ' ').toUpperCase();
  } else {
    const archetype = pick(['wood_raw', 'wood_gesso', 'quartz_board', 'slate_rock', 'crackle_ceramic', 'studio_glass']);
    const woodPalette = ['#dfc296', '#c8a378', '#b88b61', '#d7af7c', '#cba97f'];
    const stonePalette = ['#c9c6be', '#b8b5ad', '#d7cec0', '#9ea2a4', '#cabaa6'];
    const coatPalette = ['#f2eee6', '#e7ddd0', '#dfe7e2', '#e4e9ee', '#d6c8b6', '#ece7da'];

    if (archetype === 'wood_raw') {
      r.panelCore = 'wood_grain';
      r.woodRingFreq = rInt(7, 24);
      r.grainWarp = range(0.16, 0.72);
      r.woodFibers = range(0.62, 0.96);
      r.vesselPores = range(0.32, 0.88);
      r.knotCount = rInt(0, 3);
      r.stoneFracture = range(0.0, 0.12);
      r.coatThickness = range(0.0, 0.28);
      r.trowelStrokes = range(0.04, 0.34);
      r.quartzGrit = range(0.02, 0.18);
      r.glazePolish = range(0.08, 0.42);
      r.crackleWeb = rnd() < 0.25 ? range(0.08, 0.32) : 0.0;
      r.baseColor = pick(woodPalette);
      r.coatColor = pick(coatPalette);
      tag = 'TIMBER';
    } else if (archetype === 'wood_gesso') {
      r.panelCore = 'wood_grain';
      r.woodRingFreq = rInt(8, 20);
      r.grainWarp = range(0.22, 0.58);
      r.woodFibers = range(0.48, 0.82);
      r.vesselPores = range(0.24, 0.65);
      r.knotCount = rInt(0, 2);
      r.stoneFracture = range(0.0, 0.22);
      r.coatThickness = range(0.42, 0.96);
      r.trowelStrokes = range(0.54, 0.98);
      r.quartzGrit = range(0.24, 0.78);
      r.glazePolish = range(0.02, 0.24);
      r.crackleWeb = range(0.06, 0.44);
      r.baseColor = pick(woodPalette);
      r.coatColor = pick(coatPalette);
      tag = 'TROWEL GESSO';
    } else if (archetype === 'quartz_board') {
      r.panelCore = pick(['stone_slab', 'wood_grain']);
      r.woodRingFreq = rInt(6, 16);
      r.grainWarp = range(0.30, 0.78);
      r.woodFibers = range(0.18, 0.52);
      r.vesselPores = range(0.16, 0.54);
      r.knotCount = rInt(0, 2);
      r.stoneFracture = range(0.18, 0.62);
      r.coatThickness = range(0.68, 0.98);
      r.trowelStrokes = range(0.32, 0.85);
      r.quartzGrit = range(0.64, 1.0);
      r.glazePolish = range(0.0, 0.14);
      r.crackleWeb = range(0.12, 0.58);
      r.baseColor = pick(stonePalette);
      r.coatColor = pick(['#efe9df', '#e7dcd0', '#ded4c8', '#eae8e2']);
      tag = 'QUARTZITE';
    } else if (archetype === 'slate_rock') {
      r.panelCore = 'stone_slab';
      r.woodRingFreq = rInt(6, 18);
      r.grainWarp = range(0.40, 0.92);
      r.woodFibers = range(0.18, 0.55);
      r.vesselPores = range(0.34, 0.76);
      r.knotCount = rInt(0, 3);
      r.stoneFracture = range(0.58, 0.98);
      r.coatThickness = range(0.0, 0.38);
      r.trowelStrokes = range(0.06, 0.38);
      r.quartzGrit = range(0.38, 0.90);
      r.glazePolish = range(0.02, 0.28);
      r.crackleWeb = range(0.44, 0.92);
      r.baseColor = pick(stonePalette);
      r.coatColor = pick(coatPalette);
      tag = 'SLATE';
    } else if (archetype === 'crackle_ceramic') {
      r.panelCore = pick(['stone_slab', 'cast_glass']);
      r.woodRingFreq = rInt(5, 14);
      r.grainWarp = range(0.25, 0.65);
      r.woodFibers = range(0.04, 0.24);
      r.vesselPores = range(0.0, 0.18);
      r.knotCount = 0;
      r.stoneFracture = range(0.10, 0.42);
      r.coatThickness = range(0.75, 1.0);
      r.trowelStrokes = range(0.08, 0.42);
      r.quartzGrit = range(0.02, 0.22);
      r.glazePolish = range(0.68, 0.96);
      r.crackleWeb = range(0.52, 0.98);
      r.baseColor = pick(['#d5cec2', '#c8c4bc', '#cfd9d5']);
      r.coatColor = pick(['#f0f3ee', '#dce9e2', '#e4ecf2', '#f3ede2', '#d7e2ea']);
      tag = 'CERAMIC';
    } else {
      r.panelCore = 'cast_glass';
      r.woodRingFreq = rInt(4, 12);
      r.grainWarp = range(0.18, 0.62);
      r.woodFibers = range(0.02, 0.16);
      r.vesselPores = 0.0;
      r.knotCount = rInt(0, 1);
      r.stoneFracture = 0.0;
      r.coatThickness = range(0.65, 1.0);
      r.trowelStrokes = range(0.0, 0.18);
      r.quartzGrit = range(0.0, 0.10);
      r.glazePolish = range(0.84, 1.0);
      r.crackleWeb = rnd() < 0.22 ? range(0.10, 0.40) : 0.0;
      r.baseColor = pick(['#d4e4ec', '#dce8e4', '#e3e7ee']);
      r.coatColor = pick(['#e7f1f6', '#e5f0eb', '#edf0f5']);
      tag = 'GLASS';
    }

    r.crackleScale = rInt(7, 22);
    r.valleyDepth = range(0.28, 0.88);
    r.colorVar = range(0.14, 0.64);
    r.reliefGain = clamp01(0.45 + (1.0 - r.glazePolish) * 0.95) * 1.15;
    r.reliefGain = Math.max(0.35, Math.min(1.65, r.reliefGain));
    r.scale = rInt(280, 440);
    r.slip = clamp01(0.14 + r.glazePolish * 0.80 - r.quartzGrit * 0.16);
    r.relief = clamp01((1.0 - r.glazePolish * 0.86) * (0.36 + r.trowelStrokes * 0.32 + r.stoneFracture * 0.28));
    r.channel = clamp01(r.panelCore === 'wood_grain' ? (0.48 + r.woodFibers * 0.42 - r.coatThickness * 0.35) : (0.14 + r.crackleWeb * 0.42));
    r.absorb = clamp01((1.0 - r.glazePolish * 0.92) * (0.28 + r.quartzGrit * 0.38 + r.vesselPores * 0.24));
    r.sizing = clamp01(0.36 + r.glazePolish * 0.60);
  }

  return { recipe: normalizeCreatorRecipe(r), tag };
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
 * Routes cleanly between Canvas Loom, Paper Mill, and Panel & Stone synthesis.
 */
export function synthesizeCreatorSurface(recipeInput, opts = {}) {
  const r = normalizeCreatorRecipe(recipeInput);
  if (r.surfaceFamily === 'paper') {
    return synthesizePaperSurface(r, opts);
  }
  if (r.surfaceFamily === 'other') {
    return synthesizeOtherSurface(r, opts);
  }
  const tStart = performance.now();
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
  const mapF16 = new Uint16Array(len * 4);
  const poreF16 = new Uint16Array(len * 4);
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
      const gxNorm = clamp01(gx * 0.5 + 0.5);
      const gyNorm = clamp01(gy * 0.5 + 0.5);

      mapRgba[idx4] = clampByte(h * 255.0);
      mapRgba[idx4 + 1] = clampByte(gxNorm * 255.0);
      mapRgba[idx4 + 2] = clampByte(gyNorm * 255.0);
      mapRgba[idx4 + 3] = clampByte(cavity * 255.0);
      mapF16[idx4] = floatToHalfBits(h);
      mapF16[idx4 + 1] = floatToHalfBits(gxNorm);
      mapF16[idx4 + 2] = floatToHalfBits(gyNorm);
      mapF16[idx4 + 3] = floatToHalfBits(cavity);

      const fib = clamp01(fiberBuf[idx]);
      const openPore = clamp01(poreBuf[idx]);
      const pBlock = clamp01(fib * 0.72 + (1.0 - openPore) * 0.28);
      const pDepth = clamp01(0.45 + (fib - 0.5) * 0.65 - cavity * 0.12);
      poreRgba[idx4] = clampByte(fib * 255.0);
      poreRgba[idx4 + 1] = clampByte(openPore * 255.0);
      poreRgba[idx4 + 2] = clampByte(pBlock * 255.0);
      poreRgba[idx4 + 3] = clampByte(pDepth * 255.0);
      poreF16[idx4] = floatToHalfBits(fib);
      poreF16[idx4 + 1] = floatToHalfBits(openPore);
      poreF16[idx4 + 2] = floatToHalfBits(pBlock);
      poreF16[idx4 + 3] = floatToHalfBits(pDepth);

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
    mapF16,
    poreF16,
    genMs: Math.round((tEnd - tStart) * 10) / 10
  };
}

/**
 * Procedural Paper Mill Synthesizer (Raw Pulp Blend -> Mold & Press -> Extraction).
 * Produces seamlessly toroidal handmade/milled paper color, height/normal/cavity, and fiber/pore maps.
 */
function synthesizePaperSurface(r, opts = {}) {
  const tStart = performance.now();
  const res = opts.res || 512;
  const len = res * res;
  const invRes = 1.0 / res;
  const pxScale = res / 512.0;
  const seed = ((opts.seed !== undefined ? opts.seed : r.seed) | 0) || 2049;
  const twoPi = Math.PI * 2.0;

  const heightBuf = new Float32Array(len);
  const crackBuf = new Float32Array(len);
  const fiberBuf = new Float32Array(len);
  const poreBuf = new Float32Array(len);
  const rawAlR = new Float32Array(len);
  const rawAlG = new Float32Array(len);
  const rawAlB = new Float32Array(len);

  const proc = r.paperProcess || 'laid_su';
  const isLaid = proc === 'laid_su';
  const isFelt = proc === 'felt_blanket';
  const isHotPress = proc === 'hot_press';
  const isDeckle = proc === 'deckle_handmade';

  const press = clamp01(r.pressPressure);
  const effectivePress = isHotPress ? Math.max(press, 0.55 + press * 0.45) : press;

  // Toroidal noise tables (frequency grids in [0,1) space for resolution-invariant previews)
  const gWarpU = buildNoiseGrid(5, 5, seed + 19);
  const gWarpV = buildNoiseGrid(5, 5, seed + 41);
  const gCloudA = buildNoiseGrid(4, 4, seed + 71);
  const gCloudB = buildNoiseGrid(10, 10, seed + 103);
  const gCloudC = buildNoiseGrid(22, 22, seed + 139);
  const gCreaseA = buildNoiseGrid(7, 7, seed + 173);
  const gCreaseB = buildNoiseGrid(14, 14, seed + 211);
  const gMicroA = buildNoiseGrid(44, 44, seed + 251);
  const gMicroB = buildNoiseGrid(88, 88, seed + 283);

  const vorCells = Math.max(8, Math.round(r.toothScale * (isFelt ? 0.85 : 0.62)));
  const useVoronoi = r.toothDepth > 0.015 || proc === 'cold_press' || isFelt || isDeckle;
  const vorGrid = useVoronoi ? buildVoronoiGrid(vorCells, seed + 331) : null;

  const laidFreq = Math.max(8, Math.round(r.laidFreq));
  const laidJitter = new Float32Array(laidFreq);
  const laidWidth = new Float32Array(laidFreq);
  for (let i = 0; i < laidFreq; i++) {
    laidJitter[i] = (hash1(i * 7 + 1, seed + 401) - 0.5) * 0.24;
    laidWidth[i] = 0.85 + hash1(i * 7 + 2, seed + 401) * 0.30;
  }
  const chainFreq = 4;

  const [baseR, baseG, baseB] = hexToRgbArray(r.baseColor);
  const bR01 = baseR / 255.0;
  const bG01 = baseG / 255.0;
  const bB01 = baseB / 255.0;

  const laidStrength = clamp01(r.laidRibs * (isLaid ? 1.15 : (isHotPress ? 0.55 : 0.82)));
  const cloudStrength = clamp01(r.finePulpCloud * (isDeckle ? 1.2 : 1.0));
  const toothAmp = clamp01(r.toothDepth * (isHotPress ? 0.45 : (isFelt ? 1.05 : 1.0)));
  const creaseAmp = clamp01(r.creaseWrinkles * (isDeckle ? 1.2 : 1.0));
  const coarseAmp = clamp01(r.fiberCoarseness);
  const colorVar = clamp01(r.colorVar);
  const poreBase = clamp01(r.pinholePores);

  // Plateau compression threshold from pressing / calendering
  const plateau = 0.86 - effectivePress * 0.52;
  const flattenFactor = 1.0 - effectivePress * 0.86;
  const microAtten = 1.0 - effectivePress * 0.58;

  // Stage 1: Mold Substrate, Slurry Clouds, Laid Screen, Felt Nap & Pressing
  for (let y = 0; y < res; y++) {
    const v = y * invRes;
    const row = y * res;

    for (let x = 0; x < res; x++) {
      const u = x * invRes;
      const idx = row + x;

      // Subtle organic slurry warp
      const wuRaw = u + (sampleGridToroidal(gWarpU, u, v, 5, 5) - 0.5) * (0.045 + cloudStrength * 0.04);
      const wvRaw = v + (sampleGridToroidal(gWarpV, u, v, 5, 5) - 0.5) * (0.045 + cloudStrength * 0.04);
      const wu = ((wuRaw % 1.0) + 1.0) % 1.0;
      const wv = ((wvRaw % 1.0) + 1.0) % 1.0;

      // Flocculated cellulose pulp clouds
      const cA = sampleGridToroidal(gCloudA, wu, wv, 4, 4);
      const cB = sampleGridToroidal(gCloudB, wu, wv, 10, 10);
      const cC = sampleGridToroidal(gCloudC, wu, wv, 22, 22);
      const cloud = cA * 0.44 + cB * 0.34 + cC * 0.22;

      // Fine matte pulp / felt micro-tooth
      const mA = sampleGridToroidal(gMicroA, u, v, 44, 44);
      const mB = sampleGridToroidal(gMicroB, u, v, 88, 88);
      const microTooth = mA * 0.58 + mB * 0.42;

      let h = 0.48 + (cloud - 0.5) * (0.28 * cloudStrength + 0.08);
      let cellShade = (cloud - 0.5) * 0.10;
      let pocketDepth = 0.0;

      // Mold dimples / cold-press pebbles / felt tufts
      if (vorGrid && toothAmp > 0.01) {
        const vx = ((u + (mA - 0.5) * 0.018) + 1.0) % 1.0;
        const vy = ((v + (mB - 0.5) * 0.018) + 1.0) % 1.0;
        const vor = sampleVoronoiToroidal(vorGrid, vx, vy);
        const dome = 1.0 - smoothstep(0.05, 0.72, vor.f1);
        const seam = 1.0 - smoothstep(0.0, 0.34, vor.edge);
        const tuft = isFelt ? (dome * 0.52 + (mA - 0.5) * 0.36) : (dome * 0.76 - seam * 0.24);
        h += (tuft - 0.34) * 0.44 * toothAmp;
        pocketDepth += seam * toothAmp * 0.72;
        cellShade += (vor.tone - 0.5) * 0.05 * toothAmp;
      }

      // Felt blanket wool nap & matted fluff texture
      if (isFelt || coarseAmp > 0.15) {
        const feltBoost = isFelt ? 0.24 : coarseAmp * 0.10;
        h += (microTooth - 0.5) * feltBoost * microAtten;
      }

      // Bamboo sugeta laid ribs (vertical ribs + chain stitch lines)
      let ribShadow = 0.0;
      if (laidStrength > 0.01) {
        const ribShiftU = ((u + (cB - 0.5) * 0.008) + 1.0) % 1.0;
        const gx = ribShiftU * laidFreq;
        const ix = (gx | 0) % laidFreq;
        const localX = ((gx - (gx | 0)) - 0.5 + laidJitter[ix]) / laidWidth[ix];
        const distRib = Math.min(1.0, Math.abs(localX) * 2.0);
        const arch = Math.cos(distRib * Math.PI * 0.5);
        const laidArch = arch * arch;

        // Faint horizontal chain stitch marks tying bamboo strips
        const gyChain = ((v + (cA - 0.5) * 0.012 + 1.0) % 1.0) * chainFreq;
        const chainDist = Math.abs((gyChain - (gyChain | 0)) - 0.5);
        const chainGroove = chainDist < 0.06 ? smoothstep(0.06, 0.0, chainDist) * 0.45 : 0.0;

        h += (laidArch - 0.52) * 0.26 * laidStrength - chainGroove * 0.14 * laidStrength;
        ribShadow = ((1.0 - laidArch) * 0.55 + chainGroove * 0.65) * laidStrength;
      }

      // Drying crinkles / shrinkage creases
      let creaseValley = 0.0;
      if (creaseAmp > 0.01) {
        const crA = 1.0 - Math.abs(sampleGridToroidal(gCreaseA, wu, wv, 7, 7) * 2.0 - 1.0);
        const crB = 1.0 - Math.abs(sampleGridToroidal(gCreaseB, wu, wv, 14, 14) * 2.0 - 1.0);
        const cr = Math.pow(crA * 0.65 + crB * 0.35, 3.2);
        h += (cr - 0.25) * 0.28 * creaseAmp;
        creaseValley = (1.0 - cr) * 0.22 * creaseAmp;
      }

      // Fine matte pulp grain
      h += (microTooth - 0.5) * (0.09 + coarseAmp * 0.12) * microAtten;

      // Press & hot calendering plateau flattening
      if (h > plateau) {
        h = plateau + (h - plateau) * flattenFactor;
      }

      // Open sheet porosity between fibers
      const lowSpot = smoothstep(0.60, 0.18, h);
      const openPore = clamp01(
        (lowSpot * 0.58 + pocketDepth * 0.28 + (1.0 - microTooth) * 0.24) *
        (0.25 + poreBase * 0.92) *
        (1.0 - effectivePress * 0.72)
      );

      // Subtle pinhole dark cavities when porosity is high & press is light
      const pinholeDip = poreBase > 0.45 && mB < (poreBase - 0.40) * 0.24
        ? (1.0 - effectivePress * 0.85) * 0.14
        : 0.0;
      h -= pinholeDip;

      // Albedo mottling (subtle translucent cloudy highlights & warm unbleached shadows)
      const toneShift = (cellShade + (microTooth - 0.5) * 0.06) * (0.45 + colorVar * 1.15);
      const valleyShade = clamp01(1.0 - (pocketDepth * 0.12 + ribShadow * 0.09 + creaseValley * 0.12 + pinholeDip * 0.6) * (0.45 + r.valleyDepth * 0.85));
      const mul = valleyShade + toneShift;

      rawAlR[idx] = clamp01(bR01 * mul + toneShift * 0.05);
      rawAlG[idx] = clamp01(bG01 * mul + toneShift * 0.02);
      rawAlB[idx] = clamp01(bB01 * mul - toneShift * 0.03);

      heightBuf[idx] = h;
      crackBuf[idx] = clamp01((pocketDepth * 0.52 + ribShadow * 0.35 + creaseValley * 0.42 + pinholeDip * 1.4) * r.valleyDepth);
      fiberBuf[idx] = clamp01(0.26 + cloud * 0.28 + microTooth * 0.24 + laidStrength * 0.14);
      poreBuf[idx] = openPore;
    }
  }

  // Stage 2: Long Sweeping Bast Fibers (Kozo / Gampi / Hemp / Lokta) + Wool Felt Strands
  const fiberTotalFactor = clamp01(r.longBastFiber * 0.85 + (isFelt ? 0.28 : 0.0) + coarseAmp * 0.14);
  if (fiberTotalFactor > 0.02) {
    const fibSeed = seed + 613;
    const maxFibers = res >= 512 ? 560 : 320;
    const count = Math.max(12, Math.round(maxFibers * fiberTotalFactor));
    const dominantAngle = (hash1(11, fibSeed) - 0.5) * Math.PI;
    const angleSpread = 0.28 + r.fiberCurl * (Math.PI - 0.28);
    const reliefMul = 1.0 - effectivePress * 0.72;

    for (let i = 0; i < count; i++) {
      const sx = hash1(i * 9 + 1, fibSeed) * res;
      const sy = hash1(i * 9 + 2, fibSeed) * res;
      const angRand = (hash1(i * 9 + 3, fibSeed) - 0.5) * 2.0;
      const ang = dominantAngle + angRand * angleSpread;
      const isShort = isFelt && hash1(i * 9 + 4, fibSeed) < 0.55;
      const fibLen = (isShort
        ? (6.0 + hash1(i * 9 + 5, fibSeed) * 14.0)
        : (18.0 + hash1(i * 9 + 5, fibSeed) * 48.0 * (0.45 + r.longBastFiber * 0.65))) * pxScale;
      const fibRad = Math.max(0.55, (0.55 + hash1(i * 9 + 6, fibSeed) * 0.95) * (0.55 + coarseAmp * 0.90) * pxScale);
      const curve1 = (hash1(i * 9 + 7, fibSeed) - 0.5) * (4.0 + r.fiberCurl * 14.0) * pxScale;
      const curve2 = (hash1(i * 9 + 8, fibSeed) - 0.5) * (2.5 + r.fiberCurl * 7.5) * pxScale;
      const shadeRoll = hash1(i * 9 + 11, fibSeed);

      let fR, fG, fB;
      if (shadeRoll < 0.58) {
        // Silky translucent bright cellulose strand
        const lift = 1.05 + colorVar * 0.14;
        fR = Math.min(1.0, bR01 * lift + 0.03);
        fG = Math.min(1.0, bG01 * lift + 0.025);
        fB = Math.min(1.0, bB01 * lift + 0.015);
      } else if (shadeRoll < 0.86) {
        // Slightly warm natural bast fiber
        fR = clamp01(bR01 * (0.94 - colorVar * 0.10));
        fG = clamp01(bG01 * (0.91 - colorVar * 0.12));
        fB = clamp01(bB01 * (0.85 - colorVar * 0.15));
      } else {
        // Unbleached darker inner-bark filament
        fR = clamp01(bR01 * (0.78 - colorVar * 0.22));
        fG = clamp01(bG01 * (0.72 - colorVar * 0.24));
        fB = clamp01(bB01 * (0.64 - colorVar * 0.26));
      }

      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const nx = -sa;
      const ny = ca;
      const steps = Math.max(8, Math.round(fibLen * 0.9));
      const radBound = fibRad > 1.0 ? 1 : 0;

      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const arc = Math.sin(t * Math.PI) * curve1 + Math.sin(t * twoPi) * curve2;
        const taper = Math.sin(t * Math.PI);
        const fx = sx + ca * fibLen * t + nx * arc;
        const fy = sy + sa * fibLen * t + ny * arc;
        const icx = Math.round(fx);
        const icy = Math.round(fy);

        for (let oy = -radBound; oy <= radBound; oy++) {
          let py = (icy + oy) % res;
          if (py < 0) py += res;
          const pRow = py * res;
          for (let ox = -radBound; ox <= radBound; ox++) {
            const dist = radBound === 0 ? 0.0 : Math.hypot(ox, oy);
            if (dist > fibRad + 0.55) continue;
            let px = (icx + ox) % res;
            if (px < 0) px += res;
            const idx = pRow + px;
            const wMask = (radBound === 0 ? 0.72 : smoothstep(fibRad + 0.55, 0.0, dist)) * (0.35 + 0.65 * taper);
            const blend = clamp01(wMask * (0.38 + colorVar * 0.34));

            rawAlR[idx] = rawAlR[idx] * (1.0 - blend) + fR * blend;
            rawAlG[idx] = rawAlG[idx] * (1.0 - blend) + fG * blend;
            rawAlB[idx] = rawAlB[idx] * (1.0 - blend) + fB * blend;

            heightBuf[idx] += (0.045 + coarseAmp * 0.055) * wMask * reliefMul;
            fiberBuf[idx] = Math.min(1.0, fiberBuf[idx] + 0.42 * wMask);
            poreBuf[idx] *= (1.0 - wMask * 0.35);
          }
        }
      }
    }
  }

  // Stage 3: Straw Splinters, Wood Chips & Recycled Cardboard Fragments
  if (r.strawChips > 0.02) {
    const chipSeed = seed + 797;
    const count = Math.max(4, Math.round(r.strawChips * (res >= 512 ? 155 : 85)));
    const reliefMul = 1.0 - effectivePress * 0.55;

    for (let i = 0; i < count; i++) {
      const cx = hash1(i * 8 + 1, chipSeed) * res;
      const cy = hash1(i * 8 + 2, chipSeed) * res;
      const ang = hash1(i * 8 + 3, chipSeed) * twoPi;
      const lenPx = (5.0 + hash1(i * 8 + 4, chipSeed) * 15.0) * pxScale;
      const halfW = (0.7 + hash1(i * 8 + 5, chipSeed) * 1.4) * pxScale;
      const kind = hash1(i * 8 + 6, chipSeed);

      let cR, cG, cB;
      if (kind < 0.38) {
        // Golden straw / dry bamboo stalk
        cR = 0.84; cG = 0.74; cB = 0.44;
      } else if (kind < 0.72) {
        // Warm tan wood chip / kraft cardboard fragment
        cR = 0.64; cG = 0.47; cB = 0.30;
      } else if (kind < 0.92) {
        // Dark brown bark splinter
        cR = 0.38; cG = 0.27; cB = 0.19;
      } else {
        // Subtle colored recycled rag / archival shard
        cR = 0.66; cG = 0.34; cB = 0.32;
      }

      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const nx = -sa;
      const ny = ca;
      const bound = Math.ceil(Math.max(lenPx * 0.55, halfW) + 1.5);
      const icx = Math.round(cx);
      const icy = Math.round(cy);

      for (let oy = -bound; oy <= bound; oy++) {
        let py = (icy + oy) % res;
        if (py < 0) py += res;
        const pRow = py * res;
        for (let ox = -bound; ox <= bound; ox++) {
          const along = ox * ca + oy * sa;
          const across = ox * nx + oy * ny;
          const uAlong = Math.abs(along) / (lenPx * 0.5 + 0.01);
          if (uAlong > 1.05) continue;
          const localHalfW = halfW * (1.0 - 0.45 * uAlong * uAlong);
          const vAcross = Math.abs(across) / (localHalfW + 0.01);
          if (vAcross > 1.15) continue;

          let px = (icx + ox) % res;
          if (px < 0) px += res;
          const idx = pRow + px;
          const m = smoothstep(1.05, 0.55, uAlong) * smoothstep(1.15, 0.35, vAcross);
          const mixAmt = m * 0.74;
          rawAlR[idx] = rawAlR[idx] * (1.0 - mixAmt) + cR * mixAmt;
          rawAlG[idx] = rawAlG[idx] * (1.0 - mixAmt) + cG * mixAmt;
          rawAlB[idx] = rawAlB[idx] * (1.0 - mixAmt) + cB * mixAmt;
          heightBuf[idx] += 0.10 * m * reliefMul;
          fiberBuf[idx] = Math.min(1.0, fiberBuf[idx] + 0.35 * m);
          poreBuf[idx] *= (1.0 - 0.55 * m);
        }
      }
    }
  }

  // Stage 4: Botanical Seed Hulls & Recycled Rag Flecks
  if (r.fleckSpecks > 0.02) {
    const spSeed = seed + 941;
    const count = Math.max(6, Math.round(r.fleckSpecks * (res >= 512 ? 190 : 105)));
    for (let i = 0; i < count; i++) {
      const cx = Math.round(hash1(i * 6 + 1, spSeed) * res) % res;
      const cy = Math.round(hash1(i * 6 + 2, spSeed) * res) % res;
      const rad = Math.max(0.65, (0.65 + hash1(i * 6 + 3, spSeed) * 1.25) * pxScale);
      const tone = hash1(i * 6 + 4, spSeed);
      let fr, fg, fb;
      if (tone < 0.65) {
        fr = 0.34 + tone * 0.25; fg = 0.27 + tone * 0.20; fb = 0.20 + tone * 0.14;
      } else if (tone < 0.90) {
        fr = 0.62; fg = 0.48; fb = 0.31;
      } else {
        // Subtle red/slate recycled rag lint speck
        fr = 0.66; fg = 0.26; fb = 0.28;
      }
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
          const m = smoothstep(rad + 0.4, 0.0, d) * 0.72;
          rawAlR[idx] = rawAlR[idx] * (1.0 - m) + fr * m;
          rawAlG[idx] = rawAlG[idx] * (1.0 - m) + fg * m;
          rawAlB[idx] = rawAlB[idx] * (1.0 - m) + fb * m;
          heightBuf[idx] += 0.03 * m;
        }
      }
    }
  }

  // Stage 5: Smooth Percentile Normalization & Toroidal Sobel Normal/Cavity Packing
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

  const macroHeight = new Float32Array(len);
  const blurTmp = new Float32Array(len);
  boxBlurToroidal(heightBuf, macroHeight, blurTmp, res, res, Math.max(4, Math.round(res * 0.045)));

  const colorRgba = new Uint8Array(len * 4);
  const mapRgba = new Uint8Array(len * 4);
  const poreRgba = new Uint8Array(len * 4);
  const mapF16 = new Uint16Array(len * 4);
  const poreF16 = new Uint16Array(len * 4);
  const pressSlopeScale = 1.0 - effectivePress * 0.42;
  const slopeGain = (2.3 * r.reliefGain * pressSlopeScale) * (res < 512 ? 0.85 : 1.0);
  const shadeStrength = 0.21 * r.reliefGain * pressSlopeScale;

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

      const cavity = clamp01(Math.max(crackBuf[idx], smoothstep(0.42, 0.06, h) * 0.72));
      const gxNorm = clamp01(gx * 0.5 + 0.5);
      const gyNorm = clamp01(gy * 0.5 + 0.5);

      mapRgba[idx4] = clampByte(h * 255.0);
      mapRgba[idx4 + 1] = clampByte(gxNorm * 255.0);
      mapRgba[idx4 + 2] = clampByte(gyNorm * 255.0);
      mapRgba[idx4 + 3] = clampByte(cavity * 255.0);
      mapF16[idx4] = floatToHalfBits(h);
      mapF16[idx4 + 1] = floatToHalfBits(gxNorm);
      mapF16[idx4 + 2] = floatToHalfBits(gyNorm);
      mapF16[idx4 + 3] = floatToHalfBits(cavity);

      const fib = clamp01(fiberBuf[idx]);
      const openPore = clamp01(poreBuf[idx]);
      const pBlock = clamp01(fib * 0.68 + (1.0 - openPore) * 0.32);
      const pDepth = clamp01(0.45 + (fib - 0.5) * 0.60 - cavity * 0.10);
      poreRgba[idx4] = clampByte(fib * 255.0);
      poreRgba[idx4 + 1] = clampByte(openPore * 255.0);
      poreRgba[idx4 + 2] = clampByte(pBlock * 255.0);
      poreRgba[idx4 + 3] = clampByte(pDepth * 255.0);
      poreF16[idx4] = floatToHalfBits(fib);
      poreF16[idx4 + 1] = floatToHalfBits(openPore);
      poreF16[idx4 + 2] = floatToHalfBits(pBlock);
      poreF16[idx4 + 3] = floatToHalfBits(pDepth);

      const ndotl = -gx * 0.65 - gy * 0.76;
      const hDetail = h - macroHeight[idx];
      const shade = clamp01(0.98 + ndotl * shadeStrength + hDetail * shadeStrength * 0.45 - cavity * 0.16 * r.valleyDepth);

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
    mapF16,
    poreF16,
    genMs: Math.round((tEnd - tStart) * 10) / 10
  };
}

/**
 * Procedural Panel, Timber, Stone, Trowel Gesso & Glaze Synthesizer
 * (`surfaceFamily: 'other'`).
 * Blends: Core Slab (Wood Grain + Knots / Mineral Slate / Cast Glass)
 *      -> Trowel Gesso / Quartzite Paste Coating
 *      -> Glaze Leveling & Voronoi Crazing Cracks
 *      -> Toroidal Sobel Normal & Pore Extraction
 */
function synthesizeOtherSurface(r, opts = {}) {
  const tStart = performance.now();
  const res = opts.res || 512;
  const len = res * res;
  const invRes = 1.0 / res;
  const pxScale = res / 512.0;
  const seed = ((opts.seed !== undefined ? opts.seed : r.seed) | 0) || 3101;
  const twoPi = Math.PI * 2.0;

  const coreType = r.panelCore || 'wood_grain';
  const isWood = coreType === 'wood_grain';
  const isGlass = coreType === 'cast_glass';

  const heightBuf = new Float32Array(len);
  const coreHeightBuf = new Float32Array(len);
  const coatHeightBuf = new Float32Array(len);
  const coatStreakBuf = new Float32Array(len);
  const crackBuf = new Float32Array(len);
  const fiberBuf = new Float32Array(len);
  const poreBuf = new Float32Array(len);
  const rawAlR = new Float32Array(len);
  const rawAlG = new Float32Array(len);
  const rawAlB = new Float32Array(len);
  const coatAlR = new Float32Array(len);
  const coatAlG = new Float32Array(len);
  const coatAlB = new Float32Array(len);

  const [baseR, baseG, baseB] = hexToRgbArray(r.baseColor);
  const bR01 = baseR / 255.0;
  const bG01 = baseG / 255.0;
  const bB01 = baseB / 255.0;

  const [cR, cG, cB] = hexToRgbArray(r.coatColor || '#f1ede4');
  const coatR01 = cR / 255.0;
  const coatG01 = cG / 255.0;
  const coatB01 = cB / 255.0;

  // Seamless toroidal grids
  const gMacroA = buildNoiseGrid(4, 4, seed + 13);
  const gMacroB = buildNoiseGrid(8, 8, seed + 47);
  const gWarpU = buildNoiseGrid(5, 5, seed + 83);
  const gWarpV = buildNoiseGrid(5, 5, seed + 127);
  const gRing = buildNoiseGrid(6, 6, seed + 163);
  const gCoatPatch = buildNoiseGrid(5, 5, seed + 199);

  // Longitudinal wood fibers (dense in X, elongated in Y) & vessel pits
  const fibPerX = isWood ? 86 : 44;
  const fibPerY = isWood ? 6 : 16;
  const gFib = buildNoiseGrid(fibPerX, fibPerY, seed + 239);
  const vesPerX = 68;
  const vesPerY = 10;
  const gVessel = buildNoiseGrid(vesPerX, vesPerY, seed + 281);

  // Fine mineral & chalk grit
  const gMicroA = buildNoiseGrid(42, 42, seed + 337);
  const gMicroB = buildNoiseGrid(96, 96, seed + 389);

  // Voronoi grids for stone rock cleavage and glaze crazing
  const fracCells = Math.max(5, Math.round(7 + r.stoneFracture * 6));
  const useFrac = r.stoneFracture > 0.02 || coreType === 'stone_slab';
  const fracVorA = useFrac ? buildVoronoiGrid(fracCells, seed + 449) : null;
  const fracVorB = useFrac ? buildVoronoiGrid(fracCells * 2, seed + 503) : null;

  const crazeCells = Math.max(6, Math.round(r.crackleScale));
  const useCraze = r.crackleWeb > 0.015;
  const crazeVor = useCraze ? buildVoronoiGrid(crazeCells, seed + 577) : null;

  // Toroidal burl knots / mineral concretions
  const knots = [];
  const kCount = Math.max(0, Math.min(6, r.knotCount | 0));
  for (let k = 0; k < kCount; k++) {
    knots.push({
      x: hash1(k * 7 + 1, seed + 641),
      y: hash1(k * 7 + 2, seed + 641),
      rad: 0.065 + hash1(k * 7 + 3, seed + 641) * 0.075,
      push: (0.045 + hash1(k * 7 + 4, seed + 641) * 0.055),
      dark: 0.55 + hash1(k * 7 + 5, seed + 641) * 0.35
    });
  }

  const ringFreq = Math.max(4, Math.round(r.woodRingFreq));
  const warpAmp = clamp01(r.grainWarp);
  const fibAmp = clamp01(r.woodFibers);
  const poreAmp = clamp01(r.vesselPores);
  const fracAmp = clamp01(r.stoneFracture);
  const coatAmt = clamp01(r.coatThickness);
  const trowelAmp = clamp01(r.trowelStrokes);
  const gritAmp = clamp01(r.quartzGrit);
  const polishAmp = clamp01(r.glazePolish);
  const crazeAmp = clamp01(r.crackleWeb);
  const colorVar = clamp01(r.colorVar);
  const valleyDepth = clamp01(r.valleyDepth);

  // Stage 1: Core Slab (Wood Grain + Knots / Stone Strata / Cast Glass)
  for (let y = 0; y < res; y++) {
    const v = y * invRes;
    const row = y * res;

    for (let x = 0; x < res; x++) {
      const u = x * invRes;
      const idx = row + x;

      const macro = sampleGridToroidal(gMacroA, u, v, 4, 4) * 0.65 + sampleGridToroidal(gMacroB, u, v, 8, 8) * 0.35;
      const wU = sampleGridToroidal(gWarpU, u, v, 5, 5) - 0.5;
      const wV = sampleGridToroidal(gWarpV, u, v, 5, 5) - 0.5;
      const mA = sampleGridToroidal(gMicroA, u, v, 42, 42);
      const mB = sampleGridToroidal(gMicroB, u, v, 96, 96);

      let ku = u + wU * (0.08 + warpAmp * 0.14);
      let kv = v + wV * (0.06 + warpAmp * 0.12);
      let knotShade = 0.0;
      let knotRingBoost = 0.0;

      // Toroidal burl knot vortices
      for (let k = 0; k < kCount; k++) {
        const kn = knots[k];
        let dx = u - kn.x;
        if (dx > 0.5) dx -= 1.0; else if (dx < -0.5) dx += 1.0;
        let dy = v - kn.y;
        if (dy > 0.5) dy -= 1.0; else if (dy < -0.5) dy += 1.0;
        const d = Math.hypot(dx * 1.25, dy * 0.68);
        if (d < kn.rad * 2.4) {
          const inf = smoothstep(kn.rad * 2.4, 0.0, d);
          const signX = dx >= 0 ? 1.0 : -1.0;
          ku += signX * inf * kn.push * (1.0 - d / (kn.rad * 2.4 + 1e-4));
          kv += (dy >= 0 ? 1.0 : -1.0) * inf * kn.push * 0.35;
          if (d < kn.rad) {
            const inner = 1.0 - d / kn.rad;
            knotRingBoost += inner * (0.65 + 0.35 * Math.cos(inner * Math.PI * 5.0));
            knotShade += Math.pow(inner, 1.3) * kn.dark;
          }
        }
      }
      ku = ((ku % 1.0) + 1.0) % 1.0;
      kv = ((kv % 1.0) + 1.0) % 1.0;

      let coreH = 0.5;
      let corePore = 0.0;
      let coreCrack = 0.0;
      let coreFib = 0.4;
      let shadeShift = (macro - 0.5) * 0.14;

      if (isWood) {
        // Cathedral arches + toroidal growth rings running along vertical axis
        const cathedral = Math.sin((v + wV * 0.35) * twoPi) * warpAmp * 0.38;
        const ringField = sampleGridToroidal(gRing, ku, kv, 6, 6);
        const phase = (ku * ringFreq + cathedral + (ringField - 0.5) * (0.45 + warpAmp * 1.45) + knotRingBoost * 1.2) * twoPi;
        const rawRing = Math.sin(phase) * 0.5 + 0.5;
        const latewood = Math.pow(rawRing, 1.65);

        const fibers = sampleGridToroidal(gFib, ku, kv, fibPerX, fibPerY);
        const ves = sampleGridToroidal(gVessel, ku, kv, vesPerX, vesPerY);
        const poreGate = 0.06 + poreAmp * 0.24;
        const pit = poreAmp > 0.02
          ? smoothstep(poreGate, 0.015, ves) * (0.35 + 0.65 * latewood) * poreAmp
          : 0.0;

        coreH = 0.44 + latewood * 0.24 + (fibers - 0.5) * (0.28 * fibAmp) + (mA - 0.5) * 0.07 - pit * 0.46;
        corePore = clamp01(pit * 0.88 + (1.0 - fibers) * 0.14 * fibAmp);
        coreCrack = pit * 0.85;
        coreFib = clamp01(0.32 + latewood * 0.34 + fibers * 0.34 * fibAmp);
        shadeShift += (latewood - 0.5) * 0.22 + (fibers - 0.5) * 0.14 * fibAmp - pit * 0.28 - knotShade * 0.32;
      } else if (isGlass) {
        // Soft slumped cast glass ripples
        const waveA = Math.sin((ku * Math.max(2, Math.round(ringFreq * 0.35)) + wV * warpAmp) * twoPi);
        const waveB = Math.cos((kv * Math.max(2, Math.round(ringFreq * 0.25)) - wU * warpAmp) * twoPi);
        const glassWave = (waveA * 0.62 + waveB * 0.38) * 0.5 + 0.5;
        const fineStreak = (sampleGridToroidal(gFib, ku, kv, fibPerX, fibPerY) - 0.5) * fibAmp * 0.12;
        coreH = 0.48 + (glassWave - 0.5) * 0.24 + (macro - 0.5) * 0.12 + fineStreak;
        corePore = clamp01(poreAmp * (1.0 - smoothstep(0.05, 0.28, mB)) * 0.25);
        coreFib = clamp01(0.20 + glassWave * 0.25);
        shadeShift += (glassWave - 0.5) * 0.08 + fineStreak * 0.35;
      } else {
        // Mineral / Slate Slab with stratified layers & travertine pockets
        const strata = Math.sin((v * Math.max(3, Math.round(ringFreq * 0.5)) + wU * (0.6 + warpAmp * 1.8) + macro * 0.7) * twoPi) * 0.5 + 0.5;
        const schist = sampleGridToroidal(gFib, kv, ku, fibPerX, fibPerY);
        const ves = sampleGridToroidal(gVessel, ku, kv, vesPerX, vesPerY);
        const rockPit = poreAmp > 0.02 ? smoothstep(0.08 + poreAmp * 0.22, 0.015, ves) * poreAmp : 0.0;
        coreH = 0.46 + (strata - 0.5) * 0.22 + (schist - 0.5) * 0.16 * fibAmp + (mA - 0.5) * 0.14 - rockPit * 0.40;
        corePore = clamp01(rockPit * 0.84 + (1.0 - mA) * 0.18);
        coreCrack = rockPit * 0.72;
        coreFib = clamp01(0.28 + strata * 0.28 + mA * 0.28);
        shadeShift += (strata - 0.5) * 0.18 + (macro - 0.5) * 0.14 - rockPit * 0.24 - knotShade * 0.20;
      }

      // Continuous Voronoi stone fracture / cleavage morph (lets even Wood crack into Slate!)
      if (fracVorA && fracAmp > 0.015) {
        const va = sampleVoronoiToroidal(fracVorA, ku, kv);
        const vb = sampleVoronoiToroidal(fracVorB, u, v);
        const maj = smoothstep(0.068, 0.004, va.edge) * fracAmp;
        const min = smoothstep(0.052, 0.005, vb.edge) * fracAmp * 0.55;
        const stepPlateau = (va.tone - 0.5) * 0.26 * fracAmp + (1.0 - va.f1 * 0.45) * 0.14 * fracAmp;
        coreH = coreH * (1.0 - fracAmp * 0.45) + (0.50 + stepPlateau) * (fracAmp * 0.45) - maj * 0.36 - min * 0.16;
        coreCrack = Math.max(coreCrack, clamp01(maj * 0.92 + min * 0.58));
        corePore = Math.max(corePore, clamp01((maj + min * 0.6) * 0.85));
        shadeShift += (va.tone - 0.5) * 0.14 * fracAmp - maj * 0.28;
      }

      // Core Albedo
      const cVarGain = 0.35 + colorVar * 1.15;
      const warmWood = isWood ? shadeShift * 0.08 * cVarGain : 0.0;
      const coreShade = clamp01(1.0 + shadeShift * cVarGain);
      rawAlR[idx] = clamp01(bR01 * coreShade + warmWood * 0.5);
      rawAlG[idx] = clamp01(bG01 * coreShade + warmWood * 0.1);
      rawAlB[idx] = clamp01(bB01 * coreShade - warmWood * 0.6);

      // Coat substrate base (subtle trowel wave + aggregate base before directional trowel pass)
      const cPatch = sampleGridToroidal(gCoatPatch, u, v, 5, 5);
      const trowelGrid = (sampleGridToroidal(gFib, u, v, 4, 24) * 0.5 + sampleGridToroidal(gFib, v, u, 6, 30) * 0.5);
      const gritGrain = Math.pow(mB, 1.5) * 0.68 + mA * 0.32;

      const coatBaseH = 0.52
        + (cPatch - 0.5) * 0.16
        + (trowelGrid - 0.5) * (0.24 * trowelAmp)
        + (gritGrain - 0.38) * (0.34 * gritAmp);

      coatHeightBuf[idx] = coatBaseH;
      coatAlR[idx] = clamp01(coatR01 * (1.0 + (cPatch - 0.5) * 0.07 - (1.0 - gritGrain) * gritAmp * 0.08));
      coatAlG[idx] = clamp01(coatG01 * (1.0 + (cPatch - 0.5) * 0.07 - (1.0 - gritGrain) * gritAmp * 0.08));
      coatAlB[idx] = clamp01(coatB01 * (1.0 + (cPatch - 0.5) * 0.06 - (1.0 - gritGrain) * gritAmp * 0.07));

      coreHeightBuf[idx] = coreH;
      crackBuf[idx] = coreCrack;
      fiberBuf[idx] = coreFib;
      poreBuf[idx] = corePore;
    }
  }

  // Stage 2A: Sweeping Toroidal Trowel / Palette-Knife Plaster Arcs (matches GS05-GS09!)
  if (trowelAmp > 0.04 && (coatAmt > 0.04 || trowelAmp > 0.35)) {
    const trSeed = seed + 727;
    const count = Math.max(8, Math.round((res >= 512 ? 54 : 32) * (0.25 + trowelAmp * 0.85)));
    for (let i = 0; i < count; i++) {
      const sx = hash1(i * 9 + 1, trSeed) * res;
      const sy = hash1(i * 9 + 2, trSeed) * res;
      const baseAng = (hash1(i * 9 + 3, trSeed) - 0.5) * twoPi;
      const passLen = (26.0 + hash1(i * 9 + 4, trSeed) * 86.0) * pxScale;
      const halfThick = (5.0 + hash1(i * 9 + 5, trSeed) * 14.0) * pxScale;
      const curve = (hash1(i * 9 + 6, trSeed) - 0.5) * 22.0 * pxScale;
      const polarity = hash1(i * 9 + 7, trSeed) > 0.38 ? 1.0 : -0.65;

      const ca = Math.cos(baseAng);
      const sa = Math.sin(baseAng);
      const nx = -sa;
      const ny = ca;
      const steps = Math.max(12, Math.round(passLen * 0.65));
      const rCross = Math.ceil(halfThick);

      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const arc = Math.sin(t * Math.PI) * curve;
        const cx = sx + ca * passLen * t + nx * arc;
        const cy = sy + sa * passLen * t + ny * arc;
        const taper = Math.sin(t * Math.PI);

        for (let k = -rCross; k <= rCross; k++) {
          const vNorm = k / (halfThick + 1e-4);
          if (Math.abs(vNorm) > 1.0) continue;
          const profile = 1.0 - vNorm * vNorm;
          // Raised edge bead & subtle knife bristle drag tracks across trowel width
          const edgeBead = smoothstep(0.55, 0.92, Math.abs(vNorm)) * 0.45;
          const dragGroove = Math.sin(vNorm * 14.0 + i * 1.9) * 0.20;
          const ridge = (profile * 0.55 + edgeBead + dragGroove) * taper * polarity * trowelAmp;

          let px = Math.round(cx + nx * k) % res;
          if (px < 0) px += res;
          let py = Math.round(cy + ny * k) % res;
          if (py < 0) py += res;
          const idx = py * res + px;
          coatHeightBuf[idx] += ridge * 0.22;
          coatStreakBuf[idx] = Math.max(coatStreakBuf[idx], Math.abs(ridge));
        }
      }
    }
  }

  // Stage 2B: Quartzite Aggregate Specks (matches GS14-GS16!)
  if (gritAmp > 0.08) {
    const grSeed = seed + 863;
    const count = Math.max(18, Math.round(gritAmp * (res >= 512 ? 320 : 170)));
    const coatWeight = coatAmt > 0.05 ? Math.max(0.35, coatAmt) : 0.75;
    for (let i = 0; i < count; i++) {
      const gx = Math.round(hash1(i * 6 + 1, grSeed) * res) % res;
      const gy = Math.round(hash1(i * 6 + 2, grSeed) * res) % res;
      const rad = Math.max(0.65, (0.7 + hash1(i * 6 + 3, grSeed) * 1.7) * pxScale);
      const kind = hash1(i * 6 + 4, grSeed);
      let qr, qg, qb, dh;
      if (kind < 0.48) {
        // Bright translucent quartzite crystal grain
        qr = Math.min(1.0, coatR01 * 1.08 + 0.05);
        qg = Math.min(1.0, coatG01 * 1.08 + 0.05);
        qb = Math.min(1.0, coatB01 * 1.06 + 0.04);
        dh = 0.14 * gritAmp;
      } else if (kind < 0.85) {
        // Warm amber/quartz sand fleck
        qr = 0.72; qg = 0.62; qb = 0.50;
        dh = 0.11 * gritAmp;
      } else {
        // Dark mica / basalt grit speck
        qr = 0.34; qg = 0.31; qb = 0.29;
        dh = -0.05 * gritAmp;
      }
      const rb = Math.ceil(rad);
      for (let dy = -rb; dy <= rb; dy++) {
        let py = (gy + dy) % res;
        if (py < 0) py += res;
        for (let dx = -rb; dx <= rb; dx++) {
          const d = Math.hypot(dx, dy);
          if (d > rad + 0.35) continue;
          let px = (gx + dx) % res;
          if (px < 0) px += res;
          const idx = py * res + px;
          const m = smoothstep(rad + 0.35, 0.0, d) * 0.76 * coatWeight;
          coatAlR[idx] = coatAlR[idx] * (1.0 - m) + qr * m;
          coatAlG[idx] = coatAlG[idx] * (1.0 - m) + qg * m;
          coatAlB[idx] = coatAlB[idx] * (1.0 - m) + qb * m;
          coatHeightBuf[idx] += dh * m;
          if (coatAmt <= 0.05) {
            rawAlR[idx] = rawAlR[idx] * (1.0 - m * 0.7) + qr * (m * 0.7);
            rawAlG[idx] = rawAlG[idx] * (1.0 - m * 0.7) + qg * (m * 0.7);
            rawAlB[idx] = rawAlB[idx] * (1.0 - m * 0.7) + qb * (m * 0.7);
            coreHeightBuf[idx] += dh * m;
          }
        }
      }
    }
  }

  // Stage 3: Composite Coat over Core Slab (with grain bleed-through on thin/medium coats)
  for (let i = 0; i < len; i++) {
    const ch = coreHeightBuf[i];
    const coH = coatHeightBuf[i];
    let effCoat = 0.0;
    if (coatAmt > 0.005) {
      // Coating settles into valleys first while letting high core crowns peek through when < 80%
      const bias = coatAmt + (0.56 - ch) * (1.0 - coatAmt) * 0.55 + (coH - 0.5) * 0.35;
      effCoat = clamp01(smoothstep(0.08, 0.92, bias) * (0.25 + 0.75 * coatAmt));
    }
    const hMix = ch * (1.0 - effCoat) + coH * effCoat + (trowelAmp * (1.0 - coatAmt) * coatStreakBuf[i] * 0.14);
    heightBuf[i] = hMix;

    rawAlR[i] = rawAlR[i] * (1.0 - effCoat) + coatAlR[i] * effCoat;
    rawAlG[i] = rawAlG[i] * (1.0 - effCoat) + coatAlG[i] * effCoat;
    rawAlB[i] = rawAlB[i] * (1.0 - effCoat) + coatAlB[i] * effCoat;

    crackBuf[i] *= (1.0 - effCoat * 0.80);
    poreBuf[i] = poreBuf[i] * (1.0 - effCoat * 0.78) + gritAmp * 0.24 * effCoat;
    fiberBuf[i] = clamp01(fiberBuf[i] * (1.0 - effCoat * 0.65) + effCoat * (0.35 + coatStreakBuf[i] * 0.45));
  }

  // Stage 4: Glaze Self-Leveling / Glassy Polish
  if (polishAmp > 0.10) {
    const blurRad = Math.max(1, Math.round((1.0 + polishAmp * 2.5) * pxScale));
    const leveled = new Float32Array(len);
    const blurTmp = new Float32Array(len);
    boxBlurToroidal(heightBuf, leveled, blurTmp, res, res, blurRad);
    const lvlBlend = smoothstep(0.10, 0.98, polishAmp) * 0.88;
    for (let i = 0; i < len; i++) {
      heightBuf[i] = heightBuf[i] * (1.0 - lvlBlend) + leveled[i] * lvlBlend;
      poreBuf[i] *= (1.0 - polishAmp * 0.88);
    }
  }

  // Stage 5: Thermal Glaze Crazing / Dried Plaster Crackle Web (carved AFTER leveling)
  if (crazeVor && crazeAmp > 0.015) {
    for (let y = 0; y < res; y++) {
      const v = y * invRes;
      const row = y * res;
      for (let x = 0; x < res; x++) {
        const u = x * invRes;
        const idx = row + x;
        const wU = (sampleGridToroidal(gWarpU, u, v, 5, 5) - 0.5) * 0.045;
        const wV = (sampleGridToroidal(gWarpV, u, v, 5, 5) - 0.5) * 0.045;
        const vu = ((u + wU) % 1.0 + 1.0) % 1.0;
        const vv = ((v + wV) % 1.0 + 1.0) % 1.0;
        const vor = sampleVoronoiToroidal(crazeVor, vu, vv);
        const crackW = 0.016 + crazeAmp * 0.022;
        const fissure = smoothstep(crackW, 0.002, vor.edge) * crazeAmp;
        if (fissure > 0.002) {
          heightBuf[idx] -= fissure * (0.28 + valleyDepth * 0.24);
          crackBuf[idx] = Math.max(crackBuf[idx], clamp01(fissure * 1.15));
          poreBuf[idx] = Math.max(poreBuf[idx], fissure * 0.85);
          const dk = 1.0 - fissure * (0.22 + valleyDepth * 0.28);
          rawAlR[idx] *= dk;
          rawAlG[idx] *= dk;
          rawAlB[idx] *= dk;
        }
      }
    }
  }

  // Stage 6: Percentile Normalization & Toroidal Sobel Normal Packing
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

  const macroHeight = new Float32Array(len);
  const blurTmp = new Float32Array(len);
  boxBlurToroidal(heightBuf, macroHeight, blurTmp, res, res, Math.max(4, Math.round(res * 0.045)));

  const colorRgba = new Uint8Array(len * 4);
  const mapRgba = new Uint8Array(len * 4);
  const poreRgba = new Uint8Array(len * 4);
  const mapF16 = new Uint16Array(len * 4);
  const poreF16 = new Uint16Array(len * 4);
  const polishDamp = 1.0 - polishAmp * 0.65;
  const slopeGain = (2.35 * r.reliefGain * polishDamp) * (res < 512 ? 0.85 : 1.0);
  const shadeStrength = (0.20 * r.reliefGain) * (1.0 - polishAmp * 0.45);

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

      const cavity = clamp01(Math.max(crackBuf[idx], smoothstep(0.40, 0.06, h) * 0.68));
      const gxNorm = clamp01(gx * 0.5 + 0.5);
      const gyNorm = clamp01(gy * 0.5 + 0.5);

      mapRgba[idx4] = clampByte(h * 255.0);
      mapRgba[idx4 + 1] = clampByte(gxNorm * 255.0);
      mapRgba[idx4 + 2] = clampByte(gyNorm * 255.0);
      mapRgba[idx4 + 3] = clampByte(cavity * 255.0);
      mapF16[idx4] = floatToHalfBits(h);
      mapF16[idx4 + 1] = floatToHalfBits(gxNorm);
      mapF16[idx4 + 2] = floatToHalfBits(gyNorm);
      mapF16[idx4 + 3] = floatToHalfBits(cavity);

      const fib = clamp01(fiberBuf[idx]);
      const openPore = clamp01(poreBuf[idx]);
      const pBlock = clamp01(fib * 0.65 + (1.0 - openPore) * 0.35);
      const pDepth = clamp01(0.45 + (fib - 0.5) * 0.60 - cavity * 0.10);
      poreRgba[idx4] = clampByte(fib * 255.0);
      poreRgba[idx4 + 1] = clampByte(openPore * 255.0);
      poreRgba[idx4 + 2] = clampByte(pBlock * 255.0);
      poreRgba[idx4 + 3] = clampByte(pDepth * 255.0);
      poreF16[idx4] = floatToHalfBits(fib);
      poreF16[idx4 + 1] = floatToHalfBits(openPore);
      poreF16[idx4 + 2] = floatToHalfBits(pBlock);
      poreF16[idx4 + 3] = floatToHalfBits(pDepth);

      const ndotl = -gx * 0.65 - gy * 0.76;
      const hDetail = h - macroHeight[idx];
      // Subtle glossy sheen lift on smooth glaze/glass peaks
      const sheen = polishAmp > 0.45 ? Math.max(0.0, ndotl) * (polishAmp - 0.45) * 0.16 : 0.0;
      const shade = clamp01(0.98 + ndotl * shadeStrength + hDetail * shadeStrength * 0.45 + sheen - cavity * 0.18 * valleyDepth);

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
    mapF16,
    poreF16,
    genMs: Math.round((tEnd - tStart) * 10) / 10
  };
}
