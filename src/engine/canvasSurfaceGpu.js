/**
 * Physical Canvas Surface Engine & Multi-Pass Procedural + Image-Extracted Heightmap Generator
 *
 * Pre-bakes a seamless WebGL2 TEXTURE_2D_ARRAY of 2 x 512x512 RGBA8 layers ONCE on change:
 *  - Layer 0: Base surface tile (colorRgba, mapRgba, poreRgba)
 *  - Layer 1: Pre-baked toroidal Debris, Cracks, Folds, Fibers, Wood Chips & Wear overlay
 *  - Stroke & panning runtime overhead: zero procedural loops, only hardware textureGrad() lookups.
 */

import {
  CREATOR_TEMPLATES,
  normalizeCreatorRecipe,
  recipeToPhysicsPreset,
  synthesizeCreatorSurface
} from './surfaceCreator.js';

export const SURFACE_TILE_RES = 512;
export const SURFACE_CHILD_COUNT = 1;
export const SURFACE_TOTAL_LAYERS = 2;

const _dummySurfaceArrayCache = new WeakMap();

export function getDummySurfaceArrayTex(gl) {
  if (!gl || gl.isContextLost()) return null;
  let tex = _dummySurfaceArrayCache.get(gl);
  if (tex) return tex;
  tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  const prevFlipY = !!gl.getParameter(gl.UNPACK_FLIP_Y_WEBGL);
  const prevPremul = !!gl.getParameter(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL);
  if (prevFlipY) gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  if (prevPremul) gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  const pixel = new Uint8Array([128, 128, 128, 255]);
  gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
  if (prevFlipY) gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  if (prevPremul) gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
  _dummySurfaceArrayCache.set(gl, tex);
  return tex;
}

export const SURFACE_PRESETS = {
  none: {
    id: 'none',
    label: 'FLAT (OFF)',
    hint: 'Direct 1:1 stroke response with zero surface resistance.',
    slip: 0.50,
    resist: 0.00,
    channel: 0.00,
    relief: 0.00,
    absorb: 0.00,
    sizing: 0.72,
    seepRate: 0.45,
    coarseness: 0.15,
    capillarity: 0.35,
    sootSnag: 0.25,
    backrun: 0.55,
    scale: 320,
    bgOpacity: 0.00,
    biomeMix: 0.00,
    patchMix: 0.00,
    allowRotate: 1.0,
    scaleSpread: 1.0,
    tint: [255, 255, 255]
  },
  raw_xuan: {
    id: 'raw_xuan',
    label: 'RAW XUAN (SHENG)',
    hint: 'Unsized Xuan paper: rapid nijimi feathering, long bast fibers & rich dry splits.',
    slip: 0.22,
    resist: 0.52,
    channel: 0.48,
    relief: 0.54,
    absorb: 0.92,
    sizing: 0.18,
    seepRate: 1.00,
    coarseness: 0.52,
    capillarity: 0.76,
    sootSnag: 0.62,
    backrun: 0.66,
    scale: 340,
    bgOpacity: 0.66,
    biomeMix: 0.88,
    patchMix: 0.62,
    allowRotate: 1.0,
    scaleSpread: 1.0,
    tint: [245, 240, 228]
  },
  half_xuan: {
    id: 'half_xuan',
    label: 'HALF-SIZED XUAN',
    hint: 'Ban Sheng Shu: balanced calligraphy ink bleed, luminous wash gradients & kasure.',
    slip: 0.34,
    resist: 0.42,
    channel: 0.38,
    relief: 0.44,
    absorb: 0.68,
    sizing: 0.52,
    seepRate: 0.72,
    coarseness: 0.42,
    capillarity: 0.58,
    sootSnag: 0.50,
    backrun: 0.72,
    scale: 320,
    bgOpacity: 0.62,
    biomeMix: 0.88,
    patchMix: 0.56,
    allowRotate: 1.0,
    scaleSpread: 1.0,
    tint: [246, 242, 232]
  },
  sized_xuan: {
    id: 'sized_xuan',
    label: 'SIZED XUAN (SHU)',
    hint: 'Alum-sized silk Xuan: crisp brushwork, slow diffusion & pronounced backrun rims.',
    slip: 0.64,
    resist: 0.26,
    channel: 0.20,
    relief: 0.28,
    absorb: 0.24,
    sizing: 0.88,
    seepRate: 0.28,
    coarseness: 0.25,
    capillarity: 0.26,
    sootSnag: 0.28,
    backrun: 0.86,
    scale: 300,
    bgOpacity: 0.56,
    biomeMix: 0.88,
    patchMix: 0.45,
    allowRotate: 1.0,
    scaleSpread: 1.0,
    tint: [248, 245, 238]
  },
  hemp: {
    id: 'hemp',
    label: 'MULBERRY / HEMP (MA ZHI)',
    hint: 'Coarse handmade bast fibers: dramatic tooth catching, heavy soot snagging & dry-brush splits.',
    slip: 0.16,
    resist: 0.80,
    channel: 0.68,
    relief: 0.82,
    absorb: 0.86,
    sizing: 0.28,
    seepRate: 0.90,
    coarseness: 0.85,
    capillarity: 0.72,
    sootSnag: 0.84,
    backrun: 0.60,
    scale: 380,
    bgOpacity: 0.72,
    biomeMix: 0.90,
    patchMix: 0.72,
    allowRotate: 1.0,
    scaleSpread: 1.0,
    tint: [236, 228, 210]
  },
  paper: {
    id: 'paper',
    label: 'COLD-PRESS PAPER',
    hint: 'Absorbent cold-press peaks catch light strokes & granulate.',
    slip: 0.24,
    resist: 0.56,
    channel: 0.22,
    relief: 0.58,
    absorb: 0.74,
    sizing: 0.38,
    seepRate: 0.78,
    coarseness: 0.58,
    capillarity: 0.60,
    sootSnag: 0.64,
    backrun: 0.70,
    scale: 340,
    bgOpacity: 0.62,
    biomeMix: 0.88,
    patchMix: 0.60,
    allowRotate: 1.0,
    scaleSpread: 1.0,
    tint: [242, 236, 224]
  },
  canvas: {
    id: 'canvas',
    label: 'WOVEN LINEN CANVAS',
    hint: 'Woven linen crown grabs thick paint; press harder to fill weave.',
    slip: 0.28,
    resist: 0.74,
    channel: 0.50,
    relief: 0.70,
    absorb: 0.54,
    sizing: 0.62,
    seepRate: 0.50,
    coarseness: 0.72,
    capillarity: 0.48,
    sootSnag: 0.74,
    backrun: 0.54,
    scale: 240,
    bgOpacity: 0.68,
    biomeMix: 0.78,
    patchMix: 0.48,
    allowRotate: 0.0,
    scaleSpread: 0.08,
    tint: [243, 238, 226]
  },
  wood: {
    id: 'wood',
    label: 'OAK WOOD GRAIN',
    hint: 'Strong directional oak grain channels paint & water along vessels.',
    slip: 0.52,
    resist: 0.62,
    channel: 0.88,
    relief: 0.66,
    absorb: 0.34,
    sizing: 0.70,
    seepRate: 0.42,
    coarseness: 0.66,
    capillarity: 0.52,
    sootSnag: 0.60,
    backrun: 0.58,
    scale: 420,
    bgOpacity: 0.72,
    biomeMix: 0.82,
    patchMix: 0.55,
    allowRotate: 0.0,
    scaleSpread: 0.20,
    tint: [222, 195, 160]
  },
  stone: {
    id: 'stone',
    label: 'SLATE / STONE',
    hint: 'High relief slate with deep fractures that break dry brushstrokes.',
    slip: 0.16,
    resist: 0.86,
    channel: 0.66,
    relief: 0.88,
    absorb: 0.60,
    sizing: 0.58,
    seepRate: 0.56,
    coarseness: 0.86,
    capillarity: 0.46,
    sootSnag: 0.82,
    backrun: 0.74,
    scale: 380,
    bgOpacity: 0.74,
    biomeMix: 0.88,
    patchMix: 0.68,
    allowRotate: 1.0,
    scaleSpread: 1.0,
    tint: [212, 210, 204]
  },
  cloth: {
    id: 'cloth',
    label: 'TWILL CLOTH',
    hint: 'Diagonal twill threads wick wet pigment outward into fibers.',
    slip: 0.20,
    resist: 0.78,
    channel: 0.58,
    relief: 0.76,
    absorb: 0.85,
    sizing: 0.24,
    seepRate: 0.92,
    coarseness: 0.76,
    capillarity: 0.82,
    sootSnag: 0.72,
    backrun: 0.50,
    scale: 210,
    bgOpacity: 0.70,
    biomeMix: 0.78,
    patchMix: 0.50,
    allowRotate: 0.0,
    scaleSpread: 0.08,
    tint: [232, 226, 214]
  },
  ceramic: {
    id: 'ceramic',
    label: 'GLAZED CERAMIC',
    hint: 'Glazed slick tiles let paint glide fast; hairline crazing catches edges.',
    slip: 0.86,
    resist: 0.16,
    channel: 0.18,
    relief: 0.24,
    absorb: 0.08,
    sizing: 0.94,
    seepRate: 0.18,
    coarseness: 0.20,
    capillarity: 0.16,
    sootSnag: 0.18,
    backrun: 0.82,
    scale: 360,
    bgOpacity: 0.58,
    biomeMix: 0.85,
    patchMix: 0.42,
    allowRotate: 1.0,
    scaleSpread: 0.75,
    tint: [245, 246, 242]
  },
  glass: {
    id: 'glass',
    label: 'SLICK GLASS',
    hint: 'Ultra-slippery non-absorbent surface: paint hydroplanes & smears long.',
    slip: 0.96,
    resist: 0.04,
    channel: 0.02,
    relief: 0.06,
    absorb: 0.02,
    sizing: 0.98,
    seepRate: 0.08,
    coarseness: 0.06,
    capillarity: 0.08,
    sootSnag: 0.06,
    backrun: 0.68,
    scale: 400,
    bgOpacity: 0.44,
    biomeMix: 0.85,
    patchMix: 0.18,
    allowRotate: 1.0,
    scaleSpread: 0.85,
    tint: [234, 243, 248]
  },
  custom: {
    id: 'custom',
    category: 'upload',
    label: 'CUSTOM UPLOADED IMAGE',
    hint: 'Auto-extracted height, slope & crevices from your uploaded photo.',
    slip: 0.32,
    resist: 0.62,
    channel: 0.42,
    relief: 0.66,
    absorb: 0.60,
    sizing: 0.46,
    seepRate: 0.68,
    coarseness: 0.64,
    capillarity: 0.58,
    sootSnag: 0.62,
    backrun: 0.66,
    scale: 380,
    bgOpacity: 0.78,
    biomeMix: 0.78,
    patchMix: 0.25,
    allowRotate: 0.0,
    scaleSpread: 0.14,
    tint: [255, 255, 255]
  },
  cotton_duck: {
    ...recipeToPhysicsPreset(CREATOR_TEMPLATES.cotton_duck.recipe, {
      id: 'cotton_duck',
      category: 'canvas',
      label: CREATOR_TEMPLATES.cotton_duck.label,
      hint: CREATOR_TEMPLATES.cotton_duck.hint,
      patchMix: 0.34
    })
  },
  primed_gesso: {
    ...recipeToPhysicsPreset(CREATOR_TEMPLATES.primed_gesso.recipe, {
      id: 'primed_gesso',
      category: 'canvas',
      label: CREATOR_TEMPLATES.primed_gesso.label,
      hint: CREATOR_TEMPLATES.primed_gesso.hint,
      patchMix: 0.28
    })
  },
  slub_linen: {
    ...recipeToPhysicsPreset(CREATOR_TEMPLATES.slub_linen.recipe, {
      id: 'slub_linen',
      category: 'canvas',
      label: CREATOR_TEMPLATES.slub_linen.label,
      hint: CREATOR_TEMPLATES.slub_linen.hint,
      patchMix: 0.42
    })
  },
  basket_panama: {
    ...recipeToPhysicsPreset(CREATOR_TEMPLATES.basket_panama.recipe, {
      id: 'basket_panama',
      category: 'canvas',
      label: CREATOR_TEMPLATES.basket_panama.label,
      hint: CREATOR_TEMPLATES.basket_panama.hint,
      patchMix: 0.36
    })
  },
  burlap: {
    ...recipeToPhysicsPreset(CREATOR_TEMPLATES.burlap.recipe, {
      id: 'burlap',
      category: 'canvas',
      label: CREATOR_TEMPLATES.burlap.label,
      hint: CREATOR_TEMPLATES.burlap.hint,
      patchMix: 0.48
    })
  },
  weathered_canvas: {
    ...recipeToPhysicsPreset(CREATOR_TEMPLATES.weathered_canvas.recipe, {
      id: 'weathered_canvas',
      category: 'canvas',
      label: CREATOR_TEMPLATES.weathered_canvas.label,
      hint: CREATOR_TEMPLATES.weathered_canvas.hint,
      patchMix: 0.56
    })
  }
};

export const SURFACE_CATEGORY_ORDER = {
  paper: ['raw_xuan', 'half_xuan', 'sized_xuan', 'hemp', 'paper'],
  canvas: ['canvas', 'cloth', 'cotton_duck', 'primed_gesso', 'slub_linen', 'basket_panama', 'burlap', 'weathered_canvas'],
  other: ['wood', 'stone', 'ceramic', 'glass']
};

export function getPresetCategory(typeId, customCategory = null) {
  if (typeId === 'none') return 'flat';
  if (typeId === 'custom') return 'upload';
  if (typeId === 'created') return customCategory || 'canvas';
  for (const cat in SURFACE_CATEGORY_ORDER) {
    if (SURFACE_CATEGORY_ORDER[cat].includes(typeId)) return cat;
  }
  return 'other';
}

function clamp01(v) {
  return v < 0 ? 0 : (v > 1 ? 1 : v);
}

function clampByte(v) {
  return v < 0 ? 0 : (v > 255 ? 255 : (v + 0.5) | 0);
}

function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0 || 1e-6));
  return t * t * (3.0 - 2.0 * t);
}

const _f32HalfBuf = new Float32Array(1);
const _u32HalfBuf = new Uint32Array(_f32HalfBuf.buffer);

export function floatToHalfBits(val) {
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

// Fast 32-bit integer spatial hash [0..1) using native Math.imul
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

function deriveChildSeed(parentSeed, childIdx) {
  let h = (Math.imul((parentSeed | 0) ^ 0x9e3779b9, 1597334677) + Math.imul((childIdx | 0) + 1, 2246822519)) | 0;
  h = Math.imul(h ^ (h >>> 15), 3266489917);
  h = h ^ (h >>> 13);
  return (h | 0) || 1337;
}

function buildNoiseGrid(perX, perY, seed) {
  const n = perX * perY;
  const g = new Float32Array(n);
  let idx = 0;
  for (let iy = 0; iy < perY; iy++) {
    for (let ix = 0; ix < perX; ix++) {
      g[idx++] = hash2i(ix, iy, seed);
    }
  }
  return g;
}

function sampleGridToroidal(grid, u, v, perX, perY) {
  const px = (u + 16.0) * perX;
  const py = (v + 16.0) * perY;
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

function sampleBastGrid(grid, wu, wv, kx, ky, perLong, perAcross) {
  const s = kx * wu + ky * wv;
  const t = -ky * wu + kx * wv;
  const n = sampleGridToroidal(grid, s, t, perLong, perAcross);
  const d = Math.abs(n * 2.0 - 1.0);
  const smoothRidge = 1.0 - d * d * (3.0 - 2.0 * d);
  return smoothRidge * smoothRidge * 0.88 + smoothRidge * 0.12;
}

/**
 * Toroidal Voronoi / Worley distance (squared-dist inner loop -> 4x faster).
 */
function buildTorusVoronoiPoints(cells, seed) {
  const ptsX = new Float32Array(cells * cells);
  const ptsY = new Float32Array(cells * cells);
  const ptsTone = new Float32Array(cells * cells);
  for (let cy = 0; cy < cells; cy++) {
    for (let cx = 0; cx < cells; cx++) {
      const idx = cy * cells + cx;
      ptsX[idx] = cx + 0.14 + hash2i(cx, cy, seed) * 0.72;
      ptsY[idx] = cy + 0.14 + hash2i(cx, cy, seed + 53) * 0.72;
      ptsTone[idx] = hash2i(cx, cy, seed + 131);
    }
  }
  return { cells, ptsX, ptsY, ptsTone };
}

function sampleTorusVoronoi(grid, u, v) {
  const c = grid.cells;
  const px = u * c;
  const py = v * c;
  const gx = Math.floor(px);
  const gy = Math.floor(py);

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
  const d1 = Math.sqrt(d1Sq);
  return { f1: d1, edge: Math.sqrt(d2Sq) - d1, tone: cellTone };
}

/**
 * Fast O(W*H) toroidal separable box blur on Float32Array.
 */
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

/**
 * Packs Height (0..1), Toroidal Sobel Normals (G=dH/dx, B=dH/dy), Cavity mask (A),
 * and shaded/speckled Albedo into contiguous RGBA8 Uint8Array buffers.
 */
function finalizeSurfaceMaps(res, heightBuf, crackBuf, speckR, speckG, speckB, speckAmt, tintRgb, opts = {}) {
  const len = res * res;
  const mapRgba = new Uint8Array(len * 4);
  const colorRgba = new Uint8Array(len * 4);
  const poreRgba = new Uint8Array(len * 4);
  const mapF16 = new Uint16Array(len * 4);
  const poreF16 = new Uint16Array(len * 4);
  const invert = !!opts.invertHeight;
  const slopeGain = opts.slopeGain !== undefined ? opts.slopeGain : 2.6;
  const shadeStrength = opts.shadeStrength !== undefined ? opts.shadeStrength : 0.22;
  const crackAoStrength = opts.crackAoStrength !== undefined ? opts.crackAoStrength : 0.28;
  const srcAlbedoRgba = opts.srcAlbedoRgba || null;
  const poreBuf = opts.poreBuf || null;
  const fiberBuf = opts.fiberBuf || null;

  const hist = opts.histScratch || new Uint32Array(256);
  hist.fill(0);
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
    const b = clampByte((heightBuf[i] - hMin) * scaleHist);
    hist[b]++;
  }
  const lowCut = Math.floor(len * 0.012);
  const highCut = Math.floor(len * 0.988);
  let acc = 0;
  let bLow = 0;
  let bHigh = 255;
  for (let b = 0; b < 256; b++) {
    acc += hist[b];
    if (acc >= lowCut) {
      bLow = b;
      break;
    }
  }
  acc = 0;
  for (let b = 255; b >= 0; b--) {
    acc += hist[b];
    if (acc >= (len - highCut)) {
      bHigh = b;
      break;
    }
  }
  const pLow = hMin + (bLow / 255.0) * rawSpan;
  const pHigh = Math.max(pLow + 1e-4, hMin + (bHigh / 255.0) * rawSpan);
  const invNorm = 1.0 / (pHigh - pLow);

  for (let i = 0; i < len; i++) {
    let hn = clamp01((heightBuf[i] - pLow) * invNorm);
    if (invert) hn = 1.0 - hn;
    heightBuf[i] = hn;
  }

  const macroHeight = opts.macroScratch || new Float32Array(len);
  const blurTmp = opts.blurScratch || new Float32Array(len);
  const macroR = Math.max(6, Math.round(res * 0.055));
  boxBlurToroidal(heightBuf, macroHeight, blurTmp, res, res, macroR);

  const tr = tintRgb[0];
  const tg = tintRgb[1];
  const tb = tintRgb[2];
  const roleMod = opts.roleShadeScale !== undefined ? opts.roleShadeScale : 1.0;

  for (let y = 0; y < res; y++) {
    const yUp = (y === 0 ? res - 1 : y - 1);
    const yDn = (y === res - 1 ? 0 : y + 1);
    const rUp = yUp * res;
    const rMd = y * res;
    const rDn = yDn * res;

    for (let x = 0; x < res; x++) {
      const xL = (x === 0 ? res - 1 : x - 1);
      const xR = (x === res - 1 ? 0 : x + 1);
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

      const cBase = crackBuf ? crackBuf[idx] : 0.0;
      const cavity = clamp01(Math.max(cBase, smoothstep(0.48, 0.08, h) * 0.82));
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

      const fib = fiberBuf ? clamp01(fiberBuf[idx]) : h;
      const openPore = poreBuf ? clamp01(poreBuf[idx]) : clamp01(Math.max(cBase, 1.0 - h * 0.72) * 0.78);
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

      const hDetail = h - macroHeight[idx];
      const hBalanced = 0.5 + hDetail * 0.90 + (macroHeight[idx] - 0.5) * 0.18;

      const ndotl = -gx * 0.65 - gy * 0.76;
      const wearTintShift = opts.wearTintShift !== undefined ? opts.wearTintShift : 0.0;
      const wearWarmth = opts.wearWarmth !== undefined ? opts.wearWarmth : 0.0;
      const patchBlotch = (hBalanced - 0.5) * (opts.wearMottle || 0.0);
      const shade = 1.0 + wearTintShift + patchBlotch + (ndotl * shadeStrength - cavity * crackAoStrength * 0.42 + (hBalanced - 0.5) * shadeStrength * 0.60) * roleMod;

      let ar, ag, ab;
      if (srcAlbedoRgba) {
        ar = srcAlbedoRgba[idx4] * (tr / 255.0);
        ag = srcAlbedoRgba[idx4 + 1] * (tg / 255.0);
        ab = srcAlbedoRgba[idx4 + 2] * (tb / 255.0);
        const cMod = 1.0 + ndotl * (shadeStrength * 0.40 * roleMod);
        ar *= cMod;
        ag *= cMod;
        ab *= cMod;
      } else {
        ar = tr * shade * (1.0 + wearWarmth * 0.25);
        ag = tg * shade;
        ab = tb * shade * (1.0 - wearWarmth * 0.45);
      }

      if (speckAmt && speckAmt[idx] > 0.002) {
        const sa = speckAmt[idx];
        const invSa = 1.0 - sa;
        ar = ar * invSa + speckR[idx] * sa;
        ag = ag * invSa + speckG[idx] * sa;
        ab = ab * invSa + speckB[idx] * sa;
      }

      colorRgba[idx4] = clampByte(ar);
      colorRgba[idx4 + 1] = clampByte(ag);
      colorRgba[idx4 + 2] = clampByte(ab);
      colorRgba[idx4 + 3] = 255;
    }
  }

  return { mapRgba, colorRgba, poreRgba, mapF16, poreF16 };
}

/**
 * Multi-Pass Procedural Surface Synthesizer (single layer variant).
 * variantRole: 'child' | 'patch_rough' | 'patch_calm'
 */
export function generateProceduralSurface(type = 'paper', opts = {}) {
  const tStart = performance.now();
  const res = opts.res || SURFACE_TILE_RES;
  const seed = (opts.seed | 0) || 1337;
  const variantRole = opts.variantRole || 'child';
  if (type === 'created' && opts.recipe) {
    return synthesizeCreatorSurface(opts.recipe, {
      res,
      seed,
      invertHeight: !!opts.invertHeight
    });
  }
  const tpl = CREATOR_TEMPLATES[type];
  if (tpl && tpl.recipe) {
    return synthesizeCreatorSurface(tpl.recipe, {
      res,
      seed,
      invertHeight: !!opts.invertHeight
    });
  }
  const preset = SURFACE_PRESETS[type] || SURFACE_PRESETS.paper;
  const len = res * res;

  const scratch = opts._scratch || null;
  const heightBuf = scratch ? scratch.heightBuf : new Float32Array(len);
  const crackBuf = scratch ? scratch.crackBuf : new Float32Array(len);
  const fiberBuf = scratch ? scratch.fiberBuf : new Float32Array(len);
  const poreBuf = scratch ? scratch.poreBuf : new Float32Array(len);
  const speckR = scratch ? scratch.speckR : new Float32Array(len);
  const speckG = scratch ? scratch.speckG : new Float32Array(len);
  const speckB = scratch ? scratch.speckB : new Float32Array(len);
  const speckAmt = scratch ? scratch.speckAmt : new Float32Array(len);
  if (scratch) {
    speckAmt.fill(0);
  }

  const invRes = 1.0 / res;
  const isRoughPatch = variantRole === 'patch_rough';
  const isCalmPatch = variantRole === 'patch_calm';

  // Prebuild toroidal lattice noise tables once per call
  const gMacroA = buildNoiseGrid(4, 4, seed + 7);
  const gMacroB = buildNoiseGrid(8, 8, seed + 104);
  const gWarpYA = buildNoiseGrid(4, 4, seed + 43);
  const gWarpYB = buildNoiseGrid(8, 8, seed + 140);
  const gMid12 = buildNoiseGrid(12, 12, seed + 101);
  const gMid24 = buildNoiseGrid(24, 24, seed + 199);
  const gFine64 = buildNoiseGrid(64, 64, seed + 251);

  const isXuan = (type === 'raw_xuan' || type === 'half_xuan' || type === 'sized_xuan' || type === 'hemp');

  // Preset-specific prebuilt grids (eliminates per-pixel hash overhead)
  let gF1 = null, gF2 = null, gF3 = null, gF4 = null;
  let gPulp16 = null, gPulp32 = null, gPulp10 = null, gPulp20 = null, gPulp40 = null, gTooth28 = null, gTooth56 = null;
  let gSlub12 = null, gFuzz36 = null, gFuzz72 = null, gRing6 = null, gFibX = null, gVesX = null;
  let stoneVorA = null, stoneVorB = null, ceramicVor = null;

  const pL1 = type === 'sized_xuan' ? 3 : 2;
  const pA1 = type === 'hemp' ? 8 : (type === 'sized_xuan' ? 13 : (isRoughPatch ? 12 : 10));
  const coarseScale = type === 'hemp' ? 1 : 0;

  if (isXuan) {
    gF1 = buildNoiseGrid(pL1, pA1, seed + 307);
    gF2 = buildNoiseGrid(pL1, pA1, seed + 419);
    gF3 = buildNoiseGrid(pL1 + 1, pA1 + 3 + coarseScale, seed + 503);
    gF4 = buildNoiseGrid(pL1 + 2, pA1 + 5, seed + 613);
    gPulp16 = buildNoiseGrid(isRoughPatch ? 20 : 16, isRoughPatch ? 20 : 16, seed + 709);
    gPulp32 = buildNoiseGrid(isRoughPatch ? 40 : 32, isRoughPatch ? 40 : 32, seed + 823);
  } else if (type === 'paper') {
    gF1 = buildNoiseGrid(3, 10, seed + 313);
    gF2 = buildNoiseGrid(3, 10, seed + 409);
    const baseHill = isRoughPatch ? 14 : (isCalmPatch ? 7 : 10);
    gPulp10 = buildNoiseGrid(baseHill, baseHill, seed + 521);
    gPulp20 = buildNoiseGrid(baseHill * 2, baseHill * 2, seed + 618);
    gPulp40 = buildNoiseGrid(baseHill * 4, baseHill * 4, seed + 715);
    const toothP = isRoughPatch ? 36 : (isCalmPatch ? 20 : 28);
    gTooth28 = buildNoiseGrid(toothP, toothP, seed + 641);
    gTooth56 = buildNoiseGrid(toothP * 2, toothP * 2, seed + 738);
  } else if (type === 'canvas') {
    gSlub12 = buildNoiseGrid(isRoughPatch ? 16 : 12, isRoughPatch ? 16 : 12, seed + 331);
  } else if (type === 'cloth') {
    gFuzz36 = buildNoiseGrid(36, 36, seed + 521);
    gFuzz72 = buildNoiseGrid(72, 72, seed + 618);
  } else if (type === 'wood') {
    gRing6 = buildNoiseGrid(6, 6, seed + 443);
    gFibX = buildNoiseGrid(4, isRoughPatch ? 52 : 42, seed + 619);
    gVesX = buildNoiseGrid(3, isRoughPatch ? 36 : 30, seed + 701);
  } else if (type === 'stone') {
    stoneVorA = buildTorusVoronoiPoints(isRoughPatch ? 11 : (isCalmPatch ? 6 : 8), seed + 19);
    stoneVorB = buildTorusVoronoiPoints(isRoughPatch ? 22 : (isCalmPatch ? 12 : 18), seed + 83);
  } else if (type === 'ceramic') {
    ceramicVor = buildTorusVoronoiPoints(isRoughPatch ? 9 : (isCalmPatch ? 4 : 6), seed + 41);
  }

  const warpAmt = isCalmPatch ? 0.11 : (isRoughPatch ? 0.18 : 0.15);
  const p1Start = performance.now();

  for (let y = 0; y < res; y++) {
    const v = y * invRes;
    const row = y * res;

    for (let x = 0; x < res; x++) {
      const u = x * invRes;
      const idx = row + x;

      const macroFbm = (sampleGridToroidal(gMacroA, u, v, 4, 4) * 0.6667 + sampleGridToroidal(gMacroB, u, v, 8, 8) * 0.3333);
      const midFbm = sampleGridToroidal(gMid12, u, v, 12, 12) * 0.65 + sampleGridToroidal(gMid24, u, v, 24, 24) * 0.35;
      const fineNoise = sampleGridToroidal(gFine64, u, v, 64, 64);

      const warpX = (macroFbm - 0.5) * warpAmt;
      const warpYFbm = (sampleGridToroidal(gWarpYA, u, v, 4, 4) * 0.6667 + sampleGridToroidal(gWarpYB, u, v, 8, 8) * 0.3333);
      const warpY = (warpYFbm - 0.5) * warpAmt;
      const wu = u + warpX;
      const wv = v + warpY;

      let h = 0.5;
      let crack = 0.0;
      let fib = 0.5;
      let openPore = 0.35;

      if (isXuan) {
        const f1 = sampleBastGrid(gF1, wu, wv, 3, 1, pL1, pA1);
        const f2 = sampleBastGrid(gF2, wu + 0.17, wv - 0.23, -1, 3, pL1, pA1);
        const f3 = sampleBastGrid(gF3, wu - warpX * 0.35, wv + warpY * 0.35, 2, 3, pL1 + 1, pA1 + 3 + coarseScale);
        const f4 = sampleBastGrid(gF4, wu + 0.31, wv + 0.11, 4, -1, pL1 + 2, pA1 + 5);

        const longFibers = clamp01(f1 * 0.32 + f2 * 0.32 + f3 * 0.22 + f4 * 0.14);
        const pP1 = isRoughPatch ? 20 : 16;
        const pP2 = isRoughPatch ? 40 : 32;
        const pulpClusters = sampleGridToroidal(gPulp16, wu, wv, pP1, pP1) * 0.65 + sampleGridToroidal(gPulp32, wu, wv, pP2, pP2) * 0.35;
        const sectorDensity = smoothstep(0.20, 0.82, macroFbm);

        let fiberGain = type === 'hemp' ? 0.54 : (type === 'sized_xuan' ? 0.28 : 0.44);
        let pulpGain = type === 'hemp' ? 0.28 : (type === 'sized_xuan' ? 0.38 : 0.34);
        const microGain = type === 'sized_xuan' ? 0.20 : 0.16;
        if (isRoughPatch) {
          fiberGain *= 1.18;
          pulpGain *= 1.12;
        } else if (isCalmPatch) {
          fiberGain *= 0.72;
          pulpGain *= 1.18;
        }

        const modulatedFibers = longFibers * (0.76 + 0.44 * sectorDensity);
        h = clamp01(modulatedFibers * fiberGain + pulpClusters * pulpGain + fineNoise * microGain + midFbm * 0.12);
        crack = smoothstep(0.46, 0.10, longFibers * 0.68 + pulpClusters * 0.32) * (type === 'hemp' ? 0.80 : (isCalmPatch ? 0.32 : 0.48));
        fib = clamp01(longFibers * 0.66 + pulpClusters * 0.22 + fineNoise * 0.12);
        openPore = clamp01(((1.0 - longFibers * 0.68) * 0.62 + (1.0 - pulpClusters) * 0.38) * (1.0 - 0.78 * (preset.sizing ?? 0.35)) * (0.80 + 0.38 * (1.0 - sectorDensity)));
      } else if (type === 'paper') {
        const baseHill = isRoughPatch ? 14 : (isCalmPatch ? 7 : 10);
        const toothP = isRoughPatch ? 36 : (isCalmPatch ? 20 : 28);
        const f1 = sampleBastGrid(gF1, wu, wv, 2, 1, 3, 10);
        const f2 = sampleBastGrid(gF2, wu + 0.29, wv - 0.13, -1, 2, 3, 10);
        const fiberWeb = f1 * 0.5 + f2 * 0.5;
        const cottonHills = (
          sampleGridToroidal(gPulp10, wu, wv, baseHill, baseHill) * 4.0 +
          sampleGridToroidal(gPulp20, wu, wv, baseHill * 2, baseHill * 2) * 2.0 +
          sampleGridToroidal(gPulp40, wu, wv, baseHill * 4, baseHill * 4)
        ) * 0.14285714;
        const tooth = (
          sampleGridToroidal(gTooth28, wu, wv, toothP, toothP) * 0.6667 +
          sampleGridToroidal(gTooth56, wu, wv, toothP * 2, toothP * 2) * 0.3333
        );
        const pits = smoothstep(isRoughPatch ? 0.36 : 0.32, 0.08, cottonHills * 0.58 + tooth * 0.42);
        if (isCalmPatch) {
          h = cottonHills * 0.52 + tooth * 0.22 + fiberWeb * 0.10 + fineNoise * 0.10 - pits * 0.07;
          crack = pits * 0.42;
        } else if (isRoughPatch) {
          h = cottonHills * 0.32 + tooth * 0.38 + fiberWeb * 0.20 + fineNoise * 0.14 - pits * 0.20;
          crack = pits * 0.84;
        } else {
          h = cottonHills * 0.40 + tooth * 0.32 + fiberWeb * 0.14 + fineNoise * 0.14 - pits * 0.14;
          crack = pits * 0.68;
        }
        fib = clamp01(fiberWeb * 0.38 + tooth * 0.44 + cottonHills * 0.18);
        openPore = clamp01(pits * 0.55 + (1.0 - tooth) * 0.45);
      } else if (type === 'canvas') {
        const warpFreq = 26.0;
        const warpPhase = (u + (macroFbm - 0.5) * 0.010) * Math.PI * 2.0 * warpFreq;
        const weftPhase = (v + (midFbm - 0.5) * 0.010) * Math.PI * 2.0 * warpFreq;
        const slubPer = isRoughPatch ? 16 : 12;
        const slubAmp = isRoughPatch ? 0.34 : (isCalmPatch ? 0.14 : 0.24);
        const slub = (1.0 - slubAmp * 0.5) + slubAmp * sampleGridToroidal(gSlub12, u, v, slubPer, slubPer);
        const tx = Math.cos(warpPhase);
        const ty = Math.cos(weftPhase);
        const threadPow = isCalmPatch ? 0.58 : (isRoughPatch ? 0.84 : 0.72);
        const threadX = Math.pow(Math.max(0.0, tx * 0.5 + 0.5), threadPow) * slub;
        const threadY = Math.pow(Math.max(0.0, ty * 0.5 + 0.5), threadPow);
        const basketCheck = Math.sin(warpPhase * 0.5) * Math.sin(weftPhase * 0.5);
        const weave = Math.max(threadX, threadY) * 0.72 + (threadX * threadY) * 0.28 + basketCheck * 0.12;
        const pit = smoothstep(0.42, 0.08, weave);
        h = weave * (isCalmPatch ? 0.64 : 0.74) + midFbm * 0.12 + fineNoise * 0.14;
        crack = pit * (isRoughPatch ? 0.78 : (isCalmPatch ? 0.44 : 0.65));
        fib = clamp01(h);
        openPore = clamp01(pit * 0.75 + (1.0 - h) * 0.25);
      } else if (type === 'cloth') {
        const freq = 24.0;
        const diagA = (2.0 * u + v + (macroFbm - 0.5) * 0.016) * Math.PI * 2.0 * freq;
        const diagB = (u - 2.0 * v + (midFbm - 0.5) * 0.016) * Math.PI * 2.0 * freq;
        const ribA = Math.pow(Math.max(0.0, Math.cos(diagA) * 0.5 + 0.5), isCalmPatch ? 0.52 : 0.65);
        const ribB = Math.pow(Math.max(0.0, Math.cos(diagB) * 0.5 + 0.5), isCalmPatch ? 0.62 : 0.75);
        const twill = ribA * 0.62 + ribB * 0.38;
        const fuzz = sampleGridToroidal(gFuzz36, wu, wv, 36, 36) * 0.6667 + sampleGridToroidal(gFuzz72, wu, wv, 72, 72) * 0.3333;
        h = twill * (isRoughPatch ? 0.70 : (isCalmPatch ? 0.54 : 0.64)) + fuzz * 0.26 + fineNoise * 0.10;
        crack = smoothstep(0.45, 0.12, twill) * (isRoughPatch ? 0.85 : (isCalmPatch ? 0.50 : 0.75));
        fib = clamp01(h);
        openPore = clamp01(crack * 0.75 + (1.0 - h) * 0.25);
      } else if (type === 'wood') {
        const ringWarp = (macroFbm - 0.5) * (isRoughPatch ? 0.42 : 0.32) + (midFbm - 0.5) * 0.09 + (sampleGridToroidal(gRing6, u, v, 6, 6) - 0.5) * 0.14;
        const rVal = (v * (isRoughPatch ? 10.0 : (isCalmPatch ? 6.0 : 8.0)) + ringWarp) * Math.PI * 2.0;
        const latewood = Math.pow(Math.sin(rVal) * 0.5 + 0.5, 1.75);
        const fibPerY = isRoughPatch ? 52 : 42;
        const vesPerY = isRoughPatch ? 36 : 30;
        const fibers = sampleGridToroidal(gFibX, wu, wv, 4, fibPerY);
        const vesselN = sampleGridToroidal(gVesX, wu + 0.21, wv + 0.09, 3, vesPerY);
        const poreGate = isRoughPatch ? 0.18 : (isCalmPatch ? 0.09 : 0.14);
        const pores = smoothstep(poreGate, 0.02, vesselN) * (0.4 + 0.6 * latewood);
        h = 0.42 + latewood * 0.32 + fibers * 0.20 + midFbm * 0.08 - pores * 0.44;
        crack = pores * 0.90;
        fib = clamp01(0.35 + latewood * 0.35 + fibers * 0.30);
        openPore = clamp01(pores * 0.85 + 0.15 * (1.0 - fibers));
      } else if (type === 'stone') {
        const uW = ((wu % 1.0) + 1.0) % 1.0;
        const vW = ((wv % 1.0) + 1.0) % 1.0;
        const va = sampleTorusVoronoi(stoneVorA, uW, vW);
        const vb = sampleTorusVoronoi(stoneVorB, u, v);
        const majorCrack = smoothstep(isRoughPatch ? 0.068 : 0.055, 0.004, va.edge);
        const minorCrack = smoothstep(isRoughPatch ? 0.056 : 0.045, 0.005, vb.edge) * (isCalmPatch ? 0.32 : 0.55);
        const plateau = va.tone * 0.22 + (1.0 - va.f1 * 0.35) * 0.24 + midFbm * 0.32 + fineNoise * 0.22;
        h = plateau - majorCrack * (isCalmPatch ? 0.30 : 0.50) - minorCrack * 0.25;
        crack = clamp01(majorCrack + minorCrack * 0.65);
        fib = clamp01(h);
        openPore = clamp01(crack * 0.82 + (1.0 - (preset.sizing ?? 0.7)) * 0.18);
      } else if (type === 'ceramic') {
        const uW = ((u + (macroFbm - 0.5) * 0.04) % 1.0 + 1.0) % 1.0;
        const vW = ((v + (midFbm - 0.5) * 0.04) % 1.0 + 1.0) % 1.0;
        const vc = sampleTorusVoronoi(ceramicVor, uW, vW);
        const craze = smoothstep(isRoughPatch ? 0.032 : (isCalmPatch ? 0.012 : 0.024), 0.002, vc.edge);
        const glazeWave = midFbm * 0.34 + macroFbm * 0.22 + 0.44;
        h = glazeWave - craze * (isCalmPatch ? 0.22 : 0.44);
        crack = craze * (isCalmPatch ? 0.45 : 0.90);
        fib = clamp01(h);
        openPore = clamp01(crack * 0.82 + (1.0 - (preset.sizing ?? 0.7)) * 0.18);
      } else if (type === 'glass') {
        const wave = Math.sin((wu * 2.0 + wv * 1.0) * Math.PI * 2.0) * (isRoughPatch ? 0.08 : 0.05);
        h = 0.50 + midFbm * (isCalmPatch ? 0.18 : 0.28) + wave + fineNoise * 0.12;
        crack = 0.0;
        fib = clamp01(h);
        openPore = clamp01(crack * 0.82 + (1.0 - (preset.sizing ?? 0.7)) * 0.18);
      }

      heightBuf[idx] = h;
      crackBuf[idx] = crack;
      fiberBuf[idx] = fib;
      poreBuf[idx] = openPore;
    }
  }

  const p4Start = performance.now();
  // World-space GLSL debris & wear passes now handle specks, wood chips, fibers, cracks, and folds
  // cleanly by seed & user toggles. Only patch_rough (layer 4) bakes extra coarse pitting/wear speckles.
  const baseSpeck = type === 'hemp' ? 280 : (isXuan ? 160 : (type === 'paper' ? 210 : (type === 'stone' ? 320 : (type === 'cloth' ? 140 : (type === 'ceramic' ? 75 : 0)))));
  const speckCount = isRoughPatch ? Math.round(baseSpeck * 2.2) : 0;
  for (let s = 0; s < speckCount; s++) {
    const sx = (hash1(s, seed + 17) * res) | 0;
    const sy = (hash1(s, seed + 89) * res) | 0;
    const sizeRoll = hash1(s, seed + 233);
    const rad = sizeRoll > (isRoughPatch ? 0.62 : 0.78) ? 1 : 0;
    const kind = hash1(s, seed + 389);

    let sr = 64, sg = 58, sb = 52, sa = 0.58, dh = -0.04;
    if (isXuan) {
      if (kind < 0.58) {
        sr = 148; sg = 112; sb = 74; sa = 0.42 + kind * 0.34; dh = 0.05;
      } else if (kind < 0.90) {
        sr = 68; sg = 60; sb = 52; sa = 0.38 + kind * 0.25; dh = -0.04;
      } else {
        sr = 88; sg = 118; sb = 136; sa = 0.36; dh = 0.03;
      }
    } else if (type === 'paper') {
      if (kind < 0.62) {
        sr = 52; sg = 48; sb = 44; sa = 0.44 + kind * 0.36; dh = -0.05;
      } else if (kind < 0.86) {
        sr = 182; sg = 124; sb = 76; sa = 0.48; dh = 0.06;
      } else {
        sr = 74; sg = 118; sb = 148; sa = 0.42; dh = 0.03;
      }
    } else if (type === 'stone') {
      if (kind < 0.6) {
        sr = 85; sg = 82; sb = 78; sa = 0.52; dh = -0.10;
      } else {
        sr = 236; sg = 232; sb = 222; sa = 0.44; dh = 0.07;
      }
    } else if (type === 'cloth') {
      sr = 138; sg = 124; sb = 108; sa = 0.36; dh = 0.05;
    } else if (type === 'ceramic') {
      sr = 98; sg = 92; sb = 86; sa = 0.40; dh = -0.03;
    }

    // Occasional elongated wood chip / micro-fiber in baked patch_rough & base tiles
    const isChip = (isXuan || type === 'paper' || isRoughPatch) && sizeRoll > 0.84;
    const chipLen = isChip ? (isRoughPatch ? 3 : 2) : rad;
    const ang = hash1(s, seed + 503) * Math.PI * 2.0;
    const ca = Math.cos(ang);
    const saRot = Math.sin(ang);

    for (let dy = -chipLen; dy <= chipLen; dy++) {
      for (let dx = -chipLen; dx <= chipLen; dx++) {
        if (!isChip) {
          if (rad > 0 && Math.abs(dx) + Math.abs(dy) > 1 && hash1(s + dx * 3 + dy, seed) < 0.40) continue;
        } else {
          const rx = dx * ca + dy * saRot;
          const ry = -dx * saRot + dy * ca;
          if (Math.abs(rx) > chipLen || Math.abs(ry) > 0.85) continue;
        }
        const px = (sx + dx + res) % res;
        const py = (sy + dy + res) % res;
        const idx = py * res + px;
        const distFall = isChip ? 0.88 : (dx === 0 && dy === 0 ? 1.0 : 0.55);
        speckR[idx] = sr;
        speckG[idx] = sg;
        speckB[idx] = sb;
        speckAmt[idx] = Math.max(speckAmt[idx], sa * distFall);
        heightBuf[idx] += dh;
        if (isRoughPatch && dh < 0) crackBuf[idx] = Math.min(1.0, crackBuf[idx] + 0.18);
      }
    }
  }

  let slopeGain = type === 'glass' ? 0.6 : (type === 'ceramic' || type === 'sized_xuan' ? 1.3 : (type === 'hemp' ? 3.0 : 2.6));
  let shadeStrength = type === 'glass' ? 0.05 : (type === 'ceramic' || type === 'sized_xuan' ? 0.09 : (type === 'paper' || isXuan ? 0.13 : 0.24));
  let crackAoStrength = type === 'paper' || isXuan ? 0.15 : (type === 'ceramic' ? 0.22 : 0.30);
  let roleShadeScale = 1.0;
  let wearTintShift = 0.0;
  let wearWarmth = 0.0;
  let wearMottle = 0.0;
  if (isRoughPatch) {
    slopeGain *= 1.30;
    crackAoStrength *= 1.40;
    roleShadeScale = 1.48;
    wearTintShift = -0.042;
    wearWarmth = 0.045;
    wearMottle = 0.085;
  } else if (isCalmPatch) {
    slopeGain *= 0.62;
    crackAoStrength *= 0.52;
    roleShadeScale = 0.58;
    wearTintShift = 0.022;
    wearWarmth = -0.015;
    wearMottle = 0.035;
  }

  const packed = finalizeSurfaceMaps(res, heightBuf, crackBuf, speckR, speckG, speckB, speckAmt, preset.tint, {
    invertHeight: !!opts.invertHeight,
    slopeGain,
    shadeStrength,
    crackAoStrength,
    roleShadeScale,
    wearTintShift,
    wearWarmth,
    wearMottle,
    fiberBuf,
    poreBuf,
    histScratch: scratch ? scratch.histScratch : null,
    macroScratch: scratch ? scratch.macroScratch : null,
    blurScratch: scratch ? scratch.blurScratch : null
  });

  const tEnd = performance.now();
  return {
    width: res,
    height: res,
    colorRgba: packed.colorRgba,
    mapRgba: packed.mapRgba,
    poreRgba: packed.poreRgba,
    mapF16: packed.mapF16,
    poreF16: packed.poreF16,
    genMs: Math.round((tEnd - tStart) * 10) / 10,
    passDetailMs: {
      structureAndCracks: Math.round((p4Start - p1Start) * 10) / 10,
      specksSobelAlbedo: Math.round((tEnd - p4Start) * 10) / 10
    }
  };
}

function createDebrisScratch(len) {
  return {
    preR: new Float32Array(len),
    preG: new Float32Array(len),
    preB: new Float32Array(len),
    colA: new Float32Array(len),
    dhBuf: new Float32Array(len),
    sxBuf: new Float32Array(len),
    syBuf: new Float32Array(len),
    cavBuf: new Float32Array(len),
    fibBuf: new Float32Array(len),
    porBuf: new Float32Array(len),
    toothBuf: new Float32Array(len)
  };
}

/**
 * Fast CPU toroidal baker (~2-3ms) for Layer 1:
 * Pre-renders seed-varied wear blotches, paper folds, hairline cracks, stray fibers,
 * wood/bark chips, and mineral/chaff specks into seamless premultiplied RGBA8 tiles
 * so GLSL background panning and brushes pay ZERO procedural loop cost per pixel.
 */
export function generateDebrisLayer(res = SURFACE_TILE_RES, opts = {}) {
  const tStart = performance.now();
  const len = res * res;
  const seed = (opts.seed | 0) || 1337;
  const patchMix = clamp01(opts.patchMix !== undefined ? opts.patchMix : 0.58);
  const dt = opts.debrisTypes || createDefaultDebrisTypes();

  const sc = opts._scratch || createDebrisScratch(len);
  const { preR, preG, preB, colA, dhBuf, sxBuf, syBuf, cavBuf, fibBuf, porBuf, toothBuf } = sc;
  preR.fill(0);
  preG.fill(0);
  preB.fill(0);
  colA.fill(0);
  dhBuf.fill(0);
  sxBuf.fill(0);
  syBuf.fill(0);
  cavBuf.fill(0);
  fibBuf.fill(0);
  porBuf.fill(0);
  toothBuf.fill(0);

  const colorRgba = new Uint8Array(len * 4);
  const mapRgba = new Uint8Array(len * 4);
  const poreRgba = new Uint8Array(len * 4);
  const mapF16 = new Uint16Array(len * 4);
  const poreF16 = new Uint16Array(len * 4);

  const anyEnabled = !!(dt.specks || dt.woodChips || dt.fibers || dt.cracks || dt.folds || dt.wear);
  if (patchMix > 0.01 && anyEnabled) {
    const blendOver = (idx, r01, g01, b01, a) => {
      if (a <= 0.002) return;
      const ca = a > 1.0 ? 1.0 : a;
      const invA = 1.0 - ca;
      preR[idx] = preR[idx] * invA + r01 * ca;
      preG[idx] = preG[idx] * invA + g01 * ca;
      preB[idx] = preB[idx] * invA + b01 * ca;
      colA[idx] = colA[idx] * invA + ca;
    };

    const pScale = smoothstep(0.02, 0.98, patchMix);

    // 1. Irregular Scuffed / Weathered Blotches & Patches
    if (dt.wear) {
      const wearSeed = seed + 701;
      const count = Math.max(2, Math.round(2 + pScale * 14));
      for (let i = 0; i < count; i++) {
        const cx = hash1(i * 7 + 1, wearSeed) * res;
        const cy = hash1(i * 7 + 2, wearSeed) * res;
        const ang = hash1(i * 7 + 3, wearSeed) * Math.PI * 2.0;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const maxR = (18.0 + hash1(i * 7 + 4, wearSeed) * 32.0) * (0.85 + 0.30 * pScale);
        const strength = (0.52 + 0.48 * hash1(i * 7 + 5, wearSeed)) * (0.55 + 0.45 * pScale);
        const isDarkWear = hash1(i * 7 + 6, wearSeed) < 0.66;
        const wr = isDarkWear ? 0.36 : 0.99;
        const wg = isDarkWear ? 0.29 : 0.97;
        const wb = isDarkWear ? 0.22 : 0.92;
        const baseA = (isDarkWear ? 0.14 : 0.17) * strength;
        const dhVal = (isDarkWear ? -0.055 : 0.038) * strength;

        const rBound = Math.ceil(maxR * 1.46);
        const icx = Math.round(cx);
        const icy = Math.round(cy);
        for (let dy = -rBound; dy <= rBound; dy++) {
          let py = (icy + dy) % res;
          if (py < 0) py += res;
          const pRow = py * res;
          for (let dx = -rBound; dx <= rBound; dx++) {
            const rx = dx * ca + dy * sa;
            const ry = -dx * sa + dy * ca;
            const r2 = rx * rx + ry * ry;
            if (r2 > maxR * maxR * 2.15) continue;
            const rLen = Math.sqrt(r2) || 1e-4;
            const ux = rx / rLen;
            const uy = ry / rLen;
            const cos3 = 4.0 * ux * ux * ux - 3.0 * ux;
            const sin2 = 2.0 * ux * uy;
            const radMod = maxR * (1.0 + 0.24 * cos3 + 0.18 * sin2);
            if (rLen >= radMod) continue;
            let w = smoothstep(radMod, radMod * 0.18, rLen);
            w = w * w;
            let px = (icx + dx) % res;
            if (px < 0) px += res;
            const idx = pRow + px;
            blendOver(idx, wr, wg, wb, baseA * w);
            dhBuf[idx] += dhVal * w;
            porBuf[idx] += 0.26 * w * strength;
            toothBuf[idx] += 0.18 * w * strength;
            if (isDarkWear) cavBuf[idx] += 0.16 * w * strength;
          }
        }
      }
    }

    // 2. Paper Folds & Soft Creases
    if (dt.folds) {
      const foldSeed = seed + 503;
      const count = Math.max(1, Math.round(1 + pScale * 10));
      for (let i = 0; i < count; i++) {
        const cx = hash1(i * 7 + 1, foldSeed) * res;
        const cy = hash1(i * 7 + 2, foldSeed) * res;
        const ang = hash1(i * 7 + 3, foldSeed) * Math.PI * 2.0;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const halfL = 26.0 + hash1(i * 7 + 4, foldSeed) * 44.0;
        const wFold = 3.8 + hash1(i * 7 + 5, foldSeed) * 5.6;
        const bow = (hash1(i * 7 + 6, foldSeed) - 0.5) * 11.0;
        const phase = hash1(i * 7 + 7, foldSeed) * Math.PI * 2.0;
        const strength = 0.65 + 0.35 * pScale;

        const rBoundX = Math.ceil(Math.abs(ca) * (halfL + wFold * 3.0) + Math.abs(sa) * (wFold * 3.2 + Math.abs(bow)));
        const rBoundY = Math.ceil(Math.abs(sa) * (halfL + wFold * 3.0) + Math.abs(ca) * (wFold * 3.2 + Math.abs(bow)));
        const icx = Math.round(cx);
        const icy = Math.round(cy);

        for (let dy = -rBoundY; dy <= rBoundY; dy++) {
          let py = (icy + dy) % res;
          if (py < 0) py += res;
          const pRow = py * res;
          for (let dx = -rBoundX; dx <= rBoundX; dx++) {
            const rx = dx * ca + dy * sa;
            const ry = -dx * sa + dy * ca;
            const clx = rx < -halfL ? -halfL : (rx > halfL ? halfL : rx);
            const cn = clx / halfL;
            const bowY = bow * (1.0 - cn * cn);
            const uLat = (ry - bowY) / wFold;
            const dxEnd = Math.abs(rx - clx) / (wFold * 1.6);
            const rEnd = Math.hypot(dxEnd, uLat);
            if (rEnd >= 2.5) continue;
            const env = smoothstep(halfL, halfL * 0.22, Math.abs(clx)) * smoothstep(2.5, 0.0, rEnd);
            if (env <= 0.002) continue;
            const flutter = 0.74 + 0.26 * Math.sin(cn * 9.5 + phase);
            const bell = Math.exp(-uLat * uLat * 1.6) * env * flutter * strength;
            const shadowBand = smoothstep(-0.2, 0.8, uLat) * bell;
            const lightBand = smoothstep(0.2, -0.8, uLat) * bell;
            const creaseCore = Math.exp(-Math.abs(uLat) * 4.2) * env * flutter * strength;

            let px = (icx + dx) % res;
            if (px < 0) px += res;
            const idx = pRow + px;

            const darkA = clamp01(shadowBand * 0.14 + creaseCore * 0.10);
            if (darkA > 0.002) blendOver(idx, 0.16, 0.13, 0.10, darkA);
            const lightA = clamp01(lightBand * 0.10);
            if (lightA > 0.002) blendOver(idx, 0.99, 0.98, 0.94, lightA);

            dhBuf[idx] += (-0.075 * creaseCore + 0.045 * uLat * bell);
            const foldSlope = (-0.28 * uLat * bell - 0.14 * (uLat >= 0 ? 1.0 : -1.0) * creaseCore);
            sxBuf[idx] += -sa * foldSlope;
            syBuf[idx] += ca * foldSlope;
            cavBuf[idx] += 0.26 * creaseCore;
            porBuf[idx] += 0.24 * bell;
          }
        }
      }
    }

    // 3. Hairline Cracks & Micro-Fissures
    if (dt.cracks) {
      const crackSeed = seed + 401;
      const count = Math.max(2, Math.round(2 + pScale * 20));
      for (let i = 0; i < count; i++) {
        const cx = hash1(i * 7 + 1, crackSeed) * res;
        const cy = hash1(i * 7 + 2, crackSeed) * res;
        const ang = hash1(i * 7 + 3, crackSeed) * Math.PI * 2.0;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const halfL = 12.0 + hash1(i * 7 + 4, crackSeed) * 24.0;
        const aspR = hash1(i * 7 + 5, crackSeed);
        const phase = hash1(i * 7 + 6, crackSeed) * Math.PI * 2.0;
        const wCrack = 0.65 + aspR * 0.75;
        const padW = wCrack * 3.2 + 5.0;

        const rBoundX = Math.ceil(Math.abs(ca) * (halfL + 3.0) + Math.abs(sa) * padW);
        const rBoundY = Math.ceil(Math.abs(sa) * (halfL + 3.0) + Math.abs(ca) * padW);
        const icx = Math.round(cx);
        const icy = Math.round(cy);

        for (let dy = -rBoundY; dy <= rBoundY; dy++) {
          let py = (icy + dy) % res;
          if (py < 0) py += res;
          const pRow = py * res;
          for (let dx = -rBoundX; dx <= rBoundX; dx++) {
            const rx = dx * ca + dy * sa;
            const ry = -dx * sa + dy * ca;
            const clx = rx < -halfL ? -halfL : (rx > halfL ? halfL : rx);
            const cn = clx / halfL;
            const crackY = Math.sin(cn * 6.5 + ang * 2.1) * 1.9 + Math.sin(cn * 15.0 - phase) * 0.85;
            const ddx = rx - clx;
            const ddy = ry - crackY;
            const cDist = Math.hypot(ddx, ddy);
            if (cDist > wCrack * 3.2 + 1.0) continue;
            const tipFade = smoothstep(halfL, halfL * 0.45, Math.abs(clx));
            const trough = smoothstep(wCrack + 0.95, 0.0, cDist) * tipFade;
            const lip = smoothstep(wCrack * 3.0 + 0.9, wCrack * 0.9, cDist) * (1.0 - trough) * tipFade;
            if (trough <= 0.002 && lip <= 0.002) continue;

            let px = (icx + dx) % res;
            if (px < 0) px += res;
            const idx = pRow + px;

            if (trough > 0.002) blendOver(idx, 0.14, 0.12, 0.10, trough * 0.34);
            if (lip > 0.002) blendOver(idx, 0.98, 0.96, 0.92, lip * 0.06);
            dhBuf[idx] += (-0.15 * trough + 0.024 * lip);
            const slopeDir = (ddy >= 0.0 ? 1.0 : -1.0) * (0.48 * trough - 0.14 * lip);
            sxBuf[idx] += -sa * slopeDir;
            syBuf[idx] += ca * slopeDir;
            cavBuf[idx] += 0.62 * trough;
            porBuf[idx] += 0.46 * trough;
            fibBuf[idx] += -0.22 * trough;
          }
        }
      }
    }

    // 4. Stray Bast Fibers & Curved Micro-Hairs
    if (dt.fibers) {
      const fibSeed = seed + 307;
      const count = Math.max(4, Math.round(4 + pScale * 34));
      for (let i = 0; i < count; i++) {
        const cx = hash1(i * 7 + 1, fibSeed) * res;
        const cy = hash1(i * 7 + 2, fibSeed) * res;
        const ang = hash1(i * 7 + 3, fibSeed) * Math.PI * 2.0;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const halfL = 6.5 + hash1(i * 7 + 4, fibSeed) * 12.5;
        const aspR = hash1(i * 7 + 5, fibSeed);
        const toneR = hash1(i * 7 + 6, fibSeed);
        const bend = (aspR - 0.5) * 8.5;
        const sCurve = (toneR - 0.5) * 2.8;
        const thick = 0.55 + toneR * 0.45;
        const padW = Math.abs(bend) + Math.abs(sCurve) + thick + 2.0;

        let fr, fg, fb;
        if (toneR < 0.52) {
          const t = toneR * 1.9;
          fr = 0.24 + (0.46 - 0.24) * t;
          fg = 0.19 + (0.36 - 0.19) * t;
          fb = 0.16 + (0.26 - 0.16) * t;
        } else if (toneR < 0.80) {
          fr = 0.66; fg = 0.58; fb = 0.46;
        } else {
          fr = 0.32; fg = 0.43; fb = 0.52;
        }
        const fAlphaBase = 0.45 + aspR * 0.33;

        const rBoundX = Math.ceil(Math.abs(ca) * (halfL + 2.0) + Math.abs(sa) * padW);
        const rBoundY = Math.ceil(Math.abs(sa) * (halfL + 2.0) + Math.abs(ca) * padW);
        const icx = Math.round(cx);
        const icy = Math.round(cy);

        for (let dy = -rBoundY; dy <= rBoundY; dy++) {
          let py = (icy + dy) % res;
          if (py < 0) py += res;
          const pRow = py * res;
          for (let dx = -rBoundX; dx <= rBoundX; dx++) {
            const rx = dx * ca + dy * sa;
            const ry = -dx * sa + dy * ca;
            const clx = rx < -halfL ? -halfL : (rx > halfL ? halfL : rx);
            const cn = clx / halfL;
            const curveY = bend * cn * cn + sCurve * Math.sin(cn * Math.PI);
            const distSeg = Math.hypot(rx - clx, ry - curveY);
            if (distSeg > thick + 0.9) continue;
            const tipTaper = smoothstep(halfL, halfL * 0.50, Math.abs(clx));
            const mask = smoothstep(thick + 0.85, 0.0, distSeg) * (0.30 + 0.70 * tipTaper);
            if (mask <= 0.002) continue;

            let px = (icx + dx) % res;
            if (px < 0) px += res;
            const idx = pRow + px;
            blendOver(idx, fr, fg, fb, mask * fAlphaBase);
            dhBuf[idx] += 0.05 * mask;
            fibBuf[idx] += 0.32 * mask;
            toothBuf[idx] += 0.22 * mask;
          }
        }
      }
    }

    // 5. Wood & Bark Chips / Oatmeal Flecks
    if (dt.woodChips) {
      const chipSeed = seed + 211;
      const count = Math.max(4, Math.round(4 + pScale * 30));
      for (let i = 0; i < count; i++) {
        const cx = hash1(i * 7 + 1, chipSeed) * res;
        const cy = hash1(i * 7 + 2, chipSeed) * res;
        const ang = hash1(i * 7 + 3, chipSeed) * Math.PI * 2.0;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const sizeR = hash1(i * 7 + 4, chipSeed);
        const aspR = hash1(i * 7 + 5, chipSeed);
        const toneR = hash1(i * 7 + 6, chipSeed);

        const halfL = 2.6 + sizeR * 4.4;
        const halfW = halfL * (0.34 + aspR * 0.24);
        const cr = 0.69 + (0.45 - 0.69) * toneR;
        const cg = 0.44 + (0.28 - 0.44) * toneR;
        const cb = 0.21 + (0.14 - 0.21) * toneR;
        const cAlphaBase = 0.65 + aspR * 0.25;

        const rBound = Math.ceil(halfL + 1.5);
        const icx = Math.round(cx);
        const icy = Math.round(cy);

        for (let dy = -rBound; dy <= rBound; dy++) {
          let py = (icy + dy) % res;
          if (py < 0) py += res;
          const pRow = py * res;
          for (let dx = -rBound; dx <= rBound; dx++) {
            const rx = dx * ca + dy * sa;
            const ry = -dx * sa + dy * ca;
            const endT = Math.min(1.0, Math.abs(rx) / halfL);
            const wProf = halfW * (1.0 - 0.35 * endT * endT);
            const nx = Math.abs(rx) / halfL;
            const ny = Math.abs(ry) / Math.max(0.1, wProf);
            const chipD = (Math.hypot(nx, ny) * 0.64 + Math.max(nx, ny) * 0.36) * halfW;
            if (chipD > halfW + 0.9) continue;
            const mask = smoothstep(halfW + 0.85, Math.max(0.0, halfW - 0.55), chipD);
            if (mask <= 0.002) continue;

            const rimShade = smoothstep(halfW * 0.35, halfW, chipD) * 0.14;
            let px = (icx + dx) % res;
            if (px < 0) px += res;
            const idx = pRow + px;
            blendOver(idx, cr * (1.0 - rimShade), cg * (1.0 - rimShade), cb * (1.0 - rimShade), mask * cAlphaBase);
            dhBuf[idx] += 0.105 * mask;
            const glx = rx / halfL;
            const gly = ry / Math.max(0.1, wProf);
            sxBuf[idx] += -(glx * ca - gly * sa) * (0.28 * mask);
            syBuf[idx] += -(glx * sa + gly * ca) * (0.28 * mask);
            toothBuf[idx] += 0.28 * mask;
          }
        }
      }
    }

    // 6. Specks & Mineral / Chaff Flecks
    if (dt.specks) {
      const speckSeed = seed + 109;
      const count = Math.max(16, Math.round(16 + pScale * 204));
      for (let i = 0; i < count; i++) {
        const cx = hash1(i * 7 + 1, speckSeed) * res;
        const cy = hash1(i * 7 + 2, speckSeed) * res;
        const kind = hash1(i * 7 + 3, speckSeed);
        const ang = hash1(i * 7 + 4, speckSeed) * Math.PI * 2.0;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const sizeR = hash1(i * 7 + 5, speckSeed);
        const aspR = hash1(i * 7 + 6, speckSeed);
        const toneR = hash1(i * 7 + 7, speckSeed);

        const r = kind < 0.74 ? (0.85 + sizeR * 1.45) : (0.80 + sizeR * 1.10);
        const sx = kind < 0.74 ? (0.68 + aspR * 0.70) : 1.15;
        const sy = kind < 0.74 ? (1.0 / sx) : 0.85;
        let sr, sg, sb, saAmt, pit;
        if (kind < 0.74) {
          sr = 0.15 + (0.32 - 0.15) * toneR;
          sg = 0.13 + (0.27 - 0.13) * toneR;
          sb = 0.12 + (0.23 - 0.12) * toneR;
          saAmt = 0.45 + ((toneR * 3.1) % 1.0) * 0.43;
          pit = toneR < 0.65 ? -0.045 : 0.032;
        } else {
          if (toneR < 0.48) {
            const tr2 = (toneR * 4.3) % 1.0;
            sr = 0.26 + (0.42 - 0.26) * tr2;
            sg = 0.40 + (0.34 - 0.40) * tr2;
            sb = 0.52 + (0.44 - 0.52) * tr2;
          } else {
            sr = 0.95; sg = 0.92; sb = 0.85;
          }
          saAmt = 0.68;
          pit = 0.03;
        }

        const rBound = Math.ceil(r * Math.max(sx, 1.0 / sy) + 1.5);
        const icx = Math.round(cx);
        const icy = Math.round(cy);

        for (let dy = -rBound; dy <= rBound; dy++) {
          let py = (icy + dy) % res;
          if (py < 0) py += res;
          const pRow = py * res;
          for (let dx = -rBound; dx <= rBound; dx++) {
            const rx = dx * ca + dy * sa;
            const ry = -dx * sa + dy * ca;
            const qx = rx * sx;
            const qy = ry * sy;
            const qLen = Math.hypot(qx, qy);
            if (qLen > r + 0.95) continue;
            const mask = smoothstep(r + 0.8, Math.max(0.0, r - 0.45), qLen);
            if (mask <= 0.002) continue;

            let px = (icx + dx) % res;
            if (px < 0) px += res;
            const idx = pRow + px;
            blendOver(idx, sr, sg, sb, mask * saAmt);
            dhBuf[idx] += pit * mask;
            toothBuf[idx] += 0.18 * mask;
            if (pit < 0) cavBuf[idx] += 0.18 * mask;
          }
        }
      }
    }
  }

  const DEB_ZERO = 128.0 / 255.0;
  for (let i = 0; i < len; i++) {
    const i4 = i * 4;
    colorRgba[i4] = clampByte(preR[i] * 255.0);
    colorRgba[i4 + 1] = clampByte(preG[i] * 255.0);
    colorRgba[i4 + 2] = clampByte(preB[i] * 255.0);
    colorRgba[i4 + 3] = clampByte(colA[i] * 255.0);

    const mR = clamp01(DEB_ZERO + dhBuf[i]);
    const mG = clamp01(DEB_ZERO + sxBuf[i] * (127.0 / 255.0));
    const mB = clamp01(DEB_ZERO + syBuf[i] * (127.0 / 255.0));
    const mA = clamp01(cavBuf[i]);
    mapRgba[i4] = clampByte(mR * 255.0);
    mapRgba[i4 + 1] = clampByte(mG * 255.0);
    mapRgba[i4 + 2] = clampByte(mB * 255.0);
    mapRgba[i4 + 3] = clampByte(mA * 255.0);
    mapF16[i4] = floatToHalfBits(mR);
    mapF16[i4 + 1] = floatToHalfBits(mG);
    mapF16[i4 + 2] = floatToHalfBits(mB);
    mapF16[i4 + 3] = floatToHalfBits(mA);

    const pR = clamp01(DEB_ZERO + fibBuf[i] * (127.0 / 255.0));
    const pG = clamp01(porBuf[i]);
    const pB = clamp01(DEB_ZERO + fibBuf[i] * (76.0 / 255.0));
    const pA = clamp01(toothBuf[i]);
    poreRgba[i4] = clampByte(pR * 255.0);
    poreRgba[i4 + 1] = clampByte(pG * 255.0);
    poreRgba[i4 + 2] = clampByte(pB * 255.0);
    poreRgba[i4 + 3] = clampByte(pA * 255.0);
    poreF16[i4] = floatToHalfBits(pR);
    poreF16[i4 + 1] = floatToHalfBits(pG);
    poreF16[i4 + 2] = floatToHalfBits(pB);
    poreF16[i4 + 3] = floatToHalfBits(pA);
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
 * Generates a fast 2-layer Parent Seed pack:
 *  - Layer 0: Base surface tile
 *  - Layer 1: Pre-baked toroidal debris, cracks, folds, chips, fibers & wear overlay
 */
export function generateProceduralSurfacePack(type = 'paper', opts = {}) {
  const tStart = performance.now();
  const res = opts.res || SURFACE_TILE_RES;
  const parentSeed = (opts.seed | 0) || 1337;
  const len = res * res;

  const baseScratch = {
    heightBuf: new Float32Array(len),
    crackBuf: new Float32Array(len),
    fiberBuf: new Float32Array(len),
    poreBuf: new Float32Array(len),
    speckR: new Float32Array(len),
    speckG: new Float32Array(len),
    speckB: new Float32Array(len),
    speckAmt: new Float32Array(len),
    histScratch: new Uint32Array(256),
    macroScratch: new Float32Array(len),
    blurScratch: new Float32Array(len)
  };

  const base = generateProceduralSurface(type, {
    res,
    seed: opts.useRecipeSeed ? parentSeed : deriveChildSeed(parentSeed, 0),
    invertHeight: !!opts.invertHeight,
    variantRole: 'child',
    recipe: opts.recipe || null,
    _scratch: baseScratch
  });

  const debris = generateDebrisLayer(res, {
    seed: parentSeed,
    patchMix: opts.patchMix !== undefined ? opts.patchMix : 0.58,
    debrisTypes: opts.debrisTypes || createDefaultDebrisTypes(),
    _scratch: opts._debrisScratch || null
  });

  const colorLayers = [base.colorRgba, debris.colorRgba];
  const mapLayers = [base.mapRgba, debris.mapRgba];
  const poreLayers = [base.poreRgba, debris.poreRgba];
  const mapF16Layers = (base.mapF16 && debris.mapF16) ? [base.mapF16, debris.mapF16] : null;
  const poreF16Layers = (base.poreF16 && debris.poreF16) ? [base.poreF16, debris.poreF16] : null;

  const tEnd = performance.now();
  return {
    width: res,
    height: res,
    layerCount: SURFACE_TOTAL_LAYERS,
    colorLayers,
    mapLayers,
    poreLayers,
    mapF16Layers,
    poreF16Layers,
    colorRgba: colorLayers[0],
    mapRgba: mapLayers[0],
    poreRgba: poreLayers[0],
    mapF16: mapF16Layers ? mapF16Layers[0] : null,
    poreF16: poreF16Layers ? poreF16Layers[0] : null,
    genMs: Math.round((tEnd - tStart) * 10) / 10
  };
}

/**
 * Custom Image -> Optional Seamless Toroidal Tiler + Automatic Height/Normal/Cavity Extraction
 * Operates in O(W*H) using separable sliding-window high-pass illumination flattening so uneven
 * photography becomes a flat-field seamlessly tiling 3D bump & albedo surface!
 */
export function extractSurfaceFromRgba(srcRgba, width, height, opts = {}) {
  const tStart = performance.now();
  const res = width;
  const len = width * height;
  const seamless = opts.seamless !== false;
  const invertHeight = !!opts.invertHeight;

  const rBuf = new Float32Array(len);
  const gBuf = new Float32Array(len);
  const bBuf = new Float32Array(len);
  const lumBuf = new Float32Array(len);

  let meanR = 0, meanG = 0, meanB = 0;
  for (let i = 0; i < len; i++) {
    const i4 = i * 4;
    const r = srcRgba[i4];
    const g = srcRgba[i4 + 1];
    const b = srcRgba[i4 + 2];
    rBuf[i] = r;
    gBuf[i] = g;
    bBuf[i] = b;
    lumBuf[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
    meanR += r;
    meanG += g;
    meanB += b;
  }
  meanR /= len;
  meanG /= len;
  meanB /= len;

  // Compute macro low-pass illumination band via separable sliding box blur
  const blurTmp = new Float32Array(len);
  const lowR = new Float32Array(len);
  const lowG = new Float32Array(len);
  const lowB = new Float32Array(len);
  const lowLum = new Float32Array(len);

  const macroRadius = Math.max(8, Math.round(res * 0.055));
  boxBlurToroidal(rBuf, lowR, blurTmp, width, height, macroRadius);
  boxBlurToroidal(gBuf, lowG, blurTmp, width, height, macroRadius);
  boxBlurToroidal(bBuf, lowB, blurTmp, width, height, macroRadius);
  boxBlurToroidal(lumBuf, lowLum, blurTmp, width, height, macroRadius);

  const tiledAlbedo = new Uint8Array(len * 4);
  const heightBuf = new Float32Array(len);
  const crackBuf = new Float32Array(len);
  const fiberBuf = new Float32Array(len);
  const poreBuf = new Float32Array(len);
  const half = res >> 1;

  for (let y = 0; y < height; y++) {
    const vNorm = Math.abs((2.0 * y) / height - 1.0);
    const wy = 1.0 - smoothstep(0.45, 1.0, vNorm);
    const sy = (y + half) % height;

    for (let x = 0; x < width; x++) {
      const uNorm = Math.abs((2.0 * x) / width - 1.0);
      const wx = 1.0 - smoothstep(0.45, 1.0, uNorm);
      const idx = y * width + x;
      const idx4 = idx * 4;

      if (seamless) {
        // Diamond toroidal high-pass/low-pass crossfade removes edges without ghosting center
        const sIdx = sy * width + ((x + half) % width);
        const w = wx * wy;
        const invW = 1.0 - w;

        const r1 = rBuf[idx] - lowR[idx] + meanR * 0.65 + lowR[idx] * 0.35;
        const g1 = gBuf[idx] - lowG[idx] + meanG * 0.65 + lowG[idx] * 0.35;
        const b1 = bBuf[idx] - lowB[idx] + meanB * 0.65 + lowB[idx] * 0.35;

        const r2 = rBuf[sIdx] - lowR[sIdx] + meanR * 0.65 + lowR[sIdx] * 0.35;
        const g2 = gBuf[sIdx] - lowG[sIdx] + meanG * 0.65 + lowG[sIdx] * 0.35;
        const b2 = bBuf[sIdx] - lowB[sIdx] + meanB * 0.65 + lowB[sIdx] * 0.35;

        const outR = r1 * w + r2 * invW;
        const outG = g1 * w + g2 * invW;
        const outB = b1 * w + b2 * invW;
        tiledAlbedo[idx4] = clampByte(outR);
        tiledAlbedo[idx4 + 1] = clampByte(outG);
        tiledAlbedo[idx4 + 2] = clampByte(outB);
        tiledAlbedo[idx4 + 3] = 255;

        const y1 = lumBuf[idx] - lowLum[idx];
        const y2 = lumBuf[sIdx] - lowLum[sIdx];
        const relLum = y1 * w + y2 * invW;
        const absLum = lumBuf[idx] * w + lumBuf[sIdx] * invW;

        const darkCrevice = clamp01((-relLum - 0.025) * 4.5);
        crackBuf[idx] = darkCrevice;
        heightBuf[idx] = 0.5 + relLum * 2.4 + (absLum - 0.5) * 0.30 - darkCrevice * 0.16;
        fiberBuf[idx] = clamp01(0.5 + relLum * 2.8);
        poreBuf[idx] = clamp01(0.22 + darkCrevice * 0.58 + Math.max(0.0, -relLum) * 1.4);
      } else {
        tiledAlbedo[idx4] = clampByte(rBuf[idx]);
        tiledAlbedo[idx4 + 1] = clampByte(gBuf[idx]);
        tiledAlbedo[idx4 + 2] = clampByte(bBuf[idx]);
        tiledAlbedo[idx4 + 3] = 255;

        const relLum = lumBuf[idx] - lowLum[idx];
        const darkCrevice = clamp01((-relLum - 0.025) * 4.5);
        crackBuf[idx] = darkCrevice;
        heightBuf[idx] = 0.5 + relLum * 2.4 + (lumBuf[idx] - 0.5) * 0.35 - darkCrevice * 0.16;
        fiberBuf[idx] = clamp01(0.5 + relLum * 2.8);
        poreBuf[idx] = clamp01(0.22 + darkCrevice * 0.58 + Math.max(0.0, -relLum) * 1.4);
      }
    }
  }

  const packed = finalizeSurfaceMaps(res, heightBuf, crackBuf, null, null, null, null, [255, 255, 255], {
    invertHeight,
    slopeGain: 2.8,
    shadeStrength: 0.18,
    crackAoStrength: 0.15,
    srcAlbedoRgba: tiledAlbedo,
    fiberBuf,
    poreBuf
  });

  const tEnd = performance.now();
  return {
    width,
    height,
    colorRgba: packed.colorRgba,
    mapRgba: packed.mapRgba,
    poreRgba: packed.poreRgba,
    mapF16: packed.mapF16,
    poreF16: packed.poreF16,
    heightBuf,
    genMs: Math.round((tEnd - tStart) * 10) / 10
  };
}

export function extractSurfacePackFromImage(imgOrCanvas, opts = {}) {
  const tStart = performance.now();
  const res = opts.res || SURFACE_TILE_RES;
  const parentSeed = (opts.seed | 0) || 1337;
  const work = document.createElement('canvas');
  work.width = res;
  work.height = res;
  const ctx = work.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(imgOrCanvas, 0, 0, res, res);
  const imgData = ctx.getImageData(0, 0, res, res);
  const base = extractSurfaceFromRgba(imgData.data, res, res, opts);

  const debris = generateDebrisLayer(res, {
    seed: parentSeed,
    patchMix: opts.patchMix !== undefined ? opts.patchMix : 0.52,
    debrisTypes: opts.debrisTypes || createDefaultDebrisTypes(),
    _scratch: opts._debrisScratch || null
  });

  const colorLayers = [base.colorRgba, debris.colorRgba];
  const mapLayers = [base.mapRgba, debris.mapRgba];
  const poreLayers = [base.poreRgba, debris.poreRgba];
  const mapF16Layers = (base.mapF16 && debris.mapF16) ? [base.mapF16, debris.mapF16] : null;
  const poreF16Layers = (base.poreF16 && debris.poreF16) ? [base.poreF16, debris.poreF16] : null;

  const tEnd = performance.now();
  return {
    width: res,
    height: res,
    layerCount: SURFACE_TOTAL_LAYERS,
    colorLayers,
    mapLayers,
    poreLayers,
    mapF16Layers,
    poreF16Layers,
    colorRgba: colorLayers[0],
    mapRgba: mapLayers[0],
    poreRgba: poreLayers[0],
    mapF16: mapF16Layers ? mapF16Layers[0] : null,
    poreF16: poreF16Layers ? poreF16Layers[0] : null,
    genMs: Math.round((tEnd - tStart) * 10) / 10
  };
}

/**
 * Resamples a browser Image / Canvas into a square power-of-2 tile and runs extraction.
 */
export function extractSurfaceFromImage(imgOrCanvas, opts = {}) {
  const res = opts.res || SURFACE_TILE_RES;
  const work = document.createElement('canvas');
  work.width = res;
  work.height = res;
  const ctx = work.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(imgOrCanvas, 0, 0, res, res);
  const imgData = ctx.getImageData(0, 0, res, res);
  return extractSurfaceFromRgba(imgData.data, res, res, opts);
}

export const SURFACE_DEBRIS_BITS = {
  specks: 1,
  woodChips: 2,
  fibers: 4,
  cracks: 8,
  folds: 16,
  wear: 32
};

export function createDefaultDebrisTypes() {
  return {
    specks: false,
    woodChips: false,
    fibers: false,
    cracks: false,
    folds: false,
    wear: false
  };
}

/**
 * SurfaceManager — Holds surface configuration, baked RGBA layer packs (child chunks + patches),
 * 2D fallback canvas, and lazy WebGL2 TEXTURE_2D_ARRAY upload with gl.REPEAT & mipmaps.
 */
export class CanvasSurfaceManager {
  constructor() {
    this.type = 'none';
    this.scale = 340;
    this.relief = 0.58;
    this.slip = 0.24;
    this.resist = 0.56;
    this.channel = 0.22;
    this.absorb = 0.74;
    this.bgOpacity = 0.62;
    this.biomeMix = 0.88;
    this.patchMix = 0.58;
    this.debrisTypes = createDefaultDebrisTypes();
    this.seamless = true;
    this.invertHeight = false;
    this.seed = 1337;

    this.customDataUrl = null;
    this._customImage = null;
    this.customSurfaceId = null;
    this.customSurfaceName = null;
    this.customSurfaceCategory = 'canvas';
    this.customRecipe = null;
    this._customPresetCache = null;

    this.width = SURFACE_TILE_RES;
    this.height = SURFACE_TILE_RES;
    this.layerCount = SURFACE_TOTAL_LAYERS;
    this.colorLayers = null;
    this.mapLayers = null;
    this.poreLayers = null;
    this.mapF16Layers = null;
    this.poreF16Layers = null;
    this.colorRgba = null;
    this.mapRgba = null;
    this.poreRgba = null;
    this.mapF16 = null;
    this.poreF16 = null;
    this.lastGenMs = 0;
    this.version = 0;
    this.debrisVersion = 0;

    this._colorCanvas = null;
    this._heightCanvas = null;
    this._poreCanvas = null;
    this._normalCanvas = null;
    this._debrisScratch = null;
    this._bakedDebrisKey = '';

    // WebGL2 state bound per-context (rebuilt cleanly on context loss/restore)
    this._gl = null;
    this._glColorTex = null;
    this._glMapTex = null;
    this._glPoreTex = null;
    this._uploadedVersion = -1;
    this._uploadedDebrisVersion = -1;
    this._uploadedIsF16 = false;
  }

  getActivePreset() {
    if (this.type === 'created' && this._customPresetCache) {
      return this._customPresetCache;
    }
    if (this.type === 'created' && this.customRecipe) {
      this._customPresetCache = recipeToPhysicsPreset(this.customRecipe, {
        id: 'created',
        category: this.customSurfaceCategory || 'canvas',
        label: this.customSurfaceName || 'CUSTOM CANVAS',
        hint: 'Custom procedural surface baked in Surface Creator.'
      });
      return this._customPresetCache;
    }
    return SURFACE_PRESETS[this.type] || SURFACE_PRESETS.none;
  }

  get isActive() {
    return this.type !== 'none' && !!this.mapLayers && !!this.colorLayers;
  }

  _getDebrisKey() {
    return `${(this.seed | 0) || 1337}|${Math.round(clamp01(this.patchMix) * 1000)}|${this.getDebrisOffMask()}`;
  }

  rebuildDebrisLayer(force = false) {
    if (!this.isActive) return;
    const key = this._getDebrisKey();
    if (!force && this._bakedDebrisKey === key && this.colorLayers.length >= 2) return;
    const res = this.width || SURFACE_TILE_RES;
    if (!this._debrisScratch || this._debrisScratch.preR.length !== res * res) {
      this._debrisScratch = createDebrisScratch(res * res);
    }
    const deb = generateDebrisLayer(res, {
      seed: this.seed,
      patchMix: this.patchMix,
      debrisTypes: this.debrisTypes || createDefaultDebrisTypes(),
      _scratch: this._debrisScratch
    });
    this.colorLayers[1] = deb.colorRgba;
    this.mapLayers[1] = deb.mapRgba;
    this.poreLayers[1] = deb.poreRgba;
    if (this.mapF16Layers && deb.mapF16) this.mapF16Layers[1] = deb.mapF16;
    if (this.poreF16Layers && deb.poreF16) this.poreF16Layers[1] = deb.poreF16;
    this._bakedDebrisKey = key;
    this.debrisVersion++;
  }

  getDebrisOffMask() {
    const dt = this.debrisTypes || createDefaultDebrisTypes();
    let mask = 0;
    for (const key in SURFACE_DEBRIS_BITS) {
      if (!dt[key]) {
        mask |= SURFACE_DEBRIS_BITS[key];
      }
    }
    return mask;
  }

  applyPresetDefaults(typeId) {
    const p = SURFACE_PRESETS[typeId] || SURFACE_PRESETS.none;
    this.type = p.id;
    this.customSurfaceId = null;
    this.customSurfaceName = null;
    this.customRecipe = null;
    this._customPresetCache = null;
    this.slip = p.slip;
    this.resist = p.resist;
    this.channel = p.channel;
    this.relief = p.relief;
    this.absorb = p.absorb;
    this.scale = p.scale;
    this.bgOpacity = p.bgOpacity;
    this.biomeMix = p.biomeMix !== undefined ? p.biomeMix : 0.88;
    this.patchMix = p.patchMix !== undefined ? p.patchMix : 0.58;
    this.invertHeight = false;
    this.rebuild();
  }

  setCreatedSurface(entry, opts = {}) {
    if (!entry) return;
    const rawRecipe = entry.recipe || entry;
    const normalized = normalizeCreatorRecipe(rawRecipe);
    const category = entry.category || 'canvas';
    const label = (entry.name || entry.label || 'CUSTOM CANVAS').trim() || 'CUSTOM CANVAS';
    const preset = recipeToPhysicsPreset(normalized, {
      id: 'created',
      category,
      label,
      hint: `Created ${category.toUpperCase()} surface (${normalized.weaveType.replace(/_/g, ' ').toUpperCase()}, ${normalized.warpFreq}x${normalized.weftFreq}).`,
      patchMix: opts.patchMix !== undefined ? opts.patchMix : 0.36
    });
    this.type = 'created';
    this.customSurfaceId = entry.id || this.customSurfaceId || null;
    this.customSurfaceName = label;
    this.customSurfaceCategory = category;
    this.customRecipe = normalized;
    this._customPresetCache = preset;
    this.seed = normalized.seed | 0 || 2049;
    this.invertHeight = !!normalized.invertHeight;
    if (!opts.preservePhysics) {
      this.slip = preset.slip;
      this.resist = preset.resist;
      this.channel = preset.channel;
      this.relief = preset.relief;
      this.absorb = preset.absorb;
      this.scale = preset.scale;
      this.bgOpacity = preset.bgOpacity;
      this.biomeMix = preset.biomeMix;
      this.patchMix = preset.patchMix;
    }
    this.rebuild();
  }

  setCustomImage(img, dataUrl = null) {
    this._customImage = img;
    if (dataUrl) this.customDataUrl = dataUrl;
    this.customSurfaceId = null;
    this.customSurfaceName = null;
    this.customRecipe = null;
    this._customPresetCache = null;
    const p = SURFACE_PRESETS.custom;
    if (this.type !== 'custom') {
      this.slip = p.slip;
      this.resist = p.resist;
      this.channel = p.channel;
      this.relief = p.relief;
      this.absorb = p.absorb;
      this.scale = p.scale;
      this.bgOpacity = p.bgOpacity;
      this.biomeMix = p.biomeMix !== undefined ? p.biomeMix : 0.78;
      this.patchMix = p.patchMix !== undefined ? p.patchMix : 0.52;
    }
    this.type = 'custom';
    this.rebuild();
  }

  loadCustomDataUrl(dataUrl, onDone = null) {
    if (!dataUrl || typeof Image === 'undefined') return;
    const img = new Image();
    img.onload = () => {
      this._customImage = img;
      this.customDataUrl = dataUrl;
      if (this.type === 'custom') {
        this.rebuild();
        if (onDone) onDone(this);
      }
    };
    img.src = dataUrl;
  }

  rebuild() {
    if (this.type === 'none') {
      this.colorLayers = null;
      this.mapLayers = null;
      this.poreLayers = null;
      this.mapF16Layers = null;
      this.poreF16Layers = null;
      this.colorRgba = null;
      this.mapRgba = null;
      this.poreRgba = null;
      this.mapF16 = null;
      this.poreF16 = null;
      this._colorCanvas = null;
      this._heightCanvas = null;
      this._poreCanvas = null;
      this._normalCanvas = null;
      this.lastGenMs = 0;
      this._bakedDebrisKey = '';
      this.version++;
      this.debrisVersion++;
      return;
    }

    if (!this._debrisScratch || this._debrisScratch.preR.length !== SURFACE_TILE_RES * SURFACE_TILE_RES) {
      this._debrisScratch = createDebrisScratch(SURFACE_TILE_RES * SURFACE_TILE_RES);
    }

    let result;
    if (this.type === 'custom' && this._customImage && (this._customImage.complete !== false) && (this._customImage.width || 0) > 0) {
      result = extractSurfacePackFromImage(this._customImage, {
        res: SURFACE_TILE_RES,
        seed: this.seed,
        seamless: this.seamless,
        invertHeight: this.invertHeight,
        patchMix: this.patchMix,
        debrisTypes: this.debrisTypes || createDefaultDebrisTypes(),
        _debrisScratch: this._debrisScratch
      });
    } else if (this.type === 'created' && this.customRecipe) {
      result = generateProceduralSurfacePack('created', {
        res: SURFACE_TILE_RES,
        seed: this.seed,
        useRecipeSeed: true,
        invertHeight: this.invertHeight,
        patchMix: this.patchMix,
        recipe: this.customRecipe,
        debrisTypes: this.debrisTypes || createDefaultDebrisTypes(),
        _debrisScratch: this._debrisScratch
      });
    } else {
      const procType = (this.type === 'custom' || this.type === 'created') ? 'paper' : this.type;
      result = generateProceduralSurfacePack(procType, {
        res: SURFACE_TILE_RES,
        seed: this.seed,
        invertHeight: this.invertHeight,
        patchMix: this.patchMix,
        debrisTypes: this.debrisTypes || createDefaultDebrisTypes(),
        _debrisScratch: this._debrisScratch
      });
    }

    this.width = result.width;
    this.height = result.height;
    this.layerCount = result.layerCount;
    this.colorLayers = result.colorLayers;
    this.mapLayers = result.mapLayers;
    this.poreLayers = result.poreLayers;
    this.mapF16Layers = result.mapF16Layers || null;
    this.poreF16Layers = result.poreF16Layers || null;
    this.colorRgba = result.colorRgba;
    this.mapRgba = result.mapRgba;
    this.poreRgba = result.poreRgba;
    this.mapF16 = result.mapF16 || null;
    this.poreF16 = result.poreF16 || null;
    this.lastGenMs = result.genMs;
    this._colorCanvas = null;
    this._heightCanvas = null;
    this._poreCanvas = null;
    this._normalCanvas = null;
    this._bakedDebrisKey = this._getDebrisKey();
    this.version++;
    this.debrisVersion++;
  }

  _updateCanvasFromBytes(cachedCanvas, rgbaBytes) {
    if (typeof document === 'undefined' || !rgbaBytes) return null;
    const c = cachedCanvas || document.createElement('canvas');
    if (c.width !== this.width || c.height !== this.height) {
      c.width = this.width;
      c.height = this.height;
    }
    const ctx = c.getContext('2d');
    const imgData = new ImageData(new Uint8ClampedArray(rgbaBytes), this.width, this.height);
    ctx.putImageData(imgData, 0, 0);
    return c;
  }

  getColorCanvas() {
    if (!this.colorRgba) return null;
    if (!this._colorCanvas) {
      this._colorCanvas = this._updateCanvasFromBytes(null, this.colorRgba);
    }
    return this._colorCanvas;
  }

  getHeightCanvas() {
    if (!this.mapRgba) return null;
    if (!this._heightCanvas) {
      const len = this.width * this.height;
      const gray = new Uint8Array(len * 4);
      for (let i = 0; i < len; i++) {
        const i4 = i * 4;
        const h = this.mapRgba[i4];
        gray[i4] = h;
        gray[i4 + 1] = h;
        gray[i4 + 2] = h;
        gray[i4 + 3] = 255;
      }
      this._heightCanvas = this._updateCanvasFromBytes(null, gray);
    }
    return this._heightCanvas;
  }

  getPoreCanvas() {
    if (!this.poreRgba) return null;
    if (!this._poreCanvas) {
      const len = this.width * this.height;
      const vis = new Uint8Array(len * 4);
      for (let i = 0; i < len; i++) {
        const i4 = i * 4;
        const fib = this.poreRgba[i4] / 255.0;
        const openPore = this.poreRgba[i4 + 1] / 255.0;
        const block = this.poreRgba[i4 + 2] / 255.0;
        const vR = 26 + fib * 145 - openPore * 22 + block * 18;
        const vG = 28 + fib * 150 + openPore * 18;
        const vB = 26 + fib * 132 + openPore * 34;
        vis[i4] = clampByte(vR);
        vis[i4 + 1] = clampByte(vG);
        vis[i4 + 2] = clampByte(vB);
        vis[i4 + 3] = 255;
      }
      this._poreCanvas = this._updateCanvasFromBytes(null, vis);
    }
    return this._poreCanvas;
  }

  getNormalCanvas() {
    if (!this.mapRgba) return null;
    if (!this._normalCanvas) {
      const len = this.width * this.height;
      const vis = new Uint8Array(len * 4);
      for (let i = 0; i < len; i++) {
        const i4 = i * 4;
        vis[i4] = this.mapRgba[i4 + 1];
        vis[i4 + 1] = this.mapRgba[i4 + 2];
        vis[i4 + 2] = 232;
        vis[i4 + 3] = 255;
      }
      this._normalCanvas = this._updateCanvasFromBytes(null, vis);
    }
    return this._normalCanvas;
  }

  ensureGpuTextures(gl) {
    if (!gl || !this.isActive || gl.isContextLost()) {
      return { colorTex: null, mapTex: null, poreTex: null };
    }
    this.rebuildDebrisLayer(false);
    if (this._gl && this._gl !== gl) {
      this._glColorTex = null;
      this._glMapTex = null;
      this._glPoreTex = null;
      this._uploadedVersion = -1;
      this._uploadedDebrisVersion = -1;
      this._uploadedIsF16 = false;
    }
    this._gl = gl;

    const hasF16 = !!(
      this.mapF16Layers &&
      this.poreF16Layers &&
      this.mapF16Layers[0] &&
      this.poreF16Layers[0] &&
      (gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'))
    );

    if (!this._glColorTex || !this._glMapTex || !this._glPoreTex || this._uploadedVersion !== this.version || this._uploadedIsF16 !== hasF16) {
      if (!this._glColorTex) this._glColorTex = gl.createTexture();
      if (!this._glMapTex) this._glMapTex = gl.createTexture();
      if (!this._glPoreTex) this._glPoreTex = gl.createTexture();

      const layerElems = this.width * this.height * 4;
      const nLayers = this.colorLayers.length;
      const packedU8 = new Uint8Array(layerElems * nLayers);
      const packedF16 = hasF16 ? new Uint16Array(layerElems * nLayers) : null;

      const uploadArray = (tex, layers, isF16) => {
        const buf = isF16 ? packedF16 : packedU8;
        for (let l = 0; l < nLayers; l++) {
          buf.set(layers[l], l * layerElems);
        }
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage3D(
          gl.TEXTURE_2D_ARRAY,
          0,
          isF16 ? gl.RGBA16F : gl.RGBA8,
          this.width,
          this.height,
          nLayers,
          0,
          gl.RGBA,
          isF16 ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE,
          buf
        );
        gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
      };

      const prevFlipY = !!gl.getParameter(gl.UNPACK_FLIP_Y_WEBGL);
      uploadArray(this._glColorTex, this.colorLayers, false);
      uploadArray(this._glMapTex, hasF16 ? this.mapF16Layers : this.mapLayers, hasF16);
      uploadArray(this._glPoreTex, hasF16 ? this.poreF16Layers : (this.poreLayers || this.mapLayers), hasF16);
      if (prevFlipY) gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
      this._uploadedVersion = this.version;
      this._uploadedDebrisVersion = this.debrisVersion;
      this._uploadedIsF16 = hasF16;
    } else if (this._uploadedDebrisVersion !== this.debrisVersion && this.colorLayers.length >= 2) {
      const uploadDebrisSlice = (tex, data, isF16) => {
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.texSubImage3D(
          gl.TEXTURE_2D_ARRAY,
          0,
          0,
          0,
          1,
          this.width,
          this.height,
          1,
          gl.RGBA,
          isF16 ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE,
          data
        );
        gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
      };
      const prevFlipY = !!gl.getParameter(gl.UNPACK_FLIP_Y_WEBGL);
      const useF16 = this._uploadedIsF16 && this.mapF16Layers && this.mapF16Layers[1] && this.poreF16Layers && this.poreF16Layers[1];
      uploadDebrisSlice(this._glColorTex, this.colorLayers[1], false);
      uploadDebrisSlice(this._glMapTex, useF16 ? this.mapF16Layers[1] : this.mapLayers[1], useF16);
      uploadDebrisSlice(this._glPoreTex, useF16 ? this.poreF16Layers[1] : (this.poreLayers[1] || this.mapLayers[1]), useF16);
      if (prevFlipY) gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
      this._uploadedDebrisVersion = this.debrisVersion;
    }

    return { colorTex: this._glColorTex, mapTex: this._glMapTex, poreTex: this._glPoreTex };
  }

  getShaderUniforms() {
    const p = this.getActivePreset();
    const seedVal = (this.seed | 0) || 1337;
    const debrisOffMask = this.getDebrisOffMask();
    if (!this.isActive) {
      return {
        active: false,
        invScale: 1.0 / 320.0,
        slip: 0.5,
        resist: 0.0,
        channel: 0.0,
        relief: 0.0,
        absorb: 0.0,
        bgOpacity: 0.0,
        biomeMix: 0.0,
        patchMix: 0.0,
        allowRotate: 1.0,
        scaleSpread: 1.0,
        seed: seedVal,
        debrisOffMask
      };
    }
    return {
      active: true,
      invScale: 1.0 / Math.max(32.0, this.scale || 320.0),
      slip: clamp01(this.slip),
      resist: clamp01(this.resist),
      channel: clamp01(this.channel),
      relief: clamp01(this.relief),
      absorb: clamp01(this.absorb),
      bgOpacity: clamp01(this.bgOpacity),
      biomeMix: clamp01(this.biomeMix !== undefined ? this.biomeMix : (p.biomeMix ?? 0.88)),
      patchMix: clamp01(this.patchMix !== undefined ? this.patchMix : (p.patchMix ?? 0.58)),
      allowRotate: p.allowRotate !== undefined ? p.allowRotate : 1.0,
      scaleSpread: p.scaleSpread !== undefined ? p.scaleSpread : 1.0,
      seed: seedVal,
      debrisOffMask
    };
  }

  getSumiPhysicsParams() {
    const p = this.getActivePreset();
    const seedVal = (this.seed | 0) || 1337;
    const debrisOffMask = this.getDebrisOffMask();
    if (!this.isActive) {
      return {
        active: false,
        sizing: 0.25,
        seepRate: 0.90,
        coarseness: 0.42,
        capillarity: 0.62,
        sootSnag: 0.55,
        backrun: 0.68,
        slip: 0.45,
        relief: 0.25,
        channel: 0.20,
        invScale: 1.0 / 340.0,
        biomeMix: 0.0,
        patchMix: 0.0,
        allowRotate: 1.0,
        scaleSpread: 1.0,
        seed: seedVal,
        debrisOffMask
      };
    }
    const reliefRatio = p.relief > 0.05 ? (this.relief / p.relief) : (0.5 + this.relief);
    const slipDelta = this.slip - p.slip;
    return {
      active: true,
      sizing: clamp01((p.sizing ?? 0.45) + slipDelta * 0.45),
      seepRate: clamp01((p.seepRate ?? 0.68) * clamp01(1.15 - slipDelta * 0.55) * 1.15),
      coarseness: clamp01((p.coarseness ?? 0.50) * Math.max(0.25, Math.min(1.6, reliefRatio))),
      capillarity: clamp01((p.capillarity ?? 0.55) + (this.channel - p.channel) * 0.35),
      sootSnag: clamp01((p.sootSnag ?? 0.55) * Math.max(0.25, Math.min(1.6, reliefRatio))),
      backrun: clamp01(p.backrun ?? 0.68),
      slip: clamp01(this.slip),
      relief: clamp01(this.relief),
      channel: clamp01(this.channel),
      invScale: 1.0 / Math.max(32.0, this.scale || 340.0),
      biomeMix: clamp01(this.biomeMix !== undefined ? this.biomeMix : (p.biomeMix ?? 0.88)),
      patchMix: clamp01(this.patchMix !== undefined ? this.patchMix : (p.patchMix ?? 0.58)),
      allowRotate: p.allowRotate !== undefined ? p.allowRotate : 1.0,
      scaleSpread: p.scaleSpread !== undefined ? p.scaleSpread : 1.0,
      seed: seedVal,
      debrisOffMask
    };
  }

  serialize() {
    return {
      type: this.type,
      scale: this.scale,
      relief: this.relief,
      slip: this.slip,
      resist: this.resist,
      channel: this.channel,
      absorb: this.absorb,
      bgOpacity: this.bgOpacity,
      biomeMix: this.biomeMix,
      patchMix: this.patchMix,
      debrisTypes: { ...(this.debrisTypes || createDefaultDebrisTypes()) },
      seamless: this.seamless,
      invertHeight: this.invertHeight,
      seed: this.seed,
      customDataUrl: (this.type === 'custom' && this.customDataUrl && this.customDataUrl.length < 350000)
        ? this.customDataUrl
        : null,
      customSurfaceId: this.type === 'created' ? (this.customSurfaceId || null) : null,
      customSurfaceName: this.type === 'created' ? (this.customSurfaceName || 'CUSTOM CANVAS') : null,
      customSurfaceCategory: this.type === 'created' ? (this.customSurfaceCategory || 'canvas') : null,
      customRecipe: (this.type === 'created' && this.customRecipe) ? { ...this.customRecipe } : null
    };
  }

  deserialize(data, onReady = null) {
    if (!data || typeof data !== 'object') {
      this.applyPresetDefaults('none');
      return;
    }
    const isCreated = data.type === 'created' && data.customRecipe;
    const type = isCreated ? 'created' : (SURFACE_PRESETS[data.type] ? data.type : 'none');
    if (isCreated) {
      this.customSurfaceId = data.customSurfaceId || null;
      this.customSurfaceName = data.customSurfaceName || 'CUSTOM CANVAS';
      this.customSurfaceCategory = data.customSurfaceCategory || 'canvas';
      this.customRecipe = normalizeCreatorRecipe(data.customRecipe);
      this._customPresetCache = recipeToPhysicsPreset(this.customRecipe, {
        id: 'created',
        category: this.customSurfaceCategory,
        label: this.customSurfaceName,
        hint: 'Custom procedural surface baked in Surface Creator.'
      });
    } else {
      this.customSurfaceId = null;
      this.customSurfaceName = null;
      this.customRecipe = null;
      this._customPresetCache = null;
    }
    const def = isCreated ? this._customPresetCache : SURFACE_PRESETS[type];
    this.type = type;
    this.scale = Number.isFinite(data.scale) ? data.scale : def.scale;
    this.relief = Number.isFinite(data.relief) ? data.relief : def.relief;
    this.slip = Number.isFinite(data.slip) ? data.slip : def.slip;
    this.resist = Number.isFinite(data.resist) ? data.resist : def.resist;
    this.channel = Number.isFinite(data.channel) ? data.channel : def.channel;
    this.absorb = Number.isFinite(data.absorb) ? data.absorb : def.absorb;
    this.bgOpacity = Number.isFinite(data.bgOpacity) ? data.bgOpacity : def.bgOpacity;
    this.biomeMix = Number.isFinite(data.biomeMix) ? data.biomeMix : (def.biomeMix !== undefined ? def.biomeMix : 0.88);
    this.patchMix = Number.isFinite(data.patchMix) ? data.patchMix : (def.patchMix !== undefined ? def.patchMix : 0.58);
    const nextDebris = createDefaultDebrisTypes();
    if (data.debrisTypes && typeof data.debrisTypes === 'object') {
      for (const key in nextDebris) {
        if (data.debrisTypes[key] !== undefined) {
          nextDebris[key] = !!data.debrisTypes[key];
        }
      }
    }
    this.debrisTypes = nextDebris;
    this.seamless = data.seamless !== undefined ? !!data.seamless : true;
    this.invertHeight = !!data.invertHeight;
    this.seed = Number.isFinite(data.seed) ? (data.seed | 0) : 1337;
    this.customDataUrl = data.customDataUrl || null;

    if (this.type === 'custom' && this.customDataUrl) {
      this.rebuild();
      this.loadCustomDataUrl(this.customDataUrl, () => {
        if (onReady) onReady(this);
      });
    } else {
      this.rebuild();
    }
  }

  dispose() {
    if (this._gl && !this._gl.isContextLost()) {
      if (this._glColorTex) this._gl.deleteTexture(this._glColorTex);
      if (this._glMapTex) this._gl.deleteTexture(this._glMapTex);
      if (this._glPoreTex) this._gl.deleteTexture(this._glPoreTex);
    }
    this._gl = null;
    this._glColorTex = null;
    this._glMapTex = null;
    this._glPoreTex = null;
    this._uploadedVersion = -1;
  }
}

/**
 * Shared GLSL WebGL2 Simplex Sector + Pre-Baked Toroidal Debris & Wear Overlay Sampler.
 *  - Coherent array slices (0.0 for base surface, 1.0 for pre-baked debris/wear overlay).
 *  - Zero procedural loops or trig per pixel -> locked 60-120fps viewport panning.
 */
export const GLSL_SURFACE_BIOME_SAMPLER = `
uniform float u_surfaceSeed;
uniform float u_surfaceDebrisOffMask;

vec2 _sbSeedOffset(float salt) {
  float s = mod(abs(u_surfaceSeed), 10000.0);
  return fract(vec2(s * 0.01731 + salt * 0.371, s * 0.02917 - salt * 0.619)) * 47.0 - 23.5;
}

vec4 _sbHash4(vec2 p) {
  vec4 p4 = fract(vec4(p.xyxy) * vec4(0.1031, 0.1030, 0.0973, 0.1099));
  p4 += dot(p4, p4.wzxy + 33.33);
  return fract((p4.xxyz + p4.yzzw) * p4.zywx);
}

float _sbHash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21) + 19.7);
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float _sbNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(_sbHash21(i), _sbHash21(i + vec2(1.0, 0.0)), f.x),
    mix(_sbHash21(i + vec2(0.0, 1.0)), _sbHash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

vec2 _sbSymVec(vec2 v, int sym) {
  if (sym == 1) return vec2(-v.y, v.x);
  if (sym == 2) return vec2(-v.x, -v.y);
  if (sym == 3) return vec2(v.y, -v.x);
  if (sym == 4) return vec2(-v.x, v.y);
  if (sym == 5) return vec2(v.y, v.x);
  if (sym == 6) return vec2(v.x, -v.y);
  if (sym == 7) return vec2(-v.y, -v.x);
  return v;
}

vec2 _sbInvSymVec(vec2 v, int sym) {
  if (sym == 1) return vec2(v.y, -v.x);
  if (sym == 2) return vec2(-v.x, -v.y);
  if (sym == 3) return vec2(-v.y, v.x);
  if (sym == 4) return vec2(-v.x, v.y);
  if (sym == 5) return vec2(v.y, v.x);
  if (sym == 6) return vec2(v.x, -v.y);
  if (sym == 7) return vec2(-v.y, -v.x);
  return v;
}

struct _SbCellSample {
  vec2 id0; vec2 id1; vec2 id2;
  vec3 bw;
  float macroA;
  float macroB;
};

_SbCellSample _sbComputeSectors(vec2 uvBase, float biomeMix) {
  float mA = _sbNoise(uvBase * 0.24 + vec2(4.2, 1.9));
  float mB = _sbNoise(uvBase * 0.13 + vec2(19.7, 8.3));
  vec2 secWarp = vec2(
    _sbNoise(uvBase * 0.45 + vec2(3.1, 7.4)) - 0.5,
    _sbNoise(uvBase * 0.45 + vec2(11.9, 2.3)) - 0.5
  ) * (0.12 * biomeMix);

  vec2 secP = uvBase * 0.78 + secWarp;
  const float K1 = 0.366025404;
  vec2 skew = secP + (secP.x + secP.y) * K1;
  vec2 i = floor(skew);
  vec2 f = skew - i;

  vec2 o1 = (f.x >= f.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
  float w0 = (f.x >= f.y) ? (1.0 - f.x) : (1.0 - f.y);
  float w1 = (f.x >= f.y) ? (f.x - f.y) : (f.y - f.x);
  float w2 = (f.x >= f.y) ? f.y : f.x;

  vec3 bw = pow(max(vec3(w0, w1, w2), 0.0), vec3(mix(1.0, 1.55, biomeMix)));
  bw /= max(bw.x + bw.y + bw.z, 1e-5);

  _SbCellSample res;
  res.id0 = i;
  res.id1 = i + o1;
  res.id2 = i + vec2(1.0, 1.0);
  res.bw = bw;
  res.macroA = mA;
  res.macroB = mB;
  return res;
}

float _sbPickScale(float localHash, float scaleSpread, float biomeMix) {
  float s = mix(0.86, 1.16, localHash);
  return mix(1.0, s, scaleSpread * biomeMix);
}

int _sbPickSym(float zHash, float allowRotate) {
  if (allowRotate <= 0.5) return 0;
  return int(floor(zHash * 8.0)) & 7;
}

// 0.452x scale, ~24.58 deg rotation so world debris never beats or aligns with base tiles
vec2 _sbDebrisDeriv(vec2 v) {
  return vec2(v.x * 0.411 - v.y * 0.188, v.x * 0.188 + v.y * 0.411);
}

vec2 _sbDebrisUV(vec2 uvWorld) {
  return _sbDebrisDeriv(uvWorld) + _sbSeedOffset(6.0);
}

vec2 _sbDebrisInvSlope(vec2 g) {
  return vec2(g.x * 0.9094 + g.y * 0.4159, -g.x * 0.4159 + g.y * 0.9094);
}

vec3 sampleSurfaceColorBiome(sampler2DArray tex, vec2 worldPos, float invScale, float biomeMix, float allowRotate, float scaleSpread, float patchMix) {
  vec2 uvWorld = worldPos * invScale;
  vec2 uvBase = uvWorld + _sbSeedOffset(0.5);
  vec2 ddx = dFdx(uvBase);
  vec2 ddy = dFdy(uvBase);

  vec3 baseCol;
  float macroCloud = 0.0;
  if (biomeMix <= 0.01) {
    baseCol = textureGrad(tex, vec3(uvBase, 0.0), ddx, ddy).rgb;
  } else {
    _SbCellSample sc = _sbComputeSectors(uvBase, biomeMix);
    vec4 h0 = _sbHash4(sc.id0);
    vec4 h1 = _sbHash4(sc.id1);
    vec4 h2 = _sbHash4(sc.id2);

    float s0 = _sbPickScale(h0.w, scaleSpread, biomeMix);
    float s1 = _sbPickScale(h1.w, scaleSpread, biomeMix);
    float s2 = _sbPickScale(h2.w, scaleSpread, biomeMix);

    int sym0 = _sbPickSym(h0.z, allowRotate);
    int sym1 = _sbPickSym(h1.z, allowRotate);
    int sym2 = _sbPickSym(h2.z, allowRotate);

    vec3 c0 = textureGrad(tex, vec3(_sbSymVec(uvBase * s0 - 0.5, sym0) + 0.5 + h0.xy, 0.0), _sbSymVec(ddx, sym0) * s0, _sbSymVec(ddy, sym0) * s0).rgb;
    vec3 c1 = textureGrad(tex, vec3(_sbSymVec(uvBase * s1 - 0.5, sym1) + 0.5 + h1.xy, 0.0), _sbSymVec(ddx, sym1) * s1, _sbSymVec(ddy, sym1) * s1).rgb;
    vec3 c2 = textureGrad(tex, vec3(_sbSymVec(uvBase * s2 - 0.5, sym2) + 0.5 + h2.xy, 0.0), _sbSymVec(ddx, sym2) * s2, _sbSymVec(ddy, sym2) * s2).rgb;

    vec3 blended = c0 * sc.bw.x + c1 * sc.bw.y + c2 * sc.bw.z;
    vec3 tileAvg = textureLod(tex, vec3(0.5, 0.5, 0.0), 8.0).rgb;
    float varGain = mix(1.0, min(1.32, inversesqrt(max(dot(sc.bw, sc.bw), 0.34))), biomeMix);
    baseCol = tileAvg + (blended - tileAvg) * varGain;
    macroCloud = ((sc.macroA - 0.5) * 0.022 + (sc.macroB - 0.5) * 0.018) * biomeMix;
  }

  if (patchMix > 0.01 && u_surfaceDebrisOffMask < 62.5) {
    vec4 deb = textureGrad(tex, vec3(_sbDebrisUV(uvWorld), 1.0), _sbDebrisDeriv(ddx), _sbDebrisDeriv(ddy));
    if (deb.a > 0.002) {
      baseCol = baseCol * (1.0 - deb.a) + deb.rgb;
    }
  }

  return clamp(baseCol + vec3(macroCloud), 0.0, 1.0);
}

vec4 sampleSurfaceMapBiome(sampler2DArray mapTex, vec2 worldPos, float invScale, float biomeMix, float allowRotate, float scaleSpread, float patchMix, float texelScale) {
  vec2 uvWorld = worldPos * invScale;
  vec2 uvBase = uvWorld + _sbSeedOffset(0.5);
  float dStep = invScale * max(1.0, texelScale);
  vec2 ddx = vec2(dStep, 0.0);
  vec2 ddy = vec2(0.0, dStep);

  vec4 outMap;
  if (biomeMix <= 0.01) {
    outMap = textureGrad(mapTex, vec3(uvBase, 0.0), ddx, ddy);
  } else {
    _SbCellSample sc = _sbComputeSectors(uvBase, biomeMix);
    vec4 h0 = _sbHash4(sc.id0);
    vec4 h1 = _sbHash4(sc.id1);
    vec4 h2 = _sbHash4(sc.id2);

    float s0 = _sbPickScale(h0.w, scaleSpread, biomeMix);
    float s1 = _sbPickScale(h1.w, scaleSpread, biomeMix);
    float s2 = _sbPickScale(h2.w, scaleSpread, biomeMix);

    int sym0 = _sbPickSym(h0.z, allowRotate);
    int sym1 = _sbPickSym(h1.z, allowRotate);
    int sym2 = _sbPickSym(h2.z, allowRotate);

    vec4 t0 = textureGrad(mapTex, vec3(_sbSymVec(uvBase * s0 - 0.5, sym0) + 0.5 + h0.xy, 0.0), _sbSymVec(ddx, sym0) * s0, _sbSymVec(ddy, sym0) * s0);
    vec4 t1 = textureGrad(mapTex, vec3(_sbSymVec(uvBase * s1 - 0.5, sym1) + 0.5 + h1.xy, 0.0), _sbSymVec(ddx, sym1) * s1, _sbSymVec(ddy, sym1) * s1);
    vec4 t2 = textureGrad(mapTex, vec3(_sbSymVec(uvBase * s2 - 0.5, sym2) + 0.5 + h2.xy, 0.0), _sbSymVec(ddx, sym2) * s2, _sbSymVec(ddy, sym2) * s2);

    float varGain = mix(1.0, min(1.32, inversesqrt(max(dot(sc.bw, sc.bw), 0.34))), biomeMix);
    float hMix = t0.r * sc.bw.x + t1.r * sc.bw.y + t2.r * sc.bw.z;
    float hOut = clamp(0.5 + (hMix - 0.5) * varGain + (sc.macroB - 0.5) * 0.05 * biomeMix, 0.0, 1.0);

    vec2 g0 = _sbInvSymVec(t0.gb - 0.5, sym0);
    vec2 g1 = _sbInvSymVec(t1.gb - 0.5, sym1);
    vec2 g2 = _sbInvSymVec(t2.gb - 0.5, sym2);
    vec2 gOut = clamp((g0 * sc.bw.x + g1 * sc.bw.y + g2 * sc.bw.z) * varGain + 0.5, 0.0, 1.0);
    float cavOut = clamp(t0.a * sc.bw.x + t1.a * sc.bw.y + t2.a * sc.bw.z, 0.0, 1.0);
    outMap = vec4(hOut, gOut, cavOut);
  }

  if (patchMix > 0.01 && u_surfaceDebrisOffMask < 62.5) {
    vec4 dm = textureGrad(mapTex, vec3(_sbDebrisUV(uvWorld), 1.0), _sbDebrisDeriv(ddx), _sbDebrisDeriv(ddy));
    outMap.r = clamp(outMap.r + (dm.r - 0.5019608), 0.0, 1.0);
    outMap.gb = clamp(outMap.gb + _sbDebrisInvSlope((dm.gb - 0.5019608) * 2.0), 0.0, 1.0);
    outMap.a = clamp(outMap.a + dm.a, 0.0, 1.0);
  }

  return clamp(outMap, 0.0, 1.0);
}

vec4 sampleSurfaceMapBiome(sampler2DArray mapTex, vec2 worldPos, float invScale, float biomeMix, float allowRotate, float scaleSpread, float patchMix) {
  return sampleSurfaceMapBiome(mapTex, worldPos, invScale, biomeMix, allowRotate, scaleSpread, patchMix, 1.0);
}

vec4 sampleSurfacePoreBiome(sampler2DArray poreTex, vec2 worldPos, float invScale, float biomeMix, float allowRotate, float scaleSpread, float patchMix, float texelScale) {
  vec2 uvWorld = worldPos * invScale;
  vec2 uvBase = uvWorld + _sbSeedOffset(0.5);
  float dStep = invScale * max(1.0, texelScale);
  vec2 ddx = vec2(dStep, 0.0);
  vec2 ddy = vec2(0.0, dStep);

  vec4 outPore;
  if (biomeMix <= 0.01) {
    outPore = textureGrad(poreTex, vec3(uvBase, 0.0), ddx, ddy);
  } else {
    _SbCellSample sc = _sbComputeSectors(uvBase, biomeMix);
    vec4 h0 = _sbHash4(sc.id0);
    vec4 h1 = _sbHash4(sc.id1);
    vec4 h2 = _sbHash4(sc.id2);

    float s0 = _sbPickScale(h0.w, scaleSpread, biomeMix);
    float s1 = _sbPickScale(h1.w, scaleSpread, biomeMix);
    float s2 = _sbPickScale(h2.w, scaleSpread, biomeMix);

    int sym0 = _sbPickSym(h0.z, allowRotate);
    int sym1 = _sbPickSym(h1.z, allowRotate);
    int sym2 = _sbPickSym(h2.z, allowRotate);

    vec4 p0 = textureGrad(poreTex, vec3(_sbSymVec(uvBase * s0 - 0.5, sym0) + 0.5 + h0.xy, 0.0), _sbSymVec(ddx, sym0) * s0, _sbSymVec(ddy, sym0) * s0);
    vec4 p1 = textureGrad(poreTex, vec3(_sbSymVec(uvBase * s1 - 0.5, sym1) + 0.5 + h1.xy, 0.0), _sbSymVec(ddx, sym1) * s1, _sbSymVec(ddy, sym1) * s1);
    vec4 p2 = textureGrad(poreTex, vec3(_sbSymVec(uvBase * s2 - 0.5, sym2) + 0.5 + h2.xy, 0.0), _sbSymVec(ddx, sym2) * s2, _sbSymVec(ddy, sym2) * s2);

    vec4 pMix = p0 * sc.bw.x + p1 * sc.bw.y + p2 * sc.bw.z;
    float varGain = mix(1.0, min(1.30, inversesqrt(max(dot(sc.bw, sc.bw), 0.34))), biomeMix);
    outPore = clamp(0.5 + (pMix - 0.5) * varGain, 0.0, 1.0);
  }

  if (patchMix > 0.01 && u_surfaceDebrisOffMask < 62.5) {
    vec4 dp = textureGrad(poreTex, vec3(_sbDebrisUV(uvWorld), 1.0), _sbDebrisDeriv(ddx), _sbDebrisDeriv(ddy));
    float dFib = (dp.r - 0.5019608) * 2.0;
    outPore.r = clamp(outPore.r + dFib, 0.0, 1.0);
    outPore.g = clamp(outPore.g + dp.g, 0.0, 1.0);
    outPore.b = clamp(outPore.b + dFib * 0.6, 0.0, 1.0);
    outPore.a = clamp(outPore.a + dp.a, 0.0, 1.0);
  }

  return clamp(outPore, 0.0, 1.0);
}

vec4 sampleSurfacePoreBiome(sampler2DArray poreTex, vec2 worldPos, float invScale, float biomeMix, float allowRotate, float scaleSpread, float patchMix) {
  return sampleSurfacePoreBiome(poreTex, worldPos, invScale, biomeMix, allowRotate, scaleSpread, patchMix, 1.0);
}
`;


