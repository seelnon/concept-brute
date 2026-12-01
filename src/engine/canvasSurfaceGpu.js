/**
 * Physical Canvas Surface Engine & Multi-Pass Procedural + Image-Extracted Heightmap Generator
 *
 * Pre-bakes a seamless WebGL2 TEXTURE_2D_ARRAY of 512x512 RGBA8 layers ONCE on preset/image change:
 *  - Layers 0..3: 4 deterministic Child Seed Chunks derived from Parent Seed
 *  - Layer  4:    Rough / Clustered Debris Patch archetype
 *  - Layer  5:    Calmer / Pressed Pocket Patch archetype
 *  - colorRgba:   [R, G, B, 255] shaded & speckled albedo for background compositing (gl.REPEAT)
 *  - mapRgba:     [R = height 0..255, G = Sobel dH/dx, B = Sobel dH/dy, A = cavity/crack mask]
 *  - poreRgba:    [R = fibers, G = open pores, B = soot block, A = tooth]
 */

export const SURFACE_TILE_RES = 512;
export const SURFACE_CHILD_COUNT = 4;
export const SURFACE_TOTAL_LAYERS = 6;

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
  const pixel = new Uint8Array([128, 128, 128, 255]);
  gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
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
  }
};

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
  const ridge = 1.0 - Math.abs(n * 2.0 - 1.0);
  return ridge * ridge;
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

      mapRgba[idx4] = clampByte(h * 255.0);
      mapRgba[idx4 + 1] = clampByte(clamp01(gx * 0.5 + 0.5) * 255.0);
      mapRgba[idx4 + 2] = clampByte(clamp01(gy * 0.5 + 0.5) * 255.0);
      mapRgba[idx4 + 3] = clampByte(cavity * 255.0);

      const fib = fiberBuf ? clamp01(fiberBuf[idx]) : h;
      const openPore = poreBuf ? clamp01(poreBuf[idx]) : clamp01(Math.max(cBase, 1.0 - h * 0.72) * 0.78);
      poreRgba[idx4] = clampByte(fib * 255.0);
      poreRgba[idx4 + 1] = clampByte(openPore * 255.0);
      poreRgba[idx4 + 2] = clampByte(clamp01(fib * 0.72 + (1.0 - openPore) * 0.28) * 255.0);
      poreRgba[idx4 + 3] = clampByte(clamp01(0.45 + (fib - 0.5) * 0.65 - cavity * 0.12) * 255.0);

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

  return { mapRgba, colorRgba, poreRgba };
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
    genMs: Math.round((tEnd - tStart) * 10) / 10,
    passDetailMs: {
      structureAndCracks: Math.round((p4Start - p1Start) * 10) / 10,
      specksSobelAlbedo: Math.round((tEnd - p4Start) * 10) / 10
    }
  };
}

/**
 * Generates a full Parent Seed pack:
 *  - Layers 0..3: 4 slightly distinct Child Seed chunks
 *  - Layer  4:    Rough/Clustered debris patch archetype
 *  - Layer  5:    Calmer/Pressed pocket patch archetype
 */
export function generateProceduralSurfacePack(type = 'paper', opts = {}) {
  const tStart = performance.now();
  const res = opts.res || SURFACE_TILE_RES;
  const parentSeed = (opts.seed | 0) || 1337;
  const len = res * res;

  const scratch = {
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

  const colorLayers = [];
  const mapLayers = [];
  const poreLayers = [];

  for (let i = 0; i < SURFACE_TOTAL_LAYERS; i++) {
    const childSeed = deriveChildSeed(parentSeed, i);
    const variantRole = i < SURFACE_CHILD_COUNT
      ? 'child'
      : (i === SURFACE_CHILD_COUNT ? 'patch_rough' : 'patch_calm');
    const r = generateProceduralSurface(type, {
      res,
      seed: childSeed,
      invertHeight: !!opts.invertHeight,
      variantRole,
      _scratch: scratch
    });
    colorLayers.push(r.colorRgba);
    mapLayers.push(r.mapRgba);
    poreLayers.push(r.poreRgba);
  }

  const tEnd = performance.now();
  return {
    width: res,
    height: res,
    layerCount: SURFACE_TOTAL_LAYERS,
    colorLayers,
    mapLayers,
    poreLayers,
    colorRgba: colorLayers[0],
    mapRgba: mapLayers[0],
    poreRgba: poreLayers[0],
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

  const len = res * res;
  const colorLayers = [base.colorRgba];
  const mapLayers = [base.mapRgba];
  const poreLayers = [base.poreRgba];

  const shifts = [
    { ox: Math.round(res * 0.37), oy: Math.round(res * 0.23), mode: 'child' },
    { ox: Math.round(res * 0.61), oy: Math.round(res * 0.47), mode: 'child' },
    { ox: Math.round(res * 0.19), oy: Math.round(res * 0.71), mode: 'child' },
    { ox: Math.round(res * 0.43), oy: Math.round(res * 0.59), mode: 'rough' },
    { ox: Math.round(res * 0.73), oy: Math.round(res * 0.13), mode: 'calm' }
  ];

  const srcC = base.colorRgba;
  const srcM = base.mapRgba;
  const srcP = base.poreRgba;

  for (let l = 0; l < shifts.length; l++) {
    const sh = shifts[l];
    const cArr = new Uint8Array(len * 4);
    const mArr = new Uint8Array(len * 4);
    const pArr = new Uint8Array(len * 4);
    const cSeed = deriveChildSeed(parentSeed, l + 1);
    const gMod = buildNoiseGrid(8, 8, cSeed);

    for (let y = 0; y < res; y++) {
      const sy = (y + sh.oy) % res;
      const v = y / res;
      for (let x = 0; x < res; x++) {
        const sx = (x + sh.ox) % res;
        const u = x / res;
        const dIdx4 = (y * res + x) * 4;
        const sIdx4 = (sy * res + sx) * 4;
        const mod = sampleGridToroidal(gMod, u, v, 8, 8) - 0.5;

        if (sh.mode === 'rough') {
          const boost = 1.24 + mod * 0.18;
          cArr[dIdx4] = clampByte(srcC[sIdx4] + (srcC[sIdx4] - 210) * 0.15);
          cArr[dIdx4 + 1] = clampByte(srcC[sIdx4 + 1] + (srcC[sIdx4 + 1] - 210) * 0.15);
          cArr[dIdx4 + 2] = clampByte(srcC[sIdx4 + 2] + (srcC[sIdx4 + 2] - 210) * 0.15);
          cArr[dIdx4 + 3] = 255;

          mArr[dIdx4] = clampByte(128 + (srcM[sIdx4] - 128) * boost);
          mArr[dIdx4 + 1] = clampByte(128 + (srcM[sIdx4 + 1] - 128) * boost);
          mArr[dIdx4 + 2] = clampByte(128 + (srcM[sIdx4 + 2] - 128) * boost);
          mArr[dIdx4 + 3] = clampByte(srcM[sIdx4 + 3] * 1.18);

          pArr[dIdx4] = clampByte(128 + (srcP[sIdx4] - 128) * boost);
          pArr[dIdx4 + 1] = clampByte(srcP[sIdx4 + 1] * 1.15);
          pArr[dIdx4 + 2] = srcP[sIdx4 + 2];
          pArr[dIdx4 + 3] = clampByte(128 + (srcP[sIdx4 + 3] - 128) * boost);
        } else if (sh.mode === 'calm') {
          const soft = 0.68;
          cArr[dIdx4] = clampByte(srcC[sIdx4] * 0.92 + 18);
          cArr[dIdx4 + 1] = clampByte(srcC[sIdx4 + 1] * 0.92 + 18);
          cArr[dIdx4 + 2] = clampByte(srcC[sIdx4 + 2] * 0.92 + 18);
          cArr[dIdx4 + 3] = 255;

          mArr[dIdx4] = clampByte(128 + (srcM[sIdx4] - 128) * soft);
          mArr[dIdx4 + 1] = clampByte(128 + (srcM[sIdx4 + 1] - 128) * soft);
          mArr[dIdx4 + 2] = clampByte(128 + (srcM[sIdx4 + 2] - 128) * soft);
          mArr[dIdx4 + 3] = clampByte(srcM[sIdx4 + 3] * 0.68);

          pArr[dIdx4] = clampByte(128 + (srcP[sIdx4] - 128) * soft);
          pArr[dIdx4 + 1] = clampByte(srcP[sIdx4 + 1] * 0.78);
          pArr[dIdx4 + 2] = srcP[sIdx4 + 2];
          pArr[dIdx4 + 3] = clampByte(128 + (srcP[sIdx4 + 3] - 128) * soft);
        } else {
          const jGain = 1.0 + mod * 0.14;
          cArr[dIdx4] = srcC[sIdx4];
          cArr[dIdx4 + 1] = srcC[sIdx4 + 1];
          cArr[dIdx4 + 2] = srcC[sIdx4 + 2];
          cArr[dIdx4 + 3] = 255;

          mArr[dIdx4] = clampByte(128 + (srcM[sIdx4] - 128) * jGain);
          mArr[dIdx4 + 1] = srcM[sIdx4 + 1];
          mArr[dIdx4 + 2] = srcM[sIdx4 + 2];
          mArr[dIdx4 + 3] = srcM[sIdx4 + 3];

          pArr[dIdx4] = srcP[sIdx4];
          pArr[dIdx4 + 1] = srcP[sIdx4 + 1];
          pArr[dIdx4 + 2] = srcP[sIdx4 + 2];
          pArr[dIdx4 + 3] = clampByte(128 + (srcP[sIdx4 + 3] - 128) * jGain);
        }
      }
    }
    colorLayers.push(cArr);
    mapLayers.push(mArr);
    poreLayers.push(pArr);
  }

  const tEnd = performance.now();
  return {
    width: res,
    height: res,
    layerCount: SURFACE_TOTAL_LAYERS,
    colorLayers,
    mapLayers,
    poreLayers,
    colorRgba: colorLayers[0],
    mapRgba: mapLayers[0],
    poreRgba: poreLayers[0],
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
    specks: true,
    woodChips: true,
    fibers: true,
    cracks: true,
    folds: true,
    wear: true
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

    this.width = SURFACE_TILE_RES;
    this.height = SURFACE_TILE_RES;
    this.layerCount = SURFACE_TOTAL_LAYERS;
    this.colorLayers = null;
    this.mapLayers = null;
    this.poreLayers = null;
    this.colorRgba = null;
    this.mapRgba = null;
    this.poreRgba = null;
    this.lastGenMs = 0;
    this.version = 0;

    this._colorCanvas = null;
    this._heightCanvas = null;
    this._poreCanvas = null;

    // WebGL2 state bound per-context (rebuilt cleanly on context loss/restore)
    this._gl = null;
    this._glColorTex = null;
    this._glMapTex = null;
    this._glPoreTex = null;
    this._uploadedVersion = -1;
  }

  get isActive() {
    return this.type !== 'none' && !!this.mapLayers && !!this.colorLayers;
  }

  getDebrisOffMask() {
    const dt = this.debrisTypes || createDefaultDebrisTypes();
    let mask = 0;
    for (const key in SURFACE_DEBRIS_BITS) {
      if (dt[key] === false) {
        mask |= SURFACE_DEBRIS_BITS[key];
      }
    }
    return mask;
  }

  applyPresetDefaults(typeId) {
    const p = SURFACE_PRESETS[typeId] || SURFACE_PRESETS.none;
    this.type = p.id;
    this.slip = p.slip;
    this.resist = p.resist;
    this.channel = p.channel;
    this.relief = p.relief;
    this.absorb = p.absorb;
    this.scale = p.scale;
    this.bgOpacity = p.bgOpacity;
    this.biomeMix = p.biomeMix !== undefined ? p.biomeMix : 0.88;
    this.patchMix = p.patchMix !== undefined ? p.patchMix : 0.58;
    this.rebuild();
  }

  setCustomImage(img, dataUrl = null) {
    this._customImage = img;
    if (dataUrl) this.customDataUrl = dataUrl;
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
      this.colorRgba = null;
      this.mapRgba = null;
      this.poreRgba = null;
      this._colorCanvas = null;
      this._heightCanvas = null;
      this._poreCanvas = null;
      this.lastGenMs = 0;
      this.version++;
      return;
    }

    let result;
    if (this.type === 'custom' && this._customImage && (this._customImage.complete !== false) && (this._customImage.width || 0) > 0) {
      result = extractSurfacePackFromImage(this._customImage, {
        res: SURFACE_TILE_RES,
        seed: this.seed,
        seamless: this.seamless,
        invertHeight: this.invertHeight
      });
    } else {
      const procType = this.type === 'custom' ? 'paper' : this.type;
      result = generateProceduralSurfacePack(procType, {
        res: SURFACE_TILE_RES,
        seed: this.seed,
        invertHeight: this.invertHeight
      });
    }

    this.width = result.width;
    this.height = result.height;
    this.layerCount = result.layerCount;
    this.colorLayers = result.colorLayers;
    this.mapLayers = result.mapLayers;
    this.poreLayers = result.poreLayers;
    this.colorRgba = result.colorRgba;
    this.mapRgba = result.mapRgba;
    this.poreRgba = result.poreRgba;
    this.lastGenMs = result.genMs;
    this._colorCanvas = null;
    this._heightCanvas = null;
    this._poreCanvas = null;
    this.version++;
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

  ensureGpuTextures(gl) {
    if (!gl || !this.isActive || gl.isContextLost()) {
      return { colorTex: null, mapTex: null, poreTex: null };
    }
    if (this._gl && this._gl !== gl) {
      this._glColorTex = null;
      this._glMapTex = null;
      this._glPoreTex = null;
      this._uploadedVersion = -1;
    }
    this._gl = gl;

    if (!this._glColorTex || !this._glMapTex || !this._glPoreTex || this._uploadedVersion !== this.version) {
      if (!this._glColorTex) this._glColorTex = gl.createTexture();
      if (!this._glMapTex) this._glMapTex = gl.createTexture();
      if (!this._glPoreTex) this._glPoreTex = gl.createTexture();

      const layerBytes = this.width * this.height * 4;
      const nLayers = this.colorLayers.length;
      const packed = new Uint8Array(layerBytes * nLayers);

      const uploadArray = (tex, layers) => {
        for (let l = 0; l < nLayers; l++) {
          packed.set(layers[l], l * layerBytes);
        }
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage3D(
          gl.TEXTURE_2D_ARRAY,
          0,
          gl.RGBA8,
          this.width,
          this.height,
          nLayers,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          packed
        );
        gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
      };

      uploadArray(this._glColorTex, this.colorLayers);
      uploadArray(this._glMapTex, this.mapLayers);
      uploadArray(this._glPoreTex, this.poreLayers || this.mapLayers);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
      this._uploadedVersion = this.version;
    }

    return { colorTex: this._glColorTex, mapTex: this._glMapTex, poreTex: this._glPoreTex };
  }

  getShaderUniforms() {
    const p = SURFACE_PRESETS[this.type] || SURFACE_PRESETS.none;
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
    const p = SURFACE_PRESETS[this.type] || SURFACE_PRESETS.none;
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
        : null
    };
  }

  deserialize(data, onReady = null) {
    if (!data || typeof data !== 'object') {
      this.applyPresetDefaults('none');
      return;
    }
    const type = SURFACE_PRESETS[data.type] ? data.type : 'none';
    const def = SURFACE_PRESETS[type];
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
 * Shared GLSL WebGL2 Child-Chunk Simplex Sector + World-Space Organic Patch Sampler.
 *  - Zero UV domain stretching or discontinuous scale tiers (rigid constant-scale affine per cell).
 *  - Blends 4 child-seed chunks (layers 0..3) seamlessly across simplex vertices.
 *  - Overlays sparse world-space organic "debris / pocket" patches (layers 4 & 5) to break repetition.
 */
export const GLSL_SURFACE_BIOME_SAMPLER = `
uniform float u_surfaceSeed;
uniform float u_surfaceDebrisOffMask;

bool _sbDebrisEnabled(float bitVal) {
  return mod(floor((u_surfaceDebrisOffMask + 0.25) / bitVal), 2.0) < 0.5;
}

float _sbNormSeed() {
  return mod(abs(u_surfaceSeed), 10000.0);
}

vec2 _sbSeedOffset(float salt) {
  float s = _sbNormSeed();
  return fract(vec2(s * 0.01731 + salt * 0.371, s * 0.02917 - salt * 0.619)) * 47.0 - 23.5;
}

vec2 _sbSeedSalt(float salt) {
  float s = _sbNormSeed();
  return vec2(
    fract(s * 0.0137 + salt * 0.29) * 31.7 + salt * 11.3,
    fract(s * 0.0241 - salt * 0.43) * 29.3 - salt * 7.1
  );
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
  // Gentle warp applies ONLY to the blend-sector boundary grid, NEVER to sampling UVs (zero stretching)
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
  // Strictly constant per cell ID & continuous (zero macroA gradient stretching, zero step-arc seams)
  float s = mix(0.86, 1.16, localHash);
  return mix(1.0, s, scaleSpread * biomeMix);
}

int _sbPickSym(float zHash, float allowRotate) {
  if (allowRotate <= 0.5) return 0;
  return int(floor(zHash * 8.0)) & 7;
}

float _sbPickChildLayer(vec4 h) {
  float r = fract(h.z * 7.13 + h.w * 11.37 + h.x * 3.17);
  return floor(clamp(r * 4.0, 0.0, 3.999));
}

struct _SbPatchHit {
  float weight;
  float layer;
  vec2 uvOffset;
  int sym;
  float scale;
};

_SbPatchHit _sbEvalWorldPatch(vec2 uvBase, float allowRotate, float scaleSpread, float patchMix) {
  _SbPatchHit best;
  best.weight = 0.0;
  best.layer = 4.0;
  best.uvOffset = vec2(0.0);
  best.sym = 0;
  best.scale = 1.0;
  if (patchMix <= 0.01 || !_sbDebrisEnabled(32.0)) return best;

  // Sparse world-space scatter grid (2x2 bounded neighborhood guaranteed seam-free)
  // Spawn density, placement & seed variation track patchMix and u_surfaceSeed independently
  vec2 seedShift = _sbSeedOffset(6.0);
  vec2 seedSaltA = _sbSeedSalt(6.1);
  vec2 seedSaltB = _sbSeedSalt(6.2);
  vec2 pUV = uvBase * 0.56 + vec2(5.13, -3.71) + seedShift;
  vec2 base = floor(pUV - 0.5);
  float erode = _sbNoise(pUV * 3.8 + vec2(7.3, 1.9) + seedSaltA * 0.25) * 0.62
              + _sbNoise(pUV * 8.6 + vec2(-2.4, 9.1) - seedSaltB * 0.25) * 0.38;
  float spawnProb = mix(0.16, 0.86, smoothstep(0.02, 0.95, patchMix));

  for (int oy = 0; oy <= 1; oy++) {
    for (int ox = 0; ox <= 1; ox++) {
      vec2 c = base + vec2(float(ox), float(oy));
      vec4 h = _sbHash4(c + vec2(41.7, 17.3) + seedSaltA);
      if (h.x > spawnProb) continue;

      vec4 h2 = _sbHash4(c * 1.37 + vec2(-13.1, 29.9) + seedSaltB);
      vec2 ctr = c + mix(vec2(0.24), vec2(0.76), h.yz);
      vec2 d = pUV - ctr;

      // Rotate organic patch silhouette freely even when grain UV orientation must stay fixed
      float ang = h2.x * 6.2831853;
      float ca = cos(ang);
      float sa = sin(ang);
      vec2 rd = vec2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
      float aspect = mix(0.58, 1.48, h2.y);
      rd.x *= aspect;
      rd.y /= aspect;

      float maxR = mix(0.20, 0.35, h.w) * mix(0.82, 1.15, patchMix);
      float dist = length(rd) + (erode - 0.5) * 0.14;
      float w = smoothstep(maxR, maxR * 0.22, dist);
      w = w * w * (0.55 + 0.45 * h2.z);

      if (w > best.weight) {
        best.weight = w;
        best.layer = (h2.w < 0.62) ? 4.0 : 5.0;
        best.uvOffset = h2.xy;
        best.sym = _sbPickSym(h.w, allowRotate);
        best.scale = mix(1.0, mix(0.88, 1.14, h2.z), scaleSpread);
      }
    }
  }
  best.weight *= clamp(0.28 + patchMix * 0.66, 0.0, 0.94);
  return best;
}

struct _SbDebrisRes {
  vec3 col;
  float colW;
  float shade;
  float dh;
  vec2 dSlope;
  float dCav;
  float dFiber;
  float dPore;
  float dTooth;
};

void _sbBlendDebrisPigment(inout vec3 dstCol, inout float dstW, vec3 srcCol, float srcA) {
  float a = clamp(srcA, 0.0, 1.0);
  if (a <= 0.001) return;
  if (dstW <= 0.001) {
    dstCol = srcCol;
    dstW = a;
    return;
  }
  float nextW = 1.0 - (1.0 - dstW) * (1.0 - a);
  dstCol = (dstCol * (dstW * (1.0 - a)) + srcCol * a) / max(nextW, 1e-4);
  dstW = nextW;
}

_SbDebrisRes _sbEvalDebris(vec2 uvBase, float worldPx, float screenPx, float patchMix) {
  _SbDebrisRes outD;
  outD.col = vec3(0.0);
  outD.colW = 0.0;
  outD.shade = 0.0;
  outD.dh = 0.0;
  outD.dSlope = vec2(0.0);
  outD.dCav = 0.0;
  outD.dFiber = 0.0;
  outD.dPore = 0.0;
  outD.dTooth = 0.0;

  if (patchMix <= 0.01) return outD;

  // Attenuate sub-pixel specks gracefully only when zoomed very far out
  float fineVis = smoothstep(0.11, 0.025, screenPx * 7.2);

  // ------------------------------------------------------------------
  // 1. SPECKS & MINERAL / CHAFF FLECKS (bit 1.0)
  // ------------------------------------------------------------------
  if (_sbDebrisEnabled(1.0) && fineVis > 0.01) {
    vec2 sOff = _sbSeedOffset(1.0);
    vec2 sSalt1 = _sbSeedSalt(1.1);
    vec2 sSalt2 = _sbSeedSalt(1.2);
    vec2 p = vec2(
      uvBase.x * 0.91706 - uvBase.y * 0.39875,
      uvBase.x * 0.39875 + uvBase.y * 0.91706
    ) * 7.2 + vec2(3.71, -8.29) + sOff;
    vec2 base = floor(p - 0.5);
    float px = max(worldPx, screenPx) * 7.2;
    float aa = px * 1.25;
    float prob0 = mix(0.08, 0.88, patchMix);
    float prob1 = (patchMix > 0.25) ? (smoothstep(0.24, 0.98, patchMix) * 0.72) : 0.0;

    for (int oy = 0; oy <= 1; oy++) {
      for (int ox = 0; ox <= 1; ox++) {
        vec2 c = base + vec2(float(ox), float(oy));
        vec4 h = _sbHash4(c + vec2(11.3, 27.9) + sSalt1);
        vec4 h2 = _sbHash4(c * 1.43 + vec2(-19.7, 5.3) + sSalt2);

        for (int k = 0; k < 2; k++) {
          float gate = (k == 0) ? prob0 : prob1;
          float roll = (k == 0) ? h.x : h.y;
          if (roll > gate) continue;

          vec2 jUv = (k == 0) ? h.zw : h2.xy;
          vec2 ctr = c + mix(vec2(0.16), vec2(0.84), jUv);
          vec2 d = p - ctr;
          if (dot(d, d) > 0.045) continue;

          float kind = (k == 0) ? h2.z : fract(h2.z * 3.17 + h.w * 1.73);
          float ang = ((k == 0) ? h2.w : fract(h2.w * 2.71 + h.x)) * 6.2831853;
          float ca = cos(ang);
          float sa = sin(ang);
          vec2 rd = vec2(d.x * ca + d.y * sa, -d.x * sa + d.y * ca);
          float sizeR = fract(ang * 1.618 + float(k) * 0.37);
          float aspR = fract(sizeR * 5.73 + h.y);
          float toneR = fract(aspR * 4.19 + h2.x);

          if (kind < 0.74) {
            // Dark Mineral / Pulp Speck
            float r = mix(0.015, 0.045, sizeR);
            float sx = mix(0.68, 1.38, aspR);
            vec2 q = vec2(rd.x * sx, rd.y / sx);
            float qLen = length(q);
            float asym = 1.0 + 0.14 * (q.x * q.y) / max(qLen * qLen, 1e-4);
            float mask = smoothstep(r + aa, max(0.0, r - aa * 0.7), qLen * asym) * fineVis;
            if (mask > 0.002) {
              vec3 sCol = mix(vec3(0.15, 0.13, 0.12), vec3(0.32, 0.27, 0.23), toneR);
              float sAlpha = mask * mix(0.45, 0.88, fract(toneR * 3.1));
              _sbBlendDebrisPigment(outD.col, outD.colW, sCol, sAlpha);
              float pit = (toneR < 0.65) ? -0.045 : 0.032;
              outD.dh += pit * mask;
              outD.dTooth += 0.18 * mask;
              outD.dCav += (pit < 0.0 ? 0.18 : 0.0) * mask;
            }
          } else {
            // Tiny Recycled Colored Thread Dot / Pale Chaff Fleck
            float r = mix(0.015, 0.036, sizeR);
            float qLen = length(vec2(rd.x * 1.15, rd.y * 0.85));
            float mask = smoothstep(r + aa, max(0.0, r - aa * 0.7), qLen) * fineVis;
            if (mask > 0.002) {
              vec3 rCol = (toneR < 0.48)
                ? mix(vec3(0.26, 0.40, 0.52), vec3(0.42, 0.34, 0.44), fract(toneR * 4.3))
                : vec3(0.95, 0.92, 0.85);
              _sbBlendDebrisPigment(outD.col, outD.colW, rCol, mask * 0.68);
              outD.dh += 0.03 * mask;
            }
          }
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 2. WOOD & BARK CHIPS / OATMEAL FLECKS (bit 2.0) - Independent Grid
  // ------------------------------------------------------------------
  if (_sbDebrisEnabled(2.0)) {
    vec2 sOff = _sbSeedOffset(2.0);
    vec2 sSalt1 = _sbSeedSalt(2.1);
    vec2 sSalt2 = _sbSeedSalt(2.2);
    vec2 p = vec2(
      uvBase.x * 0.61566 - uvBase.y * 0.78801,
      uvBase.x * 0.78801 + uvBase.y * 0.61566
    ) * 3.4 + vec2(-18.3, 14.7) + sOff;
    vec2 base = floor(p - 0.5);
    float px = max(worldPx, screenPx) * 3.4;
    float aa = px * 1.2;
    float prob = smoothstep(0.04, 0.94, patchMix) * 0.74;

    for (int oy = 0; oy <= 1; oy++) {
      for (int ox = 0; ox <= 1; ox++) {
        vec2 c = base + vec2(float(ox), float(oy));
        vec4 h = _sbHash4(c + vec2(53.1, -17.4) + sSalt1);
        if (h.x > prob) continue;

        vec4 h2 = _sbHash4(c * 1.31 + vec2(21.7, 39.2) + sSalt2);
        vec2 ctr = c + mix(vec2(0.18), vec2(0.82), h.yz);
        vec2 d = p - ctr;
        if (dot(d, d) > 0.085) continue;

        float ang = h2.w * 6.2831853;
        float ca = cos(ang);
        float sa = sin(ang);
        vec2 rd = vec2(d.x * ca + d.y * sa, -d.x * sa + d.y * ca);
        float sizeR = fract(ang * 1.91 + h.w);
        float aspR = fract(sizeR * 4.37 + h.y);
        float toneR = fract(aspR * 3.71 + h2.x);

        float halfL = mix(0.024, 0.068, sizeR);
        float halfW = halfL * mix(0.32, 0.58, aspR);
        float endT = clamp(abs(rd.x) / halfL, 0.0, 1.0);
        float wProf = max(1e-4, halfW * (1.0 - 0.35 * endT * endT));
        float nx = abs(rd.x) / halfL;
        float ny = abs(rd.y) / wProf;
        float chipD = mix(length(vec2(nx, ny)), max(nx, ny), 0.36) * halfW;
        float mask = smoothstep(halfW + aa, max(0.0, halfW - aa * 0.7), chipD);
        if (mask > 0.002) {
          vec3 cCore = mix(vec3(0.69, 0.44, 0.21), vec3(0.45, 0.28, 0.14), toneR);
          float rimShade = smoothstep(halfW * 0.35, halfW, chipD) * 0.14;
          vec3 cCol = cCore * (1.0 - rimShade);
          float alpha = mask * mix(0.65, 0.90, aspR);
          _sbBlendDebrisPigment(outD.col, outD.colW, cCol, alpha);
          outD.dh += 0.105 * mask;
          vec2 gLoc = vec2(rd.x / max(halfL, 1e-4), rd.y / wProf);
          vec2 nWorld = vec2(gLoc.x * ca - gLoc.y * sa, gLoc.x * sa + gLoc.y * ca);
          outD.dSlope += -nWorld * (0.28 * mask);
          outD.dTooth += 0.28 * mask;
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 3. STRAY BAST FIBERS & CURVED MICRO-HAIRS (bit 4.0) - Independent Grid
  // ------------------------------------------------------------------
  if (_sbDebrisEnabled(4.0)) {
    vec2 sOff = _sbSeedOffset(3.0);
    vec2 sSalt1 = _sbSeedSalt(3.1);
    vec2 sSalt2 = _sbSeedSalt(3.2);
    vec2 p = vec2(
      -uvBase.x * 0.32557 - uvBase.y * 0.94552,
      uvBase.x * 0.94552 - uvBase.y * 0.32557
    ) * 2.85 + vec2(27.4, -19.2) + sOff;
    vec2 base = floor(p - 0.5);
    float px = max(worldPx, screenPx) * 2.85;
    float aa = px * 1.15;
    float prob = smoothstep(0.04, 0.94, patchMix) * 0.78;

    for (int oy = 0; oy <= 1; oy++) {
      for (int ox = 0; ox <= 1; ox++) {
        vec2 c = base + vec2(float(ox), float(oy));
        vec4 h = _sbHash4(c + vec2(-31.7, 43.2) + sSalt1);
        if (h.x > prob) continue;

        vec4 h2 = _sbHash4(c * 1.27 + vec2(17.9, -41.5) + sSalt2);
        vec2 ctr = c + mix(vec2(0.18), vec2(0.82), h.yz);
        vec2 d = p - ctr;
        if (dot(d, d) > 0.11) continue;

        float ang = h2.w * 6.2831853;
        float ca = cos(ang);
        float sa = sin(ang);
        vec2 rd = vec2(d.x * ca + d.y * sa, -d.x * sa + d.y * ca);
        float sizeR = fract(ang * 2.13 + h.w);
        float aspR = fract(sizeR * 4.81 + h.y);
        float toneR = fract(aspR * 3.59 + h2.x);

        float halfL = mix(0.055, 0.145, sizeR);
        float bend = (aspR - 0.5) * 0.12;
        float sCurve = (toneR - 0.5) * 0.036;
        float cx = clamp(rd.x, -halfL, halfL);
        float cn = cx / max(halfL, 1e-4);
        float cy = bend * cn * cn + sCurve * sin(cn * 3.14159);
        float distSeg = length(vec2(rd.x - cx, rd.y - cy));
        float tipTaper = smoothstep(halfL, halfL * 0.50, abs(cx));
        float thick = px * mix(0.65, 1.15, toneR);
        float mask = smoothstep(thick + aa * 0.95, 0.0, distSeg) * (0.30 + 0.70 * tipTaper);
        if (mask > 0.002) {
          vec3 fCol = (toneR < 0.52)
            ? mix(vec3(0.24, 0.19, 0.16), vec3(0.46, 0.36, 0.26), toneR * 1.9)
            : ((toneR < 0.80) ? vec3(0.66, 0.58, 0.46) : vec3(0.32, 0.43, 0.52));
          float fAlpha = mask * mix(0.45, 0.78, aspR);
          _sbBlendDebrisPigment(outD.col, outD.colW, fCol, fAlpha);
          outD.dh += 0.05 * mask;
          outD.dFiber += 0.32 * mask;
          outD.dTooth += 0.22 * mask;
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 4. HAIRLINE CRACKS & MICRO-FISSURES (bit 8.0) - Independent Grid
  // ------------------------------------------------------------------
  if (_sbDebrisEnabled(8.0)) {
    vec2 sOff = _sbSeedOffset(4.0);
    vec2 sSalt1 = _sbSeedSalt(4.1);
    vec2 sSalt2 = _sbSeedSalt(4.2);
    vec2 p = vec2(
      -uvBase.x * 0.83867 - uvBase.y * 0.54464,
      uvBase.x * 0.54464 - uvBase.y * 0.83867
    ) * 2.25 + vec2(-13.42, 7.18) + sOff;
    vec2 base = floor(p - 0.5);
    float px = max(worldPx, screenPx) * 2.25;
    float aa = px * 1.2;
    float prob = smoothstep(0.05, 0.95, patchMix) * 0.68;

    for (int oy = 0; oy <= 1; oy++) {
      for (int ox = 0; ox <= 1; ox++) {
        vec2 c = base + vec2(float(ox), float(oy));
        vec4 h = _sbHash4(c + vec2(73.1, -29.4) + sSalt1);
        if (h.x > prob) continue;

        vec4 h2 = _sbHash4(c * 1.29 + vec2(31.7, 51.2) + sSalt2);
        vec2 ctr = c + mix(vec2(0.20), vec2(0.80), h.yz);
        vec2 d = p - ctr;
        if (dot(d, d) > 0.14) continue;

        float ang = h2.w * 6.2831853;
        float ca = cos(ang);
        float sa = sin(ang);
        vec2 rd = vec2(d.x * ca + d.y * sa, -d.x * sa + d.y * ca);
        float sizeR = fract(ang * 2.23 + h.w);
        float aspR = fract(sizeR * 4.91 + h.y);
        float toneR = fract(aspR * 3.77 + h2.x);

        float halfL = mix(0.09, 0.23, sizeR);
        float cx = clamp(rd.x, -halfL, halfL);
        float cn = cx / max(halfL, 1e-4);
        float crackY = sin(cn * 6.5 + ang * 2.1) * 0.012 + sin(cn * 15.0 - toneR * 6.28) * 0.0055;
        float dy = rd.y - crackY;
        float dx = rd.x - cx;
        float cDist = length(vec2(dx, dy));
        float tipFade = smoothstep(halfL, halfL * 0.45, abs(cx));
        float wCrack = px * mix(0.95, 2.0, aspR);
        float trough = smoothstep(wCrack + aa, 0.0, cDist) * tipFade;
        float lip = smoothstep(wCrack * 3.0 + aa, wCrack * 0.9, cDist) * (1.0 - trough) * tipFade;
        if (trough > 0.002 || lip > 0.002) {
          outD.shade += -0.22 * trough + 0.025 * lip;
          outD.dh += -0.15 * trough + 0.024 * lip;
          float slopeDir = (dy >= 0.0 ? 1.0 : -1.0) * (0.48 * trough - 0.14 * lip);
          vec2 sWorld = vec2(-sa * slopeDir, ca * slopeDir);
          outD.dSlope += sWorld;
          outD.dCav += 0.62 * trough;
          outD.dPore += 0.46 * trough;
          outD.dFiber += -0.22 * trough;
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 5. PAPER FOLDS & SOFT CREASES (bit 16.0) - Independent Grid
  // ------------------------------------------------------------------
  if (_sbDebrisEnabled(16.0)) {
    vec2 sOff = _sbSeedOffset(5.0);
    vec2 sSalt1 = _sbSeedSalt(5.1);
    vec2 sSalt2 = _sbSeedSalt(5.2);
    vec2 p = vec2(
      uvBase.x * 0.32557 - uvBase.y * 0.94552,
      uvBase.x * 0.94552 + uvBase.y * 0.32557
    ) * 1.32 + vec2(19.31, -4.62) + sOff;
    vec2 base = floor(p - 0.5);
    float prob = smoothstep(0.06, 0.96, patchMix) * 0.62;

    for (int oy = 0; oy <= 1; oy++) {
      for (int ox = 0; ox <= 1; ox++) {
        vec2 c = base + vec2(float(ox), float(oy));
        vec4 h = _sbHash4(c + vec2(-47.3, 19.8) + sSalt1);
        if (h.x > prob) continue;

        vec4 h2 = _sbHash4(c * 1.33 + vec2(11.1, -63.7) + sSalt2);
        vec2 ctr = c + mix(vec2(0.22), vec2(0.78), h.yz);
        vec2 d = p - ctr;
        if (dot(d, d) > 0.18) continue;

        float ang = h2.x * 6.2831853;
        float ca = cos(ang);
        float sa = sin(ang);
        vec2 rd = vec2(d.x * ca + d.y * sa, -d.x * sa + d.y * ca);

        float halfL = mix(0.14, 0.29, h2.y);
        float wFold = mix(0.020, 0.048, h2.z);
        float cx = clamp(rd.x, -halfL, halfL);
        float cn = cx / max(halfL, 1e-4);
        float bow = (h2.w - 0.5) * 0.055 * (1.0 - cn * cn);
        float uLat = (rd.y - bow) / wFold;
        float dxEnd = abs(rd.x - cx) / max(wFold * 1.6, 1e-4);
        float env = smoothstep(halfL, halfL * 0.22, abs(cx)) * smoothstep(2.5, 0.0, length(vec2(dxEnd, uLat)));
        if (env > 0.002) {
          float flutter = 0.74 + 0.26 * sin(cn * 9.5 + h2.x * 6.28);
          float bell = exp(-uLat * uLat * 1.6) * env * flutter;
          float shadowBand = smoothstep(-0.2, 0.8, uLat) * bell;
          float lightBand = smoothstep(0.2, -0.8, uLat) * bell;
          float creaseCore = exp(-abs(uLat) * 4.2) * env * flutter;
          outD.shade += -0.105 * shadowBand + 0.042 * lightBand - 0.050 * creaseCore;
          outD.dh += (-0.075 * creaseCore + 0.045 * uLat * bell);
          float foldSlope = (-0.28 * uLat * bell - 0.14 * sign(uLat) * creaseCore);
          outD.dSlope += vec2(-sa * foldSlope, ca * foldSlope);
          outD.dCav += 0.26 * creaseCore;
          outD.dPore += 0.24 * bell;
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 6. IRREGULAR SCUFFED / WEATHERED BLOTCHES (bit 32.0) - Independent Grid
  // ------------------------------------------------------------------
  if (_sbDebrisEnabled(32.0)) {
    vec2 sOff = _sbSeedOffset(7.0);
    vec2 sSalt1 = _sbSeedSalt(7.1);
    vec2 sSalt2 = _sbSeedSalt(7.2);
    vec2 p = vec2(
      -uvBase.x * 0.52992 + uvBase.y * 0.84805,
      -uvBase.x * 0.84805 - uvBase.y * 0.52992
    ) * 1.08 + vec2(-23.1, 15.8) + sOff;
    vec2 base = floor(p - 0.5);
    float prob = smoothstep(0.06, 0.96, patchMix) * 0.64;

    for (int oy = 0; oy <= 1; oy++) {
      for (int ox = 0; ox <= 1; ox++) {
        vec2 c = base + vec2(float(ox), float(oy));
        vec4 h = _sbHash4(c + vec2(37.4, -52.1) + sSalt1);
        if (h.x > prob) continue;

        vec4 h2 = _sbHash4(c * 1.37 + vec2(-29.3, 17.6) + sSalt2);
        vec2 ctr = c + mix(vec2(0.22), vec2(0.78), h.yz);
        vec2 d = p - ctr;
        if (dot(d, d) > 0.18) continue;

        float ang = h2.x * 6.2831853;
        float ca = cos(ang);
        float sa = sin(ang);
        vec2 rd = vec2(d.x * ca + d.y * sa, -d.x * sa + d.y * ca);

        float maxR = mix(0.14, 0.26, h2.y);
        float rLen = max(length(rd), 1e-4);
        vec2 uDir = rd / rLen;
        float cos3 = 4.0 * uDir.x * uDir.x * uDir.x - 3.0 * uDir.x;
        float sin2 = 2.0 * uDir.x * uDir.y;
        float radMod = maxR * (1.0 + 0.24 * cos3 + 0.18 * sin2);
        float w = smoothstep(radMod, radMod * 0.18, rLen);
        if (w > 0.002) {
          w = w * w * (0.55 + 0.45 * h2.z);
          float wearSign = (h2.w < 0.66) ? -1.0 : 0.65;
          outD.shade += wearSign * 0.072 * w;
          outD.dh += wearSign * 0.055 * w;
          outD.dPore += 0.26 * w;
          outD.dTooth += 0.18 * w;
          outD.dCav += (wearSign < 0.0 ? 0.16 : 0.0) * w;
        }
      }
    }
  }

  return outD;
}

vec3 sampleSurfaceColorBiome(sampler2DArray tex, vec2 worldPos, float invScale, float biomeMix, float allowRotate, float scaleSpread, float patchMix) {
  vec2 uvBase = worldPos * invScale;
  vec2 ddx = dFdx(uvBase);
  vec2 ddy = dFdy(uvBase);
  if (biomeMix <= 0.01 && patchMix <= 0.01) {
    return textureGrad(tex, vec3(uvBase, 0.0), ddx, ddy).rgb;
  }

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

    float l0 = _sbPickChildLayer(h0);
    float l1 = _sbPickChildLayer(h1);
    float l2 = _sbPickChildLayer(h2);

    vec3 c0 = textureGrad(tex, vec3(_sbSymVec(uvBase * s0 - 0.5, sym0) + 0.5 + h0.xy, l0), _sbSymVec(ddx, sym0) * s0, _sbSymVec(ddy, sym0) * s0).rgb;
    vec3 c1 = textureGrad(tex, vec3(_sbSymVec(uvBase * s1 - 0.5, sym1) + 0.5 + h1.xy, l1), _sbSymVec(ddx, sym1) * s1, _sbSymVec(ddy, sym1) * s1).rgb;
    vec3 c2 = textureGrad(tex, vec3(_sbSymVec(uvBase * s2 - 0.5, sym2) + 0.5 + h2.xy, l2), _sbSymVec(ddx, sym2) * s2, _sbSymVec(ddy, sym2) * s2).rgb;

    vec3 blended = c0 * sc.bw.x + c1 * sc.bw.y + c2 * sc.bw.z;
    vec3 tileAvg = textureLod(tex, vec3(0.5, 0.5, 0.0), 8.0).rgb;
    float varGain = mix(1.0, min(1.32, inversesqrt(max(dot(sc.bw, sc.bw), 0.34))), biomeMix);
    baseCol = tileAvg + (blended - tileAvg) * varGain;
    macroCloud = ((sc.macroA - 0.5) * 0.022 + (sc.macroB - 0.5) * 0.018) * biomeMix;
  }

  _SbPatchHit pt = _sbEvalWorldPatch(uvBase, allowRotate, scaleSpread, patchMix);
  if (pt.weight > 0.002) {
    vec3 patchCol = textureGrad(
      tex,
      vec3(_sbSymVec(uvBase * pt.scale - 0.5, pt.sym) + 0.5 + pt.uvOffset, pt.layer),
      _sbSymVec(ddx, pt.sym) * pt.scale,
      _sbSymVec(ddy, pt.sym) * pt.scale
    ).rgb;
    // Apply subtle organic wear patina / rubbed lightening on patch zones
    vec3 wearTint = (pt.layer < 4.5)
      ? patchCol * vec3(0.955, 0.945, 0.925)
      : min(vec3(1.0), patchCol * 1.028 + 0.006);
    baseCol = mix(baseCol, wearTint, pt.weight);
  }

  float screenPx = max(invScale, max(length(ddx), length(ddy)));
  _SbDebrisRes deb = _sbEvalDebris(uvBase, invScale, screenPx, patchMix);
  float wearDark = max(0.0, -deb.shade);
  vec3 wearTintMul = vec3(1.0 + deb.shade) * vec3(1.0 + wearDark * 0.08, 1.0, 1.0 - wearDark * 0.16);
  baseCol *= wearTintMul;
  if (deb.colW > 0.002) {
    float baseLum = dot(baseCol, vec3(0.299, 0.587, 0.114));
    vec3 adaptedDeb = mix(deb.col * max(0.38, baseLum), deb.col, smoothstep(0.18, 0.72, baseLum));
    baseCol = mix(baseCol, adaptedDeb, clamp(deb.colW, 0.0, 0.95));
  }

  return clamp(baseCol + vec3(macroCloud), 0.0, 1.0);
}

vec4 sampleSurfaceMapBiome(sampler2DArray mapTex, vec2 worldPos, float invScale, float biomeMix, float allowRotate, float scaleSpread, float patchMix) {
  vec2 uvBase = worldPos * invScale;
  vec2 ddx = vec2(invScale, 0.0);
  vec2 ddy = vec2(0.0, invScale);
  if (biomeMix <= 0.01 && patchMix <= 0.01) {
    return textureGrad(mapTex, vec3(uvBase, 0.0), ddx, ddy);
  }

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

    float l0 = _sbPickChildLayer(h0);
    float l1 = _sbPickChildLayer(h1);
    float l2 = _sbPickChildLayer(h2);

    vec4 t0 = textureGrad(mapTex, vec3(_sbSymVec(uvBase * s0 - 0.5, sym0) + 0.5 + h0.xy, l0), _sbSymVec(ddx, sym0) * s0, _sbSymVec(ddy, sym0) * s0);
    vec4 t1 = textureGrad(mapTex, vec3(_sbSymVec(uvBase * s1 - 0.5, sym1) + 0.5 + h1.xy, l1), _sbSymVec(ddx, sym1) * s1, _sbSymVec(ddy, sym1) * s1);
    vec4 t2 = textureGrad(mapTex, vec3(_sbSymVec(uvBase * s2 - 0.5, sym2) + 0.5 + h2.xy, l2), _sbSymVec(ddx, sym2) * s2, _sbSymVec(ddy, sym2) * s2);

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

  _SbPatchHit pt = _sbEvalWorldPatch(uvBase, allowRotate, scaleSpread, patchMix);
  if (pt.weight > 0.002) {
    vec4 pm = textureGrad(
      mapTex,
      vec3(_sbSymVec(uvBase * pt.scale - 0.5, pt.sym) + 0.5 + pt.uvOffset, pt.layer),
      _sbSymVec(ddx, pt.sym) * pt.scale,
      _sbSymVec(ddy, pt.sym) * pt.scale
    );
    vec2 pg = clamp(_sbInvSymVec(pm.gb - 0.5, pt.sym) + 0.5, 0.0, 1.0);
    outMap = mix(outMap, vec4(pm.r, pg, pm.a), pt.weight);
  }

  _SbDebrisRes deb = _sbEvalDebris(uvBase, invScale, invScale, patchMix);
  outMap.r = clamp(outMap.r + deb.dh, 0.0, 1.0);
  outMap.gb = clamp(outMap.gb + deb.dSlope, 0.0, 1.0);
  outMap.a = clamp(outMap.a + deb.dCav, 0.0, 1.0);

  return clamp(outMap, 0.0, 1.0);
}

vec4 sampleSurfacePoreBiome(sampler2DArray poreTex, vec2 worldPos, float invScale, float biomeMix, float allowRotate, float scaleSpread, float patchMix) {
  vec2 uvBase = worldPos * invScale;
  vec2 ddx = vec2(invScale, 0.0);
  vec2 ddy = vec2(0.0, invScale);
  if (biomeMix <= 0.01 && patchMix <= 0.01) {
    return textureGrad(poreTex, vec3(uvBase, 0.0), ddx, ddy);
  }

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

    float l0 = _sbPickChildLayer(h0);
    float l1 = _sbPickChildLayer(h1);
    float l2 = _sbPickChildLayer(h2);

    vec4 p0 = textureGrad(poreTex, vec3(_sbSymVec(uvBase * s0 - 0.5, sym0) + 0.5 + h0.xy, l0), _sbSymVec(ddx, sym0) * s0, _sbSymVec(ddy, sym0) * s0);
    vec4 p1 = textureGrad(poreTex, vec3(_sbSymVec(uvBase * s1 - 0.5, sym1) + 0.5 + h1.xy, l1), _sbSymVec(ddx, sym1) * s1, _sbSymVec(ddy, sym1) * s1);
    vec4 p2 = textureGrad(poreTex, vec3(_sbSymVec(uvBase * s2 - 0.5, sym2) + 0.5 + h2.xy, l2), _sbSymVec(ddx, sym2) * s2, _sbSymVec(ddy, sym2) * s2);

    vec4 pMix = p0 * sc.bw.x + p1 * sc.bw.y + p2 * sc.bw.z;
    float varGain = mix(1.0, min(1.30, inversesqrt(max(dot(sc.bw, sc.bw), 0.34))), biomeMix);
    outPore = clamp(0.5 + (pMix - 0.5) * varGain, 0.0, 1.0);
  }

  _SbPatchHit pt = _sbEvalWorldPatch(uvBase, allowRotate, scaleSpread, patchMix);
  if (pt.weight > 0.002) {
    vec4 pp = textureGrad(
      poreTex,
      vec3(_sbSymVec(uvBase * pt.scale - 0.5, pt.sym) + 0.5 + pt.uvOffset, pt.layer),
      _sbSymVec(ddx, pt.sym) * pt.scale,
      _sbSymVec(ddy, pt.sym) * pt.scale
    );
    outPore = mix(outPore, pp, pt.weight);
  }

  _SbDebrisRes deb = _sbEvalDebris(uvBase, invScale, invScale, patchMix);
  outPore.r = clamp(outPore.r + deb.dFiber, 0.0, 1.0);
  outPore.g = clamp(outPore.g + deb.dPore, 0.0, 1.0);
  outPore.b = clamp(outPore.b + deb.dFiber * 0.6, 0.0, 1.0);
  outPore.a = clamp(outPore.a + deb.dTooth, 0.0, 1.0);

  return clamp(outPore, 0.0, 1.0);
}
`;

