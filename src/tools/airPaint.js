import { TOOLS } from '../constants.js';
import { hexToRgb, rgbToHsl, hslToRgb, mixRgb255Ryb } from '../colorUtils.js';
import { GpuWatercolorSolver } from './airWatercolorGpu.js';
import { backupChunkRect } from '../engine/backupPool.js';
import { doesBoxIntersectSelection, fillSelectionMaskForRect, applySelectionMaskToCtx, hasActivePaintMask } from './selection.js';
import { FollowStrokeAngleTracker } from './followAngle.js';

const _airMixTmp = new Float32Array(4);

function mixPremul01Ryb(prA, pgA, pbA, aA, prB, pgB, pbB, aB, t, outArr) {
  const outA = aA + (aB - aA) * t;
  if (outA <= 0.002) {
    outArr[0] = 0; outArr[1] = 0; outArr[2] = 0; outArr[3] = 0;
    return;
  }
  if (aA <= 0.002) {
    outArr[0] = prB * t; outArr[1] = pgB * t; outArr[2] = pbB * t; outArr[3] = outA;
    return;
  }
  if (aB <= 0.002) {
    const invT = 1.0 - t;
    outArr[0] = prA * invT; outArr[1] = pgA * invT; outArr[2] = pbA * invT; outArr[3] = outA;
    return;
  }
  let wB = (aB * t) / outA;
  if (wB < 0) wB = 0;
  else if (wB > 1) wB = 1;
  const sA = 255.0 / aA;
  const sB = 255.0 / aB;
  mixRgb255Ryb(prA * sA, pgA * sA, pbA * sA, prB * sB, pgB * sB, pbB * sB, wB, _airMixTmp, 0);
  const scale = outA / 255.0;
  outArr[0] = _airMixTmp[0] * scale;
  outArr[1] = _airMixTmp[1] * scale;
  outArr[2] = _airMixTmp[2] * scale;
  outArr[3] = outA;
}

const _airConcTmp = new Float32Array(3);
function concentratePigmentRgb255(r, g, b, amt, outArr = _airConcTmp) {
  const a = amt < 0 ? 0 : (amt > 1.5 ? 1.5 : amt);
  const r0 = Math.max(0.0, Math.min(1.0, r / 255.0));
  const g0 = Math.max(0.0, Math.min(1.0, g / 255.0));
  const b0 = Math.max(0.0, Math.min(1.0, b / 255.0));
  const maxC = Math.max(0.004, r0, g0, b0);
  const minC = Math.min(r0, g0, b0);
  const sat = Math.max(0.0, Math.min(1.0, (maxC - minC) / maxC));
  const sT = Math.max(0.0, Math.min(1.0, sat / 0.50));
  const sS = sT * sT * (3.0 - 2.0 * sT);
  const pExp = 1.0 + a * 1.9;
  const peakKeep = maxC * (1.0 - a * (0.48 * (1.0 - sS) + 0.10 * sS));
  outArr[0] = Math.min(255.0, Math.pow(Math.max(0.005, r0 / maxC), pExp) * peakKeep * 255.0);
  outArr[1] = Math.min(255.0, Math.pow(Math.max(0.005, g0 / maxC), pExp) * peakKeep * 255.0);
  outArr[2] = Math.min(255.0, Math.pow(Math.max(0.005, b0 / maxC), pExp) * peakKeep * 255.0);
  return outArr;
}

/**
 * Air Paint — Incompressible Navier-Stokes Watercolor Wash Engine
 * - Abstract 2D incompressible Navier-Stokes solver (vorticity confinement + Poisson pressure projection + semi-Lagrangian advection)
 * - Persistent wet paper film across strokes on sparse 256x256 world tiles (wet-on-wet bleeding with 100% Undo fidelity)
 * - Zero popping: ring-capped non-truncated Navier-Stokes dye ribbons embedded directly into wet grid diffusion
 * - Authentic watercolor optical glazing (Beer-Lambert multiply tint), capillary bloom & bleed,
 *   coffee-ring drying pigment edge, and world-locked cold-press paper granulation
 */

const TILE_SIZE = 256;
const TIP_RES = 64;
const MAX_STREAMERS = 110;
const MAX_WET_CACHE_TILES = 96;

// Cached Air/Watercolor settings (0 DOM reads inside draw loop)
export const airSettings = {
  wetness: 100,     // 0..100
  streamFlow: 100,  // 0..100
  bloom: 50,        // 0..100
  edge: 30,         // 0..100
  granulation: 30,  // 0..100
  backrunEnabled: false,
  backrun: 55,      // 0..100
  gravityDripEnabled: false,
  gravityDrip: 50,  // 0..100
  waterTension: 55, // 0..100
  tipPour: 100,     // 0..100 (0 = crisp Draw silhouette, 100 = wet Pour puddle)
  followStroke: false,
  tipAngle: 0,      // -180..180 deg
  tipHardness: 55,  // 0..100
  pressureFlow: 35, // 0..100
  useHeightmap: false,
  heightSource: 'surface' // 'surface' | 'layer'
};

export function syncAirSettingsFromTip(tipSettings) {
  if (!tipSettings) return;
  airSettings.wetness = tipSettings.airWetness ?? 100;
  airSettings.streamFlow = tipSettings.airStreamFlow ?? 100;
  airSettings.bloom = tipSettings.airBloom ?? 50;
  airSettings.edge = tipSettings.airEdge ?? 30;
  airSettings.granulation = tipSettings.airGranulation ?? 30;
  airSettings.backrunEnabled = !!tipSettings.airBackrunEnabled;
  airSettings.backrun = tipSettings.airBackrun ?? 55;
  airSettings.gravityDripEnabled = !!tipSettings.airGravityDripEnabled;
  airSettings.gravityDrip = tipSettings.airGravityDrip ?? 50;
  airSettings.waterTension = tipSettings.airWaterTension ?? 55;
  airSettings.tipPour = tipSettings.airTipPour ?? 100;
  airSettings.followStroke = !!tipSettings.airFollowStroke;
  airSettings.tipAngle = tipSettings.airTipAngle ?? 0;
  airSettings.tipHardness = tipSettings.airTipHardness ?? 55;
  airSettings.pressureFlow = tipSettings.airPressureFlow ?? 35;
  airSettings.useHeightmap = tipSettings.airUseHeightmap !== undefined ? !!tipSettings.airUseHeightmap : false;
  airSettings.heightSource = tipSettings.airHeightSource || 'surface';
}

// Reusable 64x64 Brush Tip silhouette / mass / outward-gradient buffers
let _tipWorkCanvas = null;
let _tipWorkCtx = null;
const _airTipRaw = new Float32Array(TIP_RES * TIP_RES);
const _airTipBlurTmp = new Float32Array(TIP_RES * TIP_RES);
const _airTipBump = new Float32Array(TIP_RES * TIP_RES);
const _airTipGradX = new Float32Array(TIP_RES * TIP_RES);
const _airTipGradY = new Float32Array(TIP_RES * TIP_RES);
const _airTipRgbaBytes = new Uint8Array(TIP_RES * TIP_RES * 4);
let _hasAirTip = false;
let _preparedAirTipRef = null;
let _preparedAirTipKey = '';
let _preparedAirTipVersionCounter = 0;

// Persistent sparse paper wetness & velocity cache across strokes
const _paperWetTiles = new Map();

// Reusable scratch buffers (zero per-frame heap churn)
let _tileReadCanvas = null;
let _tileReadCtx = null;
let _outCanvas = null;
let _outCtx = null;
let _outImageData = null;
let _scratchW = 0;
let _scratchH = 0;

let _patchPixels = new Uint8ClampedArray(0);
let _patchWater = new Float32Array(0);
let _patchVx = new Float32Array(0);
let _patchVy = new Float32Array(0);
let _patchDist = new Float32Array(0);
let _patchCover = new Float32Array(0);
let _patchSelMask = new Uint8Array(0);

let _outBufRGBA = new Uint8ClampedArray(0);
let _outBufWater = new Float32Array(0);
let _outBufVx = new Float32Array(0);
let _outBufVy = new Float32Array(0);
let _outBufDist = new Float32Array(0);
let _outBufCover = new Float32Array(0);

// Reusable downsampled Navier-Stokes grid buffers
let _nsCap = 0;
let _nsU = new Float32Array(0);
let _nsV = new Float32Array(0);
let _nsU0 = new Float32Array(0);
let _nsV0 = new Float32Array(0);
let _nsDiv = new Float32Array(0);
let _nsP = new Float32Array(0);
let _nsOmega = new Float32Array(0);
let _nsW = new Float32Array(0);
let _nsW0 = new Float32Array(0);
let _nsPR = new Float32Array(0);
let _nsPG = new Float32Array(0);
let _nsPB = new Float32Array(0);
let _nsA = new Float32Array(0);
let _nsPR0 = new Float32Array(0);
let _nsPG0 = new Float32Array(0);
let _nsPB0 = new Float32Array(0);
let _nsA0 = new Float32Array(0);
let _nsDist = new Float32Array(0);
let _nsCov = new Float32Array(0);
let _nsNewCov = new Float32Array(0);
let _nsSel = new Uint8Array(0);

// ----------------------------------------------------
// UI PANEL LIFECYCLE
// ----------------------------------------------------
export function initAirPaint(app) {
  const panelAir = document.getElementById('panel-air');
  const btnCollapse = document.getElementById('btn-air-collapse');

  if (app._makeDraggable && panelAir) {
    app._makeDraggable(panelAir, document.getElementById('handle-air'));
  }

  if (btnCollapse) {
    btnCollapse.onclick = () => {
      const content = document.getElementById('air-content');
      if (content) {
        const isHidden = content.style.display === 'none';
        content.style.display = isHidden ? 'flex' : 'none';
        btnCollapse.innerText = isHidden ? '_' : '+';
      }
    };
  }
}

export function activateAirPaint(app) {
  const panel = document.getElementById('panel-air');
  if (panel) panel.classList.remove('hidden');
  if (app && app.getCurrentTipSettings) {
    const ts = app.getCurrentTipSettings();
    if (ts) syncAirSettingsFromTip(ts);
  }
  app._status('WATERCOLOR AIR BRUSH ACTIVE');
}

export function deactivateAirPaint(app) {
  const panel = document.getElementById('panel-air');
  if (panel) panel.classList.add('hidden');
  if (app && app.engine) {
    clearAirParticles(app.engine);
    if (app.engine.gpuRenderer && app.engine.gpuRenderer.airSolver) {
      app.engine.gpuRenderer.airSolver.cancel();
    }
  } else {
    clearAirParticles();
  }
  app._status('AIR BRUSH DEACTIVATED');
}

// ----------------------------------------------------
// MEMORY MANAGEMENT
// ----------------------------------------------------
function ensurePatchScratch(w, h) {
  if (!_outCanvas) {
    _outCanvas = document.createElement('canvas');
  }

  if (w > _scratchW || h > _scratchH) {
    const newW = Math.max(_scratchW, w + 32);
    const newH = Math.max(_scratchH, h + 32);
    _scratchW = newW;
    _scratchH = newH;

    _outCanvas.width = newW;
    _outCanvas.height = newH;
    _outCtx = _outCanvas.getContext('2d', { willReadFrequently: true });
    _outImageData = _outCtx.createImageData(newW, newH);

    const len = newW * newH;
    _patchPixels = new Uint8ClampedArray(len * 4);
    _patchWater = new Float32Array(len);
    _patchVx = new Float32Array(len);
    _patchVy = new Float32Array(len);
    _patchDist = new Float32Array(len);
    _patchCover = new Float32Array(len);
    _patchSelMask = new Uint8Array(len);

    _outBufRGBA = new Uint8ClampedArray(len * 4);
    _outBufWater = new Float32Array(len);
    _outBufVx = new Float32Array(len);
    _outBufVy = new Float32Array(len);
    _outBufDist = new Float32Array(len);
    _outBufCover = new Float32Array(len);
  } else if (!_outCtx) {
    _outCtx = _outCanvas.getContext('2d', { willReadFrequently: true });
    _outImageData = _outCtx.createImageData(_scratchW, _scratchH);
  }
}

function ensureNsGrid(cells) {
  if (cells <= _nsCap) return;
  _nsCap = Math.max(cells, Math.ceil(cells * 1.25));
  _nsU = new Float32Array(_nsCap);
  _nsV = new Float32Array(_nsCap);
  _nsU0 = new Float32Array(_nsCap);
  _nsV0 = new Float32Array(_nsCap);
  _nsDiv = new Float32Array(_nsCap);
  _nsP = new Float32Array(_nsCap);
  _nsOmega = new Float32Array(_nsCap);
  _nsW = new Float32Array(_nsCap);
  _nsW0 = new Float32Array(_nsCap);
  _nsPR = new Float32Array(_nsCap);
  _nsPG = new Float32Array(_nsCap);
  _nsPB = new Float32Array(_nsCap);
  _nsA = new Float32Array(_nsCap);
  _nsPR0 = new Float32Array(_nsCap);
  _nsPG0 = new Float32Array(_nsCap);
  _nsPB0 = new Float32Array(_nsCap);
  _nsA0 = new Float32Array(_nsCap);
  _nsDist = new Float32Array(_nsCap);
  _nsCov = new Float32Array(_nsCap);
  _nsNewCov = new Float32Array(_nsCap);
  _nsSel = new Uint8Array(_nsCap);
}

// ----------------------------------------------------
// MATH & DETERMINISTIC WATERCOLOR FIELDS
// ----------------------------------------------------
function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : (v + 0.5) | 0;
}

function parseColor(c) {
  if (!c) return { r: 45, g: 110, b: 200 };
  if (typeof c === 'object' && c.r !== undefined) {
    return { r: c.r, g: c.g, b: c.b };
  }
  if (typeof c === 'string') {
    if (c.startsWith('#')) {
      const rgb = hexToRgb(c);
      if (rgb) return rgb;
    }
    const m = c.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
    if (m) {
      return { r: parseInt(m[1], 10), g: parseInt(m[2], 10), b: parseInt(m[3], 10) };
    }
  }
  return { r: 45, g: 110, b: 200 };
}

/**
 * Analytic divergence-free curl perturbation for fluid eddies.
 */
function sampleCurl(x, y, time, freq) {
  const px = x * freq;
  const py = y * freq;
  const a = (px * 0.927 + py * 0.375) + time * 0.68;
  const b = (-px * 0.545 + py * 0.838) * 1.37 - time * 0.53;
  const c = (-px * 0.312 - py * 0.950) * 2.13 + time * 0.81;

  const sa = Math.sin(a);
  const sb = Math.sin(b + 0.62 * sa);
  const sc = Math.sin(c + 0.58 * sb);

  const w1 = Math.cos(a + 0.55 * sc);
  const w2 = Math.cos(b + 0.62 * sa);
  const w3 = Math.cos(c + 0.58 * sb);

  return {
    vx: 0.72 * w1 - 0.64 * w2 + 0.48 * w3,
    vy: -0.58 * w1 - 0.71 * w2 - 0.52 * w3
  };
}

/**
 * World-anchored deterministic cold-press watercolor paper tooth [0..1].
 * Never shimmers or swims between frames because it depends purely on world coordinates.
 */
function samplePaperTooth(wx, wy) {
  const rx = wx * 0.80 - wy * 0.60;
  const ry = wx * 0.60 + wy * 0.80;
  const w1 = Math.sin(rx * 0.14 + Math.cos(ry * 0.19) * 1.35);
  const w2 = Math.sin((-wx * 0.545 + wy * 0.838) * 0.29 + 0.8 * w1);
  const w3 = Math.sin((-wx * 0.312 - wy * 0.950) * 0.53 + 0.65 * w2);
  const v = 0.50 + 0.22 * w1 + 0.16 * w2 + 0.12 * w3;
  return v < 0 ? 0 : (v > 1 ? 1 : v);
}

// ----------------------------------------------------
// SPARSE 256x256 TILE STORAGE + WET-ON-WET FILM CACHE
// ----------------------------------------------------
function ensureChunkBackup(engine, chunk, cx, cy, rectPx = null) {
  const id = `${cx},${cy}`;
  backupChunkRect(engine, chunk, id, rectPx, { layer: engine.activeLayer, dirtyIsEmpty: false });
}

function getWetCacheKey(engine, tx, ty) {
  const proj = engine.currentProjectId || 'default';
  return `${proj}|${engine.activeLayer}|${tx},${ty}`;
}

function touchWetCacheEntry(key, entry) {
  _paperWetTiles.delete(key);
  _paperWetTiles.set(key, entry);
  while (_paperWetTiles.size > MAX_WET_CACHE_TILES) {
    const oldestKey = _paperWetTiles.keys().next().value;
    if (oldestKey === undefined) break;
    _paperWetTiles.delete(oldestKey);
  }
}

function ensureAirTile(engine, ab, tx, ty) {
  const key = `${tx},${ty}`;
  let tile = ab.tiles.get(key);
  if (tile) return tile;

  if (!_tileReadCanvas) {
    _tileReadCanvas = document.createElement('canvas');
    _tileReadCanvas.width = TILE_SIZE;
    _tileReadCanvas.height = TILE_SIZE;
    _tileReadCtx = _tileReadCanvas.getContext('2d', { willReadFrequently: true });
  }

  const wx = tx * TILE_SIZE;
  const wy = ty * TILE_SIZE;
  _tileReadCtx.clearRect(0, 0, TILE_SIZE, TILE_SIZE);
  let hasAnyPixels = false;

  const layer = engine.activeLayer;
  if (engine.isStatic) {
    const chunk = engine._getChunk(0, 0);
    if (chunk) {
      const lx = -engine.staticWidth / 2;
      const ly = -engine.staticHeight / 2;
      const ox = Math.max(wx, lx);
      const oy = Math.max(wy, ly);
      const ox2 = Math.min(wx + TILE_SIZE, lx + chunk.width);
      const oy2 = Math.min(wy + TILE_SIZE, ly + chunk.height);
      const ow = ox2 - ox;
      const oh = oy2 - oy;
      if (ow > 0 && oh > 0) {
        if (!hasActivePaintMask(engine) || doesBoxIntersectSelection(engine, ox, oy, ox2, oy2)) {
          const scale = engine.dpiScale || 1;
          ensureChunkBackup(engine, chunk, 0, 0, {
            x: (ox - lx) * scale,
            y: (oy - ly) * scale,
            w: ow * scale,
            h: oh * scale
          });
        }
        if (!chunk.isEmpty || !chunk.isEmpty[layer]) {
          _tileReadCtx.drawImage(chunk.canvases[layer], ox - lx, oy - ly, ow, oh, ox - wx, oy - wy, ow, oh);
          hasAnyPixels = true;
        }
      }
    }
  } else {
    const sCX = Math.floor(wx / engine.chunkSize);
    const eCX = Math.floor((wx + TILE_SIZE - 1) / engine.chunkSize);
    const sCY = Math.floor(wy / engine.chunkSize);
    const eCY = Math.floor((wy + TILE_SIZE - 1) / engine.chunkSize);
    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const chunk = engine._getChunk(cx, cy);
        if (!chunk) continue;
        const lx = cx * engine.chunkSize;
        const ly = cy * engine.chunkSize;
        const ox = Math.max(wx, lx);
        const oy = Math.max(wy, ly);
        const ox2 = Math.min(wx + TILE_SIZE, lx + chunk.width);
        const oy2 = Math.min(wy + TILE_SIZE, ly + chunk.height);
        const ow = ox2 - ox;
        const oh = oy2 - oy;
        if (ow <= 0 || oh <= 0) continue;
        if (!hasActivePaintMask(engine) || doesBoxIntersectSelection(engine, ox, oy, ox2, oy2)) {
          ensureChunkBackup(engine, chunk, cx, cy, {
            x: ox - lx,
            y: oy - ly,
            w: ow,
            h: oh
          });
        }
        if (chunk.isEmpty && chunk.isEmpty[layer]) continue;
        _tileReadCtx.drawImage(chunk.canvases[layer], ox - lx, oy - ly, ow, oh, ox - wx, oy - wy, ow, oh);
        hasAnyPixels = true;
      }
    }
  }

  const len = TILE_SIZE * TILE_SIZE;
  const pixels = hasAnyPixels
    ? new Uint8ClampedArray(_tileReadCtx.getImageData(0, 0, TILE_SIZE, TILE_SIZE).data)
    : new Uint8ClampedArray(len * 4);
  const water = new Float32Array(len);
  const vx = new Float32Array(len);
  const vy = new Float32Array(len);
  const lastDist = new Float32Array(len);
  lastDist.fill(-1e9);
  const lastCover = new Float32Array(len);

  tile = { tx, ty, wx, wy, pixels, water, vx, vy, lastDist, lastCover };
  ab.tiles.set(key, tile);
  return tile;
}

function readPatchFromTiles(engine, ab, boxX, boxY, boxW, boxH) {
  const tx0 = Math.floor(boxX / TILE_SIZE);
  const tx1 = Math.floor((boxX + boxW - 1) / TILE_SIZE);
  const ty0 = Math.floor(boxY / TILE_SIZE);
  const ty1 = Math.floor((boxY + boxH - 1) / TILE_SIZE);

  const totalPx = boxW * boxH;
  _patchPixels.fill(0, 0, totalPx * 4);
  _patchWater.fill(0, 0, totalPx);
  _patchVx.fill(0, 0, totalPx);
  _patchVy.fill(0, 0, totalPx);
  _patchDist.fill(-1e9, 0, totalPx);
  _patchCover.fill(0, 0, totalPx);

  for (let tx = tx0; tx <= tx1; tx++) {
    for (let ty = ty0; ty <= ty1; ty++) {
      const tile = ensureAirTile(engine, ab, tx, ty);
      const ox = Math.max(boxX, tile.wx);
      const oy = Math.max(boxY, tile.wy);
      const ox2 = Math.min(boxX + boxW, tile.wx + TILE_SIZE);
      const oy2 = Math.min(boxY + boxH, tile.wy + TILE_SIZE);
      const ow = ox2 - ox;
      const oh = oy2 - oy;
      if (ow <= 0 || oh <= 0) continue;

      const srcX = ox - tile.wx;
      const srcY = oy - tile.wy;
      const dstX = ox - boxX;
      const dstY = oy - boxY;

      for (let row = 0; row < oh; row++) {
        const sOff = (srcY + row) * TILE_SIZE + srcX;
        const dOff = (dstY + row) * boxW + dstX;
        _patchPixels.set(tile.pixels.subarray(sOff * 4, (sOff + ow) * 4), dOff * 4);
        _patchWater.set(tile.water.subarray(sOff, sOff + ow), dOff);
        _patchVx.set(tile.vx.subarray(sOff, sOff + ow), dOff);
        _patchVy.set(tile.vy.subarray(sOff, sOff + ow), dOff);
        _patchDist.set(tile.lastDist.subarray(sOff, sOff + ow), dOff);
        _patchCover.set(tile.lastCover.subarray(sOff, sOff + ow), dOff);
      }
    }
  }
}

function writePatchToTilesAndChunks(engine, ab, boxX, boxY, boxW, boxH) {
  const tx0 = Math.floor(boxX / TILE_SIZE);
  const tx1 = Math.floor((boxX + boxW - 1) / TILE_SIZE);
  const ty0 = Math.floor(boxY / TILE_SIZE);
  const ty1 = Math.floor((boxY + boxH - 1) / TILE_SIZE);

  for (let tx = tx0; tx <= tx1; tx++) {
    for (let ty = ty0; ty <= ty1; ty++) {
      const tile = ab.tiles.get(`${tx},${ty}`);
      if (!tile) continue;
      const ox = Math.max(boxX, tile.wx);
      const oy = Math.max(boxY, tile.wy);
      const ox2 = Math.min(boxX + boxW, tile.wx + TILE_SIZE);
      const oy2 = Math.min(boxY + boxH, tile.wy + TILE_SIZE);
      const ow = ox2 - ox;
      const oh = oy2 - oy;
      if (ow <= 0 || oh <= 0) continue;

      const srcX = ox - boxX;
      const srcY = oy - boxY;
      const dstX = ox - tile.wx;
      const dstY = oy - tile.wy;

      for (let row = 0; row < oh; row++) {
        const sOff = (srcY + row) * boxW + srcX;
        const dOff = (dstY + row) * TILE_SIZE + dstX;
        tile.pixels.set(_outBufRGBA.subarray(sOff * 4, (sOff + ow) * 4), dOff * 4);
        tile.water.set(_outBufWater.subarray(sOff, sOff + ow), dOff);
        tile.vx.set(_outBufVx.subarray(sOff, sOff + ow), dOff);
        tile.vy.set(_outBufVy.subarray(sOff, sOff + ow), dOff);
        tile.lastDist.set(_outBufDist.subarray(sOff, sOff + ow), dOff);
        tile.lastCover.set(_outBufCover.subarray(sOff, sOff + ow), dOff);
      }
    }
  }

  const apron = 2;
  const innerW = boxW - apron * 2;
  const innerH = boxH - apron * 2;
  if (innerW <= 0 || innerH <= 0) return;

  const dstPixels = _outImageData.data;
  for (let y = apron; y < boxH - apron; y++) {
    const sOff = (y * boxW + apron) * 4;
    const dOff = (y * _scratchW + apron) * 4;
    dstPixels.set(_outBufRGBA.subarray(sOff, sOff + innerW * 4), dOff);
  }
  _outCtx.putImageData(_outImageData, 0, 0, apron, apron, innerW, innerH);

  const commitX = boxX + apron;
  const commitY = boxY + apron;
  const hasMask = hasActivePaintMask(engine);
  if (hasMask) {
    const hasInside = applySelectionMaskToCtx(engine, _outCtx, commitX, commitY, apron, apron, innerW, innerH, 1, 'destination-in');
    if (!hasInside) return;
  }

  const layer = engine.activeLayer;
  const layerSet = engine.layerSettings ? engine.layerSettings[layer] : null;
  const alphaLock = !!(layerSet && layerSet.alphaLock);

  const sCX = engine.isStatic ? 0 : Math.floor(commitX / engine.chunkSize);
  const eCX = engine.isStatic ? 0 : Math.floor((commitX + innerW - 1) / engine.chunkSize);
  const sCY = engine.isStatic ? 0 : Math.floor(commitY / engine.chunkSize);
  const eCY = engine.isStatic ? 0 : Math.floor((commitY + innerH - 1) / engine.chunkSize);
  const scale = engine.isStatic ? (engine.dpiScale || 1.0) : 1.0;

  for (let cx = sCX; cx <= eCX; cx++) {
    for (let cy = sCY; cy <= eCY; cy++) {
      const chunk = engine._getChunk(cx, cy);
      if (!chunk) continue;

      const lx = engine.isStatic ? -engine.staticWidth / 2 : cx * engine.chunkSize;
      const ly = engine.isStatic ? -engine.staticHeight / 2 : cy * engine.chunkSize;

      const ox = Math.max(commitX, lx);
      const oy = Math.max(commitY, ly);
      const ox2 = Math.min(commitX + innerW, lx + chunk.width);
      const oy2 = Math.min(commitY + innerH, ly + chunk.height);
      const ow = ox2 - ox;
      const oh = oy2 - oy;
      if (ow <= 0 || oh <= 0) continue;
      if (hasMask && !doesBoxIntersectSelection(engine, ox, oy, ox2, oy2)) continue;

      const srcX = ox - boxX;
      const srcY = oy - boxY;
      const dstX = ox - lx;
      const dstY = oy - ly;
      const pxX = Math.max(0, Math.floor(dstX * scale));
      const pxY = Math.max(0, Math.floor(dstY * scale));
      const pxW = Math.min(chunk.canvases[layer].width - pxX, Math.ceil((ox2 - lx) * scale) - pxX);
      const pxH = Math.min(chunk.canvases[layer].height - pxY, Math.ceil((oy2 - ly) * scale) - pxY);
      if (pxW <= 0 || pxH <= 0) continue;

      const ctx = chunk.ctxs[layer];
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, chunk.width, chunk.height);
      ctx.clip();

      if (alphaLock) {
        ctx.globalCompositeOperation = 'source-atop';
      } else {
        if (hasMask) {
          applySelectionMaskToCtx(engine, ctx, lx + pxX / scale, ly + pxY / scale, pxX, pxY, pxW, pxH, scale, 'destination-out');
        } else {
          ctx.clearRect(dstX, dstY, ow, oh);
        }
        ctx.globalCompositeOperation = 'source-over';
      }
      ctx.drawImage(_outCanvas, srcX, srcY, ow, oh, dstX, dstY, ow, oh);
      ctx.restore();

      if (chunk.isEmpty) chunk.isEmpty[layer] = false;
      const id = `${cx},${cy}`;
      const dirtyRectPx = { x: pxX, y: pxY, w: pxW, h: pxH };
      engine._markDirty(id, layer, false, false, false, false, dirtyRectPx);
      if (engine.gpuRenderer) {
        engine.gpuRenderer.markChunkLayerDirty(chunk, layer, dirtyRectPx);
      }
    }
  }
}

// ----------------------------------------------------
// ABSTRACT NAVIER-STOKES STREAMERS (NON-POPPING RING POOL)
// ----------------------------------------------------
function spawnNsStreamer(ab, x, y, dirX, dirY, radius, baseColor, opacity) {
  if (ab.streamers.length >= MAX_STREAMERS) return;

  const angle = Math.random() * Math.PI * 2;
  const r = radius * (0.12 + Math.random() * 0.62);
  const sx = x + Math.cos(angle) * r;
  const sy = y + Math.sin(angle) * r;

  // Delicate luminous watercolor tonal variation (never garish neon hue jumps)
  const hsl = rgbToHsl(baseColor.r, baseColor.g, baseColor.b);
  const sRgb = hslToRgb(
    (hsl.h + (Math.random() - 0.5) * 10 + 360) % 360,
    Math.max(4, Math.min(100, hsl.s + (Math.random() - 0.5) * 12)),
    Math.max(8, Math.min(92, hsl.l + (Math.random() - 0.5) * 14))
  );

  ab.streamers.push({
    x: sx,
    y: sy,
    vx: dirX * (0.8 + Math.random() * 1.4) + (Math.random() - 0.5) * 0.9,
    vy: dirY * (0.8 + Math.random() * 1.4) + (Math.random() - 0.5) * 0.9,
    life: 1.0,
    decay: 0.022 + Math.random() * 0.018,
    r: sRgb.r,
    g: sRgb.g,
    b: sRgb.b,
    alpha: Math.min(0.42, (0.14 + Math.random() * 0.16) * opacity),
    widthCell: Math.max(0.85, Math.min(2.8, radius * 0.048 * (0.7 + Math.random() * 0.6))),
    seed: Math.random() * 50.0,
    spin: (Math.random() > 0.5 ? 1 : -1) * (0.6 + Math.random() * 0.6)
  });
}

/**
 * Stamps a soft, watery Navier-Stokes ribbon segment straight into the wet simulation grid
 * BEFORE capillary diffusion & edge settling so tendrils melt seamlessly into the paper wash.
 */
function depositStreamerToNsGrid(
  cols, rows, gridOriginX, gridOriginY, simStep,
  x0, y0, x1, y1, r, g, b, alpha, cellRadius, hasSel = false
) {
  if (alpha <= 0.002) return;
  const invStep = 1.0 / simStep;
  const gx0 = (x0 - gridOriginX) * invStep;
  const gy0 = (y0 - gridOriginY) * invStep;
  const gx1 = (x1 - gridOriginX) * invStep;
  const gy1 = (y1 - gridOriginY) * invStep;

  const pad = Math.ceil(cellRadius + 1.5);
  const minGx = Math.max(1, Math.floor(Math.min(gx0, gx1)) - pad);
  const maxGx = Math.min(cols - 2, Math.ceil(Math.max(gx0, gx1)) + pad);
  const minGy = Math.max(1, Math.floor(Math.min(gy0, gy1)) - pad);
  const maxGy = Math.min(rows - 2, Math.ceil(Math.max(gy0, gy1)) + pad);
  if (minGx > maxGx || minGy > maxGy) return;

  const segDx = gx1 - gx0;
  const segDy = gy1 - gy0;
  const segLen2 = segDx * segDx + segDy * segDy;
  const rad2 = cellRadius * cellRadius;

  for (let gy = minGy; gy <= maxGy; gy++) {
    const row = gy * cols;
    for (let gx = minGx; gx <= maxGx; gx++) {
      let t = segLen2 > 0.0001 ? ((gx - gx0) * segDx + (gy - gy0) * segDy) / segLen2 : 0.0;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const dx = gx - (gx0 + segDx * t);
      const dy = gy - (gy0 + segDy * t);
      const d2 = dx * dx + dy * dy;
      if (d2 >= rad2) continue;

      const falloff = 1.0 - d2 / rad2;
      const w = falloff * falloff * alpha;
      if (w <= 0.002) continue;

      const idx = row + gx;
      if (hasSel && !_nsSel[idx]) continue;
      const curA = _nsA[idx];

      // Subtle watery multiply-glaze blend inside existing pigment
      let tr = r;
      let tg = g;
      let tb = b;
      if (curA > 0.04) {
        const invC = 1.0 / curA;
        const cr = _nsPR[idx] * invC;
        const cg = _nsPG[idx] * invC;
        const cb = _nsPB[idx] * invC;
        const multR = (cr * r) / 255.0;
        const multG = (cg * g) / 255.0;
        const multB = (cb * b) / 255.0;
        tr = r * 0.55 + multR * 0.45;
        tg = g * 0.55 + multG * 0.45;
        tb = b * 0.55 + multB * 0.45;
      }

      const outA = curA + w * (1.0 - curA);
      const oneMinusW = 1.0 - w;
      _nsPR[idx] = _nsPR[idx] * oneMinusW + tr * w;
      _nsPG[idx] = _nsPG[idx] * oneMinusW + tg * w;
      _nsPB[idx] = _nsPB[idx] * oneMinusW + tb * w;
      _nsA[idx] = outA > 1.0 ? 1.0 : outA;

      const addW = Math.min(1.0, _nsW[idx] + falloff * 0.35);
      if (addW > _nsW[idx]) _nsW[idx] = addW;
    }
  }
}

// ----------------------------------------------------
// BRUSH TIP PREPARATION & SETTINGS SYNC
// ----------------------------------------------------
function syncAirSettingsFromEngine(engine) {
  const b = engine && engine.brush;
  if (!b) return;
  if (b.airWetness !== undefined) airSettings.wetness = b.airWetness;
  if (b.airStreamFlow !== undefined) airSettings.streamFlow = b.airStreamFlow;
  if (b.airBloom !== undefined) airSettings.bloom = b.airBloom;
  if (b.airEdge !== undefined) airSettings.edge = b.airEdge;
  if (b.airGranulation !== undefined) airSettings.granulation = b.airGranulation;
  if (b.airBackrunEnabled !== undefined) airSettings.backrunEnabled = !!b.airBackrunEnabled;
  if (b.airBackrun !== undefined) airSettings.backrun = b.airBackrun;
  if (b.airGravityDripEnabled !== undefined) airSettings.gravityDripEnabled = !!b.airGravityDripEnabled;
  if (b.airGravityDrip !== undefined) airSettings.gravityDrip = b.airGravityDrip;
  if (b.airWaterTension !== undefined) airSettings.waterTension = b.airWaterTension;
  if (b.airTipPour !== undefined) airSettings.tipPour = b.airTipPour;
  if (b.airFollowStroke !== undefined) airSettings.followStroke = !!b.airFollowStroke;
  if (b.airTipAngle !== undefined) airSettings.tipAngle = b.airTipAngle;
  if (b.airTipHardness !== undefined) airSettings.tipHardness = b.airTipHardness;
  if (b.airPressureFlow !== undefined) airSettings.pressureFlow = b.airPressureFlow;
  if (b.airUseHeightmap !== undefined) airSettings.useHeightmap = !!b.airUseHeightmap;
  if (b.airHeightSource !== undefined) airSettings.heightSource = b.airHeightSource;
}

function prepareAirTipMaps(engine) {
  const tip = engine?.brush?.tip || null;
  const hardNorm = Math.max(0.0, Math.min(1.0, (airSettings.tipHardness ?? 55) / 100.0));
  const tipVer = tip ? (tip._tipVersion || 0) : 0;
  const key = tip ? `${tipVer}_${hardNorm.toFixed(3)}` : 'none';
  if (_preparedAirTipRef === tip && _preparedAirTipKey === key) {
    return _hasAirTip;
  }

  _preparedAirTipRef = tip;
  _preparedAirTipKey = key;
  _preparedAirTipVersionCounter++;
  _hasAirTip = false;
  if (!tip || tip.width <= 0 || tip.height <= 0) return false;

  if (!_tipWorkCanvas) {
    _tipWorkCanvas = document.createElement('canvas');
    _tipWorkCanvas.width = TIP_RES;
    _tipWorkCanvas.height = TIP_RES;
    _tipWorkCtx = _tipWorkCanvas.getContext('2d', { willReadFrequently: true });
  }
  _tipWorkCtx.clearRect(0, 0, TIP_RES, TIP_RES);
  _tipWorkCtx.drawImage(tip, 0, 0, TIP_RES, TIP_RES);
  const data = _tipWorkCtx.getImageData(0, 0, TIP_RES, TIP_RES).data;
  let anyOpaque = false;
  for (let i = 0; i < TIP_RES * TIP_RES; i++) {
    let a = data[i * 4 + 3] / 255.0;
    if (hardNorm < 0.48) {
      const exp = 1.0 + (0.5 - hardNorm) * 2.2;
      a = Math.pow(a, exp);
    } else if (hardNorm > 0.52 && a > 0.0) {
      const boost = 1.0 + (hardNorm - 0.5) * 4.0;
      a = Math.min(1.0, Math.max(0.0, (a - 0.15 * (hardNorm - 0.5)) * boost));
    }
    _airTipRaw[i] = a;
    if (a > 0.05) anyOpaque = true;
  }
  if (!anyOpaque) return false;

  // Separable 9x9 box blur -> tipBump mass map
  const rBlur = 4;
  const invSpan = 1.0 / (rBlur * 2 + 1);
  for (let y = 0; y < TIP_RES; y++) {
    const row = y * TIP_RES;
    for (let x = 0; x < TIP_RES; x++) {
      let sum = 0.0;
      for (let k = -rBlur; k <= rBlur; k++) {
        const sx = x + k < 0 ? 0 : (x + k >= TIP_RES ? TIP_RES - 1 : x + k);
        sum += _airTipRaw[row + sx];
      }
      _airTipBlurTmp[row + x] = sum * invSpan;
    }
  }
  for (let y = 0; y < TIP_RES; y++) {
    for (let x = 0; x < TIP_RES; x++) {
      let sum = 0.0;
      for (let k = -rBlur; k <= rBlur; k++) {
        const sy = y + k < 0 ? 0 : (y + k >= TIP_RES ? TIP_RES - 1 : y + k);
        sum += _airTipBlurTmp[sy * TIP_RES + x];
      }
      const val = sum * invSpan * 1.15;
      _airTipBump[y * TIP_RES + x] = val > 1.0 ? 1.0 : val;
    }
  }

  // Spatial gradient of bump mass -> normalized vector pointing into thicker paint; negate on pour!
  for (let y = 0; y < TIP_RES; y++) {
    const y0 = y > 0 ? y - 1 : 0;
    const y1 = y < TIP_RES - 1 ? y + 1 : TIP_RES - 1;
    for (let x = 0; x < TIP_RES; x++) {
      const x0 = x > 0 ? x - 1 : 0;
      const x1 = x < TIP_RES - 1 ? x + 1 : TIP_RES - 1;
      const gx = (_airTipBump[y * TIP_RES + x1] - _airTipBump[y * TIP_RES + x0]) * 2.5;
      const gy = (_airTipBump[y1 * TIP_RES + x] - _airTipBump[y0 * TIP_RES + x]) * 2.5;
      const clampedX = Math.max(-1.0, Math.min(1.0, gx));
      const clampedY = Math.max(-1.0, Math.min(1.0, gy));
      const idx = y * TIP_RES + x;
      _airTipGradX[idx] = clampedX;
      _airTipGradY[idx] = clampedY;
      const bIdx = idx * 4;
      _airTipRgbaBytes[bIdx] = clampByte(_airTipRaw[idx] * 255.0);
      _airTipRgbaBytes[bIdx + 1] = clampByte(_airTipBump[idx] * 255.0);
      _airTipRgbaBytes[bIdx + 2] = clampByte((clampedX * 0.5 + 0.5) * 255.0);
      _airTipRgbaBytes[bIdx + 3] = clampByte((clampedY * 0.5 + 0.5) * 255.0);
    }
  }

  _hasAirTip = true;
  return true;
}

function sampleCpuAirTip(u, v) {
  const tx = (u + 1.0) * 0.5 * (TIP_RES - 1);
  const ty = (v + 1.0) * 0.5 * (TIP_RES - 1);
  if (tx < 0 || tx >= TIP_RES - 1 || ty < 0 || ty >= TIP_RES - 1) return { a: 0, bump: 0, gx: 0, gy: 0 };
  const ix = tx | 0;
  const iy = ty | 0;
  const fx = tx - ix;
  const fy = ty - iy;
  const i00 = iy * TIP_RES + ix;
  const i10 = i00 + 1;
  const i01 = i00 + TIP_RES;
  const i11 = i01 + 1;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;
  return {
    a: _airTipRaw[i00] * w00 + _airTipRaw[i10] * w10 + _airTipRaw[i01] * w01 + _airTipRaw[i11] * w11,
    bump: _airTipBump[i00] * w00 + _airTipBump[i10] * w10 + _airTipBump[i01] * w01 + _airTipBump[i11] * w11,
    gx: _airTipGradX[i00] * w00 + _airTipGradX[i10] * w10 + _airTipGradX[i01] * w01 + _airTipGradX[i11] * w11,
    gy: _airTipGradY[i00] * w00 + _airTipGradY[i10] * w10 + _airTipGradY[i01] * w01 + _airTipGradY[i11] * w11
  };
}

function resolveAirFollowAngle(ab, targetX, targetY, radius, isDab = false) {
  if (!airSettings.followStroke || !ab) return null;
  if (!ab.angleTracker) {
    ab.angleTracker = new FollowStrokeAngleTracker(0);
    ab.angleTracker.resetAt(targetX, targetY, 0);
  }
  return ab.angleTracker.update(targetX, targetY, radius, isDab).angle;
}

function computeAirTipAngle(engine, dirX, dirY, pointAngle = null, followRadOverride = null) {
  const angleOffRad = ((airSettings.tipAngle || 0) * Math.PI) / 180.0;
  const baseRot = pointAngle !== null && pointAngle !== undefined ? pointAngle : (engine?.rotation || 0);
  const followRad = airSettings.followStroke
    ? (followRadOverride !== null && followRadOverride !== undefined ? followRadOverride : Math.atan2(dirY, dirX))
    : 0.0;
  const angle = followRad + angleOffRad + baseRot;
  return {
    cosR: Math.cos(-angle),
    sinR: Math.sin(-angle)
  };
}

// ----------------------------------------------------
// CORE NAVIER-STOKES WATERCOLOR SIMULATION STEP
// ----------------------------------------------------
function runAirStep(engine, ab, from, to, radius, opacity, baseColor, pressure, isSettleStep = false, pointAngle = null, isDab = false) {
  syncAirSettingsFromEngine(engine);

  const speedWater = engine?.brush?.speedWater ?? 0;
  const vFactor = ab?.vFactor || 0;
  const waterScale = Math.max(0.10, 1.0 + vFactor * (speedWater / 100.0) * 0.85);
  const wetnessRatio = Math.max(0.0, Math.min(1.0, (airSettings.wetness / 100.0) * waterScale));
  const streamRatio = Math.max(0.0, Math.min(1.0, airSettings.streamFlow / 100.0));
  const bloomRatio = Math.max(0.0, Math.min(1.0, airSettings.bloom / 100.0));
  const edgeRatio = Math.max(0.0, Math.min(1.0, airSettings.edge / 100.0));
  const granRatio = Math.max(0.0, Math.min(1.0, airSettings.granulation / 100.0));
  const backrunRatio = airSettings.backrunEnabled ? Math.max(0.0, Math.min(1.0, (airSettings.backrun ?? 55) / 100.0)) : 0.0;
  const dripRatio = airSettings.gravityDripEnabled ? Math.max(0.0, Math.min(1.0, (airSettings.gravityDrip ?? 50) / 100.0)) : 0.0;
  const tensionRatio = Math.max(0.0, Math.min(1.0, (airSettings.waterTension ?? 55) / 100.0));

  const effPressure = engine?.brush?.pressureEnabled ? pressure : 1.0;
  const pFlowInf = (airSettings.pressureFlow ?? 35) / 100.0;
  const pressFlowScale = 1.0 - pFlowInf + pFlowInf * effPressure;
  const brushFlow = engine?.brush?.flow !== undefined ? engine.brush.flow : 0.70;
  const flowFactor = Math.max(0.03, Math.min(1.0, brushFlow * pressFlowScale));
  const tipPourRatio = Math.max(0.0, Math.min(1.0, (airSettings.tipPour ?? 100) / 100.0));
  const strokeOpacity = Math.max(0.02, Math.min(1.0, (opacity || 0.55) * effPressure));

  const rawDx = to.x - from.x;
  const rawDy = to.y - from.y;
  const dist = Math.hypot(rawDx, rawDy);
  const safeDist = dist > 0.0001 ? dist : 0.001;
  const dirX = dist > 0.0001 ? rawDx / dist : (ab.prevDir ? ab.prevDir.x : 1.0);
  const dirY = dist > 0.0001 ? rawDy / dist : (ab.prevDir ? ab.prevDir.y : 0.0);
  if (!ab.prevDir) ab.prevDir = { x: dirX, y: dirY };

  const prevDistTotal = ab.totalDist;
  if (!isSettleStep) {
    ab.totalDist += dist;
  }
  ab.time += 0.065 * (dist / 14.0 + 1.0);
  const curTime = ab.time;

  // Adaptive cell size keeps giant watercolor brushes silky fast at 60fps
  const simStep = radius <= 36 ? 2 : (radius <= 92 ? 3 : 4);
  const bleedR = radius * (1.18 + bloomRatio * 0.34 + streamRatio * 0.22);
  const patchPad = Math.ceil(Math.max(18, bleedR * 0.25)) + 10 + simStep * 2;

  const dripDownPad = dripRatio > 0.01 ? Math.ceil(36 + dripRatio * (76 + radius * 0.45)) : 0;
  let minX = Math.min(from.x, to.x) - bleedR;
  let maxX = Math.max(from.x, to.x) + bleedR;
  let minY = Math.min(from.y, to.y) - bleedR;
  let maxY = Math.max(from.y, to.y) + bleedR + dripDownPad;

  // Include active Navier-Stokes streamers gently in bbox
  for (let i = 0; i < ab.streamers.length; i++) {
    const s = ab.streamers[i];
    const rMargin = s.widthCell * simStep + 10;
    if (s.x - rMargin < minX) minX = s.x - rMargin;
    if (s.x + rMargin > maxX) maxX = s.x + rMargin;
    if (s.y - rMargin < minY) minY = s.y - rMargin;
    if (s.y + rMargin > maxY) maxY = s.y + rMargin;
  }

  // Clamp patch expansion cleanly if a streamer wandered abnormally far
  const maxHalfSpan = Math.max(260, bleedR * 2.4 + Math.hypot(rawDx, rawDy));
  const midX = (from.x + to.x) * 0.5;
  const midY = (from.y + to.y) * 0.5;
  minX = Math.max(minX, midX - maxHalfSpan);
  maxX = Math.min(maxX, midX + maxHalfSpan);
  minY = Math.max(minY, midY - maxHalfSpan);
  maxY = Math.min(maxY, midY + maxHalfSpan);

  // Align Navier-Stokes grid onto world integer multiples of simStep so grid never shimmers!
  const apron = 2;
  const rawX0 = Math.floor((minX - patchPad) / simStep) * simStep;
  const rawY0 = Math.floor((minY - patchPad) / simStep) * simStep;
  const rawX1 = Math.ceil((maxX + patchPad) / simStep) * simStep;
  const rawY1 = Math.ceil((maxY + patchPad) / simStep) * simStep;

  const boxX = rawX0 - apron;
  const boxY = rawY0 - apron;
  const boxW = Math.max(16, (rawX1 - rawX0) + apron * 2);
  const boxH = Math.max(16, (rawY1 - rawY0) + apron * 2);

  const hasSel = hasActivePaintMask(engine);
  if (hasSel && !doesBoxIntersectSelection(engine, boxX, boxY, boxX + boxW, boxY + boxH)) {
    ab.prevDir = { x: dirX, y: dirY };
    return;
  }

  ensurePatchScratch(boxW, boxH);
  if (hasSel) {
    const anyInside = fillSelectionMaskForRect(engine, boxX, boxY, boxW, boxH, _patchSelMask);
    if (!anyInside) {
      ab.prevDir = { x: dirX, y: dirY };
      return;
    }
  }
  readPatchFromTiles(engine, ab, boxX, boxY, boxW, boxH);

  // Seed _outBuf with unmodified patch state outside simulated interior
  const totalPx = boxW * boxH;
  _outBufRGBA.set(_patchPixels.subarray(0, totalPx * 4));
  _outBufWater.set(_patchWater.subarray(0, totalPx));
  _outBufVx.set(_patchVx.subarray(0, totalPx));
  _outBufVy.set(_patchVy.subarray(0, totalPx));
  _outBufDist.set(_patchDist.subarray(0, totalPx));
  _outBufCover.set(_patchCover.subarray(0, totalPx));

  const cols = Math.max(5, Math.floor((rawX1 - rawX0) / simStep) + 1);
  const rows = Math.max(5, Math.floor((rawY1 - rawY0) / simStep) + 1);
  const numCells = cols * rows;
  ensureNsGrid(numCells);

  // -----------------------------------------------------------------
  // 1. SAMPLE PATCH INTO NAVIER-STOKES GRID (PREMULTIPLIED RGBA)
  // -----------------------------------------------------------------
  const curlFreq = 1.0 / Math.max(14.0, radius * 0.78);
  const fXGrid = (from.x - rawX0) / simStep;
  const fYGrid = (from.y - rawY0) / simStep;
  const segGridDist = safeDist / simStep;
  const radGrid = radius / simStep;
  const reachGrid = bleedR / simStep;
  const reachGrid2 = reachGrid * reachGrid;
  const jetScale = (0.35 + 1.35 * streamRatio) * (0.35 + 0.65 * wetnessRatio);
  const pushSpeed = Math.min(2.2, (dist / simStep) * 0.32) * jetScale;
  const curlSwirl = (0.28 + 0.95 * streamRatio) * (0.4 + 0.6 * wetnessRatio);

  const followRad = isSettleStep
    ? (ab?.angleTracker ? ab.angleTracker.angle : null)
    : resolveAirFollowAngle(ab, to.x, to.y, radius, isDab);
  const dirAngle = computeAirTipAngle(engine, dirX, dirY, pointAngle, followRad);
  const rotCos = dirAngle.cosR;
  const rotSin = dirAngle.sinR;
  const invRadWorld = 1.0 / Math.max(1.0, radius);

  for (let gy = 0; gy < rows; gy++) {
    const py = apron + gy * simStep;
    const pRow = py * boxW + apron;
    const gRow = gy * cols;
    const worldY = rawY0 + gy * simStep;
    const apy = gy - fYGrid;

    for (let gx = 0; gx < cols; gx++) {
      const pIdx = pRow + gx * simStep;
      const gIdx = gRow + gx;
      const p4 = pIdx * 4;
      const inSelCell = !hasSel || _patchSelMask[pIdx] !== 0;
      _nsSel[gIdx] = inSelCell ? 1 : 0;

      const a01 = _patchPixels[p4 + 3] / 255.0;
      _nsPR[gIdx] = _patchPixels[p4] * a01;
      _nsPG[gIdx] = _patchPixels[p4 + 1] * a01;
      _nsPB[gIdx] = _patchPixels[p4 + 2] * a01;
      _nsA[gIdx] = a01;

      let u = inSelCell ? _patchVx[pIdx] : 0;
      let v = inSelCell ? _patchVy[pIdx] : 0;
      let w = inSelCell ? _patchWater[pIdx] : 0;
      _nsDist[gIdx] = _patchDist[pIdx];
      _nsCov[gIdx] = _patchCover[pIdx];
      _nsNewCov[gIdx] = _patchCover[pIdx];

      if (!isSettleStep && inSelCell && gx > 0 && gx < cols - 1 && gy > 0 && gy < rows - 1) {
        const apx = gx - fXGrid;
        let tSeg = (apx * dirX + apy * dirY) / segGridDist;
        if (tSeg < 0) tSeg = 0;
        else if (tSeg > 1) tSeg = 1;

        const rx = gx - (fXGrid + dirX * segGridDist * tSeg);
        const ry = gy - (fYGrid + dirY * segGridDist * tSeg);
        const d2 = rx * rx + ry * ry;

        if (d2 < reachGrid2) {
          const dNorm = Math.sqrt(d2) / Math.max(0.5, radGrid);
          const worldX = rawX0 + gx * simStep;
          const curl = sampleCurl(worldX, worldY, curTime, curlFreq);
          const prox = dNorm < 1.3 ? Math.max(0.0, 1.0 - dNorm / 1.3) : 0.0;
          const lobe = Math.max(0.0, 1.0 - d2 / reachGrid2);

          if (_hasAirTip) {
            const cxRot = (worldX - (isDab ? to.x : (from.x + rawDx * tSeg)));
            const cyRot = (worldY - (isDab ? to.y : (from.y + rawDy * tSeg)));
            const txU = (cxRot * rotCos - cyRot * rotSin) * invRadWorld;
            const tyV = (cxRot * rotSin + cyRot * rotCos) * invRadWorld;
            const tipSample = sampleCpuAirTip(txU, tyV);
            const tipMask = Math.max(tipSample.a, tipSample.bump * tipPourRatio);
            if (tipMask > 0.01) {
              const pourOutX = -(tipSample.gx * rotCos + tipSample.gy * rotSin) * tipPourRatio * (0.4 + 0.6 * tipSample.bump) * 1.25;
              const pourOutY = -(-tipSample.gx * rotSin + tipSample.gy * rotCos) * tipPourRatio * (0.4 + 0.6 * tipSample.bump) * 1.25;
              u += (dirX * pushSpeed * prox * tipMask + curl.vx * curlSwirl * lobe * 0.45 * tipMask + pourOutX);
              v += (dirY * pushSpeed * prox * tipMask + curl.vy * curlSwirl * lobe * 0.45 * tipMask + pourOutY);
              const waterScale = 0.24 + 0.76 * tipPourRatio;
              const baseInjW = Math.min(0.78, Math.max(tipSample.a, tipSample.bump * tipPourRatio) * (0.24 + 0.56 * wetnessRatio) * (0.48 + 0.52 * flowFactor) * waterScale);
              const covT = Math.max(0.0, Math.min(1.0, (_nsCov[gIdx] - 0.10) / 0.55));
              const rewetRoom = 1.0 - 0.65 * (covT * covT * (3.0 - 2.0 * covT));
              const accumW = w > 0.05 ? Math.min(1.0, w + baseInjW * 0.24 * rewetRoom * wetnessRatio) : baseInjW;
              w = Math.max(w, baseInjW, accumW);
            }
          } else {
            if (prox > 0.01) {
              u += (dirX * pushSpeed * prox + curl.vx * curlSwirl * lobe * 0.45);
              v += (dirY * pushSpeed * prox + curl.vy * curlSwirl * lobe * 0.45);
            }
            const puddleProfile = dNorm < 1.05 ? Math.max(0.0, 1.0 - (dNorm / 1.05) * (dNorm / 1.05)) : 0.0;
            const baseInjW = Math.min(0.78, Math.sqrt(puddleProfile) * (0.24 + 0.56 * wetnessRatio) * (0.48 + 0.52 * flowFactor));
            const covT = Math.max(0.0, Math.min(1.0, (_nsCov[gIdx] - 0.10) / 0.55));
            const rewetRoom = 1.0 - 0.65 * (covT * covT * (3.0 - 2.0 * covT));
            const accumW = w > 0.05 ? Math.min(1.0, w + baseInjW * 0.24 * rewetRoom * wetnessRatio) : baseInjW;
            w = Math.max(w, baseInjW, accumW);
          }
        }
      }

      _nsU[gIdx] = u;
      _nsV[gIdx] = v;
      _nsW[gIdx] = w;
    }
  }

  // Enforce clean zero velocity on patch boundary perimeter
  for (let gx = 0; gx < cols; gx++) {
    _nsU[gx] = 0; _nsV[gx] = 0;
    const bIdx = (rows - 1) * cols + gx;
    _nsU[bIdx] = 0; _nsV[bIdx] = 0;
  }
  for (let gy = 0; gy < rows; gy++) {
    const lIdx = gy * cols;
    const rIdx = lIdx + cols - 1;
    _nsU[lIdx] = 0; _nsV[lIdx] = 0;
    _nsU[rIdx] = 0; _nsV[rIdx] = 0;
  }

  // -----------------------------------------------------------------
  // 2. INCOMPRESSIBLE NAVIER-STOKES: VORTICITY + PRESSURE PROJECTION
  // -----------------------------------------------------------------
  if (streamRatio > 0.02 || wetnessRatio > 0.15 || backrunRatio > 0.01 || dripRatio > 0.01) {
    // 2a. Compute vorticity omega = dv/dx - du/dy
    _nsOmega.fill(0, 0, numCells);
    for (let gy = 1; gy < rows - 1; gy++) {
      const row = gy * cols;
      for (let gx = 1; gx < cols - 1; gx++) {
        const i = row + gx;
        if (hasSel && !_nsSel[i]) continue;
        const uT = (!hasSel || _nsSel[i - cols]) ? _nsU[i - cols] : 0;
        const uB = (!hasSel || _nsSel[i + cols]) ? _nsU[i + cols] : 0;
        const vL = (!hasSel || _nsSel[i - 1]) ? _nsV[i - 1] : 0;
        const vR = (!hasSel || _nsSel[i + 1]) ? _nsV[i + 1] : 0;
        _nsOmega[i] = 0.5 * ((vR - vL) - (uB - uT));
      }
    }

    // 2b. Vorticity confinement sustains smooth swirling abstract fluid streams
    const vortConf = 0.08 + 0.48 * streamRatio;
    for (let gy = 1; gy < rows - 1; gy++) {
      const row = gy * cols;
      for (let gx = 1; gx < cols - 1; gx++) {
        const i = row + gx;
        if (hasSel && !_nsSel[i]) continue;
        const dwDx = 0.5 * (Math.abs(_nsOmega[i + 1]) - Math.abs(_nsOmega[i - 1]));
        const dwDy = 0.5 * (Math.abs(_nsOmega[i + cols]) - Math.abs(_nsOmega[i - cols]));
        const len = Math.hypot(dwDx, dwDy) + 1e-5;
        const nx = dwDx / len;
        const ny = dwDy / len;
        const wCurl = _nsOmega[i];
        _nsU[i] += ny * wCurl * vortConf;
        _nsV[i] -= nx * wCurl * vortConf;
      }
    }

    // 2c. Divergence & 5 Gauss-Seidel pressure Poisson projection (div u = 0)
    _nsP.fill(0, 0, numCells);
    for (let gy = 1; gy < rows - 1; gy++) {
      const row = gy * cols;
      for (let gx = 1; gx < cols - 1; gx++) {
        const i = row + gx;
        if (hasSel && !_nsSel[i]) continue;
        const uL = (!hasSel || _nsSel[i - 1]) ? _nsU[i - 1] : 0;
        const uR = (!hasSel || _nsSel[i + 1]) ? _nsU[i + 1] : 0;
        const vT = (!hasSel || _nsSel[i - cols]) ? _nsV[i - cols] : 0;
        const vB = (!hasSel || _nsSel[i + cols]) ? _nsV[i + cols] : 0;
        _nsDiv[i] = -0.5 * ((uR - uL) + (vB - vT));
      }
    }
    for (let iter = 0; iter < 5; iter++) {
      for (let gy = 1; gy < rows - 1; gy++) {
        const row = gy * cols;
        for (let gx = 1; gx < cols - 1; gx++) {
          const i = row + gx;
          if (hasSel && !_nsSel[i]) continue;
          const pC = _nsP[i];
          const pL = (!hasSel || _nsSel[i - 1]) ? _nsP[i - 1] : pC;
          const pR = (!hasSel || _nsSel[i + 1]) ? _nsP[i + 1] : pC;
          const pT = (!hasSel || _nsSel[i - cols]) ? _nsP[i - cols] : pC;
          const pB = (!hasSel || _nsSel[i + cols]) ? _nsP[i + cols] : pC;
          _nsP[i] = (_nsDiv[i] + pL + pR + pT + pB) * 0.25;
        }
      }
    }

    const maxVel = 2.2;
    for (let gy = 1; gy < rows - 1; gy++) {
      const row = gy * cols;
      for (let gx = 1; gx < cols - 1; gx++) {
        const i = row + gx;
        if (hasSel && !_nsSel[i]) {
          _nsU[i] = 0;
          _nsV[i] = 0;
          continue;
        }
        const pC = _nsP[i];
        const pL = (!hasSel || _nsSel[i - 1]) ? _nsP[i - 1] : pC;
        const pR = (!hasSel || _nsSel[i + 1]) ? _nsP[i + 1] : pC;
        const pT = (!hasSel || _nsSel[i - cols]) ? _nsP[i - cols] : pC;
        const pB = (!hasSel || _nsSel[i + cols]) ? _nsP[i + cols] : pC;
        let u = _nsU[i] - 0.5 * (pR - pL);
        let v = _nsV[i] - 0.5 * (pB - pT);
        const spd = Math.hypot(u, v);
        if (spd > maxVel) {
          const inv = maxVel / spd;
          u *= inv;
          v *= inv;
        }
        _nsU[i] = u;
        _nsV[i] = v;
      }
    }
  }

  // -----------------------------------------------------------------
  // 3. ADVANCE NON-POPPING STREAMERS INSIDE LIVE N-S FIELD
  // -----------------------------------------------------------------
  if (!isSettleStep && streamRatio > 0.05 && wetnessRatio > 0.08 && dist > 0.6) {
    const spawnWant = streamRatio > 0.45 ? Math.min(2, Math.round(streamRatio * 2.1)) : (Math.random() < streamRatio * 1.8 ? 1 : 0);
    for (let k = 0; k < spawnWant; k++) {
      spawnNsStreamer(ab, to.x, to.y, dirX, dirY, radius, baseColor, strokeOpacity);
    }
  }

  const maxGxC = cols - 1.001;
  const maxGyC = rows - 1.001;
  const invStep = 1.0 / simStep;
  for (let i = ab.streamers.length - 1; i >= 0; i--) {
    const s = ab.streamers[i];
    if (s.life <= 0.01) {
      ab.streamers.splice(i, 1);
      continue;
    }

    const oldX = s.x;
    const oldY = s.y;

    // Sample incompressible Navier-Stokes velocity bilinearly if inside patch
    const gsx = (s.x - rawX0) * invStep;
    const gsy = (s.y - rawY0) * invStep;
    let nsVx = 0;
    let nsVy = 0;
    if (gsx >= 0 && gsx < maxGxC && gsy >= 0 && gsy < maxGyC) {
      const ix = gsx | 0;
      const iy = gsy | 0;
      const fx = gsx - ix;
      const fy = gsy - iy;
      const c00 = iy * cols + ix;
      const c10 = c00 + 1;
      const c01 = c00 + cols;
      const c11 = c01 + 1;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;
      nsVx = (_nsU[c00] * w00 + _nsU[c10] * w10 + _nsU[c01] * w01 + _nsU[c11] * w11) * simStep;
      nsVy = (_nsV[c00] * w00 + _nsV[c10] * w10 + _nsV[c01] * w01 + _nsV[c11] * w11) * simStep;
    }

    const curlS = sampleCurl(s.x + s.seed, s.y - s.seed, curTime * 1.1, curlFreq * 0.9);
    const curlBoost = (0.35 + streamRatio * 1.15) * s.spin;
    s.vx = s.vx * 0.84 + (nsVx * 0.72 + curlS.vx * curlBoost * 0.32) * 0.42;
    s.vy = s.vy * 0.84 + (nsVy * 0.72 + curlS.vy * curlBoost * 0.32) * 0.42;

    const sp = Math.hypot(s.vx, s.vy);
    const maxS = Math.max(2.2, radius * 0.14);
    if (sp > maxS) {
      const inv = maxS / sp;
      s.vx *= inv;
      s.vy *= inv;
    }

    s.x += s.vx;
    s.y += s.vy;
    s.life -= isSettleStep ? Math.max(0.16, s.decay * 3.5) : s.decay;

    const env = Math.sin(Math.max(0, Math.min(1, s.life)) * Math.PI);
    const fade = Math.pow(env, 1.25);
    const segAlpha = s.alpha * fade * (0.25 + 0.75 * streamRatio) * (0.35 + 0.65 * wetnessRatio);
    if (segAlpha > 0.004) {
      depositStreamerToNsGrid(
        cols, rows, rawX0, rawY0, simStep,
        oldX, oldY, s.x, s.y,
        s.r, s.g, s.b, segAlpha,
        s.widthCell * (0.75 + 0.55 * fade),
        hasSel
      );
    }

    if (s.life <= 0.01) {
      ab.streamers.splice(i, 1);
    }
  }

  // -----------------------------------------------------------------
  // 4. SEMI-LAGRANGIAN WET ADVECTION & CAPILLARY BLOOM DIFFUSION
  // -----------------------------------------------------------------
  _nsU0.set(_nsU.subarray(0, numCells));
  _nsV0.set(_nsV.subarray(0, numCells));
  _nsW0.set(_nsW.subarray(0, numCells));
  _nsPR0.set(_nsPR.subarray(0, numCells));
  _nsPG0.set(_nsPG.subarray(0, numCells));
  _nsPB0.set(_nsPB.subarray(0, numCells));
  _nsA0.set(_nsA.subarray(0, numCells));

  const velDamp = Math.min(0.97, 0.72 + 0.22 * wetnessRatio);
  const advStep = (0.30 + 0.75 * streamRatio) * (0.25 + 0.75 * wetnessRatio);
  const diffBase = (0.04 + 0.28 * bloomRatio) * (0.25 + 0.75 * wetnessRatio);

  for (let gy = 1; gy < rows - 1; gy++) {
    const row = gy * cols;
    const worldY = rawY0 + gy * simStep;
    for (let gx = 1; gx < cols - 1; gx++) {
      const i = row + gx;
      if (hasSel && !_nsSel[i]) {
        _nsU[i] = 0;
        _nsV[i] = 0;
        continue;
      }
      const u = _nsU0[i];
      const v = _nsV0[i];
      const wHere = _nsW0[i];

      // Advect velocity smoothly
      let bxV = gx - u * 0.65;
      let byV = gy - v * 0.65;
      if (bxV < 0) bxV = 0; else if (bxV > maxGxC) bxV = maxGxC;
      if (byV < 0) byV = 0; else if (byV > maxGyC) byV = maxGyC;
      const vx0 = bxV | 0;
      const vy0 = byV | 0;
      const fvx = bxV - vx0;
      const fvy = byV - vy0;
      const vi00 = vy0 * cols + vx0;
      const vw00 = (1 - fvx) * (1 - fvy);
      const vw10 = fvx * (1 - fvy);
      const vw01 = (1 - fvx) * fvy;
      const vw11 = fvx * fvy;

      _nsU[i] = (_nsU0[vi00] * vw00 + _nsU0[vi00 + 1] * vw10 + _nsU0[vi00 + cols] * vw01 + _nsU0[vi00 + cols + 1] * vw11) * velDamp;
      _nsV[i] = (_nsV0[vi00] * vw00 + _nsV0[vi00 + 1] * vw10 + _nsV0[vi00 + cols] * vw01 + _nsV0[vi00 + cols + 1] * vw11) * velDamp;

      // Neighbor wetness (lets water wick capillary-style into dry paper around wet edge, clamped at selection boundary)
      const inL = !hasSel || _nsSel[i - 1] !== 0;
      const inR = !hasSel || _nsSel[i + 1] !== 0;
      const inT = !hasSel || _nsSel[i - cols] !== 0;
      const inB = !hasSel || _nsSel[i + cols] !== 0;
      const wL = inL ? _nsW0[i - 1] : 0;
      const wR = inR ? _nsW0[i + 1] : 0;
      const wT = inT ? _nsW0[i - cols] : 0;
      const wB = inB ? _nsW0[i + cols] : 0;
      let maxNbW = Math.max(wHere, wL, wR, wT, wB);
      if (dripRatio > 0.01) {
        const l3Gx = Math.max(0, gx - Math.max(1, Math.round(3.0 / simStep)));
        const r3Gx = Math.min(cols - 1, gx + Math.max(1, Math.round(3.0 / simStep)));
        const wL3 = (!hasSel || _nsSel[row + l3Gx]) ? _nsW0[row + l3Gx] : 0;
        const wR3 = (!hasSel || _nsSel[row + r3Gx]) ? _nsW0[row + r3Gx] : 0;
        if (wL3 > maxNbW) maxNbW = wL3;
        if (wR3 > maxNbW) maxNbW = wR3;
      }
      if (maxNbW <= 0.008) continue;

      const wetMobility = Math.min(0.85, Math.max(0.0, (maxNbW - 0.008) * 2.4));

      // Semi-Lagrangian backtrace of premultiplied pigment + water (never pull from outside selection)
      let sx = gx - u * advStep * wetMobility;
      let sy = gy - v * advStep * wetMobility;
      if (sx < 0) sx = 0; else if (sx > maxGxC) sx = maxGxC;
      if (sy < 0) sy = 0; else if (sy > maxGyC) sy = maxGyC;
      const ix = sx | 0;
      const iy = sy | 0;
      const fx = sx - ix;
      const fy = sy - iy;
      const i00 = iy * cols + ix;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const k00 = (!hasSel || _nsSel[i00]) ? i00 : i;
      const k10 = (!hasSel || _nsSel[i00 + 1]) ? (i00 + 1) : i;
      const k01 = (!hasSel || _nsSel[i00 + cols]) ? (i00 + cols) : i;
      const k11 = (!hasSel || _nsSel[i00 + cols + 1]) ? (i00 + cols + 1) : i;

      const advPR = _nsPR0[k00] * w00 + _nsPR0[k10] * w10 + _nsPR0[k01] * w01 + _nsPR0[k11] * w11;
      const advPG = _nsPG0[k00] * w00 + _nsPG0[k10] * w10 + _nsPG0[k01] * w01 + _nsPG0[k11] * w11;
      const advPB = _nsPB0[k00] * w00 + _nsPB0[k10] * w10 + _nsPB0[k01] * w01 + _nsPB0[k11] * w11;
      const advA = _nsA0[k00] * w00 + _nsA0[k10] * w10 + _nsA0[k01] * w01 + _nsA0[k11] * w11;
      const advW = _nsW0[k00] * w00 + _nsW0[k10] * w10 + _nsW0[k01] * w01 + _nsW0[k11] * w11;

      const worldX = rawX0 + gx * simStep;
      const tooth = samplePaperTooth(worldX, worldY);

      // Evaluate discrete smooth paper/layer drip channels & flanking paper resistance
      let chWallMask = 0.0;
      let chSlopeX = 0.0;
      let chThresh = 0.5;
      let chSiteRun = 0.5;
      let nearChanX = worldX;
      let nearChanThresh = 1.0;
      let nearChanDist = 999.0;
      let nearChanHalfW = 2.4;
      let nearChanSiteRun = 0.5;
      let nearChanSlopeX = 0.0;
      let effChannelMask = 0.0;
      let isBeadZone = 0.0;
      let teardropZone = 0.0;
      let slowOrStopped = 0.0;
      let paperResist = 0.22;
      let inDripLine = 0.0;
      let dryFlankBarrier = 0.0;
      let nearChanW = 0.0;
      let nearChanVelY = 0.0;
      let nearChanDnW = 0.0;
      let nearChanDnVY = 0.0;
      let nearChanUp3W = 0.0;
      let nearChanUp3VelY = 0.0;
      let nearChanUp6W = 0.0;
      let nearChanBroken = 0.0;
      let nearChanDomeW = 0.0;
      let distFromBottom = 20.0;
      let teardropEffHalfW = 2.4;
      let ncI = i;
      let ncGx = gx;

      const dn1I = i + cols;
      const dn2I = Math.min(rows - 1, gy + 2) * cols + gx;
      const wDn = (!hasSel || _nsSel[dn1I]) ? _nsW0[dn1I] : 0;
      const wDn2 = (!hasSel || _nsSel[dn2I]) ? _nsW0[dn2I] : 0;
      const covHere = _nsCov ? _nsCov[i] : 0.0;
      const inWashFootprint = Math.max(0.0, Math.min(1.0, (covHere - 0.012) / 0.058));
      const outsideWash = 1.0 - inWashFootprint;
      const dryBelow = Math.max(0.0, Math.min(1.0, (0.14 - Math.min(wDn, wDn2)) / 0.11));

      if (dripRatio > 0.01) {
        let bestScore = 999.0;
        const resistBias = (tooth - 0.5) * 0.08;
        const gRelief = (0.5 - dripRatio) * 0.14;
        const tensionCurve = tensionRatio * tensionRatio * 0.45 + tensionRatio * 0.55;
        const tensionBase = 0.20 + 0.98 * tensionCurve;

        const cid1 = Math.floor(worldX / 72.0);
        for (let k = -1; k <= 1; k++) {
          const id = cid1 + k;
          const h1 = Math.abs(Math.sin(id * 127.1 + 311.7) * 43758.5453) % 1;
          const h2 = Math.abs(Math.sin(id * 269.5 + 183.3) * 43758.5453) % 1;
          const h3 = Math.abs(Math.sin(id * 419.3 + 91.1) * 43758.5453) % 1;
          const h4 = Math.abs(Math.sin(id * 311.9 + 57.7) * 43758.5453) % 1;
          const hp1 = Math.abs(Math.sin(id * 73.1 + 19.3) * 43758.5453) % 1;
          const hp2 = Math.abs(Math.sin(id * 191.3 + 83.7) * 43758.5453) % 1;
          const y1 = worldY * 0.0085 + hp1 * 6.28318;
          const y2 = worldY * 0.023 + hp2 * 6.28318;
          const y3 = worldY * 0.049 + hp1 * 6.28318 * 0.7;
          const cx = (id + 0.5 + (h1 - 0.5) * 0.62) * 72.0 + Math.sin(y1) * 3.6 + Math.sin(y2) * 1.7 + Math.sin(y3) * 0.65;
          const sl = Math.cos(y1) * (3.6 * 0.0085) + Math.cos(y2) * (1.7 * 0.023) + Math.cos(y3) * (0.65 * 0.049);
          const halfW = (1.75 + 1.20 * h2) * (0.86 + 0.22 * dripRatio) + Math.sin(worldY * 0.037 + hp2 * 6.28318) * 0.22;
          const chanVar = -0.06 + 0.20 * h3;
          const thresh = Math.max(0.14, Math.min(1.42, tensionBase + chanVar + gRelief + resistBias));
          const siteRun = 0.30 + 0.70 * h4;
          const dPx = Math.abs(worldX - cx);
          const e0 = halfW + 1.20;
          const e1 = Math.max(0.25, halfW - 1.05);
          const wt = Math.max(0.0, Math.min(1.0, (e0 - dPx) / Math.max(0.05, e0 - e1)));
          const wm = wt * wt * (3.0 - 2.0 * wt);
          if (wm > chWallMask) {
            chWallMask = wm; chSlopeX = sl; chThresh = thresh; chSiteRun = siteRun;
          }
          if (dPx < 28.0) {
            const sc = thresh + dPx * 0.006;
            if (sc < bestScore) {
              bestScore = sc; nearChanX = cx; nearChanThresh = thresh; nearChanDist = dPx;
              nearChanHalfW = halfW; nearChanSiteRun = siteRun; nearChanSlopeX = sl;
            }
          }
        }

        const cid2 = Math.floor((worldX + 11.7) / 42.0);
        for (let k = -1; k <= 1; k++) {
          const id = cid2 + k;
          const h1 = Math.abs(Math.sin(id * 203.9 + 71.7) * 43758.5453) % 1;
          const h2 = Math.abs(Math.sin(id * 317.5 + 19.3) * 43758.5453) % 1;
          const h3 = Math.abs(Math.sin(id * 419.2 + 123.4) * 43758.5453) % 1;
          const h4 = Math.abs(Math.sin(id * 509.3 + 41.1) * 43758.5453) % 1;
          const hp1 = Math.abs(Math.sin(id * 251.1 + 41.3) * 43758.5453) % 1;
          const hp2 = Math.abs(Math.sin(id * 389.7 + 99.1) * 43758.5453) % 1;
          const y1 = worldY * 0.010 + hp1 * 6.28318;
          const y2 = worldY * 0.027 + hp2 * 6.28318;
          const y3 = worldY * 0.055 + hp2 * 6.28318 * 0.6;
          const cx = (id + 0.5 + (h1 - 0.5) * 0.60) * 42.0 - 11.7 + Math.sin(y1) * 2.8 + Math.sin(y2) * 1.3 + Math.sin(y3) * 0.55;
          const sl = Math.cos(y1) * (2.8 * 0.010) + Math.cos(y2) * (1.3 * 0.027) + Math.cos(y3) * (0.55 * 0.055);
          const halfW = (1.35 + 0.90 * h2) * (0.86 + 0.18 * dripRatio) + Math.sin(worldY * 0.043 + hp1 * 6.28318) * 0.18;
          const chanVar2 = -0.04 + 0.16 * h3;
          const thresh = Math.max(0.22, Math.min(1.52, tensionBase + 0.14 + chanVar2 + gRelief + resistBias));
          const siteRun = 0.20 + 0.68 * h4;
          const dPx = Math.abs(worldX - cx);
          const e0 = halfW + 1.10;
          const e1 = Math.max(0.25, halfW - 1.00);
          const wt = Math.max(0.0, Math.min(1.0, (e0 - dPx) / Math.max(0.05, e0 - e1)));
          const wm = wt * wt * (3.0 - 2.0 * wt);
          if (wm > chWallMask) {
            chWallMask = wm; chSlopeX = sl; chThresh = thresh; chSiteRun = siteRun;
          }
          if (dPx < 28.0) {
            const sc = thresh + dPx * 0.006;
            if (sc < bestScore) {
              bestScore = sc; nearChanX = cx; nearChanThresh = thresh; nearChanDist = dPx;
              nearChanHalfW = halfW; nearChanSiteRun = siteRun; nearChanSlopeX = sl;
            }
          }
        }

        effChannelMask = chWallMask;
        teardropEffHalfW = nearChanHalfW;
        const chanTooth = samplePaperTooth(nearChanX, worldY);
        paperResist = Math.max(0.20, Math.min(0.54,
          0.24 + (1.0 - dripRatio) * 0.12 + (1.0 - nearChanSiteRun) * 0.10 + (chanTooth - 0.5) * 0.04
        ));

        if (nearChanDist < 28.0) {
          ncGx = Math.max(0, Math.min(cols - 1, Math.round(gx + (nearChanX - worldX) / simStep)));
          const ncDnGy = Math.min(rows - 1, gy + Math.max(1, Math.round(3.0 / simStep)));
          const ncUp3Gy = Math.max(0, gy - Math.max(1, Math.round(3.0 / simStep)));
          const ncUp6Gy = Math.max(0, gy - Math.max(2, Math.round(6.0 / simStep)));
          const ncUp14Gy = Math.max(0, gy - Math.max(3, Math.round(14.0 / simStep)));
          const ncUp24Gy = Math.max(0, gy - Math.max(4, Math.round(24.0 / simStep)));
          ncI = gy * cols + ncGx;
          const ncDnI = ncDnGy * cols + Math.max(0, Math.min(cols - 1, Math.round(ncGx + nearChanSlopeX * 3.0 / simStep)));
          const ncUp3I = ncUp3Gy * cols + Math.max(0, Math.min(cols - 1, Math.round(ncGx - nearChanSlopeX * 3.0 / simStep)));
          const ncUp6I = ncUp6Gy * cols + Math.max(0, Math.min(cols - 1, Math.round(ncGx - nearChanSlopeX * 6.0 / simStep)));
          const ncUp14I = ncUp14Gy * cols + Math.max(0, Math.min(cols - 1, Math.round(ncGx - nearChanSlopeX * 14.0 / simStep)));
          const ncUp24I = ncUp24Gy * cols + Math.max(0, Math.min(cols - 1, Math.round(ncGx - nearChanSlopeX * 24.0 / simStep)));

          nearChanW = (!hasSel || _nsSel[ncI]) ? _nsW0[ncI] : 0;
          nearChanVelY = (!hasSel || _nsSel[ncI]) ? Math.max(0, _nsV0[ncI]) : 0;
          nearChanDnW = (!hasSel || _nsSel[ncDnI]) ? _nsW0[ncDnI] : 0;
          nearChanDnVY = (!hasSel || _nsSel[ncDnI]) ? Math.max(0, _nsV0[ncDnI]) : 0;
          nearChanUp3W = (!hasSel || _nsSel[ncUp3I]) ? _nsW0[ncUp3I] : 0;
          nearChanUp3VelY = (!hasSel || _nsSel[ncUp3I]) ? Math.max(0, _nsV0[ncUp3I]) : 0;
          nearChanUp6W = (!hasSel || _nsSel[ncUp6I]) ? _nsW0[ncUp6I] : 0;
          const nearChanUp14W = (!hasSel || _nsSel[ncUp14I]) ? _nsW0[ncUp14I] : 0;
          const nearChanUp24W = (!hasSel || _nsSel[ncUp24I]) ? _nsW0[ncUp24I] : 0;
          const ncOff4 = Math.max(1, Math.round(4.0 / simStep));
          const ncL4I = gy * cols + Math.max(0, ncGx - ncOff4);
          const ncR4I = gy * cols + Math.min(cols - 1, ncGx + ncOff4);
          const ncL4W = (!hasSel || _nsSel[ncL4I]) ? _nsW0[ncL4I] : nearChanW;
          const ncR4W = (!hasSel || _nsSel[ncR4I]) ? _nsW0[ncR4I] : nearChanW;
          nearChanDomeW = (nearChanW + ncL4W + ncR4W) / 3.0;

          const ssCol = (val) => {
            const t = Math.max(0.0, Math.min(1.0, (val - 0.18) / 0.64));
            return t * t * (3.0 - 2.0 * t);
          };
          const chanColDepth = 0.25 * (ssCol(nearChanUp3W) + ssCol(nearChanUp6W) + ssCol(nearChanUp14W) + ssCol(nearChanUp24W));
          const chanPoolW = nearChanW * (1.0 - 0.40 * tensionRatio) + Math.min(nearChanW, nearChanDomeW + 0.05) * (0.40 * tensionRatio);
          const cpTail = Math.max(0.0, Math.min(1.0, (chanPoolW - 0.84) / 0.16));
          const nearChanHead = chanPoolW * 0.72 + chanColDepth * 0.40 + (cpTail * cpTail * (3.0 - 2.0 * cpTail)) * 0.16;

          const snapH = 0.055 - 0.040 * tensionRatio;
          const bmT = Math.max(0.0, Math.min(1.0, (nearChanHead - (nearChanThresh - snapH)) / (snapH * 2.3)));
          const breachMouth = bmT * bmT * (3.0 - 2.0 * bmT);
          const dnVelGate = Math.max(0.0, Math.min(1.0, (nearChanDnVY - 0.32) / 0.38)) * Math.max(0.0, Math.min(1.0, (nearChanDnW - 0.06) / 0.10));
          nearChanBroken = Math.min(1.0, Math.max(
            breachMouth * 0.90,
            Math.max(0.0, Math.min(1.0, (nearChanDnW - 0.08) / 0.12)),
            dnVelGate
          ));

          let wetBelow = 0.0;
          if (Math.max(nearChanW, nearChanUp3W) > 0.04 && outsideWash > 0.06) {
            const maxStep = Math.max(1, Math.round(14.0 / simStep));
            for (let dgy = 1; dgy <= maxStep; dgy++) {
              const ty = Math.min(rows - 1, gy + dgy);
              const tx = Math.max(0, Math.min(cols - 1, Math.round(ncGx + nearChanSlopeX * dgy)));
              const ti = ty * cols + tx;
              const dw = (!hasSel || _nsSel[ti]) ? _nsW0[ti] : 0;
              const sw = Math.max(0.0, Math.min(1.0, (dw - 0.04) / 0.12));
              wetBelow += (sw * sw * (3.0 - 2.0 * sw)) * simStep;
            }
          } else {
            wetBelow = 14.0;
          }
          const hereSw = Math.max(0.0, Math.min(1.0, (nearChanW - 0.04) / 0.12));
          distFromBottom = wetBelow + (hereSw * hereSw * (3.0 - 2.0 * hereSw)) * 0.5 * simStep;

          const chanSupply = Math.max(nearChanW, nearChanUp3W, nearChanUp6W * 0.96);
          const chanHeadV = Math.max(nearChanVelY, nearChanUp3VelY);
          const chanDrive = chanSupply + Math.min(0.12, Math.max(0.0, chanHeadV * 0.09)) + dripRatio * 0.06;
          const ssFront1 = Math.max(0.0, Math.min(1.0, (Math.max(nearChanW, nearChanUp3W) - 0.05) / 0.11));
          const frontPresence = ssFront1 * ssFront1 * (3.0 - 2.0 * ssFront1);
          const tdS = Math.max(0.0, Math.min(1.0, (14.5 - distFromBottom) / 12.5));
          teardropZone = Math.min(1.0, outsideWash * frontPresence * (tdS * tdS * (3.0 - 2.0 * tdS)));

          const slT0 = Math.max(0.0, Math.min(1.0, (paperResist + 0.20 - chanDrive) / 0.22));
          const slT1 = Math.max(0.0, Math.min(1.0, (chanDrive - (paperResist - 0.12)) / 0.14));
          const slowingAtTip = (slT0 * slT0 * (3.0 - 2.0 * slT0)) * (slT1 * slT1 * (3.0 - 2.0 * slT1));
          const stT0 = Math.max(0.0, Math.min(1.0, (0.58 - chanHeadV) / 0.50));
          const stalledFront = (stT0 * stT0 * (3.0 - 2.0 * stT0)) * frontPresence;
          slowOrStopped = Math.min(1.0, Math.max(slowingAtTip, 0.65 * stalledFront));
          isBeadZone = Math.min(1.0, teardropZone * (0.42 + 0.58 * slowOrStopped));

          const rStem = nearChanHalfW;
          const rBulb = rStem * (1.16 + 0.46 * slowOrStopped);
          let capHalfW = rBulb;
          if (distFromBottom < rBulb) {
            const dyCirc = Math.max(0.0, rBulb - (distFromBottom + 0.22));
            capHalfW = Math.sqrt(Math.max(0.16, rBulb * rBulb - dyCirc * dyCirc));
          } else {
            const nt = Math.max(0.0, Math.min(1.0, (distFromBottom - rBulb) / Math.max(0.5, 13.5 - rBulb)));
            const nts = nt * nt * (3.0 - 2.0 * nt);
            capHalfW = rBulb * (1.0 - nts) + rStem * nts;
          }
          const wpBlend = outsideWash * frontPresence;
          teardropEffHalfW = rStem * (1.0 - wpBlend) + capHalfW * wpBlend;
          const b0 = teardropEffHalfW + 0.85;
          const b1 = Math.max(0.15, teardropEffHalfW - 0.65);
          const bt = Math.max(0.0, Math.min(1.0, (b0 - nearChanDist) / Math.max(0.05, b0 - b1)));
          const beadMask = bt * bt * (3.0 - 2.0 * bt);
          const headBlend = (tdS * tdS * (3.0 - 2.0 * tdS)) * wpBlend;
          if (headBlend > 0.02) {
            effChannelMask = chWallMask * (1.0 - headBlend) + beadMask * headBlend;
            if (effChannelMask > chWallMask) {
              chSlopeX = nearChanSlopeX;
              chSiteRun = nearChanSiteRun;
              chThresh = nearChanThresh;
            }
          }
        }

        const vLy = inL ? Math.max(0.0, _nsV0[i - 1]) : 0.0;
        const vRy = inR ? Math.max(0.0, _nsV0[i + 1]) : 0.0;
        const vTy = inT ? Math.max(0.0, _nsV0[i - cols]) : 0.0;
        const runningDripCol = Math.max(
          Math.max(0.0, Math.min(1.0, (Math.max(v, vTy, nearChanVelY) - 0.22) / 0.32)) * Math.max(0.0, Math.min(1.0, (Math.max(wHere, wT, nearChanW) - 0.04) / 0.10)),
          teardropZone * 0.90
        );
        if (effChannelMask > 0.02 && outsideWash > 0.15 && runningDripCol > 0.05) {
          inDripLine = effChannelMask * outsideWash * runningDripCol;
          _nsU[i] = _nsU[i] * (1.0 - 0.88 * inDripLine) + Math.max(_nsV[i], 0.0) * chSlopeX * (0.88 * inDripLine);
        }

        const adjFast = Math.max(
          Math.max(0.0, Math.min(1.0, (vLy - 0.24) / 0.30)) * Math.max(0.0, Math.min(1.0, (wL - 0.04) / 0.10)),
          Math.max(0.0, Math.min(1.0, (vRy - 0.24) / 0.30)) * Math.max(0.0, Math.min(1.0, (wR - 0.04) / 0.10))
        );
        const flankOuterR = teardropEffHalfW + 6.5;
        const flankInnerR = teardropEffHalfW + 0.65;
        const flankZone = Math.max(0.0, Math.min(1.0, (0.16 - effChannelMask) / 0.15)) * Math.max(0.0, Math.min(1.0, (flankOuterR - nearChanDist) / Math.max(0.5, flankOuterR - flankInnerR)));
        const dryMargin = Math.max(0.0, Math.min(1.0, (0.16 - wHere) / 0.12)) * outsideWash;
        const tipPerimeterLock = Math.max(nearChanBroken, adjFast, teardropZone * Math.max(0.0, Math.min(1.0, (0.14 - effChannelMask) / 0.13)));
        dryFlankBarrier = Math.min(1.0, flankZone * tipPerimeterLock * dryMargin);
        if (dryFlankBarrier > 0.05) {
          _nsU[i] *= (1.0 - dryFlankBarrier);
        }
      }
      const dripWallSuppress = Math.min(0.98, Math.max(inDripLine * 0.86, dryFlankBarrier * 0.98, teardropZone * 0.84));
      const allowHorizWick = 1.0 - dripWallSuppress;

      const grainDiff = 1.0 - granRatio * 0.35 * (1.0 - tooth);
      const diffRate = Math.min(0.42, diffBase * wetMobility * grainDiff) * allowHorizWick;

      // 4-neighbor capillary bleed (left/right paper wall resistance blocks sideways bleed on running drips)
      const wSideScale = allowHorizWick > 0.12 ? allowHorizWick : 0.0;
      const nbW_wt = wSideScale * 2.0 + 2.0;
      const nbPR = ((inL ? _nsPR0[i - 1] : _nsPR0[i]) * wSideScale + (inR ? _nsPR0[i + 1] : _nsPR0[i]) * wSideScale + (inT ? _nsPR0[i - cols] : _nsPR0[i]) + (inB ? _nsPR0[i + cols] : _nsPR0[i])) / nbW_wt;
      const nbPG = ((inL ? _nsPG0[i - 1] : _nsPG0[i]) * wSideScale + (inR ? _nsPG0[i + 1] : _nsPG0[i]) * wSideScale + (inT ? _nsPG0[i - cols] : _nsPG0[i]) + (inB ? _nsPG0[i + cols] : _nsPG0[i])) / nbW_wt;
      const nbPB = ((inL ? _nsPB0[i - 1] : _nsPB0[i]) * wSideScale + (inR ? _nsPB0[i + 1] : _nsPB0[i]) * wSideScale + (inT ? _nsPB0[i - cols] : _nsPB0[i]) + (inB ? _nsPB0[i + cols] : _nsPB0[i])) / nbW_wt;
      const nbA = ((inL ? _nsA0[i - 1] : _nsA0[i]) * wSideScale + (inR ? _nsA0[i + 1] : _nsA0[i]) * wSideScale + (inT ? _nsA0[i - cols] : _nsA0[i]) + (inB ? _nsA0[i + cols] : _nsA0[i])) / nbW_wt;
      const nbW = ((inL ? wL : wHere) * wSideScale + (inR ? wR : wHere) * wSideScale + (inT ? wT : wHere) + (inB ? wB : wHere)) / nbW_wt;

      const advBlend = Math.min(0.45, streamRatio * 0.35 * wetMobility) * (1.0 - dryFlankBarrier * 0.96);
      const physMix = (engine.physicalColorMix !== false);
      let outPR = _nsPR0[i];
      let outPG = _nsPG0[i];
      let outPB = _nsPB0[i];
      let outA = _nsA0[i];
      if (advA > 0.004 && advBlend > 0.002) {
        if (physMix) {
          mixPremul01Ryb(
            _nsPR0[i] / 255.0, _nsPG0[i] / 255.0, _nsPB0[i] / 255.0, _nsA0[i],
            advPR / 255.0, advPG / 255.0, advPB / 255.0, advA,
            advBlend, _airMixTmp
          );
          outPR = _airMixTmp[0] * 255.0;
          outPG = _airMixTmp[1] * 255.0;
          outPB = _airMixTmp[2] * 255.0;
          outA = _airMixTmp[3];
        } else {
          outPR = _nsPR0[i] * (1.0 - advBlend) + advPR * advBlend;
          outPG = _nsPG0[i] * (1.0 - advBlend) + advPG * advBlend;
          outPB = _nsPB0[i] * (1.0 - advBlend) + advPB * advBlend;
          outA = _nsA0[i] * (1.0 - advBlend) + advA * advBlend;
        }
        if (_nsA0[i] > 0.01 && outA < _nsA0[i]) {
          const keepA = Math.max(_nsA0[i] * 0.992, outA);
          if (outA > 0.002) {
            const sc = keepA / outA;
            outPR *= sc; outPG *= sc; outPB *= sc;
          }
          outA = keepA;
        }
      }
      let outW = _nsW0[i] * (1.0 - advBlend) + advW * advBlend;

      if (diffRate > 0.002 && nbA > 0.004) {
        const prevDA = outA;
        if (physMix) {
          mixPremul01Ryb(
            outPR / 255.0, outPG / 255.0, outPB / 255.0, outA,
            nbPR / 255.0, nbPG / 255.0, nbPB / 255.0, nbA,
            diffRate, _airMixTmp
          );
          outPR = _airMixTmp[0] * 255.0;
          outPG = _airMixTmp[1] * 255.0;
          outPB = _airMixTmp[2] * 255.0;
          outA = _airMixTmp[3];
        } else {
          outPR = outPR * (1.0 - diffRate) + nbPR * diffRate;
          outPG = outPG * (1.0 - diffRate) + nbPG * diffRate;
          outPB = outPB * (1.0 - diffRate) + nbPB * diffRate;
          outA = outA * (1.0 - diffRate) + nbA * diffRate;
        }
        if (prevDA > 0.01 && outA < prevDA) {
          const keepA = Math.max(prevDA * 0.992, outA);
          if (outA > 0.002) {
            const sc = keepA / outA;
            outPR *= sc; outPG *= sc; outPB *= sc;
          }
          outA = keepA;
        }
        outW = outW * (1.0 - diffRate * 0.85) + nbW * (diffRate * 0.85);
      }

      // Wet-to-wet contact mixing across adjacent active moisture (respects side-wall resistance on drip lines)
      const maxShareW = Math.max(
        allowHorizWick * Math.min(outW, inL ? wL : 0),
        allowHorizWick * Math.min(outW, inR ? wR : 0),
        Math.min(outW, inT ? wT : 0),
        Math.min(outW, inB ? wB : 0)
      );
      if (maxShareW > 0.05 && dryFlankBarrier < 0.4) {
        let sumW = 0, sumPR = 0, sumPG = 0, sumPB = 0, sumA = 0;
        if (allowHorizWick > 0.12 && inL && wL > 0.04 && _nsA0[i - 1] > 0.003) { const ww = Math.min(outW, wL) * allowHorizWick; sumPR += _nsPR0[i - 1] * ww; sumPG += _nsPG0[i - 1] * ww; sumPB += _nsPB0[i - 1] * ww; sumA += _nsA0[i - 1] * ww; sumW += ww; }
        if (allowHorizWick > 0.12 && inR && wR > 0.04 && _nsA0[i + 1] > 0.003) { const ww = Math.min(outW, wR) * allowHorizWick; sumPR += _nsPR0[i + 1] * ww; sumPG += _nsPG0[i + 1] * ww; sumPB += _nsPB0[i + 1] * ww; sumA += _nsA0[i + 1] * ww; sumW += ww; }
        if (inT && wT > 0.04 && _nsA0[i - cols] > 0.003) { const ww = Math.min(outW, wT); sumPR += _nsPR0[i - cols] * ww; sumPG += _nsPG0[i - cols] * ww; sumPB += _nsPB0[i - cols] * ww; sumA += _nsA0[i - cols] * ww; sumW += ww; }
        if (inB && wB > 0.04 && _nsA0[i + cols] > 0.003) { const ww = Math.min(outW, wB); sumPR += _nsPR0[i + cols] * ww; sumPG += _nsPG0[i + cols] * ww; sumPB += _nsPB0[i + cols] * ww; sumA += _nsA0[i + cols] * ww; sumW += ww; }
        if (sumW > 0.005) {
          const invSW = 1.0 / sumW;
          const prevCA = outA;
          const cBlend = Math.min(0.22, (0.06 + 0.14 * wetnessRatio + 0.10 * bloomRatio) * Math.min(1.0, (maxShareW - 0.05) / 0.45));
          if (physMix) {
            mixPremul01Ryb(
              outPR / 255.0, outPG / 255.0, outPB / 255.0, outA,
              (sumPR * invSW) / 255.0, (sumPG * invSW) / 255.0, (sumPB * invSW) / 255.0, sumA * invSW,
              cBlend, _airMixTmp
            );
            outPR = _airMixTmp[0] * 255.0;
            outPG = _airMixTmp[1] * 255.0;
            outPB = _airMixTmp[2] * 255.0;
            outA = _airMixTmp[3];
          } else {
            outPR = outPR * (1.0 - cBlend) + sumPR * invSW * cBlend;
            outPG = outPG * (1.0 - cBlend) + sumPG * invSW * cBlend;
            outPB = outPB * (1.0 - cBlend) + sumPB * invSW * cBlend;
            outA = outA * (1.0 - cBlend) + sumA * invSW * cBlend;
          }
          if (prevCA > 0.01 && outA < prevCA) {
            const keepA = Math.max(prevCA * 0.992, outA);
            if (outA > 0.002) {
              const sc = keepA / outA;
              outPR *= sc; outPG *= sc; outPB *= sc;
            }
            outA = keepA;
          }
        }
      }

      if (backrunRatio > 0.01 && maxNbW > 0.06 && dripWallSuppress < 0.25 && inDripLine < 0.15) {
        const brMask = 1.0 - Math.max(dripWallSuppress, inDripLine);
        const wGradX = wR - wL;
        const wGradY = wB - wT;
        const wGradLen = Math.hypot(wGradX, wGradY);
        const cfWave = sampleCurl(worldX, worldY, 1.35, 0.042);
        const cfLobe = Math.max(0.0, Math.min(1.0, 0.5 + 0.35 * cfWave.vx + 0.25 * (tooth - 0.5)));
        if (wGradLen > 0.025) {
          const px = -wGradX / wGradLen;
          const py = -wGradY / wGradLen;
          const bStep = backrunRatio * brMask * (0.28 + 0.72 * cfLobe) * (0.2 + 0.8 * wetnessRatio);
          _nsU[i] += px * bStep * 0.65;
          _nsV[i] += py * bStep * 0.65;
          const bGx = Math.max(0, Math.min(cols - 1, Math.round(gx - px * (1.0 + 1.5 * backrunRatio))));
          const bGy = Math.max(0, Math.min(rows - 1, Math.round(gy - py * (1.0 + 1.5 * backrunRatio))));
          const bi = bGy * cols + bGx;
          if ((!hasSel || _nsSel[bi]) && _nsA0[bi] > 0.004 && _nsW0[bi] >= wHere * 0.9) {
            const prevBA = outA;
            const sweep = Math.min(0.42, bStep * 0.45);
            outPR = outPR * (1.0 - sweep) + _nsPR0[bi] * sweep;
            outPG = outPG * (1.0 - sweep) + _nsPG0[bi] * sweep;
            outPB = outPB * (1.0 - sweep) + _nsPB0[bi] * sweep;
            outA = outA * (1.0 - sweep) + _nsA0[bi] * sweep;
            if (prevBA > 0.01 && outA < prevBA) {
              const keepA = Math.max(prevBA * 0.992, outA);
              if (outA > 0.002) { const scK = keepA / outA; outPR *= scK; outPG *= scK; outPB *= scK; }
              outA = keepA;
            }
          }
          const minW = Math.min(wL, wR, wT, wB);
          const minPA = Math.min(inL ? _nsA0[i - 1] : outA, inR ? _nsA0[i + 1] : outA, inT ? _nsA0[i - cols] : outA, inB ? _nsA0[i + cols] : outA);
          const maxPA = Math.max(inL ? _nsA0[i - 1] : outA, inR ? _nsA0[i + 1] : outA, inT ? _nsA0[i - cols] : outA, inB ? _nsA0[i + cols] : outA);
          const frontBound = Math.max(Math.max(0, Math.min(1, (outW - minW - 0.05) / 0.22)), Math.max(0, Math.min(1, (maxPA - minPA - 0.04) / 0.16)));
          if (outA > 0.16 && frontBound > 0.01) {
            const rimBoost = Math.min(0.14, wGradLen * 0.9 * backrunRatio * brMask * (0.35 + 0.65 * cfLobe) * frontBound);
            const dA = rimBoost * 0.24 * (1.0 - outA);
            if (dA > 0.0005) {
              const nextA = Math.min(1.0, outA + dA);
              const invOld = 1.0 / outA;
              concentratePigmentRgb255(outPR * invOld, outPG * invOld, outPB * invOld, dA * 0.35, _airConcTmp);
              outPR = Math.min(nextA * 255.0, _airConcTmp[0] * nextA);
              outPG = Math.min(nextA * 255.0, _airConcTmp[1] * nextA);
              outPB = Math.min(nextA * 255.0, _airConcTmp[2] * nextA);
              outA = nextA;
            }
          }
        }
      }

      if (dripRatio > 0.01 && gy > 1 && gy < rows - 1) {
        const upGx = Math.max(0, Math.min(cols - 1, Math.round(gx - chSlopeX)));
        const upI = (gy - 1) * cols + upGx;
        const dnI = i + cols;
        const wUp = (!hasSel || _nsSel[upI]) ? _nsW0[upI] : 0;
        const vUpY = (!hasSel || _nsSel[upI]) ? Math.max(0, _nsV0[upI]) : 0;
        const vDnY = (!hasSel || _nsSel[dnI]) ? Math.max(0, _nsV0[dnI]) : 0;
        const upHead = Math.max(wT, wUp);

        if (upHead > 0.04 && (!hasSel || _nsSel[upI]) && (_nsA0[upI] > 0.004 || outA > 0.004)) {
          const dMob = (0.34 + 0.66 * wetnessRatio) * Math.min(1.0, Math.max(0.0, (Math.max(upHead, nearChanUp3W) - 0.04) / 0.24));
          const combVelUp = Math.max(vUpY, nearChanVelY, nearChanUp3VelY);
          const chanBrokenGate = Math.max(0.0, Math.min(1.0, (nearChanBroken - 0.15) / 0.30));
          const brokenSmooth = chanBrokenGate * chanBrokenGate * (3.0 - 2.0 * chanBrokenGate);
          const isDryBelowWash = outsideWash * Math.max(0.0, Math.min(1.0, (0.16 - outW) / 0.13));
          const isBottomRim = dryBelow * Math.max(0.0, Math.min(1.0, (outW - 0.09) / 0.13)) * (1.0 - Math.max(0.0, Math.min(1.0, (combVelUp - 0.30) / 0.38)) * outsideWash * brokenSmooth);
          const outW_t = Math.max(0.0, Math.min(1.0, (outsideWash - 0.18) / 0.37));
          const isAlreadyDrip = Math.max(0.0, Math.min(1.0, (combVelUp - 0.22) / 0.36)) * (outW_t * outW_t * (3.0 - 2.0 * outW_t)) * brokenSmooth;

          const up2Gy = Math.max(0, gy - Math.max(1, Math.round(3.2 / simStep)));
          const up8Gy = Math.max(0, gy - Math.max(2, Math.round(8.0 / simStep)));
          const up18Gy = Math.max(0, gy - Math.max(3, Math.round(18.0 / simStep)));
          const up2Gx = Math.max(0, Math.min(cols - 1, Math.round(gx - chSlopeX * 3.2 / simStep)));
          const up8Gx = Math.max(0, Math.min(cols - 1, Math.round(gx - chSlopeX * 8.0 / simStep)));
          const up18Gx = Math.max(0, Math.min(cols - 1, Math.round(gx - chSlopeX * 18.0 / simStep)));
          const up2I = up2Gy * cols + up2Gx;
          const up8I = up8Gy * cols + up8Gx;
          const up18I = up18Gy * cols + up18Gx;
          const wUp2 = (!hasSel || _nsSel[up2I]) ? _nsW0[up2I] : 0;
          const wUp8 = (!hasSel || _nsSel[up8I]) ? _nsW0[up8I] : 0;
          const wUp18 = (!hasSel || _nsSel[up18I]) ? _nsW0[up18I] : 0;
          const ssLocalCol = (val) => {
            const t = Math.max(0.0, Math.min(1.0, (val - 0.18) / 0.64));
            return t * t * (3.0 - 2.0 * t);
          };
          const localColDepth = 0.25 * (ssLocalCol(wT) + ssLocalCol(wUp2) + ssLocalCol(wUp8) + ssLocalCol(wUp18));

          if (inWashFootprint > 0.10 && dryBelow < 0.85) {
            _nsV[i] = Math.min(0.62, _nsV[i] + dripRatio * 0.22 * dMob * (1.0 - dryBelow));
          }

          const belowWet = Math.max(0.0, Math.min(1.0, (wDn - 0.05) / 0.11)) * (1.0 - 0.48 * Math.max(0.0, Math.min(1.0, (wDn - 0.76) / 0.22)));
          const belowStream = Math.max(0.0, Math.min(1.0, (vDnY - 0.42) / 0.68));
          const drainOpen = Math.max(belowWet, belowStream * 0.95);
          const drainRate = dripRatio * (0.085 + 0.145 * wetnessRatio);
          const drainIn = wUp > 0.06 ? Math.max(0.0, wUp - 0.06) * drainRate * Math.max(0.0, Math.min(1.0, (1.0 - outW) / 0.28)) : 0.0;
          const drainOut = Math.max(0.0, outW - 0.06) * drainRate * drainOpen;
          outW = Math.max(0.0, Math.min(1.0, outW + drainIn - drainOut));

          // Bottom-rim surface tension: collects & pools water laterally in a cohesive dome ("water head") before snapping through
          if (isBottomRim > 0.08 && nearChanBroken < 0.25 && tensionRatio > 0.05 && wL > 0.08 && wR > 0.08) {
            const domeEq = Math.min(0.16, Math.max(0.0, tensionRatio * 0.14 * (1.0 - nearChanBroken * 4.0) * isBottomRim));
            outW = outW * (1.0 - domeEq) + 0.5 * (wL + wR) * domeEq;
          }

          const trR = Math.max(0.0, Math.min(1.0, (0.95 - nearChanW) / 0.51));
          const trafficRoom = trR * trR * (3.0 - 2.0 * trR);
          const trafficCongestion = (1.0 - trafficRoom) * nearChanBroken;
          if (isBottomRim > 0.08 && nearChanDist < 28.0) {
            if (effChannelMask < 0.25 && outW > 0.10 && nearChanDist > 1.6) {
              if (nearChanBroken > 0.05) {
                const trafficQueue = nearChanBroken * Math.max(0.0, Math.min(1.0, (nearChanW - 0.18) / 0.60));
                const wPct = Math.max(trafficQueue, Math.max(0.0, Math.min(1.0, (outW - 0.22) / 0.50)));
                const funnelW = 10.0 + (16.0 + 16.0 * tensionRatio) * wPct;
                const fTri = Math.max(0.0, Math.min(1.0, 1.0 - nearChanDist / funnelW));
                const fShape = fTri * fTri * (3.0 - 2.0 * fTri);
                const dirC = nearChanX >= worldX ? 1.0 : -1.0;

                if (trafficRoom > 0.04) {
                  const siphonGain = 0.75 + 0.75 * tensionRatio;
                  const fAmt = isBottomRim * nearChanBroken * trafficRoom * fShape * dripRatio * 0.24 * siphonGain;
                  const takeW = Math.max(0.0, outW - 0.08) * Math.min(0.52, fAmt);
                  outW = Math.max(0.0, outW - takeW);
                  _nsU[i] += dirC * Math.min(0.95, fAmt * 2.4) * dMob;
                }
                if (fShape > 0.05) {
                  const sagVel = dripRatio * (0.28 + 0.58 * Math.max(trafficQueue, 0.25)) * fShape * nearChanBroken * dMob;
                  _nsV[i] = Math.min(0.85, _nsV[i] + sagVel);
                  if (wDn < 0.14 && inT && wT > 0.10 && _nsA0[i - cols] > 0.005) {
                    const pouchPull = Math.min(0.24, fShape * nearChanBroken * dripRatio * 0.20 * dMob);
                    outPR = outPR * (1.0 - pouchPull) + _nsPR0[i - cols] * pouchPull;
                    outPG = outPG * (1.0 - pouchPull) + _nsPG0[i - cols] * pouchPull;
                    outPB = outPB * (1.0 - pouchPull) + _nsPB0[i - cols] * pouchPull;
                    outA = outA * (1.0 - pouchPull) + _nsA0[i - cols] * pouchPull;
                    outW = Math.max(outW, wT * (0.94 + 0.04 * fShape));
                  }
                }
              } else {
                const dirC = nearChanX >= worldX ? 1.0 : -1.0;
                const pdT = Math.max(0.0, Math.min(1.0, (26.0 - nearChanDist) / 23.0));
                const pwT = Math.max(0.0, Math.min(1.0, (outW - 0.22) / 0.40));
                const prePull = (pdT * pdT * (3.0 - 2.0 * pdT)) * (pwT * pwT * (3.0 - 2.0 * pwT)) * isBottomRim * dripRatio * (0.05 + 0.06 * tensionRatio);
                const takeRimW = Math.max(0.0, outW - 0.16) * Math.min(0.20, prePull);
                outW = Math.max(0.0, outW - takeRimW);
                _nsU[i] += dirC * Math.min(0.42, prePull * 2.0) * dMob;
              }
            }
          }

          if (isBottomRim > 0.08 && effChannelMask > 0.25 && nearChanBroken > 0.05 && outW < 0.98 && (wL > 0.10 || wR > 0.10)) {
            const bLx = Math.max(0, gx - Math.max(1, Math.round(5.0 / simStep)));
            const bRx = Math.min(cols - 1, gx + Math.max(1, Math.round(5.0 / simStep)));
            const wBL = (!hasSel || _nsSel[gy * cols + bLx]) ? _nsW0[gy * cols + bLx] : 0;
            const wBR = (!hasSel || _nsSel[gy * cols + bRx]) ? _nsW0[gy * cols + bRx] : 0;
            if ((_nsCov && _nsCov[i] > 0.02) || (wBL > 0.10 && wBR > 0.10)) {
              const rimSup = Math.max(wL, wR, wBL, wBR);
              const feedCap = Math.min(0.98, Math.max(outW, rimSup * 0.98));
              const selfTrafficRoom = Math.max(0.0, Math.min(1.0, (feedCap - outW) / Math.max(0.1, feedCap - 0.42)));
              if (rimSup > 0.14 && selfTrafficRoom > 0.04) {
                const feed = Math.min(0.16, rimSup * (0.12 + 0.12 * tensionRatio) * nearChanBroken * isBottomRim * dripRatio * selfTrafficRoom);
                outW = Math.min(feedCap, outW + feed);
              }
            }
          }

          if (isBottomRim > 0.08 && effChannelMask < 0.15 && outW < 0.95) {
            const funnelRelief = (nearChanBroken > 0.05 && nearChanDist < 18.0) ? Math.max(0.0, Math.min(1.0, (18.0 - nearChanDist) / 16.0)) * (0.35 + 0.20 * tensionRatio) : 0.0;
            _nsV[i] *= (1.0 - Math.max(0.28, Math.min(0.94, 0.84 + 0.10 * tensionRatio - funnelRelief)) * isBottomRim);
          }

          const rimHold = Math.max(0.0, Math.min(1.0, (0.16 - wDn) / 0.12)) * Math.max(0.0, Math.min(1.0, (outW - 0.14) / 0.42));
          if (rimHold > 0.02 && inT && wT > 0.10 && _nsA0[i - cols] > 0.005) {
            const rimMix = Math.min(0.15, dripRatio * 0.11 * rimHold * dMob);
            if (physMix) {
              mixPremul01Ryb(
                outPR / 255.0, outPG / 255.0, outPB / 255.0, outA,
                _nsPR0[i - cols] / 255.0, _nsPG0[i - cols] / 255.0, _nsPB0[i - cols] / 255.0, _nsA0[i - cols],
                rimMix, _airMixTmp
              );
              outPR = _airMixTmp[0] * 255.0;
              outPG = _airMixTmp[1] * 255.0;
              outPB = _airMixTmp[2] * 255.0;
              outA = _airMixTmp[3];
            } else {
              outPR = outPR * (1.0 - rimMix) + _nsPR0[i - cols] * rimMix;
              outPG = outPG * (1.0 - rimMix) + _nsPG0[i - cols] * rimMix;
              outPB = outPB * (1.0 - rimMix) + _nsPB0[i - cols] * rimMix;
              outA = outA * (1.0 - rimMix) + _nsA0[i - cols] * rimMix;
            }
            outW = Math.min(1.0, Math.max(outW, wT * 0.96) + Math.max(0.0, wT - 0.10) * 0.018 * rimHold * dripRatio);
          }

          const trSpan = 24.0 + 12.0 * tensionRatio;
          const trD = Math.max(0.0, Math.min(1.0, (28.0 + 12.0 * tensionRatio - nearChanDist) / trSpan));
          const trScale = 0.14 + 0.24 * tensionRatio;
          const tensionRelief = (nearChanBroken > 0.15 && nearChanDist > nearChanHalfW + 1.5 && trafficCongestion < 0.45)
            ? nearChanBroken * (1.0 - trafficCongestion) * trScale * (trD * trD * (3.0 - 2.0 * trD))
            : 0.0;
          const openHysteresis = chThresh * (1.0 - 0.34 * tensionRatio * nearChanBroken);
          const rimOverflowGate = (effChannelMask > 0.06) ? (openHysteresis + tensionRelief) : (0.92 + 0.56 * tensionRatio);
          const effBreakThresh = rimOverflowGate * (1.0 - isAlreadyDrip) + paperResist * isAlreadyDrip;
          const overflowBoost = trafficCongestion * Math.max(0.0, Math.min(1.0, (outW - 0.32) / 0.46)) * dripRatio * 0.22;
          const chanSupplyW = Math.max(upHead, nearChanW, nearChanUp3W);
          const rimDomeBlend = 0.40 * tensionRatio * (1.0 - nearChanBroken);
          const localPoolW = (nearChanDist < 28.0) ? (outW * (1.0 - rimDomeBlend) + Math.min(outW, nearChanDomeW + 0.05) * rimDomeBlend) : outW;
          const lpTail = Math.max(0.0, Math.min(1.0, (localPoolW - 0.84) / 0.16));
          const rimHydroHead = localPoolW * 0.72 + localColDepth * 0.40 + (lpTail * lpTail * (3.0 - 2.0 * lpTail)) * 0.16;
          const rimCollectedW = rimHydroHead * (1.0 - isAlreadyDrip) + chanSupplyW * isAlreadyDrip;
          const headPressure = rimCollectedW + (Math.min(0.11, combVelUp * 0.08) + dripRatio * 0.05) * isAlreadyDrip + overflowBoost;
          const snapHalf = 0.060 - 0.045 * tensionRatio;
          const bkt = Math.max(0.0, Math.min(1.0, (headPressure - (effBreakThresh - snapHalf)) / (snapHalf * 2.4)));
          const breakout = bkt * bkt * (3.0 - 2.0 * bkt);
          const rbT = Math.max(0.0, Math.min(1.0, (rimHydroHead + overflowBoost - (openHysteresis + tensionRelief - snapHalf)) / (snapHalf * 2.3)));
          const rimBreak = isBottomRim * (rbT * rbT * (3.0 - 2.0 * rbT));
          const canRunDrip = Math.max(rimBreak, isDryBelowWash * isAlreadyDrip, outsideWash * isAlreadyDrip);
          const activeGate = effChannelMask * breakout * canRunDrip;

          if (isBottomRim > 0.08 && isAlreadyDrip < 0.25) {
            const pinMin = 0.28 - 0.24 * tensionRatio;
            _nsV[i] *= (pinMin + (1.0 - pinMin) * breakout * effChannelMask);
          }

          const chanUpGx = Math.max(0, Math.min(cols - 1, Math.round(gx + (nearChanX - worldX) / simStep - nearChanSlopeX)));
          const chanUpI = (gy - 1) * cols + chanUpGx;
          let srcPR = _nsPR0[upI], srcPG = _nsPG0[upI], srcPB = _nsPB0[upI], srcA = _nsA0[upI], srcW = wUp;
          if (nearChanDist < 12.0 && (!hasSel || _nsSel[chanUpI]) && _nsW0[chanUpI] > 0.05 && _nsA0[chanUpI] > 0.008) {
            const coh = 0.74 * outsideWash;
            srcPR = srcPR * (1.0 - coh) + _nsPR0[chanUpI] * coh;
            srcPG = srcPG * (1.0 - coh) + _nsPG0[chanUpI] * coh;
            srcPB = srcPB * (1.0 - coh) + _nsPB0[chanUpI] * coh;
            srcA = srcA * (1.0 - coh) + _nsA0[chanUpI] * coh;
            srcW = srcW * (1.0 - coh) + _nsW0[chanUpI] * coh;
          }

          if (activeGate > 0.04 && srcA > 0.008 && srcW > 0.05) {
            const edT = Math.max(0.0, Math.min(1.0, (breakout - 0.04) / 0.84));
            const excessDrive = edT * edT * (3.0 - 2.0 * edT);
            const tensionSurge = 1.0 + 0.55 * tensionRatio * nearChanBroken;
            const streamDrive = dripRatio * (0.80 + 1.45 * chSiteRun) * dMob * excessDrive * tensionSurge;
            _nsV[i] = _nsV[i] * 0.40 * (1.0 - breakout) + Math.min(2.4, _nsV[i] + streamDrive) * breakout;
            _nsU[i] = _nsU[i] * 0.10 + _nsV[i] * chSlopeX * 0.90;
            const wallMix = Math.min(0.98, effChannelMask * Math.min(1.0, Math.max(0.0, (srcW - 0.05) / 0.05)));
            const carryDecay = 0.958 + (0.988 - 0.958) * Math.min(1.0, chSiteRun * 0.65 + dripRatio * 0.35);
            if (outA <= 0.018) {
              outPR = outPR * (1.0 - wallMix) + srcPR * wallMix;
              outPG = outPG * (1.0 - wallMix) + srcPG * wallMix;
              outPB = outPB * (1.0 - wallMix) + srcPB * wallMix;
              outA = outA * (1.0 - wallMix) + srcA * wallMix;
            } else {
              const hMix = Math.min(0.66, wallMix * (teardropZone > 0.1 ? 0.32 : 0.68));
              const prevA = outA;
              if (physMix) {
                mixPremul01Ryb(
                  outPR / 255.0, outPG / 255.0, outPB / 255.0, outA,
                  srcPR / 255.0, srcPG / 255.0, srcPB / 255.0, srcA,
                  hMix, _airMixTmp
                );
                outPR = _airMixTmp[0] * 255.0;
                outPG = _airMixTmp[1] * 255.0;
                outPB = _airMixTmp[2] * 255.0;
                outA = _airMixTmp[3];
              } else {
                outPR = outPR * (1.0 - hMix) + srcPR * hMix;
                outPG = outPG * (1.0 - hMix) + srcPG * hMix;
                outPB = outPB * (1.0 - hMix) + srcPB * hMix;
                outA = outA * (1.0 - hMix) + srcA * hMix;
              }
              const keepA = Math.max(prevA * 0.994, outA);
              if (outA > 0.002 && keepA > outA) {
                const scK = keepA / outA;
                outPR *= scK; outPG *= scK; outPB *= scK; outA = keepA;
              }
            }
            outW = Math.max(outW, srcW * carryDecay);
          }

          if (teardropZone > 0.04 && effChannelMask > 0.06 && Math.max(outW, nearChanW) > 0.05) {
            if (outA <= 0.025 && nearChanDist < 12.0 && nearChanW > 0.06 && (!hasSel || _nsSel[ncI]) && _nsA0[ncI] > 0.012) {
              const swellMix = Math.min(0.96, effChannelMask * Math.max(isBeadZone, teardropZone * 0.75) * 0.82);
              outPR = outPR * (1.0 - swellMix) + _nsPR0[ncI] * swellMix;
              outPG = outPG * (1.0 - swellMix) + _nsPG0[ncI] * swellMix;
              outPB = outPB * (1.0 - swellMix) + _nsPB0[ncI] * swellMix;
              outA = outA * (1.0 - swellMix) + _nsA0[ncI] * swellMix;
              outW = Math.max(outW, nearChanW * 0.94);
            }
            if (outW > 0.04 && outA > 0.012) {
              const edgeBand = Math.max(0.0, Math.min(1.0, (0.96 - effChannelMask) / 0.60)) * Math.max(0.0, Math.min(1.0, (effChannelMask - 0.06) / 0.38));
              const bmT = Math.max(0.0, Math.min(1.0, (2.2 - distFromBottom) / 1.9));
              const bmW = Math.max(0.0, Math.min(1.0, (Math.max(nearChanW, nearChanUp3W) - 0.04) / 0.10));
              const bottomMeniscus = (bmT * bmT * (3.0 - 2.0 * bmT)) * (bmW * bmW * (3.0 - 2.0 * bmW));
              const capRim = Math.min(1.0, Math.max(edgeBand, bottomMeniscus * 0.92));
              const beadStrength = teardropZone * (0.44 + 0.56 * slowOrStopped);
              const poolAmt = Math.min(0.28, (0.12 * beadStrength + 0.22 * capRim * teardropZone) * (0.55 + 0.45 * dripRatio));
              const dA = poolAmt * 0.78 * Math.max(0.0, 0.97 - outA);
              if (poolAmt > 0.004) {
                const nA = Math.min(1.0, outA + dA);
                const invA = 1.0 / Math.max(0.004, outA);
                let nextR = Math.max(0.0, Math.min(1.0, outPR * invA / 255.0));
                let nextG = Math.max(0.0, Math.min(1.0, outPG * invA / 255.0));
                let nextB = Math.max(0.0, Math.min(1.0, outPB * invA / 255.0));

                const up16Gy = Math.max(0, gy - Math.max(2, Math.round(16.0 / simStep)));
                const up16Gx = Math.max(0, Math.min(cols - 1, Math.round(ncGx - nearChanSlopeX * 16.0 / simStep)));
                const up16I = up16Gy * cols + up16Gx;
                const up8Gy = Math.max(0, gy - Math.max(1, Math.round(8.0 / simStep)));
                const up8Gx = Math.max(0, Math.min(cols - 1, Math.round(ncGx - nearChanSlopeX * 8.0 / simStep)));
                const up8I = up8Gy * cols + up8Gx;
                let refI = (!hasSel || _nsSel[up16I]) && _nsA0[up16I] > 0.04 ? up16I : -1;
                if (refI < 0 && (!hasSel || _nsSel[up8I]) && _nsA0[up8I] > 0.04) refI = up8I;
                if (refI < 0 && (!hasSel || _nsSel[ncI]) && _nsA0[ncI] > 0.04) refI = ncI;
                if (refI >= 0) {
                  const rInvA = 1.0 / Math.max(0.004, _nsA0[refI]);
                  const refR = Math.max(0.0, Math.min(1.0, _nsPR0[refI] * rInvA / 255.0));
                  const refG = Math.max(0.0, Math.min(1.0, _nsPG0[refI] * rInvA / 255.0));
                  const refB = Math.max(0.0, Math.min(1.0, _nsPB0[refI] * rInvA / 255.0));
                  const maxCh = Math.max(0.004, refR, refG, refB);
                  const concBoost = 0.24 * beadStrength + 0.42 * capRim * teardropZone;
                  const peakKeep = maxCh * (1.0 - 0.07 * Math.min(1.0, concBoost));
                  const tR = Math.max(refR * 0.66, Math.min(refR, Math.pow(Math.max(0.005, refR / maxCh), 1.0 + concBoost) * peakKeep));
                  const tG = Math.max(refG * 0.66, Math.min(refG, Math.pow(Math.max(0.005, refG / maxCh), 1.0 + concBoost) * peakKeep));
                  const tB = Math.max(refB * 0.66, Math.min(refB, Math.pow(Math.max(0.005, refB / maxCh), 1.0 + concBoost) * peakKeep));
                  const mStep = Math.max(0.05, Math.min(0.25, poolAmt * 0.72));
                  nextR = Math.max(refR * 0.66, Math.min(1.0, nextR * (1.0 - mStep) + tR * mStep));
                  nextG = Math.max(refG * 0.66, Math.min(1.0, nextG * (1.0 - mStep) + tG * mStep));
                  nextB = Math.max(refB * 0.66, Math.min(1.0, nextB * (1.0 - mStep) + tB * mStep));
                }
                outPR = Math.min(nA, nextR * nA) * 255.0;
                outPG = Math.min(nA, nextG * nA) * 255.0;
                outPB = Math.min(nA, nextB * nA) * 255.0;
                outA = nA;
              }
            }
          } else if (inDripLine > 0.12 && effChannelMask > 0.06 && outW > 0.05 && outA > 0.015) {
            const stemEdge = Math.max(0.0, Math.min(1.0, (0.96 - effChannelMask) / 0.56)) * Math.max(0.0, Math.min(1.0, (effChannelMask - 0.06) / 0.39));
            if (stemEdge > 0.05) {
              const sPool = Math.min(0.08, stemEdge * inDripLine * 0.075);
              const dA = sPool * 0.44 * Math.max(0.0, 0.93 - outA);
              const nA = Math.min(1.0, outA + dA);
              const invA = 1.0 / Math.max(0.004, outA);
              let nextR = Math.max(0.0, Math.min(1.0, outPR * invA / 255.0));
              let nextG = Math.max(0.0, Math.min(1.0, outPG * invA / 255.0));
              let nextB = Math.max(0.0, Math.min(1.0, outPB * invA / 255.0));
              if ((!hasSel || _nsSel[ncI]) && _nsA0[ncI] > 0.04) {
                const sInvA = 1.0 / Math.max(0.004, _nsA0[ncI]);
                const stR = Math.max(0.0, Math.min(1.0, _nsPR0[ncI] * sInvA / 255.0));
                const stG = Math.max(0.0, Math.min(1.0, _nsPG0[ncI] * sInvA / 255.0));
                const stB = Math.max(0.0, Math.min(1.0, _nsPB0[ncI] * sInvA / 255.0));
                const maxCh = Math.max(0.004, stR, stG, stB);
                const pk = maxCh * 0.96;
                const tgR = Math.max(stR * 0.74, Math.min(stR, Math.pow(Math.max(0.005, stR / maxCh), 1.24) * pk));
                const tgG = Math.max(stG * 0.74, Math.min(stG, Math.pow(Math.max(0.005, stG / maxCh), 1.24) * pk));
                const tgB = Math.max(stB * 0.74, Math.min(stB, Math.pow(Math.max(0.005, stB / maxCh), 1.24) * pk));
                const sStep = Math.max(0.03, Math.min(0.14, sPool * 1.4));
                nextR = Math.max(stR * 0.74, Math.min(1.0, nextR * (1.0 - sStep) + tgR * sStep));
                nextG = Math.max(stG * 0.74, Math.min(1.0, nextG * (1.0 - sStep) + tgG * sStep));
                nextB = Math.max(stB * 0.74, Math.min(1.0, nextB * (1.0 - sStep) + tgB * sStep));
              }
              outPR = Math.min(nA, nextR * nA) * 255.0;
              outPG = Math.min(nA, nextG * nA) * 255.0;
              outPB = Math.min(nA, nextB * nA) * 255.0;
              outA = nA;
            }
          }
        }
      }

      _nsPR[i] = outPR;
      _nsPG[i] = outPG;
      _nsPB[i] = outPB;
      _nsA[i] = outA > 1.0 ? 1.0 : (outA < 0 ? 0 : outA);
      _nsW[i] = outW > 1.0 ? 1.0 : (outW < 0 ? 0 : outW);
    }
  }

  // -----------------------------------------------------------------
  // 5. WATERCOLOR PIGMENT DEPOSITION (GLAZING, GRANULATION, EDGE RING)
  // -----------------------------------------------------------------
  if (!isSettleStep) {
    const coverWindow = Math.max(20.0, radius * 2.2);
    const opticalMultWeight = Math.min(1.0, 0.24 + 0.42 * wetnessRatio);
    const edgeStrength = edgeRatio * (0.25 + 0.75 * wetnessRatio);
    const localDist = prevDistTotal + safeDist;

    for (let gy = 1; gy < rows - 1; gy++) {
      const row = gy * cols;
      const worldY = rawY0 + gy * simStep;
      const apy = gy - fYGrid;

      for (let gx = 1; gx < cols - 1; gx++) {
        const i = row + gx;
        if (hasSel && !_nsSel[i]) continue;
        const apx = gx - fXGrid;
        let tSeg = (apx * dirX + apy * dirY) / segGridDist;
        if (tSeg < 0) tSeg = 0;
        else if (tSeg > 1) tSeg = 1;

        const rx = gx - (fXGrid + dirX * segGridDist * tSeg);
        const ry = gy - (fYGrid + dirY * segGridDist * tSeg);
        const d2 = rx * rx + ry * ry;
        if (d2 >= reachGrid2) continue;

        const worldX = rawX0 + gx * simStep;
        const tooth = samplePaperTooth(worldX, worldY);
        const edgeNoise = sampleCurl(worldX, worldY, curTime * 0.25, curlFreq * 0.8);

        let washDome = 0.0;
        let dNorm = 1.0;

        if (_hasAirTip) {
          let bestA = 0.0;
          let bestBump = 0.0;
          const steps = isDab || dist < 1.0 ? 1 : Math.min(8, Math.max(2, Math.ceil(dist / Math.max(2.0, radius * 0.25))));
          const wobbleU = tipPourRatio > 0.04 ? (edgeNoise.vx * 0.05 + (tooth - 0.5) * 0.06) * tipPourRatio : 0.0;
          const wobbleV = tipPourRatio > 0.04 ? (edgeNoise.vy * 0.05 + (0.5 - tooth) * 0.06) * tipPourRatio : 0.0;
          for (let st = 0; st < steps; st++) {
            const stFrac = steps === 1 ? 1.0 : st / (steps - 1);
            const sxW = isDab ? to.x : (from.x + rawDx * stFrac);
            const syW = isDab ? to.y : (from.y + rawDy * stFrac);
            const lxW = worldX - sxW;
            const lyW = worldY - syW;
            const u = (lxW * rotCos - lyW * rotSin) * invRadWorld + wobbleU;
            const v = (lxW * rotSin + lyW * rotCos) * invRadWorld + wobbleV;
            const ts = sampleCpuAirTip(u, v);
            if (ts.a > bestA) bestA = ts.a;
            if (ts.bump > bestBump) bestBump = ts.bump;
          }
          const pourBody = Math.max(0.0, Math.min(1.0, (bestBump * (0.80 + 0.36 * tooth) + bestA * 0.38 - 0.05) / 0.50));
          washDome = bestA * (1.0 - tipPourRatio) + Math.max(bestA, pourBody) * tipPourRatio;
          dNorm = Math.max(0.0, Math.min(1.05, 1.0 - (bestA * (1.0 - tipPourRatio) + bestBump * tipPourRatio) * 0.88));
        } else {
          // Organic liquid edge wobble scaled by Bloom + Stream Flow
          const dNormRaw = Math.sqrt(d2) / Math.max(0.5, radGrid);
          const wobbleAmt = (edgeNoise.vx * 0.14 + (tooth - 0.5) * 0.16) * (0.30 + 0.70 * bloomRatio);
          dNorm = Math.max(0.0, dNormRaw + wobbleAmt);
          if (dNorm < 1.06) {
            const edgeShape = Math.max(0.0, 1.0 - (dNorm / 1.06) * (dNorm / 1.06));
            washDome = Math.pow(edgeShape, 0.78);
          }
        }

        if (washDome > 0.004) {
          // Internal pooling mottle + cold-press paper granulation
          const caustics = 0.88 + 0.14 * (0.5 + 0.5 * edgeNoise.vy) * (0.3 + 0.7 * wetnessRatio);
          const granMod = 1.0 - granRatio * 0.26 * tooth;

          // Classic subtle watery rim lightening inside puddle center when Pigment Edge is up
          const centerLighten = Math.max(0.25, 1.0 - edgeRatio * 0.15 * (1.0 - dNorm) * wetnessRatio);

          const targetA = Math.min(1.0, washDome * strokeOpacity * flowFactor * caustics * granMod * centerLighten);

          const prevDist = _nsDist[i];
          const prevCov = (localDist - prevDist >= 0 && localDist - prevDist < coverWindow) ? _nsCov[i] : 0.0;
          const stepA = targetA > prevCov && prevCov < 0.99
            ? (targetA - prevCov) / (1.0 - prevCov)
            : 0.0;

          if (stepA > 0.002) {
            const curA = _nsA[i];
            const physMix = (engine.physicalColorMix !== false);
            let paintR = baseColor.r;
            let paintG = baseColor.g;
            let paintB = baseColor.b;

            // Paper valley settling tint & Beer-Lambert optical translucent layer mixing
            if (curA > 0.02) {
              const invC = 1.0 / curA;
              const dstR = _nsPR[i] * invC;
              const dstG = _nsPG[i] * invC;
              const dstB = _nsPB[i] * invC;
              if (physMix) {
                mixRgb255Ryb(dstR, dstG, dstB, baseColor.r, baseColor.g, baseColor.b, 0.55, _airMixTmp, 0);
                concentratePigmentRgb255(_airMixTmp[0], _airMixTmp[1], _airMixTmp[2], 0.08, _airConcTmp);
                mixRgb255Ryb(baseColor.r, baseColor.g, baseColor.b, _airConcTmp[0], _airConcTmp[1], _airConcTmp[2], opticalMultWeight, _airMixTmp, 0);
                paintR = _airMixTmp[0];
                paintG = _airMixTmp[1];
                paintB = _airMixTmp[2];
              } else {
                const multR = (dstR * baseColor.r) / 255.0;
                const multG = (dstG * baseColor.g) / 255.0;
                const multB = (dstB * baseColor.b) / 255.0;
                paintR = baseColor.r * (1.0 - opticalMultWeight) + multR * opticalMultWeight;
                paintG = baseColor.g * (1.0 - opticalMultWeight) + multG * opticalMultWeight;
                paintB = baseColor.b * (1.0 - opticalMultWeight) + multB * opticalMultWeight;
              }
            }

            // Chromatic pigment concentration inside paper valleys for cold-press granulation
            if (granRatio > 0.02) {
              const gConc = Math.max(0.0, Math.min(0.14, granRatio * 0.09 * (1.0 - tooth)));
              if (gConc > 0.001) {
                concentratePigmentRgb255(paintR, paintG, paintB, gConc, _airConcTmp);
                paintR = _airConcTmp[0];
                paintG = _airConcTmp[1];
                paintB = _airConcTmp[2];
              }
            }

            const oneMinusStep = 1.0 - stepA;
            if (physMix) {
              mixPremul01Ryb(
                _nsPR[i] / 255.0, _nsPG[i] / 255.0, _nsPB[i] / 255.0, curA,
                paintR / 255.0, paintG / 255.0, paintB / 255.0, 1.0,
                stepA, _airMixTmp
              );
              let outA = _airMixTmp[3];
              let outPR = _airMixTmp[0] * 255.0;
              let outPG = _airMixTmp[1] * 255.0;
              let outPB = _airMixTmp[2] * 255.0;
              if (outA < targetA) {
                const scaleUp = outA > 0.001 ? (targetA / outA) : 1.0;
                outPR *= scaleUp;
                outPG *= scaleUp;
                outPB *= scaleUp;
                outA = targetA;
              }
              _nsPR[i] = outPR;
              _nsPG[i] = outPG;
              _nsPB[i] = outPB;
              _nsA[i] = Math.min(1.0, outA);
            } else {
              let outA = curA * oneMinusStep + stepA;
              if (outA < targetA) outA = targetA;

              _nsPR[i] = _nsPR[i] * oneMinusStep + paintR * stepA;
              _nsPG[i] = _nsPG[i] * oneMinusStep + paintG * stepA;
              _nsPB[i] = _nsPB[i] * oneMinusStep + paintB * stepA;
              _nsA[i] = Math.min(1.0, outA);
            }

            _nsDist[i] = localDist;
            if (targetA > _nsNewCov[i]) _nsNewCov[i] = targetA;
          }
        }

        // Authentic Coffee-Ring Drying Edge (rate-limited so multi-frame strokes stay translucent & colorful)
        if (edgeStrength > 0.02 && _nsA[i] > 0.02 && _nsW[i] > 0.02) {
          const wL_e = (!hasSel || _nsSel[i - 1]) ? _nsW[i - 1] : _nsW[i];
          const wR_e = (!hasSel || _nsSel[i + 1]) ? _nsW[i + 1] : _nsW[i];
          const wT_e = (!hasSel || _nsSel[i - cols]) ? _nsW[i - cols] : _nsW[i];
          const wB_e = (!hasSel || _nsSel[i + cols]) ? _nsW[i + cols] : _nsW[i];
          const gW = Math.hypot(wR_e - wL_e, wB_e - wT_e);
          if (gW > 0.08) {
            const rimFactor = Math.min(0.032, gW * 0.14 * edgeStrength);
            const dA = rimFactor * 0.24 * (1.0 - _nsA[i]);
            const newA = Math.min(1.0, _nsA[i] + dA);
            const invA = 1.0 / Math.max(0.004, _nsA[i]);
            concentratePigmentRgb255(_nsPR[i] * invA, _nsPG[i] * invA, _nsPB[i] * invA, dA * 0.35, _airConcTmp);
            _nsPR[i] = Math.min(newA * 255.0, _airConcTmp[0] * newA);
            _nsPG[i] = Math.min(newA * 255.0, _airConcTmp[1] * newA);
            _nsPB[i] = Math.min(newA * 255.0, _airConcTmp[2] * newA);
            _nsA[i] = newA;
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------
  // 6. SMOOTH PREMULTIPLIED BILINEAR RECONSTRUCTION TO FULL PATCH
  // -----------------------------------------------------------------
  const invStepGrid = 1.0 / simStep;
  for (let y = apron; y < boxH - apron; y++) {
    const pRow = y * boxW;
    const fyFull = (y - apron) * invStepGrid;
    const gy0 = Math.min(rows - 2, Math.max(0, fyFull | 0));
    const fy = fyFull - gy0;
    const invFy = 1.0 - fy;

    for (let x = apron; x < boxW - apron; x++) {
      const dstIdx = pRow + x;
      if (hasSel && !_patchSelMask[dstIdx]) continue;

      const fxFull = (x - apron) * invStepGrid;
      const gx0 = Math.min(cols - 2, Math.max(0, fxFull | 0));
      const fx = fxFull - gx0;
      const invFx = 1.0 - fx;

      const c00 = gy0 * cols + gx0;
      const c10 = c00 + 1;
      const c01 = c00 + cols;
      const c11 = c01 + 1;

      let w00 = invFx * invFy;
      let w10 = fx * invFy;
      let w01 = invFx * fy;
      let w11 = fx * fy;
      if (hasSel) {
        if (!_nsSel[c00]) w00 = 0;
        if (!_nsSel[c10]) w10 = 0;
        if (!_nsSel[c01]) w01 = 0;
        if (!_nsSel[c11]) w11 = 0;
        const wSum = w00 + w10 + w01 + w11;
        if (wSum <= 0.001) continue;
        const invWSum = 1.0 / wSum;
        w00 *= invWSum;
        w10 *= invWSum;
        w01 *= invWSum;
        w11 *= invWSum;
      }

      const outW = _nsW[c00] * w00 + _nsW[c10] * w10 + _nsW[c01] * w01 + _nsW[c11] * w11;
      const outA = _nsA[c00] * w00 + _nsA[c10] * w10 + _nsA[c01] * w01 + _nsA[c11] * w11;

      const dst4 = dstIdx * 4;

      if (outA < 0.002 && outW < 0.005) {
        _outBufRGBA[dst4 + 3] = 0;
        _outBufWater[dstIdx] = 0;
        _outBufVx[dstIdx] = 0;
        _outBufVy[dstIdx] = 0;
        continue;
      }

      if (outA < 0.002) {
        _outBufRGBA[dst4] = 0;
        _outBufRGBA[dst4 + 1] = 0;
        _outBufRGBA[dst4 + 2] = 0;
        _outBufRGBA[dst4 + 3] = 0;
      } else {
        const pr = _nsPR[c00] * w00 + _nsPR[c10] * w10 + _nsPR[c01] * w01 + _nsPR[c11] * w11;
        const pg = _nsPG[c00] * w00 + _nsPG[c10] * w10 + _nsPG[c01] * w01 + _nsPG[c11] * w11;
        const pb = _nsPB[c00] * w00 + _nsPB[c10] * w10 + _nsPB[c01] * w01 + _nsPB[c11] * w11;
        const invA = 1.0 / outA;
        _outBufRGBA[dst4] = clampByte(pr * invA);
        _outBufRGBA[dst4 + 1] = clampByte(pg * invA);
        _outBufRGBA[dst4 + 2] = clampByte(pb * invA);
        _outBufRGBA[dst4 + 3] = clampByte(outA * 255.0);
      }

      _outBufWater[dstIdx] = outW;
      _outBufVx[dstIdx] = _nsU[c00] * w00 + _nsU[c10] * w10 + _nsU[c01] * w01 + _nsU[c11] * w11;
      _outBufVy[dstIdx] = _nsV[c00] * w00 + _nsV[c10] * w10 + _nsV[c01] * w01 + _nsV[c11] * w11;
      _outBufDist[dstIdx] = Math.max(_nsDist[c00], _nsDist[c10], _nsDist[c01], _nsDist[c11]);
      _outBufCover[dstIdx] = _nsNewCov[c00] * w00 + _nsNewCov[c10] * w10 + _nsNewCov[c01] * w01 + _nsNewCov[c11] * w11;
    }
  }

  writePatchToTilesAndChunks(engine, ab, boxX, boxY, boxW, boxH);

  ab.prevDir = { x: dirX, y: dirY };
  engine.strokeMinX = Math.min(engine.strokeMinX ?? Infinity, boxX + apron);
  engine.strokeMaxX = Math.max(engine.strokeMaxX ?? -Infinity, boxX + boxW - apron);
  engine.strokeMinY = Math.min(engine.strokeMinY ?? Infinity, boxY + apron);
  engine.strokeMaxY = Math.max(engine.strokeMaxY ?? -Infinity, boxY + boxH - apron);
}

/**
 * Quadratic Bezier arc subdivision so quick curves produce fluid continuous washes without corners.
 */
function runSmoothedBezier(engine, ab, a, ctrl, b, radius, opacity, baseColor, pressure, pointAngle = null, isDab = false) {
  const dx1 = ctrl.x - a.x;
  const dy1 = ctrl.y - a.y;
  const dx2 = b.x - ctrl.x;
  const dy2 = b.y - ctrl.y;
  const len1 = Math.hypot(dx1, dy1);
  const len2 = Math.hypot(dx2, dy2);

  let subSteps = 1;
  if (!isDab && len1 > 0.5 && len2 > 0.5) {
    const dot = (dx1 * dx2 + dy1 * dy2) / (len1 * len2);
    const angle = Math.acos(dot < -1 ? -1 : (dot > 1 ? 1 : dot));
    if (angle > 0.16) {
      subSteps = Math.min(4, Math.max(2, Math.ceil(angle / 0.20)));
    }
  }

  let prevPt = a;
  for (let i = 1; i <= subSteps; i++) {
    const t = i / subSteps;
    const invT = 1.0 - t;
    const nextPt = i === subSteps
      ? b
      : {
          x: invT * invT * a.x + 2.0 * invT * t * ctrl.x + t * t * b.x,
          y: invT * invT * a.y + 2.0 * invT * t * ctrl.y + t * t * b.y
        };
    runAirStep(engine, ab, prevPt, nextPt, radius, opacity, baseColor, pressure, false, pointAngle, isDab);
    prevPt = nextPt;
  }
}

function getNormalizedAirParams(engine = null, vFactor = 0) {
  const speedWater = engine?.brush?.speedWater ?? 0;
  const waterScale = Math.max(0.10, 1.0 + vFactor * (speedWater / 100.0) * 0.85);
  return {
    wetness: Math.max(0.0, Math.min(1.0, (airSettings.wetness / 100.0) * waterScale)),
    streamFlow: Math.max(0.0, Math.min(1.0, airSettings.streamFlow / 100.0)),
    bloom: Math.max(0.0, Math.min(1.0, airSettings.bloom / 100.0)),
    edge: Math.max(0.0, Math.min(1.0, airSettings.edge / 100.0)),
    granulation: Math.max(0.0, Math.min(1.0, airSettings.granulation / 100.0)),
    backrun: airSettings.backrunEnabled ? Math.max(0.0, Math.min(1.0, (airSettings.backrun ?? 55) / 100.0)) : 0.0,
    gravityDrip: airSettings.gravityDripEnabled ? Math.max(0.0, Math.min(1.0, (airSettings.gravityDrip ?? 50) / 100.0)) : 0.0,
    waterTension: Math.max(0.0, Math.min(1.0, (airSettings.waterTension ?? 55) / 100.0)),
    tipPour: Math.max(0.0, Math.min(1.0, (airSettings.tipPour ?? 100) / 100.0)),
    useHeightmap: !!airSettings.useHeightmap,
    heightSource: airSettings.heightSource === 'layer' ? 1 : 0
  };
}

function getAirDownPad(radius, params) {
  if (!params || !(params.gravityDrip > 0.01)) return 0;
  return Math.ceil(46 + params.gravityDrip * (92 + radius * 0.55));
}

function trackAirSimBounds(ab, minX, minY, maxX, maxY) {
  if (!ab) return;
  ab.simMinX = Math.min(ab.simMinX ?? Infinity, minX);
  ab.simMinY = Math.min(ab.simMinY ?? Infinity, minY);
  ab.simMaxX = Math.max(ab.simMaxX ?? -Infinity, maxX);
  ab.simMaxY = Math.max(ab.simMaxY ?? -Infinity, maxY);
}

function buildTipInfo(engine, dirX, dirY, params, pointAngle = null, isDab = false, pressure = 1.0, followRadOverride = null) {
  const rot = computeAirTipAngle(engine, dirX, dirY, pointAngle, followRadOverride);
  return {
    hasTip: _hasAirTip,
    cosR: rot.cosR,
    sinR: rot.sinR,
    tipPour: params.tipPour,
    isDab,
    pressure
  };
}

export function getGpuSolver(engine, opts = {}) {
  const gr = engine && engine.gpuRenderer;
  if (!gr || !gr.supported || gr._contextLost || !gr.gl || gr.gl.isContextLost()) return null;
  if (!gr.airSolver) {
    gr.airSolver = new GpuWatercolorSolver(gr, opts);
  } else if (!opts.deferCompile && !gr.airSolver.ready) {
    gr.airSolver.ensureReadySync();
  }
  return gr.airSolver.ready ? gr.airSolver : null;
}

export function warmAirSolver(engine) {
  if (!engine) return null;
  syncAirSettingsFromEngine(engine);
  const hasTip = prepareAirTipMaps(engine);
  const solver = getGpuSolver(engine);
  if (solver && solver.prewarmPipelines) {
    solver.prewarmPipelines(engine, hasTip ? _airTipRgbaBytes : null, TIP_RES, _preparedAirTipVersionCounter);
  }
  return solver;
}

export async function warmAirSolverAsync(engine, opts = {}) {
  if (!engine || opts.shouldAbort?.()) return null;
  const gr = engine.gpuRenderer;
  if (!gr || !gr.supported || gr._contextLost || !gr.gl || gr.gl.isContextLost()) return null;
  syncAirSettingsFromEngine(engine);
  const hasTip = prepareAirTipMaps(engine);
  if (!gr.airSolver) {
    gr.airSolver = new GpuWatercolorSolver(gr, { deferCompile: true });
  }
  const solver = gr.airSolver;
  const ok = await solver.ensureReadyAsync(opts);
  if (!ok || opts.shouldAbort?.()) return null;
  if (!opts.skipPipelinePrewarm && solver.prewarmPipelinesAsync) {
    await solver.prewarmPipelinesAsync(engine, hasTip ? _airTipRgbaBytes : null, TIP_RES, _preparedAirTipVersionCounter, opts);
  }
  return solver.ready ? solver : null;
}

export function clearAirWetCacheForProject(engine, projId) {
  if (!projId) return;
  const prefix = `${projId}|`;
  for (const key of _paperWetTiles.keys()) {
    if (key.startsWith(prefix)) {
      _paperWetTiles.delete(key);
    }
  }
  const solver = engine?.gpuRenderer?.airSolver;
  if (solver && typeof solver.clearWetCacheForProject === 'function') {
    solver.clearWetCacheForProject(projId);
  }
}

function computeDripSimRange(ab, minX, minY, maxX, maxY, pad, params) {
  const baseDown = getAirDownPad(ab.radius, params);
  const dripSidePad = params.gravityDrip > 0.01 ? 28 : 0;
  const bMinX = minX - pad - dripSidePad;
  const bMinY = minY - pad;
  const bMaxX = maxX + pad + dripSidePad;
  const baseMaxY = maxY + pad + baseDown + (ab.dripExtraDown || 0);
  const bMaxY = (params.gravityDrip > 0.01 && Number.isFinite(ab.dripReachY))
    ? Math.max(baseMaxY, ab.dripReachY)
    : baseMaxY;
  const segMaxY = Math.min(bMaxY, bMinY + 960);
  return { bMinX, bMinY, bMaxX, bMaxY, segMaxY };
}

function finishAirGpuStep(engine, solver, ab, bMinX, bMinY, bMaxX, bMaxY, segMaxY, params) {
  const hasDrip = params.gravityDrip > 0.01;
  let shouldProbe = false;
  if (hasDrip) {
    if ((ab.probeCooldown || 0) > 0) {
      ab.probeCooldown--;
    } else {
      shouldProbe = true;
    }
  }

  const passCount = hasDrip ? 2 : 1;
  let lowestRes = null;
  for (let pIdx = 0; pIdx < passCount; pIdx++) {
    const passParams = pIdx === 0
      ? params
      : { ...params, bloom: params.bloom * 0.18, edge: params.edge * 0.25, streamFlow: params.streamFlow * 0.35 };
    const isLastPass = pIdx === passCount - 1;
    const hasTail = bMaxY > segMaxY + 4;
    const firstRes = solver.solveAndFlowStep(engine, bMinX, bMinY, bMaxX, segMaxY, passParams, 1.0, {
      probeBottom: isLastPass && shouldProbe && !hasTail
    });

    lowestRes = firstRes;
    if (hasTail) {
      const stepStride = 840;
      const maxBlock = 960;
      const tailParams = { ...passParams, bloom: passParams.bloom * 0.30 };
      let curY = segMaxY - 120;
      let blocksRun = 0;
      while (curY < bMaxY && blocksRun < 4) {
        const y1 = Math.min(bMaxY, curY + maxBlock);
        const isLast = (y1 >= bMaxY - 1) || (blocksRun === 3);
        const res = solver.solveAndFlowStep(engine, bMinX, curY, bMaxX, y1, tailParams, 1.0, {
          probeBottom: isLastPass && shouldProbe && isLast
        });
        if (res) lowestRes = res;
        if (y1 >= bMaxY) break;
        curY += stepStride;
        blocksRun++;
      }
    }
  }

  if (hasDrip && lowestRes && lowestRes.bottomHit) {
    const grow = Math.max(112, Math.ceil(ab.radius * 0.90 + 72));
    ab.dripExtraDown = Math.min(4096, (ab.dripExtraDown || 0) + grow);
    ab.dripReachY = Math.max(ab.dripReachY || bMaxY, lowestRes.bottomY + grow);
    ab.simMaxY = Math.max(ab.simMaxY ?? -Infinity, ab.dripReachY);
    ab.probeCooldown = 2;
  } else if (shouldProbe) {
    ab.probeCooldown = 2;
  }
}

function runGpuSmoothedBezier(engine, solver, ab, a, ctrl, b, radius, opacity, baseColor, flowFactor, params, timeSec, pointAngle = null, isDab = false, pressure = 1.0) {
  const dx1 = ctrl.x - a.x;
  const dy1 = ctrl.y - a.y;
  const dx2 = b.x - ctrl.x;
  const dy2 = b.y - ctrl.y;
  const len1 = Math.hypot(dx1, dy1);
  const len2 = Math.hypot(dx2, dy2);

  let subSteps = 1;
  if (!isDab && len1 > 0.5 && len2 > 0.5) {
    const dot = (dx1 * dx2 + dy1 * dy2) / (len1 * len2);
    const angle = Math.acos(dot < -1 ? -1 : (dot > 1 ? 1 : dot));
    if (angle > 0.16) {
      subSteps = Math.min(4, Math.max(2, Math.ceil(angle / 0.20)));
    }
  }

  let minX = isDab ? b.x : Math.min(a.x, ctrl.x, b.x);
  let minY = isDab ? b.y : Math.min(a.y, ctrl.y, b.y);
  let maxX = isDab ? b.x : Math.max(a.x, ctrl.x, b.x);
  let maxY = isDab ? b.y : Math.max(a.y, ctrl.y, b.y);

  const pad = Math.ceil(radius * (1.12 + params.bloom * 0.35 + params.tipPour * 0.22)) + 16;
  const { bMinX, bMinY, bMaxX, bMaxY, segMaxY } = computeDripSimRange(ab, minX, minY, maxX, maxY, pad, params);
  trackAirSimBounds(ab, bMinX, bMinY, bMaxX, bMaxY);
  solver.beginStepBatch(engine, bMinX, bMinY, bMaxX, segMaxY);

  let prevPt = a;
  for (let i = 1; i <= subSteps; i++) {
    const t = i / subSteps;
    const invT = 1.0 - t;
    const nextPt = i === subSteps
      ? b
      : {
          x: invT * invT * a.x + 2.0 * invT * t * ctrl.x + t * t * b.x,
          y: invT * invT * a.y + 2.0 * invT * t * ctrl.y + t * t * b.y
        };
    const sDx = nextPt.x - prevPt.x;
    const sDy = nextPt.y - prevPt.y;
    const sL = Math.hypot(sDx, sDy);
    const dirX = sL > 0.0001 ? sDx / sL : (ab.prevDir ? ab.prevDir.x : 1.0);
    const dirY = sL > 0.0001 ? sDy / sL : (ab.prevDir ? ab.prevDir.y : 0.0);
    const followRad = resolveAirFollowAngle(ab, nextPt.x, nextPt.y, radius, isDab);
    const tipInfo = buildTipInfo(engine, dirX, dirY, params, pointAngle, isDab, pressure, followRad);
    solver.injectSegment(engine, prevPt, nextPt, radius, baseColor, opacity, flowFactor, params, timeSec + i * 0.015, tipInfo);
    ab.prevDir = { x: dirX, y: dirY };
    prevPt = nextPt;
  }

  finishAirGpuStep(engine, solver, ab, bMinX, bMinY, bMaxX, bMaxY, segMaxY, params);
  ab.time = timeSec + 0.06;
}

// ----------------------------------------------------
// PUBLIC ENGINE HOOKS
// ----------------------------------------------------
export function startAirPaintStroke(engine) {
  syncAirSettingsFromEngine(engine);
  const params = getNormalizedAirParams(engine, 0);
  const hasTip = prepareAirTipMaps(engine);

  const startP = (engine.strokePoints && engine.strokePoints.length > 0)
    ? engine.strokePoints[0]
    : { x: 0, y: 0, size: engine.brush.size, opacity: engine.brush.opacity, color: engine.brush.color, pressure: 1.0 };

  const baseColor = parseColor(startP.color || engine.brush.color);
  const radius = Math.max(3.0, (startP.size || engine.brush.size || 70) * 0.5);

  const solver = getGpuSolver(engine);
  if (solver) {
    solver.uploadTipMaps(hasTip ? _airTipRgbaBytes : null, TIP_RES, _preparedAirTipVersionCounter);
  }
  const useGpu = !!(solver && solver.beginStroke(engine, startP, params.wetness));

  const angleTracker = new FollowStrokeAngleTracker(0);
  angleTracker.resetAt(startP.x, startP.y, 0);

  engine.activeAirBrush = {
    useGpu,
    angleTracker,
    tiles: new Map(),
    streamers: [],
    p0: { x: startP.x, y: startP.y },
    p1: null,
    midPrev: { x: startP.x, y: startP.y },
    lastPos: { x: startP.x, y: startP.y },
    prevDir: null,
    totalDist: 0,
    time: (performance.now() * 0.001) % 100.0,
    hasPainted: false,
    radius,
    baseColor,
    lastOpacity: startP.opacity ?? engine.brush.opacity ?? 0.55,
    lastPressure: startP.pressure ?? 1.0,
    lastAngle: startP.angle ?? null,
    vFactor: 0,
    dripExtraDown: 0,
    dripReachY: -Infinity,
    probeCooldown: 0,
    simMinX: Infinity,
    simMinY: Infinity,
    simMaxX: -Infinity,
    simMaxY: -Infinity
  };
}

export function paintAirIncrementally(engine, j) {
  if (engine.perfMonitor) engine.perfMonitor.markPhase('air_step');
  if (!engine.isDrawing) return;
  const points = engine.strokePoints;
  if (j < 1 || j >= points.length) return;

  if (!engine.activeAirBrush) {
    startAirPaintStroke(engine);
  }
  const ab = engine.activeAirBrush;
  ab.hasPainted = true;

  const pPrev = points[j - 1];
  const p = points[j];

  const radius = Math.max(3.0, (p.size || engine.brush.size || 70) * 0.5);
  const opacity = p.opacity !== undefined ? p.opacity : (engine.brush.opacity ?? 0.55);
  const pressure = p.pressure !== undefined ? p.pressure : 1.0;
  const pointAngle = p.angle !== undefined ? p.angle : null;
  const isDab = !!p.isDab;
  const baseColor = parseColor(p.color || engine.brush.color);

  ab.radius = radius;
  ab.baseColor = baseColor;
  ab.lastOpacity = opacity;
  ab.lastPressure = pressure;
  ab.lastAngle = pointAngle;
  ab.vFactor = p.vFactor !== undefined ? p.vFactor : (ab.vFactor || 0);

  const dist = Math.hypot(p.x - pPrev.x, p.y - pPrev.y);
  if (dist > 450.0) {
    ab.p0 = { x: p.x, y: p.y };
    ab.p1 = null;
    ab.midPrev = { x: p.x, y: p.y };
    ab.lastPos = { x: p.x, y: p.y };
    ab.prevDir = null;
    ab.angleTracker?.resetAt(p.x, p.y);
    return;
  }

  if (ab.useGpu) {
    const solver = getGpuSolver(engine);
    if (solver && solver.active) {
      syncAirSettingsFromEngine(engine);
      const params = getNormalizedAirParams(engine, ab.vFactor);
      const effPressure = engine?.brush?.pressureEnabled ? pressure : 1.0;
      const pFlowInf = (airSettings.pressureFlow ?? 35) / 100.0;
      const pressFlowScale = 1.0 - pFlowInf + pFlowInf * effPressure;
      const effOpacity = Math.max(0.02, Math.min(1.0, opacity * effPressure));
      const flowFactor = Math.max(0.03, Math.min(1.0, (engine?.brush?.flow ?? 0.70) * pressFlowScale));

      if (isDab) {
        const sDx = p.x - pPrev.x;
        const sDy = p.y - pPrev.y;
        const sL = Math.hypot(sDx, sDy);
        const dirX = sL > 0.0001 ? sDx / sL : (ab.prevDir ? ab.prevDir.x : 1.0);
        const dirY = sL > 0.0001 ? sDy / sL : (ab.prevDir ? ab.prevDir.y : 0.0);
        ab.prevDir = { x: dirX, y: dirY };
        const followRad = resolveAirFollowAngle(ab, p.x, p.y, radius, true);
        const tipInfo = buildTipInfo(engine, dirX, dirY, params, pointAngle, true, effPressure, followRad);
        const pad = Math.ceil(radius * (1.12 + params.bloom * 0.35 + params.tipPour * 0.22)) + 16;
        const { bMinX, bMinY, bMaxX, bMaxY, segMaxY } = computeDripSimRange(ab, p.x, p.y, p.x, p.y, pad, params);
        trackAirSimBounds(ab, bMinX, bMinY, bMaxX, bMaxY);
        solver.beginStepBatch(engine, bMinX, bMinY, bMaxX, segMaxY);
        solver.injectSegment(engine, p, p, radius, baseColor, effOpacity, flowFactor, params, ab.time, tipInfo);
        finishAirGpuStep(engine, solver, ab, bMinX, bMinY, bMaxX, bMaxY, segMaxY, params);
        ab.time += 0.04;
        ab.p0 = { x: p.x, y: p.y };
        ab.p1 = null;
        ab.midPrev = { x: p.x, y: p.y };
      } else if (!ab.p1) {
        const mid = { x: (ab.p0.x + p.x) * 0.5, y: (ab.p0.y + p.y) * 0.5 };
        const sDx = mid.x - ab.p0.x;
        const sDy = mid.y - ab.p0.y;
        const sL = Math.hypot(sDx, sDy);
        const dirX = sL > 0.0001 ? sDx / sL : 1.0;
        const dirY = sL > 0.0001 ? sDy / sL : 0.0;
        ab.prevDir = { x: dirX, y: dirY };
        const followRad = resolveAirFollowAngle(ab, mid.x, mid.y, radius, false);
        const tipInfo = buildTipInfo(engine, dirX, dirY, params, pointAngle, false, effPressure, followRad);
        const pad = Math.ceil(radius * (1.12 + params.bloom * 0.35 + params.tipPour * 0.22)) + 16;
        const { bMinX, bMinY, bMaxX, bMaxY, segMaxY } = computeDripSimRange(
          ab,
          Math.min(ab.p0.x, mid.x),
          Math.min(ab.p0.y, mid.y),
          Math.max(ab.p0.x, mid.x),
          Math.max(ab.p0.y, mid.y),
          pad,
          params
        );
        trackAirSimBounds(ab, bMinX, bMinY, bMaxX, bMaxY);
        solver.beginStepBatch(engine, bMinX, bMinY, bMaxX, segMaxY);
        solver.injectSegment(engine, ab.p0, mid, radius, baseColor, effOpacity, flowFactor, params, ab.time, tipInfo);
        finishAirGpuStep(engine, solver, ab, bMinX, bMinY, bMaxX, bMaxY, segMaxY, params);
        ab.time += 0.04;
        ab.p1 = { x: p.x, y: p.y };
        ab.midPrev = mid;
      } else {
        const midNext = { x: (ab.p1.x + p.x) * 0.5, y: (ab.p1.y + p.y) * 0.5 };
        runGpuSmoothedBezier(engine, solver, ab, ab.midPrev, ab.p1, midNext, radius, effOpacity, baseColor, flowFactor, params, ab.time, pointAngle, false, effPressure);
        ab.p1 = { x: p.x, y: p.y };
        ab.midPrev = midNext;
      }

      ab.lastPos = { x: p.x, y: p.y };
      return;
    }
  }

  // CPU Fallback (if WebGL2 unavailable)
  if (isDab) {
    runAirStep(engine, ab, p, p, radius, opacity, baseColor, pressure, false, pointAngle, true);
    ab.p0 = { x: p.x, y: p.y };
    ab.p1 = null;
    ab.midPrev = { x: p.x, y: p.y };
  } else if (!ab.p1) {
    const mid = { x: (ab.p0.x + p.x) * 0.5, y: (ab.p0.y + p.y) * 0.5 };
    runAirStep(engine, ab, ab.p0, mid, radius, opacity, baseColor, pressure, false, pointAngle, false);
    ab.p1 = { x: p.x, y: p.y };
    ab.midPrev = mid;
  } else {
    const midNext = { x: (ab.p1.x + p.x) * 0.5, y: (ab.p1.y + p.y) * 0.5 };
    runSmoothedBezier(engine, ab, ab.midPrev, ab.p1, midNext, radius, opacity, baseColor, pressure, pointAngle, false);
    ab.p1 = { x: p.x, y: p.y };
    ab.midPrev = midNext;
  }

  ab.lastPos = { x: p.x, y: p.y };
}

export function endAirPaintStroke(engine) {
  const ab = engine.activeAirBrush;
  if (!ab) return;

  const p = ab.lastPos;
  const op = ab.lastOpacity ?? engine.brush.opacity ?? 0.55;
  const pr = ab.lastPressure ?? 1.0;
  const pAng = ab.lastAngle ?? null;

  if (ab.useGpu) {
    const solver = getGpuSolver(engine);
    if (solver && solver.active) {
      syncAirSettingsFromEngine(engine);
      const params = getNormalizedAirParams(engine, ab.vFactor || 0);
      const effPressure = engine?.brush?.pressureEnabled ? pr : 1.0;
      const pFlowInf = (airSettings.pressureFlow ?? 35) / 100.0;
      const pressFlowScale = 1.0 - pFlowInf + pFlowInf * effPressure;
      const effOpacity = Math.max(0.02, Math.min(1.0, op * effPressure));
      const flowFactor = Math.max(0.03, Math.min(1.0, (engine?.brush?.flow ?? 0.70) * pressFlowScale));

      if (!ab.hasPainted) {
        const dirX = ab.prevDir ? ab.prevDir.x : 1.0;
        const dirY = ab.prevDir ? ab.prevDir.y : 0.0;
        const followRad = resolveAirFollowAngle(ab, p.x, p.y, ab.radius, true);
        const tipInfo = buildTipInfo(engine, dirX, dirY, params, pAng, true, effPressure, followRad);
        const pad = Math.ceil(ab.radius * (1.12 + params.bloom * 0.35 + params.tipPour * 0.22)) + 16;
        const { bMinX, bMinY, bMaxX, bMaxY, segMaxY } = computeDripSimRange(ab, p.x, p.y, p.x, p.y, pad, params);
        trackAirSimBounds(ab, bMinX, bMinY, bMaxX, bMaxY);
        solver.beginStepBatch(engine, bMinX, bMinY, bMaxX, segMaxY);
        if (_hasAirTip) {
          solver.injectSegment(engine, p, p, ab.radius, ab.baseColor, effOpacity, flowFactor, params, ab.time, tipInfo);
        } else {
          const dabAngle = Math.random() * Math.PI * 2;
          const dabDist = Math.max(0.8, Math.min(2.5, ab.radius * 0.05));
          const dabTo = { x: p.x + Math.cos(dabAngle) * dabDist, y: p.y + Math.sin(dabAngle) * dabDist };
          solver.injectSegment(engine, p, dabTo, ab.radius, ab.baseColor, effOpacity, flowFactor, params, ab.time, tipInfo);
        }
        finishAirGpuStep(engine, solver, ab, bMinX, bMinY, bMaxX, bMaxY, segMaxY, params);
      } else if (ab.p1 && ab.midPrev) {
        const sDx = ab.p1.x - ab.midPrev.x;
        const sDy = ab.p1.y - ab.midPrev.y;
        const sL = Math.hypot(sDx, sDy);
        const dirX = sL > 0.0001 ? sDx / sL : (ab.prevDir ? ab.prevDir.x : 1.0);
        const dirY = sL > 0.0001 ? sDy / sL : (ab.prevDir ? ab.prevDir.y : 0.0);
        const followRad = resolveAirFollowAngle(ab, ab.p1.x, ab.p1.y, ab.radius, false);
        const tipInfo = buildTipInfo(engine, dirX, dirY, params, pAng, false, effPressure, followRad);
        const pad = Math.ceil(ab.radius * (1.12 + params.bloom * 0.35 + params.tipPour * 0.22)) + 16;
        const { bMinX, bMinY, bMaxX, bMaxY, segMaxY } = computeDripSimRange(
          ab,
          Math.min(ab.midPrev.x, ab.p1.x),
          Math.min(ab.midPrev.y, ab.p1.y),
          Math.max(ab.midPrev.x, ab.p1.x),
          Math.max(ab.midPrev.y, ab.p1.y),
          pad,
          params
        );
        trackAirSimBounds(ab, bMinX, bMinY, bMaxX, bMaxY);
        solver.beginStepBatch(engine, bMinX, bMinY, bMaxX, segMaxY);
        solver.injectSegment(engine, ab.midPrev, ab.p1, ab.radius, ab.baseColor, effOpacity, flowFactor, params, ab.time, tipInfo);
        finishAirGpuStep(engine, solver, ab, bMinX, bMinY, bMaxX, bMaxY, segMaxY, params);
      }

      if (params.backrun > 0.01 && params.gravityDrip <= 0.01 && Number.isFinite(ab.simMinX) && Number.isFinite(ab.simMaxX)) {
        const settleCount = Math.min(3, Math.max(1, Math.round(1 + params.backrun * 2.0)));
        const settleParams = { ...params, bloom: params.bloom * 0.25, streamFlow: params.streamFlow * 0.35 };
        const maxBlock = 840;
        const stepStride = 780;
        const sMinX = Math.floor(ab.simMinX);
        const sMinY = Math.floor(ab.simMinY);
        const sMaxX = Math.ceil(ab.simMaxX);
        const sMaxY = Math.ceil(ab.simMaxY);
        const settleBlocks = [];
        for (let bx = sMinX; bx < sMaxX; bx += stepStride) {
          const x1 = Math.min(sMaxX, bx + maxBlock);
          for (let by = sMinY; by < sMaxY; by += stepStride) {
            const y1 = Math.min(sMaxY, by + maxBlock);
            let overlaps = false;
            solver.activeTiles.forEach((t) => {
              if (!overlaps && t.dirty && t.wx + t.maxX >= bx - 8 && t.wx + t.minX <= x1 + 8 && t.wy + t.maxY >= by - 8 && t.wy + t.minY <= y1 + 8) {
                overlaps = true;
              }
            });
            if (overlaps) settleBlocks.push([bx, by, x1, y1]);
          }
        }
        for (let st = 0; st < settleCount; st++) {
          for (let bi = 0; bi < settleBlocks.length; bi++) {
            const blk = settleBlocks[bi];
            solver.solveAndFlowStep(engine, blk[0], blk[1], blk[2], blk[3], settleParams, 1.0);
          }
        }
      }

      solver.endStroke(engine, params);
      ab.tiles.clear();
      ab.streamers = [];
      engine.activeAirBrush = null;
      return;
    }
  }

  if (!ab.hasPainted) {
    if (_hasAirTip) {
      runAirStep(engine, ab, p, p, ab.radius, op, ab.baseColor, 1.0, false, pAng, true);
    } else {
      const dabAngle = Math.random() * Math.PI * 2;
      const dabDist = Math.max(0.8, Math.min(2.5, ab.radius * 0.05));
      const dabTo = { x: p.x + Math.cos(dabAngle) * dabDist, y: p.y + Math.sin(dabAngle) * dabDist };
      runAirStep(engine, ab, p, dabTo, ab.radius, op, ab.baseColor, 1.0, false, pAng, true);
    }
  } else if (ab.p1 && ab.midPrev) {
    // Flush final half-segment cleanly to exact pointerup coordinate
    runAirStep(engine, ab, ab.midPrev, ab.p1, ab.radius, op, ab.baseColor, pr, false, pAng, false);
  }

  // Smoothly coast & settle Navier-Stokes streams + wet capillary bleed without abrupt cuts (skip extra expansion on gravity drip)
  if (!airSettings.gravityDripEnabled) {
    const settleSteps = Math.min(6, Math.max(2, Math.round((airSettings.wetness / 100) * 5)));
    for (let s = 0; s < settleSteps; s++) {
      runAirStep(engine, ab, ab.lastPos, ab.lastPos, ab.radius, op, ab.baseColor, 1.0, true, pAng, false);
    }
  }

  ab.tiles.clear();
  ab.streamers = [];
  engine.activeAirBrush = null;
  engine.refresh();
}

export function clearAirParticles(engine = null) {
  if (engine && engine.gpuRenderer && engine.gpuRenderer.airSolver) {
    engine.gpuRenderer.airSolver.cancel(engine);
  }
  if (engine && engine.activeAirBrush) {
    if (engine.activeAirBrush.tiles) engine.activeAirBrush.tiles.clear();
    engine.activeAirBrush.streamers = [];
    engine.activeAirBrush = null;
  }
}

export function flushAirCaches(engine = null, prevProjId = null, options = {}) {
  clearAirParticles(engine);
  if (!options.keepWetCache) {
    if (prevProjId) {
      clearAirWetCacheForProject(engine, prevProjId);
    } else {
      _paperWetTiles.clear();
    }
  }
  if (_tileReadCanvas) { _tileReadCanvas.width = 0; _tileReadCanvas.height = 0; _tileReadCanvas = null; _tileReadCtx = null; }
  if (_outCanvas) { _outCanvas.width = 0; _outCanvas.height = 0; _outCanvas = null; _outCtx = null; _outImageData = null; }
  _scratchW = 0;
  _scratchH = 0;
  _patchPixels = new Uint8ClampedArray(0);
  _patchWater = new Float32Array(0);
  _patchVx = new Float32Array(0);
  _patchVy = new Float32Array(0);
  _patchDist = new Float32Array(0);
  _patchCover = new Float32Array(0);
  _patchSelMask = new Uint8Array(0);
  _outBufRGBA = new Uint8ClampedArray(0);
  _outBufWater = new Float32Array(0);
  _outBufVx = new Float32Array(0);
  _outBufVy = new Float32Array(0);
  _outBufDist = new Float32Array(0);
  _outBufCover = new Float32Array(0);
  _nsCap = 0;
  _nsU = new Float32Array(0); _nsV = new Float32Array(0);
  _nsU0 = new Float32Array(0); _nsV0 = new Float32Array(0);
  _nsDiv = new Float32Array(0); _nsP = new Float32Array(0); _nsOmega = new Float32Array(0);
  _nsW = new Float32Array(0); _nsW0 = new Float32Array(0);
  _nsPR = new Float32Array(0); _nsPG = new Float32Array(0); _nsPB = new Float32Array(0); _nsA = new Float32Array(0);
  _nsPR0 = new Float32Array(0); _nsPG0 = new Float32Array(0); _nsPB0 = new Float32Array(0); _nsA0 = new Float32Array(0);
  _nsDist = new Float32Array(0); _nsCov = new Float32Array(0); _nsNewCov = new Float32Array(0);
  _nsSel = new Uint8Array(0);
}
