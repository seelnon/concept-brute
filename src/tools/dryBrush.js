import { GpuDryBrushSolver } from './dryBrushGpu.js';
import { backupChunkRect } from '../engine/backupPool.js';
import { doesBoxIntersectSelection, applySelectionMaskToCtx, hasActivePaintMask } from './selection.js';
import { TOOLS } from '../constants.js';
import { FollowStrokeAngleTracker } from './followAngle.js';

/**
 * Dry Media Engine (Chalk, Charcoal, Graphite Pencil, Pastel, Wax Crayon)
 *
 * Standalone CPU manager + angular tuft wear/chipping system + Canvas2D fallback,
 * feeding angular cross-section segments (squares, triangles, and chipped dust shards)
 * into `GpuDryBrushSolver` (no Navier-Stokes, no Darcy flow, no Kubelka-Munk).
 */

export const DRY_PRESETS = {
  charcoal: {
    preset: 'charcoal',
    tuftShape: 'mix',
    pigmentLoad: 82,
    waxiness: 6,
    toothThreshold: 14,
    tipWearRate: 44,
    dustChipping: 64,
    knockAway: 32,
    drySmudge: 38,
    pressureGate: 18
  },
  graphite: {
    preset: 'graphite',
    tuftShape: 'mix',
    pigmentLoad: 10,
    waxiness: 36,
    toothThreshold: 10,
    tipWearRate: 28,
    dustChipping: 24,
    knockAway: 18,
    drySmudge: 34,
    pressureGate: 16
  },
  wax: {
    preset: 'wax',
    tuftShape: 'mix',
    pigmentLoad: 76,
    waxiness: 88,
    toothThreshold: 18,
    tipWearRate: 22,
    dustChipping: 4,
    knockAway: 12,
    drySmudge: 48,
    pressureGate: 14
  }
};

export function getDefaultDryToolConfigs() {
  return {
    charcoal: { ...DRY_PRESETS.charcoal },
    graphite: { ...DRY_PRESETS.graphite },
    wax: { ...DRY_PRESETS.wax }
  };
}

export const drySettings = {
  enabled: false,
  subTool: 'draw',         // 'draw' | 'smudge' | 'eraser'
  preset: 'charcoal',      // 'charcoal' | 'graphite' | 'wax'
  tuftShape: 'mix',        // 'square' | 'triangle' | 'mix'
  pigmentLoad: 82,         // 0..100 (Softness: low=8H hard/liny/resists wear, high=8B soft/crumbly/rich dark)
  waxiness: 6,             // 0..100 (0=charcoal/chalk, 45=graphite/pastel, 100=wax crayon)
  toothThreshold: 14,      // 0..100 -> mapped to physical 50..100% upper catch range
  tipWearRate: 44,         // 0..100 (edge flattening & depletion speed)
  dustChipping: 64,        // 0..100 (brittle dust shard emission, scales with tooth catch & softness)
  knockAway: 32,           // 0..100 (velocity-driven particle knock & contrasting ridge displacement)
  drySmudge: 38,           // 0..100 (draw tool velocity smear)
  drySmudgeToolAmount: 65, // 0..100 (unique pickup & smear strength for Dry Smudge tool)
  tufts: 24,               // 8..48
  pressureGate: 18,        // 0..100
  autoSharpen: false,      // auto-restore crisp angular edge at stroke start
  followStroke: false,
  tipAngle: 0,             // -180..180 deg
  useHeightmap: false,
  heightSource: 'surface'  // 'surface' | 'layer'
};

const TIP_SAMPLE_RES = 64;

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

let _tipSampleCanvas = null;
let _tipSampleCtx = null;

function extractTipCoordinates(tipCanvas) {
  if (!tipCanvas || !tipCanvas.width || !tipCanvas.height) return null;
  if (!_tipSampleCanvas) {
    _tipSampleCanvas = document.createElement('canvas');
    _tipSampleCanvas.width = TIP_SAMPLE_RES;
    _tipSampleCanvas.height = TIP_SAMPLE_RES;
    _tipSampleCtx = _tipSampleCanvas.getContext('2d', { willReadFrequently: true });
  }
  _tipSampleCtx.clearRect(0, 0, TIP_SAMPLE_RES, TIP_SAMPLE_RES);
  _tipSampleCtx.drawImage(tipCanvas, 0, 0, TIP_SAMPLE_RES, TIP_SAMPLE_RES);
  const data = _tipSampleCtx.getImageData(0, 0, TIP_SAMPLE_RES, TIP_SAMPLE_RES).data;

  const coords = [];
  let sumX = 0, sumY = 0, sumW = 0;
  for (let y = 0; y < TIP_SAMPLE_RES; y++) {
    for (let x = 0; x < TIP_SAMPLE_RES; x++) {
      const a = data[(y * TIP_SAMPLE_RES + x) * 4 + 3] / 255.0;
      if (a >= 0.14) {
        const nx = ((x + 0.5) / TIP_SAMPLE_RES) * 2.0 - 1.0;
        const ny = ((y + 0.5) / TIP_SAMPLE_RES) * 2.0 - 1.0;
        coords.push({ x: nx, y: ny, a });
        sumX += nx * a;
        sumY += ny * a;
        sumW += a;
      }
    }
  }
  if (coords.length < 4 || sumW <= 0) return null;
  const cx = sumX / sumW;
  const cy = sumY / sumW;
  let maxDist = 0.001;
  for (let i = 0; i < coords.length; i++) {
    const d = Math.hypot(coords[i].x - cx, coords[i].y - cy);
    if (d > maxDist) maxDist = d;
  }
  return { coords, cx, cy, maxDist };
}

class DryTuftBundle {
  constructor() {
    this.tufts = [];
    this.queuedTufts = [];
    this.sliceIndex = 0;
    this.avgWear = 0.0;
    this.remainingRatio = 1.0;
    this.lastDirX = 1.0;
    this.lastDirY = 0.0;
    this.hasPrevDir = false;
    this.dustCounter = 0;
    this._rngState = 0x9e3779b9;
    this._lastTipRef = null;
    this._lastTipVer = -1;
    this._lastCount = -1;
    this._lastCentered = false;
    this._extractedCache = null;
    this._previewDust = [];
    this.angleTracker = new FollowStrokeAngleTracker(0);

    this.rebuildTufts(24, null);
  }

  _nextRand() {
    let x = (this._rngState = (this._rngState + 0x6d2b79f5) | 0);
    x = Math.imul(x ^ (x >>> 15), 1 | x);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  }

  _buildSlice(targetCount, tipCanvas, sliceIdx, centeredMode = false) {
    const tipVer = tipCanvas ? (tipCanvas._tipVersion || 1) : 0;
    if (tipCanvas && (this._lastTipRef !== tipCanvas || this._lastTipVer !== tipVer)) {
      this._extractedCache = extractTipCoordinates(tipCanvas);
    } else if (!tipCanvas) {
      this._extractedCache = null;
    }

    const extracted = this._extractedCache;
    const rand = mulberry32(4242 + targetCount * 41 + tipVer * 89 + sliceIdx * 7919 + (centeredMode ? 131 : 0));
    const slice = [];

    if (extracted && extracted.coords.length >= 4) {
      const pool = extracted.coords;
      const selected = [];
      const selectedIdx = new Set();

      // Rotate seed offset per deeper slice so each layer reveals subtly fresh facets
      let bestSeedIdx = Math.floor(rand() * Math.min(pool.length, 32));
      let bestSeedDist = Infinity;
      for (let i = 0; i < pool.length; i++) {
        const d = Math.hypot(pool[i].x - extracted.cx, pool[i].y - extracted.cy);
        if (d < bestSeedDist + rand() * 0.08) {
          bestSeedDist = d;
          bestSeedIdx = i;
        }
      }
      selected.push(pool[bestSeedIdx]);
      selectedIdx.add(bestSeedIdx);

      const step = Math.max(1, Math.floor(pool.length / 260));
      while (selected.length < targetCount && selected.length < pool.length) {
        let bestIdx = -1;
        let bestMinD = -1;
        for (let i = 0; i < pool.length; i += step) {
          if (selectedIdx.has(i)) continue;
          const pt = pool[i];
          let minD = Infinity;
          for (let j = 0; j < selected.length; j++) {
            const d2 = (pt.x - selected[j].x) ** 2 + (pt.y - selected[j].y) ** 2;
            if (d2 < minD) minD = d2;
          }
          if (centeredMode) {
            const centerDist = Math.hypot(pt.x - extracted.cx, pt.y - extracted.cy);
            minD *= (1.35 - Math.min(0.85, centerDist * 0.65));
          }
          if (minD > bestMinD) {
            bestMinD = minD;
            bestIdx = i;
          }
        }
        if (bestIdx === -1) break;
        selected.push(pool[bestIdx]);
        selectedIdx.add(bestIdx);
      }

      const normScale = Math.max(0.25, extracted.maxDist);
      for (let i = 0; i < selected.length; i++) {
        const pt = selected[i];
        const jx = (rand() - 0.5) * (centeredMode ? 0.035 : 0.06);
        const jy = (rand() - 0.5) * (centeredMode ? 0.035 : 0.06);
        let dx = ((pt.x - extracted.cx) / normScale) * 0.88 + jx;
        let dy = ((pt.y - extracted.cy) / normScale) * 0.88 + jy;
        if (centeredMode) {
          const rr = Math.hypot(dx, dy);
          const pull = rr > 0.001 ? (Math.pow(Math.min(1.0, rr), 1.38) * 0.62) / rr : 0.62;
          dx *= pull;
          dy *= pull;
        }
        const bx = Math.max(-0.92, Math.min(0.92, dx));
        const by = Math.max(-0.92, Math.min(0.92, dy));
        const radialDist = Math.min(1.0, Math.hypot(bx, by));
        const initMat = 0.78 + 0.22 * rand();
        const coreBias = centeredMode ? (1.0 - Math.min(0.45, radialDist * 0.45)) : 1.0;
        slice.push({
          baseX: bx,
          baseY: by,
          curX: bx,
          curY: by,
          radialDist,
          zHeight: centeredMode
            ? Math.min(1.0, 0.34 + 0.66 * Math.pow(rand(), 0.65) * coreBias * (0.70 + 0.30 * pt.a))
            : (0.22 + 0.78 * Math.pow(rand(), 0.75) * (0.65 + 0.35 * pt.a)),
          alphaWeight: Math.max(0.36, pt.a),
          weight: 1.0,
          radiusScale: (0.14 + 0.10 * rand()) * (0.85 + 0.22 * pt.a) * (centeredMode ? 0.82 : 1.0),
          localAngle: (rand() - 0.5) * (centeredMode ? 0.42 : 0.65),
          shapeBias: rand() > 0.5 ? 1 : 0,
          wear: 0.0,
          material: initMat,
          maxMaterial: initMat,
          alive: true,
          touching: true,
          seed: rand()
        });
      }
    } else if (centeredMode) {
      // Concentrated precision graphite core: dense central cluster with soft radial taper
      const goldenAngle = 2.399963229728653;
      const sliceShiftX = (rand() - 0.5) * 0.06;
      const sliceShiftY = (rand() - 0.5) * 0.06;
      for (let i = 0; i < targetCount; i++) {
        const u = (i + 0.35 + (rand() - 0.5) * 0.32) / targetCount;
        const r = Math.pow(Math.max(0.0, Math.min(1.0, u)), 0.72) * 0.56;
        const theta = i * goldenAngle + sliceIdx * 1.17 + (rand() - 0.5) * 0.45;
        const bx = Math.max(-0.85, Math.min(0.85, Math.cos(theta) * r + sliceShiftX));
        const by = Math.max(-0.85, Math.min(0.85, Math.sin(theta) * r + sliceShiftY));
        const radialDist = Math.min(1.0, Math.hypot(bx, by));
        const initMat = 0.78 + 0.22 * rand();
        slice.push({
          baseX: bx,
          baseY: by,
          curX: bx,
          curY: by,
          radialDist,
          zHeight: Math.min(1.0, 0.32 + 0.68 * Math.pow(rand(), 0.62) * (1.05 - radialDist * 0.35)),
          alphaWeight: Math.min(1.0, 0.90 + 0.10 * (1.0 - radialDist)),
          weight: 1.0,
          radiusScale: (0.13 + 0.08 * rand()) * (1.0 - radialDist * 0.14),
          localAngle: (rand() - 0.5) * 0.36,
          shapeBias: ((i + sliceIdx) & 1),
          wear: 0.0,
          material: initMat,
          maxMaterial: initMat,
          alive: true,
          touching: true,
          seed: rand()
        });
      }
    } else {
      // Wild fractured charcoal/wax 2D cross-section slice inside rigid stick column
      const gridN = Math.ceil(Math.sqrt(targetCount));
      const sliceShiftX = (rand() - 0.5) * 0.16;
      const sliceShiftY = (rand() - 0.5) * 0.16;
      for (let i = 0; i < targetCount; i++) {
        const gx = ((i % gridN) + 0.5) / gridN * 2.0 - 1.0;
        const gy = (Math.floor(i / gridN) + 0.5) / gridN * 2.0 - 1.0;
        const bx = Math.max(-0.90, Math.min(0.90, gx * 0.74 + (rand() - 0.5) * 0.28 + sliceShiftX * 0.5));
        const by = Math.max(-0.90, Math.min(0.90, gy * 0.72 + (rand() - 0.5) * 0.28 + sliceShiftY * 0.5));
        const radialDist = Math.min(1.0, Math.max(Math.abs(bx), Math.abs(by)));
        const edgeBoost = 1.0 - radialDist * 0.10;
        const initMat = 0.76 + 0.24 * rand();
        slice.push({
          baseX: bx,
          baseY: by,
          curX: bx,
          curY: by,
          radialDist,
          zHeight: 0.20 + 0.80 * Math.pow(rand(), 0.72),
          alphaWeight: 0.84 + 0.16 * edgeBoost,
          weight: 1.0,
          radiusScale: (0.17 + 0.11 * rand()) * (1.0 - radialDist * 0.08),
          localAngle: (rand() - 0.5) * 0.48,
          shapeBias: ((i + sliceIdx) & 1),
          wear: 0.0,
          material: initMat,
          maxMaterial: initMat,
          alive: true,
          touching: true,
          seed: rand()
        });
      }
    }
    return slice;
  }

  rebuildTufts(count, tipCanvas) {
    const targetCount = Math.min(48, Math.max(8, Math.round(count || 24)));
    const tipVer = tipCanvas ? (tipCanvas._tipVersion || 1) : 0;
    const centeredMode = drySettings.preset === 'graphite';
    if (
      this._lastCount === targetCount &&
      this._lastTipRef === tipCanvas &&
      this._lastTipVer === tipVer &&
      this._lastCentered === centeredMode &&
      this.tufts.length === targetCount
    ) {
      return;
    }

    this._lastCount = targetCount;
    this._lastTipRef = tipCanvas;
    this._lastTipVer = tipVer;
    this._lastCentered = centeredMode;
    this.sliceIndex = 0;
    this.avgWear = 0.0;
    this.remainingRatio = 1.0;
    this.tufts = this._buildSlice(targetCount, tipCanvas, 0, centeredMode);
    this.queuedTufts = this._buildSlice(targetCount, tipCanvas, 1, centeredMode);
  }

  sharpen() {
    this.sliceIndex = 0;
    this.avgWear = 0.0;
    this.remainingRatio = 1.0;
    this.hasPrevDir = false;
    this._previewDust = [];
    this.angleTracker.reset(0);
    const targetCount = Math.max(8, this._lastCount || 24);
    const centeredMode = drySettings.preset === 'graphite';
    this._lastCentered = centeredMode;
    this.tufts = this._buildSlice(targetCount, this._lastTipRef, 0, centeredMode);
    this.queuedTufts = this._buildSlice(targetCount, this._lastTipRef, 1, centeredMode);
  }

  _promoteNextSlice() {
    const targetCount = Math.max(8, this._lastCount || this.tufts.length || 24);
    const centeredMode = drySettings.preset === 'graphite';
    this._lastCentered = centeredMode;
    this.sliceIndex += 1;
    if (this.queuedTufts && this.queuedTufts.length === targetCount) {
      this.tufts = this.queuedTufts;
    } else {
      this.tufts = this._buildSlice(targetCount, this._lastTipRef, this.sliceIndex, centeredMode);
    }
    this.queuedTufts = this._buildSlice(targetCount, this._lastTipRef, this.sliceIndex + 1, centeredMode);
    this.remainingRatio = 1.0;
  }

  _resolveShapeInt(t) {
    if (drySettings.tuftShape === 'triangle') return 1;
    if (drySettings.tuftShape === 'mix') return t.shapeBias;
    return 0;
  }

  buildSegments({
    fromX,
    fromY,
    toX,
    toY,
    sizePx,
    pressure,
    tiltX,
    tiltY,
    velX,
    velY,
    stepDist,
    engineAngleRad = 0
  }) {
    const segs = [];
    const tufts = this.tufts;
    const count = tufts.length;
    if (count === 0) return segs;

    const rBundle = Math.max(0.32, sizePx * 0.5);
    const velMag = Math.hypot(velX || 0, velY || 0);
    let dirX = this.lastDirX;
    let dirY = this.lastDirY;
    let turnX = 0.0;
    let turnY = 0.0;
    if (velMag > 0.05) {
      dirX = velX / velMag;
      dirY = velY / velMag;
      if (this.hasPrevDir) {
        turnX = dirX - this.lastDirX;
        turnY = dirY - this.lastDirY;
      }
      this.lastDirX = dirX;
      this.lastDirY = dirY;
      this.hasPrevDir = true;
    }
    const baseTipAngle = (drySettings.tipAngle || 0) * Math.PI / 180;
    let rotAngle = engineAngleRad + baseTipAngle;
    if (drySettings.followStroke) {
      const isTap = (fromX === toX && fromY === toY);
      const follow = this.angleTracker.update(toX, toY, rBundle, isTap);
      rotAngle = follow.angle + baseTipAngle;
    }
    this.lastRotAngle = rotAngle;
    const cosR = Math.cos(rotAngle);
    const sinR = Math.sin(rotAngle);

    const subTool = drySettings.subTool || 'draw';
    const isSmudgeTool = subTool === 'smudge';
    const isEraserTool = subTool === 'eraser';
    const isDrawTool = !isSmudgeTool && !isEraserTool;
    const isGraphite = isDrawTool && drySettings.preset === 'graphite';

    const press = Math.max(0.05, Math.min(1.0, pressure ?? 1.0));
    const softness = Math.max(0.0, Math.min(1.0, (drySettings.pigmentLoad ?? 82) / 100));
    // Doubled softness curve: 0% (8H) = old HB (0.50), 100% (8B) = 16B (2.00)
    const softDoubled = 0.50 + 1.50 * softness;
    const gateThresh = (drySettings.pressureGate ?? 18) / 100;
    const wearRate = (drySettings.tipWearRate ?? 44) / 100;
    const wax = (drySettings.waxiness ?? 6) / 100;
    const chipRate = (drySettings.dustChipping ?? 64) / 100;
    const knockAmt = (drySettings.knockAway ?? 32) / 100;
    // Slider 0..100% maps to physical upper range 50..100% (50% is the light low-catch floor, 100% is full catch)
    const rawTooth = Math.max(0.0, Math.min(1.0, (drySettings.toothThreshold ?? 14) / 100));
    const tooth = 0.50 + 0.50 * rawTooth;
    const brittle = Math.max(0.0, 1.0 - wax * 0.88);
    const effToothCatch = Math.min(
      1.0,
      tooth * (0.46 + 0.54 * press) + Math.max(0.0, press - 0.30) * 0.18 * tooth + Math.min(0.08, softDoubled * 0.04) * press * tooth
    );
    // 8H (low softness) & Graphite keep a tighter, more centered/precise cross-section; 8B spreads wider
    const softSpread = isDrawTool
      ? (isGraphite ? (0.64 + 0.22 * softness) : (0.78 + 0.30 * softness))
      : 0.92;
    const lineWidthMod = isDrawTool
      ? ((0.62 + 0.58 * softness) * (isGraphite ? 0.88 : 1.0))
      : 1.08;

    const tiltBiasX = Math.max(-0.92, Math.min(0.92, tiltX || 0));
    const tiltBiasY = Math.max(-0.92, Math.min(0.92, tiltY || 0));
    const tiltMag = Math.min(1.0, Math.hypot(tiltBiasX, tiltBiasY));
    const tiltSpreadX = 1.0 + Math.abs(tiltBiasX) * 0.34;
    const tiltSpreadY = 1.0 + Math.abs(tiltBiasY) * 0.34;
    const speedNorm = Math.min(1.8, velMag * 0.08);
    const countScale = Math.sqrt(24 / Math.max(8, count));
    const maxFacetHalf = Math.max(0.24, rBundle * 0.36 * lineWidthMod);
    const fitScale = Math.max(0.24, (1.0 - maxFacetHalf / Math.max(0.45, rBundle)) * softSpread);

    // Compute remaining intact material ratio -> softened layer progression tolerance (draw mode only)
    let matSum = 0.0;
    let maxMatSum = 0.0;
    let aliveCount = 0;
    for (let i = 0; i < count; i++) {
      const b = tufts[i];
      maxMatSum += b.maxMaterial || 1.0;
      if (b.alive && b.material > 0.008) {
        matSum += Math.max(0.0, b.material);
        aliveCount++;
      }
    }
    let remainingRatio = maxMatSum > 0.001 ? Math.max(0.0, matSum / maxMatSum) : 1.0;
    this.remainingRatio = remainingRatio;

    const layerMatFloor = 0.22 + 0.06 * brittle;
    const layerAliveFloor = 0.32 + 0.06 * brittle;
    if (isDrawTool && (aliveCount === 0 || (aliveCount / count) <= layerAliveFloor || remainingRatio <= layerMatFloor)) {
      this._promoteNextSlice();
      matSum = 0.0;
      maxMatSum = 0.0;
      aliveCount = tufts.length;
      for (let i = 0; i < tufts.length; i++) {
        matSum += tufts[i].material;
        maxMatSum += tufts[i].maxMaterial;
      }
      remainingRatio = maxMatSum > 0.001 ? (matSum / maxMatSum) : 1.0;
      this.remainingRatio = remainingRatio;
    }

    // Less material remaining = less structural resistance under same force -> stress spikes!
    const areaStressAmp = isDrawTool ? Math.min(3.5, 1.0 / Math.pow(Math.max(0.22, remainingRatio), 0.78)) : 1.0;
    let wearSum = 0;
    let touchingCount = 0;
    const newDust = [];

    for (let i = 0; i < tufts.length; i++) {
      const b = tufts[i];
      if (isDrawTool && !b.alive) {
        b.touching = false;
        b.weight = 0.0;
        continue;
      }

      // Rigid stick cross-section (hard coal barely spreads; fits strictly within rBundle)
      const activeWear = isDrawTool ? b.wear : 0.0;
      const rigidSpread = 1.0 + activeWear * 0.05;
      let lx = b.baseX * rigidSpread * tiltSpreadX * fitScale;
      let ly = b.baseY * rigidSpread * tiltSpreadY * fitScale;
      if (drySettings.tuftShape === 'triangle' && !this._lastTipRef) {
        const wedgeTaper = Math.max(0.24, (ly / Math.max(0.25, fitScale) + 1.05) * 0.52);
        lx *= wedgeTaper;
      }
      if (isDrawTool) {
        b.curX = lx / Math.max(0.25, fitScale);
        b.curY = ly / Math.max(0.25, fitScale);
      }

      const rx = lx * cosR - ly * sinR;
      const ry = lx * sinR + ly * cosR;

      // Rigid stick tilt contact + lifted heel cutoff
      const tiltDot = rx * tiltBiasX + ry * tiltBiasY;
      if (tiltMag > 0.14 && tiltDot < -0.58 * (1.0 - press * 0.42)) {
        if (isDrawTool) {
          b.touching = false;
          b.weight = 0.0;
          wearSum += b.wear;
        }
        continue;
      }

      const tiltContact = tiltMag > 0.06 ? Math.max(0.20, Math.min(1.85, 0.90 + tiltDot * 1.12)) : 1.0;
      let segGain = 1.0;

      if (isDrawTool) {
        // Probabilistic bristle catch: height sets probability rather than a rigid wall
        const zReach = Math.min(1.0, (0.10 + 0.62 * effToothCatch + 0.14 * press * tooth + 0.16 * wax) * Math.min(1.25, tiltContact) + b.wear * 0.10);
        const zHeight = b.zHeight ?? 0.8;
        const catchMargin = zHeight - (1.0 - zReach);
        const catchProb = catchMargin >= 0.16
          ? 0.97
          : (catchMargin <= -0.16 ? 0.05 : Math.max(0.05, Math.min(0.97, 0.50 + catchMargin / 0.32)));
        const organicWave = 0.5 + 0.5 * Math.sin(b.seed * 41.3 + toX * 0.09 + toY * 0.07 + i * 2.17);
        const catchSample = 0.58 * organicWave + 0.42 * this._nextRand();
        if (catchSample > catchProb) {
          b.touching = false;
          b.weight = 0.0;
          wearSum += b.wear;
          continue;
        }
        b.touching = true;
        touchingCount++;

        const edgeGate = Math.max(0.0, (b.radialDist - (1.0 - gateThresh)) / Math.max(0.05, gateThresh));
        const pContact = Math.max(0.22, Math.min(1.0, (press - edgeGate * 0.30) / Math.max(0.22, 1.0 - edgeGate * 0.30)));
        const toothBite = Math.max(0.32, Math.min(1.0, catchMargin * 2.2 + 0.48));
        const matRatio = Math.max(0.0, Math.min(1.0, b.material / Math.max(0.01, b.maxMaterial || 1.0)));
        const depletionFade = 0.22 + 0.78 * Math.pow(matRatio, 0.78);
        b.weight = Math.max(0.0, Math.min(1.0, b.alphaWeight * (0.42 + 0.58 * pContact) * (0.46 + 0.54 * toothBite) * Math.min(1.25, tiltContact) * depletionFade));
        segGain = b.weight;

        const leadDot = rx * dirX + ry * dirY;
        const turnDot = rx * turnX + ry * turnY;
        const inertiaStress = Math.max(0.45, Math.min(2.1, 1.0 + leadDot * (0.34 + 0.58 * speedNorm) + turnDot * 0.90));

        const offX = rx * rBundle;
        const offY = ry * rBundle;
        const x0 = fromX + offX;
        const y0 = fromY + offY;
        const x1 = toX + offX;
        const y1 = toY + offY;

        const rawHalf = Math.max(0.24, rBundle * b.radiusScale * countScale * (0.72 + 0.30 * press) * lineWidthMod);
        const baseHalf = Math.min(rawHalf, maxFacetHalf);
        const shapeMode = this._resolveShapeInt(b);
        const halfW = baseHalf * (shapeMode === 0 ? 1.02 : 0.90) * (1.0 + tiltMag * 0.14);
        const halfH = baseHalf * (shapeMode === 0 ? 0.86 : 0.88);

        segs.push({
          x0,
          y0,
          x1,
          y1,
          halfW,
          halfH,
          angleRad: rotAngle + b.localAngle,
          wearFlat: b.wear,
          pressure: press,
          gain: segGain,
          shapeMode,
          seed: b.seed
        });

        // Physical material consumption & wild stochastic fracture
        if (stepDist > 0.25) {
          const localStress = press * tiltContact * inertiaStress * areaStressAmp;

          // 1. Probabilistic friction-driven abrasive wear: stronger tooth catch bite creates higher friction & organic depletion
          const softWearMod = 0.55 + 1.05 * softness;
          const catchFriction = 0.16 + 1.08 * effToothCatch * toothBite;
          const wearProbMod = 0.42 + 1.16 * this._nextRand();
          const wearConsume = wearRate <= 0.005
            ? 0.0
            : (stepDist / Math.max(16, rBundle * 3.8)) *
              wearRate *
              softWearMod *
              (0.28 + 0.72 * localStress) *
              catchFriction *
              wearProbMod *
              0.26;
          b.wear = Math.min(1.0, b.wear + wearConsume * 1.45);
          b.material = Math.max(0.0, b.material - wearConsume);

          // 2. Brittle fracture: more tooth catch + softer lead (8B) = more dust chipping;
          //    harder lead (8H) = harder to break.
          let didChip = false;
          if (chipRate > 0.03 && brittle > 0.04) {
            const catchIntensity = Math.min(1.0, effToothCatch * (0.45 + 0.75 * toothBite));
            const softBreak = 0.45 + 1.20 * Math.pow(softness, 1.08);
            const hazard =
              (stepDist / Math.max(8, rBundle * 2.2)) *
              chipRate *
              brittle *
              softBreak *
              (0.12 + 1.18 * catchIntensity) *
              Math.pow(Math.max(0.15, localStress), 1.25) *
              0.18;
            const pChip = 1.0 - Math.exp(-Math.min(0.72, hazard));
            if (this._nextRand() < pChip) {
              didChip = true;
              b.alive = false;
              b.touching = false;
              b.material = 0.0;
              aliveCount--;

              // Shatter the fractured bristle piece into a burst of tiny micro-dust specks
              let kVecX = dirX * (0.85 + 0.80 * speedNorm) + rx * 0.90 + tiltBiasX * 0.75 + turnX * 0.85;
              let kVecY = dirY * (0.85 + 0.80 * speedNorm) + ry * 0.90 + tiltBiasY * 0.75 + turnY * 0.85;
              const kLen = Math.hypot(kVecX, kVecY);
              if (kLen > 0.001) {
                kVecX /= kLen;
                kVecY /= kLen;
              } else {
                kVecX = dirX;
                kVecY = dirY;
              }
              const baseKnockAngle = Math.atan2(kVecY, kVecX);
              const velKnock = 0.28 + 1.15 * speedNorm;
              const knockThrowScale = (0.22 + 1.45 * knockAmt) * velKnock * Math.max(0.8, rBundle);
              const shardCount = Math.max(
                3,
                Math.min(
                  8,
                  Math.round(3 + (chipRate * 2.5 + softness * 1.5 + knockAmt * 1.5 + speedNorm * 0.8) * (0.5 + 0.6 * this._nextRand()))
                )
              );
              const sprayCone = 0.90 + 0.85 * knockAmt;

              for (let sk = 0; sk < shardCount; sk++) {
                const r1 = this._nextRand();
                const r2 = this._nextRand();
                const r3 = this._nextRand();
                const scatterAng = baseKnockAngle + (r2 - 0.5) * sprayCone;
                const kDirX = Math.cos(scatterAng);
                const kDirY = Math.sin(scatterAng);
                const distSpread = (0.18 + 0.95 * r1) * (sk === 0 ? 0.65 : (0.75 + 0.65 * r3));
                const throwDist = knockThrowScale * distSpread;
                const sx0 = x1 + kDirX * throwDist + (r3 - 0.5) * Math.min(3.0, rBundle * 0.25);
                const sy0 = y1 + kDirY * throwDist + (r1 - 0.5) * Math.min(3.0, rBundle * 0.25);
                const sizeLimit = sk === 0 ? 1.25 : 0.88;
                const dustSize = Math.max(0.24, Math.min(sizeLimit, 0.24 + r1 * (sk === 0 ? 0.95 : 0.64)));
                const skidLen = dustSize * (0.22 + 0.85 * knockAmt * (0.25 + 0.85 * speedNorm));

                segs.push({
                  x0: sx0,
                  y0: sy0,
                  x1: sx0 + kDirX * skidLen,
                  y1: sy0 + kDirY * skidLen,
                  halfW: dustSize,
                  halfH: dustSize * (0.62 + 0.34 * r2),
                  angleRad: scatterAng + (r2 - 0.5) * 1.1,
                  wearFlat: 0.08,
                  pressure: press,
                  gain: Math.min(
                    0.85,
                    press * b.alphaWeight * (0.32 + 0.68 * chipRate) * brittle * (0.42 + 0.58 * softness) * (0.55 + 0.45 * r3)
                  ),
                  shapeMode: 3, // Shattered micro-dust fleck
                  seed: r1
                });

                if (sk < 2 && newDust.length < 24) {
                  newDust.push({
                    x: Math.max(-1.18, Math.min(1.18, b.curX + kDirX * (0.14 + 0.26 * knockAmt) * distSpread)),
                    y: Math.max(-1.18, Math.min(1.18, b.curY + kDirY * (0.14 + 0.26 * knockAmt) * distSpread)),
                    r: 0.65 + r2 * 0.75
                  });
                }
              }
            }
          }

          // Once a bristle wears down past threshold, mark it worn/fractured so the layer progresses cleanly
          if (!didChip && b.material <= 0.04) {
            b.material = 0.0;
            b.alive = false;
            b.touching = false;
            b.weight = 0.0;
            aliveCount--;
          }
        }

        wearSum += b.wear;
      } else {
        // Non-depleting Dry Smudge Stump / Dry Eraser segment emission
        touchingCount++;
        const radialSoft = Math.max(0.35, 1.0 - b.radialDist * 0.28);
        segGain = Math.max(
          0.25,
          Math.min(1.0, b.alphaWeight * (isSmudgeTool ? (0.45 + 0.55 * press) : (0.35 + 0.65 * press)) * radialSoft * Math.min(1.2, tiltContact))
        );

        const offX = rx * rBundle;
        const offY = ry * rBundle;
        const rawHalf = Math.max(0.32, rBundle * b.radiusScale * countScale * (0.78 + 0.28 * press) * (isSmudgeTool ? 1.16 : 1.06));
        const baseHalf = Math.min(rawHalf, Math.max(0.35, rBundle * 0.44));
        const shapeMode = this._resolveShapeInt(b);
        segs.push({
          x0: fromX + offX,
          y0: fromY + offY,
          x1: toX + offX,
          y1: toY + offY,
          halfW: baseHalf * (shapeMode === 0 ? 1.04 : 0.94),
          halfH: baseHalf * 0.90,
          angleRad: rotAngle + b.localAngle,
          wearFlat: 0.0,
          pressure: press,
          gain: segGain,
          shapeMode,
          seed: b.seed
        });
      }
    }

    if (isDrawTool) {
      // Re-evaluate post-step remaining ratio & promote next layer cleanly if tolerance threshold is crossed
      let postMatSum = 0.0;
      let postMaxSum = 0.0;
      let postAlive = 0;
      for (let i = 0; i < tufts.length; i++) {
        postMaxSum += tufts[i].maxMaterial || 1.0;
        if (tufts[i].alive && tufts[i].material > 0.04) {
          postMatSum += Math.max(0.0, tufts[i].material);
          postAlive++;
        }
      }
      this.remainingRatio = postMaxSum > 0.001 ? Math.max(0.0, postMatSum / postMaxSum) : 1.0;
      if (
        postAlive === 0 ||
        (postAlive / tufts.length) <= layerAliveFloor ||
        this.remainingRatio <= layerMatFloor ||
        (touchingCount === 0 && stepDist > 0.5 && this.remainingRatio < 0.52)
      ) {
        this._promoteNextSlice();
      }

      if (newDust.length > 0) {
        this._previewDust = newDust;
      } else if (this._previewDust.length > 0 && stepDist > 2.0) {
        this._previewDust.length = Math.max(0, this._previewDust.length - 2);
      }

      this.avgWear = wearSum / Math.max(1, tufts.length);
    }
    return segs;
  }
}

const _dryBundle = new DryTuftBundle();
let _lastKnownTip = null;
let _lastRawPt = null;
let _lastMidPt = null;
let _lastStrokeTime = 0;
let _lastPreviewTime = 0;
let _cpuActiveStroke = false;

export function syncDrySettingsFromTip(tipSettings, enabledOverride = null) {
  if (!tipSettings) return;
  if (enabledOverride !== null && enabledOverride !== undefined) {
    drySettings.enabled = !!enabledOverride;
  } else if (tipSettings.sumiDryMediaMode !== undefined) {
    drySettings.enabled = !!tipSettings.sumiDryMediaMode;
  }
  drySettings.subTool = tipSettings.drySubTool || 'draw';
  const rawPreset = tipSettings.dryPreset || 'charcoal';
  drySettings.preset = rawPreset === 'chalk' ? 'charcoal' : rawPreset;
  drySettings.tuftShape = tipSettings.dryTuftShape || 'mix';
  drySettings.pigmentLoad = tipSettings.dryPigmentLoad ?? 82;
  drySettings.waxiness = tipSettings.dryWaxiness ?? 6;
  drySettings.toothThreshold = tipSettings.dryToothThreshold ?? 14;
  drySettings.tipWearRate = tipSettings.dryTipWearRate ?? 44;
  drySettings.dustChipping = tipSettings.dryDustChipping ?? 64;
  drySettings.knockAway = tipSettings.dryKnockAway ?? 32;
  drySettings.drySmudge = tipSettings.drySmudge ?? 38;
  drySettings.drySmudgeToolAmount = tipSettings.drySmudgeToolAmount ?? 65;
  drySettings.tufts = tipSettings.sumiBristles ?? 24;
  drySettings.pressureGate = tipSettings.sumiPressureGate ?? 18;
  drySettings.autoSharpen = !!tipSettings.dryAutoSharpen;
  drySettings.followStroke = !!tipSettings.sumiFollowStroke;
  drySettings.tipAngle = tipSettings.sumiTipAngle ?? 0;
  drySettings.useHeightmap = !!tipSettings.sumiUseHeightmap;
  drySettings.heightSource = tipSettings.sumiHeightSource || 'surface';
}

export function renderDryBristlePreview(engine = null) {
  const canvas = document.getElementById('sumi-bristle-preview');
  const stateEl = document.getElementById('sumi-bristle-state');
  const remPct = Math.max(0, Math.min(100, Math.round((_dryBundle.remainingRatio ?? 1.0) * 100)));
  const sliceNum = (_dryBundle.sliceIndex || 0) + 1;
  const subTool = drySettings.subTool || 'draw';
  if (stateEl) {
    if (subTool === 'smudge') {
      stateEl.innerText = 'DRY SMUDGE';
    } else if (subTool === 'eraser') {
      stateEl.innerText = 'DRY ERASER';
    } else {
      const modeTag = (drySettings.waxiness >= 65) ? 'WAX' : (drySettings.waxiness >= 30 ? 'GRAPHITE' : 'CHARCOAL');
      stateEl.innerText = `${modeTag} L${sliceNum} · ${remPct}%`;
    }
  }
  if (!canvas) return;

  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.fillStyle = '#f8f7f2';
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = '#d4d0c5';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(w * 0.5, 4);
  ctx.lineTo(w * 0.5, h - 4);
  ctx.moveTo(4, h * 0.5);
  ctx.lineTo(w - 4, h * 0.5);
  ctx.stroke();

  const cx = w * 0.5;
  const cy = h * 0.5;
  const rad = Math.min(w, h) * 0.35;
  const rotOffset = (!drySettings.followStroke ? ((drySettings.tipAngle || 0) * Math.PI / 180) : 0) + (engine?.rotation || 0);
  const isDrawTool = subTool !== 'smudge' && subTool !== 'eraser';

  // 1. Faintly render queued next slice waiting underneath (draw mode)
  if (isDrawTool) {
    const queued = _dryBundle.queuedTufts || [];
    for (let i = 0; i < queued.length; i++) {
      const q = queued[i];
      const px = cx + q.baseX * rad + 2;
      const py = cy + q.baseY * rad + 2;
      const pr = Math.max(1.6, q.radiusScale * rad * 0.52);
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(q.localAngle + rotOffset);
      ctx.fillStyle = 'rgba(120, 118, 110, 0.14)';
      ctx.fillRect(-pr, -pr * 0.88, pr * 2, pr * 1.76);
      ctx.restore();
    }
  }

  // 2. Render active slice: broken/chipped voids as dashed outlines, intact bristles solid
  const tufts = _dryBundle.tufts;
  const shade = subTool === 'smudge'
    ? 92
    : (subTool === 'eraser' ? 148 : (drySettings.waxiness >= 65 ? 36 : (drySettings.waxiness >= 30 ? 55 : 20)));
  for (let i = 0; i < tufts.length; i++) {
    const b = tufts[i];
    const px = cx + (isDrawTool ? (b.curX ?? b.baseX) : b.baseX) * rad;
    const py = cy + (isDrawTool ? (b.curY ?? b.baseY) : b.baseY) * rad;
    const pr = Math.max(1.8, b.radiusScale * rad * 0.56);
    const wearFlat = isDrawTool ? (b.wear || 0) : 0;
    const ang = b.localAngle + rotOffset;

    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(ang);
    const shape = _dryBundle._resolveShapeInt(b);
    const hw = shape === 1 ? pr * (1.05 + wearFlat * 0.45) : pr * (1.0 + wearFlat * 0.58);
    const hh = shape === 1 ? pr * 0.85 : pr * (0.88 - wearFlat * 0.14);

    if (isDrawTool && !b.alive) {
      // Chipped / missing bristle (gone from current contact plane)
      ctx.strokeStyle = 'rgba(140, 60, 45, 0.35)';
      ctx.lineWidth = 0.8;
      ctx.setLineDash([2, 2]);
      ctx.strokeRect(-hw * 0.85, -hh * 0.85, hw * 1.7, hh * 1.7);
      ctx.restore();
      continue;
    }

    const alpha = !isDrawTool
      ? (subTool === 'eraser' ? 0.55 : 0.72)
      : (!b.touching
          ? 0.22
          : Math.max(0.35, Math.min(0.96, 0.42 + 0.52 * (b.weight ?? 1.0) * Math.max(0.35, b.material ?? 1.0))));
    ctx.fillStyle = `rgba(${shade}, ${shade}, ${shade + 4}, ${alpha.toFixed(2)})`;

    if (shape === 1) {
      const topY = -pr * (0.95 - wearFlat * 0.48);
      const botY = pr * 0.85;
      ctx.beginPath();
      ctx.moveTo(-hw * (0.2 + wearFlat * 0.45), topY);
      ctx.lineTo(hw * (0.2 + wearFlat * 0.45), topY);
      ctx.lineTo(hw, botY);
      ctx.lineTo(-hw, botY);
      ctx.closePath();
      ctx.fill();
    } else {
      ctx.fillRect(-hw, -hh, hw * 2, hh * 2);
    }
    ctx.restore();
  }

  // 3. Draw recent fractured dust shards (draw mode)
  if (isDrawTool) {
    const dust = _dryBundle._previewDust;
    if (dust && dust.length > 0) {
      ctx.fillStyle = 'rgba(28, 28, 32, 0.65)';
      for (let i = 0; i < dust.length; i++) {
        const d = dust[i];
        ctx.fillRect(cx + d.x * rad, cy + d.y * rad, d.r, d.r);
      }
    }
  }
}

export function syncDryTip(engine) {
  _lastKnownTip = engine?.brush?.tip || _lastKnownTip || null;
  _dryBundle.rebuildTufts(drySettings.tufts, _lastKnownTip);
  if (drySettings.enabled) {
    renderDryBristlePreview(engine);
  }
}

export function sharpenDryTool(engine) {
  _lastKnownTip = engine?.brush?.tip || _lastKnownTip || null;
  _dryBundle.rebuildTufts(drySettings.tufts, _lastKnownTip);
  _dryBundle.sharpen();
  renderDryBristlePreview(engine);
}

export function applyDryMediaPreset(app, presetName) {
  const normalized = presetName === 'chalk' ? 'charcoal' : presetName;
  const basePreset = DRY_PRESETS[normalized];
  if (!basePreset || !app) return;
  if (app.activeTool !== TOOLS.DRY && app.setTool) {
    app.setTool(TOOLS.DRY);
  }
  const curTs = app.getCurrentTipSettings?.();
  const sumiToolSettings = app.brushSettings?.[app.activeTool];
  const savedCfg =
    curTs?.dryToolConfigs?.[normalized] ||
    sumiToolSettings?.dryToolConfigs?.[normalized] ||
    null;
  const cfg = savedCfg ? { ...basePreset, ...savedCfg, preset: normalized } : basePreset;

  const entries = Object.entries({
    drySubTool: 'draw',
    dryPreset: cfg.preset,
    dryTuftShape: cfg.tuftShape,
    dryPigmentLoad: cfg.pigmentLoad,
    dryWaxiness: cfg.waxiness,
    dryToothThreshold: cfg.toothThreshold,
    dryTipWearRate: cfg.tipWearRate,
    dryDustChipping: cfg.dustChipping,
    dryKnockAway: cfg.knockAway,
    drySmudge: cfg.drySmudge,
    sumiPressureGate: cfg.pressureGate
  });
  for (let i = 0; i < entries.length; i++) {
    app.updateActiveSetting(entries[i][0], entries[i][1], null, i < entries.length - 1);
  }
  const ts = app.getCurrentTipSettings?.();
  if (ts) syncDrySettingsFromTip(ts, true);
  if (app.engine) {
    syncDryTip(app.engine);
  }
  updateDryMediaUI(app);
}

export function updateDryMediaUI(app) {
  const activeTool = app?.activeTool;
  const isDry = activeTool
    ? (activeTool === TOOLS.DRY || (activeTool === TOOLS.SUMI && !!drySettings.enabled))
    : !!drySettings.enabled;
  const isSumiOrDry = activeTool === TOOLS.SUMI || activeTool === TOOLS.DRY;
  if (isSumiOrDry) {
    drySettings.enabled = isDry;
    const topSumiBtn = document.getElementById('btn-sumi');
    const topDryBtn = document.getElementById('btn-dry');
    if (topSumiBtn) topSumiBtn.classList.toggle('active-tool', !isDry);
    if (topDryBtn) topDryBtn.classList.toggle('active-tool', isDry);
  }
  const titleEl = document.querySelector('#panel-sumi .panel-title');
  if (titleEl) {
    titleEl.innerText = isDry ? 'DRY MEDIA // CHARCOAL·WAX' : 'SUMI-E INK';
  }
  const btnDryNow = document.getElementById('btn-sumi-dry-now');
  if (btnDryNow) {
    btnDryNow.classList.toggle('active-btn', isDry);
    btnDryNow.innerText = isDry ? 'DRY ON' : 'DRY';
  }
  const btnReDip = document.getElementById('btn-sumi-redip');
  if (btnReDip) {
    btnReDip.innerText = isDry ? 'SHARPEN' : 'RE-DIP';
    btnReDip.title = isDry ? 'Sharpen charcoal / pencil / crayon edges (reset tip wear)' : 'Re-dip brush in ink';
  }
  const btnAuto = document.getElementById('btn-sumi-auto-redip');
  if (btnAuto) {
    if (isDry) {
      btnAuto.classList.toggle('active-btn', !!drySettings.autoSharpen);
      btnAuto.innerText = drySettings.autoSharpen ? 'AUTO SHARP' : 'KEEP WEAR';
    } else {
      const ts = app?.getCurrentTipSettings?.();
      const autoDip = ts ? (ts.sumiAutoReDip !== undefined ? !!ts.sumiAutoReDip : true) : true;
      btnAuto.classList.toggle('active-btn', autoDip);
      btnAuto.innerText = autoDip ? 'AUTO DIP' : 'MANUAL DIP';
    }
  }

  const wetControls = document.getElementById('sumi-wet-controls');
  const wetSolverBox = document.getElementById('sumi-wet-solver-box');
  const dryControls = document.getElementById('sumi-dry-controls');
  const wetSubRow = document.getElementById('sumi-wet-subtools');
  const drySubRow = document.getElementById('sumi-dry-subtools');
  if (wetControls) wetControls.style.display = isDry ? 'none' : 'flex';
  if (wetSolverBox) wetSolverBox.style.display = isDry ? 'none' : 'flex';
  if (dryControls) dryControls.style.display = isDry ? 'flex' : 'none';
  if (wetSubRow) wetSubRow.style.display = isDry ? 'none' : 'grid';
  if (drySubRow) drySubRow.style.display = isDry ? 'grid' : 'none';

  // Sidebar & Advanced category visibility sync
  const spanCtrl = document.getElementById('sumi-span-control');
  const bristlesCtrl = document.getElementById('sumi-bristles-control');
  const splitCtrl = document.getElementById('sumi-split-control');
  const dryLoadCtrl = document.getElementById('dry-load-control');
  const dryToothCtrl = document.getElementById('dry-tooth-control');
  if (spanCtrl) spanCtrl.style.display = (isSumiOrDry && !isDry) ? 'block' : 'none';
  if (bristlesCtrl) bristlesCtrl.style.display = isSumiOrDry ? 'block' : 'none';
  if (splitCtrl) splitCtrl.style.display = (isSumiOrDry && !isDry) ? 'block' : 'none';
  if (dryLoadCtrl) dryLoadCtrl.style.display = (isSumiOrDry && isDry) ? 'block' : 'none';
  if (dryToothCtrl) dryToothCtrl.style.display = (isSumiOrDry && isDry) ? 'block' : 'none';

  const catSumiBrush = document.getElementById('cat-sumi-brush');
  const catSumiPaper = document.getElementById('cat-sumi-paper');
  const catDryMedia = document.getElementById('cat-dry-media');
  if (isSumiOrDry) {
    if (catSumiBrush) catSumiBrush.style.display = isDry ? 'none' : 'block';
    if (catSumiPaper) catSumiPaper.style.display = isDry ? 'none' : 'block';
    if (catDryMedia) catDryMedia.style.display = isDry ? 'block' : 'none';
  } else if (catDryMedia) {
    catDryMedia.style.display = 'none';
  }

  const advTitle = document.querySelector('#panel-advanced-brush .panel-title');
  if (advTitle && isSumiOrDry) {
    advTitle.innerText = isDry ? 'ADVANCED DRY MEDIA' : 'ADVANCED SUMI-E';
  }

  if (isDry) {
    const syncSlider = (id, valId, val, unit = '%') => {
      const s = document.getElementById(id);
      if (s) s.value = val;
      const v = document.getElementById(valId);
      if (v) v.innerText = `${Math.round(val)}${unit}`;
    };
    syncSlider('slider-dry-load', 'val-dry-load', drySettings.pigmentLoad, '%');
    syncSlider('slider-dry-wax', 'val-dry-wax', drySettings.waxiness, '%');
    syncSlider('slider-dry-tooth', 'val-dry-tooth', drySettings.toothThreshold, '%');
    syncSlider('slider-dry-wear', 'val-dry-wear', drySettings.tipWearRate, '%');
    syncSlider('slider-dry-chip', 'val-dry-chip', drySettings.dustChipping, '%');
    syncSlider('slider-dry-knock', 'val-dry-knock', drySettings.knockAway, '%');
    syncSlider('brush-sumi-bristles', 'sumi-bristles-val', drySettings.tufts ?? 24, '');
    const isSmudgeSub = (drySettings.subTool || 'draw') === 'smudge';
    syncSlider(
      'slider-dry-smudge',
      'val-dry-smudge',
      isSmudgeSub ? drySettings.drySmudgeToolAmount : drySettings.drySmudge,
      '%'
    );
    const smudgeLbl = document.querySelector('#slider-dry-smudge')?.closest('.slider-container')?.querySelector('.slider-label');
    if (smudgeLbl) {
      smudgeLbl.innerText = isSmudgeSub ? 'SMUDGE PICKUP' : 'DRY SMUDGE';
    }

    syncSlider('adv-dry-pressure-gate', 'adv-dry-pressure-gate-val', drySettings.pressureGate, '%');
    syncSlider('adv-dry-tip-angle', 'adv-dry-tip-angle-val', drySettings.tipAngle, '°');
    const advFollow = document.getElementById('adv-dry-follow-stroke');
    if (advFollow) advFollow.checked = !!drySettings.followStroke;
    const advUseH = document.getElementById('adv-dry-use-heightmap');
    const advSrcBtn = document.getElementById('adv-dry-height-source');
    if (advUseH) advUseH.checked = !!drySettings.useHeightmap;
    if (advSrcBtn) {
      advSrcBtn.innerText = drySettings.heightSource === 'layer' ? 'LAYER' : 'SURFACE';
      advSrcBtn.style.opacity = drySettings.useHeightmap ? '1' : '0.45';
    }

    const activePreset = drySettings.preset === 'chalk' ? 'charcoal' : drySettings.preset;
    const subTool = drySettings.subTool || 'draw';
    const activeIconKey = subTool === 'smudge'
      ? 'smudge'
      : (subTool === 'eraser' ? 'eraser' : activePreset);
    ['charcoal', 'graphite', 'wax', 'smudge', 'eraser'].forEach((k) => {
      const b = document.getElementById(`btn-dry-mode-${k}`);
      if (b) b.classList.toggle('active-btn', activeIconKey === k);
    });
    ['square', 'triangle', 'mix'].forEach((sh) => {
      const b = document.getElementById(`btn-dry-shape-${sh}`);
      if (b) b.classList.toggle('active-btn', drySettings.tuftShape === sh);
    });

    syncDryTip(app?.engine || null);
  }
}

export function activateDryPaint(app) {
  drySettings.enabled = true;
  const panel = document.getElementById('panel-sumi');
  if (panel) panel.classList.remove('hidden');
  if (app && app.getCurrentTipSettings) {
    const ts = app.getCurrentTipSettings();
    if (ts) syncDrySettingsFromTip(ts, true);
  }
  syncDryTip(app?.engine || null);
  updateDryMediaUI(app);
  const subTool = drySettings.subTool || 'draw';
  const statusLabel = subTool === 'smudge'
    ? 'DRY MEDIA: DRY SMUDGE'
    : (subTool === 'eraser'
        ? 'DRY MEDIA: DRY ERASER'
        : `DRY MEDIA: ${(drySettings.preset || 'charcoal').toUpperCase()} DRAW`);
  app?._status?.(statusLabel);
}

export function deactivateDryPaint(app, nextTool = null) {
  drySettings.enabled = false;
  const panel = document.getElementById('panel-sumi');
  if (panel && nextTool !== TOOLS.SUMI) {
    panel.classList.add('hidden');
  }
  if (app && app.engine) {
    flushDryBrushCaches(app.engine);
  }
}

export function getGpuDryBrushSolver(engine, opts = {}) {
  const gr = engine?.gpuRenderer;
  if (!gr || !gr.supported || gr._contextLost || !gr.gl || gr.gl.isContextLost()) return null;
  if (!gr.dryBrushSolver) {
    gr.dryBrushSolver = new GpuDryBrushSolver(gr, opts);
  } else if (!opts.deferCompile && !gr.dryBrushSolver.ready) {
    gr.dryBrushSolver.ensureReadySync();
  }
  return gr.dryBrushSolver.ready ? gr.dryBrushSolver : null;
}

export function warmDryBrushSolver(engine) {
  const solver = getGpuDryBrushSolver(engine);
  if (solver && solver.ready && solver.prewarmPipelines) {
    solver.prewarmPipelines();
  }
  return solver;
}

export async function warmDryBrushSolverAsync(engine, opts = {}) {
  if (!engine || opts.shouldAbort?.()) return null;
  const gr = engine.gpuRenderer;
  if (!gr || !gr.supported || gr._contextLost || !gr.gl || gr.gl.isContextLost()) return null;
  if (!gr.dryBrushSolver) {
    gr.dryBrushSolver = new GpuDryBrushSolver(gr, { deferCompile: true });
  }
  const solver = gr.dryBrushSolver;
  const ok = await solver.ensureReadyAsync(opts);
  if (!ok || opts.shouldAbort?.()) return null;
  if (!opts.skipPipelinePrewarm && solver.prewarmPipelinesAsync) {
    await solver.prewarmPipelinesAsync(opts);
  }
  return solver.ready ? solver : null;
}

function getDryPressureMod(engine, pressure, e) {
  if (!engine || !engine.brush || engine.brush.pressureEnabled === false) return 1.0;
  if (e && e.pointerType && e.pointerType !== 'pen') return 1.0;
  if ((!e || !e.pointerType) && (pressure === undefined || pressure >= 0.999)) return 1.0;
  return Math.max(0.08, Math.min(1.0, pressure ?? 1.0));
}

function _paintCpuFallback(engine, segments, colorHex) {
  if (!engine || !segments || segments.length === 0) return;
  const subTool = drySettings.subTool || 'draw';
  if (subTool === 'smudge') return;
  const isEraser = subTool === 'eraser';
  const layer = engine.activeLayer;
  if (layer === 0) return;
  const wax = (drySettings.waxiness ?? 6) / 100;
  const softness = Math.max(0.0, Math.min(1.0, (drySettings.pigmentLoad ?? 82) / 100));
  const softDoubled = 0.50 + 1.50 * softness;
  const tooth = 0.50 + 0.50 * Math.max(0, Math.min(1, (drySettings.toothThreshold ?? 14) / 100));
  const layerSet = engine.layerSettings?.[layer];
  const alphaLock = !!(layerSet && layerSet.alphaLock);
  if (isEraser && alphaLock) return;

  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let i = 0; i < segments.length; i++) {
    const s = segments[i];
    const pad = Math.max(s.halfW * 1.6, s.halfH) + 3;
    minX = Math.min(minX, Math.min(s.x0, s.x1) - pad);
    minY = Math.min(minY, Math.min(s.y0, s.y1) - pad);
    maxX = Math.max(maxX, Math.max(s.x0, s.x1) + pad);
    maxY = Math.max(maxY, Math.max(s.y0, s.y1) + pad);
  }
  if (minX >= maxX || minY >= maxY) return;

  engine.strokeMinX = Math.min(engine.strokeMinX ?? Infinity, minX);
  engine.strokeMaxX = Math.max(engine.strokeMaxX ?? -Infinity, maxX);
  engine.strokeMinY = Math.min(engine.strokeMinY ?? Infinity, minY);
  engine.strokeMaxY = Math.max(engine.strokeMaxY ?? -Infinity, maxY);

  const sCX = engine.isStatic ? 0 : Math.floor(minX / engine.chunkSize);
  const eCX = engine.isStatic ? 0 : Math.floor(maxX / engine.chunkSize);
  const sCY = engine.isStatic ? 0 : Math.floor(minY / engine.chunkSize);
  const eCY = engine.isStatic ? 0 : Math.floor(maxY / engine.chunkSize);

  const hasMask = hasActivePaintMask(engine);
  const scale = engine.isStatic ? (engine.dpiScale || 1.0) : 1.0;

  for (let cx = sCX; cx <= eCX; cx++) {
    for (let cy = sCY; cy <= eCY; cy++) {
      const chunk = engine._getChunk(cx, cy);
      if (!chunk) continue;
      if ((alphaLock || isEraser) && chunk.isEmpty?.[layer]) continue;

      const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
      const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
      if (hasMask && !doesBoxIntersectSelection(engine, lx, ly, lx + chunk.width, ly + chunk.height)) continue;

      const ox = Math.max(lx, minX);
      const oy = Math.max(ly, minY);
      const ox2 = Math.min(lx + chunk.width, maxX);
      const oy2 = Math.min(ly + chunk.height, maxY);
      const dirtyRectPx = (ox2 > ox && oy2 > oy)
        ? { x: (ox - lx) * scale, y: (oy - ly) * scale, w: (ox2 - ox) * scale, h: (oy2 - oy) * scale }
        : null;

      backupChunkRect(engine, chunk, `${cx},${cy}`, dirtyRectPx, { layer, dirtyIsEmpty: false });
      const ctx = chunk.ctxs[layer];
      let targetCtx = ctx;
      let scCanvas = null;
      const cwPx = chunk.canvases[layer]?.width || Math.round(chunk.width * scale);
      const chPx = chunk.canvases[layer]?.height || Math.round(chunk.height * scale);

      if (hasMask) {
        if (!engine._dryBrushCpuMaskScratch) {
          engine._dryBrushCpuMaskScratch = document.createElement('canvas');
        }
        scCanvas = engine._dryBrushCpuMaskScratch;
        if (scCanvas.width !== cwPx || scCanvas.height !== chPx) {
          scCanvas.width = cwPx;
          scCanvas.height = chPx;
        }
        targetCtx = scCanvas.getContext('2d', { alpha: true });
        targetCtx.save();
        targetCtx.setTransform(1, 0, 0, 1, 0, 0);
        targetCtx.clearRect(0, 0, cwPx, chPx);
        targetCtx.setTransform(scale, 0, 0, scale, 0, 0);
        targetCtx.globalCompositeOperation = 'source-over';
        targetCtx.fillStyle = isEraser ? '#000000' : (colorHex || engine.brush?.color || '#1c1c1c');
      } else {
        targetCtx.save();
        targetCtx.beginPath();
        targetCtx.rect(0, 0, chunk.width, chunk.height);
        targetCtx.clip();
        targetCtx.globalCompositeOperation = isEraser ? 'destination-out' : (alphaLock ? 'source-atop' : 'source-over');
        targetCtx.fillStyle = isEraser ? '#000000' : (colorHex || engine.brush?.color || '#1c1c1c');
      }

      for (let i = 0; i < segments.length; i++) {
        const s = segments[i];
        const effTooth = Math.min(1.0, tooth * (0.42 + 0.58 * s.pressure) + s.pressure * 0.28);
        const peakProb = Math.min(1.0, (0.30 + 0.70 * s.pressure) * (0.48 + 0.52 * effTooth) * (0.72 + 0.28 * wax));
        if (s.shapeMode === 3 && ((i + Math.floor(s.seed * 13)) % 2 === 1)) continue;
        targetCtx.globalAlpha = isEraser
          ? Math.max(0.08, Math.min(0.85, s.gain * (0.35 + 0.65 * s.pressure) * 0.65))
          : Math.max(0.05, Math.min(0.95, s.gain * (0.28 + 0.72 * Math.pow(softDoubled * 0.65, 0.75)) * peakProb * 0.58));
        targetCtx.save();
        targetCtx.translate(s.x1 - lx, s.y1 - ly);
        targetCtx.rotate(s.angleRad);
        const hw = s.halfW * (1 + s.wearFlat * 0.65);
        const hh = s.halfH * (1 - s.wearFlat * 0.15);
        if (s.shapeMode === 1) {
          targetCtx.beginPath();
          targetCtx.moveTo(0, -hh);
          targetCtx.lineTo(hw, hh);
          targetCtx.lineTo(-hw, hh);
          targetCtx.closePath();
          targetCtx.fill();
        } else {
          targetCtx.fillRect(-hw, -hh, hw * 2, hh * 2);
        }
        targetCtx.restore();
      }
      targetCtx.restore();

      if (hasMask && scCanvas) {
        const anyInside = applySelectionMaskToCtx(engine, targetCtx, lx, ly, 0, 0, cwPx, chPx, scale, 'destination-in');
        if (!anyInside) continue;
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.globalAlpha = 1.0;
        ctx.globalCompositeOperation = isEraser ? 'destination-out' : (alphaLock ? 'source-atop' : 'source-over');
        ctx.drawImage(scCanvas, 0, 0);
        ctx.restore();
      }
      if (!isEraser && chunk.isEmpty) chunk.isEmpty[layer] = false;
      engine._markDirty(`${cx},${cy}`, layer, false, false, false, false, dirtyRectPx);
    }
  }
}

function _extractEndCapSegs(stepSegs) {
  if (!stepSegs || stepSegs.length === 0) return [];
  const caps = [];
  for (let i = 0; i < stepSegs.length; i++) {
    const s = stepSegs[i];
    if (s.shapeMode === 3) continue;
    caps.push({
      x0: s.x1,
      y0: s.y1,
      x1: s.x1,
      y1: s.y1,
      halfW: s.halfW,
      halfH: s.halfH,
      angleRad: s.angleRad,
      wearFlat: s.wearFlat,
      pressure: s.pressure,
      gain: s.gain,
      shapeMode: s.shapeMode,
      seed: s.seed
    });
  }
  return caps;
}

export function startDryBrushStroke(engine, worldPos, e = null) {
  if (!engine || engine.activeLayer === 0) return;

  if (engine.brush) {
    if (engine.brush.sumiUseHeightmap !== undefined) drySettings.useHeightmap = !!engine.brush.sumiUseHeightmap;
    if (engine.brush.sumiHeightSource !== undefined) drySettings.heightSource = engine.brush.sumiHeightSource;
  }

  _lastKnownTip = engine.brush?.tip || _lastKnownTip || null;
  _dryBundle.rebuildTufts(drySettings.tufts, _lastKnownTip);
  if (drySettings.autoSharpen) {
    _dryBundle.sharpen();
  } else if ((_dryBundle.remainingRatio ?? 1.0) <= 0.34) {
    _dryBundle._promoteNextSlice();
  }
  _dryBundle.angleTracker.resetAt(worldPos.x, worldPos.y, 0);

  const solver = getGpuDryBrushSolver(engine);
  _cpuActiveStroke = !(solver && solver.ready && solver.beginStroke());

  const startPres = getDryPressureMod(engine, worldPos.pressure ?? 1.0, e);
  const baseSize = engine.brush.size || worldPos.size || 40;
  const effectiveSize = Math.max(0.5, worldPos.size ?? baseSize);
  const tiltX = (e && Number.isFinite(e.tiltX)) ? e.tiltX / 90 : 0;
  const tiltY = (e && Number.isFinite(e.tiltY)) ? e.tiltY / 90 : 0;

  _lastRawPt = {
    x: worldPos.x,
    y: worldPos.y,
    size: effectiveSize,
    pressure: startPres,
    color: worldPos.color || engine.brush.color,
    tiltX,
    tiltY
  };
  _lastMidPt = null;
  _lastStrokeTime = (e && Number.isFinite(e.timeStamp) && e.timeStamp > 0) ? e.timeStamp : performance.now();

  const segs = _dryBundle.buildSegments({
    fromX: worldPos.x,
    fromY: worldPos.y,
    toX: worldPos.x,
    toY: worldPos.y,
    sizePx: effectiveSize,
    pressure: startPres,
    tiltX,
    tiltY,
    velX: 0,
    velY: 0,
    stepDist: 0,
    engineAngleRad: engine.rotation || 0
  });

  if (!_cpuActiveStroke && solver && solver.active) {
    solver.stepSegments(
      engine,
      segs,
      {
        x: 0,
        y: 0,
        segFromX: worldPos.x,
        segFromY: worldPos.y,
        segToX: worldPos.x,
        segToY: worldPos.y,
        brushRadius: Math.max(1, effectiveSize * 0.5),
        rotAngle: _dryBundle.lastRotAngle || 0,
        stepDist: 0,
        pressure: startPres
      },
      _lastRawPt.color,
      drySettings,
      _extractEndCapSegs(segs)
    );
  } else {
    _paintCpuFallback(engine, segs, _lastRawPt.color);
  }

  _lastPreviewTime = performance.now();
  renderDryBristlePreview(engine);
}

function _emitDryQuadraticBatch(engine, solver, pStart, pCtrl, pEnd, velMag, color) {
  const arcEst =
    Math.hypot(pCtrl.x - pStart.x, pCtrl.y - pStart.y) +
    Math.hypot(pEnd.x - pCtrl.x, pEnd.y - pCtrl.y);
  if (arcEst < 0.2) return;

  const avgSize = (pStart.size + pEnd.size) * 0.5;
  const maxSubStep = Math.max(3.5, Math.min(22.0, avgSize * 0.20));
  const steps = Math.max(1, Math.min(24, Math.ceil(arcEst / maxSubStep)));
  const isSmudgeTool = (drySettings.subTool || 'draw') === 'smudge';

  let prevX = pStart.x;
  let prevY = pStart.y;
  let batchFromX = pStart.x;
  let batchFromY = pStart.y;
  let batchDist = 0;
  let allSegs = [];
  let lastStepSegs = null;
  let lastVelX = 0;
  let lastVelY = 0;
  let lastStepSize = avgSize;
  let lastStepPres = pEnd.pressure;

  for (let s = 0; s < steps; s++) {
    const t1 = (s + 1) / steps;
    const omt = 1 - t1;
    const nx = omt * omt * pStart.x + 2 * omt * t1 * pCtrl.x + t1 * t1 * pEnd.x;
    const ny = omt * omt * pStart.y + 2 * omt * t1 * pCtrl.y + t1 * t1 * pEnd.y;
    const subDist = Math.hypot(nx - prevX, ny - prevY);

    const tMid = (s + 0.5) / steps;
    const tanX = 2 * (1 - tMid) * (pCtrl.x - pStart.x) + 2 * tMid * (pEnd.x - pCtrl.x);
    const tanY = 2 * (1 - tMid) * (pCtrl.y - pStart.y) + 2 * tMid * (pEnd.y - pCtrl.y);
    const tanLen = Math.hypot(tanX, tanY) || 1;
    lastVelX = (tanX / tanLen) * velMag;
    lastVelY = (tanY / tanLen) * velMag;

    const stepSize = pStart.size + (pEnd.size - pStart.size) * t1;
    const stepPres = pStart.pressure + (pEnd.pressure - pStart.pressure) * t1;
    const stepTiltX = (pStart.tiltX || 0) + ((pEnd.tiltX || 0) - (pStart.tiltX || 0)) * t1;
    const stepTiltY = (pStart.tiltY || 0) + ((pEnd.tiltY || 0) - (pStart.tiltY || 0)) * t1;
    lastStepSize = stepSize;
    lastStepPres = stepPres;

    const segs = _dryBundle.buildSegments({
      fromX: prevX,
      fromY: prevY,
      toX: nx,
      toY: ny,
      sizePx: stepSize,
      pressure: stepPres,
      tiltX: stepTiltX,
      tiltY: stepTiltY,
      velX: lastVelX,
      velY: lastVelY,
      stepDist: subDist,
      engineAngleRad: engine.rotation || 0
    });
    lastStepSegs = segs;
    for (let k = 0; k < segs.length; k++) allSegs.push(segs[k]);

    prevX = nx;
    prevY = ny;
    batchDist += subDist;

    const smudgeFlush = isSmudgeTool && batchDist >= Math.max(4.0, stepSize * 0.35);
    if (allSegs.length >= 1600 || smudgeFlush) {
      if (!_cpuActiveStroke && solver && solver.active) {
        solver.stepSegments(
          engine,
          allSegs,
          {
            x: lastVelX,
            y: lastVelY,
            segFromX: batchFromX,
            segFromY: batchFromY,
            segToX: prevX,
            segToY: prevY,
            brushRadius: Math.max(1, stepSize * 0.5),
            rotAngle: _dryBundle.lastRotAngle || 0,
            stepDist: batchDist,
            pressure: stepPres
          },
          color,
          drySettings,
          _extractEndCapSegs(lastStepSegs)
        );
      } else {
        _paintCpuFallback(engine, allSegs, color);
      }
      allSegs = [];
      batchFromX = prevX;
      batchFromY = prevY;
      batchDist = 0;
    }
  }

  if (allSegs.length > 0) {
    if (!_cpuActiveStroke && solver && solver.active) {
      solver.stepSegments(
        engine,
        allSegs,
        {
          x: lastVelX,
          y: lastVelY,
          segFromX: batchFromX,
          segFromY: batchFromY,
          segToX: prevX,
          segToY: prevY,
          brushRadius: Math.max(1, lastStepSize * 0.5),
          rotAngle: _dryBundle.lastRotAngle || 0,
          stepDist: batchDist,
          pressure: lastStepPres
        },
        color,
        drySettings,
        _extractEndCapSegs(lastStepSegs)
      );
    } else {
      _paintCpuFallback(engine, allSegs, color);
    }
  }
}

export function paintDryBrushMove(engine, worldTo, dynamicSize, _opacMod, color, pressure, e = null) {
  if (!engine || !_lastRawPt || engine.activeLayer === 0) return;

  const dx = worldTo.x - _lastRawPt.x;
  const dy = worldTo.y - _lastRawPt.y;
  const dist = Math.hypot(dx, dy);
  const minStep = Math.max(0.85, Math.min(2.2, (engine.brush?.size || 10) * 0.10));
  if (dist < minStep) return;

  const evNow = (e && Number.isFinite(e.timeStamp) && e.timeStamp > 0) ? e.timeStamp : performance.now();
  const now = performance.now();
  const dt = Math.max(0.004, Math.min(0.05, (evNow - _lastStrokeTime) / 1000));
  const velMag = Math.min(28, (dist / dt) * 0.04);
  const tiltX = (e && Number.isFinite(e.tiltX)) ? e.tiltX / 90 : 0;
  const tiltY = (e && Number.isFinite(e.tiltY)) ? e.tiltY / 90 : 0;

  const baseSize = engine.brush.size || dynamicSize || 40;
  const effectiveSize = Math.max(0.5, dynamicSize ?? baseSize);
  const curPres = getDryPressureMod(engine, pressure ?? 1.0, e);

  const pNew = {
    x: worldTo.x,
    y: worldTo.y,
    size: effectiveSize,
    pressure: curPres,
    color: color || engine.brush.color,
    tiltX,
    tiltY
  };

  const solver = !_cpuActiveStroke ? engine.gpuRenderer?.dryBrushSolver : null;

  if (!_lastMidPt) {
    const mid1 = {
      x: (_lastRawPt.x + pNew.x) * 0.5,
      y: (_lastRawPt.y + pNew.y) * 0.5,
      size: (_lastRawPt.size + pNew.size) * 0.5,
      pressure: (_lastRawPt.pressure + pNew.pressure) * 0.5,
      tiltX: (_lastRawPt.tiltX + pNew.tiltX) * 0.5,
      tiltY: (_lastRawPt.tiltY + pNew.tiltY) * 0.5
    };
    const ctrl0 = {
      x: (_lastRawPt.x + mid1.x) * 0.5,
      y: (_lastRawPt.y + mid1.y) * 0.5
    };
    _emitDryQuadraticBatch(engine, solver, _lastRawPt, ctrl0, mid1, velMag, pNew.color);
    _lastMidPt = mid1;
  } else {
    const mid2 = {
      x: (_lastRawPt.x + pNew.x) * 0.5,
      y: (_lastRawPt.y + pNew.y) * 0.5,
      size: (_lastRawPt.size + pNew.size) * 0.5,
      pressure: (_lastRawPt.pressure + pNew.pressure) * 0.5,
      tiltX: (_lastRawPt.tiltX + pNew.tiltX) * 0.5,
      tiltY: (_lastRawPt.tiltY + pNew.tiltY) * 0.5
    };
    _emitDryQuadraticBatch(engine, solver, _lastMidPt, _lastRawPt, mid2, velMag, pNew.color);
    _lastMidPt = mid2;
  }

  _lastRawPt = pNew;
  _lastStrokeTime = evNow;

  if (now - _lastPreviewTime > 48) {
    _lastPreviewTime = now;
    renderDryBristlePreview(engine);
  }
}

export function endDryBrushStroke(engine, e = null) {
  const solver = !_cpuActiveStroke ? engine?.gpuRenderer?.dryBrushSolver : null;
  if (_lastMidPt && _lastRawPt) {
    const remDist = Math.hypot(_lastRawPt.x - _lastMidPt.x, _lastRawPt.y - _lastMidPt.y);
    if (remDist > 0.35) {
      const endTs = (e && Number.isFinite(e.timeStamp) && e.timeStamp > 0) ? e.timeStamp : performance.now();
      const dt = Math.max(0.004, Math.min(0.05, (endTs - _lastStrokeTime) / 1000));
      const velMag = Math.min(28, (remDist / dt) * 0.04);
      const ctrlEnd = {
        x: (_lastMidPt.x + _lastRawPt.x) * 0.5,
        y: (_lastMidPt.y + _lastRawPt.y) * 0.5
      };
      _emitDryQuadraticBatch(engine, solver, _lastMidPt, ctrlEnd, _lastRawPt, velMag, _lastRawPt.color || engine?.brush?.color);
    }
  }

  _lastRawPt = null;
  _lastMidPt = null;
  _cpuActiveStroke = false;

  if (solver && solver.active) {
    solver.endStroke(engine);
  }
  renderDryBristlePreview(engine);
}

export function cancelDryBrushStroke(engine) {
  _lastRawPt = null;
  _lastMidPt = null;
  _cpuActiveStroke = false;
  const solver = engine?.gpuRenderer?.dryBrushSolver;
  if (solver) {
    solver.cancel(engine);
  }
  renderDryBristlePreview(engine);
}

export function flushDryBrushCaches(engine) {
  cancelDryBrushStroke(engine);
}
