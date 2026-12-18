import { hexToRgb, rgbToHsl, hslToRgb, mixRgb255Ryb } from '../colorUtils.js';
import { GpuOilSolver } from './oilPaintGpu.js';
import { doesBoxIntersectSelection, hasActivePaintMask } from './selection.js';
import { backupChunkRect } from '../engine/backupPool.js';
import {
  buildSpongeZoneLayout,
  renderSpongePreviewCanvas,
  runCpuSpongeFallbackStep,
  SPONGE_ZONES
} from './spongeBlenderGpu.js';
import { FollowStrokeAngleTracker } from './followAngle.js';

const TIP_RES = 64;
const MAX_CLUMPS = 48;

export const OIL_MODES = {
  FLUID: 'fluid',
  OIL: 'oil',
  SPATULA: 'spatula',
  BLENDER: 'blender',
  SCRAPER: 'scraper'
};

export const oilSettings = {
  mode: 'fluid',        // 'fluid' | 'oil' | 'spatula' | 'blender' | 'scraper'
  clumps: 22,           // 8..48 tracked deformable clumps (or sponge pore density in blender)
  clumpSize: 100,       // 25..250% relative clump radius (or foam wall thickness in blender)
  loadSpan: 750,        // Paint load span in px before dry scumble (100..2000)
  autoReload: true,     // Refill paint load / clean wring sponge cleanly on stroke start
  depleteEnabled: true, // Enable reservoir depletion along stroke
  impasto: 75,          // Relief peak height (0..100% or -50..+50% blot/stipple in sponge blender)
  viscosity: 70,        // Bingham plastic yield stress / stiffness (or sponge dampness 0..100%)
  pickup: 55,           // Bidirectional canvas-to-bristle/sponge pigment absorption (0..100%)
  pressureCrush: 65,    // Light=creamy slab, Heavy=crush flat / sponge squish compression (0..100%)
  gloss: 85,            // Wet oil Blinn-Phong specular sheen (0..100%)
  furrowDepth: 42,      // Bristle groove / sponge pore stipple depth (0..100%)
  hairContrast: 48,     // Sub-clump striation / cell pore contrast (0..100%)
  tipHardness: 75,      // Tip silhouette edge hardness (0..100%)
  tipAngle: 0,          // Tip rotation offset in degrees (-180..180)
  followStroke: false,  // Align brush/blade orientation to stroke direction
  stackHeight: true,    // Stack cumulative 2.5D impasto height across strokes
  shading: true,        // Real-time 3D Sobel impasto lighting
  heightShield: 65,     // Thick impasto shields paper texture (0..100%)
  spatulaHold: 0,       // Spatula Knife Auto Clean (0) <-> Hold Paint (1..10x)
  spatulaPush: 10,      // Spatula Paint Push / Liquify Bulldozer (0..100%, 10% = 1x, 100% = 10x)
  spatulaSpread: 0      // Spatula Paint Squash Spread (0% = off, 1..99% = bell curve around peak, 100% = equal across blade)
};

export function syncOilSettingsFromTip(tipSettings) {
  if (!tipSettings) return;
  const mode = tipSettings.fluidMode || oilSettings.mode || 'fluid';
  const isSponge = mode === 'blender';
  oilSettings.mode = mode;
  oilSettings.clumps = Math.max(8, Math.min(MAX_CLUMPS, Math.round(tipSettings.oilClumps ?? (isSponge ? 24 : 22))));
  oilSettings.clumpSize = Math.max(25, Math.min(250, tipSettings.oilClumpSize ?? 100));
  oilSettings.loadSpan = tipSettings.oilLoadSpan ?? 750;
  oilSettings.spatulaHold = Math.max(0, Math.min(10, Math.round(tipSettings.oilSpatulaHold ?? 0)));
  oilSettings.spatulaPush = Math.max(0, Math.min(100, tipSettings.oilSpatulaPush ?? 10));
  oilSettings.spatulaSpread = Math.max(0, Math.min(100, tipSettings.oilSpatulaSpread ?? 0));
  oilSettings.autoReload = mode === 'spatula'
    ? (oilSettings.spatulaHold <= 0)
    : (tipSettings.oilAutoReload !== undefined ? !!tipSettings.oilAutoReload : true);
  oilSettings.depleteEnabled = tipSettings.oilDeplete !== undefined ? !!tipSettings.oilDeplete : true;
  const rawImp = tipSettings.oilImpasto ?? (isSponge ? 0 : 75);
  oilSettings.impasto = isSponge
    ? Math.max(-50, Math.min(50, rawImp))
    : Math.max(0, Math.min(100, rawImp));
  oilSettings.viscosity = tipSettings.oilViscosity ?? (isSponge ? 65 : 70);
  oilSettings.pickup = tipSettings.oilPickup ?? (isSponge ? 75 : 55);
  oilSettings.pressureCrush = tipSettings.oilPressureCrush ?? (mode === 'spatula' ? 85 : (isSponge ? 60 : 65));
  oilSettings.gloss = tipSettings.oilGloss ?? (mode === 'scraper' ? 0 : (isSponge ? 45 : 85));
  oilSettings.furrowDepth = tipSettings.oilFurrowDepth ?? (isSponge ? 55 : 42);
  oilSettings.hairContrast = tipSettings.oilHairContrast ?? (isSponge ? 55 : 48);
  oilSettings.tipHardness = tipSettings.oilTipHardness ?? (isSponge ? 55 : 75);
  oilSettings.tipAngle = tipSettings.oilTipAngle ?? 0;
  oilSettings.followStroke = !!tipSettings.oilFollowStroke;
  oilSettings.stackHeight = tipSettings.oilStackHeight !== undefined ? !!tipSettings.oilStackHeight : true;
  oilSettings.shading = tipSettings.fluidShading !== undefined ? !!tipSettings.fluidShading : true;
  oilSettings.heightShield = tipSettings.fluidHeightShield ?? 65;
}

// ---------------------------------------------------------------------------
// Tip Raster Extraction (Alpha Silhouette + Density Bump + Grayscale Luminance)
// ---------------------------------------------------------------------------
let _tipWorkCanvas = null;
let _tipWorkCtx = null;
const _tipRaw = new Float32Array(TIP_RES * TIP_RES);
const _tipBlurTmp = new Float32Array(TIP_RES * TIP_RES);
const _tipBump = new Float32Array(TIP_RES * TIP_RES);
const _tipGray = new Float32Array(TIP_RES * TIP_RES);
const _tipCandidates = [];
let _preparedTipRef = null;
let _preparedTipKey = '';
let _preparedTipVersionCounter = 0;
let _tipUvBounds = [0, 0, 1, 1];

function prepareOilTipMaps(engine) {
  const tip = engine?.brush?.tip || null;
  const activeHard = oilSettings.tipHardness ?? 75;
  const hardNorm = Math.max(0.0, Math.min(1.0, activeHard / 100.0));
  const tipVer = tip ? (tip._tipVersion || 0) : 0;
  const key = tip ? `${tipVer}_${hardNorm.toFixed(3)}` : 'fallback';
  if (_preparedTipRef === tip && _preparedTipKey === key) {
    return;
  }

  _preparedTipRef = tip;
  _preparedTipKey = key;
  _preparedTipVersionCounter++;
  _tipCandidates.length = 0;

  if (tip && tip.width > 0 && tip.height > 0) {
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
    let minTx = TIP_RES;
    let minTy = TIP_RES;
    let maxTx = -1;
    let maxTy = -1;

    for (let y = 0; y < TIP_RES; y++) {
      for (let x = 0; x < TIP_RES; x++) {
        const i = y * TIP_RES + x;
        const p4 = i * 4;
        let a = data[p4 + 3] / 255.0;
        if (hardNorm < 0.48) {
          a = Math.pow(a, 1.0 + (0.5 - hardNorm) * 2.2);
        } else if (hardNorm > 0.52 && a > 0.0) {
          a = Math.min(1.0, Math.max(0.0, (a - 0.14 * (hardNorm - 0.5)) * (1.0 + (hardNorm - 0.5) * 3.8)));
        }
        const lum = (data[p4] * 0.299 + data[p4 + 1] * 0.587 + data[p4 + 2] * 0.114) / 255.0;
        _tipRaw[i] = a;
        _tipGray[i] = lum;
        if (a > 0.015) {
          if (x < minTx) minTx = x;
          if (x > maxTx) maxTx = x;
          if (y < minTy) minTy = y;
          if (y > maxTy) maxTy = y;
        }
        if (a > 0.16) {
          anyOpaque = true;
          _tipCandidates.push({
            u: (x / (TIP_RES - 1)) * 2.0 - 1.0,
            v: (y / (TIP_RES - 1)) * 2.0 - 1.0,
            w: a,
            lum
          });
        }
      }
    }

    if (anyOpaque) {
      _tipUvBounds = [
        Math.max(0.0, (minTx - 1.5) / TIP_RES),
        Math.max(0.0, (minTy - 1.5) / TIP_RES),
        Math.min(1.0, (maxTx + 2.5) / TIP_RES),
        Math.min(1.0, (maxTy + 2.5) / TIP_RES)
      ];
      const rBlur = 4;
      const invSpan = 1.0 / (rBlur * 2 + 1);
      for (let y = 0; y < TIP_RES; y++) {
        const row = y * TIP_RES;
        for (let x = 0; x < TIP_RES; x++) {
          let acc = 0.0;
          for (let k = -rBlur; k <= rBlur; k++) {
            const sx = x + k < 0 ? 0 : (x + k >= TIP_RES ? TIP_RES - 1 : x + k);
            acc += _tipRaw[row + sx];
          }
          _tipBlurTmp[row + x] = acc * invSpan;
        }
      }
      for (let y = 0; y < TIP_RES; y++) {
        const row = y * TIP_RES;
        for (let x = 0; x < TIP_RES; x++) {
          let acc = 0.0;
          for (let k = -rBlur; k <= rBlur; k++) {
            const sy = y + k < 0 ? 0 : (y + k >= TIP_RES ? TIP_RES - 1 : y + k);
            acc += _tipBlurTmp[sy * TIP_RES + x];
          }
          const avg = acc * invSpan;
          const a = _tipRaw[row + x];
          _tipBump[row + x] = a <= 0.0 ? 0.0 : Math.min(1.0, a * (0.28 + 0.92 * avg));
        }
      }
      return;
    }
  }

  // Fallback round bristle disc tip
  _tipUvBounds = [0, 0, 1, 1];
  const half = (TIP_RES - 1) * 0.5;
  for (let y = 0; y < TIP_RES; y++) {
    const ny = (y - half) / half;
    for (let x = 0; x < TIP_RES; x++) {
      const nx = (x - half) / half;
      const d = Math.hypot(nx, ny);
      const a = d >= 1.0 ? 0.0 : Math.pow(Math.max(0.0, 1.0 - d), 0.35 + (1.0 - hardNorm) * 0.65);
      const i = y * TIP_RES + x;
      _tipRaw[i] = a;
      _tipBump[i] = a;
      _tipGray[i] = 0.5;
      if (a > 0.18) {
        _tipCandidates.push({ u: nx, v: ny, w: a, lum: 0.5 });
      }
    }
  }
}

function parseColor(c) {
  if (!c) return { r: 215, g: 35, b: 35 };
  if (typeof c === 'object' && c.r !== undefined) return { r: c.r, g: c.g, b: c.b };
  if (typeof c === 'string') {
    if (c.startsWith('#')) {
      const rgb = hexToRgb(c);
      if (rgb) return rgb;
    }
    const m = c.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
    if (m) return { r: parseInt(m[1], 10), g: parseInt(m[2], 10), b: parseInt(m[3], 10) };
  }
  return { r: 215, g: 35, b: 35 };
}

// ---------------------------------------------------------------------------
// Deformable Bristle Clump Physics Model (IMPaSTo / dAb Inspired)
// ---------------------------------------------------------------------------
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

class OilBristleModel {
  constructor() {
    this.clumps = [];
    this.count = 22;
    this.tipVersion = -1;
    this.isRigidBlade = false;
    this.spineBendX = 0;
    this.spineBendY = 0;
    this.splayMemory = 0;
    this.avgLoad = 1.0;
    this.clumpLoads = null;
    this.pickupColor = null;
    this.lastDirX = 1.0;
    this.lastDirY = 0.0;
    this.lastColor = { r: 215, g: 35, b: 35 };
    this.buf = new Float32Array(MAX_CLUMPS * 2 * 4);
  }

  _rollSingleDepleteSpeed() {
    const u = Math.random();
    if (u < 0.32) {
      // Early streak-openers (1.10x .. 1.75x before normalization)
      return 1.10 + Math.random() * 0.65;
    }
    // Hedged moderate/stubborn dry-tail bristles (0.38x .. 0.98x before normalization)
    return 0.38 + Math.random() * 0.60;
  }

  rollWildDepletion() {
    const n = this.clumps.length;
    if (n === 0) return;
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const s = this._rollSingleDepleteSpeed();
      this.clumps[i].depleteSpeed = s;
      sum += s;
    }
    const avg = sum / n;
    const invAvg = avg > 0.001 ? (1.0 / avg) : 1.0;
    for (let i = 0; i < n; i++) {
      const c = this.clumps[i];
      c.depleteSpeed = Math.max(0.35, Math.min(1.90, c.depleteSpeed * invAvg));
      c.strokePhase = c.phase + (Math.random() - 0.5) * 1.8;
    }
  }

  ensureLayout(desiredCount, tipVersion, isRigidBlade = false) {
    const k = Math.max(8, Math.min(MAX_CLUMPS, desiredCount | 0));
    if (this.clumps.length === k && this.tipVersion === tipVersion && this.isRigidBlade === isRigidBlade) return;

    this.count = k;
    this.tipVersion = tipVersion;
    this.isRigidBlade = !!isRigidBlade;
    this.clumps = [];
    this.clumpLoads = null;
    const rand = mulberry32(73856093 ^ (tipVersion * 19349663) ^ k);

    const cand = _tipCandidates;
    if (isRigidBlade) {
      // Uniform spatial lattice across active blade face (zero clustered spots or streaks)
      let minU = -0.9;
      let maxU = 0.9;
      let minV = -0.9;
      let maxV = 0.9;
      if (cand.length > 0) {
        minU = 1.0; maxU = -1.0; minV = 1.0; maxV = -1.0;
        for (let i = 0; i < cand.length; i++) {
          if (cand[i].u < minU) minU = cand[i].u;
          if (cand[i].u > maxU) maxU = cand[i].u;
          if (cand[i].v < minV) minV = cand[i].v;
          if (cand[i].v > maxV) maxV = cand[i].v;
        }
      }
      const cols = Math.max(4, Math.round(Math.sqrt(k * (maxU - minU + 0.05) / Math.max(0.25, maxV - minV + 0.05))));
      const rows = Math.max(2, Math.ceil(k / cols));
      const spanU = Math.max(0.25, maxU - minU);
      const spanV = Math.max(0.25, maxV - minV);
      const cellR = 1.15 / Math.sqrt(Math.max(4, k * 0.55));
      for (let r = 0; r < rows && this.clumps.length < k; r++) {
        const v = minV + ((r + 0.5) / rows) * spanV;
        for (let cIdx = 0; cIdx < cols && this.clumps.length < k; cIdx++) {
          const u = minU + ((cIdx + 0.5) / cols) * spanU;
          this.clumps.push({
            baseX: u,
            baseY: v,
            curWorldX: 0,
            curWorldY: 0,
            radialDist: Math.min(1.0, Math.hypot(u, v)),
            clusterAngle: Math.atan2(v, u),
            forkSign: 0,
            radiusScale: cellR,
            alphaWeight: 1.0,
            phase: 0,
            strokePhase: 0,
            depleteSpeed: 1.0
          });
        }
      }
      return;
    }

    if (cand.length > 0) {
      // Farthest-point sampling inside active brush tip silhouette
      const selected = [];
      const first = cand[Math.floor(cand.length * 0.5)] || cand[0];
      selected.push(first);

      const minDistSq = new Float32Array(cand.length);
      for (let i = 0; i < cand.length; i++) {
        const dx = cand[i].u - first.u;
        const dy = cand[i].v - first.v;
        minDistSq[i] = dx * dx + dy * dy;
      }

      while (selected.length < k && selected.length < cand.length) {
        let bestIdx = 0;
        let bestScore = -1;
        for (let i = 0; i < cand.length; i++) {
          const score = minDistSq[i] * (0.6 + 0.4 * cand[i].w);
          if (score > bestScore) {
            bestScore = score;
            bestIdx = i;
          }
        }
        const pick = cand[bestIdx];
        selected.push(pick);
        for (let i = 0; i < cand.length; i++) {
          const dx = cand[i].u - pick.u;
          const dy = cand[i].v - pick.v;
          const d2 = dx * dx + dy * dy;
          if (d2 < minDistSq[i]) minDistSq[i] = d2;
        }
      }

      for (let i = 0; i < selected.length; i++) {
        const pt = selected[i];
        const radial = Math.min(1.0, Math.hypot(pt.u, pt.v));
        const forkSign = (i % 2 === 0 ? 1 : -1) * (0.4 + 0.6 * rand());
        const basePhase = rand() * 4.0;
        this.clumps.push({
          baseX: pt.u,
          baseY: pt.v,
          curWorldX: 0,
          curWorldY: 0,
          radialDist: radial,
          clusterAngle: Math.atan2(pt.v, pt.u),
          forkSign,
          radiusScale: (1.34 / Math.sqrt(Math.max(4, selected.length * 0.42))) * (0.90 + 0.22 * pt.w),
          alphaWeight: pt.w,
          phase: basePhase,
          strokePhase: basePhase,
          depleteSpeed: this._rollSingleDepleteSpeed()
        });
      }
      // Top up if tip had fewer pixels than desired count
      while (this.clumps.length < k) {
        const src = selected[this.clumps.length % selected.length];
        const jx = src.u + (rand() - 0.5) * 0.12;
        const jy = src.v + (rand() - 0.5) * 0.12;
        const basePhase = rand() * 4.0;
        this.clumps.push({
          baseX: jx,
          baseY: jy,
          curWorldX: 0,
          curWorldY: 0,
          radialDist: Math.min(1.0, Math.hypot(jx, jy)),
          clusterAngle: Math.atan2(jy, jx),
          forkSign: (rand() - 0.5) * 2.0,
          radiusScale: (1.30 / Math.sqrt(Math.max(4, k * 0.42))),
          alphaWeight: src.w * 0.90,
          phase: basePhase,
          strokePhase: basePhase,
          depleteSpeed: this._rollSingleDepleteSpeed()
        });
      }
    } else {
      const goldenAngle = 2.399963229728653;
      for (let i = 0; i < k; i++) {
        const r = Math.sqrt((i + 0.35) / k) * 0.88;
        const th = i * goldenAngle + (rand() - 0.5) * 0.20;
        const bx = Math.cos(th) * r;
        const by = Math.sin(th) * r;
        const basePhase = rand() * 4.0;
        this.clumps.push({
          baseX: bx,
          baseY: by,
          curWorldX: 0,
          curWorldY: 0,
          radialDist: r,
          clusterAngle: th,
          forkSign: (i % 2 === 0 ? 1 : -1) * (0.5 + 0.5 * rand()),
          radiusScale: (1.32 / Math.sqrt(Math.max(4, k * 0.42))) * (0.92 + 0.18 * rand()),
          alphaWeight: 1.0 - r * 0.12,
          phase: basePhase,
          strokePhase: basePhase,
          depleteSpeed: 1.0
        });
      }
    }
    this.rollWildDepletion();
  }

  reload(color) {
    this.avgLoad = 1.0;
    this.clumpLoads = null;
    this.pickupColor = null;
    this.splayMemory = 0.0;
    this.spineBendX = 0.0;
    this.spineBendY = 0.0;
    this.rollWildDepletion();
    if (color) this.lastColor = { ...color };
  }

  beginStroke(startX, startY, radius, dirX = 1, dirY = 0, rotAngle = 0) {
    const len = Math.hypot(dirX, dirY);
    if (len > 0.001) {
      this.lastDirX = dirX / len;
      this.lastDirY = dirY / len;
    }
    this.spineBendX = 0;
    this.spineBendY = 0;
    const cosA = Math.cos(rotAngle);
    const sinA = Math.sin(rotAngle);
    for (let i = 0; i < this.clumps.length; i++) {
      const c = this.clumps[i];
      const rx = c.baseX * cosA - c.baseY * sinA;
      const ry = c.baseX * sinA + c.baseY * cosA;
      c.curWorldX = startX + rx * radius;
      c.curWorldY = startY + ry * radius;
    }
  }

  /**
   * Computes deformed world clump positions & bounding box for a segment (from -> to)
   */
  stepSegment({ fromX, fromY, toX, toY, radius, pressure, rotAngle, viscosity, pressureCrush, furrowDepth, loadSpan, depleteEnabled, flowDepleteScale = 1.0, isRigidBlade = false, clumpSizeScale = 1.0, snapRot = false }) {
    const dx = toX - fromX;
    const dy = toY - fromY;
    const dist = Math.hypot(dx, dy);
    if (dist > 0.12) {
      const ndx = dx / dist;
      const ndy = dy / dist;
      this.lastDirX = this.lastDirX * 0.62 + ndx * 0.38;
      this.lastDirY = this.lastDirY * 0.62 + ndy * 0.38;
      const n = Math.hypot(this.lastDirX, this.lastDirY) || 1;
      this.lastDirX /= n;
      this.lastDirY /= n;
    }
    const dirX = this.lastDirX;
    const dirY = this.lastDirY;
    const perpX = -dirY;
    const perpY = dirX;

    // Sturdy oil bristle physics (locked rigid for steel spatula/scraper blades)
    if (isRigidBlade) {
      this.spineBendX = 0;
      this.spineBendY = 0;
      this.splayMemory = 0;
    } else {
      const comply = 1.15 - viscosity * 0.65;
      const targetBendX = -dirX * Math.min(0.28, dist * 0.020) * comply;
      const targetBendY = -dirY * Math.min(0.28, dist * 0.020) * comply;
      this.spineBendX = this.spineBendX * 0.68 + targetBendX * 0.32;
      this.spineBendY = this.spineBendY * 0.68 + targetBendY * 0.32;

      const viscSplayScale = 1.65 - viscosity * 1.15;
      const heavyPress = Math.max(0.0, (pressure - 0.25) / 0.75);
      const targetSplay = Math.pow(heavyPress, 1.25) * (0.14 + 0.30 * pressureCrush) * viscSplayScale;
      if (targetSplay >= this.splayMemory) {
        this.splayMemory = this.splayMemory * 0.40 + targetSplay * 0.60;
      } else {
        const releaseRate = Math.min(0.32, dist / Math.max(36, radius * 2.2) * 0.18);
        this.splayMemory = this.splayMemory * (1.0 - releaseRate) + targetSplay * releaseRate;
      }
    }

    const splaySpread = isRigidBlade ? 1.0 : (1.0 + this.splayMemory * 0.28);
    const clumpViscWidth = 1.28 - viscosity * 0.50;
    const clumpWidthScale = isRigidBlade ? 1.0 : (0.90 + 0.22 * pressure * (0.4 + 0.6 * pressureCrush) * clumpViscWidth);

    // Paint load depletion tracking (strictly proportional to travel distance & flow rate across subdivided substeps)
    const sizeRatio = Math.max(0.4, Math.min(2.6, (radius * 2) / 50.0));
    const effSpan = Math.max(80, loadSpan * sizeRatio);
    const minScrubDeplete = dist > 0.01 ? Math.min(dist / Math.max(120, effSpan * 0.5), 0.00035 * Math.max(0.3, pressure)) : 0.0;
    const flowScale = Math.max(0.0, Math.min(1.5, flowDepleteScale));
    const depleteStep = depleteEnabled ? Math.min(0.22, Math.max(minScrubDeplete, dist / effSpan)) * flowScale : 0.0;
    if (depleteEnabled && flowScale > 0.0) {
      this.avgLoad = Math.max(0.0, this.avgLoad - depleteStep * (0.42 + 0.68 * pressure));
      if (this.avgLoad <= 0.008) this.avgLoad = 0.0;
    }

    const cosA = Math.cos(rotAngle);
    const sinA = Math.sin(rotAngle);

    let minX = Math.min(fromX, toX) - radius * 1.15;
    let minY = Math.min(fromY, toY) - radius * 1.15;
    let maxX = Math.max(fromX, toX) + radius * 1.15;
    let maxY = Math.max(fromY, toY) + radius * 1.15;
    let clumpMinX = Infinity;
    let clumpMinY = Infinity;
    let clumpMaxX = -Infinity;
    let clumpMaxY = -Infinity;
    let maxClumpR = 1.4;

    const count = this.clumps.length;
    for (let i = 0; i < count; i++) {
      const c = this.clumps[i];
      const rx = c.baseX * cosA - c.baseY * sinA;
      const ry = c.baseX * sinA + c.baseY * cosA;

      const latFork = isRigidBlade ? 0.0 : (c.forkSign * this.splayMemory * (0.02 + 0.06 * c.radialDist));
      const offX = rx * splaySpread + this.spineBendX * c.radialDist * 0.26 + perpX * latFork;
      const offY = ry * splaySpread + this.spineBendY * c.radialDist * 0.26 + perpY * latFork;

      const prevX = snapRot ? (fromX + offX * radius) : c.curWorldX;
      const prevY = snapRot ? (fromY + offY * radius) : c.curWorldY;
      const nextX = toX + offX * radius;
      const nextY = toY + offY * radius;
      c.curWorldX = nextX;
      c.curWorldY = nextY;

      const clumpR = Math.max(1.2, radius * c.radiusScale * clumpWidthScale * clumpSizeScale);
      const effClumpR = clumpR > 1.4 ? clumpR : 1.4;
      if (effClumpR > maxClumpR) maxClumpR = effClumpR;
      const cLoX = (prevX < nextX ? prevX : nextX) - effClumpR;
      const cHiX = (prevX > nextX ? prevX : nextX) + effClumpR;
      const cLoY = (prevY < nextY ? prevY : nextY) - effClumpR;
      const cHiY = (prevY > nextY ? prevY : nextY) + effClumpR;
      if (cLoX < clumpMinX) clumpMinX = cLoX;
      if (cHiX > clumpMaxX) clumpMaxX = cHiX;
      if (cLoY < clumpMinY) clumpMinY = cLoY;
      if (cHiY > clumpMaxY) clumpMaxY = cHiY;

      const padR = clumpR * 1.55;
      if (prevX - padR < minX) minX = prevX - padR;
      if (prevX + padR > maxX) maxX = prevX + padR;
      if (prevY - padR < minY) minY = prevY - padR;
      if (prevY + padR > maxY) maxY = prevY + padR;
      if (nextX - padR < minX) minX = nextX - padR;
      if (nextX + padR > maxX) maxX = nextX + padR;
      if (nextY - padR < minY) minY = nextY - padR;
      if (nextY + padR > maxY) maxY = nextY + padR;

      const r0 = i * 4;
      this.buf[r0] = prevX;
      this.buf[r0 + 1] = prevY;
      this.buf[r0 + 2] = nextX;
      this.buf[r0 + 3] = nextY;

      const r1 = (count + i) * 4;
      this.buf[r1] = clumpR;
      this.buf[r1 + 1] = c.alphaWeight;
      this.buf[r1 + 2] = c.depleteSpeed ?? 1.0;
      this.buf[r1 + 3] = c.strokePhase ?? c.phase;
    }

    return {
      minX, minY, maxX, maxY,
      clumpMinX, clumpMinY, clumpMaxX, clumpMaxY, maxClumpR,
      depleteStep,
      dirX, dirY,
      count
    };
  }
}

const _bristleModel = new OilBristleModel();
const _spongeState = {
  buf: new Float32Array(MAX_CLUMPS * 2 * 4),
  seed: 1.0,
  avgLoad: 0.0,
  zoneLoads: null,
  pickupColor: null
};
const _knifeState = {
  avgLoad: 0.0,
  slotLoads: null,
  pickupColor: null
};
let _pendingPreviewMode = null;

function _applyReservoirSummary(mode, summary) {
  if (!summary) return;
  if (mode === 'blender') {
    _spongeState.avgLoad = Math.max(0, Math.min(1, summary.avgLoad));
    _spongeState.zoneLoads = summary.loads;
    _spongeState.pickupColor = (_spongeState.avgLoad > 0.01 && summary.color) ? summary.color : null;
  } else if (mode === 'spatula') {
    _knifeState.avgLoad = Math.max(0, Math.min(1, summary.avgLoad));
    _knifeState.slotLoads = summary.loads;
    _knifeState.pickupColor = (_knifeState.avgLoad > 0.01 && summary.color) ? summary.color : null;
  } else {
    _bristleModel.avgLoad = Math.max(0, Math.min(1, summary.avgLoad));
    _bristleModel.clumpLoads = summary.loads;
    _bristleModel.pickupColor = (_bristleModel.avgLoad > 0.01 && summary.color) ? summary.color : null;
  }
}

// ---------------------------------------------------------------------------
// Live Bristle Tuft, Spatula Profile & Porous Sponge Preview Canvas
// ---------------------------------------------------------------------------
export function renderOilBristlePreview(engine, syncGpu = false, forceSync = false) {
  if (engine?.currentProjectId === '__prewarm__' || engine?.app?._isPrewarming) return;
  const canvas = document.getElementById('oil-bristle-preview');
  const badge = document.getElementById('oil-load-state');
  const mode = oilSettings.mode || 'fluid';
  const isKnife = mode === 'spatula';
  if (syncGpu && (mode === 'oil' || mode === 'blender' || isKnife) && engine) {
    const solver = getGpuOilSolver(engine, { deferCompile: true });
    const zoneCount = mode === 'blender' ? SPONGE_ZONES : (isKnife ? 24 : _bristleModel.count);
    let onAsyncSummary = null;
    if (forceSync || _pendingPreviewMode !== mode) {
      _pendingPreviewMode = mode;
      onAsyncSummary = (asyncSummary) => {
        if (_pendingPreviewMode === mode) _pendingPreviewMode = null;
        if (!asyncSummary || (oilSettings.mode || 'fluid') !== mode) return;
        _applyReservoirSummary(mode, asyncSummary);
        renderOilBristlePreview(engine, false, false);
      };
    }
    const summary = solver && solver.readReservoirSummary(zoneCount, forceSync, onAsyncSummary);
    if (summary) {
      if (!forceSync) _pendingPreviewMode = null;
      _applyReservoirSummary(mode, summary);
    }
  }
  const loadPct = Math.round(Math.max(0, Math.min(1, _bristleModel.avgLoad)) * 100);
  const spongePct = Math.round(Math.max(0, Math.min(1, _spongeState.avgLoad)) * 100);
  const knifePct = Math.round(Math.max(0, Math.min(1, _knifeState.avgLoad)) * 100);

  if (badge) {
    if (isKnife) badge.innerText = knifePct <= 2 ? 'CLEAN BLADE' : `BLADE ${knifePct}%`;
    else if (mode === 'blender') badge.innerText = spongePct <= 2 ? 'CLEAN SPONGE' : `SPONGE ${spongePct}%`;
    else if (mode === 'scraper') badge.innerText = 'SCRAPER';
    else badge.innerText = loadPct <= 14 ? `DRY SPLIT ${loadPct}%` : `LOAD ${loadPct}%`;
  }

  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.fillStyle = '#f5f3ec';
  ctx.fillRect(0, 0, w, h);

  // Faint crosshair
  ctx.strokeStyle = 'rgba(0,0,0,0.12)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(w * 0.5, 4);
  ctx.lineTo(w * 0.5, h - 4);
  ctx.moveTo(4, h * 0.5);
  ctx.lineTo(w - 4, h * 0.5);
  ctx.stroke();

  if (engine) prepareOilTipMaps(engine);

  if (mode === 'blender') {
    renderSpongePreviewCanvas(ctx, w, h, engine, _spongeState, oilSettings);
    return;
  }

  if (mode === 'spatula' || mode === 'scraper') {
    const tip = engine?.brush?.tip;
    if (tip && tip.width > 0 && tip.height > 0) {
      ctx.save();
      ctx.translate(w * 0.5, h * 0.5);
      ctx.rotate(((oilSettings.tipAngle || 0) * Math.PI) / 180);
      ctx.globalAlpha = mode === 'scraper' ? 0.65 : 0.92;
      ctx.drawImage(tip, -w * 0.38, -h * 0.38, w * 0.76, h * 0.76);
      ctx.restore();
    } else {
      ctx.fillStyle = mode === 'scraper' ? '#b91c1c' : '#334155';
      ctx.fillRect(w * 0.24, h * 0.18, w * 0.52, h * 0.64);
    }
    if (mode === 'spatula' && _knifeState.avgLoad > 0.02 && _knifeState.pickupColor) {
      const pc = _knifeState.pickupColor;
      const sw = Math.max(6, Math.round((w - 8) * Math.min(1, _knifeState.avgLoad)));
      ctx.fillStyle = `rgb(${pc.r | 0}, ${pc.g | 0}, ${pc.b | 0})`;
      ctx.fillRect(4, h - 9, sw, 5);
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 1;
      ctx.strokeRect(4, h - 9, sw, 5);
    }
    return;
  }

  const activeClumps = oilSettings.clumps || 22;
  const activeTipAngle = oilSettings.tipAngle || 0;
  const activeClumpSize = oilSettings.clumpSize ?? 100;

  _bristleModel.ensureLayout(activeClumps, _preparedTipVersionCounter);
  const col = parseColor(engine?.brush?.color || '#d72323');
  const splay = 1.0 + _bristleModel.splayMemory * 0.75;
  const cx = w * 0.5;
  const cy = h * 0.5;
  const maxR = w * 0.31;
  const rotRad = (activeTipAngle * Math.PI) / 180;
  const cosA = Math.cos(rotRad);
  const sinA = Math.sin(rotRad);

  const prevCol = (_bristleModel.avgLoad > 0.02 && _bristleModel.pickupColor)
    ? _bristleModel.pickupColor
    : col;
  const clumpSizeScale = Math.max(0.25, Math.min(2.5, activeClumpSize / 100.0));
  for (let i = 0; i < _bristleModel.clumps.length; i++) {
    const c = _bristleModel.clumps[i];
    const rx = c.baseX * cosA - c.baseY * sinA;
    const ry = c.baseX * sinA + c.baseY * cosA;
    const px = cx + (rx * splay + _bristleModel.spineBendX * c.radialDist * 0.4) * maxR;
    const py = cy + (ry * splay + _bristleModel.spineBendY * c.radialDist * 0.4) * maxR;
    const rPx = Math.max(1.2, maxR * c.radiusScale * 0.95 * clumpSizeScale);

    ctx.beginPath();
    ctx.arc(px, py, rPx, 0, Math.PI * 2);
    const clLoad = (Array.isArray(_bristleModel.clumpLoads) && i < _bristleModel.clumpLoads.length)
      ? _bristleModel.clumpLoads[i]
      : _bristleModel.avgLoad;
    const loadA = Math.max(0.14, clLoad * (0.45 + 0.55 * c.alphaWeight));
    ctx.fillStyle = `rgba(${prevCol.r | 0}, ${prevCol.g | 0}, ${prevCol.b | 0}, ${loadA.toFixed(2)})`;
    ctx.fill();
    ctx.lineWidth = 0.7;
    ctx.strokeStyle = 'rgba(0,0,0,0.45)';
    ctx.stroke();
  }
}

let _lastOilResMode = null;

export function reloadOilBrush(engine) {
  const col = parseColor(engine?.brush?.color);
  _bristleModel.reload(col);
  _spongeState.avgLoad = 0.0;
  _spongeState.zoneLoads = null;
  _spongeState.pickupColor = null;
  _knifeState.avgLoad = 0.0;
  _knifeState.slotLoads = null;
  _knifeState.pickupColor = null;
  const solver = getGpuOilSolver(engine);
  const modeStr = oilSettings.mode || 'oil';
  const isLoadless = (modeStr === 'spatula' || modeStr === 'blender' || modeStr === 'scraper');
  if (solver && solver.ready) {
    if (isLoadless) {
      solver.reloadReservoir(0.0, 0.0, 0.0, 0.0);
    } else {
      solver.reloadReservoir(col.r / 255.0, col.g / 255.0, col.b / 255.0, 1.0);
    }
  }
  renderOilBristlePreview(engine);
}

// ---------------------------------------------------------------------------
// Subtool UI Sync Helpers
// ---------------------------------------------------------------------------
export function updateOilSubtoolUI(mode, engine = null) {
  const activeMode = mode || oilSettings.mode || 'fluid';
  oilSettings.mode = activeMode;

  const modes = ['fluid', 'oil', 'spatula', 'blender', 'scraper'];
  for (let i = 0; i < modes.length; i++) {
    const m = modes[i];
    const btn = document.getElementById(`btn-fluid-mode-${m}`);
    if (btn) btn.classList.toggle('active-btn', m === activeMode);
  }

  const classicWrap = document.getElementById('fluid-classic-controls');
  const oilWrap = document.getElementById('oil-paint-controls');
  const isClassic = activeMode === 'fluid';
  if (classicWrap) classicWrap.style.display = isClassic ? 'flex' : 'none';
  if (oilWrap) oilWrap.style.display = isClassic ? 'none' : 'flex';

  const ctrlFluidity = document.getElementById('control-fluidity');
  const ctrlBristles = document.getElementById('control-bristles');
  if (ctrlFluidity) ctrlFluidity.style.display = isClassic ? 'flex' : 'none';
  if (ctrlBristles) ctrlBristles.style.display = isClassic ? 'flex' : 'none';

  const catFluid = document.getElementById('cat-fluid');
  const catOil = document.getElementById('cat-oil');
  if (catFluid) catFluid.style.display = isClassic ? 'block' : 'none';
  if (catOil) catOil.style.display = isClassic ? 'none' : 'block';

  // Highlight/hide mode-specific rows inside #oil-paint-controls cleanly
  const rowClumps = document.getElementById('oil-row-clumps');
  const rowClumpSize = document.getElementById('oil-row-clump-size');
  const rowLoad = document.getElementById('oil-row-load');
  const rowImpasto = document.getElementById('oil-row-impasto');
  const rowViscosity = document.getElementById('oil-row-viscosity');
  const rowPickup = document.getElementById('oil-row-pickup');
  const titleMode = document.getElementById('oil-mode-badge');

  const isSpatula = activeMode === 'spatula';
  const isBlade = isSpatula || activeMode === 'scraper';
  const isBlender = activeMode === 'blender';
  const isFluidToolActive = !engine || !engine.brush || engine.brush.type === 'fluid';
  const showOilTipSliders = isFluidToolActive && !isClassic;
  if (rowClumps) rowClumps.style.display = (showOilTipSliders && !isBlade) ? 'block' : 'none';
  if (rowClumpSize) rowClumpSize.style.display = (showOilTipSliders && !isBlade) ? 'block' : 'none';
  if (rowLoad) rowLoad.style.display = (showOilTipSliders && activeMode === 'oil') ? 'block' : 'none';
  if (rowImpasto) rowImpasto.style.display = (showOilTipSliders && activeMode !== 'scraper') ? 'block' : 'none';
  if (rowViscosity) rowViscosity.style.display = activeMode === 'scraper' ? 'none' : 'flex';
  if (rowPickup) rowPickup.style.display = activeMode === 'scraper' ? 'none' : 'flex';

  const setElDisp = (id, vis) => {
    const node = document.getElementById(id);
    if (node) node.style.display = vis;
  };
  const showClassicTipSliders = isFluidToolActive && isClassic;
  setElDisp('fluid-tip-flow-control', showClassicTipSliders ? 'block' : 'none');
  setElDisp('fluid-tip-pickup-control', showClassicTipSliders ? 'block' : 'none');
  setElDisp('fluid-tip-depth-control', showClassicTipSliders ? 'block' : 'none');
  setElDisp('group-fluid-pressure-height', showClassicTipSliders ? '' : 'none');
  setElDisp('oil-spatula-hold-control', (isFluidToolActive && isSpatula) ? 'block' : 'none');
  setElDisp('oil-spatula-push-control', (isFluidToolActive && isSpatula) ? 'block' : 'none');
  setElDisp('oil-spatula-spread-row', isSpatula ? 'flex' : 'none');

  const spatulaHoldSlider = document.getElementById('slider-oil-spatula-hold');
  const spatulaHoldValEl = document.getElementById('val-oil-spatula-hold');
  const holdVal = Math.max(0, Math.min(10, Math.round(oilSettings.spatulaHold ?? 0)));
  if (spatulaHoldSlider) spatulaHoldSlider.value = String(holdVal);
  if (spatulaHoldValEl) spatulaHoldValEl.innerText = holdVal <= 0 ? 'AUTO CLEAN' : `${holdVal}x`;

  const spatulaPushSlider = document.getElementById('slider-oil-spatula-push');
  const spatulaPushValEl = document.getElementById('val-oil-spatula-push');
  const pushVal = Math.max(0, Math.min(100, Math.round(oilSettings.spatulaPush ?? 10)));
  if (spatulaPushSlider) spatulaPushSlider.value = String(pushVal);
  if (spatulaPushValEl) spatulaPushValEl.innerText = `${pushVal}%`;

  const spatulaSpreadSlider = document.getElementById('slider-oil-spatula-spread');
  const spatulaSpreadValEl = document.getElementById('val-oil-spatula-spread');
  const spreadVal = Math.max(0, Math.min(100, Math.round(oilSettings.spatulaSpread ?? 0)));
  if (spatulaSpreadSlider) {
    spatulaSpreadSlider.value = String(spreadVal);
    spatulaSpreadSlider.style.setProperty('--fill', `${spreadVal}%`);
  }
  if (spatulaSpreadValEl) spatulaSpreadValEl.innerText = `${spreadVal}%`;

  const rowDeplete = document.getElementById('oil-row-deplete');
  if (rowDeplete) rowDeplete.style.display = activeMode === 'oil' ? 'block' : 'none';
  const btnAutoReload = document.getElementById('btn-oil-auto-reload');
  if (btnAutoReload) {
    btnAutoReload.style.display = (activeMode === 'oil' || isBlender) ? '' : 'none';
    const isAuto = oilSettings.autoReload !== false;
    btnAutoReload.classList.toggle('active-btn', isAuto);
    btnAutoReload.innerText = isBlender
      ? (isAuto ? 'AUTO WRING' : 'HOLD PAINT')
      : (isAuto ? 'AUTO LOAD' : 'MANUAL LOAD');
  }
  const btnReload = document.getElementById('btn-oil-reload');
  if (btnReload) {
    btnReload.innerText = isBlender ? 'CLEAN SPONGE' : (isSpatula ? 'CLEAN BLADE' : 'CLEAN / LOAD');
  }

  const labels = {
    fluid: 'CLASSIC FLUID (CTRL+1)',
    oil: 'OIL IMPASTO (CTRL+2)',
    spatula: 'SPATULA KNIFE (CTRL+3)',
    blender: 'SPONGE BLENDER (CTRL+4)',
    scraper: 'PAINT SCRAPER (CTRL+5)'
  };
  if (titleMode) titleMode.innerText = labels[activeMode] || 'OIL PAINT';

  // Swap oil vs porous-sponge parameter labels dynamically
  const setLabel = (id, text) => {
    const el = document.getElementById(id);
    if (el) el.innerText = text;
  };
  setLabel('lbl-oil-impasto', isBlender ? 'BLOT / STIPPLE RELIEF' : 'IMPASTO RELIEF');
  setLabel('lbl-oil-clumps', isBlender ? 'SPONGE PORE DENSITY' : 'BRISTLE CLUMPS');
  setLabel('lbl-oil-clump-size', isBlender ? 'FOAM WALL THICKNESS' : 'CLUMP RELATIVE SIZE');
  setLabel('lbl-oil-viscosity', isBlender ? 'SPONGE DAMPNESS' : 'VISCOSITY (BINGHAM)');
  setLabel('lbl-oil-pickup', isBlender ? 'PIGMENT ABSORPTION' : 'PIGMENT PICKUP');
  setLabel('lbl-oil-pressure-crush', isBlender ? 'SPONGE SQUISH' : 'PRESSURE CRUSH');
  setLabel('lbl-oil-gloss', isBlender ? 'WET BLEND SHEEN' : 'OIL SPECULAR GLOSS');
  setLabel('lbl-cat-oil-header', isBlender ? 'POROUS SPONGE PHYSICS' : 'OIL & IMPASTO PHYSICS');
  setLabel('lbl-oil-furrow', isBlender ? 'PORE STIPPLE DEPTH' : 'BRISTLE FURROW DEPTH');
  setLabel('lbl-oil-hair-contrast', isBlender ? 'CELL PORE CONTRAST' : 'SUB-CLUMP CONTRAST');

  const pressureOpacLbl = document.getElementById('lbl-pressure-opacity');
  if (pressureOpacLbl && (!engine || engine.brush?.type === 'fluid')) {
    pressureOpacLbl.innerText = isClassic ? 'AFFECTED OPACITY' : (isBlender ? 'SPONGE SQUISH' : 'PRESSURE CRUSH');
  }

  const syncControl = (sliderId, valId, val, unit = '%', signed = false) => {
    const s = document.getElementById(sliderId);
    const vEl = document.getElementById(valId);
    if (s) s.value = String(val);
    if (vEl) {
      const r = Math.round(val);
      vEl.innerText = (signed && r > 0) ? `+${r}${unit}` : `${r}${unit}`;
    }
  };

  // Sync Impasto / Stipple Relief slider (-50..+50% centered .s-range for Sponge; 0..100% otherwise)
  const impSlider = document.getElementById('slider-oil-impasto');
  if (impSlider) {
    impSlider.min = isBlender ? '-50' : '0';
    impSlider.max = isBlender ? '50' : '100';
    impSlider.step = '1';
    impSlider.classList.toggle('s-range', isBlender);
  }
  const impResetBtn = document.getElementById('btn-reset-oil-impasto');
  if (impResetBtn) {
    impResetBtn.style.display = isBlender ? 'inline-flex' : 'none';
  }
  syncControl(
    'slider-oil-impasto',
    'val-oil-impasto',
    oilSettings.impasto ?? (isBlender ? 0 : 75),
    '%',
    isBlender
  );
  syncControl('slider-oil-viscosity', 'val-oil-viscosity', oilSettings.viscosity ?? (isBlender ? 65 : 70), '%');
  syncControl('slider-oil-pickup', 'val-oil-pickup', oilSettings.pickup ?? (isBlender ? 75 : 55), '%');
  syncControl('slider-oil-clumps', 'val-oil-clumps', oilSettings.clumps ?? (isBlender ? 24 : 22), '');
  syncControl('slider-oil-clump-size', 'val-oil-clump-size', oilSettings.clumpSize ?? 100, '%');
  syncControl('slider-oil-pressure-crush', 'val-oil-pressure-crush', oilSettings.pressureCrush ?? (activeMode === 'spatula' ? 85 : (isBlender ? 60 : 65)), '%');
  syncControl('slider-oil-gloss', 'val-oil-gloss', oilSettings.gloss ?? (isBlender ? 45 : (activeMode === 'scraper' ? 0 : 85)), '%');
  syncControl('slider-oil-furrow', 'val-oil-furrow', oilSettings.furrowDepth ?? (isBlender ? 55 : 42), '%');
  syncControl('slider-oil-hair-contrast', 'val-oil-hair-contrast', oilSettings.hairContrast ?? (isBlender ? 55 : 48), '%');
  syncControl('slider-oil-tip-hardness', 'val-oil-tip-hardness', oilSettings.tipHardness ?? (isBlender ? 55 : 75), '%');
  syncControl('slider-oil-tip-angle', 'val-oil-tip-angle', oilSettings.tipAngle ?? 0, '°');
  syncControl('slider-oil-height-shield', 'val-oil-height-shield', oilSettings.heightShield ?? 65, '%');

  const chkStack = document.getElementById('chk-oil-stack');
  if (chkStack) chkStack.checked = oilSettings.stackHeight !== false;
  const chkFollow = document.getElementById('chk-oil-follow-stroke');
  if (chkFollow) chkFollow.checked = !!oilSettings.followStroke;
  const chkShading = document.getElementById('chk-oil-shading');
  if (chkShading) chkShading.checked = oilSettings.shading !== false;

  renderOilBristlePreview(engine);
}

// ---------------------------------------------------------------------------
// Solver Access & Prewarm
// ---------------------------------------------------------------------------
export function getGpuOilSolver(engine, opts = {}) {
  const gr = engine && engine.gpuRenderer;
  if (!gr || !gr.supported || gr._contextLost || !gr.gl || gr.gl.isContextLost()) return null;
  if (!gr.oilSolver) {
    gr.oilSolver = new GpuOilSolver(gr, opts);
  } else if (!opts.deferCompile && !gr.oilSolver.ready) {
    gr.oilSolver.ensureReadySync();
  }
  return gr.oilSolver.ready ? gr.oilSolver : null;
}

export function warmOilSolver(engine) {
  if (!engine) return null;
  if (engine.app && typeof engine.app.getCurrentTipSettings === 'function') {
    const ts = engine.app.getCurrentTipSettings();
    if (ts) syncOilSettingsFromTip(ts);
  }
  prepareOilTipMaps(engine);
  const solver = getGpuOilSolver(engine);
  if (solver && solver.prewarmPipelines) {
    solver.prewarmPipelines(engine, _tipRaw, _tipBump, _tipGray, _preparedTipVersionCounter);
  }
  return solver;
}

export async function warmOilSolverAsync(engine, opts = {}) {
  if (!engine || opts.shouldAbort?.()) return null;
  const gr = engine.gpuRenderer;
  if (!gr || !gr.supported || gr._contextLost || !gr.gl || gr.gl.isContextLost()) return null;
  if (engine.app && typeof engine.app.getCurrentTipSettings === 'function') {
    const ts = engine.app.getCurrentTipSettings();
    if (ts) syncOilSettingsFromTip(ts);
  }
  prepareOilTipMaps(engine);
  if (!gr.oilSolver) {
    gr.oilSolver = new GpuOilSolver(gr, { deferCompile: true });
  }
  const solver = gr.oilSolver;
  const ok = await solver.ensureReadyAsync(opts);
  if (!ok || opts.shouldAbort?.()) return null;
  if (!opts.skipPipelinePrewarm && solver.prewarmPipelinesAsync) {
    await solver.prewarmPipelinesAsync(engine, _tipRaw, _tipBump, _tipGray, _preparedTipVersionCounter, opts);
  }
  return solver.ready ? solver : null;
}

export function clearOilPassiveArchive(engine, layerIndex = null) {
  const solver = engine?.gpuRenderer?.oilSolver;
  if (solver && typeof solver.clearPassiveArchive === 'function') {
    solver.clearPassiveArchive(engine, layerIndex);
  }
}

export function clearOilHeightMap(engine) {
  if (!engine || engine.isDrawing) return false;
  const solver = engine.gpuRenderer?.oilSolver;
  if (!solver || solver.active) return false;
  if (typeof solver.flushPendingCommits === 'function' && solver.hasPendingCommits?.()) {
    solver.flushPendingCommits(engine);
  }
  if (typeof solver.clearPassiveArchive === 'function') {
    solver.clearPassiveArchive(engine, engine.activeLayer);
  }
  if (typeof solver.trimPooledResources === 'function') {
    solver.trimPooledResources({ aggressive: false });
  }
  engine.gpuRenderer?.requestRender?.();
  return true;
}

function getModeInt(modeStr) {
  if (modeStr === 'spatula') return 1;
  if (modeStr === 'blender') return 2;
  if (modeStr === 'scraper') return 3;
  return 0;
}

// ---------------------------------------------------------------------------
// Public Stroke Lifecycle
// ---------------------------------------------------------------------------
export function startOilPaintStroke(engine, worldPos) {
  if (engine.activeOilBrush || engine.gpuRenderer?.oilSolver?.active) {
    cancelOilPaintStroke(engine);
  }

  if (engine.currentProjectId !== '__prewarm__' && engine.app && typeof engine.app.getCurrentTipSettings === 'function') {
    const ts = engine.app.getCurrentTipSettings();
    if (ts) syncOilSettingsFromTip(ts);
  }

  const rawSize = worldPos.size || engine.brush.size || 50;
  const radius = Math.max(2.0, rawSize * 0.5);
  const baseColor = parseColor(worldPos.color || engine.brush.color);

  prepareOilTipMaps(engine);
  const modeStr = oilSettings.mode || 'oil';
  const isSponge = modeStr === 'blender';

  const initLoad = oilSettings.autoReload ? 1.0 : _bristleModel.avgLoad;
  if (isSponge) {
    _spongeState.seed = Math.random() * 997.0 + 1.0;
    if (oilSettings.autoReload) {
      _spongeState.avgLoad = 0.0;
      _spongeState.zoneLoads = null;
      _spongeState.pickupColor = null;
    }
  } else {
    const isBlade = (modeStr === 'spatula' || modeStr === 'scraper');
    _bristleModel.ensureLayout(isBlade ? 24 : (oilSettings.clumps || 22), _preparedTipVersionCounter, isBlade);
    if (oilSettings.autoReload) {
      _bristleModel.reload(baseColor);
    } else {
      _bristleModel.spineBendX = 0;
      _bristleModel.spineBendY = 0;
    }
    const tipOffsetAngle = ((oilSettings.tipAngle ?? 0) * Math.PI) / 180.0;
    const rotAngle = (engine?.rotation || 0) + tipOffsetAngle;
    _bristleModel.beginStroke(worldPos.x, worldPos.y, radius, 1, 0, rotAngle);
  }

  const switchedToolMode = !!(_lastOilResMode && _lastOilResMode !== modeStr);
  if (modeStr === 'spatula' && (oilSettings.autoReload || switchedToolMode)) {
    _knifeState.avgLoad = 0.0;
    _knifeState.slotLoads = null;
    _knifeState.pickupColor = null;
  }
  const solver = getGpuOilSolver(engine);
  _lastOilResMode = modeStr;
  const isLoadless = (modeStr === 'spatula' || modeStr === 'blender' || modeStr === 'scraper');
  const resetRes = !!(oilSettings.autoReload || modeStr === 'scraper' || switchedToolMode);
  const initCol01 = isLoadless
    ? { r: 0.0, g: 0.0, b: 0.0 }
    : { r: baseColor.r / 255.0, g: baseColor.g / 255.0, b: baseColor.b / 255.0 };
  const loadStart = isLoadless ? 0.0 : initLoad;

  const useGpu = !!(solver && solver.beginStroke(
    engine,
    worldPos,
    _tipRaw,
    _tipBump,
    _tipGray,
    _preparedTipVersionCounter,
    initCol01,
    loadStart,
    resetRes
  ));

  const angleTracker = new FollowStrokeAngleTracker(0);
  angleTracker.resetAt(worldPos.x, worldPos.y, 0);

  engine.activeOilBrush = {
    useGpu,
    angleTracker,
    p0: { x: worldPos.x, y: worldPos.y },
    p1: null,
    midPrev: { x: worldPos.x, y: worldPos.y },
    lastPos: { x: worldPos.x, y: worldPos.y },
    prevDir: { x: 1, y: 0 },
    radius,
    baseColor,
    prevStepColor: { r: baseColor.r / 255.0, g: baseColor.g / 255.0, b: baseColor.b / 255.0 },
    totalDist: 0.0,
    hasPainted: false,
    knifeTouchDone: false,
    smoothKnifeCrush: null,
    smoothKnifePressure: null,
    lastOpacity: worldPos.opacity ?? 1.0,
    lastPressure: worldPos.pressure ?? 1.0,
    curPressure: worldPos.pressure ?? 1.0,
    curRadius: radius,
    vFactor: 0.0,
    curVFactor: 0.0
  };

  renderOilBristlePreview(engine);
}

function runOilStep(engine, ob, from, to, radius, opacity, baseColor, pressure, vFactor = (ob.vFactor || 0.0), isDab = false) {
  const rawDx = to.x - from.x;
  const rawDy = to.y - from.y;
  const dist = Math.hypot(rawDx, rawDy);
  const safeDist = dist > 0.0001 ? dist : 0.001;
  const dirX = dist > 0.0001 ? rawDx / dist : (ob.prevDir ? ob.prevDir.x : 1.0);
  const dirY = dist > 0.0001 ? rawDy / dist : (ob.prevDir ? ob.prevDir.y : 0.0);

  const brushAngleJitter = engine?.brush?.jitterAngle || 0;
  const stepAngleJitter = brushAngleJitter > 0.001 ? ((Math.random() - 0.5) * 2.0 * brushAngleJitter) : 0.0;
  const baseHueJitter = engine?.brush?.jitterHue || 0;
  let stepColor = baseColor;
  if (baseHueJitter > 0.005) {
    const hsl = rgbToHsl(baseColor.r, baseColor.g, baseColor.b);
    const hShift = (Math.random() - 0.5) * baseHueJitter * 180.0;
    stepColor = hslToRgb((hsl.h + hShift + 360) % 360, hsl.s, hsl.l);
  }

  const effPressure = engine?.brush?.pressureEnabled !== false ? Math.max(0.04, Math.min(1.0, pressure || 1.0)) : 0.85;
  const brushFlow = engine?.brush?.flow !== undefined ? Math.max(0.0, Math.min(1.0, engine.brush.flow)) : 1.0;
  const brushOpacity = engine?.brush?.opacity !== undefined ? Math.max(0.0, Math.min(1.0, engine.brush.opacity)) : 1.0;
  const modeStr = oilSettings.mode || 'oil';
  const modeInt = getModeInt(modeStr);
  const isBlender = modeInt === 2;

  const activeFollowStroke = !!oilSettings.followStroke;
  const activeTipAngle = oilSettings.tipAngle ?? 0;
  let strokeFollowAngle = 0.0;
  let didSnapAngle = false;
  if (activeFollowStroke) {
    if (!ob.angleTracker) {
      ob.angleTracker = new FollowStrokeAngleTracker(0);
      ob.angleTracker.resetAt(from.x, from.y, 0);
    }
    const follow = ob.angleTracker.update(to.x, to.y, radius, isDab);
    strokeFollowAngle = follow.angle;
    didSnapAngle = follow.didSnap;
  }
  const tipOffsetAngle = (activeTipAngle * Math.PI) / 180.0;
  const rotAngle = (engine?.rotation || 0) + strokeFollowAngle + tipOffsetAngle + stepAngleJitter;

  const viscosity = Math.max(0.0, Math.min(1.0, (oilSettings.viscosity ?? (isBlender ? 65 : 70)) / 100.0));
  const speedHeightVal = engine?.brush?.speedHeight || 0;
  const vFac = Math.max(0.0, Math.min(1.0, vFactor || 0.0));
  const baseImpasto = isBlender
    ? Math.max(-1.0, Math.min(1.0, (oilSettings.impasto ?? 0) / 50.0))
    : Math.max(0.0, Math.min(1.0, (oilSettings.impasto ?? 75) / 100.0));
  let impasto = baseImpasto;
  if (Math.abs(speedHeightVal) > 0.01 && vFac > 0.0001) {
    const shRatio = speedHeightVal / 100.0;
    if (isBlender) {
      impasto = Math.max(-1.0, Math.min(1.0, baseImpasto + vFac * shRatio));
    } else if (shRatio >= 0) {
      impasto = Math.max(0.0, Math.min(2.0, baseImpasto + vFac * shRatio * (0.55 + 0.65 * baseImpasto)));
    } else {
      impasto = Math.max(0.0, baseImpasto * (1.0 + vFac * shRatio * 0.95));
    }
  }
  const shadeImpasto = isBlender
    ? 0.72
    : Math.max(
        baseImpasto,
        speedHeightVal > 0 ? Math.min(1.0, baseImpasto + (speedHeightVal / 100.0) * 0.85) : baseImpasto
      );
  const pickupRatio = Math.max(0.0, Math.min(1.0, (oilSettings.pickup ?? (isBlender ? 75 : 55)) / 100.0));
  const activeCrushPct = oilSettings.pressureCrush ?? (modeInt === 1 ? 85 : (isBlender ? 60 : 65));
  const baseCrush = Math.max(0.0, Math.min(1.0, activeCrushPct / 100.0));
  const crushSens = engine?.brush?.pressureEnabled !== false
    ? Math.max(0.0, Math.min(2.0, engine?.brush?.pressureOpacityInfluence ?? 1.0))
    : 0.0;
  let pressureCrush = baseCrush;
  let stepPressure = effPressure;
  if (crushSens > 0.01) {
    if (modeInt === 1) {
      const knifePressMod = Math.min(1.0, Math.pow(effPressure, 1.45 * Math.max(0.30, Math.min(1.4, crushSens))));
      pressureCrush = Math.max(0.0, Math.min(1.0, baseCrush * knifePressMod));
    } else {
      const pressPow = Math.pow(effPressure, 1.35 * Math.max(0.35, Math.min(1.6, crushSens)));
      pressureCrush = Math.max(0.0, Math.min(1.0, baseCrush * pressPow * Math.min(1.35, 0.35 + 0.65 * crushSens)));
    }
  }
  if (modeInt === 1) {
    if (!ob.knifeTouchDone || ob.smoothKnifeCrush === null || ob.smoothKnifeCrush === undefined) {
      ob.smoothKnifeCrush = pressureCrush;
      ob.smoothKnifePressure = effPressure;
    } else if (!isDab && dist > 0.001) {
      const dampLen = Math.max(12.0, radius * 0.55);
      const alpha = 1.0 - Math.exp(-safeDist / dampLen);
      const maxRate = Math.max(0.004, safeDist / Math.max(36.0, radius * 1.40));
      const dCrush = Math.max(-maxRate, Math.min(maxRate, (pressureCrush - ob.smoothKnifeCrush) * alpha));
      ob.smoothKnifeCrush = Math.max(0.0, Math.min(1.0, ob.smoothKnifeCrush + dCrush));
      const dPress = Math.max(-maxRate, Math.min(maxRate, (effPressure - ob.smoothKnifePressure) * alpha));
      ob.smoothKnifePressure = Math.max(0.04, Math.min(1.0, ob.smoothKnifePressure + dPress));
    }
    pressureCrush = ob.smoothKnifeCrush;
    stepPressure = ob.smoothKnifePressure;
  }
  const gloss = Math.max(0.0, Math.min(1.0, (oilSettings.gloss ?? (isBlender ? 45 : 85)) / 100.0));
  const furrowDepth = Math.max(0.0, Math.min(1.0, (oilSettings.furrowDepth ?? (isBlender ? 55 : 42)) / 100.0));
  const hairContrast = Math.max(0.0, Math.min(1.0, (oilSettings.hairContrast ?? (isBlender ? 55 : 48)) / 100.0));
  const tipHardness = Math.max(0.0, Math.min(1.0, (oilSettings.tipHardness ?? (isBlender ? 55 : 75)) / 100.0));
  const heightShield = Math.max(0.0, Math.min(1.0, (oilSettings.heightShield ?? 65) / 100.0));
  const activeClumps = oilSettings.clumps || (isBlender ? 24 : 22);
  const clumpSizeScale = Math.max(0.25, Math.min(2.5, (oilSettings.clumpSize ?? 100) / 100.0));
  const activeStackHeight = !!oilSettings.stackHeight;
  const activeShading = !!oilSettings.shading;
  const loadSpan = oilSettings.loadSpan ?? 750;

  // Opacity = pigment/paint density on bristles (combines top Opacity slider with S-OPAC)
  const speedOpacVal = engine?.brush?.speedOpacity || 0;
  const rawSpeedOpac = speedOpacVal > 0
    ? (1.0 + vFac * (speedOpacVal / 100.0))
    : Math.max(0.05, Math.min(1.0, opacity ?? 1.0));
  const strokeOpacity = brushOpacity <= 0.001
    ? 0.0
    : Math.max(0.005, Math.min(1.0, brushOpacity * rawSpeedOpac));

  // Flow = rate at which paint flows out of bristles onto canvas AND out of the bristle reservoir
  const paintSupply = brushFlow <= 0.001 ? 0.0 : Math.max(0.01, Math.min(1.0, brushFlow));
  const flowDepleteScale = brushFlow <= 0.001 ? 0.0 : (0.18 + 0.82 * brushFlow);

  let stepInfo = null;
  let sweepR;
  let coarseReachR;
  let minX;
  let minY;
  let maxX;
  let maxY;
  let pickupMinX;
  let pickupMinY;
  let pickupMaxX;
  let pickupMaxY;
  let activeBuf;
  let activeZoneCount;
  const cosR = Math.cos(-rotAngle);
  const sinR = Math.sin(-rotAngle);
  const isRigidBlade = (modeInt === 1 || modeInt === 3);

  if (isBlender) {
    const spongeLayout = buildSpongeZoneLayout({
      buf: _spongeState.buf,
      tipRaw: _tipRaw,
      tipRes: TIP_RES,
      fromX: from.x,
      fromY: from.y,
      toX: to.x,
      toY: to.y,
      radius,
      rotAngle,
      strokeSeed: _spongeState.seed
    });
    sweepR = radius * 1.24;
    coarseReachR = sweepR * 1.15;
    minX = Math.min(spongeLayout.minX, Math.min(from.x, to.x) - sweepR);
    minY = Math.min(spongeLayout.minY, Math.min(from.y, to.y) - sweepR);
    maxX = Math.max(spongeLayout.maxX, Math.max(from.x, to.x) + sweepR);
    maxY = Math.max(spongeLayout.maxY, Math.max(from.y, to.y) + sweepR);
    activeBuf = _spongeState.buf;
    activeZoneCount = spongeLayout.zoneCount;
  } else {
    _bristleModel.ensureLayout(isRigidBlade ? 24 : activeClumps, _preparedTipVersionCounter, isRigidBlade);
    stepInfo = _bristleModel.stepSegment({
      fromX: from.x,
      fromY: from.y,
      toX: to.x,
      toY: to.y,
      radius,
      pressure: effPressure,
      rotAngle,
      viscosity,
      pressureCrush,
      furrowDepth,
      loadSpan,
      depleteEnabled: !!oilSettings.depleteEnabled && modeInt === 0,
      flowDepleteScale,
      isRigidBlade,
      clumpSizeScale: isRigidBlade ? 1.0 : clumpSizeScale,
      snapRot: didSnapAngle || isDab
    });
    if (isRigidBlade) {
      const lx0 = _tipUvBounds[0] * 2.0 - 1.0;
      const ly0 = _tipUvBounds[1] * 2.0 - 1.0;
      const lx1 = _tipUvBounds[2] * 2.0 - 1.0;
      const ly1 = _tipUvBounds[3] * 2.0 - 1.0;
      const rimPad = modeInt === 1 ? 11.0 : 2.0;
      const cx = 0.5 * (lx0 + lx1);
      const cy = 0.5 * (ly0 + ly1);
      const hx = 0.5 * (lx1 - lx0);
      const hy = 0.5 * (ly1 - ly0);
      const wcx = (cx * cosR + cy * sinR) * radius;
      const wcy = (-cx * sinR + cy * cosR) * radius;
      const whx = (Math.abs(cosR) * hx + Math.abs(sinR) * hy) * radius + rimPad;
      const why = (Math.abs(sinR) * hx + Math.abs(cosR) * hy) * radius + rimPad;
      minX = Math.min(from.x, to.x) + wcx - whx;
      maxX = Math.max(from.x, to.x) + wcx + whx;
      minY = Math.min(from.y, to.y) + wcy - why;
      maxY = Math.max(from.y, to.y) + wcy + why;
      const maxAbsLx = Math.max(Math.abs(lx0), Math.abs(lx1));
      const maxAbsLy = Math.max(Math.abs(ly0), Math.abs(ly1));
      sweepR = Math.hypot(maxAbsLx, maxAbsLy) * radius + rimPad;
      coarseReachR = sweepR * 1.05;
      if (modeInt === 1) {
        pickupMinX = Math.min(minX, stepInfo.minX);
        pickupMinY = Math.min(minY, stepInfo.minY);
        pickupMaxX = Math.max(maxX, stepInfo.maxX);
        pickupMaxY = Math.max(maxY, stepInfo.maxY);
      }
    } else {
      const viscSpreadPad = ((1.0 - viscosity) * pressureCrush * Math.pow(effPressure, 1.1) * 0.36);
      sweepR = radius * (1.28 + _bristleModel.splayMemory * 0.48 + viscSpreadPad);
      coarseReachR = sweepR * 1.15;
      minX = Math.min(stepInfo.minX, Math.min(from.x, to.x) - sweepR);
      minY = Math.min(stepInfo.minY, Math.min(from.y, to.y) - sweepR);
      maxX = Math.max(stepInfo.maxX, Math.max(from.x, to.x) + sweepR);
      maxY = Math.max(stepInfo.maxY, Math.max(from.y, to.y) + sweepR);
    }
    activeBuf = _bristleModel.buf;
    activeZoneCount = stepInfo.count;
  }

  const prevDistTotal = ob.totalDist;
  ob.totalDist += dist;

  const spatulaPush = modeInt === 1
    ? Math.max(0.0, Math.min(1.0, (oilSettings.spatulaPush ?? 10) / 100.0))
    : 0.0;
  const extraPad = isRigidBlade
    ? Math.ceil(Math.max(12, Math.min(20, radius * 0.08)) + spatulaPush * 16.0)
    : Math.ceil(Math.max(12, radius * 0.22));

  const prevTube = ob.prevStepColor || { r: stepColor.r / 255.0, g: stepColor.g / 255.0, b: stepColor.b / 255.0 };
  const nextTube = (modeInt === 1 || modeInt === 2 || modeInt === 3)
    ? { r: 0.0, g: 0.0, b: 0.0 }
    : { r: stepColor.r / 255.0, g: stepColor.g / 255.0, b: stepColor.b / 255.0 };

  if (hasActivePaintMask(engine)) {
    if (!doesBoxIntersectSelection(engine, minX - extraPad, minY - extraPad, maxX + extraPad, maxY + extraPad)) {
      ob.prevDir = { x: dirX, y: dirY };
      ob.prevStepColor = nextTube;
      return;
    }
  }

  const isInitTouch = (modeInt === 1 && !ob.knifeTouchDone);
  if (ob.useGpu) {
    const solver = getGpuOilSolver(engine);
    if (solver && solver.active) {
      solver.runStep(engine, {
        minX,
        minY,
        maxX,
        maxY,
        pickupMinX,
        pickupMinY,
        pickupMaxX,
        pickupMaxY,
        tipUvBounds: _tipUvBounds,
        extraPad,
        fromX: from.x,
        fromY: from.y,
        toX: to.x,
        toY: to.y,
        dirX,
        dirY,
        prevDX: ob.prevDir.x,
        prevDY: ob.prevDir.y,
        safeDist,
        prevDistTotal,
        isInitTouch,
        radius,
        coarseReachR,
        cosR,
        sinR,
        modeInt,
        clumpCount: activeZoneCount,
        poreDensity: activeClumps,
        clumpSizeScale,
        clumpBuf: activeBuf,
        clumpMinX: stepInfo ? stepInfo.clumpMinX : minX,
        clumpMinY: stepInfo ? stepInfo.clumpMinY : minY,
        clumpMaxX: stepInfo ? stepInfo.clumpMaxX : maxX,
        clumpMaxY: stepInfo ? stepInfo.clumpMaxY : maxY,
        maxClumpR: stepInfo ? stepInfo.maxClumpR : radius,
        impasto,
        shadeImpasto,
        viscosity,
        pickupRatio,
        pressure: stepPressure,
        pressureCrush,
        furrowDepth,
        hairContrast,
        strokeOpacity,
        paintSupply,
        surfToothWeight: 0.72,
        stackHeight: activeStackHeight,
        isShading: activeShading,
        gloss,
        heightShield,
        loadSpan,
        spatulaHold: modeInt === 1 ? Math.max(0, Math.min(10, oilSettings.spatulaHold ?? 0)) : 0,
        spatulaPush,
        spatulaSpread: modeInt === 1 ? Math.max(0.0, Math.min(1.0, (oilSettings.spatulaSpread ?? 0) / 100.0)) : 0.0,
        depleteStep: stepInfo ? stepInfo.depleteStep : 0,
        depleteEnabled: isBlender ? true : !!oilSettings.depleteEnabled,
        paintR: (modeInt === 1 || modeInt === 2 || modeInt === 3) ? 0 : stepColor.r,
        paintG: (modeInt === 1 || modeInt === 2 || modeInt === 3) ? 0 : stepColor.g,
        paintB: (modeInt === 1 || modeInt === 2 || modeInt === 3) ? 0 : stepColor.b,
        prevPaintR01: prevTube.r,
        prevPaintG01: prevTube.g,
        prevPaintB01: prevTube.b
      });
      if (modeInt === 1) ob.knifeTouchDone = true;
      ob.prevDir = { x: dirX, y: dirY };
      ob.prevStepColor = nextTube;
      return;
    }
  }

  // Minimal CPU Canvas2D fallback if WebGL2 float FBOs are unavailable
  if (isBlender) {
    runCpuSpongeFallbackStep(engine, to, radius, strokeOpacity * paintSupply, pressureCrush, hairContrast);
  } else {
    runCpuOilFallbackStep(engine, from, to, radius, stepColor, strokeOpacity * paintSupply * _bristleModel.avgLoad, modeInt);
  }
  ob.prevDir = { x: dirX, y: dirY };
  ob.prevStepColor = nextTube;
}

function runCpuOilFallbackStep(engine, from, to, radius, color, alpha, modeInt) {
  const minX = Math.floor(Math.min(from.x, to.x) - radius);
  const minY = Math.floor(Math.min(from.y, to.y) - radius);
  const maxX = Math.ceil(Math.max(from.x, to.x) + radius);
  const maxY = Math.ceil(Math.max(from.y, to.y) + radius);
  const sCX = engine.isStatic ? 0 : Math.floor(minX / engine.chunkSize);
  const eCX = engine.isStatic ? 0 : Math.floor(maxX / engine.chunkSize);
  const sCY = engine.isStatic ? 0 : Math.floor(minY / engine.chunkSize);
  const eCY = engine.isStatic ? 0 : Math.floor(maxY / engine.chunkSize);
  const layer = engine.activeLayer;

  for (let cx = sCX; cx <= eCX; cx++) {
    for (let cy = sCY; cy <= eCY; cy++) {
      const chunk = engine._getChunk(cx, cy);
      if (!chunk) continue;
      const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
      const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
      const scale = engine.isStatic ? (engine.dpiScale || 1) : 1;
      const ox = Math.max(lx, minX);
      const oy = Math.max(ly, minY);
      const ox2 = Math.min(lx + chunk.width, maxX);
      const oy2 = Math.min(ly + chunk.height, maxY);
      const dirtyRectPx = (ox2 > ox && oy2 > oy)
        ? { x: (ox - lx) * scale, y: (oy - ly) * scale, w: (ox2 - ox) * scale, h: (oy2 - oy) * scale }
        : null;
      backupChunkRect(engine, chunk, `${cx},${cy}`, dirtyRectPx, { layer, dirtyIsEmpty: false });
      const ctx = chunk.ctxs[layer];
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineWidth = radius * 2;
      if (modeInt === 3) {
        ctx.globalCompositeOperation = 'destination-out';
        ctx.strokeStyle = `rgba(0,0,0,${Math.min(1, alpha).toFixed(3)})`;
      } else if (modeInt === 0) {
        ctx.globalCompositeOperation = 'source-over';
        ctx.strokeStyle = `rgba(${color.r | 0},${color.g | 0},${color.b | 0},${Math.min(1, alpha).toFixed(3)})`;
      } else {
        ctx.restore();
        continue;
      }
      ctx.beginPath();
      ctx.moveTo(from.x - lx, from.y - ly);
      ctx.lineTo(to.x - lx, to.y - ly);
      ctx.stroke();
      ctx.restore();
      if (chunk.isEmpty) chunk.isEmpty[layer] = false;
      engine._markDirty(`${cx},${cy}`, layer, false, false, false, false, dirtyRectPx);
    }
  }
}

function runOilSegmentSubdivided(engine, ob, from, to, radius, opacity, baseColor, pressure) {
  const dist = Math.hypot(to.x - from.x, to.y - from.y);
  const startR = ob.curRadius ?? radius;
  const startP = ob.curPressure ?? pressure;
  const targetV = ob.vFactor || 0.0;
  const startV = ob.curVFactor ?? targetV;
  const avgR = (startR + radius) * 0.5;
  const spacingRatio = Math.max(0.002, Math.min(0.08, engine?.brush?.spacing ?? 0.05));
  const spScale = Math.max(0.35, spacingRatio / 0.05);
  const maxSubLen = Math.max(1.25, Math.min(7.0, avgR * 0.095) * spScale);
  const nSub = dist > maxSubLen ? Math.min(28, Math.ceil(dist / maxSubLen)) : 1;
  if (nSub <= 1) {
    runOilStep(engine, ob, from, to, radius, opacity, baseColor, pressure, targetV);
    ob.curRadius = radius;
    ob.curPressure = pressure;
    ob.curVFactor = targetV;
    return;
  }
  let prev = from;
  for (let i = 1; i <= nSub; i++) {
    const t = i / nSub;
    const pt = i === nSub ? to : { x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t };
    const rSub = startR + (radius - startR) * t;
    const pSub = startP + (pressure - startP) * t;
    const vSub = startV + (targetV - startV) * t;
    runOilStep(engine, ob, prev, pt, rSub, opacity, baseColor, pSub, vSub);
    prev = pt;
  }
  ob.curRadius = radius;
  ob.curPressure = pressure;
  ob.curVFactor = targetV;
}

function runSmoothedBezier(engine, ob, a, ctrl, b, radius, opacity, baseColor, pressure) {
  const dx1 = ctrl.x - a.x;
  const dy1 = ctrl.y - a.y;
  const dx2 = b.x - ctrl.x;
  const dy2 = b.y - ctrl.y;
  const len1 = Math.hypot(dx1, dy1);
  const len2 = Math.hypot(dx2, dy2);

  let subSteps = 1;
  if (len1 > 0.5 && len2 > 0.5) {
    const dot = (dx1 * dx2 + dy1 * dy2) / (len1 * len2);
    const clampedDot = dot < -1 ? -1 : (dot > 1 ? 1 : dot);
    const angle = Math.acos(clampedDot);
    if (angle > 0.06) {
      const avgLenStep = Math.max(2.0, radius * 0.095);
      const lenCap = Math.max(2, Math.ceil((len1 + len2) / (avgLenStep * 0.65)));
      subSteps = Math.min(8, lenCap, Math.max(2, Math.ceil(angle / 0.10)));
    }
  }

  const startR = ob.curRadius ?? radius;
  const startP = ob.curPressure ?? pressure;
  const targetV = ob.vFactor || 0.0;
  const startV = ob.curVFactor ?? targetV;
  let prevPt = a;
  for (let i = 1; i <= subSteps; i++) {
    const t = i / subSteps;
    const invT = 1.0 - t;
    const qx = invT * invT * a.x + 2.0 * invT * t * ctrl.x + t * t * b.x;
    const qy = invT * invT * a.y + 2.0 * invT * t * ctrl.y + t * t * b.y;
    const nextPt = i === subSteps ? b : { x: qx, y: qy };
    const rStep = startR + (radius - startR) * t;
    const pStep = startP + (pressure - startP) * t;
    ob.vFactor = startV + (targetV - startV) * t;
    runOilSegmentSubdivided(engine, ob, prevPt, nextPt, rStep, opacity, baseColor, pStep);
    prevPt = nextPt;
  }
  ob.vFactor = targetV;
}

export function paintOilOnChunks(engine, from, to, size, opacity, color, pressure = 1.0, _currentTime = performance.now(), vFactor = 0.0) {
  if (!engine.activeOilBrush) {
    startOilPaintStroke(engine, from);
  }
  const ob = engine.activeOilBrush;
  const isFirstMove = !ob.hasPainted;
  ob.hasPainted = true;
  ob.vFactor = vFactor || 0.0;

  const rawDx = to.x - from.x;
  const rawDy = to.y - from.y;
  const dist = Math.hypot(rawDx, rawDy) || 0.001;

  let radius = Math.max(2.0, (size || engine.brush.size || 50) * 0.5);
  const jSize = engine?.brush?.jitterSize || 0;
  if (jSize > 0.005) {
    const targetMod = Math.max(0.25, 1.0 + (Math.random() - 0.5) * 1.4 * jSize);
    ob.curSizeMod = (ob.curSizeMod ?? 1.0) * 0.65 + targetMod * 0.35;
    radius = Math.max(2.0, radius * ob.curSizeMod);
  }
  ob.radius = radius;

  let targetToX = to.x;
  let targetToY = to.y;
  const jPos = engine?.brush?.jitterPos || 0;
  if (jPos > 0.005) {
    const scR = radius * jPos * 0.45;
    targetToX += (Math.random() - 0.5) * 2.0 * scR;
    targetToY += (Math.random() - 0.5) * 2.0 * scR;
  }

  const baseColor = parseColor(color || engine.brush.color);
  ob.baseColor = baseColor;

  if (dist > 500.0) {
    ob.p0 = { x: targetToX, y: targetToY };
    ob.p1 = null;
    ob.midPrev = { x: targetToX, y: targetToY };
    ob.lastPos = { x: targetToX, y: targetToY };
    ob.angleTracker?.resetAt(targetToX, targetToY);
    return;
  }

  const spacingRatio = engine?.brush?.spacing !== undefined ? engine.brush.spacing : 0.05;
  const solver = ob.useGpu ? getGpuOilSolver(engine) : null;
  if (solver && solver.active) solver.beginMoveBatch();
  try {
    if (spacingRatio > 0.08) {
      const stepSp = Math.max(2.0, radius * 2.0 * spacingRatio);
      const prevPt = ob.lastPos || ob.p0;
      const segDx = targetToX - prevPt.x;
      const segDy = targetToY - prevPt.y;
      const segLen = Math.hypot(segDx, segDy);
      const dirX = segLen > 0.0001 ? segDx / segLen : (ob.prevDir?.x ?? 1.0);
      const dirY = segLen > 0.0001 ? segDy / segLen : (ob.prevDir?.y ?? 0.0);
      const nDabs = segLen >= stepSp ? Math.min(24, Math.floor(segLen / stepSp)) : 1;
      const dabDist = Math.max(0.6, Math.min(2.0, radius * 0.05));
      if (isFirstMove) {
        const startFrom = { x: prevPt.x - dirX * dabDist, y: prevPt.y - dirY * dabDist };
        runOilStep(engine, ob, startFrom, prevPt, radius, opacity, baseColor, pressure, vFactor, true);
      }
      for (let i = 1; i <= nDabs; i++) {
        const t = i / nDabs;
        const pt = i === nDabs ? { x: targetToX, y: targetToY } : {
          x: prevPt.x + segDx * t,
          y: prevPt.y + segDy * t
        };
        const dabFrom = { x: pt.x - dirX * dabDist, y: pt.y - dirY * dabDist };
        runOilStep(engine, ob, dabFrom, pt, radius, opacity, baseColor, pressure, vFactor, true);
      }
      ob.curRadius = radius;
      ob.curPressure = pressure;
      ob.curVFactor = vFactor || 0.0;
      ob.p0 = { x: targetToX, y: targetToY };
      ob.midPrev = { x: targetToX, y: targetToY };
      ob.p1 = null;
    } else if (!ob.p1) {
      const mid = { x: (ob.p0.x + targetToX) * 0.5, y: (ob.p0.y + targetToY) * 0.5 };
      runOilSegmentSubdivided(engine, ob, ob.p0, mid, radius, opacity, baseColor, pressure);
      ob.p1 = { x: targetToX, y: targetToY };
      ob.midPrev = mid;
    } else {
      const midNext = { x: (ob.p1.x + targetToX) * 0.5, y: (ob.p1.y + targetToY) * 0.5 };
      runSmoothedBezier(engine, ob, ob.midPrev, ob.p1, midNext, radius, opacity, baseColor, pressure);
      ob.p1 = { x: targetToX, y: targetToY };
      ob.midPrev = midNext;
    }
  } finally {
    if (solver && solver.active) solver.endMoveBatch(engine);
  }

  ob.lastPos = { x: targetToX, y: targetToY };
  ob.lastOpacity = opacity;
  ob.lastPressure = pressure;
}

export function endOilPaintStroke(engine) {
  if (!engine || !engine.activeOilBrush) return;
  const ob = engine.activeOilBrush;
  const p = ob.lastPos;
  const op = ob.lastOpacity ?? 1.0;
  const pr = ob.lastPressure ?? 1.0;
  const vf = ob.vFactor || 0.0;

  if (!ob.hasPainted) {
    const dabAngle = Math.random() * Math.PI * 2;
    const dabDist = Math.max(0.8, Math.min(2.5, ob.radius * 0.06));
    const dabTo = { x: p.x + Math.cos(dabAngle) * dabDist, y: p.y + Math.sin(dabAngle) * dabDist };
    runOilStep(engine, ob, p, dabTo, ob.radius, op, ob.baseColor, pr, vf, true);
  } else if (ob.p1 && ob.midPrev && Math.hypot(ob.p1.x - ob.midPrev.x, ob.p1.y - ob.midPrev.y) > 0.75) {
    runOilStep(engine, ob, ob.midPrev, ob.p1, ob.radius, op, ob.baseColor, pr, vf);
  }

  if (ob.useGpu) {
    const solver = getGpuOilSolver(engine);
    if (solver && solver.active) {
      solver.endStroke(engine);
    }
  }

  engine.activeOilBrush = null;
  renderOilBristlePreview(engine, !!ob.useGpu, true);
}

export function cancelOilPaintStroke(engine) {
  if (!engine) return;
  if (engine.gpuRenderer && engine.gpuRenderer.oilSolver) {
    engine.gpuRenderer.oilSolver.cancel(engine);
  }
  engine.activeOilBrush = null;
}

export function flushOilCaches(engine = null) {
  cancelOilPaintStroke(engine);
  if (_tipWorkCanvas) {
    _tipWorkCanvas.width = 0;
    _tipWorkCanvas.height = 0;
    _tipWorkCanvas = null;
    _tipWorkCtx = null;
  }
  _preparedTipRef = null;
  _preparedTipKey = '';
}
