import { hexToRgb } from '../colorUtils.js';
import { GpuWatercolorSolver } from './airWatercolorGpu.js';
import { FollowStrokeAngleTracker } from './followAngle.js';

/**
 * Air Paint — GPU WebGL2 Navier-Stokes Watercolor Wash Engine
 */

const TIP_RES = 64;

// Cached Air/Watercolor settings (0 DOM reads inside draw loop)
export const airSettings = {
  wetness: 100,     // 0..100
  streamFlow: 100,  // 0..100
  bloom: 50,        // 0..100
  edge: 30,         // 0..100
  granulation: 30,  // 0..100
  backrunEnabled: false,
  backrun: 55,      // 0..100
  gravityDrip: 0,   // 0 = off, >0 = on (0..100)
  waterTension: 55, // 0..100
  tipPour: 100,     // 0..100 (0 = crisp Draw silhouette, 100 = wet Pour puddle)
  followStroke: false,
  tipAngle: 0,      // -180..180 deg
  tipHardness: 55,  // 0..100
  pressureFlow: 35, // 0..100
  useHeightmap: false,
  heightSource: 'surface' // 'surface' | 'layer' | 'composite'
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
  airSettings.gravityDrip = tipSettings.airGravityDrip ?? 0;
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
const _airTipRgbaBytes = new Uint8Array(TIP_RES * TIP_RES * 4);
let _hasAirTip = false;
let _preparedAirTipRef = null;
let _preparedAirTipKey = '';
let _preparedAirTipVersionCounter = 0;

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
// HELPERS & BRUSH TIP PREPARATION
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

  // Spatial gradient of bump mass -> RGBA byte texture (R: alpha, G: bump, B: gradX, A: gradY)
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

function getNormalizedAirParams(engine = null, vFactor = 0) {
  const speedFlow = engine?.brush?.speedWater ?? 0;
  const speedFlowScale = Math.max(0.08, 1.0 + vFactor * (speedFlow / 100.0) * 0.85);
  return {
    wetness: Math.max(0.0, Math.min(1.0, airSettings.wetness / 100.0)),
    speedFlowScale,
    streamFlow: Math.max(0.0, Math.min(1.0, airSettings.streamFlow / 100.0)),
    bloom: Math.max(0.0, Math.min(1.0, airSettings.bloom / 100.0)),
    edge: Math.max(0.0, Math.min(1.0, airSettings.edge / 100.0)),
    granulation: Math.max(0.0, Math.min(1.0, airSettings.granulation / 100.0)),
    backrun: airSettings.backrunEnabled ? Math.max(0.0, Math.min(1.0, (airSettings.backrun ?? 55) / 100.0)) : 0.0,
    gravityDrip: Math.max(0.0, Math.min(1.0, (airSettings.gravityDrip ?? 0) / 100.0)),
    waterTension: Math.max(0.0, Math.min(1.0, (airSettings.waterTension ?? 55) / 100.0)),
    tipPour: Math.max(0.0, Math.min(1.0, (airSettings.tipPour ?? 100) / 100.0)),
    useHeightmap: !!airSettings.useHeightmap,
    heightSource: airSettings.heightSource === 'composite' ? 2 : (airSettings.heightSource === 'layer' ? 1 : 0)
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

  if (hasDrip) {
    const probeHit = (lowestRes && lowestRes.bottomHit) ? lowestRes : solver.consumeCompletedProbe?.();
    if (probeHit && probeHit.bottomHit) {
      const grow = Math.max(112, Math.ceil(ab.radius * 0.90 + 72));
      ab.dripExtraDown = Math.min(4096, (ab.dripExtraDown || 0) + grow);
      ab.dripReachY = Math.max(ab.dripReachY || bMaxY, probeHit.bottomY + grow);
      ab.simMaxY = Math.max(ab.simMaxY ?? -Infinity, ab.dripReachY);
      ab.probeCooldown = 2;
    } else if (shouldProbe) {
      ab.probeCooldown = 2;
    }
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

  const minX = isDab ? b.x : Math.min(a.x, ctrl.x, b.x);
  const minY = isDab ? b.y : Math.min(a.y, ctrl.y, b.y);
  const maxX = isDab ? b.x : Math.max(a.x, ctrl.x, b.x);
  const maxY = isDab ? b.y : Math.max(a.y, ctrl.y, b.y);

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
    p0: { x: startP.x, y: startP.y },
    p1: null,
    midPrev: { x: startP.x, y: startP.y },
    lastPos: { x: startP.x, y: startP.y },
    prevDir: null,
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
  if (!ab || !ab.useGpu) return;

  const solver = getGpuSolver(engine);
  if (!solver || !solver.active) return;

  ab.hasPainted = true;

  const pPrev = points[j - 1];
  const p = points[j];

  const radius = Math.max(3.0, (p.size || engine.brush.size || 70) * 0.5);
  const opacity = p.opacity !== undefined ? p.opacity : 1.0;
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

  syncAirSettingsFromEngine(engine);
  const params = getNormalizedAirParams(engine, ab.vFactor);
  const effPressure = engine?.brush?.pressureEnabled ? pressure : 1.0;
  const pFlowInf = (airSettings.pressureFlow ?? 35) / 100.0;
  const pressFlowScale = 1.0 - pFlowInf + pFlowInf * effPressure;
  const brushOpac = Math.max(0.0, Math.min(1.0, engine?.brush?.opacity ?? 0.55));
  const effOpacity = brushOpac <= 0.001 ? 0.0 : Math.max(0.01, Math.min(1.0, brushOpac * opacity * effPressure));
  const flowFactor = Math.max(0.03, Math.min(1.0, (engine?.brush?.flow ?? 0.70) * pressFlowScale * params.speedFlowScale));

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
}

export function endAirPaintStroke(engine) {
  const ab = engine.activeAirBrush;
  if (!ab) return;

  if (!ab.useGpu) {
    engine.activeAirBrush = null;
    return;
  }

  const solver = getGpuSolver(engine);
  if (!solver || !solver.active) {
    engine.activeAirBrush = null;
    return;
  }

  const p = ab.lastPos;
  const op = ab.lastOpacity ?? 1.0;
  const pr = ab.lastPressure ?? 1.0;
  const pAng = ab.lastAngle ?? null;

  syncAirSettingsFromEngine(engine);
  const params = getNormalizedAirParams(engine, ab.vFactor || 0);
  const effPressure = engine?.brush?.pressureEnabled ? pr : 1.0;
  const pFlowInf = (airSettings.pressureFlow ?? 35) / 100.0;
  const pressFlowScale = 1.0 - pFlowInf + pFlowInf * effPressure;
  const brushOpac = Math.max(0.0, Math.min(1.0, engine?.brush?.opacity ?? 0.55));
  const effOpacity = brushOpac <= 0.001 ? 0.0 : Math.max(0.01, Math.min(1.0, brushOpac * op * effPressure));
  const flowFactor = Math.max(0.03, Math.min(1.0, (engine?.brush?.flow ?? 0.70) * pressFlowScale * params.speedFlowScale));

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
  } else if (ab.p1 && ab.midPrev && Math.hypot(ab.p1.x - ab.midPrev.x, ab.p1.y - ab.midPrev.y) > 0.75) {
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
  engine.activeAirBrush = null;
}

export function clearAirParticles(engine = null) {
  if (engine && engine.gpuRenderer && engine.gpuRenderer.airSolver) {
    engine.gpuRenderer.airSolver.cancel(engine);
  }
  if (engine && engine.activeAirBrush) {
    engine.activeAirBrush = null;
  }
}

export function flushAirCaches(engine = null) {
  clearAirParticles(engine);
}
