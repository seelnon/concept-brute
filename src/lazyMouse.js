import { TOOLS } from './constants.js';
import { oilSettings } from './tools/oilPaint.js';
import { beginMainBrushBatch, flushMainBrushBatch } from './tools/mainBrushGpu.js';
import { beginEraserBatch, flushEraserBatch } from './tools/eraser.js';

const BONE_COUNT = 14;
const RING_SEGMENTS = 28;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export class LazyMouseController {
  constructor(engine) {
    this.engine = engine;

    // User-configurable parameters
    this.enabled = false;
    this.stringLengthPx = 48; // 8 .. 240 CSS px leash radius
    this.stiffness = 35;      // 0 .. 100 (0-99: elastic helper; 100: full straight line)
    this.wobble = 45;         // 0 .. 100 (soft-body dynamic bone elasticity)
    this.damping = 70;        // 10 .. 95 (how quickly wobble damps into straight line)
    this.colorMode = 'invert';// 'invert' | 'custom'
    this.customColor = '#2563eb';
    this.showRing = false;
    this.catchUpOnRelease = false;

    // Active drag state
    this.isDragging = false;
    this._paintStarted = false;
    this._lineModeAtStart = false;
    this._anchorWorld = { x: 0, y: 0 };
    this._nibWorld = { x: 0, y: 0 };
    this._cursorWorld = { x: 0, y: 0 };
    this._lastEmittedNib = { x: 0, y: 0 };
    this._startPressure = 1.0;
    this._lastActivePressure = 1.0;
    this._curPressure = 1.0;
    this._startMeta = null;
    this._lastMeta = null;
    this._dragStartTime = 0;

    // Dynamic bone chain (world coords & velocities)
    this._nx = new Float32Array(BONE_COUNT);
    this._ny = new Float32Array(BONE_COUNT);
    this._vx = new Float32Array(BONE_COUNT);
    this._vy = new Float32Array(BONE_COUNT);

    // Loop & baked WebGL vertex cache
    this._rafId = 0;
    this._lastTickTime = 0;
    this._settled = true;
    this._overlayVersion = 0;
    this._bakedVersion = -1;
    this._bakedData = null;
    this._segsScratch = [];
    this._bakedVertBuf = new Float32Array(128 * 48);

    // Optional 2D fallback canvas when WebGL2 is unavailable
    this._fallbackCanvas = null;
    this._fallbackCtx = null;
    this._fallbackDirtyRect = null;

    this.onChange = null;
  }

  isLineMode() {
    return this.stiffness >= 100;
  }

  shouldIntercept(toolType) {
    if (!this.enabled) return false;
    return (
      toolType !== TOOLS.LASSO &&
      toolType !== TOOLS.PICKER &&
      toolType !== TOOLS.REF_MOVE
    );
  }

  applyPreset(presetId) {
    if (presetId === 'soft') {
      this.stiffness = 35;
      this.stringLengthPx = 40;
      this.wobble = 45;
      this.damping = 70;
    } else if (presetId === 'liner') {
      this.stiffness = 72;
      this.stringLengthPx = 85;
      this.wobble = 35;
      this.damping = 78;
    } else if (presetId === 'line') {
      this.stiffness = 100;
      this.wobble = 55;
      this.damping = 68;
    }
    this.notifyChanged();
  }

  notifyChanged() {
    if (typeof this.onChange === 'function') {
      this.onChange(this);
    }
  }

  serialize() {
    return {
      enabled: !!this.enabled,
      stringLengthPx: this.stringLengthPx,
      stiffness: this.stiffness,
      wobble: this.wobble,
      damping: this.damping,
      colorMode: this.colorMode,
      customColor: this.customColor,
      showRing: !!this.showRing,
      catchUpOnRelease: !!this.catchUpOnRelease
    };
  }

  deserialize(data) {
    if (!data || typeof data !== 'object') return;
    if (typeof data.enabled === 'boolean') this.enabled = data.enabled;
    if (Number.isFinite(data.stringLengthPx)) this.stringLengthPx = clamp(data.stringLengthPx, 8, 240);
    if (Number.isFinite(data.stiffness)) this.stiffness = clamp(data.stiffness, 0, 100);
    if (Number.isFinite(data.wobble)) this.wobble = clamp(data.wobble, 0, 100);
    if (Number.isFinite(data.damping)) this.damping = clamp(data.damping, 10, 95);
    if (data.colorMode === 'invert' || data.colorMode === 'custom') this.colorMode = data.colorMode;
    if (typeof data.customColor === 'string' && /^#[0-9a-fA-F]{6}$/.test(data.customColor)) {
      this.customColor = data.customColor;
    }
    if (typeof data.showRing === 'boolean') this.showRing = data.showRing;
    if (typeof data.catchUpOnRelease === 'boolean') this.catchUpOnRelease = data.catchUpOnRelease;
  }

  _extractPressure(e, fallback = 1.0) {
    const engine = this.engine;
    const usePen = (e?.pointerType === 'pen' && engine?.brush?.pressureEnabled !== false);
    if (!usePen) return 1.0;
    let p = (e.pressure !== undefined && e.pressure > 0 && e.pressure !== 0.5)
      ? e.pressure
      : (e.pressure === 0.5 ? 0.5 : fallback);
    if (!Number.isFinite(p) || p <= 0) p = fallback;
    return clamp(p, 0.01, 1.0);
  }

  _worldToClient(wx, wy) {
    const engine = this.engine;
    const rect = engine.getContainerRect();
    const s = engine._worldToScreen(wx, wy);
    return {
      clientX: rect.left + s.x,
      clientY: rect.top + s.y
    };
  }

  _makeSynthEvent(wx, wy, pressure, timeStamp, baseMeta = null) {
    const c = this._worldToClient(wx, wy);
    const m = baseMeta || this._lastMeta || this._startMeta || {};
    return {
      clientX: c.clientX,
      clientY: c.clientY,
      pointerId: m.pointerId,
      pointerType: m.pointerType || 'mouse',
      pressure: pressure,
      tiltX: m.tiltX || 0,
      tiltY: m.tiltY || 0,
      buttons: m.buttons !== undefined ? m.buttons : 1,
      altKey: false,
      ctrlKey: false,
      metaKey: false,
      shiftKey: false,
      timeStamp: timeStamp,
      target: this.engine.container,
      _fromLazyMouse: true
    };
  }

  beginDrag(e) {
    const engine = this.engine;
    if (!engine) return false;
    const m = engine._getMousePos(e);
    const meta = {
      pointerId: e.pointerId,
      pointerType: e.pointerType || 'mouse',
      tiltX: Number.isFinite(e.tiltX) ? e.tiltX : 0,
      tiltY: Number.isFinite(e.tiltY) ? e.tiltY : 0,
      buttons: e.buttons !== undefined ? e.buttons : 1,
      altKey: !!e.altKey,
      ctrlKey: !!e.ctrlKey,
      metaKey: !!e.metaKey,
      shiftKey: !!e.shiftKey,
      timeStamp: e.timeStamp || performance.now()
    };

    const usePen = (meta.pointerType === 'pen' && engine.brush?.pressureEnabled !== false);
    const startP = usePen
      ? ((e.pressure !== undefined && e.pressure !== 0 && e.pressure !== 0.5) ? clamp(e.pressure, 0.01, 1.0) : 0.2)
      : 1.0;

    this.isDragging = true;
    this._paintStarted = false;
    this._lineModeAtStart = this.isLineMode();

    this._anchorWorld = { x: m.wx, y: m.wy };
    this._nibWorld = { x: m.wx, y: m.wy };
    this._cursorWorld = { x: m.wx, y: m.wy };
    this._lastEmittedNib = { x: m.wx, y: m.wy };

    this._startPressure = startP;
    this._lastActivePressure = startP;
    this._curPressure = startP;
    this._startMeta = meta;
    this._lastMeta = meta;
    this._dragStartTime = meta.timeStamp;
    this._lastTickTime = performance.now();
    this._settled = true;

    for (let i = 0; i < BONE_COUNT; i++) {
      this._nx[i] = m.wx;
      this._ny[i] = m.wy;
      this._vx[i] = 0;
      this._vy[i] = 0;
    }

    engine.isDrawing = true;
    engine.lastMousePos = { x: e.clientX, y: e.clientY };
    if (engine.onDrawStart) engine.onDrawStart();
    engine._updateCursor?.();
    engine._status?.(this._lineModeAtStart ? 'LAZY LINE' : 'LAZY STRING');

    this._bumpOverlay();
    return true;
  }

  onMoveEvent(e) {
    if (!this.isDragging) return;
    const engine = this.engine;
    const m = engine._getMousePos(e);
    let wx = m.wx;
    let wy = m.wy;

    // Optional 45-degree angle lock in Line Mode while Shift is held
    const shiftDown = Boolean(e.shiftKey || engine.keys?.['shift']);
    if (this._lineModeAtStart && shiftDown) {
      const dx = wx - this._anchorWorld.x;
      const dy = wy - this._anchorWorld.y;
      const dist = Math.hypot(dx, dy);
      if (dist > 1e-4) {
        const snapAng = Math.round(Math.atan2(dy, dx) / (Math.PI / 4)) * (Math.PI / 4);
        wx = this._anchorWorld.x + Math.cos(snapAng) * dist;
        wy = this._anchorWorld.y + Math.sin(snapAng) * dist;
      }
    }

    this._cursorWorld.x = wx;
    this._cursorWorld.y = wy;

    const p = this._extractPressure(e, this._lastActivePressure);
    if (e.pointerType === 'pen' && e.pressure > 0) {
      this._lastActivePressure = p;
    }
    this._curPressure = p;

    this._lastMeta = {
      pointerId: e.pointerId !== undefined ? e.pointerId : this._startMeta?.pointerId,
      pointerType: e.pointerType || this._startMeta?.pointerType || 'mouse',
      tiltX: Number.isFinite(e.tiltX) ? e.tiltX : (this._lastMeta?.tiltX || 0),
      tiltY: Number.isFinite(e.tiltY) ? e.tiltY : (this._lastMeta?.tiltY || 0),
      buttons: e.buttons !== undefined ? e.buttons : 1,
      timeStamp: e.timeStamp || performance.now()
    };

    engine.lastMousePos = { x: e.clientX, y: e.clientY };
    this._settled = false;
    this._ensureLoop();
  }

  _ensureLoop() {
    if (this._rafId || !this.isDragging) return;
    this._lastTickTime = performance.now();
    const tick = (now) => {
      this._rafId = 0;
      if (!this.isDragging) return;
      const dtMs = Math.max(1, Math.min(34, now - this._lastTickTime));
      this._lastTickTime = now;

      const stillMoving = this._stepPhysics(dtMs / 1000, now);
      this._bumpOverlay(true);

      if (stillMoving || !this._settled) {
        this._rafId = requestAnimationFrame(tick);
      }
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _stopLoop() {
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = 0;
    }
  }

  _startRealStrokeAtAnchor() {
    const engine = this.engine;
    const synthStart = this._makeSynthEvent(
      this._anchorWorld.x,
      this._anchorWorld.y,
      this._startPressure,
      this._dragStartTime,
      this._startMeta
    );
    engine._startStroke(synthStart);
    this._paintStarted = true;
    this._lastEmittedNib.x = this._anchorWorld.x;
    this._lastEmittedNib.y = this._anchorWorld.y;
  }

  _emitMoveToNib(nx, ny, pressure, ts) {
    const engine = this.engine;
    const bType = engine.brush.type;
    const isOilBatch = (
      bType === TOOLS.FLUID &&
      !!(oilSettings.mode && oilSettings.mode !== 'fluid') &&
      engine.gpuRenderer?.oilSolver &&
      typeof engine.gpuRenderer.oilSolver.beginMoveBatch === 'function'
    );
    const batchMain = (bType === TOOLS.BRUSH && engine.useGpuMainBrush);
    const batchEraser = (bType === TOOLS.ERASER && engine.useGpuEraser);

    const synthEvt = this._makeSynthEvent(nx, ny, pressure, ts, this._lastMeta);
    if (isOilBatch) engine.gpuRenderer.oilSolver.beginMoveBatch();
    if (batchMain) beginMainBrushBatch(engine);
    if (batchEraser) beginEraserBatch(engine);
    try {
      engine._moveStroke(synthEvt);
    } finally {
      if (batchEraser) flushEraserBatch(engine);
      if (batchMain) flushMainBrushBatch(engine);
      if (isOilBatch) engine.gpuRenderer.oilSolver.endMoveBatch(engine);
    }
    this._lastEmittedNib.x = nx;
    this._lastEmittedNib.y = ny;
  }

  _stepPhysics(dtSec, nowMs) {
    const engine = this.engine;
    const zoom = Math.max(0.05, engine?.zoom || 1);
    const substeps = 2;
    const subDt = dtSec / substeps;

    const leashWorld = this.stringLengthPx / zoom;
    const curX = this._cursorWorld.x;
    const curY = this._cursorWorld.y;
    let nibPulled = false;

    for (let step = 0; step < substeps; step++) {
      // 1. Update nib position in Elastic Mode (skipped in full 100% Line Mode)
      if (!this._lineModeAtStart) {
        const dx = curX - this._nibWorld.x;
        const dy = curY - this._nibWorld.y;
        const d = Math.hypot(dx, dy);

        if (!this._paintStarted) {
          if (d >= leashWorld && d > 1e-4) {
            this._startRealStrokeAtAnchor();
          }
        }

        if (this._paintStarted && d > leashWorld && d > 1e-4) {
          const pullTargetX = curX - (dx / d) * leashWorld;
          const pullTargetY = curY - (dy / d) * leashWorld;
          const stiffNorm = clamp(this.stiffness / 100, 0, 0.99);
          const rate = 34.0 - stiffNorm * 26.0; // snappy at 0%, silky slow honey at 99%
          const alpha = 1 - Math.exp(-rate * subDt);
          this._nibWorld.x += (pullTargetX - this._nibWorld.x) * alpha;
          this._nibWorld.y += (pullTargetY - this._nibWorld.y) * alpha;

          // Keep max stretch bounded on violent flicks
          const maxLag = leashWorld * (1.25 + stiffNorm * 1.1);
          const ndx = curX - this._nibWorld.x;
          const ndy = curY - this._nibWorld.y;
          const nd = Math.hypot(ndx, ndy);
          if (nd > maxLag && nd > 1e-4) {
            this._nibWorld.x = curX - (ndx / nd) * maxLag;
            this._nibWorld.y = curY - (ndy / nd) * maxLag;
          }
          nibPulled = true;
        }
      }

      // 2. Dynamic-bone spring string simulation between nib (0) and cursor (BONE_COUNT - 1)
      const nibX = this._nibWorld.x;
      const nibY = this._nibWorld.y;
      this._nx[0] = nibX;
      this._ny[0] = nibY;
      this._vx[0] = 0;
      this._vy[0] = 0;
      this._nx[BONE_COUNT - 1] = curX;
      this._ny[BONE_COUNT - 1] = curY;
      this._vx[BONE_COUNT - 1] = 0;
      this._vy[BONE_COUNT - 1] = 0;

      if (this.wobble <= 0.5) {
        for (let i = 1; i < BONE_COUNT - 1; i++) {
          const t = i / (BONE_COUNT - 1);
          this._nx[i] = nibX + (curX - nibX) * t;
          this._ny[i] = nibY + (curY - nibY) * t;
          this._vx[i] = 0;
          this._vy[i] = 0;
        }
      } else {
        const wobbleNorm = this.wobble / 100;
        const dampNorm = this.damping / 100;
        const stiffNorm = this.stiffness / 100;
        const omega = 20.0 + stiffNorm * 14.0 - wobbleNorm * 7.0;
        const zeta = clamp(0.32 + dampNorm * 0.58 - wobbleNorm * 0.17, 0.20, 1.15);
        const kChain = omega * omega * (0.9 + wobbleNorm * 0.85);
        const kStraight = omega * omega * (0.6 + (1.0 - wobbleNorm) * 1.1);
        const gamma = 2.0 * zeta * omega;
        const maxVelWorld = Math.max(600, 16000 / zoom);

        for (let i = 1; i < BONE_COUNT - 1; i++) {
          const t = i / (BONE_COUNT - 1);
          const tx = nibX + (curX - nibX) * t;
          const ty = nibY + (curY - nibY) * t;
          const lapX = 0.5 * (this._nx[i - 1] + this._nx[i + 1]) - this._nx[i];
          const lapY = 0.5 * (this._ny[i - 1] + this._ny[i + 1]) - this._ny[i];

          const ax = kChain * lapX + kStraight * (tx - this._nx[i]) - gamma * this._vx[i];
          const ay = kChain * lapY + kStraight * (ty - this._ny[i]) - gamma * this._vy[i];

          let nvx = this._vx[i] + ax * subDt;
          let nvy = this._vy[i] + ay * subDt;
          const spd = Math.hypot(nvx, nvy);
          if (spd > maxVelWorld) {
            const sc = maxVelWorld / spd;
            nvx *= sc;
            nvy *= sc;
          }
          this._vx[i] = nvx;
          this._vy[i] = nvy;
          this._nx[i] += nvx * subDt;
          this._ny[i] += nvy * subDt;
        }
      }
    }

    // Emit smooth paint step if nib moved >= 0.25 screen px
    if (this._paintStarted) {
      const movedWorld = Math.hypot(
        this._nibWorld.x - this._lastEmittedNib.x,
        this._nibWorld.y - this._lastEmittedNib.y
      );
      if (movedWorld * zoom >= 0.25) {
        this._emitMoveToNib(this._nibWorld.x, this._nibWorld.y, this._curPressure, nowMs);
      }
    }

    // Check whether dynamic bone string has calmed down onto the straight chord
    let maxDevSq = 0;
    let maxVelSq = 0;
    const nibX = this._nibWorld.x;
    const nibY = this._nibWorld.y;
    for (let i = 1; i < BONE_COUNT - 1; i++) {
      const t = i / (BONE_COUNT - 1);
      const tx = nibX + (curX - nibX) * t;
      const ty = nibY + (curY - nibY) * t;
      const dx = this._nx[i] - tx;
      const dy = this._ny[i] - ty;
      const dSq = (dx * dx + dy * dy) * zoom * zoom;
      const vSq = (this._vx[i] * this._vx[i] + this._vy[i] * this._vy[i]) * zoom * zoom;
      if (dSq > maxDevSq) maxDevSq = dSq;
      if (vSq > maxVelSq) maxVelSq = vSq;
    }

    if (!nibPulled && maxDevSq < 0.04 && maxVelSq < 1.5) {
      for (let i = 1; i < BONE_COUNT - 1; i++) {
        const t = i / (BONE_COUNT - 1);
        this._nx[i] = nibX + (curX - nibX) * t;
        this._ny[i] = nibY + (curY - nibY) * t;
        this._vx[i] = 0;
        this._vy[i] = 0;
      }
      this._settled = true;
      return false;
    }

    this._settled = false;
    return true;
  }

  _emitLinearSegment(fromW, toW, pStart, pEnd, startTime, durationMs) {
    const engine = this.engine;
    const dx = toW.x - fromW.x;
    const dy = toW.y - fromW.y;
    const distWorld = Math.hypot(dx, dy);
    const zoom = Math.max(0.05, engine.zoom || 1);
    const distScreen = distWorld * zoom;
    if (distWorld < 0.75 / zoom) return;

    const bType = engine.brush.type;
    const isHeavySim = (
      bType === TOOLS.FLUID ||
      bType === TOOLS.SUMI ||
      bType === TOOLS.DRY ||
      bType === TOOLS.SMUDGE ||
      bType === TOOLS.LIQUIFY
    );
    const stepWorld = isHeavySim
      ? Math.max(6, (engine.brush.size || 14) * 0.35)
      : Math.max(2.5, Math.min(18, (engine.brush.size || 12) * 0.25));
    const maxCap = isHeavySim ? 20 : 48;
    let steps = Math.max(4, Math.min(maxCap, Math.ceil(distWorld / stepWorld)));
    // Guarantee every sample exceeds _moveStroke's 0.1px screen minimum
    const maxAllowedByScreen = Math.max(1, Math.floor(distScreen / 0.55));
    steps = Math.min(steps, maxAllowedByScreen);

    const isOilBatch = (
      bType === TOOLS.FLUID &&
      !!(oilSettings.mode && oilSettings.mode !== 'fluid') &&
      engine.gpuRenderer?.oilSolver &&
      typeof engine.gpuRenderer.oilSolver.beginMoveBatch === 'function'
    );
    const batchMain = (bType === TOOLS.BRUSH && engine.useGpuMainBrush);
    const batchEraser = (bType === TOOLS.ERASER && engine.useGpuEraser);

    if (isOilBatch) engine.gpuRenderer.oilSolver.beginMoveBatch();
    if (batchMain) beginMainBrushBatch(engine);
    if (batchEraser) beginEraserBatch(engine);
    try {
      for (let i = 1; i <= steps; i++) {
        const t = i / steps;
        const wx = fromW.x + dx * t;
        const wy = fromW.y + dy * t;
        const pr = pStart + (pEnd - pStart) * t;
        const ts = startTime + durationMs * t;
        engine._moveStroke(this._makeSynthEvent(wx, wy, pr, ts, this._lastMeta));
      }
    } finally {
      if (batchEraser) flushEraserBatch(engine);
      if (batchMain) flushMainBrushBatch(engine);
      if (isOilBatch) engine.gpuRenderer.oilSolver.endMoveBatch(engine);
    }
  }

  finishStroke(e = null) {
    if (!this.isDragging) return;
    this._stopLoop();

    const engine = this.engine;
    const useReleaseCoords = Boolean(e && !e._skipLazyCoords && e.clientX !== undefined && e.clientY !== undefined);
    // Update final cursor position if release event has valid non-recovery coordinates
    if (useReleaseCoords) {
      const m = engine._getMousePos(e);
      let wx = m.wx;
      let wy = m.wy;
      const shiftDown = Boolean(e.shiftKey || engine.keys?.['shift']);
      if (this._lineModeAtStart && shiftDown) {
        const dx = wx - this._anchorWorld.x;
        const dy = wy - this._anchorWorld.y;
        const dist = Math.hypot(dx, dy);
        if (dist > 1e-4) {
          const snapAng = Math.round(Math.atan2(dy, dx) / (Math.PI / 4)) * (Math.PI / 4);
          wx = this._anchorWorld.x + Math.cos(snapAng) * dist;
          wy = this._anchorWorld.y + Math.sin(snapAng) * dist;
        }
      }
      this._cursorWorld.x = wx;
      this._cursorWorld.y = wy;
      engine.lastMousePos = { x: e.clientX, y: e.clientY };
    }

    const wasPaintStarted = this._paintStarted;
    const anchor = { ...this._anchorWorld };
    const nib = { ...this._nibWorld };
    const target = { ...this._cursorWorld };
    const startP = this._startPressure;
    const endP = this._lastActivePressure;
    const startTs = this._dragStartTime || performance.now();
    const endTs = Math.max(startTs + 24, (engine.lastTime || 0) + 4, (e?.timeStamp || performance.now()));
    const distWorld = Math.hypot(target.x - anchor.x, target.y - anchor.y);
    const zoom = Math.max(0.05, engine?.zoom || 1);
    const cursorEvent = e?._cursorEvent || (useReleaseCoords ? e : null);

    // Clear LazyMouse overlay state BEFORE committing or unlocking
    this.isDragging = false;
    this._paintStarted = false;
    this._settled = true;
    this._clear2DOverlay();
    this._bumpOverlay();

    if (!wasPaintStarted) {
      if (this._lineModeAtStart) {
        // Straight Line Mode (100% stiffness): connect anchor -> target as designed
        const synthStart = this._makeSynthEvent(anchor.x, anchor.y, startP, startTs, this._startMeta);
        engine._startStroke(synthStart);
        const durationMs = Math.max(40, Math.min(450, distWorld * 0.45));
        this._emitLinearSegment(anchor, target, startP, endP, startTs, durationMs);
        const synthEnd = this._makeSynthEvent(target.x, target.y, endP, startTs + durationMs + 8, this._lastMeta);
        synthEnd._cursorEvent = cursorEvent;
        engine._endStroke(synthEnd);
      } else if (this.catchUpOnRelease || (distWorld * zoom <= 3.0)) {
        // Elastic Mode with catchUpOnRelease enabled, or a stationary tap dab at anchor
        const synthStart = this._makeSynthEvent(anchor.x, anchor.y, startP, startTs, this._startMeta);
        engine._startStroke(synthStart);
        let endPt = anchor;
        let endStampTime = startTs + 8;
        if (this.catchUpOnRelease && distWorld * zoom > 3.0) {
          const durationMs = Math.max(40, Math.min(450, distWorld * 0.45));
          this._emitLinearSegment(anchor, target, startP, endP, startTs, durationMs);
          endPt = target;
          endStampTime = startTs + durationMs + 8;
        }
        const synthEnd = this._makeSynthEvent(endPt.x, endPt.y, endP, endStampTime, this._lastMeta);
        synthEnd._cursorEvent = cursorEvent;
        engine._endStroke(synthEnd);
      } else {
        // Elastic Mode released inside leash without catchUpOnRelease:
        // do NOT shoot a straight phantom line — immediately unlock input & restore tip cursor
        engine.isDrawing = false;
        engine.isPanning = false;
        engine.isZooming = false;
        engine.isMouseDown = false;
        engine._activeStrokePointerId = null;
        engine._activeStrokePointerType = null;
        engine.lastPos = null;
        engine.shiftOrigin = null;
        engine.shiftLockAxis = null;
        if (engine._syncSelectionAnim) engine._syncSelectionAnim();
        if (engine.onDrawEnd) engine.onDrawEnd();
        engine._status?.('READY');
        engine._updateCursor?.();
        const ptrType = cursorEvent?.pointerType || e?.pointerType;
        if (ptrType === 'touch') {
          if (engine.brushCursor) engine.brushCursor.style.display = 'none';
          if (engine.brushCrosshair) engine.brushCrosshair.style.display = 'none';
          engine._hideLiquifyCursor?.();
          engine._hideGpuBrushCursor?.();
        } else if (cursorEvent) {
          engine._updateBrushCursor?.(cursorEvent);
        } else {
          engine._updateBrushCursor?.();
        }
      }
    } else {
      // Elastic Helper already started painting along nib
      let endPt = nib;
      if (this.catchUpOnRelease) {
        const tailDist = Math.hypot(target.x - nib.x, target.y - nib.y);
        if (tailDist >= 0.75 / zoom) {
          const durationMs = Math.max(16, Math.min(180, tailDist * 0.4));
          this._emitLinearSegment(nib, target, this._curPressure, endP, endTs, durationMs);
          endPt = target;
        }
      }
      const synthEnd = this._makeSynthEvent(endPt.x, endPt.y, endP, endTs + 16, this._lastMeta);
      synthEnd._cursorEvent = cursorEvent;
      engine._endStroke(synthEnd);
    }
  }

  cancelStroke() {
    if (!this.isDragging) return;
    this._stopLoop();
    const wasPaintStarted = this._paintStarted;
    this.isDragging = false;
    this._paintStarted = false;
    this._settled = true;
    this._clear2DOverlay();
    this._bumpOverlay();

    if (!wasPaintStarted && this.engine) {
      this.engine.isDrawing = false;
      this.engine.isPanning = false;
      this.engine.isZooming = false;
      this.engine.isMouseDown = false;
      this.engine._activeStrokePointerId = null;
      this.engine._activeStrokePointerType = null;
      this.engine.lastPos = null;
      this.engine.shiftOrigin = null;
      this.engine.shiftLockAxis = null;
      if (this.engine.brushCrosshair) this.engine.brushCrosshair.style.display = 'none';
      this.engine._hideLiquifyCursor?.();
      this.engine._hideGpuBrushCursor?.();
      this.engine._status?.('READY');
      this.engine._updateCursor?.();
    }
  }

  // Produces GPU line VBO matching CAM_LINE_VS format (8 floats/vertex, 6 verts/seg):
  // [ax, ay, bx, by, u, v, widthScale, signedAlpha]
  getBakedOverlayData() {
    if (!this.isDragging) return null;
    if (this._bakedVersion === this._overlayVersion && this._bakedData) {
      return this._bakedData;
    }

    const zoom = Math.max(0.05, this.engine?.zoom || 1);
    const segs = this._segsScratch;
    segs.length = 0;
    const pushSeg = (ax, ay, bx, by, widthScale, alphaScale, dashed = false) => {
      if (!Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(bx) || !Number.isFinite(by)) return;
      if (Math.abs(bx - ax) < 1e-4 && Math.abs(by - ay) < 1e-4) return;
      segs.push(ax, ay, bx, by, widthScale, dashed ? -alphaScale : alphaScale);
    };

    // 1. Optional target chord ghost (in Line Mode when string is visibly wobbling off-chord)
    if (this._lineModeAtStart) {
      let maxOff = 0;
      for (let i = 1; i < BONE_COUNT - 1; i++) {
        const t = i / (BONE_COUNT - 1);
        const tx = this._nibWorld.x + (this._cursorWorld.x - this._nibWorld.x) * t;
        const ty = this._nibWorld.y + (this._cursorWorld.y - this._nibWorld.y) * t;
        const off = Math.hypot(this._nx[i] - tx, this._ny[i] - ty) * zoom;
        if (off > maxOff) maxOff = off;
      }
      if (maxOff > 1.8) {
        pushSeg(this._nibWorld.x, this._nibWorld.y, this._cursorWorld.x, this._cursorWorld.y, 0.8, 0.38, true);
      }
    }

    // 2. Dynamic-bone soft-body hair/thread polyline
    for (let i = 0; i < BONE_COUNT - 1; i++) {
      pushSeg(this._nx[i], this._ny[i], this._nx[i + 1], this._ny[i + 1], 1.45, 0.94, false);
    }

    // 3. Optional anchor crosshair + pull radius ring (or nib dot)
    if (this.showRing) {
      const arm = 7.0 / zoom;
      const ax = this._anchorWorld.x;
      const ay = this._anchorWorld.y;
      pushSeg(ax - arm, ay, ax + arm, ay, 1.15, 0.85, false);
      pushSeg(ax, ay - arm, ax, ay + arm, 1.15, 0.85, false);

      // Nib indicator diamond when paint nib lags behind cursor
      if (!this._lineModeAtStart) {
        const nr = 3.5 / zoom;
        const nx = this._nibWorld.x;
        const ny = this._nibWorld.y;
        pushSeg(nx - nr, ny, nx, ny - nr, 1.1, 0.9, false);
        pushSeg(nx, ny - nr, nx + nr, ny, 1.1, 0.9, false);
        pushSeg(nx + nr, ny, nx, ny + nr, 1.1, 0.9, false);
        pushSeg(nx, ny + nr, nx - nr, ny, 1.1, 0.9, false);
      }

      if (!this._lineModeAtStart && this.stringLengthPx >= 8) {
        const rW = this.stringLengthPx / zoom;
        const cx = this._cursorWorld.x;
        const cy = this._cursorWorld.y;
        for (let i = 0; i < RING_SEGMENTS; i++) {
          const a0 = (i / RING_SEGMENTS) * Math.PI * 2;
          const a1 = ((i + 1) / RING_SEGMENTS) * Math.PI * 2;
          pushSeg(
            cx + Math.cos(a0) * rW,
            cy + Math.sin(a0) * rW,
            cx + Math.cos(a1) * rW,
            cy + Math.sin(a1) * rW,
            0.8,
            0.52,
            true
          );
        }
      }
    }

    const segCount = (segs.length / 6) | 0;
    const neededFloats = segCount * 48;
    if (neededFloats > this._bakedVertBuf.length) {
      this._bakedVertBuf = new Float32Array(neededFloats);
    }
    const verts = this._bakedVertBuf.subarray(0, neededFloats);
    const cornerU = [0, 1, 0, 0, 1, 1];
    const cornerV = [-1, -1, 1, 1, -1, 1];
    let dst = 0;
    for (let s = 0; s < segCount; s++) {
      const b = s * 6;
      const ax = segs[b], ay = segs[b + 1], bx = segs[b + 2], by = segs[b + 3];
      const wSc = segs[b + 4], aSc = segs[b + 5];
      for (let k = 0; k < 6; k++) {
        verts[dst++] = ax;
        verts[dst++] = ay;
        verts[dst++] = bx;
        verts[dst++] = by;
        verts[dst++] = cornerU[k];
        verts[dst++] = cornerV[k];
        verts[dst++] = wSc;
        verts[dst++] = aSc;
      }
    }

    this._bakedVersion = this._overlayVersion;
    this._bakedData = {
      version: this._overlayVersion,
      vertices: verts,
      vertexCount: segCount * 6
    };
    return this._bakedData;
  }

  _bumpOverlay(immediate = false) {
    this._overlayVersion++;
    const gpu = this.engine?.gpuRenderer;
    if (gpu && gpu.supported && !gpu._contextLost) {
      if (immediate && !gpu.isGpuBackpressured(2)) {
        gpu.render();
      } else {
        gpu.requestRender();
      }
    } else {
      this._render2DOverlay();
    }
  }

  _clear2DOverlay() {
    if (!this._fallbackCanvas || !this._fallbackCtx) return;
    if (this._fallbackDirtyRect) {
      const { x, y, w, h } = this._fallbackDirtyRect;
      this._fallbackCtx.clearRect(x, y, w, h);
      this._fallbackDirtyRect = null;
    } else {
      this._fallbackCtx.clearRect(0, 0, this._fallbackCanvas.width, this._fallbackCanvas.height);
    }
    this._fallbackCanvas.style.display = 'none';
  }

  _render2DOverlay() {
    const engine = this.engine;
    if (!engine?.container) return;
    if (!this.isDragging) {
      this._clear2DOverlay();
      return;
    }
    if (!this._fallbackCanvas) {
      this._fallbackCanvas = document.createElement('canvas');
      this._fallbackCanvas.id = 'lazy-mouse-overlay';
      this._fallbackCanvas.className = 'absolute inset-0 pointer-events-none';
      this._fallbackCanvas.style.width = '100%';
      this._fallbackCanvas.style.height = '100%';
      this._fallbackCanvas.style.zIndex = '27';
      engine.container.appendChild(this._fallbackCanvas);
      this._fallbackCtx = this._fallbackCanvas.getContext('2d');
    }
    const cv = this._fallbackCanvas;
    const ctx = this._fallbackCtx;
    if (!ctx) return;

    const rect = engine.getContainerRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return;
    const tw = Math.round(rect.width);
    const th = Math.round(rect.height);
    if (cv.width !== tw || cv.height !== th) {
      cv.width = tw;
      cv.height = th;
      this._fallbackDirtyRect = null;
    }
    cv.style.display = 'block';
    cv.style.mixBlendMode = this.colorMode === 'invert' ? 'difference' : 'normal';

    if (this._fallbackDirtyRect) {
      const r = this._fallbackDirtyRect;
      ctx.clearRect(r.x, r.y, r.w, r.h);
    }

    const baked = this.getBakedOverlayData();
    if (!baked || !baked.vertices || baked.vertices.length === 0) {
      this._fallbackDirtyRect = null;
      return;
    }

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const verts = baked.vertices;
    ctx.save();
    ctx.strokeStyle = this.colorMode === 'invert' ? '#ffffff' : this.customColor;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (let i = 0; i < verts.length; i += 48) {
      const p0 = engine._worldToScreen(verts[i], verts[i + 1]);
      const p1 = engine._worldToScreen(verts[i + 2], verts[i + 3]);
      const wSc = verts[i + 6];
      const sAlpha = verts[i + 7];
      minX = Math.min(minX, p0.x, p1.x);
      minY = Math.min(minY, p0.y, p1.y);
      maxX = Math.max(maxX, p0.x, p1.x);
      maxY = Math.max(maxY, p0.y, p1.y);
      ctx.globalAlpha = Math.abs(sAlpha);
      ctx.lineWidth = Math.max(0.8, wSc * 1.25);
      ctx.setLineDash(sAlpha < 0 ? [6, 4] : []);
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
    }
    ctx.restore();

    if (Number.isFinite(minX)) {
      const pad = 12;
      const rx = Math.max(0, Math.floor(minX - pad));
      const ry = Math.max(0, Math.floor(minY - pad));
      const rx2 = Math.min(tw, Math.ceil(maxX + pad));
      const ry2 = Math.min(th, Math.ceil(maxY + pad));
      this._fallbackDirtyRect = { x: rx, y: ry, w: Math.max(0, rx2 - rx), h: Math.max(0, ry2 - ry) };
    }
  }
}
