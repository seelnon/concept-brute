import { TOOLS } from '../constants.js';
import { paintWireframeIncrementally, startWireframeStroke, paintWireframeMove, endWireframeStroke, cancelWireframeStroke } from '../tools/wireframe.js';
import { paintSmudgeOnChunks, startSmudgeStroke, endSmudgeStroke, cancelSmudgeStroke } from '../tools/smudge.js';
import { paintFluidOnChunks, startFluidPaintStroke, endFluidPaintStroke, cancelFluidAfterEffect } from '../tools/fluidPaint.js';
import { oilSettings, startOilPaintStroke, paintOilOnChunks, endOilPaintStroke, cancelOilPaintStroke } from '../tools/oilPaint.js';
import { startLiquifyStroke, paintLiquifyStroke, endLiquifyStroke, cancelLiquifyStroke } from '../tools/liquify.js';
import { paintAirIncrementally, clearAirParticles, startAirPaintStroke, endAirPaintStroke } from '../tools/airPaint.js';
import { startSumiPaintStroke, paintSumiMove, endSumiPaintStroke, cancelSumiStroke } from '../tools/sumiPaint.js';
import { drySettings, startDryBrushStroke, paintDryBrushMove, endDryBrushStroke, cancelDryBrushStroke } from '../tools/dryBrush.js';
import {
  startEraserStroke,
  paintEraserOnChunks,
  endEraserStroke,
  cancelEraserStroke,
  beginEraserBatch,
  flushEraserBatch
} from '../tools/eraser.js';
import {
  startMainBrushStroke,
  paintMainBrushOnChunks,
  endMainBrushStroke,
  cancelMainBrushStroke,
  beginMainBrushBatch,
  flushMainBrushBatch
} from '../tools/mainBrushGpu.js';
import { isMobileDevice } from '../colorUtils.js';
import { wasmCore } from '../wasm/wasmBridge.js';
import {
  hitTestTransformGizmo,
  updateGizmoHoverUI,
  selectionSettings,
  cloneSelectionPath,
  translateSelectionPath,
  createShapePolygon,
  runMagicWandSelection,
  runColorKeySelection,
  commitSelectionPolygon,
  bumpSelectionVersion,
  cloneCornerOffsets,
  isQuadStrictlyConvexNorm,
  getCachedSelectionBounds,
  hasActivePaintMask,
  getActivePaintMaskBounds,
  doesBoxIntersectSelection,
  applySelectionMaskToCtx,
  hasSelectionPerspective
} from '../tools/selection.js';
import {
  backupChunkRect,
  drawBackupRegionToCtx,
  restoreBackupToLayer,
  resolveBackupEntry,
  acquireBackupCanvas,
  releaseBackupCanvas
} from './backupPool.js';

function _parseRgb255(color) {
  if (!color || typeof color !== 'string') return [0, 0, 0];
  const s = color.trim();
  if (s.charCodeAt(0) === 35) { // '#'
    if (s.length === 4) {
      const r = parseInt(s[1], 16) * 17;
      const g = parseInt(s[2], 16) * 17;
      const b = parseInt(s[3], 16) * 17;
      return [r || 0, g || 0, b || 0];
    }
    if (s.length >= 7) {
      const n = parseInt(s.slice(1, 7), 16);
      if (!Number.isNaN(n)) return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
  } else if (s.startsWith('rgb')) {
    const m = s.match(/\d+/g);
    if (m && m.length >= 3) {
      return [parseInt(m[0], 10) || 0, parseInt(m[1], 10) || 0, parseInt(m[2], 10) || 0];
    }
  }
  return [0, 0, 0];
}

function _lerpHexColor(c1, c2, t, rgb1Cache = null, rgb2Cache = null) {
  if (!c2 || c1 === c2 || t <= 0.0005) return c1;
  if (t >= 0.9995) return c2;
  const rgb1 = rgb1Cache || _parseRgb255(c1);
  const rgb2 = rgb2Cache || _parseRgb255(c2);
  const r = Math.round(rgb1[0] + (rgb2[0] - rgb1[0]) * t) & 255;
  const g = Math.round(rgb1[1] + (rgb2[1] - rgb1[1]) * t) & 255;
  const b = Math.round(rgb1[2] + (rgb2[2] - rgb1[2]) * t) & 255;
  const hex = ((1 << 24) | (r << 16) | (g << 8) | b).toString(16).slice(1);
  return `#${hex}`;
}

function _lerpStrokePoint(a, b, t) {
  return {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    size: a.size + (b.size - a.size) * t,
    opacity: a.opacity + (b.opacity - a.opacity) * t,
    color: _lerpHexColor(a.color, b.color, t)
  };
}

function tryAutoSwitchToOutsideReference(engine, e) {
  if (!engine || !engine.isStatic || engine.activeLayer <= 0 || !engine.findOutsideReferenceAt) {
    return false;
  }
  const m = engine._getMousePos(e);
  const outsideRefIdx = engine.findOutsideReferenceAt(m.wx, m.wy);
  if (outsideRefIdx === -1 || !engine.app?.setLayer) return false;

  const savedPointerId = engine._activeStrokePointerId;
  const savedPointerType = engine._activeStrokePointerType;
  const savedMouseDown = engine.isMouseDown;
  const savedKeys = engine.keys ? { ...engine.keys } : {};
  const savedPointers = engine.activePointers ? new Map(engine.activePointers) : null;
  const savedPointerTimes = engine._pointerTimes ? new Map(engine._pointerTimes) : null;

  engine.selectedRefIndex = outsideRefIdx;
  engine.app.setLayer(0);

  engine.isMouseDown = savedMouseDown;
  engine._activeStrokePointerId = savedPointerId;
  engine._activeStrokePointerType = savedPointerType;
  engine.keys = savedKeys;
  if (savedPointers && engine.activePointers) {
    savedPointers.forEach((v, k) => engine.activePointers.set(k, v));
  }
  if (savedPointerTimes && engine._pointerTimes) {
    savedPointerTimes.forEach((v, k) => engine._pointerTimes.set(k, v));
  }

  engine.refresh();
  if (engine.onRefSelectionChanged) {
    engine.onRefSelectionChanged(outsideRefIdx);
  }
  engine.isDrawing = true;
  engine.lastMousePos = { x: e.clientX, y: e.clientY };
  engine._updateCursor();
  if (engine.onDrawStart) engine.onDrawStart();
  return true;
}

export function _startStroke(e) {
  let _initFlushMs = 0;
  if (!e?._fromLazyMouse) {
  this.lastMousePos = { x: e.clientX, y: e.clientY };

  if (this.isExportMode) return;

  // Expanded UI shielding to prevent drawing through panels
  const target = e.target instanceof Element ? e.target : null;
  if (target && (target.closest('.ui-panel') || target.closest('#selection-mode-toolbar') || target.closest('button') || target.closest('input') || target.closest('#top-bar'))) {
      return;
  }

  // Blur any active text input so keyboard shortcuts work immediately
  if (document.activeElement && (document.activeElement.tagName === 'INPUT' || document.activeElement.tagName === 'TEXTAREA')) {
      document.activeElement.blur();
  }

  // Check if we are panning (Space) or zooming (Z)
  if (this.keys[' '] || this.isPanningMode) {
      this.isPanning = true;
      return;
  }
  
  if (this.keys['z'] || this.isZoomingMode || this.keys['r']) {
      this.isZooming = this.keys['z'] || this.isZoomingMode;
      this.transformAnchor = { x: e.clientX, y: e.clientY };
      this.lastMousePos = { x: e.clientX, y: e.clientY };
      return;
  }

  // No Color Pick for Wireframe
  if (this.brush.type === TOOLS.PICKER) {
      const color = this.pickColor(e.clientX, e.clientY);
      this.brush.color = color;
      this._notifyPicker(e.clientX, e.clientY, color, true); // true = SET color now
      return; // STOP HERE, don't start drawing
  }

  // NEW: Handle Alt-Click for picking (disabled during active floating selection transform where Alt toggles non-uniform scale)
  if (e.altKey && this.brush.type !== TOOLS.LASSO && !this.floatingSelection) {
      const color = this.pickColor(e.clientX, e.clientY);
      this._notifyPicker(e.clientX, e.clientY, color, true); // true = SET color now
      return; // STOP HERE, don't start drawing
  }

  if (this.brush.type === TOOLS.REF_MOVE) {
      const m = this._getMousePos(e);
      if (this.selectReferenceAt(m.wx, m.wy)) {
          this.isDrawing = true;
          this.lastMousePos = { x: e.clientX, y: e.clientY };
          if (this.onDrawStart) this.onDrawStart();
          return;
      } else {
          this.selectedRefIndex = -1;
          this.refresh();
          if (this.onRefSelectionChanged) {
              this.onRefSelectionChanged(-1);
          }
          return; // STOP HERE, don't start painting
      }
  }

  // If the active layer is hidden, do not accept strokes or actions into it
  if (this.layerSettings[this.activeLayer] && !this.layerSettings[this.activeLayer].visible) {
      const isCtrlStencilHidden = Boolean(this.keys['control'] || this.keys['meta'] || e.ctrlKey || e.metaKey);
      const hasStencilHit = !this.floatingSelection && this.stencilManager?.hitTestGizmo?.(e.clientX, e.clientY, isCtrlStencilHidden && !this.activeSelectionPath);
      if (!this.floatingSelection && !hasStencilHit && tryAutoSwitchToOutsideReference(this, e)) {
          return;
      }
      this._status('LAYER IS HIDDEN');
      return; // STOP HERE, don't start drawing/painting/selection on a hidden layer
  }

  // Selection Transform Gizmo Hit Test (Move inside, Scale corner/side, Rotate outside, Apply far outside)
  if (this.floatingSelection) {
      const hit = hitTestTransformGizmo(this, e.clientX, e.clientY);
      if (hit && hit.zone !== 'apply') {
          if (this.onDrawStart) this.onDrawStart();
          this.isDrawing = true;
          this.lastMousePos = { x: e.clientX, y: e.clientY };
          this._transformStateBeforeDrag = this.captureFloatingSelectionState ? this.captureFloatingSelectionState() : null;

          const sel = this.floatingSelection;
          const selW = hit.selW;
          const selH = hit.selH;
          const scX = hit.scX;
          const scY = hit.scY;
          const rot = hit.rot;
          const pivotX = sel.x + selW * 0.5;
          const pivotY = sel.y + selH * 0.5;

          const dragInfo = {
              zone: hit.zone,
              handleKind: hit.handleKind || null,
              handle: hit.handle || null,
              hx: hit.hx || 0,
              hy: hit.hy || 0,
              ax: hit.ax || 0,
              ay: hit.ay || 0,
              cursorAngle: hit.cursorAngle || 0,
              startSelX: sel.x,
              startSelY: sel.y,
              startScX: scX,
              startScY: scY,
              startSkewX: sel.skewX || 0,
              startSkewY: sel.skewY || 0,
              startRot: rot,
              rawRot: rot,
              startOpacity: sel.opacity !== undefined ? sel.opacity : 1,
              selW,
              selH,
              pivotX,
              pivotY,
              startWx: hit.wx,
              startWy: hit.wy,
              prevWx: hit.wx,
              prevWy: hit.wy,
              startClientY: e.clientY
          };

          if (hit.zone === 'scale') {
              const cosR = Math.cos(rot);
              const sinR = Math.sin(rot);
              const aOffX = dragInfo.ax * (selW * scX) * 0.5;
              const aOffY = dragInfo.ay * (selH * scY) * 0.5;
              dragInfo.anchorWorldX = pivotX + aOffX * cosR - aOffY * sinR;
              dragInfo.anchorWorldY = pivotY + aOffX * sinR + aOffY * cosR;
              dragInfo.origSpanX = (dragInfo.hx - dragInfo.ax) * (selW * scX) * 0.5;
              dragInfo.origSpanY = (dragInfo.hy - dragInfo.ay) * (selH * scY) * 0.5;
          } else if (hit.zone === 'skew') {
              const cosN = Math.cos(-rot);
              const sinN = Math.sin(-rot);
              const dxP = hit.wx - pivotX;
              const dyP = hit.wy - pivotY;
              dragInfo.skewCos = cosN;
              dragInfo.skewSin = sinN;
              dragInfo.startUx = dxP * cosN - dyP * sinN;
              dragInfo.startUy = dxP * sinN + dyP * cosN;
              dragInfo.hw = (selW * scX) * 0.5;
              dragInfo.hh = (selH * scY) * 0.5;
              dragInfo.mirrorXSign = sel.mirrorX ? -1 : 1;
              dragInfo.mirrorYSign = sel.mirrorY ? -1 : 1;
              dragInfo.startCornerOffsets = cloneCornerOffsets(sel.cornerOffsets) || {
                  tl: { x: 0, y: 0 },
                  tr: { x: 0, y: 0 },
                  bl: { x: 0, y: 0 },
                  br: { x: 0, y: 0 }
              };
          }

          this._gizmoDrag = dragInfo;
          updateGizmoHoverUI(this, e.clientX, e.clientY, Boolean(e.altKey || this.keys['alt']), hit);
          return;
      } else {
          // Click far outside selection: apply it and fall through
          this._applySelection();
      }
  }

  // Stencil Outward-Outline Move, Outside-Box Rotate, or Global Ctrl/Meta+Drag Move
  const isCtrlStencil = Boolean(this.keys['control'] || this.keys['meta'] || e.ctrlKey || e.metaKey);
  const stencilHit = this.stencilManager?.hitTestGizmo?.(e.clientX, e.clientY, isCtrlStencil && !this.activeSelectionPath);
  if (stencilHit) {
      if (this.onDrawStart) this.onDrawStart();
      this.isDrawing = true;
      this._stencilGizmoDrag = true;
      this.lastMousePos = { x: e.clientX, y: e.clientY };
      this.stencilManager.startGizmoDrag(stencilHit, e);
      this._status(stencilHit.zone === 'rotate' ? 'ROTATING STENCIL' : 'MOVING STENCIL');
      return;
  }

  // Global Ctrl/Meta+Drag Selection Move regardless of active tool
  if (!this.floatingSelection && this.activeSelectionPath && (this.keys['control'] || this.keys['meta'] || e.ctrlKey || e.metaKey)) {
      if (this.onDrawStart) this.onDrawStart();
      this.isDrawing = true;
      this._isMovingSelection = true;
      this._selectionBeforeStroke = cloneSelectionPath(this.activeSelectionPath);
      const m0 = this._getMousePos(e);
      this._moveSelectionStartWorld = { x: m0.wx, y: m0.wy };
      this._moveSelectionPrevWorld = { x: m0.wx, y: m0.wy };
      this.lastPos = { x: m0.x, y: m0.y };
      this.lastWorldPos = { x: m0.wx, y: m0.wy };
      this.gpuRenderer?.sumiSolver?.onSelectionWillChange?.(this);
      this._status('MOVING SELECTION');
      return;
  }

  // Auto-switch to image layer when pressing an off-canvas reference image outside static canvas bounds
  if (tryAutoSwitchToOutsideReference(this, e)) {
      return;
  }

  // Handle Ctrl+Drag Move Selection, Shape/Wand/Color subtools, or Lasso start
  if (this.brush.type === TOOLS.LASSO) {
      const isCtrlMove = Boolean((this.keys['control'] || this.keys['meta'] || e.ctrlKey || e.metaKey) && this.activeSelectionPath);
      const isAdditive = Boolean(this.keys['shift'] || e.shiftKey);
      const isSubtractive = Boolean(this.keys['alt'] || e.altKey);

      this._selectionBeforeStroke = cloneSelectionPath(this.activeSelectionPath);
      this._shapeStartWorld = null;
      this._lassoImmediateSubtool = isCtrlMove ? 'move' : (selectionSettings.subtool || 'lasso');

      if (isCtrlMove) {
          this.lassoStrokeMode = 'move-selection';
          const m0 = this._getMousePos(e);
          this._moveSelectionStartWorld = { x: m0.wx, y: m0.wy };
          this._moveSelectionPrevWorld = { x: m0.wx, y: m0.wy };
      } else {
          if (isAdditive) {
              this.lassoStrokeMode = 'add';
          } else if (isSubtractive) {
              this.lassoStrokeMode = 'subtract';
          } else {
              this.lassoStrokeMode = 'new';
          }

          if (!isAdditive && !isSubtractive) {
              if (this.activeSelectionPath) {
                  this.clearSelection();
              }
          }
      }
  }

  if (this.lazyMouse?.shouldIntercept(this.brush.type)) {
      this.lazyMouse.beginDrag(e);
      return;
  }
  }

  if (this.onDrawStart) this.onDrawStart();
  const siStart = performance.now();
  const si = this.perfMonitor ? this.perfMonitor.strokeInitStats : null;
  if (this.perfMonitor) this.perfMonitor.markStrokeStart(this.brush.type);
  this.isDrawing = true;
  this._strokeStartTime = siStart;
  this._fluidBristles = null;
  this.activeFluidBrush = null;
  cancelFluidAfterEffect(this);

  const tMouse0 = si ? performance.now() : 0;
  const m = this._getMousePos(e);
  const tMouse1 = si ? performance.now() : 0;
  this.lastPos = { x: m.x, y: m.y };
  this.lastWorldPos = { x: m.wx, y: m.wy };
  if (this.brush.type === TOOLS.LASSO) {
      this._lassoTapWorld = { x: m.wx, y: m.wy };
      if (this._lassoImmediateSubtool === 'shape') {
          this._shapeStartWorld = { x: m.wx, y: m.wy };
      }
  }
  this.lastTime = e.timeStamp || performance.now();
  this.smoothedVelocity = 0;
  
  // Improved pressure detection: only actual stylus ('pen') drives pressure sensitivity; touch & mouse remain at neutral 1.0
  const usePenPressure = (e.pointerType === 'pen' && this.brush.pressureEnabled !== false);
  let pressure = 1.0;
  if (usePenPressure) {
      // If pressure is 0 or 0.5 (neutral/unsupported), use a sensible starting floor (0.15)
      // to avoid tiny first-stamp artifacts while still feeling responsive.
      pressure = (e.pressure !== undefined && e.pressure !== 0 && e.pressure !== 0.5) ? e.pressure : 0.15;
      if (!Number.isFinite(pressure) || pressure <= 0) pressure = 0.5;
      pressure = Math.max(0.01, Math.min(1.0, pressure));
  }
  
  // Size & opacity modulated strictly by pen pressure when enabled (Liquify keeps exact cursor size)
  let initSize = this.brush.size;
  let initOpacity = 1.0;
  if (usePenPressure) {
      const isOilSub = (this.brush.type === TOOLS.FLUID && oilSettings.mode && oilSettings.mode !== 'fluid');
      const sizeInf = (this.brush.type === TOOLS.LIQUIFY)
          ? 0.0
          : (this.brush.pressureSizeInfluence !== undefined ? this.brush.pressureSizeInfluence : (this.brush.pressureInfluence ?? 1.0));
      const opacInf = this.brush.pressureOpacityInfluence !== undefined ? this.brush.pressureOpacityInfluence : (this.brush.pressureInfluence ?? 1.0);
      const sizeFactor = sizeInf <= 1.0
          ? ((1 - sizeInf) + pressure * sizeInf)
          : Math.pow(pressure, sizeInf);
      const opacFactor = opacInf <= 1.0
          ? ((1 - opacInf) + pressure * opacInf)
          : Math.pow(pressure, opacInf);
      initSize *= Math.max(0.02, sizeFactor);
      if (!isOilSub) {
          initOpacity *= Math.max(0.02, opacFactor);
      }
  }
  if (!Number.isFinite(initSize) || initSize < 0.1) initSize = Math.max(0.1, this.brush.size);
  initOpacity = Math.max(0.005, Math.min(1.0, initOpacity));
  const tPresEnd = si ? performance.now() : 0;

  const worldPos = {
      x: m.wx,
      y: m.wy,
      size: initSize,
      opacity: initOpacity,
      pressure: pressure,
      color: this.brush.color
  };
  this.strokePoints = [worldPos];
  this.lastDynamicSize = initSize;
  this.lastDynamicOpac = worldPos.opacity;
  this.lastPressure = pressure;

  const pad = (initSize || 10) + 15;
  this.strokeMinX = worldPos.x - pad;
  this.strokeMaxX = worldPos.x + pad;
  this.strokeMinY = worldPos.y - pad;
  this.strokeMaxY = worldPos.y + pad;
  
  this.spacingAccumulator = 0;
  this.shiftOrigin = null;
  this.shiftLockAxis = null;
  this._currentHueJitterColor = null;
  this._hueJitterStampCount = 0;
  this._lastHueJitterBaseColor = null;
  this._smudgeJitterDist = 0;
  this._smudgeJitterTargetDist = 0;
  this._smudgeJitterPrev = 1.0;
  this._smudgeJitterNext = 1.0;

  // Clear dirty chunks tracking for this stroke
  this.currentStrokeDirtyChunks = new Map();
  if (this.perfMonitor) this.perfMonitor.markPhase('stroke_init', { tool: this.brush.type });

  let _tipCacheMs = 0;
  let _backupMs = 0;
  let _chunksBackedUp = 0;
  let _backupBytes = 0;
  const tToolStart0 = si ? performance.now() : 0;

  const tipScript = this.app?.tipScriptEngine;
  if (tipScript && tipScript.isActive()) {
      tipScript.onStrokeStart({ pressure });
      const liveTip = tipScript.getLiveTipCanvas(this.brush.tip);
      if (liveTip) this.brush.tip = liveTip;
  }

  const toolType = this.brush.type;
  const isSumiWetSub = toolType === TOOLS.SUMI && !drySettings.enabled;
  const isOilSub = toolType === TOOLS.FLUID && !!(oilSettings.mode && oilSettings.mode !== 'fluid');
  const commitQ = this.gpuRenderer?.commitQueue;

  const flushCommitQueueIfPending = () => {
      if (commitQ && commitQ.hasPending && commitQ.hasPending()) {
          const tF0 = performance.now();
          commitQ.flush(this);
          _initFlushMs += performance.now() - tF0;
      }
  };

  if (toolType !== TOOLS.LIQUIFY && toolType !== TOOLS.LASSO) {
      if (this.gpuRenderer?.liquifySolver?.hasPendingCommits?.()) {
          const tF0 = performance.now();
          this.flushPendingGpuCommits?.({ keepSumiSession: isSumiWetSub });
          _initFlushMs += performance.now() - tF0;
      }
      if (this.invalidateLiquifySession) {
          this.invalidateLiquifySession();
      }
  }

  if (!isSumiWetSub && toolType !== TOOLS.LASSO) {
      const sumi = this.gpuRenderer?.sumiSolver;
      if (sumi && (sumi.active || sumi.hasPendingSyncs?.())) {
          const tF0 = performance.now();
          this.flushPendingGpuCommits?.({ keepSumiSession: false });
          _initFlushMs += performance.now() - tF0;
      }
  }

  if (!isOilSub && toolType !== TOOLS.LASSO) {
      const oil = this.gpuRenderer?.oilSolver;
      if (oil && (oil.active || oil.hasPendingCommits?.())) {
          const tF0 = performance.now();
          if (this.activeOilBrush) endOilPaintStroke(this);
          oil.flushPendingCommits?.(this);
          _initFlushMs += performance.now() - tF0;
      }
  }

  const gpuAvailable = !!(
      this.gpuRenderer &&
      this.gpuRenderer.supported &&
      !this.gpuRenderer._contextLost &&
      this.gpuRenderer.gl &&
      !this.gpuRenderer.gl.isContextLost()
  );

  if (toolType === TOOLS.SMUDGE) {
      if (this.brush?.smudgeAlpha === false || !gpuAvailable) {
          flushCommitQueueIfPending();
      }
      startSmudgeStroke(this, worldPos);
  } else if (toolType === TOOLS.FLUID) {
      if (isOilSub) {
          flushCommitQueueIfPending();
          startOilPaintStroke(this, worldPos);
      } else {
          if (!gpuAvailable) {
              flushCommitQueueIfPending();
          }
          startFluidPaintStroke(this, worldPos);
      }
  } else if (toolType === TOOLS.LIQUIFY) {
      flushCommitQueueIfPending();
      this.liquifySteps = [];
      startLiquifyStroke(this, worldPos);
  } else if (toolType === TOOLS.AIR) {
      if (!gpuAvailable) {
          flushCommitQueueIfPending();
      }
      startAirPaintStroke(this);
      if (!this.activeAirBrush?.useGpu) {
          flushCommitQueueIfPending();
      }
  } else if (toolType === TOOLS.DRY) {
      startDryBrushStroke(this, worldPos, e);
  } else if (toolType === TOOLS.SUMI) {
      if (drySettings.enabled) {
          startDryBrushStroke(this, worldPos, e);
      } else {
          flushCommitQueueIfPending();
          startSumiPaintStroke(this, worldPos, e);
      }
  } else if (toolType === TOOLS.WIREFRAME) {
      startWireframeStroke(this, worldPos);
      if (!this.useGpuWireframe && this.activeLayer !== 0) {
          flushCommitQueueIfPending();
      }
  } else if (toolType === TOOLS.ERASER) {
      if (!startEraserStroke(this)) {
          const layerSet = this.layerSettings[this.activeLayer];
          if (this.activeLayer !== 0 && !(layerSet && layerSet.alphaLock)) {
              flushCommitQueueIfPending();
              const halfSpan = (initSize || 10) * 0.75 + 15;
              const overlapsStatic = !this.isStatic || (
                  (worldPos.x + halfSpan) >= (-this.staticWidth * 0.5) &&
                  (worldPos.x - halfSpan) <= (this.staticWidth * 0.5) &&
                  (worldPos.y + halfSpan) >= (-this.staticHeight * 0.5) &&
                  (worldPos.y - halfSpan) <= (this.staticHeight * 0.5)
              );
              if (overlapsStatic) {
                  const sCX = this.isStatic ? 0 : Math.floor(worldPos.x / this.chunkSize);
                  const sCY = this.isStatic ? 0 : Math.floor(worldPos.y / this.chunkSize);
                  const startChunk = this._getChunk(sCX, sCY);
                  if (startChunk) {
                      const id = `${sCX},${sCY}`;
                      const sLx = this.isStatic ? -this.staticWidth / 2 : sCX * this.chunkSize;
                      const sLy = this.isStatic ? -this.staticHeight / 2 : sCY * this.chunkSize;
                      const sScale = this.isStatic ? this.dpiScale : 1;
                      const initRectPx = {
                          x: (worldPos.x - halfSpan - sLx) * sScale,
                          y: (worldPos.y - halfSpan - sLy) * sScale,
                          w: halfSpan * 2 * sScale,
                          h: halfSpan * 2 * sScale
                      };
                      const tB0 = si ? performance.now() : 0;
                      const ent = backupChunkRect(this, startChunk, id, initRectPx, { layer: this.activeLayer });
                      if (si) {
                          _backupMs += performance.now() - tB0;
                          _chunksBackedUp++;
                          if (ent && ent.canvas) _backupBytes += ent.canvas.width * ent.canvas.height * 4;
                      }
                  }
              }
          }
      }
  } else if (toolType === TOOLS.BRUSH) {
      if (!startMainBrushStroke(this)) {
          if (this.activeLayer !== 0) {
              flushCommitQueueIfPending();
          }
          // Pre-warm tip cache for main brush CPU fallback so first drag move executes with 0 lag
          if (this.brush.tip) {
              const bSize = Math.round(initSize);
              const cacheSize = this._getCacheSize(bSize);
              const airbrush = this.brush.airbrush || 0;
              const sharpen = this.brush.brushSharpen || 0;
              const tipVer = this.brush.tip._tipVersion || 0;
              const cacheKey = `${airbrush}_${cacheSize}_${sharpen}_${tipVer}`;
              if (!this._tipColorCache || this._tipColorCache.key !== cacheKey || this._tipColorCache.color !== this.brush.color || this._tipColorCache.srcTip !== this.brush.tip) {
                  const tC0 = si ? performance.now() : 0;
                  this._updateTipCache(cacheSize, airbrush, this.brush.color);
                  if (si) _tipCacheMs += performance.now() - tC0;
              }
          }
          // Pre-backup initial chunk under cursor during pointerdown if it overlaps static bounds
          const halfSpan = (initSize || 10) * 0.75 + 15;
          const overlapsStatic = !this.isStatic || (
              (worldPos.x + halfSpan) >= (-this.staticWidth * 0.5) &&
              (worldPos.x - halfSpan) <= (this.staticWidth * 0.5) &&
              (worldPos.y + halfSpan) >= (-this.staticHeight * 0.5) &&
              (worldPos.y - halfSpan) <= (this.staticHeight * 0.5)
          );
          if (overlapsStatic) {
              const sCX = this.isStatic ? 0 : Math.floor(worldPos.x / this.chunkSize);
              const sCY = this.isStatic ? 0 : Math.floor(worldPos.y / this.chunkSize);
              const startChunk = this._getChunk(sCX, sCY);
              if (startChunk) {
                  const id = `${sCX},${sCY}`;
                  const sLx = this.isStatic ? -this.staticWidth / 2 : sCX * this.chunkSize;
                  const sLy = this.isStatic ? -this.staticHeight / 2 : sCY * this.chunkSize;
                  const sScale = this.isStatic ? this.dpiScale : 1;
                  const initRectPx = {
                      x: (worldPos.x - halfSpan - sLx) * sScale,
                      y: (worldPos.y - halfSpan - sLy) * sScale,
                      w: halfSpan * 2 * sScale,
                      h: halfSpan * 2 * sScale
                  };
                  const tB0 = si ? performance.now() : 0;
                  const ent = backupChunkRect(this, startChunk, id, initRectPx, { layer: this.activeLayer });
                  if (si) {
                      _backupMs += performance.now() - tB0;
                      _chunksBackedUp++;
                      if (ent && ent.canvas) _backupBytes += ent.canvas.width * ent.canvas.height * 4;
                  }
              }
          }
      }
  }
  const tToolStart1 = si ? performance.now() : 0;

  const tRedo0 = si ? performance.now() : 0;
  this._clearStack(this.redoStack);
  if (si) {
      const nowEnd = performance.now();
      si.tool = this.brush.type;
      si.pointerType = e?.pointerType || '';
      si.isStatic = !!this.isStatic;
      si.canvasDim = this.isStatic ? `${this.staticWidth}x${this.staticHeight}` : `chunks:${this.chunks.size}`;
      si.flushGpuMs += _initFlushMs;
      si.mousePosMs += (tMouse1 - tMouse0);
      si.pressureMs += (tPresEnd - tMouse1);
      si.tipCacheMs += _tipCacheMs;
      si.backupMs += _backupMs;
      si.toolStartMs += Math.max(0, (tToolStart1 - tToolStart0) - _tipCacheMs - _backupMs);
      si.redoClearMs += (nowEnd - tRedo0);
      si.chunksBackedUp += _chunksBackedUp;
      si.backupBytes += _backupBytes;
      si.totalMs += (nowEnd - siStart) + _initFlushMs;
      if (this.perfMonitor) {
          this.perfMonitor.recordWork(si.totalMs, 'stroke_init');
      }
  }
}

export function _moveStroke(e) {
  if ((this.isDrawing || this.isPanning || this.isZooming) && this._activeStrokePointerId != null && e && e.pointerId !== undefined && e.pointerId !== this._activeStrokePointerId) {
      return;
  }
  const _pmMove0 = (this.perfMonitor && this.perfMonitor.enabled) ? performance.now() : 0;
  if (this.isDrawing && this.onDrawMove) this.onDrawMove();

  if (this.isPanning || (this.keys['r'] && this.isMouseDown)) {
      let dx = e.clientX - this.lastMousePos.x;
      let dy = e.clientY - this.lastMousePos.y;
      
      if (this.keys['r']) {
          // Rotate
          const rect = this.getContainerRect();
          const cx = rect.left + rect.width / 2;
          const cy = rect.top + rect.height / 2;
          
          // Calculate rotation angle relative to center
          const a1 = Math.atan2(this.lastMousePos.y - cy, this.lastMousePos.x - cx);
          const a2 = Math.atan2(e.clientY - cy, e.clientX - cx);
          
          // Pivot around the point where they first pressed
          const anchor = this.transformAnchor || { x: cx, y: cy };
          this.setRotation(this.rotation + (a2 - a1), anchor.x, anchor.y);
      } else {
          // Pan
          const dx = e.clientX - this.lastMousePos.x;
          const dy = e.clientY - this.lastMousePos.y;
          
          this.pan.x += dx;
          this.pan.y += dy;
          this.saveViewport();
      }
      
      this.lastMousePos = { x: e.clientX, y: e.clientY };
      this.refresh();
      return;
  }
  
  if (this.isZooming) {
      // Use vertical delta primarily for zoom, but now anchored to start pos
      const dy = e.clientY - this.lastMousePos.y;
      
      // Exponential zoom feel
      const zoomDelta = -dy * 0.01;
      const newZoom = this.zoom * (1 + zoomDelta);
      
      this.setZoom(newZoom, this.transformAnchor.x, this.transformAnchor.y, true);
      this.lastMousePos = { x: e.clientX, y: e.clientY };
      return;
  }

  if (this._isMovingSelection && this.isDrawing) {
      const mMove = this._getMousePos(e);
      if (this.activeSelectionPath && this._moveSelectionPrevWorld) {
          const dx = mMove.wx - this._moveSelectionPrevWorld.x;
          const dy = mMove.wy - this._moveSelectionPrevWorld.y;
          if (dx !== 0 || dy !== 0) {
              translateSelectionPath(this.activeSelectionPath, dx, dy);
              bumpSelectionVersion(this);
              this._moveSelectionPrevWorld = { x: mMove.wx, y: mMove.wy };
              if (this._requestSelectionViz) this._requestSelectionViz();
              else if (this._drawSelectionViz) this._drawSelectionViz();
              this._status('MOVING SELECTION');
          }
      }
      this.lastPos = { x: mMove.x, y: mMove.y };
      this.lastMousePos = { x: e.clientX, y: e.clientY };
      return;
  }

  if (this._stencilGizmoDrag && this.isDrawing) {
      this.stencilManager?.moveGizmoDrag?.(e);
      this.lastMousePos = { x: e.clientX, y: e.clientY };
      return;
  }

  if (this.floatingSelection && this.isDrawing) {
      const sel = this.floatingSelection;
      const drag = this._gizmoDrag;
      const rect = this.getContainerRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const world = this._screenToWorld(sx, sy);
      const wx = world.wx;
      const wy = world.wy;
      const isAltDown = Boolean(e.altKey || this.keys['alt']);
      const isShiftDown = Boolean(e.shiftKey || this.keys['shift']);

      if (drag && drag.zone === 'opacity') {
          const dy = e.clientY - drag.startClientY;
          sel.opacity = Math.max(0, Math.min(1, drag.startOpacity - dy * 0.005));
      } else if (drag && drag.zone === 'scale') {
          const rot = drag.startRot;
          const cosN = Math.cos(-rot);
          const sinN = Math.sin(-rot);
          const dxA = wx - drag.anchorWorldX;
          const dyA = wy - drag.anchorWorldY;
          const relX = dxA * cosN - dyA * sinN;
          const relY = dxA * sinN + dyA * cosN;

          const minScale = 0.02;
          let newScX = drag.startScX;
          let newScY = drag.startScY;

          if (drag.hx !== 0 && drag.hy !== 0) {
              // Corner handle: uniform by default, hold Alt for non-uniform
              if (isAltDown) {
                  const rx = Math.abs(drag.origSpanX) > 1e-4 ? (relX / drag.origSpanX) : 1;
                  const ry = Math.abs(drag.origSpanY) > 1e-4 ? (relY / drag.origSpanY) : 1;
                  newScX = Math.max(minScale, drag.startScX * rx);
                  newScY = Math.max(minScale, drag.startScY * ry);
              } else {
                  const denom = drag.origSpanX * drag.origSpanX + drag.origSpanY * drag.origSpanY;
                  const uRatio = denom > 1e-4
                      ? (relX * drag.origSpanX + relY * drag.origSpanY) / denom
                      : 1;
                  const ratioFloor = Math.max(minScale / Math.max(0.01, drag.startScX), minScale / Math.max(0.01, drag.startScY));
                  const clamped = Math.max(ratioFloor, uRatio);
                  newScX = drag.startScX * clamped;
                  newScY = drag.startScY * clamped;
              }
          } else if (drag.hx !== 0) {
              // Left / Right side handle
              const rx = Math.abs(drag.origSpanX) > 1e-4 ? (relX / drag.origSpanX) : 1;
              if (isAltDown) {
                  newScX = Math.max(minScale, drag.startScX * rx);
                  newScY = drag.startScY;
              } else {
                  const ratioFloor = Math.max(minScale / Math.max(0.01, drag.startScX), minScale / Math.max(0.01, drag.startScY));
                  const clamped = Math.max(ratioFloor, rx);
                  newScX = drag.startScX * clamped;
                  newScY = drag.startScY * clamped;
              }
          } else if (drag.hy !== 0) {
              // Top / Bottom side handle
              const ry = Math.abs(drag.origSpanY) > 1e-4 ? (relY / drag.origSpanY) : 1;
              if (isAltDown) {
                  newScX = drag.startScX;
                  newScY = Math.max(minScale, drag.startScY * ry);
              } else {
                  const ratioFloor = Math.max(minScale / Math.max(0.01, drag.startScX), minScale / Math.max(0.01, drag.startScY));
                  const clamped = Math.max(ratioFloor, ry);
                  newScX = drag.startScX * clamped;
                  newScY = drag.startScY * clamped;
              }
          }

          sel.scaleX = newScX;
          sel.scaleY = newScY;
          sel.scale = (newScX + newScY) * 0.5;

          // Keep the opposite anchor fixed in world space
          const cosP = Math.cos(rot);
          const sinP = Math.sin(rot);
          const newAOffX = drag.ax * (drag.selW * newScX) * 0.5;
          const newAOffY = drag.ay * (drag.selH * newScY) * 0.5;
          const rotOffX = newAOffX * cosP - newAOffY * sinP;
          const rotOffY = newAOffX * sinP + newAOffY * cosP;
          const newPivotX = drag.anchorWorldX - rotOffX;
          const newPivotY = drag.anchorWorldY - rotOffY;
          sel.x = newPivotX - drag.selW * 0.5;
          sel.y = newPivotY - drag.selH * 0.5;

          drag.cursorAngle = Math.atan2(sy - this._worldToScreen(newPivotX, newPivotY).y, sx - this._worldToScreen(newPivotX, newPivotY).x);
      } else if (drag && drag.zone === 'rotate') {
          const prevAngle = Math.atan2(drag.prevWy - drag.pivotY, drag.prevWx - drag.pivotX);
          const curAngle = Math.atan2(wy - drag.pivotY, wx - drag.pivotX);
          let dAngle = curAngle - prevAngle;
          if (dAngle > Math.PI) dAngle -= Math.PI * 2;
          if (dAngle < -Math.PI) dAngle += Math.PI * 2;
          drag.rawRot += dAngle;
          drag.prevWx = wx;
          drag.prevWy = wy;

          if (isShiftDown) {
              const step = Math.PI / 12; // 15 deg snap
              sel.rotation = Math.round(drag.rawRot / step) * step;
          } else {
              sel.rotation = drag.rawRot;
          }
          const pivotScreen = this._worldToScreen(drag.pivotX, drag.pivotY);
          drag.cursorAngle = Math.atan2(sy - pivotScreen.y, sx - pivotScreen.x) + Math.PI * 0.5;
      } else if (drag && drag.zone === 'skew') {
          if (drag.handleKind === 'corner' && drag.handle) {
              const dwX = wx - drag.startWx;
              const dwY = wy - drag.startWy;
              const dUx = dwX * drag.skewCos - dwY * drag.skewSin;
              const dUy = dwX * drag.skewSin + dwY * drag.skewCos;

              const curSkX = sel.skewX || 0;
              const curSkY = sel.skewY || 0;
              let detSk = 1 - curSkX * curSkY;
              if (Math.abs(detSk) < 1e-4) detSk = detSk < 0 ? -1e-4 : 1e-4;
              let dSx = (dUx - curSkX * dUy) / detSk;
              let dSy = (dUy - curSkY * dUx) / detSk;

              if (isShiftDown) {
                  if (Math.abs(dSx) >= Math.abs(dSy)) dSy = 0;
                  else dSx = 0;
              }

              const dNx = dSx / (Math.max(4, drag.hw) * (drag.mirrorXSign || 1));
              const dNy = dSy / (Math.max(4, drag.hh) * (drag.mirrorYSign || 1));

              const basePt = drag.startCornerOffsets[drag.handle] || { x: 0, y: 0 };
              const targetPt = {
                  x: Math.max(-6, Math.min(6, basePt.x + dNx)),
                  y: Math.max(-6, Math.min(6, basePt.y + dNy))
              };

              const working = cloneCornerOffsets(sel.cornerOffsets) || cloneCornerOffsets(drag.startCornerOffsets);
              const makeCorners = (pt) => {
                  const test = {
                      tl: working.tl,
                      tr: working.tr,
                      bl: working.bl,
                      br: working.br,
                      [drag.handle]: pt
                  };
                  return [
                      { x: -1 + test.tl.x, y: -1 + test.tl.y },
                      { x:  1 + test.tr.x, y: -1 + test.tr.y },
                      { x:  1 + test.br.x, y:  1 + test.br.y },
                      { x: -1 + test.bl.x, y:  1 + test.bl.y }
                  ];
              };

              if (isQuadStrictlyConvexNorm(makeCorners(targetPt), 0.04)) {
                  working[drag.handle] = targetPt;
                  sel.cornerOffsets = working;
              } else {
                  const anchorPt = isQuadStrictlyConvexNorm(makeCorners(working[drag.handle]), 0.04)
                      ? working[drag.handle]
                      : basePt;
                  let lo = 0;
                  let hi = 1;
                  let bestPt = { x: anchorPt.x, y: anchorPt.y };
                  for (let it = 0; it < 16; it++) {
                      const mid = (lo + hi) * 0.5;
                      const candPt = {
                          x: anchorPt.x + (targetPt.x - anchorPt.x) * mid,
                          y: anchorPt.y + (targetPt.y - anchorPt.y) * mid
                      };
                      if (isQuadStrictlyConvexNorm(makeCorners(candPt), 0.04)) {
                          bestPt = candPt;
                          lo = mid;
                      } else {
                          hi = mid;
                      }
                  }
                  working[drag.handle] = bestPt;
                  sel.cornerOffsets = working;
              }
          } else {
              const dxP = wx - drag.pivotX;
              const dyP = wy - drag.pivotY;
              const ux = dxP * drag.skewCos - dyP * drag.skewSin;
              const uy = dxP * drag.skewSin + dyP * drag.skewCos;
              const dUx = ux - drag.startUx;
              const dUy = uy - drag.startUy;

              let nextSkewX = drag.startSkewX;
              let nextSkewY = drag.startSkewY;

              const snapSkew = (val) => {
                  if (!isShiftDown) return val;
                  const deg = Math.atan(val) * (180 / Math.PI);
                  const snappedDeg = Math.round(deg / 15) * 15;
                  return Math.tan((Math.max(-72, Math.min(72, snappedDeg)) * Math.PI) / 180);
              };

              if (drag.hy !== 0) {
                  const denom = drag.hy * (drag.mirrorYSign || 1) * Math.max(8, drag.hh);
                  nextSkewX = Math.max(-3.5, Math.min(3.5, snapSkew(drag.startSkewX + dUx / denom)));
              } else if (drag.hx !== 0) {
                  const denom = drag.hx * (drag.mirrorXSign || 1) * Math.max(8, drag.hw);
                  nextSkewY = Math.max(-3.5, Math.min(3.5, snapSkew(drag.startSkewY + dUy / denom)));
              }

              if (Math.abs(1 - nextSkewX * nextSkewY) >= 0.08) {
                  sel.skewX = nextSkewX;
                  sel.skewY = nextSkewY;
              }
          }
      } else if (drag && drag.zone === 'move') {
          if (this.keys['t']) {
              const dy = e.clientY - this.lastMousePos.y;
              sel.opacity = Math.max(0, Math.min(1, (sel.opacity !== undefined ? sel.opacity : 1) - dy * 0.01));
          } else {
              const nextX = drag.startSelX + (wx - drag.startWx);
              const nextY = drag.startSelY + (wy - drag.startWy);
              const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
              const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
              const isPureMove = Math.abs(scX - 1) <= 1e-4 &&
                  Math.abs(scY - 1) <= 1e-4 &&
                  Math.abs(sel.rotation || 0) <= 1e-5 &&
                  Math.abs(sel.skewX || 0) <= 1e-5 &&
                  Math.abs(sel.skewY || 0) <= 1e-5 &&
                  !(sel.pins && sel.pins.length > 0) &&
                  !(sel.baseOps && sel.baseOps.length > 0) &&
                  !hasSelectionPerspective(sel);
              sel.x = isPureMove ? Math.round(nextX) : nextX;
              sel.y = isPureMove ? Math.round(nextY) : nextY;
          }
      }

      this.lastMousePos = { x: e.clientX, y: e.clientY };
      this._updateSelectionPreview();
      if (this._inActiveMoveRaf && this._drawSelectionViz) this._drawSelectionViz();
      else if (this._requestSelectionViz) this._requestSelectionViz();
      else if (this._drawSelectionViz) this._drawSelectionViz();
      if (drag) {
          updateGizmoHoverUI(this, e.clientX, e.clientY, isAltDown, {
              zone: drag.zone,
              handleKind: drag.handleKind,
              handle: drag.handle,
              cursorAngle: drag.cursorAngle
          });
      }
      return;
  }

  if (this.brush.type === TOOLS.REF_MOVE && this.isDrawing && this.selectedRefIndex !== -1) {
      const sel = this.referenceImages[this.selectedRefIndex];
      const m1 = this._getMousePos({ clientX: this.lastMousePos.x, clientY: this.lastMousePos.y });
      const m2 = this._getMousePos(e);
      const dwx = m2.wx - m1.wx;
      const dwy = m2.wy - m1.wy;

      if (this.keys['t']) {
          const dy = e.clientY - this.lastMousePos.y;
          const opDelta = -dy * 0.01;
          sel.opacity = Math.max(0, Math.min(1, (sel.opacity !== undefined ? sel.opacity : 1) + opDelta));
          this._status(`OPACITY: ${Math.round(sel.opacity * 100)}%`);
      } else if (this.keys['shift']) {
          const dy = e.clientY - this.lastMousePos.y;
          const factor = 1 + dy * 0.01;
          sel.scale = (sel.scale || 1) * factor;
      } else if (this.keys['alt'] || this.keys['control']) {
          const dx = e.clientX - this.lastMousePos.x;
          const factor = dx * 0.01;
          sel.rotation = (sel.rotation || 0) + factor;
      } else if (this.keys['b']) { // Mirror hotkey while dragging
          // This might be better as a toggle on keydown
      } else {
          sel.x += dwx;
          sel.y += dwy;
      }
      
      this.lastMousePos = { x: e.clientX, y: e.clientY };
      this.refresh();
      return;
  }

  if (!this.isDrawing) return;
  if (!e?._fromLazyMouse && this.lazyMouse?.isDragging) {
      this.lazyMouse.onMoveEvent(e);
      return;
  }
  
  const m = this._getMousePos(e);
  let currentPos = { x: m.x, y: m.y };

  // Shift Constraint (disabled on Lazy Mouse synthetic events so 45-degree line snap is preserved)
  if (!e?._fromLazyMouse && this.brush.type !== TOOLS.LASSO && (this.keys['shift'] || e.shiftKey) && this.lastPos) {
      if (!this.shiftOrigin) {
          this.shiftOrigin = { ...this.lastPos };
          this.shiftLockAxis = null;
      }

      const dx = currentPos.x - this.shiftOrigin.x;
      const dy = currentPos.y - this.shiftOrigin.y;
      const absX = Math.abs(dx);
      const absY = Math.abs(dy);

      const tolerance = 4; 
      if (!this.shiftLockAxis) {
          if (absX > tolerance || absY > tolerance) {
              this.shiftLockAxis = absX > absY ? 'x' : 'y';
          }
      }

      if (this.shiftLockAxis === 'x') {
          currentPos.y = this.shiftOrigin.y;
      } else if (this.shiftLockAxis === 'y') {
          currentPos.x = this.shiftOrigin.x;
      } else {
          currentPos.x = this.shiftOrigin.x;
          currentPos.y = this.shiftOrigin.y;
      }
      
      // Update world coordinates based on the constrained screen coordinates
      const constrainedWorld = this._screenToWorld(currentPos.x, currentPos.y);
      m.wx = constrainedWorld.wx;
      m.wy = constrainedWorld.wy;
  } else {
      this.shiftOrigin = null;
      this.shiftLockAxis = null;
  }

  if (this.brush.type === TOOLS.LASSO) {
      if (this.lassoStrokeMode === 'move-selection') {
          if (this.activeSelectionPath && this._moveSelectionPrevWorld) {
              const dx = m.wx - this._moveSelectionPrevWorld.x;
              const dy = m.wy - this._moveSelectionPrevWorld.y;
              if (dx !== 0 || dy !== 0) {
                  translateSelectionPath(this.activeSelectionPath, dx, dy);
                  bumpSelectionVersion(this);
                  this._moveSelectionPrevWorld = { x: m.wx, y: m.wy };
                  if (this._requestSelectionViz) this._requestSelectionViz();
                  else if (this._drawSelectionViz) this._drawSelectionViz();
                  this._status('MOVING SELECTION');
              }
          }
          this.lastPos = currentPos;
          return;
      }

      if (this._lassoImmediateSubtool === 'wand' || this._lassoImmediateSubtool === 'color') {
          this._lassoTapWorld = { x: m.wx, y: m.wy };
          this.lastPos = currentPos;
          return;
      }

      if (this._lassoImmediateSubtool === 'shape') {
          if (!this._shapeStartWorld) {
              this._shapeStartWorld = { x: m.wx, y: m.wy };
          }
          const constrain = (this.lassoStrokeMode === 'new') && Boolean(this.keys['shift'] || e.shiftKey);
          const poly = createShapePolygon(
              selectionSettings.shapeType || 'rect',
              this._shapeStartWorld,
              { x: m.wx, y: m.wy },
              constrain
          );
          this.lassoPath = [...poly, poly[0]];
          this._status(`SHAPE: ${(selectionSettings.shapeType || 'rect').toUpperCase()}`);
          if (this._requestSelectionViz) this._requestSelectionViz();
          else if (this._drawSelectionViz) this._drawSelectionViz();
          this.lastPos = currentPos;
          return;
      }

      this._drawLasso(this.lastPos, currentPos);
      this.lastPos = currentPos;
      return;
  }

  const currentTime = e.timeStamp || performance.now();
  const usePenPressure = (e.pointerType === 'pen' && this.brush.pressureEnabled !== false);
  let pressure = 1.0;
  if (usePenPressure) {
      pressure = (e.pressure !== undefined && e.pressure > 0) ? e.pressure : (this.lastPressure || 0.25);
      if (!Number.isFinite(pressure) || pressure <= 0) pressure = this.lastPressure || 0.5;
      pressure = Math.max(0.01, Math.min(1.0, pressure));
  }

  const dx = currentPos.x - this.lastPos.x;
  const dy = currentPos.y - this.lastPos.y;
  const rawDt = currentTime - this.lastTime;
  const dist = Math.sqrt(dx * dx + dy * dy);
  
  if (!Number.isFinite(dist)) return;
  if (dist < 0.1) return;

  // Time-normalized pressure & velocity smoothing (handles 60Hz-240Hz tablets & coalesced timestamp bursts)
  const presAlpha = rawDt < 0.5 ? 0.32 : Math.min(0.72, Math.max(0.22, 1 - Math.exp(-rawDt / 16)));
  this.lastPressure = (this.lastPressure || pressure) * (1 - presAlpha) + pressure * presAlpha;
  this.lastPressure = Math.max(0.01, Math.min(1.0, this.lastPressure));

  // Protect against coalesced events sharing identical timestamps causing 1ms velocity spikes
  const velDt = rawDt < 0.5 ? 4.0 : Math.max(1.0, rawDt);
  const rawVelocity = Math.min(60, dist / velDt);
  const velAlpha = rawDt < 0.5 ? 0.10 : Math.min(0.42, Math.max(0.06, 1 - Math.exp(-velDt / 42)));
  this.smoothedVelocity = this.smoothedVelocity * (1 - velAlpha) + rawVelocity * velAlpha;
  if (!Number.isFinite(this.smoothedVelocity)) this.smoothedVelocity = rawVelocity;
  
  // Velocity clamped
  const velocity = Math.min(this.smoothedVelocity, 60); 

  const worldTo = {
    x: m.wx,
    y: m.wy
  };

  // --- Brush Sensitivity ---
  // Speed reference: ~7.5 px/ms represents a brisk, deliberate stroke.
  const speedRef = Math.max(1.0, (this.brush.speedMax || 5.0) * 1.5);
  const normSpeed = Math.min(1.0, Math.max(0.0, velocity / speedRef));
  // Smooth progressive ease-in curve: progressive ramp without sudden 0-to-100 jump
  const vFactor = Math.pow(normSpeed, 1.5);
  
  // Size Modifier: -100% to +100% (Liquify radius always matches its visible circular cursor)
  const isLiquify = this.brush.type === TOOLS.LIQUIFY;
  const speedSizeFactor = isLiquify ? 0 : (this.brush.speedSize || 0);
  let sizeMod = 1.0;
  if (speedSizeFactor > 0) {
      sizeMod = 1.0 + vFactor * (speedSizeFactor / 100) * 1.5;
  } else if (speedSizeFactor < 0) {
      const shrink = vFactor * (-speedSizeFactor / 100) * 0.85;
      sizeMod = Math.max(0.12, 1.0 - shrink);
  }
  let dynamicSize = this.brush.size * sizeMod;
  
  if (!isLiquify && this.brush.pressureEnabled && e.pointerType === 'pen') {
      const inf = this.brush.pressureSizeInfluence !== undefined ? this.brush.pressureSizeInfluence : (this.brush.pressureInfluence ?? 1.0);
      const sizeFactor = inf <= 1.0
          ? ((1 - inf) + this.lastPressure * inf)
          : Math.pow(this.lastPressure, inf);
      dynamicSize *= Math.max(0.02, sizeFactor);
  }
  // Final clamp to prevent crashed chunks
  dynamicSize = Math.max(0.1, Math.min(1500, dynamicSize));
  if (!Number.isFinite(dynamicSize)) dynamicSize = this.brush.size;
  
  // Opacity Modifier: -100% to +100%
  const speedOpacityFactor = this.brush.speedOpacity || 0;
  let opacMod = 1.0;
  if (speedOpacityFactor > 0) {
      opacMod = 1.0 + vFactor * (speedOpacityFactor / 100);
  } else if (speedOpacityFactor < 0) {
      opacMod = Math.max(0.05, 1.0 + vFactor * (speedOpacityFactor / 100) * 0.9);
  }
  
  const isOilToolSub = (this.brush.type === TOOLS.FLUID && oilSettings.mode && oilSettings.mode !== 'fluid');
  if (this.brush.pressureEnabled && e.pointerType === 'pen' && !isOilToolSub) {
      const inf = this.brush.pressureOpacityInfluence !== undefined ? this.brush.pressureOpacityInfluence : (this.brush.pressureInfluence ?? 1.0);
      const opacFactor = inf <= 1.0
          ? ((1 - inf) + this.lastPressure * inf)
          : Math.pow(this.lastPressure, inf);
      opacMod *= Math.max(0.02, opacFactor);
  }
  opacMod = Math.max(0.005, Math.min(1.0, opacMod));
  if (!Number.isFinite(opacMod)) opacMod = 1.0;

  let color = this.brush.color;
  if (this.brush.type !== TOOLS.SMUDGE && ((this.brush.speedValue && this.brush.speedValue !== 0) || (this.brush.speedHue && this.brush.speedHue !== 0))) {
      const hShift = vFactor * ((this.brush.speedHue || 0) / 100) * 108;
      const lShift = vFactor * ((this.brush.speedValue || 0) / 100) * 1.2;
      color = this._shiftColor(color, hShift, lShift); 
  }

  const tipScript = this.app?.tipScriptEngine;
  if (tipScript && tipScript.isActive()) {
      const moveDtMs = Math.max(1, currentTime - (this.lastTime || currentTime));
      const moveAngleRad = Math.atan2(dy, dx);
      tipScript.stepRuntime(moveDtMs, {
          _fromMove: true,
          isDrawing: true,
          isIdle: false,
          pressure: this.lastPressure || pressure,
          speed: velocity * 8.0,
          dist,
          angleRad: moveAngleRad
      });
      const bTypeNow = this.brush.type;
      const isClassicStampTool = (bTypeNow === TOOLS.BRUSH || bTypeNow === TOOLS.ERASER || bTypeNow === TOOLS.SMUDGE);
      if (!isClassicStampTool) {
          dynamicSize = Math.max(0.1, Math.min(1500, dynamicSize * tipScript.runtime.scaleMult));
          opacMod = Math.max(0.005, Math.min(1.0, opacMod * tipScript.runtime.opacityMult));
          color = tipScript.applyColorModifiers(color);
      }
      const prevTip = this.brush.tip;
      const prevVer = prevTip ? (prevTip._tipVersion || 0) : 0;
      const liveTip = tipScript.getLiveTipCanvas(prevTip);
      if (liveTip && (liveTip !== prevTip || (liveTip._tipVersion || 0) !== prevVer)) {
          if (bTypeNow === TOOLS.BRUSH && this.useGpuMainBrush && (this._mainBrushBatchDepth || 0) > 0) {
              const d = this._mainBrushBatchDepth;
              this._mainBrushBatchDepth = 1;
              flushMainBrushBatch(this);
              for (let bi = 0; bi < d; bi++) beginMainBrushBatch(this);
          } else if (bTypeNow === TOOLS.ERASER && this.useGpuEraser && (this._eraserBatchDepth || 0) > 0) {
              const d = this._eraserBatchDepth;
              this._eraserBatchDepth = 1;
              flushEraserBatch(this);
              for (let bi = 0; bi < d; bi++) beginEraserBatch(this);
          }
          this.brush.tip = liveTip;
      }
  }

  const worldPos = {
      ...worldTo,
      size: dynamicSize,
      opacity: opacMod,
      color: color,
      pressure: pressure,
      vFactor: vFactor
  };

  if (this.brush.type === TOOLS.WIREFRAME) {
      if (this.perfMonitor) this.perfMonitor.markPhase('wireframe_step', { tool: this.brush.type, strokePointsCount: this.strokePoints.length + 1 });
      const tsPosJit = (tipScript && tipScript.isActive()) ? (tipScript.runtime.posJitterPct / 100) * 0.7 : 0;
      const wireJitterPos = (this.brush.jitterPos || 0) + tsPosJit;
      if (wireJitterPos > 0) {
          const range = worldPos.size * wireJitterPos * 2;
          worldPos.x += (Math.random() - 0.5) * range;
          worldPos.y += (Math.random() - 0.5) * range;
      }
      if ((this.brush.jitterHue || 0) > 0) {
          worldPos.color = this._shiftColor(worldPos.color, (Math.random() - 0.5) * (this.brush.jitterHue || 0) * 360, 0);
      }
      if ((this.brush.jitterSize || 0) > 0) {
          worldPos.size = Math.max(1, worldPos.size * (1 + (Math.random() - 0.5) * this.brush.jitterSize));
      }
      paintWireframeMove(this, worldPos);
  } else if (this.brush.type === TOOLS.FLUID) {
      const isOilMode = !!(oilSettings.mode && oilSettings.mode !== 'fluid');
      if (this.perfMonitor) this.perfMonitor.markPhase(isOilMode ? 'oil_step' : 'fluid_step', { tool: this.brush.type });
      const lastP = this.strokePoints[this.strokePoints.length - 1];
      const dist = Math.hypot(worldTo.x - lastP.x, worldTo.y - lastP.y);
      const spacingRatio = this.brush.spacing !== undefined ? this.brush.spacing : 0.05;
      const isDabSpacing = spacingRatio > 0.08;
      const spScale = Math.max(0.25, spacingRatio / 0.05);
      const minFluidDist = isDabSpacing
          ? Math.max(2.0, dynamicSize * spacingRatio)
          : (isOilMode
              ? Math.max(0.45, Math.min(3.5, dynamicSize * 0.025 * spScale))
              : Math.max(0.6, Math.min(3.0, dynamicSize * 0.04 * spScale)));
      if (dist >= minFluidDist) {
          if (isOilMode) {
              paintOilOnChunks(this, lastP, worldTo, dynamicSize, opacMod, color, pressure, currentTime, vFactor);
          } else {
              paintFluidOnChunks(this, lastP, worldTo, dynamicSize, opacMod, color, pressure, currentTime, vFactor);
          }
          this.strokePoints.push(worldPos);
      }
  } else if (this.brush.type === TOOLS.AIR) {
      if (this.perfMonitor) this.perfMonitor.markPhase('air_step', { tool: this.brush.type });
      const lastP = this.strokePoints[this.strokePoints.length - 1];
      const dist = Math.hypot(worldTo.x - lastP.x, worldTo.y - lastP.y);
      const spacingRatio = this.brush.spacing !== undefined ? this.brush.spacing : 0.05;
      const isDabSpacing = spacingRatio > 0.08;
      const minAirDist = isDabSpacing
          ? Math.max(2.0, dynamicSize * spacingRatio)
          : Math.max(1.5, Math.min(8.0, dynamicSize * Math.max(0.02, spacingRatio * 0.85)));

      if (dist >= minAirDist) {
          const tsPosJit = (tipScript && tipScript.isActive()) ? (tipScript.runtime.posJitterPct / 100) * 0.7 : 0;
          const jPos = (this.brush.jitterPos || 0) + tsPosJit;
          const jSize = this.brush.jitterSize || 0;
          const jAngle = this.brush.jitterAngle || 0;
          const jHue = this.brush.jitterHue || 0;

          if (jPos > 0) {
              const range = dynamicSize * jPos * 2;
              worldPos.x += (Math.random() - 0.5) * range;
              worldPos.y += (Math.random() - 0.5) * range;
          }
          if (jSize > 0) {
              worldPos.size = Math.max(1, dynamicSize * (1 + (Math.random() - 0.5) * jSize));
          }
          if (jAngle > 0) {
              worldPos.angle = (this.rotation || 0) + (Math.random() - 0.5) * jAngle * 2;
          }
          if (jHue > 0) {
              worldPos.color = this._shiftColor(worldPos.color, (Math.random() - 0.5) * jHue * 360, 0);
          }
          worldPos.isDab = isDabSpacing;

          this.strokePoints.push(worldPos);
          paintAirIncrementally(this, this.strokePoints.length - 1);
      }
  } else if (this.brush.type === TOOLS.LIQUIFY) {
      if (this.perfMonitor) this.perfMonitor.markPhase('liquify_step', { tool: this.brush.type });
      const lastP = this.strokePoints[this.strokePoints.length - 1];
      const dist = Math.hypot(worldTo.x - lastP.x, worldTo.y - lastP.y);
      
      // Immediate response on first move with zero deadzone
      const minWarpDist = 0.2;
      if (dist >= minWarpDist) {
          paintLiquifyStroke(this, lastP, worldTo, dynamicSize, pressure);
          this.strokePoints.push(worldPos);
      }
  } else if (this.brush.type === TOOLS.DRY) {
      if (this.perfMonitor) this.perfMonitor.markPhase('dry_stamp', { tool: this.brush.type, strokePointsCount: this.strokePoints.length + 1 });
      paintDryBrushMove(this, worldTo, dynamicSize, opacMod, color, this.lastPressure || pressure, e, vFactor);
      this.strokePoints.push(worldPos);
  } else if (this.brush.type === TOOLS.SUMI) {
      if (drySettings.enabled) {
          if (this.perfMonitor) this.perfMonitor.markPhase('dry_stamp', { tool: this.brush.type, strokePointsCount: this.strokePoints.length + 1 });
          paintDryBrushMove(this, worldTo, dynamicSize, opacMod, color, this.lastPressure || pressure, e, vFactor);
      } else {
          if (this.perfMonitor) this.perfMonitor.markPhase('sumi_stamp', { tool: this.brush.type, strokePointsCount: this.strokePoints.length + 1 });
          paintSumiMove(this, worldTo, dynamicSize, opacMod, color, this.lastPressure || pressure, e, vFactor);
      }
      this.strokePoints.push(worldPos);
  } else {
      this.strokePoints.push(worldPos);
      
      if (this.strokePoints.length === 2) {
          if (this.perfMonitor) this.perfMonitor.markPhase('first_stamp', { tool: this.brush.type, strokePointsCount: 2 });
          // First segment: P0 -> Mid(P0, P1)
          const p0 = this.strokePoints[0];
          
          // Recalibrate start point when initial pressure was synthetic/neutral so first stamp stays cohesive
          p0.size = dynamicSize;
          p0.opacity = opacMod;
          p0.color = color;
          p0.pressure = pressure;
          
          const mid = _lerpStrokePoint(p0, worldPos, 0.5);
          this._paintOnChunks(p0, mid, p0.size, p0.opacity, p0.color, mid.size, mid.opacity, mid.color);
      } else if (this.strokePoints.length > 2) {
          if (this.perfMonitor) this.perfMonitor.markPhase('curve_draw', { tool: this.brush.type, strokePointsCount: this.strokePoints.length });
          // Curve from Mid(P_n-2, P_n-1) to Mid(P_n-1, P_n) with P_n-1 as control
          const p_n2 = this.strokePoints[this.strokePoints.length - 3];
          const p_n1 = this.strokePoints[this.strokePoints.length - 2];
          const p_n = this.strokePoints[this.strokePoints.length - 1];
          
          const mid1 = _lerpStrokePoint(p_n2, p_n1, 0.5);
          const mid2 = _lerpStrokePoint(p_n1, p_n, 0.5);
          
          this._paintCurveOnChunks(
              mid1,
              p_n1,
              mid2,
              mid1.size,
              mid2.size,
              mid1.opacity,
              mid2.opacity,
              mid1.color,
              mid2.color,
              p_n1.size,
              p_n1.opacity,
              p_n1.color
          );
      }
  }
  
  this.lastPos = currentPos;
  this.lastWorldPos = worldTo;
  this.lastTime = currentTime;
  if (_pmMove0 && this.perfMonitor) {
      this.perfMonitor.recordWork(performance.now() - _pmMove0, this.perfMonitor.currentPhase || 'stroke_move');
  }
}

export function flushStrokeMoveBatch(engine, queue) {
  if (!engine || !queue || queue.length === 0) return;

  if (
      !engine.isDrawing ||
      engine.floatingSelection ||
      engine._isMovingSelection ||
      engine.isPanning ||
      engine.isZooming
  ) {
      engine._moveStroke(queue[queue.length - 1]);
      return;
  }

  if (engine.lazyMouse?.isDragging) {
      engine.lazyMouse.onMoveEvent(queue[queue.length - 1]);
      return;
  }

  const bType = engine.brush.type;

  if (bType === TOOLS.LIQUIFY) {
      if (queue.length >= 3) {
          const midIdx = Math.floor((queue.length - 1) * 0.5);
          if (midIdx > 0 && midIdx < queue.length - 1) {
              engine._moveStroke(queue[midIdx]);
          }
      }
      engine._moveStroke(queue[queue.length - 1]);
      return;
  }

  if (
      bType === TOOLS.FLUID ||
      bType === TOOLS.SUMI ||
      bType === TOOLS.DRY ||
      bType === TOOLS.AIR ||
      bType === TOOLS.SMUDGE
  ) {
      const maxSimSamples = 6;
      const isOilBatch = (
          bType === TOOLS.FLUID &&
          !!(oilSettings.mode && oilSettings.mode !== 'fluid') &&
          engine.gpuRenderer?.oilSolver &&
          typeof engine.gpuRenderer.oilSolver.beginMoveBatch === 'function'
      );
      if (isOilBatch) {
          engine.gpuRenderer.oilSolver.beginMoveBatch();
      }
      try {
          if (queue.length <= maxSimSamples) {
              for (let i = 0; i < queue.length; i++) {
                  engine._moveStroke(queue[i]);
              }
          } else {
              const lastIdx = queue.length - 1;
              const step = lastIdx / (maxSimSamples - 1);
              let prevIdx = -1;
              for (let k = 0; k < maxSimSamples - 1; k++) {
                  const idx = Math.round(k * step);
                  if (idx > prevIdx && idx < lastIdx) {
                      engine._moveStroke(queue[idx]);
                      prevIdx = idx;
                  }
              }
              engine._moveStroke(queue[lastIdx]);
          }
      } finally {
          if (isOilBatch) {
              engine.gpuRenderer.oilSolver.endMoveBatch(engine);
          }
      }
      return;
  }

  const maxEvents = 24;
  const step = Math.max(1, Math.ceil(queue.length / maxEvents));
  const batchMain = (bType === TOOLS.BRUSH && engine.useGpuMainBrush);
  const batchEraser = (bType === TOOLS.ERASER && engine.useGpuEraser);
  if (batchMain) beginMainBrushBatch(engine);
  if (batchEraser) beginEraserBatch(engine);
  try {
      for (let i = 0; i < queue.length; i += step) {
          engine._moveStroke(queue[i]);
      }
      if ((queue.length - 1) % step !== 0) {
          engine._moveStroke(queue[queue.length - 1]);
      }
  } finally {
      if (batchEraser) flushEraserBatch(engine);
      if (batchMain) flushMainBrushBatch(engine);
  }
}

export function _endStroke(e = null) {
  if (
      typeof this._flushActiveMoveQueueSync === 'function' &&
      ((this._activeMoveQueue && this._activeMoveQueue.length > 0) || this._activeMoveFlushRafId)
  ) {
      this._flushActiveMoveQueueSync();
  }

  const rawCursorEvt = e?._cursorEvent || e;
  const restoreCursorImmediate = (ptrType) => {
      if (ptrType === 'touch') {
          if (this.brushCursor) this.brushCursor.style.display = 'none';
          if (this.brushCrosshair) this.brushCrosshair.style.display = 'none';
          this._hideLiquifyCursor?.();
          this._hideGpuBrushCursor?.();
      } else if (rawCursorEvt && !rawCursorEvt._skipLazyCoords && rawCursorEvt.clientX !== undefined) {
          this._updateBrushCursor(rawCursorEvt);
      } else {
          this._updateBrushCursor();
      }
  };

  if (this._isMovingSelection) {
      const wasSelDrawing = !!this.isDrawing;
      const movedDist = (this._moveSelectionStartWorld && this._moveSelectionPrevWorld)
          ? Math.hypot(
              this._moveSelectionPrevWorld.x - this._moveSelectionStartWorld.x,
              this._moveSelectionPrevWorld.y - this._moveSelectionStartWorld.y
          )
          : 0;
      const prevSelPath = this._selectionBeforeStroke;
      const endPtrType = rawCursorEvt?.pointerType || e?.pointerType || this._activeStrokePointerType;
      // Immediate liftoff & cursor unlock before selection history/refresh
      this._isMovingSelection = false;
      this._selectionBeforeStroke = null;
      this._moveSelectionStartWorld = null;
      this._moveSelectionPrevWorld = null;
      this.isDrawing = false;
      this.isMouseDown = false;
      this._activeStrokePointerId = null;
      this._activeStrokePointerType = null;
      this.lastPos = null;
      if (this.onDrawEnd && wasSelDrawing) this.onDrawEnd();
      this._status('READY');
      this._updateCursor();
      restoreCursorImmediate(endPtrType);

      if (movedDist > 0.1 && prevSelPath) {
          this._clearStack(this.redoStack);
          this._pushHistory({ type: 'selection', path: prevSelPath });
      }
      this.refresh();
      return;
  }

  if (this._stencilGizmoDrag) {
      const wasStencilDrawing = !!this.isDrawing;
      const endPtrType = rawCursorEvt?.pointerType || e?.pointerType || this._activeStrokePointerType;
      this._stencilGizmoDrag = false;
      this.isDrawing = false;
      this.isMouseDown = false;
      this._activeStrokePointerId = null;
      this._activeStrokePointerType = null;
      this.lastPos = null;
      if (this.onDrawEnd && wasStencilDrawing) this.onDrawEnd();
      this._status('READY');
      this._updateCursor();
      restoreCursorImmediate(endPtrType);
      this.stencilManager?.endGizmoDrag?.(false);
      return;
  }

  if (this.floatingSelection && (this._gizmoDrag || this._transformStateBeforeDrag)) {
      const wasGizmoDrawing = !!this.isDrawing;
      const prevTransformState = this._transformStateBeforeDrag;
      const endPtrType = rawCursorEvt?.pointerType || e?.pointerType || this._activeStrokePointerType;
      this._transformStateBeforeDrag = null;
      this._gizmoDrag = null;
      this.isDrawing = false;
      this.isMouseDown = false;
      if (this._syncSelectionAnim) this._syncSelectionAnim();
      this._activeStrokePointerId = null;
      this._activeStrokePointerType = null;
      this.isPanning = false;
      this.isZooming = false;
      this.lastPos = null;
      if (this.onDrawEnd && wasGizmoDrawing) this.onDrawEnd();
      this._status('READY');
      this._updateCursor();
      restoreCursorImmediate(endPtrType);

      if (prevTransformState && wasGizmoDrawing) {
          const currentState = this.captureFloatingSelectionState ? this.captureFloatingSelectionState() : null;
          const serializeMeta = (s) => JSON.stringify({ ...s, _refs: undefined });
          if (currentState && serializeMeta(prevTransformState) !== serializeMeta(currentState)) {
              if (!this.transformHistory) this.transformHistory = [];
              this.transformHistory.push({
                  before: prevTransformState,
                  after: currentState
              });
              this.transformRedoHistory = [];
          }
      }
      if (this.gpuRenderer?.supported) {
          this.gpuRenderer.requestRender();
      }
      return;
  }

  if ((!e || !e._fromLazyMouse) && this.lazyMouse?.isDragging) {
      this.lazyMouse.finishStroke(e);
      return;
  }

  const wasDrawing = !!this.isDrawing;
  const endPointerType = rawCursorEvt?.pointerType || e?.pointerType || this._activeStrokePointerType;

  // Step 1: Achieve immediate liftoff — end paint input state, unlock cursor, and return control to user FIRST
  this.isDrawing = false;
  this.isPanning = false;
  this.isZooming = false;
  this.isMouseDown = false;
  if (this._syncSelectionAnim) this._syncSelectionAnim();
  this._activeStrokePointerId = null;
  this._activeStrokePointerType = null;
  this.lastPos = null;
  this.shiftOrigin = null;
  this.shiftLockAxis = null;
  if (this.onDrawEnd && wasDrawing) this.onDrawEnd();
  this._status('READY');
  this._updateCursor();
  restoreCursorImmediate(endPointerType);

  if (!wasDrawing) {
      return;
  }

  const _pmEnd0 = (this.perfMonitor && this.perfMonitor.enabled) ? performance.now() : 0;

  // Step 2: Finish tiny smoothed midpoint tail (if moved) & run tool-end baking / readPixels / history push
  this._isEndingStroke = true;
  let endedGpuMainBrush = false;
  let endedGpuWireframe = false;
  try {
      if (this.brush.type !== TOOLS.LASSO && this.strokePoints.length > 1 && this.brush.type !== TOOLS.WIREFRAME && this.brush.type !== TOOLS.LIQUIFY && this.brush.type !== TOOLS.FLUID && this.brush.type !== TOOLS.AIR && this.brush.type !== TOOLS.SUMI && this.brush.type !== TOOLS.DRY) {
          const p_last = this.strokePoints[this.strokePoints.length - 1];
          const p_prev = this.strokePoints[this.strokePoints.length - 2];
          const mid = _lerpStrokePoint(p_prev, p_last, 0.5);
          if (Math.hypot(p_last.x - mid.x, p_last.y - mid.y) > 0.75) {
              this._paintOnChunks(mid, p_last, mid.size, mid.opacity, mid.color, p_last.size, p_last.opacity, p_last.color);
          }
      } else if (this.brush.type !== TOOLS.LASSO && this.strokePoints.length === 1 && this.brush.type !== TOOLS.WIREFRAME && this.brush.type !== TOOLS.LIQUIFY && this.brush.type !== TOOLS.FLUID && this.brush.type !== TOOLS.AIR && this.brush.type !== TOOLS.SUMI && this.brush.type !== TOOLS.DRY) {
          const p = this.strokePoints[0];
          this._paintOnChunks(p, p, p.size, p.opacity, p.color);
      }

      if (this.brush.type === TOOLS.BRUSH) {
          endedGpuMainBrush = !!endMainBrushStroke(this);
      }
      if (this.brush.type === TOOLS.WIREFRAME) {
          endedGpuWireframe = !!endWireframeStroke(this);
      }
  } finally {
      this._isEndingStroke = false;
  }

  // 1. Calculate bounding box of this stroke based on actual generated/scattered stamp bounds
  let minX = this.strokeMinX;
  let maxX = this.strokeMaxX;
  let minY = this.strokeMinY;
  let maxY = this.strokeMaxY;

  // Fallback if bounds are not set
  if (minX === undefined || minX === Infinity || maxX === -Infinity || minY === Infinity || maxY === -Infinity) {
      minX = Infinity; maxX = -Infinity; minY = Infinity; maxY = -Infinity;
      if (this.strokePoints && this.strokePoints.length > 0) {
          for (const p of this.strokePoints) {
              const pad = (p.size || this.brush.size || 10) + 15; 
              minX = Math.min(minX, p.x - pad);
              maxX = Math.max(maxX, p.x + pad);
              minY = Math.min(minY, p.y - pad);
              maxY = Math.max(maxY, p.y + pad);
          }
      }
  }

  if (this.brush.type === TOOLS.LASSO) {
      if (this.lassoStrokeMode === 'move-selection') {
          const movedDist = (this._moveSelectionStartWorld && this._moveSelectionPrevWorld)
              ? Math.hypot(
                  this._moveSelectionPrevWorld.x - this._moveSelectionStartWorld.x,
                  this._moveSelectionPrevWorld.y - this._moveSelectionStartWorld.y
              )
              : 0;
          if (movedDist > 0.1 && this._selectionBeforeStroke) {
              this._pushHistory({ type: 'selection', path: this._selectionBeforeStroke });
          }
          this.lassoPath = null;
          this.refresh();
      } else if (this._lassoImmediateSubtool === 'wand') {
          const tap = this._lassoTapWorld || this.lastWorldPos;
          this.lassoPath = null;
          if (tap) {
              runMagicWandSelection(this, tap.x, tap.y, e);
          }
      } else if (this._lassoImmediateSubtool === 'color') {
          const tap = this._lassoTapWorld || this.lastWorldPos;
          this.lassoPath = null;
          if (tap) {
              runColorKeySelection(this, tap.x, tap.y, e);
          }
      } else if (this._lassoImmediateSubtool === 'shape') {
          const poly = (this.lassoPath && this.lassoPath.length >= 4)
              ? this.lassoPath.slice(0, -1)
              : null;
          this.lassoPath = null;
          let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
          if (poly) {
              for (let i = 0; i < poly.length; i++) {
                  if (poly[i].x < minX) minX = poly[i].x;
                  if (poly[i].y < minY) minY = poly[i].y;
                  if (poly[i].x > maxX) maxX = poly[i].x;
                  if (poly[i].y > maxY) maxY = poly[i].y;
              }
          }
          if (poly && (maxX - minX) >= 3 && (maxY - minY) >= 3) {
              commitSelectionPolygon(this, poly, e);
          } else {
              if (this._selectionBeforeStroke) {
                  this._pushHistory({ type: 'selection', path: this._selectionBeforeStroke });
              }
              this.refresh();
          }
      } else if (this.lassoPath && this.lassoPath.length > 10) {
          this._processLassoSelection(e);
      } else {
          // They tapped and cleared the selection, push history to allow undoing the clear
          if (this._selectionBeforeStroke) {
              this._pushHistory({ type: 'selection', path: this._selectionBeforeStroke });
          }
          this.lassoPath = null;
          this.refresh();
      }
      this._selectionBeforeStroke = null;
      this._shapeStartWorld = null;
      this._moveSelectionStartWorld = null;
      this._moveSelectionPrevWorld = null;
      this._lassoTapWorld = null;
      this._lassoImmediateSubtool = null;
  }

  if (this.brush.type === TOOLS.SMUDGE) {
      endSmudgeStroke(this);
  }
  if (this.brush.type === TOOLS.LIQUIFY) {
      endLiquifyStroke(this);
  }
  if (this.brush.type === TOOLS.FLUID) {
      if (this.activeOilBrush || (oilSettings.mode && oilSettings.mode !== 'fluid')) {
          endOilPaintStroke(this);
      } else {
          endFluidPaintStroke(this);
      }
  }
  if (this.brush.type === TOOLS.AIR) {
      endAirPaintStroke(this);
      clearAirParticles(this);
  }
  if (this.brush.type === TOOLS.DRY) {
      if (this.perfMonitor) this.perfMonitor.markPhase('dry_end', { tool: this.brush.type });
      endDryBrushStroke(this, e);
  }
  if (this.brush.type === TOOLS.SUMI) {
      if (drySettings.enabled) {
          if (this.perfMonitor) this.perfMonitor.markPhase('dry_end', { tool: this.brush.type });
          endDryBrushStroke(this, e);
      } else {
          if (this.perfMonitor) this.perfMonitor.markPhase('sumi_end', { tool: this.brush.type });
          endSumiPaintStroke(this, e);
      }
  }
  if (this.brush.type === TOOLS.ERASER) {
      endEraserStroke(this);
  }
  this.app?.tipScriptEngine?.onStrokeEnd?.();

  // Bake per-stroke buffer
  if (this.perfMonitor && this.brush.type !== TOOLS.SUMI && this.brush.type !== TOOLS.DRY) {
      this.perfMonitor.markPhase('stroke_end_bake', { tool: this.brush.type, chunks: this.currentStrokeDirtyChunks ? this.currentStrokeDirtyChunks.size : 0 });
  }
  if (this.brush.type !== TOOLS.ERASER && this.brush.type !== TOOLS.SMUDGE && this.brush.type !== TOOLS.LIQUIFY && this.brush.type !== TOOLS.FLUID && this.brush.type !== TOOLS.AIR && this.brush.type !== TOOLS.SUMI && this.brush.type !== TOOLS.DRY && !endedGpuMainBrush && !endedGpuWireframe) {
      this.currentStrokeDirtyChunks.forEach((data, id) => {
          const chunk = this.chunks.get(id);
          if (chunk) {
              const ctx = chunk.ctxs[this.activeLayer];
              const lx = this.isStatic ? -this.staticWidth / 2 : chunk.cx * this.chunkSize;
              const ly = this.isStatic ? -this.staticHeight / 2 : chunk.cy * this.chunkSize;

              ctx.save();

              const scale = this.isStatic ? this.dpiScale : 1;
              let chunkMinX = 0;
              let chunkMinY = 0;
              let chunkW = chunk.width;
              let chunkH = chunk.height;

              if (minX !== Infinity) {
                  chunkMinX = Math.max(0, Math.floor(minX - lx));
                  chunkMinY = Math.max(0, Math.floor(minY - ly));
                  const chunkMaxX = Math.min(chunk.width, Math.ceil(maxX - lx));
                  const chunkMaxY = Math.min(chunk.height, Math.ceil(maxY - ly));
                  chunkW = chunkMaxX - chunkMinX;
                  chunkH = chunkMaxY - chunkMinY;
              }

              const strokeW = chunk.strokeCanvas ? chunk.strokeCanvas.width : Math.round(chunk.width * scale);
              const strokeH = chunk.strokeCanvas ? chunk.strokeCanvas.height : Math.round(chunk.height * scale);
              const pxMinX = Math.max(0, Math.floor(chunkMinX * scale));
              const pxMinY = Math.max(0, Math.floor(chunkMinY * scale));
              const pxMaxX = Math.min(strokeW, Math.ceil((chunkMinX + chunkW) * scale));
              const pxMaxY = Math.min(strokeH, Math.ceil((chunkMinY + chunkH) * scale));
              const pxW = pxMaxX - pxMinX;
              const pxH = pxMaxY - pxMinY;

              // Mask dirty stroke region to compound selection before baking onto layer
              if (hasActivePaintMask(this) && !chunk._strokePreMasked && chunk.strokeCanvas && pxW > 0 && pxH > 0) {
                  const sCtx = chunk.strokeCtx || chunk.strokeCanvas.getContext('2d', { alpha: true, willReadFrequently: true });
                  applySelectionMaskToCtx(
                      this,
                      sCtx,
                      lx + pxMinX / scale,
                      ly + pxMinY / scale,
                      pxMinX,
                      pxMinY,
                      pxW,
                      pxH,
                      scale,
                      'destination-in'
                  );
              }
              chunk._strokePreMasked = false;

              ctx.globalAlpha = (this.brush.type === TOOLS.AIR) ? 1.0 : this.brush.opacity; // Per-stroke opacity from UI
              
              const layerSet = this.layerSettings[this.activeLayer];
              if (layerSet && layerSet.alphaLock) {
                  ctx.globalCompositeOperation = 'source-atop';
              } else {
                  ctx.globalCompositeOperation = 'source-over';
              }

              if (pxW > 0 && pxH > 0 && chunk.strokeCanvas) {
                  ctx.drawImage(
                      chunk.strokeCanvas,
                      pxMinX,
                      pxMinY,
                      pxW,
                      pxH,
                      pxMinX / scale,
                      pxMinY / scale,
                      pxW / scale,
                      pxH / scale
                  );
              }
              ctx.restore();
              const dirtyRect = (pxW > 0 && pxH > 0) ? { x: pxMinX, y: pxMinY, w: pxW, h: pxH } : null;
              this._markDirty(id, this.activeLayer, false, false, false, false, dirtyRect);
              if (this.gpuRenderer) {
                  this.gpuRenderer.markChunkLayerDirty(chunk, this.activeLayer, dirtyRect);
                  this.gpuRenderer.markChunkStrokeDirty(chunk, false);
              }

              // Synchronously clear stroke buffer so rapid tip re-engagement never races with rAF
              if (pxW > 0 && pxH > 0 && chunk.strokeCtx) {
                  chunk.strokeCtx.save();
                  chunk.strokeCtx.setTransform(1, 0, 0, 1, 0, 0);
                  chunk.strokeCtx.clearRect(pxMinX, pxMinY, pxW, pxH);
                  chunk.strokeCtx.restore();
              }
              if (chunk.strokeCanvas) {
                  chunk.strokeCanvas.style.opacity = '0';
              }
              chunk.gpuStrokeActive = false;
              chunk.gpuStrokeDirty = false;
              if (this.gpuRenderer) {
                  this.gpuRenderer.markChunkStrokeDirty(chunk, false);
              }
          }
      });
  } else {
      // Synchronously clear stroke buffers
      const scale = this.isStatic ? this.dpiScale : 1;
      this.currentStrokeDirtyChunks.forEach((data, id) => {
          const chunk = this.chunks.get(id);
          if (chunk) {
              const lx = this.isStatic ? -this.staticWidth / 2 : chunk.cx * this.chunkSize;
              const ly = this.isStatic ? -this.staticHeight / 2 : chunk.cy * this.chunkSize;
              let chunkMinX = 0;
              let chunkMinY = 0;
              let chunkW = chunk.width;
              let chunkH = chunk.height;

              if (minX !== Infinity) {
                  chunkMinX = Math.max(0, Math.floor(minX - lx));
                  chunkMinY = Math.max(0, Math.floor(minY - ly));
                  const chunkMaxX = Math.min(chunk.width, Math.ceil(maxX - lx));
                  const chunkMaxY = Math.min(chunk.height, Math.ceil(maxY - ly));
                  chunkW = chunkMaxX - chunkMinX;
                  chunkH = chunkMaxY - chunkMinY;
              }
              const strokeW = chunk.strokeCanvas ? chunk.strokeCanvas.width : Math.round(chunk.width * scale);
              const strokeH = chunk.strokeCanvas ? chunk.strokeCanvas.height : Math.round(chunk.height * scale);
              const pxMinX = Math.max(0, Math.floor(chunkMinX * scale));
              const pxMinY = Math.max(0, Math.floor(chunkMinY * scale));
              const pxMaxX = Math.min(strokeW, Math.ceil((chunkMinX + chunkW) * scale));
              const pxMaxY = Math.min(strokeH, Math.ceil((chunkMinY + chunkH) * scale));
              const pxW = pxMaxX - pxMinX;
              const pxH = pxMaxY - pxMinY;

              if (pxW > 0 && pxH > 0 && chunk.strokeCtx) {
                  chunk.strokeCtx.save();
                  chunk.strokeCtx.setTransform(1, 0, 0, 1, 0, 0);
                  chunk.strokeCtx.clearRect(pxMinX, pxMinY, pxW, pxH);
                  chunk.strokeCtx.restore();
              }
              if (chunk.strokeCanvas) {
                  chunk.strokeCanvas.style.opacity = '0';
              }
              chunk.gpuStrokeActive = false;
              chunk.gpuStrokeDirty = false;
              if (this.gpuRenderer) {
                  this.gpuRenderer.markChunkStrokeDirty(chunk, false);
              }
          }
      });
  }

  if (this.brush.type !== TOOLS.LIQUIFY) {
      this.liquifyChunkData = null;
      wasmCore.liquifyEndAllSessions();
  }

  // Store the dirty chunks as a history state
  if (this.currentStrokeDirtyChunks.size > 0) {
      const historyAction = {
          type: 'stroke',
          chunks: this.currentStrokeDirtyChunks,
          zoom: this.zoom,
          pan: { ...this.pan }
      };
      if (this.brush.type === TOOLS.SUMI && !drySettings.enabled && this.gpuRenderer?.sumiSolver?.attachHistoryAction) {
          this.gpuRenderer.sumiSolver.attachHistoryAction(this, historyAction);
      } else if (this.brush.type === TOOLS.LIQUIFY && this.gpuRenderer?.liquifySolver?.attachHistoryAction) {
          this.gpuRenderer.liquifySolver.attachHistoryAction(this, historyAction);
      } else if (this.brush.type === TOOLS.SMUDGE && this.gpuRenderer?.sumiSolver?.attachSmudgeHistoryAction) {
          this.gpuRenderer.sumiSolver.attachSmudgeHistoryAction(this, historyAction);
      } else if (this.brush.type === TOOLS.FLUID && this.gpuRenderer?.oilSolver?.attachHistoryAction) {
          this.gpuRenderer.oilSolver.attachHistoryAction(this, historyAction);
      }
      this._pushHistory(historyAction);
  } else if (this.brush.type === TOOLS.SMUDGE && this.gpuRenderer?.sumiSolver?.hasPendingSmudgeHistory?.()) {
      const historyAction = {
          type: 'stroke',
          chunks: new Map(),
          zoom: this.zoom,
          pan: { ...this.pan }
      };
      this.gpuRenderer.sumiSolver.attachSmudgeHistoryAction(this, historyAction);
      this._pushHistory(historyAction);
  } else if (this.brush.type === TOOLS.FLUID && this.gpuRenderer?.oilSolver?.hasPendingOilHistory?.()) {
      const historyAction = {
          type: 'stroke',
          chunks: new Map(),
          zoom: this.zoom,
          pan: { ...this.pan }
      };
      this.gpuRenderer.oilSolver.attachHistoryAction(this, historyAction);
      this._pushHistory(historyAction);
  }
  
  if (this.brush.type === TOOLS.REF_MOVE) {
      this.refsDirty = true;
  }
  
  if (this.brush.type === TOOLS.LIQUIFY) {
      this.clearAllOffscreenCanvases();
  }
  
  if (this._transformStateBeforeDrag && wasDrawing) {
      const currentState = this.captureFloatingSelectionState ? this.captureFloatingSelectionState() : null;
      if (currentState && JSON.stringify(this._transformStateBeforeDrag) !== JSON.stringify(currentState)) {
          if (!this.transformHistory) this.transformHistory = [];
          this.transformHistory.push({
              before: this._transformStateBeforeDrag,
              after: currentState
          });
          this.transformRedoHistory = [];
      }
  }
  this._transformStateBeforeDrag = null;
  this._gizmoDrag = null;

  this._fluidBristles = null;
  this.lassoPath = null;
  this.lassoStrokeMode = null;
  this.strokePoints = [];

  if (this.perfMonitor) {
      if (_pmEnd0) {
          this.perfMonitor.recordWork(performance.now() - _pmEnd0, this.perfMonitor.currentPhase || 'stroke_end');
      }
      const sumi = this.gpuRenderer?.sumiSolver;
      const keepSimPhase = (
          this.brush.type === TOOLS.SUMI &&
          !drySettings.enabled &&
          sumi &&
          sumi.active &&
          (
              (sumi.simActiveFrames > 0 && (sumi._activeWetCount > 0 || (sumi.activeTiles && sumi.activeTiles.size > 0))) ||
              (typeof sumi.hasPendingSyncs === 'function' && sumi.hasPendingSyncs())
          )
      );
      this.perfMonitor.markStrokeEnd();
      if (keepSimPhase) {
          this.perfMonitor.markPhase('sumi_sim', { tool: 'sumi' });
      }
  }
  
  if (typeof this._postStrokeLightweightCleanup === 'function') {
      this._postStrokeLightweightCleanup();
  }
}

export function _cancelStroke() {
  if (typeof this._clearActiveMoveQueue === 'function') {
      this._clearActiveMoveQueue();
  }
  this.lazyMouse?.cancelStroke?.();
  this.app?.tipScriptEngine?.onStrokeEnd?.();
  cancelWireframeStroke(this);
  cancelSmudgeStroke(this);
  cancelFluidAfterEffect(this);
  cancelOilPaintStroke(this);
  clearAirParticles(this);
  cancelSumiStroke(this);
  cancelDryBrushStroke(this);
  cancelEraserStroke(this);
  cancelMainBrushStroke(this);

  cancelLiquifyStroke(this);
  this.liquifyChunkData = null;

  if (this._isMovingSelection || this.brush.type === TOOLS.LASSO) {
      if (this._selectionBeforeStroke) {
          this.activeSelectionPath = this._selectionBeforeStroke;
      } else if (this.brush.type === TOOLS.LASSO) {
          this.activeSelectionPath = null;
      }
      bumpSelectionVersion(this);
      this._isMovingSelection = false;
      this._selectionBeforeStroke = null;
      this.lassoPath = null;
      this.lassoStrokeMode = null;
      this._shapeStartWorld = null;
      this._moveSelectionStartWorld = null;
      this._moveSelectionPrevWorld = null;
      this._lassoTapWorld = null;
      this._lassoImmediateSubtool = null;
  }

  if (this._transformStateBeforeDrag && this.floatingSelection && this.restoreFloatingSelectionState) {
      this.restoreFloatingSelectionState(this._transformStateBeforeDrag);
  }
  if (this._stencilGizmoDrag) {
      this.stencilManager?.endGizmoDrag?.(true);
      this._stencilGizmoDrag = false;
  }

  this._transformStateBeforeDrag = null;
  this._gizmoDrag = null;

  if (this.currentStrokeDirtyChunks && this.currentStrokeDirtyChunks.size > 0) {
      const cancelFromSumi = this.brush.type === TOOLS.SUMI && !drySettings.enabled;
      const cancelFromOil = this.brush.type === TOOLS.FLUID && Boolean(this.activeOilBrush || (oilSettings.mode && oilSettings.mode !== 'fluid'));
      this.currentStrokeDirtyChunks.forEach((data, id) => {
          const chunk = this.chunks.get(id);
          if (chunk) {
              if ((data.canvas || data.wasEmpty || data.isPatchList) && chunk.ctxs && chunk.ctxs[data.layer]) {
                  if (typeof this.flushPendingGpuCommitsForChunk === 'function') {
                      this.flushPendingGpuCommitsForChunk(chunk.cx, chunk.cy, data.layer);
                  }
                  restoreBackupToLayer(this, chunk, id, data, { fromSumi: cancelFromSumi, fromOil: cancelFromOil });
                  if (this.gpuRenderer) {
                      this.gpuRenderer.markChunkLayerDirty(chunk, data.layer);
                  }
              }
              if (chunk.strokeCtx) {
                  chunk.strokeCtx.clearRect(0, 0, chunk.width, chunk.height);
              }
              if (chunk.strokeCanvas) {
                  chunk.strokeCanvas.style.opacity = '0';
              }
              if (this.gpuRenderer) {
                  this.gpuRenderer.markChunkStrokeDirty(chunk, false);
              }
          }
          if (typeof data._cancelSync === 'function') {
              data._cancelSync();
          }
          if (data.isPatchList && data.patches) {
              data.patches.forEach((p) => {
                  if (p) {
                      if (typeof p._cancelSync === 'function') p._cancelSync();
                      if (p.canvas) {
                          releaseBackupCanvas(this, p);
                          p.canvas = null;
                          p.ctx = null;
                      }
                  }
              });
              data.patches.clear();
          }
          if (data.canvas) {
              releaseBackupCanvas(this, data);
              data.canvas = null;
              data.ctx = null;
          }
      });
      this.currentStrokeDirtyChunks = new Map();
  }

  if (this.clearAllOffscreenCanvases) {
      this.clearAllOffscreenCanvases();
  }

  const wasDrawing = this.isDrawing;
  this.isDrawing = false;
  if (this._syncSelectionAnim) this._syncSelectionAnim();
  this._activeStrokePointerId = null;
  this._activeStrokePointerType = null;
  this.isMouseDown = false;
  this.isPanning = false;
  this.isZooming = false;
  this._fluidBristles = null;
  this.activeFluidBrush = null;
  this.lastPos = null;
  this.strokePoints = [];
  this.shiftOrigin = null;
  this.shiftLockAxis = null;

  if (wasDrawing && this.onDrawEnd) {
      this.onDrawEnd();
  }

  if (this.brushCursor) this.brushCursor.style.display = 'none';
  if (this.brushCrosshair) this.brushCrosshair.style.display = 'none';
  this._status('READY');
  this._updateCursor();
  this.refresh();
  if (this.perfMonitor) this.perfMonitor.markPhase('idle');
}

export function _paintCurveOnChunks(
  p0,
  p1,
  p2,
  size1,
  size2,
  opac1,
  opac2,
  color1,
  color2 = color1,
  ctrlSize = null,
  ctrlOpac = null,
  ctrlColor = null
) {
  const dist = Math.hypot(p1.x - p0.x, p1.y - p0.y) + Math.hypot(p2.x - p1.x, p2.y - p1.y);
  const steps = dist < 4 ? 1 : Math.min(24, Math.max(2, Math.ceil(dist / 4)));
  const useQuadScalar = (ctrlSize !== null && ctrlOpac !== null);
  const rgb0 = _parseRgb255(color1);
  const rgb2 = _parseRgb255(color2);
  const rgbC = ctrlColor ? _parseRgb255(ctrlColor) : null;

  const evalSize = (t) => {
    if (!useQuadScalar) return size1 + (size2 - size1) * t;
    const ti = 1 - t;
    return ti * ti * size1 + 2 * ti * t * ctrlSize + t * t * size2;
  };
  const evalOpac = (t) => {
    if (!useQuadScalar) return opac1 + (opac2 - opac1) * t;
    const ti = 1 - t;
    return ti * ti * opac1 + 2 * ti * t * ctrlOpac + t * t * opac2;
  };
  const evalColor = (t) => {
    if (!rgbC) return _lerpHexColor(color1, color2, t, rgb0, rgb2);
    if (t <= 0.0005) return color1;
    if (t >= 0.9995) return color2;
    const ti = 1 - t;
    const w0 = ti * ti;
    const w1 = 2 * ti * t;
    const w2 = t * t;
    const r = Math.round(w0 * rgb0[0] + w1 * rgbC[0] + w2 * rgb2[0]) & 255;
    const g = Math.round(w0 * rgb0[1] + w1 * rgbC[1] + w2 * rgb2[1]) & 255;
    const b = Math.round(w0 * rgb0[2] + w1 * rgbC[2] + w2 * rgb2[2]) & 255;
    return `#${((1 << 24) | (r << 16) | (g << 8) | b).toString(16).slice(1)}`;
  };

  const batchEraser = (this.brush.type === TOOLS.ERASER && this.useGpuEraser);
  const batchMainBrush = (this.brush.type === TOOLS.BRUSH && this.useGpuMainBrush);
  if (batchEraser) {
      beginEraserBatch(this);
  }
  if (batchMainBrush) {
      beginMainBrushBatch(this);
  }

  try {
      let prev = p0;
      let prevSize = size1;
      let prevOpac = opac1;
      let prevColor = color1;
      for (let i = 1; i <= steps; i++) {
          const t = i / steps;
          const tInv = 1 - t;
          const next = (i === steps) ? p2 : {
              x: tInv * tInv * p0.x + 2 * tInv * t * p1.x + t * t * p2.x,
              y: tInv * tInv * p0.y + 2 * tInv * t * p1.y + t * t * p2.y
          };
          const nextSize = (i === steps) ? size2 : evalSize(t);
          const nextOpac = (i === steps) ? opac2 : evalOpac(t);
          const nextColor = (i === steps) ? color2 : evalColor(t);
          this._paintOnChunks(prev, next, prevSize, prevOpac, prevColor, nextSize, nextOpac, nextColor);
          prev = next;
          prevSize = nextSize;
          prevOpac = nextOpac;
          prevColor = nextColor;
      }
  } finally {
      if (batchEraser) {
          flushEraserBatch(this);
      }
      if (batchMainBrush) {
          flushMainBrushBatch(this);
      }
  }
}

export function _paintWireframeIncrementally(j) {
  return paintWireframeIncrementally(this, j);
}

export function _paintOnChunks(from, to, size, opacity, color, endSize = size, endOpacity = opacity, endColor = color) {
  if (this.activeLayer === 0) return;
  
  // 1. Prepare Brush Params
  const isSmudge = this.brush.type === TOOLS.SMUDGE;
  const isWire = this.brush.type === TOOLS.WIREFRAME;
  const isEraser = this.brush.type === TOOLS.ERASER;
  const isGpuBrush = (!isSmudge && !isWire && ((this.brush.type === TOOLS.BRUSH && this.useGpuMainBrush) || (isEraser && this.useGpuEraser)));
  const bSize = Math.max(0.5, size);
  const bEndSize = Math.max(0.5, endSize);
  const avgSize = (bSize + bEndSize) * 0.5;
  const spacingRatio = this.brush.spacing !== undefined ? this.brush.spacing : 0.05;
  const minStepPx = isSmudge ? 1.0 : (isGpuBrush ? 0.5 : 1.5);
  let spacing = isSmudge
    ? Math.max(1.0, avgSize * Math.max(0.05, spacingRatio))
    : Math.max(minStepPx, avgSize * spacingRatio);
  if (!Number.isFinite(spacing) || spacing < 0.25) spacing = minStepPx;

  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const dist = Math.sqrt(dx * dx + dy * dy);
  const tipScript = this.app?.tipScriptEngine;
  const tsActive = Boolean(tipScript && tipScript.isActive());
  const baseFlow = (this.brush.flow !== undefined) ? this.brush.flow : 0.5;
  const flow = tsActive ? Math.max(0.01, Math.min(1.0, baseFlow * tipScript.runtime.flowMult)) : baseFlow;
  
  const tip = this.brush.tip;
  const airbrush = this.brush.airbrush || 0;
  const oil = this.brush.oiliness || 0;
  const height = this.brush.paintHeight || 0;

  // 2. Generate Stamp Positions
  let currentSpacing = spacing;
  if (!isSmudge && !isWire && airbrush > 0) {
      const airSpacing = Math.max(2.0, avgSize * (spacingRatio + airbrush * 0.15));
      if (airSpacing > currentSpacing) {
          currentSpacing = airSpacing;
      }
  }

  let p = this.spacingAccumulator;
  if (!Number.isFinite(p) || p < 0) p = 0;

  // Guard against extreme synthetic pointer teleports freezing the thread with thousands of tiny stamps
  const maxSegStamps = 384;
  if (dist > 0 && currentSpacing > 0 && ((dist - p) / currentSpacing) > maxSegStamps) {
      currentSpacing = (dist - p) / maxSegStamps;
  }

  const stamps = [];
  const jPos = this.brush.jitterPos || 0;
  const jSize = this.brush.jitterSize || 0;
  const jAngle = this.brush.jitterAngle || 0;
  const jHue = this.brush.jitterHue || 0;
  const sameColor = (!endColor || color === endColor);
  const rgbStart = sameColor ? null : _parseRgb255(color);
  const rgbEnd = sameColor ? null : _parseRgb255(endColor);

  while (p <= dist) {
      const t = dist === 0 ? 0 : Math.min(1, Math.max(0, p / dist));
      const baseSize = bSize + (bEndSize - bSize) * t;
      const baseOpacity = opacity + (endOpacity - opacity) * t;
      const baseColor = sameColor ? color : _lerpHexColor(color, endColor, t, rgbStart, rgbEnd);

      let sx = from.x + dx * t;
      let sy = from.y + dy * t;
      
      // Position Jitter
      if (jPos > 0) {
          const range = baseSize * jPos * 2;
          sx += (Math.random() - 0.5) * range;
          sy += (Math.random() - 0.5) * range;
      }

      const stamp = { x: sx, y: sy, opacity: baseOpacity };

      // Size Jitter
      if (jSize > 0) {
          if (isSmudge && spacingRatio <= 0.12) {
              const period = Math.max(6, baseSize * 0.35);
              this._smudgeJitterDist = (this._smudgeJitterDist || 0) + currentSpacing;
              if (!this._smudgeJitterTargetDist || this._smudgeJitterDist >= this._smudgeJitterTargetDist) {
                  this._smudgeJitterDist = 0;
                  this._smudgeJitterTargetDist = period * (0.6 + Math.random() * 0.8);
                  this._smudgeJitterPrev = this._smudgeJitterNext ?? 1.0;
                  const minScale = Math.max(0.15, 1 - jSize * 0.85);
                  const maxScale = 1 + jSize * 0.55;
                  this._smudgeJitterNext = minScale + Math.random() * (maxScale - minScale);
              }
              const kt = Math.min(1, this._smudgeJitterDist / Math.max(1, this._smudgeJitterTargetDist));
              const smoothKt = kt * kt * (3 - 2 * kt);
              const waveScale = (this._smudgeJitterPrev ?? 1.0) + ((this._smudgeJitterNext ?? 1.0) - (this._smudgeJitterPrev ?? 1.0)) * smoothKt;
              stamp.size = Math.max(1, baseSize * waveScale);
          } else {
              stamp.size = Math.max(1, baseSize * (1 + (Math.random() - 0.5) * jSize));
          }
      } else {
          stamp.size = baseSize;
      }

      // Angle Jitter
      if (jAngle > 0) {
          stamp.angle = (this.rotation || 0) + (Math.random() - 0.5) * jAngle * 2;
      } else {
          stamp.angle = this.rotation || 0;
      }

      // Hue Jitter
      if (jHue > 0) {
          this._hueJitterStampCount = (this._hueJitterStampCount || 0) + 1;
          if (!this._currentHueJitterColor || this._hueJitterStampCount % 4 === 0 || this._lastHueJitterBaseColor !== baseColor) {
              this._lastHueJitterBaseColor = baseColor;
              this._currentHueJitterColor = this._shiftColor(baseColor, (Math.random() - 0.5) * jHue * 360, 0);
          }
          stamp.color = this._currentHueJitterColor;
      } else {
          stamp.color = baseColor;
      }

      if (tsActive) {
          tipScript.applyStampModifiers(stamp);
      }

      const pad = (stamp.size / 2) + 15;
      this.strokeMinX = Math.min(this.strokeMinX, stamp.x - pad);
      this.strokeMaxX = Math.max(this.strokeMaxX, stamp.x + pad);
      this.strokeMinY = Math.min(this.strokeMinY, stamp.y - pad);
      this.strokeMaxY = Math.max(this.strokeMaxY, stamp.y + pad);

      stamps.push(stamp);
      p += currentSpacing;
  }
  this.spacingAccumulator = p - dist;
  if (!Number.isFinite(this.spacingAccumulator)) this.spacingAccumulator = 0;

  if (stamps.length === 0) return;

  if (isEraser) {
      const layerSet = this.layerSettings[this.activeLayer];
      if (layerSet && layerSet.alphaLock) return;
      if (this.useGpuEraser) {
          if (this.perfMonitor) {
              this.perfMonitor.markPhase('chunk_paint', {
                  tool: this.brush.type,
                  stamps: stamps.length,
                  chunks: 1,
                  gpu: true
              });
          }
          if (paintEraserOnChunks(this, stamps, flow)) {
              return;
          }
      }
  }

  if (this.brush.type === TOOLS.BRUSH && this.useGpuMainBrush) {
      if (this.perfMonitor) {
          this.perfMonitor.markPhase('chunk_paint', {
              tool: this.brush.type,
              stamps: stamps.length,
              chunks: 1,
              gpu: true
          });
      }
      if (paintMainBrushOnChunks(this, stamps, flow, dist)) {
          return;
      }
  }

  // 3. Cache and Smudge Prep
  if (tip && !isSmudge) {
      const sharpen = this.brush.brushSharpen || 0;
      const cacheSize = this._getCacheSize(bSize);
      const tipVer = this.brush.tip._tipVersion || 0;
      const cacheKey = `${airbrush}_${cacheSize}_${sharpen}_${tipVer}`;
      if (!this._tipColorCache || this._tipColorCache.key !== cacheKey || this._tipColorCache.color !== color || this._tipColorCache.srcTip !== this.brush.tip) {
          this._updateTipCache(cacheSize, airbrush, color);
      }
      if (oil > 0.005 || height > 0.005) {
          const reliefBlur = Math.max(0.2, (height * 0.1 + oil * 0.02)) * 4 * (1 - airbrush * 0.4);
          this._ensureReliefCache(cacheSize, reliefBlur);
      }
  }

  if (isSmudge && !this.smudgeCanvas) {
      this.smudgeCanvas = document.createElement('canvas');
      this.smudgeCanvas.width = 128; 
      this.smudgeCanvas.height = 128;
      this.smudgeCtx = this.smudgeCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
      this.smudgeDirty = false;
  }

  // 4. Find Affected Chunks
  const isMasked = !isSmudge && hasActivePaintMask(this);
  const selBounds = isMasked ? getActivePaintMaskBounds(this) : null;
  if (isMasked && selBounds && selBounds.empty) return;

  const affectedChunks = new Map();
  const staticHalfW = this.isStatic ? this.staticWidth * 0.5 : 0;
  const staticHalfH = this.isStatic ? this.staticHeight * 0.5 : 0;

  for (const s of stamps) {
      const sR = s.size / 2;
      const chunkReachR = (isSmudge || (s.angle || 0) !== 0) ? (sR * 1.45 + 2) : sR;
      if (this.isStatic) {
          const boundR = sR * 1.45 + 2;
          if ((s.x + boundR) < -staticHalfW || (s.x - boundR) > staticHalfW ||
              (s.y + boundR) < -staticHalfH || (s.y - boundR) > staticHalfH) {
              continue;
          }
      }
      if (selBounds) {
          const reach = ((s.angle || 0) !== 0 ? sR * 1.45 : sR) + 4;
          if ((s.x + reach) <= selBounds.minX || (s.x - reach) >= selBounds.maxX ||
              (s.y + reach) <= selBounds.minY || (s.y - reach) >= selBounds.maxY) {
              continue;
          }
      }
      const sCX = this.isStatic ? 0 : Math.floor((s.x - chunkReachR) / this.chunkSize);
      const eCX = this.isStatic ? 0 : Math.floor((s.x + chunkReachR) / this.chunkSize);
      const sCY = this.isStatic ? 0 : Math.floor((s.y - chunkReachR) / this.chunkSize);
      const eCY = this.isStatic ? 0 : Math.floor((s.y + chunkReachR) / this.chunkSize);

      for (let cx = sCX; cx <= eCX; cx++) {
          for (let cy = sCY; cy <= eCY; cy++) {
              const id = `${cx},${cy}`;
              let group = affectedChunks.get(id);
              if (!group) {
                  group = { cx, cy, stamps: [] };
                  affectedChunks.set(id, group);
              }
              group.stamps.push(s);
          }
      }
  }

  // 5. Draw
  const opacityBase = (isEraser || isSmudge) ? (opacity * flow * this.brush.opacity) : (opacity * flow);

  if (isSmudge) {
      const brushOpac = (this.brush.opacity !== undefined) ? this.brush.opacity : 1.0;
      const brushFlow = (this.brush.flow !== undefined) ? this.brush.flow : 1.0;
      paintSmudgeOnChunks(this, stamps, affectedChunks, brushFlow, opacity * brushOpac, tip);
      return;
  }

  if (affectedChunks.size === 0) return;

  if (isEraser) {
      const layerSet = this.layerSettings[this.activeLayer];
      if (layerSet && layerSet.alphaLock) return;
  }

  if (this.perfMonitor) {
      this.perfMonitor.markPhase('chunk_paint', {
          tool: this.brush.type,
          stamps: stamps.length,
          chunks: affectedChunks.size,
          hasRelief: ((oil > 0.005 || height > 0.005) && dist < 500)
      });
  }

  const scale = this.isStatic ? this.dpiScale : 1;
  const strokeGain = Math.max(0.0, Math.min(1.0, opacity * flow));
  const useNonStackingMask = isEraser || (
      this.brush.type === TOOLS.BRUSH &&
      !isWire &&
      !this.textureModeEnabled &&
      !(oil > 0.005 || height > 0.005) &&
      strokeGain < 0.995
  );

  affectedChunks.forEach((group, id) => {
      const chunk = this._getChunk(group.cx, group.cy);
      if (!chunk) return;

      const lx = this.isStatic ? -this.staticWidth / 2 : group.cx * this.chunkSize;
      const ly = this.isStatic ? -this.staticHeight / 2 : group.cy * this.chunkSize;

      let bMinX = Infinity, bMinY = Infinity, bMaxX = -Infinity, bMaxY = -Infinity;
      for (const s of group.stamps) {
          const px = Math.round(s.x - lx);
          const py = Math.round(s.y - ly);
          const curSize = Math.round(s.size);
          if (curSize < 1) continue;
          const curR = curSize * 0.5;
          const reach = ((s.angle || 0) !== 0 ? curR * 1.45 : curR) + 4;
          if (px - reach < bMinX) bMinX = px - reach;
          if (py - reach < bMinY) bMinY = py - reach;
          if (px + reach > bMaxX) bMaxX = px + reach;
          if (py + reach > bMaxY) bMaxY = py + reach;
      }

      const px0 = Math.max(0, Math.floor(bMinX * scale));
      const py0 = Math.max(0, Math.floor(bMinY * scale));
      const px1 = Math.min(Math.round(chunk.width * scale), Math.ceil(bMaxX * scale));
      const py1 = Math.min(Math.round(chunk.height * scale), Math.ceil(bMaxY * scale));
      const pw = px1 - px0;
      const ph = py1 - py0;
      if (pw <= 0 || ph <= 0) return;

      if (hasActivePaintMask(this)) {
          const wx0 = lx + px0 / scale;
          const wy0 = ly + py0 / scale;
          const wx1 = lx + px1 / scale;
          const wy1 = ly + py1 / scale;
          if (!doesBoxIntersectSelection(this, wx0, wy0, wx1, wy1, 1)) {
              return;
          }
      }

      if (this.isDrawing || this._isEndingStroke) {
          backupChunkRect(this, chunk, id, { x: px0, y: py0, w: pw, h: ph }, {
              layer: this.activeLayer,
              willReadFrequently: (this.brush.type === TOOLS.LIQUIFY)
          });
      }

      if (useNonStackingMask) {
          this._ensureStrokeCanvas(chunk);
          if (!chunk.strokeCanvas || !chunk.strokeCtx) return;

          if (!this._stampScratchCanvas) {
              this._stampScratchCanvas = document.createElement('canvas');
              this._stampScratchCanvas.width = Math.max(256, pw);
              this._stampScratchCanvas.height = Math.max(256, ph);
              this._stampScratchCtx = this._stampScratchCanvas.getContext('2d', { alpha: true, willReadFrequently: true });
          } else if (this._stampScratchCanvas.width < pw || this._stampScratchCanvas.height < ph) {
              this._stampScratchCanvas.width = Math.max(this._stampScratchCanvas.width, pw);
              this._stampScratchCanvas.height = Math.max(this._stampScratchCanvas.height, ph);
              if (!this._stampScratchCtx) {
                  this._stampScratchCtx = this._stampScratchCanvas.getContext('2d', { alpha: true, willReadFrequently: true });
              }
          }
          const scCtx = this._stampScratchCtx;

          if (isEraser) {
              chunk.gpuStrokeActive = false;
              chunk.gpuStrokeDirty = false;
              chunk.strokeCanvas.style.opacity = '0';
          } else {
              chunk.strokeCanvas.style.opacity = this.brush.opacity;
          }

          scCtx.save();
          scCtx.setTransform(1, 0, 0, 1, 0, 0);
          scCtx.clearRect(0, 0, pw, ph);
          scCtx.beginPath();
          scCtx.rect(0, 0, pw, ph);
          scCtx.clip();
          scCtx.setTransform(scale, 0, 0, scale, -px0, -py0);
          scCtx.globalAlpha = 1.0;
          scCtx.globalCompositeOperation = 'source-over';

          for (const s of group.stamps) {
              const px = Math.round(s.x - lx);
              const py = Math.round(s.y - ly);
              const curSize = Math.round(s.size);
              if (curSize < 1) continue;
              const curR = curSize * 0.5;
              const stampColor = isEraser ? '#000000' : (s.color || color || '#000000');

              if (s.angle === 0 && !tip) {
                  scCtx.fillStyle = stampColor;
                  scCtx.fillRect(px - curR, py - curR / 2, curSize, curSize / 2);
              } else {
                  scCtx.save();
                  scCtx.translate(px, py);
                  if (s.angle !== 0) scCtx.rotate(s.angle);
                  if (tip) {
                      const useTip = (this._tipColorCache && this._tipColorCache.canvas) ? this._tipColorCache.canvas : null;
                      if (!useTip) {
                          scCtx.fillStyle = stampColor;
                          scCtx.beginPath();
                          scCtx.arc(0, 0, curR, 0, Math.PI * 2);
                          scCtx.fill();
                      } else if (!isEraser && jHue > 0) {
                          if (!this.scratchCanvas) {
                              this.scratchCanvas = document.createElement('canvas');
                              this.scratchCtx = this.scratchCanvas.getContext('2d', { alpha: true });
                          }
                          if (this.scratchCanvas.width < curSize || this.scratchCanvas.height < curSize) {
                              this.scratchCanvas.width = Math.max(this.scratchCanvas.width, curSize);
                              this.scratchCanvas.height = Math.max(this.scratchCanvas.height, curSize);
                          }
                          this.scratchCtx.globalCompositeOperation = 'source-over';
                          this.scratchCtx.clearRect(0, 0, curSize, curSize);
                          this.scratchCtx.drawImage(useTip, 0, 0, curSize, curSize);
                          this.scratchCtx.globalCompositeOperation = 'source-in';
                          this.scratchCtx.fillStyle = stampColor;
                          this.scratchCtx.fillRect(0, 0, curSize, curSize);
                          scCtx.drawImage(this.scratchCanvas, 0, 0, curSize, curSize, -curR, -curR, curSize, curSize);
                      } else {
                          scCtx.drawImage(useTip, -curR, -curR, curSize, curSize);
                      }
                  } else {
                      scCtx.fillStyle = stampColor;
                      scCtx.fillRect(-curR, -curR / 2, curSize, curSize / 2);
                  }
                  scCtx.restore();
              }
          }
          scCtx.restore();

          if (hasActivePaintMask(this)) {
              const anyInside = applySelectionMaskToCtx(
                  this,
                  scCtx,
                  lx + px0 / scale,
                  ly + py0 / scale,
                  0,
                  0,
                  pw,
                  ph,
                  scale,
                  'destination-in'
              );
              if (!anyInside) return;
              chunk._strokePreMasked = true;
          }

          // Merge without coin stacking onto chunk.strokeCtx in native pixel space
          const sCtx = chunk.strokeCtx;
          const srcData = scCtx.getImageData(0, 0, pw, ph).data;
          const dstImg = sCtx.getImageData(px0, py0, pw, ph);
          const dstData = dstImg.data;
          const len = pw * ph * 4;

          for (let i = 0; i < len; i += 4) {
              const sa = srcData[i + 3];
              if (sa === 0) continue;
              const targetA = (sa * strokeGain + 0.5) | 0;
              if (targetA <= 0) continue;
              const oldA = dstData[i + 3];
              if (targetA > oldA) {
                  if (oldA === 0 || isEraser) {
                      dstData[i] = srcData[i];
                      dstData[i + 1] = srcData[i + 1];
                      dstData[i + 2] = srcData[i + 2];
                      dstData[i + 3] = targetA;
                  } else {
                      const w = (targetA - oldA) / targetA;
                      dstData[i] = (dstData[i] + (srcData[i] - dstData[i]) * w + 0.5) | 0;
                      dstData[i + 1] = (dstData[i + 1] + (srcData[i + 1] - dstData[i + 1]) * w + 0.5) | 0;
                      dstData[i + 2] = (dstData[i + 2] + (srcData[i + 2] - dstData[i + 2]) * w + 0.5) | 0;
                      dstData[i + 3] = targetA;
                  }
              }
          }
          sCtx.putImageData(dstImg, px0, py0);

          if (isEraser) {
              const layerCtx = chunk.ctxs[this.activeLayer];
              const backup = this.currentStrokeDirtyChunks ? this.currentStrokeDirtyChunks.get(id) : null;
              layerCtx.save();
              layerCtx.setTransform(1, 0, 0, 1, 0, 0);
              layerCtx.beginPath();
              layerCtx.rect(px0, py0, pw, ph);
              layerCtx.clip();
              if (backup && !backup.wasEmpty) {
                  layerCtx.clearRect(px0, py0, pw, ph);
                  layerCtx.globalCompositeOperation = 'source-over';
                  layerCtx.globalAlpha = 1.0;
                  drawBackupRegionToCtx(backup, layerCtx, px0, py0, pw, ph);
                  layerCtx.globalCompositeOperation = 'destination-out';
                  layerCtx.globalAlpha = this.brush.opacity ?? 1.0;
                  layerCtx.drawImage(chunk.strokeCanvas, px0, py0, pw, ph, px0, py0, pw, ph);
              } else if (!backup) {
                  layerCtx.globalCompositeOperation = 'destination-out';
                  layerCtx.globalAlpha = this.brush.opacity ?? 1.0;
                  layerCtx.drawImage(chunk.strokeCanvas, px0, py0, pw, ph, px0, py0, pw, ph);
              }
              layerCtx.restore();
              if (this.gpuRenderer) {
                  this.gpuRenderer.markChunkLayerDirty(chunk, this.activeLayer, { x: px0, y: py0, w: pw, h: ph });
              }
          } else if (this.gpuRenderer) {
              this.gpuRenderer.markChunkStrokeDirty(chunk, true, { x: px0, y: py0, w: pw, h: ph });
          }
          return;
      }

      if (!isEraser) {
          this._ensureStrokeCanvas(chunk);
          chunk.strokeCanvas.style.opacity = this.brush.opacity;
      }
      const useScratchBatchMask = !isEraser && hasActivePaintMask(this);
      let ctx = isEraser ? chunk.ctxs[this.activeLayer] : chunk.strokeCtx;
      if (useScratchBatchMask) {
          if (!this._stampScratchCanvas) {
              this._stampScratchCanvas = document.createElement('canvas');
              this._stampScratchCanvas.width = Math.max(256, pw);
              this._stampScratchCanvas.height = Math.max(256, ph);
              this._stampScratchCtx = this._stampScratchCanvas.getContext('2d', { alpha: true, willReadFrequently: true });
          } else if (this._stampScratchCanvas.width < pw || this._stampScratchCanvas.height < ph) {
              this._stampScratchCanvas.width = Math.max(this._stampScratchCanvas.width, pw);
              this._stampScratchCanvas.height = Math.max(this._stampScratchCanvas.height, ph);
              if (!this._stampScratchCtx) {
                  this._stampScratchCtx = this._stampScratchCanvas.getContext('2d', { alpha: true, willReadFrequently: true });
              }
          }
          ctx = this._stampScratchCtx;
          ctx.save();
          ctx.setTransform(1, 0, 0, 1, 0, 0);
          ctx.clearRect(0, 0, pw, ph);
          ctx.beginPath();
          ctx.rect(0, 0, pw, ph);
          ctx.clip();
          ctx.setTransform(scale, 0, 0, scale, -px0, -py0);
      } else {
          ctx.save();
      }

      ctx.globalAlpha = opacityBase;
      
      if (isEraser) {
          ctx.globalCompositeOperation = 'destination-out';
      } else {
          ctx.globalCompositeOperation = 'source-over';
          ctx.fillStyle = color;
      }

      for (const s of group.stamps) {
          try {
              const px = Math.round(s.x - lx);
              const py = Math.round(s.y - ly);
              const curSize = Math.round(s.size);
              if (curSize < 1) continue;
              const curR = curSize / 2;
              
              if (this.textureModeEnabled && !isEraser && !isSmudge) {
                  ctx.save();
                  ctx.beginPath();
                  ctx.arc(px, py, curR, 0, Math.PI * 2);
                  
                  const texColor = s.color || color || '#000000';
                  const pattern = this._getTexturePattern(this.texturePattern, this.textureDensity, this.textureGridSize, texColor);
                  if (pattern) {
                      const matrix = new DOMMatrix().translate(-lx, -ly).rotate(45);
                      pattern.setTransform(matrix);
                      ctx.fillStyle = pattern;
                      ctx.fill();
                  }
                  ctx.restore();
                  continue;
              }
              
              if (s.angle === 0 && !tip && !isWire) {
                  if (isEraser) {
                      ctx.clearRect(px - curR, py - curR/2, curSize, curSize/2);
                  } else {
                      ctx.fillStyle = s.color || color || '#000000';
                      ctx.fillRect(px - curR, py - curR/2, curSize, curSize/2);
                  }
              } else {
                  ctx.save();
                  try {
                      ctx.translate(px, py);
                      if (s.angle !== 0) ctx.rotate(s.angle);

                      if (isWire) {
                          ctx.beginPath(); ctx.arc(0, 0, curR, 0, Math.PI*2);
                          ctx.strokeStyle = s.color || color || '#000000'; ctx.lineWidth = 1.5; ctx.stroke();
                      } else if (tip) {
                          let useTip = (this._tipColorCache && this._tipColorCache.canvas) ? this._tipColorCache.canvas : null;
                          if (!useTip) {
                              ctx.fillStyle = s.color || color || '#000000';
                              ctx.beginPath();
                              ctx.arc(0, 0, curR, 0, Math.PI * 2);
                              ctx.fill();
                          } else {
                              if ((oil > 0.005 || height > 0.005) && !isEraser) {
                                  if (jHue > 0) {
                                      if (!this.scratchCanvas) {
                                          this.scratchCanvas = document.createElement('canvas');
                                          this.scratchCtx = this.scratchCanvas.getContext('2d', { alpha: true });
                                      }
                                      if (this.scratchCanvas.width < curSize || this.scratchCanvas.height < curSize) {
                                          this.scratchCanvas.width = Math.max(this.scratchCanvas.width, curSize);
                                          this.scratchCanvas.height = Math.max(this.scratchCanvas.height, curSize);
                                      }
                                      this.scratchCtx.globalCompositeOperation = 'source-over'; 
                                      this.scratchCtx.clearRect(0, 0, curSize, curSize);
                                      this.scratchCtx.drawImage(useTip, 0, 0, curSize, curSize);
                                      this.scratchCtx.globalCompositeOperation = 'source-in';
                                      this.scratchCtx.fillStyle = s.color || color || '#000000';
                                      this.scratchCtx.fillRect(0, 0, curSize, curSize);
                                      ctx.drawImage(this.scratchCanvas, 0, 0, curSize, curSize, -curR, -curR, curSize, curSize);
                                  } else {
                                      ctx.drawImage(useTip, -curR, -curR, curSize, curSize);
                                  }

                                  const origAlpha = ctx.globalAlpha;
                                  const origGCO = ctx.globalCompositeOperation;

                                  if (height > 0.005 && this._reliefCache) {
                                      ctx.globalCompositeOperation = 'multiply';
                                      ctx.globalAlpha = origAlpha * height * 0.22;
                                      ctx.drawImage(this._reliefCache.shadow, -curR, -curR, curSize, curSize);
                                  }

                                  const baseHighlightOpacity = height * 0.15;
                                  const oilOpacity = oil * 0.35;
                                  if (baseHighlightOpacity > 0.005 && this._reliefCache) {
                                      ctx.globalCompositeOperation = 'screen';
                                      ctx.globalAlpha = origAlpha * Math.min(1.0, baseHighlightOpacity);
                                      ctx.drawImage(this._reliefCache.highlight, -curR, -curR, curSize, curSize);
                                  }

                                  if (oilOpacity > 0.005 && this._reliefCache) {
                                      ctx.globalCompositeOperation = 'screen';
                                      ctx.globalAlpha = origAlpha * Math.min(0.95, oilOpacity * 1.25);
                                      ctx.drawImage(this._reliefCache.highlight, -curR, -curR, curSize, curSize);
                                  }

                                  ctx.globalAlpha = origAlpha;
                                  ctx.globalCompositeOperation = origGCO;
                              } else {
                                  if (jHue > 0) {
                                      if (!this.scratchCanvas) {
                                          this.scratchCanvas = document.createElement('canvas');
                                          this.scratchCtx = this.scratchCanvas.getContext('2d', { alpha: true });
                                      }
                                      if (this.scratchCanvas.width < curSize || this.scratchCanvas.height < curSize) {
                                          this.scratchCanvas.width = Math.max(this.scratchCanvas.width, curSize);
                                          this.scratchCanvas.height = Math.max(this.scratchCanvas.height, curSize);
                                      }
                                      this.scratchCtx.globalCompositeOperation = 'source-over'; 
                                      this.scratchCtx.clearRect(0, 0, curSize, curSize);
                                      this.scratchCtx.drawImage(useTip, 0, 0, curSize, curSize);
                                      this.scratchCtx.globalCompositeOperation = 'source-in';
                                      this.scratchCtx.fillStyle = s.color || color || '#000000';
                                      this.scratchCtx.fillRect(0, 0, curSize, curSize);
                                      ctx.drawImage(this.scratchCanvas, 0, 0, curSize, curSize, -curR, -curR, curSize, curSize);
                                  } else {
                                      ctx.drawImage(useTip, -curR, -curR, curSize, curSize);
                                  }
                              }
                          }
                      } else {
                          ctx.fillStyle = s.color || color || '#000000';
                          ctx.fillRect(-curR, -curR/2, curSize, curSize/2);
                      }
                  } finally {
                      ctx.restore();
                  }
              }
          } catch (err) {
              console.error("Stamp sub-draw error:", err);
          }
      }
      ctx.restore();
      if (useScratchBatchMask && chunk.strokeCanvas && chunk.strokeCtx) {
          const anyInside = applySelectionMaskToCtx(
              this,
              ctx,
              lx + px0 / scale,
              ly + py0 / scale,
              0,
              0,
              pw,
              ph,
              scale,
              'destination-in'
          );
          if (!anyInside) return;
          const dstStrokeCtx = chunk.strokeCtx;
          dstStrokeCtx.save();
          dstStrokeCtx.setTransform(1, 0, 0, 1, 0, 0);
          dstStrokeCtx.globalAlpha = 1.0;
          dstStrokeCtx.globalCompositeOperation = 'source-over';
          dstStrokeCtx.drawImage(this._stampScratchCanvas, 0, 0, pw, ph, px0, py0, pw, ph);
          dstStrokeCtx.restore();
          chunk._strokePreMasked = true;
      }
      if (this.gpuRenderer) {
          if (isEraser) {
              this.gpuRenderer.markChunkLayerDirty(chunk, this.activeLayer);
          } else {
              this.gpuRenderer.markChunkStrokeDirty(chunk, true, { x: px0, y: py0, w: pw, h: ph });
          }
      }
  });
}
