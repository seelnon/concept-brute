import {
  captureLayerSnapshot,
  restoreBackupToLayer,
  releaseBackupCanvas,
  resolveBackupEntry
} from './backupPool.js';
import { stopSumiSimLoop, updateSumiActiveSolversUI } from '../tools/sumiPaint.js';
import {
  cloneSelectionPath,
  bumpSelectionVersion,
  cloneCornerOffsets,
  cloneFloatingOp,
  rebaseFloatingSelection,
  hasSelectionPerspective
} from '../tools/selection.js';

export function _disposeAction(action) {
  if (!action) return;
  if (action.chunks) {
      action.chunks.forEach(data => {
          if (data) {
              if (typeof data._cancelSync === 'function') {
                  data._cancelSync();
              }
              if (data.isPatchList && data.patches) {
                  data.patches.forEach(p => {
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
          }
      });
      action.chunks.clear();
  }
  if (action.sumiPassive) {
      action.sumiPassive.clear();
      action.sumiPassive = null;
  }
  if (action.oilPassive) {
      action.oilPassive.clear();
      action.oilPassive = null;
  }
  if (action.selection && action.selection.canvas) {
      if (this && this.floatingSelection && (action.selection === this.floatingSelection || action.selection.canvas === this.floatingSelection.canvas)) {
          // Do not destroy the canvas as it is currently being used by the active floatingSelection!
      } else {
          action.selection.canvas.width = 1;
          action.selection.canvas.height = 1;
          action.selection.canvas = null;
      }
  }
}

export function _pushHistory(action) {
  this.history.push(action);
  // Track 30 actions to conserve IndexDB storage
  if (this.history.length > 30) {
      const oldest = this.history.shift();
      this._disposeAction(oldest);
  }
  if (action && action.type === 'stroke' && this.app && this.app.recorder) {
      this.app.recorder.onStrokeCommitted();
  }
}

export function _clearStack(stack) {
  if (!stack) return;
  while (stack.length > 0) {
      this._disposeAction(stack.pop());
  }
}

export function compact() {
  // Clear redo stack on save to free up memory
  this._clearStack(this.redoStack);
}

export function undo() {
  if (this.isDrawing || this._isMovingSelection || this._gizmoDrag || this._stencilGizmoDrag || this.isDraggingPin) return;
  // Handle nested/transform-only history first if there's an active floating selection
  if (this.floatingSelection) {
      if (this.transformHistory && this.transformHistory.length > 0) {
          const adj = this.transformHistory.pop();
          if (!this.transformRedoHistory) this.transformRedoHistory = [];
          this.transformRedoHistory.push(adj);
          this.restoreFloatingSelectionState(adj.before);
          this._status('UNDO ADJUSTMENT');
          if (this.onDrawEnd) this.onDrawEnd();
          return;
      }
  }

  if (this.history.length === 0) return;

  const peekAction = this.history[this.history.length - 1];
  const isSumiAction = !!(peekAction && peekAction.isSumiStroke);
  const sumiSolver = this.gpuRenderer?.sumiSolver;
  const oilSolver = this.gpuRenderer?.oilSolver;

  if (isSumiAction || (sumiSolver && sumiSolver.active)) {
      stopSumiSimLoop(this);
      if (this.flushPendingGpuCommits) this.flushPendingGpuCommits({ keepSumiSession: true });
      if (sumiSolver) {
          if (sumiSolver.prepareStopAndDryForHistory) {
              sumiSolver.prepareStopAndDryForHistory(this, peekAction, true);
          } else {
              if (sumiSolver.flushPendingChunkBackups) sumiSolver.flushPendingChunkBackups();
              if (sumiSolver.flushPendingSyncs) sumiSolver.flushPendingSyncs(this);
              if (sumiSolver.flushPendingPacks) sumiSolver.flushPendingPacks();
              if (sumiSolver.active) {
                  sumiSolver.stopAndFullDry?.(this, sumiSolver.lastParams || {});
              }
          }
          updateSumiActiveSolversUI(this);
      }
  } else {
      if (this.flushPendingGpuCommits) this.flushPendingGpuCommits();
  }
  if (this.invalidateLiquifySession) this.invalidateLiquifySession();

  const action = this.history.pop();
  if (action && action.type === 'stroke' && this.app && this.app.recorder) {
      this.app.recorder.onUndoCommitted();
  }
  let redoAction;

  if (action.type === 'reference_change') {
      redoAction = {
          type: 'reference_change',
          referenceImagesState: this.captureReferenceImagesState()
      };
      this.restoreReferenceImagesState(action.referenceImagesState);
  } else {
      redoAction = {
          type: action.type,
          chunks: new Map(),
          path: cloneSelectionPath(this.activeSelectionPath),
          selection: this.floatingSelection ? { ...this.floatingSelection } : null,
          isSelectionApply: !!(action.isSelectionApply || (action.type === 'stroke' && action.selection)),
          appliedPath: action.appliedPath ? cloneSelectionPath(action.appliedPath) : cloneSelectionPath(this.activeSelectionPath)
      };

      if ((action.isSumiStroke || action.sumiPassive) && sumiSolver) {
          if (action.isSumiStroke) redoAction.isSumiStroke = true;
          if (action.sumiStrokeSeq) redoAction.sumiStrokeSeq = action.sumiStrokeSeq;
          redoAction.sumiLayer = action.sumiLayer;
          redoAction.sumiProjId = action.sumiProjId;
          redoAction.sumiPassive = sumiSolver.capturePassiveAfterForAction
              ? sumiSolver.capturePassiveAfterForAction(this, action)
              : null;
      }
      if ((action.isOilStroke || action.oilPassive) && oilSolver) {
          if (action.isOilStroke) redoAction.isOilStroke = true;
          redoAction.oilLayer = action.oilLayer;
          redoAction.oilProjId = action.oilProjId;
          redoAction.oilPassive = oilSolver.capturePassiveAfterForAction
              ? oilSolver.capturePassiveAfterForAction(this, action)
              : null;
          if (oilSolver.active) {
              oilSolver.cancel(this);
          }
      }

      // Restore chunks
      if (action.chunks) {
          action.chunks.forEach((data, id) => {
              const chunk = this.chunks.get(id);
              if (chunk) {
                  const redoBackup = captureLayerSnapshot(this, chunk, data.layer, { regionFrom: data });
                  redoAction.chunks.set(id, redoBackup);
                  restoreBackupToLayer(this, chunk, id, data, { fromSumi: !!action.isSumiStroke, fromOil: !!action.isOilStroke });
              }
          });
      }

      if (action.sumiPassive && sumiSolver?.restorePassiveSnapshot) {
          sumiSolver.restorePassiveSnapshot(this, action.sumiPassive, action.sumiLayer);
          if (action.isSumiStroke && sumiSolver.recompositeRestoredPassiveTiles) {
              sumiSolver.recompositeRestoredPassiveTiles(this, action.sumiPassive, action.sumiLayer, action.sumiProjId);
          }
      }
      if (action.oilPassive && oilSolver?.restorePassiveSnapshot) {
          oilSolver.restorePassiveSnapshot(this, action.oilPassive, action.oilLayer);
      }

      if (action.type === 'layer_version_change' && action.layerVersionSnapshot && this.app?.layerVersions) {
          redoAction.layerIndex = action.layerIndex;
          redoAction.layerVersionSnapshot = this.app.layerVersions.captureHistorySnapshot(action.layerIndex || action.layerVersionSnapshot.layerIndex);
          this.app.layerVersions.applyHistorySnapshot(action.layerVersionSnapshot);
      }

      // Restore Selection/Transform state
      if (action.type === 'selection') {
          sumiSolver?.onSelectionWillChange?.(this);
          this.activeSelectionPath = cloneSelectionPath(action.path);
          bumpSelectionVersion(this);
      } else if (action.type === 'transform') {
          sumiSolver?.onSelectionWillChange?.(this);
          this.floatingSelection = null;
          this.activeSelectionPath = cloneSelectionPath(action.path);
          bumpSelectionVersion(this);
      } else if (action.type === 'stroke') {
          if (action.beforeReferenceImagesState) {
              redoAction.afterReferenceImagesState = action.afterReferenceImagesState || this.captureReferenceImagesState();
              redoAction.beforeReferenceImagesState = action.beforeReferenceImagesState;
              this.restoreReferenceImagesState(action.beforeReferenceImagesState);
              this.app?._updateRefImageList?.();
          }
          if (action.selection) {
              sumiSolver?.onSelectionWillChange?.(this);
              this.floatingSelection = action.selection;
              this.activeSelectionPath = null;
              bumpSelectionVersion(this);
          }
      }

      // Dispose action containing selection only after restoring it to this.floatingSelection
      if (action.chunks || action.sumiPassive || action.oilPassive) {
          this._disposeAction(action);
      }
  }

  this.redoStack.push(redoAction);
  this._updateSelectionPreview();
  this.refresh();
  this._status('UNDO');
  if (action.type === 'layer_version_change') {
      this._suppressLayerVersionSync = true;
      try {
          if (this.onDrawEnd) this.onDrawEnd();
      } finally {
          this._suppressLayerVersionSync = false;
      }
  } else {
      if (this.app?.layerVersions && action.type !== 'reference_change') {
          const touchedLayers = new Set();
          if (action.chunks) {
              action.chunks.forEach((data) => {
                  if (data && data.layer > 0) touchedLayers.add(data.layer);
              });
          }
          if (action.sumiLayer > 0) touchedLayers.add(action.sumiLayer);
          if (action.oilLayer > 0) touchedLayers.add(action.oilLayer);
          touchedLayers.forEach((l) => this.app.layerVersions.markLayerDirty?.(l));
      }
      if (this.onDrawEnd) this.onDrawEnd();
  }
}

export function redo() {
  if (this.isDrawing || this._isMovingSelection || this._gizmoDrag || this._stencilGizmoDrag || this.isDraggingPin) return;
  // Handle nested/transform-only redo first if there's an active floating selection
  if (this.floatingSelection) {
      if (this.transformRedoHistory && this.transformRedoHistory.length > 0) {
          const adj = this.transformRedoHistory.pop();
          if (!this.transformHistory) this.transformHistory = [];
          this.transformHistory.push(adj);
          this.restoreFloatingSelectionState(adj.after);
          this._status('REDO ADJUSTMENT');
          if (this.onDrawEnd) this.onDrawEnd();
          return;
      }
  }

  if (this.redoStack.length === 0) return;

  const peekAction = this.redoStack[this.redoStack.length - 1];
  const isSumiAction = !!(peekAction && peekAction.isSumiStroke);
  const sumiSolver = this.gpuRenderer?.sumiSolver;
  const oilSolver = this.gpuRenderer?.oilSolver;

  if (isSumiAction || (sumiSolver && sumiSolver.active)) {
      stopSumiSimLoop(this);
      if (this.flushPendingGpuCommits) this.flushPendingGpuCommits({ keepSumiSession: true });
      if (sumiSolver) {
          if (sumiSolver.prepareStopAndDryForHistory) {
              sumiSolver.prepareStopAndDryForHistory(this, peekAction, false);
          } else {
              if (sumiSolver.flushPendingChunkBackups) sumiSolver.flushPendingChunkBackups();
              if (sumiSolver.flushPendingSyncs) sumiSolver.flushPendingSyncs(this);
              if (sumiSolver.flushPendingPacks) sumiSolver.flushPendingPacks();
              if (sumiSolver.active) {
                  sumiSolver.stopAndFullDry?.(this, sumiSolver.lastParams || {});
              }
          }
          updateSumiActiveSolversUI(this);
      }
  } else {
      if (this.flushPendingGpuCommits) this.flushPendingGpuCommits();
  }
  if (this.invalidateLiquifySession) this.invalidateLiquifySession();

  const action = this.redoStack.pop();
  if (action && action.type === 'stroke' && this.app && this.app.recorder) {
      this.app.recorder.onRedoCommitted();
  }
  let undoAction;

  if (action.type === 'reference_change') {
      undoAction = {
          type: 'reference_change',
          referenceImagesState: this.captureReferenceImagesState()
      };
      this.restoreReferenceImagesState(action.referenceImagesState);
  } else {
      undoAction = {
          type: action.type,
          chunks: new Map(),
          path: cloneSelectionPath(this.activeSelectionPath),
          selection: this.floatingSelection ? { ...this.floatingSelection } : null,
          isSelectionApply: !!action.isSelectionApply,
          appliedPath: action.appliedPath ? cloneSelectionPath(action.appliedPath) : null
      };

      if ((action.isSumiStroke || action.sumiPassive) && sumiSolver) {
          if (action.isSumiStroke) undoAction.isSumiStroke = true;
          if (action.sumiStrokeSeq) undoAction.sumiStrokeSeq = action.sumiStrokeSeq;
          undoAction.sumiLayer = action.sumiLayer;
          undoAction.sumiProjId = action.sumiProjId;
          undoAction.sumiPassive = sumiSolver.capturePassiveAfterForAction
              ? sumiSolver.capturePassiveAfterForAction(this, action)
              : null;
      }
      if ((action.isOilStroke || action.oilPassive) && oilSolver) {
          if (action.isOilStroke) undoAction.isOilStroke = true;
          undoAction.oilLayer = action.oilLayer;
          undoAction.oilProjId = action.oilProjId;
          undoAction.oilPassive = oilSolver.capturePassiveAfterForAction
              ? oilSolver.capturePassiveAfterForAction(this, action)
              : null;
      }

      if (action.chunks) {
          action.chunks.forEach((data, id) => {
              const chunk = this.chunks.get(id);
              if (chunk) {
                  const undoBackup = captureLayerSnapshot(this, chunk, data.layer, { regionFrom: data });
                  undoAction.chunks.set(id, undoBackup);
                  restoreBackupToLayer(this, chunk, id, data, { fromSumi: !!action.isSumiStroke, fromOil: !!action.isOilStroke });
              }
          });
      }

      if (action.sumiPassive && sumiSolver?.restorePassiveSnapshot) {
          sumiSolver.restorePassiveSnapshot(this, action.sumiPassive, action.sumiLayer);
          if (action.isSumiStroke && sumiSolver.recompositeRestoredPassiveTiles) {
              sumiSolver.recompositeRestoredPassiveTiles(this, action.sumiPassive, action.sumiLayer, action.sumiProjId);
          }
      }
      if (action.oilPassive && oilSolver?.restorePassiveSnapshot) {
          oilSolver.restorePassiveSnapshot(this, action.oilPassive, action.oilLayer);
      }

      if (action.type === 'layer_version_change' && action.layerVersionSnapshot && this.app?.layerVersions) {
          undoAction.layerIndex = action.layerIndex;
          undoAction.layerVersionSnapshot = this.app.layerVersions.captureHistorySnapshot(action.layerIndex || action.layerVersionSnapshot.layerIndex);
          this.app.layerVersions.applyHistorySnapshot(action.layerVersionSnapshot);
      }

      if (action.type === 'selection') {
          sumiSolver?.onSelectionWillChange?.(this);
          this.activeSelectionPath = cloneSelectionPath(action.path);
          bumpSelectionVersion(this);
      } else if (action.type === 'transform') {
          sumiSolver?.onSelectionWillChange?.(this);
          this.floatingSelection = action.selection;
          this.activeSelectionPath = null;
          bumpSelectionVersion(this);
      } else if (action.type === 'stroke') {
          if (action.afterReferenceImagesState) {
              undoAction.beforeReferenceImagesState = action.beforeReferenceImagesState || this.captureReferenceImagesState();
              undoAction.afterReferenceImagesState = action.afterReferenceImagesState;
              this.restoreReferenceImagesState(action.afterReferenceImagesState);
              this.app?._updateRefImageList?.();
          }
          if (action.selection || action.isSelectionApply) {
              sumiSolver?.onSelectionWillChange?.(this);
              this.floatingSelection = null; // Re-applying stroke clears the "source" floating selection
              this.activeSelectionPath = action.appliedPath ? cloneSelectionPath(action.appliedPath) : null;
              bumpSelectionVersion(this);
          }
      }

      this._disposeAction(action);
  }

  this._pushHistory(undoAction);
  this._updateSelectionPreview();
  this.refresh();
  this._status('REDO');
  if (action.type === 'layer_version_change') {
      this._suppressLayerVersionSync = true;
      try {
          if (this.onDrawEnd) this.onDrawEnd();
      } finally {
          this._suppressLayerVersionSync = false;
      }
  } else {
      if (this.app?.layerVersions && action.type !== 'reference_change') {
          const touchedLayers = new Set();
          if (action.chunks) {
              action.chunks.forEach((data) => {
                  if (data && data.layer > 0) touchedLayers.add(data.layer);
              });
          }
          if (action.sumiLayer > 0) touchedLayers.add(action.sumiLayer);
          if (action.oilLayer > 0) touchedLayers.add(action.oilLayer);
          touchedLayers.forEach((l) => this.app.layerVersions.markLayerDirty?.(l));
      }
      if (this.onDrawEnd) this.onDrawEnd();
  }
}

// -------------------------------------------------------------
// NESTED SELECTION TRANSFORM STATE HELPERS
// -------------------------------------------------------------

export function captureFloatingSelectionState() {
  if (!this.floatingSelection) return null;
  const sel = this.floatingSelection;
  return {
    x: sel.x,
    y: sel.y,
    refX: sel.refX !== undefined ? sel.refX : (sel._origX !== undefined ? sel._origX : sel.x),
    refY: sel.refY !== undefined ? sel.refY : (sel._origY !== undefined ? sel._origY : sel.y),
    _origX: sel._origX !== undefined ? sel._origX : sel.x,
    _origY: sel._origY !== undefined ? sel._origY : sel.y,
    width: sel.width || (sel.originalCanvas || sel.canvas)?.width || 1,
    height: sel.height || (sel.originalCanvas || sel.canvas)?.height || 1,
    deformMargin: sel.deformMargin || 0,
    _geomMode: sel._geomMode || 'move',
    _transformRev: sel._transformRev || 0,
    _gpuTexVersion: sel._gpuTexVersion || 0,
    scale: sel.scale !== undefined ? sel.scale : 1,
    scaleX: sel.scaleX !== undefined ? sel.scaleX : (sel.scale ?? 1),
    scaleY: sel.scaleY !== undefined ? sel.scaleY : (sel.scale ?? 1),
    skewX: sel.skewX || 0,
    skewY: sel.skewY || 0,
    cornerOffsets: cloneCornerOffsets(sel.cornerOffsets),
    rotation: sel.rotation || 0,
    opacity: sel.opacity !== undefined ? sel.opacity : 1,
    mirrorX: !!sel.mirrorX,
    mirrorY: !!sel.mirrorY,
    pins: sel.pins ? sel.pins.map(p => ({ ...p })) : null,
    baseOps: Array.isArray(sel.baseOps) && sel.baseOps.length > 0
      ? sel.baseOps.map(op => cloneFloatingOp(op))
      : null,
    _refs: {
      originalCanvas: sel.originalCanvas || null,
      canvas: sel.canvas || null,
      sourcePath: sel.sourcePath || null,
      sumiPoreData: sel.sumiPoreData ? { ...sel.sumiPoreData } : null
    }
  };
}

export function restoreFloatingSelectionState(state) {
  if (!this.floatingSelection || !state) return;
  const sel = this.floatingSelection;
  sel.x = state.x;
  sel.y = state.y;
  sel.refX = state.refX !== undefined ? state.refX : state.x;
  sel.refY = state.refY !== undefined ? state.refY : state.y;
  sel._origX = state._origX !== undefined ? state._origX : sel.x;
  sel._origY = state._origY !== undefined ? state._origY : sel.y;
  if (state.width) sel.width = state.width;
  if (state.height) sel.height = state.height;
  sel.deformMargin = state.deformMargin || 0;
  sel._geomMode = state._geomMode || 'move';
  sel._transformRev = state._transformRev || 0;
  sel.scale = state.scale;
  sel.scaleX = state.scaleX;
  sel.scaleY = state.scaleY;
  sel.skewX = state.skewX || 0;
  sel.skewY = state.skewY || 0;
  sel.cornerOffsets = cloneCornerOffsets(state.cornerOffsets);
  sel.rotation = state.rotation;
  sel.opacity = state.opacity;
  sel.mirrorX = state.mirrorX;
  sel.mirrorY = state.mirrorY;
  if (state.pins) {
    sel.pins = state.pins.map(p => ({ ...p }));
  } else {
    sel.pins = null;
  }
  sel.baseOps = Array.isArray(state.baseOps) && state.baseOps.length > 0
    ? state.baseOps.map(op => cloneFloatingOp(op))
    : null;
  if (state._refs && (state._gpuTexVersion || 0) !== (sel._gpuTexVersion || 0)) {
    if (state._refs.originalCanvas) sel.originalCanvas = state._refs.originalCanvas;
    if (state._refs.canvas) sel.canvas = state._refs.canvas;
    if (state._refs.sourcePath) sel.sourcePath = cloneSelectionPath(state._refs.sourcePath);
    sel.sumiPoreData = state._refs.sumiPoreData ? { ...state._refs.sumiPoreData } : null;
    sel._gpuTexVersion = (sel._gpuTexVersion || 0) + 1;
  }
  if (state._geomMode) {
    this.transformMode = state._geomMode;
  }

  if (this.warpSelectionImage && !(this.gpuRenderer && this.gpuRenderer.supported)) {
      this.warpSelectionImage(this);
  }
  this._updateSelectionPreview();
  this.refresh();
}

export function recordTransformAdjustment(actionFn) {
  if (!this.floatingSelection) {
      actionFn();
      return;
  }
  const serializeMeta = (s) => JSON.stringify({ ...s, _refs: undefined });
  const before = this.captureFloatingSelectionState();
  actionFn();
  const after = this.captureFloatingSelectionState();
  if (serializeMeta(before) !== serializeMeta(after)) {
      if (!this.transformHistory) this.transformHistory = [];
      this.transformHistory.push({ before, after });
      this.transformRedoHistory = [];
  }
}

export function toggleFloatingSelectionMirrorX() {
  if (!this.floatingSelection) return;
  this.recordTransformAdjustment(() => {
      const sel = this.floatingSelection;
      if (
          Math.abs(sel.rotation || 0) > 1e-4 ||
          Math.abs(sel.skewX || 0) > 1e-4 ||
          Math.abs(sel.skewY || 0) > 1e-4 ||
          hasSelectionPerspective(sel) ||
          (sel.pins && sel.pins.length > 0)
      ) {
          rebaseFloatingSelection(this);
      }
      sel.mirrorX = !sel.mirrorX;
  });
  this._immediateSelectionRender = true;
  try {
      this._updateSelectionPreview();
      if (this._drawSelectionViz) this._drawSelectionViz();
      else this.refresh();
  } finally {
      this._immediateSelectionRender = false;
  }
}

// -------------------------------------------------------------
// HISTORY STORAGE CACHE / INDEXDB SERIALIZATION
// -------------------------------------------------------------

function canvasToBlobAsyncLocal(canvas, type = 'image/webp', quality = 0.95) {
  if (!canvas || canvas.width <= 0 || canvas.height <= 0) {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    let settled = false;
    const done = (val) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(val);
    };
    const timer = setTimeout(() => done(null), 10000);
    try {
      canvas.toBlob((blob) => done(blob || null), type, quality);
    } catch (e) {
      done(null);
    }
  });
}

function canvasToDataURLAsync(canvas, type = 'image/png', quality) {
  if (!canvas || canvas.width <= 0 || canvas.height <= 0) {
    return Promise.resolve('');
  }
  return new Promise((resolve) => {
    let settled = false;
    const fallbackUrl = () => {
      try {
        return canvas.toDataURL(type, quality);
      } catch (e) {
        return '';
      }
    };
    const done = (val) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(val);
    };
    const timer = setTimeout(() => done(fallbackUrl()), 10000);
    try {
      canvas.toBlob((blob) => {
        if (settled) return;
        if (!blob) {
          done(fallbackUrl());
          return;
        }
        const reader = new FileReader();
        reader.onloadend = () => done(reader.result || '');
        reader.onerror = () => done(fallbackUrl());
        reader.readAsDataURL(blob);
      }, type, quality);
    } catch (e) {
      done(fallbackUrl());
    }
  });
}

function yieldBackgroundSlice(shouldAbort) {
  return new Promise((resolve) => {
    if (typeof shouldAbort === 'function' && shouldAbort()) {
      resolve(false);
      return;
    }
    const done = () => {
      resolve(!(typeof shouldAbort === 'function' && shouldAbort()));
    };
    if (typeof requestIdleCallback === 'function') {
      requestIdleCallback(done, { timeout: 90 });
    } else {
      setTimeout(done, 12);
    }
  });
}

async function serializeCanvasPayload(canvas, { useDataUrl = false } = {}) {
  if (!canvas || canvas.width <= 0 || canvas.height <= 0) {
    return { blob: null, dataUrl: null };
  }
  if (!useDataUrl) {
    const blob = await canvasToBlobAsyncLocal(canvas, 'image/webp', 0.95);
    if (blob) {
      return { blob, dataUrl: null };
    }
  }
  const dataUrl = await canvasToDataURLAsync(canvas, 'image/webp', 0.95);
  return { blob: null, dataUrl: dataUrl || null };
}

function loadImageFromSerialized(img, { blob = null, dataUrl = null }) {
  return new Promise((resolve) => {
    let settled = false;
    let objUrl = null;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (objUrl) {
        try { URL.revokeObjectURL(objUrl); } catch (_) {}
        objUrl = null;
      }
      resolve();
    };
    const timer = setTimeout(() => { img.src = ''; finish(); }, 10000);
    img.onload = img.onerror = finish;
    if (blob instanceof Blob) {
      objUrl = URL.createObjectURL(blob);
      img.src = objUrl;
    } else if (dataUrl) {
      img.src = dataUrl;
    } else {
      finish();
    }
  });
}

async function serializeHistoryState(historyArray, options = {}) {
  if (!historyArray) return [];
  const background = !!options.background;
  const shouldAbort = typeof options.shouldAbort === 'function' ? options.shouldAbort : null;
  const useDataUrl = !!options.useDataUrl;
  const serialized = [];

  for (const action of historyArray) {
    if (background && !(await yieldBackgroundSlice(shouldAbort))) {
      return { aborted: true };
    }
    let safePath = null;
    if (Array.isArray(action.path)) {
      const vecSubs = action.path.filter(s => s && s.kind !== 'mask');
      safePath = vecSubs.length > 0 ? JSON.parse(JSON.stringify(vecSubs)) : null;
    }
    const act = {
      type: action.type,
      path: safePath,
      zoom: action.zoom,
      pan: action.pan ? { ...action.pan } : null,
      layerIndex: action.layerIndex
    };

    if (action.referenceImagesState) {
      act.referenceImagesState = action.referenceImagesState.map(ref => ({
        id: ref.id,
        name: ref.name,
        img: { 
          src: ref.img ? (ref.img.src || ref.img) : '', 
          width: ref.img ? (ref.img.width || 100) : 100, 
          height: ref.img ? (ref.img.height || 100) : 100 
        },
        x: ref.x,
        y: ref.y,
        rotation: ref.rotation,
        scale: ref.scale,
        opacity: ref.opacity,
        mirrorX: ref.mirrorX,
        mirrorY: ref.mirrorY,
        extractedPalette: ref.extractedPalette ? [...ref.extractedPalette] : null
      }));
    }

    if (action.chunks) {
      const chunkEntries = Array.from(action.chunks.entries());
      const serializeSingleChunk = async ([chunkId, data]) => {
        if (background && !(await yieldBackgroundSlice(shouldAbort))) {
          return null;
        }
        resolveBackupEntry(data);
        if (data.isPatchList && data.patches) {
          const patchEntries = Array.from(data.patches.entries());
          let serializedPatches;
          if (background) {
            serializedPatches = [];
            for (const [pk, p] of patchEntries) {
              if (!(await yieldBackgroundSlice(shouldAbort))) return null;
              const payload = (p && p.canvas)
                ? await serializeCanvasPayload(p.canvas, { useDataUrl })
                : { blob: null, dataUrl: null };
              serializedPatches.push({
                pk,
                rx: p.rx,
                ry: p.ry,
                rw: p.rw,
                rh: p.rh,
                blob: payload.blob,
                dataUrl: payload.dataUrl
              });
            }
          } else {
            serializedPatches = await Promise.all(patchEntries.map(async ([pk, p]) => {
              const payload = (p && p.canvas)
                ? await serializeCanvasPayload(p.canvas, { useDataUrl })
                : { blob: null, dataUrl: null };
              return {
                pk,
                rx: p.rx,
                ry: p.ry,
                rw: p.rw,
                rh: p.rh,
                blob: payload.blob,
                dataUrl: payload.dataUrl
              };
            }));
          }
          return {
            chunkId,
            layer: data.layer,
            isPatchList: true,
            wasEmpty: false,
            width: data.width || 1024,
            height: data.height || 1024,
            patches: serializedPatches
          };
        }
        const isWasEmpty = !!(data.wasEmpty || !data.canvas);
        const payload = (!isWasEmpty && data.canvas)
          ? await serializeCanvasPayload(data.canvas, { useDataUrl })
          : { blob: null, dataUrl: null };
        return {
          chunkId,
          layer: data.layer,
          wasEmpty: isWasEmpty,
          blob: payload.blob,
          dataUrl: payload.dataUrl,
          width: data.canvas ? data.canvas.width : (data.width || 1024),
          height: data.canvas ? data.canvas.height : (data.height || 1024)
        };
      };

      let chunksArr;
      if (background) {
        chunksArr = [];
        for (const entry of chunkEntries) {
          const res = await serializeSingleChunk(entry);
          if (res === null) return { aborted: true };
          chunksArr.push(res);
        }
      } else {
        chunksArr = await Promise.all(chunkEntries.map(serializeSingleChunk));
      }
      act.chunks = chunksArr;
    }

    if (action.selection) {
      if (background && !(await yieldBackgroundSlice(shouldAbort))) {
        return { aborted: true };
      }
      const payload = action.selection.canvas
        ? await serializeCanvasPayload(action.selection.canvas, { useDataUrl })
        : { blob: null, dataUrl: null };
      act.selection = {
        x: action.selection.x,
        y: action.selection.y,
        width: action.selection.width,
        height: action.selection.height,
        scale: action.selection.scale,
        scaleX: action.selection.scaleX,
        scaleY: action.selection.scaleY,
        skewX: action.selection.skewX || 0,
        skewY: action.selection.skewY || 0,
        cornerOffsets: action.selection.cornerOffsets ? {
          tl: { x: action.selection.cornerOffsets.tl?.x || 0, y: action.selection.cornerOffsets.tl?.y || 0 },
          tr: { x: action.selection.cornerOffsets.tr?.x || 0, y: action.selection.cornerOffsets.tr?.y || 0 },
          bl: { x: action.selection.cornerOffsets.bl?.x || 0, y: action.selection.cornerOffsets.bl?.y || 0 },
          br: { x: action.selection.cornerOffsets.br?.x || 0, y: action.selection.cornerOffsets.br?.y || 0 }
        } : null,
        rotation: action.selection.rotation,
        opacity: action.selection.opacity,
        mirrorX: action.selection.mirrorX,
        mirrorY: action.selection.mirrorY,
        canvasBlob: payload.blob,
        canvasDataUrl: payload.dataUrl
      };
    }

    serialized.push(act);
  }
  return serialized;
}

async function deserializeHistoryState(serializedArray) {
  if (!serializedArray || !Array.isArray(serializedArray)) return [];
  const deserialized = await Promise.all(serializedArray.map(async (act) => {
    const action = {
      type: act.type,
      path: act.path ? JSON.parse(JSON.stringify(act.path)) : null,
      zoom: act.zoom,
      pan: act.pan ? { ...act.pan } : null,
    };

    if (act.referenceImagesState) {
      action.referenceImagesState = act.referenceImagesState.map(ref => {
        const img = new Image();
        img.src = ref.img ? (ref.img.src || '') : '';
        img.width = ref.img ? (ref.img.width || 100) : 100;
        img.height = ref.img ? (ref.img.height || 100) : 100;
        return {
          id: ref.id,
          name: ref.name,
          img: img,
          x: ref.x,
          y: ref.y,
          rotation: ref.rotation,
          scale: ref.scale,
          opacity: ref.opacity,
          mirrorX: ref.mirrorX,
          mirrorY: ref.mirrorY,
          extractedPalette: ref.extractedPalette ? [...ref.extractedPalette] : null
        };
      });
    }

    if (act.chunks) {
      const chunksMap = new Map();
      await Promise.all(act.chunks.map(async (chunkItem) => {
        if (chunkItem.isPatchList && Array.isArray(chunkItem.patches)) {
          const patches = new Map();
          await Promise.all(chunkItem.patches.map(async (pItem) => {
            const pCv = document.createElement('canvas');
            pCv.width = Math.max(1, pItem.rw | 0);
            pCv.height = Math.max(1, pItem.rh | 0);
            const pCtx = pCv.getContext('2d');
            if (pItem.blob instanceof Blob || pItem.dataUrl) {
              const img = new Image();
              await loadImageFromSerialized(img, { blob: pItem.blob, dataUrl: pItem.dataUrl });
              if (img.width > 0) {
                pCtx.drawImage(img, 0, 0);
              }
            }
            patches.set(pItem.pk, {
              rx: pItem.rx,
              ry: pItem.ry,
              rw: pCv.width,
              rh: pCv.height,
              canvas: pCv,
              ctx: pCtx,
              width: pCv.width,
              height: pCv.height
            });
          }));
          chunksMap.set(chunkItem.chunkId, {
            layer: chunkItem.layer,
            isPatchList: true,
            wasEmpty: false,
            width: chunkItem.width || 1024,
            height: chunkItem.height || 1024,
            patches
          });
          return;
        }
        if (chunkItem.wasEmpty || (!(chunkItem.blob instanceof Blob) && !chunkItem.dataUrl)) {
          chunksMap.set(chunkItem.chunkId, {
            layer: chunkItem.layer,
            canvas: null,
            wasEmpty: true,
            width: chunkItem.width || 1024,
            height: chunkItem.height || 1024
          });
          return;
        }
        const cv = document.createElement('canvas');
        cv.width = chunkItem.width;
        cv.height = chunkItem.height;
        const ctx = cv.getContext('2d');
        const img = new Image();
        await loadImageFromSerialized(img, { blob: chunkItem.blob, dataUrl: chunkItem.dataUrl });
        if (img.width > 0) {
          ctx.drawImage(img, 0, 0);
        }
        chunksMap.set(chunkItem.chunkId, {
          layer: chunkItem.layer,
          canvas: cv,
          wasEmpty: false,
          width: cv.width,
          height: cv.height
        });
      }));
      action.chunks = chunksMap;
    }

    if (act.selection) {
      const cv = document.createElement('canvas');
      cv.width = act.selection.width || 100;
      cv.height = act.selection.height || 100;
      const ctx = cv.getContext('2d');
      if (act.selection.canvasBlob instanceof Blob || act.selection.canvasDataUrl) {
        const img = new Image();
        await loadImageFromSerialized(img, {
          blob: act.selection.canvasBlob,
          dataUrl: act.selection.canvasDataUrl
        });
        if (img.width > 0) {
          ctx.drawImage(img, 0, 0);
        }
      }
      action.selection = {
        ...act.selection,
        canvas: cv
      };
    }

    return action;
  }));
  return deserialized;
}

export async function saveHistoryStackToStorage(explicitProjectId = null, options = {}) {
  if (!this.storage) return { saved: true, aborted: false };
  const background = !!options.background;
  const shouldAbort = typeof options.shouldAbort === 'function' ? options.shouldAbort : null;

  try {
    const projKey = explicitProjectId || this.currentProjectId || '_default';
    if (!this.history || this.history.length === 0) {
      if (this._lastSavedHistoryAction === null && this._lastSavedHistoryProjId === projKey && this._lastSavedHistoryLen === 0) {
        return { saved: true, aborted: false };
      }
      await this.storage.saveSetting('historyStack', [], explicitProjectId);
      await this.storage.saveSetting('redoStack', [], explicitProjectId);
      this._lastSavedHistoryAction = null;
      this._lastSavedHistoryProjId = projKey;
      this._lastSavedHistoryLen = 0;
      return { saved: true, aborted: false };
    }

    const lastAction = this.history[this.history.length - 1];
    if (
      this._lastSavedHistoryAction === lastAction &&
      this._lastSavedHistoryProjId === projKey &&
      this._lastSavedHistoryLen === this.history.length
    ) {
      return { saved: true, aborted: false };
    }

    // Only serialize the last 1 action for storage persistence to prevent massive project-switching lags!
    const historyToSave = [lastAction];
    const serializedHistory = await serializeHistoryState(historyToSave, {
      background,
      shouldAbort,
      useDataUrl: !!this.storage.isFallback
    });
    if (serializedHistory && serializedHistory.aborted) {
      return { saved: false, aborted: true };
    }
    if (background && shouldAbort && shouldAbort()) {
      return { saved: false, aborted: true };
    }
    const serializedRedo = [];

    await this.storage.saveSetting('historyStack', serializedHistory, explicitProjectId);
    await this.storage.saveSetting('redoStack', serializedRedo, explicitProjectId);
    this._lastSavedHistoryAction = lastAction;
    this._lastSavedHistoryProjId = projKey;
    this._lastSavedHistoryLen = this.history.length;
    return { saved: true, aborted: false };
  } catch (err) {
    console.warn('Failed to save history stacks to storage:', err);
    return { saved: false, aborted: false };
  }
}

export async function loadHistoryStackFromStorage(explicitProjectId = null) {
  if (!this.storage) return;

  try {
    const serializedHistory = await this.storage.loadSetting('historyStack', explicitProjectId);
    const serializedRedo = await this.storage.loadSetting('redoStack', explicitProjectId);

    if (serializedHistory && Array.isArray(serializedHistory) && serializedHistory.length > 0) {
      this._clearStack(this.history);
      this.history = await deserializeHistoryState(serializedHistory);
    } else {
      this._clearStack(this.history);
      this.history = [];
    }

    if (serializedRedo && Array.isArray(serializedRedo) && serializedRedo.length > 0) {
      this._clearStack(this.redoStack);
      this.redoStack = await deserializeHistoryState(serializedRedo);
    } else {
      this._clearStack(this.redoStack);
      this.redoStack = [];
    }
  } catch (err) {
    console.warn('Failed to load history stacks from storage:', err);
  }
}
