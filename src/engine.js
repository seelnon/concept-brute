import { CHUNK_SIZE as DEFAULT_CHUNK_SIZE, LAYERS_COUNT, TOOLS } from './constants.js';
import * as liquify from './tools/liquify.js';
import { paintWireframeIncrementally, endWireframeStroke, cancelWireframeStroke } from './tools/wireframe.js';
import { GPURenderer } from './engine/gpuRenderer.js';
import { BrushCursorOverlay } from './engine/cursorOverlay.js';
import { CanvasSurfaceManager } from './engine/canvasSurfaceGpu.js';
import { wasmCore } from './wasm/wasmBridge.js';
import { LazyMouseController } from './lazyMouse.js';
import { buildTipCanvasFromSource } from './tipManager.js';
import {
  drawLasso,
  updateSelectionPreview,
  processLassoSelection,
  applySelection,
  normalizeSelectionPath,
  drawSelectionMask,
  updateGizmoHoverUI,
  clearGizmoHoverUI,
  cloneSelectionPath,
  getSelectionBounds,
  bumpSelectionVersion,
  selectionSettings,
  hasSelectionPerspective,
  computeFloatingSelectionWorldBounds,
  getFloatingSelectionVizKey,
  buildSelectionOutlinePath2DFromCache,
  buildFloatingSelectionOutlinePath2D,
  buildBinarySelectionMaskCanvas
} from './tools/selection.js';
import { paintSmudgeOnChunks, flushSmudgeCaches } from './tools/smudge.js';
import { airSettings, flushAirCaches } from './tools/airPaint.js';
import { flushFluidCaches, fluidSettings } from './tools/fluidPaint.js';
import { endOilPaintStroke, cancelOilPaintStroke, flushOilCaches, clearOilPassiveArchive, oilSettings } from './tools/oilPaint.js';
import { sumiSettings, flushSumiToChunks, cancelSumiStroke, flushSumiCaches, clearSumiPassiveArchive } from './tools/sumiPaint.js';
import { drySettings } from './tools/dryBrush.js';
import { endEraserStroke, cancelEraserStroke, flushEraserCaches } from './tools/eraser.js';
import { endMainBrushStroke, cancelMainBrushStroke, flushMainBrushCaches } from './tools/mainBrushGpu.js';
import { isMobileDevice, hexToRgb } from './colorUtils.js';
import {
  backupChunkRect,
  captureLayerSnapshot,
  restoreBackupToLayer,
  releaseBackupCanvas,
  clearBackupPool,
  trimBackupPool
} from './engine/backupPool.js';

import {
  getContainerRect,
  _screenToWorld,
  _worldToScreen,
  _getMousePos,
  _worldToScreenScale
} from './engine/coordinates.js';
import {
  _initGesture,
  _handleGesture,
  setZoom,
  setRotation,
  fitZoom,
  saveViewport,
  loadViewport
} from './engine/gestures.js';
import {
  _startStroke,
  _moveStroke,
  _endStroke,
  _cancelStroke,
  flushStrokeMoveBatch,
  _paintCurveOnChunks,
  _paintWireframeIncrementally,
  _paintOnChunks
} from './engine/stroke.js';
import {
  _disposeAction,
  _pushHistory,
  _clearStack,
  compact,
  undo,
  redo,
  captureFloatingSelectionState,
  restoreFloatingSelectionState,
  recordTransformAdjustment,
  toggleFloatingSelectionMirrorX,
  saveHistoryStackToStorage,
  loadHistoryStackFromStorage
} from './engine/history.js';
import {
  _updateMobileGridPosition,
  setupBoard,
  refreshGrid,
  _generateGridTexture
} from './engine/grid.js';


export class Engine {
  constructor(container, settings = {}) {
    this.container = container;
    this.chunkSize = settings.chunkSize || DEFAULT_CHUNK_SIZE;
    this.saveQuality = settings.quality || 0.92; // Higher default quality to avoid edge artifacts
    this.chunks = new Map(); // id -> { canvases: [canvas, canvas, canvas], ctxs: [ctx, ctx, ctx] }
    this.activeLayer = 2; // Default to second paint layer as requested
    this.currentProjectId = null;
    this.zoom = 1;
    this.pan = { x: 0, y: 0 };
    this.rotation = 0; // In radians
    this.keys = {};
    this.heldCodes = {};
    this.lastRKeyTime = 0;
    this.isMouseDown = false;
    this._isLoadingProject = false;
    
    this.brush = {
      size: 40,
      color: '#333333',
      opacity: 1.0,
      flow: 1.0,
      spacing: 0.05, // Tightened for "cleaner" strokes
      speedSize: 8.0,
      speedOpacity: 6.0,
      speedValue: -4.0, // Requested default
      speedHue: -10.0,
      paintHeight: 0,
      oiliness: 0.5,
      airbrush: 0.0,
      smudgeFlowBoost: 1.0,
      smudgePickup: 2.0,
      smudgeAlpha: true,
      brushSharpen: 0,
      wireDensity: 30,
      wireRange: 4.0,
      wireMinDist: 0.5,
      pressureEnabled: true,
      pressureInfluence: 1.0,
      jitterSize: 0,
      jitterAngle: 0,
      jitterPos: 0,
      jitterHue: 0,
      type: TOOLS.BRUSH 
    };
    this._reliefCacheGenId = 0;

    this.strokePoints = [];
    this.spacingAccumulator = 0;

    this.history = [];
    this.redoStack = [];
    this.transformHistory = [];
    this.transformRedoHistory = [];
    this.currentStrokeDirtyChunks = new Map();

    this.layerSettings = Array.from({ length: LAYERS_COUNT }, (_, i) => this.createDefaultLayerSetting(i));
    this.layerSettingsDirty = false;
    this.valueCheck = false;
    this.layerOrder = Array.from({ length: LAYERS_COUNT }, (_, i) => i);
    this.layerOrderDirty = false;
    
    this.activeSelectionPath = null;
    this.clipboard = null;
    this.floatingSelection = null;
    this.transformMode = 'move';
    this.dirtyChunks = new Set(); // Tracks chunks that need persisting to storage
    this.referenceImages = [];
    this.selectedRefIndex = -1;
    this.refsDirty = false;

    this.isExportMode = false;
    this.exportRect = null;
    this.exportStartPos = null;

    this.canvasBg = '#ffffff';
    this.surfaceManager = new CanvasSurfaceManager();
    this.gridColor = '#cccccc';
    this.gridPattern = 'dots';
    this.gridSize = 20;
    this.gridThickness = 2;
    this.gridIntensity = 1.0;
    this.showGrid = true;
    this.isMirrored = false;
    this.isCapturingTip = false;
    this._tipCaptureDrag = null;
    
    // Texture Reveal / Paint Mode
    this.textureModeEnabled = false;
    this.texturePattern = 'dot'; // 'dot', 'square', 'line', 'triangle'
    this.textureDensity = 0.5;   // 0.0 to 1.0
    this.textureGridSize = 16;   // spacing in pixels
    this._currentTexturePattern = null;
    this._lastTextureParams = null;
    
    this.activePointers = new Map(); // For multitouch gestures
    this._pointerTimes = new Map();
    this._lastPointerMoveTime = 0;
    this._activeStrokePointerId = null;
    this._activeStrokePointerType = null;
    this._gestureLockedUntilRelease = false;
    this._activeMoveQueue = [];
    this._activeMoveFlushRafId = 0;
    this._latestActiveMoveEvt = null;
    this._inActiveMoveRaf = false;
    this._strokeCleanupCounter = 0;
    this._gridTexture = null;
    this._lastGridParams = null;
    this.worldCenter = 200000;
    
    this.captureReticle = document.getElementById('capture-reticle');
    
    // Static canvas state properties
    this.isStatic = false;
    this.staticWidth = 2400;
    this.staticHeight = 3600;
    this.dpiScale = 1.0;

    // Dedicated wrapper for all canvas content that can be mirrored
    this.canvasWrapper = document.createElement('div');
    this.canvasWrapper.id = 'canvas-wrapper';
    this.canvasWrapper.className = 'absolute';
    
    // Dedicated board container to hold chunks and elements (acting as paper sheet)
    this.boardContainer = document.createElement('div');
    this.boardContainer.id = 'board-container';
    this.boardContainer.style.position = 'absolute';
    this.canvasWrapper.appendChild(this.boardContainer);

    // Dedicated layer for reference images (nested inside canvasWrapper)
    this.refLayer = document.createElement('div');
    this.refLayer.className = 'absolute inset-0';
    this.canvasWrapper.appendChild(this.refLayer);

    // Make wrapper larger to handle rotation without edges showing
    this.canvasWrapper.style.width = `${this.worldCenter * 2}px`;
    this.canvasWrapper.style.height = `${this.worldCenter * 2}px`;
    this.canvasWrapper.style.left = `calc(50% - ${this.worldCenter}px)`;
    this.canvasWrapper.style.top = `calc(50% - ${this.worldCenter}px)`;
    this.canvasWrapper.style.transformOrigin = `${this.worldCenter}px ${this.worldCenter}px`;
    this.canvasWrapper.style.backgroundColor = 'transparent'; // Let setupBoard draw paper
    this.container.appendChild(this.canvasWrapper);

    // Hardware-accelerated single-viewport WebGL2 compositor (zero DOM chunks)
    this.gpuRenderer = new GPURenderer(this);
    if (this.gpuRenderer && this.gpuRenderer.supported) {
        this.canvasWrapper.style.display = 'none';
    }
    this.cursorOverlay = new BrushCursorOverlay(this);
    this.lazyMouse = new LazyMouseController(this);

    if (!this.scratchCanvas) {
        this.scratchCanvas = document.createElement('canvas');
        this.scratchCtx = this.scratchCanvas.getContext('2d', { alpha: true });
    }

    this.smudgeCanvas = document.createElement('canvas');
    this.smudgeCanvas.width = 128;
    this.smudgeCanvas.height = 128;
    this.smudgeCtx = this.smudgeCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
    this.smudgeDirty = false;

    this.brushCursor = document.getElementById('brush-cursor');
    this.brushCrosshair = document.getElementById('brush-crosshair');
    if (this.brushCursor) this.container.appendChild(this.brushCursor);
    if (this.brushCrosshair) this.container.appendChild(this.brushCrosshair);

    this.lastPos = null;
    this.lastMousePos = { x: 0, y: 0 };
    this.lastTime = null;
    this.smoothedVelocity = 0;
    this.zoomAnchor = null;

    this.loadViewport();
    this.setupBoard();
    
    // Camera Perspective Guidelines Overlay (WebGL2 renders lines directly; 2D fallback uses canvas)
    this.cameraGuideCanvas = document.createElement('canvas');
    this.cameraGuideCanvas.id = 'camera-guide-overlay';
    this.cameraGuideCanvas.style.display = 'none';
    this.container.appendChild(this.cameraGuideCanvas);

    // Lightweight DOM badge layer for VP1/VP2/VP3 markers above WebGL2 lines
    this.cameraVpContainer = document.createElement('div');
    this.cameraVpContainer.id = 'camera-vp-labels';
    this.cameraVpContainer.className = 'cam-vp-layer';
    this.cameraVpContainer.style.display = 'none';
    this.container.appendChild(this.cameraVpContainer);

    // Dedicated UI Layer for overlays (Selection, Lasso, etc)
    this.uiLayer = document.createElement('div');
    this.uiLayer.className = 'absolute inset-0 pointer-events-none selection-ui-layer w-full h-full';
    this.container.appendChild(this.uiLayer);

    // Selection Viz Overlay
    this.selectionViz = document.createElement('canvas');
    this.selectionViz.className = 'absolute inset-0 pointer-events-none';
    this.uiLayer.appendChild(this.selectionViz);

    this._initEvents();
    window.addEventListener('resize', () => {
        this._containerRect = null;
        this.refresh();
    });
    window.addEventListener('scroll', () => {
        this._containerRect = null;
    }, { passive: true });
    document.addEventListener('fullscreenchange', () => {
        this._containerRect = null;
    });
    if (typeof ResizeObserver !== 'undefined' && this.container) {
        this._resizeObserver = new ResizeObserver(() => {
            this._containerRect = null;
        });
        this._resizeObserver.observe(this.container);
    }
    this.offscreenDirty = new Set();
    this._selectionVizRafId = null;
    this._cachedSelectionPath2D = null;
    this._onVisibilityChangeSelection = () => {
        if (typeof document !== 'undefined' && !document.hidden) {
            if (this._hasActiveSelectionVisuals()) {
                this._requestSelectionViz();
            }
        } else {
            this._cancelSelectionViz();
        }
    };
    if (typeof document !== 'undefined') {
        document.addEventListener('visibilitychange', this._onVisibilityChangeSelection);
    }
  }

  _hasActiveSelectionVisuals() {
      return !!(
          this.isExportMode ||
          (this.lassoPath && this.lassoPath.length > 0) ||
          this.activeSelectionPath ||
          (this.floatingSelection && this.floatingSelection.sourcePath)
      );
  }

  _syncSelectionAnim() {
      if (!this.selectionViz || !this._hasActiveSelectionVisuals() || (typeof document !== 'undefined' && document.hidden)) {
          return;
      }
      this._requestSelectionViz();
  }

  _cancelSelectionViz() {
      if (this._selectionVizRafId) {
          cancelAnimationFrame(this._selectionVizRafId);
          this._selectionVizRafId = null;
      }
  }

  _requestSelectionViz() {
      if (!this.selectionViz || this._selectionVizRafId) return;
      this._selectionVizRafId = requestAnimationFrame(() => {
          this._selectionVizRafId = null;
          this._drawSelectionViz();
      });
  }

  hasPendingGpuCommits() {
      const sumi = this.gpuRenderer?.sumiSolver;
      const oil = this.gpuRenderer?.oilSolver;
      const commitQ = this.gpuRenderer?.commitQueue;
      return !!(
          liquify.hasPendingLiquifyCommits(this) ||
          (sumi && sumi.hasPendingSyncs && sumi.hasPendingSyncs()) ||
          (oil && oil.hasPendingCommits && oil.hasPendingCommits()) ||
          (commitQ && commitQ.hasPending && commitQ.hasPending())
      );
  }

  flushPendingGpuCommitsForChunk(cx, cy, layer = this.activeLayer) {
      const commitQ = this.gpuRenderer?.commitQueue;
      if (commitQ && commitQ.hasPending()) {
          return commitQ.flushForChunk(this, cx, cy, layer, this.currentProjectId || 'default');
      }
      return false;
  }

  flushPendingGpuCommits(options = {}) {
      liquify.flushLiquifyGpuCommits(this);
      const sumi = this.gpuRenderer?.sumiSolver;
      const keepSameSumi = !!(
          options.keepSumiSession &&
          sumi &&
          sumi.active &&
          sumi.layer === this.activeLayer &&
          sumi.projectId === (this.currentProjectId || 'default')
      );
      if (sumi) {
          if (keepSameSumi) {
              if (options.syncSumiForReadback) {
                  if (sumi.flushPendingChunkBackups) sumi.flushPendingChunkBackups();
                  if (sumi.syncTilesToCanvas2D && sumi.hasCpuDirtyTiles && sumi.hasCpuDirtyTiles()) {
                      sumi.syncTilesToCanvas2D(this, undefined, null, false);
                  }
                  if (sumi.flushPendingSyncs) sumi.flushPendingSyncs(this);
              } else if (sumi.pumpAsyncWork) {
                  sumi.pumpAsyncWork(this);
              }
          } else {
              if (sumi.flushPendingChunkBackups) sumi.flushPendingChunkBackups();
              if (sumi.flushPendingSyncs) sumi.flushPendingSyncs(this);
              if (sumi.flushPendingPacks) sumi.flushPendingPacks();
          }
      }
      if (!options.keepSumiSession) {
          flushSumiToChunks(this, true);
      }
      if (this.useGpuEraser) {
          endEraserStroke(this);
      }
      if (this.useGpuMainBrush) {
          endMainBrushStroke(this);
      }
      if (this.useGpuWireframe) {
          endWireframeStroke(this);
      }
      if (this.activeOilBrush) {
          endOilPaintStroke(this);
      }
      const oil = this.gpuRenderer?.oilSolver;
      if (oil && oil.flushPendingCommits) {
          oil.flushPendingCommits(this);
      }
      const commitQ = this.gpuRenderer?.commitQueue;
      if (commitQ && commitQ.flush) {
          commitQ.flush(this);
      }
  }

  whenGpuCommitsDone(cb) {
      if (typeof cb !== 'function') return;
      const oil = this.gpuRenderer?.oilSolver;
      const commitQ = this.gpuRenderer?.commitQueue;
      let pending = 3;
      const done = () => {
          pending--;
          if (pending === 0) cb();
      };
      liquify.whenLiquifyCommitsDone(this, done);
      if (oil && oil.whenCommitsDone) {
          oil.whenCommitsDone(done);
      } else {
          done();
      }
      if (commitQ && commitQ.whenDone) {
          commitQ.whenDone(done);
      } else {
          done();
      }
  }

  invalidateLiquifySession() {
      liquify.invalidateLiquifySession(this);
  }

  _resetInteractionState(options = {}) {
      const cancelActive = options.cancelActive !== false;
      if (cancelActive && this.isDrawing) {
          try { this._cancelStroke(); } catch (_) {}
      } else if (this.liquifyStroke) {
          if (this.liquifyStroke.lazyRafId) {
              cancelAnimationFrame(this.liquifyStroke.lazyRafId);
          }
          this.liquifyStroke = null;
          if (this.gpuRenderer && this.gpuRenderer.liquifySolver && this.gpuRenderer.liquifySolver.active) {
              this.gpuRenderer.liquifySolver.cancel(this);
          }
      }
      if (cancelActive) {
          this.lazyMouse?.cancelStroke?.();
          cancelSumiStroke(this);
          cancelOilPaintStroke(this);
          cancelEraserStroke(this);
          cancelMainBrushStroke(this);
          cancelWireframeStroke(this);
      }
      this._cancelPendingHoverUpdate();
      this._clearActiveMoveQueue();
      if (this._pinDragRafId) {
          cancelAnimationFrame(this._pinDragRafId);
          this._pinDragRafId = null;
      }
      this.isDraggingPin = null;
      this._hideGpuBrushCursor();
      if (this.activePointers) this.activePointers.clear();
      if (this._pointerTimes) this._pointerTimes.clear();
      this._activeStrokePointerId = null;
      this._activeStrokePointerType = null;
      this.isDrawing = false;
      this.isPanning = false;
      this.isZooming = false;
      this.isGesture = false;
      this._gestureLockedUntilRelease = false;
      this.isMouseDown = false;
      this.lastPos = null;
      this.lassoPath = null;
      this.lassoStrokeMode = null;
      this._gizmoDrag = null;
      this._transformStateBeforeDrag = null;
      this.shiftOrigin = null;
      this.shiftLockAxis = null;
      this.keys = {};
      this.heldCodes = {};
      this._updateCursor();
  }

  _isActionKeyHeld(actionId, e = null) {
      const kb = this.app?.keybinds;
      if (kb && typeof kb.isActionHeld === 'function') {
          return kb.isActionHeld(actionId, this.keys, this.heldCodes, e);
      }
      if (actionId === 'view_pan_drag') return Boolean(this.keys[' ']);
      if (actionId === 'view_zoom_drag') return Boolean(this.keys['z']);
      if (actionId === 'view_rotate_drag') return Boolean(this.keys['r']);
      if (actionId === 'sel_drag_opacity') return Boolean(this.keys['t']);
      if (actionId === 'eyedropper_hold' || actionId === 'lasso_sub_hold' || actionId === 'gizmo_scale_nonuniform') return Boolean(this.keys['alt'] || e?.altKey);
      if (actionId === 'stroke_axis_lock' || actionId === 'lasso_add_hold' || actionId === 'gizmo_rotate_snap' || actionId === 'ref_move_scale_drag') return Boolean(this.keys['shift'] || e?.shiftKey);
      if (actionId === 'sel_move_ctrl_drag') return Boolean(this.keys['control'] || this.keys['meta'] || e?.ctrlKey || e?.metaKey);
      if (actionId === 'ref_move_rotate_drag') return Boolean(this.keys['alt'] || this.keys['control'] || this.keys['meta'] || e?.altKey || e?.ctrlKey || e?.metaKey);
      return false;
  }

  _matchesWheelAction(actionId, e) {
      const kb = this.app?.keybinds;
      if (kb && typeof kb.matchesWheel === 'function') {
          return kb.matchesWheel(actionId, e, this.keys, this.heldCodes);
      }
      return Boolean(e && e.ctrlKey);
  }

  _releaseCachedCanvases() {
      const clearCanvasRef = (c) => {
          if (c && typeof c.width === 'number') {
              c.width = 0;
              c.height = 0;
          }
      };
      if (this._tipColorCache) {
          clearCanvasRef(this._tipColorCache.canvas || this._tipColorCache);
          this._tipColorCache = null;
          this._tipColorCtx = null;
      }
      if (this._reliefCache) {
          clearCanvasRef(this._reliefCache.shadow);
          clearCanvasRef(this._reliefCache.highlight);
          clearCanvasRef(this._reliefCache);
          this._reliefCache = null;
          this._reliefCtx = null;
      }
      if (this._masterReliefCache) {
          clearCanvasRef(this._masterReliefCache.shadow);
          clearCanvasRef(this._masterReliefCache.highlight);
          clearCanvasRef(this._masterReliefCache);
          this._masterReliefCache = null;
          this._masterReliefCtx = null;
      }
      if (this.scratchCanvas) { clearCanvasRef(this.scratchCanvas); this.scratchCanvas = null; this.scratchCtx = null; }
      if (this._stampScratchCanvas) { clearCanvasRef(this._stampScratchCanvas); this._stampScratchCanvas = null; this._stampScratchCtx = null; }
      if (this._gpuDashCacheCanvas) {
          const clearedDashCanvas = this._gpuDashCacheCanvas;
          clearCanvasRef(clearedDashCanvas);
          this._gpuDashCacheCanvas = null;
          this._gpuDashCacheCtx = null;
          this._gpuDashCacheKey = '';
          if (this._gpuBrushCursor && (
              this._gpuBrushCursor.tipCanvas === clearedDashCanvas ||
              (this._gpuBrushCursor.mode === 0 && this._gpuBrushCursor.precolored)
          )) {
              this._gpuBrushCursor.tipCanvas = null;
              this._gpuBrushCursor.tipKey = '';
          }
      }
      if (this.cursorOverlay) {
          this.cursorOverlay.releaseCaches();
      }
      if (!this.activeSelectionPath && !(this.floatingSelection && this.floatingSelection.sourcePath)) {
          if (this._tempMaskCanvas) { clearCanvasRef(this._tempMaskCanvas); this._tempMaskCanvas = null; }
          this._cachedSelectionPath2D = null;
          this._outlineCacheKey = null;
          this._outlineBBox = null;
      }
  }

  _postStrokeLightweightCleanup() {
      if (this.isDrawing) return;
      if (this.gpuRenderer && typeof this.gpuRenderer.pollCompletedFrames === 'function') {
          this.gpuRenderer.pollCompletedFrames();
      }
      const bType = this.brush?.type;
      const usesStrokeOverlay = (
          (bType === TOOLS.BRUSH && !this.useGpuMainBrush) ||
          (bType === TOOLS.WIREFRAME && !this.useGpuWireframe) ||
          bType === TOOLS.LASSO
      );
      if (!usesStrokeOverlay && this.gpuRenderer?.gl && !this.gpuRenderer.gl.isContextLost()) {
          const gl = this.gpuRenderer.gl;
          this.chunks.forEach(chunk => {
              if (!chunk.gpuStrokeActive && chunk.gpuStrokeTexture) {
                  try { gl.deleteTexture(chunk.gpuStrokeTexture); } catch (_) {}
                  chunk.gpuStrokeTexture = null;
                  chunk.gpuStrokeDirty = false;
                  chunk.gpuStrokeNeedsClear = false;
              }
          });
      }
      this._strokeCleanupCounter = (this._strokeCleanupCounter || 0) + 1;
      if (this._strokeCleanupCounter >= 6) {
          this._strokeCleanupCounter = 0;
          try { trimBackupPool(this, 48 * 1024 * 1024); } catch (_) {}
          if (this.gpuRenderer) {
              if (!this.activeSelectionPath && !(this.floatingSelection && this.floatingSelection.sourcePath)) {
                  this.gpuRenderer.clearSelectionMaskCache?.();
              }
              const opts = { aggressive: false };
              this.gpuRenderer.airSolver?.trimPooledResources?.(opts);
              this.gpuRenderer.fluidSolver?.trimPooledResources?.(opts);
              this.gpuRenderer.oilSolver?.trimPooledResources?.(opts);
              this.gpuRenderer.smudgeSolver?.trimPooledResources?.(opts);
              this.gpuRenderer.liquifySolver?.trimPooledResources?.(opts);
              this.gpuRenderer.sumiSolver?.trimPooledResources?.(opts);
              this.gpuRenderer.eraserSolver?.trimPooledResources?.(opts);
              this.gpuRenderer.mainBrushSolver?.trimPooledResources?.(opts);
              this.gpuRenderer.wireframeSolver?.trimPooledResources?.(opts);
              this.gpuRenderer.dryBrushSolver?.trimPooledResources?.(opts);
              this.gpuRenderer.commitQueue?.trimPooledResources?.(opts);
          }
      }
  }

  flushTransientToolResources() {
      if (this.isDrawing) return false;
      this._clearActiveMoveQueue();
      this._strokeCleanupCounter = 0;
      if (this.gpuRenderer && typeof this.gpuRenderer.pollCompletedFrames === 'function') {
          this.gpuRenderer.pollCompletedFrames();
      }
      if (this.clearAllOffscreenCanvases) {
          this.clearAllOffscreenCanvases();
      }
      try { trimBackupPool(this, 24 * 1024 * 1024); } catch (_) {}

      const gl = this.gpuRenderer?.gl && !this.gpuRenderer.gl.isContextLost() ? this.gpuRenderer.gl : null;
      this.chunks.forEach(chunk => {
          if (chunk.strokeCanvas && !chunk.gpuStrokeActive) {
              chunk.strokeCanvas.width = 0;
              chunk.strokeCanvas.height = 0;
              chunk.strokeCanvas = null;
              chunk.strokeCtx = null;
          }
          if (chunk.gpuStrokeTexture && !chunk.gpuStrokeActive && gl) {
              try { gl.deleteTexture(chunk.gpuStrokeTexture); } catch (_) {}
              chunk.gpuStrokeTexture = null;
              chunk.gpuStrokeDirty = false;
              chunk.gpuStrokeNeedsClear = false;
          }
      });

      this._releaseCachedCanvases();
      if (this.gpuRenderer && typeof this.gpuRenderer.flushTransientResources === 'function') {
          this.gpuRenderer.flushTransientResources({ aggressive: false });
      }
      return true;
  }

  flushRuntimeResources(options = {}) {
      if (this.isDrawing) return false;
      const reason = options.reason || 'manual';
      const aggressive = options.aggressive !== undefined ? !!options.aggressive : (reason !== 'tool_change');
      const compactRedo = !!options.compactRedo;

      this.flushPendingGpuCommits({ keepSumiSession: true });

      const liq = this.gpuRenderer?.liquifySolver;
      if (!liq || !liq.active) {
          this.invalidateLiquifySession();
          if (this.liquifyStroke) {
              if (this.liquifyStroke.lazyRafId) cancelAnimationFrame(this.liquifyStroke.lazyRafId);
              this.liquifyStroke = null;
          }
          if (wasmCore && wasmCore.ready && typeof wasmCore.liquifyEndAllSessions === 'function') {
              try { wasmCore.liquifyEndAllSessions(); } catch (_) {}
          }
      }

      try { flushAirCaches(this, this.currentProjectId, { keepWetCache: true }); } catch (_) {}
      try { flushFluidCaches(this); } catch (_) {}
      if (!this.activeOilBrush) {
          try { flushOilCaches(this); } catch (_) {}
      }
      try { flushSmudgeCaches(this); } catch (_) {}
      const sumi = this.gpuRenderer?.sumiSolver;
      if (!sumi || !sumi.active) {
          try { flushSumiCaches(this); } catch (_) {}
      }
      try { flushEraserCaches(this); } catch (_) {}
      try { flushMainBrushCaches(this); } catch (_) {}

      if (this.clearAllOffscreenCanvases) {
          this.clearAllOffscreenCanvases();
      }
      try { clearBackupPool(this); } catch (_) {}

      this.chunks.forEach(chunk => {
          if (chunk.strokeCanvas && !chunk.gpuStrokeActive) {
              chunk.strokeCanvas.width = 0;
              chunk.strokeCanvas.height = 0;
              chunk.strokeCanvas = null;
              chunk.strokeCtx = null;
          }
          if (chunk.gpuStrokeTexture && !chunk.gpuStrokeActive && this.gpuRenderer?.gl) {
              try { this.gpuRenderer.gl.deleteTexture(chunk.gpuStrokeTexture); } catch (_) {}
              chunk.gpuStrokeTexture = null;
          }
      });

      this._releaseCachedCanvases();

      if (this.gpuRenderer && typeof this.gpuRenderer.flushTransientResources === 'function') {
          this.gpuRenderer.flushTransientResources({ aggressive });
      }

      if (compactRedo && typeof this.compact === 'function') {
          try { this.compact(); } catch (_) {}
      }
      return true;
  }

  resetEngineState(prevProjId = null) {
      this.flushPendingGpuCommits();
      this.invalidateLiquifySession();
      if (this.liquifyStroke) {
          if (this.liquifyStroke.lazyRafId) {
              cancelAnimationFrame(this.liquifyStroke.lazyRafId);
          }
          this.liquifyStroke = null;
      }
      this.lazyMouse?.cancelStroke?.();
      this._resetInteractionState({ cancelActive: false });
      flushAirCaches(this, prevProjId);
      flushFluidCaches(this);
      flushOilCaches(this);
      flushSmudgeCaches(this);
      flushSumiCaches(this);
      flushEraserCaches(this);
      flushMainBrushCaches(this);
      if (wasmCore && wasmCore.ready && typeof wasmCore.liquifyEndAllSessions === 'function') {
          try { wasmCore.liquifyEndAllSessions(); } catch (_) {}
      }
      if (this.gpuRenderer) {
          this.gpuRenderer.flushProjectResources(prevProjId);
      }
      if (this.clearAllOffscreenCanvases) {
          this.clearAllOffscreenCanvases();
      }
      this._releaseCachedCanvases();
      if (this._tempMaskCanvas) { this._tempMaskCanvas.width = 0; this._tempMaskCanvas.height = 0; this._tempMaskCanvas = null; }
      this._cachedSelectionPath2D = null;
      this._outlineCacheKey = null;
      this._outlineBBox = null;

      // Clear chunks from DOM and reset
      this.chunks.forEach(chunk => {
          if (chunk.isAttached && chunk.element && chunk.element.parentNode) {
              chunk.element.remove();
          }
          chunk.canvases.forEach(c => {
              c.width = 0;
              c.height = 0;
          });
          if (chunk.strokeCanvas) {
              chunk.strokeCanvas.width = 0;
              chunk.strokeCanvas.height = 0;
          }
      });
      this.chunks.clear();
      this.dirtyChunks.clear();
      if (this.offscreenDirty) this.offscreenDirty.clear();

      // Clear ref images from DOM
      this.referenceImages.forEach(ref => {
          if (ref.element && ref.element.parentNode) {
              ref.element.remove();
          }
          if (ref.img) {
              ref.img.src = '';
          }
      });
      this.referenceImages = [];
      this.selectedRefIndex = -1;
      this.refsDirty = false;
      this.pan = { x: 0, y: 0 };
      this.zoom = 1.0;
      
      // DISPOSE OF HISTORY AND REDO STACKS PROPERLY TO PREVENT LEAKS OF GPU/RAM RESIDENT CANVAS BODIES!
      this._clearStack(this.history);
      this._clearStack(this.redoStack);
      this._clearStack(this.transformHistory);
      this._clearStack(this.transformRedoHistory);
      clearBackupPool(this);
      this._lastSavedHistoryAction = undefined;
      this._lastSavedHistoryProjId = null;
      this._lastSavedHistoryLen = -1;

      this.history = [];
      this.redoStack = [];
      this.transformHistory = [];
      this.transformRedoHistory = [];

      if (this.floatingSelection) {
          if (this.floatingSelection.canvas) {
              this.floatingSelection.canvas.width = 1;
              this.floatingSelection.canvas.height = 1;
              this.floatingSelection.canvas = null;
          }
          this.floatingSelection = null;
      }
      this.activeSelectionPath = null;
      this.lassoPath = null;
      this.exportRect = null;
      this.isExportMode = false;
      this._cancelSelectionViz();
      this._drawSelectionViz();
      this.activeLayer = 2; // Default to layer 2
      this.layerSettings = Array.from({ length: LAYERS_COUNT }, (_, i) => this.createDefaultLayerSetting(i));
      this.layerSettingsDirty = false;
      this.layerOrderDirty = false;
      if (this.gpuRenderer) {
          this.gpuRenderer.requestRender();
      }
  }

  getDefaultLayerName(index) {
    return index === 0 ? 'IMG REF' : `PAINT ${index}`;
  }

  createDefaultLayerSetting(index) {
    return {
      id: index,
      name: this.getDefaultLayerName(index),
      alphaLock: false,
      visible: true,
      opacity: 1.0,
      bw: false,
      // Reserved slots for future layer injections (blend modes, channels, debug views, hierarchy)
      blendMode: 'normal',
      channels: { r: true, g: true, b: true, a: true },
      debugView: 'composite',
      parentId: null,
      maskLayerId: null
    };
  }

  normalizeLayerSetting(raw, index) {
    const def = this.createDefaultLayerSetting(index);
    if (!raw || typeof raw !== 'object') return def;
    const rawName = typeof raw.name === 'string' ? raw.name.trim().slice(0, 24) : '';
    const opNum = Number(raw.opacity);
    const opacity = Number.isFinite(opNum) ? Math.max(0, Math.min(1, opNum)) : 1.0;
    const rawCh = raw.channels && typeof raw.channels === 'object' ? raw.channels : null;
    return {
      ...def,
      name: rawName || def.name,
      alphaLock: !!raw.alphaLock,
      visible: raw.visible !== undefined ? !!raw.visible : true,
      opacity,
      bw: !!raw.bw,
      blendMode: typeof raw.blendMode === 'string' ? raw.blendMode : 'normal',
      channels: rawCh ? {
        r: rawCh.r !== false,
        g: rawCh.g !== false,
        b: rawCh.b !== false,
        a: rawCh.a !== false
      } : def.channels,
      debugView: typeof raw.debugView === 'string' ? raw.debugView : 'composite',
      parentId: raw.parentId ?? null,
      maskLayerId: raw.maskLayerId ?? null
    };
  }

  serializeLayerSettings() {
    return Array.from({ length: LAYERS_COUNT }, (_, i) => {
      const s = this.normalizeLayerSetting(this.layerSettings?.[i], i);
      return {
        id: i,
        name: s.name,
        alphaLock: s.alphaLock,
        visible: s.visible,
        opacity: s.opacity,
        bw: s.bw,
        blendMode: s.blendMode,
        channels: { ...s.channels },
        debugView: s.debugView,
        parentId: s.parentId,
        maskLayerId: s.maskLayerId
      };
    });
  }

  setLayerSettingsState(savedList, options = {}) {
    const arr = Array.isArray(savedList) ? savedList : [];
    this.layerSettings = Array.from({ length: LAYERS_COUNT }, (_, i) => this.normalizeLayerSetting(arr[i], i));
    if (options.markDirty) {
      this.layerSettingsDirty = true;
    } else if (options.markDirty === false) {
      this.layerSettingsDirty = false;
    }
    const useGPU = !!(this.gpuRenderer && this.gpuRenderer.supported);
    if (!useGPU) {
      for (let i = 0; i < LAYERS_COUNT; i++) {
        this._syncLayerDomStyle(i);
      }
    }
    this.gpuRenderer?.invalidateFloatingBgCache?.();
    if (!options.skipRefresh) {
      this.refresh();
    }
  }

  getLayerName(index) {
    const ls = this.layerSettings?.[index];
    const name = typeof ls?.name === 'string' ? ls.name.trim() : '';
    return name || this.getDefaultLayerName(index);
  }

  setLayerName(index, name, options = {}) {
    if (!this.layerSettings?.[index]) return '';
    const trimmed = typeof name === 'string' ? name.trim().slice(0, 24) : '';
    const nextName = trimmed || this.getDefaultLayerName(index);
    if (this.layerSettings[index].name !== nextName) {
      this.layerSettings[index].name = nextName;
      if (options.markDirty !== false) {
        this.layerSettingsDirty = true;
      }
    }
    return nextName;
  }

  _syncLayerDomStyle(index) {
    const ls = this.layerSettings?.[index];
    if (!ls) return;
    const opacityVal = ls.opacity !== undefined ? ls.opacity : 1.0;
    const filterVal = ls.bw ? 'grayscale(100%)' : '';
    const dispVal = ls.visible ? 'block' : 'none';
    if (index === 0 && this.refLayer) {
      this.refLayer.style.display = dispVal;
      this.refLayer.style.opacity = String(opacityVal);
      this.refLayer.style.filter = filterVal;
    }
    this.chunks.forEach(chunk => {
      const canv = chunk.canvases?.[index];
      if (!canv) return;
      canv.style.display = dispVal;
      canv.style.opacity = String(opacityVal);
      canv.style.filter = filterVal;
    });
  }

  setLayerOpacity(index, opacity, options = {}) {
    if (!this.layerSettings?.[index]) return 1.0;
    const clamped = Math.max(0, Math.min(1, Number(opacity) || 0));
    this.layerSettings[index].opacity = clamped;
    if (options.markDirty !== false) {
      this.layerSettingsDirty = true;
    }
    if (this.gpuRenderer && this.gpuRenderer.supported) {
      this.gpuRenderer.invalidateFloatingBgCache?.();
      this.gpuRenderer.requestRender();
    } else {
      this._syncLayerDomStyle(index);
    }
    return clamped;
  }

  setLayerBW(index, bw, options = {}) {
    if (!this.layerSettings?.[index]) return false;
    const next = !!bw;
    this.layerSettings[index].bw = next;
    if (options.markDirty !== false) {
      this.layerSettingsDirty = true;
    }
    if (this.gpuRenderer && this.gpuRenderer.supported) {
      this.gpuRenderer.invalidateFloatingBgCache?.();
      this.gpuRenderer.requestRender();
    } else {
      this._syncLayerDomStyle(index);
    }
    return next;
  }

  setCanvasValueCheck(enabled) {
    this.valueCheck = !!enabled;
    if (this.gpuRenderer && this.gpuRenderer.supported) {
      this.gpuRenderer.invalidateFloatingBgCache?.();
      this.gpuRenderer.requestRender();
    } else if (this.canvasWrapper) {
      this.canvasWrapper.style.filter = this.valueCheck ? 'grayscale(100%)' : '';
    }
    return this.valueCheck;
  }

  getLayerStats(index) {
    if (index === 0) {
      return {
        isRef: true,
        refCount: this.referenceImages ? this.referenceImages.length : 0,
        chunks: 0,
        memKB: 0
      };
    }
    let activeChunks = 0;
    let totalBytes = 0;
    this.chunks.forEach((chunk) => {
      if (!chunk || !chunk.canvases) return;
      if (chunk.isEmpty && chunk.isEmpty[index]) return;
      const cv = chunk.canvases[index];
      if (!cv || cv.width <= 0 || cv.height <= 0) return;
      activeChunks++;
      totalBytes += cv.width * cv.height * 4;
    });
    return {
      isRef: false,
      refCount: 0,
      chunks: activeChunks,
      memKB: Math.round(totalBytes / 1024)
    };
  }

  normalizeLayerOrder(order) {
    const fallback = Array.from({ length: LAYERS_COUNT }, (_, i) => i);
    if (!Array.isArray(order) || order.length !== LAYERS_COUNT) return fallback;
    const seen = new Set();
    const clean = [];
    for (let i = 0; i < order.length; i++) {
      const n = Number(order[i]);
      if (!Number.isInteger(n) || n < 0 || n >= LAYERS_COUNT || seen.has(n)) {
        return fallback;
      }
      seen.add(n);
      clean.push(n);
    }
    return clean;
  }

  getLayerOrder() {
    if (!Array.isArray(this.layerOrder) || this.layerOrder.length !== LAYERS_COUNT) {
      this.layerOrder = Array.from({ length: LAYERS_COUNT }, (_, i) => i);
    }
    return this.layerOrder;
  }

  setLayerOrder(newOrder, options = {}) {
    const normalized = this.normalizeLayerOrder(newOrder);
    const prev = this.getLayerOrder();
    const changed = normalized.some((v, idx) => v !== prev[idx]);
    this.layerOrder = normalized;

    if (options.markDirty && changed) {
      this.layerOrderDirty = true;
    } else if (options.markDirty === false) {
      this.layerOrderDirty = false;
    }

    const useGPU = !!(this.gpuRenderer && this.gpuRenderer.supported);
    if (!useGPU) {
      this.chunks.forEach(chunk => {
        if (!chunk.element || !chunk.canvases) return;
        for (let oi = 0; oi < normalized.length; oi++) {
          const l = normalized[oi];
          const canv = chunk.canvases[l];
          if (canv) chunk.element.appendChild(canv);
        }
        if (chunk.strokeCanvas && chunk.strokeCanvas.parentNode === chunk.element) {
          this._positionStrokeCanvasInDomChunk(chunk);
        }
      });
      if (this.refLayer && this.boardContainer && this.canvasWrapper) {
        const refIdx = normalized.indexOf(0);
        const firstPaintIdx = normalized.findIndex(l => l > 0);
        if (firstPaintIdx !== -1 && refIdx > firstPaintIdx) {
          this.canvasWrapper.appendChild(this.refLayer);
        } else {
          this.canvasWrapper.insertBefore(this.refLayer, this.boardContainer);
        }
      }
    }

    this.gpuRenderer?.invalidateFloatingBgCache?.();
    if (!options.skipRefresh) {
      this.refresh();
    }
    return changed;
  }

  _computeTipMarqueeRect(drag) {
    if (!drag) return null;
    const dx = drag.curX - drag.startX;
    const dy = drag.curY - drag.startY;
    if (drag.shiftKey) {
      return {
        left: Math.min(drag.startX, drag.curX),
        top: Math.min(drag.startY, drag.curY),
        width: Math.abs(dx),
        height: Math.abs(dy)
      };
    }
    const side = Math.max(Math.abs(dx), Math.abs(dy));
    return {
      left: dx >= 0 ? drag.startX : drag.startX - side,
      top: dy >= 0 ? drag.startY : drag.startY - side,
      width: side,
      height: side
    };
  }

  _updateTipMarqueeReticle() {
    if (!this.captureReticle) return;
    const rect = this._computeTipMarqueeRect(this._tipCaptureDrag);
    if (!rect || !this.isCapturingTip) {
      this.captureReticle.style.display = 'none';
      this.captureReticle.style.width = '0px';
      this.captureReticle.style.height = '0px';
      return;
    }
    this.captureReticle.style.display = 'block';
    this.captureReticle.style.left = `${rect.left}px`;
    this.captureReticle.style.top = `${rect.top}px`;
    this.captureReticle.style.width = `${rect.width}px`;
    this.captureReticle.style.height = `${rect.height}px`;
  }

  cancelTipCapture() {
    this.isCapturingTip = false;
    this._tipCaptureDrag = null;
    if (this.captureReticle) {
      this.captureReticle.style.display = 'none';
      this.captureReticle.style.width = '0px';
      this.captureReticle.style.height = '0px';
    }
    this._updateCursor();
  }

  captureMarqueeArea(screenLeft, screenTop, screenW, screenH) {
    const sw = Math.max(1, screenW);
    const sh = Math.max(1, screenH);
    this.flushPendingGpuCommits();

    const containerRect = this.getContainerRect();
    const x0 = screenLeft - containerRect.left;
    const y0 = screenTop - containerRect.top;

    // Determine working resolution up to 1024px along max side while capturing high-detail world crops
    const zoom = Math.max(0.05, this.zoom || 1);
    const worldSpanMax = Math.max(sw, sh) / zoom;
    const capMax = Math.min(1024, Math.max(256, Math.round(worldSpanMax)));
    const scaleToWork = capMax / Math.max(sw, sh);
    const capW = Math.max(1, Math.round(sw * scaleToWork));
    const capH = Math.max(1, Math.round(sh * scaleToWork));

    const workCanvas = document.createElement('canvas');
    workCanvas.width = capW;
    workCanvas.height = capH;
    const wctx = workCanvas.getContext('2d', { willReadFrequently: true });
    wctx.imageSmoothingEnabled = true;
    wctx.imageSmoothingQuality = 'high';

    const tl = this._screenToWorld(x0, y0);
    const tr = this._screenToWorld(x0 + sw, y0);
    const bl = this._screenToWorld(x0, y0 + sh);
    const br = this._screenToWorld(x0 + sw, y0 + sh);
    const minWX = Math.min(tl.wx, tr.wx, bl.wx, br.wx);
    const maxWX = Math.max(tl.wx, tr.wx, bl.wx, br.wx);
    const minWY = Math.min(tl.wy, tr.wy, bl.wy, br.wy);
    const maxWY = Math.max(tl.wy, tr.wy, bl.wy, br.wy);

    const cx = Math.floor(containerRect.width / 2);
    const cy = Math.floor(containerRect.height / 2);
    const px = cx + Math.round(this.pan.x);
    const py = cy + Math.round(this.pan.y);

    wctx.save();
    wctx.scale(scaleToWork, scaleToWork);
    wctx.translate(px - x0, py - y0);
    wctx.rotate(this.rotation);
    wctx.scale(this.isMirrored ? -this.zoom : this.zoom, this.zoom);

    const layerOrder = this.getLayerOrder();
    this.chunks.forEach(chunk => {
      const chunkX = this.isStatic ? -this.staticWidth / 2 : chunk.cx * this.chunkSize;
      const chunkY = this.isStatic ? -this.staticHeight / 2 : chunk.cy * this.chunkSize;
      const chunkW = this.isStatic ? this.staticWidth : this.chunkSize;
      const chunkH = this.isStatic ? this.staticHeight : this.chunkSize;

      if (chunkX < maxWX && chunkX + chunkW > minWX &&
          chunkY < maxWY && chunkY + chunkH > minWY) {
        for (let oi = 0; oi < layerOrder.length; oi++) {
          const i = layerOrder[oi];
          if (i <= 0) continue;
          const ls = this.layerSettings?.[i];
          if (ls && ls.visible === false) continue;
          wctx.save();
          wctx.globalAlpha = ls ? (ls.opacity ?? 1) : 1;
          if (ls && ls.bw && 'filter' in wctx) {
            wctx.filter = 'grayscale(100%)';
          }
          const canv = chunk.canvases[i];
          if (canv) {
            wctx.drawImage(canv, 0, 0, canv.width, canv.height, chunkX, chunkY, chunkW, chunkH);
          }
          wctx.restore();
        }
      }
    });
    wctx.restore();

    const fitted = buildTipCanvasFromSource(workCanvas, 'raw');
    if (!fitted) return workCanvas;
    const fctx = fitted.getContext('2d', { willReadFrequently: true });
    const imageData = fctx.getImageData(0, 0, 128, 128);
    const data = imageData.data;
    if (!wasmCore.rgbaToTipMask(data)) {
      for (let i = 0; i < data.length; i += 4) {
        const grayscale = (data[i] + data[i + 1] + data[i + 2]) / 3;
        const alpha = 255 - grayscale;
        data[i] = 0; data[i + 1] = 0; data[i + 2] = 0;
        data[i + 3] = Math.min(255, Math.round((alpha * data[i + 3]) / 255));
      }
    }
    fctx.putImageData(imageData, 0, 0);
    return fitted;
  }

  captureArea(screenX, screenY, size = 128) {
    return this.captureMarqueeArea(screenX - size * 0.5, screenY - size * 0.5, size, size);
  }

  _initEvents() {
    const isUiElement = (el) => {
        if (!(el instanceof Element)) return false;
        return Boolean(el.closest('.ui-panel, .tool-btn, .brutal-btn, .dots-btn, #top-bar, #top-bar-ref, #selection-mode-toolbar, #stencil-top-handle-bar, .stencil-corner-handle, .brutal-range, button, input, select, textarea, #recording-selection-box, .rec-handle, #modal-new-project, #modal-project-details, #project-context-menu, #modal-export, #modal-ref-editor, #modal-surface-creator, #modal-color-studio, #modal-layer-color, #modal-layer-branches, #modal-camera-editor'));
    };

    const countTouchPointers = () => {
        let count = 0;
        for (const p of this.activePointers.values()) {
            if (p.pointerType === 'touch') count++;
        }
        return count;
    };

    const hasPointerOfType = (pointerType) => {
        if (!pointerType) return false;
        for (const p of this.activePointers.values()) {
            if (p.pointerType === pointerType) return true;
        }
        return false;
    };

    const areAllActiveTouch = () => {
        if (this.activePointers.size === 0) return false;
        for (const p of this.activePointers.values()) {
            if (p.pointerType !== 'touch') return false;
        }
        return true;
    };

    const hasFreshNonMouse = (now, allowPenPrune = false) => {
        let found = false;
        for (const [id, p] of this.activePointers) {
            if (p.pointerType === 'mouse') continue;
            const ts = this._pointerTimes.get(id) || 0;
            if (p.pointerType === 'pen') {
                const staleMs = allowPenPrune ? (this.isDrawing ? 900 : 180) : (this.isDrawing ? 1500 : 350);
                if (now - ts > staleMs) {
                    this.activePointers.delete(id);
                    this._pointerTimes.delete(id);
                    continue;
                }
            } else if (p.pointerType === 'touch') {
                // Even if isGesture got stuck after dropped touchend/pointerup, expire stale touches
                const maxTouchIdleMs = this.isGesture ? 1800 : 1000;
                if (now - ts > maxTouchIdleMs) {
                    this.activePointers.delete(id);
                    this._pointerTimes.delete(id);
                    continue;
                }
            }
            found = true;
        }
        const touchesLeft = countTouchPointers();
        if (touchesLeft < 2 && this.isGesture) {
            this.isGesture = false;
        }
        if (touchesLeft === 0) {
            this._gestureLockedUntilRelease = false;
        }
        return found;
    };

    const clearTouchPointers = () => {
        for (const [id, p] of this.activePointers) {
            if (p.pointerType === 'touch') {
                this.activePointers.delete(id);
                this._pointerTimes.delete(id);
            }
        }
    };

    const pruneStalePointers = (eventPointerType = null, maxTouchAgeMs = Infinity) => {
        const now = performance.now();
        for (const [id, p] of this.activePointers) {
            const ts = this._pointerTimes.get(id) || 0;
            if (p.pointerType === 'touch') {
                if (now - ts > maxTouchAgeMs) {
                    this.activePointers.delete(id);
                    this._pointerTimes.delete(id);
                }
            } else if (!eventPointerType || p.pointerType === eventPointerType) {
                this.activePointers.delete(id);
                this._pointerTimes.delete(id);
            } else if (eventPointerType === 'mouse' && p.pointerType === 'pen') {
                if (now - ts > 150) {
                    this.activePointers.delete(id);
                    this._pointerTimes.delete(id);
                }
            } else if (eventPointerType === 'pen' && p.pointerType === 'mouse') {
                this.activePointers.delete(id);
                this._pointerTimes.delete(id);
            }
        }
        if (countTouchPointers() === 0) {
            this._gestureLockedUntilRelease = false;
        }
        if (this.activePointers.size === 0) {
            this.isGesture = false;
        }
    };

    const recoverOrphanedActiveState = (e) => {
        if (!e || e.buttons !== 0 || e.pointerType === 'touch') return false;
        const now = performance.now();
        const isSimulatedMouse = e.pointerType === 'mouse' && this.lastPenTouchTime && (now - this.lastPenTouchTime < 100);
        if (isSimulatedMouse) return false;

        pruneStalePointers(e.pointerType, 800);

        const activeTouchStillAlive = this._activeStrokePointerType === 'touch' && countTouchPointers() > 0;
        if (activeTouchStillAlive) return false;

        let recovered = false;
        if (this.isGesture || this._gestureLockedUntilRelease) {
            this.isGesture = false;
            this._gestureLockedUntilRelease = false;
            recovered = true;
        }
        if (this.isPanning || this.isZooming) {
            this._clearActiveMoveQueue();
            this.isPanning = false;
            this.isZooming = false;
            this.isMouseDown = false;
            this._activeStrokePointerId = null;
            this._activeStrokePointerType = null;
            this._updateCursor();
            recovered = true;
        }
        if (this.isDrawing) {
            this.isMouseDown = false;
            this._endStroke({ pointerType: e.pointerType, _skipLazyCoords: true, _cursorEvent: e });
            recovered = true;
        } else if (this.isMouseDown) {
            this._clearActiveMoveQueue();
            this.isMouseDown = false;
            this._activeStrokePointerId = null;
            this._activeStrokePointerType = null;
            recovered = true;
        }
        return recovered;
    };

    const handleContainerEnter = (e) => {
        if (e.buttons === 0 && e.pointerType !== 'touch') {
            recoverOrphanedActiveState(e);
        }
        this._updateCursor();
        this._updateBrushCursor(e);
    };

    this.container.addEventListener('pointerenter', handleContainerEnter);
    this.container.addEventListener('pointerover', (e) => {
        if (!isUiElement(e.target) && e.buttons === 0 && e.pointerType !== 'touch') {
            recoverOrphanedActiveState(e);
            this._updateBrushCursor(e);
        }
    });
    this.container.addEventListener('pointerleave', (e) => {
        if (!this.isDrawing && e.pointerType !== 'touch') {
            this._cancelPendingHoverUpdate();
            if (this.brushCursor) this.brushCursor.style.display = 'none';
            if (this.brushCrosshair) this.brushCrosshair.style.display = 'none';
            this._hideLiquifyCursor();
            this._hideGpuBrushCursor();
            clearGizmoHoverUI(this);
            this.stencilManager?.clearHoverUI?.();
        }
    });

    this.container.addEventListener('pointerdown', (e) => {
        this._cancelPendingHoverUpdate();
        if (!this.isDrawing && !this.isPanning && !this.isZooming && !this.isGesture) {
            this._clearActiveMoveQueue();
        }
        if (this.perfMonitor) this.perfMonitor.markInteraction();
        if (e.pointerType === 'pen' || e.pointerType === 'touch') {
            this.lastPenTouchTime = performance.now();
        }

        const targetEl = e.target instanceof Element ? e.target : null;

        // UI SHIELD: Ignore if hitting any UI element (must run BEFORE modifying focus!)
        if (targetEl && e.target !== this.container && isUiElement(targetEl)) {
            return;
        }

        // Ignore canvas presses while project load/switch is actively rebuilding chunks & engine state
        if (this._isLoadingProject) {
            if (e.cancelable) e.preventDefault();
            return;
        }

        // Activate container focus only if an input/textarea/select currently holds focus
        if (document.activeElement && document.activeElement !== document.body && document.activeElement !== this.container) {
            if (document.activeElement.matches('input, textarea, select, button')) {
                document.activeElement.blur();
            }
            if (typeof this.container.focus === 'function') {
                this.container.focus({ preventScroll: true });
            }
        } else if (!document.activeElement || document.activeElement === document.body) {
            if (typeof this.container.focus === 'function') {
                this.container.focus({ preventScroll: true });
            }
        }

        // Right click cancels active lasso selection
        if (e.button === 2) { 
            if (this.brush.type === TOOLS.LASSO && (this.isDrawing || (this.lassoPath && this.lassoPath.length > 0))) {
                if (e.cancelable) e.preventDefault();
                e.stopPropagation();
                this.isDrawing = false;
                this.lassoPath = null;
                this.lassoStrokeMode = null;
                this._selectionBeforeStroke = null;
                this.refresh();
                this._status('LASSO CANCELLED');
                this.activePointers.delete(e.pointerId);
                this._pointerTimes.delete(e.pointerId);
                this._activeStrokePointerId = null;
                this._activeStrokePointerType = null;
                this.isMouseDown = false;
                
                this._lassoJustCancelled = true;
                setTimeout(() => { this._lassoJustCancelled = false; }, 100);
                return;
            }
        }

        // Stop browser gestures, drag-outs, selection, especially for Alt-click and Windows Ink
        if (e.cancelable) e.preventDefault();

        const now = performance.now();
        // Prune stale non-mouse/abandoned pointers when real mouse clicks down
        if (e.pointerType === 'mouse') {
            for (const [id, p] of this.activePointers) {
                const ts = this._pointerTimes.get(id) || 0;
                if (p.pointerType === 'pen' && (!this.isDrawing || (now - ts > 250))) {
                    this.activePointers.delete(id);
                    this._pointerTimes.delete(id);
                } else if (p.pointerType === 'touch' && (now - ts > 600)) {
                    this.activePointers.delete(id);
                    this._pointerTimes.delete(id);
                }
            }
            if (countTouchPointers() === 0) {
                this._gestureLockedUntilRelease = false;
                this.isGesture = false;
            }
        } else if (e.pointerType === 'pen') {
            // Fresh stylus press replaces any leftover orphaned pen/mouse entries if not actively pinching
            for (const [id, p] of this.activePointers) {
                if (id !== e.pointerId && p.pointerType !== 'touch') {
                    this.activePointers.delete(id);
                    this._pointerTimes.delete(id);
                }
            }
        }
        
        // Prioritize non-mouse pointers (Pen/Touch)
        const hasNonMouse = hasFreshNonMouse(now, true);
        
        // If we have an active pen/touch right now, ignore simulated mouse downs
        if (hasNonMouse && e.pointerType === 'mouse') return;

        // Clear ANY leftover orphaned active stroke/pan/zoom before starting a new stroke
        // (including orphaned touch state when no touch pointers remain).
        if (
            e.pointerType !== 'touch' &&
            (this.isDrawing || this.isPanning || this.isZooming) &&
            (this._activeStrokePointerType !== 'touch' || countTouchPointers() === 0)
        ) {
            this.isMouseDown = false;
            if (this.isDrawing) {
                this._endStroke({ pointerType: e.pointerType, _skipLazyCoords: true, _cursorEvent: e });
            } else {
                this._clearActiveMoveQueue();
                this.isPanning = false;
                this.isZooming = false;
                this._activeStrokePointerId = null;
                this._activeStrokePointerType = null;
                this._updateCursor();
            }
        }
        
        // If this is a pen/touch down, clear any ghost mouse pointers
        if (e.pointerType !== 'mouse') {
            for (const [id, p] of this.activePointers) {
                if (p.pointerType === 'mouse') {
                    this.activePointers.delete(id);
                    this._pointerTimes.delete(id);
                }
            }
        }

        // If no touches remain before this press, clear any prior pinch lock
        if (e.pointerType === 'touch' && countTouchPointers() === 0) {
            this._gestureLockedUntilRelease = false;
            this.isGesture = false;
        }

        this.activePointers.set(e.pointerId, e);
        this._pointerTimes.set(e.pointerId, now);

        const hasPen = hasPointerOfType('pen');
        const touchCount = countTouchPointers();

        // IF we have a pen, IGNORE ALL touch pointers in the map (and from event)
        if (hasPen && e.pointerType === 'touch') {
            this.activePointers.delete(e.pointerId);
            this._pointerTimes.delete(e.pointerId);
            return;
        }

        if (hasPen) {
            // Pen always takes full priority over gestures and touches
            this.isGesture = false;
            this._gestureLockedUntilRelease = false;
            for (const [id, p] of this.activePointers) {
                if (p.pointerType !== 'pen') {
                    this.activePointers.delete(id);
                    this._pointerTimes.delete(id);
                }
            }
            if (e.pointerType !== 'pen') return;
        } else if (touchCount > 1 && areAllActiveTouch()) {
            // Multi-touch pinch/pan/rotate: cancel any accidental initial finger mark instead of committing stray lines
            this._gestureLockedUntilRelease = true;
            if (this.isDrawing) {
                const isEarlyPinchTouch = (this._activeStrokePointerType === 'touch') &&
                    ((now - (this._strokeStartTime || 0) < 600) || !this.strokePoints || this.strokePoints.length <= 20);
                if (isEarlyPinchTouch) {
                    this._cancelStroke();
                } else {
                    this._endStroke();
                }
            }
            this.isPanning = false;
            this.isZooming = false;
            this.isMouseDown = false;
            this._activeStrokePointerId = null;
            this._activeStrokePointerType = null;
            this.isGesture = true;
            this._initGesture();
            return;
        } else if (e.pointerType === 'touch' && (this.isGesture || this._gestureLockedUntilRelease)) {
            return;
        }

        if (this.isExportMode) {
            const m = this._getMousePos(e);
            const wx = this.isStatic ? Math.max(-this.staticWidth / 2, Math.min(this.staticWidth / 2, m.wx)) : m.wx;
            const wy = this.isStatic ? Math.max(-this.staticHeight / 2, Math.min(this.staticHeight / 2, m.wy)) : m.wy;
            this.exportStartPos = { x: wx, y: wy };
            this.exportRect = { x: wx, y: wy, w: 0, h: 0 };
            this.isDrawing = true;
            this._activeStrokePointerId = e.pointerId;
            this._activeStrokePointerType = e.pointerType;
            return;
        }

        if (this.isCapturingTip && e.button !== 1 && !this._isActionKeyHeld('view_pan_drag', e)) {
            this._tipCaptureDrag = {
                pointerId: e.pointerId,
                startX: e.clientX,
                startY: e.clientY,
                curX: e.clientX,
                curY: e.clientY,
                shiftKey: !!(e.shiftKey || this.keys['shift'])
            };
            this._updateTipMarqueeReticle();
            return;
        }

        this.isMouseDown = true;
        this._activeStrokePointerId = e.pointerId;
        this._activeStrokePointerType = e.pointerType;
        if (e.button === 1 || this._isActionKeyHeld('view_pan_drag', e)) { // Middle click or Pan Key
            this.isPanning = true;
            this.lastMousePos = { x: e.clientX, y: e.clientY };
            this._updateCursor();
            return;
        }
        this._startStroke(e);
    });

    // Block browser gestures and selection on the canvas
    this.container.addEventListener('selectstart', (e) => e.preventDefault());
    this.container.addEventListener('gesturestart', (e) => e.preventDefault());
    this.container.addEventListener('gesturechange', (e) => e.preventDefault());
    this.container.addEventListener('gestureend', (e) => e.preventDefault());

    window.addEventListener('pointermove', (e) => {
      const now = performance.now();
      this._lastPointerMoveTime = now;

      // Only suppress browser gestures while actively pressing/touching on canvas (keep hover intact for Windows Ink)
      const inCanvas = e.target === this.container || (e.target instanceof Node && this.container.contains(e.target));
      if (e.cancelable && inCanvas && !isUiElement(e.target) && (e.buttons > 0 || e.pointerType === 'touch')) e.preventDefault();
      if (this.perfMonitor) this.perfMonitor.markInteraction();

      // Update pen/touch activity timestamp only when actively pressed or touching, not passive pen hover
      if ((e.pointerType === 'pen' || e.pointerType === 'touch') && (e.buttons > 0 || e.pointerType === 'touch')) {
          this.lastPenTouchTime = now;
      }

      // Prune stale canvas pointers when no non-touch button is pressed
      if (e.buttons === 0 && e.pointerType !== 'touch') {
          this.activePointers.delete(e.pointerId);
          this._pointerTimes.delete(e.pointerId);
          recoverOrphanedActiveState(e);
      } else if (this.activePointers.has(e.pointerId)) {
          // Only update pointers that originated on the painting canvas (never track UI/Settings drags)
          this.activePointers.set(e.pointerId, e);
          this._pointerTimes.set(e.pointerId, now);
      }

      // Ignore simulated mouse events right after pen/touch press/release to prevent cursor teleportation
      const mouseSuppMs = (e.buttons === 0) ? 45 : 100;
      if (e.pointerType === 'mouse' && this.lastPenTouchTime && (now - this.lastPenTouchTime < mouseSuppMs)) {
          return;
      }

      // Ignore mouse moves over canvas ONLY if a genuinely fresh non-mouse canvas pointer is active right now
      const hasNonMouse = hasFreshNonMouse(now, e.pointerType === 'mouse' && e.buttons === 0);
      if (hasNonMouse && e.pointerType === 'mouse' && inCanvas && !isUiElement(e.target)) return;

      const hasPen = (e.pointerType === 'pen') || hasPointerOfType('pen');
      if (hasPen && e.pointerType === 'touch') {
          this.activePointers.delete(e.pointerId);
          this._pointerTimes.delete(e.pointerId);
          return;
      }

      if (e.pointerType === 'pen') {
          // Stylus pen active - cancel any gesture lock and remove touch pointers
          this.isGesture = false;
          this._gestureLockedUntilRelease = false;
          for (const [id, p] of this.activePointers) {
              if (p.pointerType !== 'pen') {
                  this.activePointers.delete(id);
                  this._pointerTimes.delete(id);
              }
          }
      }

      const touchCount = countTouchPointers();
      if (this.isGesture && touchCount >= 2 && !hasPen) {
          this._handleGesture();
          return;
      }

      if (this.isGesture || (this._gestureLockedUntilRelease && e.pointerType === 'touch')) {
          return;
      }

      if ((this.isDrawing || this.isPanning || this.isZooming) && this._activeStrokePointerId != null && e.pointerId !== this._activeStrokePointerId) {
          // Recover automatically if the previously active pointer disappeared without a pointerup
          const activeStillInMap = this.activePointers.has(this._activeStrokePointerId);
          if (!activeStillInMap && e.pointerType !== 'touch' && (this._activeStrokePointerType !== 'touch' || countTouchPointers() === 0)) {
              if (e.buttons === 0) {
                  recoverOrphanedActiveState(e);
              } else {
                  this.isMouseDown = false;
                  if (this.isDrawing) {
                      this._endStroke({ pointerType: e.pointerType, _skipLazyCoords: true, _cursorEvent: e });
                  } else {
                      this._clearActiveMoveQueue();
                      this.isPanning = false;
                      this.isZooming = false;
                      this._activeStrokePointerId = null;
                      this._activeStrokePointerType = null;
                      this._updateCursor();
                  }
              }
          } else {
              if (e.pointerType !== 'touch') {
                  this._handleHoverPointerMove(e);
              }
              return;
          }
      }

      if (this.isExportMode && this.isDrawing) {
          const m = this._getMousePos(e);
          const x1 = this.exportStartPos.x;
          const y1 = this.exportStartPos.y;
          const x2 = this.isStatic ? Math.max(-this.staticWidth / 2, Math.min(this.staticWidth / 2, m.wx)) : m.wx;
          const y2 = this.isStatic ? Math.max(-this.staticHeight / 2, Math.min(this.staticHeight / 2, m.wy)) : m.wy;
          
          this.exportRect = {
              x: Math.min(x1, x2),
              y: Math.min(y1, y2),
              w: Math.abs(x2 - x1),
              h: Math.abs(y2 - y1)
          };
          this._updateExportReticle();
          return;
      }
      if (this.isCapturingTip && this._tipCaptureDrag && e.pointerId === this._tipCaptureDrag.pointerId) {
          this._tipCaptureDrag.curX = e.clientX;
          this._tipCaptureDrag.curY = e.clientY;
          this._tipCaptureDrag.shiftKey = !!(e.shiftKey || this.keys['shift']);
          this._updateTipMarqueeReticle();
          return;
      }

      // Enqueue high-Hz active pointermove samples into a rAF-drained buffer (never submit WebGL draw commands synchronously on pointermove)
      const isRotatingNow = this._isActionKeyHeld('view_rotate_drag', e) && this.isMouseDown;
      const isActiveInteraction = this.isDrawing || this.isPanning || this.isZooming || isRotatingNow;
      if (!isActiveInteraction) {
          this._handleHoverPointerMove(e);
          return;
      }

      if (
          this.lazyMouse?.isDragging &&
          !this.isPanning &&
          !this.isZooming &&
          !isRotatingNow &&
          !this._isMovingSelection &&
          !this._stencilGizmoDrag &&
          !this._gizmoDrag &&
          !this.isExportMode &&
          !this._tipCaptureDrag
      ) {
          this.lazyMouse.onMoveEvent(e);
          this._handlePickerMove(e);
          this._updateBrushCursor(e);
          return;
      }

      const rawEvents = e.getCoalescedEvents ? e.getCoalescedEvents() : null;
      const events = (rawEvents && rawEvents.length > 0) ? rawEvents : [e];
      this._enqueueActiveMoveEvents(events, e);
    });

    // Hover fallback: if Windows Ink / Chromium pauses pointermove right after returning from Settings
    // or switching tablet-as-mouse mode, mousemove keeps the hover cursor alive and recovers stuck states.
    window.addEventListener('mousemove', (e) => {
        const now = performance.now();
        if (e.buttons === 0 && (this.isDrawing || this.isPanning || this.isZooming) && this._activeStrokePointerType !== 'touch') {
            const penSuppressionMs = (this._activeStrokePointerType === 'pen') ? 350 : 100;
            if (!this.lastPenTouchTime || (now - this.lastPenTouchTime > penSuppressionMs)) {
                recoverOrphanedActiveState({
                    pointerType: 'mouse',
                    buttons: 0,
                    clientX: e.clientX,
                    clientY: e.clientY,
                    target: e.target
                });
            }
        }
        if (this.isDrawing || this.isPanning || this.isZooming || this.isGesture) return;
        if (now - (this._lastPointerMoveTime || 0) <= 25) return;
        if (this.lastPenTouchTime && (now - this.lastPenTouchTime < 75)) return;
        this._handleHoverPointerMove(e);
    });

    // Mouseup fallback: if Chromium swallows pointerup when releasing off-window or during background flush
    window.addEventListener('mouseup', (e) => {
        if (e.button === 0 && e.buttons === 0 && (this.isDrawing || this.isPanning || this.isZooming) && this._activeStrokePointerType !== 'touch') {
            const now = performance.now();
            const penSuppressionMs = (this._activeStrokePointerType === 'pen') ? 350 : 80;
            if (this._activeStrokePointerType === 'mouse' || !this.lastPenTouchTime || (now - this.lastPenTouchTime > penSuppressionMs)) {
                recoverOrphanedActiveState({
                    pointerType: 'mouse',
                    buttons: 0,
                    clientX: e.clientX,
                    clientY: e.clientY,
                    target: e.target
                });
            }
        }
    });

    const endHandler = (e) => {
        this.activePointers.delete(e.pointerId);
        this._pointerTimes.delete(e.pointerId);
        
        if (e.pointerType === 'pen' || e.pointerType === 'touch') {
            this.lastPenTouchTime = performance.now();
        }
        
        const remainingTouch = countTouchPointers();
        if (remainingTouch < 2) {
            const wasGesture = this.isGesture;
            this.isGesture = false;
            if (wasGesture) {
                this.refresh();
            }
        }
        if (remainingTouch === 0) {
            this._gestureLockedUntilRelease = false;
        }

        if (this.isCapturingTip && this._tipCaptureDrag && e.pointerId === this._tipCaptureDrag.pointerId) {
            this._tipCaptureDrag.curX = e.clientX;
            this._tipCaptureDrag.curY = e.clientY;
            this._tipCaptureDrag.shiftKey = !!(e.shiftKey || this.keys['shift']);
            const rect = this._computeTipMarqueeRect(this._tipCaptureDrag);
            this._tipCaptureDrag = null;
            if (this.captureReticle) {
                this.captureReticle.style.display = 'none';
                this.captureReticle.style.width = '0px';
                this.captureReticle.style.height = '0px';
            }
            if (rect && rect.width >= 4 && rect.height >= 4) {
                const tip = this.captureMarqueeArea(rect.left, rect.top, rect.width, rect.height);
                this.isCapturingTip = false;
                this._updateCursor();
                if (this.onTipCaptured && tip) this.onTipCaptured(tip);
            }
            return;
        }

        const matchesActiveStroke = (this._activeStrokePointerId != null && e.pointerId === this._activeStrokePointerId);
        const fallbackEnd = (this._activeStrokePointerId == null && !this.isGesture && !this._gestureLockedUntilRelease);
        const orphanedNonTouchEnd = ((this.isDrawing || this.isPanning || this.isZooming) && e.pointerType !== 'touch' && this._activeStrokePointerType !== 'touch' && !hasPointerOfType(this._activeStrokePointerType));

        if (!matchesActiveStroke && !fallbackEnd && !orphanedNonTouchEnd) {
            if (e.pointerType === 'touch') {
                if (this.brushCursor) this.brushCursor.style.display = 'none';
                if (this.brushCrosshair) this.brushCrosshair.style.display = 'none';
            }
            return;
        }

        if (this.isExportMode && this.isDrawing) {
            this.isDrawing = false;
            this.isExportMode = false;
            this._activeStrokePointerId = null;
            this._activeStrokePointerType = null;
            this.container.classList.remove('export-mode');
            
            // Only trigger if selection has some area
            if (this.exportRect && this.exportRect.w > 4 && this.exportRect.h > 4) {
                if (this.onExportSelectionDone) this.onExportSelectionDone(this.exportRect);
            }
            this.exportRect = null;
            this._drawSelectionViz();
            return;
        }
        if (this.isPanning || this.isZooming || this.isDrawing || (this._isActionKeyHeld('view_rotate_drag', e) && this.isMouseDown)) {
            this._flushActiveMoveQueueSync();
        }
        this.isMouseDown = false;
        if (e.button === 1) {
            this.isPanning = false;
            this._activeStrokePointerId = null;
            this._activeStrokePointerType = null;
            this._updateCursor();
            return;
        }
        this._endStroke(e);
    };

    window.addEventListener('pointerup', endHandler);
    window.addEventListener('pointercancel', endHandler);

    // Touch-event fallback: ensures no abandoned touch pointers remain if browser swallows a pointerup/pointercancel
    const touchSafetyEnd = (e) => {
        if (!e.touches || e.touches.length === 0) {
            const wasGestureOrLocked = this.isGesture || this._gestureLockedUntilRelease;
            clearTouchPointers();
            this.isGesture = false;
            this._gestureLockedUntilRelease = false;
            if (this.isDrawing && this._activeStrokePointerType === 'touch') {
                this.isMouseDown = false;
                if (wasGestureOrLocked) {
                    this._cancelStroke();
                } else {
                    this._endStroke();
                }
            }
        }
    };
    window.addEventListener('touchend', touchSafetyEnd, { passive: true });
    window.addEventListener('touchcancel', touchSafetyEnd, { passive: true });

    window.addEventListener('pointerout', (e) => {
        if (e.pointerType === 'touch' && e.target !== window && e.target !== document) {
            // Only clear touch cursors, wait for pointerup/touchend for active multi-touch tracking
            if (this.brushCursor) this.brushCursor.style.display = 'none';
            if (this.brushCrosshair) this.brushCrosshair.style.display = 'none';
        }
    });
    window.addEventListener('pointerleave', (e) => {
        if (e.pointerType === 'touch') {
            if (this.brushCursor) this.brushCursor.style.display = 'none';
            if (this.brushCrosshair) this.brushCrosshair.style.display = 'none';
        } else if (e.target === document || e.target === document.documentElement) {
            this.activePointers.delete(e.pointerId);
            this._pointerTimes.delete(e.pointerId);
        }
    });

    // Reset pointing and typing states when leaving active window
    const handleReset = () => {
        if (this.isDrawing) {
            this._endStroke();
        } else {
            this._clearActiveMoveQueue();
        }
        this.activePointers.clear();
        this._pointerTimes.clear();
        this._activeStrokePointerId = null;
        this._activeStrokePointerType = null;
        this.isDrawing = false;
        this.isPanning = false;
        this.isZooming = false;
        this.isGesture = false;
        this._gestureLockedUntilRelease = false;
        this.isMouseDown = false;
        this._tipCaptureDrag = null;
        if (this.captureReticle) {
            this.captureReticle.style.display = 'none';
            this.captureReticle.style.width = '0px';
            this.captureReticle.style.height = '0px';
        }
        this.keys = {};
        this.heldCodes = {};
        this._hideLiquifyCursor();
        this._hideGpuBrushCursor();
        this._updateCursor();
    };

    window.addEventListener('blur', handleReset);
    window.addEventListener('focus', () => {
        if (!this.isDrawing) {
            this.activePointers.clear();
            this._pointerTimes.clear();
            this._activeStrokePointerId = null;
            this._activeStrokePointerType = null;
            this.isGesture = false;
            this._gestureLockedUntilRelease = false;
            this.isPanning = false;
            this.isZooming = false;
            this.isMouseDown = false;
        }
        if (this.gpuRenderer && !this.gpuRenderer._contextLost) {
            this.gpuRenderer.requestRender();
        }
    });

    document.addEventListener('visibilitychange', () => {
        if (document.hidden) {
            handleReset();
        }
    });
       
    window.addEventListener('keydown', (e) => {
        if (this.app?.keybindsUI?.isOpen || this.app?.keybinds?.isRecordingModal) {
            return;
        }
        const active = document.activeElement;
        if (
            active &&
            (active.tagName === 'TEXTAREA' ||
             active.tagName === 'SELECT' ||
             active.isContentEditable ||
             (active.tagName === 'INPUT' && !['range', 'checkbox', 'radio', 'button', 'color', 'file'].includes(active.type)))
        ) {
            return;
        }
        const key = e.key.toLowerCase();

        if (key === 'alt' || key === ' ' || e.code === 'Space') {
            e.preventDefault();
        }

        const kb = this.app?.keybinds;
        const rotResetMode = kb?.matchesAnyGesture?.('view_rotate_reset', e, ['double', 'press'])
            || ((key === 'r' && !e.ctrlKey && !e.metaKey && !e.altKey) ? 'double' : null);
        if (rotResetMode && !e.repeat) {
            if (rotResetMode === 'press') {
                this.setRotation(0);
                if ((this.cursorOverlay && this.cursorOverlay.visible) || (this._gpuBrushCursor && this._gpuBrushCursor.visible)) {
                    this._updateBrushCursor();
                }
                this._status('ROTATION RESET');
            } else {
                const now = performance.now();
                if (now - this.lastRKeyTime < 300) {
                    this.setRotation(0);
                    if ((this.cursorOverlay && this.cursorOverlay.visible) || (this._gpuBrushCursor && this._gpuBrushCursor.visible)) {
                        this._updateBrushCursor();
                    }
                    this._status('ROTATION RESET');
                }
                this.lastRKeyTime = now;
            }
        }

        this.keys[key] = true;
        if (key === 'meta') this.keys['control'] = true;
        if (e.code) this.heldCodes[e.code] = true;
        this.keys['control'] = Boolean(e.ctrlKey || e.metaKey || key === 'control' || key === 'meta');
        this.keys['shift'] = Boolean(e.shiftKey || key === 'shift');
        this.keys['alt'] = Boolean(e.altKey || key === 'alt');

        this._updateCursor();
        if (this._isActionKeyHeld('eyedropper_hold', e) && this.lastMousePos && !this.isDrawing && this.brush.type !== TOOLS.LASSO && !this.floatingSelection) {
            this._scheduleHoverUpdate({
                clientX: this.lastMousePos.x,
                clientY: this.lastMousePos.y,
                target: this.container,
                pointerType: 'mouse',
                altKey: e.altKey,
                ctrlKey: e.ctrlKey,
                metaKey: e.metaKey,
                shiftKey: e.shiftKey,
                buttons: 0
            });
        }
        if (this.isCapturingTip && this._tipCaptureDrag && (key === 'shift' || this._isActionKeyHeld('stroke_axis_lock', e))) {
            this._tipCaptureDrag.shiftKey = true;
            this._updateTipMarqueeReticle();
        }
        if (this.floatingSelection && this.lastMousePos && (
            key === 'alt' || key === 'shift' ||
            this._isActionKeyHeld('gizmo_scale_nonuniform', e) ||
            this._isActionKeyHeld('gizmo_rotate_snap', e)
        )) {
            updateGizmoHoverUI(
                this,
                this.lastMousePos.x,
                this.lastMousePos.y,
                this._isActionKeyHeld('gizmo_scale_nonuniform', e),
                this.isDrawing && this._gizmoDrag ? this._gizmoDrag : null
            );
        } else if (!this.floatingSelection && this.lastMousePos && (
            (this.brush.type === TOOLS.LASSO && (key === 'alt' || key === 'shift' || key === 'control' || key === 'meta' || this._isActionKeyHeld('lasso_add_hold', e) || this._isActionKeyHeld('lasso_sub_hold', e) || this._isActionKeyHeld('sel_move_ctrl_drag', e))) ||
            (this.activeSelectionPath && (key === 'control' || key === 'meta' || this._isActionKeyHeld('sel_move_ctrl_drag', e))) ||
            (this.stencilManager?.state?.overlayVisible && (key === 'control' || key === 'meta' || this._isActionKeyHeld('sel_move_ctrl_drag', e)))
        )) {
            this._updateBrushCursor();
        }
    });
    window.addEventListener('keyup', (e) => {
        if (this.app?.keybindsUI?.isOpen || this.app?.keybinds?.isRecordingModal) {
            return;
        }
        const active = document.activeElement;
        if (
            active &&
            (active.tagName === 'TEXTAREA' ||
             active.tagName === 'SELECT' ||
             active.isContentEditable ||
             (active.tagName === 'INPUT' && !['range', 'checkbox', 'radio', 'button', 'color', 'file'].includes(active.type)))
        ) {
            return;
        }
        const key = e.key.toLowerCase();
        this.keys[key] = false;
        if (e.code) this.heldCodes[e.code] = false;
        if (key === 'meta') this.keys['control'] = false;
        if (!e.ctrlKey && !e.metaKey) this.keys['control'] = false;
        if (!e.shiftKey) this.keys['shift'] = false;
        if (!e.altKey) this.keys['alt'] = false;

        this._updateCursor();
        if (!this._isActionKeyHeld('eyedropper_hold', e) && this._pickerIndicatorHidden === false && !this.isDrawing) {
            this._notifyPicker(null);
        }
        if (this.isCapturingTip && this._tipCaptureDrag && (key === 'shift' || !this._isActionKeyHeld('stroke_axis_lock', e))) {
            this._tipCaptureDrag.shiftKey = false;
            this._updateTipMarqueeReticle();
        }
        if (this.floatingSelection && this.lastMousePos) {
            updateGizmoHoverUI(
                this,
                this.lastMousePos.x,
                this.lastMousePos.y,
                this._isActionKeyHeld('gizmo_scale_nonuniform', e),
                this.isDrawing && this._gizmoDrag ? this._gizmoDrag : null
            );
        } else if (!this.floatingSelection && this.lastMousePos && (
            (this.brush.type === TOOLS.LASSO) ||
            (this.activeSelectionPath) ||
            (this.stencilManager?.state?.overlayVisible)
        )) {
            this._updateBrushCursor();
        }
    });
    
    this.container.addEventListener('wheel', (e) => {
      // Disable zoom/pan if hovering over UI panels
      if (e.target.closest('.ui-panel')) return;

      e.preventDefault();
      if (this._matchesWheelAction('view_pan_y_wheel', e)) {
        // Vertical Pan (default Ctrl+Scroll)
        this.pan.y -= e.deltaY;
        this.saveViewport();
        this.refresh();
      } else {
        // Zoom with Scroll
        const delta = e.deltaY > 0 ? 0.9 : 1.1;
        this.setZoom(this.zoom * delta, e.clientX, e.clientY);
      }
      this._updateCursor();
      this._updateBrushCursor(e);
    }, { passive: false });
  }

  toggleMirror() {
    const rect = this.getContainerRect();
    const cx = Math.floor(rect.width / 2);
    const cy = Math.floor(rect.height / 2);
    
    // Keep the current viewport screen center aligned for both static and infinite canvases
    const worldCenter = this._screenToWorld(cx, cy);
    
    // Find where the anchor point is on screen before toggling
    const screenCenterBefore = this._worldToScreen(worldCenter.wx, worldCenter.wy);
    
    this.isMirrored = !this.isMirrored;
    
    // Refresh to update matrix internal state
    this.refresh();
    
    // Find where that anchor point is now
    const screenCenterAfter = this._worldToScreen(worldCenter.wx, worldCenter.wy);
    
    // Adjust pan to keep that anchor point exactly at its previous screen position!
    this.pan.x += screenCenterBefore.x - screenCenterAfter.x;
    this.pan.y += screenCenterBefore.y - screenCenterAfter.y;

    this.refresh();
    this.saveViewport();
    if ((this.cursorOverlay && this.cursorOverlay.visible) || (this._gpuBrushCursor && this._gpuBrushCursor.visible)) {
        this._updateBrushCursor();
    }
    this._status(this.isMirrored ? 'MIRRORED' : 'NORMAL');
  }

  _getMousePos(e) {
    return _getMousePos.call(this, e);
  }

  _screenToWorld(x, y) {
    return _screenToWorld.call(this, x, y);
  }

  _setContainerCursor(nextCursor) {
    if (this.container && this.container.style.cursor !== nextCursor) {
        this.container.style.cursor = nextCursor;
    }
  }

  _updateCursor() {
    let nextCursor = 'crosshair';
    if (this.isPanning || this._isActionKeyHeld('view_pan_drag')) {
        nextCursor = 'grab';
    } else if (this.isZooming || this._isActionKeyHeld('view_zoom_drag')) {
        nextCursor = 'zoom-in';
    } else if (this.isCapturingTip) {
        nextCursor = 'crosshair';
    } else if (this.floatingSelection && this._gizmoCursor) {
        nextCursor = this._gizmoCursor;
    } else if (!this.floatingSelection && this.stencilManager?._hoverCursor) {
        nextCursor = this.stencilManager._hoverCursor;
    } else if (this.isDrawing) {
        nextCursor = 'none';
    }
    this._setContainerCursor(nextCursor);
  }

  _markDirty(id, layer, isEmpty = false, fromSumi = false, fromOil = false, keepGpuClean = false, dirtyRect = null) {
      if (this.chunks.has(id)) {
          const chunk = this.chunks.get(id);
          if (chunk.isEmpty) chunk.isEmpty[layer] = isEmpty;
          if (!chunk._knownNonEmpty) chunk._knownNonEmpty = new Array(LAYERS_COUNT).fill(false);
          if (!chunk._needsEmptyCheck) chunk._needsEmptyCheck = new Array(LAYERS_COUNT).fill(false);
          if (isEmpty) {
              chunk._knownNonEmpty[layer] = false;
              chunk._needsEmptyCheck[layer] = false;
          } else {
              chunk._needsEmptyCheck[layer] = true;
          }
          if (!chunk.gpuDirtyRects) chunk.gpuDirtyRects = new Array(LAYERS_COUNT).fill(null);
          if (chunk.gpuDirty && (!keepGpuClean || !chunk.gpuTextures || !chunk.gpuTextures[layer])) {
              const wasAlreadyDirty = !!chunk.gpuDirty[layer];
              chunk.gpuDirty[layer] = true;
              if (isEmpty || !dirtyRect) {
                  chunk.gpuDirtyRects[layer] = null;
              } else if (!wasAlreadyDirty || chunk.gpuDirtyRects[layer]) {
                  const rx0 = Math.floor(dirtyRect.x !== undefined ? dirtyRect.x : (dirtyRect.minX || 0));
                  const ry0 = Math.floor(dirtyRect.y !== undefined ? dirtyRect.y : (dirtyRect.minY || 0));
                  const rx1 = Math.ceil(dirtyRect.w !== undefined ? (rx0 + dirtyRect.w) : (dirtyRect.maxX || 0));
                  const ry1 = Math.ceil(dirtyRect.h !== undefined ? (ry0 + dirtyRect.h) : (dirtyRect.maxY || 0));
                  if (rx1 > rx0 && ry1 > ry0) {
                      const prev = chunk.gpuDirtyRects[layer];
                      if (!prev) {
                          chunk.gpuDirtyRects[layer] = { minX: rx0, minY: ry0, maxX: rx1, maxY: ry1 };
                      } else {
                          if (rx0 < prev.minX) prev.minX = rx0;
                          if (ry0 < prev.minY) prev.minY = ry0;
                          if (rx1 > prev.maxX) prev.maxX = rx1;
                          if (ry1 > prev.maxY) prev.maxY = ry1;
                      }
                  }
              }
          } else if (isEmpty && chunk.gpuDirtyRects) {
              chunk.gpuDirtyRects[layer] = null;
          }
          if (!chunk.layerRev) chunk.layerRev = [];
          chunk.layerRev[layer] = (chunk.layerRev[layer] || 0) + 1;
          if (!fromSumi) {
              if (!chunk.nonSumiRev) chunk.nonSumiRev = [];
              chunk.nonSumiRev[layer] = (chunk.nonSumiRev[layer] || 0) + 1;
          }
          if (!fromOil) {
              if (!chunk.nonOilRev) chunk.nonOilRev = [];
              chunk.nonOilRev[layer] = (chunk.nonOilRev[layer] || 0) + 1;
          }
          if (chunk._cachedOffscreenImageData) {
              chunk._cachedOffscreenImageData[layer] = null;
          }
      }
      this.dirtyChunks.add(`${id}|${layer}`);
      if (!this.offscreenDirty) {
          this.offscreenDirty = new Set();
      }
      this.offscreenDirty.add(`${id}|${layer}`);
      if (this.gpuRenderer) {
          this.gpuRenderer.invalidateFloatingBgCache?.();
          this.gpuRenderer.requestRender();
      }
  }

  clearAllOffscreenCanvases() {
      this.chunks.forEach(chunk => {
          if (chunk.offscreenCanvases) {
              chunk.offscreenCanvases.forEach(canv => {
                  if (canv) {
                      canv.width = 0;
                      canv.height = 0;
                  }
              });
              chunk.offscreenCanvases = [];
              chunk.offscreenCtxs = [];
          }
          if (chunk._cachedOffscreenImageData) {
              chunk._cachedOffscreenImageData = [];
          }
      });
  }

  syncOffscreenCanvases() {
      if (isMobileDevice) {
          if (this.offscreenDirty) this.offscreenDirty.clear();
          return;
      }
      if (!this.offscreenDirty || this.offscreenDirty.size === 0) return;
      for (const item of this.offscreenDirty) {
          const [chunkId, layerStr] = item.split('|');
          const l = parseInt(layerStr);
          const chunk = this.chunks.get(chunkId);
          if (chunk) {
              this._syncChunkOffscreen(chunk, l);
          }
      }
      this.offscreenDirty.clear();
  }

  _syncChunkOffscreen(chunk, l) {
      if (isMobileDevice) return;
      if (!chunk.offscreenCanvases) {
          chunk.offscreenCanvases = [];
          chunk.offscreenCtxs = [];
      }
      while (chunk.offscreenCanvases.length < LAYERS_COUNT) {
          chunk.offscreenCanvases.push(null);
          chunk.offscreenCtxs.push(null);
      }
      
      let offCanv = chunk.offscreenCanvases[l];
      if (!offCanv) {
          offCanv = document.createElement('canvas');
          offCanv.width = chunk.canvases[l].width;
          offCanv.height = chunk.canvases[l].height;
          chunk.offscreenCanvases[l] = offCanv;
          chunk.offscreenCtxs[l] = offCanv.getContext('2d', { willReadFrequently: true });
      }
      
      const oCtx = chunk.offscreenCtxs[l];
      if (oCtx) {
          oCtx.clearRect(0, 0, offCanv.width, offCanv.height);
          oCtx.drawImage(chunk.canvases[l], 0, 0);
      }
  }

  _getChunkCoords(x, y) {
    if (this.isStatic) {
        return { cx: 0, cy: 0 };
    }
    const pos = this._getMousePos({ clientX: x, clientY: y });
    const cx = Math.floor(pos.wx / this.chunkSize);
    const cy = Math.floor(pos.wy / this.chunkSize);
    return { cx, cy };
  }

  _getChunk(cx, cy) {
    if (this.isStatic) {
        cx = 0;
        cy = 0;
    }
    const id = `${cx},${cy}`;
    if (this.chunks.has(id)) {
        return this.chunks.get(id);
    }

    const w = this.isStatic ? this.staticWidth : this.chunkSize;
    const h = this.isStatic ? this.staticHeight : this.chunkSize;

    const useGPU = !!(this.gpuRenderer && this.gpuRenderer.supported);

    const chunk = {
      cx, cy,
      canvases: [],
      ctxs: [],
      offscreenCanvases: [],
      offscreenCtxs: [],
      isEmpty: new Array(LAYERS_COUNT).fill(true),
      gpuTextures: new Array(LAYERS_COUNT).fill(null),
      gpuDirty: new Array(LAYERS_COUNT).fill(false),
      gpuDirtyRects: new Array(LAYERS_COUNT).fill(null),
      gpuStrokeTexture: null,
      gpuStrokeDirty: false,
      gpuStrokeActive: false,
      element: useGPU ? null : document.createElement('div'),
      isAttached: false,
      strokeCanvas: null,
      strokeCtx: null,
      width: w,
      height: h
    };

    if (!useGPU) {
      chunk.element.className = 'absolute pointer-events-none';
    }
    const scale = this.isStatic ? this.dpiScale : 1;
    
    for (let i = 0; i < LAYERS_COUNT; i++) {
      const canv = document.createElement('canvas');
      canv.width = chunk.width * scale;
      canv.height = chunk.height * scale;
      if (!useGPU) {
        canv.className = 'absolute inset-0';
        canv.style.touchAction = 'none';
        canv.style.imageRendering = 'auto'; 
        canv.style.backfaceVisibility = 'hidden';
        canv.style.webkitBackfaceVisibility = 'hidden';
        canv.style.transform = 'translate3d(0, 0, 0)';
        canv.style.willChange = 'transform';
        if (this.layerSettings[i]) {
            const ls = this.layerSettings[i];
            canv.style.display = ls.visible ? 'block' : 'none';
            canv.style.opacity = String(ls.opacity !== undefined ? ls.opacity : 1.0);
            canv.style.filter = ls.bw ? 'grayscale(100%)' : '';
        }
      }
      
      chunk.canvases.push(canv);
      const ctx = canv.getContext('2d', useGPU ? { alpha: true, willReadFrequently: true } : { alpha: true });
      if (scale !== 1) {
          ctx.scale(scale, scale);
      }
      chunk.ctxs.push(ctx);
    }

    if (!useGPU) {
      const order = this.getLayerOrder();
      for (let oi = 0; oi < order.length; oi++) {
        const canv = chunk.canvases[order[oi]];
        if (canv) chunk.element.appendChild(canv);
      }
    }

    chunk.strokeCanvas = null;
    chunk.strokeCtx = null;

    this.chunks.set(id, chunk);
    if (useGPU) {
        chunk.isAttached = true;
        this.gpuRenderer.requestRender();
        return chunk;
    }

    this._updateChunkTransform(chunk);
    
    const rect = this.getContainerRect();
    if (rect.width && rect.height) {
        const cxCenter = rect.width / 2;
        const cyCenter = rect.height / 2;
        const center = this._screenToWorld(cxCenter, cyCenter);
        const diag = Math.sqrt(rect.width * rect.width + rect.height * rect.height);
        const radius = (diag / 2) / (this.zoom || 1);
        const cullingRadius = radius + this.chunkSize * 2.5;

        const wx = (chunk.cx + 0.5) * this.chunkSize;
        const wy = (chunk.cy + 0.5) * this.chunkSize;
        const dx = wx - center.wx;
        const dy = wy - center.wy;
        const dist = Math.sqrt(dx * dx + dy * dy);

        if (dist <= cullingRadius) {
            this.boardContainer.appendChild(chunk.element);
            chunk.isAttached = true;
        }
    } else {
        this.boardContainer.appendChild(chunk.element);
        chunk.isAttached = true;
    }

    return chunk;
  }

  _ensureStrokeCanvas(chunk) {
    const scale = this.isStatic ? this.dpiScale : 1;
    const useGPU = !!(this.gpuRenderer && this.gpuRenderer.supported);
    if (!chunk.strokeCanvas) {
        const strokeCanv = document.createElement('canvas');
        strokeCanv.width = chunk.width * scale;
        strokeCanv.height = chunk.height * scale;
        if (!useGPU) {
            strokeCanv.className = 'absolute inset-0';
            strokeCanv.style.imageRendering = 'auto';
            strokeCanv.style.backfaceVisibility = 'hidden';
            strokeCanv.style.webkitBackfaceVisibility = 'hidden';
            strokeCanv.style.transform = 'translate3d(0, 0, 0)';
            strokeCanv.style.willChange = 'transform';
            strokeCanv.style.opacity = '0';
        }
        chunk.strokeCanvas = strokeCanv;
        const sCtx = strokeCanv.getContext('2d', { alpha: true, willReadFrequently: true });
        if (scale !== 1) {
            sCtx.scale(scale, scale);
        }
        chunk.strokeCtx = sCtx;
    }

    if (useGPU) {
        chunk.gpuStrokeActive = true;
        chunk.gpuStrokeDirty = true;
        return;
    }

    this._positionStrokeCanvasInDomChunk(chunk);
  }

  _positionStrokeCanvasInDomChunk(chunk) {
    if (!chunk || !chunk.element || !chunk.strokeCanvas) return;
    const order = this.getLayerOrder();
    const activeIdx = order.indexOf(this.activeLayer);
    let nextCanvas = null;
    if (activeIdx >= 0) {
      for (let oi = activeIdx + 1; oi < order.length; oi++) {
        const cand = chunk.canvases[order[oi]];
        if (cand && cand.parentNode === chunk.element) {
          nextCanvas = cand;
          break;
        }
      }
    }
    if (nextCanvas) {
        if (chunk.strokeCanvas.nextSibling !== nextCanvas) {
            chunk.element.insertBefore(chunk.strokeCanvas, nextCanvas);
        }
    } else {
        if (chunk.element.lastChild !== chunk.strokeCanvas) {
            chunk.element.appendChild(chunk.strokeCanvas);
        }
    }
  }

  promoteAllToGPU() {
    this.flushPendingGpuCommits();
    if (this.gpuRenderer && this.gpuRenderer.supported) {
        this.gpuRenderer.markAllChunksDirty();
        return;
    }
    this.chunks.forEach(chunk => {
        for (let i = 0; i < LAYERS_COUNT; i++) {
            const ctx = chunk.ctxs[i];
            if (ctx) {
                // Draw a tiny transparent 2x2 rect utilizing extremely small opacity and alpha.
                ctx.save();
                ctx.globalAlpha = 0.001;
                ctx.fillStyle = 'rgba(0, 0, 0, 0.001)';
                ctx.fillRect(0, 0, 2, 2);
                ctx.restore();
            }
        }
    });
  }

  _enableDomFallback() {
    this._cancelPendingHoverUpdate();
    this._hideGpuBrushCursor();
    this._hideLiquifyCursor();
    if (this.canvasWrapper) {
        this.canvasWrapper.style.display = '';
    }
    this.chunks.forEach(chunk => {
        if (!chunk.element) {
            chunk.element = document.createElement('div');
            chunk.element.className = 'absolute pointer-events-none';
            const order = this.getLayerOrder();
            for (let oi = 0; oi < order.length; oi++) {
                const i = order[oi];
                const canv = chunk.canvases && chunk.canvases[i];
                if (!canv) continue;
                canv.className = 'absolute inset-0';
                canv.style.touchAction = 'none';
                canv.style.imageRendering = 'auto';
                canv.style.backfaceVisibility = 'hidden';
                canv.style.webkitBackfaceVisibility = 'hidden';
                canv.style.transform = 'translate3d(0, 0, 0)';
                canv.style.willChange = 'transform';
                if (this.layerSettings[i]) {
                    const ls = this.layerSettings[i];
                    canv.style.display = ls.visible ? 'block' : 'none';
                    canv.style.opacity = String(ls.opacity !== undefined ? ls.opacity : 1.0);
                    canv.style.filter = ls.bw ? 'grayscale(100%)' : '';
                }
                chunk.element.appendChild(canv);
            }
            chunk.isAttached = false;
        }
        if (chunk.strokeCanvas && !chunk.strokeCanvas.parentNode && chunk.element) {
            chunk.strokeCanvas.className = 'absolute inset-0';
            chunk.element.appendChild(chunk.strokeCanvas);
        }
        this._updateChunkTransform(chunk);
    });
    this.updateCulling(true);
    this.refresh();
  }

  updateCulling(force = false) {
    if (this.gpuRenderer && this.gpuRenderer.supported) {
        this.gpuRenderer.requestRender();
        return;
    }
    if (this.isStatic) {
        this.chunks.forEach(chunk => {
            if (!chunk.isAttached) {
                this.boardContainer.appendChild(chunk.element);
                chunk.isAttached = true;
            }
        });
        return;
    }

    const rect = this.getContainerRect();
    if (!rect.width || !rect.height) return;

    if (!force) {
        const dx = this.pan.x - (this._lastCullPan ? this._lastCullPan.x : 0);
        const dy = this.pan.y - (this._lastCullPan ? this._lastCullPan.y : 0);
        const distSq = dx * dx + dy * dy;
        const zoomRatio = Math.abs(this.zoom - (this._lastCullZoom || 0)) / (this._lastCullZoom || 1);
        
        // Only run culling when shift > 200px (40000 px^2) or zoom > 5%
        if (this._lastCullPan && this._lastCullZoom && distSq < 40000 && zoomRatio < 0.05) {
            return;
        }
    }

    this._lastCullPan = { x: this.pan.x, y: this.pan.y };
    this._lastCullZoom = this.zoom;

    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const center = this._screenToWorld(cx, cy);
    
    const diag = Math.sqrt(rect.width * rect.width + rect.height * rect.height);
    const radius = (diag / 2) / (this.zoom || 1);
    const cullingRadius = radius + this.chunkSize * 2.5;
    
    this.chunks.forEach(chunk => {
        const wx = (chunk.cx + 0.5) * this.chunkSize;
        const wy = (chunk.cy + 0.5) * this.chunkSize;
        
        const dx = wx - center.wx;
        const dy = wy - center.wy;
        const dist = Math.sqrt(dx * dx + dy * dy);
        
        let isVisible = dist <= cullingRadius;
        
        if (this.floatingSelection) {
            const wb = computeFloatingSelectionWorldBounds(this.floatingSelection);
            const startCX = this.isStatic ? 0 : Math.floor(wb.minX / this.chunkSize);
            const startCY = this.isStatic ? 0 : Math.floor(wb.minY / this.chunkSize);
            const endCX = this.isStatic ? 0 : Math.floor(wb.maxX / this.chunkSize);
            const endCY = this.isStatic ? 0 : Math.floor(wb.maxY / this.chunkSize);

            if (chunk.cx >= startCX && chunk.cx <= endCX && chunk.cy >= startCY && chunk.cy <= endCY) {
                isVisible = true;
            }
        }
        
        if (isVisible) {
            if (!chunk.isAttached) {
                this.boardContainer.appendChild(chunk.element);
                chunk.isAttached = true;
                // Newly attached chunk should get its transform applied immediately
                this._updateChunkTransform(chunk);
            }
        } else {
            if (chunk.isAttached) {
                chunk.element.remove();
                chunk.isAttached = false;
            }
        }
    });
  }

  _updateChunkTransform(chunk) {
    if (!chunk.element || (this.gpuRenderer && this.gpuRenderer.supported)) return;
    // Position offset calculation depends on whether we are in a static size layout or infinite
    const offsetX = this.isStatic ? 0 : this.worldCenter;
    const offsetY = this.isStatic ? 0 : this.worldCenter;
    const x = chunk.cx * this.chunkSize + offsetX;
    const y = chunk.cy * this.chunkSize + offsetY;
    chunk.element.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    
    if (this.isStatic) {
        chunk.element.style.width = `${this.staticWidth}px`;
        chunk.element.style.height = `${this.staticHeight}px`;
    } else {
        const overlap = Math.max(1, Math.ceil(1.8 / (this.zoom || 1)));
        chunk.element.style.width = `${this.chunkSize + overlap}px`;
        chunk.element.style.height = `${this.chunkSize + overlap}px`;
    }
    chunk.element.style.transformOrigin = 'top left';
  }

  _updateRefImagesTransform() {
    const rect = this.getContainerRect();
    const hasRect = rect && rect.width && rect.height;
    
    let viewMinX = -Infinity, viewMaxX = Infinity, viewMinY = -Infinity, viewMaxY = Infinity;
    if (hasRect) {
        const topLeft = this._screenToWorld(0, 0);
        const bottomRight = this._screenToWorld(rect.width, rect.height);
        
        const minX = Math.min(topLeft.wx, bottomRight.wx);
        const maxX = Math.max(topLeft.wx, bottomRight.wx);
        const minY = Math.min(topLeft.wy, bottomRight.wy);
        const maxY = Math.max(topLeft.wy, bottomRight.wy);
        
        const pad = 200 / (this.zoom || 1);
        viewMinX = minX - pad;
        viewMaxX = maxX + pad;
        viewMinY = minY - pad;
        viewMaxY = maxY + pad;
    }

    this.referenceImages.forEach((ref, index) => {
        if (!ref.element) return;
        
        const imgW = ref.img.width || 100;
        const imgH = ref.img.height || 100;
        const halfDiag = Math.sqrt(imgW * imgW + imgH * imgH) * ref.scale / 2;
        
        const isVisible = (ref.x + halfDiag >= viewMinX) && (ref.x - halfDiag <= viewMaxX) &&
                          (ref.y + halfDiag >= viewMinY) && (ref.y - halfDiag <= viewMaxY);
                          
        if (!isVisible) {
            ref.element.style.display = 'none';
            return;
        }
        
        ref.element.style.display = 'block';

        const offsetX = this.worldCenter;
        const offsetY = this.worldCenter;
        const x = ref.x + offsetX;
        const y = ref.y + offsetY;
        
        let transform = `translate3d(${x}px, ${y}px, 0px) rotate(${ref.rotation}rad) scale(${ref.scale})`;
        if (ref.mirrorX) transform += ' scaleX(-1)';
        if (ref.mirrorY) transform += ' scaleY(-1)';
        
        ref.element.style.transform = transform;
        ref.element.style.transformOrigin = 'center center';
        ref.element.style.opacity = ref.opacity;
        
        if (index === this.selectedRefIndex) {
            ref.element.style.outline = '2px dashed #000';
            ref.element.style.outlineOffset = '2px';
            ref.element.style.boxShadow = '0 0 0 3px #fff';
        } else {
            ref.element.style.outline = 'none';
            ref.element.style.boxShadow = 'none';
        }
    });
  }

  getContainerRect() {
    return getContainerRect.call(this);
  }

  refreshTransforms(options = {}) {
    if (this.stencilManager && this.stencilManager.state?.overlayVisible) {
        this.stencilManager.updateOverlayUI();
    }
    if (this.gpuRenderer && this.gpuRenderer.supported) {
        const allowImmediate = !!(options && options.immediate);
        if ((allowImmediate || this._inActiveMoveRaf) && !this.gpuRenderer.isGpuBackpressured(2)) {
            this.gpuRenderer.render();
        } else {
            this.gpuRenderer.requestRender();
        }
        return;
    }
    this.updateCulling();
    
    // Zoom/Dimension changes affect static size width/height or overlap calculation,
    // so we only update individual chunk attributes when zoom changes.
    const zoomChanged = this.zoom !== this._lastTransformZoom;
    if (zoomChanged && !this.isGesture) {
        this.chunks.forEach(chunk => {
            if (chunk.isAttached) {
                this._updateChunkTransform(chunk);
            }
        });
        this._lastTransformZoom = this.zoom;
    }
    this._updateRefImagesTransform();
    
    // Move pan and zoom to the wrapper to prevent sub-pixel gaps between chunks
    const px = Math.round(this.pan.x);
    const py = Math.round(this.pan.y);
    
    // Use container dimensions to center exactly on pixels
    const rect = this.getContainerRect();
    const ox = Math.floor(rect.width / 2) - this.worldCenter;
    const oy = Math.floor(rect.height / 2) - this.worldCenter;
    
    if (ox !== this._lastWrapperOx || oy !== this._lastWrapperOy) {
        this.canvasWrapper.style.left = `${ox}px`;
        this.canvasWrapper.style.top = `${oy}px`;
        this._lastWrapperOx = ox;
        this._lastWrapperOy = oy;
    }
    
    let transform = `translate3d(${px}px, ${py}px, 0) scale(${this.zoom}) rotate(${this.rotation}rad)`;
    if (this.isMirrored) {
        transform += ' scaleX(-1)';
    }
    this.canvasWrapper.style.transform = transform;
    
    // Sync the optimized high-performance mobile viewport grid
    this._updateMobileGridPosition();
  }

  _updateMobileGridPosition() {
    return _updateMobileGridPosition.call(this);
  }

  setupBoard(force = false) {
    return setupBoard.call(this, force);
  }

  refreshGrid() {
    return refreshGrid.call(this);
  }

  _generateGridTexture() {
    return _generateGridTexture.call(this);
  }

  refresh() {
    this.refreshTransforms();
    this.refreshGrid();
    this._drawSelectionViz();
    this._updateSelectionPreview();
    this._updateWireframeOverlay();
    if (this.stencilManager?.state?.overlayVisible) {
      this.stencilManager.updateOverlayUI();
    }
    this.cameraPerspective?.renderCanvasOverlay?.(this.cameraGuideCanvas, this);
    if (this.lazyMouse?.isDragging && (!this.gpuRenderer || !this.gpuRenderer.supported || this.gpuRenderer._contextLost)) {
      this.lazyMouse._render2DOverlay();
    }
  }

  _worldToScreen(wx, wy) {
    return _worldToScreen.call(this, wx, wy);
  }

  _buildSelectionOutlinePath2D(displayPath, rect) {
      const norm = this.normalizeSelectionPath(displayPath);
      if (!norm || norm.length === 0) return null;

      // Fast direct vector Path2D for a single polygon selection
      if (norm.length === 1 && norm[0] && norm[0].kind !== 'mask') {
          const points = norm[0].points;
          if (!points || points.length < 3) return null;
          const p2d = new Path2D();
          const skip = Math.max(1, Math.floor(points.length / 500));
          let started = false;
          for (let i = 0; i < points.length; i++) {
              if (i % skip !== 0 && i !== points.length - 1) continue;
              const s = this._worldToScreen(points[i].x, points[i].y);
              if (!started) {
                  p2d.moveTo(s.x, s.y);
                  started = true;
              } else {
                  p2d.lineTo(s.x, s.y);
              }
          }
          if (!started) return null;
          p2d.closePath();
          return p2d;
      }

      // Compound (add/subtract) or raster mask selection: render tight screen bbox and trace closed contour with Marching Squares
      let minSX = Infinity, minSY = Infinity, maxSX = -Infinity, maxSY = -Infinity;
      const trackPt = (sx, sy) => {
          if (sx < minSX) minSX = sx;
          if (sy < minSY) minSY = sy;
          if (sx > maxSX) maxSX = sx;
          if (sy > maxSY) maxSY = sy;
      };

      const screenPolys = new Array(norm.length);
      for (let k = 0; k < norm.length; k++) {
          const sub = norm[k];
          if (!sub) continue;
          if (sub.kind === 'mask' && sub.canvas) {
              const mw = sub.width || sub.canvas.width;
              const mh = sub.height || sub.canvas.height;
              const p0 = this._worldToScreen(sub.x, sub.y);
              const px = this._worldToScreen(sub.x + mw, sub.y);
              const py = this._worldToScreen(sub.x, sub.y + mh);
              const pxy = this._worldToScreen(sub.x + mw, sub.y + mh);
              trackPt(p0.x, p0.y);
              trackPt(px.x, px.y);
              trackPt(py.x, py.y);
              trackPt(pxy.x, pxy.y);
              screenPolys[k] = { isMask: true, sub, p0, px, py };
          } else if (sub.points && sub.points.length >= 3) {
              const pts = sub.points;
              const skip = Math.max(1, Math.floor(pts.length / 500));
              const sp = [];
              for (let i = 0; i < pts.length; i++) {
                  if (i % skip !== 0 && i !== pts.length - 1) continue;
                  const s = this._worldToScreen(pts[i].x, pts[i].y);
                  trackPt(s.x, s.y);
                  sp.push(s);
              }
              screenPolys[k] = { isMask: false, type: sub.type, sp };
          }
      }

      if (!Number.isFinite(minSX)) return null;
      const pad = 2;
      const bx0 = Math.max(0, Math.floor(minSX - pad));
      const by0 = Math.max(0, Math.floor(minSY - pad));
      const bx1 = Math.min(rect.width, Math.ceil(maxSX + pad));
      const by1 = Math.min(rect.height, Math.ceil(maxSY + pad));
      const bw = bx1 - bx0;
      const bh = by1 - by0;
      if (bw <= 0 || bh <= 0) return null;

      if (!this._tempMaskCanvas) {
          this._tempMaskCanvas = document.createElement('canvas');
      }
      if (this._tempMaskCanvas.width !== bw || this._tempMaskCanvas.height !== bh) {
          this._tempMaskCanvas.width = bw;
          this._tempMaskCanvas.height = bh;
      }
      const mCtx = this._tempMaskCanvas.getContext('2d', { willReadFrequently: true });
      mCtx.clearRect(0, 0, bw, bh);

      for (let k = 0; k < screenPolys.length; k++) {
          const item = screenPolys[k];
          if (!item) continue;
          if (item.isMask) {
              const { sub, p0, px, py } = item;
              const cw = sub.canvas.width || 1;
              const ch = sub.canvas.height || 1;
              mCtx.save();
              mCtx.globalCompositeOperation = sub.type === 'subtract' ? 'destination-out' : 'source-over';
              mCtx.setTransform(
                  (px.x - p0.x) / cw, (px.y - p0.y) / cw,
                  (py.x - p0.x) / ch, (py.y - p0.y) / ch,
                  p0.x - bx0, p0.y - by0
              );
              mCtx.imageSmoothingEnabled = true;
              mCtx.imageSmoothingQuality = 'high';
              mCtx.drawImage(sub.canvas, 0, 0);
              mCtx.restore();
          } else if (item.sp.length >= 3) {
              const sp = item.sp;
              mCtx.beginPath();
              mCtx.moveTo(sp[0].x - bx0, sp[0].y - by0);
              for (let i = 1; i < sp.length; i++) {
                  mCtx.lineTo(sp[i].x - bx0, sp[i].y - by0);
              }
              mCtx.closePath();
              mCtx.globalCompositeOperation = item.type === 'subtract' ? 'destination-out' : 'source-over';
              mCtx.fillStyle = '#ffffff';
              mCtx.fill();
          }
      }

      const imgData = mCtx.getImageData(0, 0, bw, bh).data;
      const pw = bw + 2;
      const ph = bh + 2;
      const bin = new Uint8Array(pw * ph);
      let hasAny = false;
      for (let y = 0; y < bh; y++) {
          const srcRow = y * bw * 4 + 3;
          const dstRow = (y + 1) * pw + 1;
          for (let x = 0; x < bw; x++) {
              if (imgData[srcRow + x * 4] >= 128) {
                  bin[dstRow + x] = 1;
                  hasAny = true;
              }
          }
      }
      if (!hasAny) return null;

      // Directed Marching Squares contour edges chained into continuous loops
      const stride = pw * 2 + 2;
      const edges = new Map();
      const addEdge = (cx, cy, e0, e1) => {
          const hx0 = e0 === 1 ? (cx * 2 + 2) : (e0 === 3 ? (cx * 2) : (cx * 2 + 1));
          const hy0 = e0 === 2 ? (cy * 2 + 2) : (e0 === 0 ? (cy * 2) : (cy * 2 + 1));
          const hx1 = e1 === 1 ? (cx * 2 + 2) : (e1 === 3 ? (cx * 2) : (cx * 2 + 1));
          const hy1 = e1 === 2 ? (cy * 2 + 2) : (e1 === 0 ? (cy * 2) : (cy * 2 + 1));
          edges.set(hy0 * stride + hx0, hy1 * stride + hx1);
      };

      for (let cy = 0; cy < ph - 1; cy++) {
          const row0 = cy * pw;
          const row1 = row0 + pw;
          for (let cx = 0; cx < pw - 1; cx++) {
              const tl = bin[row0 + cx];
              const tr = bin[row0 + cx + 1];
              const br = bin[row1 + cx + 1];
              const bl = bin[row1 + cx];
              const code = tl | (tr << 1) | (br << 2) | (bl << 3);
              if (code === 0 || code === 15) continue;
              switch (code) {
                  case 1:  addEdge(cx, cy, 0, 3); break;
                  case 2:  addEdge(cx, cy, 1, 0); break;
                  case 3:  addEdge(cx, cy, 1, 3); break;
                  case 4:  addEdge(cx, cy, 2, 1); break;
                  case 5:  addEdge(cx, cy, 0, 3); addEdge(cx, cy, 2, 1); break;
                  case 6:  addEdge(cx, cy, 2, 0); break;
                  case 7:  addEdge(cx, cy, 2, 3); break;
                  case 8:  addEdge(cx, cy, 3, 2); break;
                  case 9:  addEdge(cx, cy, 0, 2); break;
                  case 10: addEdge(cx, cy, 1, 0); addEdge(cx, cy, 3, 2); break;
                  case 11: addEdge(cx, cy, 1, 2); break;
                  case 12: addEdge(cx, cy, 3, 1); break;
                  case 13: addEdge(cx, cy, 0, 1); break;
                  case 14: addEdge(cx, cy, 3, 0); break;
              }
          }
      }

      if (edges.size === 0) return null;
      const p2d = new Path2D();
      const ox = bx0 - 0.5;
      const oy = by0 - 0.5;
      while (edges.size > 0) {
          const startId = edges.keys().next().value;
          let cur = startId;
          const loop = [];
          while (edges.has(cur)) {
              const nxt = edges.get(cur);
              edges.delete(cur);
              const hy = Math.floor(cur / stride);
              const hx = cur - hy * stride;
              loop.push(hx, hy);
              cur = nxt;
              if (cur === startId) break;
          }
          const nPts = loop.length >> 1;
          if (nPts < 3) continue;
          const sx0 = ox + loop[0] * 0.5;
          const sy0 = oy + loop[1] * 0.5;
          p2d.moveTo(sx0, sy0);
          let prevX = loop[0];
          let prevY = loop[1];
          for (let i = 1; i < nPts; i++) {
              const cx = loop[i * 2];
              const cy = loop[i * 2 + 1];
              const ni = (i + 1 < nPts) ? i + 1 : 0;
              const nx = loop[ni * 2];
              const ny = loop[ni * 2 + 1];
              if ((cx - prevX) * (ny - cy) === (cy - prevY) * (nx - cx)) continue;
              p2d.lineTo(ox + cx * 0.5, oy + cy * 0.5);
              prevX = cx;
              prevY = cy;
          }
          p2d.closePath();
      }
      return p2d;
  }

  _drawSelectionViz() {
      this._cancelSelectionViz();
      if (!this.selectionViz) return;

      const isExport = this.isExportMode;
      const hasLasso = !!(this.lassoPath && this.lassoPath.length > 0);
      const hasStaticSel = !!this.activeSelectionPath;
      const fs = this.floatingSelection;
      const hasFloatingSel = !!(fs && fs.sourcePath);
      const hasSelection = hasStaticSel || hasFloatingSel;

      if (!hasLasso && !hasSelection && !isExport) {
          this._cachedSelectionPath2D = null;
          this._outlineCacheKey = null;
          if (this._selectionVizCleared) return;
          const ctx = this.selectionViz.getContext('2d');
          ctx.clearRect(0, 0, this.selectionViz.width, this.selectionViz.height);
          this._selectionVizCleared = true;
          return;
      }
      this._selectionVizCleared = false;

      const ctx = this.selectionViz.getContext('2d');
      const rect = this.getContainerRect();
      if (this.selectionViz.width !== rect.width || this.selectionViz.height !== rect.height) {
          this.selectionViz.width = rect.width;
          this.selectionViz.height = rect.height;
      }
      ctx.clearRect(0, 0, rect.width, rect.height);

      const dashOff = (Date.now() / 65) % 10;
      ctx.save();

      if (this.isExportMode) {
          ctx.fillStyle = 'rgba(0,0,0,0.4)';

          if (this.exportRect) {
              const r = this.exportRect;
              const s1 = this._worldToScreen(r.x, r.y);
              const s2 = this._worldToScreen(r.x + r.w, r.y + r.h);

              const sx = Math.min(s1.x, s2.x);
              const sy = Math.min(s1.y, s2.y);
              const sw = Math.abs(s2.x - s1.x);
              const sh = Math.abs(s2.y - s1.y);

              ctx.fillRect(0, 0, rect.width, sy);
              ctx.fillRect(0, sy + sh, rect.width, rect.height - (sy + sh));
              ctx.fillRect(0, sy, sx, sh);
              ctx.fillRect(sx + sw, sy, rect.width - (sx + sw), sh);

              ctx.setLineDash([5, 5]);
              ctx.lineWidth = 2;
              ctx.strokeStyle = '#3b82f6';
              ctx.lineDashOffset = -dashOff;
              ctx.strokeRect(sx, sy, sw, sh);

              ctx.strokeStyle = '#fff';
              ctx.lineDashOffset = -dashOff + 5;
              ctx.strokeRect(sx, sy, sw, sh);
          } else {
              ctx.fillRect(0, 0, rect.width, rect.height);
          }
      } else {
          if (hasSelection) {
              const floatingSelKey = (!hasStaticSel && hasFloatingSel) ? getFloatingSelectionVizKey(fs) : '';
              const outlineKey = `${rect.width},${rect.height}|${this.zoom}|${this.pan.x},${this.pan.y}|${this.rotation || 0}|${this.isMirrored ? 1 : 0}|${this._selectionVersion || 0}|${hasStaticSel ? 1 : 0}|${floatingSelKey}`;

              if (this._outlineCacheKey !== outlineKey) {
                  this._cachedSelectionPath2D = hasStaticSel
                      ? buildSelectionOutlinePath2DFromCache(this, this.activeSelectionPath, rect)
                      : buildFloatingSelectionOutlinePath2D(this, fs, rect);
                  this._outlineCacheKey = outlineKey;
              }

              if (this._cachedSelectionPath2D) {
                  ctx.lineWidth = 1.5;
                  ctx.lineCap = 'butt';
                  ctx.lineJoin = 'round';
                  ctx.setLineDash([5, 5]);
                  ctx.strokeStyle = '#3b82f6';
                  ctx.lineDashOffset = -dashOff;
                  ctx.stroke(this._cachedSelectionPath2D);

                  ctx.strokeStyle = '#ffffff';
                  ctx.lineDashOffset = -dashOff + 5;
                  ctx.stroke(this._cachedSelectionPath2D);
              }
          }

          if (hasLasso) {
              const points = this.lassoPath;
              const skip = Math.max(1, Math.floor(points.length / 500));

              const strokeMode = this.lassoStrokeMode;
              const isAdditive = strokeMode === 'add' || (strokeMode === undefined && this.keys['shift']);
              const isSubtractive = strokeMode === 'subtract' || (strokeMode === undefined && this.keys['alt']);

              let dragColor = '#3b82f6';
              if (isSubtractive) {
                  dragColor = '#ef4444';
              } else if (isAdditive) {
                  dragColor = '#10b981';
              }

              ctx.beginPath();
              for (let i = 0; i < points.length; i++) {
                  if (i % skip !== 0 && i !== points.length - 1) continue;
                  const s = this._worldToScreen(points[i].x, points[i].y);
                  if (i === 0) ctx.moveTo(s.x, s.y);
                  else ctx.lineTo(s.x, s.y);
              }

              ctx.setLineDash([5, 5]);
              ctx.lineWidth = 2.0;
              ctx.strokeStyle = dragColor;
              ctx.lineDashOffset = -dashOff;
              ctx.stroke();

              ctx.strokeStyle = '#fff';
              ctx.lineDashOffset = -dashOff + 5;
              ctx.stroke();
          }
      }
      ctx.restore();
      this._syncSelectionAnim();
  }

  _updateExportReticle() {
      this._requestSelectionViz();
  }

  _getSelectionData(clearSource = false) {
      this.flushPendingGpuCommits();
      if (!this.activeSelectionPath) return null;

      const bounds = getSelectionBounds(this.activeSelectionPath);
      if (!bounds) return null;
      const { minX, minY, maxX, maxY } = bounds;

      // Align boundaries to exact integers with 2px padding
      const padding = 2;
      const fMinX = Math.floor(minX) - padding;
      const fMinY = Math.floor(minY) - padding;
      const cMaxX = Math.ceil(maxX) + padding;
      const cMaxY = Math.ceil(maxY) + padding;

      const width = cMaxX - fMinX;
      const height = cMaxY - fMinY;
      if (width < 1 || height < 1) return null;

      const selectionCanvas = document.createElement('canvas');
      selectionCanvas.width = width;
      selectionCanvas.height = height;
      const sCtx = selectionCanvas.getContext('2d');
      sCtx.imageSmoothingEnabled = true;
      sCtx.imageSmoothingQuality = 'high';

      const startCX = this.isStatic ? 0 : Math.floor(fMinX / this.chunkSize);
      const startCY = this.isStatic ? 0 : Math.floor(fMinY / this.chunkSize);
      const endCX = this.isStatic ? 0 : Math.floor(cMaxX / this.chunkSize);
      const endCY = this.isStatic ? 0 : Math.floor(cMaxY / this.chunkSize);

      const affectedChunks = new Map();

      // Draw all overlapping chunk pixels onto selectionCanvas first
      for (let cx = startCX; cx <= endCX; cx++) {
          for (let cy = startCY; cy <= endCY; cy++) {
              const id = `${cx},${cy}`;
              const chunk = this.chunks.get(id);
              if (!chunk) continue;
              const lx = this.isStatic ? -this.staticWidth / 2 : cx * this.chunkSize;
              const ly = this.isStatic ? -this.staticHeight / 2 : cy * this.chunkSize;
              
              sCtx.drawImage(chunk.canvases[this.activeLayer], lx - fMinX, ly - fMinY, chunk.width, chunk.height);
          }
      }

      // Build exact binary selection mask matching paint masks and marching ants
      const maskCanvas = buildBinarySelectionMaskCanvas(this, fMinX, fMinY, width, height, 1);

      sCtx.save();
      sCtx.imageSmoothingEnabled = false;
      sCtx.globalCompositeOperation = 'destination-in';
      sCtx.drawImage(maskCanvas, 0, 0);
      sCtx.restore();

      const sumiSolver = this.gpuRenderer && this.gpuRenderer.sumiSolver;
      const sumiRes = (sumiSolver && typeof sumiSolver.extractSelectionPores === 'function')
          ? sumiSolver.extractSelectionPores(this, this.activeLayer, fMinX, fMinY, width, height, maskCanvas, clearSource)
          : null;

      // Clear the exact mask from source chunks when requested
      if (clearSource) {
          for (let cx = startCX; cx <= endCX; cx++) {
              for (let cy = startCY; cy <= endCY; cy++) {
                  const id = `${cx},${cy}`;
                  const chunk = this.chunks.get(id);
                  if (!chunk) continue;
                  const lx = this.isStatic ? -this.staticWidth / 2 : cx * this.chunkSize;
                  const ly = this.isStatic ? -this.staticHeight / 2 : cy * this.chunkSize;

                  affectedChunks.set(id, captureLayerSnapshot(this, chunk, this.activeLayer));

                  const ctx = chunk.ctxs[this.activeLayer];
                  ctx.save();
                  ctx.imageSmoothingEnabled = false;
                  ctx.globalCompositeOperation = 'destination-out';
                  ctx.drawImage(maskCanvas, fMinX - lx, fMinY - ly);
                  ctx.restore();
                  
                  this._markDirty(id, this.activeLayer);
              }
          }
          if (sumiRes && sumiRes.touchedKeys && sumiSolver && typeof sumiSolver.refreshPassiveChunkRevs === 'function') {
              sumiSolver.refreshPassiveChunkRevs(this, sumiRes.layer, sumiRes.projId, sumiRes.touchedKeys);
          }
      }

      return {
          canvas: selectionCanvas,
          x: fMinX,
          y: fMinY,
          width: width,
          height: height,
          affectedChunks: affectedChunks,
          sumiPoreData: sumiRes ? sumiRes.sumiPoreData : null,
          sumiPassive: sumiRes ? sumiRes.affectedPassive : null,
          sumiLayer: sumiRes ? sumiRes.layer : this.activeLayer,
          sumiProjId: sumiRes ? sumiRes.projId : (this.currentProjectId || 'default')
      };
  }

  _copyFloatingSelectionToClipboard(sel) {
      if (!sel || !(sel.canvas || sel.originalCanvas)) return null;
      const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
      const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
      const hasScale = Math.abs(scX - 1) > 1e-4 || Math.abs(scY - 1) > 1e-4;
      const hasRot = Math.abs(sel.rotation || 0) > 1e-4;
      const hasMirror = !!(sel.mirrorX || sel.mirrorY);
      const hasWarp = !!(sel.pins && sel.pins.length > 0);
      const hasSkew = Math.abs(sel.skewX || 0) > 1e-4 || Math.abs(sel.skewY || 0) > 1e-4;
      const hasPersp = hasSelectionPerspective(sel);
      const hasBaseOps = Array.isArray(sel.baseOps) && sel.baseOps.length > 0;
      const needsBake = hasScale || hasRot || hasMirror || hasWarp || hasSkew || hasPersp || hasBaseOps;
      const selGpu = this.gpuRenderer && this.gpuRenderer.selectionGpu;

      let clip = null;
      if (needsBake && selGpu) {
          const baked = selGpu.bakeSelectionWorldCanvas(this, sel);
          if (baked && baked.canvas) {
              clip = baked.canvas;
          }
      }
      if (!clip) {
          const srcC = sel.canvas || sel.originalCanvas;
          clip = document.createElement('canvas');
          clip.width = srcC.width;
          clip.height = srcC.height;
          const clipCtx = clip.getContext('2d');
          clipCtx.imageSmoothingEnabled = false;
          if (sel.opacity !== undefined && sel.opacity < 1) {
              clipCtx.globalAlpha = sel.opacity;
          }
          clipCtx.drawImage(srcC, 0, 0);
      }

      if (sel.sumiPoreData) {
          const sumiSolver = this.gpuRenderer && this.gpuRenderer.sumiSolver;
          if (needsBake && sumiSolver && typeof sumiSolver.bakeSelectionPores === 'function') {
              clip._sumiPoreData = sumiSolver.bakeSelectionPores(this, sel);
          } else {
              clip._sumiPoreData = { ...sel.sumiPoreData };
          }
      }
      return clip;
  }

  copy() {
      if (this.floatingSelection) {
          const clip = this._copyFloatingSelectionToClipboard(this.floatingSelection);
          if (clip) {
              this.clipboard = clip;
              this._status('COPIED');
              return true;
          }
      }

      const data = this._getSelectionData(false);
      if (data) {
          const clip = document.createElement('canvas');
          clip.width = data.width;
          clip.height = data.height;
          const clipCtx = clip.getContext('2d');
          clipCtx.imageSmoothingEnabled = false;
          clipCtx.drawImage(data.canvas, 0, 0);
          if (data.sumiPoreData) {
              clip._sumiPoreData = { ...data.sumiPoreData };
          }
          this.clipboard = clip;
          this._status('COPIED');
          return true;
      }
      return false;
  }

  cut() {
      if (this.floatingSelection) {
          const clip = this._copyFloatingSelectionToClipboard(this.floatingSelection);
          if (!clip) return false;
          this.clipboard = clip;
          this.floatingSelection = null;
          this.refresh();
          this._updateSelectionPreview();
          this._status('CUT');
          return true;
      }

      const data = this._getSelectionData(true);
      if (data) {
          this.invalidateLiquifySession();
          if (data.sumiPoreData) {
              data.canvas._sumiPoreData = { ...data.sumiPoreData };
          }
          this.clipboard = data.canvas;
          const act = {
              type: 'stroke',
              chunks: data.affectedChunks
          };
          if (data.sumiPassive && data.sumiPassive.size > 0) {
              act.sumiPassive = data.sumiPassive;
              act.sumiLayer = data.sumiLayer;
              act.sumiProjId = data.sumiProjId;
          }
          this._pushHistory(act);
          this.activeSelectionPath = null;
          bumpSelectionVersion(this);
          this.refresh();
          this._status('CUT');
          if (this.onDrawEnd) this.onDrawEnd();
          return true;
      }
      return false;
  }

  paste() {
      if (!this.clipboard) return false;
      
      const prevSelection = this.floatingSelection ? { ...this.floatingSelection } : null;
      const prevPath = cloneSelectionPath(this.activeSelectionPath);

      if (this.floatingSelection) {
          this._applySelection();
      }

      const rect = this.container.getBoundingClientRect();
      const center = this._getMousePos({ clientX: rect.left + rect.width/2, clientY: rect.top + rect.height/2 });
      
      const clip = this.clipboard;
      const x0 = Math.round(center.wx - clip.width / 2);
      const y0 = Math.round(center.wy - clip.height / 2);
      this.transformMode = 'move';
      this.transformHistory = [];
      this.transformRedoHistory = [];
      this.floatingSelection = {
          canvas: clip,
          originalCanvas: clip,
          x: x0,
          y: y0,
          _origX: x0,
          _origY: y0,
          refX: x0,
          refY: y0,
          width: clip.width,
          height: clip.height,
          opacity: 1,
          scale: 1,
          scaleX: 1,
          scaleY: 1,
          skewX: 0,
          skewY: 0,
          cornerOffsets: null,
          rotation: 0,
          mirrorX: false,
          mirrorY: false,
          deformMargin: 0,
          baseOps: null,
          _transformRev: 0,
          _geomMode: 'move',
          sourcePath: [{
              type: 'add',
              points: [
                  { x: x0, y: y0 },
                  { x: x0 + clip.width, y: y0 },
                  { x: x0 + clip.width, y: y0 + clip.height },
                  { x: x0, y: y0 + clip.height }
              ]
          }],
          sumiPoreData: clip._sumiPoreData ? { ...clip._sumiPoreData } : null
      };

      this._pushHistory({
          type: 'transform',
          chunks: new Map(), // No base pixels deleted or painted in the background automatically
          path: prevPath,
          selection: prevSelection
      });

      this.gpuRenderer?.commitQueue?.flush?.(this);
      this.gpuRenderer?.sumiSolver?.onSelectionWillChange?.(this);
      this.activeSelectionPath = null;
      bumpSelectionVersion(this);
      this.refresh();
      this._updateSelectionPreview();
      this._status('TRANSFORMING');
      return true;
  }

  startTransform() {
      if (!this.activeSelectionPath) return;
      this._status('TRANSFORMING');
      this.gpuRenderer?.sumiSolver?.onSelectionWillChange?.(this);
      
      const data = this._getSelectionData(true);
      if (!data) return;
      this.invalidateLiquifySession();

      const sourcePathSnapshot = cloneSelectionPath(this.activeSelectionPath);

      this.transformMode = 'move';
      this.transformHistory = [];
      this.transformRedoHistory = [];
      this.floatingSelection = {
          canvas: data.canvas,
          originalCanvas: data.canvas,
          x: data.x,
          y: data.y,
          _origX: data.x,
          _origY: data.y,
          refX: data.x,
          refY: data.y,
          width: data.width,
          height: data.height,
          opacity: 1,
          scale: 1,
          scaleX: 1,
          scaleY: 1,
          skewX: 0,
          skewY: 0,
          cornerOffsets: null,
          rotation: 0,
          mirrorX: false,
          mirrorY: false,
          deformMargin: 0,
          baseOps: null,
          _transformRev: 0,
          _geomMode: 'move',
          sourcePath: sourcePathSnapshot,
          sumiPoreData: data.sumiPoreData ? { ...data.sumiPoreData } : null
      };

      const act = {
          type: 'transform',
          chunks: data.affectedChunks,
          path: cloneSelectionPath(sourcePathSnapshot),
          selection: { ...this.floatingSelection }
      };
      if (data.sumiPassive && data.sumiPassive.size > 0) {
          act.sumiPassive = data.sumiPassive;
          act.sumiLayer = data.sumiLayer;
          act.sumiProjId = data.sumiProjId;
      }
      this._pushHistory(act);

      this.activeSelectionPath = null;
      bumpSelectionVersion(this);
      this._updateSelectionPreview();
      this.refresh();
      if (this.onDrawEnd) this.onDrawEnd();
  }

  deleteSelection() {
      if (!this.activeSelectionPath) return;
      
      const data = this._getSelectionData(true);
      if (data) {
          this.invalidateLiquifySession();
          const act = {
              type: 'stroke',
              chunks: data.affectedChunks
          };
          if (data.sumiPassive && data.sumiPassive.size > 0) {
              act.sumiPassive = data.sumiPassive;
              act.sumiLayer = data.sumiLayer;
              act.sumiProjId = data.sumiProjId;
          }
          this._pushHistory(act);
      }

      this.clearSelection();
      this.refresh();
      this._status('DELETED');
      if (this.onDrawEnd) this.onDrawEnd();
  }

  _status(text) {
      if (this.onStatus) this.onStatus(text);
  }

  pickColor(x, y) {
    this.flushPendingGpuCommits({
        keepSumiSession: this.brush.type === TOOLS.SUMI,
        syncSumiForReadback: true
    });
    const m = this._getMousePos({ clientX: x, clientY: y, altKey: true });
    const wx = m.wx;
    const wy = m.wy;

    if (!this._pickerCanvas) {
      this._pickerCanvas = document.createElement('canvas');
      this._pickerCanvas.width = 1;
      this._pickerCanvas.height = 1;
      // using willReadFrequently: true is key for GPU->CPU readback performance, but buggy on mobile Safari
      this._pickerCtx = this._pickerCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
    }
    
    const pctx = this._pickerCtx;
    pctx.imageSmoothingEnabled = false;
    pctx.clearRect(0, 0, 1, 1);
    
    // 1. Fill with background
    pctx.fillStyle = this.canvasBg || '#ffffff';
    pctx.fillRect(0, 0, 1, 1);

    // 2 & 3. Draw layers in bottom-to-top layerOrder
    const cx = this.isStatic ? 0 : Math.floor(wx / this.chunkSize);
    const cy = this.isStatic ? 0 : Math.floor(wy / this.chunkSize);
    const chunk = this.chunks.get(`${cx},${cy}`);
    let chunkPick = null;
    if (chunk) {
        const chunkLX = this.isStatic ? -this.staticWidth / 2 : cx * this.chunkSize;
        const chunkLY = this.isStatic ? -this.staticHeight / 2 : cy * this.chunkSize;
        const lx = Math.floor(wx - chunkLX);
        const ly = Math.floor(wy - chunkLY);
        if (lx >= 0 && lx < chunk.width && ly >= 0 && ly < chunk.height) {
            const scale = this.isStatic ? this.dpiScale : 1;
            chunkPick = {
                sx: lx * scale,
                sy: ly * scale,
                sw: Math.max(1, Math.round(scale)),
                sh: Math.max(1, Math.round(scale))
            };
        }
    }

    const layerOrder = this.getLayerOrder();
    for (let oi = 0; oi < layerOrder.length; oi++) {
        const layer = layerOrder[oi];
        const ls = this.layerSettings[layer];
        if (ls && !ls.visible) {
            continue;
        }
        const layerOpacity = (ls && ls.opacity !== undefined) ? ls.opacity : 1.0;
        if (layerOpacity <= 0.001) continue;
        const layerBw = !!(ls && ls.bw);
        if (layer === 0) {
            for (let i = 0; i < this.referenceImages.length; i++) {
                const ref = this.referenceImages[i];
                const dx = wx - ref.x;
                const dy = wy - ref.y;
                const cos = Math.cos(-ref.rotation);
                const sin = Math.sin(-ref.rotation);
                let lx = dx * cos - dy * sin;
                let ly = dx * sin + dy * cos;
                lx /= ref.scale;
                ly /= ref.scale;
                if (ref.mirrorX) lx = -lx;
                if (ref.mirrorY) ly = -ly;

                const imgX = lx + ref.img.width / 2;
                const imgY = ly + ref.img.height / 2;

                if (imgX >= 0 && imgX < ref.img.width && imgY >= 0 && imgY < ref.img.height) {
                    pctx.save();
                    pctx.globalAlpha = (ref.opacity !== undefined ? ref.opacity : 1.0) * layerOpacity;
                    if (layerBw && 'filter' in pctx) pctx.filter = 'grayscale(100%)';
                    pctx.drawImage(ref.img, Math.floor(imgX), Math.floor(imgY), 1, 1, 0, 0, 1, 1);
                    pctx.restore();
                }
            }
        } else if (chunk && chunkPick) {
            pctx.save();
            pctx.globalAlpha = layerOpacity;
            if (layerBw && 'filter' in pctx) pctx.filter = 'grayscale(100%)';
            pctx.drawImage(chunk.canvases[layer], Math.floor(chunkPick.sx), Math.floor(chunkPick.sy), chunkPick.sw, chunkPick.sh, 0, 0, 1, 1);
            pctx.restore();
        }
    }

    const data = pctx.getImageData(0, 0, 1, 1).data;
    const r = data[0].toString(16).padStart(2, '0');
    const g = data[1].toString(16).padStart(2, '0');
    const b = data[2].toString(16).padStart(2, '0');
    return `#${r}${g}${b}`;
  }

  _startStroke(e) {
     return _startStroke.call(this, e);
  }

  _moveStroke(e) {
     return _moveStroke.call(this, e);
  }

  _endStroke(e = null) {
     return _endStroke.call(this, e);
  }

  _cancelStroke() {
     return _cancelStroke.call(this);
  }

  _getTipContourPaths(tip) {
    if (!tip || tip.width <= 0 || tip.height <= 0) return null;
    const tipVer = tip._tipVersion || 0;
    if (tip._contourCache && tip._contourCache.ver === tipVer) {
        return tip._contourCache.paths;
    }

    const GRID = 80;
    const P = GRID + 2;
    const THR = 40;

    if (!this._contourSampleCanvas) {
        this._contourSampleCanvas = document.createElement('canvas');
        this._contourSampleCanvas.width = GRID;
        this._contourSampleCanvas.height = GRID;
        this._contourSampleCtx = this._contourSampleCanvas.getContext('2d', { willReadFrequently: true });
    }
    const sctx = this._contourSampleCtx;
    sctx.clearRect(0, 0, GRID, GRID);
    sctx.drawImage(tip, 0, 0, GRID, GRID);
    const imgData = sctx.getImageData(0, 0, GRID, GRID).data;

    const alpha = new Uint8Array(P * P);
    for (let y = 0; y < GRID; y++) {
        const dstRow = (y + 1) * P + 1;
        const srcRow = y * GRID;
        for (let x = 0; x < GRID; x++) {
            alpha[dstRow + x] = imgData[(srcRow + x) * 4 + 3];
        }
    }

    const segments = [];
    const adj = new Map();
    const ptMap = new Map();

    const interp = (v0, v1) => {
        const d = v1 - v0;
        if (d > -0.001 && d < 0.001) return 0.5;
        const t = (THR - v0) / d;
        return t < 0 ? 0 : (t > 1 ? 1 : t);
    };
    const toNorm = (v) => {
        const n = (v - 0.5) / GRID;
        return n < 0 ? 0 : (n > 1 ? 1 : n);
    };

    const getEdgePt = (cx, cy, edgeId, a, b, c, d) => {
        let key, gx, gy;
        if (edgeId === 0) {
            key = `H:${cx},${cy}`;
            if (!ptMap.has(key)) { gx = cx + interp(a, b); gy = cy; ptMap.set(key, { x: toNorm(gx), y: toNorm(gy) }); }
        } else if (edgeId === 1) {
            key = `V:${cx + 1},${cy}`;
            if (!ptMap.has(key)) { gx = cx + 1; gy = cy + interp(b, c); ptMap.set(key, { x: toNorm(gx), y: toNorm(gy) }); }
        } else if (edgeId === 2) {
            key = `H:${cx},${cy + 1}`;
            if (!ptMap.has(key)) { gx = cx + interp(d, c); gy = cy + 1; ptMap.set(key, { x: toNorm(gx), y: toNorm(gy) }); }
        } else {
            key = `V:${cx},${cy}`;
            if (!ptMap.has(key)) { gx = cx; gy = cy + interp(a, d); ptMap.set(key, { x: toNorm(gx), y: toNorm(gy) }); }
        }
        return key;
    };

    const addSeg = (k1, k2) => {
        const idx = segments.length;
        segments.push([k1, k2]);
        let a1 = adj.get(k1);
        if (!a1) { a1 = []; adj.set(k1, a1); }
        a1.push(idx);
        let a2 = adj.get(k2);
        if (!a2) { a2 = []; adj.set(k2, a2); }
        a2.push(idx);
    };

    for (let cy = 0; cy <= GRID; cy++) {
        const r0 = cy * P;
        const r1 = (cy + 1) * P;
        for (let cx = 0; cx <= GRID; cx++) {
            const a = alpha[r0 + cx];
            const b = alpha[r0 + cx + 1];
            const c = alpha[r1 + cx + 1];
            const d = alpha[r1 + cx];
            const mask = (a >= THR ? 8 : 0) | (b >= THR ? 4 : 0) | (c >= THR ? 2 : 0) | (d >= THR ? 1 : 0);
            if (mask === 0 || mask === 15) continue;

            let pairs;
            if (mask === 1 || mask === 14) pairs = [[3, 2]];
            else if (mask === 2 || mask === 13) pairs = [[2, 1]];
            else if (mask === 3 || mask === 12) pairs = [[3, 1]];
            else if (mask === 4 || mask === 11) pairs = [[0, 1]];
            else if (mask === 6 || mask === 9) pairs = [[0, 2]];
            else if (mask === 7 || mask === 8) pairs = [[3, 0]];
            else if (mask === 5) {
                pairs = ((a + b + c + d) * 0.25 >= THR) ? [[3, 0], [2, 1]] : [[3, 2], [0, 1]];
            } else {
                pairs = ((a + b + c + d) * 0.25 >= THR) ? [[0, 1], [3, 2]] : [[3, 0], [2, 1]];
            }

            for (let i = 0; i < pairs.length; i++) {
                const k1 = getEdgePt(cx, cy, pairs[i][0], a, b, c, d);
                const k2 = getEdgePt(cx, cy, pairs[i][1], a, b, c, d);
                if (k1 !== k2) addSeg(k1, k2);
            }
        }
    }

    const used = new Uint8Array(segments.length);
    const paths = [];
    const MIN_STEP_SQ = 0.004 * 0.004;

    for (let i = 0; i < segments.length; i++) {
        if (used[i]) continue;
        used[i] = 1;
        const startKey = segments[i][0];
        let currKey = segments[i][1];
        const pts = [ptMap.get(startKey)];
        const pSecond = ptMap.get(currKey);
        if (pSecond) pts.push(pSecond);

        let closed = false;
        let guard = segments.length + 2;
        while (guard-- > 0) {
            if (currKey === startKey) {
                closed = true;
                break;
            }
            const list = adj.get(currKey);
            if (!list) break;
            let nextSeg = -1;
            for (let j = 0; j < list.length; j++) {
                if (!used[list[j]]) {
                    nextSeg = list[j];
                    break;
                }
            }
            if (nextSeg === -1) break;
            used[nextSeg] = 1;
            const s = segments[nextSeg];
            currKey = (s[0] === currKey) ? s[1] : s[0];
            if (currKey === startKey) {
                closed = true;
                break;
            }
            const nextPt = ptMap.get(currKey);
            if (nextPt) {
                const last = pts[pts.length - 1];
                const dx = nextPt.x - last.x;
                const dy = nextPt.y - last.y;
                if (dx * dx + dy * dy >= MIN_STEP_SQ) {
                    pts.push(nextPt);
                }
            }
        }
        if (pts.length >= 2) {
            paths.push({ pts, closed });
        }
    }

    tip._contourCache = { ver: tipVer, paths };
    return paths;
  }

  _ensureCursorNodes() {
    if (!this.brushCursor) return;
    if (!this._cursorTipCanvas) {
        const tipCanvas = document.createElement('canvas');
        tipCanvas.style.position = 'absolute';
        tipCanvas.style.inset = '0';
        tipCanvas.style.width = '100%';
        tipCanvas.style.height = '100%';
        tipCanvas.style.pointerEvents = 'none';
        tipCanvas.style.display = 'none';
        this.brushCursor.appendChild(tipCanvas);
        this._cursorTipCanvas = tipCanvas;
        this._cursorTipCtx = tipCanvas.getContext('2d');
    }
    if (!this._cursorOverlayEl) {
        const overlayEl = document.createElement('div');
        overlayEl.style.position = 'absolute';
        overlayEl.style.inset = '0';
        overlayEl.style.pointerEvents = 'none';
        overlayEl.style.display = 'none';
        this.brushCursor.appendChild(overlayEl);
        this._cursorOverlayEl = overlayEl;
    }
    if (!this._cursorAppearance) {
        this._cursorAppearance = {
            w: -1,
            h: -1,
            br: null,
            bg: null,
            border: null,
            boxShadow: null,
            showTip: null,
            overlayMode: null,
            overlayFalloff: -1,
            tipRef: null,
            tipVer: -1,
            tipColor: null
        };
    }
  }

  _cancelPendingHoverUpdate() {
    if (this._hoverRafId) {
        cancelAnimationFrame(this._hoverRafId);
        this._hoverRafId = null;
    }
    this._pendingHoverEvt = null;
  }

  _cloneActivePointerEvent(evt, fallbackEvt = null) {
    const src = evt || fallbackEvt;
    if (!src) return null;
    return {
        clientX: src.clientX,
        clientY: src.clientY,
        target: src.target || (fallbackEvt ? fallbackEvt.target : null),
        pointerId: src.pointerId !== undefined ? src.pointerId : (fallbackEvt ? fallbackEvt.pointerId : 0),
        pointerType: src.pointerType || (fallbackEvt ? fallbackEvt.pointerType : 'mouse'),
        pressure: src.pressure,
        tiltX: src.tiltX,
        tiltY: src.tiltY,
        twist: src.twist,
        buttons: src.buttons !== undefined ? src.buttons : (fallbackEvt ? fallbackEvt.buttons : 1),
        altKey: !!(src.altKey || (fallbackEvt && fallbackEvt.altKey)),
        ctrlKey: !!(src.ctrlKey || (fallbackEvt && fallbackEvt.ctrlKey)),
        metaKey: !!(src.metaKey || (fallbackEvt && fallbackEvt.metaKey)),
        shiftKey: !!(src.shiftKey || (fallbackEvt && fallbackEvt.shiftKey)),
        timeStamp: src.timeStamp || (fallbackEvt && fallbackEvt.timeStamp) || performance.now()
    };
  }

  _enqueueActiveMoveEvents(rawList, fallbackEvt) {
    if (!this._activeMoveQueue) this._activeMoveQueue = [];
    for (let i = 0; i < rawList.length; i++) {
        const snap = this._cloneActivePointerEvent(rawList[i], fallbackEvt);
        if (!snap || snap.clientX === undefined || snap.clientY === undefined) continue;
        this._activeMoveQueue.push(snap);
        this._latestActiveMoveEvt = snap;
    }
    if (this._activeMoveQueue.length > 96) {
        const excess = this._activeMoveQueue.length - 96;
        this._activeMoveQueue.splice(1, excess);
    }
    const latestSnap = this._cloneActivePointerEvent(fallbackEvt, null);
    if (latestSnap && latestSnap.clientX !== undefined && latestSnap.clientY !== undefined) {
        this._latestActiveMoveEvt = latestSnap;
    }
    this._scheduleActiveMoveFlush();
  }

  _scheduleActiveMoveFlush() {
    if (this._activeMoveFlushRafId) return;
    this._activeMoveFlushRafId = requestAnimationFrame(() => {
        this._activeMoveFlushRafId = 0;
        this._flushActiveMoveQueue(false);
    });
  }

  _flushActiveMoveQueue(isFromEnd = false) {
    if (!this._activeMoveQueue || this._activeMoveQueue.length === 0) {
        if (!isFromEnd && this._latestActiveMoveEvt) {
            const latestOnly = this._latestActiveMoveEvt;
            this._latestActiveMoveEvt = null;
            this._handlePickerMove(latestOnly);
            this._updateBrushCursor(latestOnly);
        }
        return;
    }
    const isActiveInteraction = this.isDrawing || this.isPanning || this.isZooming || (this.keys['r'] && this.isMouseDown);
    if (!isActiveInteraction) {
        this._activeMoveQueue.length = 0;
        this._latestActiveMoveEvt = null;
        return;
    }
    const drained = this._activeMoveQueue;
    this._activeMoveQueue = [];
    const latest = this._latestActiveMoveEvt || drained[drained.length - 1];
    this._latestActiveMoveEvt = null;

    const prevInRaf = this._inActiveMoveRaf;
    this._inActiveMoveRaf = !isFromEnd;
    try {
        flushStrokeMoveBatch(this, drained);
    } finally {
        this._inActiveMoveRaf = prevInRaf;
    }

    if (!isFromEnd && latest) {
        this._handlePickerMove(latest);
        this._updateBrushCursor(latest);
    }
  }

  _flushActiveMoveQueueSync() {
    if (this._activeMoveFlushRafId) {
        cancelAnimationFrame(this._activeMoveFlushRafId);
        this._activeMoveFlushRafId = 0;
    }
    this._flushActiveMoveQueue(true);
  }

  _clearActiveMoveQueue() {
    if (this._activeMoveFlushRafId) {
        cancelAnimationFrame(this._activeMoveFlushRafId);
        this._activeMoveFlushRafId = 0;
    }
    if (this._activeMoveQueue) {
        this._activeMoveQueue.length = 0;
    }
    this._latestActiveMoveEvt = null;
  }

  _handleHoverPointerMove(e) {
    if (e && e.clientX !== undefined && e.clientY !== undefined) {
        this.lastMousePos = { x: e.clientX, y: e.clientY };
    }
    this._updateBrushCursor(e);
    if (this._isActionKeyHeld('eyedropper_hold', e) || this._pickerIndicatorHidden === false) {
        this._scheduleHoverUpdate(e);
    }
  }

  _scheduleHoverUpdate(e) {
    if (e && e.clientX !== undefined && e.clientY !== undefined) {
        this.lastMousePos = { x: e.clientX, y: e.clientY };
    }
    this._pendingHoverEvt = {
        clientX: e.clientX,
        clientY: e.clientY,
        target: e.target,
        pointerType: e.pointerType,
        altKey: !!e.altKey,
        ctrlKey: !!e.ctrlKey,
        metaKey: !!e.metaKey,
        shiftKey: !!e.shiftKey,
        buttons: e.buttons | 0
    };
    if (!this._hoverRafId) {
        this._hoverRafId = requestAnimationFrame(() => {
            this._hoverRafId = null;
            const snap = this._pendingHoverEvt;
            this._pendingHoverEvt = null;
            if (!snap || this.isDrawing || this.isPanning || this.isZooming) return;
            this._handlePickerMove(snap);
        });
    }
  }

  _hideLiquifyCursor() {
    if (this._liquifyCursor && this._liquifyCursor.visible) {
        this._liquifyCursor.visible = false;
        if (this.cursorOverlay) {
            this.cursorOverlay.hide();
        }
    }
  }

  _hideGpuBrushCursor() {
    if (this._gpuBrushCursor && this._gpuBrushCursor.visible) {
        this._gpuBrushCursor.visible = false;
        if (this.cursorOverlay) {
            this.cursorOverlay.hide();
        }
    }
  }

  _getBrushColorRgba01(colorStr, alpha = 1.0) {
    if (!colorStr || typeof colorStr !== 'string') return [0, 0, 0, alpha];
    if (this._cachedCursorColorStr !== colorStr) {
        const rgb = hexToRgb(colorStr);
        this._cachedCursorColorStr = colorStr;
        this._cachedCursorRgb01 = [rgb.r / 255, rgb.g / 255, rgb.b / 255];
    }
    const c = this._cachedCursorRgb01;
    return [c[0], c[1], c[2], alpha];
  }

  _getTipCursorId(tip) {
    if (!tip) return 0;
    if (!tip._gpuCursorId) {
        this._nextTipCursorId = (this._nextTipCursorId || 0) + 1;
        tip._gpuCursorId = this._nextTipCursorId;
    }
    return tip._gpuCursorId;
  }

  _getDashedTipMeta(tip, s) {
    const safeS = (Number.isFinite(s) && s > 0) ? s : 1;
    const tipId = this._getTipCursorId(tip);
    const tipVer = (tip && tip._tipVersion) || 0;
    const dpr = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
    const resBucket = Math.max(64, Math.min(512, Math.ceil((safeS * dpr) / 32) * 32));
    const sBucket = safeS < 24
        ? Math.round(safeS * 2) / 2
        : (safeS < 96 ? Math.round(safeS / 2) * 2 : Math.round(safeS / 8) * 8);
    return {
        resBucket,
        dashKey: `dash:${tipId}:${tipVer}:${resBucket}:${sBucket}`
    };
  }

  _rebuildGpuBrushCursorTip() {
    const bc = this._gpuBrushCursor;
    if (!bc || bc.mode !== 0) return false;
    const tip = this.brush && this.brush.tip;
    if (!tip || tip.width <= 0 || tip.height <= 0) {
        bc.tipCanvas = null;
        bc.tipKey = '';
        return false;
    }
    const bType = this.brush.type;
    if (bType === TOOLS.AIR || bType === TOOLS.SUMI || bType === TOOLS.DRY) {
        const rawS = (this.brush.size || 1) * (this.zoom || 1);
        const s = (Number.isFinite(rawS) && rawS > 0) ? rawS : 1;
        const { resBucket, dashKey } = this._getDashedTipMeta(tip, s);
        bc.precolored = true;
        bc.tipCanvas = this._buildDashedTipCanvas(tip, resBucket, s, dashKey);
        bc.tipKey = dashKey;
        return !!(bc.tipCanvas && bc.tipCanvas.width > 0 && bc.tipCanvas.height > 0);
    }
    if (bType === TOOLS.BRUSH || bType === TOOLS.FLUID || bType === TOOLS.ERASER || bType === TOOLS.SMUDGE) {
        const tipId = this._getTipCursorId(tip);
        const tipVer = tip._tipVersion || 0;
        bc.precolored = false;
        bc.tipCanvas = tip;
        bc.tipKey = `tip:${tipId}:${tipVer}`;
        return true;
    }
    return false;
  }

  _buildDashedTipCanvas(tip, targetRes, s, cacheKey) {
    const safeRes = Math.max(64, Math.min(512, Math.round(Number.isFinite(targetRes) && targetRes > 0 ? targetRes : 64)));
    const safeS = (Number.isFinite(s) && s > 0) ? s : 16;
    if (!this._gpuDashCacheCanvas) {
        this._gpuDashCacheCanvas = document.createElement('canvas');
        this._gpuDashCacheCtx = this._gpuDashCacheCanvas.getContext('2d');
        this._gpuDashCacheKey = '';
    }
    const tc = this._gpuDashCacheCanvas;
    if (this._gpuDashCacheKey === cacheKey && tc.width === safeRes && tc.height === safeRes) {
        return tc;
    }
    this._gpuDashCacheKey = cacheKey;
    const tctx = this._gpuDashCacheCtx;
    if (tc.width !== safeRes || tc.height !== safeRes) {
        tc.width = safeRes;
        tc.height = safeRes;
    }
    tctx.globalCompositeOperation = 'source-over';
    tctx.globalAlpha = 1.0;
    tctx.clearRect(0, 0, safeRes, safeRes);
    const paths = this._getTipContourPaths(tip);
    const pxRatio = safeRes / Math.max(8, safeS);
    const smallScale = safeS < 24 ? Math.max(0.55, safeS / 24) : 1.0;
    const dash = Math.max(1.8, (5.5 * smallScale) * pxRatio);
    const gap = Math.max(1.5, (4.0 * smallScale) * pxRatio);
    if (paths && paths.length > 0) {
        tctx.save();
        tctx.lineCap = 'round';
        tctx.lineJoin = 'round';
        tctx.setLineDash([dash, gap]);
        tctx.beginPath();
        for (let pIdx = 0; pIdx < paths.length; pIdx++) {
            const poly = paths[pIdx];
            const pts = poly.pts;
            if (!pts || pts.length < 2) continue;
            tctx.moveTo(pts[0].x * safeRes, pts[0].y * safeRes);
            for (let k = 1; k < pts.length; k++) {
                tctx.lineTo(pts[k].x * safeRes, pts[k].y * safeRes);
            }
            if (poly.closed) tctx.closePath();
        }
        tctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
        tctx.lineWidth = Math.max(1.4, (2.6 * smallScale) * pxRatio);
        tctx.stroke();
        tctx.strokeStyle = 'rgba(255, 255, 255, 0.96)';
        tctx.lineWidth = Math.max(0.8, (1.3 * smallScale) * pxRatio);
        tctx.stroke();
        tctx.restore();
    } else {
        const r = safeRes * 0.48;
        tctx.save();
        tctx.lineCap = 'round';
        tctx.setLineDash([dash, gap]);
        tctx.beginPath();
        tctx.arc(safeRes * 0.5, safeRes * 0.5, r, 0, Math.PI * 2);
        tctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
        tctx.lineWidth = Math.max(1.4, (2.6 * smallScale) * pxRatio);
        tctx.stroke();
        tctx.strokeStyle = 'rgba(255, 255, 255, 0.96)';
        tctx.lineWidth = Math.max(0.8, (1.3 * smallScale) * pxRatio);
        tctx.stroke();
        tctx.restore();
    }
    return tc;
  }

  _updateBrushCursor(e) {
    if (!this.brushCursor && !this.cursorOverlay) return;

    this._updateCursor();

    if (this.isCapturingTip) {
        if (this.brushCursor && this.brushCursor.style.display !== 'none') this.brushCursor.style.display = 'none';
        if (this.brushCrosshair && this.brushCrosshair.style.display !== 'none') this.brushCrosshair.style.display = 'none';
        this._hideLiquifyCursor();
        this._hideGpuBrushCursor();
        return;
    }

    if (e && e.pointerType === 'mouse' && this.lastPenTouchTime && (performance.now() - this.lastPenTouchTime < (e.buttons === 0 ? 40 : 90))) {
        return;
    }

    if (e && e.clientX !== undefined && e.clientY !== undefined) {
        this.lastMousePos = { x: e.clientX, y: e.clientY };
    }

    // Fallback if e is missing or doesn't have coords
    const mouseX = (e && e.clientX !== undefined) ? e.clientX : this.lastMousePos.x;
    const mouseY = (e && e.clientY !== undefined) ? e.clientY : this.lastMousePos.y;

    // Clear cursor on pure touch if no pointers are touching (touch devices do not have hovering cursors)
    if (this.activePointers.size === 0 && e && e.pointerType === 'touch') {
        if (this.brushCursor && this.brushCursor.style.display !== 'none') this.brushCursor.style.display = 'none';
        if (this.brushCrosshair && this.brushCrosshair.style.display !== 'none') this.brushCrosshair.style.display = 'none';
        this._hideLiquifyCursor();
        this._hideGpuBrushCursor();
        clearGizmoHoverUI(this);
        this.stencilManager?.clearHoverUI?.();
        return;
    }

    const rect = this.getContainerRect();

    // Hide if mouse is over UI (fast path skips closest() when event targets canvas/container directly)
    const targetEl = (e && e.target instanceof Element) ? e.target : null;
    if (
        targetEl &&
        targetEl !== this.container &&
        targetEl !== this.gpuRenderer?.canvas &&
        targetEl !== this.cursorOverlay?.canvas &&
        targetEl !== this.uiLayer &&
        targetEl !== this.selectionViz &&
        targetEl !== this.cameraGuideCanvas &&
        targetEl !== this.canvasWrapper &&
        targetEl.closest('.ui-panel, #selection-mode-toolbar, #stencil-top-handle-bar, .stencil-corner-handle, button, input, select, textarea, #top-bar, #top-bar-ref')
    ) {
        if (this.brushCursor && this.brushCursor.style.display !== 'none') this.brushCursor.style.display = 'none';
        if (this.brushCrosshair && this.brushCrosshair.style.display !== 'none') this.brushCrosshair.style.display = 'none';
        this._hideLiquifyCursor();
        this._hideGpuBrushCursor();
        clearGizmoHoverUI(this);
        this.stencilManager?.clearHoverUI?.();
        this._setContainerCursor('default');
        return;
    }

    // Position relative to container
    const mX = mouseX - rect.left;
    const mY = mouseY - rect.top;

    if (!this.isDrawing && (mX < 0 || mY < 0 || mX > rect.width || mY > rect.height)) {
        if (this.brushCursor && this.brushCursor.style.display !== 'none') this.brushCursor.style.display = 'none';
        if (this.brushCrosshair && this.brushCrosshair.style.display !== 'none') this.brushCrosshair.style.display = 'none';
        this._hideLiquifyCursor();
        this._hideGpuBrushCursor();
        clearGizmoHoverUI(this);
        this.stencilManager?.clearHoverUI?.();
        return;
    }

    // Unified Transform Gizmo cursor & prompt when floating selection is active
    if (this.floatingSelection && !this.isExportMode) {
        if (this.brushCursor && this.brushCursor.style.display !== 'none') this.brushCursor.style.display = 'none';
        if (this.brushCrosshair && this.brushCrosshair.style.display !== 'none') this.brushCrosshair.style.display = 'none';
        this._hideLiquifyCursor();
        this._hideGpuBrushCursor();
        this.stencilManager?.clearHoverUI?.();
        const isAltDown = this._isActionKeyHeld('gizmo_scale_nonuniform', e);
        updateGizmoHoverUI(
            this,
            mouseX,
            mouseY,
            isAltDown,
            (this.isDrawing && this._gizmoDrag) ? this._gizmoDrag : null
        );
        return;
    } else {
        clearGizmoHoverUI(this);
    }

    // Stencil outward yellow-outline move, outside-box rotate, or Ctrl+Drag move cursor
    const isCtrlStencil = this._isActionKeyHeld('sel_move_ctrl_drag', e);
    const activeStencilDrag = (this._stencilGizmoDrag && this.stencilManager?._drag)
        ? { zone: this.stencilManager._drag.mode, cursor: this.stencilManager._hoverCursor }
        : null;
    const stencilHover = (!this.isExportMode && this.stencilManager?.state?.overlayVisible)
        ? this.stencilManager.updateHoverUI(mouseX, mouseY, isCtrlStencil && !this.activeSelectionPath, activeStencilDrag)
        : (this.stencilManager?.clearHoverUI?.(), null);
    if (stencilHover) {
        if (this.brushCursor && this.brushCursor.style.display !== 'none') this.brushCursor.style.display = 'none';
        if (this.brushCrosshair && this.brushCrosshair.style.display !== 'none') this.brushCrosshair.style.display = 'none';
        this._hideLiquifyCursor();
        this._hideGpuBrushCursor();
        this._updateCursor();
        return;
    }
    this._updateCursor();

    // Dedicated 2D canvas overlay dual-ring dotted cursor for Liquify (zero DOM lag & zero WebGL scene re-render)
    if (
        !this.isExportMode &&
        this.brush.type === TOOLS.LIQUIFY &&
        this.cursorOverlay
    ) {
        if (this.brushCursor && this.brushCursor.style.display !== 'none') this.brushCursor.style.display = 'none';
        if (this.brushCrosshair && this.brushCrosshair.style.display !== 'none') this.brushCrosshair.style.display = 'none';
        this._hideGpuBrushCursor();
        if (!this._liquifyCursor) {
            this._liquifyCursor = { visible: false, mx: 0, my: 0, radiusCss: 25, falloff: 0.5 };
        }
        const radiusCss = Math.max(2.0, (this.brush.size * this.zoom) * 0.5);
        const falloffVal = this.brush.falloff !== undefined ? this.brush.falloff : 0.5;
        this._liquifyCursor.visible = true;
        this._liquifyCursor.mx = mX;
        this._liquifyCursor.my = mY;
        this._liquifyCursor.radiusCss = radiusCss;
        this._liquifyCursor.falloff = falloffVal;
        this.cursorOverlay.renderLiquify(this._liquifyCursor);
        return;
    }
    this._hideLiquifyCursor();

    // Manage brush crosshair visibility and GPU-composited positioning
    const showCrosshair = this.isDrawing && !this.isExportMode && this.brush.type !== TOOLS.REF_MOVE;
    if (this.brushCrosshair) {
        if (showCrosshair) {
            if (this.brushCrosshair.style.display !== 'block') this.brushCrosshair.style.display = 'block';
            this.brushCrosshair.style.transform = `translate3d(${mX - 8.5}px, ${mY - 8.5}px, 0)`;
        } else if (this.brushCrosshair.style.display !== 'none') {
            this.brushCrosshair.style.display = 'none';
        }
    }

    // Hide bulky stamp cursor during active strokes (except Liquify to show deformation radius)
    if (this.isDrawing && this.brush.type !== TOOLS.LIQUIFY) {
        if (this.brushCursor && this.brushCursor.style.display !== 'none') this.brushCursor.style.display = 'none';
        this._hideGpuBrushCursor();
        return;
    }

    const tipScript = this.app?.tipScriptEngine;
    const tsActive = Boolean(tipScript && tipScript.isActive());
    const rawS = (this.brush.size || 1) * (this.zoom || 1) * (tsActive ? tipScript.runtime.scaleMult : 1.0);
    const s = (Number.isFinite(rawS) && rawS > 0) ? rawS : 1;
    const isLassoCtrlMove = Boolean(!this.isExportMode && !this.floatingSelection && this.activeSelectionPath && this._isActionKeyHeld('sel_move_ctrl_drag', e));
    const baseAngleOffset = (this.brush.type === TOOLS.AIR && this.brush.tip && !airSettings.followStroke)
        ? ((airSettings.tipAngle || 0) * Math.PI / 180)
        : (((this.brush.type === TOOLS.DRY || (this.brush.type === TOOLS.SUMI && drySettings.enabled)) && !drySettings.followStroke)
            ? ((drySettings.tipAngle || 0) * Math.PI / 180)
            : ((this.brush.type === TOOLS.SUMI && this.brush.tip && !sumiSettings.followStroke)
                ? ((sumiSettings.tipAngle || 0) * Math.PI / 180)
                : ((this.brush.type === TOOLS.FLUID && this.brush.tip)
                    ? ((oilSettings.mode && oilSettings.mode !== 'fluid')
                        ? (!oilSettings.followStroke ? ((oilSettings.tipAngle || 0) * Math.PI / 180) : 0)
                        : (!fluidSettings.followStroke ? ((fluidSettings.tipAngle || 0) * Math.PI / 180) : 0))
                    : 0)));
    const angleOffset = baseAngleOffset + (tsActive ? ((tipScript.runtime.rotDeg * Math.PI) / 180) : 0);

    // Dedicated 2D canvas overlay cursor rendering for painting/sculpting/erasing/picking tools (zero WebGL swapchain lag)
    const bType = this.brush.type;
    const isGpuCursorTool = (
        bType === TOOLS.WIREFRAME ||
        bType === TOOLS.AIR ||
        bType === TOOLS.SUMI ||
        bType === TOOLS.DRY ||
        bType === TOOLS.BRUSH ||
        bType === TOOLS.FLUID ||
        bType === TOOLS.ERASER ||
        bType === TOOLS.SMUDGE ||
        bType === TOOLS.PICKER
    );
    const activeTipCanvas = tsActive ? (tipScript.getLiveTipCanvas(this.brush.tip) || this.brush.tip) : this.brush.tip;
    const activeColor = tsActive ? tipScript.applyColorModifiers(this.brush.color) : this.brush.color;
    const hasValidTip = !!(activeTipCanvas && activeTipCanvas.width > 0 && activeTipCanvas.height > 0);
    if (
        this.cursorOverlay &&
        !this.isExportMode &&
        !isLassoCtrlMove &&
        isGpuCursorTool
    ) {
        if (this.brushCursor && this.brushCursor.style.display !== 'none') this.brushCursor.style.display = 'none';
        if (!this._gpuBrushCursor) {
            this._gpuBrushCursor = {
                visible: false, mode: 1, mx: 0, my: 0, w: 0, h: 0, angle: 0, mirrored: false,
                isRect: false, isDashed: false, fillRgba: [0, 0, 0, 0], borderRgba: [0, 0, 0, 0.4],
                borderWidth: 1, tipCanvas: null, tipKey: '', tintRgba: [1, 1, 1, 1], precolored: false
            };
        }
        const bc = this._gpuBrushCursor;
        bc.visible = true;
        bc.mx = mX;
        bc.my = mY;
        bc.w = s;
        bc.angle = (this.rotation || 0) + angleOffset;
        bc.mirrored = !!this.isMirrored;

        if (this.brush.type === TOOLS.WIREFRAME) {
            bc.mode = 1;
            bc.h = s;
            bc.isRect = false;
            bc.isDashed = false;
            bc.fillRgba = [0, 0, 0, 0];
            bc.borderRgba = [0, 0, 0, 0.4];
            bc.borderWidth = 1.0;
        } else if (this.brush.type === TOOLS.AIR || this.brush.type === TOOLS.SUMI || this.brush.type === TOOLS.DRY) {
            bc.h = s;
            if (hasValidTip) {
                const tip = activeTipCanvas;
                const { resBucket, dashKey } = this._getDashedTipMeta(tip, s);
                bc.mode = 0;
                bc.precolored = true;
                bc.tipCanvas = this._buildDashedTipCanvas(tip, resBucket, s, dashKey);
                bc.tipKey = dashKey;
                bc.tintRgba = [1, 1, 1, 1];
            } else {
                const isDrySumi = this.brush.type === TOOLS.DRY || (this.brush.type === TOOLS.SUMI && drySettings.enabled);
                bc.mode = 1;
                bc.isRect = !!(isDrySumi && drySettings.tuftShape === 'square');
                bc.isDashed = true;
                bc.fillRgba = [0, 0, 0, 0];
                bc.borderWidth = 1.5;
                if (this.brush.type === TOOLS.SUMI || this.brush.type === TOOLS.DRY) {
                    if (isDrySumi) {
                        bc.borderRgba = drySettings.waxiness >= 65
                            ? [138 / 255, 90 / 255, 24 / 255, 1.0]
                            : [31 / 255, 31 / 255, 31 / 255, 1.0];
                    } else if (sumiSettings.mode === 'eraser') {
                        bc.borderRgba = [215 / 255, 68 / 255, 80 / 255, 1.0];
                    } else if (sumiSettings.mode === 'water') {
                        bc.borderRgba = [38 / 255, 118 / 255, 210 / 255, 1.0];
                    } else {
                        bc.borderRgba = [17 / 255, 17 / 255, 17 / 255, 1.0];
                    }
                } else {
                    bc.borderRgba = [51 / 255, 51 / 255, 51 / 255, 1.0];
                }
            }
        } else if (this.brush.type === TOOLS.BRUSH || this.brush.type === TOOLS.FLUID) {
            if (hasValidTip) {
                const tip = activeTipCanvas;
                const tipId = this._getTipCursorId(tip);
                const tipVer = tip._tipVersion || 0;
                bc.mode = 0;
                bc.h = s;
                bc.precolored = false;
                bc.tipCanvas = tip;
                bc.tipKey = `tip:${tipId}:${tipVer}`;
                bc.tintRgba = this._getBrushColorRgba01(activeColor, 1.0);
            } else {
                bc.mode = 1;
                bc.h = (this.brush.type === TOOLS.BRUSH) ? s / 2 : s;
                bc.isRect = false;
                bc.isDashed = false;
                bc.fillRgba = this._getBrushColorRgba01(activeColor, 1.0);
                bc.borderRgba = [0, 0, 0, 0.4];
                bc.borderWidth = 1.0;
            }
        } else if (this.brush.type === TOOLS.ERASER || this.brush.type === TOOLS.SMUDGE) {
            const isEraser = this.brush.type === TOOLS.ERASER;
            if (hasValidTip) {
                const tip = activeTipCanvas;
                const tipId = this._getTipCursorId(tip);
                const tipVer = tip._tipVersion || 0;
                bc.mode = 0;
                bc.h = s;
                bc.precolored = false;
                bc.tipCanvas = tip;
                bc.tipKey = `tip:${tipId}:${tipVer}`;
                bc.tintRgba = isEraser
                    ? [1.0, 68 / 255, 68 / 255, 0.25]
                    : [59 / 255, 130 / 255, 246 / 255, 0.25];
            } else {
                bc.mode = 1;
                bc.h = s / 2;
                bc.isRect = true;
                bc.isDashed = false;
                bc.fillRgba = [0, 0, 0, 0];
                bc.borderRgba = isEraser
                    ? [1.0, 68 / 255, 68 / 255, 1.0]
                    : [59 / 255, 130 / 255, 246 / 255, 1.0];
                bc.borderWidth = 2.0;
            }
        } else {
            bc.mode = 1;
            bc.h = s;
            bc.isRect = true;
            bc.isDashed = false;
            bc.fillRgba = this._getBrushColorRgba01(activeColor, 1.0);
            bc.borderRgba = [0, 0, 0, 0.4];
            bc.borderWidth = 1.0;
        }
        this.cursorOverlay.renderBrushCursor(bc);
        return;
    }

    this._hideGpuBrushCursor();
    if (!this.brushCursor) return;
    if (this.brushCursor.style.display !== 'block') {
        this.brushCursor.style.display = 'block';
    }

    this._ensureCursorNodes();

    let w = s;
    let h = s;
    let br = '0px';
    let bgColor = this.brush.color;
    let border = '1px solid rgba(0, 0, 0, 0.4)';
    let boxShadow = 'none';
    let showTip = false;
    let tipColor = this.brush.color;
    let overlayMode = 'none';

    if (this.isExportMode) {
        w = 32;
        h = 32;
        bgColor = 'transparent';
        border = '2px solid #000';
        br = '0';
        overlayMode = 'export';
    } else if (!this.floatingSelection && this.activeSelectionPath && this._isActionKeyHeld('sel_move_ctrl_drag', e)) {
        w = 14;
        h = 14;
        br = '50%';
        bgColor = 'transparent';
        border = '2px solid #ffff00';
        overlayMode = 'lasso-move';
    } else if (this.brush.type === TOOLS.WIREFRAME) {
        br = '50%';
        bgColor = 'transparent';
    } else if (this.brush.type === TOOLS.AIR || this.brush.type === TOOLS.SUMI || this.brush.type === TOOLS.DRY) {
        if (hasValidTip) {
            h = s;
            br = '0px';
            bgColor = 'transparent';
            border = 'none';
            showTip = true;
            const dpr = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
            const resBucket = Math.max(64, Math.min(512, Math.ceil((s * dpr) / 32) * 32));
            const sBucket = s < 24
                ? Math.round(s * 2) / 2
                : (s < 96 ? Math.round(s / 2) * 2 : Math.round(s / 8) * 8);
            tipColor = `__air_dashed__:${resBucket}:${sBucket}`;
        } else {
            const isDrySumi = this.brush.type === TOOLS.DRY || (this.brush.type === TOOLS.SUMI && drySettings.enabled);
            br = (isDrySumi && drySettings.tuftShape === 'square') ? '0px' : '50%';
            bgColor = 'transparent';
            border = (this.brush.type === TOOLS.SUMI || this.brush.type === TOOLS.DRY)
                ? (isDrySumi
                    ? (drySettings.waxiness >= 65 ? '1.5px dashed #8a5a18' : '1.5px dashed #1f1f1f')
                    : (sumiSettings.mode === 'eraser' ? '1.5px dashed #d74450' : (sumiSettings.mode === 'water' ? '1.5px dashed #2676d2' : '1.5px dashed #111111')))
                : '1.5px dashed #333333';
        }
    } else if (this.brush.type === TOOLS.BRUSH || this.brush.type === TOOLS.FLUID) {
        if (hasValidTip) {
            h = s;
            bgColor = 'transparent';
            border = 'none';
            showTip = true;
            tipColor = this.brush.color;
        } else {
            h = (this.brush.type === TOOLS.BRUSH) ? s / 2 : s;
            br = '50%';
        }
    } else if (this.brush.type === TOOLS.ERASER || this.brush.type === TOOLS.SMUDGE) {
        if (hasValidTip) {
            h = s;
            bgColor = 'transparent';
            border = 'none';
            showTip = true;
            tipColor = this.brush.type === TOOLS.ERASER ? 'rgba(255, 68, 68, 0.25)' : 'rgba(59, 130, 246, 0.25)';
        } else {
            h = s / 2;
            bgColor = 'transparent';
            border = this.brush.type === TOOLS.ERASER ? '2px solid #ff4444' : '2px solid #3b82f6';
        }
    } else if (this.brush.type === TOOLS.REF_MOVE) {
        w = 24;
        h = 24;
        bgColor = 'rgba(59, 130, 246, 0.4)';
        border = '2px solid #fff';
        br = '2px';
        overlayMode = 'ref';
    } else if (this.brush.type === TOOLS.LASSO) {
        const isCtrlMove = Boolean(this._isActionKeyHeld('sel_move_ctrl_drag', e) && this.activeSelectionPath);
        const isAdd = this._isActionKeyHeld('lasso_add_hold', e);
        const isSub = this._isActionKeyHeld('lasso_sub_hold', e);
        w = 12;
        h = 12;
        br = '50%';
        bgColor = 'transparent';
        if (isCtrlMove) {
            w = 14;
            h = 14;
            border = '2px solid #ffff00';
            overlayMode = 'lasso-move';
        } else if (isSub) {
            border = '2px solid #ef4444';
            overlayMode = 'lasso-sub';
        } else if (isAdd) {
            border = '2px solid #10b981';
            overlayMode = 'lasso-add';
        } else if (selectionSettings.subtool === 'wand') {
            border = '2px solid #3b82f6';
            overlayMode = 'lasso-wand';
        } else if (selectionSettings.subtool === 'color') {
            border = '2px solid #a855f7';
            overlayMode = 'lasso-color';
        } else {
            w = 10;
            h = 10;
            border = '1px solid black';
        }
    } else if (this.brush.type === TOOLS.LIQUIFY) {
        w = s;
        h = s;
        br = '0px';
        bgColor = 'transparent';
        border = 'none';
        boxShadow = 'none';
        overlayMode = 'liquify';
    }

    const ap = this._cursorAppearance;
    const st = this.brushCursor.style;
    const overlayFalloff = overlayMode === 'liquify' ? (this.brush.falloff !== undefined ? this.brush.falloff : 0.5) : -1;

    if (ap.w !== w) {
        ap.w = w;
        st.width = `${w}px`;
    }
    if (ap.h !== h) {
        ap.h = h;
        st.height = `${h}px`;
    }
    if (ap.br !== br) {
        ap.br = br;
        st.borderRadius = br;
    }
    if (ap.bg !== bgColor) {
        ap.bg = bgColor;
        st.backgroundColor = bgColor;
    }
    if (ap.border !== border) {
        ap.border = border;
        st.border = border;
    }
    if (ap.boxShadow !== boxShadow) {
        ap.boxShadow = boxShadow;
        st.boxShadow = boxShadow;
    }

    if (ap.overlayMode !== overlayMode || (overlayMode === 'liquify' && ap.overlayFalloff !== overlayFalloff)) {
        ap.overlayMode = overlayMode;
        ap.overlayFalloff = overlayFalloff;
        const ov = this._cursorOverlayEl;
        if (overlayMode === 'export') {
            ov.innerHTML = '<div style="position:absolute;top:50%;left:0;right:0;height:1px;background:rgba(0,0,0,0.5)"></div><div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:rgba(0,0,0,0.5)"></div><div style="position:absolute;top:0;left:0;width:4px;height:4px;border-top:2px solid black;border-left:2px solid black"></div><div style="position:absolute;bottom:0;right:0;width:4px;height:4px;border-bottom:2px solid black;border-right:2px solid black"></div>';
            ov.style.display = 'block';
        } else if (overlayMode === 'ref') {
            ov.innerHTML = '<div style="position:absolute;top:50%;left:5px;right:5px;height:2px;background:white;transform:translateY(-50%)"></div><div style="position:absolute;left:50%;top:5px;bottom:5px;width:2px;background:white;transform:translateX(-50%)"></div>';
            ov.style.display = 'block';
        } else if (overlayMode === 'lasso-add') {
            ov.innerHTML = '<div class="lasso-mod-badge lasso-mod-add">+</div>';
            ov.style.display = 'block';
        } else if (overlayMode === 'lasso-sub') {
            ov.innerHTML = '<div class="lasso-mod-badge lasso-mod-sub">−</div>';
            ov.style.display = 'block';
        } else if (overlayMode === 'lasso-move') {
            ov.innerHTML = '<div class="lasso-mod-badge lasso-mod-move">MOVE</div>';
            ov.style.display = 'block';
        } else if (overlayMode === 'lasso-wand') {
            ov.innerHTML = '<div class="lasso-mod-badge lasso-mod-wand">WAND</div>';
            ov.style.display = 'block';
        } else if (overlayMode === 'lasso-color') {
            ov.innerHTML = '<div class="lasso-mod-badge lasso-mod-color">KEY</div>';
            ov.style.display = 'block';
        } else if (overlayMode === 'liquify') {
            const rInnerRatio = Math.max(0, Math.min(1, 1.0 - overlayFalloff));
            const innerR = rInnerRatio >= 0.96 ? 48.0 : (49.0 * rInnerRatio);
            const innerCircle = innerR >= 2.0
                ? `<circle cx="50" cy="50" r="${innerR.toFixed(2)}" fill="none" stroke="rgba(0,0,0,0.6)" stroke-width="2.2" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"/><circle cx="50" cy="50" r="${innerR.toFixed(2)}" fill="none" stroke="rgba(255,255,255,0.92)" stroke-width="1.2" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"/>`
                : '';
            ov.innerHTML = `<svg width="100%" height="100%" viewBox="0 0 100 100" style="display:block;overflow:visible"><circle cx="50" cy="50" r="49" fill="none" stroke="rgba(0,0,0,0.6)" stroke-width="2.4" vector-effect="non-scaling-stroke"/><circle cx="50" cy="50" r="49" fill="none" stroke="rgba(255,255,255,0.95)" stroke-width="1.3" vector-effect="non-scaling-stroke"/>${innerCircle}</svg>`;
            ov.style.display = 'block';
        } else {
            ov.style.display = 'none';
            ov.innerHTML = '';
        }
    }

    if (ap.showTip !== showTip) {
        ap.showTip = showTip;
        this._cursorTipCanvas.style.display = showTip ? 'block' : 'none';
    }

    if (showTip && this.brush.tip) {
        const tip = this.brush.tip;
        const tipVer = tip._tipVersion || 0;
        if (ap.tipRef !== tip || ap.tipVer !== tipVer || ap.tipColor !== tipColor) {
            ap.tipRef = tip;
            ap.tipVer = tipVer;
            ap.tipColor = tipColor;
            const tc = this._cursorTipCanvas;
            const tctx = this._cursorTipCtx;
            if (typeof tipColor === 'string' && tipColor.startsWith('__air_dashed__:')) {
                const targetRes = Math.max(64, parseInt(tipColor.split(':')[1], 10) || 128);
                if (tc.width !== targetRes || tc.height !== targetRes) {
                    tc.width = targetRes;
                    tc.height = targetRes;
                }
                tctx.globalCompositeOperation = 'source-over';
                tctx.globalAlpha = 1.0;
                tctx.clearRect(0, 0, targetRes, targetRes);
                const paths = this._getTipContourPaths(tip);
                const pxRatio = targetRes / Math.max(8, s);
                const smallScale = s < 24 ? Math.max(0.55, s / 24) : 1.0;
                const dash = Math.max(1.8, (5.5 * smallScale) * pxRatio);
                const gap = Math.max(1.5, (4.0 * smallScale) * pxRatio);
                if (paths && paths.length > 0) {
                    tctx.save();
                    tctx.lineCap = 'round';
                    tctx.lineJoin = 'round';
                    tctx.setLineDash([dash, gap]);
                    tctx.beginPath();
                    for (let pIdx = 0; pIdx < paths.length; pIdx++) {
                        const poly = paths[pIdx];
                        const pts = poly.pts;
                        if (!pts || pts.length < 2) continue;
                        tctx.moveTo(pts[0].x * targetRes, pts[0].y * targetRes);
                        for (let k = 1; k < pts.length; k++) {
                            tctx.lineTo(pts[k].x * targetRes, pts[k].y * targetRes);
                        }
                        if (poly.closed) tctx.closePath();
                    }
                    tctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
                    tctx.lineWidth = Math.max(1.4, (2.6 * smallScale) * pxRatio);
                    tctx.stroke();
                    tctx.strokeStyle = 'rgba(255, 255, 255, 0.96)';
                    tctx.lineWidth = Math.max(0.8, (1.3 * smallScale) * pxRatio);
                    tctx.stroke();
                    tctx.restore();
                } else {
                    const r = targetRes * 0.48;
                    tctx.save();
                    tctx.lineCap = 'round';
                    tctx.setLineDash([dash, gap]);
                    tctx.beginPath();
                    tctx.arc(targetRes * 0.5, targetRes * 0.5, r, 0, Math.PI * 2);
                    tctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
                    tctx.lineWidth = Math.max(1.4, (2.6 * smallScale) * pxRatio);
                    tctx.stroke();
                    tctx.strokeStyle = 'rgba(255, 255, 255, 0.96)';
                    tctx.lineWidth = Math.max(0.8, (1.3 * smallScale) * pxRatio);
                    tctx.stroke();
                    tctx.restore();
                }
            } else {
                const tw = Math.max(1, tip.width || 128);
                const th = Math.max(1, tip.height || 128);
                if (tc.width !== tw || tc.height !== th) {
                    tc.width = tw;
                    tc.height = th;
                }
                tctx.clearRect(0, 0, tw, th);
                tctx.globalCompositeOperation = 'source-over';
                tctx.drawImage(tip, 0, 0, tw, th);
                tctx.globalCompositeOperation = 'source-in';
                tctx.fillStyle = tipColor;
                tctx.fillRect(0, 0, tw, th);
                tctx.globalCompositeOperation = 'source-over';
            }
        }
    }

    let transform = `translate3d(${mX - w * 0.5}px, ${mY - h * 0.5}px, 0) rotate(${(this.rotation || 0) + angleOffset}rad)`;
    if (this.isMirrored) {
        transform += ' scaleX(-1)';
    }
    st.transform = transform;
  }

  _drawLasso(from, to) {
    return drawLasso(this, from, to);
  }

  _updateSelectionPreview() {
    return updateSelectionPreview(this);
  }

  captureReferenceImagesState() {
    return this.referenceImages.map(ref => {
        return {
            id: ref.id,
            name: ref.name,
            img: ref.img, 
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

  restoreReferenceImagesState(state) {
    this.referenceImages.forEach(ref => {
        if (ref.element) ref.element.remove();
    });
    this.referenceImages = [];

    state.forEach(savedState => {
        const el = document.createElement('img');
        el.src = savedState.img.src;
        el.className = 'absolute pointer-events-none board-ref-image';
        el.style.left = `-${savedState.img.width/2}px`;
        el.style.top = `-${savedState.img.height/2}px`;
        this.refLayer.appendChild(el);

        const ref = {
            id: savedState.id,
            name: savedState.name,
            img: savedState.img,
            element: el,
            x: savedState.x,
            y: savedState.y,
            rotation: savedState.rotation,
            scale: savedState.scale,
            opacity: savedState.opacity,
            mirrorX: savedState.mirrorX,
            mirrorY: savedState.mirrorY,
            gpuDirty: true,
            extractedPalette: savedState.extractedPalette ? [...savedState.extractedPalette] : null
        };
        if (savedState.img && !savedState.img.complete) {
            savedState.img.addEventListener('load', () => {
                ref.gpuDirty = true;
                if (this.gpuRenderer) this.gpuRenderer.requestRender();
            }, { once: true });
        }
        this.referenceImages.push(ref);
    });

    this.selectedRefIndex = this.referenceImages.length - 1;
    this.refsDirty = true;
    this.refresh();
    if (this.onReferenceImagesChange) {
        this.onReferenceImagesChange();
    }
  }

  removeReferenceImage(index, pushHistory = true) {
      if (index >= 0 && index < this.referenceImages.length) {
          if (pushHistory) {
              this._pushHistory({
                  type: 'reference_change',
                  referenceImagesState: this.captureReferenceImagesState()
              });
              this._clearStack(this.redoStack);
          }

          const ref = this.referenceImages[index];
          if (ref.element) ref.element.remove();
          this.referenceImages.splice(index, 1);
          this.refsDirty = true;
          if (this.selectedRefIndex === index) {
              this.selectedRefIndex = this.referenceImages.length - 1;
          } else if (this.selectedRefIndex > index) {
              this.selectedRefIndex--;
          }
          this.refresh();
          if (this.onReferenceImagesChange) {
              this.onReferenceImagesChange();
          }
      }
  }

  extractPaletteFromRef(index) {
      const ref = this.referenceImages[index];
      if (!ref) return Promise.resolve();
      
      return new Promise((resolve) => {
          const canvas = document.createElement('canvas');
          const ctx = canvas.getContext('2d');
          canvas.width = 128;
          canvas.height = 128;
          ctx.drawImage(ref.img, 0, 0, 128, 128);
          const data = ctx.getImageData(0, 0, 128, 128).data;
          
          const candidates = [];
          for (let i = 0; i < data.length; i += 4 * 4) {
              const r = data[i], g = data[i+1], b = data[i+2], a = data[i+3];
              if (a < 220) continue;
              if (r > 245 && g > 245 && b > 245) continue;
              const lum = 0.299 * r + 0.587 * g + 0.114 * b;
              candidates.push({ color: [r, g, b], lum });
          }

          function rgbToHsl(r, g, b) {
              r /= 255; g /= 255; b /= 255;
              const max = Math.max(r, g, b), min = Math.min(r, g, b);
              let h, s, l = (max + min) / 2;

              if (max === min) {
                  h = s = 0;
              } else {
                  const d = max - min;
                  s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
                  switch (max) {
                      case r: h = (g - b) / d + (g < b ? 6 : 0); break;
                      case g: h = (b - r) / d + 2; break;
                      case b: h = (r - g) / d + 4; break;
                  }
                  h /= 6;
              }
              return { h: h * 360, s: s * 100, l: l * 100 };
          }

          function colorDistance(c1, c2) {
              const r1 = c1[0], g1 = c1[1], b1 = c1[2];
              const r2 = c2[0], g2 = c2[1], b2 = c2[2];
              
              const hsl1 = rgbToHsl(r1, g1, b1);
              const hsl2 = rgbToHsl(r2, g2, b2);
              
              if (hsl1.s > 10 && hsl2.s > 10) {
                  const dh = Math.min(Math.abs(hsl1.h - hsl2.h), 360 - Math.abs(hsl1.h - hsl2.h));
                  const ds = Math.abs(hsl1.s - hsl2.s);
                  const dl = Math.abs(hsl1.l - hsl2.l);
                  return (dh / 180) * 120 + (ds / 100) * 30 + (dl / 100) * 30;
              } else {
                  const dr = r1 - r2;
                  const dg = g1 - g2;
                  const db = b1 - b2;
                  return Math.sqrt(2 * dr * dr + 4 * dg * dg + 3 * db * db);
              }
          }

          function getDiverseColors(srcCandidates, count) {
              if (srcCandidates.length === 0) return [];
              
              const colorCounts = {};
              for (const cand of srcCandidates) {
                  const [r, g, b] = cand.color;
                  const qr = Math.round(r / 16) * 16;
                  const qg = Math.round(g / 16) * 16;
                  const qb = Math.round(b / 16) * 16;
                  const key = `${qr},${qg},${qb}`;
                  
                  if (!colorCounts[key]) {
                      colorCounts[key] = {
                          sumR: 0, sumG: 0, sumB: 0,
                          count: 0
                      };
                  }
                  colorCounts[key].count++;
                  colorCounts[key].sumR += r;
                  colorCounts[key].sumG += g;
                  colorCounts[key].sumB += b;
              }
              
              const uniqueList = Object.keys(colorCounts).map(key => {
                  const val = colorCounts[key];
                  const avgColor = [
                      Math.round(val.sumR / val.count),
                      Math.round(val.sumG / val.count),
                      Math.round(val.sumB / val.count)
                  ];
                  return {
                      color: avgColor,
                      count: val.count,
                      hsl: rgbToHsl(avgColor[0], avgColor[1], avgColor[2])
                  };
              });
              
              const selected = [];
              for (let step = 0; step < count; step++) {
                  if (uniqueList.length === 0) break;
                  
                  let bestCand = null;
                  let bestScore = -Infinity;
                  let bestIndex = -1;
                  
                  for (let i = 0; i < uniqueList.length; i++) {
                      const cand = uniqueList[i];
                      const baseScore = cand.count * (1.0 + (cand.hsl.s / 100) * 3.5);
                      
                      let minDistance = Infinity;
                      for (const sel of selected) {
                          const dist = colorDistance(cand.color, sel);
                          if (dist < minDistance) {
                              minDistance = dist;
                          }
                      }
                      
                      let penalty = 1.0;
                      if (selected.length > 0) {
                          penalty = Math.min(1.0, minDistance / 50);
                      }
                      
                      const finalScore = baseScore * penalty;
                      if (finalScore > bestScore) {
                          bestScore = finalScore;
                          bestCand = cand;
                          bestIndex = i;
                      }
                  }
                  
                  if (bestCand && bestScore > 0) {
                      selected.push(bestCand.color);
                      uniqueList.splice(bestIndex, 1);
                  } else {
                      break;
                  }
              }
              return selected;
          }

          // Categorize into 3 buckets
          const lights = candidates.filter(c => c.lum >= 170).sort((a,b) => b.lum - a.lum);
          const shadows = candidates.filter(c => c.lum <= 85).sort((a,b) => a.lum - b.lum);
          const mids = candidates.filter(c => c.lum > 85 && c.lum < 170).sort((a,b) => Math.abs(128 - a.lum) - Math.abs(128 - b.lum));

          const totalSlots = 12;
          const pL = getDiverseColors(lights, totalSlots);
          const pM = getDiverseColors(mids, totalSlots);
          const pS = getDiverseColors(shadows, totalSlots);

          // Convert diverse candidate colors to HSL for analytical diagnostics
          const hslL = pL.map(c => rgbToHsl(c[0], c[1], c[2]));
          const hslM = pM.map(c => rgbToHsl(c[0], c[1], c[2]));
          const hslS = pS.map(c => rgbToHsl(c[0], c[1], c[2]));

          // Function to determine if two HSL colors are relatively same-ish in hue and lightness value
          function areSameIsh(cA, cB) {
              const dh = Math.min(Math.abs(cA.h - cB.h), 360 - Math.abs(cA.h - cB.h));
              const dl = Math.abs(cA.l - cB.l);
              if (cA.s < 10 && cB.s < 10) {
                  return dl < 8; // Under low saturation, lightness is the primary identifier
              }
              return (dh < 30 && dl < 12);
          }

          // Runs diagnostics on 'how different are you?' to get number of unique hue/value actors
          function getDistinctCount(hslList) {
              if (hslList.length === 0) return 0;
              const distinct = [];
              for (const color of hslList) {
                  let isNew = true;
                  for (const existing of distinct) {
                      if (areSameIsh(color, existing)) {
                          isNew = false;
                          break;
                      }
                  }
                  if (isNew) {
                      distinct.push(color);
                  }
              }
              return distinct.length;
          }

          const hasL = pL.length > 0;
          const hasM = pM.length > 0;
          const hasS = pS.length > 0;

          const minL = hasL ? 1 : 0;
          const minM = hasM ? 1 : 0;
          const minS = hasS ? 1 : 0;

          const divL = hasL ? Math.max(1, getDistinctCount(hslL)) : 0;
          const divM = hasM ? Math.max(1, getDistinctCount(hslM)) : 0;
          const divS = hasS ? Math.max(1, getDistinctCount(hslS)) : 0;

          const wL = Math.pow(divL, 1.5);
          const wM = Math.pow(divM, 1.5);
          const wS = Math.pow(divS, 1.5);

          const totalWeight = wL + wM + wS;
          const remSlots = Math.max(0, 12 - minL - minM - minS);

          let shareL = 0, shareM = 0, shareS = 0;

          if (totalWeight > 0 && remSlots > 0) {
              const quotaL = remSlots * (wL / totalWeight);
              const quotaM = remSlots * (wM / totalWeight);
              const quotaS = remSlots * (wS / totalWeight);

              shareL = Math.floor(quotaL);
              shareM = Math.floor(quotaM);
              shareS = Math.floor(quotaS);

              let leftover = remSlots - (shareL + shareM + shareS);

              if (leftover > 0) {
                  const remL = quotaL - shareL;
                  const remM = quotaM - shareM;
                  const remS = quotaS - shareS;

                  const sortCandidates = [
                      { id: 'L', rem: remL, active: hasL },
                      { id: 'M', rem: remM, active: hasM },
                      { id: 'S', rem: remS, active: hasS }
                  ].filter(c => c.active);

                  sortCandidates.sort((a, b) => b.rem - a.rem);

                  for (let i = 0; i < leftover && i < sortCandidates.length; i++) {
                      if (sortCandidates[i].id === 'L') shareL++;
                      else if (sortCandidates[i].id === 'M') shareM++;
                      else if (sortCandidates[i].id === 'S') shareS++;
                  }
              }
          }

          let nL = minL + shareL;
          let nM = minM + shareM;
          let nS = minS + shareS;

          const capL = pL.length;
          const capM = pM.length;
          const capS = pS.length;

          let excess = 0;
          if (nL > capL) { excess += (nL - capL); nL = capL; }
          if (nS > capS) { excess += (nS - capS); nS = capS; }
          if (nM > capM) { excess += (nM - capM); nM = capM; }

          if (excess > 0) {
              const capCats = [
                  { id: 'M', cap: capM, cur: nM, weight: wM },
                  { id: 'L', cap: capL, cur: nL, weight: wL },
                  { id: 'S', cap: capS, cur: nS, weight: wS }
              ];
              capCats.sort((a, b) => b.weight - a.weight);

              for (const cat of capCats) {
                  const avail = cat.cap - cat.cur;
                  if (avail > 0) {
                      const toAdd = Math.min(excess, avail);
                      cat.cur += toAdd;
                      excess -= toAdd;
                  }
                  if (excess <= 0) break;
              }

              for (const cat of capCats) {
                  if (cat.id === 'L') nL = cat.cur;
                  else if (cat.id === 'M') nM = cat.cur;
                  else if (cat.id === 'S') nS = cat.cur;
              }
          }

          const extractedLights = pL.slice(0, nL);
          const extractedMids = pM.slice(0, nM);
          const extractedShadows = pS.slice(0, nS);

          const colorToLum = c => 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
          extractedLights.sort((a,b) => colorToLum(b) - colorToLum(a));

          const final12 = [...extractedLights, ...extractedMids, ...extractedShadows];
          final12.sort((a,b) => colorToLum(b) - colorToLum(a)); 

          const colorArray = final12.map(c => {
              return `#${((1 << 24) + (c[0] << 16) + (c[1] << 8) + c[2]).toString(16).slice(1).toUpperCase()}`;
          });
          
          const swatchCanvas = document.createElement('canvas');
          const sCtx = swatchCanvas.getContext('2d');
          swatchCanvas.width = colorArray.length * 20; 
          swatchCanvas.height = 20;
          
          colorArray.forEach((c, i) => {
              sCtx.fillStyle = c;
              sCtx.fillRect(i * 20, 0, 20, 20);
          });

          const swatchImg = new Image();
          swatchImg.onload = () => {
              const x = ref.x;
              const y = ref.y - (ref.img.height * ref.scale / 2) - 15;
              const swatchRef = this.addReferenceImage(swatchImg, `Palette: ${ref.name}`, x, y);
              swatchRef.extractedPalette = colorArray;
              this.refresh();
              this._status('PALETTE EXTRACTED (12 VALUES)');
              if (this.onPaletteExtracted) this.onPaletteExtracted(colorArray);
              resolve();
          };
          swatchImg.src = swatchCanvas.toDataURL();
      });
  }

  cropRefImage(index) { this._status('CROP TOOL ACTIVE (WIP)'); }
  knifeRefImage(index) { this._status('KNIFE TOOL ACTIVE (WIP)'); }
  colorCorrectRefImage(index) { this._status('COLOR TOOLS ACTIVE (WIP)'); }

  _processLassoSelection(e = null) {
    return processLassoSelection(this, e);
  }

  normalizeSelectionPath(path) {
    return normalizeSelectionPath(path);
  }

  drawSelectionMask(maskCtx, activeSelectionPath, lx, ly) {
    return drawSelectionMask(maskCtx, activeSelectionPath, lx, ly);
  }

  clearSelection() {
      this.gpuRenderer?.commitQueue?.flush?.(this);
      this.gpuRenderer?.sumiSolver?.onSelectionWillChange?.(this);
      if (this._pinDragRafId) {
          cancelAnimationFrame(this._pinDragRafId);
          this._pinDragRafId = null;
      }
      this.isDraggingPin = null;
      this.activeSelectionPath = null;
      bumpSelectionVersion(this);
      this.floatingSelection = null;
      this._gizmoDrag = null;
      this.transformHistory = [];
      this.transformRedoHistory = [];
      clearGizmoHoverUI(this);
      this._updateSelectionPreview();
      this.refresh();
      this._status('READY');
  }

  _applySelection() {
    return applySelection(this);
  }

  _handlePickerMove(e) {
    if (this._isActionKeyHeld('eyedropper_hold', e) && !this.isDrawing && this.brush.type !== TOOLS.LASSO && !this.floatingSelection) {
      const color = this.pickColor(e.clientX, e.clientY);
      this._notifyPicker(e.clientX, e.clientY, color, false);
    } else {
      this._notifyPicker(null);
    }
  }

  _notifyPicker(x, y, color, shouldSet = true) {
    if (!this._colorPickerIndicator) {
      this._colorPickerIndicator = document.getElementById('color-picker-indicator');
    }
    const el = this._colorPickerIndicator;
    if (!x) {
      if (el && !this._pickerIndicatorHidden) {
        el.classList.add('hidden');
        this._pickerIndicatorHidden = true;
      }
      return;
    }
    if (el) {
      if (this._pickerIndicatorHidden !== false) {
        el.classList.remove('hidden');
        this._pickerIndicatorHidden = false;
      }
      el.style.left = `${x}px`;
      el.style.top = `${y}px`;
      el.style.backgroundColor = color;
    }
    
    // Callback to main app
    if (shouldSet && this.onColorPicked) this.onColorPicked(color);
  }

  _shiftColor(hex, hDelta, lDelta) {
    if (!hex || typeof hex !== 'string') return '#000000';
    let colorStr = hex.trim().toLowerCase();
    let r = 0, g = 0, b = 0;
    
    if (colorStr.startsWith('#')) {
      if (colorStr.length === 4) {
        r = parseInt(colorStr[1] + colorStr[1], 16) / 255;
        g = parseInt(colorStr[2] + colorStr[2], 16) / 255;
        b = parseInt(colorStr[3] + colorStr[3], 16) / 255;
      } else {
        r = parseInt(colorStr.slice(1, 3), 16) / 255;
        g = parseInt(colorStr.slice(3, 5), 16) / 255;
        b = parseInt(colorStr.slice(5, 7), 16) / 255;
      }
    } else if (colorStr.startsWith('rgb')) {
      const parts = colorStr.match(/\d+/g);
      if (parts && parts.length >= 3) {
        r = parseInt(parts[0], 10) / 255;
        g = parseInt(parts[1], 10) / 255;
        b = parseInt(parts[2], 10) / 255;
      }
    }
    
    if (isNaN(r) || isNaN(g) || isNaN(b)) {
      r = 0; g = 0; b = 0;
    }

    // hex to hsl
    let max = Math.max(r, g, b), min = Math.min(r, g, b);
    let h, s, l = (max + min) / 2;
    if (max === min) { h = s = 0; } else {
      let d = max - min;
      s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
      switch (max) {
        case r: h = (g - b) / d + (g < b ? 6 : 0); break;
        case g: h = (b - r) / d + 2; break;
        case b: h = (r - g) / d + 4; break;
      }
      h /= 6;
    }

    // Apply shifts
    h = (h + hDelta / 360) % 1;
    if (h < 0) h += 1;

    // Extrapolate lightness shift based on current lightness l
    if (lDelta > 0) {
        l = l + lDelta * (1.0 - l);
    } else if (lDelta < 0) {
        l = l + lDelta * l;
    }
    l = Math.max(0, Math.min(1, l));

    // hsl to rgb
    const hue2rgb = (p, q, t) => {
      if (t < 0) t += 1; if (t > 1) t -= 1;
      if (t < 1/6) return p + (q - p) * 6 * t;
      if (t < 1/2) return q;
      if (t < 2/3) return p + (q - p) * (2/3 - t) * 6;
      return p;
    };
    let q = l < 0.5 ? l * (1 + s) : l + s - l * s;
    let p = 2 * l - q;
    r = hue2rgb(p, q, h + 1/3); g = hue2rgb(p, q, h); b = hue2rgb(p, q, h - 1/3);
    const toHex = x => {
      const val = Math.max(0, Math.min(255, Math.round(x * 255)));
      return val.toString(16).padStart(2, '0');
    };
    return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
  }

  _paintCurveOnChunks(p0, p1, p2, size1, size2, opac1, opac2, color) {
      const dist = Math.sqrt((p1.x - p0.x)**2 + (p1.y - p0.y)**2) + Math.sqrt((p2.x - p1.x)**2 + (p2.y - p1.y)**2);
      
      if (dist < 6) {
          this._paintOnChunks(p0, p2, size2, opac2, color);
          return;
      }

      // Much more aggressive simplification for speed (sacrificing quality as requested)
      const steps = Math.min(6, Math.max(1, Math.ceil(dist / 24)));
      
      let prev = p0;
      for (let i = 1; i <= steps; i++) {
          const t = i / steps;
          const tInv = 1 - t;
          const next = {
              x: tInv * tInv * p0.x + 2 * tInv * t * p1.x + t * t * p2.x,
              y: tInv * tInv * p0.y + 2 * tInv * t * p1.y + t * t * p2.y
          };
          const curSize = size1 + (size2 - size1) * t;
          const curOpac = opac1 + (opac2 - opac1) * t;
          this._paintOnChunks(prev, next, curSize, curOpac, color);
          prev = next;
      }
  }

  _updateWireframeOverlay() {
    // No-op: now handled incrementally directly onto chunks in real-time!
  }

  _paintWireframeIncrementally(j) {
    return paintWireframeIncrementally(this, j);
  }

  _paintOnChunks(from, to, size, opacity, color) {
    if (this.activeLayer === 0) return;
    
    // 1. Prepare Brush Params
    const isSmudge = this.brush.type === TOOLS.SMUDGE;
    const isWire = this.brush.type === TOOLS.WIREFRAME;
    const bSize = Math.round(size);
    let spacing = isSmudge ? Math.max(1, bSize * 0.05) : Math.max(2, bSize * this.brush.spacing); 
    if (!Number.isFinite(spacing) || spacing < 0.5) spacing = 2;

    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const dist = Math.sqrt(dx*dx + dy*dy);
    const flow = this.brush.flow || 0.5;
    
    const isEraser = this.brush.type === TOOLS.ERASER;
    const tip = this.brush.tip;
    const airbrush = this.brush.airbrush || 0;
    const oil = this.brush.oiliness || 0;
    const height = this.brush.paintHeight || 0;

    // 2. Generate Stamp Positions
    // Airbrush step optimization: higher airbrush = fewer stamps. We increase spacing proportionally to brush size
    // and blur level to prevent over-concentrating millions of soft stamps at slow speed, while keeping it perfectly smooth.
    let currentSpacing = spacing;
    if (!isSmudge && !isWire && airbrush > 0) {
        const airSpacing = Math.max(3, bSize * (this.brush.spacing + airbrush * 0.15));
        if (airSpacing > currentSpacing) {
            currentSpacing = airSpacing;
        }
    }

    // Additional heavy stamp optimization for impasto / wet oil brushes at speed to prevent clogging up browser queue
    if (!isSmudge && !isWire && (oil > 0.005 || height > 0.005) && this.smoothedVelocity > 5) {
        // Scaled up to 3x standard spacing as velocity goes from 5 to 50
        const speedScale = 1 + Math.min(2.0, (this.smoothedVelocity - 5) / 22.5);
        currentSpacing *= speedScale;
    }

    const stamps = [];
    let p = this.spacingAccumulator;
    const jPos = this.brush.jitterPos || 0;
    const jSize = this.brush.jitterSize || 0;
    const jAngle = this.brush.jitterAngle || 0;
    const jHue = this.brush.jitterHue || 0;

    while (p <= dist) {
        const t = dist === 0 ? 0 : p / dist;
        let sx = from.x + dx * t;
        let sy = from.y + dy * t;
        
        // Position Jitter
        if (jPos > 0) {
            const range = bSize * jPos * 2;
            sx += (Math.random() - 0.5) * range;
            sy += (Math.random() - 0.5) * range;
        }

        const stamp = { x: sx, y: sy };

        // Size Jitter
        if (jSize > 0) {
            stamp.size = bSize * (1 + (Math.random() - 0.5) * jSize);
        } else {
            stamp.size = bSize;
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
            if (!this._currentHueJitterColor || this._hueJitterStampCount % 8 === 0 || this._lastHueJitterBaseColor !== color) {
                this._lastHueJitterBaseColor = color;
                this._currentHueJitterColor = this._shiftColor(color, (Math.random() - 0.5) * jHue * 360, 0);
            }
            stamp.color = this._currentHueJitterColor;
        } else {
            stamp.color = color;
        }

        const pad = (stamp.size / 2) + 15;
        this.strokeMinX = Math.min(this.strokeMinX, sx - pad);
        this.strokeMaxX = Math.max(this.strokeMaxX, sx + pad);
        this.strokeMinY = Math.min(this.strokeMinY, sy - pad);
        this.strokeMaxY = Math.max(this.strokeMaxY, sy + pad);

        stamps.push(stamp);
        p += currentSpacing;
    }
    this.spacingAccumulator = p - dist;
    if (!Number.isFinite(this.spacingAccumulator)) this.spacingAccumulator = 0;

    if (stamps.length === 0) return;

    // 3. Cache and Smudge Prep
    if (tip && !isSmudge) {
        const sharpen = this.brush.brushSharpen || 0;
        // Round size for caching to prevent constant canvas/filter redevelopment overhead
        const cacheSize = this._getCacheSize(bSize);
        const tipVer = this.brush.tip._tipVersion || 0;
        const cacheKey = `${airbrush}_${cacheSize}_${sharpen}_${tipVer}`;
        if (!this._tipColorCache || this._tipColorCache.key !== cacheKey || this._tipColorCache.color !== color || this._tipColorCache.srcTip !== this.brush.tip) {
            this._updateTipCache(cacheSize, airbrush, color);
        }
        if ((oil > 0.005 || height > 0.005) && dist < 500) {
            // Oiliness now produces sharper highlights for a "wet" look, while impasto stays soft
            const reliefBlur = Math.max(0.2, (height * 0.1 + oil * 0.02)) * 4 * (1 - airbrush * 0.4);
            this._ensureReliefCache(cacheSize, reliefBlur);
        }
    }

    if (isSmudge && !this.smudgeCanvas) {
        this.smudgeCanvas = document.createElement('canvas');
        this.smudgeCanvas.width = 128; // Standard smudge tip size
        this.smudgeCanvas.height = 128;
        this.smudgeCtx = this.smudgeCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
        this.smudgeDirty = false;
    }

    // 4. Find Affected Chunks and grouping stamps
    const affectedChunks = new Map();

    for (const s of stamps) {
        const sR = s.size / 2;
        const sCX = this.isStatic ? 0 : Math.floor((s.x - sR) / this.chunkSize);
        const eCX = this.isStatic ? 0 : Math.floor((s.x + sR) / this.chunkSize);
        const sCY = this.isStatic ? 0 : Math.floor((s.y - sR) / this.chunkSize);
        const eCY = this.isStatic ? 0 : Math.floor((s.y + sR) / this.chunkSize);

        const sMinX = s.x - sR - 2;
        const sMaxX = s.x + sR + 2;
        const sMinY = s.y - sR - 2;
        const sMaxY = s.y + sR + 2;

        for (let cx = sCX; cx <= eCX; cx++) {
            for (let cy = sCY; cy <= eCY; cy++) {
                const id = `${cx},${cy}`;
                let group = affectedChunks.get(id);
                if (!group) {
                    group = { cx, cy, stamps: [], minX: sMinX, maxX: sMaxX, minY: sMinY, maxY: sMaxY };
                    affectedChunks.set(id, group);
                } else {
                    if (sMinX < group.minX) group.minX = sMinX;
                    if (sMaxX > group.maxX) group.maxX = sMaxX;
                    if (sMinY < group.minY) group.minY = sMinY;
                    if (sMaxY > group.maxY) group.maxY = sMaxY;
                }
                group.stamps.push(s);
            }
        }
    }

    // 5. Draw
    // Eraser and Smudge are direct-to-layer, so they must apply the main brush opacity immediately.
    // Regular brushes apply it at the end of the stroke (baking step).
    const opacityBase = (isEraser || isSmudge) ? (opacity * flow * this.brush.opacity) : (opacity * flow);
    const hasSpecialJitter = (jSize > 0 || jHue > 0);

    if (isSmudge) {
        paintSmudgeOnChunks(this, stamps, affectedChunks, flow, opacity, tip);
        return;
    }

    affectedChunks.forEach((group, id) => {
        const chunk = this._getChunk(group.cx, group.cy);
        if (!chunk) return;

        const lx = this.isStatic ? -this.staticWidth / 2 : group.cx * this.chunkSize;
        const ly = this.isStatic ? -this.staticHeight / 2 : group.cy * this.chunkSize;
        const scale = this.isStatic ? this.dpiScale : 1;
        const maxPxW = chunk.canvases?.[this.activeLayer]?.width || Math.round(chunk.width * scale);
        const maxPxH = chunk.canvases?.[this.activeLayer]?.height || Math.round(chunk.height * scale);
        const px0 = Math.max(0, Math.floor((group.minX - lx) * scale));
        const py0 = Math.max(0, Math.floor((group.minY - ly) * scale));
        const px1 = Math.min(maxPxW, Math.ceil((group.maxX - lx) * scale));
        const py1 = Math.min(maxPxH, Math.ceil((group.maxY - ly) * scale));
        const rectPx = (px1 > px0 && py1 > py0) ? { x: px0, y: py0, w: px1 - px0, h: py1 - py0 } : null;

        if (this.isDrawing) {
            backupChunkRect(this, chunk, id, rectPx, {
                layer: this.activeLayer,
                willReadFrequently: (this.brush.type === TOOLS.LIQUIFY)
            });
        }

        if (!isEraser) {
            this._ensureStrokeCanvas(chunk);
            const opStr = String(this.brush.opacity);
            if (chunk.strokeCanvas && chunk.strokeCanvas.style.opacity !== opStr) {
                chunk.strokeCanvas.style.opacity = opStr;
            }
        }
        const ctx = isEraser ? chunk.ctxs[this.activeLayer] : chunk.strokeCtx;

        ctx.save();
        
        // We only clip the eraser dynamically since other brushes draw on strokeCanvas and are masked once-off inside _endStroke!

        ctx.globalAlpha = opacityBase;
        
        if (isEraser) {
            const layerSet = this.layerSettings[this.activeLayer];
            if (layerSet && layerSet.alphaLock) {
                ctx.restore();
                return;
            }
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
                
                // Regular stamps: optimized by avoiding save/restore if no rotation, wireframe or custom tips are active
                // Simple procedural rect brush doesn't need save/restore even if hue/size jitter is active, as long as angle === 0!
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
                                if (jHue > 0) {
                                    if (!this.scratchCanvas) {
                                        this.scratchCanvas = document.createElement('canvas');
                                        this.scratchCtx = this.scratchCanvas.getContext('2d', { alpha: true });
                                    }
                                    if (this.scratchCanvas.width < curSize || this.scratchCanvas.height < curSize) {
                                        this.scratchCanvas.width = Math.max(this.scratchCanvas.width, curSize);
                                        this.scratchCanvas.height = Math.max(this.scratchCanvas.height, curSize);
                                    }
                                    this.scratchCtx.globalCompositeOperation = 'source-over'; // Reset first!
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

        // Batched 3D Oil Relief & Impasto Passes
        if ((oil > 0.005 || height > 0.005) && dist < 500 && !isEraser && this._reliefCache) {
            if (height > 0.005 && !(this.smoothedVelocity > 35)) {
                ctx.globalCompositeOperation = 'multiply';
                ctx.globalAlpha = opacityBase * height * 0.22;
                for (const s of group.stamps) {
                    const px = Math.round(s.x - lx);
                    const py = Math.round(s.y - ly);
                    const curSize = Math.round(s.size);
                    if (curSize < 1) continue;
                    const curR = curSize / 2;
                    if (s.angle !== 0) {
                        ctx.save();
                        ctx.translate(px, py);
                        ctx.rotate(s.angle);
                        ctx.drawImage(this._reliefCache.shadow, -curR, -curR, curSize, curSize);
                        ctx.restore();
                    } else {
                        ctx.drawImage(this._reliefCache.shadow, px - curR, py - curR, curSize, curSize);
                    }
                }
            }

            const baseHighlightOpacity = height * 0.15;
            const oilOpacity = oil * 0.35;
            const skipBaseHighlight = (this.smoothedVelocity > 15);
            const hasBaseHigh = baseHighlightOpacity > 0.005 && (!skipBaseHighlight || oilOpacity <= 0.005);
            const combinedHighAlpha = (hasBaseHigh ? baseHighlightOpacity : 0) + (oilOpacity > 0.005 ? oilOpacity * 1.25 : 0);

            if (combinedHighAlpha > 0.005) {
                ctx.globalCompositeOperation = 'screen';
                ctx.globalAlpha = opacityBase * Math.min(0.95, combinedHighAlpha);
                for (const s of group.stamps) {
                    const px = Math.round(s.x - lx);
                    const py = Math.round(s.y - ly);
                    const curSize = Math.round(s.size);
                    if (curSize < 1) continue;
                    const curR = curSize / 2;
                    if (s.angle !== 0) {
                        ctx.save();
                        ctx.translate(px, py);
                        ctx.rotate(s.angle);
                        ctx.drawImage(this._reliefCache.highlight, -curR, -curR, curSize, curSize);
                        ctx.restore();
                    } else {
                        ctx.drawImage(this._reliefCache.highlight, px - curR, py - curR, curSize, curSize);
                    }
                }
            }
        }
        ctx.restore();
        if (this.gpuRenderer) {
            if (isEraser) {
                this.gpuRenderer.markChunkLayerDirty(chunk, this.activeLayer, rectPx);
            } else {
                this.gpuRenderer.markChunkStrokeDirty(chunk, true, rectPx);
            }
        }
    });
  }

  _getTexturePattern(shape, density, gridSize, color) {
    const key = `${shape}_${density}_${gridSize}_${color}`;
    if (this._currentTexturePattern && this._lastTextureParams === key) {
        return this._currentTexturePattern;
    }
    
    const tile = document.createElement('canvas');
    tile.width = gridSize;
    tile.height = gridSize;
    const ctx = tile.getContext('2d');
    
    ctx.clearRect(0, 0, gridSize, gridSize);
    ctx.fillStyle = color || '#ffffff';
    
    const cx = gridSize / 2;
    const cy = gridSize / 2;
    
    if (shape === 'dot') {
        if (density <= 0.5) {
            // Area = pi * r^2 = density * gridSize^2
            const r = gridSize * Math.sqrt(density / Math.PI);
            ctx.beginPath();
            ctx.arc(cx, cy, r, 0, Math.PI * 2);
            ctx.fill();
        } else {
            ctx.fillRect(0, 0, gridSize, gridSize);
            ctx.globalCompositeOperation = 'destination-out';
            // Area of white circle = (1 - density) * gridSize^2
            const r = gridSize * Math.sqrt((1 - density) / Math.PI);
            ctx.beginPath();
            ctx.arc(cx, cy, r, 0, Math.PI * 2);
            ctx.fill();
        }
    } else if (shape === 'square') {
        if (density <= 0.5) {
            // Area = side^2 = density * gridSize^2
            const side = gridSize * Math.sqrt(density);
            const x = cx - side / 2;
            const y = cy - side / 2;
            ctx.fillRect(x, y, side, side);
        } else {
            ctx.fillRect(0, 0, gridSize, gridSize);
            ctx.globalCompositeOperation = 'destination-out';
            // Area of white square = (1 - density) * gridSize^2
            const side = gridSize * Math.sqrt(1 - density);
            const x = cx - side / 2;
            const y = cy - side / 2;
            ctx.fillRect(x, y, side, side);
        }
    } else if (shape === 'line') {
        // Area = thickness * gridSize = density * gridSize^2
        const thickness = gridSize * density;
        ctx.fillRect(0, cx - thickness / 2, gridSize, thickness);
    } else if (shape === 'triangle') {
        // Area of equilateral-like triangle is approx 0.5 * b * h where b = h * 1.1547 => Area = 0.57735 * h^2
        const factor = 0.57735;
        if (density <= 0.5) {
            const h = gridSize * Math.sqrt(density / factor);
            const b = h * 1.1547;
            const y_top = cy - h * (2 / 3);
            const y_bottom = cy + h * (1 / 3);
            ctx.beginPath();
            ctx.moveTo(cx, y_top);
            ctx.lineTo(cx - b / 2, y_bottom);
            ctx.lineTo(cx + b / 2, y_bottom);
            ctx.closePath();
            ctx.fill();
        } else {
            ctx.fillRect(0, 0, gridSize, gridSize);
            ctx.globalCompositeOperation = 'destination-out';
            const h = gridSize * Math.sqrt((1 - density) / factor);
            const b = h * 1.1547;
            const y_bottom = cy - h * (2 / 3);
            const y_top = cy + h * (1 / 3);
            ctx.beginPath();
            ctx.moveTo(cx, y_top);
            ctx.lineTo(cx - b / 2, y_bottom);
            ctx.lineTo(cx + b / 2, y_bottom);
            ctx.closePath();
            ctx.fill();
        }
    }
    
    const patternCtx = document.createElement('canvas').getContext('2d');
    const pattern = patternCtx.createPattern(tile, 'repeat');
    
    this._currentTexturePattern = pattern;
    this._lastTextureParams = key;
    return pattern;
  }

  _getCacheSize(s) {
    if (s <= 1) return 1;
    if (s <= 16) return Math.max(2, Math.round(s / 2) * 2);
    if (s <= 64) return Math.round(s / 4) * 4;
    if (s <= 256) return Math.round(s / 8) * 8;
    return Math.round(s / 16) * 16;
  }

  _updateTipCache(s, airbrush, color) {
    if (!this.brush.tip || this.brush.tip.width === 0 || s < 1) return;
    
    const blur = airbrush * s * 0.45;
    const scale = 1.0 / (1.0 + airbrush * 1.5);
    const dSize = Math.max(1, s * scale);
    const canv = document.createElement('canvas'); canv.width = s; canv.height = s;
    const tctx = canv.getContext('2d');
    
    // Check for filter support, excluding Safari & iOS web view due to broken offscreen canvas filters
    const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
    const isSafari = /^((?!chrome|android).)*safari/i.test(navigator.userAgent);
    const supportsFilters = typeof tctx.filter !== 'undefined' && !isIOS && !isSafari;
    
    if (airbrush > 0 && blur > 0) {
        // Create an offscreen temp canvas to draw the raw brush mask (we don't colorize it yet)
        const tempMaskCanv = document.createElement('canvas');
        tempMaskCanv.width = dSize;
        tempMaskCanv.height = dSize;
        const tempMaskCtx = tempMaskCanv.getContext('2d');
        tempMaskCtx.drawImage(this.brush.tip, 0, 0, dSize, dSize);

        // Make sure it's purely black to prevent any weird embedded colors in custom brush images from leaking
        tempMaskCtx.globalCompositeOperation = 'source-in';
        tempMaskCtx.fillStyle = '#000000';
        tempMaskCtx.fillRect(0, 0, dSize, dSize);

        if (supportsFilters) {
            tctx.filter = `blur(${blur}px)`;
            tctx.drawImage(tempMaskCanv, (s-dSize)/2, (s-dSize)/2);
        } else {
            // Shadow fallback for mobile/Safari using black shadow first
            tctx.shadowBlur = blur;
            tctx.shadowColor = '#000000';
            tctx.shadowOffsetX = s;
            tctx.shadowOffsetY = 0;
            tctx.drawImage(tempMaskCanv, (s-dSize)/2 - s, (s-dSize)/2);
        }

        // Post-colorize: Replace the entire blurred mask's pixels with the exact target 'color',
        // completely eliminating any GPU chromatism or rainbow artifacts at semi-transparent borders.
        // The final canvas will strictly have only the RGB values of 'color'!
        tctx.filter = 'none'; // reset filter
        tctx.shadowBlur = 0;  // reset shadow
        tctx.shadowColor = 'transparent';
        tctx.shadowOffsetX = 0;
        tctx.shadowOffsetY = 0;
        tctx.globalCompositeOperation = 'source-in';
        tctx.fillStyle = color;
        tctx.fillRect(0, 0, s, s);
    } else {
        const sharpen = this.brush.brushSharpen || 0;
        if (sharpen > 0 && supportsFilters) {
            const contrast = 100 + sharpen * 900;
            tctx.filter = `contrast(${contrast}%)`;
        }
        tctx.drawImage(this.brush.tip, (s-dSize)/2, (s-dSize)/2, dSize, dSize);
        tctx.globalCompositeOperation = 'source-in';
        tctx.fillStyle = color; 
        tctx.fillRect(0,0,s,s);
    }
    
    const tipVer = this.brush.tip._tipVersion || 0;
    this._tipColorCache = { canvas: canv, key: `${airbrush}_${s}_${this.brush.brushSharpen || 0}_${tipVer}`, color, srcTip: this.brush.tip };
  }

  _getReliefMasterKey(blur) {
    const M = 128;
    const nominalSize = Math.max(1, this.brush?.size || 100);
    let masterBlur = blur * (M / nominalSize);
    masterBlur = Math.min(Math.max(0.1, masterBlur), 20);
    masterBlur = Math.round(masterBlur * 4) / 4;
    const tipVer = (this.brush?.tip && this.brush.tip._tipVersion) || 0;
    return `${masterBlur.toFixed(2)}_${this.brush?.brushSharpen || 0}_${tipVer}`;
  }

  _ensureReliefCache(s, blur) {
    if (!this.brush.tip || this.brush.tip.width === 0 || s < 1) return null;
    const masterKey = this._getReliefMasterKey(blur);
    if (!this._reliefCache ||
        this._reliefCache.key !== masterKey ||
        this._reliefCache.srcTip !== this.brush.tip ||
        !this._masterReliefCache ||
        this._masterReliefCache.key !== masterKey ||
        this._masterReliefCache.srcTip !== this.brush.tip) {
        this._updateReliefCache(s, blur);
    }
    return this._reliefCache || null;
  }

  _updateReliefCache(s, blur) {
    if (!this.brush.tip || this.brush.tip.width === 0 || s < 1) return;

    // Use 128x128 for normal/emboss map generation: 16,384 pixels vs 65,536 (4x faster, zero frame drop)
    const M = 128;
    const nominalSize = Math.max(1, this.brush.size || 100);
    let masterBlur = blur * (M / nominalSize);
    masterBlur = Math.min(Math.max(0.1, masterBlur), 20);
    // Quantize blur to 0.25 steps to avoid re-generating Sobel normal convolution on microscopic changes
    masterBlur = Math.round(masterBlur * 4) / 4;

    const tipVer = this.brush.tip._tipVersion || 0;
    const masterKey = `${masterBlur.toFixed(2)}_${this.brush.brushSharpen || 0}_${tipVer}`;

    if (!this._masterReliefCache || 
        this._masterReliefCache.key !== masterKey || 
        this._masterReliefCache.srcTip !== this.brush.tip) {

        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = M;
        tempCanvas.height = M;
        const tempCtx = tempCanvas.getContext('2d');
        if (!tempCtx) return;

        const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
        const isSafari = /^((?!chrome|android).)*safari/i.test(navigator.userAgent);
        const supportsFilters = typeof tempCtx.filter !== 'undefined' && !isIOS && !isSafari;

        if (masterBlur > 0) {
            if (supportsFilters) {
                tempCtx.filter = `blur(${masterBlur}px)`;
            } else {
                tempCtx.shadowBlur = masterBlur;
                tempCtx.shadowColor = 'black';
            }
        }

        try {
            tempCtx.drawImage(this.brush.tip, 0, 0, M, M);
        } catch (e) {
            return;
        }

        const imgData = tempCtx.getImageData(0, 0, M, M);
        const data = imgData.data;

        const getH = (nx, ny) => {
            if (nx < 0 || nx >= M || ny < 0 || ny >= M) return 0;
            const nIdx = (ny * M + nx) * 4;
            const r = data[nIdx];
            const g = data[nIdx+1];
            const b = data[nIdx+2];
            const a = data[nIdx+3];
            const gray = (r * 0.299 + g * 0.587 + b * 0.114);
            return (a / 255) * (0.35 + 0.65 * (gray / 255));
        };

        const procShad = document.createElement('canvas'); procShad.width = M; procShad.height = M;
        const psCtx = procShad.getContext('2d');
        const shadImgData = psCtx.createImageData(M, M);
        const sData = shadImgData.data;

        const procHigh = document.createElement('canvas'); procHigh.width = M; procHigh.height = M;
        const phCtx = procHigh.getContext('2d');
        const highImgData = phCtx.createImageData(M, M);
        const hData = highImgData.data;

        const lx = 0.707;
        const ly = 0.707;
        const bumpStrength = 16.0;

        for (let y = 0; y < M; y++) {
            for (let x = 0; x < M; x++) {
                const idx = (y * M + x) * 4;
                const hc = getH(x, y);
                const a = data[idx+3];

                if (a === 0 || hc <= 0.01) {
                    sData[idx+3] = 0;
                    hData[idx+3] = 0;
                    continue;
                }

                const hTL = getH(x - 1, y - 1);
                const hTR = getH(x + 1, y - 1);
                const hBL = getH(x - 1, y + 1);
                const hBR = getH(x + 1, y + 1);
                const hL  = getH(x - 1, y);
                const hR  = getH(x + 1, y);
                const hU  = getH(x, y - 1);
                const hD  = getH(x, y + 1);

                const dx = ((hTR + 2 * hR + hBR) - (hTL + 2 * hL + hBL)) * 0.125;
                const dy = ((hBL + 2 * hD + hBR) - (hTL + 2 * hU + hTR)) * 0.125;

                const dot = dx * lx + dy * ly;
                const flow = dot * bumpStrength;

                if (flow > 0) {
                    const intensity = Math.min(1.0, flow * 2.5);
                    hData[idx] = 255;
                    hData[idx+1] = 255;
                    hData[idx+2] = 255;
                    hData[idx+3] = Math.round(intensity * a * 0.85);
                    sData[idx+3] = 0;
                } else if (flow < 0) {
                    const intensity = Math.min(1.0, -flow * 3.0);
                    sData[idx] = 0;
                    sData[idx+1] = 0;
                    sData[idx+2] = 0;
                    sData[idx+3] = Math.round(intensity * a * 0.95);
                    hData[idx+3] = 0;
                } else {
                    sData[idx+3] = 0;
                    hData[idx+3] = 0;
                }
            }
        }

        psCtx.putImageData(shadImgData, 0, 0);
        phCtx.putImageData(highImgData, 0, 0);

        this._masterReliefCache = {
            id: ++this._reliefCacheGenId,
            shadow: procShad,
            highlight: procHigh,
            key: masterKey,
            srcTip: this.brush.tip
        };
    }

    // Directly reuse master relief textures - GPU scales them during drawImage with 0 CPU allocation
    this._reliefCache = {
        id: this._masterReliefCache.id,
        shadow: this._masterReliefCache.shadow,
        highlight: this._masterReliefCache.highlight,
        key: masterKey,
        srcTip: this.brush.tip
    };
  }

  addReferenceImage(img, name, x = null, y = null, config = {}, autoSelect = true, pushHistory = true) {
    if (pushHistory) {
      this._pushHistory({
          type: 'reference_change',
          referenceImagesState: this.captureReferenceImagesState()
      });
      this._clearStack(this.redoStack);
    }

    const rect = this.container.getBoundingClientRect();
    const wx = x !== null ? x : (-this.pan.x) / this.zoom;
    const wy = y !== null ? y : (-this.pan.y) / this.zoom;

    // Downsample massive reference images to avoid GPU memory overflow and slow performance
    const maxDim = config.maxDim || 1200;
    let finalImg = img;
    let extraScale = 1.0;
    if (img.width > maxDim || img.height > maxDim) {
         const scale = Math.min(maxDim / img.width, maxDim / img.height);
         const canvas = document.createElement('canvas');
         canvas.width = Math.max(1, Math.round(img.width * scale));
         canvas.height = Math.max(1, Math.round(img.height * scale));
         const ctx = canvas.getContext('2d');
         ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
         
         const newImg = new Image();
         newImg.src = config.preserveAlpha
           ? canvas.toDataURL('image/png')
           : canvas.toDataURL('image/jpeg', 0.85);
         newImg.width = canvas.width;
         newImg.height = canvas.height;
         finalImg = newImg;
         extraScale = img.width / Math.max(1, canvas.width);
    }

    const el = document.createElement('img');
    el.src = finalImg.src;
    el.className = 'absolute pointer-events-none board-ref-image';
    el.style.left = `-${finalImg.width/2}px`; // Center on pivot
    el.style.top = `-${finalImg.height/2}px`;
    
    this.refLayer.appendChild(el);

    const ref = {
      id: Math.random().toString(36).substring(7),
      name: name || 'Untitled',
      img: finalImg,
      element: el,
      x: wx,
      y: wy,
      rotation: config.rotation || 0,
      scale: (config.scale || 1.0) * extraScale,
      opacity: config.opacity !== undefined ? config.opacity : 1.0,
      mirrorX: config.mirrorX || false,
      mirrorY: config.mirrorY || false,
      gpuDirty: true
    };
    if (finalImg && !finalImg.complete) {
      finalImg.addEventListener('load', () => {
        ref.gpuDirty = true;
        if (this.gpuRenderer) this.gpuRenderer.requestRender();
      }, { once: true });
    }

    this.referenceImages.push(ref);
    this.refsDirty = true;
    if (autoSelect) {
        this.selectedRefIndex = this.referenceImages.length - 1;
    }
    this.refresh();
    if (this.onReferenceImagesChange) {
        this.onReferenceImagesChange();
    }
    return ref;
  }



  selectReferenceAt(wx, wy) {
    // Check from top to bottom
    for (let i = this.referenceImages.length - 1; i >= 0; i--) {
        const ref = this.referenceImages[i];
        
        // Transform wx, wy to image local space (relative to pivot)
        const dx = wx - ref.x;
        const dy = wy - ref.y;
        const cos = Math.cos(-ref.rotation);
        const sin = Math.sin(-ref.rotation);
        let lx = dx * cos - dy * sin;
        let ly = dx * sin + dy * cos;
        
        lx /= ref.scale;
        ly /= ref.scale;
        
        if (ref.mirrorX) lx = -lx;
        if (ref.mirrorY) ly = -ly;

        if (lx >= -ref.img.width/2 && lx <= ref.img.width/2 &&
            ly >= -ref.img.height/2 && ly <= ref.img.height/2) {
            this.selectedRefIndex = i;
            this.refresh();
            if (this.onRefSelectionChanged) {
                this.onRefSelectionChanged(i);
            }
            return true;
        }
    }
    return false;
  }

  _isReferenceOutsideStaticCanvas(ref) {
    if (!this.isStatic || !ref || !ref.img || !ref.img.width || !ref.img.height) return false;
    const cHalfW = (this.staticWidth || 0) * 0.5;
    const cHalfH = (this.staticHeight || 0) * 0.5;
    if (cHalfW <= 0 || cHalfH <= 0) return false;

    const sc = ref.scale || 1;
    const refHalfW = ref.img.width * sc * 0.5;
    const refHalfH = ref.img.height * sc * 0.5;
    const rot = ref.rotation || 0;
    const absCos = Math.abs(Math.cos(rot));
    const absSin = Math.abs(Math.sin(rot));
    const aabbHalfW = refHalfW * absCos + refHalfH * absSin;
    const aabbHalfH = refHalfW * absSin + refHalfH * absCos;

    if (
      ref.x + aabbHalfW <= -cHalfW ||
      ref.x - aabbHalfW >= cHalfW ||
      ref.y + aabbHalfH <= -cHalfH ||
      ref.y - aabbHalfH >= cHalfH
    ) {
      return true;
    }

    const negRot = -rot;
    const cos = Math.cos(negRot);
    const sin = Math.sin(negRot);
    const cx = ref.x;
    const cy = ref.y;
    const corners = [
      [-cHalfW, -cHalfH],
      [cHalfW, -cHalfH],
      [cHalfW, cHalfH],
      [-cHalfW, cHalfH]
    ];
    let minRx = Infinity, maxRx = -Infinity, minRy = Infinity, maxRy = -Infinity;
    for (let i = 0; i < 4; i++) {
      const dx = corners[i][0] - cx;
      const dy = corners[i][1] - cy;
      const rx = dx * cos - dy * sin;
      const ry = dx * sin + dy * cos;
      if (rx < minRx) minRx = rx;
      if (rx > maxRx) maxRx = rx;
      if (ry < minRy) minRy = ry;
      if (ry > maxRy) maxRy = ry;
    }
    return maxRx <= -refHalfW || minRx >= refHalfW || maxRy <= -refHalfH || minRy >= refHalfH;
  }

  findOutsideReferenceAt(wx, wy) {
    if (!this.isStatic || this.activeLayer <= 0) return -1;
    if (this.layerSettings[0] && !this.layerSettings[0].visible) return -1;
    const cHalfW = (this.staticWidth || 0) * 0.5;
    const cHalfH = (this.staticHeight || 0) * 0.5;
    if (cHalfW <= 0 || cHalfH <= 0) return -1;
    if (wx >= -cHalfW && wx <= cHalfW && wy >= -cHalfH && wy <= cHalfH) return -1;
    if (!this.referenceImages || this.referenceImages.length === 0) return -1;

    for (let i = this.referenceImages.length - 1; i >= 0; i--) {
      const ref = this.referenceImages[i];
      if (!ref || !ref.img || !ref.img.width || !ref.img.height) continue;
      const sc = ref.scale || 1;
      const dx = wx - ref.x;
      const dy = wy - ref.y;
      const cos = Math.cos(-(ref.rotation || 0));
      const sin = Math.sin(-(ref.rotation || 0));
      let lx = (dx * cos - dy * sin) / sc;
      let ly = (dx * sin + dy * cos) / sc;
      if (ref.mirrorX) lx = -lx;
      if (ref.mirrorY) ly = -ly;

      if (lx >= -ref.img.width * 0.5 && lx <= ref.img.width * 0.5 &&
          ly >= -ref.img.height * 0.5 && ly <= ref.img.height * 0.5) {
        return this._isReferenceOutsideStaticCanvas(ref) ? i : -1;
      }
    }
    return -1;
  }

  importImage(img) {
      this.addReferenceImage(img, 'Imported');
  }

  _disposeAction(action) {
      if (!action) return;
      if (action.chunks) {
          action.chunks.forEach(data => {
              if (data && data.canvas) {
                  releaseBackupCanvas(this, data);
                  data.canvas = null;
                  data.ctx = null;
              }
          });
          action.chunks.clear();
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

  _pushHistory(action) {
      this.history.push(action);
      if (this.history.length > 50) {
          const oldest = this.history.shift();
          this._disposeAction(oldest);
      }
  }

  _clearStack(stack) {
      if (!stack) return;
      while (stack.length > 0) {
          this._disposeAction(stack.pop());
      }
  }

  compact() {
      // Clear redo stack on save to free up memory
      this._clearStack(this.redoStack);
      
      // If history is very large, maybe trim it? 
      // But 50 is usually fine with disposal.
  }

  setLayerVisibility(index, visible) {
      if (this.layerSettings[index]) {
          this.layerSettings[index].visible = visible;
          this.layerSettingsDirty = true;
          
          if (this.gpuRenderer && this.gpuRenderer.supported) {
              this.gpuRenderer.invalidateFloatingBgCache?.();
              this.gpuRenderer.requestRender();
              return;
          }
          this._syncLayerDomStyle(index);
      }
  }

  undo() {
    this.flushPendingGpuCommits();
    this.invalidateLiquifySession();
    if (this.history.length === 0) return;
    
    const action = this.history.pop();
    const redoAction = {
        type: action.type,
        chunks: new Map(),
        path: cloneSelectionPath(this.activeSelectionPath),
        selection: this.floatingSelection ? { ...this.floatingSelection } : null,
        isSelectionApply: !!(action.isSelectionApply || (action.type === 'stroke' && action.selection)),
        appliedPath: action.appliedPath ? cloneSelectionPath(action.appliedPath) : cloneSelectionPath(this.activeSelectionPath)
    };

    // Restore chunks
    if (action.chunks) {
        action.chunks.forEach((data, id) => {
            const chunk = this.chunks.get(id);
            if (chunk) {
                const redoBackup = captureLayerSnapshot(this, chunk, data.layer, { regionFrom: data });
                redoAction.chunks.set(id, redoBackup);
                restoreBackupToLayer(this, chunk, id, data);
            }
        });
    }

    // Restore Selection/Transform state
    if (action.type === 'selection') {
        this.activeSelectionPath = cloneSelectionPath(action.path);
        bumpSelectionVersion(this);
    } else if (action.type === 'transform') {
        this.floatingSelection = null;
        this.activeSelectionPath = cloneSelectionPath(action.path);
        bumpSelectionVersion(this);
    } else if (action.type === 'stroke') {
        if (action.selection) {
            this.floatingSelection = action.selection;
            this.activeSelectionPath = null;
            bumpSelectionVersion(this);
        }
    }

    // Dispose action containing selection only after restoring it to this.floatingSelection
    if (action.chunks) {
        this._disposeAction(action);
    }

    this.redoStack.push(redoAction);
    this._updateSelectionPreview();
    this.refresh();
    this._status('UNDO');
    if (this.onDrawEnd) this.onDrawEnd();
  }

  redo() {
    this.flushPendingGpuCommits();
    this.invalidateLiquifySession();
    if (this.redoStack.length === 0) return;
    
    const action = this.redoStack.pop();
    const undoAction = {
        type: action.type,
        chunks: new Map(),
        path: cloneSelectionPath(this.activeSelectionPath),
        selection: this.floatingSelection ? { ...this.floatingSelection } : null,
        isSelectionApply: !!action.isSelectionApply,
        appliedPath: action.appliedPath ? cloneSelectionPath(action.appliedPath) : null
    };

    if (action.chunks) {
        action.chunks.forEach((data, id) => {
            const chunk = this.chunks.get(id);
            if (chunk) {
                const undoBackup = captureLayerSnapshot(this, chunk, data.layer, { regionFrom: data });
                undoAction.chunks.set(id, undoBackup);
                restoreBackupToLayer(this, chunk, id, data);
            }
        });
    }

    if (action.type === 'selection') {
        this.activeSelectionPath = cloneSelectionPath(action.path);
        bumpSelectionVersion(this);
    } else if (action.type === 'transform') {
        this.floatingSelection = action.selection;
        this.activeSelectionPath = null;
        bumpSelectionVersion(this);
    } else if (action.type === 'stroke') {
        if (action.selection || action.isSelectionApply) {
            this.floatingSelection = null;
            this.activeSelectionPath = action.appliedPath ? cloneSelectionPath(action.appliedPath) : null;
            bumpSelectionVersion(this);
        }
    }

    this._pushHistory(undoAction);
    this._disposeAction(action);
    this._updateSelectionPreview();
    this.refresh();
    this._status('REDO');
    if (this.onDrawEnd) this.onDrawEnd();
  }

  clearLayer(index) {
      this.flushPendingGpuCommits();
      this.invalidateLiquifySession();
      const snap = new Map();
      this.chunks.forEach((chunk, id) => {
          snap.set(id, captureLayerSnapshot(this, chunk, index));
      });
      const sumiSolver = this.gpuRenderer?.sumiSolver;
      const oilSolver = this.gpuRenderer?.oilSolver;
      const sumiProjId = this.currentProjectId || 'default';
      const sumiPassive = sumiSolver?.captureLayerPassiveSnapshot
          ? sumiSolver.captureLayerPassiveSnapshot(this, sumiProjId, index)
          : null;
      const oilPassive = oilSolver?.captureLayerPassiveSnapshot
          ? oilSolver.captureLayerPassiveSnapshot(this, sumiProjId, index)
          : null;
      const hasSumi = !!(sumiPassive && sumiPassive.size > 0);
      const hasOil = !!(oilPassive && oilPassive.size > 0);
      this._pushHistory({
          type: 'stroke',
          chunks: snap,
          zoom: this.zoom,
          pan: { ...this.pan },
          ...(hasSumi ? { isSumiStroke: true, sumiLayer: index, sumiProjId, sumiPassive } : {}),
          ...(hasOil ? { isOilStroke: true, oilLayer: index, oilProjId: sumiProjId, oilPassive } : {})
      });

      this.chunks.forEach((chunk, id) => {
          chunk.ctxs[index].clearRect(0, 0, chunk.width, chunk.height);
          this._markDirty(id, index, true);
      });
      clearSumiPassiveArchive(this, index);
      clearOilPassiveArchive(this, index);
      this.app?.layerVersions?.markLayerDirty?.(index);
      this._status(`LAYER ${index} CLEARED`);
      if (this.onDrawEnd) this.onDrawEnd();
  }

  clear() {
    this.flushPendingGpuCommits();
    this.invalidateLiquifySession();
    this.chunks.forEach((chunk, id) => {
      chunk.ctxs.forEach((ctx, index) => {
          ctx.clearRect(0, 0, chunk.width, chunk.height);
          this._markDirty(id, index, true);
      });
    });
    clearSumiPassiveArchive(this, null);
    clearOilPassiveArchive(this, null);
    this.app?.layerVersions?.markAllLayersDirty?.();
    if (this.onDrawEnd) this.onDrawEnd();
  }

  setZoom(z, cursorX = null, cursorY = null, bypassSnap = false) {
    return setZoom.call(this, z, cursorX, cursorY, bypassSnap);
  }

  setRotation(r, cursorX = null, cursorY = null) {
    return setRotation.call(this, r, cursorX, cursorY);
  }

  fitZoom() {
    return fitZoom.call(this);
  }

  saveViewport(projectId = null, immediate = false) {
    return saveViewport.call(this, projectId, immediate);
  }

  loadViewport(projectId = null) {
    return loadViewport.call(this, projectId);
  }

  _initGesture() {
    return _initGesture.call(this);
  }

  _handleGesture() {
    return _handleGesture.call(this);
  }

  _displaceLiquifyCoords(p0, p1, affectedThisFrame, forceStepOne = false) {
    return liquify.displaceLiquifyCoords(this, p0, p1, affectedThisFrame, forceStepOne);
  }

  _getOriginalChunkDataFromId(id) {
    return liquify.getOriginalChunkDataFromId(this, id);
  }

  _getIntPixelDataAndIdx(wx, wy, chunkCache) {
    return liquify.getIntPixelDataAndIdx(this, wx, wy, chunkCache);
  }

  _sampleOriginalWorldPixel(wx, wy, chunkCache, dstData, dstIdx) {
    return liquify.sampleOriginalWorldPixel(this, wx, wy, chunkCache, dstData, dstIdx);
  }

  _renderLiquifyChunks(affectedThisFrame, forceBilinear = false) {
    return liquify.renderLiquifyChunks(this, affectedThisFrame, forceBilinear);
  }

  _bilinearSampleImageData(srcData, w, h, x, y, dstData, dstIdx) {
    return liquify.bilinearSampleImageData(this, srcData, w, h, x, y, dstData, dstIdx);
  }

  _bilinearSample(srcData, w, h, x, y, dstData, dstIdx) {
    const x0 = Math.floor(x);
    const x1 = x0 + 1;
    const y0 = Math.floor(y);
    const y1 = y0 + 1;
    
    const tx = x - x0;
    const ty = y - y0;
    
    const ix0 = x0 < 0 ? 0 : (x0 >= w ? w - 1 : x0);
    const ix1 = x1 < 0 ? 0 : (x1 >= w ? w - 1 : x1);
    const iy0 = y0 < 0 ? 0 : (y0 >= h ? h - 1 : y0);
    const iy1 = y1 < 0 ? 0 : (y1 >= h ? h - 1 : y1);
    
    const idx00 = (iy0 * w + ix0) * 4;
    const idx10 = (iy0 * w + ix1) * 4;
    const idx01 = (iy1 * w + ix0) * 4;
    const idx11 = (iy1 * w + ix1) * 4;
    
    // Normalize and convert to premultiplied alpha space
    const a00 = srcData[idx00 + 3] / 255;
    const r00 = srcData[idx00] * a00;
    const g00 = srcData[idx00 + 1] * a00;
    const b00 = srcData[idx00 + 2] * a00;

    const a10 = srcData[idx10 + 3] / 255;
    const r10 = srcData[idx10] * a10;
    const g10 = srcData[idx10 + 1] * a10;
    const b10 = srcData[idx10 + 2] * a10;

    const a01 = srcData[idx01 + 3] / 255;
    const r01 = srcData[idx01] * a01;
    const g01 = srcData[idx01 + 1] * a01;
    const b01 = srcData[idx01 + 2] * a01;

    const a11 = srcData[idx11 + 3] / 255;
    const r11 = srcData[idx11] * a11;
    const g11 = srcData[idx11 + 1] * a11;
    const b11 = srcData[idx11 + 2] * a11;

    // Bilinear interpolate in  pre-multiplied space
    const r0_a = a00 + tx * (a10 - a00);
    const r1_a = a01 + tx * (a11 - a01);
    const interp_a = r0_a + ty * (r1_a - r0_a);

    const r0_r = r00 + tx * (r10 - r00);
    const r1_r = r01 + tx * (r11 - r01);
    const interp_r = r0_r + ty * (r1_r - r0_r);

    const r0_g = g00 + tx * (g10 - g00);
    const r1_g = g01 + tx * (g11 - g01);
    const interp_g = r0_g + ty * (r1_g - r0_g);

    const r0_b = b00 + tx * (b10 - b00);
    const r1_b = b01 + tx * (b11 - b01);
    const interp_b = r0_b + ty * (r1_b - r0_b);

    const alphaFinal = Math.round(interp_a * 255);
    dstData[dstIdx + 3] = alphaFinal;

    if (interp_a > 1e-5) {
        dstData[dstIdx] = Math.max(0, Math.min(255, Math.round(interp_r / interp_a)));
        dstData[dstIdx + 1] = Math.max(0, Math.min(255, Math.round(interp_g / interp_a)));
        dstData[dstIdx + 2] = Math.max(0, Math.min(255, Math.round(interp_b / interp_a)));
    } else {
        dstData[dstIdx] = 0;
        dstData[dstIdx + 1] = 0;
        dstData[dstIdx + 2] = 0;
    }
  }

  _nearestSample(srcData, w, h, x, y, dstData, dstIdx) {
    const ix = Math.max(0, Math.min(w - 1, Math.round(x)));
    const iy = Math.max(0, Math.min(h - 1, Math.round(y)));
    const srcIdx = (iy * w + ix) * 4;
    dstData[dstIdx] = srcData[srcIdx];
    dstData[dstIdx + 1] = srcData[srcIdx + 1];
    dstData[dstIdx + 2] = srcData[srcIdx + 2];
    dstData[dstIdx + 3] = srcData[srcIdx + 3];
  }
}

// Assign coordinate conversion prototype methods
Engine.prototype.getContainerRect = getContainerRect;
Engine.prototype._screenToWorld = _screenToWorld;
Engine.prototype._worldToScreen = _worldToScreen;
Engine.prototype._getMousePos = _getMousePos;
Engine.prototype._worldToScreenScale = _worldToScreenScale;

// Assign gestures prototype methods
Engine.prototype._initGesture = _initGesture;
Engine.prototype._handleGesture = _handleGesture;
Engine.prototype.setZoom = setZoom;
Engine.prototype.setRotation = setRotation;
Engine.prototype.fitZoom = fitZoom;
Engine.prototype.saveViewport = saveViewport;
Engine.prototype.loadViewport = loadViewport;

// Assign stroke prototype methods
Engine.prototype._startStroke = _startStroke;
Engine.prototype._moveStroke = _moveStroke;
Engine.prototype._endStroke = _endStroke;
Engine.prototype._paintCurveOnChunks = _paintCurveOnChunks;
Engine.prototype._paintWireframeIncrementally = _paintWireframeIncrementally;
Engine.prototype._paintOnChunks = _paintOnChunks;

// Assign history prototype methods
Engine.prototype._disposeAction = _disposeAction;
Engine.prototype._pushHistory = _pushHistory;
Engine.prototype._clearStack = _clearStack;
Engine.prototype.compact = compact;
Engine.prototype.undo = undo;
Engine.prototype.redo = redo;
Engine.prototype.captureFloatingSelectionState = captureFloatingSelectionState;
Engine.prototype.restoreFloatingSelectionState = restoreFloatingSelectionState;
Engine.prototype.recordTransformAdjustment = recordTransformAdjustment;
Engine.prototype.toggleFloatingSelectionMirrorX = toggleFloatingSelectionMirrorX;
Engine.prototype.saveHistoryStackToStorage = saveHistoryStackToStorage;
Engine.prototype.loadHistoryStackFromStorage = loadHistoryStackFromStorage;

// Assign grid prototype methods
Engine.prototype._updateMobileGridPosition = _updateMobileGridPosition;
Engine.prototype.setupBoard = setupBoard;
Engine.prototype.refreshGrid = refreshGrid;
Engine.prototype._generateGridTexture = _generateGridTexture;

