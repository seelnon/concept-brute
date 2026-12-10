import { TOOLS, LAYERS_COUNT } from '../constants.js';
import { _paintOnChunks } from '../engine/stroke.js';
import {
  warmWireframeSolverAsync,
  startWireframeStroke,
  paintWireframeMove,
  endWireframeStroke,
  cancelWireframeStroke
} from './wireframe.js';
import {
  warmMainBrushSolverAsync,
  startMainBrushStroke,
  endMainBrushStroke,
  cancelMainBrushStroke
} from './mainBrushGpu.js';
import { normalizeSelectionPath, drawSelectionMask } from './selection.js';
import {
  warmSmudgeSolverAsync,
  startSmudgeStroke,
  paintSmudgeOnChunks,
  endSmudgeStroke,
  cancelSmudgeStroke
} from './smudge.js';
import {
  warmLiquifySolverAsync,
  startLiquifyStroke,
  paintLiquifyStroke,
  endLiquifyStroke,
  cancelLiquifyStroke,
  flushLiquifyGpuCommits,
  invalidateLiquifySession
} from './liquify.js';
import {
  fluidSettings,
  getGpuFluidSolver,
  warmFluidSolverAsync,
  startFluidPaintStroke,
  paintFluidOnChunks,
  endFluidPaintStroke,
  cancelFluidAfterEffect
} from './fluidPaint.js';
import {
  oilSettings,
  getGpuOilSolver,
  warmOilSolverAsync,
  startOilPaintStroke,
  paintOilOnChunks,
  endOilPaintStroke,
  cancelOilPaintStroke,
  clearOilPassiveArchive
} from './oilPaint.js';
import {
  airSettings,
  getGpuSolver as getGpuAirSolver,
  warmAirSolverAsync,
  startAirPaintStroke,
  paintAirIncrementally,
  endAirPaintStroke,
  clearAirParticles
} from './airPaint.js';
import {
  sumiSettings,
  syncSumiTip,
  reDipSumi,
  getGpuSumiSolver,
  warmSumiSolverAsync,
  startSumiPaintStroke,
  paintSumiMove,
  endSumiPaintStroke,
  stopSumiSimulation,
  cancelSumiStroke,
  clearSumiPassiveArchive
} from './sumiPaint.js';
import {
  drySettings,
  getGpuDryBrushSolver,
  warmDryBrushSolverAsync,
  syncDryTip,
  sharpenDryTool,
  startDryBrushStroke,
  paintDryBrushMove,
  endDryBrushStroke,
  cancelDryBrushStroke
} from './dryBrush.js';
import {
  warmEraserSolverAsync,
  startEraserStroke,
  endEraserStroke,
  cancelEraserStroke
} from './eraser.js';
import { wasmCore } from '../wasm/wasmBridge.js';

const SCRATCH_SIZE = 512;
const VIEW_W = 512;
const VIEW_H = 256;
const PREWARM_PROJECT_ID = '__prewarm__';

function nextAnimationFrame() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

function waitMs(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Generates a coarse multi-strand bristle tip canvas for Fluid Paint prewarm
 * so texture ridges & 3D impasto shading read crisply on the loading stage.
 */
function createPrewarmBristleTip() {
  const size = 64;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  c._tipVersion = 9001;
  const ctx = c.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, size, size);
    const bristles = [
      [18, 22, 6.2], [30, 17, 7.0], [43, 21, 5.8],
      [14, 34, 6.8], [26, 31, 7.5], [38, 33, 7.2], [49, 34, 5.6],
      [20, 45, 6.0], [32, 46, 6.8], [44, 44, 5.5]
    ];
    for (let i = 0; i < bristles.length; i++) {
      const [bx, by, r] = bristles[i];
      ctx.fillStyle = '#000000';
      ctx.beginPath();
      ctx.arc(bx, by, r, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return c;
}

/**
 * Generates a smooth circular brush tip for clean anti-aliased Brush/Eraser loading preview strokes.
 */
function createPrewarmRoundTip() {
  const size = 64;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  c._tipVersion = 9002;
  const ctx = c.getContext('2d');
  if (ctx) {
    const grad = ctx.createRadialGradient(size * 0.5, size * 0.5, size * 0.28, size * 0.5, size * 0.5, size * 0.48);
    grad.addColorStop(0, 'rgba(0, 0, 0, 1)');
    grad.addColorStop(0.75, 'rgba(0, 0, 0, 0.92)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.5, size * 0.48, 0, Math.PI * 2);
    ctx.fill();
  }
  return c;
}

function createDetachedChunk(useGpu) {
  const canvases = [];
  const ctxs = [];
  for (let i = 0; i < LAYERS_COUNT; i++) {
    const c = document.createElement('canvas');
    c.width = SCRATCH_SIZE;
    c.height = SCRATCH_SIZE;
    const ctx = c.getContext('2d', { alpha: true, willReadFrequently: true });
    canvases.push(c);
    ctxs.push(ctx);
  }
  const strokeCanvas = document.createElement('canvas');
  strokeCanvas.width = SCRATCH_SIZE;
  strokeCanvas.height = SCRATCH_SIZE;
  const strokeCtx = strokeCanvas.getContext('2d', { alpha: true, willReadFrequently: true });

  return {
    cx: 0,
    cy: 0,
    width: SCRATCH_SIZE,
    height: SCRATCH_SIZE,
    canvases,
    ctxs,
    offscreenCanvases: [],
    offscreenCtxs: [],
    isEmpty: new Array(LAYERS_COUNT).fill(true),
    gpuTextures: new Array(LAYERS_COUNT).fill(null),
    gpuDirty: new Array(LAYERS_COUNT).fill(false),
    gpuStrokeTexture: null,
    gpuStrokeDirty: false,
    gpuStrokeActive: false,
    strokeCanvas,
    strokeCtx,
    element: null,
    isAttached: false,
    _useGpu: useGpu
  };
}

function seedScratchPaint(chunk, layer = 1) {
  const ctx = chunk.ctxs[layer];
  if (!ctx) return;
  ctx.fillStyle = '#336699';
  ctx.fillRect(28, 28, 72, 72);
  chunk.isEmpty[layer] = false;
  if (chunk.gpuDirty) {
    chunk.gpuDirty[layer] = true;
  }
}

function createIsolatedGpuProxy(realGr) {
  if (!realGr || !realGr.supported) return null;
  const proxy = {
    get gl() { return realGr.gl; },
    get supported() { return realGr.supported; },
    get _contextLost() { return realGr._contextLost; },
    get vao() { return realGr.vao; },
    get liquifySolver() { return realGr.liquifySolver; },
    set liquifySolver(v) { realGr.liquifySolver = v; },
    get smudgeSolver() { return realGr.smudgeSolver; },
    set smudgeSolver(v) { realGr.smudgeSolver = v; },
    get fluidSolver() { return realGr.fluidSolver; },
    set fluidSolver(v) { realGr.fluidSolver = v; },
    get oilSolver() { return realGr.oilSolver; },
    set oilSolver(v) { realGr.oilSolver = v; },
    get airSolver() { return realGr.airSolver; },
    set airSolver(v) { realGr.airSolver = v; },
    get sumiSolver() { return realGr.sumiSolver; },
    set sumiSolver(v) { realGr.sumiSolver = v; },
    get eraserSolver() { return realGr.eraserSolver; },
    set eraserSolver(v) { realGr.eraserSolver = v; },
    get mainBrushSolver() { return realGr.mainBrushSolver; },
    set mainBrushSolver(v) { realGr.mainBrushSolver = v; },
    get wireframeSolver() { return realGr.wireframeSolver; },
    set wireframeSolver(v) { realGr.wireframeSolver = v; },
    get dryBrushSolver() { return realGr.dryBrushSolver; },
    set dryBrushSolver(v) { realGr.dryBrushSolver = v; },
    get commitQueue() { return realGr.commitQueue; },
    _compileShader(type, src) {
      return realGr._compileShader(type, src);
    },
    _createOrUpdateTexture(existingTex, sourceCanvasOrImg, useLinear = true) {
      return realGr._createOrUpdateTexture(existingTex, sourceCanvasOrImg, useLinear);
    },
    updateChunkTextureSubRegion(chunk, layer, x, y, width, height, dataOrImageData) {
      return realGr.updateChunkTextureSubRegion(chunk, layer, x, y, width, height, dataOrImageData);
    },
    markChunkLayerDirty(chunk, layer) {
      if (chunk?.gpuDirty) chunk.gpuDirty[layer] = true;
    },
    prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, workSize = 1024) {
      return typeof realGr.prepareWorkSelectionMask === 'function'
        ? realGr.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, workSize)
        : { mode: 'none', tex: null, rect: null };
    },
    clearSelectionMaskCache() {
      if (typeof realGr.clearSelectionMaskCache === 'function') {
        realGr.clearSelectionMaskCache();
      }
    },
    markChunkStrokeDirty(chunk, active = true, dirtyRect = null) {
      if (chunk) {
        chunk.gpuStrokeDirty = true;
        chunk.gpuStrokeActive = !!active;
        if (!active) {
          chunk.gpuStrokeDirtyRect = null;
        }
      }
    },
    requestRender() {
      // Isolated scratch strokes must never trigger main viewport redraws
    }
  };
  return proxy;
}

function createScratchEngine(realEngine, app, scratchChunk, gpuProxy) {
  const realBrush = realEngine?.brush || {};
  const brushColor = realBrush.color || '#224466';

  const scratchEngine = {
    app,
    perfMonitor: null,
    currentProjectId: PREWARM_PROJECT_ID,
    isStatic: false,
    chunkSize: SCRATCH_SIZE,
    staticWidth: SCRATCH_SIZE,
    staticHeight: SCRATCH_SIZE,
    dpiScale: 1,
    zoom: 1,
    rotation: 0,
    pan: { x: 0, y: 0 },
    activeLayer: 1,
    isDrawing: true,
    smoothedVelocity: 1.0,
    spacingAccumulator: 0,
    strokeMinX: 0,
    strokeMaxX: SCRATCH_SIZE,
    strokeMinY: 0,
    strokeMaxY: SCRATCH_SIZE,
    strokePoints: [],
    activeSelectionPath: null,
    textureModeEnabled: false,
    texturePattern: 'dots',
    textureDensity: 0.5,
    textureGridSize: 8,
    backupCanvasPool: [],
    chunks: new Map([['0,0', scratchChunk]]),
    dirtyChunks: new Set(),
    offscreenDirty: new Set(),
    currentStrokeDirtyChunks: new Map(),
    layerSettings: Array.from({ length: LAYERS_COUNT }, () => ({
      visible: true,
      locked: false,
      alphaLock: false,
      opacity: 1.0
    })),
    gpuRenderer: gpuProxy,
    brush: {
      type: TOOLS.BRUSH,
      color: brushColor,
      tip: realBrush.tip || null,
      size: 28,
      opacity: 0.9,
      flow: 0.9,
      spacing: 0.08,
      falloff: realBrush.falloff ?? 0.5,
      liquifyQuality: realBrush.liquifyQuality ?? 2,
      airbrush: realBrush.airbrush ?? 0.15,
      brushSharpen: realBrush.brushSharpen ?? 0,
      paintHeight: Math.max(0.2, realBrush.paintHeight ?? 0),
      oiliness: Math.max(0.2, realBrush.oiliness ?? 0.5),
      smudgeFlowBoost: realBrush.smudgeFlowBoost ?? 1.0,
      smudgePickup: realBrush.smudgePickup ?? 2.0,
      smudgeAlpha: true,
      speedSize: 0,
      speedOpacity: 0,
      speedHue: 0,
      speedValue: 0,
      speedHeight: 0,
      speedWater: 0,
      fluidHeightShield: realBrush.fluidHeightShield ?? 65,
      airUseHeightmap: false,
      airHeightSource: 'surface',
      airBackrunEnabled: false,
      airGravityDrip: 0,
      airWaterTension: 55,
      sumiUseHeightmap: false,
      sumiHeightSource: 'surface',
      sumiQuality: realBrush.sumiQuality ?? sumiSettings.solverQuality ?? 3,
      sumiZoomProject: false,
      sumiPauseWhilePainting: false,
      wireDensity: realBrush.wireDensity ?? 24,
      wireRange: realBrush.wireRange ?? 4.0,
      wireMinDist: realBrush.wireMinDist ?? 0.5,
      pressureEnabled: false,
      pressureOpacityInfluence: 0,
      pressureSizeInfluence: 0,
      jitterPos: 0,
      jitterSize: 0,
      jitterAngle: 0,
      jitterHue: 0
    },
    _tipColorCache: null,
    _reliefCache: null,
    _masterReliefCache: null,
    scratchCanvas: null,
    scratchCtx: null,
    smudgeBuf: null,
    smudgeDirty: false,
    smudgeTiles: new Map(),
    useGpuSmudge: false,
    liquifyStroke: null,
    liquifySteps: [],
    liquifyChunkData: null,
    activeFluidBrush: null,
    activeOilBrush: null,
    activeAirBrush: null,

    _getChunk(cx, cy) {
      if (cx === 0 && cy === 0) return scratchChunk;
      return null;
    },
    _ensureStrokeCanvas(chunk) {
      return chunk.strokeCtx;
    },
    _markDirty(id, layer, isEmpty = false) {
      const chunk = this.chunks.get(id);
      if (chunk) {
        if (chunk.isEmpty) chunk.isEmpty[layer] = isEmpty;
        if (chunk.gpuDirty) chunk.gpuDirty[layer] = true;
      }
      this.dirtyChunks.add(`${id}|${layer}`);
    },
    _pushHistory() {},
    _status() {},
    refresh() {},
    refreshTransforms() {},
    clearAllOffscreenCanvases() {},
    _getCacheSize: realEngine._getCacheSize.bind(realEngine),
    _shiftColor: realEngine._shiftColor.bind(realEngine),
    _getTexturePattern: realEngine._getTexturePattern.bind(realEngine)
  };

  scratchEngine._updateTipCache = function (s, airbrush, color) {
    realEngine._updateTipCache.call(this, s, airbrush, color);
  };
  scratchEngine._updateReliefCache = function (s, blur) {
    realEngine._updateReliefCache.call(this, s, blur);
  };

  return scratchEngine;
}

function restoreDefaultGlState(gl) {
  if (!gl || gl.isContextLost()) return;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindVertexArray(null);
  gl.disable(gl.SCISSOR_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  gl.activeTexture(gl.TEXTURE0);
}

/**
 * Lightweight GPU->Canvas2D reader for the 512x256 loading preview viewport.
 */
function createPreviewPresenter(previewCanvas, overlayCanvas, scratchChunk, realGr) {
  const previewCtx = previewCanvas ? previewCanvas.getContext('2d', { alpha: true }) : null;
  const overlayCtx = overlayCanvas ? overlayCanvas.getContext('2d', { alpha: true }) : null;
  const gl = (realGr && realGr.supported && !realGr._contextLost) ? realGr.gl : null;

  let readFbo = null;
  let readBytes = null;
  let readImgData = null;

  if (gl && previewCtx) {
    readFbo = gl.createFramebuffer();
    readBytes = new Uint8Array(VIEW_W * VIEW_H * 4);
    readImgData = new ImageData(VIEW_W, VIEW_H);
  }

  function syncGpuToPreviewOrChunk(writeToChunk = false) {
    const tex = scratchChunk?.gpuTextures?.[1];
    if (!gl || gl.isContextLost() || !readFbo || !tex || !readBytes || !readImgData) return false;

    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    gl.bindFramebuffer(gl.FRAMEBUFFER, readFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status === gl.FRAMEBUFFER_COMPLETE) {
      gl.readPixels(0, 0, VIEW_W, VIEW_H, gl.RGBA, gl.UNSIGNED_BYTE, readBytes);
    }
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
    if (status !== gl.FRAMEBUFFER_COMPLETE) return false;

    const dst = readImgData.data;
    const len = readBytes.length;
    for (let i = 0; i < len; i += 4) {
      const a = readBytes[i + 3];
      if (a === 0) {
        dst[i] = 0;
        dst[i + 1] = 0;
        dst[i + 2] = 0;
        dst[i + 3] = 0;
      } else if (a < 255) {
        const inv = 255 / a;
        dst[i] = Math.min(255, (readBytes[i] * inv + 0.5) | 0);
        dst[i + 1] = Math.min(255, (readBytes[i + 1] * inv + 0.5) | 0);
        dst[i + 2] = Math.min(255, (readBytes[i + 2] * inv + 0.5) | 0);
        dst[i + 3] = a;
      } else {
        dst[i] = readBytes[i];
        dst[i + 1] = readBytes[i + 1];
        dst[i + 2] = readBytes[i + 2];
        dst[i + 3] = 255;
      }
    }

    if (writeToChunk && scratchChunk?.ctxs?.[1]) {
      scratchChunk.ctxs[1].putImageData(readImgData, 0, 0);
      scratchChunk.isEmpty[1] = false;
    }
    if (previewCtx) {
      previewCtx.clearRect(0, 0, VIEW_W, VIEW_H);
      previewCtx.putImageData(readImgData, 0, 0);
    }
    return true;
  }

  function present(source = 'auto') {
    if (!previewCtx) return;
    if (source === 'gpu' && scratchChunk?.gpuTextures?.[1]) {
      if (syncGpuToPreviewOrChunk(false)) {
        if (scratchChunk.strokeCanvas) {
          previewCtx.drawImage(scratchChunk.strokeCanvas, 0, 0, VIEW_W, VIEW_H, 0, 0, VIEW_W, VIEW_H);
        }
        return;
      }
    }
    previewCtx.clearRect(0, 0, VIEW_W, VIEW_H);
    if (scratchChunk?.canvases?.[1]) {
      previewCtx.drawImage(scratchChunk.canvases[1], 0, 0, VIEW_W, VIEW_H, 0, 0, VIEW_W, VIEW_H);
    }
    if (scratchChunk?.strokeCanvas) {
      previewCtx.drawImage(scratchChunk.strokeCanvas, 0, 0, VIEW_W, VIEW_H, 0, 0, VIEW_W, VIEW_H);
    }
  }

  function renderOverlay({
    cursor = null,
    toolTag = '',
    lassoPoints = null,
    lassoClosed = false,
    antOffset = 0,
    deleteFlash = 0,
    userCursor = null
  } = {}) {
    if (!overlayCtx) return;
    overlayCtx.clearRect(0, 0, VIEW_W, VIEW_H);

    // Optional Delete flash pulse inside mask
    if (deleteFlash > 0 && lassoPoints && lassoPoints.length >= 3) {
      overlayCtx.save();
      overlayCtx.beginPath();
      overlayCtx.moveTo(lassoPoints[0].x, lassoPoints[0].y);
      for (let i = 1; i < lassoPoints.length; i++) {
        overlayCtx.lineTo(lassoPoints[i].x, lassoPoints[i].y);
      }
      overlayCtx.closePath();
      overlayCtx.fillStyle = `rgba(255, 255, 255, ${Math.min(1, deleteFlash * 0.85)})`;
      overlayCtx.fill();
      overlayCtx.lineWidth = 2.5;
      overlayCtx.strokeStyle = `rgba(220, 38, 38, ${Math.min(1, deleteFlash)})`;
      overlayCtx.stroke();
      overlayCtx.restore();
    } else if (lassoPoints && lassoPoints.length >= 2) {
      overlayCtx.save();
      overlayCtx.beginPath();
      overlayCtx.moveTo(lassoPoints[0].x, lassoPoints[0].y);
      for (let i = 1; i < lassoPoints.length; i++) {
        overlayCtx.lineTo(lassoPoints[i].x, lassoPoints[i].y);
      }
      if (lassoClosed) overlayCtx.closePath();
      overlayCtx.lineWidth = 2;
      overlayCtx.strokeStyle = '#ffffff';
      overlayCtx.setLineDash([7, 5]);
      overlayCtx.lineDashOffset = -antOffset;
      overlayCtx.stroke();
      overlayCtx.strokeStyle = '#000000';
      overlayCtx.lineDashOffset = -antOffset + 6;
      overlayCtx.stroke();
      overlayCtx.restore();
    }

    // Simulated automated brush reticle
    if (cursor) {
      const r = Math.max(4, (cursor.size || 20) * 0.5);
      overlayCtx.save();
      overlayCtx.strokeStyle = 'rgba(0,0,0,0.85)';
      overlayCtx.lineWidth = 1.5;
      overlayCtx.beginPath();
      overlayCtx.arc(cursor.x, cursor.y, r, 0, Math.PI * 2);
      overlayCtx.stroke();

      overlayCtx.strokeStyle = 'rgba(255,255,255,0.85)';
      overlayCtx.lineWidth = 1;
      overlayCtx.beginPath();
      overlayCtx.arc(cursor.x, cursor.y, Math.max(2, r - 1.5), 0, Math.PI * 2);
      overlayCtx.stroke();

      if (toolTag) {
        const tx = Math.min(VIEW_W - 64, Math.max(6, cursor.x + r + 5));
        const ty = Math.max(14, Math.min(VIEW_H - 6, cursor.y - 4));
        overlayCtx.font = '900 8px ui-monospace, monospace';
        const tw = overlayCtx.measureText(toolTag).width + 6;
        overlayCtx.fillStyle = '#000000';
        overlayCtx.fillRect(tx - 3, ty - 9, tw, 11);
        overlayCtx.fillStyle = '#ffffff';
        overlayCtx.fillText(toolTag, tx, ty);
      }
      overlayCtx.restore();
    }

    // Live interactive user pointer crosshair
    if (userCursor && userCursor.inside) {
      const ux = userCursor.x;
      const uy = userCursor.y;
      overlayCtx.save();
      overlayCtx.strokeStyle = '#000000';
      overlayCtx.lineWidth = 1.5;
      overlayCtx.strokeRect(ux - 6, uy - 6, 12, 12);
      overlayCtx.beginPath();
      overlayCtx.moveTo(ux - 10, uy);
      overlayCtx.lineTo(ux + 10, uy);
      overlayCtx.moveTo(ux, uy - 10);
      overlayCtx.lineTo(ux, uy + 10);
      overlayCtx.stroke();
      overlayCtx.restore();
    }
  }

  function destroy() {
    if (gl && !gl.isContextLost() && readFbo) {
      gl.deleteFramebuffer(readFbo);
      readFbo = null;
    }
    readBytes = null;
    readImgData = null;
  }

  return {
    previewCtx,
    overlayCtx,
    present,
    syncGpuToPreviewOrChunk,
    renderOverlay,
    destroy
  };
}

/**
 * Attaches interactive pointer sketching + live crosshair cursor to the prewarm preview stage.
 */
function attachStageUserSketch({
  previewCanvas,
  scratchChunk,
  realEngine,
  presenter,
  visualMode,
  initialUserCursor = null
}) {
  const userCursor = {
    x: initialUserCursor?.x ?? VIEW_W * 0.5,
    y: initialUserCursor?.y ?? VIEW_H * 0.5,
    inside: !!initialUserCursor?.inside,
    down: !!initialUserCursor?.down,
    lastX: initialUserCursor?.lastX ?? VIEW_W * 0.5,
    lastY: initialUserCursor?.lastY ?? VIEW_H * 0.5,
    hueShift: initialUserCursor?.hueShift ?? 0
  };
  let lastOverlayState = {};
  let canInteractivePaint = visualMode;

  const toStageCoords = (ev) => {
    const rect = previewCanvas.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
    return {
      x: Math.max(0, Math.min(VIEW_W, ((ev.clientX - rect.left) / rect.width) * VIEW_W)),
      y: Math.max(0, Math.min(VIEW_H, ((ev.clientY - rect.top) / rect.height) * VIEW_H))
    };
  };

  const paintUserSegment = (x0, y0, x1, y1) => {
    if (!canInteractivePaint || !scratchChunk?.ctxs?.[1]) return;
    userCursor.hueShift = (userCursor.hueShift + 9) % 360;
    const strokeCol = `hsl(${userCursor.hueShift}, 82%, 45%)`;

    const drawSeg = (targetCtx) => {
      if (!targetCtx) return;
      targetCtx.save();
      targetCtx.lineCap = 'round';
      targetCtx.lineJoin = 'round';
      targetCtx.lineWidth = 7;
      targetCtx.strokeStyle = strokeCol;
      targetCtx.beginPath();
      targetCtx.moveTo(x0, y0);
      targetCtx.lineTo(x1, y1);
      targetCtx.stroke();
      targetCtx.restore();
    };

    const ctx = scratchChunk.ctxs[1];
    drawSeg(ctx);
    scratchChunk.isEmpty[1] = false;

    // Paint directly onto previewCtx for zero-latency visual response without gl.readPixels stalls
    drawSeg(presenter?.previewCtx);

    // Sync modified subrect to GPU texture if active so GPU tools interact with user doodles
    if (scratchChunk.gpuTextures?.[1] && realEngine.gpuRenderer?.supported) {
      const rx0 = Math.max(0, Math.floor(Math.min(x0, x1) - 6));
      const ry0 = Math.max(0, Math.floor(Math.min(y0, y1) - 6));
      const rx1 = Math.min(VIEW_W, Math.ceil(Math.max(x0, x1) + 6));
      const ry1 = Math.min(VIEW_H, Math.ceil(Math.max(y0, y1) + 6));
      const rw = rx1 - rx0;
      const rh = ry1 - ry0;
      if (rw > 0 && rh > 0) {
        const subImg = ctx.getImageData(rx0, ry0, rw, rh);
        const gl = realEngine.gpuRenderer.gl;
        if (gl && !gl.isContextLost()) gl.activeTexture(gl.TEXTURE0);
        realEngine.gpuRenderer.updateChunkTextureSubRegion(scratchChunk, 1, rx0, ry0, rw, rh, subImg);
      }
    } else if (scratchChunk.gpuDirty) {
      scratchChunk.gpuDirty[1] = true;
    }
  };

  const onPointerDown = (e) => {
    if (!canInteractivePaint) return;
    const p = toStageCoords(e);
    userCursor.inside = true;
    userCursor.down = true;
    userCursor.x = p.x;
    userCursor.y = p.y;
    userCursor.lastX = p.x;
    userCursor.lastY = p.y;
    try { previewCanvas.setPointerCapture?.(e.pointerId); } catch (_) {}
    paintUserSegment(p.x, p.y, p.x + 0.5, p.y + 0.5);
    presenter?.renderOverlay({ ...lastOverlayState, userCursor });
  };

  const onPointerMove = (e) => {
    if (!visualMode) return;
    const p = toStageCoords(e);
    userCursor.inside = true;
    userCursor.x = p.x;
    userCursor.y = p.y;
    if (userCursor.down && canInteractivePaint) {
      paintUserSegment(userCursor.lastX, userCursor.lastY, p.x, p.y);
      userCursor.lastX = p.x;
      userCursor.lastY = p.y;
    }
    presenter?.renderOverlay({ ...lastOverlayState, userCursor });
  };

  const onPointerUp = () => {
    userCursor.down = false;
  };

  const onPointerLeave = () => {
    userCursor.inside = false;
    userCursor.down = false;
    presenter?.renderOverlay({ ...lastOverlayState, userCursor });
  };

  if (visualMode && previewCanvas) {
    previewCanvas.addEventListener('pointerdown', onPointerDown);
    previewCanvas.addEventListener('pointermove', onPointerMove);
    previewCanvas.addEventListener('pointerup', onPointerUp);
    previewCanvas.addEventListener('pointercancel', onPointerUp);
    previewCanvas.addEventListener('pointerleave', onPointerLeave);
    if (userCursor.inside) {
      presenter?.renderOverlay({ ...lastOverlayState, userCursor });
    }
  }

  return {
    updateOverlay(state) {
      lastOverlayState = state;
      presenter?.renderOverlay({ ...state, userCursor });
    },
    setInteractivePaint(enabled) {
      canInteractivePaint = !!(visualMode && enabled);
    },
    destroy() {
      if (visualMode && previewCanvas) {
        previewCanvas.removeEventListener('pointerdown', onPointerDown);
        previewCanvas.removeEventListener('pointermove', onPointerMove);
        previewCanvas.removeEventListener('pointerup', onPointerUp);
        previewCanvas.removeEventListener('pointercancel', onPointerUp);
        previewCanvas.removeEventListener('pointerleave', onPointerLeave);
      }
    }
  };
}

/**
 * Generates vertical snake 'S' points from y0..y1 around centerX.
 */
function generateVerticalSnakePoints(count, {
  centerX,
  y0 = 32,
  y1 = 224,
  amp = 24,
  cycles = 2.0,
  phase = 0,
  harmonicAmp = 0,
  harmonicMult = 2.0,
  sizeBase = 24,
  sizeVar = 0,
  pressureWave = false
}) {
  const pts = [];
  for (let i = 0; i < count; i++) {
    const t = i / (count - 1);
    const theta = t * Math.PI * 2 * cycles + phase;
    const x = centerX + amp * Math.sin(theta) + harmonicAmp * Math.cos(theta * harmonicMult);
    const y = y0 + (y1 - y0) * t;
    // Higher speed through inflection crossings (cos close to +/-1), slower at turn peaks
    const slopeNorm = Math.abs(Math.cos(theta));
    const vFactor = Math.max(0.12, Math.min(0.98, 0.14 + 0.84 * slopeNorm));
    const pressure = pressureWave
      ? Math.max(0.45, Math.min(1.0, 0.55 + 0.45 * Math.sin(t * Math.PI)))
      : 0.9;
    const size = Math.max(4, sizeBase + sizeVar * (slopeNorm - 0.5));
    pts.push({ x, y, t, vFactor, pressure, size });
  }
  return pts;
}

function cleanupScratchResources(realEngine, scratchEngine, scratchChunk, realGrSnapshot) {
  try { cancelWireframeStroke(scratchEngine); } catch (_) {}
  try { cancelSmudgeStroke(scratchEngine); } catch (_) {}
  try { cancelFluidAfterEffect(scratchEngine); } catch (_) {}
  try { cancelOilPaintStroke(scratchEngine); } catch (_) {}
  try { cancelAirParticles(scratchEngine); } catch (_) {}
  try { cancelSumiStroke(scratchEngine); } catch (_) {}
  try { cancelDryBrushStroke(scratchEngine); } catch (_) {}
  try { cancelEraserStroke(scratchEngine); } catch (_) {}
  try { cancelMainBrushStroke(scratchEngine); } catch (_) {}
  try { cancelLiquifyStroke(scratchEngine); } catch (_) {}
  try { invalidateLiquifySession(realEngine); } catch (_) {}
  try {
    if (wasmCore && wasmCore.ready && typeof wasmCore.liquifyEndAllSessions === 'function') {
      wasmCore.liquifyEndAllSessions();
    }
  } catch (_) {}

  try {
    clearSumiPassiveArchive(scratchEngine, null);
  } catch (_) {}
  try {
    clearOilPassiveArchive(scratchEngine, null);
  } catch (_) {}
  if (realEngine?.gpuRenderer?.oilSolver) {
    realEngine.gpuRenderer.oilSolver.hasReservoir = false;
    realEngine.gpuRenderer.oilSolver._beforePassiveSnap = null;
  }

  const realGr = realEngine?.gpuRenderer;
  const gl = realGr?.gl;
  if (gl && !gl.isContextLost()) {
    for (let i = 0; i < scratchChunk.gpuTextures.length; i++) {
      if (scratchChunk.gpuTextures[i]) {
        gl.deleteTexture(scratchChunk.gpuTextures[i]);
        scratchChunk.gpuTextures[i] = null;
      }
    }
    if (scratchChunk.gpuStrokeTexture) {
      gl.deleteTexture(scratchChunk.gpuStrokeTexture);
      scratchChunk.gpuStrokeTexture = null;
    }

    // Discard any scratch-sized (512x512) origPool FBOs acquired during prewarm Liquify step
    const liqSolver = realGr.liquifySolver;
    if (liqSolver && Array.isArray(liqSolver.origPool)) {
      const kept = [];
      for (let i = 0; i < liqSolver.origPool.length; i++) {
        const item = liqSolver.origPool[i];
        if (item && item.w === SCRATCH_SIZE && item.h === SCRATCH_SIZE) {
          liqSolver._delTexFbo(item);
        } else {
          kept.push(item);
        }
      }
      liqSolver.origPool = kept;
    }

    if (realGrSnapshot) {
      realGr.fluidOverlay = null;
      realGr.airOverlay = null;
      realGr.smudgeOverlay = null;
      realGr.sumiOverlay = null;
    }

    restoreDefaultGlState(gl);
  }

  for (let i = 0; i < scratchChunk.canvases.length; i++) {
    scratchChunk.canvases[i].width = 0;
    scratchChunk.canvases[i].height = 0;
  }
  scratchChunk.strokeCanvas.width = 0;
  scratchChunk.strokeCanvas.height = 0;

  if (scratchEngine.scratchCanvas) {
    scratchEngine.scratchCanvas.width = 0;
    scratchEngine.scratchCanvas.height = 0;
    scratchEngine.scratchCanvas = null;
    scratchEngine.scratchCtx = null;
  }
  if (scratchEngine._stampScratchCanvas) {
    scratchEngine._stampScratchCanvas.width = 0;
    scratchEngine._stampScratchCanvas.height = 0;
    scratchEngine._stampScratchCanvas = null;
    scratchEngine._stampScratchCtx = null;
  }
  for (let i = 0; i < scratchEngine.backupCanvasPool.length; i++) {
    const b = scratchEngine.backupCanvasPool[i];
    if (b?.canvas) {
      b.canvas.width = 0;
      b.canvas.height = 0;
    }
  }
  scratchEngine.backupCanvasPool.length = 0;
  scratchEngine.currentStrokeDirtyChunks.clear();
  scratchEngine.dirtyChunks.clear();
  scratchEngine.chunks.clear();
  if (scratchEngine.smudgeTiles) scratchEngine.smudgeTiles.clear();
  scratchEngine.smudgeBuf = null;
}

/**
 * Runs an isolated prewarm across every painting tool + WASM + brush tip caches.
 * When `previewCanvas` & `overlayCanvas` are supplied, animates a visual interactive
 * multi-tool choreography synchronized so the final Lasso mask + DELETE fires in exact
 * lockstep with completion of all warmup tasks.
 */
export async function runPhantomToolsPrewarm(app, {
  onProgress,
  onStageTick,
  shouldAbort,
  previewCanvas = null,
  overlayCanvas = null,
  initialSketchCanvas = null,
  initialUserCursor = null,
  mode = 'full'
} = {}) {
  const isFastMode = (mode === 'fast');
  const realEngine = app?.engine;
  if (!realEngine || app._isPrewarming) return false;

  const visualMode = !!(previewCanvas && overlayCanvas);
  const isAborted = () => !!(
    shouldAbort?.() ||
    realEngine.isDrawing ||
    app._isSwitchingProject ||
    realEngine._isLoadingProject ||
    realEngine.gpuRenderer?._contextLost
  );

  if (isAborted()) return false;

  // Snapshot module-level tool settings & active reservoir so startup demo never leaks into user settings
  const snapFluid = { ...fluidSettings };
  const snapOil = { ...oilSettings };
  const snapAir = { ...airSettings };
  const snapSumi = { ...sumiSettings };
  const snapDry = { ...drySettings };
  const prevSumiSolverQuality = realEngine.gpuRenderer?.sumiSolver?.solverQuality ?? snapSumi.solverQuality;

  const scratchChunk = createDetachedChunk(!!realEngine.gpuRenderer?.supported);
  if (visualMode && initialSketchCanvas && scratchChunk.ctxs?.[1]) {
    scratchChunk.ctxs[1].drawImage(initialSketchCanvas, 0, 0, VIEW_W, VIEW_H);
    scratchChunk.isEmpty[1] = false;
    if (scratchChunk.gpuDirty) scratchChunk.gpuDirty[1] = true;
  }
  const gpuProxy = createIsolatedGpuProxy(realEngine.gpuRenderer);
  const scratchEngine = createScratchEngine(realEngine, app, scratchChunk, gpuProxy);
  const bristleTip = createPrewarmBristleTip();
  const roundTip = createPrewarmRoundTip();

  const presenter = visualMode
    ? createPreviewPresenter(previewCanvas, overlayCanvas, scratchChunk, realEngine.gpuRenderer)
    : null;
  if (visualMode && initialSketchCanvas) {
    presenter?.present('auto');
  }

  const lassoMaskCanvas = document.createElement('canvas');
  lassoMaskCanvas.width = SCRATCH_SIZE;
  lassoMaskCanvas.height = SCRATCH_SIZE;
  const lassoMaskCtx = lassoMaskCanvas.getContext('2d', { willReadFrequently: true });

  // Interactive user doodle support on the loading preview canvas
  const stageSketch = attachStageUserSketch({
    previewCanvas,
    scratchChunk,
    realEngine,
    presenter,
    visualMode,
    initialUserCursor
  });
  const updateOverlay = stageSketch.updateOverlay;

  const progress = (stepIdx, total, toolLabel, detailText, pctStep = stepIdx) => {
    if (typeof onProgress === 'function') {
      onProgress(stepIdx, total, toolLabel, detailText, pctStep);
    }
  };

  /**
   * Helper: animates array of steps across multiple rAF batches in visual mode,
   * or in a single batch in headless silent mode.
   */
  async function animateBatches(items, batchSize, onBatchItem, onFrameDone) {
    if (!visualMode) {
      for (let i = 0; i < items.length; i++) {
        onBatchItem(items[i], i);
      }
      return !isAborted();
    }
    for (let i = 0; i < items.length; i++) {
      onBatchItem(items[i], i);
      const isBatchEnd = ((i + 1) % batchSize === 0) || (i === items.length - 1);
      if (isBatchEnd) {
        onFrameDone?.(items[i], i);
        await nextAnimationFrame();
        if (isAborted()) return false;
      }
    }
    return true;
  }

  // Ensures Canvas2D layer matches GPU layer before Canvas2D ops / cross-tool transitions
  const syncGpuToCanvasIfNeeded = () => {
    if (presenter && scratchChunk.gpuTextures?.[1]) {
      presenter.syncGpuToPreviewOrChunk(true);
    }
  };

  // Precomputed stroke trajectories:
  // Fast mode spans full viewport across 2 wide columns (Brush left half, Wireframe right half);
  // Full mode uses 5 columns (Brush, Wireframe, Fluid, Watercolor, Sumi-e).
  const snakeBrush = isFastMode
    ? generateVerticalSnakePoints(visualMode ? 52 : 4, {
        centerX: 132, y0: 26, y1: 230, amp: 66, cycles: 1.75, phase: 0.15, sizeBase: 28, sizeVar: 10
      })
    : generateVerticalSnakePoints(visualMode ? 48 : 4, {
        centerX: 62, y0: 34, y1: 222, amp: 20, cycles: 1.85, phase: 0.15, sizeBase: 24, sizeVar: 8
      });
  const snakeWire = isFastMode
    ? generateVerticalSnakePoints(visualMode ? 44 : 4, {
        centerX: 380, y0: 26, y1: 230, amp: 68, cycles: 2.15, phase: 0.9, harmonicAmp: 16, harmonicMult: 2.0, sizeBase: 20, sizeVar: 6
      })
    : generateVerticalSnakePoints(visualMode ? 38 : 4, {
        centerX: 158, y0: 36, y1: 220, amp: 22, cycles: 2.35, phase: 0.9, harmonicAmp: 9, harmonicMult: 2.0, sizeBase: 17, sizeVar: 5
      });
  const snakeFluid = generateVerticalSnakePoints(visualMode ? 32 : 4, {
    centerX: 256, y0: 32, y1: 224, amp: 23, cycles: 1.65, phase: -0.4, sizeBase: 36, sizeVar: 10
  });
  const snakeAir = generateVerticalSnakePoints(visualMode ? 32 : 4, {
    centerX: 352, y0: 40, y1: 218, amp: -24, cycles: 1.75, phase: 0.5, sizeBase: 42, sizeVar: 8
  });
  const snakeSumi = generateVerticalSnakePoints(visualMode ? 36 : 4, {
    centerX: 446, y0: 32, y1: 224, amp: 20, cycles: 2.15, phase: -0.7, harmonicAmp: 6, harmonicMult: 2.0, sizeBase: 34, sizeVar: 10, pressureWave: true
  });

  // Smudge horizontal sweep across all 5 vertical snakes
  const smudgeLine = [];
  const smCount = visualMode ? 28 : 3;
  for (let i = 0; i < smCount; i++) {
    const t = i / (smCount - 1);
    smudgeLine.push({
      x: 32 + t * 448,
      y: 128 + 11 * Math.sin(t * Math.PI * 2.0),
      size: 36,
      opacity: 1.0,
      pressure: 0.92
    });
  }

  // Eraser clean diagonal cut line
  const eraserLine = [];
  const erCount = visualMode ? 20 : 3;
  for (let i = 0; i < erCount; i++) {
    const t = i / (erCount - 1);
    eraserLine.push({
      x: 38 + t * 436,
      y: 176 - t * 92 + 5 * Math.sin(t * Math.PI * 3),
      size: 19,
      opacity: 1.0,
      pressure: 0.95
    });
  }

  // Liquify circular swirl loop in center
  const liquifyCircle = [];
  const lqCount = visualMode ? 30 : 3;
  for (let i = 0; i < lqCount; i++) {
    const t = i / (lqCount - 1);
    const ang = t * Math.PI * 2.25;
    liquifyCircle.push({
      x: 256 + Math.cos(ang) * 56,
      y: 128 + Math.sin(ang) * 44,
      size: 92
    });
  }

  // Lasso enclosing polygon covering the whole active artwork (with margin for blooms & doodles)
  const lassoPoly = [
    { x: 10, y: 8 },
    { x: 140, y: 7 },
    { x: 264, y: 8 },
    { x: 388, y: 7 },
    { x: 502, y: 10 },
    { x: 504, y: 128 },
    { x: 502, y: 246 },
    { x: 368, y: 248 },
    { x: 256, y: 247 },
    { x: 132, y: 248 },
    { x: 10, y: 246 },
    { x: 8, y: 126 }
  ];

  const TOTAL_STEPS = isFastMode ? 7 : 10;
  let logicalStep = 0;
  const mapPct = (frac) => (isFastMode ? ((logicalStep / 7) * 7) : frac);
  app._isPrewarming = true;
  app.perfMonitor?.setPrewarmSuppression(true);

  let completed = false;
  try {
    if (!visualMode) seedScratchPaint(scratchChunk, 1);

    const baseCompileOpts = {
      concurrency: visualMode ? 2 : 3,
      yieldMs: visualMode ? 12 : 4,
      preferRaf: visualMode,
      splitCompile: false,
      frameBudgetMs: 12,
      onStageTick,
      shouldAbort: isAborted
    };
    const makeStepCompileOpts = (stepIdx, label, detail, startFrac, endFrac) => {
      const span = Math.max(0.0001, endFrac - startFrac);
      const shaderEnd = startFrac + span * 0.82;
      let localMax = startFrac;
      return {
        ...baseCompileOpts,
        onProgress: (done, total, shaderName) => {
          const t = Math.max(0, Math.min(1, done / Math.max(1, total)));
          const frac = startFrac + (shaderEnd - startFrac) * t;
          if (frac > localMax) localMax = frac;
          const tag = shaderName ? ` (${String(shaderName).replace(/^prog/, '').toUpperCase()})` : '';
          progress(stepIdx, TOTAL_STEPS, label, `${detail}${tag}`, localMax);
        },
        onPipelineProgress: (pipeDone, pipeTotal) => {
          const t = Math.max(0, Math.min(1, pipeDone / Math.max(1, pipeTotal)));
          const frac = shaderEnd + (endFrac - shaderEnd) * t;
          if (frac > localMax) localMax = frac;
          progress(stepIdx, TOTAL_STEPS, label, `WARMING ${label} GPU PIPELINES (${pipeDone}/${pipeTotal})...`, localMax);
        }
      };
    };

    // ------------------------------------------------------------------
    // STAGGERED PARALLEL WAVE (Full Mode Only)
    // Pre-allocate heavy solver FBOs safely before any stroke starts so
    // background compileSpecsAsync touches ONLY gl.createShader/linkProgram
    // (never FBO/texture/draw state) while early foreground snakes draw!
    // ------------------------------------------------------------------
    const bgWave = {
      fluidDone: false,
      oilDone: false,
      airDone: false,
      sumiDone: false,
      dryDone: false,
      activeTag: '',
      wavePromise: null
    };

    if (!isFastMode && realEngine.gpuRenderer?.supported && !realEngine.gpuRenderer._contextLost) {
      try {
        getGpuFluidSolver(realEngine, { deferCompile: true })?._initResources?.();
        getGpuOilSolver(realEngine, { deferCompile: true })?._initResources?.();
        getGpuAirSolver(realEngine, { deferCompile: true })?._initResources?.();
        getGpuSumiSolver(realEngine, { deferCompile: true })?._initResources?.();
        getGpuDryBrushSolver(realEngine, { deferCompile: true })?._initResources?.();
        restoreDefaultGlState(realEngine.gpuRenderer.gl);
      } catch (_) {}

      const bgCompileOpts = (nameTag) => ({
        concurrency: 2,
        yieldMs: visualMode ? 14 : 4,
        preferRaf: visualMode,
        splitCompile: false,
        frameBudgetMs: 11,
        skipPipelinePrewarm: true,
        onStageTick,
        shouldAbort: isAborted,
        onProgress: (_d, _t, shaderName) => {
          const clean = shaderName ? String(shaderName).replace(/^prog/, '').toUpperCase() : nameTag;
          bgWave.activeTag = `${nameTag}: ${clean}`;
          onStageTick?.();
        }
      });

      bgWave.wavePromise = (async () => {
        // Wave 1: Overlap Fluid + Oil/Sponge shader compilation while Brush 1 & Wireframe draw
        const pFluid = warmFluidSolverAsync(realEngine, bgCompileOpts('FLUID'))
          .finally(() => { bgWave.fluidDone = true; });
        const pOil = warmOilSolverAsync(realEngine, bgCompileOpts('OIL'))
          .finally(() => { bgWave.oilDone = true; });
        await pFluid;
        if (isAborted()) return;

        // Wave 2: Overlap Watercolor while Fluid impasto stroke runs
        const pAir = warmAirSolverAsync(realEngine, bgCompileOpts('WATERCOLOR'))
          .finally(() => { bgWave.airDone = true; });
        await Promise.all([pOil, pAir]);
        if (isAborted()) return;

        // Wave 3: Overlap Sumi-e + Dry Media behind Watercolor & Sumi foreground steps
        const pSumi = warmSumiSolverAsync(realEngine, bgCompileOpts('SUMI-E'))
          .finally(() => { bgWave.sumiDone = true; });
        const pDry = warmDryBrushSolverAsync(realEngine, bgCompileOpts('DRY'))
          .finally(() => { bgWave.dryDone = true; });
        await Promise.all([pSumi, pDry]);
      })();
    }

    // ------------------------------------------------------------------
    // 1. BRUSH — Smooth Red with Subtle Speed Hue, Value & Size Dynamics
    // ------------------------------------------------------------------
    logicalStep = 1;
    progress(logicalStep, TOTAL_STEPS, 'BRUSH', 'COMPILING BRUSH SHADERS...', 0.05);
    await nextAnimationFrame();
    if (isAborted()) return false;

    scratchEngine.brush.type = TOOLS.BRUSH;
    scratchEngine.brush.tip = roundTip;
    scratchEngine.brush.color = '#dc2626';
    scratchEngine.brush.opacity = 1.0;
    scratchEngine.brush.flow = 0.96;
    scratchEngine.brush.spacing = 0.03;
    scratchEngine.brush.speedHue = 22;
    scratchEngine.brush.speedValue = -18;
    scratchEngine.brush.speedSize = 36;
    scratchEngine.brush.paintHeight = 0;
    scratchEngine.brush.oiliness = 0;
    scratchEngine.currentStrokeDirtyChunks.clear();
    scratchEngine.spacingAccumulator = 0;

    await warmMainBrushSolverAsync(
      realEngine,
      makeStepCompileOpts(logicalStep, 'BRUSH', 'COMPILING BRUSH SHADERS...', 0.05, 0.55)
    );
    if (isAborted()) return false;
    progress(logicalStep, TOTAL_STEPS, 'BRUSH', 'WARMING BRUSH & SPEED HUE/VALUE DYNAMICS...', 0.55);
    startMainBrushStroke(scratchEngine);

    const brushSegments = [];
    for (let i = 1; i < snakeBrush.length; i++) {
      brushSegments.push({ from: snakeBrush[i - 1], to: snakeBrush[i] });
    }
    const okBrush = await animateBatches(
      brushSegments,
      4,
      (seg) => {
        const vf = seg.to.vFactor;
        const hShift = vf * (scratchEngine.brush.speedHue / 100) * 110;
        const lShift = vf * (scratchEngine.brush.speedValue / 100) * 0.75;
        const col = scratchEngine._shiftColor('#dc2626', hShift, lShift);
        const dynSize = seg.to.size * (0.82 + vf * 0.42);
        _paintOnChunks.call(scratchEngine, seg.from, seg.to, dynSize, 0.96, col);
        scratchChunk.isEmpty[1] = false;
      },
      (seg, idx) => {
        presenter?.present('gpu');
        updateOverlay({ cursor: { x: seg.to.x, y: seg.to.y, size: seg.to.size }, toolTag: 'BRUSH' });
        const strokeT = (idx + 1) / Math.max(1, brushSegments.length);
        progress(logicalStep, TOTAL_STEPS, 'BRUSH', 'WARMING BRUSH DYNAMICS...', 0.55 + strokeT * 0.45);
      }
    );
    const endedGpuBrush = endMainBrushStroke(scratchEngine);
    if (!okBrush) return false;
    if (endedGpuBrush) {
      syncGpuToCanvasIfNeeded();
    } else if (scratchChunk.strokeCtx) {
      scratchChunk.ctxs[1].drawImage(scratchChunk.strokeCanvas, 0, 0);
      scratchChunk.strokeCtx.clearRect(0, 0, SCRATCH_SIZE, SCRATCH_SIZE);
      scratchChunk.gpuStrokeActive = false;
      scratchChunk.gpuStrokeDirty = false;
    }
    if (scratchChunk.gpuDirty) scratchChunk.gpuDirty[1] = true;
    presenter?.present('auto');

    // ------------------------------------------------------------------
    // 2. WIREFRAME — Enclosing Polygons
    // ------------------------------------------------------------------
    logicalStep = 2;
    progress(logicalStep, TOTAL_STEPS, 'WIREFRAME', 'COMPILING WIREFRAME SHADERS...', 1.0);
    await nextAnimationFrame();
    if (isAborted()) return false;

    scratchEngine.brush.type = TOOLS.WIREFRAME;
    scratchEngine.brush.color = '#1d4ed8';
    scratchEngine.brush.opacity = 0.95;
    scratchEngine.brush.flow = 0.95;
    scratchEngine.brush.spacing = 0.05;
    scratchEngine.brush.wireDensity = 28;
    scratchEngine.brush.wireRange = 3.2;
    scratchEngine.brush.wireMinDist = 0.35;
    scratchEngine.currentStrokeDirtyChunks.clear();

    await warmWireframeSolverAsync(
      realEngine,
      makeStepCompileOpts(logicalStep, 'WIREFRAME', 'COMPILING WIREFRAME SHADERS...', 1.0, 1.55)
    );
    if (isAborted()) return false;
    progress(logicalStep, TOTAL_STEPS, 'WIREFRAME', 'WARMING WIREFRAME ENCLOSING GEOMETRY...', 1.55);
    const wireStart = {
      x: snakeWire[0].x,
      y: snakeWire[0].y,
      size: snakeWire[0].size,
      opacity: 0.95,
      color: '#1d4ed8',
      pressure: 0.9
    };
    scratchEngine.strokePoints = [wireStart];
    startWireframeStroke(scratchEngine, wireStart);

    const wireTail = snakeWire.slice(1);
    const okWire = await animateBatches(
      wireTail,
      4,
      (pt) => {
        const col = scratchEngine._shiftColor('#1d4ed8', pt.vFactor * 36, pt.vFactor * 0.15);
        const wp = { x: pt.x, y: pt.y, size: pt.size, opacity: 0.95, color: col, pressure: 0.9 };
        scratchEngine.strokePoints.push(wp);
        paintWireframeMove(scratchEngine, wp);
      },
      (pt, idx) => {
        presenter?.present('gpu');
        updateOverlay({ cursor: { x: pt.x, y: pt.y, size: pt.size }, toolTag: 'WIREFRAME' });
        const strokeT = (idx + 1) / Math.max(1, wireTail.length);
        progress(logicalStep, TOTAL_STEPS, 'WIREFRAME', 'WARMING WIREFRAME GEOMETRY...', 1.55 + strokeT * 0.45);
      }
    );
    const endedGpuWire = endWireframeStroke(scratchEngine);
    if (!okWire) return false;
    if (endedGpuWire) {
      syncGpuToCanvasIfNeeded();
    } else if (scratchChunk.strokeCtx) {
      scratchChunk.ctxs[1].save();
      scratchChunk.ctxs[1].globalAlpha = scratchEngine.brush.opacity ?? 0.95;
      scratchChunk.ctxs[1].drawImage(scratchChunk.strokeCanvas, 0, 0);
      scratchChunk.ctxs[1].restore();
      scratchChunk.strokeCtx.clearRect(0, 0, SCRATCH_SIZE, SCRATCH_SIZE);
      scratchChunk.gpuStrokeActive = false;
      scratchChunk.gpuStrokeDirty = false;
    }
    scratchChunk.isEmpty[1] = false;
    if (scratchChunk.gpuDirty) scratchChunk.gpuDirty[1] = true;
    presenter?.present('auto');

    if (!isFastMode) {
      // ------------------------------------------------------------------
      // 3. FLUID PAINT — Bristle Texture & 3D Impasto (Oil + Sponge Wave)
      // ------------------------------------------------------------------
      logicalStep = 3;
      progress(logicalStep, TOTAL_STEPS, 'FLUID PAINT', 'WAITING FOR FLUID IMPASTO SHADERS...', 2.0);
      await nextAnimationFrame();
      if (isAborted()) return false;

      scratchEngine.brush.type = TOOLS.FLUID;
      scratchEngine.brush.tip = bristleTip;
      scratchEngine.brush.color = '#ea580c';
      scratchEngine.brush.size = 38;
      scratchEngine.brush.opacity = 1.0;
      scratchEngine.brush.flow = 1.0;
      scratchEngine.brush.paintHeight = 0.85;
      scratchEngine.brush.oiliness = 0.85;
      scratchEngine.currentStrokeDirtyChunks.clear();

      Object.assign(fluidSettings, {
        flow: 100,
        vortex: 16,
        turb: 12,
        retention: 88,
        pickup: 38,
        depth: 85,
        gloss: 100,
        fluidity: 70,
        bristles: 28,
        shading: true,
        followStroke: true,
        tipAngle: 0,
        bristleContrast: 92,
        bleed: 28,
        tipHardness: 72,
        pressureFlow: 30,
        heightShield: 65
      });

      const prevOilMode = oilSettings.mode;
      oilSettings.mode = 'fluid';
      let okFluid = false;
      try {
        await warmFluidSolverAsync(
          realEngine,
          makeStepCompileOpts(logicalStep, 'FLUID PAINT', 'WARMING FLUID IMPASTO SOLVER...', 2.0, 2.35)
        );
        if (isAborted()) return false;
        progress(logicalStep, TOTAL_STEPS, 'FLUID PAINT', 'WARMING FLUID IMPASTO STROKE...', 2.35);
        const flStart = { x: snakeFluid[0].x, y: snakeFluid[0].y, size: 38, opacity: 1.0, color: '#ea580c', pressure: 0.95 };
        startFluidPaintStroke(scratchEngine, flStart);

        const flSegments = [];
        for (let i = 1; i < snakeFluid.length; i++) {
          flSegments.push({ from: snakeFluid[i - 1], to: snakeFluid[i] });
        }
        okFluid = await animateBatches(
          flSegments,
          3,
          (seg) => {
            const col = scratchEngine._shiftColor('#ea580c', seg.to.vFactor * 24, 0);
            paintFluidOnChunks(scratchEngine, seg.from, seg.to, seg.to.size, 1.0, col, 0.95, performance.now(), seg.to.vFactor);
          },
          (seg, idx) => {
            presenter?.present('gpu');
            updateOverlay({
              cursor: {
                x: (seg.from.x + seg.to.x) * 0.5,
                y: (seg.from.y + seg.to.y) * 0.5,
                size: (seg.from.size + seg.to.size) * 0.5
              },
              toolTag: 'FLUID'
            });
            const strokeT = (idx + 1) / Math.max(1, flSegments.length);
            progress(logicalStep, TOTAL_STEPS, 'FLUID PAINT', 'WARMING FLUID IMPASTO STROKE...', 2.35 + strokeT * 0.30);
          }
        );
        endFluidPaintStroke(scratchEngine);
        presenter?.present('gpu');
        const flEnd = snakeFluid[snakeFluid.length - 1];
        if (okFluid && flEnd) {
          updateOverlay({ cursor: { x: flEnd.x, y: flEnd.y, size: flEnd.size }, toolTag: 'FLUID' });
        }

        // Wait calmly without any jittering cursor if background Oil/Sponge compile is still finishing
        if (okFluid && !isAborted() && !bgWave.oilDone) {
          updateOverlay({ cursor: null, toolTag: 'OIL/SPONGE' });
          let waitTick = 0;
          while (!bgWave.oilDone && !isAborted()) {
            progress(logicalStep, TOTAL_STEPS, 'FLUID PAINT', 'COMPILING OIL IMPASTO & SPONGE SHADERS...', Math.min(2.74, 2.65 + Math.min(0.09, waitTick * 0.002)));
            waitTick++;
            await nextAnimationFrame();
          }
        }

        if (okFluid && !isAborted()) {
          await warmOilSolverAsync(
            realEngine,
            makeStepCompileOpts(logicalStep, 'FLUID PAINT', 'WARMING OIL & SPONGE PIPELINES...', 2.74, 2.86)
          );
          if (isAborted()) return false;
          progress(logicalStep, TOTAL_STEPS, 'FLUID PAINT', 'WARMING SPONGE BLENDER...', 2.86);
          await nextAnimationFrame();
          if (!isAborted()) {
            oilSettings.mode = 'blender';
            scratchEngine.brush.tip = roundTip;
            scratchEngine.brush.size = 34;
            scratchEngine.brush.opacity = 0.85;
            scratchEngine.brush.flow = 0.90;
            const midIdx = Math.max(1, Math.floor(snakeFluid.length * 0.45));
            const spPts = snakeFluid.slice(midIdx, Math.min(snakeFluid.length, midIdx + 5));
            if (spPts.length >= 2) {
              const spStart = { x: spPts[0].x, y: spPts[0].y, size: 34, opacity: 0.85, color: '#ea580c', pressure: 0.85 };
              startOilPaintStroke(scratchEngine, spStart);
              for (let i = 1; i < spPts.length; i++) {
                paintOilOnChunks(scratchEngine, spPts[i - 1], spPts[i], 34, 0.85, '#ea580c', 0.85, performance.now(), spPts[i].vFactor);
              }
              endOilPaintStroke(scratchEngine);
              clearOilPassiveArchive(scratchEngine, null);
            }
            scratchEngine.brush.tip = bristleTip;
          }
        }
      } finally {
        oilSettings.mode = prevOilMode;
      }
      if (!okFluid) return false;
      syncGpuToCanvasIfNeeded();
      presenter?.present('auto');

      // ------------------------------------------------------------------
      // 4. WATERCOLOR / AIR — Wet Dye Advection & Capillary Bloom
      // ------------------------------------------------------------------
      logicalStep = 4;
      progress(logicalStep, TOTAL_STEPS, 'WATERCOLOR', 'COMPILING NAVIER-STOKES WATERCOLOR SOLVER...', 3.0);
      await nextAnimationFrame();
      if (isAborted()) return false;

      scratchEngine.brush.type = TOOLS.AIR;
      scratchEngine.brush.tip = realEngine.brush?.tip || null;
      scratchEngine.brush.color = '#0891b2';
      scratchEngine.brush.size = 42;
      scratchEngine.brush.opacity = 0.72;
      scratchEngine.brush.flow = 0.78;
      scratchEngine.currentStrokeDirtyChunks.clear();

      Object.assign(airSettings, {
        wetness: 98,
        streamFlow: 100,
        bloom: 80,
        edge: 70,
        granulation: 55,
        tipPour: 92,
        followStroke: false,
        tipAngle: 0,
        tipHardness: 45,
        pressureFlow: 30,
        useHeightmap: false,
        heightSource: 'surface',
        backrunEnabled: false,
        backrun: 0,
        gravityDripEnabled: false,
        gravityDrip: 0,
        waterTension: 55
      });

      await warmAirSolverAsync(
        realEngine,
        makeStepCompileOpts(logicalStep, 'WATERCOLOR', 'COMPILING NAVIER-STOKES WATERCOLOR SOLVER...', 3.0, 3.65)
      );
      if (isAborted()) return false;
      progress(logicalStep, TOTAL_STEPS, 'WATERCOLOR', 'WARMING WATERCOLOR ADVECTION STROKE...', 3.65);
      scratchEngine.strokePoints = snakeAir.map((pt) => ({
        x: pt.x,
        y: pt.y,
        size: pt.size,
        opacity: 0.72,
        color: scratchEngine._shiftColor('#0891b2', pt.vFactor * 20, -pt.vFactor * 0.1),
        pressure: 0.9,
        vFactor: pt.vFactor
      }));
      startAirPaintStroke(scratchEngine);

      const airIndices = [];
      for (let j = 1; j < scratchEngine.strokePoints.length; j++) airIndices.push(j);
      const okAir = await animateBatches(
        airIndices,
        3,
        (j) => {
          paintAirIncrementally(scratchEngine, j);
        },
        (j, idx) => {
          const prevPt = scratchEngine.strokePoints[j - 1];
          const pt = scratchEngine.strokePoints[j];
          presenter?.present('gpu');
          updateOverlay({
            cursor: {
              x: (prevPt.x + pt.x) * 0.5,
              y: (prevPt.y + pt.y) * 0.5,
              size: (prevPt.size + pt.size) * 0.5
            },
            toolTag: 'WATER'
          });
          const strokeT = (idx + 1) / Math.max(1, airIndices.length);
          progress(logicalStep, TOTAL_STEPS, 'WATERCOLOR', 'WARMING WATERCOLOR ADVECTION STROKE...', 3.65 + strokeT * 0.35);
        }
      );
      endAirPaintStroke(scratchEngine);
      presenter?.present('gpu');
      const airEnd = scratchEngine.strokePoints[scratchEngine.strokePoints.length - 1];
      if (okAir && airEnd) {
        updateOverlay({ cursor: { x: airEnd.x, y: airEnd.y, size: airEnd.size }, toolTag: 'WATER' });
      }
      if (!okAir) return false;
      syncGpuToCanvasIfNeeded();
      presenter?.present('auto');

      // ------------------------------------------------------------------
      // 5. SUMI-E INK & DRY MEDIA — Deformable Bristles & Paper Pore Capillary Bleed
      // ------------------------------------------------------------------
      logicalStep = 5;
      progress(logicalStep, TOTAL_STEPS, 'SUMI-E INK', 'COMPILING MULTI-LAYER SUMI-E INK PHYSICS...', 4.0);
      await nextAnimationFrame();
      if (isAborted()) return false;

      scratchEngine.brush.type = TOOLS.SUMI;
      scratchEngine.brush.tip = realEngine.brush?.tip || null;
      scratchEngine.brush.color = '#111111';
      scratchEngine.brush.size = 34;
      scratchEngine.brush.opacity = 1.0;
      scratchEngine.brush.flow = 1.0;
      scratchEngine.brush.speedWater = -35;
      scratchEngine.currentStrokeDirtyChunks.clear();

      Object.assign(sumiSettings, {
        mode: 'draw',
        ink: 92,
        water: 76,
        bleed: 72,
        bristles: 24,
        stiffness: 58,
        splitDry: 54,
        depleteSpan: 550,
        glue: 40,
        warmth: 12,
        evaporation: 24,
        capillarity: 75,
        backrun: 80,
        turbulence: 8,
        sootSnag: 55,
        depleteEnabled: true,
        splitEnabled: true,
        tiltEnabled: false,
        autoReDip: true,
        followStroke: false,
        tipAngle: 0,
        pressureFlow: 35,
        pressureGate: 20,
        maxWater: 110,
        useHeightmap: false
      });

      await warmSumiSolverAsync(
        realEngine,
        makeStepCompileOpts(logicalStep, 'SUMI-E INK', 'COMPILING MULTI-LAYER SUMI-E INK PHYSICS...', 4.0, 4.45)
      );
      if (isAborted()) return false;
      progress(logicalStep, TOTAL_STEPS, 'SUMI-E INK', 'COMPILING DRY BRUSH MEDIA SHADERS...', 4.45);
      await warmDryBrushSolverAsync(
        realEngine,
        makeStepCompileOpts(logicalStep, 'SUMI-E INK', 'COMPILING DRY BRUSH MEDIA SHADERS...', 4.45, 4.70)
      );
      if (isAborted()) return false;
      progress(logicalStep, TOTAL_STEPS, 'SUMI-E INK', 'WARMING SUMI-E INK & CAPILLARY BLEED...', 4.70);
      const sumiP0 = { x: snakeSumi[0].x, y: snakeSumi[0].y, size: snakeSumi[0].size, opacity: 1.0, color: '#111111', pressure: snakeSumi[0].pressure };
      scratchEngine.strokePoints = [sumiP0];
      startSumiPaintStroke(scratchEngine, sumiP0);

      const sumiSolver = scratchEngine.gpuRenderer?.sumiSolver;
      const sumiTail = snakeSumi.slice(1);
      const okSumi = await animateBatches(
        sumiTail,
        4,
        (pt) => {
          scratchEngine.strokePoints.push({ ...pt, color: '#111111', opacity: 1.0 });
          paintSumiMove(scratchEngine, pt, pt.size, 1.0, '#111111', pt.pressure, null, pt.vFactor);
        },
        (pt, idx) => {
          // Sync internal Sumi tiles immediately to Canvas2D + preview so painted ink locks 1:1 with the cursor
          sumiSolver?.syncTilesToCanvas2D?.(scratchEngine, undefined, null, false);
          presenter?.present('auto');
          const prevRaw = snakeSumi[idx] || pt;
          updateOverlay({
            cursor: {
              x: (prevRaw.x + pt.x) * 0.5,
              y: (prevRaw.y + pt.y) * 0.5,
              size: (prevRaw.size + pt.size) * 0.5
            },
            toolTag: 'SUMI-E'
          });
          const strokeT = (idx + 1) / Math.max(1, sumiTail.length);
          progress(logicalStep, TOTAL_STEPS, 'SUMI-E INK', 'WARMING SUMI-E INK & CAPILLARY BLEED...', 4.70 + strokeT * 0.25);
        }
      );
      if (!okSumi) return false;
      endSumiPaintStroke(scratchEngine);
      sumiSolver?.syncTilesToCanvas2D?.(scratchEngine, undefined, null, false);
      presenter?.present('auto');
      const sumiEndPt = snakeSumi[snakeSumi.length - 1];
      if (sumiEndPt) {
        updateOverlay({ cursor: { x: sumiEndPt.x, y: sumiEndPt.y, size: sumiEndPt.size }, toolTag: 'SUMI-E' });
      }

      if (visualMode && sumiSolver && sumiSolver.active && sumiSolver.ready) {
        for (let f = 0; f < 6; f++) {
          await nextAnimationFrame();
          if (isAborted()) return false;
          sumiSolver.stepSimulation(scratchEngine, 0.018, false);
          sumiSolver.syncTilesToCanvas2D?.(scratchEngine, undefined, null, false);
          presenter?.present('auto');
          updateOverlay({ cursor: null, toolTag: 'SUMI-E' });
          progress(logicalStep, TOTAL_STEPS, 'SUMI-E INK', 'SETTLING SUMI-E CAPILLARY BLEED...', 4.95 + ((f + 1) / 6) * 0.05);
        }
      }
      stopSumiSimulation(scratchEngine);
      sumiSolver?.syncTilesToCanvas2D?.(scratchEngine, undefined, null, false);
      syncGpuToCanvasIfNeeded();
      presenter?.present('auto');
    }

    // ------------------------------------------------------------------
    // SMUDGE — Horizontal Sweep Across Canvas
    // ------------------------------------------------------------------
    logicalStep = isFastMode ? 3 : 6;
    const smBase = isFastMode ? 2.0 : 5.0;
    progress(logicalStep, TOTAL_STEPS, 'SMUDGE', 'COMPILING SMUDGE PICKUP & MIXING SHADERS...', smBase);
    await nextAnimationFrame();
    if (isAborted()) return false;

    scratchEngine.brush.type = TOOLS.SMUDGE;
    scratchEngine.brush.tip = realEngine.brush?.tip || null;
    scratchEngine.brush.size = 36;
    scratchEngine.brush.opacity = 1.0;
    scratchEngine.brush.flow = 0.95;
    scratchEngine.brush.smudgeFlowBoost = 1.25;
    scratchEngine.brush.smudgePickup = 2.4;
    scratchEngine.brush.smudgeAlpha = true;
    scratchEngine.currentStrokeDirtyChunks.clear();

    await warmSmudgeSolverAsync(
      realEngine,
      makeStepCompileOpts(logicalStep, 'SMUDGE', 'COMPILING SMUDGE PICKUP & MIXING SHADERS...', smBase, smBase + 0.65)
    );
    if (isAborted()) return false;
    progress(logicalStep, TOTAL_STEPS, 'SMUDGE', 'WARMING SMUDGE PICKUP STROKE...', smBase + 0.65);
    const affectedSmudge = new Map([['0,0', { cx: 0, cy: 0, stamps: smudgeLine }]]);
    startSmudgeStroke(scratchEngine, smudgeLine[0]);

    const smudgePairs = [];
    for (let i = 1; i < smudgeLine.length; i++) {
      smudgePairs.push([smudgeLine[i - 1], smudgeLine[i]]);
    }
    const okSmudge = await animateBatches(
      smudgePairs,
      3,
      (pair) => {
        const subAffected = new Map([['0,0', { cx: 0, cy: 0, stamps: pair }]]);
        paintSmudgeOnChunks(scratchEngine, pair, subAffected, 0.95, 1.0, scratchEngine.brush.tip);
      },
      (pair, idx) => {
        const pt = pair[1];
        presenter?.present('gpu');
        updateOverlay({ cursor: { x: pt.x, y: pt.y, size: 36 }, toolTag: 'SMUDGE' });
        const strokeT = (idx + 1) / Math.max(1, smudgePairs.length);
        progress(logicalStep, TOTAL_STEPS, 'SMUDGE', 'WARMING SMUDGE PICKUP STROKE...', smBase + 0.65 + strokeT * 0.35);
      }
    );
    if (!okSmudge) return false;
    if (!visualMode) {
      paintSmudgeOnChunks(scratchEngine, smudgeLine.slice(0, 2), affectedSmudge, 0.95, 1.0, scratchEngine.brush.tip);
    }
    endSmudgeStroke(scratchEngine);
    syncGpuToCanvasIfNeeded();
    presenter?.present('auto');

    // ------------------------------------------------------------------
    // ERASER — Clean Cut Across Composition
    // ------------------------------------------------------------------
    logicalStep = isFastMode ? 4 : 7;
    const erBase = isFastMode ? 3.0 : 6.0;
    progress(logicalStep, TOTAL_STEPS, 'ERASER', 'COMPILING GPU ERASER STENCIL SOLVER...', erBase);
    await nextAnimationFrame();
    if (isAborted()) return false;

    scratchEngine.brush.type = TOOLS.ERASER;
    scratchEngine.brush.tip = roundTip;
    scratchEngine.brush.size = 20;
    scratchEngine.brush.opacity = 1.0;
    scratchEngine.brush.flow = 1.0;
    scratchEngine.brush.spacing = 0.04;
    scratchEngine.currentStrokeDirtyChunks.clear();
    scratchEngine.spacingAccumulator = 0;

    await warmEraserSolverAsync(
      realEngine,
      makeStepCompileOpts(logicalStep, 'ERASER', 'COMPILING GPU ERASER STENCIL SOLVER...', erBase, erBase + 0.65)
    );
    if (isAborted()) return false;
    progress(logicalStep, TOTAL_STEPS, 'ERASER', 'WARMING GPU ERASER STROKE...', erBase + 0.65);
    startEraserStroke(scratchEngine);

    const erSegs = [];
    for (let i = 1; i < eraserLine.length; i++) {
      erSegs.push({ from: eraserLine[i - 1], to: eraserLine[i] });
    }
    const okEraser = await animateBatches(
      erSegs,
      3,
      (seg) => {
        _paintOnChunks.call(scratchEngine, seg.from, seg.to, 20, 1.0, scratchEngine.brush.color);
      },
      (seg, idx) => {
        presenter?.present('gpu');
        updateOverlay({ cursor: { x: seg.to.x, y: seg.to.y, size: 20 }, toolTag: 'ERASER' });
        const strokeT = (idx + 1) / Math.max(1, erSegs.length);
        progress(logicalStep, TOTAL_STEPS, 'ERASER', 'WARMING GPU ERASER STROKE...', erBase + 0.65 + strokeT * 0.35);
      }
    );
    endEraserStroke(scratchEngine);
    if (!okEraser) return false;
    if (scratchChunk.strokeCtx) {
      scratchChunk.strokeCtx.clearRect(0, 0, SCRATCH_SIZE, SCRATCH_SIZE);
      scratchChunk.gpuStrokeActive = false;
      scratchChunk.gpuStrokeDirty = false;
    }
    syncGpuToCanvasIfNeeded();
    presenter?.present('auto');

    // ------------------------------------------------------------------
    // LIQUIFY — Circular Warp Swirl
    // ------------------------------------------------------------------
    logicalStep = isFastMode ? 5 : 8;
    const lqBase = isFastMode ? 4.0 : 7.0;
    progress(logicalStep, TOTAL_STEPS, 'LIQUIFY', 'COMPILING LIQUIFY DISPLACEMENT SHADERS...', lqBase);
    await nextAnimationFrame();
    if (isAborted()) return false;

    scratchEngine.brush.type = TOOLS.LIQUIFY;
    scratchEngine.brush.size = 92;
    scratchEngine.brush.flow = 0.72;
    scratchEngine.brush.falloff = 0.45;
    scratchEngine.brush.liquifyQuality = 2;
    scratchEngine.currentStrokeDirtyChunks.clear();

    await warmLiquifySolverAsync(
      realEngine,
      makeStepCompileOpts(logicalStep, 'LIQUIFY', 'COMPILING LIQUIFY DISPLACEMENT SHADERS...', lqBase, lqBase + 0.65)
    );
    if (isAborted()) return false;
    if (wasmCore && wasmCore.ready && typeof wasmCore.liquifyPrewarm === 'function') {
      try { wasmCore.liquifyPrewarm(); } catch (_) {}
    }
    progress(logicalStep, TOTAL_STEPS, 'LIQUIFY', 'WARMING LIQUIFY DISPLACEMENT FIELD & WASM...', lqBase + 0.65);

    startLiquifyStroke(scratchEngine, liquifyCircle[0]);
    const lqSegs = [];
    for (let i = 1; i < liquifyCircle.length; i++) {
      lqSegs.push({ from: liquifyCircle[i - 1], to: liquifyCircle[i] });
    }
    const okLiquify = await animateBatches(
      lqSegs,
      3,
      (seg) => {
        paintLiquifyStroke(scratchEngine, seg.from, seg.to, 92, 0.9);
      },
      (seg, idx) => {
        presenter?.present('gpu');
        updateOverlay({ cursor: { x: seg.to.x, y: seg.to.y, size: 92 }, toolTag: 'LIQUIFY' });
        const strokeT = (idx + 1) / Math.max(1, lqSegs.length);
        progress(logicalStep, TOTAL_STEPS, 'LIQUIFY', 'WARMING LIQUIFY DISPLACEMENT FIELD & WASM...', lqBase + 0.65 + strokeT * 0.35);
      }
    );
    endLiquifyStroke(scratchEngine);
    flushLiquifyGpuCommits(scratchEngine);
    invalidateLiquifySession(realEngine);
    if (!okLiquify) return false;
    syncGpuToCanvasIfNeeded();
    presenter?.present('auto');

    // ------------------------------------------------------------------
    // LASSO SELECTION — Tracing Selection Mask + Active Tip Warmup
    // ------------------------------------------------------------------
    logicalStep = isFastMode ? 6 : 9;
    const lsBase = isFastMode ? 5.0 : 8.0;
    progress(logicalStep, TOTAL_STEPS, 'LASSO', 'WARMING SELECTION MASK & BRUSH TIP CACHES...', lsBase + 0.15);
    await nextAnimationFrame();
    if (isAborted()) return false;

    scratchEngine.brush.type = TOOLS.LASSO;
    if (visualMode) {
      for (let k = 2; k <= lassoPoly.length; k++) {
        const subPoly = lassoPoly.slice(0, k);
        const lastPt = subPoly[subPoly.length - 1];
        updateOverlay({
          cursor: { x: lastPt.x, y: lastPt.y, size: 14 },
          toolTag: 'LASSO',
          lassoPoints: subPoly,
          lassoClosed: false,
          antOffset: k * 3
        });
        progress(logicalStep, TOTAL_STEPS, 'LASSO', 'WARMING SELECTION MASK & BRUSH TIP CACHES...', lsBase + 0.15 + (k / lassoPoly.length) * 0.45);
        await nextAnimationFrame();
        if (isAborted()) return false;
      }
    }

    const norm = normalizeSelectionPath(lassoPoly);
    if (lassoMaskCtx && norm) {
      drawSelectionMask(lassoMaskCtx, norm, 0, 0);
      lassoMaskCtx.getImageData(24, 24, 32, 32);
    }

    if (!isAborted() && realEngine.brush?.tip) {
      const bSize = Math.round(realEngine.brush.size || 20);
      const cacheSize = realEngine._getCacheSize(bSize);
      realEngine._updateTipCache(cacheSize, realEngine.brush.airbrush || 0, realEngine.brush.color || '#000000');
    }

    if (visualMode) {
      for (let t = 0; t < 4; t++) {
        updateOverlay({
          cursor: null,
          toolTag: 'MASKED',
          lassoPoints: lassoPoly,
          lassoClosed: true,
          antOffset: t * 4
        });
        progress(logicalStep, TOTAL_STEPS, 'LASSO', 'FINALIZING SELECTION MASK & ACTIVE BRUSH...', lsBase + 0.60 + ((t + 1) / 4) * 0.30);
        await nextAnimationFrame();
        if (isAborted()) return false;
      }
    }

    // ------------------------------------------------------------------
    // SYNCHRONIZED DELETE
    // ------------------------------------------------------------------
    stageSketch.setInteractivePaint(false);
    logicalStep = TOTAL_STEPS;
    const delLabel = isFastMode ? 'TOOLS 1-6 READY // CLEARING MASK' : 'ALL TOOLS PREWARMED // CLEARING MASK';
    progress(logicalStep, TOTAL_STEPS, 'DELETE', delLabel, TOTAL_STEPS - 0.25);

    if (scratchChunk.ctxs?.[1] && lassoMaskCanvas) {
      const ctx = scratchChunk.ctxs[1];
      ctx.save();
      ctx.globalCompositeOperation = 'destination-out';
      ctx.drawImage(lassoMaskCanvas, 0, 0);
      ctx.restore();
      if (scratchChunk.gpuDirty) scratchChunk.gpuDirty[1] = true;
    }
    if (scratchChunk.strokeCtx) {
      scratchChunk.strokeCtx.clearRect(0, 0, SCRATCH_SIZE, SCRATCH_SIZE);
      scratchChunk.gpuStrokeActive = false;
      scratchChunk.gpuStrokeDirty = false;
    }

    if (visualMode) {
      presenter?.present('auto');
      updateOverlay({
        cursor: null,
        toolTag: 'DELETE',
        lassoPoints: lassoPoly,
        lassoClosed: true,
        deleteFlash: 0.9
      });
      progress(logicalStep, TOTAL_STEPS, 'DELETE', delLabel, TOTAL_STEPS - 0.12);
      await waitMs(110);
      if (!isAborted()) {
        updateOverlay({
          cursor: null,
          toolTag: '',
          lassoPoints: null,
          deleteFlash: 0
        });
        progress(logicalStep, TOTAL_STEPS, 'DELETE', isFastMode ? 'FAST WORKSPACE READY' : 'ALL TOOLS PREWARMED // FINALIZING WORKSPACE', TOTAL_STEPS - 0.04);
        await waitMs(90);
      }
    }

    if (bgWave.wavePromise) {
      await bgWave.wavePromise.catch(() => {});
    }
    void mapPct;
    completed = true;
    return true;
  } catch (err) {
    console.warn('Phantom tools prewarm aborted:', err);
    return false;
  } finally {
    stageSketch.destroy();
    presenter?.destroy();

    Object.assign(fluidSettings, snapFluid);
    Object.assign(oilSettings, snapOil);
    Object.assign(airSettings, snapAir);
    Object.assign(sumiSettings, snapSumi);
    Object.assign(drySettings, snapDry);
    try {
      if (realEngine.gpuRenderer?.sumiSolver && prevSumiSolverQuality !== undefined && realEngine.gpuRenderer.sumiSolver.solverQuality !== prevSumiSolverQuality) {
        realEngine.gpuRenderer.sumiSolver.setSolverQuality?.(prevSumiSolverQuality, realEngine, false);
      }
      syncSumiTip(realEngine);
      reDipSumi(realEngine);
      syncDryTip(realEngine);
      sharpenDryTool(realEngine);
    } catch (_) {}

    bristleTip.width = 0;
    bristleTip.height = 0;
    roundTip.width = 0;
    roundTip.height = 0;
    lassoMaskCanvas.width = 0;
    lassoMaskCanvas.height = 0;
    cleanupScratchResources(realEngine, scratchEngine, scratchChunk, realEngine.gpuRenderer);
    app._isPrewarming = false;
    try {
      app._warmTipCachesForActiveBrush?.();
      if (!isFastMode && !realEngine.isDrawing && !app._isSwitchingProject && app._warmToolSolverAsync) {
        app._warmToolSolverAsync(app.activeTool || TOOLS.BRUSH);
      }
    } catch (_) {}
    app.perfMonitor?.setPrewarmSuppression(false);
    if (completed) {
      app.perfMonitor?.resetTiming();
    }
    realEngine.gpuRenderer?.requestRender();
  }
}

/**
 * Compiles & warms a single heavy tool batch on demand (when clicked after Load Fast),
 * driving step-by-step shader progress + live preview stroke on the loading overlay.
 */
export async function runSingleToolPrewarm(app, tool, {
  onProgress,
  onStageTick,
  shouldAbort,
  previewCanvas = null,
  overlayCanvas = null
} = {}) {
  const realEngine = app?.engine;
  if (!realEngine || app._isPrewarming || !tool) return false;

  const visualMode = !!(previewCanvas && overlayCanvas);
  const isAborted = () => !!(
    shouldAbort?.() ||
    realEngine.isDrawing ||
    app._isSwitchingProject ||
    realEngine.gpuRenderer?._contextLost
  );
  if (isAborted()) return false;

  const snapFluid = { ...fluidSettings };
  const snapOil = { ...oilSettings };
  const snapAir = { ...airSettings };
  const snapSumi = { ...sumiSettings };
  const snapDry = { ...drySettings };
  const prevSumiSolverQuality = realEngine.gpuRenderer?.sumiSolver?.solverQuality ?? snapSumi.solverQuality;

  const scratchChunk = createDetachedChunk(!!realEngine.gpuRenderer?.supported);
  const gpuProxy = createIsolatedGpuProxy(realEngine.gpuRenderer);
  const scratchEngine = createScratchEngine(realEngine, app, scratchChunk, gpuProxy);
  const bristleTip = createPrewarmBristleTip();
  const roundTip = createPrewarmRoundTip();
  const presenter = visualMode
    ? createPreviewPresenter(previewCanvas, overlayCanvas, scratchChunk, realEngine.gpuRenderer)
    : null;
  if (visualMode) {
    presenter?.previewCtx?.clearRect(0, 0, VIEW_W, VIEW_H);
    presenter?.overlayCtx?.clearRect(0, 0, VIEW_W, VIEW_H);
  }
  const stageSketch = attachStageUserSketch({
    previewCanvas,
    scratchChunk,
    realEngine,
    presenter,
    visualMode
  });
  const updateOverlay = stageSketch.updateOverlay;

  const totalSteps = (tool === TOOLS.FLUID) ? 4 : 3;
  const emit = (step, label, detail, pctFrac) => {
    if (typeof onProgress === 'function') {
      onProgress(step, totalSteps, label, detail, pctFrac);
    }
  };
  const makeOpts = (step, label, detail, startFrac, endFrac) => {
    const span = Math.max(0.0001, endFrac - startFrac);
    const shaderEnd = startFrac + span * 0.80;
    let localMax = startFrac;
    return {
      concurrency: 2,
      yieldMs: 12,
      preferRaf: true,
      splitCompile: false,
      frameBudgetMs: 12,
      onStageTick,
      shouldAbort: isAborted,
      onProgress: (done, total, shaderName) => {
        const t = Math.max(0, Math.min(1, done / Math.max(1, total)));
        const frac = startFrac + (shaderEnd - startFrac) * t;
        if (frac > localMax) localMax = frac;
        const tag = shaderName ? ` (${String(shaderName).replace(/^prog/, '').toUpperCase()})` : '';
        emit(step, label, `${detail}${tag}`, localMax);
      },
      onPipelineProgress: (pipeDone, pipeTotal) => {
        const t = Math.max(0, Math.min(1, pipeDone / Math.max(1, pipeTotal)));
        const frac = shaderEnd + (endFrac - shaderEnd) * t;
        if (frac > localMax) localMax = frac;
        emit(step, label, `WARMING ${label} GPU PIPELINES (${pipeDone}/${pipeTotal})...`, localMax);
      }
    };
  };

  async function animateBatch(items, batchSize, onItem, onFrame) {
    if (!visualMode) {
      for (let i = 0; i < items.length; i++) onItem(items[i], i);
      return !isAborted();
    }
    for (let i = 0; i < items.length; i++) {
      onItem(items[i], i);
      if (((i + 1) % batchSize === 0) || i === items.length - 1) {
        onFrame?.(items[i], i);
        await nextAnimationFrame();
        if (isAborted()) return false;
      }
    }
    return true;
  }

  app._isPrewarming = true;
  app.perfMonitor?.setPrewarmSuppression(true);

  let completed = false;
  try {
    if (tool === TOOLS.FLUID) {
      const snake = generateVerticalSnakePoints(visualMode ? 30 : 4, {
        centerX: 256, y0: 28, y1: 228, amp: 120, cycles: 1.5, phase: -0.35, sizeBase: 40, sizeVar: 8
      });
      scratchEngine.brush.type = TOOLS.FLUID;
      scratchEngine.brush.tip = bristleTip;
      scratchEngine.brush.color = '#ea580c';
      scratchEngine.brush.size = 40;
      scratchEngine.brush.opacity = 1.0;
      scratchEngine.brush.flow = 1.0;
      scratchEngine.brush.paintHeight = 0.85;
      scratchEngine.brush.oiliness = 0.85;
      Object.assign(fluidSettings, {
        flow: 100, vortex: 16, turb: 12, retention: 88, pickup: 38, depth: 85,
        gloss: 100, fluidity: 70, bristles: 28, shading: true, followStroke: true,
        tipAngle: 0, bristleContrast: 92, bleed: 28, tipHardness: 72, pressureFlow: 30, heightShield: 65
      });

      emit(1, 'FLUID PAINT', 'STEP 1/4: COMPILING FLUID IMPASTO SHADERS...', 0.05);
      await warmFluidSolverAsync(realEngine, makeOpts(1, 'FLUID PAINT', 'COMPILING FLUID IMPASTO SHADERS...', 0.05, 1.0));
      if (isAborted()) return false;

      emit(2, 'OIL & SPONGE', 'STEP 2/4: COMPILING OIL IMPASTO & SPONGE SHADERS...', 1.0);
      await warmOilSolverAsync(realEngine, makeOpts(2, 'OIL & SPONGE', 'COMPILING OIL IMPASTO & SPONGE SHADERS...', 1.0, 2.0));
      if (isAborted()) return false;

      emit(3, 'FLUID PAINT', 'STEP 3/4: WARMING FLUID IMPASTO STROKE...', 2.0);
      oilSettings.mode = 'fluid';
      startFluidPaintStroke(scratchEngine, { x: snake[0].x, y: snake[0].y, size: 40, opacity: 1.0, color: '#ea580c', pressure: 0.95 });
      const segs = [];
      for (let i = 1; i < snake.length; i++) segs.push({ from: snake[i - 1], to: snake[i] });
      const okF = await animateBatch(segs, 3, (seg) => {
        paintFluidOnChunks(scratchEngine, seg.from, seg.to, seg.to.size, 1.0, '#ea580c', 0.95, performance.now(), seg.to.vFactor);
      }, (seg, idx) => {
        presenter?.present('gpu');
        updateOverlay({
          cursor: {
            x: (seg.from.x + seg.to.x) * 0.5,
            y: (seg.from.y + seg.to.y) * 0.5,
            size: (seg.from.size + seg.to.size) * 0.5
          },
          toolTag: 'FLUID'
        });
        emit(3, 'FLUID PAINT', 'STEP 3/4: WARMING FLUID IMPASTO STROKE...', 2.0 + ((idx + 1) / segs.length));
      });
      endFluidPaintStroke(scratchEngine);
      presenter?.present('gpu');
      if (!okF) return false;

      emit(4, 'OIL & SPONGE', 'STEP 4/4: WARMING OIL / SPONGE PIPELINES...', 3.0);
      oilSettings.mode = 'blender';
      scratchEngine.brush.tip = roundTip;
      scratchEngine.brush.size = 34;
      const mid = Math.max(1, Math.floor(snake.length * 0.4));
      const spPts = snake.slice(mid, Math.min(snake.length, mid + 5));
      if (spPts.length >= 2) {
        startOilPaintStroke(scratchEngine, { x: spPts[0].x, y: spPts[0].y, size: 34, opacity: 0.85, color: '#ea580c', pressure: 0.85 });
        for (let i = 1; i < spPts.length; i++) {
          paintOilOnChunks(scratchEngine, spPts[i - 1], spPts[i], 34, 0.85, '#ea580c', 0.85, performance.now(), spPts[i].vFactor);
        }
        endOilPaintStroke(scratchEngine);
        clearOilPassiveArchive(scratchEngine, null);
      }
      emit(4, 'FLUID READY', 'FLUID, OIL, SPATULA, SPONGE & SCRAPER READY', 4.0);
      completed = true;
      return true;
    }

    if (tool === TOOLS.AIR) {
      const snake = generateVerticalSnakePoints(visualMode ? 30 : 4, {
        centerX: 256, y0: 36, y1: 220, amp: -120, cycles: 1.5, phase: 0.4, sizeBase: 44, sizeVar: 8
      });
      scratchEngine.brush.type = TOOLS.AIR;
      scratchEngine.brush.tip = realEngine.brush?.tip || null;
      scratchEngine.brush.color = '#0891b2';
      scratchEngine.brush.size = 44;
      scratchEngine.brush.opacity = 0.72;
      scratchEngine.brush.flow = 0.78;
      Object.assign(airSettings, {
        wetness: 98, streamFlow: 100, bloom: 80, edge: 70, granulation: 55,
        tipPour: 92, followStroke: false, tipAngle: 0, tipHardness: 45, pressureFlow: 30,
        useHeightmap: false, heightSource: 'surface', backrunEnabled: false, backrun: 0,
        gravityDripEnabled: false, gravityDrip: 0, waterTension: 55
      });

      emit(1, 'WATERCOLOR', 'STEP 1/3: COMPILING NAVIER-STOKES WATERCOLOR SHADERS...', 0.05);
      await warmAirSolverAsync(realEngine, makeOpts(1, 'WATERCOLOR', 'COMPILING WATERCOLOR SOLVER...', 0.05, 1.8));
      if (isAborted()) return false;

      emit(2, 'WATERCOLOR', 'STEP 2/3: WARMING ADVECTION & WET PIGMENT STROKE...', 1.8);
      scratchEngine.strokePoints = snake.map((pt) => ({
        x: pt.x, y: pt.y, size: pt.size, opacity: 0.72,
        color: scratchEngine._shiftColor('#0891b2', pt.vFactor * 20, -pt.vFactor * 0.1),
        pressure: 0.9, vFactor: pt.vFactor
      }));
      startAirPaintStroke(scratchEngine);
      const idxs = [];
      for (let j = 1; j < scratchEngine.strokePoints.length; j++) idxs.push(j);
      const okA = await animateBatch(idxs, 3, (j) => {
        paintAirIncrementally(scratchEngine, j);
      }, (j, idx) => {
        const prevPt = scratchEngine.strokePoints[j - 1];
        const pt = scratchEngine.strokePoints[j];
        presenter?.present('gpu');
        updateOverlay({
          cursor: {
            x: (prevPt.x + pt.x) * 0.5,
            y: (prevPt.y + pt.y) * 0.5,
            size: (prevPt.size + pt.size) * 0.5
          },
          toolTag: 'WATER'
        });
        emit(2, 'WATERCOLOR', 'STEP 2/3: WARMING ADVECTION STROKE...', 1.8 + ((idx + 1) / idxs.length) * 0.9);
      });
      endAirPaintStroke(scratchEngine);
      presenter?.present('gpu');
      if (!okA) return false;

      emit(3, 'WATERCOLOR', 'WATERCOLOR SOLVER READY', 3.0);
      completed = true;
      return true;
    }

    if (tool === TOOLS.SUMI) {
      const snake = generateVerticalSnakePoints(visualMode ? 32 : 4, {
        centerX: 256, y0: 32, y1: 224, amp: 118, cycles: 1.75, phase: -0.6, harmonicAmp: 8, harmonicMult: 2.0, sizeBase: 34, sizeVar: 10, pressureWave: true
      });
      scratchEngine.brush.type = TOOLS.SUMI;
      scratchEngine.brush.tip = realEngine.brush?.tip || null;
      scratchEngine.brush.color = '#111111';
      scratchEngine.brush.size = 34;
      scratchEngine.brush.opacity = 1.0;
      scratchEngine.brush.flow = 1.0;
      scratchEngine.brush.speedWater = -35;
      Object.assign(sumiSettings, {
        mode: 'draw', ink: 92, water: 76, bleed: 72, bristles: 24, stiffness: 58,
        splitDry: 54, depleteSpan: 550, glue: 40, warmth: 12, evaporation: 24,
        capillarity: 75, backrun: 80, turbulence: 8, sootSnag: 55, depleteEnabled: true,
        splitEnabled: true, tiltEnabled: false, autoReDip: true, followStroke: false,
        tipAngle: 0, pressureFlow: 35, pressureGate: 20, maxWater: 110, useHeightmap: false
      });

      emit(1, 'SUMI-E INK', 'STEP 1/3: COMPILING SUMI-E INK & CAPILLARY SHADERS...', 0.05);
      await warmSumiSolverAsync(realEngine, makeOpts(1, 'SUMI-E INK', 'COMPILING SUMI-E INK PHYSICS...', 0.05, 1.8));
      if (isAborted()) return false;

      emit(2, 'SUMI-E INK', 'STEP 2/3: WARMING INK BRISTLE STROKE...', 1.8);
      const p0 = { x: snake[0].x, y: snake[0].y, size: snake[0].size, opacity: 1.0, color: '#111111', pressure: snake[0].pressure };
      scratchEngine.strokePoints = [p0];
      startSumiPaintStroke(scratchEngine, p0);
      const tail = snake.slice(1);
      const sumiSolverSingle = scratchEngine.gpuRenderer?.sumiSolver;
      const okS = await animateBatch(tail, 4, (pt) => {
        scratchEngine.strokePoints.push({ ...pt, color: '#111111', opacity: 1.0 });
        paintSumiMove(scratchEngine, pt, pt.size, 1.0, '#111111', pt.pressure, null, pt.vFactor);
      }, (pt, idx) => {
        sumiSolverSingle?.syncTilesToCanvas2D?.(scratchEngine, undefined, null, false);
        presenter?.present('auto');
        const prevRaw = snake[idx] || pt;
        updateOverlay({
          cursor: {
            x: (prevRaw.x + pt.x) * 0.5,
            y: (prevRaw.y + pt.y) * 0.5,
            size: (prevRaw.size + pt.size) * 0.5
          },
          toolTag: 'SUMI-E'
        });
        emit(2, 'SUMI-E INK', 'STEP 2/3: WARMING INK BRISTLE STROKE...', 1.8 + ((idx + 1) / tail.length) * 0.9);
      });
      if (!okS) return false;
      endSumiPaintStroke(scratchEngine);
      sumiSolverSingle?.syncTilesToCanvas2D?.(scratchEngine, undefined, null, false);
      presenter?.present('auto');
      stopSumiSimulation(scratchEngine);

      emit(3, 'SUMI-E INK', 'SUMI-E INK SOLVER READY', 3.0);
      completed = true;
      return true;
    }

    if (tool === TOOLS.DRY) {
      const snake = generateVerticalSnakePoints(visualMode ? 30 : 4, {
        centerX: 256, y0: 36, y1: 220, amp: 116, cycles: 1.5, phase: 0.25, sizeBase: 36, sizeVar: 8, pressureWave: true
      });
      scratchEngine.brush.type = TOOLS.DRY;
      scratchEngine.brush.tip = bristleTip;
      scratchEngine.brush.color = '#1e293b';
      scratchEngine.brush.size = 36;
      scratchEngine.brush.opacity = 1.0;
      scratchEngine.brush.flow = 1.0;
      drySettings.enabled = true;
      drySettings.subTool = 'draw';

      emit(1, 'DRY MEDIA', 'STEP 1/3: COMPILING CHARCOAL & GRAPHITE SHADERS...', 0.05);
      await warmDryBrushSolverAsync(realEngine, makeOpts(1, 'DRY MEDIA', 'COMPILING DRY MEDIA SHADERS...', 0.05, 1.8));
      if (isAborted()) return false;

      emit(2, 'DRY MEDIA', 'STEP 2/3: WARMING DRY PIGMENT STROKE...', 1.8);
      startDryBrushStroke(scratchEngine, { x: snake[0].x, y: snake[0].y, size: 36, pressure: snake[0].pressure, color: '#1e293b' });
      const tail = snake.slice(1);
      const okD = await animateBatch(tail, 3, (pt) => {
        paintDryBrushMove(scratchEngine, pt, pt.size, 1.0, '#1e293b', pt.pressure, null);
      }, (pt, idx) => {
        presenter?.present('gpu');
        const prevRaw = snake[idx] || pt;
        updateOverlay({
          cursor: {
            x: (prevRaw.x + pt.x) * 0.5,
            y: (prevRaw.y + pt.y) * 0.5,
            size: (prevRaw.size + pt.size) * 0.5
          },
          toolTag: 'DRY'
        });
        emit(2, 'DRY MEDIA', 'STEP 2/3: WARMING DRY PIGMENT STROKE...', 1.8 + ((idx + 1) / tail.length) * 0.9);
      });
      endDryBrushStroke(scratchEngine);
      presenter?.present('gpu');
      if (!okD) return false;

      emit(3, 'DRY MEDIA', 'DRY MEDIA SOLVER READY', 3.0);
      completed = true;
      return true;
    }

    return true;
  } catch (err) {
    console.warn('Single-tool prewarm aborted:', err);
    return false;
  } finally {
    stageSketch.destroy();
    presenter?.destroy();
    Object.assign(fluidSettings, snapFluid);
    Object.assign(oilSettings, snapOil);
    Object.assign(airSettings, snapAir);
    Object.assign(sumiSettings, snapSumi);
    Object.assign(drySettings, snapDry);
    try {
      if (realEngine.gpuRenderer?.sumiSolver && prevSumiSolverQuality !== undefined && realEngine.gpuRenderer.sumiSolver.solverQuality !== prevSumiSolverQuality) {
        realEngine.gpuRenderer.sumiSolver.setSolverQuality?.(prevSumiSolverQuality, realEngine, false);
      }
      syncSumiTip(realEngine);
      reDipSumi(realEngine);
      syncDryTip(realEngine);
      sharpenDryTool(realEngine);
    } catch (_) {}

    bristleTip.width = 0;
    bristleTip.height = 0;
    roundTip.width = 0;
    roundTip.height = 0;
    cleanupScratchResources(realEngine, scratchEngine, scratchChunk, realEngine.gpuRenderer);
    app._isPrewarming = false;
    app.perfMonitor?.setPrewarmSuppression(false);
    if (completed) app.perfMonitor?.resetTiming();
    realEngine.gpuRenderer?.requestRender();
  }
}
