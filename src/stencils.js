import { captureLayerSnapshot } from './engine/backupPool.js';
import { LAYERS_COUNT } from './constants.js';
import {
  applySelectionMaskToCtx,
  bakeFloatingSelectionToCanvas,
  bumpSelectionVersion,
  cloneSelectionPath,
  getCachedSelectionBounds,
  getMoveCursor,
  getRotateCursor,
  syncSelectionPanelUI
} from './tools/selection.js';

const MAX_STENCIL_DIM = 1536;

function _canvasToPngBlob(canvas) {
  return new Promise((resolve) => {
    if (!canvas || typeof canvas.toBlob !== 'function') {
      resolve(null);
      return;
    }
    canvas.toBlob((blob) => resolve(blob || null), 'image/png');
  });
}

function _trimRgbaCanvas(srcCanvas) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const ctx = srcCanvas.getContext('2d', { willReadFrequently: true });
  const data = ctx.getImageData(0, 0, w, h).data;
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < h; y++) {
    const off = y * w * 4;
    for (let x = 0; x < w; x++) {
      if (data[off + x * 4 + 3] > 2) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) {
    return { canvas: srcCanvas, offsetX: 0, offsetY: 0, empty: true };
  }
  const tw = maxX - minX + 1;
  const th = maxY - minY + 1;
  if (minX === 0 && minY === 0 && tw === w && th === h) {
    return { canvas: srcCanvas, offsetX: 0, offsetY: 0, empty: false };
  }
  const out = document.createElement('canvas');
  out.width = tw;
  out.height = th;
  out.getContext('2d').drawImage(srcCanvas, minX, minY, tw, th, 0, 0, tw, th);
  return { canvas: out, offsetX: minX, offsetY: minY, empty: false };
}

function _scaleDownCanvas(srcCanvas, maxDim = MAX_STENCIL_DIM) {
  const w = srcCanvas.width || 1;
  const h = srcCanvas.height || 1;
  if (w <= maxDim && h <= maxDim) return srcCanvas;
  const scale = Math.min(maxDim / w, maxDim / h);
  const out = document.createElement('canvas');
  out.width = Math.max(1, Math.round(w * scale));
  out.height = Math.max(1, Math.round(h * scale));
  const ctx = out.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(srcCanvas, 0, 0, out.width, out.height);
  return out;
}

function _detectHasTransparentHoles(canvas) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  let transparentCount = 0;
  let opaqueCount = 0;
  const step = Math.max(1, Math.floor((canvas.width * canvas.height) / 16000));
  for (let p = 0; p < canvas.width * canvas.height; p += step) {
    const a = data[p * 4 + 3];
    if (a < 235) transparentCount++;
    if (a >= 16) opaqueCount++;
  }
  return transparentCount > 4 && opaqueCount > 4;
}

function _parseHexRgb(hex) {
  const clean = (hex || '#0066ff').replace('#', '');
  const full = clean.length === 3
    ? clean[0] + clean[0] + clean[1] + clean[1] + clean[2] + clean[2]
    : clean.padEnd(6, '0');
  const num = parseInt(full, 16) || 0;
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

export class StencilManager {
  constructor(app, engine, storage = null) {
    this.app = app;
    this.engine = engine;
    this.storage = storage || app?.storage || null;

    this.stencils = [];
    this.state = {
      activeId: null,
      overlayVisible: false,
      maskEnabled: true,
      maskMode: 'alpha', // 'alpha' | 'greyscale'
      maskSource: 'auto', // 'auto' | 'alpha' | 'luma'
      invert: false,
      shieldPad: 64,
      outsideMode: 'blocked', // 'blocked' | 'open'
      overlayOpacity: 0.50,
      x: 0,
      y: 0,
      scale: 1.0,
      rotation: 0,
      mirrorX: false,
      mirrorY: false
    };

    this.pickingColor = false;
    this.pickColorHex = '#1c5ed6';
    this.pickTolerance = 26;

    this._maskCanvas = null;
    this._maskVersion = 1;
    this._maskDirty = true;
    this._maskGpuTex = null;
    this._maskGpuVer = -1;
    this._artGpuTex = null;
    this._artGpuId = null;

    this._overlayRoot = null;
    this._cardFrameEl = null;
    this._artFrameEl = null;
    this._topBarEl = null;
    this._maskBtnEl = null;
    this._cornerEls = [];
    this._drag = null;
    this.advancedOpen = false;
    this._hoverZone = null;
    this._hoverCursor = null;
    this._wasOutsideStaticCanvas = false;
    this._maskAutoDisabledOutside = false;

    this._bindGlobalEvents();
    this.ready = this._loadFromStorage();
  }

  async _loadFromStorage() {
    if (!this.storage || typeof this.storage.loadAllStencils !== 'function') return;
    try {
      const rows = await this.storage.loadAllStencils();
      rows.sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0));
      for (let i = 0; i < rows.length; i++) {
        const rec = rows[i];
        if (!rec || !rec.id) continue;
        const canvas = await this._decodeRecordToCanvas(rec);
        if (!canvas) continue;
        this.stencils.push({
          id: rec.id,
          name: rec.name || `Stencil ${this.stencils.length + 1}`,
          width: canvas.width,
          height: canvas.height,
          canvas,
          thumbUrl: canvas.toDataURL('image/png'),
          hasTransparentHoles: _detectHasTransparentHoles(canvas),
          createdAt: rec.createdAt || Date.now()
        });
      }
      if (this.stencils.length > 0 && !this.state.activeId) {
        this.state.activeId = this.stencils[0].id;
      }
      this._maskDirty = true;
      this.syncPanelUI();
    } catch (err) {
      console.warn('Stencil load failed:', err);
    }
  }

  async _decodeRecordToCanvas(rec) {
    try {
      if (rec.blob instanceof Blob) {
        if (typeof createImageBitmap === 'function') {
          const bmp = await createImageBitmap(rec.blob);
          const c = document.createElement('canvas');
          c.width = bmp.width;
          c.height = bmp.height;
          c.getContext('2d').drawImage(bmp, 0, 0);
          if (bmp.close) bmp.close();
          return c;
        }
        const url = URL.createObjectURL(rec.blob);
        try {
          return await this._loadImageUrlToCanvas(url);
        } finally {
          URL.revokeObjectURL(url);
        }
      }
      if (typeof rec.dataUrl === 'string' && rec.dataUrl.startsWith('data:')) {
        return await this._loadImageUrlToCanvas(rec.dataUrl);
      }
    } catch (_) {}
    return null;
  }

  _loadImageUrlToCanvas(url) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const c = document.createElement('canvas');
        c.width = Math.max(1, img.naturalWidth || img.width || 1);
        c.height = Math.max(1, img.naturalHeight || img.height || 1);
        c.getContext('2d').drawImage(img, 0, 0);
        resolve(_scaleDownCanvas(c));
      };
      img.onerror = () => resolve(null);
      img.src = url;
    });
  }

  getActiveStencil() {
    if (!this.state.activeId) return null;
    for (let i = 0; i < this.stencils.length; i++) {
      if (this.stencils[i].id === this.state.activeId) return this.stencils[i];
    }
    return null;
  }

  isMaskActive() {
    return Boolean(this.state.overlayVisible && this.state.maskEnabled && this.getActiveStencil());
  }

  getStateVersion() {
    const active = this.getActiveStencil();
    if (!active || !this.state.overlayVisible) return 'off';
    return `${active.id}|${this._maskVersion}|${this.state.maskEnabled ? 1 : 0}|${this.state.maskMode}|${this.state.maskSource}|${this.state.invert ? 1 : 0}|${this.state.shieldPad}|${this.state.outsideMode}|${this.state.x.toFixed(2)},${this.state.y.toFixed(2)},${this.state.scale.toFixed(4)},${this.state.rotation.toFixed(5)},${this.state.mirrorX ? 1 : 0},${this.state.mirrorY ? 1 : 0}`;
  }

  _markMaskDirty() {
    if (this.engine?.gpuRenderer?.commitQueue?.hasPending?.()) {
      this.engine.gpuRenderer.commitQueue.flush(this.engine);
    }
    this._maskDirty = true;
    this._maskVersion++;
    this.engine?.gpuRenderer?.clearSelectionMaskCache?.();
    this.engine?.gpuRenderer?.invalidateFloatingBgCache?.();
    this.engine?.gpuRenderer?.requestRender?.();
  }

  _viewportCenterWorld() {
    const engine = this.engine;
    if (!engine) return { x: 0, y: 0 };
    const rect = engine.getContainerRect?.();
    if (rect && rect.width && rect.height && typeof engine._screenToWorld === 'function') {
      const wp = engine._screenToWorld(rect.width * 0.5, rect.height * 0.5);
      if (wp && Number.isFinite(wp.wx) && Number.isFinite(wp.wy)) {
        return { x: wp.wx, y: wp.wy };
      }
    }
    return {
      x: (-engine.pan.x) / Math.max(0.01, engine.zoom || 1),
      y: (-engine.pan.y) / Math.max(0.01, engine.zoom || 1)
    };
  }

  _ensureOverlayVisibleFor(stencil, centerPos = null) {
    if (!stencil) return;
    const prevId = this.state.activeId;
    this.state.activeId = stencil.id;
    this.state.overlayVisible = true;
    if (centerPos) {
      this.state.x = centerPos.x;
      this.state.y = centerPos.y;
      this.state.scale = 1.0;
      this.state.rotation = 0;
      this.state.mirrorX = false;
      this.state.mirrorY = false;
    } else if (prevId !== stencil.id || (!Number.isFinite(this.state.x) && !Number.isFinite(this.state.y))) {
      const vc = this._viewportCenterWorld();
      this.state.x = vc.x;
      this.state.y = vc.y;
      const viewFit = this.engine?.getContainerRect?.();
      if (viewFit && stencil.width > 0 && stencil.height > 0) {
        const worldMaxW = (viewFit.width * 0.55) / Math.max(0.05, this.engine.zoom || 1);
        const worldMaxH = (viewFit.height * 0.55) / Math.max(0.05, this.engine.zoom || 1);
        const fitScale = Math.min(1.0, worldMaxW / stencil.width, worldMaxH / stencil.height);
        this.state.scale = Math.max(0.1, fitScale);
      } else {
        this.state.scale = 1.0;
      }
      this.state.rotation = 0;
      this.state.mirrorX = false;
      this.state.mirrorY = false;
    }
    this._artGpuId = null;
    this._syncOutsideStaticCanvasMask(true);
    this._markMaskDirty();
    this.updateOverlayUI();
    this.syncPanelUI();
  }

  toggleOverlay(forceState = null) {
    let active = this.getActiveStencil();
    if (!active && this.stencils.length > 0) {
      active = this.stencils[0];
      this.state.activeId = active.id;
    }
    if (!active) {
      this.app?._status?.('SELECT OR SAVE A STENCIL FIRST');
      return;
    }
    const next = forceState !== null ? !!forceState : !this.state.overlayVisible;
    if (next) {
      this._ensureOverlayVisibleFor(active);
      this.app?._status?.(`STENCIL ON: ${active.name}`);
    } else {
      this.state.overlayVisible = false;
      this.pickingColor = false;
      this._wasOutsideStaticCanvas = false;
      this._maskAutoDisabledOutside = false;
      this.clearHoverUI();
      this._markMaskDirty();
      this.updateOverlayUI();
      this.syncPanelUI();
      this.app?._status?.('STENCIL OFF');
    }
  }

  selectStencil(id, autoToggleOn = true) {
    const found = this.stencils.find((s) => s.id === id);
    if (!found) return;
    if (autoToggleOn) {
      if (this.state.activeId === id && this.state.overlayVisible) {
        this.toggleOverlay(false);
        return;
      }
      const vc = this._viewportCenterWorld();
      this._ensureOverlayVisibleFor(found, { x: vc.x, y: vc.y });
      const rect = this.engine?.getContainerRect?.();
      if (rect && found.width > 0 && found.height > 0) {
        const z = Math.max(0.05, this.engine.zoom || 1);
        const maxW = (rect.width * 0.55) / z;
        const maxH = (rect.height * 0.55) / z;
        this.state.scale = Math.min(1.0, Math.max(0.15, Math.min(maxW / found.width, maxH / found.height)));
      }
      this._syncOutsideStaticCanvasMask(true);
      this.updateOverlayUI();
      this.syncPanelUI();
      this._markMaskDirty();
      this.app?._status?.(`STENCIL ACTIVE: ${found.name}`);
    } else {
      this.state.activeId = id;
      this._artGpuId = null;
      this._markMaskDirty();
      this.syncPanelUI();
      this.updateOverlayUI();
    }
  }

  async addStencilFromCanvas(rawCanvas, name = 'Stencil', centerPos = null) {
    if (!rawCanvas || !rawCanvas.width || !rawCanvas.height) return null;
    const trimmed = _trimRgbaCanvas(rawCanvas);
    if (trimmed.empty) {
      this.app?._status?.('EMPTY AREA — NOTHING TO SAVE');
      return null;
    }
    const scaled = _scaleDownCanvas(trimmed.canvas, MAX_STENCIL_DIM);
    const id = `stn_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    const createdAt = Date.now();
    const stencil = {
      id,
      name: name || `Stencil ${this.stencils.length + 1}`,
      width: scaled.width,
      height: scaled.height,
      canvas: scaled,
      thumbUrl: scaled.toDataURL('image/png'),
      hasTransparentHoles: _detectHasTransparentHoles(scaled),
      createdAt
    };

    this.stencils.push(stencil);
    if (centerPos) {
      // Adjust centerPos if trimmed changed center
      const dx = (trimmed.offsetX + trimmed.canvas.width * 0.5) - rawCanvas.width * 0.5;
      const dy = (trimmed.offsetY + trimmed.canvas.height * 0.5) - rawCanvas.height * 0.5;
      this._ensureOverlayVisibleFor(stencil, { x: centerPos.x + dx, y: centerPos.y + dy });
    } else {
      this._ensureOverlayVisibleFor(stencil);
    }

    const blob = await _canvasToPngBlob(scaled);
    if (this.storage && typeof this.storage.saveStencil === 'function') {
      await this.storage.saveStencil(id, {
        name: stencil.name,
        width: stencil.width,
        height: stencil.height,
        blob,
        dataUrl: blob ? null : stencil.thumbUrl,
        createdAt
      }, true).catch((err) => console.warn('Save stencil failed:', err));
    }

    this.syncPanelUI();
    this.app?._status?.(`STENCIL SAVED: ${stencil.name}`);
    return stencil;
  }

  async saveFromActiveTransform() {
    const engine = this.engine;
    if (!engine) return null;
    if (engine.floatingSelection) {
      const sel = engine.floatingSelection;
      const baked = bakeFloatingSelectionToCanvas(engine, sel);
      if (!baked || !baked.canvas) return null;
      const cx = baked.worldX + baked.worldW * 0.5;
      const cy = baked.worldY + baked.worldH * 0.5;
      const res = await this.addStencilFromCanvas(baked.canvas, `Stencil ${this.stencils.length + 1}`, { x: cx, y: cy });
      if (baked.canvas && res && res.canvas !== baked.canvas) {
        baked.canvas.width = 1;
        baked.canvas.height = 1;
      }
      if (res) {
        engine.clearSelection();
        syncSelectionPanelUI();
      }
      return res;
    }

    if (engine.activeSelectionPath) {
      const prevSelPath = cloneSelectionPath(engine.activeSelectionPath);
      const res = await this.saveFromActiveSelection();
      if (res) {
        if (prevSelPath) {
          engine._pushHistory({ type: 'selection', path: prevSelPath });
        }
        engine.clearSelection();
        syncSelectionPanelUI();
      }
      return res;
    }

    if (engine.selectedRefIndex >= 0 && engine.referenceImages[engine.selectedRefIndex]) {
      const ref = engine.referenceImages[engine.selectedRefIndex];
      if (ref.img && ref.img.complete && ref.img.width > 0) {
        const c = document.createElement('canvas');
        c.width = ref.img.width;
        c.height = ref.img.height;
        c.getContext('2d').drawImage(ref.img, 0, 0);
        return await this.addStencilFromCanvas(c, ref.name || `Stencil ${this.stencils.length + 1}`, { x: ref.x, y: ref.y });
      }
    }

    this.app?._status?.('ACTIVATE TRANSFORM OR SELECTION FIRST');
    return null;
  }

  async saveFromActiveSelection() {
    const engine = this.engine;
    if (!engine || !engine.activeSelectionPath) return null;
    if (engine.flushPendingGpuCommits) engine.flushPendingGpuCommits();
    const bounds = getCachedSelectionBounds(engine);
    if (!bounds || bounds.width <= 0 || bounds.height <= 0) return null;

    const minX = Math.floor(bounds.minX);
    const minY = Math.floor(bounds.minY);
    const w = Math.max(1, Math.min(2048, Math.ceil(bounds.maxX) - minX));
    const h = Math.max(1, Math.min(2048, Math.ceil(bounds.maxY) - minY));

    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    const layers = [engine.activeLayer];

    const startCX = engine.isStatic ? 0 : Math.floor(minX / engine.chunkSize);
    const startCY = engine.isStatic ? 0 : Math.floor(minY / engine.chunkSize);
    const endCX = engine.isStatic ? 0 : Math.floor((minX + w - 1) / engine.chunkSize);
    const endCY = engine.isStatic ? 0 : Math.floor((minY + h - 1) / engine.chunkSize);

    for (let li = 0; li < layers.length; li++) {
      const layerIdx = layers[li];
      if (layerIdx <= 0) continue;
      for (let cx = startCX; cx <= endCX; cx++) {
        for (let cy = startCY; cy <= endCY; cy++) {
          const chunk = engine.chunks.get(`${cx},${cy}`);
          if (!chunk || !chunk.canvases[layerIdx]) continue;
          const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
          const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
          const ox = Math.max(minX, lx);
          const oy = Math.max(minY, ly);
          const ox2 = Math.min(minX + w, lx + chunk.width);
          const oy2 = Math.min(minY + h, ly + chunk.height);
          const ow = ox2 - ox;
          const oh = oy2 - oy;
          if (ow <= 0 || oh <= 0) continue;
          const scale = engine.isStatic ? (engine.dpiScale || 1) : 1;
          ctx.drawImage(
            chunk.canvases[layerIdx],
            (ox - lx) * scale,
            (oy - ly) * scale,
            ow * scale,
            oh * scale,
            ox - minX,
            oy - minY,
            ow,
            oh
          );
        }
      }
    }

    applySelectionMaskToCtx(engine, ctx, minX, minY, 0, 0, w, h, 1, 'destination-in');
    return await this.addStencilFromCanvas(c, `Stencil ${this.stencils.length + 1}`, {
      x: minX + w * 0.5,
      y: minY + h * 0.5
    });
  }

  importImageFiles(files) {
    if (!files || files.length === 0) return;
    Array.from(files).forEach((file) => {
      const reader = new FileReader();
      reader.onload = (ev) => {
        const img = new Image();
        img.onload = async () => {
          const c = document.createElement('canvas');
          c.width = img.naturalWidth || img.width;
          c.height = img.naturalHeight || img.height;
          c.getContext('2d').drawImage(img, 0, 0);
          const cleanName = (file.name || 'Stencil').replace(/\.[^.]+$/, '');
          await this.addStencilFromCanvas(c, cleanName, this._viewportCenterWorld());
        };
        img.src = ev.target.result;
      };
      reader.readAsDataURL(file);
    });
  }

  async deleteActiveStencil() {
    const active = this.getActiveStencil();
    if (!active) return;
    const id = active.id;
    this.stencils = this.stencils.filter((s) => s.id !== id);
    if (this.stencils.length > 0) {
      this.state.activeId = this.stencils[0].id;
    } else {
      this.state.activeId = null;
      this.state.overlayVisible = false;
    }
    this._artGpuId = null;
    this._markMaskDirty();
    this.updateOverlayUI();
    this.syncPanelUI();
    if (this.storage && typeof this.storage.deleteStencil === 'function') {
      await this.storage.deleteStencil(id).catch(() => {});
    }
    this.app?._status?.('STENCIL DELETED');
  }

  _resolvedMaskSource(stencil) {
    if (this.state.maskSource === 'alpha' || this.state.maskSource === 'luma') {
      return this.state.maskSource;
    }
    return stencil && stencil.hasTransparentHoles ? 'alpha' : 'luma';
  }

  ensureMaskCanvas() {
    const stencil = this.getActiveStencil();
    if (!stencil || !stencil.canvas) return null;
    if (!this._maskDirty && this._maskCanvas) return this._maskCanvas;

    const src = stencil.canvas;
    const w = src.width;
    const h = src.height;
    if (!this._maskCanvas) this._maskCanvas = document.createElement('canvas');
    if (this._maskCanvas.width !== w || this._maskCanvas.height !== h) {
      this._maskCanvas.width = w;
      this._maskCanvas.height = h;
    }
    const srcCtx = src.getContext('2d', { willReadFrequently: true });
    const dstCtx = this._maskCanvas.getContext('2d', { willReadFrequently: true });
    const srcData = srcCtx.getImageData(0, 0, w, h).data;
    const outImg = dstCtx.createImageData(w, h);
    const out = outImg.data;

    const sourceMode = this._resolvedMaskSource(stencil);
    const isBinaryAlpha = this.state.maskMode !== 'greyscale';
    const inv = !!this.state.invert;

    for (let i = 0; i < srcData.length; i += 4) {
      const r = srcData[i];
      const g = srcData[i + 1];
      const b = srcData[i + 2];
      const a = srcData[i + 3] / 255;
      let hole = sourceMode === 'alpha'
        ? a
        : (1.0 - (0.299 * r + 0.587 * g + 0.114 * b) / 255) * a;
      if (inv) hole = 1.0 - hole;
      if (isBinaryAlpha) {
        hole = hole >= 0.5 ? 1.0 : 0.0;
      } else {
        hole = Math.max(0, Math.min(1, hole));
      }
      out[i] = 255;
      out[i + 1] = 255;
      out[i + 2] = 255;
      out[i + 3] = Math.round(hole * 255);
    }

    dstCtx.putImageData(outImg, 0, 0);
    this._maskData = out;
    this._maskDataW = w;
    this._maskDataH = h;
    this._maskDirty = false;
    return this._maskCanvas;
  }

  sampleMaskAlphaAtWorld(wx, wy) {
    if (!this.isMaskActive()) return 1.0;
    const stencil = this.getActiveStencil();
    this.ensureMaskCanvas();
    const data = this._maskData;
    const w = this._maskDataW || (stencil ? stencil.width : 0);
    const h = this._maskDataH || (stencil ? stencil.height : 0);
    if (!stencil || !data || w <= 0 || h <= 0) return 1.0;

    const sc = this.state.scale || 1;
    const rot = -(this.state.rotation || 0);
    const cos = Math.cos(rot);
    const sin = Math.sin(rot);
    const dx = wx - this.state.x;
    const dy = wy - this.state.y;
    const rx = dx * cos - dy * sin;
    const ry = dx * sin + dy * cos;

    const artHalfW = w * sc * 0.5;
    const artHalfH = h * sc * 0.5;
    if (Math.abs(rx) <= artHalfW && Math.abs(ry) <= artHalfH) {
      const lx = (rx / (sc * (this.state.mirrorX ? -1 : 1))) + w * 0.5;
      const ly = (ry / (sc * (this.state.mirrorY ? -1 : 1))) + h * 0.5;
      const ix = Math.max(0, Math.min(w - 1, Math.floor(lx)));
      const iy = Math.max(0, Math.min(h - 1, Math.floor(ly)));
      return data[(iy * w + ix) * 4 + 3] / 255;
    }

    const pad = (this.state.shieldPad || 0) * sc;
    if (Math.abs(rx) <= artHalfW + pad && Math.abs(ry) <= artHalfH + pad) {
      return this.state.invert ? 1.0 : 0.0;
    }
    return this.state.outsideMode === 'open' ? 1.0 : 0.0;
  }

  fillStencilMaskArrayForRect(boxX, boxY, boxW, boxH, outArr, multiplyExisting = false) {
    if (!outArr || boxW <= 0 || boxH <= 0) return false;
    const total = boxW * boxH;
    if (!this.isMaskActive()) {
      if (!multiplyExisting) outArr.fill(1, 0, total);
      return true;
    }
    const stencil = this.getActiveStencil();
    this.ensureMaskCanvas();
    const data = this._maskData;
    const w = this._maskDataW || (stencil ? stencil.width : 0);
    const h = this._maskDataH || (stencil ? stencil.height : 0);
    if (!stencil || !data || w <= 0 || h <= 0) {
      if (!multiplyExisting) outArr.fill(1, 0, total);
      return true;
    }

    const b = this.getMaskWorldBounds();
    if (b && (boxX + boxW <= b.minX || boxX >= b.maxX || boxY + boxH <= b.minY || boxY >= b.maxY)) {
      outArr.fill(0, 0, total);
      return false;
    }

    const sc = this.state.scale || 1;
    const rot = -(this.state.rotation || 0);
    const cos = Math.cos(rot);
    const sin = Math.sin(rot);
    const artHalfW = w * sc * 0.5;
    const artHalfH = h * sc * 0.5;
    const padWorld = (this.state.shieldPad || 0) * sc;
    const shieldHalfW = artHalfW + padWorld;
    const shieldHalfH = artHalfH + padWorld;
    const invScX = 1 / (sc * (this.state.mirrorX ? -1 : 1));
    const invScY = 1 / (sc * (this.state.mirrorY ? -1 : 1));
    const shieldVal = this.state.invert ? 1 : 0;
    const outsideVal = this.state.outsideMode === 'open' ? 1 : 0;
    const cx = this.state.x;
    const cy = this.state.y;
    const isFloat = outArr instanceof Float32Array || outArr instanceof Float64Array;

    let anyInside = false;
    for (let py = 0; py < boxH; py++) {
      const dy = (boxY + py + 0.5) - cy;
      const rowOff = py * boxW;
      for (let px = 0; px < boxW; px++) {
        const idx = rowOff + px;
        if (multiplyExisting && !outArr[idx]) continue;
        const dx = (boxX + px + 0.5) - cx;
        const rx = dx * cos - dy * sin;
        const ry = dx * sin + dy * cos;
        let m = outsideVal;
        if (Math.abs(rx) <= artHalfW && Math.abs(ry) <= artHalfH) {
          const ix = Math.max(0, Math.min(w - 1, Math.floor(rx * invScX + w * 0.5)));
          const iy = Math.max(0, Math.min(h - 1, Math.floor(ry * invScY + h * 0.5)));
          m = data[(iy * w + ix) * 4 + 3] / 255;
        } else if (Math.abs(rx) <= shieldHalfW && Math.abs(ry) <= shieldHalfH) {
          m = shieldVal;
        }
        const keep = m > 0.008;
        if (multiplyExisting) {
          outArr[idx] = isFloat ? (outArr[idx] * m) : (keep ? 1 : 0);
          if (outArr[idx] > 0) anyInside = true;
        } else {
          outArr[idx] = isFloat ? m : (keep ? 1 : 0);
          if (keep) anyInside = true;
        }
      }
    }
    return anyInside;
  }

  ensureGpuTextures(gl) {
    if (!gl || gl.isContextLost()) return { artTex: null, maskTex: null };
    const stencil = this.getActiveStencil();
    if (!stencil || !stencil.canvas) return { artTex: null, maskTex: null };

    if (!this._artGpuTex || this._artGpuId !== stencil.id) {
      if (!this._artGpuTex) this._artGpuTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this._artGpuTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, stencil.canvas);
      this._artGpuId = stencil.id;
    }

    const maskCanvas = this.ensureMaskCanvas();
    if (maskCanvas && (!this._maskGpuTex || this._maskGpuVer !== this._maskVersion)) {
      if (!this._maskGpuTex) this._maskGpuTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this._maskGpuTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const isAlphaOnly = this.state.maskMode !== 'greyscale';
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, isAlphaOnly ? gl.NEAREST : gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, isAlphaOnly ? gl.NEAREST : gl.LINEAR);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, maskCanvas);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      this._maskGpuVer = this._maskVersion;
    }

    gl.bindTexture(gl.TEXTURE_2D, null);
    return { artTex: this._artGpuTex, maskTex: this._maskGpuTex };
  }

  _getTransformedRectCorners(includeShieldPad = false) {
    const stencil = this.getActiveStencil();
    if (!stencil) return null;
    const sc = this.state.scale || 1;
    const padWorld = includeShieldPad ? (this.state.shieldPad || 0) * sc : 0;
    const hw = stencil.width * sc * 0.5 + padWorld;
    const hh = stencil.height * sc * 0.5 + padWorld;
    const rot = this.state.rotation || 0;
    const cos = Math.cos(rot);
    const sin = Math.sin(rot);
    const pts = [
      { lx: -hw, ly: -hh },
      { lx: hw, ly: -hh },
      { lx: hw, ly: hh },
      { lx: -hw, ly: hh }
    ];
    return pts.map((p) => ({
      x: this.state.x + p.lx * cos - p.ly * sin,
      y: this.state.y + p.lx * sin + p.ly * cos
    }));
  }

  getCardWorldBounds(includeShieldPad = true) {
    const corners = this._getTransformedRectCorners(includeShieldPad);
    if (!corners) return null;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < corners.length; i++) {
      const c = corners[i];
      if (c.x < minX) minX = c.x;
      if (c.y < minY) minY = c.y;
      if (c.x > maxX) maxX = c.x;
      if (c.y > maxY) maxY = c.y;
    }
    return { minX, minY, maxX, maxY, width: Math.max(1, maxX - minX), height: Math.max(1, maxY - minY) };
  }

  getMaskWorldBounds() {
    if (!this.isMaskActive()) return null;
    if (this.state.outsideMode === 'open') return null;
    const includePad = !!this.state.invert;
    return this.getCardWorldBounds(includePad);
  }

  doesBoxIntersectMask(minX, minY, maxX, maxY) {
    if (!this.isMaskActive()) return true;
    const b = this.getMaskWorldBounds();
    if (!b) return true;
    return !(maxX <= b.minX || minX >= b.maxX || maxY <= b.minY || minY >= b.maxY);
  }

  _isStencilOutsideStaticCanvas() {
    const engine = this.engine;
    const stencil = this.getActiveStencil();
    if (!engine || !engine.isStatic || !stencil) return false;
    const cHalfW = (engine.staticWidth || 0) * 0.5;
    const cHalfH = (engine.staticHeight || 0) * 0.5;
    if (cHalfW <= 0 || cHalfH <= 0) return false;

    const wb = this.getCardWorldBounds(true);
    if (!wb) return false;
    if (wb.maxX <= -cHalfW || wb.minX >= cHalfW || wb.maxY <= -cHalfH || wb.minY >= cHalfH) {
      return true;
    }

    const sc = this.state.scale || 1;
    const padWorld = (this.state.shieldPad || 0) * sc;
    const cardHalfW = stencil.width * sc * 0.5 + padWorld;
    const cardHalfH = stencil.height * sc * 0.5 + padWorld;
    const rot = -(this.state.rotation || 0);
    const cos = Math.cos(rot);
    const sin = Math.sin(rot);
    const cx = this.state.x;
    const cy = this.state.y;
    const canvasCorners = [
      [-cHalfW, -cHalfH],
      [cHalfW, -cHalfH],
      [cHalfW, cHalfH],
      [-cHalfW, cHalfH]
    ];
    let minRx = Infinity, maxRx = -Infinity, minRy = Infinity, maxRy = -Infinity;
    for (let i = 0; i < 4; i++) {
      const dx = canvasCorners[i][0] - cx;
      const dy = canvasCorners[i][1] - cy;
      const rx = dx * cos - dy * sin;
      const ry = dx * sin + dy * cos;
      if (rx < minRx) minRx = rx;
      if (rx > maxRx) maxRx = rx;
      if (ry < minRy) minRy = ry;
      if (ry > maxRy) maxRy = ry;
    }
    return maxRx <= -cardHalfW || minRx >= cardHalfW || maxRy <= -cardHalfH || minRy >= cardHalfH;
  }

  _syncOutsideStaticCanvasMask(forceCheck = false) {
    if (!this.engine || !this.engine.isStatic || !this.state.overlayVisible || !this.getActiveStencil()) {
      this._wasOutsideStaticCanvas = false;
      return false;
    }
    const nowOutside = this._isStencilOutsideStaticCanvas();
    const prevOutside = this._wasOutsideStaticCanvas;
    this._wasOutsideStaticCanvas = nowOutside;

    if (nowOutside && (forceCheck || !prevOutside)) {
      if (this.state.maskEnabled) {
        this.state.maskEnabled = false;
        this._maskAutoDisabledOutside = true;
        this._markMaskDirty();
        return true;
      }
    } else if (!nowOutside && prevOutside) {
      if (this._maskAutoDisabledOutside && !this.state.maskEnabled) {
        this.state.maskEnabled = true;
        this._maskAutoDisabledOutside = false;
        this._markMaskDirty();
        return true;
      }
      this._maskAutoDisabledOutside = false;
    }
    return false;
  }

  applyStencilMaskTo2DCtx(dstCtx, worldX, worldY, dstX, dstY, width, height, pixelScale = 1, op = 'destination-in') {
    if (!this.isMaskActive() || !dstCtx || width <= 0 || height <= 0) return true;
    const stencil = this.getActiveStencil();
    const maskCanvas = this.ensureMaskCanvas();
    if (!stencil || !maskCanvas) return true;

    const worldW = width / pixelScale;
    const worldH = height / pixelScale;
    const b = this.getMaskWorldBounds();
    if (b && (worldX + worldW <= b.minX || worldX >= b.maxX || worldY + worldH <= b.minY || worldY >= b.maxY)) {
      if (op === 'destination-in') {
        dstCtx.save();
        dstCtx.setTransform(1, 0, 0, 1, 0, 0);
        dstCtx.clearRect(dstX, dstY, width, height);
        dstCtx.restore();
      }
      return false;
    }

    if (!this._scratch2dMask || this._scratch2dMask.width !== width || this._scratch2dMask.height !== height) {
      this._scratch2dMask = document.createElement('canvas');
      this._scratch2dMask.width = width;
      this._scratch2dMask.height = height;
    }
    const mCtx = this._scratch2dMask.getContext('2d');
    mCtx.save();
    mCtx.setTransform(1, 0, 0, 1, 0, 0);
    mCtx.clearRect(0, 0, width, height);
    if (this.state.outsideMode === 'open') {
      mCtx.fillStyle = '#ffffff';
      mCtx.fillRect(0, 0, width, height);
    }

    mCtx.scale(pixelScale, pixelScale);
    mCtx.translate(-worldX, -worldY);
    mCtx.translate(this.state.x, this.state.y);
    if (this.state.rotation) mCtx.rotate(this.state.rotation);

    const sc = this.state.scale || 1;
    const padW = (this.state.shieldPad || 0) * sc;
    const artW = stencil.width * sc;
    const artH = stencil.height * sc;
    if (this.state.outsideMode === 'open') {
      mCtx.clearRect(-artW * 0.5 - padW, -artH * 0.5 - padW, artW + padW * 2, artH + padW * 2);
      if (this.state.invert) {
        mCtx.fillStyle = '#ffffff';
        mCtx.fillRect(-artW * 0.5 - padW, -artH * 0.5 - padW, artW + padW * 2, artH + padW * 2);
        mCtx.clearRect(-artW * 0.5, -artH * 0.5, artW, artH);
      }
    } else if (this.state.invert && padW > 0) {
      mCtx.fillStyle = '#ffffff';
      mCtx.fillRect(-artW * 0.5 - padW, -artH * 0.5 - padW, artW + padW * 2, artH + padW * 2);
      mCtx.clearRect(-artW * 0.5, -artH * 0.5, artW, artH);
    }

    mCtx.save();
    mCtx.scale(sc * (this.state.mirrorX ? -1 : 1), sc * (this.state.mirrorY ? -1 : 1));
    mCtx.imageSmoothingEnabled = this.state.maskMode === 'greyscale';
    mCtx.drawImage(maskCanvas, -stencil.width * 0.5, -stencil.height * 0.5);
    mCtx.restore();
    mCtx.restore();

    dstCtx.save();
    dstCtx.setTransform(1, 0, 0, 1, 0, 0);
    dstCtx.beginPath();
    dstCtx.rect(dstX, dstY, width, height);
    dstCtx.clip();
    dstCtx.globalCompositeOperation = op === 'destination-out' ? 'destination-out' : 'destination-in';
    dstCtx.drawImage(this._scratch2dMask, 0, 0, width, height, dstX, dstY, width, height);
    dstCtx.restore();
    return true;
  }

  stampToActiveLayer() {
    const engine = this.engine;
    const stencil = this.getActiveStencil();
    if (!engine || !stencil || !stencil.canvas) {
      this.app?._status?.('NO ACTIVE STENCIL TO STAMP');
      return false;
    }
    if (engine.activeLayer <= 0) {
      this.app?.setLayer?.(this.app.lastPaintLayer || 1);
    }
    const layer = engine.activeLayer;
    if (layer <= 0) return false;
    if (engine.flushPendingGpuCommits) engine.flushPendingGpuCommits();
    if (engine.invalidateLiquifySession) engine.invalidateLiquifySession();

    const wb = this.getCardWorldBounds(false);
    if (!wb) return false;

    const historyMap = new Map();
    const sCX = engine.isStatic ? 0 : Math.floor(wb.minX / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor(wb.minY / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor(wb.maxX / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor(wb.maxY / engine.chunkSize);
    const sc = this.state.scale || 1;
    const rot = this.state.rotation || 0;
    const sx = sc * (this.state.mirrorX ? -1 : 1);
    const sy = sc * (this.state.mirrorY ? -1 : 1);

    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const id = `${cx},${cy}`;
        const chunk = engine._getChunk(cx, cy);
        if (!chunk) continue;
        const ctx = chunk.ctxs[layer];
        const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
        const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
        if (!historyMap.has(id)) {
          historyMap.set(id, captureLayerSnapshot(engine, chunk, layer));
        }
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.translate(this.state.x - lx, this.state.y - ly);
        if (rot) ctx.rotate(rot);
        ctx.scale(sx, sy);
        ctx.drawImage(stencil.canvas, -stencil.width * 0.5, -stencil.height * 0.5);
        ctx.restore();
        if (chunk.isEmpty) chunk.isEmpty[layer] = false;
        engine._markDirty(id, layer, false);
      }
    }

    engine._pushHistory({
      type: 'stroke',
      chunks: historyMap,
      zoom: engine.zoom,
      pan: { ...engine.pan }
    });
    engine._clearStack(engine.redoStack);
    this.app?.layerVersions?.markLayerDirty?.(layer);
    engine.refresh();
    if (engine.onDrawEnd) engine.onDrawEnd();
    this.app?._status?.(`STAMPED STENCIL: ${stencil.name}`);
    return true;
  }

  toFloatingSelection() {
    const engine = this.engine;
    const stencil = this.getActiveStencil();
    if (!engine || !stencil || !stencil.canvas) return false;
    if (engine.activeLayer <= 0) {
      this.app?.setLayer?.(this.app.lastPaintLayer || 1);
    }
    if (engine.floatingSelection) {
      engine._applySelection();
    }

    const c = document.createElement('canvas');
    c.width = stencil.width;
    c.height = stencil.height;
    c.getContext('2d').drawImage(stencil.canvas, 0, 0);

    const origC = document.createElement('canvas');
    origC.width = stencil.width;
    origC.height = stencil.height;
    origC.getContext('2d').drawImage(stencil.canvas, 0, 0);

    const prevPath = cloneSelectionPath(engine.activeSelectionPath);
    const x0 = this.state.x - stencil.width * 0.5;
    const y0 = this.state.y - stencil.height * 0.5;
    const sc = this.state.scale || 1;
    engine.floatingSelection = {
      x: x0,
      y: y0,
      _origX: x0,
      _origY: y0,
      refX: x0,
      refY: y0,
      width: stencil.width,
      height: stencil.height,
      scale: sc,
      scaleX: sc,
      scaleY: sc,
      skewX: 0,
      skewY: 0,
      cornerOffsets: null,
      rotation: this.state.rotation || 0,
      opacity: 1,
      mirrorX: !!this.state.mirrorX,
      mirrorY: !!this.state.mirrorY,
      canvas: c,
      originalCanvas: origC,
      sourcePath: [{
        type: 'add',
        points: [
          { x: x0, y: y0 },
          { x: x0 + stencil.width, y: y0 },
          { x: x0 + stencil.width, y: y0 + stencil.height },
          { x: x0, y: y0 + stencil.height }
        ]
      }]
    };
    engine.activeSelectionPath = null;
    engine.transformMode = 'move';
    this.clearHoverUI();
    engine._pushHistory({ type: 'transform', path: prevPath });
    engine._clearStack(engine.redoStack);
    bumpSelectionVersion(engine);
    engine._updateSelectionPreview();
    engine.refresh();
    this.app?._status?.('STENCIL -> FLOATING TRANSFORM');
    return true;
  }

  _summonMaskFromWorldSampler(pixelPredicate, statusLabel) {
    const engine = this.engine;
    const stencil = this.getActiveStencil();
    if (!engine || !stencil || !stencil.canvas) {
      this.app?._status?.('NO ACTIVE STENCIL');
      return false;
    }
    const wb = this.getCardWorldBounds(false);
    if (!wb) return false;

    const minX = Math.floor(wb.minX) - 1;
    const minY = Math.floor(wb.minY) - 1;
    const rawW = Math.max(2, Math.ceil(wb.maxX) + 1 - minX);
    const rawH = Math.max(2, Math.ceil(wb.maxY) + 1 - minY);
    const maxDim = 1536;
    const down = Math.min(1.0, maxDim / Math.max(rawW, rawH));
    const cw = Math.max(2, Math.round(rawW * down));
    const ch = Math.max(2, Math.round(rawH * down));

    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = cw;
    maskCanvas.height = ch;
    const mCtx = maskCanvas.getContext('2d');
    const outImg = mCtx.createImageData(cw, ch);
    const out = outImg.data;

    const srcW = stencil.width;
    const srcH = stencil.height;
    const srcData = stencil.canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, srcW, srcH).data;

    const cx = this.state.x;
    const cy = this.state.y;
    const sc = this.state.scale || 1;
    const invScX = 1 / (sc * (this.state.mirrorX ? -1 : 1));
    const invScY = 1 / (sc * (this.state.mirrorY ? -1 : 1));
    const cos = Math.cos(-(this.state.rotation || 0));
    const sin = Math.sin(-(this.state.rotation || 0));
    const invDown = 1 / down;

    let anySelected = false;
    for (let py = 0; py < ch; py++) {
      const wy = minY + (py + 0.5) * invDown;
      const dy = wy - cy;
      for (let px = 0; px < cw; px++) {
        const wx = minX + (px + 0.5) * invDown;
        const dx = wx - cx;
        const lx = (dx * cos - dy * sin) * invScX + srcW * 0.5;
        const ly = (dx * sin + dy * cos) * invScY + srcH * 0.5;
        const ix = Math.floor(lx);
        const iy = Math.floor(ly);
        if (ix < 0 || ix >= srcW || iy < 0 || iy >= srcH) continue;
        const sIdx = (iy * srcW + ix) * 4;
        const r = srcData[sIdx];
        const g = srcData[sIdx + 1];
        const b = srcData[sIdx + 2];
        const a = srcData[sIdx + 3];
        if (pixelPredicate(r, g, b, a)) {
          const oIdx = (py * cw + px) * 4;
          out[oIdx] = 255;
          out[oIdx + 1] = 255;
          out[oIdx + 2] = 255;
          out[oIdx + 3] = 255;
          anySelected = true;
        }
      }
    }

    if (!anySelected) {
      this.app?._status?.('NO MATCHING PIXELS IN STENCIL');
      return false;
    }

    mCtx.putImageData(outImg, 0, 0);
    if (engine.floatingSelection) {
      engine._applySelection();
    }
    const prevPath = cloneSelectionPath(engine.activeSelectionPath);
    engine._pushHistory({ type: 'selection', path: prevPath });
    engine._clearStack(engine.redoStack);

    engine.activeSelectionPath = [{
      kind: 'mask',
      x: minX,
      y: minY,
      width: rawW,
      height: rawH,
      canvas: maskCanvas,
      type: 'add'
    }];
    bumpSelectionVersion(engine);
    engine._updateSelectionPreview();
    engine.refresh();
    syncSelectionPanelUI();
    this.app?._status?.(statusLabel);
    return true;
  }

  summonSelectionFromAlpha() {
    const stencil = this.getActiveStencil();
    if (!stencil) return false;
    const sourceMode = this._resolvedMaskSource(stencil);
    const inv = !!this.state.invert;
    return this._summonMaskFromWorldSampler((r, g, b, a) => {
      const na = a / 255;
      let hole = sourceMode === 'alpha'
        ? na
        : (1.0 - (0.299 * r + 0.587 * g + 0.114 * b) / 255) * na;
      if (inv) hole = 1.0 - hole;
      return hole >= 0.35;
    }, 'SELECTION SUMMONED (STENCIL ALPHA)');
  }

  summonSelectionByColor(hexColor = this.pickColorHex, tolerancePct = this.pickTolerance) {
    const [tr, tg, tb] = _parseHexRgb(hexColor);
    const maxDist = (Math.max(1, Number(tolerancePct) || 0) / 100) * 441.67295593;
    const maxDistSq = maxDist * maxDist;
    return this._summonMaskFromWorldSampler((r, g, b, a) => {
      if (a < 24) return false;
      const dr = r - tr;
      const dg = g - tg;
      const db = b - tb;
      return (dr * dr + dg * dg + db * db) <= maxDistSq;
    }, `SELECTION SUMMONED (COLOR ${hexColor.toUpperCase()})`);
  }

  sampleStencilColorAtClient(clientX, clientY) {
    const engine = this.engine;
    const stencil = this.getActiveStencil();
    if (!engine || !stencil || !stencil.canvas) return null;
    const pos = engine._getMousePos({ clientX, clientY });
    if (!pos) return null;
    const dx = pos.wx - this.state.x;
    const dy = pos.wy - this.state.y;
    const sc = this.state.scale || 1;
    const cos = Math.cos(-(this.state.rotation || 0));
    const sin = Math.sin(-(this.state.rotation || 0));
    const lx = (dx * cos - dy * sin) / (sc * (this.state.mirrorX ? -1 : 1)) + stencil.width * 0.5;
    const ly = (dx * sin + dy * cos) / (sc * (this.state.mirrorY ? -1 : 1)) + stencil.height * 0.5;
    const ix = Math.floor(lx);
    const iy = Math.floor(ly);
    if (ix < 0 || ix >= stencil.width || iy < 0 || iy >= stencil.height) return null;
    const d = stencil.canvas.getContext('2d', { willReadFrequently: true }).getImageData(ix, iy, 1, 1).data;
    if (d[3] < 16) return null;
    const hex = '#' + [d[0], d[1], d[2]].map((v) => v.toString(16).padStart(2, '0')).join('');
    return { hex, r: d[0], g: d[1], b: d[2], a: d[3] };
  }

  togglePickColorMode(force = null) {
    if (!this.state.overlayVisible || !this.getActiveStencil()) {
      this.pickingColor = false;
      this.app?._status?.('TURN STENCIL OVERLAY ON FIRST');
      this.syncPanelUI();
      return;
    }
    this.pickingColor = force !== null ? !!force : !this.pickingColor;
    if (this.pickingColor) {
      this.app?._status?.('CLICK A COLOR INSIDE THE STENCIL TO SUMMON SELECTION');
    } else {
      this.app?._status?.('COLOR PICK CANCELLED');
    }
    this.updateOverlayUI();
    this.syncPanelUI();
  }

  _ensureOverlayDOM() {
    if (this._overlayRoot && this._overlayRoot.isConnected) return;
    const host = this.engine?.uiLayer || this.engine?.container;
    if (!host) return;

    const root = document.createElement('div');
    root.id = 'stencil-overlay-ui';
    root.className = 'stencil-overlay-ui hidden';

    const cardFrame = document.createElement('div');
    cardFrame.className = 'stencil-card-frame';
    const artFrame = document.createElement('div');
    artFrame.className = 'stencil-art-frame';

    const topBar = document.createElement('div');
    topBar.id = 'stencil-top-handle-bar';
    topBar.className = 'stencil-top-handle-bar';

    const maskBtn = document.createElement('button');
    maskBtn.type = 'button';
    maskBtn.className = 'stencil-spot-btn';
    maskBtn.title = 'Toggle Paint Mask';
    maskBtn.textContent = 'MASK';
    maskBtn.onclick = (e) => {
      e.stopPropagation();
      this.state.maskEnabled = !this.state.maskEnabled;
      this._maskAutoDisabledOutside = false;
      this._markMaskDirty();
      this.updateOverlayUI();
      this.syncPanelUI();
      this.app?._status?.(this.state.maskEnabled ? 'MASK ON' : 'MASK OFF');
    };

    const stampBtn = document.createElement('button');
    stampBtn.type = 'button';
    stampBtn.className = 'stencil-spot-btn';
    stampBtn.title = 'Stamp artwork onto active layer';
    stampBtn.textContent = 'STAMP';
    stampBtn.onclick = (e) => {
      e.stopPropagation();
      this.stampToActiveLayer();
    };

    const hideBtn = document.createElement('button');
    hideBtn.type = 'button';
    hideBtn.className = 'stencil-spot-btn stencil-spot-close';
    hideBtn.title = 'Hide Overlay';
    hideBtn.textContent = '×';
    hideBtn.onclick = (e) => {
      e.stopPropagation();
      this.toggleOverlay(false);
    };

    const barRow = document.createElement('div');
    barRow.className = 'stencil-top-row';
    barRow.appendChild(maskBtn);
    barRow.appendChild(stampBtn);
    barRow.appendChild(hideBtn);
    topBar.appendChild(barRow);

    this._cornerEls = ['tl', 'tr', 'br', 'bl'].map((cornerId) => {
      const h = document.createElement('div');
      h.className = 'stencil-corner-handle';
      h.dataset.corner = cornerId;
      h.title = 'Drag corner to scale';
      h.addEventListener('pointerdown', (e) => this._startDrag('scale', e));
      root.appendChild(h);
      return h;
    });

    root.appendChild(cardFrame);
    root.appendChild(artFrame);
    root.appendChild(topBar);
    host.appendChild(root);

    this._overlayRoot = root;
    this._cardFrameEl = cardFrame;
    this._artFrameEl = artFrame;
    this._topBarEl = topBar;
    this._maskBtnEl = maskBtn;
  }

  _buildDragState(mode, e) {
    if (this.engine?.gpuRenderer?.commitQueue?.hasPending?.()) {
      this.engine.gpuRenderer.commitQueue.flush(this.engine);
    }
    const pos = this.engine?._getMousePos?.({ clientX: e.clientX, clientY: e.clientY });
    if (!pos) return null;
    const dx = pos.wx - this.state.x;
    const dy = pos.wy - this.state.y;
    return {
      mode,
      pointerId: e.pointerId,
      startWx: pos.wx,
      startWy: pos.wy,
      startX: this.state.x,
      startY: this.state.y,
      startScale: this.state.scale || 1,
      startRot: this.state.rotation || 0,
      startDist: Math.max(8, Math.hypot(dx, dy)),
      startAngle: Math.atan2(dy, dx)
    };
  }

  _applyDragMove(drag, e) {
    if (!drag) return;
    const pos = this.engine?._getMousePos?.({ clientX: e.clientX, clientY: e.clientY });
    if (!pos) return;
    if (drag.mode === 'move') {
      this.state.x = drag.startX + (pos.wx - drag.startWx);
      this.state.y = drag.startY + (pos.wy - drag.startWy);
    } else if (drag.mode === 'rotate') {
      const ang = Math.atan2(pos.wy - this.state.y, pos.wx - this.state.x);
      let nextRot = drag.startRot + (ang - drag.startAngle);
      if (e.shiftKey || this.engine?.keys?.['shift']) {
        const step = Math.PI / 12;
        nextRot = Math.round(nextRot / step) * step;
      }
      this.state.rotation = nextRot;
    } else if (drag.mode === 'scale') {
      const dist = Math.max(4, Math.hypot(pos.wx - this.state.x, pos.wy - this.state.y));
      const ratio = dist / drag.startDist;
      this.state.scale = Math.max(0.05, Math.min(12.0, drag.startScale * ratio));
    }
    const maskToggled = this._syncOutsideStaticCanvasMask(false);
    this.engine?.gpuRenderer?.clearSelectionMaskCache?.();
    this.engine?.gpuRenderer?.requestRender?.();
    this.updateOverlayUI();
    if (maskToggled) {
      this.syncPanelUI();
    }
  }

  _startDrag(mode, e) {
    if (e.button !== 0) return;
    e.stopPropagation();
    e.preventDefault();
    const drag = this._buildDragState(mode, e);
    if (!drag) return;
    this._drag = drag;
  }

  startGizmoDrag(hit, e) {
    if (!hit || !e) return false;
    const drag = this._buildDragState(hit.zone, e);
    if (!drag) return false;
    drag.isCanvasGizmo = true;
    this._drag = drag;
    this.updateHoverUI(e.clientX, e.clientY, false, hit);
    return true;
  }

  moveGizmoDrag(e) {
    if (!this._drag || !this._drag.isCanvasGizmo) return false;
    this._applyDragMove(this._drag, e);
    if (this._drag.mode === 'rotate' && this.engine) {
      const rect = this.engine.getContainerRect?.();
      const cs = this.engine._worldToScreen?.(this.state.x, this.state.y);
      if (rect && cs) {
        const tangentAngle = Math.atan2((e.clientY - rect.top) - cs.y, (e.clientX - rect.left) - cs.x) + Math.PI * 0.5;
        this.updateHoverUI(e.clientX, e.clientY, false, {
          zone: 'rotate',
          cursorAngle: tangentAngle,
          cursor: getRotateCursor(tangentAngle)
        });
      }
    }
    return true;
  }

  endGizmoDrag(restore = false) {
    if (!this._drag) return;
    if (restore) {
      this.state.x = this._drag.startX;
      this.state.y = this._drag.startY;
      this.state.scale = this._drag.startScale;
      this.state.rotation = this._drag.startRot;
      this._syncOutsideStaticCanvasMask(false);
      this.engine?.gpuRenderer?.clearSelectionMaskCache?.();
      this.engine?.gpuRenderer?.requestRender?.();
      this.updateOverlayUI();
    }
    this._drag = null;
    this.syncPanelUI();
  }

  hitTestGizmo(clientX, clientY, allowGlobalCtrlMove = false) {
    const engine = this.engine;
    const stencil = this.getActiveStencil();
    if (!this.state.overlayVisible || !stencil || !engine || this.pickingColor) return null;
    const rect = engine.getContainerRect?.();
    if (!rect || rect.width <= 0 || rect.height <= 0) return null;

    if (this._topBarEl && !this._overlayRoot?.classList.contains('hidden')) {
      const br = this._topBarEl.getBoundingClientRect();
      if (clientX >= br.left && clientX <= br.right && clientY >= br.top && clientY <= br.bottom) {
        return null;
      }
    }

    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const sc = this.state.scale || 1;
    const zoom = Math.max(0.01, engine.zoom || 1);
    const rot = this.state.rotation || 0;
    const cosP = Math.cos(rot);
    const sinP = Math.sin(rot);

    const artHalfW = stencil.width * sc * 0.5;
    const artHalfH = stencil.height * sc * 0.5;
    const padWorld = (this.state.shieldPad || 0) * sc;
    const cardHalfW = artHalfW + padWorld;
    const cardHalfH = artHalfH + padWorld;

    const toScreen = (lx, ly) => {
      const wx = this.state.x + lx * cosP - ly * sinP;
      const wy = this.state.y + lx * sinP + ly * cosP;
      return engine._worldToScreen(wx, wy);
    };

    const centerScr = engine._worldToScreen(this.state.x, this.state.y);
    const pTL = toScreen(-cardHalfW, -cardHalfH);
    const pTR = toScreen(cardHalfW, -cardHalfH);
    const pBR = toScreen(cardHalfW, cardHalfH);
    const pBL = toScreen(-cardHalfW, cardHalfH);

    const cornerHitR = 14;
    if (
      Math.hypot(sx - pTL.x, sy - pTL.y) <= cornerHitR ||
      Math.hypot(sx - pTR.x, sy - pTR.y) <= cornerHitR ||
      Math.hypot(sx - pBR.x, sy - pBR.y) <= cornerHitR ||
      Math.hypot(sx - pBL.x, sy - pBL.y) <= cornerHitR
    ) {
      return null;
    }

    if (allowGlobalCtrlMove) {
      return { zone: 'move', cursor: getMoveCursor() };
    }

    const wp = engine._screenToWorld?.(sx, sy);
    if (!wp || !Number.isFinite(wp.wx) || !Number.isFinite(wp.wy)) return null;
    const dx = wp.wx - this.state.x;
    const dy = wp.wy - this.state.y;
    const rx = dx * cosP + dy * sinP;
    const ry = -dx * sinP + dy * cosP;

    // Move hitbox: outer 50% inward from the shield border end (plus slight outer edge tolerance)
    const minOutWorld = 14 / zoom;
    const edgeOutPad = padWorld > 0 ? (4 / zoom) : 0;
    const moveOuterHalfW = Math.max(cardHalfW + edgeOutPad, artHalfW + minOutWorld);
    const moveOuterHalfH = Math.max(cardHalfH + edgeOutPad, artHalfH + minOutWorld);
    const moveInnerHalfW = artHalfW + padWorld * 0.5;
    const moveInnerHalfH = artHalfH + padWorld * 0.5;

    if (Math.abs(rx) < moveInnerHalfW && Math.abs(ry) < moveInnerHalfH) {
      return null;
    }

    if (Math.abs(rx) <= moveOuterHalfW && Math.abs(ry) <= moveOuterHalfH) {
      return { zone: 'move', cursor: getMoveCursor() };
    }

    // Rotate hitbox: 50% smaller (45px) and restricted to near the 4 corners only
    const cornerRotateR = 45;
    const minCornerDist = Math.min(
      Math.hypot(sx - pTL.x, sy - pTL.y),
      Math.hypot(sx - pTR.x, sy - pTR.y),
      Math.hypot(sx - pBR.x, sy - pBR.y),
      Math.hypot(sx - pBL.x, sy - pBL.y)
    );

    if (minCornerDist <= cornerRotateR) {
      const tangentAngle = Math.atan2(sy - centerScr.y, sx - centerScr.x) + Math.PI * 0.5;
      return {
        zone: 'rotate',
        cursorAngle: tangentAngle,
        cursor: getRotateCursor(tangentAngle)
      };
    }

    return null;
  }

  clearHoverUI() {
    this._hoverZone = null;
    this._hoverCursor = null;
    if (this._artFrameEl) {
      this._artFrameEl.classList.remove('hover-move');
    }
  }

  updateHoverUI(clientX, clientY, allowGlobalCtrlMove = false, hitOverride = null) {
    if (!this.state.overlayVisible || !this.getActiveStencil()) {
      this.clearHoverUI();
      return null;
    }
    const hit = hitOverride || this.hitTestGizmo(clientX, clientY, allowGlobalCtrlMove);
    if (!hit) {
      this.clearHoverUI();
      return null;
    }
    this._hoverZone = hit.zone;
    this._hoverCursor = hit.cursor || (hit.zone === 'move' ? getMoveCursor() : getRotateCursor(hit.cursorAngle || 0));
    if (this._artFrameEl) {
      this._artFrameEl.classList.toggle('hover-move', hit.zone === 'move');
    }
    return hit;
  }

  _bindGlobalEvents() {
    window.addEventListener('pointermove', (e) => {
      if (!this._drag || this._drag.isCanvasGizmo) return;
      if (this._drag.pointerId !== undefined && e.pointerId !== this._drag.pointerId) return;
      this._applyDragMove(this._drag, e);
    });

    const endDrag = (e) => {
      if (!this._drag || this._drag.isCanvasGizmo) return;
      if (this._drag.pointerId !== undefined && e.pointerId !== this._drag.pointerId) return;
      this._drag = null;
      this.syncPanelUI();
    };
    window.addEventListener('pointerup', endDrag);
    window.addEventListener('pointercancel', endDrag);

    // Capture-phase click handler when picking a color inside the stencil overlay
    window.addEventListener('pointerdown', (e) => {
      if (!this.pickingColor) return;
      if (e.button !== 0) {
        if (e.button === 2) {
          e.preventDefault();
          e.stopPropagation();
          this.togglePickColorMode(false);
        }
        return;
      }
      const target = e.target;
      if (target && (target.closest('.ui-panel') || target.closest('#stencil-top-handle-bar'))) return;
      const container = this.engine?.container;
      if (!container || !container.contains(target)) return;

      e.preventDefault();
      e.stopPropagation();
      const sampled = this.sampleStencilColorAtClient(e.clientX, e.clientY);
      if (!sampled) {
        this.app?._status?.('CLICK DIRECTLY ON AN OPAQUE PART OF THE STENCIL');
        return;
      }
      this.pickColorHex = sampled.hex;
      this.pickingColor = false;
      this.summonSelectionByColor(sampled.hex, this.pickTolerance);
      this.updateOverlayUI();
      this.syncPanelUI();
    }, { capture: true });
  }

  updateOverlayUI() {
    this._ensureOverlayDOM();
    if (!this._overlayRoot) return;
    const stencil = this.getActiveStencil();
    if (!this.state.overlayVisible || !stencil || !this.engine) {
      this._overlayRoot.classList.add('hidden');
      return;
    }
    this._overlayRoot.classList.remove('hidden');

    const engine = this.engine;
    const zoom = engine.zoom || 1;
    const sc = this.state.scale || 1;
    const padW = (this.state.shieldPad || 0) * sc;
    const artHalfW = stencil.width * sc * 0.5;
    const artHalfH = stencil.height * sc * 0.5;
    const cardHalfW = artHalfW + padW;
    const cardHalfH = artHalfH + padW;

    const toScreen = (lx, ly) => {
      const cos = Math.cos(this.state.rotation || 0);
      const sin = Math.sin(this.state.rotation || 0);
      const wx = this.state.x + lx * cos - ly * sin;
      const wy = this.state.y + lx * sin + ly * cos;
      return engine._worldToScreen(wx, wy);
    };

    const centerScr = toScreen(0, 0);
    const totalScreenRot = ((this.state.rotation || 0) + (engine.rotation || 0)) * (engine.isMirrored ? -1 : 1);
    const rotDeg = (totalScreenRot * 180) / Math.PI;

    const artWScr = stencil.width * sc * zoom;
    const artHScr = stencil.height * sc * zoom;
    const cardWScr = cardHalfW * 2 * zoom;
    const cardHScr = cardHalfH * 2 * zoom;

    this._cardFrameEl.style.width = `${Math.max(4, cardWScr)}px`;
    this._cardFrameEl.style.height = `${Math.max(4, cardHScr)}px`;
    this._cardFrameEl.style.left = `${centerScr.x}px`;
    this._cardFrameEl.style.top = `${centerScr.y}px`;
    this._cardFrameEl.style.transform = `translate(-50%, -50%) rotate(${rotDeg}deg)`;
    this._cardFrameEl.classList.toggle('mask-disabled', !this.state.maskEnabled);
    this._cardFrameEl.classList.toggle('pick-color-mode', !!this.pickingColor);

    this._artFrameEl.style.width = `${Math.max(2, artWScr)}px`;
    this._artFrameEl.style.height = `${Math.max(2, artHScr)}px`;
    this._artFrameEl.style.left = `${centerScr.x}px`;
    this._artFrameEl.style.top = `${centerScr.y}px`;
    this._artFrameEl.style.transform = `translate(-50%, -50%) rotate(${rotDeg}deg)`;

    // Top spot handle sits outside top center edge of the stencil card
    const topAnchor = toScreen(0, -cardHalfH);
    const rect = engine.getContainerRect?.();
    const minTop = 44;
    const clampedX = rect ? Math.max(60, Math.min(rect.width - 60, topAnchor.x)) : topAnchor.x;
    const clampedY = rect ? Math.max(minTop, Math.min(rect.height - 28, topAnchor.y - 10)) : (topAnchor.y - 10);
    this._topBarEl.style.left = `${clampedX}px`;
    this._topBarEl.style.top = `${clampedY}px`;
    this._topBarEl.style.transform = 'translate(-50%, -100%)';

    if (this._maskBtnEl) {
      this._maskBtnEl.classList.toggle('active-mask', !!this.state.maskEnabled);
      this._maskBtnEl.textContent = this.state.maskEnabled ? 'MASK:ON' : 'MASK:OFF';
    }

    const cornerCoords = [
      [-cardHalfW, -cardHalfH],
      [cardHalfW, -cardHalfH],
      [cardHalfW, cardHalfH],
      [-cardHalfW, cardHalfH]
    ];
    for (let i = 0; i < this._cornerEls.length; i++) {
      const p = toScreen(cornerCoords[i][0], cornerCoords[i][1]);
      this._cornerEls[i].style.left = `${p.x}px`;
      this._cornerEls[i].style.top = `${p.y}px`;
    }
  }

  initPanelBindings() {
    if (this._panelBound) return;
    this._panelBound = true;

    const btnSaveXform = document.getElementById('btn-stencil-save-xform');
    if (btnSaveXform) {
      btnSaveXform.onclick = () => this.saveFromActiveTransform();
    }

    const btnImport = document.getElementById('btn-stencil-import');
    const fileInput = document.getElementById('file-import-stencil');
    if (btnImport && fileInput) {
      btnImport.onclick = () => fileInput.click();
      fileInput.onchange = (e) => {
        if (e.target.files && e.target.files.length > 0) {
          this.importImageFiles(e.target.files);
          e.target.value = '';
        }
      };
    }

    const btnDelete = document.getElementById('btn-stencil-delete');
    if (btnDelete) {
      btnDelete.onclick = () => this.deleteActiveStencil();
    }

    const btnLibToggle = document.getElementById('btn-stencil-library-toggle');
    if (btnLibToggle) {
      btnLibToggle.onclick = () => this.toggleOverlay();
    }

    const btnAdvToggle = document.getElementById('btn-stencil-advanced-toggle');
    if (btnAdvToggle) {
      btnAdvToggle.onclick = () => {
        this.advancedOpen = !this.advancedOpen;
        this.syncPanelUI();
        this.app?.clampPanelsToView?.();
      };
    }

    const btnMaskModeAlpha = document.getElementById('btn-stencil-mode-alpha');
    const btnMaskModeGrey = document.getElementById('btn-stencil-mode-grey');
    const btnMaskOff = document.getElementById('btn-stencil-mode-off');
    if (btnMaskModeAlpha) {
      btnMaskModeAlpha.onclick = () => {
        this.state.maskEnabled = true;
        this.state.maskMode = 'alpha';
        this._maskAutoDisabledOutside = false;
        this._markMaskDirty();
        this.updateOverlayUI();
        this.syncPanelUI();
      };
    }
    if (btnMaskModeGrey) {
      btnMaskModeGrey.onclick = () => {
        this.state.maskEnabled = true;
        this.state.maskMode = 'greyscale';
        this._maskAutoDisabledOutside = false;
        this._markMaskDirty();
        this.updateOverlayUI();
        this.syncPanelUI();
      };
    }
    if (btnMaskOff) {
      btnMaskOff.onclick = () => {
        this.state.maskEnabled = false;
        this._maskAutoDisabledOutside = false;
        this._markMaskDirty();
        this.updateOverlayUI();
        this.syncPanelUI();
      };
    }

    const btnSource = document.getElementById('btn-stencil-source');
    if (btnSource) {
      btnSource.onclick = () => {
        const order = ['auto', 'alpha', 'luma'];
        const idx = order.indexOf(this.state.maskSource);
        this.state.maskSource = order[(idx + 1) % order.length];
        this._markMaskDirty();
        this.syncPanelUI();
      };
    }

    const btnInvert = document.getElementById('btn-stencil-invert');
    if (btnInvert) {
      btnInvert.onclick = () => {
        this.state.invert = !this.state.invert;
        this._markMaskDirty();
        this.syncPanelUI();
      };
    }

    const btnOutside = document.getElementById('btn-stencil-outside');
    if (btnOutside) {
      btnOutside.onclick = () => {
        this.state.outsideMode = this.state.outsideMode === 'blocked' ? 'open' : 'blocked';
        this._markMaskDirty();
        this.syncPanelUI();
      };
    }

    const sliderOpacity = document.getElementById('slider-stencil-opacity');
    if (sliderOpacity) {
      sliderOpacity.oninput = (e) => {
        this.state.overlayOpacity = Math.max(0.05, Math.min(1, (parseInt(e.target.value, 10) || 50) / 100));
        const val = document.getElementById('val-stencil-opacity');
        if (val) val.textContent = `${Math.round(this.state.overlayOpacity * 100)}%`;
        this.engine?.gpuRenderer?.requestRender?.();
      };
    }

    const sliderShield = document.getElementById('slider-stencil-shield');
    if (sliderShield) {
      sliderShield.oninput = (e) => {
        this.state.shieldPad = Math.max(0, Math.min(300, parseInt(e.target.value, 10) || 0));
        const val = document.getElementById('val-stencil-shield');
        if (val) val.textContent = `${this.state.shieldPad}px`;
        this._syncOutsideStaticCanvasMask(false);
        this._markMaskDirty();
        this.updateOverlayUI();
        this.syncPanelUI();
      };
    }

    const btnStamp = document.getElementById('btn-stencil-stamp');
    if (btnStamp) {
      btnStamp.onclick = () => this.stampToActiveLayer();
    }

    const btnFloat = document.getElementById('btn-stencil-to-float');
    if (btnFloat) {
      btnFloat.onclick = () => this.toFloatingSelection();
    }

    const btnMirrorX = document.getElementById('btn-stencil-mirror-x');
    if (btnMirrorX) {
      btnMirrorX.onclick = () => {
        this.state.mirrorX = !this.state.mirrorX;
        this._markMaskDirty();
        this.syncPanelUI();
      };
    }

    const btnResetXform = document.getElementById('btn-stencil-reset-xform');
    if (btnResetXform) {
      btnResetXform.onclick = () => {
        const vc = this._viewportCenterWorld();
        this.state.x = vc.x;
        this.state.y = vc.y;
        this.state.scale = 1.0;
        this.state.rotation = 0;
        this.state.mirrorX = false;
        this.state.mirrorY = false;
        this._syncOutsideStaticCanvasMask(false);
        this._markMaskDirty();
        this.updateOverlayUI();
        this.syncPanelUI();
      };
    }

    const btnSelAlpha = document.getElementById('btn-stencil-sel-alpha');
    if (btnSelAlpha) {
      btnSelAlpha.onclick = () => this.summonSelectionFromAlpha();
    }

    const btnSelColorPick = document.getElementById('btn-stencil-sel-pick');
    if (btnSelColorPick) {
      btnSelColorPick.onclick = () => this.togglePickColorMode();
    }

    const inpPickColor = document.getElementById('input-stencil-pick-color');
    if (inpPickColor) {
      inpPickColor.oninput = (e) => {
        this.pickColorHex = e.target.value;
      };
      inpPickColor.onchange = (e) => {
        this.pickColorHex = e.target.value;
        if (this.state.overlayVisible) {
          this.summonSelectionByColor(this.pickColorHex, this.pickTolerance);
        }
      };
    }

    const btnSelColorRun = document.getElementById('btn-stencil-sel-color');
    if (btnSelColorRun) {
      btnSelColorRun.onclick = () => this.summonSelectionByColor(this.pickColorHex, this.pickTolerance);
    }

    const sliderTol = document.getElementById('slider-stencil-color-tol');
    if (sliderTol) {
      sliderTol.oninput = (e) => {
        this.pickTolerance = parseInt(e.target.value, 10) || 0;
        const tv = document.getElementById('val-stencil-color-tol');
        if (tv) tv.textContent = `${this.pickTolerance}%`;
      };
    }

    this.syncPanelUI();
  }

  syncPanelUI() {
    const grid = document.getElementById('stencil-lib-grid');
    if (grid) {
      grid.innerHTML = '';
      if (this.stencils.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'stencil-lib-empty';
        empty.textContent = 'SAVE XFORM OR IMPORT IMAGE';
        grid.appendChild(empty);
      } else {
        this.stencils.forEach((s) => {
          const item = document.createElement('button');
          item.type = 'button';
          item.className = 'stencil-swatch';
          const isSelected = s.id === this.state.activeId;
          const isOn = isSelected && this.state.overlayVisible;
          if (isSelected) item.classList.add('selected-stencil');
          if (isOn) item.classList.add('active-overlay');
          item.title = `${s.name} (${s.width}x${s.height}) — Click to toggle overlay`;
          const img = document.createElement('img');
          img.src = s.thumbUrl;
          img.alt = s.name;
          item.appendChild(img);
          item.onclick = () => this.selectStencil(s.id, true);
          grid.appendChild(item);
        });
      }
    }

    const active = this.getActiveStencil();
    const isOverlayOn = Boolean(active && this.state.overlayVisible);
    const btnLibToggle = document.getElementById('btn-stencil-library-toggle');
    const lblLibState = document.getElementById('stencil-lib-toggle-state');
    if (btnLibToggle) {
      btnLibToggle.classList.toggle('active-overlay', isOverlayOn);
    }
    if (lblLibState) {
      lblLibState.textContent = isOverlayOn ? 'ON' : 'OFF';
    }

    const btnAdvToggle = document.getElementById('btn-stencil-advanced-toggle');
    const advPanel = document.getElementById('stencil-advanced-panel');
    if (btnAdvToggle) {
      btnAdvToggle.classList.toggle('active-btn', !!this.advancedOpen);
      btnAdvToggle.textContent = this.advancedOpen ? 'ADVANCED ▾' : 'ADVANCED ▸';
    }
    if (advPanel) {
      advPanel.classList.toggle('hidden', !this.advancedOpen);
    }

    const btnAlpha = document.getElementById('btn-stencil-mode-alpha');
    const btnGrey = document.getElementById('btn-stencil-mode-grey');
    const btnOff = document.getElementById('btn-stencil-mode-off');
    if (btnOff) btnOff.classList.toggle('active-btn', !this.state.maskEnabled);
    if (btnAlpha) btnAlpha.classList.toggle('active-btn', this.state.maskEnabled && this.state.maskMode === 'alpha');
    if (btnGrey) btnGrey.classList.toggle('active-btn', this.state.maskEnabled && this.state.maskMode === 'greyscale');

    const btnSource = document.getElementById('btn-stencil-source');
    if (btnSource) {
      const lbl = this.state.maskSource === 'auto'
        ? `SRC:AUTO(${active ? (active.hasTransparentHoles ? 'A' : 'BW') : '-'})`
        : `SRC:${this.state.maskSource.toUpperCase()}`;
      btnSource.textContent = lbl;
    }

    const btnInvert = document.getElementById('btn-stencil-invert');
    if (btnInvert) btnInvert.classList.toggle('active-btn', !!this.state.invert);

    const btnOutside = document.getElementById('btn-stencil-outside');
    if (btnOutside) {
      btnOutside.textContent = this.state.outsideMode === 'blocked' ? 'OUT:BLOCKED' : 'OUT:OPEN';
      btnOutside.classList.toggle('active-btn', this.state.outsideMode === 'blocked');
    }

    const sliderOpacity = document.getElementById('slider-stencil-opacity');
    const valOpacity = document.getElementById('val-stencil-opacity');
    if (sliderOpacity) sliderOpacity.value = Math.round(this.state.overlayOpacity * 100);
    if (valOpacity) valOpacity.textContent = `${Math.round(this.state.overlayOpacity * 100)}%`;

    const sliderShield = document.getElementById('slider-stencil-shield');
    const valShield = document.getElementById('val-stencil-shield');
    if (sliderShield) sliderShield.value = this.state.shieldPad;
    if (valShield) valShield.textContent = `${this.state.shieldPad}px`;

    const btnMirrorX = document.getElementById('btn-stencil-mirror-x');
    if (btnMirrorX) btnMirrorX.classList.toggle('active-btn', !!this.state.mirrorX);

    const btnPick = document.getElementById('btn-stencil-sel-pick');
    if (btnPick) btnPick.classList.toggle('active-btn', !!this.pickingColor);

    const inpColor = document.getElementById('input-stencil-pick-color');
    if (inpColor) inpColor.value = this.pickColorHex;

    const sliderTol = document.getElementById('slider-stencil-color-tol');
    const valTol = document.getElementById('val-stencil-color-tol');
    if (sliderTol) sliderTol.value = this.pickTolerance;
    if (valTol) valTol.textContent = `${this.pickTolerance}%`;
  }
}
