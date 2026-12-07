import { LAYERS_COUNT } from './constants.js';
import { isCanvasEmpty, isMobileDevice } from './colorUtils.js';
import { captureLayerSnapshot, restoreBackupToLayer } from './engine/backupPool.js';
import { stopSumiSimLoop, updateSumiActiveSolversUI } from './tools/sumiPaint.js';
import { canvasToBlobAsync, canvasToDataURLAsync, decodeChunkData } from './projectManager.js';

const SLOT_COUNT = 8;
const THUMB_SIZE = 144;
const CARD_W = 134;
const CARD_H = 134;
const COL_GAP_X = 76;
const ROW_GAP_Y = 26;

const TREE_ICON_SVG = `<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter"><rect x="1.5" y="5.5" width="4" height="5" fill="currentColor" stroke="none"/><rect x="10.5" y="1.5" width="4" height="4" fill="none"/><rect x="10.5" y="10.5" width="4" height="4" fill="none"/><path d="M5.5 8H8M8 3.5V12.5M8 3.5H10.5M8 12.5H10.5"/></svg>`;

function createEmptyTreeState() {
  return {
    nodes: new Map(),
    rootId: null,
    headId: null,
    nextSeq: 1,
    slots: new Array(SLOT_COUNT).fill(null)
  };
}

function cloneTreeMeta(tree) {
  const nodes = new Map();
  if (tree && tree.nodes) {
    tree.nodes.forEach((node, id) => {
      nodes.set(id, { ...node, chunks: null });
    });
  }
  return {
    nodes,
    rootId: tree?.rootId || null,
    headId: tree?.headId || null,
    nextSeq: tree?.nextSeq || 1,
    slots: Array.isArray(tree?.slots) ? tree.slots.slice(0, SLOT_COUNT) : new Array(SLOT_COUNT).fill(null)
  };
}

function makeThumbFromEngineLayer(engine, layerIndex) {
  const size = THUMB_SIZE;
  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = size;
  thumbCanvas.height = size;
  const tctx = thumbCanvas.getContext('2d');

  // Subtle neutral grid paper backdrop so dark and light strokes remain legible
  tctx.fillStyle = '#f2f1ed';
  tctx.fillRect(0, 0, size, size);
  tctx.fillStyle = '#e5e3dc';
  const tile = 12;
  for (let y = 0; y < size; y += tile) {
    for (let x = ((y / tile) % 2) * tile; x < size; x += tile * 2) {
      tctx.fillRect(x, y, tile, tile);
    }
  }

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const nonEmptyEntries = [];

  if (engine && engine.chunks) {
    engine.chunks.forEach((chunk, chunkId) => {
      if (!chunk || !chunk.canvases) return;
      if (chunk.isEmpty && chunk.isEmpty[layerIndex]) return;
      const src = chunk.canvases[layerIndex];
      if (!src || src.width <= 0 || src.height <= 0) return;
      if (isCanvasEmpty(src)) {
        chunk.isEmpty[layerIndex] = true;
        return;
      }
      let lx, ly;
      if (engine.isStatic) {
        lx = -engine.staticWidth / 2;
        ly = -engine.staticHeight / 2;
      } else {
        const [cx, cy] = chunkId.split(',').map(Number);
        if (!Number.isFinite(cx) || !Number.isFinite(cy)) return;
        lx = cx * engine.chunkSize;
        ly = cy * engine.chunkSize;
      }
      const w = chunk.width || src.width || engine.chunkSize;
      const h = chunk.height || src.height || engine.chunkSize;
      minX = Math.min(minX, lx);
      minY = Math.min(minY, ly);
      maxX = Math.max(maxX, lx + w);
      maxY = Math.max(maxY, ly + h);
      nonEmptyEntries.push({ canvas: src, lx, ly, w, h });
    });
  }

  const chunkCount = nonEmptyEntries.length;
  const isEmpty = chunkCount === 0;
  let worldW = 0;
  let worldH = 0;

  if (engine && engine.isStatic) {
    minX = -engine.staticWidth / 2;
    minY = -engine.staticHeight / 2;
    maxX = engine.staticWidth / 2;
    maxY = engine.staticHeight / 2;
  }

  if (minX < Infinity && maxX > minX && maxY > minY) {
    worldW = Math.round(maxX - minX);
    worldH = Math.round(maxY - minY);
    if (!isEmpty) {
      const pad = 6;
      const avail = size - pad * 2;
      const scale = Math.min(avail / worldW, avail / worldH);
      tctx.save();
      tctx.translate(size / 2, size / 2);
      tctx.scale(scale, scale);
      tctx.translate(-(minX + worldW / 2), -(minY + worldH / 2));

      for (let i = 0; i < nonEmptyEntries.length; i++) {
        const e = nonEmptyEntries[i];
        tctx.drawImage(e.canvas, e.lx, e.ly, e.w, e.h);
      }
      tctx.restore();
    }
  }

  // Compute fast structural content signature (32-bit FNV-1a over 16x16 downsampled pixels + chunk count)
  let sig = 'empty';
  if (!isEmpty) {
    const sigCv = document.createElement('canvas');
    sigCv.width = 16;
    sigCv.height = 16;
    const sctx = sigCv.getContext('2d', { willReadFrequently: true });
    sctx.drawImage(thumbCanvas, 0, 0, 16, 16);
    const data = sctx.getImageData(0, 0, 16, 16).data;
    let hash = 2166136261 >>> 0;
    for (let i = 0; i < data.length; i++) {
      hash ^= data[i];
      hash = Math.imul(hash, 16777619) >>> 0;
    }
    sigCv.width = 1;
    sigCv.height = 1;
    sig = `${chunkCount}:${worldW}x${worldH}:${hash.toString(16)}`;
  }

  let thumbUrl = '';
  try {
    thumbUrl = thumbCanvas.toDataURL('image/png');
  } catch (_) {}

  thumbCanvas.width = 1;
  thumbCanvas.height = 1;

  return { thumbUrl, width: worldW, height: worldH, chunkCount, isEmpty, signature: sig };
}

function formatTimeShort(ts) {
  if (!ts) return '';
  try {
    const d = new Date(ts);
    const hh = String(d.getHours()).padStart(2, '0');
    const mm = String(d.getMinutes()).padStart(2, '0');
    return `${hh}:${mm}`;
  } catch (_) {
    return '';
  }
}

export class LayerVersionManager {
  constructor(app) {
    this.app = app;
    this.trees = new Map(); // layerIndex (1..3) -> LayerTree
    this.stripEl = null;
    this.isOpen = false;
    this.modalLayer = 2;
    this.staged = null;
    this.preModalSnapshot = null;
    this.selectedNodeId = null;
    this.pendingLoadNodeId = null;
    this.modalUndoStack = [];
    this.modalRedoStack = [];
    this.panX = 48;
    this.panY = 48;
    this.zoom = 1.0;
    this._saveTimer = null;
    this._isSaving = false;
    this._savePromise = null;
    this._dirtyPersist = false;
    this._loadGen = 0;
    this._boundModalEvents = false;
    this._renderedPositions = new Map();
    this._dirtyActiveLayers = new Set();
    this._syncTimers = new Map();
    this._pendingNodeSaves = new Set();
    this._isRestoring = false;

    for (let i = 1; i < LAYERS_COUNT; i++) {
      this.trees.set(i, createEmptyTreeState());
    }
  }

  get engine() {
    return this.app.engine;
  }

  _getTree(layerIndex) {
    if (!this.trees.has(layerIndex)) {
      this.trees.set(layerIndex, createEmptyTreeState());
    }
    return this.trees.get(layerIndex);
  }

  _disposeChunksMap(chunksMap) {
    if (!chunksMap) return;
    chunksMap.forEach((entry) => {
      if (entry && entry.canvas) {
        entry.canvas.width = 1;
        entry.canvas.height = 1;
        entry.canvas = null;
      }
    });
    chunksMap.clear();
  }

  _isNodeReferencedInHistory(node) {
    if (!node || !this.engine) return false;
    const stacks = [this.engine.history, this.engine.redoStack];
    for (let s = 0; s < stacks.length; s++) {
      const stack = stacks[s];
      if (!Array.isArray(stack)) continue;
      for (let i = 0; i < stack.length; i++) {
        const snap = stack[i]?.layerVersionSnapshot;
        const nodes = snap?.tree?.nodes;
        if (nodes && nodes.has(node.id)) {
          return true;
        }
      }
    }
    return false;
  }

  _ensureDefaultSlot(layerIndex) {
    if (!this.engine || !layerIndex || layerIndex <= 0 || layerIndex >= LAYERS_COUNT) return;
    const tree = this._getTree(layerIndex);
    if (tree.nodes.size === 0) {
      const node = this._createNodeFromCurrentLayer(layerIndex, tree, null);
      tree.slots[0] = node.id;
      tree.headId = node.id;
    }
  }

  markLayerDirty(layerIndex) {
    if (!this.engine || !layerIndex || layerIndex <= 0 || layerIndex >= LAYERS_COUNT) return;
    if (this.engine._isLoadingProject || this.engine._suppressLayerVersionSync) return;
    this._dirtyActiveLayers.add(layerIndex);
    const tree = this._getTree(layerIndex);
    const headNode = tree.headId ? tree.nodes.get(tree.headId) : null;
    if (headNode) {
      headNode.dirtySave = true;
    }
  }

  markAllLayersDirty() {
    for (let l = 1; l < LAYERS_COUNT; l++) {
      const tree = this._getTree(l);
      if (l === this.engine?.activeLayer || tree.nodes.size > 0) {
        this.markLayerDirty(l);
      }
    }
  }

  syncIfDirty(layerIndex) {
    if (!layerIndex || layerIndex <= 0 || layerIndex >= LAYERS_COUNT) return;
    if (this._dirtyActiveLayers.has(layerIndex)) {
      this._syncActiveHeadNow(layerIndex);
    }
  }

  _syncActiveHeadNow(layerIndex, options = {}) {
    if (!this.engine || !layerIndex || layerIndex <= 0 || layerIndex >= LAYERS_COUNT) return null;
    const existingTimer = this._syncTimers.get(layerIndex);
    if (existingTimer) {
      clearTimeout(existingTimer);
      this._syncTimers.delete(layerIndex);
    }
    this._dirtyActiveLayers.delete(layerIndex);

    const tree = this._getTree(layerIndex);
    if (tree.nodes.size === 0) {
      this._ensureDefaultSlot(layerIndex);
      const rootNode = tree.headId ? tree.nodes.get(tree.headId) : null;
      if (rootNode && !rootNode.isEmpty) {
        this._dirtyPersist = true;
      }
      if (this.engine.activeLayer === layerIndex) {
        this.renderQuickStrip();
      }
      return rootNode?._pendingSave || null;
    }

    const headId = tree.headId;
    if (!headId || !tree.nodes.has(headId)) return null;
    const prevNode = tree.nodes.get(headId);

    const meta = makeThumbFromEngineLayer(this.engine, layerIndex);
    if (meta.signature === prevNode.signature && meta.isEmpty === prevNode.isEmpty && !prevNode.dirtySave && prevNode.chunksSaved) {
      return prevNode._pendingSave || null;
    }

    const updatedNode = {
      ...prevNode,
      updatedAt: Date.now(),
      width: meta.width,
      height: meta.height,
      thumbUrl: meta.thumbUrl,
      chunkCount: meta.chunkCount,
      isEmpty: meta.isEmpty,
      signature: meta.signature,
      chunks: null,
      dirtySave: !meta.isEmpty,
      chunksSaved: meta.isEmpty ? true : !!prevNode.chunksSaved
    };
    tree.nodes.set(headId, updatedNode);

    if (prevNode.chunks) {
      this._disposeChunksMap(prevNode.chunks);
      prevNode.chunks = null;
    }

    let persistPromise = null;
    if (!options.deferPersist && this.app?.storage && !updatedNode.isEmpty) {
      persistPromise = this._captureAndPersistLiveNode(updatedNode, layerIndex, this.app.currentProjectId || 'default');
    } else if (updatedNode.isEmpty && this.app?.storage) {
      persistPromise = this._deleteNodeStorage(updatedNode.id, this.app.currentProjectId || 'default');
    }

    if (this.engine.activeLayer === layerIndex) {
      this.renderQuickStrip();
    }
    this._dirtyPersist = true;
    return persistPromise;
  }

  // -------------------------------------------------------------
  // QUICK-ACCESS STRIP (MOUNTED DIRECTLY BELOW ACTIVE PAINT LAYER)
  // -------------------------------------------------------------

  ensureQuickStripMounted(options = {}) {
    const layerStack = document.getElementById('layer-stack');
    if (!layerStack) return;

    if (!this.stripEl) {
      this.stripEl = document.createElement('div');
      this.stripEl.id = 'layer-version-strip';
      this.stripEl.className = 'layer-version-strip hidden';
    }

    const activeLayer = this.engine ? this.engine.activeLayer : 0;
    if (!activeLayer || activeLayer <= 0) {
      if (this.stripEl.parentNode) {
        this.stripEl.parentNode.removeChild(this.stripEl);
      }
      this.stripEl.classList.add('hidden');
      return;
    }

    if (!this.engine._isLoadingProject || options.allowDefaultInit) {
      this._ensureDefaultSlot(activeLayer);
    }

    const activeBtn = document.getElementById(`layer-btn-${activeLayer}`);
    const activeItem = activeBtn?.parentElement;
    if (!activeItem || activeItem.parentNode !== layerStack) {
      this.stripEl.classList.add('hidden');
      return;
    }

    if (activeItem.nextSibling !== this.stripEl) {
      layerStack.insertBefore(this.stripEl, activeItem.nextSibling);
    }
    this.stripEl.classList.remove('hidden');
    this.renderQuickStrip();
  }

  renderQuickStrip() {
    if (!this.stripEl || !this.engine) return;
    const activeLayer = this.engine.activeLayer;
    if (!activeLayer || activeLayer <= 0) {
      this.stripEl.classList.add('hidden');
      return;
    }
    this.stripEl.classList.remove('hidden');

    const tree = this._getTree(activeLayer);
    this.stripEl.innerHTML = '';

    // Square #0: Branches / Version Tree Modal trigger (sits directly under left color-correction bar)
    const treeBtn = document.createElement('button');
    treeBtn.type = 'button';
    treeBtn.className = 'lv-cell lv-tree-btn';
    if (this.isOpen && this.modalLayer === activeLayer) {
      treeBtn.classList.add('is-open');
    }
    if (tree.nodes.size > 0) {
      treeBtn.classList.add('has-nodes');
    }
    treeBtn.title = `Open Branch Tree (Paint ${activeLayer}) — ${tree.nodes.size} versions`;
    treeBtn.setAttribute('aria-label', `Open Version Branches for Paint ${activeLayer}`);
    treeBtn.innerHTML = TREE_ICON_SVG;
    treeBtn.onclick = (e) => {
      e.stopPropagation();
      this.openModal(activeLayer);
    };
    this.stripEl.appendChild(treeBtn);

    // Squares #1..#8: Quick-Access Version Slots
    for (let idx = 0; idx < SLOT_COUNT; idx++) {
      const nodeId = tree.slots[idx];
      const node = nodeId ? tree.nodes.get(nodeId) : null;
      const slotBtn = document.createElement('button');
      slotBtn.type = 'button';
      slotBtn.className = 'lv-cell lv-slot-btn';

      if (node) {
        slotBtn.classList.add('is-filled');
        if (tree.headId === node.id) {
          slotBtn.classList.add('is-active-head');
        }
        slotBtn.title = `${node.label} · Slot ${idx + 1} (Click to restore · Right-click to inspect branch)`;
        if (node.thumbUrl) {
          const img = document.createElement('img');
          img.src = node.thumbUrl;
          img.alt = node.label;
          img.draggable = false;
          slotBtn.appendChild(img);
        } else {
          const dot = document.createElement('span');
          dot.className = 'lv-slot-empty-dot';
          slotBtn.appendChild(dot);
        }
        slotBtn.onclick = (e) => {
          e.stopPropagation();
          this.restoreFromSlot(activeLayer, idx);
        };
        slotBtn.oncontextmenu = (e) => {
          e.preventDefault();
          e.stopPropagation();
          this.openModal(activeLayer, node.id);
        };
      } else {
        slotBtn.classList.add('is-empty');
        slotBtn.title = `Branch current Paint ${activeLayer} into Slot ${idx + 1}`;
        slotBtn.onclick = (e) => {
          e.stopPropagation();
          this.branchIntoSlot(activeLayer, idx);
        };
      }

      this.stripEl.appendChild(slotBtn);
    }
  }

  // -------------------------------------------------------------
  // GPU / CANVAS SYNCHRONIZATION & LAYER SNAPSHOT HELPERS
  // -------------------------------------------------------------

  _flushActiveSolversAndSelection(layerIndex) {
    const engine = this.engine;
    if (!engine) return;

    if (engine.floatingSelection) {
      engine._applySelection?.();
    }
    if (engine.invalidateLiquifySession) {
      engine.invalidateLiquifySession();
    }

    const sumiSolver = engine.gpuRenderer?.sumiSolver;
    const oilSolver = engine.gpuRenderer?.oilSolver;
    if (sumiSolver && sumiSolver.active) {
      stopSumiSimLoop(engine);
      engine.flushPendingGpuCommits?.({ keepSumiSession: true });
      sumiSolver.stopAndFullDry?.(engine, sumiSolver.lastParams || {});
      updateSumiActiveSolversUI(engine);
    } else {
      engine.flushPendingGpuCommits?.();
    }

    if (oilSolver && oilSolver.active && oilSolver.cancel) {
      oilSolver.cancel(engine);
    }

    if (engine.clearAllOffscreenCanvases) {
      engine.clearAllOffscreenCanvases();
    }

    if (layerIndex && this.app.layerColorController?.isOpen) {
      this.app.layerColorController.cancel();
    }
  }

  async _captureAndPersistLiveNode(node, layerIndex, projId) {
    const engine = this.engine;
    const storage = this.app?.storage;
    if (!engine || !storage || !node) return;
    const targetProj = projId || this.app.currentProjectId || 'default';
    const useDataUrl = !!storage.isFallback;

    const p = (async () => {
      if (node.isEmpty) {
        await storage.deleteSetting(`lv_node_${node.id}`, targetProj).catch(() => {});
        node.chunksSaved = true;
        node.dirtySave = false;
        node.chunks = null;
        return;
      }

      const serializedChunks = [];
      const tasks = [];
      engine.chunks.forEach((chunk, chunkId) => {
        if (!chunk || !chunk.canvases) return;
        if (chunk.isEmpty && chunk.isEmpty[layerIndex]) return;
        const src = chunk.canvases[layerIndex];
        if (!src || src.width <= 0 || src.height <= 0) return;
        if (isCanvasEmpty(src)) {
          chunk.isEmpty[layerIndex] = true;
          return;
        }
        tasks.push({ chunkId, canvas: src, width: src.width, height: src.height });
      });

      for (let i = 0; i < tasks.length; i++) {
        const item = tasks[i];
        let payload = null;
        if (useDataUrl) {
          payload = await canvasToDataURLAsync(item.canvas, 'image/png');
        } else {
          payload = (await canvasToBlobAsync(item.canvas, 'image/png')) || (await canvasToDataURLAsync(item.canvas, 'image/png'));
        }
        if (payload) {
          serializedChunks.push({
            chunkId: item.chunkId,
            width: item.width,
            height: item.height,
            data: payload
          });
        }
      }

      if (serializedChunks.length === 0) {
        await storage.deleteSetting(`lv_node_${node.id}`, targetProj).catch(() => {});
      } else {
        await storage.saveSetting(`lv_node_${node.id}`, { version: 1, chunks: serializedChunks }, targetProj, true);
      }
      node.chunksSaved = true;
      node.dirtySave = false;
      node.chunks = null;
    })();

    node._pendingSave = p;
    this._pendingNodeSaves.add(p);
    try {
      await p;
    } finally {
      this._pendingNodeSaves.delete(p);
      if (node._pendingSave === p) node._pendingSave = null;
    }
  }

  async _deleteNodeStorage(nodeId, projId) {
    if (!this.app?.storage || !nodeId) return;
    const targetProj = projId || this.app.currentProjectId || 'default';
    await this.app.storage.deleteSetting(`lv_node_${nodeId}`, targetProj).catch(() => {});
  }

  async _loadNodeBitmapsFromStorage(node, projId) {
    const bitmaps = new Map();
    if (!node || node.isEmpty || !this.app?.storage) return bitmaps;
    if (node._pendingSave) {
      try { await node._pendingSave; } catch (_) {}
    }
    const targetProj = projId || this.app.currentProjectId || 'default';
    const rec = await this.app.storage.loadSetting(`lv_node_${node.id}`, targetProj);
    if (!rec || !Array.isArray(rec.chunks)) return bitmaps;

    for (let i = 0; i < rec.chunks.length; i++) {
      const sc = rec.chunks[i];
      if (!sc || !sc.chunkId || !sc.data) continue;
      const bmp = await decodeChunkData(sc.data);
      if (bmp) {
        bitmaps.set(sc.chunkId, {
          bmp,
          width: sc.width || bmp.width || 1024,
          height: sc.height || bmp.height || 1024
        });
      }
    }
    return bitmaps;
  }

  _disposeBitmapsMap(bitmapsMap) {
    if (!bitmapsMap) return;
    bitmapsMap.forEach((entry) => {
      if (entry && entry.bmp && typeof entry.bmp.close === 'function') {
        try { entry.bmp.close(); } catch (_) {}
      }
    });
    bitmapsMap.clear();
  }

  _createNodeFromCurrentLayer(layerIndex, tree, parentId = null) {
    const meta = makeThumbFromEngineLayer(this.engine, layerIndex);
    const seq = tree.nextSeq++;
    const id = `v${seq}_${Date.now().toString(36)}`;
    const validParent = (parentId && tree.nodes.has(parentId))
      ? parentId
      : (tree.headId && tree.nodes.has(tree.headId) ? tree.headId : null);

    const node = {
      id,
      seq,
      label: `V${seq}`,
      parentId: validParent,
      createdAt: Date.now(),
      width: meta.width,
      height: meta.height,
      thumbUrl: meta.thumbUrl,
      chunkCount: meta.chunkCount,
      isEmpty: meta.isEmpty,
      signature: meta.signature,
      chunks: null,
      chunksSaved: meta.isEmpty,
      dirtySave: !meta.isEmpty,
      _pendingSave: null
    };

    tree.nodes.set(id, node);
    if (!tree.rootId) {
      tree.rootId = id;
    }

    if (!node.isEmpty && this.app?.storage) {
      this._captureAndPersistLiveNode(node, layerIndex, this.app.currentProjectId || 'default');
    }
    return node;
  }

  async _applyNodePixelsToLayer(layerIndex, node, projId) {
    const engine = this.engine;
    if (!engine || !node) return new Map();

    const gen = this._loadGen;
    const bitmaps = await this._loadNodeBitmapsFromStorage(node, projId);
    if (gen !== this._loadGen) {
      this._disposeBitmapsMap(bitmaps);
      return null;
    }

    const undoChunks = new Map();

    try {
      // Ensure every chunk referenced by target node exists in engine.chunks
      bitmaps.forEach((_, chunkId) => {
        if (!engine.chunks.has(chunkId)) {
          const [cx, cy] = chunkId.split(',').map(Number);
          if (Number.isFinite(cx) && Number.isFinite(cy) && engine._getChunk) {
            engine._getChunk(cx, cy);
          }
        }
      });

      engine.chunks.forEach((chunk, chunkId) => {
        if (!chunk || !chunk.ctxs || !chunk.canvases) return;
        const targetEntry = bitmaps.get(chunkId);
        const wasCurrentlyEmpty = !!(chunk.isEmpty && chunk.isEmpty[layerIndex]);

        // Skip chunks empty both now and in target version
        if (wasCurrentlyEmpty && !targetEntry) return;

        const backup = captureLayerSnapshot(engine, chunk, layerIndex, {
          willReadFrequently: !isMobileDevice,
          needCanvas: true
        });
        undoChunks.set(chunkId, backup);

        const dstCanvas = chunk.canvases[layerIndex];
        const dstCtx = chunk.ctxs[layerIndex];
        if (!dstCanvas || !dstCtx) return;

        dstCtx.save();
        dstCtx.globalCompositeOperation = 'source-over';
        dstCtx.globalAlpha = 1.0;
        dstCtx.clearRect(0, 0, dstCanvas.width, dstCanvas.height);

        if (targetEntry && targetEntry.bmp) {
          dstCtx.drawImage(targetEntry.bmp, 0, 0, dstCanvas.width, dstCanvas.height);
          chunk.isEmpty[layerIndex] = false;
        } else {
          chunk.isEmpty[layerIndex] = true;
        }
        dstCtx.restore();

        if (chunk.gpuDirty) chunk.gpuDirty[layerIndex] = true;
        if (chunk.gpuDirtyRects) chunk.gpuDirtyRects[layerIndex] = null;
        engine._markDirty?.(chunkId, layerIndex, false);
      });
    } finally {
      this._disposeBitmapsMap(bitmaps);
    }

    return undoChunks;
  }

  // -------------------------------------------------------------
  // QUICK STRIP ACTIONS (BRANCH & RESTORE)
  // -------------------------------------------------------------

  branchIntoSlot(layerIndex, slotIdx) {
    if (!this.engine || layerIndex <= 0 || slotIdx < 0 || slotIdx >= SLOT_COUNT || this._isRestoring) return;
    this._flushActiveSolversAndSelection(layerIndex);
    this._ensureDefaultSlot(layerIndex);
    if (this._dirtyActiveLayers.has(layerIndex)) {
      this._syncActiveHeadNow(layerIndex);
    }

    const tree = this._getTree(layerIndex);
    const prevSnapshot = this.captureHistorySnapshot(layerIndex);
    const parentId = (tree.headId && tree.nodes.has(tree.headId)) ? tree.headId : null;
    const node = this._createNodeFromCurrentLayer(layerIndex, tree, parentId);
    tree.slots[slotIdx] = node.id;
    tree.headId = node.id;

    this.engine._pushHistory({
      type: 'layer_version_change',
      layerIndex,
      chunks: new Map(),
      layerVersionSnapshot: prevSnapshot
    });
    this.engine._clearStack(this.engine.redoStack);

    this.renderQuickStrip();
    this._schedulePersist();
    this.app._status?.(`PAINT ${layerIndex}: BRANCHED ${node.label} -> SLOT ${slotIdx + 1}`);
  }

  async restoreFromSlot(layerIndex, slotIdx) {
    if (!this.engine || layerIndex <= 0 || slotIdx < 0 || slotIdx >= SLOT_COUNT || this._isRestoring) return;
    const tree = this._getTree(layerIndex);
    const nodeId = tree.slots[slotIdx];
    const node = nodeId ? tree.nodes.get(nodeId) : null;
    if (!node) return;

    this._isRestoring = true;
    const projId = this.app?.currentProjectId || 'default';
    const gen = this._loadGen;

    try {
      this._flushActiveSolversAndSelection(layerIndex);

      if (tree.headId === node.id) {
        this.renderQuickStrip();
        this.app._status?.(`PAINT ${layerIndex}: ${node.label} ACTIVE (SLOT ${slotIdx + 1})`);
        return;
      }

      this.app._status?.(`LOADING ${node.label}...`);
      if (this._dirtyActiveLayers.has(layerIndex)) {
        const pSync = this._syncActiveHeadNow(layerIndex);
        if (pSync) await pSync;
      } else {
        const headNode = tree.headId ? tree.nodes.get(tree.headId) : null;
        if (headNode && headNode._pendingSave) {
          await headNode._pendingSave;
        } else if (headNode && headNode.dirtySave && !headNode.isEmpty) {
          await this._captureAndPersistLiveNode(headNode, layerIndex, projId);
        }
      }
      if (gen !== this._loadGen) return;

      const prevSnapshot = this.captureHistorySnapshot(layerIndex);
      const undoChunks = await this._applyNodePixelsToLayer(layerIndex, node, projId);
      if (!undoChunks || gen !== this._loadGen) return;

      tree.headId = node.id;

      this.engine._pushHistory({
        type: 'layer_version_change',
        layerIndex,
        chunks: undoChunks,
        layerVersionSnapshot: prevSnapshot
      });
      this.engine._clearStack(this.engine.redoStack);

      this.engine._updateSelectionPreview?.();
      this.engine.refresh?.();
      this.engine._suppressLayerVersionSync = true;
      try {
        this.engine.onDrawEnd?.();
      } finally {
        this.engine._suppressLayerVersionSync = false;
      }
      this.renderQuickStrip();
      this._dirtyPersist = true;
      if (this.app?.autosaveEnabled) this.app._triggerAutoSave?.();
      this.app._status?.(`PAINT ${layerIndex}: RESTORED ${node.label} (SLOT ${slotIdx + 1})`);
    } finally {
      this._isRestoring = false;
    }
  }

  // -------------------------------------------------------------
  // UNDO / REDO SNAPSHOT HELPERS (CALLED BY history.js)
  // -------------------------------------------------------------

  captureHistorySnapshot(layerIndex) {
    const tree = this._getTree(layerIndex);
    return {
      layerIndex,
      tree: cloneTreeMeta(tree)
    };
  }

  applyHistorySnapshot(snapshot) {
    if (!snapshot || !snapshot.layerIndex || !snapshot.tree) return;
    const layerIndex = snapshot.layerIndex;
    this.trees.set(layerIndex, cloneTreeMeta(snapshot.tree));

    if (this.isOpen && this.modalLayer === layerIndex) {
      this.staged = cloneTreeMeta(snapshot.tree);
      if (this.selectedNodeId && !this.staged.nodes.has(this.selectedNodeId)) {
        this.selectedNodeId = this.staged.headId || this.staged.rootId || null;
      }
      this._renderModalAll();
    }

    this.ensureQuickStripMounted();
    this._dirtyPersist = true;
    if (this.app?.autosaveEnabled) this.app._triggerAutoSave?.();
  }

  // -------------------------------------------------------------
  // MODAL BRANCH GRAPH & SETTINGS WINDOW
  // -------------------------------------------------------------

  _bindModalEventsOnce() {
    if (this._boundModalEvents) return;
    const modal = document.getElementById('modal-layer-branches');
    if (!modal) return;
    this._boundModalEvents = true;

    const btnClose = document.getElementById('btn-close-layer-branches');
    const btnCancel = document.getElementById('btn-lb-cancel');
    const btnApply = document.getElementById('btn-lb-apply');
    const btnSnapshot = document.getElementById('btn-lb-snapshot-branch');
    const btnFit = document.getElementById('btn-lb-fit');
    const btnZoomIn = document.getElementById('btn-lb-zoom-in');
    const btnZoomOut = document.getElementById('btn-lb-zoom-out');
    const btnModalUndo = document.getElementById('btn-lb-undo');
    const btnModalRedo = document.getElementById('btn-lb-redo');
    const btnLoadTarget = document.getElementById('btn-lb-load-version');
    const btnDeleteNode = document.getElementById('btn-lb-delete-node');
    const btnClearDups = document.getElementById('btn-lb-clear-dups');
    const btnUnpinSelected = document.getElementById('btn-lb-unpin-node');
    const stageEl = document.getElementById('lb-graph-stage');

    if (btnClose) btnClose.onclick = () => this.cancelModal();
    if (btnCancel) btnCancel.onclick = () => this.cancelModal();
    if (btnApply) btnApply.onclick = () => this.applyModal();

    if (btnSnapshot) {
      btnSnapshot.onclick = () => {
        if (!this.staged) return;
        this._pushModalUndo();
        const parentId = (this.selectedNodeId && this.staged.nodes.has(this.selectedNodeId))
          ? this.selectedNodeId
          : (this.staged.headId && this.staged.nodes.has(this.staged.headId) ? this.staged.headId : null);
        const node = this._createNodeFromCurrentLayer(this.modalLayer, this.staged, parentId);
        this.staged.headId = node.id;
        // Auto-assign first open slot if one exists for quick convenience
        const freeSlot = this.staged.slots.indexOf(null);
        if (freeSlot !== -1) {
          this.staged.slots[freeSlot] = node.id;
        }
        this.selectedNodeId = node.id;
        this._renderModalAll();
        this._fitTreeViewIfNeeded(true);
      };
    }

    if (btnFit) btnFit.onclick = () => this._fitTreeViewIfNeeded(true);
    if (btnZoomIn) btnZoomIn.onclick = () => this._zoomAroundCenter(1.2);
    if (btnZoomOut) btnZoomOut.onclick = () => this._zoomAroundCenter(1 / 1.2);
    if (btnModalUndo) btnModalUndo.onclick = () => this.undoInModal();
    if (btnModalRedo) btnModalRedo.onclick = () => this.redoInModal();

    if (btnLoadTarget) {
      btnLoadTarget.onclick = () => {
        if (!this.staged || !this.selectedNodeId || !this.staged.nodes.has(this.selectedNodeId)) return;
        this._pushModalUndo();
        if (this.pendingLoadNodeId === this.selectedNodeId) {
          this.pendingLoadNodeId = null;
        } else {
          this.pendingLoadNodeId = this.selectedNodeId;
        }
        this._renderModalAll();
      };
    }

    if (btnDeleteNode) {
      btnDeleteNode.onclick = () => this._deleteSelectedNodeInModal();
    }

    if (btnClearDups) {
      btnClearDups.onclick = () => this._clearDuplicateSlotsInModal();
    }

    if (btnUnpinSelected) {
      btnUnpinSelected.onclick = () => {
        if (!this.staged || !this.selectedNodeId) return;
        const hasAny = this.staged.slots.some(id => id === this.selectedNodeId);
        if (!hasAny) return;
        this._pushModalUndo();
        for (let i = 0; i < SLOT_COUNT; i++) {
          if (this.staged.slots[i] === this.selectedNodeId) {
            this.staged.slots[i] = null;
          }
        }
        this._renderModalAll();
      };
    }

    // Pan & Zoom on graph viewport
    if (stageEl) {
      let dragging = false;
      let startX = 0;
      let startY = 0;
      let origPanX = 0;
      let origPanY = 0;

      stageEl.addEventListener('pointerdown', (e) => {
        if (e.target.closest('.lb-node-card, .lb-top-slot-btn, button')) return;
        dragging = true;
        startX = e.clientX;
        startY = e.clientY;
        origPanX = this.panX;
        origPanY = this.panY;
        stageEl.classList.add('is-panning');
        try { stageEl.setPointerCapture(e.pointerId); } catch (_) {}
      });

      stageEl.addEventListener('pointermove', (e) => {
        if (!dragging) return;
        this.panX = origPanX + (e.clientX - startX);
        this.panY = origPanY + (e.clientY - startY);
        this._applyGraphTransform();
      });

      const stopPan = (e) => {
        if (!dragging) return;
        dragging = false;
        stageEl.classList.remove('is-panning');
        try {
          if (e && e.pointerId !== undefined && stageEl.hasPointerCapture?.(e.pointerId)) {
            stageEl.releasePointerCapture(e.pointerId);
          }
        } catch (_) {}
      };
      stageEl.addEventListener('pointerup', stopPan);
      stageEl.addEventListener('pointercancel', stopPan);

      stageEl.addEventListener('wheel', (e) => {
        e.preventDefault();
        const rect = stageEl.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
        const nextZoom = Math.max(0.28, Math.min(2.2, this.zoom * factor));
        const ratio = nextZoom / this.zoom;
        this.panX = mx - (mx - this.panX) * ratio;
        this.panY = my - (my - this.panY) * ratio;
        this.zoom = nextZoom;
        this._applyGraphTransform();
      }, { passive: false });
    }
  }

  openModal(layerIndex, focusNodeId = null) {
    if (!this.engine || layerIndex <= 0) return;
    this._bindModalEventsOnce();
    this._flushActiveSolversAndSelection(layerIndex);
    this._ensureDefaultSlot(layerIndex);
    if (this._dirtyActiveLayers.has(layerIndex)) {
      this._syncActiveHeadNow(layerIndex);
    }

    const modal = document.getElementById('modal-layer-branches');
    if (!modal) return;

    this.app._pauseAutosaveForModal = true;
    this.isOpen = true;
    this.modalLayer = layerIndex;
    this.preModalSnapshot = this.captureHistorySnapshot(layerIndex);
    this.staged = cloneTreeMeta(this._getTree(layerIndex));
    this.modalUndoStack = [];
    this.modalRedoStack = [];
    this.pendingLoadNodeId = null;

    if (focusNodeId && this.staged.nodes.has(focusNodeId)) {
      this.selectedNodeId = focusNodeId;
    } else if (this.staged.headId && this.staged.nodes.has(this.staged.headId)) {
      this.selectedNodeId = this.staged.headId;
    } else if (this.staged.rootId && this.staged.nodes.has(this.staged.rootId)) {
      this.selectedNodeId = this.staged.rootId;
    } else {
      const firstKey = this.staged.nodes.keys().next().value || null;
      this.selectedNodeId = firstKey;
    }

    const titleEl = document.getElementById('lb-modal-title');
    if (titleEl) {
      titleEl.innerText = `LAYER BRANCHES // PAINT ${layerIndex}`;
    }

    modal.style.left = '50%';
    modal.style.top = '50%';
    modal.style.transform = 'translate(-50%, -50%)';
    modal.classList.remove('hidden');

    this._renderModalAll();
    requestAnimationFrame(() => {
      this._fitTreeViewIfNeeded(true);
    });
    this.renderQuickStrip();
  }

  cancelModal() {
    if (!this.isOpen) return;
    const modal = document.getElementById('modal-layer-branches');
    if (modal) modal.classList.add('hidden');
    this.isOpen = false;
    this.staged = null;
    this.preModalSnapshot = null;
    this.pendingLoadNodeId = null;
    this.modalUndoStack = [];
    this.modalRedoStack = [];
    this.app._pauseAutosaveForModal = false;
    this.renderQuickStrip();
  }

  async applyModal() {
    if (!this.isOpen || !this.staged || this._isRestoring) return;
    const layerIndex = this.modalLayer;
    const prevSnapshot = this.preModalSnapshot || this.captureHistorySnapshot(layerIndex);
    const targetNode = (this.pendingLoadNodeId && this.staged.nodes.has(this.pendingLoadNodeId))
      ? this.staged.nodes.get(this.pendingLoadNodeId)
      : null;

    this._isRestoring = true;
    const projId = this.app?.currentProjectId || 'default';
    const gen = this._loadGen;

    try {
      this._flushActiveSolversAndSelection(layerIndex);

      let undoChunks = new Map();
      if (targetNode) {
        if (targetNode.id !== this.staged.headId) {
          const prevHead = this.staged.headId ? this.staged.nodes.get(this.staged.headId) : null;
          if (this._dirtyActiveLayers.has(layerIndex)) {
            const pSync = this._syncActiveHeadNow(layerIndex);
            if (pSync) await pSync;
          } else if (prevHead && prevHead._pendingSave) {
            await prevHead._pendingSave;
          } else if (prevHead && prevHead.dirtySave && !prevHead.isEmpty) {
            await this._captureAndPersistLiveNode(prevHead, layerIndex, projId);
          }
          if (gen !== this._loadGen) return;
          const loadedUndo = await this._applyNodePixelsToLayer(layerIndex, targetNode, projId);
          if (!loadedUndo || gen !== this._loadGen) return;
          undoChunks = loadedUndo;
          this.staged.headId = targetNode.id;
        }
      } else if (this.staged.headId && !this.staged.nodes.has(this.staged.headId)) {
        this.staged.headId = this.staged.rootId && this.staged.nodes.has(this.staged.rootId)
          ? this.staged.rootId
          : (this.staged.nodes.keys().next().value || null);
      }

      this.trees.set(layerIndex, cloneTreeMeta(this.staged));

      this.engine._pushHistory({
        type: 'layer_version_change',
        layerIndex,
        chunks: undoChunks,
        layerVersionSnapshot: prevSnapshot
      });
      this.engine._clearStack(this.engine.redoStack);

      const modal = document.getElementById('modal-layer-branches');
      if (modal) modal.classList.add('hidden');
      this.isOpen = false;
      this.staged = null;
      this.preModalSnapshot = null;
      this.pendingLoadNodeId = null;
      this.modalUndoStack = [];
      this.modalRedoStack = [];
      this.app._pauseAutosaveForModal = false;

      this.engine._updateSelectionPreview?.();
      this.engine.refresh?.();
      this.renderQuickStrip();
      this._schedulePersist();
      this.app._status?.(
        targetNode
          ? `PAINT ${layerIndex}: BRANCHES UPDATED & LOADED ${targetNode.label}`
          : `PAINT ${layerIndex}: BRANCH CHANGES APPLIED`
      );
      if (this.app.autosaveEnabled) this.app._triggerAutoSave?.();
    } finally {
      this._isRestoring = false;
    }
  }

  _pushModalUndo() {
    if (!this.staged) return;
    this.modalUndoStack.push({
      staged: cloneTreeMeta(this.staged),
      selectedNodeId: this.selectedNodeId,
      pendingLoadNodeId: this.pendingLoadNodeId
    });
    if (this.modalUndoStack.length > 50) {
      this.modalUndoStack.shift();
    }
    this.modalRedoStack = [];
  }

  undoInModal() {
    if (!this.isOpen || this.modalUndoStack.length === 0) return false;
    const prev = this.modalUndoStack.pop();
    this.modalRedoStack.push({
      staged: cloneTreeMeta(this.staged),
      selectedNodeId: this.selectedNodeId,
      pendingLoadNodeId: this.pendingLoadNodeId
    });
    this.staged = cloneTreeMeta(prev.staged);
    this.selectedNodeId = prev.selectedNodeId;
    this.pendingLoadNodeId = prev.pendingLoadNodeId;
    this._renderModalAll();
    return true;
  }

  redoInModal() {
    if (!this.isOpen || this.modalRedoStack.length === 0) return false;
    const next = this.modalRedoStack.pop();
    this.modalUndoStack.push({
      staged: cloneTreeMeta(this.staged),
      selectedNodeId: this.selectedNodeId,
      pendingLoadNodeId: this.pendingLoadNodeId
    });
    this.staged = cloneTreeMeta(next.staged);
    this.selectedNodeId = next.selectedNodeId;
    this.pendingLoadNodeId = next.pendingLoadNodeId;
    this._renderModalAll();
    return true;
  }

  _deleteNodeInModal(nodeId) {
    if (!this.staged || !nodeId || !this.staged.nodes.has(nodeId)) return;
    this._pushModalUndo();

    const target = this.staged.nodes.get(nodeId);
    const parentId = (target.parentId && this.staged.nodes.has(target.parentId)) ? target.parentId : null;

    // Re-parent direct children cleanly so child branches remain intact
    this.staged.nodes.forEach((n) => {
      if (n.parentId === nodeId) {
        n.parentId = parentId;
      }
    });

    this.staged.nodes.delete(nodeId);

    for (let i = 0; i < SLOT_COUNT; i++) {
      if (this.staged.slots[i] === nodeId) {
        this.staged.slots[i] = null;
      }
    }

    if (this.staged.rootId === nodeId) {
      const nextRoot = Array.from(this.staged.nodes.values())
        .sort((a, b) => a.seq - b.seq)[0];
      this.staged.rootId = nextRoot ? nextRoot.id : null;
    }

    if (this.staged.headId === nodeId) {
      this.staged.headId = parentId || this.staged.rootId || null;
    }

    if (this.pendingLoadNodeId === nodeId) {
      this.pendingLoadNodeId = null;
    }

    if (this.selectedNodeId === nodeId) {
      this.selectedNodeId = parentId || this.staged.headId || this.staged.rootId || (this.staged.nodes.keys().next().value || null);
    }

    this._renderModalAll();
  }

  _deleteSelectedNodeInModal() {
    if (this.selectedNodeId) {
      this._deleteNodeInModal(this.selectedNodeId);
    }
  }

  _clearDuplicateSlotsInModal() {
    if (!this.staged) return;
    const seenIds = new Set();
    const seenSigs = new Set();
    let changed = false;

    const nextSlots = this.staged.slots.slice();
    for (let i = 0; i < SLOT_COUNT; i++) {
      const nid = nextSlots[i];
      if (!nid) continue;
      const node = this.staged.nodes.get(nid);
      if (!node) {
        nextSlots[i] = null;
        changed = true;
        continue;
      }
      const dupNodeRef = seenIds.has(nid);
      const dupSignature = !!(node.signature && seenSigs.has(node.signature));
      if (dupNodeRef || dupSignature) {
        nextSlots[i] = null;
        changed = true;
      } else {
        seenIds.add(nid);
        if (node.signature) seenSigs.add(node.signature);
      }
    }

    if (changed) {
      this._pushModalUndo();
      this.staged.slots = nextSlots;
      this._renderModalAll();
    }
  }

  _assignSelectedToSlot(slotIdx) {
    if (!this.staged || !this.selectedNodeId || !this.staged.nodes.has(this.selectedNodeId)) return;
    if (this.staged.slots[slotIdx] === this.selectedNodeId) {
      this._pushModalUndo();
      this.staged.slots[slotIdx] = null;
      this._renderModalAll();
      return;
    }
    this._pushModalUndo();
    this.staged.slots[slotIdx] = this.selectedNodeId;
    this._renderModalAll();
  }

  _clearSlotInModal(slotIdx) {
    if (!this.staged || this.staged.slots[slotIdx] === null) return;
    this._pushModalUndo();
    this.staged.slots[slotIdx] = null;
    this._renderModalAll();
  }

  _zoomAroundCenter(factor) {
    const stageEl = document.getElementById('lb-graph-stage');
    if (!stageEl) return;
    const rect = stageEl.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const nextZoom = Math.max(0.28, Math.min(2.2, this.zoom * factor));
    const ratio = nextZoom / this.zoom;
    this.panX = cx - (cx - this.panX) * ratio;
    this.panY = cy - (cy - this.panY) * ratio;
    this.zoom = nextZoom;
    this._applyGraphTransform();
  }

  _applyGraphTransform() {
    const worldEl = document.getElementById('lb-graph-world');
    if (worldEl) {
      worldEl.style.transform = `translate(${Math.round(this.panX)}px, ${Math.round(this.panY)}px) scale(${this.zoom})`;
    }
    const zoomReadout = document.getElementById('lb-zoom-val');
    if (zoomReadout) {
      zoomReadout.innerText = `${Math.round(this.zoom * 100)}%`;
    }
  }

  _computeTreeLayout(tree) {
    const positions = new Map();
    if (!tree || tree.nodes.size === 0) return { positions, totalW: 0, totalH: 0 };

    const childrenMap = new Map();
    const roots = [];

    const sortedNodes = Array.from(tree.nodes.values()).sort((a, b) => a.seq - b.seq);
    for (const node of sortedNodes) {
      childrenMap.set(node.id, []);
    }
    for (const node of sortedNodes) {
      if (node.parentId && tree.nodes.has(node.parentId) && node.parentId !== node.id) {
        childrenMap.get(node.parentId).push(node);
      } else {
        roots.push(node);
      }
    }

    const leafCountCache = new Map();
    const visited = new Set();
    const measureLeaves = (nodeId) => {
      if (visited.has(nodeId)) return 1;
      visited.add(nodeId);
      const kids = childrenMap.get(nodeId) || [];
      if (kids.length === 0) {
        leafCountCache.set(nodeId, 1);
        return 1;
      }
      let sum = 0;
      for (const k of kids) sum += measureLeaves(k.id);
      const count = Math.max(1, sum);
      leafCountCache.set(nodeId, count);
      return count;
    };
    for (const r of roots) measureLeaves(r.id);

    const rowPitch = CARD_H + ROW_GAP_Y;
    const colPitch = CARD_W + COL_GAP_X;
    let cursorY = 0;
    const placed = new Set();
    let maxX = 0;
    let maxY = 0;

    const assign = (node, depth, startY) => {
      if (placed.has(node.id)) return startY + rowPitch;
      placed.add(node.id);
      const kids = childrenMap.get(node.id) || [];
      const leaves = leafCountCache.get(node.id) || 1;
      const spanH = leaves * rowPitch;
      const x = depth * colPitch;
      const y = startY + (spanH - CARD_H) / 2;

      positions.set(node.id, { x, y });
      maxX = Math.max(maxX, x + CARD_W);
      maxY = Math.max(maxY, y + CARD_H);

      let kidY = startY;
      for (const kid of kids) {
        const kidLeaves = leafCountCache.get(kid.id) || 1;
        assign(kid, depth + 1, kidY);
        kidY += kidLeaves * rowPitch;
      }
      return startY + spanH;
    };

    for (const r of roots) {
      cursorY = assign(r, 0, cursorY);
      cursorY += ROW_GAP_Y;
    }

    return { positions, totalW: maxX, totalH: maxY };
  }

  _fitTreeViewIfNeeded(force = false) {
    const stageEl = document.getElementById('lb-graph-stage');
    if (!stageEl || !this.staged) return;
    const { totalW, totalH } = this._computeTreeLayout(this.staged);
    if (totalW <= 0 || totalH <= 0) {
      this.zoom = 1.0;
      this.panX = 36;
      this.panY = 36;
      this._applyGraphTransform();
      return;
    }
    if (!force) return;

    const rect = stageEl.getBoundingClientRect();
    const padX = 56;
    const padY = 64;
    const availW = Math.max(120, rect.width - padX * 2);
    const availH = Math.max(120, rect.height - padY * 2);
    const fitScale = Math.min(availW / totalW, availH / totalH, 1.0);
    this.zoom = Math.max(0.32, Math.min(1.4, fitScale));
    this.panX = Math.max(24, (rect.width - totalW * this.zoom) / 2);
    this.panY = Math.max(44, (rect.height - totalH * this.zoom) / 2 + 12);
    this._applyGraphTransform();
  }

  _renderModalAll() {
    if (!this.isOpen || !this.staged) return;
    this._renderTopQuickBar();
    this._renderBranchGraph();
    this._renderSidebarInspector();
  }

  _renderTopQuickBar() {
    const bar = document.getElementById('lb-top-quickbar');
    if (!bar || !this.staged) return;
    bar.innerHTML = '';

    for (let i = 0; i < SLOT_COUNT; i++) {
      const nodeId = this.staged.slots[i];
      const node = nodeId ? this.staged.nodes.get(nodeId) : null;
      const cell = document.createElement('button');
      cell.type = 'button';
      cell.className = 'lb-top-slot-btn';

      if (node) {
        cell.classList.add('is-filled');
        if (node.id === this.selectedNodeId) cell.classList.add('is-selected');
        if (node.id === this.staged.headId) cell.classList.add('is-head');
        cell.title = `Slot ${i + 1}: ${node.label} (Click to select · Right-click to remove from quick bar)`;
        if (node.thumbUrl) {
          const img = document.createElement('img');
          img.src = node.thumbUrl;
          img.alt = node.label;
          img.draggable = false;
          cell.appendChild(img);
        }
        cell.onclick = () => {
          this.selectedNodeId = node.id;
          this._renderModalAll();
        };
        cell.oncontextmenu = (e) => {
          e.preventDefault();
          this._clearSlotInModal(i);
        };
      } else {
        cell.classList.add('is-empty');
        cell.title = this.selectedNodeId
          ? `Slot ${i + 1} (Empty · Click to pin selected version)`
          : `Slot ${i + 1} (Empty)`;
        cell.onclick = () => {
          if (this.selectedNodeId) {
            this._assignSelectedToSlot(i);
          }
        };
      }
      bar.appendChild(cell);
    }
  }

  _renderBranchGraph() {
    const nodesEl = document.getElementById('lb-graph-nodes');
    const svgEl = document.getElementById('lb-graph-edges');
    const emptyEl = document.getElementById('lb-graph-empty');
    if (!nodesEl || !svgEl || !this.staged) return;

    nodesEl.innerHTML = '';
    while (svgEl.lastChild && svgEl.lastChild.tagName !== 'defs') {
      svgEl.removeChild(svgEl.lastChild);
    }

    if (this.staged.nodes.size === 0) {
      if (emptyEl) emptyEl.classList.remove('hidden');
      this._applyGraphTransform();
      return;
    }
    if (emptyEl) emptyEl.classList.add('hidden');

    const { positions, totalW, totalH } = this._computeTreeLayout(this.staged);
    this._renderedPositions = positions;

    svgEl.setAttribute('width', String(Math.max(400, totalW + 120)));
    svgEl.setAttribute('height', String(Math.max(300, totalH + 120)));

    // Build slot reverse map (nodeId -> [slotNumbers])
    const slotMap = new Map();
    for (let i = 0; i < SLOT_COUNT; i++) {
      const nid = this.staged.slots[i];
      if (!nid) continue;
      if (!slotMap.has(nid)) slotMap.set(nid, []);
      slotMap.get(nid).push(i + 1);
    }

    // Build selected ancestry set for edge emphasis
    const ancestry = new Set();
    let walkId = this.selectedNodeId;
    let guard = 0;
    while (walkId && this.staged.nodes.has(walkId) && guard++ < 256) {
      ancestry.add(walkId);
      walkId = this.staged.nodes.get(walkId).parentId;
    }

    // Draw SVG Bezier connectors
    const svgNs = 'http://www.w3.org/2000/svg';
    this.staged.nodes.forEach((node) => {
      if (!node.parentId || !positions.has(node.parentId) || !positions.has(node.id)) return;
      const pPos = positions.get(node.parentId);
      const cPos = positions.get(node.id);
      const x1 = pPos.x + CARD_W;
      const y1 = pPos.y + CARD_H / 2;
      const x2 = cPos.x - 4;
      const y2 = cPos.y + CARD_H / 2;
      const cxOffset = Math.max(28, Math.abs(x2 - x1) * 0.5);

      const path = document.createElementNS(svgNs, 'path');
      path.setAttribute('d', `M ${x1} ${y1} C ${x1 + cxOffset} ${y1}, ${x2 - cxOffset} ${y2}, ${x2} ${y2}`);
      const isActivePath = ancestry.has(node.id) && ancestry.has(node.parentId);
      path.setAttribute('class', isActivePath ? 'lb-edge is-highlighted' : 'lb-edge');
      path.setAttribute('marker-end', isActivePath ? 'url(#lb-arrow-active)' : 'url(#lb-arrow)');
      svgEl.appendChild(path);
    });

    // Draw node cards
    this.staged.nodes.forEach((node) => {
      const pos = positions.get(node.id);
      if (!pos) return;

      const card = document.createElement('div');
      card.className = 'lb-node-card';
      if (node.id === this.selectedNodeId) card.classList.add('is-selected');
      if (node.id === this.staged.headId) card.classList.add('is-head');
      if (node.id === this.pendingLoadNodeId) card.classList.add('is-load-target');
      card.style.left = `${pos.x}px`;
      card.style.top = `${pos.y}px`;
      card.style.width = `${CARD_W}px`;
      card.style.height = `${CARD_H}px`;

      if (node.thumbUrl) {
        const img = document.createElement('img');
        img.src = node.thumbUrl;
        img.alt = node.label;
        img.draggable = false;
        card.appendChild(img);
      }

      const headerBadge = document.createElement('div');
      headerBadge.className = 'lb-node-badge-top';
      const slotsForNode = slotMap.get(node.id);
      const slotTxt = slotsForNode ? slotsForNode.map(n => `#${n}`).join(',') : '';
      headerBadge.innerText = slotTxt ? `${node.label} · ${slotTxt}` : node.label;
      card.appendChild(headerBadge);

      if (node.id === this.pendingLoadNodeId) {
        const targetTag = document.createElement('div');
        targetTag.className = 'lb-node-state-tag is-target';
        targetTag.innerText = 'LOAD ON APPLY';
        card.appendChild(targetTag);
      } else if (node.id === this.staged.headId) {
        const headTag = document.createElement('div');
        headTag.className = 'lb-node-state-tag is-head';
        headTag.innerText = 'CURRENT';
        card.appendChild(headTag);
      }

      // Corner '+' button: branch current live canvas directly from this node
      const branchBtn = document.createElement('button');
      branchBtn.type = 'button';
      branchBtn.className = 'lb-node-add-btn';
      branchBtn.title = `Snapshot current Paint ${this.modalLayer} as branch from ${node.label}`;
      branchBtn.innerText = '+';
      branchBtn.onclick = (e) => {
        e.stopPropagation();
        this._pushModalUndo();
        const child = this._createNodeFromCurrentLayer(this.modalLayer, this.staged, node.id);
        this.staged.headId = child.id;
        const freeSlot = this.staged.slots.indexOf(null);
        if (freeSlot !== -1) this.staged.slots[freeSlot] = child.id;
        this.selectedNodeId = child.id;
        this._renderModalAll();
      };
      card.appendChild(branchBtn);

      card.onclick = (e) => {
        e.stopPropagation();
        this.selectedNodeId = node.id;
        this._renderModalAll();
      };

      card.ondblclick = (e) => {
        e.stopPropagation();
        this._pushModalUndo();
        this.selectedNodeId = node.id;
        this.pendingLoadNodeId = (this.pendingLoadNodeId === node.id) ? null : node.id;
        this._renderModalAll();
      };

      nodesEl.appendChild(card);
    });

    this._applyGraphTransform();
  }

  _renderSidebarInspector() {
    if (!this.staged) return;

    const undoBtn = document.getElementById('btn-lb-undo');
    const redoBtn = document.getElementById('btn-lb-redo');
    if (undoBtn) undoBtn.disabled = this.modalUndoStack.length === 0;
    if (redoBtn) redoBtn.disabled = this.modalRedoStack.length === 0;

    const node = (this.selectedNodeId && this.staged.nodes.has(this.selectedNodeId))
      ? this.staged.nodes.get(this.selectedNodeId)
      : null;

    const previewImg = document.getElementById('lb-selected-preview');
    const emptyPreviewNotice = document.getElementById('lb-selected-empty');
    const metaLabel = document.getElementById('lb-selected-label');
    const metaInfo = document.getElementById('lb-selected-meta');
    const btnLoad = document.getElementById('btn-lb-load-version');
    const btnDelete = document.getElementById('btn-lb-delete-node');
    const btnUnpin = document.getElementById('btn-lb-unpin-node');

    if (node) {
      if (previewImg) {
        if (node.thumbUrl) {
          previewImg.src = node.thumbUrl;
          previewImg.classList.remove('hidden');
          emptyPreviewNotice?.classList.add('hidden');
        } else {
          previewImg.classList.add('hidden');
          emptyPreviewNotice?.classList.remove('hidden');
        }
      }
      const parent = (node.parentId && this.staged.nodes.get(node.parentId)) || null;
      const slotList = [];
      for (let i = 0; i < SLOT_COUNT; i++) {
        if (this.staged.slots[i] === node.id) slotList.push(`#${i + 1}`);
      }
      if (metaLabel) {
        metaLabel.innerText = node.id === this.staged.headId
          ? `${node.label} (CURRENT HEAD)`
          : node.label;
      }
      if (metaInfo) {
        const parentStr = parent ? parent.label : 'ROOT';
        const timeStr = formatTimeShort(node.createdAt);
        const dimStr = node.isEmpty ? 'BLANK LAYER' : `${node.chunkCount} CHUNK${node.chunkCount === 1 ? '' : 'S'}`;
        const slotStr = slotList.length > 0 ? slotList.join(', ') : 'NONE';
        metaInfo.innerText = `PARENT: ${parentStr} · ${timeStr} · ${dimStr}\nQUICK SLOTS: ${slotStr}`;
      }
      if (btnLoad) {
        btnLoad.disabled = false;
        const isTarget = (this.pendingLoadNodeId === node.id);
        btnLoad.classList.toggle('is-active-target', isTarget);
        btnLoad.innerText = isTarget ? `✓ WILL LOAD ${node.label} ON APPLY` : `RESTORE ${node.label} TO CANVAS`;
      }
      if (btnDelete) btnDelete.disabled = false;
      if (btnUnpin) btnUnpin.disabled = (slotList.length === 0);
    } else {
      previewImg?.classList.add('hidden');
      emptyPreviewNotice?.classList.remove('hidden');
      if (metaLabel) metaLabel.innerText = 'NO VERSION SELECTED';
      if (metaInfo) metaInfo.innerText = 'Click an empty square under the layer or press Snapshot Branch to save a version.';
      if (btnLoad) {
        btnLoad.disabled = true;
        btnLoad.classList.remove('is-active-target');
        btnLoad.innerText = 'RESTORE VERSION TO CANVAS';
      }
      if (btnDelete) btnDelete.disabled = true;
      if (btnUnpin) btnUnpin.disabled = true;
    }

    // Sidebar 8 Quick-Access Slot Settings Grid
    const slotsGrid = document.getElementById('lb-slots-grid');
    if (slotsGrid) {
      slotsGrid.innerHTML = '';
      const sigCounts = new Map();
      for (let i = 0; i < SLOT_COUNT; i++) {
        const nid = this.staged.slots[i];
        const sNode = nid ? this.staged.nodes.get(nid) : null;
        if (sNode && sNode.signature) {
          sigCounts.set(sNode.signature, (sigCounts.get(sNode.signature) || 0) + 1);
        }
      }

      for (let i = 0; i < SLOT_COUNT; i++) {
        const nid = this.staged.slots[i];
        const sNode = nid ? this.staged.nodes.get(nid) : null;
        const card = document.createElement('div');
        card.className = 'lb-slot-manage-card';
        if (sNode) {
          card.classList.add('is-filled');
          if (sNode.id === this.selectedNodeId) card.classList.add('is-selected');
          const isDup = sNode.signature && (sigCounts.get(sNode.signature) || 0) > 1;
          if (isDup) card.classList.add('is-dup');

          const mainBtn = document.createElement('button');
          mainBtn.type = 'button';
          mainBtn.className = 'lb-slot-manage-thumb';
          mainBtn.title = `Slot ${i + 1}: ${sNode.label} (Click to select)`;
          if (sNode.thumbUrl) {
            const img = document.createElement('img');
            img.src = sNode.thumbUrl;
            img.alt = sNode.label;
            img.draggable = false;
            mainBtn.appendChild(img);
          }
          const numTag = document.createElement('span');
          numTag.className = 'lb-slot-num-badge';
          numTag.innerText = `${i + 1}:${sNode.label}`;
          mainBtn.appendChild(numTag);

          mainBtn.onclick = () => {
            this.selectedNodeId = sNode.id;
            this._renderModalAll();
          };
          card.appendChild(mainBtn);

          const clearBtn = document.createElement('button');
          clearBtn.type = 'button';
          clearBtn.className = 'lb-slot-clear-x';
          clearBtn.title = `Remove ${sNode.label} from Quick Slot ${i + 1}`;
          clearBtn.innerText = '×';
          clearBtn.onclick = (e) => {
            e.stopPropagation();
            this._clearSlotInModal(i);
          };
          card.appendChild(clearBtn);
        } else {
          card.classList.add('is-empty');
          const assignBtn = document.createElement('button');
          assignBtn.type = 'button';
          assignBtn.className = 'lb-slot-assign-btn';
          assignBtn.disabled = !node;
          assignBtn.title = node ? `Pin ${node.label} into Quick Slot ${i + 1}` : `Empty Quick Slot ${i + 1}`;
          assignBtn.innerHTML = `<span class="lb-slot-empty-num">${i + 1}</span><span class="lb-slot-empty-act">${node ? '+ PIN' : 'EMPTY'}</span>`;
          assignBtn.onclick = () => this._assignSelectedToSlot(i);
          card.appendChild(assignBtn);
        }
        slotsGrid.appendChild(card);
      }
    }

    // Update Apply button label clearly
    const applyBtn = document.getElementById('btn-lb-apply');
    if (applyBtn) {
      const target = this.pendingLoadNodeId ? this.staged.nodes.get(this.pendingLoadNodeId) : null;
      applyBtn.innerText = target
        ? `APPLY & LOAD ${target.label}`
        : 'APPLY CHANGES';
    }
  }

  // -------------------------------------------------------------
  // PROJECT PERSISTENCE (INDEXED-DB ISOLATED PER PROJECT)
  // -------------------------------------------------------------

  _schedulePersist() {
    this._dirtyPersist = true;
    if (this._saveTimer) clearTimeout(this._saveTimer);
    this._saveTimer = setTimeout(() => {
      this._saveTimer = null;
      this.saveToStorage(this.app.currentProjectId).catch(() => {});
    }, 350);
  }

  _collectLiveNodeIds() {
    const keep = new Set();
    this.trees.forEach((tree) => {
      if (tree && tree.nodes) {
        tree.nodes.forEach((_, id) => keep.add(id));
      }
    });
    if (this.staged && this.staged.nodes) {
      this.staged.nodes.forEach((_, id) => keep.add(id));
    }
    const modalStacks = [this.modalUndoStack, this.modalRedoStack];
    for (let s = 0; s < modalStacks.length; s++) {
      const stack = modalStacks[s];
      if (!Array.isArray(stack)) continue;
      for (let i = 0; i < stack.length; i++) {
        stack[i]?.staged?.nodes?.forEach((_, id) => keep.add(id));
      }
    }
    if (this.engine) {
      const histStacks = [this.engine.history, this.engine.redoStack];
      for (let s = 0; s < histStacks.length; s++) {
        const stack = histStacks[s];
        if (!Array.isArray(stack)) continue;
        for (let i = 0; i < stack.length; i++) {
          stack[i]?.layerVersionSnapshot?.tree?.nodes?.forEach((_, id) => keep.add(id));
        }
      }
    }
    return keep;
  }

  async _pruneOrphanedNodeBlobs(projId) {
    const storage = this.app?.storage;
    if (!storage || typeof storage.listSettingKeysByPrefix !== 'function') return;
    const keys = await storage.listSettingKeysByPrefix('lv_node_', projId).catch(() => []);
    if (!keys || keys.length === 0) return;
    const keepIds = this._collectLiveNodeIds();
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const nid = k.startsWith('lv_node_') ? k.slice(8) : k;
      if (nid && !keepIds.has(nid)) {
        await storage.deleteSetting(k, projId).catch(() => {});
      }
    }
  }

  async saveToStorage(explicitProjectId = null) {
    if (!this.app?.storage) return;
    const projId = explicitProjectId || this.app.currentProjectId || 'default';
    if (this._saveTimer) {
      clearTimeout(this._saveTimer);
      this._saveTimer = null;
    }

    if (this._dirtyActiveLayers.size > 0 && this.engine && !this.engine.isDrawing && !this.engine._isLoadingProject) {
      const sumiSolver = this.engine.gpuRenderer?.sumiSolver;
      const oilSolver = this.engine.gpuRenderer?.oilSolver;
      if (!(sumiSolver && sumiSolver.active) && !(oilSolver && oilSolver.active) && !this.engine.floatingSelection) {
        const dirtyList = Array.from(this._dirtyActiveLayers);
        for (let i = 0; i < dirtyList.length; i++) {
          this._syncActiveHeadNow(dirtyList[i]);
        }
      }
    }

    if (this._pendingNodeSaves.size > 0) {
      await Promise.allSettled(Array.from(this._pendingNodeSaves));
    }

    this._dirtyPersist = false;

    const layersOut = {};
    let hasAnyNode = false;

    for (let l = 1; l < LAYERS_COUNT; l++) {
      const tree = this.trees.get(l);
      if (!tree || tree.nodes.size === 0) continue;
      hasAnyNode = true;

      const serializedNodes = [];
      for (const node of tree.nodes.values()) {
        if (!node.isEmpty && (node.dirtySave || !node.chunksSaved)) {
          if (l === (tree.headId === node.id ? l : -1) && this.engine && !this.engine._isLoadingProject) {
            await this._captureAndPersistLiveNode(node, l, projId);
          }
        }
        serializedNodes.push({
          id: node.id,
          seq: node.seq,
          label: node.label,
          parentId: node.parentId || null,
          createdAt: node.createdAt || 0,
          updatedAt: node.updatedAt || 0,
          width: node.width || 0,
          height: node.height || 0,
          thumbUrl: node.thumbUrl || '',
          chunkCount: node.chunkCount || 0,
          isEmpty: !!node.isEmpty,
          signature: node.signature || '',
          chunksSaved: !!(node.chunksSaved || node.isEmpty)
        });
      }

      layersOut[l] = {
        rootId: tree.rootId || null,
        headId: tree.headId || null,
        nextSeq: tree.nextSeq || 1,
        slots: tree.slots.slice(0, SLOT_COUNT),
        nodes: serializedNodes
      };
    }

    const doSave = (async () => {
      if (!hasAnyNode) {
        await this.app.storage.deleteSetting('layerVersions', projId);
      } else {
        await this.app.storage.saveSetting('layerVersions', { version: 2, layers: layersOut }, projId, true);
      }
      await this._pruneOrphanedNodeBlobs(projId);
    })();

    this._savePromise = doSave;
    try {
      await doSave;
    } finally {
      if (this._savePromise === doSave) this._savePromise = null;
    }
  }

  _disposeTreeCanvases() {
    this.trees.forEach((tree) => {
      tree.nodes.forEach((node) => {
        if (node.chunks) {
          this._disposeChunksMap(node.chunks);
          node.chunks = null;
        }
      });
      tree.nodes.clear();
    });
    this.trees.clear();
    for (let i = 1; i < LAYERS_COUNT; i++) {
      this.trees.set(i, createEmptyTreeState());
    }
  }

  resetForProject() {
    this._loadGen++;
    if (this._saveTimer) {
      clearTimeout(this._saveTimer);
      this._saveTimer = null;
    }
    this._syncTimers.forEach((timer) => clearTimeout(timer));
    this._syncTimers.clear();
    this._dirtyActiveLayers.clear();
    this._dirtyPersist = false;
    this._pendingNodeSaves.clear();
    if (this.isOpen) this.cancelModal();
    this._disposeTreeCanvases();
    this.ensureQuickStripMounted();
  }

  async flushOutgoingProject(outgoingId) {
    if (!outgoingId) return;
    if (this._dirtyActiveLayers.size > 0) {
      const dirtyList = Array.from(this._dirtyActiveLayers);
      for (let i = 0; i < dirtyList.length; i++) {
        this._flushActiveSolversAndSelection(dirtyList[i]);
        const pSync = this._syncActiveHeadNow(dirtyList[i]);
        if (pSync) await pSync.catch(() => {});
      }
    }
    if (this._pendingNodeSaves.size > 0) {
      await Promise.allSettled(Array.from(this._pendingNodeSaves));
    }
    if (this._dirtyPersist || this._saveTimer) {
      await this.saveToStorage(outgoingId).catch(() => {});
    } else if (this._savePromise) {
      await this._savePromise.catch(() => {});
    }
  }

  async loadFromStorage(targetProjectId = null) {
    if (!this.app?.storage) return;
    const projId = targetProjectId || this.app.currentProjectId || 'default';
    const gen = ++this._loadGen;

    if (this.isOpen) this.cancelModal();
    this._disposeTreeCanvases();

    let migratedLegacyV1 = false;

    try {
      const payload = await this.app.storage.loadSetting('layerVersions', projId);
      if (gen !== this._loadGen) return;

      if (payload && payload.layers) {
        const isV2 = payload.version === 2;

        for (let l = 1; l < LAYERS_COUNT; l++) {
          const savedTree = payload.layers[l] || payload.layers[String(l)];
          if (!savedTree || !Array.isArray(savedTree.nodes)) continue;

          const tree = createEmptyTreeState();
          tree.rootId = savedTree.rootId || null;
          tree.headId = savedTree.headId || null;
          tree.nextSeq = savedTree.nextSeq || 1;
          tree.slots = Array.isArray(savedTree.slots)
            ? Array.from({ length: SLOT_COUNT }, (_, idx) => savedTree.slots[idx] || null)
            : new Array(SLOT_COUNT).fill(null);

          for (const sNode of savedTree.nodes) {
            if (!sNode || !sNode.id) continue;

            let chunkCount = sNode.chunkCount || 0;
            let isEmpty = !!sNode.isEmpty;
            let chunksSaved = isV2 ? (sNode.chunksSaved !== false) : true;

            // Zero-decode migration from legacy version 1 inline blobs -> per-node IDB records
            if (!isV2 && Array.isArray(sNode.chunks)) {
              migratedLegacyV1 = true;
              chunkCount = sNode.chunks.length;
              isEmpty = chunkCount === 0;
              if (!isEmpty) {
                await this.app.storage.saveSetting(
                  `lv_node_${sNode.id}`,
                  { version: 1, chunks: sNode.chunks },
                  projId,
                  true
                );
                if (gen !== this._loadGen) return;
              }
              chunksSaved = true;
            }

            tree.nodes.set(sNode.id, {
              id: sNode.id,
              seq: sNode.seq || 1,
              label: sNode.label || `V${sNode.seq || 1}`,
              parentId: sNode.parentId || null,
              createdAt: sNode.createdAt || 0,
              updatedAt: sNode.updatedAt || 0,
              width: sNode.width || 0,
              height: sNode.height || 0,
              thumbUrl: sNode.thumbUrl || '',
              chunkCount,
              isEmpty,
              signature: sNode.signature || '',
              chunks: null,
              chunksSaved,
              dirtySave: false,
              _pendingSave: null
            });
          }

          // Sanitize dangling slot/head references
          for (let i = 0; i < SLOT_COUNT; i++) {
            if (tree.slots[i] && !tree.nodes.has(tree.slots[i])) {
              tree.slots[i] = null;
            }
          }
          if (tree.headId && !tree.nodes.has(tree.headId)) {
            tree.headId = null;
          }
          this.trees.set(l, tree);
        }
      }
    } catch (err) {
      console.warn('[LAYER VERSIONS] Failed to load saved trees:', err);
    }

    if (gen === this._loadGen) {
      this._dirtyActiveLayers.clear();
      this._dirtyPersist = false;
      this.ensureQuickStripMounted({ allowDefaultInit: true });
      if (migratedLegacyV1) {
        this.saveToStorage(projId).catch(() => {});
      }
    }
  }
}
