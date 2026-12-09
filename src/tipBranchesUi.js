import {
  TIP_STUDIO_SLOT_COUNT,
  BLOCK_CATALOG,
  INTERACTIVE_RECIPES,
  createBlockFromType,
  decodeGifOrImageFile,
  generateProceduralTipCanvas,
  nextBlockId
} from './tipScriptEngine.js';
import { clamp } from './colorUtils.js';

function _el(id) {
  return document.getElementById(id);
}

function _deepCloneBlocks(list, preserveId = false) {
  if (!Array.isArray(list)) return [];
  return list.map((b) => ({
    ...b,
    id: preserveId && b.id ? b.id : nextBlockId(b.kind || 'blk'),
    children: Array.isArray(b.children) ? _deepCloneBlocks(b.children, preserveId) : undefined
  }));
}

function _collectSwitchTargets(blocks, outSet) {
  if (!Array.isArray(blocks)) return;
  for (let i = 0; i < blocks.length; i++) {
    const b = blocks[i];
    if (!b) continue;
    if (b.type === 'switch_tip') {
      const idx = clamp(Math.round(b.targetSlot ?? 0), 0, TIP_STUDIO_SLOT_COUNT - 1);
      outSet.add(idx);
    }
    if (Array.isArray(b.children)) {
      _collectSwitchTargets(b.children, outSet);
    }
  }
}

export class TipBranchesController {
  constructor(app, tipScriptEngine) {
    this.app = app;
    this.ts = tipScriptEngine;
    this.isOpen = false;
    this.editSlotIdx = 0;
    this.selectedContainerId = null; // Hat or Cond block ID receiving new snapped blocks
    this.dragState = null; // { source: 'palette'|'tree', type?, blockId? }

    // Sandbox test pad state
    this.sandboxPainting = false;
    this.sandboxLastPt = null;
    this.sandboxPrevTime = 0;
    this.sandboxPrevAngle = null;
    this.sandboxTestColor = '#2563eb';
    this.sandboxTestPressure = 0.65;
    this.sandboxSimLoopId = null;

    this._historyByTip = new Map(); // tipKey -> { undo: [], redo: [] }
    this._maxHistory = 50;
    this._wired = false;
  }

  _getHistoryStacks() {
    const key = this.ts?.boundTipKey || this.ts?.getActiveTipKey?.() || 'main-0';
    let entry = this._historyByTip.get(key);
    if (!entry) {
      entry = { undo: [], redo: [] };
      this._historyByTip.set(key, entry);
    }
    return entry;
  }

  _captureHistorySnapshot() {
    if (!this.ts) return null;
    return {
      editSlotIdx: this.editSlotIdx,
      selectedContainerId: this.selectedContainerId,
      interactiveEnabled: Boolean(this.ts.isActive()),
      slots: this.ts.slots.map((s) => ({
        id: s.id,
        name: s.name,
        sourceKind: s.sourceKind,
        frames: [...(s.frames || [])],
        delaysMs: [...(s.delaysMs || [])],
        fps: s.fps,
        playMode: s.playMode,
        noiseConfig: { ...(s.noiseConfig || {}) },
        blocks: _deepCloneBlocks(s.script?.blocks || [], true)
      }))
    };
  }

  _pushUndoSnapshot(preSnapshot = null) {
    const snap = preSnapshot || this._captureHistorySnapshot();
    if (!snap) return;
    const st = this._getHistoryStacks();
    st.undo.push(snap);
    if (st.undo.length > this._maxHistory) st.undo.shift();
    st.redo.length = 0;
    this._updateUndoRedoButtons();
  }

  _restoreHistorySnapshot(snap) {
    if (!snap || !this.ts) return;
    for (let i = 0; i < TIP_STUDIO_SLOT_COUNT; i++) {
      const dst = this.ts.slots[i];
      const src = snap.slots[i];
      if (!dst || !src) continue;
      dst.name = src.name;
      dst.sourceKind = src.sourceKind;
      dst.frames = [...(src.frames || [])];
      dst.delaysMs = [...(src.delaysMs || [])];
      dst.fps = src.fps;
      dst.playMode = src.playMode;
      dst.noiseConfig = { ...(src.noiseConfig || {}) };
      if (!dst.script) dst.script = { blocks: [] };
      dst.script.blocks = _deepCloneBlocks(src.blocks || [], true);
    }

    this.editSlotIdx = clamp(snap.editSlotIdx ?? 0, 0, TIP_STUDIO_SLOT_COUNT - 1);
    this.selectedContainerId = snap.selectedContainerId || null;

    if (Boolean(snap.interactiveEnabled) !== Boolean(this.ts.isActive())) {
      this.ts.setEnabled(Boolean(snap.interactiveEnabled));
    } else {
      this.ts.resetRuntimeState();
      this.ts._ensureAlwaysLoop();
      this.ts._refreshTipBadgeFlag();
      this.ts.scheduleSave();
    }
    this.ts._liveOutputCacheKey = '';
    if (this.editSlotIdx === 0 && this.ts.slots[0]?.frames?.[0]) {
      this._syncSlot0ToTipManager();
    }
    this._renderAll();
  }

  undo() {
    if (!this.ts) return false;
    const st = this._getHistoryStacks();
    if (st.undo.length === 0) return false;
    const current = this._captureHistorySnapshot();
    const prev = st.undo.pop();
    if (current) {
      st.redo.push(current);
      if (st.redo.length > this._maxHistory) st.redo.shift();
    }
    this._restoreHistorySnapshot(prev);
    this._statusNotify('BRUSHTIP SCRIPT UNDO');
    return true;
  }

  redo() {
    if (!this.ts) return false;
    const st = this._getHistoryStacks();
    if (st.redo.length === 0) return false;
    const current = this._captureHistorySnapshot();
    const next = st.redo.pop();
    if (current) {
      st.undo.push(current);
      if (st.undo.length > this._maxHistory) st.undo.shift();
    }
    this._restoreHistorySnapshot(next);
    this._statusNotify('BRUSHTIP SCRIPT REDO');
    return true;
  }

  _updateUndoRedoButtons() {
    const undoBtn = _el('btn-tb-undo');
    const redoBtn = _el('btn-tb-redo');
    const st = this.ts ? this._getHistoryStacks() : { undo: [], redo: [] };
    if (undoBtn) undoBtn.disabled = st.undo.length === 0;
    if (redoBtn) redoBtn.disabled = st.redo.length === 0;
  }

  init() {
    if (this._wired) return;
    this._wired = true;

    const modal = _el('modal-tip-branches');
    if (!modal) return;

    const closeBtn = _el('btn-close-tip-branches');
    const footerCloseBtn = _el('btn-tb-close');
    const applyBtn = _el('btn-tb-apply');
    if (closeBtn) closeBtn.onclick = () => this.closeModal();
    if (footerCloseBtn) footerCloseBtn.onclick = () => this.closeModal();
    if (applyBtn) applyBtn.onclick = () => {
      this.ts?.scheduleSave?.();
      this.closeModal();
    };

    const toggleEnabledBtn = _el('btn-tb-toggle-enabled');
    if (toggleEnabledBtn) {
      toggleEnabledBtn.onclick = () => {
        if (!this.ts) return;
        this._pushUndoSnapshot();
        this.ts.setEnabled(!this.ts.isActive());
        this._updateHeaderControls();
        this._renderFlowBar();
        this._statusNotify(this.ts.isActive() ? 'INTERACTIVE BRUSHTIP: ON' : 'INTERACTIVE BRUSHTIP: OFF');
      };
    }

    const undoBtn = _el('btn-tb-undo');
    const redoBtn = _el('btn-tb-redo');
    if (undoBtn) undoBtn.onclick = () => this.undo();
    if (redoBtn) redoBtn.onclick = () => this.redo();

    const recipeSelect = _el('sel-tb-recipe');
    if (recipeSelect) {
      recipeSelect.innerHTML = '';
      INTERACTIVE_RECIPES.forEach((r) => {
        const opt = document.createElement('option');
        opt.value = r.id;
        opt.textContent = r.name;
        recipeSelect.appendChild(opt);
      });
    }

    const loadRecipeBtn = _el('btn-tb-load-recipe');
    if (loadRecipeBtn) {
      loadRecipeBtn.onclick = () => {
        const id = recipeSelect?.value || INTERACTIVE_RECIPES[0]?.id;
        const recipe = INTERACTIVE_RECIPES.find((r) => r.id === id);
        if (!recipe || !this.ts) return;
        const slot = this.ts.slots[this.editSlotIdx];
        if (!slot) return;
        this._pushUndoSnapshot();
        slot.script.blocks = recipe.buildBlocks();
        this.selectedContainerId = slot.script.blocks[0]?.id || null;
        if (!this.ts.isActive()) {
          this.ts.setEnabled(true);
        } else {
          this.ts._ensureAlwaysLoop();
          this.ts._refreshTipBadgeFlag();
          this.ts.scheduleSave();
        }
        this._renderAll();
        this._statusNotify(`LOADED RECIPE: ${recipe.name}`);
      };
    }

    // JSON Export & Import
    const exportBtn = _el('btn-tb-export-json');
    if (exportBtn) {
      exportBtn.onclick = () => {
        if (!this.ts) return;
        const payload = this.ts.exportStudioJson();
        const json = JSON.stringify(payload, null, 2);
        const blob = new Blob([json], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        const tipLabel = (this.ts.boundTipKey || 'tip').replace(/[^a-z0-9_-]/gi, '_');
        a.href = url;
        a.download = `brushtip_${tipLabel}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        this._statusNotify('EXPORTED INTERACTIVE TIP JSON');
      };
    }

    const importBtn = _el('btn-tb-import-json');
    const importFile = _el('tb-import-json-file');
    if (importBtn && importFile) {
      importBtn.onclick = () => {
        importFile.value = '';
        importFile.click();
      };
      importFile.onchange = async (e) => {
        const file = e.target.files?.[0];
        if (!file || !this.ts) return;
        const preSnap = this._captureHistorySnapshot();
        try {
          const text = await file.text();
          const parsed = JSON.parse(text);
          await this.ts.importStudioJson(parsed);
          this._pushUndoSnapshot(preSnap);
          this.editSlotIdx = 0;
          this.selectedContainerId = this.ts.slots[0]?.script?.blocks?.[0]?.id || null;
          this._renderAll();
          this._statusNotify('IMPORTED INTERACTIVE TIP JSON');
        } catch (err) {
          console.warn('Interactive tip JSON import error:', err);
          this._statusNotify('JSON IMPORT FAILED');
        } finally {
          importFile.value = '';
        }
      };
    }

    // Slot Asset Upload (GIF / PNG / JPG / SVG)
    const uploadAssetBtn = _el('btn-tb-upload-asset');
    const uploadAssetInput = _el('tb-upload-asset-file');
    if (uploadAssetBtn && uploadAssetInput) {
      uploadAssetBtn.onclick = () => {
        uploadAssetInput.value = '';
        uploadAssetInput.click();
      };
      uploadAssetInput.onchange = async (e) => {
        const file = e.target.files?.[0];
        if (!file || !this.ts) return;
        const preSnap = this._captureHistorySnapshot();
        try {
          const decoded = await decodeGifOrImageFile(file);
          if (decoded && decoded.frames.length > 0) {
            const slot = this.ts.slots[this.editSlotIdx];
            if (!slot) return;
            this._pushUndoSnapshot(preSnap);
            slot.frames = decoded.frames;
            slot.delaysMs = decoded.delaysMs;
            slot.sourceKind = decoded.isGif ? 'gif' : 'static';
            if (decoded.delaysMs[0] > 0) {
              slot.fps = clamp(Math.round(1000 / decoded.delaysMs[0]), 2, 30);
            }
            this.ts._liveOutputCacheKey = '';
            this.ts._refreshTipBadgeFlag();
            this.ts.scheduleSave();
            if (this.editSlotIdx === 0) {
              this._syncSlot0ToTipManager();
            }
            this._renderAll();
            this._statusNotify(decoded.isGif ? `LOADED GIF (${decoded.frames.length} FRAMES)` : 'LOADED SLOT IMAGE');
          }
        } catch (err) {
          console.warn('Slot image/GIF load failed:', err);
          this._statusNotify('ASSET DECODE FAILED');
        } finally {
          uploadAssetInput.value = '';
        }
      };
    }

    const grabTipBtn = _el('btn-tb-grab-tip');
    if (grabTipBtn) {
      grabTipBtn.onclick = () => {
        if (!this.ts) return;
        const src = this.app?.tipManager?.selectedTipCanvas;
        const slot = this.ts.slots[this.editSlotIdx];
        if (!src || !slot) return;
        this._pushUndoSnapshot();
        const clone = document.createElement('canvas');
        clone.width = 128;
        clone.height = 128;
        clone.getContext('2d').drawImage(src, 0, 0, 128, 128);
        clone._tipVersion = Date.now();
        slot.frames = [clone];
        slot.delaysMs = [100];
        slot.sourceKind = 'static';
        this.ts._liveOutputCacheKey = '';
        this.ts._refreshTipBadgeFlag();
        this.ts.scheduleSave();
        this._renderAll();
        this._statusNotify(`GRABBED ACTIVE TIP -> TIP ${this.editSlotIdx + 1}`);
      };
    }

    const clearSlotBtn = _el('btn-tb-clear-slot');
    if (clearSlotBtn) {
      clearSlotBtn.onclick = () => {
        const slot = this.ts?.slots?.[this.editSlotIdx];
        if (!slot) return;
        this._pushUndoSnapshot();
        slot.frames = [];
        slot.delaysMs = [];
        slot.sourceKind = 'empty';
        this.ts._liveOutputCacheKey = '';
        this.ts._refreshTipBadgeFlag();
        this.ts.scheduleSave();
        this._renderAll();
      };
    }

    // Procedural Noise Controls
    const genNoiseBtn = _el('btn-tb-gen-noise');
    const randNoiseBtn = _el('btn-tb-gen-rand');
    const applyNoiseToSlot = (randomizeSeed = false) => {
      const slot = this.ts?.slots?.[this.editSlotIdx];
      if (!slot) return;
      this._pushUndoSnapshot();
      const kind = _el('sel-tb-noise-kind')?.value || 'fbm';
      const scale = Number(_el('rng-tb-noise-scale')?.value ?? 4.5);
      const contrast = Number(_el('rng-tb-noise-contrast')?.value ?? 1.4);
      let seed = Number(_el('num-tb-noise-seed')?.value ?? 1337);
      if (randomizeSeed) {
        seed = Math.floor(Math.random() * 9999) + 1;
        const seedInp = _el('num-tb-noise-seed');
        if (seedInp) seedInp.value = String(seed);
      }
      const invert = Boolean(_el('chk-tb-noise-invert')?.checked);
      const radialFade = Boolean(_el('chk-tb-noise-radial')?.checked);

      slot.noiseConfig = { kind, scale, contrast, seed, invert, radialFade };
      const cv = generateProceduralTipCanvas(slot.noiseConfig);
      cv._tipVersion = Date.now();
      slot.frames = [cv];
      slot.delaysMs = [100];
      slot.sourceKind = 'noise';
      this.ts._liveOutputCacheKey = '';
      this.ts._refreshTipBadgeFlag();
      this.ts.scheduleSave();
      if (this.editSlotIdx === 0) {
        this._syncSlot0ToTipManager();
      }
      this._renderAll();
    };
    if (genNoiseBtn) genNoiseBtn.onclick = () => applyNoiseToSlot(false);
    if (randNoiseBtn) randNoiseBtn.onclick = () => applyNoiseToSlot(true);

    const fpsInp = _el('rng-tb-gif-fps');
    const playModeSel = _el('sel-tb-gif-mode');
    if (fpsInp) {
      let _fpsPreSnap = null;
      fpsInp.onpointerdown = () => { _fpsPreSnap = this._captureHistorySnapshot(); };
      fpsInp.onfocus = () => { if (!_fpsPreSnap) _fpsPreSnap = this._captureHistorySnapshot(); };
      fpsInp.oninput = () => {
        const slot = this.ts?.slots?.[this.editSlotIdx];
        if (!slot) return;
        const fps = clamp(Number(fpsInp.value) || 12, 1, 60);
        slot.fps = fps;
        const d = Math.max(20, Math.round(1000 / fps));
        slot.delaysMs = slot.frames.map(() => d);
        const fpsLbl = _el('lbl-tb-gif-fps');
        if (fpsLbl) fpsLbl.textContent = `${fps} FPS`;
        this.ts.scheduleSave();
      };
      fpsInp.onchange = () => {
        if (_fpsPreSnap) {
          this._pushUndoSnapshot(_fpsPreSnap);
          _fpsPreSnap = null;
        }
      };
    }
    if (playModeSel) {
      playModeSel.onchange = () => {
        const slot = this.ts?.slots?.[this.editSlotIdx];
        if (!slot) return;
        this._pushUndoSnapshot();
        slot.playMode = playModeSel.value || 'loop';
        this.ts.scheduleSave();
      };
    }

    const clearScriptBtn = _el('btn-tb-clear-script');
    if (clearScriptBtn) {
      clearScriptBtn.onclick = () => {
        const slot = this.ts?.slots?.[this.editSlotIdx];
        if (!slot || (slot.script?.blocks?.length || 0) === 0) return;
        this._pushUndoSnapshot();
        slot.script.blocks = [];
        this.selectedContainerId = null;
        this.ts.resetRuntimeState();
        this.ts._ensureAlwaysLoop();
        this.ts.scheduleSave();
        this._renderAll();
      };
    }

    // Drag & Drop support on the Scratch block canvas (drop hat blocks anywhere, or blocks into containers)
    const blocksCanvas = _el('tb-blocks-canvas');
    if (blocksCanvas) {
      blocksCanvas.ondragover = (e) => {
        e.preventDefault();
        blocksCanvas.classList.add('is-drag-over');
      };
      blocksCanvas.ondragleave = () => {
        blocksCanvas.classList.remove('is-drag-over');
      };
      blocksCanvas.ondrop = (e) => {
        e.preventDefault();
        blocksCanvas.classList.remove('is-drag-over');
        const containerEl = e.target.closest('[data-container-id]');
        const targetContainerId = containerEl ? containerEl.dataset.containerId : null;
        if (this.dragState?.source === 'palette' && this.dragState.type) {
          this._insertCatalogBlock(this.dragState.type, targetContainerId);
        } else if (this.dragState?.source === 'tree' && this.dragState.blockId) {
          this._moveTreeBlockToContainer(this.dragState.blockId, targetContainerId);
        }
        this.dragState = null;
      };
    }

    this._setupSandbox();
    this._renderPalette();
  }

  _syncSlot0ToTipManager() {
    const slot0 = this.ts?.slots?.[0];
    if (!slot0 || !slot0.frames[0]) return;
    if (this.app?.tipManager) {
      this.app.tipManager.setTipFromCanvas(slot0.frames[0], false);
    }
  }

  openModal() {
    this.init();
    const modal = _el('modal-tip-branches');
    if (!modal) return;
    if (this.ts) {
      this.ts.syncWithActiveTip(this.app?.tipManager?.getActiveTip?.());
    }
    this.editSlotIdx = 0;
    const firstHat = this.ts?.slots?.[0]?.script?.blocks?.[0];
    this.selectedContainerId = firstHat ? firstHat.id : null;

    modal.style.left = '50%';
    modal.style.top = '50%';
    modal.style.transform = 'translate(-50%, -50%)';
    modal.classList.remove('hidden');
    this.isOpen = true;

    this._renderAll();
    this._startModalRaf();
  }

  closeModal() {
    const modal = _el('modal-tip-branches');
    if (modal) modal.classList.add('hidden');
    this.isOpen = false;
    this.sandboxPainting = false;
    this._stopModalRaf();
    if (this.ts) {
      this.ts._ensureAlwaysLoop();
      this.ts._refreshTipBadgeFlag();
      this.ts.scheduleSave();
    }
    this.app?.engine?._updateBrushCursor?.();
  }

  _startModalRaf() {
    this._stopModalRaf();
    const step = () => {
      if (!this.isOpen) return;
      const now = performance.now();
      const dtMs = Math.min(50, Math.max(8, now - (this._lastModalTickMs || now)));
      this._lastModalTickMs = now;

      if (this.ts) {
        // Step runtime continuously inside modal so live preview works immediately
        if (!this.sandboxPainting && !this.app?.engine?.isDrawing) {
          if (this.ts.isActive()) {
            this.ts.stepRuntime(dtMs, {
              isDrawing: false,
              isIdle: true,
              pressure: this.sandboxTestPressure,
              speed: 0,
              angleRad: null
            });
          } else {
            // Even when interactive toggle is OFF, animate multi-frame GIF cards softly in inspector
            const slot = this.ts.slots[this.editSlotIdx];
            if (slot && slot.frames.length > 1 && slot.playMode !== 'manual') {
              this.ts.runtime.frameTimerMs += dtMs;
              const d = slot.delaysMs[this.ts.runtime.frameIdx] || (1000 / Math.max(1, slot.fps || 12));
              if (this.ts.runtime.frameTimerMs >= d) {
                this.ts.runtime.frameTimerMs = 0;
                this.ts.runtime.frameIdx = (this.ts.runtime.frameIdx + 1) % slot.frames.length;
              }
            }
          }
        }

        this._updateLivePreviewAndTelemetry();
        this._highlightActiveRuntimeCard();
      }
      this.sandboxSimLoopId = requestAnimationFrame(step);
    };
    this._lastModalTickMs = performance.now();
    this.sandboxSimLoopId = requestAnimationFrame(step);
  }

  _stopModalRaf() {
    if (this.sandboxSimLoopId) {
      cancelAnimationFrame(this.sandboxSimLoopId);
      this.sandboxSimLoopId = null;
    }
  }

  _setupSandbox() {
    const pad = _el('tb-sandbox-canvas');
    const clearBtn = _el('btn-tb-sandbox-clear');
    const colorInp = _el('tb-test-color');
    const pressRng = _el('tb-test-pressure');
    const pressLbl = _el('lbl-tb-test-pressure');

    if (colorInp) {
      colorInp.value = this.sandboxTestColor;
      colorInp.oninput = () => {
        this.sandboxTestColor = colorInp.value || '#2563eb';
      };
    }
    if (pressRng) {
      pressRng.value = String(Math.round(this.sandboxTestPressure * 100));
      pressRng.oninput = () => {
        this.sandboxTestPressure = clamp(Number(pressRng.value) / 100, 0.01, 1.0);
        if (pressLbl) pressLbl.textContent = `${Math.round(this.sandboxTestPressure * 100)}%`;
      };
    }
    if (clearBtn && pad) {
      clearBtn.onclick = () => {
        const ctx = pad.getContext('2d');
        ctx.clearRect(0, 0, pad.width, pad.height);
      };
    }
    if (!pad) return;

    const getPt = (e) => {
      const r = pad.getBoundingClientRect();
      return {
        x: ((e.clientX - r.left) / Math.max(1, r.width)) * pad.width,
        y: ((e.clientY - r.top) / Math.max(1, r.height)) * pad.height,
        pressure: (e.pointerType === 'pen' && e.pressure > 0) ? e.pressure : this.sandboxTestPressure
      };
    };

    pad.onpointerdown = (e) => {
      e.preventDefault();
      try { pad.setPointerCapture(e.pointerId); } catch (_) {}
      const pt = getPt(e);
      this.sandboxPainting = true;
      this.sandboxLastPt = pt;
      this.sandboxPrevTime = performance.now();
      this.sandboxPrevAngle = null;

      if (this.ts && this.ts.isActive()) {
        this.ts.onStrokeStart({ pressure: pt.pressure });
      }
      this._drawSandboxStamp(pt.x, pt.y);
    };

    pad.onpointermove = (e) => {
      if (!this.sandboxPainting) return;
      e.preventDefault();
      const pt = getPt(e);
      const now = performance.now();
      const dt = Math.max(4, now - (this.sandboxPrevTime || now));
      const prev = this.sandboxLastPt || pt;
      const dx = pt.x - prev.x;
      const dy = pt.y - prev.y;
      const dist = Math.hypot(dx, dy);
      if (dist < 0.8) return;

      const speed = (dist / dt) * 18;
      const angleRad = Math.atan2(dy, dx);

      const steps = Math.max(1, Math.ceil(dist / 5));
      for (let i = 1; i <= steps; i++) {
        const t = i / steps;
        const ix = prev.x + dx * t;
        const iy = prev.y + dy * t;
        if (this.ts && this.ts.isActive()) {
          this.ts.stepRuntime(dt / steps, {
            isDrawing: true,
            isIdle: false,
            pressure: pt.pressure,
            speed,
            dist: dist / steps,
            angleRad
          });
        }
        this._drawSandboxStamp(ix, iy);
      }

      this.sandboxLastPt = pt;
      this.sandboxPrevTime = now;
      this.sandboxPrevAngle = angleRad;
    };

    const endPad = (e) => {
      if (!this.sandboxPainting) return;
      this.sandboxPainting = false;
      this.sandboxLastPt = null;
      try {
        if (e?.pointerId !== undefined && pad.hasPointerCapture?.(e.pointerId)) {
          pad.releasePointerCapture(e.pointerId);
        }
      } catch (_) {}
      this.ts?.onStrokeEnd?.();
    };
    pad.onpointerup = endPad;
    pad.onpointercancel = endPad;
  }

  _drawSandboxStamp(x, y) {
    const pad = _el('tb-sandbox-canvas');
    if (!pad) return;
    const ctx = pad.getContext('2d');
    const slot = this.ts?.slots?.[this.ts.isActive() ? this.ts.runtime.activeSlotIdx : this.editSlotIdx] || this.ts?.slots?.[0];
    const fallbackTip = slot?.frames?.[0] || this.app?.tipManager?.selectedTipCanvas;
    const tipCanvas = this.ts?.isActive() ? this.ts.getLiveTipCanvas(fallbackTip) : fallbackTip;
    if (!tipCanvas) return;

    const stamp = {
      x,
      y,
      size: 26,
      angle: 0,
      opacity: 0.92,
      color: this.sandboxTestColor || '#2563eb'
    };
    if (this.ts && this.ts.isActive()) {
      this.ts.applyStampModifiers(stamp);
    }

    // Tint tip offscreen quickly
    if (!this._sandboxTintCanvas) {
      this._sandboxTintCanvas = document.createElement('canvas');
      this._sandboxTintCanvas.width = 128;
      this._sandboxTintCanvas.height = 128;
    }
    const tc = this._sandboxTintCanvas;
    const tctx = tc.getContext('2d');
    tctx.clearRect(0, 0, 128, 128);
    tctx.globalCompositeOperation = 'source-over';
    tctx.drawImage(tipCanvas, 0, 0, 128, 128);
    tctx.globalCompositeOperation = 'source-in';
    tctx.fillStyle = stamp.color;
    tctx.fillRect(0, 0, 128, 128);
    tctx.globalCompositeOperation = 'source-over';

    ctx.save();
    ctx.globalAlpha = clamp(stamp.opacity, 0.02, 1.0);
    ctx.translate(stamp.x, stamp.y);
    ctx.rotate(stamp.angle || 0);
    const sz = clamp(stamp.size, 4, 96);
    ctx.drawImage(tc, -sz * 0.5, -sz * 0.5, sz, sz);
    ctx.restore();
  }

  _updateLivePreviewAndTelemetry() {
    const prevCanvas = _el('tb-live-preview');
    const tel = _el('tb-live-telemetry');
    if (!prevCanvas || !this.ts) return;

    const ctx = prevCanvas.getContext('2d');
    ctx.clearRect(0, 0, prevCanvas.width, prevCanvas.height);

    const activeIdx = this.ts.isActive() ? this.ts.runtime.activeSlotIdx : this.editSlotIdx;
    const slot = this.ts.slots[activeIdx] || this.ts.slots[0];
    const baseTip = slot?.frames?.[this.ts.runtime.frameIdx % Math.max(1, slot?.frames?.length || 1)] || slot?.frames?.[0] || this.app?.tipManager?.selectedTipCanvas;
    const tipCanvas = this.ts.isActive() ? this.ts.getLiveTipCanvas(baseTip) : baseTip;

    const r = this.ts.runtime;
    if (tipCanvas) {
      const tintColor = this.ts.isActive()
        ? this.ts.applyColorModifiers(this.sandboxTestColor || '#111111')
        : '#111111';

      if (!this._previewTintCanvas) {
        this._previewTintCanvas = document.createElement('canvas');
        this._previewTintCanvas.width = 128;
        this._previewTintCanvas.height = 128;
      }
      const tc = this._previewTintCanvas;
      const tctx = tc.getContext('2d');
      tctx.clearRect(0, 0, 128, 128);
      tctx.globalCompositeOperation = 'source-over';
      tctx.drawImage(tipCanvas, 0, 0, 128, 128);
      tctx.globalCompositeOperation = 'source-in';
      tctx.fillStyle = tintColor;
      tctx.fillRect(0, 0, 128, 128);
      tctx.globalCompositeOperation = 'source-over';

      ctx.save();
      ctx.globalAlpha = this.ts.isActive() ? clamp(r.opacityMult, 0.05, 1.0) : 1.0;
      ctx.translate(prevCanvas.width * 0.5, prevCanvas.height * 0.5);
      if (this.ts.isActive()) {
        ctx.rotate((r.rotDeg * Math.PI) / 180);
        const s = clamp(r.scaleMult, 0.25, 1.8) * 44;
        ctx.drawImage(tc, -s * 0.5, -s * 0.5, s, s);
      } else {
        ctx.drawImage(tc, -24, -24, 48, 48);
      }
      ctx.restore();
    }

    if (tel) {
      if (this.ts.isActive()) {
        const fTotal = Math.max(1, slot?.frames?.length || 1);
        tel.textContent = `TIP ${r.activeSlotIdx + 1} · F${(r.frameIdx % fTotal) + 1}/${fTotal} · ROT ${Math.round(r.rotDeg)}° · SCL ${Math.round(r.scaleMult * 100)}% · TRIM ${Math.round(r.alphaTrim)}% · HUE ${Math.round(r.hueDeg)}°`;
      } else {
        tel.textContent = `EDITING TIP ${this.editSlotIdx + 1} · INTERACTIVE OFF (VANILLA TIP ACTIVE)`;
      }
    }

    // Update animated frame thumbnail for multi-frame GIF cards in flow bar
    const cards = document.querySelectorAll('#tb-flow-cards .tb-slot-card');
    cards.forEach((card, idx) => {
      const s = this.ts.slots[idx];
      if (!s || s.frames.length <= 1) return;
      const cv = card.querySelector('canvas');
      if (!cv) return;
      const fi = (idx === activeIdx)
        ? (r.frameIdx % s.frames.length)
        : (Math.floor(performance.now() / Math.max(40, 1000 / Math.max(1, s.fps || 12))) % s.frames.length);
      const fr = s.frames[fi];
      if (fr && cv._lastRenderedFrame !== fr) {
        const cctx = cv.getContext('2d');
        cctx.clearRect(0, 0, 48, 48);
        cctx.drawImage(fr, 0, 0, 48, 48);
        cv._lastRenderedFrame = fr;
      }
    });
  }

  _highlightActiveRuntimeCard() {
    const cards = document.querySelectorAll('#tb-flow-cards .tb-slot-card');
    const rtIdx = this.ts?.isActive() ? this.ts.runtime.activeSlotIdx : -1;
    cards.forEach((card, idx) => {
      card.classList.toggle('is-runtime-active', idx === rtIdx);
    });
  }

  _renderAll() {
    this._updateHeaderControls();
    this._updateUndoRedoButtons();
    this._renderFlowBar();
    this._renderInspectorControls();
    this._renderScriptTree();
    this._updateLivePreviewAndTelemetry();
  }

  _updateHeaderControls() {
    const titleEl = _el('tb-modal-title');
    if (titleEl) {
      const tm = this.app?.tipManager;
      const label = tm && tm.activeBankIndex >= 0
        ? `MAIN #${tm.activeBankIndex + 1}`
        : (tm && tm.activeGeneratedIndex >= 0 ? `GEN #${tm.activeGeneratedIndex + 1}` : 'ACTIVE TIP');
      titleEl.textContent = `BRUSHTIP BRANCHES // ${label}`;
    }

    const toggleBtn = _el('btn-tb-toggle-enabled');
    if (toggleBtn && this.ts) {
      const active = this.ts.isActive();
      toggleBtn.textContent = active ? '\u26A1\uFE0E INTERACTIVE: ON' : '\u26A1\uFE0E INTERACTIVE: OFF';
      toggleBtn.classList.toggle('is-active', active);
    }
  }

  _renderFlowBar() {
    const cardsHost = _el('tb-flow-cards');
    const arrowsSvg = _el('tb-flow-arrows');
    if (!cardsHost || !this.ts) return;

    cardsHost.innerHTML = '';
    for (let i = 0; i < TIP_STUDIO_SLOT_COUNT; i++) {
      const slot = this.ts.slots[i];
      const card = document.createElement('div');
      card.className = 'tb-slot-card';
      if (i === this.editSlotIdx) card.classList.add('is-edit-selected');
      if (this.ts.isActive() && this.ts.runtime.activeSlotIdx === i) card.classList.add('is-runtime-active');
      if (slot.frames.length === 0) card.classList.add('is-empty');

      const header = document.createElement('div');
      header.className = 'tb-slot-card-head';
      const title = document.createElement('span');
      title.textContent = `TIP ${i + 1}`;
      header.appendChild(title);

      if ((slot.script?.blocks?.length || 0) > 0) {
        const badge = document.createElement('span');
        badge.className = 'tb-slot-script-pill';
        badge.textContent = '\u26A1\uFE0E';
        badge.title = `${slot.script.blocks.length} script root(s)`;
        header.appendChild(badge);
      }
      card.appendChild(header);

      const thumb = document.createElement('canvas');
      thumb.width = 48;
      thumb.height = 48;
      if (slot.frames[0]) {
        thumb.getContext('2d').drawImage(slot.frames[0], 0, 0, 48, 48);
        thumb._lastRenderedFrame = slot.frames[0];
      }
      card.appendChild(thumb);

      const foot = document.createElement('div');
      foot.className = 'tb-slot-card-foot';
      if (slot.frames.length > 1) foot.textContent = `GIF ${slot.frames.length}F`;
      else if (slot.sourceKind === 'noise') foot.textContent = 'NOISE';
      else if (slot.frames.length === 1) foot.textContent = 'STATIC';
      else foot.textContent = 'EMPTY';
      card.appendChild(foot);

      card.onclick = () => {
        this.editSlotIdx = i;
        const firstBlock = this.ts.slots[i]?.script?.blocks?.[0];
        this.selectedContainerId = firstBlock ? firstBlock.id : null;
        this._renderAll();
      };
      cardsHost.appendChild(card);
    }

    // Draw SVG flow curves between slots that reference each other with SWITCH TO TIP
    if (arrowsSvg) {
      requestAnimationFrame(() => {
        const hostRect = cardsHost.getBoundingClientRect();
        if (!hostRect || hostRect.width <= 0) return;
        const cardEls = cardsHost.querySelectorAll('.tb-slot-card');
        arrowsSvg.innerHTML = `<defs><marker id="tb-arrow-head" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#facc15"/></marker></defs>`;

        for (let i = 0; i < TIP_STUDIO_SLOT_COUNT; i++) {
          const targets = new Set();
          _collectSwitchTargets(this.ts.slots[i]?.script?.blocks, targets);
          const fromEl = cardEls[i];
          if (!fromEl || targets.size === 0) continue;
          const r1 = fromEl.getBoundingClientRect();
          const x1 = r1.left - hostRect.left + r1.width * 0.5;
          const y1 = r1.height + 2;

          targets.forEach((tIdx) => {
            const toEl = cardEls[tIdx];
            if (!toEl || tIdx === i) return;
            const r2 = toEl.getBoundingClientRect();
            const x2 = r2.left - hostRect.left + r2.width * 0.5;
            const y2 = r2.height + 2;
            const span = Math.abs(x2 - x1);
            const dip = Math.min(20, 8 + span * 0.04);
            const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
            path.setAttribute('d', `M ${x1} ${y1} Q ${(x1 + x2) * 0.5} ${y1 + dip} ${x2} ${y2}`);
            path.setAttribute('fill', 'none');
            path.setAttribute('stroke', '#facc15');
            path.setAttribute('stroke-width', '2');
            path.setAttribute('marker-end', 'url(#tb-arrow-head)');
            arrowsSvg.appendChild(path);
          });
        }
      });
    }
  }

  _renderPalette() {
    const host = _el('tb-palette-list');
    if (!host) return;
    host.innerHTML = '';

    const groups = [
      { title: 'EVENTS (ROOT)', filter: (b) => b.kind === 'hat' },
      { title: 'CONDITIONS (C-BLOCK)', filter: (b) => b.kind === 'cond' },
      { title: 'SHAPE / TIP FLOW', filter: (b) => b.category === 'shape' },
      { title: 'COLOR / CHROMA', filter: (b) => b.category === 'color' },
      { title: 'PAINT', filter: (b) => b.category === 'paint' }
    ];

    groups.forEach((g) => {
      const wrap = document.createElement('div');
      wrap.className = 'tb-pal-group';
      const head = document.createElement('div');
      head.className = 'tb-pal-group-title';
      head.textContent = g.title;
      wrap.appendChild(head);

      BLOCK_CATALOG.filter(g.filter).forEach((def) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'tb-pal-block';
        btn.draggable = true;
        btn.style.borderLeftColor = def.color;
        btn.title = def.desc || def.label;
        btn.textContent = def.label;

        btn.onclick = () => {
          this._insertCatalogBlock(def.type, this.selectedContainerId);
        };
        btn.ondragstart = () => {
          this.dragState = { source: 'palette', type: def.type };
        };
        btn.ondragend = () => {
          this.dragState = null;
        };
        wrap.appendChild(btn);
      });

      host.appendChild(wrap);
    });
  }

  _findBlockContext(list, blockId, parentContainer = null) {
    if (!Array.isArray(list)) return null;
    for (let i = 0; i < list.length; i++) {
      const b = list[i];
      if (!b) continue;
      if (b.id === blockId) return { list, index: i, block: b, parent: parentContainer };
      if (Array.isArray(b.children)) {
        const hit = this._findBlockContext(b.children, blockId, b);
        if (hit) return hit;
      }
    }
    return null;
  }

  _insertCatalogBlock(type, targetContainerId = null) {
    const slot = this.ts?.slots?.[this.editSlotIdx];
    if (!slot) return;
    this._pushUndoSnapshot();
    const newBlk = createBlockFromType(type);

    if (newBlk.kind === 'hat') {
      slot.script.blocks.push(newBlk);
      this.selectedContainerId = newBlk.id;
    } else {
      let target = targetContainerId ? this._findBlockContext(slot.script.blocks, targetContainerId)?.block : null;
      if (!target || !Array.isArray(target.children)) {
        // Fallback to first hat, or create a default WHILE DRAWING hat
        if (slot.script.blocks.length === 0) {
          const defaultHat = createBlockFromType('on_draw');
          slot.script.blocks.push(defaultHat);
        }
        target = slot.script.blocks[0];
      }
      if (!Array.isArray(target.children)) target.children = [];
      target.children.push(newBlk);
      if (newBlk.kind === 'cond') {
        this.selectedContainerId = newBlk.id;
      } else {
        this.selectedContainerId = target.id;
      }
    }

    this.ts._liveOutputCacheKey = '';
    this.ts._ensureAlwaysLoop();
    this.ts._refreshTipBadgeFlag();
    this.ts.scheduleSave();
    this._renderFlowBar();
    this._renderScriptTree();
  }

  _moveTreeBlockToContainer(blockId, targetContainerId) {
    const slot = this.ts?.slots?.[this.editSlotIdx];
    if (!slot || blockId === targetContainerId) return;
    const srcCtx = this._findBlockContext(slot.script.blocks, blockId);
    if (!srcCtx) return;

    if (srcCtx.block.kind === 'hat') {
      // Root hat stays at root
      return;
    }
    // Prevent dropping parent inside its own subtree
    if (targetContainerId && this._findBlockContext(srcCtx.block.children || [], targetContainerId)) {
      return;
    }

    let destList = slot.script.blocks[0]?.children;
    if (targetContainerId) {
      const dstCtx = this._findBlockContext(slot.script.blocks, targetContainerId);
      if (dstCtx && Array.isArray(dstCtx.block.children)) {
        destList = dstCtx.block.children;
      }
    }
    if (!Array.isArray(destList)) return;

    this._pushUndoSnapshot();
    const [removed] = srcCtx.list.splice(srcCtx.index, 1);
    destList.push(removed);
    this.ts._ensureAlwaysLoop();
    this.ts.scheduleSave();
    this._renderFlowBar();
    this._renderScriptTree();
  }

  _attachSmartBlockDrag(el, blkId) {
    el.draggable = false;
    const enableOrDisable = (e) => {
      const isCtrl = Boolean(e.target.closest('input, select, button, option, textarea'));
      if (isCtrl) {
        el.draggable = false;
        e.stopPropagation();
      } else {
        el.draggable = true;
      }
    };
    const clearDrag = () => {
      el.draggable = false;
    };
    el.onpointerdown = enableOrDisable;
    el.onmousedown = enableOrDisable;
    el.onpointerup = clearDrag;
    el.onmouseup = clearDrag;
    el.ondragstart = (e) => {
      if (e.target.closest('input, select, button, option, textarea')) {
        e.preventDefault();
        el.draggable = false;
        return;
      }
      e.stopPropagation();
      this.dragState = { source: 'tree', blockId: blkId };
    };
    el.ondragend = () => {
      el.draggable = false;
      this.dragState = null;
    };
  }

  _bindNumberInput(inp, getVal, setVal) {
    let preSnap = null;
    let startVal = Number(getVal()) || 0;
    inp.onpointerdown = (e) => e.stopPropagation();
    inp.onmousedown = (e) => e.stopPropagation();
    inp.onfocus = () => {
      preSnap = this._captureHistorySnapshot();
      startVal = Number(getVal()) || 0;
    };
    inp.onchange = () => {
      const next = Number(inp.value) || 0;
      if (next !== startVal && preSnap) {
        this._pushUndoSnapshot(preSnap);
      }
      preSnap = null;
      startVal = next;
      setVal(next);
      this.ts.scheduleSave();
    };
  }

  _renderScriptTree() {
    const host = _el('tb-blocks-canvas');
    const slotLabel = _el('tb-edit-slot-label');
    if (slotLabel) {
      slotLabel.textContent = `SCRIPT FOR TIP ${this.editSlotIdx + 1}`;
    }
    if (!host || !this.ts) return;

    const slot = this.ts.slots[this.editSlotIdx];
    const blocks = slot?.script?.blocks || [];
    host.innerHTML = '';

    if (blocks.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'tb-blocks-empty';
      empty.innerHTML = `NO SCRATCH BLOCKS IN <strong>TIP ${this.editSlotIdx + 1}</strong>.<br>CLICK AN EVENT BLOCK LIKE <strong>ALWAYS</strong> OR <strong>WHILE DRAWING</strong> ON THE LEFT, OR LOAD A RECIPE ABOVE.`;
      host.appendChild(empty);
      return;
    }

    const renderBlockNode = (blk, list, index) => {
      const def = BLOCK_CATALOG.find((d) => d.type === blk.type) || { color: '#ffffff', label: blk.type };

      if (blk.kind === 'hat') {
        const el = document.createElement('div');
        el.className = 'tb-hat-block';
        if (this.selectedContainerId === blk.id) el.classList.add('is-target-container');

        const head = document.createElement('div');
        head.className = 'tb-hat-head';
        head.style.background = def.color;

        const title = document.createElement('span');
        title.className = 'tb-blk-title';
        title.textContent = def.label;
        head.appendChild(title);

        const controls = this._buildBlockActionControls(blk, list, index, true);
        head.appendChild(controls);
        el.appendChild(head);

        const body = document.createElement('div');
        body.className = 'tb-c-body';
        body.dataset.containerId = blk.id;
        if (!blk.children || blk.children.length === 0) {
          const hint = document.createElement('div');
          hint.className = 'tb-drop-hint';
          hint.textContent = 'SNAP CONDITION OR ACTION BLOCKS HERE';
          hint.onclick = () => {
            this.selectedContainerId = blk.id;
            this._renderScriptTree();
          };
          body.appendChild(hint);
        } else {
          blk.children.forEach((ch, ci) => body.appendChild(renderBlockNode(ch, blk.children, ci)));
        }
        el.appendChild(body);
        return el;
      }

      if (blk.kind === 'cond') {
        const el = document.createElement('div');
        el.className = 'tb-cond-block';
        if (this.selectedContainerId === blk.id) el.classList.add('is-target-container');
        this._attachSmartBlockDrag(el, blk.id);

        const head = document.createElement('div');
        head.className = 'tb-cond-head';
        head.style.background = def.color;

        const title = document.createElement('span');
        title.className = 'tb-blk-title';
        title.textContent = def.label;
        head.appendChild(title);

        if (blk.type === 'if_pressure' || blk.type === 'if_speed') {
          const cmpSel = document.createElement('select');
          cmpSel.className = 'tb-inline-sel';
          ['>', '<'].forEach((op) => {
            const o = document.createElement('option');
            o.value = op;
            o.textContent = op;
            if ((blk.cmp || '>') === op) o.selected = true;
            cmpSel.appendChild(o);
          });
          cmpSel.onchange = () => {
            this._pushUndoSnapshot();
            blk.cmp = cmpSel.value;
            this.ts.scheduleSave();
          };
          head.appendChild(cmpSel);
        }

        const valInp = document.createElement('input');
        valInp.type = 'number';
        valInp.className = 'tb-inline-num';
        valInp.value = String(blk.val ?? 20);
        this._bindNumberInput(valInp, () => blk.val ?? 20, (v) => { blk.val = v; });
        head.appendChild(valInp);

        const tweenRow = document.createElement('div');
        tweenRow.className = 'tb-cond-tweens';

        const easeSel = this._makeSelect([
          ['inOut', 'EASE IN-OUT'],
          ['out', 'EASE OUT'],
          ['in', 'EASE IN'],
          ['linear', 'LINEAR'],
          ['bounce', 'BOUNCE']
        ], blk.ease || 'inOut', (v) => {
          this._pushUndoSnapshot();
          blk.ease = v;
          this.ts.scheduleSave();
        });

        const spdSel = this._makeSelect([
          ['slow', 'SLOW'],
          ['med', 'MED'],
          ['fast', 'FAST'],
          ['snap', 'SNAP']
        ], blk.tweenSpeed || 'med', (v) => {
          this._pushUndoSnapshot();
          blk.tweenSpeed = v;
          this.ts.scheduleSave();
        });

        const elseSel = this._makeSelect([
          ['glide', 'ELSE: GLIDE BACK'],
          ['hold', 'ELSE: HOLD'],
          ['reset', 'ELSE: RESET']
        ], blk.elseMode || 'glide', (v) => {
          this._pushUndoSnapshot();
          blk.elseMode = v;
          this.ts.scheduleSave();
        });

        tweenRow.appendChild(easeSel);
        tweenRow.appendChild(spdSel);
        tweenRow.appendChild(elseSel);

        const controls = this._buildBlockActionControls(blk, list, index, true);
        head.appendChild(controls);
        el.appendChild(head);
        el.appendChild(tweenRow);

        const body = document.createElement('div');
        body.className = 'tb-c-body';
        body.dataset.containerId = blk.id;
        if (!blk.children || blk.children.length === 0) {
          const hint = document.createElement('div');
          hint.className = 'tb-drop-hint';
          hint.textContent = 'DROP NESTED CONDITIONS OR ACTIONS HERE';
          hint.onclick = () => {
            this.selectedContainerId = blk.id;
            this._renderScriptTree();
          };
          body.appendChild(hint);
        } else {
          blk.children.forEach((ch, ci) => body.appendChild(renderBlockNode(ch, blk.children, ci)));
        }
        el.appendChild(body);

        const footCap = document.createElement('div');
        footCap.className = 'tb-c-cap';
        footCap.style.background = def.color;
        el.appendChild(footCap);
        return el;
      }

      // Action Block
      const el = document.createElement('div');
      el.className = 'tb-act-block';
      el.style.borderLeftColor = def.color;
      this._attachSmartBlockDrag(el, blk.id);

      const left = document.createElement('div');
      left.className = 'tb-act-left';

      const title = document.createElement('span');
      title.className = 'tb-blk-title';
      title.textContent = def.label;
      left.appendChild(title);

      if (blk.type === 'switch_tip') {
        const slotOpts = [];
        for (let s = 0; s < TIP_STUDIO_SLOT_COUNT; s++) {
          slotOpts.push([String(s), `TIP ${s + 1}`]);
        }
        const slotSel = this._makeSelect(slotOpts, String(blk.targetSlot ?? 1), (v) => {
          this._pushUndoSnapshot();
          blk.targetSlot = Number(v) || 0;
          this.ts.scheduleSave();
          this._renderFlowBar();
        });
        left.appendChild(slotSel);
      } else {
        const modes = blk.type === 'rotate'
          ? [['add', '+='], ['sub', '-='], ['set', '='], ['mul_speed', '×SPD'], ['mul_press', '×PRS'], ['rand', 'RAND']]
          : (blk.type === 'next_frame')
            ? [['set', '='], ['add', '+='], ['rand', 'RAND']]
            : [['set', '='], ['add', '+='], ['sub', '-='], ['rand', 'RAND'], ['mul_speed', '×SPD'], ['mul_press', '×PRS']];

        const modeSel = this._makeSelect(modes, blk.mode || 'set', (v) => {
          this._pushUndoSnapshot();
          blk.mode = v;
          if (v === 'rand' && blk.val2 === undefined) blk.val2 = (Number(blk.val) || 0) + 15;
          this.ts.scheduleSave();
          this._renderScriptTree();
        });
        left.appendChild(modeSel);

        const v1 = document.createElement('input');
        v1.type = 'number';
        v1.className = 'tb-inline-num';
        v1.value = String(blk.val ?? 0);
        this._bindNumberInput(v1, () => blk.val ?? 0, (v) => { blk.val = v; });
        left.appendChild(v1);

        if (blk.mode === 'rand') {
          const toLbl = document.createElement('span');
          toLbl.className = 'tb-inline-to';
          toLbl.textContent = '..';
          left.appendChild(toLbl);

          const v2 = document.createElement('input');
          v2.type = 'number';
          v2.className = 'tb-inline-num';
          v2.value = String(blk.val2 ?? 10);
          this._bindNumberInput(v2, () => blk.val2 ?? 10, (v) => { blk.val2 = v; });
          left.appendChild(v2);
        }
      }

      el.appendChild(left);
      el.appendChild(this._buildBlockActionControls(blk, list, index, false));
      return el;
    };

    blocks.forEach((b, i) => host.appendChild(renderBlockNode(b, blocks, i)));
  }

  _makeSelect(pairs, currentVal, onChange) {
    const sel = document.createElement('select');
    sel.className = 'tb-inline-sel';
    pairs.forEach(([val, lbl]) => {
      const opt = document.createElement('option');
      opt.value = val;
      opt.textContent = lbl;
      if (String(currentVal) === String(val)) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.onchange = () => onChange(sel.value);
    return sel;
  }

  _buildBlockActionControls(blk, list, index, isContainer) {
    const wrap = document.createElement('div');
    wrap.className = 'tb-blk-ctrl';

    if (isContainer) {
      const tgt = document.createElement('button');
      tgt.type = 'button';
      tgt.className = 'tb-mini-act' + (this.selectedContainerId === blk.id ? ' is-selected' : '');
      tgt.title = 'Snap new palette blocks inside here';
      tgt.textContent = this.selectedContainerId === blk.id ? '● TARGET' : 'TARGET';
      tgt.onclick = (e) => {
        e.stopPropagation();
        this.selectedContainerId = blk.id;
        this._renderScriptTree();
      };
      wrap.appendChild(tgt);
    }

    const up = document.createElement('button');
    up.type = 'button';
    up.className = 'tb-mini-act';
    up.textContent = '▲';
    up.disabled = index === 0;
    up.onclick = (e) => {
      e.stopPropagation();
      if (index > 0) {
        this._pushUndoSnapshot();
        const tmp = list[index - 1];
        list[index - 1] = list[index];
        list[index] = tmp;
        this.ts.scheduleSave();
        this._renderScriptTree();
      }
    };
    wrap.appendChild(up);

    const dn = document.createElement('button');
    dn.type = 'button';
    dn.className = 'tb-mini-act';
    dn.textContent = '▼';
    dn.disabled = index >= list.length - 1;
    dn.onclick = (e) => {
      e.stopPropagation();
      if (index < list.length - 1) {
        this._pushUndoSnapshot();
        const tmp = list[index + 1];
        list[index + 1] = list[index];
        list[index] = tmp;
        this.ts.scheduleSave();
        this._renderScriptTree();
      }
    };
    wrap.appendChild(dn);

    const dup = document.createElement('button');
    dup.type = 'button';
    dup.className = 'tb-mini-act';
    dup.textContent = '⧉';
    dup.title = 'Duplicate block';
    dup.onclick = (e) => {
      e.stopPropagation();
      this._pushUndoSnapshot();
      const copy = _deepCloneBlocks([blk], false)[0];
      list.splice(index + 1, 0, copy);
      this.ts.scheduleSave();
      this._renderFlowBar();
      this._renderScriptTree();
    };
    wrap.appendChild(dup);

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'tb-mini-act is-danger';
    del.textContent = '×';
    del.title = 'Remove block';
    del.onclick = (e) => {
      e.stopPropagation();
      this._pushUndoSnapshot();
      list.splice(index, 1);
      if (this.selectedContainerId === blk.id) {
        const first = this.ts?.slots?.[this.editSlotIdx]?.script?.blocks?.[0];
        this.selectedContainerId = first ? first.id : null;
      }
      this.ts._ensureAlwaysLoop();
      this.ts._refreshTipBadgeFlag();
      this.ts.scheduleSave();
      this._renderFlowBar();
      this._renderScriptTree();
    };
    wrap.appendChild(del);

    return wrap;
  }

  _renderInspectorControls() {
    const slot = this.ts?.slots?.[this.editSlotIdx];
    if (!slot) return;

    const slotBadge = _el('tb-inspector-slot-badge');
    if (slotBadge) {
      slotBadge.textContent = `TIP ${this.editSlotIdx + 1} (${slot.sourceKind.toUpperCase()})`;
    }

    const gifBox = _el('tb-gif-controls-box');
    if (gifBox) {
      gifBox.classList.toggle('hidden', slot.frames.length <= 1);
      const fpsInp = _el('rng-tb-gif-fps');
      const fpsLbl = _el('lbl-tb-gif-fps');
      const modeSel = _el('sel-tb-gif-mode');
      const strip = _el('tb-gif-frames-strip');
      if (fpsInp) fpsInp.value = String(slot.fps || 12);
      if (fpsLbl) fpsLbl.textContent = `${slot.fps || 12} FPS`;
      if (modeSel) modeSel.value = slot.playMode || 'loop';
      if (strip) {
        strip.innerHTML = '';
        const showMax = Math.min(slot.frames.length, 16);
        for (let i = 0; i < showMax; i++) {
          const fc = document.createElement('canvas');
          fc.width = 24;
          fc.height = 24;
          fc.getContext('2d').drawImage(slot.frames[i], 0, 0, 24, 24);
          fc.title = `Frame ${i + 1}`;
          strip.appendChild(fc);
        }
      }
    }

    // Sync Noise Generator inputs
    const nc = slot.noiseConfig || {};
    const kindSel = _el('sel-tb-noise-kind');
    const scaleRng = _el('rng-tb-noise-scale');
    const contrastRng = _el('rng-tb-noise-contrast');
    const seedNum = _el('num-tb-noise-seed');
    const invChk = _el('chk-tb-noise-invert');
    const radChk = _el('chk-tb-noise-radial');
    if (kindSel) kindSel.value = nc.kind || 'fbm';
    if (scaleRng) scaleRng.value = String(nc.scale ?? 4.5);
    if (contrastRng) contrastRng.value = String(nc.contrast ?? 1.4);
    if (seedNum) seedNum.value = String(nc.seed ?? 1337);
    if (invChk) invChk.checked = Boolean(nc.invert);
    if (radChk) radChk.checked = nc.radialFade !== undefined ? Boolean(nc.radialFade) : true;
  }

  _statusNotify(msg) {
    if (this.app && typeof this.app._status === 'function') {
      this.app._status(msg);
    }
  }
}
