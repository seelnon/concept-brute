const TIP_SETTING_KEYS = [
  'paintHeight', 'oiliness', 'airbrush', 'spacing',
  'pressureEnabled', 'pressureOpacityInfluence', 'pressureSizeInfluence',
  'jitterSize', 'jitterAngle', 'jitterPos', 'jitterHue',
  'smudgeFlowBoost', '_smudgeCalibratedV2', 'smudgePickup', 'smudgeAlpha',
  'brushSharpen', 'wireDensity', 'wireRange', 'wireMinDist',
  'airWetness', 'airStreamFlow', 'airBloom', 'airEdge', 'airGranulation',
  'airBackrunEnabled', 'airBackrun', 'airGravityDrip', 'airWaterTension',
  'airTipPour', 'airFollowStroke', 'airTipAngle', 'airTipHardness',
  'airPressureFlow', 'airUseHeightmap', 'airHeightSource',
  'speedHeight', 'speedWater', 'fluidHeightShield',
  'sumiUseHeightmap', 'sumiHeightSource', 'sumiMaxWater', 'sumiPressureGate',
  'sumiQuality', 'sumiZoomProject', 'sumiPauseWhilePainting', 'presetOverrides'
];

const TIP_MAX_HISTORY = 40;

export function buildTipCanvasFromSource(src, mode = 'auto') {
  if (!src) return null;
  const srcW = src.width || src.naturalWidth || src.videoWidth || 0;
  const srcH = src.height || src.naturalHeight || src.videoHeight || 0;
  if (srcW <= 0 || srcH <= 0) return null;

  const targetSize = 128;
  const fitScale = Math.min(targetSize / srcW, targetSize / srcH);
  const dstW = Math.max(1, Math.min(targetSize, Math.round(srcW * fitScale)));
  const dstH = Math.max(1, Math.min(targetSize, Math.round(srcH * fitScale)));
  const dstX = Math.floor((targetSize - dstW) / 2);
  const dstY = Math.floor((targetSize - dstH) / 2);

  // Progressive halving downscale so large sources (e.g., 2000x2000) sample cleanly into 128x128
  let current = src;
  let curW = srcW;
  let curH = srcH;
  while (curW > dstW * 2 || curH > dstH * 2) {
    const nextW = Math.max(dstW, Math.round(curW * 0.5));
    const nextH = Math.max(dstH, Math.round(curH * 0.5));
    const stepCanvas = document.createElement('canvas');
    stepCanvas.width = nextW;
    stepCanvas.height = nextH;
    const stepCtx = stepCanvas.getContext('2d');
    stepCtx.imageSmoothingEnabled = true;
    stepCtx.imageSmoothingQuality = 'high';
    stepCtx.drawImage(current, 0, 0, curW, curH, 0, 0, nextW, nextH);
    current = stepCanvas;
    curW = nextW;
    curH = nextH;
  }

  const out = document.createElement('canvas');
  out.width = targetSize;
  out.height = targetSize;
  const outCtx = out.getContext('2d', { willReadFrequently: true });
  outCtx.imageSmoothingEnabled = true;
  outCtx.imageSmoothingQuality = 'high';
  outCtx.clearRect(0, 0, targetSize, targetSize);
  outCtx.drawImage(current, 0, 0, curW, curH, dstX, dstY, dstW, dstH);

  if (mode === 'raw') return out;

  const imgData = outCtx.getImageData(0, 0, targetSize, targetSize);
  const data = imgData.data;

  if (mode === 'import' || mode === 'auto') {
    let transparentCount = 0;
    const innerTotal = dstW * dstH;
    for (let y = dstY; y < dstY + dstH; y++) {
      for (let x = dstX; x < dstX + dstW; x++) {
        const idx = (y * targetSize + x) * 4;
        if (data[idx + 3] < 245) transparentCount++;
      }
    }

    const useSourceAlpha = transparentCount > innerTotal * 0.02;
    let darkBg = false;
    if (!useSourceAlpha) {
      let edgeLumSum = 0;
      let edgeCount = 0;
      const sampleEdge = (px, py) => {
        const cx = Math.max(dstX, Math.min(dstX + dstW - 1, px));
        const cy = Math.max(dstY, Math.min(dstY + dstH - 1, py));
        const idx = (cy * targetSize + cx) * 4;
        edgeLumSum += 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
        edgeCount++;
      };
      sampleEdge(dstX, dstY);
      sampleEdge(dstX + dstW - 1, dstY);
      sampleEdge(dstX, dstY + dstH - 1);
      sampleEdge(dstX + dstW - 1, dstY + dstH - 1);
      sampleEdge(dstX + Math.floor(dstW / 2), dstY);
      sampleEdge(dstX + Math.floor(dstW / 2), dstY + dstH - 1);
      sampleEdge(dstX, dstY + Math.floor(dstH / 2));
      sampleEdge(dstX + dstW - 1, dstY + Math.floor(dstH / 2));
      darkBg = edgeCount > 0 && (edgeLumSum / edgeCount) < 128;
    }

    for (let i = 0; i < data.length; i += 4) {
      const a = data[i + 3];
      if (a === 0) {
        data[i] = 0;
        data[i + 1] = 0;
        data[i + 2] = 0;
        continue;
      }
      if (useSourceAlpha) {
        data[i] = 0;
        data[i + 1] = 0;
        data[i + 2] = 0;
      } else {
        const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        const strength = darkBg ? lum : (255 - lum);
        data[i] = 0;
        data[i + 1] = 0;
        data[i + 2] = 0;
        data[i + 3] = Math.max(0, Math.min(255, Math.round((strength * a) / 255)));
      }
    }
    outCtx.putImageData(imgData, 0, 0);
  } else if (mode === 'snap') {
    for (let i = 0; i < data.length; i += 4) {
      const grayscale = (data[i] + data[i + 1] + data[i + 2]) / 3;
      const alpha = 255 - grayscale;
      data[i] = 0;
      data[i + 1] = 0;
      data[i + 2] = 0;
      data[i + 3] = Math.min(255, Math.round((alpha * data[i + 3]) / 255));
    }
    outCtx.putImageData(imgData, 0, 0);
  }

  return out;
}

export class TipManager {
  constructor(container, onTipChange, storage = null, options = {}) {
    this.container = container;
    this.onTipChange = onTipChange;
    this.storage = storage;
    this.onGeneratedSlotRegenerated = options?.onGeneratedSlotRegenerated || null;
    this.tips = [];
    this.defaults = [];
    this.generatedTips = [];
    this.activeBankIndex = 0;
    this.activeGeneratedIndex = -1;
    this.selectedTipCanvas = null;
    this.editorCanvas = document.getElementById('tip-editor-canvas');
    this.editorCtx = this.editorCanvas.getContext('2d');
    this.isEraser = false;
    this.shouldDeferSave = null;
    this._saveTimer = null;
    this._saveIdleId = null;
    this._storageDirty = false;
    this._lastSavedBankIdx = null;
    this._lastSavedGenIdx = null;
    this._lastDrawnEditorCanvas = null;
    this._isPanelHovered = false;
    this._isDrawingEditor = false;
    this._preStrokeSnapshot = null;
    this._isUiReady = false;

    this.ready = this.init();
  }

  _cloneTipCanvas(srcCanvas) {
    const c = document.createElement('canvas');
    c.width = 128;
    c.height = 128;
    if (srcCanvas) {
      c.getContext('2d').drawImage(srcCanvas, 0, 0, 128, 128);
    }
    c._tipVersion = ((this.selectedTipCanvas && this.selectedTipCanvas._tipVersion) || 0) + 1;
    return c;
  }

  _ensureTipHistory(tip) {
    if (!tip) return;
    if (!Array.isArray(tip._undoStack)) tip._undoStack = [];
    if (!Array.isArray(tip._redoStack)) tip._redoStack = [];
  }

  _pushTipHistorySnapshot(tip, snapshotCanvas) {
    if (!tip || !snapshotCanvas) return;
    this._ensureTipHistory(tip);
    tip._undoStack.push(this._cloneTipCanvas(snapshotCanvas));
    if (tip._undoStack.length > TIP_MAX_HISTORY) {
      tip._undoStack.shift();
    }
    tip._redoStack.length = 0;
  }

  _applyTipHistoryCanvas(tip, canvas) {
    if (!tip || !canvas) return;
    const nextCanvas = this._cloneTipCanvas(canvas);
    tip.canvas = nextCanvas;
    tip._cachedBlob = null;
    tip._bitmapDirty = true;
    this.selectedTipCanvas = nextCanvas;
    if (this.editorCtx) {
      this.editorCtx.save();
      this.editorCtx.globalCompositeOperation = 'source-over';
      this.editorCtx.clearRect(0, 0, 128, 128);
      this.editorCtx.drawImage(nextCanvas, 0, 0);
      this.editorCtx.restore();
    }
    this._lastDrawnEditorCanvas = nextCanvas;
    this._renderPalette(true);
    this._updateActiveTip();
    this._scheduleSaveToStorage();
  }

  isPanelHovered() {
    const panel = document.getElementById('panel-brush-tips');
    return Boolean(this._isPanelHovered || this._isDrawingEditor || (panel && panel.matches(':hover')));
  }

  isDrawingEditor() {
    return Boolean(this._isDrawingEditor);
  }

  undoEditor() {
    if (this._isDrawingEditor) return false;
    const target = this.getActiveTip();
    if (!target) return false;
    this._ensureTipHistory(target);
    if (target._undoStack.length === 0) return false;
    const prevCanvas = target._undoStack.pop();
    target._redoStack.push(this._cloneTipCanvas(target.canvas || this.editorCanvas));
    if (target._redoStack.length > TIP_MAX_HISTORY) {
      target._redoStack.shift();
    }
    this._applyTipHistoryCanvas(target, prevCanvas);
    return true;
  }

  redoEditor() {
    if (this._isDrawingEditor) return false;
    const target = this.getActiveTip();
    if (!target) return false;
    this._ensureTipHistory(target);
    if (target._redoStack.length === 0) return false;
    const nextCanvas = target._redoStack.pop();
    target._undoStack.push(this._cloneTipCanvas(target.canvas || this.editorCanvas));
    if (target._undoStack.length > TIP_MAX_HISTORY) {
      target._undoStack.shift();
    }
    this._applyTipHistoryCanvas(target, nextCanvas);
    return true;
  }

  _applyDefaultAdvancedSettings(t, saved = {}) {
    t.paintHeight = saved.paintHeight || 0;
    t.oiliness = saved.oiliness ?? 0.5;
    t.airbrush = saved.airbrush || 0;

    t.spacing = saved.spacing ?? 0.05;
    t.pressureEnabled = saved.pressureEnabled ?? true;
    t.pressureOpacityInfluence = saved.pressureOpacityInfluence ?? 1.0;
    t.pressureSizeInfluence = saved.pressureSizeInfluence ?? 1.0;
    t.jitterSize = saved.jitterSize ?? 0;
    t.jitterAngle = saved.jitterAngle ?? 0;
    t.jitterPos = saved.jitterPos ?? 0;
    t.jitterHue = saved.jitterHue ?? 0;
    const rawSmudgeBoost = (saved.smudgeFlowBoost === 10.0 && !saved._smudgeCalibratedV2)
      ? 1.0
      : (saved.smudgeFlowBoost ?? 1.0);
    t.smudgeFlowBoost = rawSmudgeBoost;
    t._smudgeCalibratedV2 = true;
    t.smudgePickup = saved.smudgePickup ?? 2.0;
    t.smudgeAlpha = saved.smudgeAlpha ?? true;
    t.brushSharpen = saved.brushSharpen ?? 0.0;
    t.wireDensity = saved.wireDensity ?? 30;
    t.wireRange = saved.wireRange ?? 4.0;
    t.wireMinDist = saved.wireMinDist ?? 0.5;
    t.airWetness = saved.airWetness ?? 100;
    t.airStreamFlow = saved.airStreamFlow ?? 100;
    t.airBloom = saved.airBloom ?? 50;
    t.airEdge = saved.airEdge ?? 30;
    t.airGranulation = saved.airGranulation ?? 30;
    t.airBackrunEnabled = saved.airBackrunEnabled ?? false;
    t.airBackrun = saved.airBackrun ?? 55;
    t.airGravityDrip = saved.airGravityDrip ?? 0;
    t.airWaterTension = saved.airWaterTension ?? 55;
    t.airTipPour = saved.airTipPour ?? 100;
    t.airFollowStroke = saved.airFollowStroke ?? false;
    t.airTipAngle = saved.airTipAngle ?? 0;
    t.airTipHardness = saved.airTipHardness ?? 55;
    t.airPressureFlow = saved.airPressureFlow ?? 35;
    t.airUseHeightmap = saved.airUseHeightmap ?? false;
    t.airHeightSource = saved.airHeightSource || 'surface';
    t.speedHeight = saved.speedHeight ?? 0;
    t.speedWater = saved.speedWater ?? 0;
    t.fluidHeightShield = saved.fluidHeightShield ?? 65;
    t.sumiUseHeightmap = saved.sumiUseHeightmap ?? false;
    t.sumiHeightSource = saved.sumiHeightSource || 'surface';
    t.sumiMaxWater = saved.sumiMaxWater ?? 100;
    t.sumiPressureGate = saved.sumiPressureGate ?? 20;
    t.sumiQuality = saved.sumiQuality ?? 2;
    t.sumiZoomProject = !!saved.sumiZoomProject;
    t.sumiPauseWhilePainting = !!saved.sumiPauseWhilePainting;
    t.presetOverrides = (saved.presetOverrides && typeof saved.presetOverrides === 'object')
      ? { ...saved.presetOverrides }
      : null;
  }

  _extractTipSettings(t) {
    const out = {};
    for (let i = 0; i < TIP_SETTING_KEYS.length; i++) {
      const k = TIP_SETTING_KEYS[i];
      if (t[k] !== undefined) out[k] = t[k];
    }
    return out;
  }

  async _decodeSourceToCanvas(srcOrBlob) {
    if (!srcOrBlob) return null;
    if (srcOrBlob instanceof Blob) {
      if (typeof createImageBitmap === 'function') {
        try {
          const bmp = await createImageBitmap(srcOrBlob);
          const c = document.createElement('canvas');
          c.width = 128; c.height = 128;
          c.getContext('2d').drawImage(bmp, 0, 0, 128, 128);
          if (bmp.close) bmp.close();
          return c;
        } catch (_) {}
      }
      const objUrl = URL.createObjectURL(srcOrBlob);
      try {
        return await this._decodeUrlToCanvas(objUrl);
      } finally {
        URL.revokeObjectURL(objUrl);
      }
    }
    if (typeof srcOrBlob === 'string') {
      return this._decodeUrlToCanvas(srcOrBlob);
    }
    return null;
  }

  _decodeUrlToCanvas(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      const timer = setTimeout(() => {
        img.src = '';
        reject(new Error('Tip load timeout'));
      }, 600);
      img.onload = () => {
        clearTimeout(timer);
        const c = document.createElement('canvas');
        c.width = 128; c.height = 128;
        c.getContext('2d').drawImage(img, 0, 0, 128, 128);
        resolve(c);
      };
      img.onerror = () => {
        clearTimeout(timer);
        reject(new Error('Tip load error'));
      };
      img.src = url;
    });
  }

  _canvasToBlob(canvas) {
    if (!canvas) return Promise.resolve(null);
    return new Promise((resolve) => {
      try {
        canvas.toBlob((blob) => resolve(blob || null), 'image/png');
      } catch (_) {
        resolve(null);
      }
    });
  }

  async init() {
    await this._createDefaultTips();

    for (let i = 0; i < 9; i++) {
      const t = { canvas: null, _cachedBlob: null, _bitmapDirty: false, _settingsDirty: false };
      this._applyDefaultAdvancedSettings(t);
      this.generatedTips.push(t);
    }

    let hasIdbSlots = false;
    let migratedGenFromLegacy = false;

    if (this.storage) {
      await this.storage.ensureReady();
      const [slotsMap, savedIndices] = await Promise.all([
        this.storage.loadAllTipSlots(),
        this.storage.loadUiState('tip_indices')
      ]);

      hasIdbSlots = Boolean(slotsMap && Object.keys(slotsMap).length > 0);
      if (hasIdbSlots) {
        const decodeJobs = [];
        for (let i = 0; i < this.tips.length; i++) {
          const rec = slotsMap[`main_${i}`];
          if (rec) {
            const idx = i;
            if (rec.settings) this._applyDefaultAdvancedSettings(this.tips[idx], rec.settings);
            if (rec.blob instanceof Blob && rec.blob.size >= 16) {
              this.tips[idx]._cachedBlob = rec.blob;
              decodeJobs.push(this._decodeSourceToCanvas(rec.blob).then((c) => {
                if (c) this.tips[idx].canvas = c;
              }).catch(() => {}));
            }
          }
        }
        for (let i = 0; i < this.generatedTips.length; i++) {
          const rec = slotsMap[`gen_${i}`];
          if (rec) {
            const idx = i;
            if (rec.settings) this._applyDefaultAdvancedSettings(this.generatedTips[idx], rec.settings);
            if (rec.blob instanceof Blob && rec.blob.size >= 16) {
              this.generatedTips[idx]._cachedBlob = rec.blob;
              decodeJobs.push(this._decodeSourceToCanvas(rec.blob).then((c) => {
                if (c) this.generatedTips[idx].canvas = c;
              }).catch(() => {}));
            }
          }
        }
        if (decodeJobs.length > 0) {
          await Promise.all(decodeJobs);
        }

        if (savedIndices && typeof savedIndices === 'object') {
          if (typeof savedIndices.bankIdx === 'number') this.activeBankIndex = savedIndices.bankIdx;
          if (typeof savedIndices.genIdx === 'number') this.activeGeneratedIndex = savedIndices.genIdx;
        }
      } else {
        // One-time migration from legacy monolithic localStorage base64 JSON strings
        let savedMain = null;
        try {
          const raw = localStorage.getItem('brushTips');
          if (raw) savedMain = JSON.parse(raw);
        } catch (e) {}

        if (savedMain && Array.isArray(savedMain)) {
          const mainPromises = [];
          for (let i = 0; i < savedMain.length && i < this.tips.length; i++) {
            if (savedMain[i]) {
              const idx = i;
              const tipData = (typeof savedMain[i] === 'string') ? { src: savedMain[i] } : savedMain[i];
              this._applyDefaultAdvancedSettings(this.tips[idx], tipData);
              if (tipData.src) {
                mainPromises.push((async () => {
                  try {
                    const res = await fetch(tipData.src);
                    const blob = await res.blob();
                    const c = await this._decodeSourceToCanvas(blob);
                    if (c) {
                      this.tips[idx].canvas = c;
                      this.tips[idx]._cachedBlob = blob;
                      await this.storage.saveTipSlot(`main_${idx}`, {
                        blob,
                        settings: this._extractTipSettings(this.tips[idx]),
                        updatedAt: Date.now()
                      });
                    }
                  } catch (err) {
                    console.warn(`Failed migrating main tip ${idx}:`, err);
                  }
                })());
              }
            }
          }
          await Promise.all(mainPromises);
        }

        let savedGen = null;
        try {
          const raw = localStorage.getItem('brushTips_generated');
          if (raw) savedGen = JSON.parse(raw);
        } catch (e) {}

        if (savedGen && Array.isArray(savedGen)) {
          migratedGenFromLegacy = true;
          const genPromises = [];
          for (let i = 0; i < savedGen.length && i < this.generatedTips.length; i++) {
            if (savedGen[i] && savedGen[i].src) {
              const idx = i;
              this._applyDefaultAdvancedSettings(this.generatedTips[idx], savedGen[idx]);
              genPromises.push((async () => {
                try {
                  const res = await fetch(savedGen[idx].src);
                  const blob = await res.blob();
                  const c = await this._decodeSourceToCanvas(blob);
                  if (c) {
                    this.generatedTips[idx].canvas = c;
                    this.generatedTips[idx]._cachedBlob = blob;
                    await this.storage.saveTipSlot(`gen_${idx}`, {
                      blob,
                      settings: this._extractTipSettings(this.generatedTips[idx]),
                      updatedAt: Date.now()
                    });
                  }
                } catch (err) {
                  console.warn(`Failed migrating gen tip ${idx}:`, err);
                }
              })());
            }
          }
          await Promise.all(genPromises);
        }

        const savedBankIdx = localStorage.getItem('activeTipBankIndex');
        if (savedBankIdx !== null) this.activeBankIndex = parseInt(savedBankIdx, 10);
        const savedGenIdx = localStorage.getItem('activeTipGenIndex');
        if (savedGenIdx !== null) this.activeGeneratedIndex = parseInt(savedGenIdx, 10);

        this.storage.saveUiState('tip_indices', {
          bankIdx: this.activeBankIndex,
          genIdx: this.activeGeneratedIndex
        }).catch(() => {});

        // Remove oversized legacy localStorage blobs so main thread never touches them again
        try {
          localStorage.removeItem('brushTips');
          localStorage.removeItem('brushTips_generated');
          localStorage.removeItem('activeTipBankIndex');
          localStorage.removeItem('activeTipGenIndex');
        } catch (_) {}
      }
    }

    // Fill missing generated tips column-by-column (1 of 3 per column gets procedural automation => 3 of 9)
    for (let col = 0; col < 3; col++) {
      const idxs = [col, 3 + col, 6 + col];
      const missing = idxs.filter((idx) => !this.generatedTips[idx]?.canvas);
      if (missing.length === 0) continue;
      if (missing.length === 3) {
        this._regenerateColumn(col, false, false);
        if (this.storage && (hasIdbSlots || migratedGenFromLegacy)) {
          for (let k = 0; k < idxs.length; k++) {
            this.generatedTips[idxs[k]]._bitmapDirty = true;
          }
        }
      } else {
        const hasColAuto = idxs.some((idx) => Boolean(this.generatedTips[idx]?.interactiveEnabled));
        const autoTarget = hasColAuto ? -1 : missing[Math.floor(Math.random() * missing.length)];
        for (let k = 0; k < missing.length; k++) {
          const idx = missing[k];
          this._regenerateSlot(idx, false, idx === autoTarget);
          if (this.storage && (hasIdbSlots || migratedGenFromLegacy)) {
            this.generatedTips[idx]._bitmapDirty = true;
          }
        }
      }
    }

    this._lastSavedBankIdx = this.activeBankIndex;
    this._lastSavedGenIdx = this.activeGeneratedIndex;
    this._setupUI();

    if (this.activeGeneratedIndex >= 0 && this.generatedTips[this.activeGeneratedIndex]?.canvas) {
      this.selectedTipCanvas = this.generatedTips[this.activeGeneratedIndex].canvas;
      this.activeBankIndex = -1;
    } else {
      const safeBank = Math.max(0, Math.min(this.tips.length - 1, this.activeBankIndex));
      this.activeBankIndex = safeBank;
      this.selectedTipCanvas = this.tips[safeBank].canvas;
      this.activeGeneratedIndex = -1;
    }

    this.editorCtx.clearRect(0, 0, 128, 128);
    this.editorCtx.drawImage(this.selectedTipCanvas, 0, 0);
    this._lastDrawnEditorCanvas = this.selectedTipCanvas;
    this._isUiReady = true;
    this._renderPalette();
    this._updateActiveTip();
  }

  _generateRandomTipSettingsPreset() {
    const preset = {};
    const tactilePool = [
      () => { preset.spacing = Number((0.024 + Math.random() * 0.16).toFixed(3)); },
      () => { preset.paintHeight = Number((0.12 + Math.random() * 0.36).toFixed(2)); },
      () => { preset.oiliness = Number((0.15 + Math.random() * 0.70).toFixed(2)); },
      () => { preset.airbrush = Number((0.08 + Math.random() * 0.38).toFixed(2)); },
      () => { preset.brushSharpen = Number((0.10 + Math.random() * 0.35).toFixed(2)); },
      () => { preset.flow = Number((0.48 + Math.random() * 0.44).toFixed(2)); },
      () => { preset.opacity = Number((0.72 + Math.random() * 0.24).toFixed(2)); },
      () => { preset.jitterSize = Math.round(8 + Math.random() * 24); },
      () => { preset.jitterAngle = Math.round(15 + Math.random() * 145); },
      () => { preset.jitterPos = Math.round(6 + Math.random() * 28); },
      () => { preset.speedSize = Math.random() < 0.5 ? -Math.round(12 + Math.random() * 24) : Math.round(22 + Math.random() * 26); },
      () => { preset.speedOpacity = Math.random() < 0.5 ? -Math.round(10 + Math.random() * 18) : Math.round(18 + Math.random() * 24); },
      () => { preset.pressureSizeInfluence = Number((0.5 + Math.random() * 1.0).toFixed(2)); },
      () => { preset.pressureOpacityInfluence = Number((0.5 + Math.random() * 0.9).toFixed(2)); }
    ];

    // Fisher-Yates shuffle tactile tweaks and pick 2..4 distinct slider variations
    for (let i = tactilePool.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = tactilePool[i];
      tactilePool[i] = tactilePool[j];
      tactilePool[j] = tmp;
    }
    const tweakCount = 2 + Math.floor(Math.random() * 3);
    for (let i = 0; i < tweakCount; i++) {
      tactilePool[i]();
    }

    // Occasional single subtle quirk for specialty media (fluid / air / dry / sumi)
    if (Math.random() < 0.55) {
      const specialtyPool = [
        () => { preset.fluidity = Math.round(58 + Math.random() * 34); },
        () => { preset.fluidTurb = Math.round(4 + Math.random() * 22); },
        () => { preset.airGranulation = Math.round(18 + Math.random() * 44); },
        () => { preset.dryRandomness = Math.round(18 + Math.random() * 36); },
        () => { preset.sumiSplit = Math.round(28 + Math.random() * 42); }
      ];
      specialtyPool[Math.floor(Math.random() * specialtyPool.length)]();
    }

    // VERY LOW chance for hue / value color drift so main color/value intent stays under painter control
    const colorRoll = Math.random();
    if (colorRoll < 0.06) {
      preset.jitterHue = Math.round(2 + Math.random() * 4);
    } else if (colorRoll < 0.13) {
      preset.speedValue = Math.round(-30 + Math.random() * 42);
    } else if (colorRoll < 0.20) {
      preset.speedHue = Math.round(-65 + Math.random() * 55);
    }

    return preset;
  }

  _regenerateColumn(col, save = true, recordHistory = true) {
    const autoRow = Math.floor(Math.random() * 3);
    for (let row = 0; row < 3; row++) {
      const idx = row * 3 + col;
      if (recordHistory) {
        const prev = this.generatedTips[idx]?.canvas;
        if (prev) {
          this._pushTipHistorySnapshot(this.generatedTips[idx], prev);
        }
      }
      this._regenerateSlot(idx, false, row === autoRow);
    }

    this._renderPalette(true);
    if (this.activeGeneratedIndex >= 0 && (this.activeGeneratedIndex % 3 === col)) {
      this.selectedTipCanvas = this.generatedTips[this.activeGeneratedIndex].canvas;
      if (this.editorCtx && this.selectedTipCanvas) {
        this.editorCtx.save();
        this.editorCtx.globalCompositeOperation = 'source-over';
        this.editorCtx.clearRect(0, 0, 128, 128);
        this.editorCtx.drawImage(this.selectedTipCanvas, 0, 0);
        this.editorCtx.restore();
        this._lastDrawnEditorCanvas = this.selectedTipCanvas;
      }
      this._updateActiveTip();
    }
    if (save) this._scheduleSaveToStorage();
  }

  _regenerateSlot(i, save = true, withAutomation = false) {
    const t1 = this.tips[Math.floor(Math.random() * this.tips.length)];
    const t2 = this.tips[Math.floor(Math.random() * this.tips.length)];

    let rotation = 0;
    if (i % 3 === 0) rotation = Math.floor(Math.random() * 4) * 90;
    else if (i % 3 === 1) rotation = Math.floor(Math.random() * 8) * 45;
    else rotation = Math.floor(Math.random() * 360);

    let baseAlpha = 1.0;
    if (i % 3 === 0) baseAlpha = 1.0;
    else if (i % 3 === 1) baseAlpha = 0.5 + Math.random() * 0.5;
    else baseAlpha = Math.random();

    const combined = document.createElement('canvas');
    combined.width = 128; combined.height = 128;
    const cctx = combined.getContext('2d');
    cctx.save();
    cctx.translate(64, 64);
    cctx.rotate((rotation * Math.PI) / 180);
    cctx.globalAlpha = baseAlpha;
    cctx.drawImage(t1.canvas, -64, -64);
    cctx.drawImage(t2.canvas, -64, -64);
    cctx.restore();

    combined._tipVersion = ((this.generatedTips[i].canvas && this.generatedTips[i].canvas._tipVersion) || 0) + 1;
    this.generatedTips[i].canvas = combined;
    this.generatedTips[i]._cachedBlob = null;
    this.generatedTips[i]._bitmapDirty = true;
    this.generatedTips[i]._settingsDirty = true;
    this._applyDefaultAdvancedSettings(this.generatedTips[i]);

    const preset = this._generateRandomTipSettingsPreset();
    this.generatedTips[i].presetOverrides = preset;
    if (preset.paintHeight !== undefined) this.generatedTips[i].paintHeight = preset.paintHeight;
    if (preset.oiliness !== undefined) this.generatedTips[i].oiliness = preset.oiliness;
    if (preset.airbrush !== undefined) this.generatedTips[i].airbrush = preset.airbrush;

    if (typeof this.onGeneratedSlotRegenerated === 'function') {
      this.onGeneratedSlotRegenerated(i, Boolean(withAutomation), this.generatedTips[i], save);
    }

    if (save) this._scheduleSaveToStorage();
  }

  async _createDefaultTips() {
    this.tips = [];
    this.defaults = [];
    const types = ['rect', 'circle', 'triangle', 'scatter', 'scratchy', 'hollow'];

    for (let i = 0; i < types.length; i++) {
      const type = types[i];
      let canvas;

      if (type === 'triangle') {
        try {
          const resp = await fetch('./main_brushtip.png');
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          const blob = await resp.blob();
          if (!blob || blob.size < 16) throw new Error('Empty tip asset');
          canvas = await this._decodeSourceToCanvas(blob);
          if (!canvas) throw new Error('Decode failed');
        } catch (_) {
          canvas = this._createShape(type);
        }
      } else {
        canvas = this._createShape(type);
      }

      const t = { canvas, _cachedBlob: null, _bitmapDirty: false, _settingsDirty: false };
      this._applyDefaultAdvancedSettings(t);
      this.tips.push(t);
      const backup = document.createElement('canvas');
      backup.width = 128; backup.height = 128;
      backup.getContext('2d').drawImage(canvas, 0, 0);
      this.defaults.push(backup);
    }
  }

  _createShape(type) {
    const c = document.createElement('canvas');
    c.width = 128;
    c.height = 128;
    const ctx = c.getContext('2d');
    ctx.fillStyle = 'black';

    if (type === 'rect') {
      ctx.fillRect(0, 32, 128, 64);
    } else if (type === 'circle') {
      ctx.beginPath(); ctx.arc(64, 64, 60, 0, Math.PI * 2); ctx.fill();
    } else if (type === 'triangle') {
      ctx.beginPath(); ctx.moveTo(64, 10); ctx.lineTo(118, 118); ctx.lineTo(10, 118); ctx.closePath(); ctx.fill();
    } else if (type === 'scatter') {
      for (let i = 0; i < 30; i++) {
        ctx.beginPath(); ctx.arc(Math.random() * 128, Math.random() * 128, Math.random() * 8, 0, Math.PI * 2); ctx.fill();
      }
    } else if (type === 'scratchy') {
      ctx.lineWidth = 2;
      for (let i = 0; i < 20; i++) {
        ctx.beginPath(); const y = 32 + Math.random() * 64; ctx.moveTo(10, y); ctx.lineTo(118, y + (Math.random() - 0.5) * 10); ctx.stroke();
      }
    } else if (type === 'hollow') {
      ctx.lineWidth = 12; ctx.beginPath(); ctx.arc(64, 64, 54, 0, Math.PI * 2); ctx.stroke();
    }
    return c;
  }

  _setupUI() {
    let drawing = false;
    const editorContainer = document.getElementById('tip-editor-container');
    const editorCrosshair = document.getElementById('tip-editor-crosshair');

    const updateCrosshair = (e, clampInside = false) => {
      if (!editorCrosshair) return;
      const rect = this._editorRect || this.editorCanvas.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) return;
      let lx = e.clientX - rect.left;
      let ly = e.clientY - rect.top;
      if (clampInside) {
        lx = Math.max(0, Math.min(rect.width, lx));
        ly = Math.max(0, Math.min(rect.height, ly));
      } else if (lx < 0 || ly < 0 || lx > rect.width || ly > rect.height) {
        hideCrosshair();
        return;
      }
      if (editorCrosshair.style.display !== 'block') {
        editorCrosshair.style.display = 'block';
      }
      editorCrosshair.style.transform = `translate3d(${lx - 8.5}px, ${ly - 8.5}px, 0)`;
      if (editorContainer) editorContainer.classList.add('tip-crosshair-active');
    };

    const hideCrosshair = () => {
      if (editorCrosshair && editorCrosshair.style.display !== 'none') {
        editorCrosshair.style.display = 'none';
      }
      if (editorContainer) editorContainer.classList.remove('tip-crosshair-active');
    };

    const tipsPanel = document.getElementById('panel-brush-tips');
    if (tipsPanel) {
      tipsPanel.addEventListener('pointerenter', () => { this._isPanelHovered = true; });
      tipsPanel.addEventListener('pointerleave', () => { this._isPanelHovered = false; });
      tipsPanel.addEventListener('mouseenter', () => { this._isPanelHovered = true; });
      tipsPanel.addEventListener('mouseleave', () => { this._isPanelHovered = false; });
    }

    const startDraw = (e) => {
      if (e.button !== undefined && e.button !== 0 && e.pointerType === 'mouse') return;
      e.preventDefault();
      try {
        this.editorCanvas.setPointerCapture(e.pointerId);
      } catch (_) {}
      drawing = true;
      this._isDrawingEditor = true;
      this._preStrokeSnapshot = this._cloneTipCanvas(this.editorCanvas);
      this._editorRect = this.editorCanvas.getBoundingClientRect();
      updateCrosshair(e, true);
      this._drawEditor(e, true);
    };

    const moveDraw = (e) => {
      if (e.pointerType !== 'touch' || drawing) {
        updateCrosshair(e, drawing);
      }
      if (!drawing) return;
      e.preventDefault();
      const events = (typeof e.getCoalescedEvents === 'function') ? e.getCoalescedEvents() : null;
      if (events && events.length > 0) {
        for (let i = 0; i < events.length; i++) {
          this._drawEditor(events[i], false);
        }
      } else {
        this._drawEditor(e, false);
      }
    };

    const stopDraw = (e) => {
      if (drawing) {
        drawing = false;
        this._isDrawingEditor = false;
        this._finishEditorStroke();
        this._editorRect = null;
        try {
          if (e && e.pointerId !== undefined && this.editorCanvas.hasPointerCapture?.(e.pointerId)) {
            this.editorCanvas.releasePointerCapture(e.pointerId);
          }
        } catch (_) {}
        const target = this.getActiveTip();
        if (target && this._preStrokeSnapshot) {
          this._pushTipHistorySnapshot(target, this._preStrokeSnapshot);
        }
        this._preStrokeSnapshot = null;
        this._updateFromEditor();
        if (!e || e.pointerType === 'touch') {
          hideCrosshair();
        } else {
          updateCrosshair(e, false);
        }
      }
    };

    this.editorCanvas.onpointerenter = (e) => {
      this._editorRect = this.editorCanvas.getBoundingClientRect();
      if (e.pointerType !== 'touch') updateCrosshair(e, drawing);
    };
    this.editorCanvas.onpointerdown = startDraw;
    this.editorCanvas.onpointermove = moveDraw;
    this.editorCanvas.onpointerup = stopDraw;
    this.editorCanvas.onpointercancel = stopDraw;
    this.editorCanvas.onlostpointercapture = stopDraw;
    this.editorCanvas.onpointerleave = () => {
      if (!drawing) hideCrosshair();
    };

    const importBtn = document.getElementById('btn-tip-import');
    const importInput = document.getElementById('tip-file-import');
    if (importBtn && importInput) {
      importBtn.onclick = () => {
        importInput.value = '';
        importInput.click();
      };
      importInput.onchange = async (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file) return;
        try {
          const tipCanvas = await this._importImageFileToTipCanvas(file);
          if (tipCanvas) {
            this.setTipFromCanvas(tipCanvas, true);
          }
        } catch (err) {
          console.warn('Tip import failed:', err);
        } finally {
          importInput.value = '';
        }
      };
    }

    document.getElementById('btn-tip-reset').onclick = () => {
      if (this.activeBankIndex < 0) return;
      const target = this.getActiveTip();
      if (target) {
        this._pushTipHistorySnapshot(target, target.canvas || this.editorCanvas);
      }
      const backup = this.defaults[this.activeBankIndex];
      this.editorCtx.save();
      this.editorCtx.globalCompositeOperation = 'source-over';
      this.editorCtx.clearRect(0, 0, 128, 128);
      this.editorCtx.drawImage(backup, 0, 0);
      this.editorCtx.restore();
      this._updateFromEditor();
    };

    document.getElementById('btn-tip-eraser').onclick = () => {
      this.isEraser = !this.isEraser;
      document.getElementById('btn-tip-eraser').classList.toggle('active-btn', this.isEraser);
    };

    document.getElementById('btn-tips-collapse').onclick = () => {
      const content = document.getElementById('tips-content');
      const isHidden = content.style.display === 'none';
      content.style.display = isHidden ? '' : 'none';
      document.getElementById('btn-tips-collapse').innerText = isHidden ? '_' : '+';
    };

    document.getElementById('btn-tip-capture').onclick = () => {
      if (this.onCaptureRequest) this.onCaptureRequest();
    };

    for (let col = 0; col < 3; col++) {
      const btn = document.getElementById(`btn-refresh-col-${col}`);
      if (btn) {
        btn.onclick = () => {
          this._regenerateColumn(col, true, true);
        };
      }
    }
  }

  async _importImageFileToTipCanvas(file) {
    if (!file) return null;
    if (typeof createImageBitmap === 'function') {
      try {
        const bmp = await createImageBitmap(file);
        try {
          return buildTipCanvasFromSource(bmp, 'import');
        } finally {
          if (bmp.close) bmp.close();
        }
      } catch (_) {}
    }
    const objUrl = URL.createObjectURL(file);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Image import failed'));
        el.src = objUrl;
      });
      return buildTipCanvasFromSource(img, 'import');
    } finally {
      URL.revokeObjectURL(objUrl);
    }
  }

  setTipFromCanvas(canvas, recordHistory = true) {
    const c = buildTipCanvasFromSource(canvas, 'raw');
    if (!c) return;
    c._tipVersion = ((this.selectedTipCanvas && this.selectedTipCanvas._tipVersion) || 0) + 1;

    let target = null;
    if (this.activeBankIndex >= 0 && this.tips[this.activeBankIndex]) {
      target = this.tips[this.activeBankIndex];
    } else if (this.activeGeneratedIndex >= 0 && this.generatedTips[this.activeGeneratedIndex]) {
      target = this.generatedTips[this.activeGeneratedIndex];
    } else if (this.tips[0]) {
      this.activeBankIndex = 0;
      this.activeGeneratedIndex = -1;
      target = this.tips[0];
    }

    if (target) {
      if (recordHistory && target.canvas) {
        this._pushTipHistorySnapshot(target, target.canvas);
      }
      target.canvas = c;
      target._cachedBlob = null;
      target._bitmapDirty = true;
    }

    this.selectedTipCanvas = c;
    this.editorCtx.save();
    this.editorCtx.globalCompositeOperation = 'source-over';
    this.editorCtx.clearRect(0, 0, 128, 128);
    this.editorCtx.drawImage(c, 0, 0);
    this.editorCtx.restore();
    this._lastDrawnEditorCanvas = c;

    this._renderPalette(true);
    this._updateActiveTip();
    this._scheduleSaveToStorage();
  }

  _getEditorPoint(e) {
    let rect = this._editorRect;
    if (!rect || rect.width <= 0 || rect.height <= 0) {
      rect = this.editorCanvas.getBoundingClientRect();
      this._editorRect = rect;
    }
    const x = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 128;
    const y = ((e.clientY - rect.top) / Math.max(1, rect.height)) * 128;
    const isPen = e.pointerType === 'pen' && typeof e.pressure === 'number' && e.pressure > 0;
    const pressure = isPen ? Math.max(0.05, Math.min(1.0, e.pressure)) : 1.0;
    const baseR = this.isEraser ? 6.0 : 5.0;
    const r = isPen ? (1.2 + Math.pow(pressure, 0.8) * (this.isEraser ? 6.0 : 5.4)) : baseR;
    return { x, y, r, isPen };
  }

  _strokeEditorSegment(ax, ay, ar, cx, cy, cr, bx, by, br, isQuadratic = true) {
    const ctx = this.editorCtx;
    ctx.save();
    ctx.globalCompositeOperation = this.isEraser ? 'destination-out' : 'source-over';
    ctx.globalAlpha = 1.0;

    if (!this._strokeIsPen && Math.abs(ar - br) < 0.05) {
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = br * 2.0;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      if (isQuadratic) {
        ctx.quadraticCurveTo(cx, cy, bx, by);
      } else {
        ctx.lineTo(bx, by);
      }
      ctx.stroke();
    } else {
      ctx.fillStyle = '#000000';
      const len = isQuadratic
        ? (Math.hypot(cx - ax, cy - ay) + Math.hypot(bx - cx, by - cy))
        : Math.hypot(bx - ax, by - ay);
      const steps = Math.max(1, Math.ceil(len * 2.8));
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        let px, py, pr;
        if (isQuadratic) {
          const inv = 1 - t;
          px = inv * inv * ax + 2 * inv * t * cx + t * t * bx;
          py = inv * inv * ay + 2 * inv * t * cy + t * t * by;
          pr = inv * inv * ar + 2 * inv * t * cr + t * t * br;
        } else {
          px = ax + (bx - ax) * t;
          py = ay + (by - ay) * t;
          pr = ar + (br - ar) * t;
        }
        ctx.beginPath();
        ctx.arc(px, py, Math.max(0.6, pr), 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  _drawEditor(e, isStart = false) {
    const pt = this._getEditorPoint(e);

    if (isStart || !this._strokePts) {
      this._strokeIsPen = pt.isPen;
      this._strokePts = [pt];
      this._lastMid = { x: pt.x, y: pt.y, r: pt.r };
      const ctx = this.editorCtx;
      ctx.save();
      ctx.globalCompositeOperation = this.isEraser ? 'destination-out' : 'source-over';
      ctx.globalAlpha = 1.0;
      ctx.fillStyle = '#000000';
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, pt.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      return;
    }

    const pts = this._strokePts;
    const prev = pts[pts.length - 1];
    if (Math.hypot(pt.x - prev.x, pt.y - prev.y) < 0.25) return;

    if (pt.isPen) {
      pt.r = prev.r + (pt.r - prev.r) * 0.45;
    }
    pts.push(pt);

    const mid = {
      x: (prev.x + pt.x) * 0.5,
      y: (prev.y + pt.y) * 0.5,
      r: (prev.r + pt.r) * 0.5
    };

    if (pts.length === 2) {
      this._strokeEditorSegment(
        this._lastMid.x, this._lastMid.y, this._lastMid.r,
        prev.x, prev.y, prev.r,
        mid.x, mid.y, mid.r,
        false
      );
    } else {
      this._strokeEditorSegment(
        this._lastMid.x, this._lastMid.y, this._lastMid.r,
        prev.x, prev.y, prev.r,
        mid.x, mid.y, mid.r,
        true
      );
    }
    this._lastMid = mid;
  }

  _finishEditorStroke() {
    if (!this._strokePts || !this._lastMid) return;
    if (this._strokePts.length >= 2) {
      const last = this._strokePts[this._strokePts.length - 1];
      this._strokeEditorSegment(
        this._lastMid.x, this._lastMid.y, this._lastMid.r,
        last.x, last.y, last.r,
        last.x, last.y, last.r,
        false
      );
    }
    this._strokePts = null;
    this._lastMid = null;
  }

  _updateFromEditor() {
    const c = document.createElement('canvas');
    c.width = 128; c.height = 128;
    c.getContext('2d').drawImage(this.editorCanvas, 0, 0);
    c._tipVersion = ((this.selectedTipCanvas && this.selectedTipCanvas._tipVersion) || 0) + 1;
    this.selectedTipCanvas = c;
    this._lastDrawnEditorCanvas = c;

    let target = null;
    if (this.activeBankIndex >= 0 && this.tips[this.activeBankIndex]) {
      target = this.tips[this.activeBankIndex];
    } else if (this.activeGeneratedIndex >= 0 && this.generatedTips[this.activeGeneratedIndex]) {
      target = this.generatedTips[this.activeGeneratedIndex];
    }
    if (target) {
      target.canvas = c;
      target._cachedBlob = null;
      target._bitmapDirty = true;
    }

    this._renderPalette(true);
    this._updateActiveTip();
    this._scheduleSaveToStorage();
  }

  selectMainTip(index) {
    const tip = this.tips[index];
    if (!tip) return false;
    if (this.activeBankIndex === index && this.activeGeneratedIndex === -1) return true;
    this.activeBankIndex = index;
    this.activeGeneratedIndex = -1;
    this.selectedTipCanvas = tip.canvas;
    if (this.editorCtx && tip.canvas) {
      this.editorCtx.save();
      this.editorCtx.globalCompositeOperation = 'source-over';
      this.editorCtx.clearRect(0, 0, 128, 128);
      this.editorCtx.drawImage(tip.canvas, 0, 0);
      this.editorCtx.restore();
      this._lastDrawnEditorCanvas = tip.canvas;
    }
    this._renderPalette(false);
    this._updateActiveTip();
    this._saveActiveIndices();
    return true;
  }

  _renderPalette(forceRedraw = false) {
    if (!this._isUiReady) return;
    const mainGrid = document.getElementById('tip-main-slots');
    if (mainGrid) {
      const existingMain = mainGrid.querySelectorAll('.tip-swatch');
      if (existingMain.length === this.tips.length) {
        existingMain.forEach((slot, i) => {
          const tObj = this.tips[i];
          slot.classList.toggle('active-swatch', this.activeBankIndex === i);
          slot.classList.toggle('is-interactive', Boolean(tObj?.interactiveEnabled));
          slot.classList.toggle('is-gif', Boolean(tObj?.hasGifFrames));
          const tipCanvas = tObj?.canvas;
          if (tipCanvas && (forceRedraw || slot._drawnCanvas !== tipCanvas)) {
            const thumb = slot.querySelector('canvas');
            if (thumb) {
              const tctx = thumb.getContext('2d');
              tctx.clearRect(0, 0, 64, 64);
              tctx.drawImage(tipCanvas, 0, 0, 64, 64);
              slot._drawnCanvas = tipCanvas;
            }
          }
        });
      } else {
        mainGrid.innerHTML = '';
        this.tips.forEach((tip, i) => {
          const slot = document.createElement('div');
          slot.className = 'tip-swatch';
          slot.title = `Brush Tip ${i + 1} (Alt+${i + 1})`;
          if (this.activeBankIndex === i) slot.classList.add('active-swatch');
          if (tip.interactiveEnabled) slot.classList.add('is-interactive');
          if (tip.hasGifFrames) slot.classList.add('is-gif');

          const thumb = document.createElement('canvas');
          thumb.width = 64; thumb.height = 64;
          if (tip?.canvas) {
            thumb.getContext('2d').drawImage(tip.canvas, 0, 0, 64, 64);
            slot._drawnCanvas = tip.canvas;
          } else {
            slot._drawnCanvas = null;
          }
          slot.appendChild(thumb);

          slot.onclick = () => this.selectMainTip(i);
          mainGrid.appendChild(slot);
        });
      }
    }

    const genGrid = document.getElementById('tip-generated-slots');
    if (genGrid) {
      const existingGen = genGrid.querySelectorAll('.tip-swatch');
      if (existingGen.length === this.generatedTips.length) {
        existingGen.forEach((slot, i) => {
          const tObj = this.generatedTips[i];
          slot.classList.toggle('active-swatch', this.activeGeneratedIndex === i);
          slot.classList.toggle('is-interactive', Boolean(tObj?.interactiveEnabled));
          slot.classList.toggle('is-gif', Boolean(tObj?.hasGifFrames));
          const tipCanvas = tObj?.canvas;
          if (tipCanvas && (forceRedraw || slot._drawnCanvas !== tipCanvas)) {
            const thumb = slot.querySelector('canvas');
            if (thumb) {
              const tctx = thumb.getContext('2d');
              tctx.clearRect(0, 0, 64, 64);
              tctx.drawImage(tipCanvas, 0, 0, 64, 64);
              slot._drawnCanvas = tipCanvas;
            }
          }
        });
      } else {
        genGrid.innerHTML = '';
        this.generatedTips.forEach((tip, i) => {
          const slot = document.createElement('div');
          slot.className = 'tip-swatch';
          if (this.activeGeneratedIndex === i) slot.classList.add('active-swatch');
          if (tip.interactiveEnabled) slot.classList.add('is-interactive');
          if (tip.hasGifFrames) slot.classList.add('is-gif');
          const thumb = document.createElement('canvas');
          thumb.width = 64; thumb.height = 64;
          if (tip?.canvas) {
            thumb.getContext('2d').drawImage(tip.canvas, 0, 0, 64, 64);
            slot._drawnCanvas = tip.canvas;
          } else {
            slot._drawnCanvas = null;
          }
          slot.appendChild(thumb);

          slot.onclick = () => {
            if (this.activeGeneratedIndex === i && this.activeBankIndex === -1) return;
            this.activeGeneratedIndex = i;
            this.activeBankIndex = -1;
            this.selectedTipCanvas = tip.canvas;
            this.editorCtx.save();
            this.editorCtx.globalCompositeOperation = 'source-over';
            this.editorCtx.clearRect(0, 0, 128, 128);
            if (tip.canvas) this.editorCtx.drawImage(tip.canvas, 0, 0);
            this.editorCtx.restore();
            this._lastDrawnEditorCanvas = tip.canvas;

            this._renderPalette(false);
            this._updateActiveTip();
            this._saveActiveIndices();
          };
          genGrid.appendChild(slot);
        });
      }
    }
  }

  _saveActiveIndices() {
    if (!this.storage) return;
    if (this._lastSavedBankIdx === this.activeBankIndex && this._lastSavedGenIdx === this.activeGeneratedIndex) {
      return;
    }
    this._lastSavedBankIdx = this.activeBankIndex;
    this._lastSavedGenIdx = this.activeGeneratedIndex;
    this.storage.saveUiState('tip_indices', {
      bankIdx: this.activeBankIndex,
      genIdx: this.activeGeneratedIndex
    });
  }

  updateActiveTipSettings(height, oiliness, airbrush) {
    let target = null;
    if (this.activeBankIndex >= 0) {
      target = this.tips[this.activeBankIndex];
    } else if (this.activeGeneratedIndex >= 0) {
      target = this.generatedTips[this.activeGeneratedIndex];
    }

    if (target) {
      if (height !== undefined) target.paintHeight = height;
      if (oiliness !== undefined) target.oiliness = oiliness;
      if (airbrush !== undefined) target.airbrush = airbrush;
      target._settingsDirty = true;
      this._scheduleSaveToStorage();
    }
  }

  getActiveTip() {
    if (this.activeBankIndex >= 0) {
      return this.tips[this.activeBankIndex];
    } else if (this.activeGeneratedIndex >= 0) {
      return this.generatedTips[this.activeGeneratedIndex];
    }
    return null;
  }

  updateActiveTipAdvancedSettings(key, val) {
    const target = this.getActiveTip();
    if (target) {
      target[key] = val;
      target._settingsDirty = true;
      this._scheduleSaveToStorage();
    }
  }

  _updateActiveTip() {
    this.refreshTip();
  }

  refreshTip(skipStorage = false) {
    let tip = null;
    if (this.activeBankIndex >= 0) {
      tip = this.tips[this.activeBankIndex];
    } else if (this.activeGeneratedIndex >= 0) {
      tip = this.generatedTips[this.activeGeneratedIndex];
    } else {
      tip = { canvas: this.selectedTipCanvas, paintHeight: 0, oiliness: 0.5, airbrush: 0 };
    }

    if (tip && tip.canvas) {
      if (!tip.canvas._tipVersion) tip.canvas._tipVersion = 1;
      this.selectedTipCanvas = tip.canvas;
      if (this.editorCtx && this._lastDrawnEditorCanvas !== tip.canvas) {
        this.editorCtx.save();
        this.editorCtx.globalCompositeOperation = 'source-over';
        this.editorCtx.clearRect(0, 0, 128, 128);
        this.editorCtx.drawImage(tip.canvas, 0, 0);
        this.editorCtx.restore();
        this._lastDrawnEditorCanvas = tip.canvas;
      }
    }

    if (this.onTipChange) {
      this.onTipChange(tip.canvas, tip.paintHeight, tip.oiliness, tip.airbrush, skipStorage);
    }
  }

  _scheduleSaveToStorage(delayMs = 500) {
    if (!this.storage) return;
    this._storageDirty = true;
    if (this._saveTimer) {
      clearTimeout(this._saveTimer);
      this._saveTimer = null;
    }
    if (this._saveIdleId && typeof cancelIdleCallback === 'function') {
      cancelIdleCallback(this._saveIdleId);
      this._saveIdleId = null;
    }
    const attemptFlush = () => {
      this._saveTimer = null;
      if (this.shouldDeferSave && this.shouldDeferSave()) {
        this._saveTimer = setTimeout(attemptFlush, 400);
        return;
      }
      const runSave = () => {
        this._saveIdleId = null;
        if (this.shouldDeferSave && this.shouldDeferSave()) {
          this._saveTimer = setTimeout(attemptFlush, 400);
          return;
        }
        this._saveToStorage();
      };
      if (typeof requestIdleCallback === 'function') {
        this._saveIdleId = requestIdleCallback(runSave, { timeout: 1000 });
      } else {
        runSave();
      }
    };
    this._saveTimer = setTimeout(attemptFlush, delayMs);
  }

  flushPendingSave() {
    if (!this._storageDirty) return;
    this._saveToStorage();
  }

  async _saveToStorage() {
    if (this._saveTimer) {
      clearTimeout(this._saveTimer);
      this._saveTimer = null;
    }
    if (this._saveIdleId && typeof cancelIdleCallback === 'function') {
      cancelIdleCallback(this._saveIdleId);
      this._saveIdleId = null;
    }
    this._storageDirty = false;
    if (!this.storage) return;

    this._saveActiveIndices();

    const saveDirtySlot = async (slotId, tip) => {
      if (!tip || (!tip._bitmapDirty && !tip._settingsDirty)) return;
      const needsBitmap = tip._bitmapDirty;
      tip._bitmapDirty = false;
      tip._settingsDirty = false;

      let blob = tip._cachedBlob;
      if ((needsBitmap || !blob) && tip.canvas) {
        blob = await this._canvasToBlob(tip.canvas);
        if (blob) tip._cachedBlob = blob;
      }
      await this.storage.saveTipSlot(slotId, {
        blob: blob || null,
        settings: this._extractTipSettings(tip),
        updatedAt: Date.now()
      });
    };

    const ops = [];
    for (let i = 0; i < this.tips.length; i++) {
      if (this.tips[i]._bitmapDirty || this.tips[i]._settingsDirty) {
        ops.push(saveDirtySlot(`main_${i}`, this.tips[i]));
      }
    }
    for (let i = 0; i < this.generatedTips.length; i++) {
      if (this.generatedTips[i]._bitmapDirty || this.generatedTips[i]._settingsDirty) {
        ops.push(saveDirtySlot(`gen_${i}`, this.generatedTips[i]));
      }
    }
    if (ops.length > 0) {
      await Promise.all(ops).catch(() => {});
    }
  }
}
