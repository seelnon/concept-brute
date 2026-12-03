import {
  CREATOR_TEMPLATES,
  DEFAULT_CREATOR_RECIPE,
  normalizeCreatorRecipe,
  synthesizeCreatorSurface,
  clampByte
} from './surfaceCreator.js';

export const CUSTOM_SURFACES_STORAGE_KEY = 'customSurfaceLibrary_v1';

const BUILTIN_TO_TEMPLATE_MAP = {
  cotton_duck: 'cotton_duck',
  primed_gesso: 'primed_gesso',
  slub_linen: 'slub_linen',
  basket_panama: 'basket_panama',
  burlap: 'burlap',
  weathered_canvas: 'weathered_canvas',
  canvas: 'slub_linen',
  cloth: 'twill_custom',
  paper: 'felt_paper_custom',
  raw_xuan: 'felt_paper_custom',
  half_xuan: 'felt_paper_custom',
  sized_xuan: 'felt_paper_custom',
  hemp: 'felt_paper_custom'
};

export class SurfaceCreatorController {
  constructor(app, opts = {}) {
    this.app = app;
    this.onSurfaceApplied = typeof opts.onSurfaceApplied === 'function' ? opts.onSurfaceApplied : null;
    this.onLibraryChanged = typeof opts.onLibraryChanged === 'function' ? opts.onLibraryChanged : null;

    this.modal = document.getElementById('modal-surface-creator');
    this.previewCanvas = document.getElementById('sc-preview-canvas');
    this.previewCtx = this.previewCanvas ? this.previewCanvas.getContext('2d') : null;

    this.isOpen = false;
    this.viewMode = 'albedo'; // 'albedo' | 'height' | 'normal' | 'pores'
    this.tile2x2 = false;
    this.activeTab = 'weave';
    this.editingId = null;
    this.category = 'canvas';
    this.name = 'CUSTOM CANVAS';
    this.recipe = { ...DEFAULT_CREATOR_RECIPE };
    this._previewTimer = null;
    this._lastPack = null;
    this._workCanvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;

    this._bindEvents();
  }

  _el(id) {
    return document.getElementById(id);
  }

  _bindEvents() {
    if (!this.modal) return;

    const closeBtn = this._el('btn-close-surface-creator');
    const cancelBtn = this._el('btn-sc-cancel');
    if (closeBtn) closeBtn.onclick = () => this.close();
    if (cancelBtn) cancelBtn.onclick = () => this.close();

    // Tabs
    const tabBtns = Array.from(this.modal.querySelectorAll('[data-sc-tab]'));
    for (let i = 0; i < tabBtns.length; i++) {
      tabBtns[i].onclick = () => {
        this._setActiveTab(tabBtns[i].dataset.scTab || 'weave');
      };
    }

    // Channel preview buttons
    const viewBtns = Array.from(this.modal.querySelectorAll('[data-sc-view]'));
    for (let i = 0; i < viewBtns.length; i++) {
      viewBtns[i].onclick = () => {
        this.viewMode = viewBtns[i].dataset.scView || 'albedo';
        for (let j = 0; j < viewBtns.length; j++) {
          viewBtns[j].classList.toggle('is-active', viewBtns[j] === viewBtns[i]);
        }
        this._drawCurrentPack();
      };
    }

    const tileBtn = this._el('btn-sc-tile-toggle');
    if (tileBtn) {
      tileBtn.onclick = () => {
        this.tile2x2 = !this.tile2x2;
        tileBtn.innerText = this.tile2x2 ? '2X2 TILE: ON' : '2X2 TILE: OFF';
        tileBtn.classList.toggle('is-active', this.tile2x2);
        this._drawCurrentPack();
      };
    }

    const reseedBtn = this._el('btn-sc-reseed');
    if (reseedBtn) {
      reseedBtn.onclick = () => {
        this.recipe.seed = ((this.recipe.seed | 0) + 137) % 99999 + 1;
        this._schedulePreview(true);
      };
    }

    // Template select
    const tplEl = this._el('sc-template-select');
    if (tplEl) {
      tplEl.onchange = () => {
        const tpl = CREATOR_TEMPLATES[tplEl.value];
        if (!tpl) return;
        this.recipe = normalizeCreatorRecipe(tpl.recipe);
        if (!this.editingId) {
          this.category = tpl.category || 'canvas';
          const catEl = this._el('sc-category-select');
          if (catEl) catEl.value = this.category;
        }
        this._syncInputsFromState();
        this._schedulePreview(true);
      };
    }

    const nameEl = this._el('sc-name-input');
    if (nameEl) {
      nameEl.oninput = () => {
        this.name = (nameEl.value || '').toUpperCase();
      };
    }

    const catEl = this._el('sc-category-select');
    if (catEl) {
      catEl.onchange = () => {
        this.category = catEl.value || 'canvas';
      };
    }

    const weaveEl = this._el('sc-weave-type');
    if (weaveEl) {
      weaveEl.onchange = () => {
        this.recipe.weaveType = weaveEl.value || 'plain';
        this._schedulePreview(true);
      };
    }

    const lockEl = this._el('sc-lock-freq');
    if (lockEl) {
      lockEl.onchange = () => {
        this.recipe.lockFreq = !!lockEl.checked;
        if (this.recipe.lockFreq) {
          this.recipe.weftFreq = this.recipe.warpFreq;
        }
        this._syncInputsFromState();
        this._schedulePreview(true);
      };
    }

    const invertEl = this._el('sc-invertHeight');
    if (invertEl) {
      invertEl.onchange = () => {
        this.recipe.invertHeight = !!invertEl.checked;
        this._schedulePreview(true);
      };
    }

    const colorEl = this._el('sc-baseColor');
    if (colorEl) {
      colorEl.oninput = () => {
        this.recipe.baseColor = colorEl.value || '#efe9dc';
        this._schedulePreview(false);
      };
      colorEl.onchange = () => {
        this.recipe.baseColor = colorEl.value || '#efe9dc';
        this._schedulePreview(true);
      };
    }

    // Bind all range sliders cleanly
    const rangeSpecs = [
      { id: 'sc-warpFreq', key: 'warpFreq', scale: 1, fmt: (v) => `${Math.round(v)}` },
      { id: 'sc-weftFreq', key: 'weftFreq', scale: 1, fmt: (v) => `${Math.round(v)}` },
      { id: 'sc-threadWidth', key: 'threadWidth', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-threadProfile', key: 'threadProfile', scale: 0.01, fmt: (v) => v.toFixed(2) },
      { id: 'sc-overUnderDepth', key: 'overUnderDepth', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-warpWeftBias', key: 'warpWeftBias', scale: 0.01, fmt: (v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%` },
      { id: 'sc-twistPly', key: 'twistPly', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-wobbleAmp', key: 'wobbleAmp', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-slubWarp', key: 'slubWarp', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-slubWeft', key: 'slubWeft', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-spacingJitter', key: 'spacingJitter', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-skipFlaws', key: 'skipFlaws', scale: 1, fmt: (v) => `${Math.round(v)}` },
      { id: 'sc-snagThreads', key: 'snagThreads', scale: 1, fmt: (v) => `${Math.round(v)}` },
      { id: 'sc-loomSeam', key: 'loomSeam', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-napFuzz', key: 'napFuzz', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-strayFibers', key: 'strayFibers', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-chaffFlecks', key: 'chaffFlecks', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-gessoFill', key: 'gessoFill', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-gessoUneven', key: 'gessoUneven', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-valleyDepth', key: 'valleyDepth', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-toothGrain', key: 'toothGrain', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-colorVar', key: 'colorVar', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-reliefGain', key: 'reliefGain', scale: 0.01, fmt: (v) => v.toFixed(2) },
      { id: 'sc-scale', key: 'scale', scale: 1, fmt: (v) => `${Math.round(v)}px` },
      { id: 'sc-slip', key: 'slip', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-relief', key: 'relief', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-channel', key: 'channel', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-absorb', key: 'absorb', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-sizing', key: 'sizing', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-biomeMix', key: 'biomeMix', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-bgOpacity', key: 'bgOpacity', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` }
    ];
    this._rangeSpecs = rangeSpecs;

    for (let i = 0; i < rangeSpecs.length; i++) {
      const spec = rangeSpecs[i];
      const input = this._el(spec.id);
      if (!input) continue;
      input.oninput = () => {
        const val = parseFloat(input.value) * spec.scale;
        this.recipe[spec.key] = val;
        if (spec.key === 'warpFreq' && this.recipe.lockFreq) {
          this.recipe.weftFreq = val;
          const weftEl = this._el('sc-weftFreq');
          const weftLbl = this._el('sc-val-weftFreq');
          if (weftEl) weftEl.value = input.value;
          if (weftLbl) weftLbl.innerText = spec.fmt(val);
        }
        const lbl = this._el(`sc-val-${spec.key}`);
        if (lbl) lbl.innerText = spec.fmt(val);
        this._schedulePreview(false);
      };
      input.onchange = () => {
        this._schedulePreview(true);
      };
    }

    // Bottom bake & apply buttons
    const bakeSaveBtn = this._el('btn-sc-bake-save');
    if (bakeSaveBtn) {
      bakeSaveBtn.onclick = () => this.bakeAndSave(true);
    }
    const applyOnlyBtn = this._el('btn-sc-apply-only');
    if (applyOnlyBtn) {
      applyOnlyBtn.onclick = () => this.bakeAndSave(false);
    }
  }

  _setActiveTab(tab) {
    this.activeTab = tab;
    const tabs = ['weave', 'flaws', 'gesso'];
    for (let i = 0; i < tabs.length; i++) {
      const k = tabs[i];
      const pane = this._el(`sc-tab-${k}`);
      const btn = this._el(`sc-btn-tab-${k}`);
      if (pane) pane.classList.toggle('hidden', k !== tab);
      if (btn) btn.classList.toggle('is-active', k === tab);
    }
  }

  _syncInputsFromState() {
    const r = normalizeCreatorRecipe(this.recipe);
    this.recipe = r;

    const nameEl = this._el('sc-name-input');
    if (nameEl) nameEl.value = this.name;
    const catEl = this._el('sc-category-select');
    if (catEl) catEl.value = this.category || 'canvas';
    const weaveEl = this._el('sc-weave-type');
    if (weaveEl) weaveEl.value = r.weaveType;
    const lockEl = this._el('sc-lock-freq');
    if (lockEl) lockEl.checked = !!r.lockFreq;
    const invertEl = this._el('sc-invertHeight');
    if (invertEl) invertEl.checked = !!r.invertHeight;
    const colorEl = this._el('sc-baseColor');
    if (colorEl) colorEl.value = r.baseColor;

    const weftInput = this._el('sc-weftFreq');
    if (weftInput) {
      weftInput.disabled = !!r.lockFreq;
      weftInput.style.opacity = r.lockFreq ? '0.45' : '1';
    }

    for (let i = 0; i < this._rangeSpecs.length; i++) {
      const spec = this._rangeSpecs[i];
      const input = this._el(spec.id);
      const val = r[spec.key];
      if (input && val !== undefined) {
        input.value = Math.round(val / spec.scale);
      }
      const lbl = this._el(`sc-val-${spec.key}`);
      if (lbl && val !== undefined) {
        lbl.innerText = spec.fmt(val);
      }
    }
  }

  _schedulePreview(fullRes = false) {
    if (this._previewTimer) {
      clearTimeout(this._previewTimer);
      this._previewTimer = null;
    }
    if (fullRes) {
      this._renderPreview(512);
      return;
    }
    this._previewTimer = setTimeout(() => {
      this._previewTimer = null;
      this._renderPreview(256);
    }, 18);
  }

  _renderPreview(res = 512) {
    if (!this.isOpen) return;
    const normalized = normalizeCreatorRecipe(this.recipe);
    const pack = synthesizeCreatorSurface(normalized, { res });
    this._lastPack = pack;
    this._drawCurrentPack();

    const metaEl = this._el('sc-stage-meta');
    if (metaEl) {
      metaEl.innerText = `${res}X${res} · ${normalized.weaveType.replace(/_/g, ' ').toUpperCase()} · SEED #${normalized.seed}`;
    }
    const timeEl = this._el('sc-stage-timing');
    if (timeEl) {
      timeEl.innerText = `${pack.genMs}MS`;
    }
  }

  _drawCurrentPack() {
    if (!this._lastPack || !this.previewCanvas || !this.previewCtx || !this._workCanvas) return;
    const { width, height, colorRgba, mapRgba, poreRgba } = this._lastPack;
    const len = width * height;
    const src = new Uint8ClampedArray(len * 4);

    if (this.viewMode === 'albedo') {
      src.set(colorRgba);
    } else if (this.viewMode === 'height') {
      for (let i = 0; i < len; i++) {
        const i4 = i * 4;
        const h = mapRgba[i4];
        src[i4] = h;
        src[i4 + 1] = h;
        src[i4 + 2] = h;
        src[i4 + 3] = 255;
      }
    } else if (this.viewMode === 'normal') {
      for (let i = 0; i < len; i++) {
        const i4 = i * 4;
        src[i4] = mapRgba[i4 + 1];
        src[i4 + 1] = mapRgba[i4 + 2];
        src[i4 + 2] = 232;
        src[i4 + 3] = 255;
      }
    } else {
      for (let i = 0; i < len; i++) {
        const i4 = i * 4;
        const fib = poreRgba[i4] / 255.0;
        const openPore = poreRgba[i4 + 1] / 255.0;
        const block = poreRgba[i4 + 2] / 255.0;
        src[i4] = clampByte(26 + fib * 145 - openPore * 22 + block * 18);
        src[i4 + 1] = clampByte(28 + fib * 150 + openPore * 18);
        src[i4 + 2] = clampByte(26 + fib * 132 + openPore * 34);
        src[i4 + 3] = 255;
      }
    }

    if (this._workCanvas.width !== width || this._workCanvas.height !== height) {
      this._workCanvas.width = width;
      this._workCanvas.height = height;
    }
    const wCtx = this._workCanvas.getContext('2d');
    wCtx.putImageData(new ImageData(src, width, height), 0, 0);

    const cw = this.previewCanvas.width;
    const ch = this.previewCanvas.height;
    const ctx = this.previewCtx;
    ctx.clearRect(0, 0, cw, ch);

    if (this.tile2x2) {
      const hw = cw / 2;
      const hh = ch / 2;
      ctx.drawImage(this._workCanvas, 0, 0, hw, hh);
      ctx.drawImage(this._workCanvas, hw, 0, hw, hh);
      ctx.drawImage(this._workCanvas, 0, hh, hw, hh);
      ctx.drawImage(this._workCanvas, hw, hh, hw, hh);
    } else {
      ctx.drawImage(this._workCanvas, 0, 0, cw, ch);
    }
  }

  open(options = {}) {
    if (!this.modal) return;
    const mgr = this.app?.engine?.surfaceManager;

    if (options.entry) {
      this.editingId = options.entry.id || null;
      this.name = (options.entry.name || 'CUSTOM CANVAS').toUpperCase();
      this.category = options.entry.category || 'canvas';
      this.recipe = normalizeCreatorRecipe(options.entry.recipe);
    } else if (!options.forceNew && mgr && mgr.type === 'created' && mgr.customRecipe && !options.templateId) {
      this.editingId = mgr.customSurfaceId || null;
      this.name = (mgr.customSurfaceName || 'CUSTOM CANVAS').toUpperCase();
      this.category = mgr.customSurfaceCategory || 'canvas';
      this.recipe = normalizeCreatorRecipe(mgr.customRecipe);
    } else {
      const tplKey = options.templateId || (!options.forceNew && BUILTIN_TO_TEMPLATE_MAP[mgr?.type]) || 'slub_linen';
      const tpl = CREATOR_TEMPLATES[tplKey] || CREATOR_TEMPLATES.slub_linen;
      this.editingId = null;
      const existingCount = Array.isArray(this.app?.customSurfaces) ? this.app.customSurfaces.length : 0;
      this.name = `CUSTOM ${tpl.label.split(' ')[0]} ${existingCount + 1}`;
      this.category = tpl.category || 'canvas';
      this.recipe = normalizeCreatorRecipe(tpl.recipe);
      if (mgr && mgr.type && BUILTIN_TO_TEMPLATE_MAP[mgr.type] && !options.templateId) {
        this.recipe.seed = mgr.seed || this.recipe.seed;
      }
      const tplEl = this._el('sc-template-select');
      if (tplEl && CREATOR_TEMPLATES[tplKey]) tplEl.value = tplKey;
    }

    this.isOpen = true;
    this.modal.classList.remove('hidden');
    this._setActiveTab('weave');
    this._syncInputsFromState();
    this._renderPreview(512);
  }

  close() {
    if (!this.modal) return;
    if (this._previewTimer) {
      clearTimeout(this._previewTimer);
      this._previewTimer = null;
    }
    this.isOpen = false;
    this.modal.classList.add('hidden');
  }

  async bakeAndSave(saveToLibrary = true) {
    const mgr = this.app?.engine?.surfaceManager;
    if (!mgr) return;

    const cleanName = ((this._el('sc-name-input')?.value || this.name || 'CUSTOM CANVAS').trim() || 'CUSTOM CANVAS').toUpperCase();
    const cleanCat = this._el('sc-category-select')?.value || this.category || 'canvas';
    const normalizedRecipe = normalizeCreatorRecipe(this.recipe);

    let entryId = this.editingId;
    if (saveToLibrary) {
      if (!Array.isArray(this.app.customSurfaces)) {
        this.app.customSurfaces = [];
      }
      if (!entryId) {
        entryId = `cs_${Date.now().toString(36)}_${Math.floor(Math.random() * 999)}`;
      }
      const newEntry = {
        id: entryId,
        name: cleanName,
        category: cleanCat,
        recipe: normalizedRecipe,
        updatedAt: Date.now()
      };
      const existingIdx = this.app.customSurfaces.findIndex((s) => s && s.id === entryId);
      if (existingIdx >= 0) {
        this.app.customSurfaces[existingIdx] = newEntry;
      } else {
        this.app.customSurfaces.push(newEntry);
      }
      if (this.app?.storage?.saveGlobalSetting) {
        await this.app.storage.saveGlobalSetting(CUSTOM_SURFACES_STORAGE_KEY, this.app.customSurfaces);
      }
      if (this.onLibraryChanged) this.onLibraryChanged(this.app.customSurfaces);
    }

    mgr.setCreatedSurface({
      id: entryId || null,
      name: cleanName,
      category: cleanCat,
      recipe: normalizedRecipe
    });

    this.close();
    if (this.onSurfaceApplied) this.onSurfaceApplied(mgr);
  }
}
