import {
  CREATOR_TEMPLATES,
  DEFAULT_CREATOR_RECIPE,
  normalizeCreatorRecipe,
  randomizeCreatorRecipe,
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
  paper: 'cold_press_rag',
  raw_xuan: 'xuan_sheng',
  half_xuan: 'washi_kozo',
  sized_xuan: 'gampi_silk',
  hemp: 'handmade_lokta',
  wood: 'wood_oak',
  stone: 'slate_stone',
  ceramic: 'glazed_ceramic',
  glass: 'studio_glass'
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
    this.activeTab = 'primary';
    this.editingId = null;
    this.activeTemplateId = 'slub_linen';
    this.category = 'canvas';
    this.name = 'CUSTOM CANVAS';
    this._nameDirty = false;
    this.recipe = { ...DEFAULT_CREATOR_RECIPE };
    this._previewTimer = null;
    this._lastPack = null;
    this._workCanvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;

    this._bindEvents();
  }

  _el(id) {
    return document.getElementById(id);
  }

  _getSurfaceFamily() {
    const fam = this.recipe?.surfaceFamily;
    return (fam === 'paper' || fam === 'other') ? fam : 'canvas';
  }

  _bindEvents() {
    if (!this.modal) return;

    const closeBtn = this._el('btn-close-surface-creator');
    const cancelBtn = this._el('btn-sc-cancel');
    if (closeBtn) closeBtn.onclick = () => this.close();
    if (cancelBtn) cancelBtn.onclick = () => this.close();

    // Family mode toggle (CANVAS LOOM vs PAPER MILL vs PANEL & STONE)
    const familyBtns = Array.from(this.modal.querySelectorAll('[data-sc-family]'));
    for (let i = 0; i < familyBtns.length; i++) {
      familyBtns[i].onclick = () => {
        const rawFam = familyBtns[i].dataset.scFamily;
        const fam = (rawFam === 'paper' || rawFam === 'other') ? rawFam : 'canvas';
        this._switchSurfaceFamily(fam, { fromUser: true });
      };
    }

    // Tabs
    const tabBtns = Array.from(this.modal.querySelectorAll('[data-sc-tab]'));
    for (let i = 0; i < tabBtns.length; i++) {
      tabBtns[i].onclick = () => {
        this._setActiveTab(tabBtns[i].dataset.scTab || 'primary');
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

    const randomBtn = this._el('sc-btn-random');
    if (randomBtn) {
      randomBtn.onclick = () => {
        this._randomizeActiveFamily();
      };
    }

    // Template select (strictly filtered by active mode)
    const tplEl = this._el('sc-template-select');
    if (tplEl) {
      tplEl.onchange = () => {
        const tpl = CREATOR_TEMPLATES[tplEl.value];
        if (!tpl) return;
        this.activeTemplateId = tplEl.value;
        this.recipe = normalizeCreatorRecipe(tpl.recipe);
        this.category = tpl.category || this._getSurfaceFamily();
        if (!this.editingId && !this._nameDirty) {
          const existingCount = Array.isArray(this.app?.customSurfaces) ? this.app.customSurfaces.length : 0;
          this.name = `CUSTOM ${tpl.label.split(' ')[0]} ${existingCount + 1}`;
        }
        this._syncInputsFromState();
        this._schedulePreview(true);
      };
    }

    const nameEl = this._el('sc-name-input');
    if (nameEl) {
      nameEl.oninput = () => {
        this._nameDirty = true;
        this.name = (nameEl.value || '').toUpperCase();
      };
    }

    const weaveEl = this._el('sc-weave-type');
    if (weaveEl) {
      weaveEl.onchange = () => {
        this.recipe.weaveType = weaveEl.value || 'plain';
        this.activeTemplateId = '__custom__';
        this._schedulePreview(true);
      };
    }

    const processEl = this._el('sc-paper-process');
    if (processEl) {
      processEl.onchange = () => {
        const nextProc = processEl.value || 'laid_su';
        this.recipe.paperProcess = nextProc;
        this.activeTemplateId = '__custom__';
        if (nextProc === 'laid_su') {
          this.recipe.laidRibs = Math.max(this.recipe.laidRibs || 0, 0.52);
          this.recipe.pressPressure = Math.min(this.recipe.pressPressure || 0.3, 0.42);
        } else if (nextProc === 'hot_press') {
          this.recipe.pressPressure = Math.max(this.recipe.pressPressure || 0.5, 0.80);
          this.recipe.toothDepth = Math.min(this.recipe.toothDepth || 0.3, 0.28);
        } else if (nextProc === 'cold_press') {
          this.recipe.toothDepth = Math.max(this.recipe.toothDepth || 0.4, 0.62);
          this.recipe.pressPressure = Math.min(this.recipe.pressPressure || 0.4, 0.46);
        } else if (nextProc === 'felt_blanket') {
          this.recipe.pressPressure = Math.min(this.recipe.pressPressure || 0.25, 0.26);
          this.recipe.toothDepth = Math.max(this.recipe.toothDepth || 0.5, 0.60);
          this.recipe.fiberCurl = Math.max(this.recipe.fiberCurl || 0.5, 0.78);
        } else if (nextProc === 'deckle_handmade') {
          this.recipe.pressPressure = Math.min(this.recipe.pressPressure || 0.3, 0.30);
          this.recipe.finePulpCloud = Math.max(this.recipe.finePulpCloud || 0.4, 0.62);
          this.recipe.creaseWrinkles = Math.max(this.recipe.creaseWrinkles || 0.2, 0.36);
        }
        this._syncInputsFromState();
        this._schedulePreview(true);
      };
    }

    const coreEl = this._el('sc-other-core');
    if (coreEl) {
      coreEl.onchange = () => {
        const nextCore = coreEl.value || 'wood_grain';
        this.recipe.panelCore = nextCore;
        this.activeTemplateId = '__custom__';
        if (nextCore === 'wood_grain') {
          this.recipe.woodFibers = Math.max(this.recipe.woodFibers || 0, 0.62);
          this.recipe.glazePolish = Math.min(this.recipe.glazePolish || 0.2, 0.45);
          this.recipe.stoneFracture = Math.min(this.recipe.stoneFracture || 0.1, 0.25);
        } else if (nextCore === 'stone_slab') {
          this.recipe.stoneFracture = Math.max(this.recipe.stoneFracture || 0, 0.52);
          this.recipe.quartzGrit = Math.max(this.recipe.quartzGrit || 0, 0.42);
        } else if (nextCore === 'cast_glass') {
          this.recipe.glazePolish = Math.max(this.recipe.glazePolish || 0.5, 0.86);
          this.recipe.coatThickness = Math.max(this.recipe.coatThickness || 0.5, 0.72);
          this.recipe.quartzGrit = Math.min(this.recipe.quartzGrit || 0.1, 0.12);
          this.recipe.slip = Math.max(this.recipe.slip || 0.5, 0.88);
          this.recipe.absorb = Math.min(this.recipe.absorb || 0.1, 0.12);
        }
        this._syncInputsFromState();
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

    const coatColorEl = this._el('sc-coatColor');
    if (coatColorEl) {
      coatColorEl.oninput = () => {
        this.recipe.coatColor = coatColorEl.value || '#f1ede4';
        this._schedulePreview(false);
      };
      coatColorEl.onchange = () => {
        this.recipe.coatColor = coatColorEl.value || '#f1ede4';
        this._schedulePreview(true);
      };
    }

    // Bind Canvas, Paper & Panel/Stone range sliders cleanly
    const rangeSpecs = [
      // Canvas weave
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
      { id: 'sc-toothGrain', key: 'toothGrain', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },

      // Paper Pulp & Mold/Press
      { id: 'sc-longBastFiber', key: 'longBastFiber', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-finePulpCloud', key: 'finePulpCloud', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-fiberCoarseness', key: 'fiberCoarseness', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-fiberCurl', key: 'fiberCurl', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-strawChips', key: 'strawChips', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-fleckSpecks', key: 'fleckSpecks', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-pressPressure', key: 'pressPressure', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-toothDepth', key: 'toothDepth', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-toothScale', key: 'toothScale', scale: 1, fmt: (v) => `${Math.round(v)}` },
      { id: 'sc-laidRibs', key: 'laidRibs', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-laidFreq', key: 'laidFreq', scale: 1, fmt: (v) => `${Math.round(v)}` },
      { id: 'sc-creaseWrinkles', key: 'creaseWrinkles', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-pinholePores', key: 'pinholePores', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },

      // Panel / Wood / Stone / Glaze
      { id: 'sc-woodRingFreq', key: 'woodRingFreq', scale: 1, fmt: (v) => `${Math.round(v)}` },
      { id: 'sc-grainWarp', key: 'grainWarp', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-woodFibers', key: 'woodFibers', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-vesselPores', key: 'vesselPores', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-knotCount', key: 'knotCount', scale: 1, fmt: (v) => `${Math.round(v)}` },
      { id: 'sc-stoneFracture', key: 'stoneFracture', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-coatThickness', key: 'coatThickness', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-trowelStrokes', key: 'trowelStrokes', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-quartzGrit', key: 'quartzGrit', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-glazePolish', key: 'glazePolish', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-crackleWeb', key: 'crackleWeb', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
      { id: 'sc-crackleScale', key: 'crackleScale', scale: 1, fmt: (v) => `${Math.round(v)}` },

      // Shared finish & brush physics
      { id: 'sc-valleyDepth', key: 'valleyDepth', scale: 0.01, fmt: (v) => `${Math.round(v * 100)}%` },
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

  _randomizeActiveFamily() {
    const fam = this._getSurfaceFamily();
    const { recipe, tag } = randomizeCreatorRecipe(fam, this.recipe?.seed || Date.now());
    this.recipe = recipe;
    this.category = fam;
    this.activeTemplateId = '__custom__';
    if (!this.editingId && !this._nameDirty) {
      this.name = `RANDOM ${tag} #${recipe.seed % 100}`.slice(0, 32);
    }
    this._syncInputsFromState();
    this._schedulePreview(true);
  }

  _switchSurfaceFamily(family, opts = {}) {
    const fam = (family === 'paper' || family === 'other') ? family : 'canvas';
    const currentFam = this._getSurfaceFamily();
    if (opts.fromUser && currentFam !== fam) {
      const tplKey = fam === 'paper' ? 'washi_kozo' : (fam === 'other' ? 'wood_oak' : 'slub_linen');
      const tpl = CREATOR_TEMPLATES[tplKey];
      if (tpl) {
        this.activeTemplateId = tplKey;
        this.recipe = normalizeCreatorRecipe(tpl.recipe);
        this.category = fam;
        if (!this.editingId) {
          this._nameDirty = false;
          const existingCount = Array.isArray(this.app?.customSurfaces) ? this.app.customSurfaces.length : 0;
          this.name = `CUSTOM ${tpl.label.split(' ')[0]} ${existingCount + 1}`;
        }
      }
    }
    this.recipe.surfaceFamily = fam;
    this.category = fam;
    this._syncInputsFromState();
    if (opts.fromUser) {
      this._schedulePreview(true);
    }
  }

  _syncTemplateOptions(fam) {
    const tplEl = this._el('sc-template-select');
    if (!tplEl) return;

    const matchingKeys = [];
    for (const key in CREATOR_TEMPLATES) {
      const tpl = CREATOR_TEMPLATES[key];
      if (!tpl || tpl.hiddenFromMenu) continue;
      if (tpl.category === fam) matchingKeys.push(key);
    }

    const rebuildKey = `${fam}:${matchingKeys.join(',')}`;
    if (tplEl.dataset.familyKey !== rebuildKey) {
      tplEl.innerHTML = '';

      const customOpt = document.createElement('option');
      customOpt.value = '__custom__';
      customOpt.innerText = 'CUSTOM / RANDOMIZED MIX';
      customOpt.hidden = true;
      tplEl.appendChild(customOpt);

      for (let i = 0; i < matchingKeys.length; i++) {
        const key = matchingKeys[i];
        const tpl = CREATOR_TEMPLATES[key];
        const opt = document.createElement('option');
        opt.value = key;
        opt.innerText = tpl.label;
        tplEl.appendChild(opt);
      }
      tplEl.dataset.familyKey = rebuildKey;
    }

    if (this.activeTemplateId && matchingKeys.includes(this.activeTemplateId)) {
      tplEl.value = this.activeTemplateId;
    } else {
      tplEl.value = '__custom__';
    }
  }

  _syncFamilyChrome() {
    const fam = this._getSurfaceFamily();
    const isCanvas = fam === 'canvas';
    const isPaper = fam === 'paper';
    const isOther = fam === 'other';

    const btnCanvas = this._el('sc-btn-family-canvas');
    const btnPaper = this._el('sc-btn-family-paper');
    const btnOther = this._el('sc-btn-family-other');
    if (btnCanvas) btnCanvas.classList.toggle('is-active', isCanvas);
    if (btnPaper) btnPaper.classList.toggle('is-active', isPaper);
    if (btnOther) btnOther.classList.toggle('is-active', isOther);

    const btnPrimary = this._el('sc-btn-tab-primary');
    const btnSecondary = this._el('sc-btn-tab-secondary');
    const btnThird = this._el('sc-btn-tab-gesso');
    if (btnPrimary) {
      btnPrimary.innerText = isPaper ? '1. PULP BLEND' : (isOther ? '1. CORE SLAB' : '1. WEAVE');
    }
    if (btnSecondary) {
      btnSecondary.innerText = isPaper ? '2. MOLD & PRESS' : (isOther ? '2. COAT & CRACK' : '2. FLAWS & FIBERS');
    }
    if (btnThird) {
      btnThird.innerText = isPaper ? '3. EXTRACT & PHYSICS' : (isOther ? '3. FINISH & PHYSICS' : '3. GESSO & PHYSICS');
    }

    const gessoRows = this._el('sc-gesso-only-rows');
    if (gessoRows) gessoRows.classList.toggle('hidden', !isCanvas);

    const secFinish = this._el('sc-sec-surface-finish');
    if (secFinish) {
      secFinish.innerText = isPaper
        ? 'SHEET FINISH & EXTRACTION'
        : (isOther ? 'SLAB FINISH & RELIEF' : 'GESSO PRIMER & RELIEF');
    }
    const lblColor = this._el('sc-lbl-baseColor');
    if (lblColor) {
      lblColor.innerText = isPaper
        ? 'PAPER PULP TINT'
        : (isOther ? 'CORE MATERIAL COLOR' : 'FABRIC / GESSO COLOR');
    }
    const lblVar = this._el('sc-lbl-colorVar');
    if (lblVar) {
      lblVar.innerText = isPaper
        ? 'UNBLEACHED FIBER MOTTLING'
        : (isOther ? 'GRAIN / MINERAL VARIATION' : 'YARN TONE VARIATION');
    }
    const lblValley = this._el('sc-lbl-valleyDepth');
    if (lblValley) {
      lblValley.innerText = isOther ? 'PORE & CRACK AO DEPTH' : 'VALLEY CAVITY CONTRAST';
    }
    const lblSizing = this._el('sc-lbl-sizing');
    if (lblSizing) {
      lblSizing.innerText = isPaper
        ? 'ALUM / STARCH SIZING'
        : (isOther ? 'VARNISH / SEALER / GLAZE' : 'ALUM / GESSO SIZING');
    }

    this._syncTemplateOptions(fam);
    this._setActiveTab(this.activeTab);
  }

  _setActiveTab(tab) {
    const validTab = (tab === 'secondary' || tab === 'gesso') ? tab : 'primary';
    this.activeTab = validTab;
    const fam = this._getSurfaceFamily();

    const paneMap = {
      'sc-tab-weave': fam === 'canvas' && validTab === 'primary',
      'sc-tab-flaws': fam === 'canvas' && validTab === 'secondary',
      'sc-tab-pulp': fam === 'paper' && validTab === 'primary',
      'sc-tab-press': fam === 'paper' && validTab === 'secondary',
      'sc-tab-other-core': fam === 'other' && validTab === 'primary',
      'sc-tab-other-coat': fam === 'other' && validTab === 'secondary',
      'sc-tab-gesso': validTab === 'gesso'
    };
    for (const id in paneMap) {
      const pane = this._el(id);
      if (pane) pane.classList.toggle('hidden', !paneMap[id]);
    }

    const btnMap = {
      'sc-btn-tab-primary': validTab === 'primary',
      'sc-btn-tab-secondary': validTab === 'secondary',
      'sc-btn-tab-gesso': validTab === 'gesso'
    };
    for (const id in btnMap) {
      const btn = this._el(id);
      if (btn) btn.classList.toggle('is-active', btnMap[id]);
    }
  }

  _syncInputsFromState() {
    const r = normalizeCreatorRecipe(this.recipe);
    this.recipe = r;

    this._syncFamilyChrome();

    const nameEl = this._el('sc-name-input');
    if (nameEl) nameEl.value = this.name;
    const weaveEl = this._el('sc-weave-type');
    if (weaveEl) weaveEl.value = r.weaveType;
    const processEl = this._el('sc-paper-process');
    if (processEl) processEl.value = r.paperProcess || 'laid_su';
    const coreEl = this._el('sc-other-core');
    if (coreEl) coreEl.value = r.panelCore || 'wood_grain';
    const lockEl = this._el('sc-lock-freq');
    if (lockEl) lockEl.checked = !!r.lockFreq;
    const invertEl = this._el('sc-invertHeight');
    if (invertEl) invertEl.checked = !!r.invertHeight;
    const colorEl = this._el('sc-baseColor');
    if (colorEl) colorEl.value = r.baseColor;
    const coatColorEl = this._el('sc-coatColor');
    if (coatColorEl) coatColorEl.value = r.coatColor || '#f1ede4';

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
      let modeTag;
      if (normalized.surfaceFamily === 'paper') {
        modeTag = `PAPER · ${normalized.paperProcess.replace(/_/g, ' ').toUpperCase()}`;
      } else if (normalized.surfaceFamily === 'other') {
        modeTag = `PANEL · ${normalized.panelCore.replace(/_/g, ' ').toUpperCase()}`;
      } else {
        modeTag = normalized.weaveType.replace(/_/g, ' ').toUpperCase();
      }
      metaEl.innerText = `${res}X${res} · ${modeTag} · SEED #${normalized.seed}`;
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
    this._nameDirty = false;

    if (options.entry) {
      this.editingId = options.entry.id || null;
      const inferredFam = options.entry.recipe?.surfaceFamily || options.entry.category || 'canvas';
      this.category = (inferredFam === 'paper' || inferredFam === 'other') ? inferredFam : 'canvas';
      const fallback = this.category === 'paper' ? 'CUSTOM PAPER' : (this.category === 'other' ? 'CUSTOM PANEL' : 'CUSTOM CANVAS');
      this.name = (options.entry.name || fallback).toUpperCase();
      this.recipe = normalizeCreatorRecipe({ ...options.entry.recipe, surfaceFamily: this.category });
      this.activeTemplateId = '__custom__';
    } else if (!options.forceNew && mgr && mgr.type === 'created' && mgr.customRecipe && !options.templateId) {
      this.editingId = mgr.customSurfaceId || null;
      const inferredFam = mgr.customRecipe?.surfaceFamily || mgr.customSurfaceCategory || 'canvas';
      this.category = (inferredFam === 'paper' || inferredFam === 'other') ? inferredFam : 'canvas';
      const fallback = this.category === 'paper' ? 'CUSTOM PAPER' : (this.category === 'other' ? 'CUSTOM PANEL' : 'CUSTOM CANVAS');
      this.name = (mgr.customSurfaceName || fallback).toUpperCase();
      this.recipe = normalizeCreatorRecipe({ ...mgr.customRecipe, surfaceFamily: this.category });
      this.activeTemplateId = '__custom__';
    } else {
      const mappedBuiltin = BUILTIN_TO_TEMPLATE_MAP[mgr?.type];
      const mappedCat = mappedBuiltin && CREATOR_TEMPLATES[mappedBuiltin]?.category;
      const pref = options.preferredCategory || mappedCat || 'canvas';
      const fallbackTpl = pref === 'paper' ? 'washi_kozo' : (pref === 'other' ? 'wood_oak' : 'slub_linen');
      const tplKey = options.templateId || (!options.forceNew && mappedBuiltin) || fallbackTpl;
      const tpl = CREATOR_TEMPLATES[tplKey] || CREATOR_TEMPLATES.slub_linen;
      this.editingId = null;
      this.activeTemplateId = tpl.id || tplKey;
      const existingCount = Array.isArray(this.app?.customSurfaces) ? this.app.customSurfaces.length : 0;
      this.name = `CUSTOM ${tpl.label.split(' ')[0]} ${existingCount + 1}`;
      this.category = tpl.category || 'canvas';
      this.recipe = normalizeCreatorRecipe(tpl.recipe);
      if (mgr && mgr.type && mappedBuiltin && !options.templateId) {
        this.recipe.seed = mgr.seed || this.recipe.seed;
      }
    }

    this.isOpen = true;
    this.modal.classList.remove('hidden');
    this._setActiveTab('primary');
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

    const fam = this._getSurfaceFamily();
    const fallbackName = fam === 'paper' ? 'CUSTOM PAPER' : (fam === 'other' ? 'CUSTOM PANEL' : 'CUSTOM CANVAS');
    const cleanName = ((this._el('sc-name-input')?.value || this.name || fallbackName).trim() || fallbackName).toUpperCase();
    const cleanCat = fam;
    const normalizedRecipe = normalizeCreatorRecipe({ ...this.recipe, surfaceFamily: fam });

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
