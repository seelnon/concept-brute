export class LazyMouseUi {
  constructor(app) {
    this.app = app;
    this.panel = document.getElementById('panel-lazy-mouse');
    this.hdrBtn = document.getElementById('btn-open-lazy-mouse');
    this.btnClose = document.getElementById('btn-lazy-close');
    this.btnToggle = document.getElementById('btn-lazy-toggle');

    this.btnPresetSoft = document.getElementById('btn-lazy-preset-soft');
    this.btnPresetLiner = document.getElementById('btn-lazy-preset-liner');
    this.btnPresetLine = document.getElementById('btn-lazy-preset-line');

    this.slStiffness = document.getElementById('lazy-stiffness');
    this.valStiffness = document.getElementById('lazy-stiffness-val');
    this.modeHint = document.getElementById('lazy-mode-hint');

    this.slLength = document.getElementById('lazy-length');
    this.valLength = document.getElementById('lazy-length-val');

    this.slWobble = document.getElementById('lazy-wobble');
    this.valWobble = document.getElementById('lazy-wobble-val');

    this.slDamping = document.getElementById('lazy-damping');
    this.valDamping = document.getElementById('lazy-damping-val');

    this.btnColInvert = document.getElementById('btn-lazy-col-invert');
    this.btnColCustom = document.getElementById('btn-lazy-col-custom');
    this.inpColor = document.getElementById('lazy-custom-color');

    this.chkRing = document.getElementById('chk-lazy-ring');
    this.chkCatchUp = document.getElementById('chk-lazy-catchup');
    this.rowCatchUp = document.getElementById('row-lazy-catchup');

    this._saveTimer = null;
    this._bindEvents();
    this.syncUI();
  }

  get controller() {
    return this.app?.engine?.lazyMouse || null;
  }

  _persistSettings() {
    const c = this.controller;
    if (!c || !this.app?.storage) return;
    clearTimeout(this._saveTimer);
    this._saveTimer = setTimeout(() => {
      this.app.storage.saveUiState('lazy_mouse_settings', c.serialize()).catch(() => {});
    }, 180);
  }

  _bindEvents() {
    this.hdrBtn?.addEventListener('click', () => {
      if (!this.panel) return;
      const isHidden = this.panel.classList.toggle('hidden');
      if (!isHidden) {
        this.syncUI();
        this.app?.clampPanelsToView?.();
      }
    });

    this.btnClose?.addEventListener('click', () => {
      this.panel?.classList.add('hidden');
    });

    this.btnToggle?.addEventListener('click', () => {
      const c = this.controller;
      if (!c) return;
      c.enabled = !c.enabled;
      if (!c.enabled && c.isDragging) {
        if (c._paintStarted) {
          c.finishStroke(null);
        } else {
          c.cancelStroke();
        }
      }
      c.notifyChanged();
      this._persistSettings();
      this.app?._status?.(c.enabled ? 'LAZY MOUSE ON' : 'LAZY MOUSE OFF');
    });

    this.btnPresetSoft?.addEventListener('click', () => {
      this.controller?.applyPreset('soft');
      this._persistSettings();
    });
    this.btnPresetLiner?.addEventListener('click', () => {
      this.controller?.applyPreset('liner');
      this._persistSettings();
    });
    this.btnPresetLine?.addEventListener('click', () => {
      this.controller?.applyPreset('line');
      this._persistSettings();
    });

    this.slStiffness?.addEventListener('input', (e) => {
      const c = this.controller;
      if (!c) return;
      c.stiffness = Math.max(0, Math.min(100, parseFloat(e.target.value) || 0));
      c.notifyChanged();
      this._persistSettings();
    });

    this.slLength?.addEventListener('input', (e) => {
      const c = this.controller;
      if (!c) return;
      c.stringLengthPx = Math.max(8, Math.min(240, parseFloat(e.target.value) || 48));
      c.notifyChanged();
      this._persistSettings();
    });

    this.slWobble?.addEventListener('input', (e) => {
      const c = this.controller;
      if (!c) return;
      c.wobble = Math.max(0, Math.min(100, parseFloat(e.target.value) || 0));
      c.notifyChanged();
      this._persistSettings();
    });

    this.slDamping?.addEventListener('input', (e) => {
      const c = this.controller;
      if (!c) return;
      c.damping = Math.max(10, Math.min(95, parseFloat(e.target.value) || 70));
      c.notifyChanged();
      this._persistSettings();
    });

    this.btnColInvert?.addEventListener('click', () => {
      const c = this.controller;
      if (!c) return;
      c.colorMode = 'invert';
      c.notifyChanged();
      this._persistSettings();
    });

    this.btnColCustom?.addEventListener('click', () => {
      const c = this.controller;
      if (!c) return;
      c.colorMode = 'custom';
      c.notifyChanged();
      this._persistSettings();
    });

    this.inpColor?.addEventListener('input', (e) => {
      const c = this.controller;
      if (!c) return;
      c.customColor = e.target.value || '#2563eb';
      c.colorMode = 'custom';
      c.notifyChanged();
      this._persistSettings();
    });

    this.chkRing?.addEventListener('change', (e) => {
      const c = this.controller;
      if (!c) return;
      c.showRing = !!e.target.checked;
      c.notifyChanged();
      this._persistSettings();
    });

    this.chkCatchUp?.addEventListener('change', (e) => {
      const c = this.controller;
      if (!c) return;
      c.catchUpOnRelease = !!e.target.checked;
      c.notifyChanged();
      this._persistSettings();
    });
  }

  syncUI() {
    const c = this.controller;
    if (!c) return;
    const isLine = c.isLineMode();

    if (this.hdrBtn) {
      this.hdrBtn.classList.toggle('active', !!c.enabled);
      this.hdrBtn.setAttribute('aria-pressed', c.enabled ? 'true' : 'false');
      this.hdrBtn.title = c.enabled
        ? (isLine ? 'Lazy Mouse: ON (Straight Line Mode)' : 'Lazy Mouse: ON (Elastic String)')
        : 'Lazy Mouse String Stabilizer (OFF)';
    }

    if (this.btnToggle) {
      this.btnToggle.classList.toggle('is-on', !!c.enabled);
      this.btnToggle.textContent = c.enabled ? '● LAZY MOUSE: ACTIVE' : '○ LAZY MOUSE: OFF';
    }

    if (this.slStiffness) this.slStiffness.value = c.stiffness;
    if (this.valStiffness) {
      this.valStiffness.textContent = isLine ? '100% LINE' : `${Math.round(c.stiffness)}%`;
    }
    if (this.modeHint) {
      this.modeHint.textContent = isLine
        ? 'Line mode: stretches elastic string from start to end, draws stroke on release.'
        : 'Elastic helper: smooths curves & calms shaky hands after pull radius.';
    }

    if (this.slLength) {
      this.slLength.value = c.stringLengthPx;
      this.slLength.disabled = isLine;
      this.slLength.closest('.lazy-slider-box')?.classList.toggle('is-dimmed', isLine);
    }
    if (this.valLength) {
      this.valLength.textContent = isLine ? '∞ (LINE)' : `${Math.round(c.stringLengthPx)}PX`;
    }

    if (this.slWobble) this.slWobble.value = c.wobble;
    if (this.valWobble) this.valWobble.textContent = `${Math.round(c.wobble)}%`;

    if (this.slDamping) this.slDamping.value = c.damping;
    if (this.valDamping) this.valDamping.textContent = `${Math.round(c.damping)}%`;

    if (this.btnPresetSoft) {
      this.btnPresetSoft.classList.toggle('active-btn', !isLine && c.stiffness <= 50);
    }
    if (this.btnPresetLiner) {
      this.btnPresetLiner.classList.toggle('active-btn', !isLine && c.stiffness > 50);
    }
    if (this.btnPresetLine) {
      this.btnPresetLine.classList.toggle('active-btn', isLine);
    }

    this.btnColInvert?.classList.toggle('active', c.colorMode === 'invert');
    this.btnColCustom?.classList.toggle('active', c.colorMode === 'custom');
    if (this.inpColor) {
      this.inpColor.value = c.customColor || '#2563eb';
      this.inpColor.style.opacity = c.colorMode === 'custom' ? '1' : '0.45';
    }

    if (this.chkRing) this.chkRing.checked = !!c.showRing;
    if (this.chkCatchUp) {
      this.chkCatchUp.checked = !!c.catchUpOnRelease;
      this.chkCatchUp.disabled = isLine;
    }
    this.rowCatchUp?.classList.toggle('is-dimmed', isLine);
  }
}
