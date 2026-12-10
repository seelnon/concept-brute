// Interactive Camera Scene Editor Modal + Reference Slot + Canvas Settings Controller
import { CAMERA_PRESETS, SENSOR_FORMATS, SHUTTER_OPTIONS } from './cameraPerspective.js';

function createOpticsSceneRenderer(canvas) {
  if (!canvas) return null;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const width = canvas.width;
  const height = canvas.height;
  const makeLayer = () => {
    const layer = document.createElement('canvas');
    layer.width = width;
    layer.height = height;
    return { canvas: layer, ctx: layer.getContext('2d') };
  };
  const skyLayer = makeLayer();
  const farLayer = makeLayer();
  const midLayer = makeLayer();
  const nearLayer = makeLayer();
  const distances = { near: 1.2, mid: 5, far: 600 };

  const toneMapSensor = (r, g, b, opticalMult, iso) => {
    const isoStops = Math.log2(iso / 100);
    const totalMult = opticalMult * Math.pow(2, isoStops);
    r *= totalMult;
    g *= totalMult;
    b *= totalMult;

    const blackLift = Math.pow(isoStops / 7, 2.2) * 0.018;
    r += blackLift * 1.15;
    g += blackLift * 0.92;
    b += blackLift * 1.10;

    const clipKnee = Math.max(0.45, 1 - isoStops * 0.075);
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const whiteBleed = Math.min(1, Math.max(0, (lum - clipKnee * 0.85) / (3.4 * clipKnee)));
    const drCompress = 1 + isoStops * 0.06;
    const aces = (value) => Math.max(0, Math.min(1,
      (value * (2.51 * value + 0.03)) / (value * (2.43 * value + 0.59) + 0.14)));
    const toSrgb = (value) => Math.round(Math.pow(aces(value), 1 / 2.2) * 255);
    const channel = (value) => (value * (1 - whiteBleed) + lum * whiteBleed) * drCompress;
    return `rgb(${toSrgb(channel(r))}, ${toSrgb(channel(g))}, ${toSrgb(channel(b))})`;
  };

  return (camera) => {
    const sensor = SENSOR_FORMATS[camera.sensorFormat] || SENSOR_FORMATS.full_frame;
    const focalLengthM = camera.focalLengthMm / 1000;
    const focusM = Math.max(focalLengthM + 0.05, camera.focusDistanceM);
    const fNumber = camera.aperture;
    const iso = camera.iso;
    const opticalEV = 12 - Math.log2(fNumber * fNumber * camera.shutterDenom);
    const opticalMult = Math.pow(2, opticalEV);
    const isoStops = Math.log2(iso / 100);
    const totalMult = opticalMult * Math.pow(2, isoStops);
    const tm = (r, g, b) => toneMapSensor(r, g, b, opticalMult, iso);
    const blurPx = (objectDistanceM) => {
      const cocMm = Math.abs(objectDistanceM - focusM) / objectDistanceM *
        (focalLengthM * focalLengthM / (fNumber * (focusM - focalLengthM))) * 1000;
      return Math.min(28, (cocMm / sensor.widthMm) * width * 0.75);
    };
    const sunX = 730;
    const sunY = 105;
    [skyLayer, farLayer, midLayer, nearLayer].forEach((layer) => {
      layer.ctx.clearRect(0, 0, width, height);
    });

    const skyCtx = skyLayer.ctx;
    const skyGrad = skyCtx.createLinearGradient(0, 0, 0, height * 0.74);
    skyGrad.addColorStop(0, tm(0.012, 0.032, 0.095));
    skyGrad.addColorStop(0.55, tm(0.035, 0.085, 0.21));
    skyGrad.addColorStop(1, tm(0.14, 0.165, 0.24));
    skyCtx.fillStyle = skyGrad;
    skyCtx.fillRect(0, 0, width, height);
    const atmosphere = skyCtx.createRadialGradient(sunX, sunY, 8, sunX, sunY, 440);
    atmosphere.addColorStop(0, tm(1.8, 1.15, 0.45));
    atmosphere.addColorStop(0.28, tm(0.32, 0.24, 0.18));
    atmosphere.addColorStop(1, 'rgba(0,0,0,0)');
    skyCtx.fillStyle = atmosphere;
    skyCtx.fillRect(0, 0, width, height);

    const farCtx = farLayer.ctx;
    const sunRadiance = 35 * totalMult;
    const sunRadius = 22 + Math.min(18, Math.max(0, Math.log2(Math.max(1, sunRadiance)) * 2.1));
    const corona = farCtx.createRadialGradient(sunX, sunY, sunRadius * 0.6, sunX, sunY, sunRadius * 4.2);
    corona.addColorStop(0, tm(35 * 0.55, 35 * 0.42, 35 * 0.22));
    corona.addColorStop(0.45, tm(35 * 0.08, 35 * 0.05, 35 * 0.02));
    corona.addColorStop(1, 'rgba(0,0,0,0)');
    farCtx.fillStyle = corona;
    farCtx.beginPath();
    farCtx.arc(sunX, sunY, sunRadius * 4.2, 0, Math.PI * 2);
    farCtx.fill();
    farCtx.fillStyle = tm(35, 35 * 0.85, 35 * 0.55);
    farCtx.beginPath();
    farCtx.arc(sunX, sunY, sunRadius, 0, Math.PI * 2);
    farCtx.fill();
    farCtx.fillStyle = tm(0.022, 0.032, 0.058);
    farCtx.beginPath();
    farCtx.moveTo(340, 310);
    farCtx.lineTo(560, 125);
    farCtx.lineTo(790, 310);
    farCtx.closePath();
    farCtx.fill();
    farCtx.fillStyle = tm(0.016, 0.022, 0.042);
    farCtx.beginPath();
    farCtx.moveTo(610, 310);
    farCtx.lineTo(815, 145);
    farCtx.lineTo(990, 310);
    farCtx.closePath();
    farCtx.fill();
    farCtx.strokeStyle = tm(1.45, 0.92, 0.32);
    farCtx.lineWidth = 2.5;
    farCtx.beginPath();
    farCtx.moveTo(560, 125);
    farCtx.lineTo(612, 168);
    farCtx.lineTo(596, 185);
    farCtx.lineTo(648, 228);
    farCtx.stroke();

    const midCtx = midLayer.ctx;
    midCtx.fillStyle = tm(0.024, 0.028, 0.036);
    midCtx.fillRect(0, 310, width, height - 310);
    midCtx.strokeStyle = tm(0.09, 0.11, 0.15);
    midCtx.lineWidth = 1.5;
    midCtx.beginPath();
    midCtx.moveTo(0, 310);
    midCtx.lineTo(width, 310);
    midCtx.stroke();
    midCtx.fillStyle = tm(0.036, 0.04, 0.048);
    midCtx.beginPath();
    midCtx.moveTo(445, 310);
    midCtx.lineTo(515, 310);
    midCtx.lineTo(680, height);
    midCtx.lineTo(280, height);
    midCtx.closePath();
    midCtx.fill();
    midCtx.fillStyle = tm(0.95, 0.62, 0.14);
    midCtx.fillRect(478, 318, 4, 14);
    midCtx.fillRect(477, 344, 6, 22);
    midCtx.fillRect(476, 380, 8, 32);
    const signX = 365;
    const signY = 235;
    midCtx.strokeStyle = tm(0.22, 0.24, 0.28);
    midCtx.lineWidth = 4;
    midCtx.beginPath();
    midCtx.moveTo(signX, signY + 26);
    midCtx.lineTo(signX, 338);
    midCtx.stroke();
    midCtx.fillStyle = tm(0.05, 0.06, 0.08);
    midCtx.strokeStyle = tm(1.25, 0.8, 0.18);
    midCtx.lineWidth = 3.5;
    midCtx.beginPath();
    midCtx.moveTo(signX, signY - 28);
    midCtx.lineTo(signX + 28, signY);
    midCtx.lineTo(signX, signY + 28);
    midCtx.lineTo(signX - 28, signY);
    midCtx.closePath();
    midCtx.fill();
    midCtx.stroke();
    midCtx.strokeStyle = tm(1.8, 1.8, 1.8);
    midCtx.lineWidth = 3.5;
    midCtx.lineCap = 'round';
    midCtx.beginPath();
    midCtx.moveTo(signX, signY - 11);
    midCtx.lineTo(signX, signY + 4);
    midCtx.stroke();
    midCtx.fillStyle = midCtx.strokeStyle;
    midCtx.beginPath();
    midCtx.arc(signX, signY + 12, 2.4, 0, Math.PI * 2);
    midCtx.fill();

    const nearCtx = nearLayer.ctx;
    nearCtx.fillStyle = tm(0.015, 0.02, 0.03);
    nearCtx.strokeStyle = tm(0.18, 0.42, 0.88);
    nearCtx.lineWidth = 2.5;
    nearCtx.fillRect(88, 195, 24, height - 195);
    nearCtx.strokeRect(88, 195, 24, height - 195);
    nearCtx.fillStyle = tm(0.45, 0.85, 1.65);
    nearCtx.fillRect(91, 218, 18, 10);

    ctx.clearRect(0, 0, width, height);
    ctx.save();
    ctx.filter = blurPx(distances.far) > 0.2 ? `blur(${blurPx(distances.far).toFixed(1)}px)` : 'none';
    ctx.drawImage(skyLayer.canvas, -20, -20, width + 40, height + 40);
    ctx.drawImage(farLayer.canvas, 0, 0);
    ctx.restore();
    ctx.save();
    ctx.filter = blurPx(distances.mid) > 0.2 ? `blur(${blurPx(distances.mid).toFixed(1)}px)` : 'none';
    ctx.drawImage(midLayer.canvas, 0, 0);
    ctx.restore();
    ctx.save();
    ctx.filter = blurPx(distances.near) > 0.2 ? `blur(${blurPx(distances.near).toFixed(1)}px)` : 'none';
    ctx.drawImage(nearLayer.canvas, 0, 0);
    ctx.restore();

    const effectiveEV = opticalEV + isoStops;
    const glareIntensity = Math.min(0.85, Math.max(0, (effectiveEV + 0.5) / 5));
    if (glareIntensity > 0.01) {
      ctx.save();
      ctx.globalCompositeOperation = 'screen';
      const veil = ctx.createRadialGradient(sunX, sunY, 10, sunX, sunY, 680);
      veil.addColorStop(0, `rgba(255,250,235,${(glareIntensity * 0.72).toFixed(3)})`);
      veil.addColorStop(0.25, `rgba(255,225,175,${(glareIntensity * 0.28).toFixed(3)})`);
      veil.addColorStop(0.65, `rgba(140,185,255,${(glareIntensity * 0.12).toFixed(3)})`);
      veil.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = veil;
      ctx.fillRect(0, 0, width, height);
      ctx.restore();
    }

    const sharpnessLabel = (distance) => {
      const coc = blurPx(distance);
      return coc < 0.8 ? 'SHARP' : `CoC ${coc.toFixed(1)}px`;
    };
    const isoStopsForSnr = Math.log2(iso / 100);
    const sunRadianceLabel = (35 * totalMult).toFixed(1);
    const snrDb = Math.max(12, 44 - isoStopsForSnr * 4.4);
    const nearHud = document.getElementById('cam-optics-near');
    const midHud = document.getElementById('cam-optics-mid');
    const farHud = document.getElementById('cam-optics-far');
    const radianceHud = document.getElementById('cam-optics-radiance');
    const snrHud = document.getElementById('cam-optics-snr');
    if (nearHud) nearHud.textContent = `NEAR [1.2M] · ${sharpnessLabel(distances.near)}`;
    if (midHud) midHud.textContent = `MID [5.0M] · ${sharpnessLabel(distances.mid)}`;
    if (farHud) farHud.textContent = `FAR [∞] · ${sharpnessLabel(distances.far)}`;
    if (radianceHud) radianceHud.textContent = `SUN RADIANCE: ${sunRadianceLabel}x`;
    if (snrHud) snrHud.textContent = `SNR: ${snrDb.toFixed(1)} dB · ISO ${iso}`;
  };
}

export class CameraEditorController {
  constructor(app, cameraEngine) {
    this.app = app;
    this.cam = cameraEngine;
    this.isOpen = false;
    this._initialized = false;
    this._dragOrbit = null;
    this._spaceDown = false;
    this._wheelPersistTimer = null;
  }

  init() {
    if (this._initialized) return;
    this._initialized = true;

    this.modal = document.getElementById('modal-camera-editor');
    this.handle = document.getElementById('handle-camera-editor');
    this.previewCanvas = document.getElementById('cam-editor-preview');
    this.opticsSceneRenderer = createOpticsSceneRenderer(document.getElementById('cam-optics-scene-preview'));

    // Reference panel persistent CAMERA layer row
    this.refSlot = document.getElementById('ref-camera-slot');
    this.btnRefToggle = document.getElementById('btn-ref-camera-toggle');

    // Canvas settings controls
    this.settingsToggle = document.getElementById('settings-camera-toggle');
    this.btnSettingsOpen = document.getElementById('btn-settings-camera-editor');
    this.settingsSummary = document.getElementById('settings-camera-summary');

    // Modal header buttons
    this.btnModalToggle = document.getElementById('btn-cam-modal-toggle');
    this.btnClose = document.getElementById('btn-close-camera-editor');
    this.btnResetAngles = document.getElementById('btn-cam-reset-angles');

    // Infinite canvas origin controls
    this.infiniteAnchorBox = document.getElementById('cam-infinite-anchor-box');
    this.staticAnchorNote = document.getElementById('cam-static-anchor-note');
    this.inputAnchorX = document.getElementById('cam-anchor-x');
    this.inputAnchorY = document.getElementById('cam-anchor-y');
    this.inputInfiniteScale = document.getElementById('cam-infinite-scale');
    this.btnUseCurrentView = document.getElementById('btn-cam-use-current-view');
    this.btnResetAnchor = document.getElementById('btn-cam-reset-anchor');

    // Preset grid + sliders + checkboxes
    this.presetGrid = document.getElementById('cam-preset-grid');
    this.slFocal = document.getElementById('cam-sl-focal');
    this.slCurvature = document.getElementById('cam-sl-curvature');
    this.slYaw = document.getElementById('cam-sl-yaw');
    this.slPitch = document.getElementById('cam-sl-pitch');
    this.slHorizonOffset = document.getElementById('cam-sl-horizon-offset');
    this.slRoll = document.getElementById('cam-sl-roll');
    this.slHeight = document.getElementById('cam-sl-height');
    this.slOpacity = document.getElementById('cam-sl-opacity');
    this.slWidth = document.getElementById('cam-sl-width');
    this.slAperture = document.getElementById('cam-sl-aperture');
    this.slFocus = document.getElementById('cam-sl-focus');

    this.chkHorizon = document.getElementById('cam-chk-horizon');
    this.chkRays = document.getElementById('cam-chk-rays');
    this.chkVerticals = document.getElementById('cam-chk-verticals');
    this.chkGrid = document.getElementById('cam-chk-grid');
    this.chkFrame = document.getElementById('cam-chk-frame');
    this.chkThirds = document.getElementById('cam-chk-thirds');
    this.chkVps = document.getElementById('cam-chk-vps');
    this.infiniteThirdsRow = document.getElementById('cam-infinite-thirds-row');
    this.btnThirdsHoriz = document.getElementById('btn-cam-thirds-horiz');
    this.btnThirdsVert = document.getElementById('btn-cam-thirds-vert');

    this.btnInvertMode = document.getElementById('btn-cam-invert-mode');
    this.inputCustomColor = document.getElementById('cam-custom-color');
    this.selectDensity = document.getElementById('cam-ray-density');
    this.selectSensor = document.getElementById('cam-sensor-select');
    this.selectShutter = document.getElementById('cam-shutter-select');
    this.selectIso = document.getElementById('cam-iso-select');

    this._buildPresetButtons();
    this._populateShutterSelect();
    this._bindEvents();

    if (this.modal && this.handle && typeof this.app._makeDraggable === 'function') {
      this.app._makeDraggable(this.modal, this.handle);
    }

    this.syncUI();
  }

  _buildPresetButtons() {
    if (!this.presetGrid) return;
    this.presetGrid.innerHTML = '';
    CAMERA_PRESETS.forEach((p) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'cam-preset-btn';
      btn.dataset.presetId = p.id;
      btn.innerText = p.label;
      btn.title = p.note;
      btn.onclick = () => {
        this.cam.applyPreset(p.id);
        this.syncUI();
        this._persist();
      };
      this.presetGrid.appendChild(btn);
    });
  }

  _populateShutterSelect() {
    if (!this.selectShutter) return;
    this.selectShutter.innerHTML = '';
    SHUTTER_OPTIONS.forEach((opt) => {
      const o = document.createElement('option');
      o.value = String(opt.denom);
      o.textContent = opt.label;
      this.selectShutter.appendChild(o);
    });
  }

  _bindEvents() {
    // Persistent CAMERA row in Reference panel
    if (this.refSlot) {
      this.refSlot.onclick = () => {
        this.openModal();
      };
    }
    if (this.btnRefToggle) {
      this.btnRefToggle.onclick = (e) => {
        e.stopPropagation();
        this.cam.setEnabled(!this.cam.enabled);
        this.syncUI();
        this._persist();
      };
    }

    // Canvas Settings triggers
    if (this.settingsToggle) {
      this.settingsToggle.onchange = () => {
        this.cam.setEnabled(this.settingsToggle.checked);
        this.syncUI();
        this._persist();
      };
    }
    if (this.btnSettingsOpen) {
      this.btnSettingsOpen.onclick = () => {
        this.openModal();
      };
    }

    // Modal chrome
    if (this.btnModalToggle) {
      this.btnModalToggle.onclick = () => {
        this.cam.setEnabled(!this.cam.enabled);
        this.syncUI();
        this._persist();
      };
    }
    if (this.btnClose) {
      this.btnClose.onclick = () => this.closeModal();
    }
    if (this.btnResetAngles) {
      this.btnResetAngles.onclick = () => {
        this.cam.yawDeg = 0;
        this.cam.pitchDeg = 0;
        this.cam.rollDeg = 0;
        this.cam.horizonOffset = 0;
        this.cam.curvature = 0;
        this.cam._emitChange('angles');
        this.syncUI();
        this._persist();
      };
    }

    // Interactive Drag-to-Orbit / Space+Drag Horizon Pan / Wheel Focal Length
    if (this.previewCanvas) {
      const getDragMode = (e) => {
        if (e.shiftKey) return 'roll';
        if (this._spaceDown || this.app?.engine?.keys?.[' ']) return 'horizon';
        return 'aim';
      };

      this.previewCanvas.addEventListener('pointerdown', (e) => {
        this.previewCanvas.setPointerCapture?.(e.pointerId);
        this._dragOrbit = {
          startX: e.clientX,
          startY: e.clientY,
          startYaw: this.cam.yawDeg,
          startPitch: this.cam.pitchDeg,
          startRoll: this.cam.rollDeg,
          startHorizonOffset: this.cam.horizonOffset || 0,
          mode: getDragMode(e)
        };
      });
      window.addEventListener('pointermove', (e) => {
        if (!this._dragOrbit) return;
        const mode = getDragMode(e);
        if (mode !== this._dragOrbit.mode) {
          this._dragOrbit.mode = mode;
          this._dragOrbit.startX = e.clientX;
          this._dragOrbit.startY = e.clientY;
          this._dragOrbit.startYaw = this.cam.yawDeg;
          this._dragOrbit.startPitch = this.cam.pitchDeg;
          this._dragOrbit.startRoll = this.cam.rollDeg;
          this._dragOrbit.startHorizonOffset = this.cam.horizonOffset || 0;
        }
        const dx = e.clientX - this._dragOrbit.startX;
        const dy = e.clientY - this._dragOrbit.startY;
        if (mode === 'roll') {
          this.cam.rollDeg = Math.max(-45, Math.min(45, Math.round(this._dragOrbit.startRoll + dx * 0.35)));
        } else if (mode === 'horizon') {
          const rect = this.previewCanvas.getBoundingClientRect();
          const pxSpan = Math.max(80, (rect.width || 520) * 0.34);
          const nextHorizon = this._dragOrbit.startHorizonOffset - (dy / pxSpan);
          this.cam.horizonOffset = Math.max(-1.6, Math.min(1.6, Math.round(nextHorizon * 100) / 100));
        } else {
          let nextYaw = Math.round(this._dragOrbit.startYaw + dx * 0.45);
          while (nextYaw > 180) nextYaw -= 360;
          while (nextYaw < -180) nextYaw += 360;
          this.cam.yawDeg = nextYaw;
          this.cam.pitchDeg = Math.max(-85, Math.min(85, Math.round(this._dragOrbit.startPitch - dy * 0.35)));
        }
        this.cam._emitChange('drag');
        this.syncUI();
      });
      const finishDrag = () => {
        if (!this._dragOrbit) return;
        this._dragOrbit = null;
        this._persist();
      };
      window.addEventListener('pointerup', finishDrag);
      window.addEventListener('pointercancel', finishDrag);

      this.previewCanvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        e.stopPropagation();
        const dir = e.deltaY < 0 ? 1 : (e.deltaY > 0 ? -1 : 0);
        if (!dir) return;
        const cur = Number(this.cam.focalLengthMm) || 35;
        const step = Math.max(1, Math.round(cur * 0.06));
        const next = Math.max(8, Math.min(200, Math.round(cur + dir * step)));
        if (next !== cur) {
          this.cam.focalLengthMm = next;
          this.cam._emitChange('focalLengthMm');
          this.syncUI();
          clearTimeout(this._wheelPersistTimer);
          this._wheelPersistTimer = setTimeout(() => this._persist(), 200);
        }
      }, { passive: false });
    }

    // Infinite canvas anchor controls
    const syncAnchor = () => {
      this.cam.anchorX = Math.round(Number(this.inputAnchorX?.value || 0));
      this.cam.anchorY = Math.round(Number(this.inputAnchorY?.value || 0));
      this.cam.infiniteScalePx = Math.max(300, Math.min(8000, Number(this.inputInfiniteScale?.value || 1100)));
      this.cam._emitChange('anchor');
      this.syncUI();
      this._persist();
    };
    this.inputAnchorX?.addEventListener('change', syncAnchor);
    this.inputAnchorY?.addEventListener('change', syncAnchor);
    this.inputInfiniteScale?.addEventListener('change', syncAnchor);

    if (this.btnUseCurrentView) {
      this.btnUseCurrentView.onclick = () => {
        const eng = this.app?.engine;
        if (!eng || eng.isStatic) return;
        const rect = eng.getContainerRect?.();
        if (rect && rect.width > 0 && rect.height > 0 && typeof eng._screenToWorld === 'function') {
          const centerW = eng._screenToWorld(rect.width * 0.5, rect.height * 0.5);
          this.cam.anchorX = Math.round(centerW.wx);
          this.cam.anchorY = Math.round(centerW.wy);
          this.cam.infiniteScalePx = Math.max(400, Math.min(6000, Math.round((rect.width * 0.72) / Math.max(0.05, eng.zoom || 1))));
          this.cam._emitChange('anchor');
          this.syncUI();
          this._persist();
          this.app._status(`CAMERA ORIGIN: (${this.cam.anchorX}, ${this.cam.anchorY})`);
        }
      };
    }

    if (this.btnResetAnchor) {
      this.btnResetAnchor.onclick = () => {
        this.cam.anchorX = 0;
        this.cam.anchorY = 0;
        this.cam._emitChange('anchor');
        this.syncUI();
        this._persist();
      };
    }

    // Helper for sliders
    const bindSlider = (el, prop, transform = (v) => Number(v)) => {
      if (!el) return;
      el.addEventListener('input', () => {
        this.cam[prop] = transform(el.value);
        this.cam._emitChange(prop);
        this.syncUI();
      });
      el.addEventListener('change', () => {
        this._persist();
      });
    };

    bindSlider(this.slFocal, 'focalLengthMm');
    bindSlider(this.slCurvature, 'curvature', (v) => Number(v) / 100);
    bindSlider(this.slYaw, 'yawDeg');
    bindSlider(this.slPitch, 'pitchDeg');
    bindSlider(this.slHorizonOffset, 'horizonOffset', (v) => Number(v) / 100);
    bindSlider(this.slRoll, 'rollDeg');
    bindSlider(this.slHeight, 'cameraHeightUnits');
    bindSlider(this.slOpacity, 'opacity', (v) => Number(v) / 100);
    bindSlider(this.slWidth, 'lineWidth');
    bindSlider(this.slAperture, 'aperture');
    bindSlider(this.slFocus, 'focusDistanceM');

    // Checkboxes
    const bindCheck = (el, prop) => {
      if (!el) return;
      el.addEventListener('change', () => {
        this.cam[prop] = Boolean(el.checked);
        this.cam._emitChange(prop);
        this.syncUI();
        this._persist();
      });
    };
    bindCheck(this.chkHorizon, 'showHorizon');
    bindCheck(this.chkRays, 'showVanishingRays');
    bindCheck(this.chkVerticals, 'showVerticals');
    bindCheck(this.chkGrid, 'showGroundGrid');
    bindCheck(this.chkFrame, 'showFrameBox');
    bindCheck(this.chkThirds, 'showRuleOfThirds');
    bindCheck(this.chkVps, 'showVPMarkers');

    const setThirdsOrientation = (orient) => {
      this.cam.thirdsOrientation = orient;
      this.cam.showRuleOfThirds = true;
      this.cam._emitChange('thirdsOrientation');
      this.syncUI();
      this._persist();
    };
    if (this.btnThirdsHoriz) {
      this.btnThirdsHoriz.onclick = () => setThirdsOrientation('horizontal');
    }
    if (this.btnThirdsVert) {
      this.btnThirdsVert.onclick = () => setThirdsOrientation('vertical');
    }

    if (this.btnInvertMode) {
      this.btnInvertMode.onclick = () => {
        this.cam.colorMode = this.cam.colorMode === 'invert' ? 'custom' : 'invert';
        this.cam._emitChange('color');
        this.syncUI();
        this._persist();
      };
    }

    if (this.inputCustomColor) {
      this.inputCustomColor.addEventListener('input', () => {
        this.cam.customColor = this.inputCustomColor.value || '#2563eb';
        this.cam.colorMode = 'custom';
        this.cam._emitChange('color');
        this.syncUI();
      });
      this.inputCustomColor.addEventListener('change', () => this._persist());
    }

    if (this.selectDensity) {
      this.selectDensity.addEventListener('change', () => {
        this.cam.rayDensity = this.selectDensity.value;
        this.cam._emitChange('density');
        this.syncUI();
        this._persist();
      });
    }

    if (this.selectSensor) {
      this.selectSensor.addEventListener('change', () => {
        this.cam.sensorFormat = this.selectSensor.value;
        this.cam._emitChange('optics');
        this.syncUI();
        this._persist();
      });
    }

    if (this.selectShutter) {
      this.selectShutter.addEventListener('change', () => {
        this.cam.shutterDenom = Number(this.selectShutter.value);
        this.cam._emitChange('optics');
        this.syncUI();
        this._persist();
      });
    }

    if (this.selectIso) {
      this.selectIso.addEventListener('change', () => {
        this.cam.iso = Number(this.selectIso.value);
        this.cam._emitChange('optics');
        this.syncUI();
        this._persist();
      });
    }

    const isTextEntryTarget = (el) => {
      if (!el) return false;
      return (
        el.tagName === 'TEXTAREA' ||
        el.tagName === 'SELECT' ||
        el.isContentEditable ||
        (el.tagName === 'INPUT' && !['range', 'checkbox', 'radio', 'button', 'color', 'file'].includes(el.type))
      );
    };

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.isOpen) {
        this.closeModal();
        return;
      }
      if (this.isOpen && (e.code === 'Space' || e.key === ' ') && !isTextEntryTarget(document.activeElement)) {
        e.preventDefault();
        this._spaceDown = true;
        this.previewCanvas?.classList.add('is-panning-horizon');
      }
    });

    window.addEventListener('keyup', (e) => {
      if (e.code === 'Space' || e.key === ' ') {
        this._spaceDown = false;
        this.previewCanvas?.classList.remove('is-panning-horizon');
      }
    });

    window.addEventListener('blur', () => {
      this._spaceDown = false;
      this.previewCanvas?.classList.remove('is-panning-horizon');
    });
  }

  openModal() {
    if (!this.modal) return;
    this.isOpen = true;
    this.modal.classList.remove('hidden');
    this.syncUI();
  }

  closeModal() {
    if (!this.modal) return;
    this.isOpen = false;
    this._spaceDown = false;
    this.previewCanvas?.classList.remove('is-panning-horizon');
    this.modal.classList.add('hidden');
  }

  _persist() {
    const pid = this.app?.currentProjectId;
    if (this.app?.storage && pid) {
      this.app.storage.saveSetting('cameraPerspective', this.cam.serialize(), pid).catch(() => {});
    }
  }

  syncUI() {
    const c = this.cam;
    const isStatic = Boolean(this.app?.engine?.isStatic);

    // 1. Reference persistent CAMERA row
    if (this.refSlot) {
      this.refSlot.classList.toggle('is-on', c.enabled);
    }
    if (this.btnRefToggle) {
      this.btnRefToggle.classList.toggle('gi-on', c.enabled);
      this.btnRefToggle.textContent = c.enabled ? 'ON' : 'OFF';
      this.btnRefToggle.setAttribute('aria-pressed', String(c.enabled));
    }

    // 2. Settings panel camera section
    if (this.settingsToggle) {
      this.settingsToggle.checked = c.enabled;
    }
    if (this.settingsSummary) {
      const preset = c.getPresetById(c.presetId);
      this.settingsSummary.textContent = `${Math.round(c.focalLengthMm)}MM · ${preset?.label || 'CUSTOM'} · ${c.enabled ? 'ON' : 'OFF'}`;
    }

    // 3. Modal overlay toggle button
    if (this.btnModalToggle) {
      this.btnModalToggle.textContent = c.enabled ? 'OVERLAY: ON' : 'OVERLAY: OFF';
      this.btnModalToggle.style.background = c.enabled ? '#facc15' : '#ffffff';
      this.btnModalToggle.style.color = '#000000';
      this.btnModalToggle.style.borderColor = c.enabled ? '#facc15' : '#ffffff';
    }

    // 4. Static vs Infinite origin controls visibility
    if (this.infiniteAnchorBox && this.staticAnchorNote) {
      if (isStatic) {
        this.infiniteAnchorBox.classList.add('hidden');
        this.staticAnchorNote.classList.remove('hidden');
      } else {
        this.infiniteAnchorBox.classList.remove('hidden');
        this.staticAnchorNote.classList.add('hidden');
        if (this.inputAnchorX && document.activeElement !== this.inputAnchorX) this.inputAnchorX.value = String(c.anchorX);
        if (this.inputAnchorY && document.activeElement !== this.inputAnchorY) this.inputAnchorY.value = String(c.anchorY);
        if (this.inputInfiniteScale && document.activeElement !== this.inputInfiniteScale) this.inputInfiniteScale.value = String(c.infiniteScalePx);
      }
    }

    // 5. Preset buttons highlight
    if (this.presetGrid) {
      this.presetGrid.querySelectorAll('.cam-preset-btn').forEach((btn) => {
        btn.classList.toggle('active', btn.dataset.presetId === c.presetId);
      });
    }

    // 6. Sliders & value badges
    const setSl = (el, valEl, v, txt) => {
      if (el) el.value = String(v);
      if (valEl) valEl.textContent = txt;
    };
    setSl(this.slFocal, document.getElementById('cam-val-focal'), Math.round(c.focalLengthMm), `${Math.round(c.focalLengthMm)}mm`);
    setSl(this.slCurvature, document.getElementById('cam-val-curvature'), Math.round(c.curvature * 100), `${Math.round(c.curvature * 100)}%`);
    setSl(this.slYaw, document.getElementById('cam-val-yaw'), Math.round(c.yawDeg), `${Math.round(c.yawDeg)}°`);
    setSl(this.slPitch, document.getElementById('cam-val-pitch'), Math.round(c.pitchDeg), `${Math.round(c.pitchDeg)}°`);
    setSl(this.slHorizonOffset, document.getElementById('cam-val-horizon-offset'), Math.round((c.horizonOffset || 0) * 100), `${Math.round((c.horizonOffset || 0) * 100)}%`);
    setSl(this.slRoll, document.getElementById('cam-val-roll'), Math.round(c.rollDeg), `${Math.round(c.rollDeg)}°`);
    setSl(this.slHeight, document.getElementById('cam-val-height'), c.cameraHeightUnits, `${c.cameraHeightUnits.toFixed(2)}m`);
    setSl(this.slOpacity, document.getElementById('cam-val-opacity'), Math.round(c.opacity * 100), `${Math.round(c.opacity * 100)}%`);
    setSl(this.slWidth, document.getElementById('cam-val-width'), c.lineWidth, `${c.lineWidth.toFixed(1)}px`);
    setSl(this.slAperture, document.getElementById('cam-val-aperture'), c.aperture, `f/${c.aperture.toFixed(1)}`);
    setSl(this.slFocus, document.getElementById('cam-val-focus'), c.focusDistanceM, `${c.focusDistanceM.toFixed(1)}m`);

    // 7. Checkboxes & Selects
    if (this.chkHorizon) this.chkHorizon.checked = c.showHorizon;
    if (this.chkRays) this.chkRays.checked = c.showVanishingRays;
    if (this.chkVerticals) this.chkVerticals.checked = c.showVerticals;
    if (this.chkGrid) this.chkGrid.checked = c.showGroundGrid;
    if (this.chkFrame) this.chkFrame.checked = c.showFrameBox;
    if (this.chkThirds) this.chkThirds.checked = c.showRuleOfThirds;
    if (this.chkVps) this.chkVps.checked = c.showVPMarkers;
    if (this.infiniteThirdsRow) {
      this.infiniteThirdsRow.classList.toggle('hidden', isStatic);
      this.infiniteThirdsRow.classList.toggle('is-dimmed', !c.showRuleOfThirds && !c.showFrameBox);
    }
    if (this.btnThirdsHoriz && this.btnThirdsVert) {
      const isVert = c.thirdsOrientation === 'vertical';
      this.btnThirdsHoriz.classList.toggle('active', !isVert);
      this.btnThirdsVert.classList.toggle('active', isVert);
    }

    if (this.btnInvertMode) {
      const isInv = c.colorMode === 'invert';
      this.btnInvertMode.classList.toggle('active-tool', isInv);
      this.btnInvertMode.textContent = isInv ? 'INVERT (AUTO)' : 'INVERT: OFF';
    }
    if (this.inputCustomColor) this.inputCustomColor.value = c.customColor;
    if (this.selectDensity) this.selectDensity.value = c.rayDensity;
    if (this.selectSensor) this.selectSensor.value = c.sensorFormat;
    if (this.selectShutter) this.selectShutter.value = String(c.shutterDenom);
    if (this.selectIso) this.selectIso.value = String(c.iso);

    // 8. Live Preview Canvas + Optical Readouts
    if (this.isOpen) {
      c.renderSceneEditorPreview(this.previewCanvas, this.app?.engine);
      const diag = c.computeOpticalReadout();
      this.opticsSceneRenderer?.(c);

      const dofBadge = document.getElementById('cam-diag-dof-badge');
      const dofText = document.getElementById('cam-diag-dof-text');
      if (dofBadge) dofBadge.textContent = `f/${c.aperture.toFixed(1)} · ${c.focusDistanceM.toFixed(1)}M`;
      if (dofText) dofText.textContent = diag.blurNote;

      const evBadge = document.getElementById('cam-diag-ev-badge');
      const evFill = document.getElementById('cam-diag-ev-fill');
      const lightText = document.getElementById('cam-diag-light-text');
      if (evBadge) evBadge.textContent = `EV ${diag.evCamera.toFixed(1)} · ${diag.lightLabel}`;
      if (evFill) {
        // Higher light intake (lower EV) fills bar further right; 0..17 range
        const pct = Math.max(6, Math.min(100, ((17 - diag.evCamera) / 16) * 100));
        evFill.style.width = `${pct.toFixed(0)}%`;
      }
      if (lightText) lightText.textContent = `${diag.lightSummary} ${diag.motionNote}`;

      const fovBadge = document.getElementById('cam-diag-fov-badge');
      const expectText = document.getElementById('cam-diag-expect-text');
      if (fovBadge) fovBadge.textContent = `FOV ${diag.hfovDeg.toFixed(0)}°x${diag.vfovDeg.toFixed(0)}° · ${diag.perspectiveType}`;
      if (expectText) expectText.textContent = diag.lensExpectation;
    }
  }
}
