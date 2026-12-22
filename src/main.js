import { Engine } from './engine.js';
import { SketchStorage } from './storage.js';
import { TOOLS, LAYERS_COUNT, SECTOR_SIZE } from './constants.js';
import { PaletteManager, PaletteStudio } from './paletteManager.js';
import { TipManager } from './tipManager.js';
import { ImgHandler } from './imgHandler.js';
import { hexToRgb, rgbToHex, normalizeHex, rgbToHsv, hsvToRgb, isCanvasEmpty } from './colorUtils.js';
import { setupUI } from './uiManager.js';
import { 
  initProjectSystem, 
  renderProjectList, 
  switchProject, 
  deleteProject, 
  loadProject, 
  saveProject, 
  generateThumbnail, 
  updateStorageStat, 
  performExport,
  closeProjectDetails,
  closeProjectContextMenu
} from './projectManager.js';
import { setupIgnoreSystem } from './ignore.js';
import { TimelapseRecorder } from './recording.js';
import { initFluidPaint, activateFluidPaint, deactivateFluidPaint, syncFluidSettingsFromTip, warmFluidSolverAsync } from './tools/fluidPaint.js';
import { oilSettings, syncOilSettingsFromTip, updateOilSubtoolUI, renderOilBristlePreview, reloadOilBrush, warmOilSolverAsync } from './tools/oilPaint.js';
import { initAirPaint, activateAirPaint, deactivateAirPaint, syncAirSettingsFromTip, warmAirSolverAsync } from './tools/airPaint.js';
import { initSumiPaint, activateSumiPaint, deactivateSumiPaint, syncSumiSettingsFromTip, syncSumiTip, warmSumiSolverAsync, updateSumiSubtoolUI, stopSumiSimulation, flushSumiToChunks, sumiSettings } from './tools/sumiPaint.js';
import { DRY_PRESETS, drySettings, getDefaultDryToolConfigs, syncDrySettingsFromTip, syncDryTip, applyDryMediaPreset, updateDryMediaUI, warmDryBrushSolverAsync, activateDryPaint, deactivateDryPaint } from './tools/dryBrush.js';
import { ensureSmudgeBuffers, warmSmudgeSolverAsync } from './tools/smudge.js';
import { warmLiquifySolverAsync } from './tools/liquify.js';
import { warmEraserSolverAsync } from './tools/eraser.js';
import { warmMainBrushSolverAsync } from './tools/mainBrushGpu.js';
import { warmWireframeSolverAsync } from './tools/wireframe.js';
import { acquireBackupCanvas, releaseBackupCanvas } from './engine/backupPool.js';
import { wasmCore } from './wasm/wasmBridge.js';
import { PerfMonitor } from './perfMonitor.js';
import { runPhantomToolsPrewarm, runSingleToolPrewarm } from './tools/prewarm.js';
import { LayerColorController } from './colorCorrection.js';
import { LayerVersionManager } from './layerVersions.js';
import { StencilManager } from './stencils.js';
import { initSelectionPanel, activateSelectionPanel, deactivateSelectionPanel, cloneSelectionPath } from './tools/selection.js';
import { GiEngine } from './giEngine.js';
import { CameraPerspectiveEngine } from './cameraPerspective.js';
import { CameraEditorController } from './cameraEditorUi.js';
import { LazyMouseUi } from './lazyMouseUi.js';
import { TipScriptEngine } from './tipScriptEngine.js';
import { TipBranchesController } from './tipBranchesUi.js';
import { KeybindsManager } from './keybinds.js';
import { KeybindsModalController } from './keybindsUi.js';

// Optional standalone tool hook: auto-hide & skip if oil_exploration folder is absent.
const _oilLabBtn = document.getElementById('btn-oil-lab');
const _oilLabMod = import.meta.glob('./tools/oil_exploration/launcher.js', { eager: true })['./tools/oil_exploration/launcher.js'];
if (_oilLabMod) {
  _oilLabBtn?.classList.remove('hidden');
} else {
  _oilLabBtn?.remove();
}

const FLUID_SUBTOOLS = ['fluid', 'oil', 'spatula', 'blender', 'scraper'];
const DRY_SUBTOOLS = ['charcoal', 'graphite', 'wax', 'smudge', 'eraser'];
const SUMI_SUBTOOLS = ['draw', 'water', 'blow', 'dry', 'eraser'];
const HEAVY_PREWARM_TOOLS = [TOOLS.FLUID, TOOLS.AIR, TOOLS.SUMI, TOOLS.DRY];
const LIGHT_PREWARM_TOOLS = [TOOLS.BRUSH, TOOLS.WIREFRAME, TOOLS.SMUDGE, TOOLS.ERASER, TOOLS.LIQUIFY];

class App {
  constructor() {
    this.engine = new Engine(document.getElementById('canvas-container'));
    this.engine.app = this;
    this.perfMonitor = new PerfMonitor(this);
    this.engine.perfMonitor = this.perfMonitor;
    this.keybinds = new KeybindsManager();
    this.keybindsUI = new KeybindsModalController(this, this.keybinds);
    setupIgnoreSystem(this.engine);
    this.engine.onColorPicked = (color) => {
        this.setColor(color, { detachedFromAnchor: true });
    };
    this.engine.onStatus = (text) => this._status(text);
    this.engine.onDrawEnd = () => {
        this.layerVersions?.markLayerDirty?.(this.engine?.activeLayer);
        if (this.layerDrawerOpen) this._updateLayerDrawerInfo?.();
        if (this.autosaveEnabled) this._triggerAutoSave();
    };
    this.engine.onReferenceImagesChange = () => {
        this._updateRefImageList();
        if (this.layerDrawerOpen) this._updateLayerDrawerInfo?.();
        if (this.autosaveEnabled) this._triggerAutoSave();
    };
    this.engine.onRefSelectionChanged = (index) => {
        this._updateRefImageList();
    };
    this.engine.onPaletteExtracted = (colors) => {
        // Pick 2 bright, 2 mid, 2 dark from the 12 extracted values
        // Extraction is sorted by lum: [0..3] Light, [4..7] Mid, [8..11] Dark
        const indices = [0, 1, 5, 6, 10, 11];
        indices.forEach((extractedIdx, paletteIdx) => {
            if (colors[extractedIdx]) {
                this.palette.setBaseColor(paletteIdx, colors[extractedIdx], { skipGroup: true, skipSave: true });
            }
        });
        if (this.palette.config.groupLock) {
            this.palette.captureGroupBaseline();
        }
        this.palette.saveConfig();
        this._renderPalette();
        if (colors.length > 0) {
            const eff0 = this.palette.getEffectiveHex(colors[0]);
            this.setColor(eff0, { baseHex: colors[0], detachedFromAnchor: false });
        }
        this._status('PALETTE UPDATED (6 SELECTED)');
        this._updateRefImageList();
        this.palette?.saveProjectPalette?.(this.currentProjectId);
        this.paletteStudio?.renderStudioDynamicSections();
    };
    this.currentProjectId = 'default';
    this._domCache = new Map();
    this._dirtyTools = new Set();
    this._perfPrewarmTools = true;
    this._perfLoadingScreen = true;
    this._perfStartupLoadMode = 'fast';
    this._perfFlushOnSave = true;
    this._perfFlushOnToolChange = false;
    try {
      if (localStorage.getItem('perf_loading_screen_hint') === 'false') {
        this._perfLoadingScreen = false;
      }
      if (localStorage.getItem('perf_startup_load_mode_hint') === 'full') {
        this._perfStartupLoadMode = 'full';
      }
    } catch (_) {}
    this.storage = new SketchStorage();
    this.engine.storage = this.storage;
    this.giEngine = new GiEngine();
    this.giEngine.setStorage(this.storage);
    this.palette = new PaletteManager();
    this.palette.setStorage(this.storage, this.currentProjectId);
    this.palette.setGiEngine(this.giEngine);
    this.giEngine.onChange = (meta) => this._onGiChanged(meta);
    this.engine.physicalColorMix = (this.palette.config.canvasMixMode !== 'digital');
    this.paletteStudio = new PaletteStudio(this);
    this.imgHandler = new ImgHandler(this.engine, () => {
        this._updateRefImageList();
        this._triggerAutoSave();
    });
    this.layerColorController = new LayerColorController(this);
    this.layerVersions = new LayerVersionManager(this);
    this.stencilManager = new StencilManager(this, this.engine, this.storage);
    this.engine.stencilManager = this.stencilManager;
    this.cameraPerspective = new CameraPerspectiveEngine();
    this.engine.cameraPerspective = this.cameraPerspective;
    this.cameraEditor = new CameraEditorController(this, this.cameraPerspective);
    this.cameraPerspective.onChange = () => {
        this.engine?.refresh?.();
    };
    this.tipScriptEngine = new TipScriptEngine(this);
    this.tipBranchesUI = new TipBranchesController(this, this.tipScriptEngine);
    this._selectionPanelPinned = false;

    this.activeTool = TOOLS.BRUSH;
    this.lastBrush = TOOLS.BRUSH; // Track for smart switching back to painting
    this.prevTool = TOOLS.BRUSH; 
    this.lastPaintLayer = 2; // Track last paint layer for easy toggling
    
    // Per-brush settings
    this.brushSettings = this._createDefaultBrushSettings();

    this.tipManager = new TipManager(document.getElementById('panel-brush-tips'), (tip, height, oiliness, airbrush, skipStorage = false) => {
        const tool = this.activeTool;
        if (!tool) return;
        
        let bankIdx = this.tipManager ? this.tipManager.activeBankIndex : 0;
        let genIdx = this.tipManager ? this.tipManager.activeGeneratedIndex : -1;
        if (bankIdx < 0 && genIdx < 0) bankIdx = 0;
        const tipId = bankIdx >= 0 ? `main-${bankIdx}` : `gen-${genIdx}`;

        if (this.tipScriptEngine) {
            this.tipScriptEngine.syncWithActiveTip({ canvas: tip });
            if (this.tipScriptEngine.isActive()) {
                tip = this.tipScriptEngine.getLiveTipCanvas(tip);
            }
        }

        const currentSettings = this._getActiveToolConfig(tool);
        if (currentSettings) {
            currentSettings.activeBankIndex = bankIdx;
            currentSettings.activeGeneratedIndex = genIdx;
            
            if (tool === TOOLS.BRUSH || tool === TOOLS.ERASER || tool === TOOLS.SMUDGE || tool === TOOLS.WIREFRAME || tool === TOOLS.FLUID || tool === TOOLS.AIR || tool === TOOLS.SUMI || tool === TOOLS.DRY) {
                if (tip && !tip._tipVersion) tip._tipVersion = 1;
                this.engine.brush.tip = tip;
            }
            
            const tipSettings = this.getCurrentTipSettings();
            if (tipSettings) {
                tipSettings.tip = tip;
                const isMainOrWire = (tool === TOOLS.BRUSH || tool === TOOLS.WIREFRAME);
                
                // Set sizes & opacity & flow
                this.engine.brush.size = tipSettings.size ?? currentSettings.size ?? 40;
                this.engine.brush.opacity = tipSettings.opacity ?? currentSettings.opacity ?? 1.0;
                this.engine.brush.flow = tipSettings.flow ?? currentSettings.flow ?? 1.0;
                this.engine.brush.falloff = tipSettings.falloff ?? currentSettings.falloff ?? 0.50;
                this.engine.brush.liquifyQuality = tipSettings.liquifyQuality ?? currentSettings.liquifyQuality ?? 2;
                this.engine.brush.sumiQuality = tipSettings.sumiQuality ?? currentSettings.sumiQuality ?? 3;
                this.engine.brush.sumiPauseWhilePainting = !!(tipSettings.sumiPauseWhilePainting ?? currentSettings.sumiPauseWhilePainting);
                this.engine.brush.sumiUseHeightmap = !!(tipSettings.sumiUseHeightmap ?? currentSettings.sumiUseHeightmap);
                const rawSumiH = tipSettings.sumiHeightSource || currentSettings.sumiHeightSource;
                this.engine.brush.sumiHeightSource = (rawSumiH === 'layer' || rawSumiH === 'composite') ? rawSumiH : 'surface';
                this.engine.brush.airUseHeightmap = !!(tipSettings.airUseHeightmap ?? currentSettings.airUseHeightmap);
                const rawAirH = tipSettings.airHeightSource || currentSettings.airHeightSource;
                this.engine.brush.airHeightSource = (rawAirH === 'layer' || rawAirH === 'composite') ? rawAirH : 'surface';
                this.engine.brush.airBackrunEnabled = !!(tipSettings.airBackrunEnabled ?? currentSettings.airBackrunEnabled);
                this.engine.brush.airBackrun = tipSettings.airBackrun ?? currentSettings.airBackrun ?? 55;
                this.engine.brush.airGravityDrip = tipSettings.airGravityDrip ?? currentSettings.airGravityDrip ?? 0;
                this.engine.brush.airWaterTension = tipSettings.airWaterTension ?? currentSettings.airWaterTension ?? 55;
                
                // Sensitivity
                this.engine.brush.speedSize = tipSettings.speedSize ?? currentSettings.speedSize ?? 0;
                this.engine.brush.speedOpacity = tipSettings.speedOpacity ?? currentSettings.speedOpacity ?? 0;
                this.engine.brush.speedValue = tipSettings.speedValue ?? currentSettings.speedValue ?? 0;
                this.engine.brush.speedHue = tipSettings.speedHue ?? currentSettings.speedHue ?? 0;
                this.engine.brush.speedHeight = tipSettings.speedHeight ?? currentSettings.speedHeight ?? 0;
                this.engine.brush.speedWater = tipSettings.speedWater ?? currentSettings.speedWater ?? (tool === TOOLS.SUMI ? -45 : 0);
                this.engine.brush.speedGrip = tipSettings.speedGrip ?? currentSettings.speedGrip ?? 0;
                this.engine.brush.speedMax = tipSettings.speedMax ?? currentSettings.speedMax ?? 5.0;
                
                // Impasto & Airbrush
                this.engine.brush.paintHeight = (tool === TOOLS.BRUSH) ? (tipSettings.paintHeight ?? currentSettings.paintHeight ?? 0) : 0;
                this.engine.brush.oiliness = (tool === TOOLS.BRUSH) ? (tipSettings.oiliness ?? currentSettings.oiliness ?? 0.5) : 0;
                this.engine.brush.airbrush = (tool === TOOLS.BRUSH || tool === TOOLS.SMUDGE || tool === TOOLS.ERASER) ? (tipSettings.airbrush ?? currentSettings.airbrush ?? 0) : 0;
                
                // Spacing, Pressure, Jitter
                this.engine.brush.spacing = tipSettings.spacing ?? currentSettings.spacing ?? 0.05;
                this.engine.brush.pressureEnabled = tipSettings.pressureEnabled ?? currentSettings.pressureEnabled ?? true;
                this.engine.brush.pressureInfluence = tipSettings.pressureInfluence ?? currentSettings.pressureInfluence ?? 1.0;
                const activeFluidModeTip = (tool === TOOLS.FLUID) ? this._getFluidSubtoolMode() : null;
                const defOpacInfTip = (tool === TOOLS.SMUDGE || tool === TOOLS.WIREFRAME || tool === TOOLS.SUMI || (tool === TOOLS.FLUID && activeFluidModeTip === 'fluid')) ? 0.0 : 1.0;
                this.engine.brush.pressureOpacityInfluence = tipSettings.pressureOpacityInfluence ?? currentSettings.pressureOpacityInfluence ?? defOpacInfTip;
                this.engine.brush.pressureSizeInfluence = tipSettings.pressureSizeInfluence ?? currentSettings.pressureSizeInfluence ?? 1.0;
                this.engine.brush.jitterSize = (tipSettings.jitterSize ?? currentSettings.jitterSize ?? 0) / 100;
                this.engine.brush.jitterAngle = ((tipSettings.jitterAngle ?? currentSettings.jitterAngle ?? 0) * Math.PI) / 180;
                this.engine.brush.jitterPos = (tipSettings.jitterPos ?? currentSettings.jitterPos ?? 0) / 100;
                this.engine.brush.jitterHue = (tipSettings.jitterHue ?? currentSettings.jitterHue ?? 0) / 100;
                
                // Smudge
                this.engine.brush.smudgeFlowBoost = tipSettings.smudgeFlowBoost ?? currentSettings.smudgeFlowBoost ?? 1.0;
                this.engine.brush.smudgePickup = tipSettings.smudgePickup ?? currentSettings.smudgePickup ?? 2.0;
                this.engine.brush.smudgeAlpha = tipSettings.smudgeAlpha ?? currentSettings.smudgeAlpha ?? true;
                
                // Sharpen
                this.engine.brush.brushSharpen = (isMainOrWire || tool === TOOLS.ERASER) ? (tipSettings.brushSharpen ?? currentSettings.brushSharpen ?? 0.0) : 0.0;
                
                // Wireframe
                this.engine.brush.wireDensity = tipSettings.wireDensity ?? currentSettings.wireDensity ?? 30;
                this.engine.brush.wireRange = tipSettings.wireRange ?? currentSettings.wireRange ?? 4.0;
                this.engine.brush.wireMinDist = tipSettings.wireMinDist ?? currentSettings.wireMinDist ?? 0.5;

                // Fluid & Oil Paint (preserve user-selected subtool mode; every subtool has its own isolated config & tip)
                if (tool === TOOLS.FLUID) {
                    const activeMode = this._getFluidSubtoolMode();
                    tipSettings.fluidMode = activeMode;
                    syncFluidSettingsFromTip(tipSettings);
                    syncOilSettingsFromTip(tipSettings);
                    updateOilSubtoolUI(activeMode, this.engine);
                }

                // Air Watercolor
                if (tool === TOOLS.AIR) {
                    syncAirSettingsFromTip(tipSettings);
                }

                // Sumi-e Ink & Bristles (each subtool keeps its own isolated config & tip)
                if (tool === TOOLS.SUMI) {
                    const activeSumiMode = this._getSumiSubtoolMode();
                    tipSettings.sumiMode = activeSumiMode;
                    syncSumiSettingsFromTip(tipSettings, this.engine);
                    syncSumiTip(this.engine);
                    updateSumiSubtoolUI(activeSumiMode);
                }

                // Dry Media (Charcoal / Graphite / Wax / Dry Smudge / Dry Eraser - isolated per subtool)
                if (tool === TOOLS.DRY) {
                    const activeDryKey = this._getDrySubtoolKey();
                    tipSettings.drySubtoolKey = activeDryKey;
                    tipSettings.drySubTool = (activeDryKey === 'smudge' || activeDryKey === 'eraser') ? activeDryKey : 'draw';
                    if (activeDryKey !== 'smudge' && activeDryKey !== 'eraser') {
                        tipSettings.dryPreset = activeDryKey;
                    }
                    syncDrySettingsFromTip(tipSettings, true);
                    syncDryTip(this.engine);
                    updateDryMediaUI(this);
                }
            }
        }

        if (this.engine && !this.engine._isLoadingProject && !this._isSwitchingProject && !this._isPrewarming) {
            this._warmTipCachesForActiveBrush();
            this.scheduleTipWarmup(0, tool);
        }

        if (this.engine) {
            this.engine._updateBrushCursor();
        }
        this._updateBrushSettingsUI(tool);
        if (!skipStorage) {
            this._dirtyTools.add(tool);
            this._saveBrushSettings();
        }
    }, this.storage, {
        onGeneratedSlotRegenerated: (genIdx, withAutomation, genTip, shouldSave) => {
            const genKey = `gen-${genIdx}`;
            if (this.brushSettings) {
                let clearedAny = false;
                Object.entries(this.brushSettings).forEach(([toolKey, cfg]) => {
                    if (!cfg || typeof cfg !== 'object') return;
                    if (cfg.tips && cfg.tips[genKey]) {
                        delete cfg.tips[genKey];
                        clearedAny = true;
                        this._dirtyTools?.add(toolKey);
                    }
                    ['fluidSubtools', 'drySubtools', 'sumiSubtools'].forEach((subMapKey) => {
                        const subMap = cfg[subMapKey];
                        if (!subMap || typeof subMap !== 'object') return;
                        Object.values(subMap).forEach((subCfg) => {
                            if (subCfg?.tips && subCfg.tips[genKey]) {
                                delete subCfg.tips[genKey];
                                clearedAny = true;
                                this._dirtyTools?.add(toolKey);
                            }
                        });
                    });
                });
                if (clearedAny && shouldSave && !this._isSwitchingProject && !this.engine?._isLoadingProject) {
                    this._saveBrushSettings();
                }
            }
            if (this.tipScriptEngine) {
                this.tipScriptEngine.setupProceduralAutomationForGeneratedTip(
                    genIdx,
                    withAutomation,
                    this.tipManager?.tips,
                    genTip?.canvas,
                    shouldSave
                );
            }
        }
    });

    this._lastCanvasActivityTime = 0;
    this._brushSettingsDirty = false;
    this._saveBrushSettingsIdleId = null;
    this._warmedTools = new Set();
    this._unloadedHeavyTools = new Set();
    this._fastLoadSelected = (this._perfStartupLoadMode !== 'full');
    this._loadingHeartbeatRaf = 0;
    this._loadingHeartbeatStart = 0;
    this._loadingHeartbeatLastTenths = -1;
    this._heavyCompileInFlight = null;
    this._toolWarmGen = 0;
    this._lazyWarmInFlight = false;
    this._lazyWarmupTimer = null;
    this._lazyWarmupIdleId = null;
    this._tipCacheWarmupTimer = null;
    this._lastHoverWakeTime = 0;
    this._lastInkOrDryTool = TOOLS.SUMI;
    this.tipManager.shouldDeferSave = () => this._shouldDeferSettingsSave();

    this.hsv = { h: 0, s: 70, v: 70 };
    
    this.autosaveDelay = 4000;
    this.autosaveEnabled = true;
    this.saveMode = 'background';
    
    this.projects = [];
    this._projectSlotStates = new Map();
    this._switchProjectGeneration = 0;
    this._isSwitchingProject = false;
    this._activeSwitchTargetId = null;
    this._slotReadyTimer = null;
    this._projectLoadedCompletely = true;
    this._queuedSwitchId = null;
    this._queuedSwitchOptions = null;
    this._isSavingProject = false;
    this._activeSavePromise = null;
    this._isPrewarming = false;
    this._allToolsPrewarmed = false;

    this.windowPositions = {};

    this._initToggles();
    this._initCategories();
    this.init();

    window.addEventListener('resize', () => {
        if (typeof this.clampPanelsToView === 'function') {
            this.clampPanelsToView();
        }
        this._updateLayerDrawerDirection?.();
    });

    this.recorder = new TimelapseRecorder(this);
    this.recorder.initEventListeners();
    this.lazyMouseUi = new LazyMouseUi(this);
    if (this.engine?.lazyMouse) {
        this.engine.lazyMouse.onChange = () => this.lazyMouseUi?.syncUI();
    }

    this._lastInternalCopyAt = 0;
    window.addEventListener('copy', (e) => {
        const active = document.activeElement;
        if (active && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA' || active.tagName === 'SELECT' || active.isContentEditable)) {
            return;
        }
        if (Date.now() - (this._lastInternalCopyAt || 0) < 500 && e.clipboardData) {
            e.clipboardData.setData('text/plain', `concept_brute_selection:${this._lastInternalCopyAt}`);
            e.preventDefault();
        }
    });

    window.addEventListener('paste', (e) => {
        const active = document.activeElement;
        if (active && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA' || active.tagName === 'SELECT' || active.isContentEditable)) {
            if (!active.closest('.hidden') && active.offsetParent !== null) return;
        }
        if (!this.engine) return;

        let imageBlob = null;
        const items = e.clipboardData?.items;
        if (items && items.length > 0) {
            for (let i = 0; i < items.length; i++) {
                const it = items[i];
                if (it && it.type && it.type.startsWith('image/')) {
                    imageBlob = it.getAsFile();
                    if (imageBlob) break;
                }
            }
        }
        if (!imageBlob && e.clipboardData?.files && e.clipboardData.files.length > 0) {
            for (let i = 0; i < e.clipboardData.files.length; i++) {
                const f = e.clipboardData.files[i];
                if (f && f.type && f.type.startsWith('image/')) {
                    imageBlob = f;
                    break;
                }
            }
        }

        if (imageBlob) {
            e.preventDefault();
            const reader = new FileReader();
            reader.onload = (ev) => {
                const img = new Image();
                img.onload = () => {
                    if (this.engine.layerSettings && this.engine.layerSettings[0] && !this.engine.layerSettings[0].visible) {
                        this.engine.setLayerVisibility(0, true);
                        this._renderLayerStack?.();
                    }
                    const name = imageBlob.name && imageBlob.name !== 'image.png'
                        ? imageBlob.name
                        : `Pasted Ref ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}`;
                    this.engine.addReferenceImage(img, name);
                    this._updateRefImageList();
                    this.setLayer(0);
                    this._triggerAutoSave();
                    this._status('PASTED IMAGE TO IMG REF');
                };
                img.src = ev.target.result;
            };
            reader.readAsDataURL(imageBlob);
            return;
        }

        // Fall back to internal canvas selection paste
        e.preventDefault();
        this.engine.paste();
    });

    // Global UI focus cleanup ONLY after interaction completes (never mid-drag on pointerdown)
    document.addEventListener('pointerup', (e) => {
        const ctrl = (e.target instanceof Element) ? e.target.closest('button, [role="button"], input[type="range"], input[type="checkbox"]') : null;
        if (ctrl) {
            setTimeout(() => {
                if (document.activeElement === ctrl && document.activeElement instanceof HTMLElement) {
                    document.activeElement.blur();
                }
            }, 0);
        }
    }, true);
  }

  _el(id) {
    if (!id) return null;
    let node = this._domCache?.get(id);
    if (node && node.isConnected) return node;
    node = document.getElementById(id);
    if (node && this._domCache) this._domCache.set(id, node);
    return node;
  }

  _createDefaultFluidSubtoolConfig(mode = 'fluid') {
    const valid = FLUID_SUBTOOLS.includes(mode) ? mode : 'fluid';
    return {
        fluidMode: valid,
        activeBankIndex: 0,
        activeGeneratedIndex: -1,
        tips: {},
        tip: null,
        size: 50,
        opacity: 1.0,
        flow: 1.0,
        speedSize: 15,
        speedOpacity: 10,
        speedValue: -20,
        speedHue: -50,
        speedHeight: 0,
        speedWater: 0,
        speedMax: 5.0,
        spacing: 0.05,
        pressureEnabled: true,
        pressureInfluence: 1.0,
        pressureOpacityInfluence: valid === 'fluid' ? 0.0 : 1.0,
        pressureSizeInfluence: 1.0,
        jitterSize: 0,
        jitterAngle: 0,
        jitterPos: 0,
        jitterHue: 0,
        brushSharpen: 0.0,
        fluidity: 80,
        bristles: 10,
        fluidFlow: 100,
        fluidVortex: 8,
        fluidTurb: 8,
        fluidRetention: 80,
        fluidPickup: 80,
        fluidDepth: 30,
        fluidHeightShield: 65,
        fluidGloss: 100,
        fluidShading: true,
        fluidFollowStroke: false,
        fluidTipAngle: 0,
        fluidBristleContrast: 65,
        fluidBleed: 50,
        fluidTipHardness: 50,
        fluidPressureFlow: 35,
        fluidPressureHeight: 0,
        oilClumps: valid === 'blender' ? 24 : 22,
        oilClumpSize: 100,
        oilLoadSpan: 750,
        oilAutoReload: true,
        oilSpatulaHold: 0,
        oilSpatulaPush: 10,
        oilSpatulaSpread: 0,
        oilDeplete: true,
        oilImpasto: valid === 'blender' ? 0 : 75,
        oilViscosity: valid === 'blender' ? 65 : 70,
        oilPickup: valid === 'blender' ? 75 : 55,
        oilPressureCrush: valid === 'spatula' ? 85 : (valid === 'blender' ? 60 : 65),
        oilGloss: valid === 'scraper' ? 0 : (valid === 'blender' ? 45 : 85),
        oilFurrowDepth: valid === 'blender' ? 55 : 42,
        oilHairContrast: valid === 'blender' ? 55 : 48,
        oilTipHardness: valid === 'blender' ? 55 : 75,
        oilTipAngle: 0,
        oilFollowStroke: false,
        oilStackHeight: true
    };
  }

  _createDefaultFluidSubtools() {
    const out = {};
    for (let i = 0; i < FLUID_SUBTOOLS.length; i++) {
        const m = FLUID_SUBTOOLS[i];
        out[m] = this._createDefaultFluidSubtoolConfig(m);
    }
    return out;
  }

  _getFluidSubtoolMode() {
    const fs = this.brushSettings?.[TOOLS.FLUID];
    const m = fs?.fluidMode;
    return FLUID_SUBTOOLS.includes(m) ? m : 'fluid';
  }

  _getFluidSubtoolConfig(mode = null) {
    const fs = this.brushSettings?.[TOOLS.FLUID];
    if (!fs) return null;
    const valid = FLUID_SUBTOOLS.includes(mode) ? mode : this._getFluidSubtoolMode();
    if (!fs.fluidSubtools || typeof fs.fluidSubtools !== 'object') {
        fs.fluidSubtools = this._createDefaultFluidSubtools();
    }
    if (!fs.fluidSubtools[valid] || typeof fs.fluidSubtools[valid] !== 'object') {
        fs.fluidSubtools[valid] = this._createDefaultFluidSubtoolConfig(valid);
    }
    return fs.fluidSubtools[valid];
  }

  _migrateFluidSubtools(fluidRoot, forceSeedFluidFromRoot = false) {
    if (!fluidRoot || typeof fluidRoot !== 'object') return;
    const hadSubtools = !!(fluidRoot.fluidSubtools && typeof fluidRoot.fluidSubtools === 'object');
    if (!hadSubtools) {
        fluidRoot.fluidSubtools = this._createDefaultFluidSubtools();
        const sharedBaseKeys = [
            'size', 'opacity', 'flow', 'speedSize', 'speedOpacity', 'speedValue',
            'speedHue', 'speedHeight', 'speedWater', 'speedMax', 'spacing',
            'pressureEnabled', 'pressureInfluence', 'pressureOpacityInfluence',
            'pressureSizeInfluence', 'jitterSize', 'jitterAngle', 'jitterPos', 'jitterHue',
            'brushSharpen'
        ];
        const copyCommon = (src, dst) => {
            if (!src || !dst) return;
            sharedBaseKeys.forEach((k) => {
                if (src[k] !== undefined) dst[k] = src[k];
            });
            if (src.activeBankIndex !== undefined) dst.activeBankIndex = src.activeBankIndex;
            if (src.activeGeneratedIndex !== undefined) dst.activeGeneratedIndex = src.activeGeneratedIndex;
        };
        const mapLegacyToMode = (src, dst, mode) => {
            if (!src || !dst) return;
            copyCommon(src, dst);
            dst.fluidMode = mode;
            if (mode === 'fluid') {
                ['fluidity', 'bristles', 'fluidFlow', 'fluidVortex', 'fluidTurb', 'fluidRetention',
                 'fluidPickup', 'fluidDepth', 'fluidHeightShield', 'fluidGloss', 'fluidShading',
                 'fluidFollowStroke', 'fluidTipAngle', 'fluidBristleContrast', 'fluidBleed',
                 'fluidTipHardness', 'fluidPressureFlow', 'fluidPressureHeight'].forEach((k) => {
                    if (src[k] !== undefined) dst[k] = src[k];
                });
            } else if (mode === 'blender') {
                if (src.blenderImpasto !== undefined) dst.oilImpasto = src.blenderImpasto;
                if (src.blenderViscosity !== undefined) dst.oilViscosity = src.blenderViscosity;
                if (src.blenderPickup !== undefined) dst.oilPickup = src.blenderPickup;
                if (src.blenderClumps !== undefined) dst.oilClumps = src.blenderClumps;
                if (src.blenderClumpSize !== undefined) dst.oilClumpSize = src.blenderClumpSize;
                if (src.blenderPressureCrush !== undefined) dst.oilPressureCrush = src.blenderPressureCrush;
                if (src.blenderGloss !== undefined) dst.oilGloss = src.blenderGloss;
                if (src.blenderFurrowDepth !== undefined) dst.oilFurrowDepth = src.blenderFurrowDepth;
                if (src.blenderHairContrast !== undefined) dst.oilHairContrast = src.blenderHairContrast;
                if (src.blenderTipHardness !== undefined) dst.oilTipHardness = src.blenderTipHardness;
                if (src.blenderTipAngle !== undefined) dst.oilTipAngle = src.blenderTipAngle;
                if (src.blenderHeightShield !== undefined) dst.fluidHeightShield = src.blenderHeightShield;
                if (src.blenderFollowStroke !== undefined) dst.oilFollowStroke = src.blenderFollowStroke;
                if (src.blenderStackHeight !== undefined) dst.oilStackHeight = src.blenderStackHeight;
                if (src.blenderShading !== undefined) dst.fluidShading = src.blenderShading;
            } else {
                ['oilClumps', 'oilClumpSize', 'oilLoadSpan', 'oilAutoReload', 'oilDeplete',
                 'oilImpasto', 'oilViscosity', 'oilPickup', 'oilGloss', 'oilFurrowDepth',
                 'oilHairContrast', 'oilTipHardness', 'oilTipAngle', 'oilFollowStroke',
                 'oilStackHeight', 'fluidShading', 'fluidHeightShield'].forEach((k) => {
                    if (src[k] !== undefined) dst[k] = src[k];
                });
                if (mode === 'spatula') {
                    dst.oilPressureCrush = src.oilKnifePressureCrush ?? 85;
                } else {
                    if (src.oilPressureCrush !== undefined) dst.oilPressureCrush = src.oilPressureCrush;
                    if (mode === 'scraper') dst.oilGloss = 0;
                }
            }
        };
        FLUID_SUBTOOLS.forEach((m) => {
            const sub = fluidRoot.fluidSubtools[m];
            mapLegacyToMode(fluidRoot, sub, m);
            if (fluidRoot.tips && typeof fluidRoot.tips === 'object') {
                Object.keys(fluidRoot.tips).forEach((tid) => {
                    const legacyTip = fluidRoot.tips[tid];
                    if (!legacyTip || typeof legacyTip !== 'object') return;
                    const clonedTip = { ...sub };
                    mapLegacyToMode(legacyTip, clonedTip, m);
                    sub.tips[tid] = clonedTip;
                });
            }
        });
    } else {
        FLUID_SUBTOOLS.forEach((m) => {
            const defSub = this._createDefaultFluidSubtoolConfig(m);
            const existingSub = fluidRoot.fluidSubtools[m];
            if (!existingSub || typeof existingSub !== 'object') {
                fluidRoot.fluidSubtools[m] = defSub;
            } else {
                const mergedSub = { ...defSub, ...existingSub, fluidMode: m };
                if (!mergedSub.tips || typeof mergedSub.tips !== 'object') mergedSub.tips = {};
                Object.keys(mergedSub.tips).forEach((tid) => {
                    const tp = mergedSub.tips[tid];
                    if (!tp || typeof tp !== 'object') return;
                    Object.keys(defSub).forEach((k) => {
                        if (k === 'tips' || k === 'tip' || k === 'activeBankIndex' || k === 'activeGeneratedIndex' || k.startsWith('_')) return;
                        if (tp[k] === undefined && mergedSub[k] !== undefined) tp[k] = mergedSub[k];
                    });
                    tp.fluidMode = m;
                });
                fluidRoot.fluidSubtools[m] = mergedSub;
            }
        });
    }
    if (forceSeedFluidFromRoot && fluidRoot.fluidSubtools.fluid) {
        const dst = fluidRoot.fluidSubtools.fluid;
        ['fluidity', 'bristles', 'fluidFlow', 'fluidVortex', 'fluidTurb', 'fluidRetention',
         'fluidPickup', 'fluidDepth', 'fluidGloss', 'fluidShading'].forEach((k) => {
            if (fluidRoot[k] !== undefined) dst[k] = fluidRoot[k];
        });
    }
  }

  _createDefaultDrySubtoolConfig(subKey = 'charcoal') {
    const valid = DRY_SUBTOOLS.includes(subKey) ? subKey : 'charcoal';
    const isNonDraw = (valid === 'smudge' || valid === 'eraser');
    const presetName = isNonDraw ? 'charcoal' : valid;
    const presetCfg = DRY_PRESETS[presetName] || DRY_PRESETS.charcoal;
    const defaultSizeMap = {
        charcoal: 40,
        graphite: 16,
        wax: 32,
        smudge: 64,
        eraser: 48
    };
    const defaultGrainMap = {
        charcoal: 24,
        graphite: 20,
        wax: 24,
        smudge: 28,
        eraser: 24
    };
    return {
        drySubtoolKey: valid,
        drySubTool: isNonDraw ? valid : 'draw',
        dryPreset: presetName,
        activeBankIndex: 0,
        activeGeneratedIndex: -1,
        tips: {},
        tip: null,
        size: defaultSizeMap[valid] ?? 40,
        opacity: 1.0,
        flow: 1.0,
        speedSize: 15,
        speedOpacity: 10,
        speedValue: isNonDraw ? 0 : -20,
        speedHue: isNonDraw ? 0 : -50,
        speedHeight: 0,
        speedWater: 0,
        speedGrip: 0,
        speedMax: 5.0,
        spacing: 0.05,
        pressureEnabled: true,
        pressureInfluence: 1.0,
        pressureOpacityInfluence: 1.0,
        pressureSizeInfluence: 1.0,
        jitterSize: 0,
        jitterAngle: 0,
        jitterPos: 0,
        jitterHue: 0,
        brushSharpen: 0.0,
        sumiBristles: defaultGrainMap[valid] ?? 24,
        sumiFollowStroke: false,
        sumiTipAngle: 0,
        sumiPressureGate: presetCfg.pressureGate ?? 18,
        sumiUseHeightmap: false,
        sumiHeightSource: 'surface',
        dryTuftShape: presetCfg.tuftShape || 'mix',
        dryPigmentLoad: presetCfg.pigmentLoad ?? 82,
        dryWaxiness: presetCfg.waxiness ?? 6,
        dryToothThreshold: presetCfg.toothThreshold ?? 14,
        dryTipWearRate: presetCfg.tipWearRate ?? 44,
        dryDustChipping: presetCfg.dustChipping ?? 64,
        dryKnockAway: presetCfg.knockAway ?? 32,
        drySmudge: presetCfg.drySmudge ?? 38,
        drySmudgeToolAmount: 65,
        dryRandomness: presetCfg.randomness ?? 28,
        dryAutoSharpen: false,
        _dryPressToothCalibratedV1: true
    };
  }

  _createDefaultDrySubtools() {
    const out = {};
    for (let i = 0; i < DRY_SUBTOOLS.length; i++) {
        const k = DRY_SUBTOOLS[i];
        out[k] = this._createDefaultDrySubtoolConfig(k);
    }
    return out;
  }

  _getDrySubtoolKey() {
    const ds = this.brushSettings?.[TOOLS.DRY];
    if (ds?.drySubtoolKey && DRY_SUBTOOLS.includes(ds.drySubtoolKey)) {
        return ds.drySubtoolKey;
    }
    if (ds?.drySubTool === 'smudge') return 'smudge';
    if (ds?.drySubTool === 'eraser') return 'eraser';
    const rawPreset = ds?.dryPreset === 'chalk' ? 'charcoal' : ds?.dryPreset;
    if (rawPreset && ['charcoal', 'graphite', 'wax'].includes(rawPreset)) return rawPreset;
    return 'charcoal';
  }

  _getDrySubtoolConfig(subKey = null) {
    const ds = this.brushSettings?.[TOOLS.DRY];
    if (!ds) return null;
    const valid = DRY_SUBTOOLS.includes(subKey) ? subKey : this._getDrySubtoolKey();
    if (!ds.drySubtools || typeof ds.drySubtools !== 'object') {
        ds.drySubtools = this._createDefaultDrySubtools();
    }
    if (!ds.drySubtools[valid] || typeof ds.drySubtools[valid] !== 'object') {
        ds.drySubtools[valid] = this._createDefaultDrySubtoolConfig(valid);
    }
    return ds.drySubtools[valid];
  }

  _migrateDrySubtools(dryRoot) {
    if (!dryRoot || typeof dryRoot !== 'object') return false;
    let changed = false;
    const activeRawSub = dryRoot.drySubTool === 'smudge'
        ? 'smudge'
        : (dryRoot.drySubTool === 'eraser'
            ? 'eraser'
            : (dryRoot.dryPreset === 'chalk'
                ? 'charcoal'
                : (['charcoal', 'graphite', 'wax'].includes(dryRoot.dryPreset) ? dryRoot.dryPreset : 'charcoal')));
    if (!dryRoot.drySubtoolKey || !DRY_SUBTOOLS.includes(dryRoot.drySubtoolKey)) {
        dryRoot.drySubtoolKey = activeRawSub;
        changed = true;
    }

    const hadSubtools = !!(dryRoot.drySubtools && typeof dryRoot.drySubtools === 'object');
    if (!hadSubtools) {
        dryRoot.drySubtools = this._createDefaultDrySubtools();
        const sharedKeys = [
            'speedSize', 'speedOpacity', 'speedValue', 'speedHue', 'speedGrip', 'speedMax',
            'pressureEnabled', 'pressureInfluence', 'pressureSizeInfluence',
            'sumiFollowStroke', 'sumiTipAngle', 'sumiUseHeightmap', 'sumiHeightSource',
            'dryAutoSharpen', 'activeBankIndex', 'activeGeneratedIndex'
        ];
        DRY_SUBTOOLS.forEach((subKey) => {
            const sub = dryRoot.drySubtools[subKey];
            sharedKeys.forEach((k) => {
                if (dryRoot[k] !== undefined) sub[k] = dryRoot[k];
            });
            if (dryRoot.pressureOpacityInfluence !== undefined && dryRoot.pressureOpacityInfluence > 0.001) {
                sub.pressureOpacityInfluence = dryRoot.pressureOpacityInfluence;
            }
            if (subKey !== 'smudge' && subKey !== 'eraser') {
                const savedPresetCfg = dryRoot.dryToolConfigs?.[subKey];
                if (savedPresetCfg && typeof savedPresetCfg === 'object') {
                    if (savedPresetCfg.tuftShape !== undefined) sub.dryTuftShape = savedPresetCfg.tuftShape;
                    if (savedPresetCfg.pigmentLoad !== undefined) sub.dryPigmentLoad = savedPresetCfg.pigmentLoad;
                    if (savedPresetCfg.waxiness !== undefined) sub.dryWaxiness = savedPresetCfg.waxiness;
                    if (savedPresetCfg.toothThreshold !== undefined) sub.dryToothThreshold = savedPresetCfg.toothThreshold;
                    if (savedPresetCfg.tipWearRate !== undefined) sub.dryTipWearRate = savedPresetCfg.tipWearRate;
                    if (savedPresetCfg.dustChipping !== undefined) sub.dryDustChipping = savedPresetCfg.dustChipping;
                    if (savedPresetCfg.knockAway !== undefined) sub.dryKnockAway = savedPresetCfg.knockAway;
                    if (savedPresetCfg.drySmudge !== undefined) sub.drySmudge = savedPresetCfg.drySmudge;
                    if (savedPresetCfg.randomness !== undefined) sub.dryRandomness = savedPresetCfg.randomness;
                    if (savedPresetCfg.pressureGate !== undefined) sub.sumiPressureGate = savedPresetCfg.pressureGate;
                }
            } else if (subKey === 'smudge' && dryRoot.drySmudgeToolAmount !== undefined) {
                sub.drySmudgeToolAmount = dryRoot.drySmudgeToolAmount;
            }
            if (subKey === activeRawSub) {
                if (dryRoot.size !== undefined) sub.size = dryRoot.size;
                if (dryRoot.sumiBristles !== undefined) sub.sumiBristles = dryRoot.sumiBristles;
                if (dryRoot.dryRandomness !== undefined) sub.dryRandomness = dryRoot.dryRandomness;
                if (dryRoot.sumiPressureGate !== undefined) sub.sumiPressureGate = dryRoot.sumiPressureGate;
            }
            if (dryRoot.tips && typeof dryRoot.tips === 'object') {
                Object.keys(dryRoot.tips).forEach((tid) => {
                    const legacyTip = dryRoot.tips[tid];
                    if (!legacyTip || typeof legacyTip !== 'object') return;
                    const clonedTip = { ...sub, ...legacyTip };
                    delete clonedTip.tips;
                    delete clonedTip.drySubtools;
                    delete clonedTip.dryToolConfigs;
                    if (clonedTip.pressureOpacityInfluence === 0 || clonedTip.pressureOpacityInfluence === undefined) {
                        clonedTip.pressureOpacityInfluence = sub.pressureOpacityInfluence;
                    }
                    clonedTip.drySubtoolKey = subKey;
                    clonedTip.drySubTool = (subKey === 'smudge' || subKey === 'eraser') ? subKey : 'draw';
                    if (subKey !== 'smudge' && subKey !== 'eraser') {
                        clonedTip.dryPreset = subKey;
                    }
                    if (subKey !== activeRawSub) {
                        clonedTip.size = sub.size;
                        clonedTip.sumiBristles = sub.sumiBristles;
                    }
                    clonedTip._dryPressToothCalibratedV1 = true;
                    sub.tips[tid] = clonedTip;
                });
            }
        });
        changed = true;
    } else {
        DRY_SUBTOOLS.forEach((subKey) => {
            const defSub = this._createDefaultDrySubtoolConfig(subKey);
            const existingSub = dryRoot.drySubtools[subKey];
            if (!existingSub || typeof existingSub !== 'object') {
                dryRoot.drySubtools[subKey] = defSub;
                changed = true;
            } else {
                const mergedSub = {
                    ...defSub,
                    ...existingSub,
                    drySubtoolKey: subKey,
                    drySubTool: (subKey === 'smudge' || subKey === 'eraser') ? subKey : 'draw',
                    dryPreset: (subKey === 'smudge' || subKey === 'eraser') ? (existingSub.dryPreset || 'charcoal') : subKey
                };
                if (!mergedSub._dryPressToothCalibratedV1) {
                    if (mergedSub.pressureOpacityInfluence === 0) {
                        mergedSub.pressureOpacityInfluence = 1.0;
                    }
                    mergedSub._dryPressToothCalibratedV1 = true;
                    changed = true;
                }
                if (!mergedSub.tips || typeof mergedSub.tips !== 'object') mergedSub.tips = {};
                Object.keys(mergedSub.tips).forEach((tid) => {
                    const tp = mergedSub.tips[tid];
                    if (!tp || typeof tp !== 'object') return;
                    if (!tp._dryPressToothCalibratedV1) {
                        if (tp.pressureOpacityInfluence === 0) {
                            tp.pressureOpacityInfluence = 1.0;
                        }
                        tp._dryPressToothCalibratedV1 = true;
                        changed = true;
                    }
                    Object.keys(defSub).forEach((k) => {
                        if (k === 'tips' || k === 'tip' || k === 'activeBankIndex' || k === 'activeGeneratedIndex' || k.startsWith('_')) return;
                        if (tp[k] === undefined && mergedSub[k] !== undefined) tp[k] = mergedSub[k];
                    });
                    tp.drySubtoolKey = subKey;
                    tp.drySubTool = mergedSub.drySubTool;
                    tp.dryPreset = mergedSub.dryPreset;
                });
                dryRoot.drySubtools[subKey] = mergedSub;
            }
        });
    }
    return changed;
  }

  _createDefaultSumiSubtoolConfig(mode = 'draw') {
    const valid = SUMI_SUBTOOLS.includes(mode) ? mode : 'draw';
    const isEraser = valid === 'eraser';
    return {
        sumiMode: valid,
        activeBankIndex: 0,
        activeGeneratedIndex: -1,
        tips: {},
        tip: null,
        size: 40,
        opacity: 1.0,
        flow: 1.0,
        speedSize: 15,
        speedOpacity: 10,
        speedValue: isEraser ? 0 : -20,
        speedHue: isEraser ? 0 : -50,
        speedHeight: 0,
        speedWater: -45,
        speedGrip: 0,
        speedMax: 5.0,
        spacing: 0.05,
        pressureEnabled: true,
        pressureInfluence: 1.0,
        pressureOpacityInfluence: 0.0,
        pressureSizeInfluence: 1.0,
        jitterSize: 0,
        jitterAngle: 0,
        jitterPos: 0,
        jitterHue: 0,
        brushSharpen: 0.0,
        sumiInk: 78,
        sumiInkAffection: 35,
        sumiWater: 65,
        sumiWaterWash: 75,
        sumiEraserInk: 85,
        sumiEraserWater: 25,
        sumiEraserMaxWater: 100,
        sumiEraserSpan: 550,
        sumiEraserBristles: 28,
        sumiEraserSplit: 48,
        sumiBleed: 50,
        sumiBleedWater: 50,
        sumiBleedEraser: 50,
        sumiBristles: 28,
        sumiStiffness: 60,
        sumiSplit: 48,
        sumiSpan: 550,
        sumiGlue: 42,
        sumiWarmth: 0,
        sumiColorMode: 'rgb',
        sumiEvaporation: 28,
        sumiCapillarity: 62,
        sumiBackrun: 68,
        sumiTurbulence: 15,
        sumiSootSnag: 55,
        sumiDeplete: true,
        sumiSplitEnabled: true,
        sumiTilt: true,
        sumiAutoReDip: true,
        sumiFollowStroke: false,
        sumiTipAngle: 0,
        sumiPressureFlow: 35,
        sumiPressureGate: 20,
        sumiMaxWater: 100,
        sumiUseHeightmap: false,
        sumiHeightSource: 'surface',
        sumiQuality: 3,
        sumiPauseWhilePainting: false
    };
  }

  _createDefaultSumiSubtools() {
    const out = {};
    for (let i = 0; i < SUMI_SUBTOOLS.length; i++) {
        const m = SUMI_SUBTOOLS[i];
        out[m] = this._createDefaultSumiSubtoolConfig(m);
    }
    return out;
  }

  _getSumiSubtoolMode() {
    const ss = this.brushSettings?.[TOOLS.SUMI];
    const m = ss?.sumiMode;
    return SUMI_SUBTOOLS.includes(m) ? m : 'draw';
  }

  _getSumiSubtoolConfig(mode = null) {
    const ss = this.brushSettings?.[TOOLS.SUMI];
    if (!ss) return null;
    const valid = SUMI_SUBTOOLS.includes(mode) ? mode : this._getSumiSubtoolMode();
    if (!ss.sumiSubtools || typeof ss.sumiSubtools !== 'object') {
        ss.sumiSubtools = this._createDefaultSumiSubtools();
    }
    if (!ss.sumiSubtools[valid] || typeof ss.sumiSubtools[valid] !== 'object') {
        ss.sumiSubtools[valid] = this._createDefaultSumiSubtoolConfig(valid);
    }
    return ss.sumiSubtools[valid];
  }

  _migrateSumiSubtools(sumiRoot) {
    if (!sumiRoot || typeof sumiRoot !== 'object') return false;
    let changed = false;
    const sumiKeys = [
        'size', 'speedSize', 'speedOpacity', 'speedValue', 'speedHue', 'speedWater', 'speedMax',
        'pressureEnabled', 'pressureInfluence', 'pressureOpacityInfluence', 'pressureSizeInfluence',
        'sumiInk', 'sumiInkAffection', 'sumiWater', 'sumiWaterWash', 'sumiEraserInk', 'sumiEraserWater',
        'sumiEraserMaxWater', 'sumiEraserSpan', 'sumiEraserBristles', 'sumiEraserSplit',
        'sumiBleed', 'sumiBleedWater', 'sumiBleedEraser', 'sumiBristles', 'sumiStiffness',
        'sumiSplit', 'sumiSpan', 'sumiGlue', 'sumiWarmth', 'sumiColorMode', 'sumiEvaporation', 'sumiCapillarity',
        'sumiBackrun', 'sumiTurbulence', 'sumiSootSnag', 'sumiDeplete', 'sumiSplitEnabled',
        'sumiTilt', 'sumiAutoReDip', 'sumiFollowStroke', 'sumiTipAngle', 'sumiPressureFlow',
        'sumiPressureGate', 'sumiMaxWater', 'sumiUseHeightmap', 'sumiHeightSource',
        'sumiQuality', 'sumiPauseWhilePainting', 'activeBankIndex', 'activeGeneratedIndex'
    ];
    const syncEraserFields = (obj) => {
        if (!obj || typeof obj !== 'object') return;
        if (obj.sumiEraserBristles !== undefined) obj.sumiBristles = obj.sumiEraserBristles;
        if (obj.sumiEraserSpan !== undefined) obj.sumiSpan = obj.sumiEraserSpan;
        if (obj.sumiEraserSplit !== undefined) obj.sumiSplit = obj.sumiEraserSplit;
        if (obj.sumiEraserMaxWater !== undefined) obj.sumiMaxWater = obj.sumiEraserMaxWater;
    };

    if (!sumiRoot.sumiSubtools || typeof sumiRoot.sumiSubtools !== 'object') {
        sumiRoot.sumiSubtools = this._createDefaultSumiSubtools();
        SUMI_SUBTOOLS.forEach((m) => {
            const sub = sumiRoot.sumiSubtools[m];
            sumiKeys.forEach((k) => {
                if (sumiRoot[k] !== undefined) sub[k] = sumiRoot[k];
            });
            sub.sumiMode = m;
            if (m === 'eraser') syncEraserFields(sub);
            if (sumiRoot.tips && typeof sumiRoot.tips === 'object') {
                Object.keys(sumiRoot.tips).forEach((tid) => {
                    const legacyTip = sumiRoot.tips[tid];
                    if (!legacyTip || typeof legacyTip !== 'object') return;
                    const clonedTip = { ...sub, ...legacyTip, sumiMode: m };
                    delete clonedTip.tips;
                    delete clonedTip.sumiSubtools;
                    if (m === 'eraser') syncEraserFields(clonedTip);
                    sub.tips[tid] = clonedTip;
                });
            }
        });
        changed = true;
    } else {
        SUMI_SUBTOOLS.forEach((m) => {
            const defSub = this._createDefaultSumiSubtoolConfig(m);
            const existingSub = sumiRoot.sumiSubtools[m];
            if (!existingSub || typeof existingSub !== 'object') {
                sumiRoot.sumiSubtools[m] = defSub;
                changed = true;
            } else {
                const mergedSub = { ...defSub, ...existingSub, sumiMode: m };
                if (!mergedSub.tips || typeof mergedSub.tips !== 'object') mergedSub.tips = {};
                Object.keys(mergedSub.tips).forEach((tid) => {
                    const tp = mergedSub.tips[tid];
                    if (!tp || typeof tp !== 'object') return;
                    Object.keys(defSub).forEach((k) => {
                        if (k === 'tips' || k === 'tip' || k === 'activeBankIndex' || k === 'activeGeneratedIndex' || k.startsWith('_')) return;
                        if (tp[k] === undefined && mergedSub[k] !== undefined) tp[k] = mergedSub[k];
                    });
                    tp.sumiMode = m;
                });
                sumiRoot.sumiSubtools[m] = mergedSub;
            }
        });
    }
    return changed;
  }

  _getActiveToolConfig(tool = this.activeTool) {
    if (tool === TOOLS.FLUID) return this._getFluidSubtoolConfig();
    if (tool === TOOLS.DRY) return this._getDrySubtoolConfig();
    if (tool === TOOLS.SUMI) return this._getSumiSubtoolConfig();
    return this.brushSettings?.[tool] || null;
  }

  _createDefaultBrushSettings() {
    const map = {};
    Object.values(TOOLS).forEach(tool => {
        map[tool] = {
            size: 40,
            opacity: 1.0,
            flow: 1.0,
            speedSize: 15,
            speedOpacity: 10,
            speedValue: -20,
            speedHue: -50,
            speedHeight: 0,
            speedWater: 0,
            speedGrip: 0,
            speedMax: 5.0,
            paintHeight: 0,
            oiliness: 0.5,
            airbrush: 0.0,
            smudgeFlowBoost: 1.0,
            smudgePickup: 2.0,
            smudgeAlpha: true,
            brushSharpen: 0.0,
            wireDensity: 30,
            wireRange: 4.0,
            wireMinDist: 0.5,
            airWetness: 100,
            airStreamFlow: 100,
            airBloom: 50,
            airEdge: 30,
            airGranulation: 30,
            airBackrunEnabled: false,
            airBackrun: 55,
            airGravityDrip: 0,
            airWaterTension: 55,
            airTipPour: 100,
            airFollowStroke: false,
            airTipAngle: 0,
            airTipHardness: 55,
            airPressureFlow: 35,
            airUseHeightmap: false,
            airHeightSource: 'surface',
            fluidHeightShield: 65,
            sumiMode: 'draw',
            sumiInk: 78,
            sumiInkAffection: 35,
            sumiWater: 65,
            sumiWaterWash: 75,
            sumiEraserInk: 85,
            sumiEraserWater: 25,
            sumiEraserMaxWater: 100,
            sumiEraserSpan: 550,
            sumiEraserBristles: 28,
            sumiEraserSplit: 48,
            sumiBleed: 50,
            sumiBleedWater: 50,
            sumiBleedEraser: 50,
            sumiBristles: 28,
            sumiStiffness: 60,
            sumiSplit: 48,
            sumiSpan: 550,
            sumiGlue: 42,
            sumiWarmth: 0,
            sumiColorMode: 'rgb',
            sumiEvaporation: 28,
            sumiCapillarity: 62,
            sumiBackrun: 68,
            sumiTurbulence: 15,
            sumiSootSnag: 55,
            sumiDeplete: true,
            sumiSplitEnabled: true,
            sumiTilt: true,
            sumiAutoReDip: true,
            sumiFollowStroke: false,
            sumiTipAngle: 0,
            sumiPressureFlow: 35,
            sumiPressureGate: 20,
            sumiMaxWater: 100,
            sumiUseHeightmap: false,
            sumiHeightSource: 'surface',
            sumiQuality: 3,
            sumiPauseWhilePainting: false,
            tip: null,
            tips: {},
            spacing: 0.05,
            pressureEnabled: true,
            pressureInfluence: 1.0,
            pressureOpacityInfluence: 1.0,
            pressureSizeInfluence: 1.0,
            jitterSize: 0,
            jitterAngle: 0,
            jitterPos: 0,
            jitterHue: 0,
            _defaultsCalibratedV3: true,
            _defaultsCalibratedV4: true,
            _defaultsCalibratedV5: true
        };
    });
    map[TOOLS.ERASER].opacity = 1.0;
    map[TOOLS.SMUDGE].opacity = 1.0;
    map[TOOLS.SMUDGE].flow = 1.0;
    map[TOOLS.SMUDGE].pressureOpacityInfluence = 0.0;
    map[TOOLS.WIREFRAME].size = 20;
    map[TOOLS.WIREFRAME].pressureOpacityInfluence = 0.0;
    map[TOOLS.LIQUIFY].size = 85;
    map[TOOLS.LIQUIFY].flow = 0.40;
    map[TOOLS.LIQUIFY].falloff = 0.50;
    map[TOOLS.LIQUIFY].liquifyQuality = 2;
    map[TOOLS.LIQUIFY].speedSize = 0;
    map[TOOLS.LIQUIFY].pressureSizeInfluence = 0.0;

    map[TOOLS.FLUID].size = 50;
    map[TOOLS.FLUID].opacity = 1.0;
    map[TOOLS.FLUID].flow = 1.0;
    map[TOOLS.FLUID].pressureOpacityInfluence = 0.0;
    map[TOOLS.FLUID].fluidMode = 'fluid';
    map[TOOLS.FLUID]._fluidClassicPressOpacV1 = true;
    map[TOOLS.FLUID].fluidSubtools = this._createDefaultFluidSubtools();

    map[TOOLS.AIR].size = 70;
    map[TOOLS.AIR].opacity = 0.55;
    map[TOOLS.AIR].flow = 0.70;
    map[TOOLS.AIR].speedWater = 0;
    map[TOOLS.AIR].airWetness = 100;
    map[TOOLS.AIR].airStreamFlow = 100;
    map[TOOLS.AIR].airBloom = 50;
    map[TOOLS.AIR].airEdge = 30;
    map[TOOLS.AIR].airGranulation = 30;
    map[TOOLS.AIR].airBackrunEnabled = false;
    map[TOOLS.AIR].airBackrun = 55;
    map[TOOLS.AIR].airGravityDrip = 0;
    map[TOOLS.AIR].airWaterTension = 55;
    map[TOOLS.AIR].airTipPour = 100;
    map[TOOLS.AIR].airFollowStroke = false;
    map[TOOLS.AIR].airTipAngle = 0;
    map[TOOLS.AIR].airTipHardness = 55;
    map[TOOLS.AIR].airPressureFlow = 35;
    map[TOOLS.AIR].airUseHeightmap = false;
    map[TOOLS.AIR].airHeightSource = 'surface';

    map[TOOLS.SUMI].size = 40;
    map[TOOLS.SUMI].opacity = 1.0;
    map[TOOLS.SUMI].flow = 1.0;
    map[TOOLS.SUMI].pressureOpacityInfluence = 0.0;
    map[TOOLS.SUMI].speedWater = -45;
    map[TOOLS.SUMI].sumiMode = 'draw';
    map[TOOLS.SUMI].sumiInk = 78;
    map[TOOLS.SUMI].sumiInkAffection = 35;
    map[TOOLS.SUMI].sumiWater = 65;
    map[TOOLS.SUMI].sumiWaterWash = 75;
    map[TOOLS.SUMI].sumiEraserInk = 85;
    map[TOOLS.SUMI].sumiEraserWater = 25;
    map[TOOLS.SUMI].sumiEraserMaxWater = 100;
    map[TOOLS.SUMI].sumiEraserSpan = 550;
    map[TOOLS.SUMI].sumiEraserBristles = 28;
    map[TOOLS.SUMI].sumiEraserSplit = 48;
    map[TOOLS.SUMI].sumiBleed = 50;
    map[TOOLS.SUMI].sumiBleedWater = 50;
    map[TOOLS.SUMI].sumiBleedEraser = 50;
    map[TOOLS.SUMI].sumiBristles = 28;
    map[TOOLS.SUMI].sumiStiffness = 60;
    map[TOOLS.SUMI].sumiSplit = 48;
    map[TOOLS.SUMI].sumiSpan = 550;
    map[TOOLS.SUMI].sumiGlue = 42;
    map[TOOLS.SUMI].sumiWarmth = 0;
    map[TOOLS.SUMI].sumiColorMode = 'rgb';
    map[TOOLS.SUMI].sumiEvaporation = 28;
    map[TOOLS.SUMI].sumiCapillarity = 62;
    map[TOOLS.SUMI].sumiBackrun = 68;
    map[TOOLS.SUMI].sumiTurbulence = 15;
    map[TOOLS.SUMI].sumiSootSnag = 55;
    map[TOOLS.SUMI].sumiDeplete = true;
    map[TOOLS.SUMI].sumiSplitEnabled = true;
    map[TOOLS.SUMI].sumiTilt = true;
    map[TOOLS.SUMI].sumiAutoReDip = true;
    map[TOOLS.SUMI].sumiFollowStroke = false;
    map[TOOLS.SUMI].sumiTipAngle = 0;
    map[TOOLS.SUMI].sumiPressureFlow = 35;
    map[TOOLS.SUMI].sumiPressureGate = 20;
    map[TOOLS.SUMI].sumiMaxWater = 100;
    map[TOOLS.SUMI].sumiUseHeightmap = false;
    map[TOOLS.SUMI].sumiHeightSource = 'surface';
    map[TOOLS.SUMI].sumiQuality = 3;
    map[TOOLS.SUMI].sumiPauseWhilePainting = false;
    map[TOOLS.SUMI].sumiSubtools = this._createDefaultSumiSubtools();

    map[TOOLS.DRY].size = 40;
    map[TOOLS.DRY].opacity = 1.0;
    map[TOOLS.DRY].flow = 1.0;
    map[TOOLS.DRY].pressureOpacityInfluence = 1.0;
    map[TOOLS.DRY].speedWater = 0;
    map[TOOLS.DRY].speedGrip = 0;
    map[TOOLS.DRY].sumiBristles = 24;
    map[TOOLS.DRY].sumiFollowStroke = false;
    map[TOOLS.DRY].sumiTipAngle = 0;
    map[TOOLS.DRY].sumiPressureGate = 18;
    map[TOOLS.DRY].sumiUseHeightmap = false;
    map[TOOLS.DRY].sumiHeightSource = 'surface';
    map[TOOLS.DRY].drySubtoolKey = 'charcoal';
    map[TOOLS.DRY].drySubTool = 'draw';
    map[TOOLS.DRY].dryPreset = 'charcoal';
    map[TOOLS.DRY].dryTuftShape = 'mix';
    map[TOOLS.DRY].dryPigmentLoad = 82;
    map[TOOLS.DRY].dryWaxiness = 6;
    map[TOOLS.DRY].dryToothThreshold = 14;
    map[TOOLS.DRY].dryTipWearRate = 44;
    map[TOOLS.DRY].dryDustChipping = 64;
    map[TOOLS.DRY].dryKnockAway = 32;
    map[TOOLS.DRY].drySmudge = 38;
    map[TOOLS.DRY].drySmudgeToolAmount = 65;
    map[TOOLS.DRY].dryRandomness = 28;
    map[TOOLS.DRY].dryToolConfigs = getDefaultDryToolConfigs();
    map[TOOLS.DRY].dryAutoSharpen = false;
    map[TOOLS.DRY]._dryPressToothCalibratedV1 = true;
    map[TOOLS.DRY].drySubtools = this._createDefaultDrySubtools();
    return map;
  }

  _initCategories() {
    this._categoryEls = Array.from(document.querySelectorAll('.settings-category'));
    this._categoryEls.forEach(cat => {
        const header = cat.querySelector('.category-header');
        if (!header) return;
        header.onclick = () => {
            cat.classList.toggle('category-collapsed');
            this.storage?.saveUiState(`cat_collapsed_${cat.id}`, cat.classList.contains('category-collapsed'));
        };
    });
  }

  _initToggles() {
    this._uiToggles = [
        { btn: 'toggle-tools', target: 'tool-group', key: 'toggle_tools' },
        { btn: 'toggle-sliders', target: 'slider-group', key: 'toggle_sliders' },
        { btn: 'toggle-sensitivity', target: 'sensitivity-group', key: 'toggle_sensitivity' }
    ];

    this._uiToggles.forEach(t => {
        const btn = this._el(t.btn);
        const target = this._el(t.target);
        if (btn && target) {
            if (t.key === 'toggle_sensitivity') {
                target.classList.remove('group-collapsed');
            }
            btn.style.opacity = target.classList.contains('group-collapsed') ? '0.3' : '1';
            btn.onclick = () => {
                target.classList.toggle('group-collapsed');
                const isCollapsed = target.classList.contains('group-collapsed');
                btn.style.opacity = isCollapsed ? '0.3' : '1';
                this.storage?.saveUiState(t.key, isCollapsed ? 'collapsed' : 'open');
            };
        }
    });
  }

  async _restoreUiTogglesAndCategories() {
    const keys = [];
    if (this._categoryEls) {
      for (let i = 0; i < this._categoryEls.length; i++) {
        keys.push(`cat_collapsed_${this._categoryEls[i].id}`);
      }
    }
    if (this._uiToggles) {
      for (let i = 0; i < this._uiToggles.length; i++) {
        keys.push(this._uiToggles[i].key);
      }
    }
    if (keys.length === 0) return;

    const batch = await this.storage.loadUiStateBatch(keys);
    if (this._categoryEls) {
      for (let i = 0; i < this._categoryEls.length; i++) {
        const cat = this._categoryEls[i];
        const k = `cat_collapsed_${cat.id}`;
        let val = batch[k];
        if (val === null || val === undefined) {
          try {
            const legacy = localStorage.getItem(k);
            if (legacy !== null) {
              val = (legacy === 'true');
              this.storage.saveUiState(k, val).catch(() => {});
              localStorage.removeItem(k);
            }
          } catch (_) {}
        }
        if (val === true || val === 'true') {
          cat.classList.add('category-collapsed');
        }
      }
    }
    if (this._uiToggles) {
      for (let i = 0; i < this._uiToggles.length; i++) {
        const t = this._uiToggles[i];
        const btn = this._el(t.btn);
        const target = this._el(t.target);
        if (!btn || !target) continue;
        let saved = batch[t.key];
        if (saved === null || saved === undefined) {
          try {
            const legacy = localStorage.getItem(t.key);
            if (legacy !== null) {
              saved = legacy;
              this.storage.saveUiState(t.key, saved).catch(() => {});
              localStorage.removeItem(t.key);
            }
          } catch (_) {}
        }
        if (saved === 'collapsed') {
          target.classList.add('group-collapsed');
        } else if (saved === 'open') {
          target.classList.remove('group-collapsed');
        }
        btn.style.opacity = target.classList.contains('group-collapsed') ? '0.3' : '1';
      }
    }
  }

  async initProjectSystem() {
    await initProjectSystem(this);
  }

  async _renderProjectList() {
    await renderProjectList(this);
  }

  async switchProject(id, options = {}) {
    await switchProject(this, id, options);
  }

  async deleteProject(id) {
    await deleteProject(this, id);
  }

  async init() {
    console.log('[PERF] --- INITIALIZING APP START ---');
    const t0 = performance.now();
    if (this.engine) {
        this.engine._isLoadingProject = true;
    }

    try {
        // 1. PANELS & UI FIRST (Immediate listener & hotkey wiring)
        this._status('INITIALIZING UI...');
        this._loadingMaxPct = 0;
        this._attachEarlyLoadingStageSketch();
        this._updateLoadingScreenUI({ step: 0, total: 10, tool: 'BOOT', status: 'INITIALIZING UI & HOTKEYS...', pct: 2.0 });
        this._setupUI();
        this._setupHotkeys();

        // 2. STORAGE & COMPARTMENTS SECONDO (Single IndexedDB open, zero artificial sleep)
        this._updateLoadingScreenUI({ step: 0, total: 10, tool: 'STORAGE', status: 'OPENING PROJECT STORAGE & BRUSH TIPS...', pct: 4.5 });
        try {
            await this.storage.init();
            this._updateLoadingScreenUI({ step: 0, total: 10, tool: 'STORAGE', status: 'RESTORING PANELS & PREFERENCES...', pct: 6.5 });
            await Promise.all([
                this._loadWindowPositions(),
                this._restoreUiTogglesAndCategories()
            ]);
            this._restoreWindowPositions();

            this._updateLoadingScreenUI({ step: 0, total: 10, tool: 'PROJECT', status: 'INITIALIZING PROJECT & PALETTE...', pct: 8.5 });
            await this.initProjectSystem();
            this.palette.setProjectId(this.currentProjectId);
            await Promise.all([
                this.palette.hydrateFromStorage(this.currentProjectId),
                this.giEngine.hydrateFromStorage()
            ]);
        } catch (e) {
            console.error("Storage init failed", e);
            this._status('STORAGE ERROR');
        }

        await this.tipManager.ready;
        if (this.tipScriptEngine) {
            await this.tipScriptEngine.loadFromStorage();
        }
        this._updateLoadingScreenUI({ step: 0, total: 10, tool: 'TIPS', status: 'LOADING BRUSH TIPS & SETTINGS...', pct: 10.5 });

        // 3. LOAD NON-CANVAS SETTINGS (Fast per-tool & UI compartment restoration)
        await this.loadProjectSettings();
        if (!this._perfLoadingScreen) {
            this._dismissLoadingScreen(true);
        } else {
            this._updateLoadingScreenUI({ step: 0, total: 10, tool: 'LOAD', status: 'RESTORING PROJECT CHUNKS & LAYERS...', pct: 12.5 });
        }

        // 4. HEAVY ASSETS LAST (Image references and large canvas chunk matrices)
        await this.load();
        if (this._perfLoadingScreen) {
            this._updateLoadingScreenUI({ step: 0, total: 10, tool: 'READY', status: 'STARTING WEBGL2 SHADER PREWARM...', pct: 14.5 });
        }

        // Final viewport and layer sync
        this.engine.refresh();

        // Query and restore the saved recording state for the active project
        if (this.recorder && typeof this.recorder.onProjectSwitched === "function") {
            try {
                await this.recorder.onProjectSwitched();
            } catch(err) {
                console.error("Failed to restore initial recording state:", err);
            }
        }
    } finally {
        if (this.engine) {
            this.engine._isLoadingProject = false;
            this.engine._resetInteractionState({ cancelActive: false });
            this.engine.refresh();
            if (!this._isPrewarming && !this._perfLoadingScreen) {
                this._warmTipCachesForActiveBrush();
                this.scheduleTipWarmup(0, this.activeTool);
            }
            if (this.engine.gpuRenderer) {
                this.engine.gpuRenderer.requestRender();
            }
            try {
                if (typeof window.focus === 'function') window.focus();
                if ((!document.activeElement || document.activeElement === document.body) && typeof this.engine.container?.focus === 'function') {
                    this.engine.container.focus({ preventScroll: true });
                }
            } catch (_) {}
        }
    }

    this._status('READY');
    console.log(`[PERF] --- TOTAL INITIALIZATION TIME: ${(performance.now() - t0).toFixed(2)}ms ---`);

    // Event hooks
    this.engine.onDrawStart = () => {
        this._lastCanvasActivityTime = performance.now();
        this._clearSaveTimer();
    };
    this.engine.onDrawMove = null;
    this.engine.onDrawEnd = () => {
        this._lastCanvasActivityTime = performance.now();
        this.layerVersions?.markLayerDirty?.(this.engine?.activeLayer);
        if (this.layerDrawerOpen) this._updateLayerDrawerInfo?.();
        this._triggerAutoSave();
    };
    if (this.engine.container) {
        const markCanvasActivity = () => {
            this._lastCanvasActivityTime = performance.now();
        };
        const wakeCanvasOnReturn = () => {
            const now = performance.now();
            if ((now - (this._lastHoverWakeTime || 0)) < 1200) return;
            if (!this.engine || this.engine.isDrawing || this.engine.isPanning || this.engine.isZooming || document.hidden) return;
            const idleGap = now - (this._lastCanvasActivityTime || 0);
            if (idleGap < 1500 && !this._tipWarmupPending) return;
            this._lastHoverWakeTime = now;
            requestAnimationFrame(() => {
                if (!this.engine || this.engine.isDrawing || document.hidden) return;
                try {
                    if (this.engine.gpuRenderer) {
                        this.engine.gpuRenderer.requestRender();
                    }
                    this.scheduleTipWarmup(0);
                    if (!this._fastLoadSelected) {
                        this._scheduleLazyHotTools(120);
                    }
                } catch (_) {}
            });
        };
        this.engine.container.addEventListener('pointerdown', markCanvasActivity, { passive: true, capture: true });
        this.engine.container.addEventListener('pointerup', markCanvasActivity, { passive: true, capture: true });
        this.engine.container.addEventListener('pointerenter', wakeCanvasOnReturn, { passive: true });
        window.addEventListener('focus', wakeCanvasOnReturn, { passive: true });
    }
    const flushDirtySettings = () => {
        if (this._brushSettingsDirty || (this._dirtyTools && this._dirtyTools.size > 0)) {
            this._saveBrushSettings(true);
        }
        if (this.paletteStudio?._flushDeferredSave) this.paletteStudio._flushDeferredSave();
        if (this.tipManager?.flushPendingSave) this.tipManager.flushPendingSave();
        if (this.engine?._viewportDirty && this.engine?.saveViewport) this.engine.saveViewport(null, true);
        if (this.storage?.flushPendingWrites) this.storage.flushPendingWrites().catch(() => {});
    };
    window.addEventListener('pagehide', flushDirtySettings);
    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'hidden') flushDirtySettings();
    });
    this.engine.onZoomChange = () => this._updateZoomUI();
    this.engine.onExportSelectionDone = (rect) => this._showExportModal(rect);
    this.engine.onTipCaptured = (canvas) => {
        this.tipManager.setTipFromCanvas(canvas, true);
        this.isCapturingTip = false;
        this.engine.cancelTipCapture?.();
        document.getElementById('btn-tip-capture').classList.remove('active-btn');
        this._status('TIP CAPTURED');
    };

    this.tipManager.onCaptureRequest = () => {
        this.isCapturingTip = !this.isCapturingTip;
        this.engine.isCapturingTip = this.isCapturingTip;
        this.engine._tipCaptureDrag = null;
        document.getElementById('btn-tip-capture').classList.toggle('active-btn', this.isCapturingTip);
        const reticle = document.getElementById('capture-reticle');
        if (reticle) {
            reticle.style.display = 'none';
            reticle.style.width = '0px';
            reticle.style.height = '0px';
        }
        this.engine._updateBrushCursor?.();
        if (this.isCapturingTip) {
            this._status('DRAG MARQUEE TO SNAP BRUSH TIP (SHIFT: NON-UNIFORM)');
        } else {
            this._status('CAPTURE CANCELLED');
        }
    };

    if (this._perfLoadingScreen) {
        this._runLoadingScreenPrewarm();
    } else {
        this._dismissLoadingScreen(true);
        this._scheduleToolWarmup();
    }
  }

  _syncPerfPrewarmLockUI() {
    const prewarmCheck = this._el('settings-perf-prewarm-tools');
    const prewarmRow = this._el('perf-prewarm-row');
    const loadingCheck = this._el('settings-perf-loading-screen');
    const btnFast = this._el('btn-perf-load-fast');
    const btnAll = this._el('btn-perf-load-all');
    const isFullMode = (this._perfStartupLoadMode === 'full');

    if (this._perfLoadingScreen) {
      this._perfPrewarmTools = true;
      if (prewarmCheck) {
        prewarmCheck.checked = true;
        prewarmCheck.disabled = true;
      }
      if (prewarmRow) prewarmRow.classList.add('settings-row-locked');
    } else {
      if (prewarmCheck) {
        prewarmCheck.disabled = false;
        prewarmCheck.checked = !!this._perfPrewarmTools;
      }
      if (prewarmRow) prewarmRow.classList.remove('settings-row-locked');
    }

    if (loadingCheck) {
      loadingCheck.checked = !!this._perfLoadingScreen;
    }
    if (btnFast) btnFast.classList.toggle('active-btn', !isFullMode);
    if (btnAll) btnAll.classList.toggle('active-btn', isFullMode);
  }

  setStartupLoadMode(mode, { persist = true, triggerPrewarm = false } = {}) {
    const normalized = (mode === 'full') ? 'full' : 'fast';
    this._perfStartupLoadMode = normalized;
    if (persist) {
      this.storage?.saveUiState('perf_startup_load_mode', normalized, true);
      try { localStorage.setItem('perf_startup_load_mode_hint', normalized); } catch (_) {}
    }
    this._syncPerfPrewarmLockUI();
    if (triggerPrewarm && normalized === 'full' && !this._allToolsPrewarmed && !this._isPrewarming) {
      this.prewarmAllTools(true, { mode: 'full', showOverlay: true });
    }
  }

  _updateLoadingScreenUI({ step = 0, total = 10, tool = '', status = '', pct = 0, isDeleteFlash = false } = {}) {
    const stepEl = document.getElementById('loading-step-counter');
    const badgeEl = document.getElementById('loading-tool-badge');
    const statusEl = document.getElementById('loading-status-text');
    const pctEl = document.getElementById('loading-progress-pct');
    const fillEl = document.getElementById('loading-progress-fill');

    if (stepEl) {
      const s = String(Math.max(0, Math.min(total, step))).padStart(2, '0');
      const t = String(total).padStart(2, '0');
      stepEl.innerText = `[${s}/${t}]`;
    }
    if (badgeEl) {
      if (tool) badgeEl.innerText = tool;
      badgeEl.classList.toggle('loading-tool-delete-flash', !!isDeleteFlash);
    }
    if (statusEl && status) {
      statusEl.innerText = status;
    }
    const rawPct = Math.max(0, Math.min(100, Number(pct) || 0));
    const prevPct = Number.isFinite(this._loadingMaxPct) ? this._loadingMaxPct : 0;
    const clampedPct = rawPct >= 100 ? 100 : Math.max(prevPct, rawPct);
    this._loadingMaxPct = clampedPct;
    if (pctEl) pctEl.innerText = `${clampedPct.toFixed(1)}%`;
    if (fillEl) fillEl.style.width = `${clampedPct.toFixed(2)}%`;
  }

  _attachEarlyLoadingStageSketch() {
    if (this._earlyLoadingSketch) return;
    const previewCanvas = document.getElementById('loading-preview-canvas');
    const overlayCanvas = document.getElementById('loading-overlay-canvas');
    const overlay = document.getElementById('loading-screen-overlay');
    if (!previewCanvas || !overlayCanvas || !overlay || overlay.classList.contains('hidden')) return;

    const previewCtx = previewCanvas.getContext('2d', { alpha: true });
    const overlayCtx = overlayCanvas.getContext('2d', { alpha: true });
    const W = previewCanvas.width || 512;
    const H = previewCanvas.height || 256;
    const cursor = { x: W * 0.5, y: H * 0.5, inside: false, down: false, lastX: 0, lastY: 0, hueShift: 0 };
    let hasDrawn = false;

    const toCoords = (ev) => {
      const rect = previewCanvas.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
      return {
        x: Math.max(0, Math.min(W, ((ev.clientX - rect.left) / rect.width) * W)),
        y: Math.max(0, Math.min(H, ((ev.clientY - rect.top) / rect.height) * H))
      };
    };

    const drawOverlayCursor = () => {
      if (!overlayCtx) return;
      overlayCtx.clearRect(0, 0, W, H);
      if (!cursor.inside) return;
      overlayCtx.save();
      overlayCtx.strokeStyle = '#000000';
      overlayCtx.lineWidth = 1.5;
      overlayCtx.strokeRect(cursor.x - 6, cursor.y - 6, 12, 12);
      overlayCtx.beginPath();
      overlayCtx.moveTo(cursor.x - 10, cursor.y);
      overlayCtx.lineTo(cursor.x + 10, cursor.y);
      overlayCtx.moveTo(cursor.x, cursor.y - 10);
      overlayCtx.lineTo(cursor.x, cursor.y + 10);
      overlayCtx.stroke();
      overlayCtx.restore();
    };

    const drawSeg = (x0, y0, x1, y1) => {
      if (!previewCtx) return;
      cursor.hueShift = (cursor.hueShift + 9) % 360;
      previewCtx.save();
      previewCtx.lineCap = 'round';
      previewCtx.lineJoin = 'round';
      previewCtx.lineWidth = 7;
      previewCtx.strokeStyle = `hsl(${cursor.hueShift}, 82%, 45%)`;
      previewCtx.beginPath();
      previewCtx.moveTo(x0, y0);
      previewCtx.lineTo(x1, y1);
      previewCtx.stroke();
      previewCtx.restore();
      hasDrawn = true;
    };

    const onDown = (e) => {
      const p = toCoords(e);
      cursor.inside = true;
      cursor.down = true;
      cursor.x = p.x;
      cursor.y = p.y;
      cursor.lastX = p.x;
      cursor.lastY = p.y;
      try { previewCanvas.setPointerCapture?.(e.pointerId); } catch (_) {}
      drawSeg(p.x, p.y, p.x + 0.5, p.y + 0.5);
      drawOverlayCursor();
    };
    const onMove = (e) => {
      const p = toCoords(e);
      cursor.inside = true;
      cursor.x = p.x;
      cursor.y = p.y;
      if (cursor.down) {
        drawSeg(cursor.lastX, cursor.lastY, p.x, p.y);
        cursor.lastX = p.x;
        cursor.lastY = p.y;
      }
      drawOverlayCursor();
    };
    const onUp = () => { cursor.down = false; };
    const onLeave = () => {
      cursor.inside = false;
      cursor.down = false;
      drawOverlayCursor();
    };

    previewCanvas.addEventListener('pointerdown', onDown);
    previewCanvas.addEventListener('pointermove', onMove);
    previewCanvas.addEventListener('pointerup', onUp);
    previewCanvas.addEventListener('pointercancel', onUp);
    previewCanvas.addEventListener('pointerleave', onLeave);

    this._earlyLoadingSketch = {
      cursor,
      get hasDrawn() { return hasDrawn; },
      detach: () => {
        previewCanvas.removeEventListener('pointerdown', onDown);
        previewCanvas.removeEventListener('pointermove', onMove);
        previewCanvas.removeEventListener('pointerup', onUp);
        previewCanvas.removeEventListener('pointercancel', onUp);
        previewCanvas.removeEventListener('pointerleave', onLeave);
      }
    };
  }

  _detachEarlyLoadingStageSketch() {
    const early = this._earlyLoadingSketch;
    this._earlyLoadingSketch = null;
    if (!early) return null;
    early.detach();
    return {
      hasDrawn: early.hasDrawn,
      cursor: { ...early.cursor }
    };
  }

  _isHeavyTool(tool) {
    return tool === TOOLS.FLUID || tool === TOOLS.AIR || tool === TOOLS.SUMI || tool === TOOLS.DRY;
  }

  _isToolCompiled(tool) {
    const gr = this.engine?.gpuRenderer;
    if (!gr || !gr.supported || gr._contextLost) return true;
    if (tool === TOOLS.FLUID) return !!(gr.fluidSolver?.ready && gr.oilSolver?.ready);
    if (tool === TOOLS.AIR) return !!gr.airSolver?.ready;
    if (tool === TOOLS.SUMI) return !!gr.sumiSolver?.ready;
    if (tool === TOOLS.DRY) return !!gr.dryBrushSolver?.ready;
    return true;
  }

  _syncHeavyToolButtonStates() {
    const map = {
      [TOOLS.FLUID]: 'btn-fluid',
      [TOOLS.AIR]: 'btn-air',
      [TOOLS.SUMI]: 'btn-sumi',
      [TOOLS.DRY]: 'btn-dry'
    };
    for (let i = 0; i < HEAVY_PREWARM_TOOLS.length; i++) {
      const tool = HEAVY_PREWARM_TOOLS[i];
      const btn = this._el(map[tool]);
      if (!btn) continue;
      if (!btn.dataset.baseTitle) {
        btn.dataset.baseTitle = btn.title || '';
      }
      const isUnloaded = !!(this._unloadedHeavyTools?.has(tool) && !this._isToolCompiled(tool));
      btn.classList.toggle('tool-unloaded', isUnloaded);
      btn.title = isUnloaded
        ? `${btn.dataset.baseTitle} [UNLOADED — CLICK TO COMPILE]`
        : btn.dataset.baseTitle;
    }
  }

  _tickLoadingHeartbeat() {
    if (!this._loadingHeartbeatStart) return;
    const sec = Math.max(0, (performance.now() - this._loadingHeartbeatStart) / 1000);
    const tenths = Math.floor(sec * 10);
    if (tenths === this._loadingHeartbeatLastTenths) return;
    this._loadingHeartbeatLastTenths = tenths;
    const timerEl = document.getElementById('loading-live-timer');
    if (timerEl) timerEl.innerText = `${sec.toFixed(1)}s`;
  }

  _startLoadingHeartbeat() {
    this._stopLoadingHeartbeat();
    this._loadingHeartbeatStart = performance.now();
    this._loadingHeartbeatLastTenths = -1;
    const timerEl = document.getElementById('loading-live-timer');
    if (timerEl) timerEl.innerText = '0.0s';
    const fillEl = document.getElementById('loading-progress-fill');
    if (fillEl) fillEl.classList.add('loading-busy');
    const step = () => {
      if (!this._loadingHeartbeatStart) return;
      this._tickLoadingHeartbeat();
      this._loadingHeartbeatRaf = requestAnimationFrame(step);
    };
    this._loadingHeartbeatRaf = requestAnimationFrame(step);
  }

  _stopLoadingHeartbeat() {
    if (this._loadingHeartbeatRaf) {
      cancelAnimationFrame(this._loadingHeartbeatRaf);
      this._loadingHeartbeatRaf = 0;
    }
    this._loadingHeartbeatStart = 0;
    const fillEl = document.getElementById('loading-progress-fill');
    if (fillEl) fillEl.classList.remove('loading-busy');
  }

  _dismissLoadingScreen(immediate = false) {
    this._stopLoadingHeartbeat();
    this._detachEarlyLoadingStageSketch();
    const overlay = document.getElementById('loading-screen-overlay');
    if (!overlay || overlay.classList.contains('hidden')) return;
    if (immediate) {
      overlay.classList.add('hidden');
      overlay.classList.remove('loading-dismissing');
      return;
    }
    overlay.classList.add('loading-dismissing');
    setTimeout(() => {
      overlay.classList.add('hidden');
      overlay.classList.remove('loading-dismissing');
    }, 170);
  }

  async _runLoadingScreenPrewarm() {
    if (this._warmupScheduled) return;
    this._warmupScheduled = true;

    const overlay = document.getElementById('loading-screen-overlay');
    const previewCanvas = document.getElementById('loading-preview-canvas');
    const overlayCanvas = document.getElementById('loading-overlay-canvas');

    if (!overlay || !previewCanvas || !overlayCanvas) {
      this._dismissLoadingScreen(true);
      this._scheduleToolWarmup();
      return;
    }

    overlay.classList.remove('hidden', 'loading-dismissing');
    const earlyHandOff = this._detachEarlyLoadingStageSketch();
    const isFastMode = (this._perfStartupLoadMode !== 'full');
    const totalSteps = isFastMode ? 7 : 10;

    if (isFastMode) {
      this._fastLoadSelected = true;
      for (let i = 0; i < HEAVY_PREWARM_TOOLS.length; i++) {
        const ht = HEAVY_PREWARM_TOOLS[i];
        if (!this._isToolCompiled(ht)) {
          this._unloadedHeavyTools.add(ht);
        }
      }
      this._syncHeavyToolButtonStates();
      if (this._isHeavyTool(this.activeTool) && this._unloadedHeavyTools.has(this.activeTool)) {
        this.setTool(TOOLS.BRUSH, true);
      }
    } else {
      this._fastLoadSelected = false;
      this._unloadedHeavyTools.clear();
      this._syncHeavyToolButtonStates();
    }

    this._updateLoadingScreenUI({
      step: 0,
      total: totalSteps,
      tool: 'BOOT',
      status: isFastMode
        ? 'FAST LOAD // COMPILING CORE BRUSHES & WORKSPACE...'
        : 'FULL LOAD // COMPILING ALL 10 TOOL SOLVERS...',
      pct: 15
    });

    this._startLoadingHeartbeat();
    try {
      if (this.engine && !this.engine.isDrawing && !this._isSwitchingProject) {
        if (this.engine.brush && this.engine.brush.tip) {
          const bSize = Math.round(this.engine.brush.size || 20);
          const cacheSize = this.engine._getCacheSize(bSize);
          this.engine._updateTipCache(cacheSize, this.engine.brush.airbrush || 0, this.engine.brush.color || '#000000');
        }
        const bw = this.engine.isStatic ? Math.min(2560, this.engine.staticWidth || 1024) : (this.engine.chunkSize || 1024);
        const bh = this.engine.isStatic ? Math.min(2560, this.engine.staticHeight || 1024) : (this.engine.chunkSize || 1024);
        const c = acquireBackupCanvas(this.engine, bw, bh, false);
        releaseBackupCanvas(this.engine, c);

        const ok = await this.prewarmAllTools(true, {
          mode: isFastMode ? 'fast' : 'full',
          previewCanvas,
          overlayCanvas,
          initialSketchCanvas: earlyHandOff?.hasDrawn ? previewCanvas : null,
          initialUserCursor: earlyHandOff?.cursor || null,
          onStageTick: () => this._tickLoadingHeartbeat(),
          onStep: (step, total, tool, detail, pctStep) => {
            const fracStep = Number.isFinite(pctStep) ? pctStep : step;
            const pct = 15 + (fracStep / Math.max(1, total)) * 85;
            this._updateLoadingScreenUI({
              step,
              total,
              tool,
              status: detail || `PREWARMING ${tool}...`,
              pct,
              isDeleteFlash: (tool === 'DELETE')
            });
          }
        });

        if (ok) {
          this._updateLoadingScreenUI({
            step: totalSteps,
            total: totalSteps,
            tool: 'READY',
            status: isFastMode
              ? 'TOOLS 1-6 READY // HEAVY TOOLS LOAD ON CLICK'
              : 'ALL SOLVERS & TIPS WARMED // WORKSPACE READY',
            pct: 100,
            isDeleteFlash: false
          });
        }
      }
    } catch (e) {
      console.warn('Startup loading prewarm error:', e);
    } finally {
      this._syncHeavyToolButtonStates();
      this._dismissLoadingScreen(false);
    }
  }

  async _compileAndOpenHeavyTool(tool, onLoaded = null) {
    if (this._heavyCompileInFlight) return this._heavyCompileInFlight;
    if (!this._isHeavyTool(tool)) return false;

    const overlay = document.getElementById('loading-screen-overlay');
    const previewCanvas = document.getElementById('loading-preview-canvas');
    const overlayCanvas = document.getElementById('loading-overlay-canvas');
    const noteEl = document.getElementById('loading-compile-note');
    const labelMap = {
      [TOOLS.FLUID]: 'FLUID / OIL / SPONGE',
      [TOOLS.AIR]: 'WATERCOLOR',
      [TOOLS.SUMI]: 'SUMI-E INK',
      [TOOLS.DRY]: 'DRY MEDIA'
    };
    const toolName = labelMap[tool] || String(tool).toUpperCase();
    const total = (tool === TOOLS.FLUID) ? 4 : 3;

    const run = (async () => {
      if (noteEl) {
        noteEl.innerText = `COMPILING ${toolName} SHADERS STEP-BY-STEP ON DEMAND...`;
      }
      this._loadingMaxPct = 0;
      if (overlay) {
        overlay.classList.remove('hidden', 'loading-dismissing');
      }
      this._updateLoadingScreenUI({
        step: 1,
        total,
        tool: toolName,
        status: `PREPARING ${toolName} SOLVER...`,
        pct: 2.0,
        isDeleteFlash: false
      });
      this._startLoadingHeartbeat();

      try {
        const ok = await runSingleToolPrewarm(this, tool, {
          previewCanvas,
          overlayCanvas,
          onStageTick: () => this._tickLoadingHeartbeat(),
          onProgress: (step, stepTotal, badge, detail, fracStep) => {
            const pct = (Math.max(0, fracStep) / Math.max(1, stepTotal)) * 100;
            this._updateLoadingScreenUI({
              step,
              total: stepTotal,
              tool: badge || toolName,
              status: detail || `COMPILING ${toolName}...`,
              pct,
              isDeleteFlash: false
            });
          }
        });

        if (ok) {
          this._unloadedHeavyTools.delete(tool);
          this._warmedTools?.add(tool);
          this._syncHeavyToolButtonStates();
          if (this._unloadedHeavyTools.size === 0) {
            this._allToolsPrewarmed = true;
            this._fastLoadSelected = false;
          }
          this._updateLoadingScreenUI({
            step: total,
            total,
            tool: 'READY',
            status: `${toolName} READY // OPENING TOOL`,
            pct: 100,
            isDeleteFlash: false
          });
          this._dismissLoadingScreen(false);
          this.setTool(tool, true);
          if (typeof onLoaded === 'function') {
            onLoaded();
          }
          this._syncExclusiveToolSubPanels(this.activeTool);
          return true;
        }
      } catch (e) {
        console.warn('On-demand tool compile error:', e);
      } finally {
        this._dismissLoadingScreen(false);
        this._heavyCompileInFlight = null;
      }
      return false;
    })();

    this._heavyCompileInFlight = run;
    return run;
  }

  _touchBackupPoolSurface() {
    if (!this.engine) return;
    const bw = this.engine.isStatic ? Math.min(2560, this.engine.staticWidth || 1024) : (this.engine.chunkSize || 1024);
    const bh = this.engine.isStatic ? Math.min(2560, this.engine.staticHeight || 1024) : (this.engine.chunkSize || 1024);
    const c = acquireBackupCanvas(this.engine, bw, bh, false);
    const bCtx = c._cached2dCtx || c.getContext('2d');
    if (bCtx) bCtx.clearRect(0, 0, 1, 1);
    releaseBackupCanvas(this.engine, c);
  }

  _warmTipCachesForActiveBrush() {
    if (!this.engine || !this.engine.brush) return;
    const b = this.engine.brush;
    const tool = b.type || this.activeTool;
    if (b.tip && (tool === TOOLS.BRUSH || tool === TOOLS.WIREFRAME || tool === TOOLS.ERASER)) {
      const bSize = Math.round(b.size || 20);
      const cacheSize = this.engine._getCacheSize(bSize);
      const airbrush = b.airbrush || 0;
      const sharpen = b.brushSharpen || 0;
      const tipVer = b.tip._tipVersion || 0;
      const color = b.color || '#000000';
      const cacheKey = `${airbrush}_${cacheSize}_${sharpen}_${tipVer}`;
      if (!this.engine._tipColorCache || this.engine._tipColorCache.key !== cacheKey || this.engine._tipColorCache.color !== color || this.engine._tipColorCache.srcTip !== b.tip) {
        this.engine._updateTipCache(cacheSize, airbrush, color);
      }
      if (((b.paintHeight || 0) > 0.005 || (b.oiliness || 0) > 0.005) && typeof this.engine._ensureReliefCache === 'function') {
        const reliefBlur = Math.max(0.2, ((b.paintHeight || 0) * 0.1 + (b.oiliness || 0) * 0.02)) * 4 * (1 - airbrush * 0.4);
        this.engine._ensureReliefCache(cacheSize, reliefBlur);
      }
    }
  }

  scheduleTipWarmup(delayMs = 70, toolOverride = null) {
    this._tipWarmupPending = true;
    if (this._tipCacheWarmupTimer) {
      clearTimeout(this._tipCacheWarmupTimer);
      this._tipCacheWarmupTimer = null;
    }
    const run = () => {
      this._tipCacheWarmupTimer = null;
      if (!this.engine || this.engine.isDrawing || this._isSwitchingProject || this._isPrewarming || document.hidden) {
        return;
      }
      this._tipWarmupPending = false;
      const t = toolOverride || this.activeTool;
      try {
        this._warmTipCachesForActiveBrush();
        if (t === TOOLS.SUMI) {
          syncSumiTip(this.engine);
          this._warmToolSolverAsync(t);
        } else if (t === TOOLS.DRY) {
          syncDryTip(this.engine);
          this._warmToolSolverAsync(t);
        } else if (t === TOOLS.BRUSH || t === TOOLS.WIREFRAME || t === TOOLS.FLUID || t === TOOLS.AIR || t === TOOLS.SMUDGE || t === TOOLS.ERASER || t === TOOLS.LIQUIFY) {
          this._warmToolSolverAsync(t);
        }
      } catch (_) {}
    };
    if (delayMs <= 0) {
      this._tipCacheWarmupTimer = setTimeout(run, 0);
    } else {
      this._tipCacheWarmupTimer = setTimeout(() => {
        if (typeof window.requestIdleCallback === 'function') {
          window.requestIdleCallback(run, { timeout: 220 });
        } else {
          run();
        }
      }, delayMs);
    }
  }

  _canContinueBgWarmup(extraAbort = null) {
    if (extraAbort?.()) return false;
    if (!this.engine || this._isPrewarming) return false;
    if (this.engine.isDrawing || this.engine.isPanning || this.engine.isZooming) return false;
    if (this._isSwitchingProject || this.engine._isLoadingProject || this._isSavingProject) return false;
    if (this.engine.gpuRenderer?._contextLost || document.hidden) return false;
    return true;
  }

  async _warmToolSolverAsync(tool, opts = {}) {
    if (!this.engine || !tool) return false;
    const isLazy = !!opts.lazy;
    let genToken = 0;
    if (!isLazy) {
      this._toolWarmGen = (this._toolWarmGen || 0) + 1;
      genToken = this._toolWarmGen;
    }
    const shouldAbort = () => {
      if (!isLazy && genToken !== this._toolWarmGen) return true;
      return !this._canContinueBgWarmup(opts.shouldAbort);
    };
    const compileOpts = {
      concurrency: 1,
      yieldMs: opts.yieldMs ?? (isLazy ? 24 : 16),
      preferRaf: true,
      skipPipelinePrewarm: !!opts.skipPipelinePrewarm,
      shouldAbort
    };

    try {
      let solver = null;
      if (tool === TOOLS.BRUSH) {
        this._warmTipCachesForActiveBrush();
        solver = await warmMainBrushSolverAsync(this.engine, compileOpts);
      } else if (tool === TOOLS.WIREFRAME) {
        this._warmTipCachesForActiveBrush();
        solver = await warmWireframeSolverAsync(this.engine, compileOpts);
      } else if (tool === TOOLS.LIQUIFY) {
        solver = await warmLiquifySolverAsync(this.engine, compileOpts);
        if (!solver && !shouldAbort() && wasmCore && wasmCore.ready) {
          wasmCore.liquifyPrewarm();
        }
      } else if (tool === TOOLS.SMUDGE) {
        ensureSmudgeBuffers(this.engine);
        solver = await warmSmudgeSolverAsync(this.engine, compileOpts);
      } else if (tool === TOOLS.FLUID) {
        ensureSmudgeBuffers(this.engine);
        const subMode = opts.fluidModeOverride || oilSettings.mode;
        if (subMode && subMode !== 'fluid') {
          solver = await warmOilSolverAsync(this.engine, compileOpts);
        } else {
          solver = await warmFluidSolverAsync(this.engine, compileOpts);
          if (isLazy && solver && !shouldAbort()) {
            const oilSolver = await warmOilSolverAsync(this.engine, compileOpts);
            if (!oilSolver && !shouldAbort()) solver = null;
          }
        }
      } else if (tool === TOOLS.AIR) {
        solver = await warmAirSolverAsync(this.engine, compileOpts);
      } else if (tool === TOOLS.SUMI) {
        syncSumiTip(this.engine);
        solver = await warmSumiSolverAsync(this.engine, compileOpts);
      } else if (tool === TOOLS.DRY) {
        syncDryTip(this.engine);
        solver = await warmDryBrushSolverAsync(this.engine, compileOpts);
      } else if (tool === TOOLS.ERASER) {
        this._warmTipCachesForActiveBrush();
        solver = await warmEraserSolverAsync(this.engine, compileOpts);
      } else {
        return true;
      }

      if (shouldAbort()) return false;
      const gr = this.engine.gpuRenderer;
      if (!gr || !gr.supported || (solver && solver.ready)) {
        if (this._warmedTools) this._warmedTools.add(tool);
        return true;
      }
      return false;
    } catch (e) {
      if (!isLazy) console.warn('Tool solver warmup skipped:', e);
      return false;
    }
  }

  _scheduleLazyHotTools(delayMs = 240) {
    if (this._lazyWarmupTimer) {
      clearTimeout(this._lazyWarmupTimer);
      this._lazyWarmupTimer = null;
    }
    if (this._lazyWarmupIdleId && typeof cancelIdleCallback === 'function') {
      cancelIdleCallback(this._lazyWarmupIdleId);
      this._lazyWarmupIdleId = null;
    }
    if (this._lazyWarmInFlight) return;
    const order = [
      TOOLS.BRUSH,
      TOOLS.ERASER,
      TOOLS.SUMI,
      TOOLS.DRY,
      TOOLS.LIQUIFY,
      TOOLS.SMUDGE,
      TOOLS.FLUID,
      TOOLS.AIR,
      TOOLS.WIREFRAME
    ];
    const stepNext = async () => {
      this._lazyWarmupTimer = null;
      this._lazyWarmupIdleId = null;
      if (!this.engine || this._isSwitchingProject || this._isPrewarming || document.hidden) {
        return;
      }
      if (!this._canContinueBgWarmup()) {
        this._scheduleLazyHotTools(600);
        return;
      }
      let nextTool = null;
      for (let i = 0; i < order.length; i++) {
        const candidate = order[i];
        if (this._unloadedHeavyTools?.has(candidate) && !this._isToolCompiled(candidate)) continue;
        if (!this._warmedTools.has(candidate)) {
          nextTool = candidate;
          break;
        }
      }
      if (!nextTool) return;

      this._lazyWarmInFlight = true;
      let finished = false;
      try {
        this._touchBackupPoolSurface();
        finished = await this._warmToolSolverAsync(nextTool, { lazy: true, yieldMs: 24 });
      } catch (_) {
        finished = false;
      } finally {
        this._lazyWarmInFlight = false;
      }

      if (!finished && this.engine && !this.engine.gpuRenderer?._contextLost) {
        // Paused mid-compile (e.g. user started drawing/panning) — retry later once idle
        this._scheduleLazyHotTools(600);
        return;
      }

      for (let i = 0; i < order.length; i++) {
        const candidate = order[i];
        if (this._unloadedHeavyTools?.has(candidate) && !this._isToolCompiled(candidate)) continue;
        if (!this._warmedTools.has(candidate)) {
          this._scheduleLazyHotTools(260);
          return;
        }
      }
    };
    this._lazyWarmupTimer = setTimeout(() => {
      this._lazyWarmupTimer = null;
      if (typeof window.requestIdleCallback === 'function') {
        this._lazyWarmupIdleId = window.requestIdleCallback(stepNext, { timeout: 600 });
      } else {
        stepNext();
      }
    }, delayMs);
  }

  async prewarmAllTools(force = false, opts = {}) {
    if (!this.engine || this._isPrewarming) return false;
    const mode = opts.mode
      ? (opts.mode === 'fast' ? 'fast' : 'full')
      : (this._perfStartupLoadMode === 'full' ? 'full' : 'fast');
    if (this._allToolsPrewarmed && !force) return true;

    const statusEl = document.getElementById('perf-prewarm-status');
    const btnNow = document.getElementById('btn-perf-prewarm-now');
    if (btnNow) btnNow.disabled = true;
    if (statusEl) statusEl.innerText = mode === 'fast' ? 'FAST LOADING TOOLS 1-6...' : 'PREWARMING TOOLS...';

    if (mode === 'fast') {
      this._fastLoadSelected = true;
      for (let i = 0; i < HEAVY_PREWARM_TOOLS.length; i++) {
        const ht = HEAVY_PREWARM_TOOLS[i];
        if (!this._isToolCompiled(ht)) {
          this._unloadedHeavyTools.add(ht);
        }
      }
      this._syncHeavyToolButtonStates();
      if (this._isHeavyTool(this.activeTool) && this._unloadedHeavyTools.has(this.activeTool)) {
        this.setTool(TOOLS.BRUSH, true);
      }
    } else {
      this._fastLoadSelected = false;
      this._unloadedHeavyTools.clear();
      this._syncHeavyToolButtonStates();
    }

    let managedOverlay = false;
    let previewCanvas = opts.previewCanvas || null;
    let overlayCanvas = opts.overlayCanvas || null;
    let onStageTick = opts.onStageTick || null;
    const totalSteps = (mode === 'fast') ? 7 : 10;

    if (opts.showOverlay && !previewCanvas) {
      const overlay = document.getElementById('loading-screen-overlay');
      const pCan = document.getElementById('loading-preview-canvas');
      const oCan = document.getElementById('loading-overlay-canvas');
      const noteEl = document.getElementById('loading-compile-note');
      if (overlay && pCan && oCan) {
        managedOverlay = true;
        previewCanvas = pCan;
        overlayCanvas = oCan;
        this._loadingMaxPct = 0;
        if (noteEl) {
          noteEl.innerText = 'COMPILING ALL TOOLS — HANG TIGHT OR SKETCH ABOVE.';
        }
        overlay.classList.remove('hidden', 'loading-dismissing');
        this._updateLoadingScreenUI({
          step: 0,
          total: totalSteps,
          tool: 'PREWARM',
          status: 'COMPILING ALL 10 TOOL SOLVERS...',
          pct: 2.0,
          isDeleteFlash: false
        });
        this._startLoadingHeartbeat();
        onStageTick = () => this._tickLoadingHeartbeat();
      }
    }

    let ok = false;
    try {
      ok = await runPhantomToolsPrewarm(this, {
        mode,
        previewCanvas,
        overlayCanvas,
        initialSketchCanvas: opts.initialSketchCanvas || null,
        initialUserCursor: opts.initialUserCursor || null,
        onStageTick,
        onProgress: (step, total, label, detail, pctStep) => {
          if (statusEl) statusEl.innerText = `PREWARMING ${step}/${total}: ${label}`;
          if (managedOverlay) {
            const fracStep = Number.isFinite(pctStep) ? pctStep : step;
            const pct = (Math.max(0, fracStep) / Math.max(1, total)) * 100;
            this._updateLoadingScreenUI({
              step,
              total,
              tool: label,
              status: detail || `PREWARMING ${label}...`,
              pct,
              isDeleteFlash: (label === 'DELETE')
            });
          } else if (typeof opts.onStep === 'function') {
            opts.onStep(step, total, label, detail, pctStep);
          }
        }
      });

      if (managedOverlay && ok) {
        this._updateLoadingScreenUI({
          step: totalSteps,
          total: totalSteps,
          tool: 'READY',
          status: 'ALL SOLVERS & TIPS WARMED // WORKSPACE READY',
          pct: 100,
          isDeleteFlash: false
        });
      }
    } finally {
      if (managedOverlay) {
        this._dismissLoadingScreen(false);
      }
    }

    if (btnNow) btnNow.disabled = false;
    if (ok) {
      if (mode === 'fast') {
        if (this._warmedTools) {
          LIGHT_PREWARM_TOOLS.forEach(t => this._warmedTools.add(t));
        }
        if (statusEl) statusEl.innerText = 'TOOLS 1-6 WARMED (HEAVY ON CLICK)';
        this._status('TOOLS 1-6 READY');
      } else {
        this._allToolsPrewarmed = true;
        this._fastLoadSelected = false;
        this._unloadedHeavyTools.clear();
        this._syncHeavyToolButtonStates();
        if (this._warmedTools) {
          [TOOLS.BRUSH, TOOLS.ERASER, TOOLS.SUMI, TOOLS.DRY, TOOLS.LIQUIFY, TOOLS.SMUDGE, TOOLS.FLUID, TOOLS.AIR, TOOLS.WIREFRAME]
            .forEach(t => this._warmedTools.add(t));
        }
        if (statusEl) statusEl.innerText = 'ALL 10 TOOLS WARMED (READY)';
        this._status('ALL TOOLS PREWARMED');
      }
    } else if (!this._fastLoadSelected) {
      if (statusEl) statusEl.innerText = 'LAZY WARMUP CONTINUING...';
      this._scheduleLazyHotTools(400);
    }
    return ok;
  }

  _scheduleToolWarmup() {
    if (this._warmupScheduled) return;
    this._warmupScheduled = true;

    const runLightweightWarmup = () => {
      if (!this.engine || this.engine.isDrawing || this._isSwitchingProject) return;
      try {
        this._warmTipCachesForActiveBrush();
        this._touchBackupPoolSurface();

        // Prewarm tools non-blockingly across rAF ticks when enabled (honors fast vs full mode)
        if (this._perfPrewarmTools && !this._allToolsPrewarmed) {
          this.prewarmAllTools(false);
          return;
        }

        // Fallback when user disabled full prewarm: warm active tool asynchronously, then lazily keep others hot
        this._warmToolSolverAsync(this.activeTool).then(() => {
          this._scheduleLazyHotTools(300);
        });
      } catch (e) {
        console.warn('Startup warmup skipped:', e);
      }
    };

    setTimeout(() => {
      if (typeof window.requestIdleCallback === 'function') {
        window.requestIdleCallback(runLightweightWarmup, { timeout: 600 });
      } else {
        runLightweightWarmup();
      }
    }, 120);
  }

  schedulePostSwitchWarmup() {
    if (this._postSwitchWarmupTimer) {
      clearTimeout(this._postSwitchWarmupTimer);
      this._postSwitchWarmupTimer = null;
    }
    const runWarmup = () => {
      this._postSwitchWarmupTimer = null;
      if (!this.engine || this.engine.isDrawing || this._isSwitchingProject) return;
      try {
        this._warmTipCachesForActiveBrush();
        this._touchBackupPoolSurface();
        this._warmToolSolverAsync(this.activeTool).then(() => {
          if (this._perfPrewarmTools && !this._allToolsPrewarmed && !this._fastLoadSelected) {
            this.prewarmAllTools(false);
          } else {
            this._scheduleLazyHotTools(280);
          }
        });
      } catch (_) {}
    };
    this._postSwitchWarmupTimer = setTimeout(() => {
      if (typeof window.requestIdleCallback === 'function') {
        window.requestIdleCallback(runWarmup, { timeout: 350 });
      } else {
        runWarmup();
      }
    }, 40);
  }

  setSaveMode(mode, persist = true) {
    const normalized = (mode === 'fast') ? 'fast' : 'background';
    this.saveMode = normalized;
    const btnBg = this._el('btn-save-mode-bg');
    const btnFast = this._el('btn-save-mode-fast');
    const valEl = this._el('save-mode-val');
    const hintEl = this._el('save-mode-hint');
    if (btnBg) btnBg.classList.toggle('active-btn', normalized === 'background');
    if (btnFast) btnFast.classList.toggle('active-btn', normalized === 'fast');
    if (valEl) valEl.innerText = normalized === 'fast' ? 'FAST' : 'BACKGROUND';
    if (hintEl) {
      hintEl.innerText = normalized === 'fast'
        ? 'Immediate main-thread save (fastest completion, may pause a frame).'
        : 'Gentle idle-sliced background save (keeps painting at 60 FPS).';
    }
    if (persist && this.storage) {
      this.storage.saveUiState('global_saveMode', normalized, true)?.catch?.(() => {});
      this.storage.saveSetting('saveMode', normalized)?.catch?.(() => {});
    }
  }

  _clearSaveTimer() {
    if (this.saveTimeout) {
        clearTimeout(this.saveTimeout);
        this.saveTimeout = null;
    }
  }

  _triggerAutoSave(overrideDelayMs = null) {
    this._clearSaveTimer();
    if (this._pauseAutosaveForModal) return;
    if (this.autosaveEnabled) {
        const baseDelay = Number.isFinite(this.autosaveDelay) ? Math.max(1000, this.autosaveDelay) : 4000;
        const delayMs = (overrideDelayMs !== null && Number.isFinite(overrideDelayMs))
            ? Math.max(300, overrideDelayMs)
            : baseDelay;
        this.saveTimeout = setTimeout(() => {
            this.saveTimeout = null;
            if (this._pauseAutosaveForModal) return;
            const isBusy = this.isCapturingTip || 
                           (this.engine && (this.engine.isDrawing || this.engine.isPanning || this.engine.isPanningMode));
            if (isBusy) {
                // Postpone save action again because the user is currently busy painting/liquifying/editing
                this._triggerAutoSave(overrideDelayMs);
            } else {
                this.save();
            }
        }, delayMs);
    }
  }

  syncCanvasMixMode() {
    const isPhys = (this.palette?.config?.canvasMixMode !== 'digital');
    if (this.engine) {
      this.engine.physicalColorMix = isPhys;
    }
    const chkFluid = document.getElementById('chk-fluid-physical-mix');
    if (chkFluid) chkFluid.checked = isPhys;
    const chkOil = document.getElementById('chk-oil-physical-mix');
    if (chkOil) chkOil.checked = isPhys;
    const chkAir = document.getElementById('chk-air-physical-mix');
    if (chkAir) chkAir.checked = isPhys;
    const chkSumi = document.getElementById('chk-sumi-physical-mix');
    if (chkSumi) chkSumi.checked = isPhys;
  }

  _setupUI() {
    setupUI(this);
    initFluidPaint(this);
    initAirPaint(this);
    initSumiPaint(this);
    initSelectionPanel(this);
    this.stencilManager?.initPanelBindings?.();
    this.keybindsUI?.init();
    this.syncCanvasMixMode();
  }

  toggleSelectionStencilPanel(forceState = null) {
    const panel = document.getElementById('panel-selection');
    if (!panel) return;
    const isHidden = panel.classList.contains('hidden');
    const shouldShow = forceState !== null ? !!forceState : isHidden;
    if (shouldShow) {
      this._selectionPanelPinned = true;
      activateSelectionPanel(this);
      this.stencilManager?.syncPanelUI?.();
    } else {
      this._selectionPanelPinned = false;
      deactivateSelectionPanel(this);
    }
  }

  _makeDraggable(el, handle) {
    let pos1 = 0, pos2 = 0, pos3 = 0, pos4 = 0;
    handle.onpointerdown = dragPointerDown;

    const self = this;

    function dragPointerDown(e) {
      // Don't drag if we're interacting with a control inside the handle (if any)
      if (e.target.closest('input, button, select')) return;

      e.preventDefault();
      e.stopPropagation();
      
      if (el.id === 'modal-ref-editor' || el.id === 'modal-surface-creator' || el.id === 'modal-color-studio' || el.id === 'modal-layer-color' || el.id === 'modal-layer-branches' || el.id === 'modal-tip-branches' || el.id === 'modal-camera-editor' || el.id === 'modal-keybinds' || el.id === 'modal-new-project' || el.id === 'modal-project-details' || el.id === 'modal-export') {
        const rect = el.getBoundingClientRect();
        el.style.transform = 'none';
        el.style.left = rect.left + 'px';
        el.style.top = rect.top + 'px';
      }

      
      
      pos3 = e.clientX;
      pos4 = e.clientY;
      
      try {
        handle.setPointerCapture(e.pointerId);
      } catch (_) {}
      handle.onpointermove = elementDrag;
      handle.onpointerup = closeDragElement;
      handle.onpointercancel = closeDragElement;
      handle.onlostpointercapture = closeDragElement;
    }

    function elementDrag(e) {
      pos1 = pos3 - e.clientX;
      pos2 = pos4 - e.clientY;
      pos3 = e.clientX;
      pos4 = e.clientY;
      el.style.top = (el.offsetTop - pos2) + "px";
      el.style.left = (el.offsetLeft - pos1) + "px";
      el.style.right = 'auto'; 
      el.style.bottom = 'auto'; 
    }

    function closeDragElement(e) {
      handle.onpointermove = null;
      handle.onpointerup = null;
      handle.onpointercancel = null;
      handle.onlostpointercapture = null;
      try {
        if (e && e.pointerId !== undefined && handle.hasPointerCapture?.(e.pointerId)) {
          handle.releasePointerCapture(e.pointerId);
        }
      } catch (_) {}
      
      if (el.id !== 'modal-ref-editor' && el.id !== 'modal-surface-creator' && el.id !== 'modal-color-studio' && el.id !== 'modal-layer-branches' && el.id !== 'modal-tip-branches' && el.id !== 'modal-camera-editor' && el.id !== 'modal-keybinds' && el.id !== 'modal-new-project' && el.id !== 'modal-project-details' && el.id !== 'modal-export') {
        self.windowPositions[el.id] = {
            top: el.offsetTop,
            left: el.offsetLeft
        };
        self._saveWindowPositions();
      }
      if (el.id === 'panel-layers') {
        self._updateLayerDrawerDirection?.();
      }
    }
  }

  async loadProjectSettings(targetProjectId = null, options = {}) {
    const pid = targetProjectId || this.currentProjectId;
    let settings = {};
    this._dirtyTools?.clear();
    this._brushSettingsDirty = false;

    try {
        const keys = [
            'autosaveDelaySlider',
            'autosaveEnabled',
            'saveMode',
            'palette',
            'canvasBg',
            'canvasSurface',
            'gridColor',
            'gridPattern',
            'gridSize',
            'gridThickness',
            'gridIntensity',
            'showGrid',
            'brushSettings',
            'brushSpacing',
            'lastColor',
            'layerOrder',
            'layerSettings',
            'cameraPerspective'
        ];

        const uiStateBatch = await this.storage.loadUiStateBatch([
            'global_autosaveDelaySlider',
            'global_autosaveEnabled',
            'global_saveMode',
            'perf_prewarm_tools',
            'perf_loading_screen',
            'perf_startup_load_mode',
            'perf_flush_on_save',
            'perf_flush_on_tool_change',
            'lazy_mouse_settings'
        ]);

        const rawLazyCfg = uiStateBatch['lazy_mouse_settings'];
        if (rawLazyCfg && this.engine?.lazyMouse) {
            this.engine.lazyMouse.deserialize(rawLazyCfg);
        }
        this.lazyMouseUi?.syncUI();

        const rawFlushOnSave = uiStateBatch['perf_flush_on_save'];
        this._perfFlushOnSave = (rawFlushOnSave === null || rawFlushOnSave === undefined)
            ? true
            : (rawFlushOnSave !== false && rawFlushOnSave !== 'false');
        const rawFlushOnToolChange = uiStateBatch['perf_flush_on_tool_change'];
        this._perfFlushOnToolChange = (rawFlushOnToolChange === true || rawFlushOnToolChange === 'true');
        this.perfMonitor?.syncFlushPrefs?.({
            flushOnSave: this._perfFlushOnSave,
            flushOnToolChange: this._perfFlushOnToolChange
        });

        let loadModePref = uiStateBatch['perf_startup_load_mode'];
        if (loadModePref !== 'full' && loadModePref !== 'fast') {
            loadModePref = 'fast';
            this.storage.saveUiState('perf_startup_load_mode', 'fast').catch(() => {});
        }
        this._perfStartupLoadMode = loadModePref;
        try {
            localStorage.setItem('perf_startup_load_mode_hint', loadModePref);
        } catch (_) {}

        let loadingScreenPref = uiStateBatch['perf_loading_screen'];
        if (loadingScreenPref === null || loadingScreenPref === undefined) {
            loadingScreenPref = true;
            this.storage.saveUiState('perf_loading_screen', true).catch(() => {});
        }
        this._perfLoadingScreen = (loadingScreenPref !== false && loadingScreenPref !== 'false');
        try {
            localStorage.setItem('perf_loading_screen_hint', String(this._perfLoadingScreen));
        } catch (_) {}

        let prewarmPref = uiStateBatch['perf_prewarm_tools'];
        if (prewarmPref === null || prewarmPref === undefined) {
            try {
                const legacyPrewarm = localStorage.getItem('perf_prewarm_tools');
                if (legacyPrewarm !== null) {
                    prewarmPref = (legacyPrewarm === 'true');
                    localStorage.removeItem('perf_prewarm_tools');
                } else {
                    prewarmPref = true;
                }
                this.storage.saveUiState('perf_prewarm_tools', prewarmPref).catch(() => {});
            } catch (_) {
                prewarmPref = true;
            }
        }
        this._perfPrewarmTools = this._perfLoadingScreen
            ? true
            : (prewarmPref !== false && prewarmPref !== 'false');
        this._syncPerfPrewarmLockUI();

        let perToolMap = await this.storage.loadAllGlobalToolSettings();
        let migratedFromProjectTools = false;
        if (!options.isNewProject) {
            const [batchRes, _palRes] = await Promise.all([
                this.storage.loadSettingsBatch(keys, pid),
                this.palette.hydrateFromStorage(pid)
            ]);
            settings = batchRes || {};
        } else {
            await this.palette.hydrateFromStorage(pid);
        }
        if (!perToolMap || Object.keys(perToolMap).length === 0) {
            if (!options.isNewProject) {
                const projTools = await this.storage.loadAllToolSettings(pid);
                if (projTools && Object.keys(projTools).length > 0) {
                    perToolMap = projTools;
                    migratedFromProjectTools = true;
                }
            }
            if ((!perToolMap || Object.keys(perToolMap).length === 0) && pid !== 'default') {
                const defTools = await this.storage.loadAllToolSettings('default');
                if (defTools && Object.keys(defTools).length > 0) {
                    perToolMap = defTools;
                    migratedFromProjectTools = true;
                }
            }
        }

        // Load autosave settings (UI state compartment -> per-project legacy fallback -> one-time localStorage migration)
        const rawSlider = settings['autosaveDelaySlider'] ?? uiStateBatch['global_autosaveDelaySlider'];
        const rawEnabled = settings['autosaveEnabled'] ?? uiStateBatch['global_autosaveEnabled'];

        let sliderVal = null;
        if (rawSlider !== null && rawSlider !== undefined && rawSlider !== '') {
            const parsed = Number(rawSlider);
            if (Number.isFinite(parsed)) {
                sliderVal = Math.max(0, Math.min(100, parsed));
            }
        }
        if (sliderVal === null) {
            try {
                const globalRaw = localStorage.getItem('global_autosaveDelaySlider');
                if (globalRaw !== null && globalRaw !== '') {
                    const parsedGlobal = Number(globalRaw);
                    if (Number.isFinite(parsedGlobal)) {
                        sliderVal = Math.max(0, Math.min(100, parsedGlobal));
                        this.storage.saveUiState('global_autosaveDelaySlider', sliderVal).catch(() => {});
                    }
                    localStorage.removeItem('global_autosaveDelaySlider');
                }
            } catch (_) {}
        }
        if (sliderVal === null) sliderVal = 0;

        const seconds = Math.round(4 * Math.pow(300 / 4, sliderVal / 100));
        this.autosaveDelay = (Number.isFinite(seconds) ? seconds : 4) * 1000;
        const sliderEl = this._el('settings-autosave');
        if (sliderEl) sliderEl.value = sliderVal;
        const valEl = this._el('autosave-val');
        if (valEl) valEl.innerText = `${Number.isFinite(seconds) ? seconds : 4}s`;

        let enabledVal = null;
        if (typeof rawEnabled === 'boolean') {
            enabledVal = rawEnabled;
        } else if (rawEnabled === 'true' || rawEnabled === 'false') {
            enabledVal = (rawEnabled === 'true');
        } else {
            try {
                const globalEn = localStorage.getItem('global_autosaveEnabled');
                if (globalEn === 'true' || globalEn === 'false') {
                    enabledVal = (globalEn === 'true');
                    this.storage.saveUiState('global_autosaveEnabled', enabledVal).catch(() => {});
                }
                if (globalEn !== null) localStorage.removeItem('global_autosaveEnabled');
            } catch (_) {}
        }
        if (enabledVal === null) enabledVal = true;

        this.autosaveEnabled = enabledVal;
        const enableEl = this._el('settings-autosave-enable');
        if (enableEl) enableEl.checked = enabledVal;

        const rawSaveMode = uiStateBatch['global_saveMode'] ?? settings['saveMode'];
        this.setSaveMode(rawSaveMode === 'fast' ? 'fast' : 'background', false);

        // Legacy fallback if project palette wasn't yet in IDB palette compartment
        const savedPalette = settings['palette'];
        const hasPaletteCompartment = await this.storage.loadPaletteCompartment(`p_${pid}`);
        if (!hasPaletteCompartment && savedPalette) {
            this.palette.applySerializedState(savedPalette, { save: true });
        }
        this.syncCanvasMixMode();
        this.paletteStudio?.applyDockedPanelLayout();

        // Reset default background/grid settings so they don't leak from previous project if not present
        this.engine.canvasBg = '#ffffff';
        this.engine.gridColor = '#cccccc';
        this.engine.gridPattern = 'dots';
        this.engine.gridSize = 64;
        this.engine.gridThickness = 2;
        this.engine.gridIntensity = 0.5;
        this.engine.showGrid = true;

        const project = this.projects ? this.projects.find(p => p.id === pid) : null;
        const projSet = (project && project.settings) ? project.settings : {};

        const canvasBg = projSet.canvasBg !== undefined ? projSet.canvasBg : settings['canvasBg'];
        if (canvasBg) {
            this.engine.canvasBg = canvasBg;
            const bgEl = this._el('settings-bg-color');
            if (bgEl) bgEl.value = canvasBg;
        } else {
            const bgEl = this._el('settings-bg-color');
            if (bgEl) bgEl.value = '#ffffff';
        }

        const gridColor = projSet.gridColor !== undefined ? projSet.gridColor : settings['gridColor'];
        if (gridColor) {
            this.engine.gridColor = gridColor;
            const gcEl = this._el('settings-grid-color');
            if (gcEl) gcEl.value = gridColor;
        } else {
            const gcEl = this._el('settings-grid-color');
            if (gcEl) gcEl.value = '#cccccc';
        }

        const gridPattern = projSet.gridPattern !== undefined ? projSet.gridPattern : settings['gridPattern'];
        if (gridPattern) {
            this.engine.gridPattern = gridPattern;
            const gpEl = this._el('settings-grid-pattern');
            if (gpEl) gpEl.value = gridPattern;
        } else {
            const gpEl = this._el('settings-grid-pattern');
            if (gpEl) gpEl.value = 'dots';
        }

        const gridSize = projSet.gridSize !== undefined ? projSet.gridSize : settings['gridSize'];
        if (gridSize) {
            this.engine.gridSize = parseInt(gridSize);
            const gsEl = this._el('settings-grid-size');
            if (gsEl) gsEl.value = gridSize;
            const gsvEl = this._el('grid-size-val');
            if (gsvEl) gsvEl.innerText = `${gridSize}px`;
        } else {
            const gsEl = this._el('settings-grid-size');
            if (gsEl) gsEl.value = '64';
            const gsvEl = this._el('grid-size-val');
            if (gsvEl) gsvEl.innerText = '64px';
        }

        const gridThickness = projSet.gridThickness !== undefined ? projSet.gridThickness : settings['gridThickness'];
        if (gridThickness) {
            this.engine.gridThickness = parseFloat(gridThickness);
            const gtEl = this._el('settings-grid-thickness');
            if (gtEl) gtEl.value = gridThickness;
            const gtvEl = this._el('grid-thickness-val');
            if (gtvEl) gtvEl.innerText = `${gridThickness}px`;
        } else {
            this.engine.gridThickness = 2;
            const gtEl = this._el('settings-grid-thickness');
            if (gtEl) gtEl.value = '2';
            const gtvEl = this._el('grid-thickness-val');
            if (gtvEl) gtvEl.innerText = '2px';
        }

        const gridIntensity = projSet.gridIntensity !== undefined ? projSet.gridIntensity : settings['gridIntensity'];
        if (gridIntensity) {
            this.engine.gridIntensity = parseInt(gridIntensity) / 100;
            const giEl = this._el('settings-grid-intensity');
            if (giEl) giEl.value = gridIntensity;
            const givEl = this._el('grid-intensity-val');
            if (givEl) givEl.innerText = `${gridIntensity}%`;
        } else {
            const giEl = this._el('settings-grid-intensity');
            if (giEl) giEl.value = '50';
            const givEl = this._el('grid-intensity-val');
            if (givEl) givEl.innerText = '50%';
        }

        const showGrid = projSet.showGrid !== undefined ? projSet.showGrid : settings['showGrid'];
        if (showGrid !== undefined) {
            this.engine.showGrid = showGrid;
            const sgEl = this._el('settings-grid-show');
            if (sgEl) sgEl.checked = showGrid;
        } else {
            const sgEl = this._el('settings-grid-show');
            if (sgEl) sgEl.checked = true;
        }
        
        const savedSurface = projSet.canvasSurface !== undefined ? projSet.canvasSurface : settings['canvasSurface'];
        if (this.engine.surfaceManager) {
            if (savedSurface) {
                this.engine.surfaceManager.deserialize(savedSurface, () => {
                    if (this.syncSurfaceUI) this.syncSurfaceUI();
                    this.engine.refreshGrid();
                });
            } else {
                this.engine.surfaceManager.applyPresetDefaults('none');
            }
            if (this.syncSurfaceUI) this.syncSurfaceUI();
        }

        const savedLayerSettings = (!options.isNewProject && Array.isArray(settings['layerSettings']))
            ? settings['layerSettings']
            : null;
        if (this.engine?.setLayerSettingsState) {
            this.engine.setLayerSettingsState(savedLayerSettings, { markDirty: false, skipRefresh: true });
        }

        const savedLayerOrder = (!options.isNewProject && Array.isArray(settings['layerOrder']))
            ? settings['layerOrder']
            : null;
        if (this.engine?.setLayerOrder) {
            this.engine.setLayerOrder(savedLayerOrder, { markDirty: false, skipRefresh: true });
        }
        this._renderLayerStack?.();

        // Refresh grid textures & application styles based on settings loaded
        this.engine.setupBoard();

        // PER-TOOL BRUSH SETTINGS (Persisted globally per-tool across all projects)
        this.brushSettings = this._createDefaultBrushSettings();

        let savedBrushes = (perToolMap && Object.keys(perToolMap).length > 0) ? perToolMap : null;
        let migratedFromLegacyMonolith = false;
        if (!savedBrushes) {
            savedBrushes = settings['brushSettings'] || null;
            if (!savedBrushes) {
                try {
                    const raw = localStorage.getItem('brushSettings');
                    if (raw) savedBrushes = JSON.parse(raw);
                } catch (_) {}
            }
            if (savedBrushes) migratedFromLegacyMonolith = true;
        }
        if (settings && settings['brushSettings'] !== undefined) {
            this.storage.deleteSetting('brushSettings', pid).catch(() => {});
        }
        if (settings && settings['brushSpacing'] !== undefined) {
            this.storage.deleteSetting('brushSpacing', pid).catch(() => {});
        }

        let migratedDryFromSumi = false;
        if (savedBrushes) {
            const dryOnlyKeys = [
                'drySubTool', 'dryPreset', 'dryTuftShape', 'dryPigmentLoad', 'dryWaxiness',
                'dryToothThreshold', 'dryTipWearRate', 'dryDustChipping', 'dryKnockAway',
                'drySmudge', 'drySmudgeToolAmount', 'dryRandomness', 'dryToolConfigs', 'dryAutoSharpen'
            ];
            if (!savedBrushes[TOOLS.DRY] && savedBrushes[TOOLS.SUMI]) {
                const legacySumi = savedBrushes[TOOLS.SUMI];
                const dryCfg = this.brushSettings[TOOLS.DRY];
                const wasDryMode = !!legacySumi.sumiDryMediaMode;
                if (wasDryMode) {
                    migratedDryFromSumi = true;
                }
                const copyDryFields = (src, dst) => {
                    if (!src || !dst) return;
                    dryOnlyKeys.forEach((k) => {
                        if (src[k] !== undefined) dst[k] = src[k];
                    });
                    if (wasDryMode) {
                        if (src.size !== undefined) dst.size = src.size;
                        if (src.sumiBristles !== undefined) dst.sumiBristles = src.sumiBristles;
                        if (src.sumiFollowStroke !== undefined) dst.sumiFollowStroke = src.sumiFollowStroke;
                        if (src.sumiTipAngle !== undefined) dst.sumiTipAngle = src.sumiTipAngle;
                        if (src.sumiPressureGate !== undefined) dst.sumiPressureGate = src.sumiPressureGate;
                        if (src.sumiUseHeightmap !== undefined) dst.sumiUseHeightmap = src.sumiUseHeightmap;
                        if (src.sumiHeightSource !== undefined) dst.sumiHeightSource = src.sumiHeightSource;
                        if (src.speedWater !== undefined) dst.speedWater = src.speedWater;
                    }
                };
                copyDryFields(legacySumi, dryCfg);
                if (wasDryMode) {
                    if (legacySumi.activeBankIndex !== undefined) dryCfg.activeBankIndex = legacySumi.activeBankIndex;
                    if (legacySumi.activeGeneratedIndex !== undefined) dryCfg.activeGeneratedIndex = legacySumi.activeGeneratedIndex;
                }
                if (legacySumi.tips && typeof legacySumi.tips === 'object') {
                    if (!dryCfg.tips || typeof dryCfg.tips !== 'object') dryCfg.tips = {};
                    Object.keys(legacySumi.tips).forEach((tid) => {
                        const tp = legacySumi.tips[tid];
                        if (!tp || typeof tp !== 'object') return;
                        const hasDryTp = dryOnlyKeys.some((k) => tp[k] !== undefined) || !!tp.sumiDryMediaMode;
                        if (hasDryTp) {
                            const nextTp = { ...dryCfg };
                            delete nextTp.tips;
                            delete nextTp.tip;
                            copyDryFields(tp, nextTp);
                            if (tp.tip !== undefined) nextTp.tip = tp.tip;
                            dryCfg.tips[tid] = nextTp;
                        }
                    });
                }
                this._dirtyTools.add(TOOLS.DRY);
                this.storage.saveGlobalToolSetting(TOOLS.DRY, this._serializeToolForStorage(dryCfg), false).catch(() => {});
            }
            Object.keys(savedBrushes).forEach(tool => {
                if (this.brushSettings[tool]) {
                    const migrated = { ...savedBrushes[tool] };
                    let changed = migratedFromLegacyMonolith || migratedFromProjectTools;
                    if (migrated.speedSize !== undefined && migrated.speedSize !== 0 && Math.abs(migrated.speedSize) <= 12) {
                        migrated.speedSize = Math.round(migrated.speedSize * 5);
                        changed = true;
                    }
                    if (migrated.speedOpacity !== undefined && migrated.speedOpacity !== 0 && Math.abs(migrated.speedOpacity) <= 12) {
                        migrated.speedOpacity = Math.round(migrated.speedOpacity * 5);
                        changed = true;
                    }
                    if (migrated.speedValue !== undefined && migrated.speedValue !== 0 && Math.abs(migrated.speedValue) <= 12) {
                        migrated.speedValue = Math.round(migrated.speedValue * 5);
                        changed = true;
                    }
                    if (migrated.speedHue !== undefined && migrated.speedHue !== 0 && Math.abs(migrated.speedHue) <= 12) {
                        migrated.speedHue = Math.round(migrated.speedHue * 5);
                        changed = true;
                    }
                    if (!migrated._smudgeCalibratedV2) {
                        if (migrated.smudgeFlowBoost === 10.0) {
                            migrated.smudgeFlowBoost = 1.0;
                        }
                        if (migrated.tips) {
                            Object.keys(migrated.tips).forEach(tid => {
                                if (migrated.tips[tid] && migrated.tips[tid].smudgeFlowBoost === 10.0 && !migrated.tips[tid]._smudgeCalibratedV2) {
                                    migrated.tips[tid].smudgeFlowBoost = 1.0;
                                    migrated.tips[tid]._smudgeCalibratedV2 = true;
                                }
                            });
                        }
                        migrated._smudgeCalibratedV2 = true;
                        changed = true;
                    }
                    if (!migrated._defaultsCalibratedV3) {
                        const patchToolDefaults = (obj) => {
                            if (!obj) return;
                            if (tool === TOOLS.SMUDGE) {
                                obj.opacity = 1.0;
                                obj.flow = 1.0;
                                obj.pressureOpacityInfluence = 0.0;
                            } else if (tool === TOOLS.WIREFRAME) {
                                obj.pressureOpacityInfluence = 0.0;
                            } else if (tool === TOOLS.FLUID) {
                                obj.opacity = 1.0;
                                obj.flow = 1.0;
                                obj.fluidity = 80;
                                obj.bristles = 10;
                                obj.fluidFlow = 100;
                                obj.fluidVortex = 8;
                                obj.fluidTurb = 8;
                                obj.fluidRetention = 80;
                                obj.fluidPickup = 80;
                                obj.fluidDepth = 30;
                                obj.fluidGloss = 100;
                            } else if (tool === TOOLS.AIR) {
                                obj.airWetness = 50;
                                obj.airStreamFlow = 50;
                                obj.airBloom = 50;
                                obj.airEdge = 30;
                                obj.airGranulation = 30;
                                obj.airTipPour = 100;
                            }
                        };
                        patchToolDefaults(migrated);
                        if (migrated.tips) {
                            Object.keys(migrated.tips).forEach(tid => patchToolDefaults(migrated.tips[tid]));
                        }
                        migrated._defaultsCalibratedV3 = true;
                        changed = true;
                    }
                    if (!migrated._defaultsCalibratedV4) {
                        if (tool === TOOLS.AIR) {
                            const patchAirV4 = (obj) => {
                                if (!obj) return;
                                obj.airWetness = 100;
                                obj.airStreamFlow = 100;
                            };
                            patchAirV4(migrated);
                            if (migrated.tips) {
                                Object.keys(migrated.tips).forEach(tid => patchAirV4(migrated.tips[tid]));
                            }
                        }
                        migrated._defaultsCalibratedV4 = true;
                        changed = true;
                    }
                    if (!migrated._defaultsCalibratedV5) {
                        if (tool === TOOLS.SUMI) {
                            const patchSumiV5 = (obj) => {
                                if (!obj) return;
                                if (obj.speedWater === undefined || obj.speedWater === 0) {
                                    obj.speedWater = -45;
                                }
                                if (obj.sumiUseHeightmap === undefined) obj.sumiUseHeightmap = false;
                                if (!obj.sumiHeightSource) obj.sumiHeightSource = 'surface';
                            };
                            patchSumiV5(migrated);
                            if (migrated.tips) {
                                Object.keys(migrated.tips).forEach(tid => patchSumiV5(migrated.tips[tid]));
                            }
                        } else if (tool === TOOLS.AIR) {
                            const patchAirV5 = (obj) => {
                                if (!obj) return;
                                if (obj.speedWater === undefined) obj.speedWater = 0;
                                if (obj.airUseHeightmap === undefined) obj.airUseHeightmap = false;
                                if (!obj.airHeightSource) obj.airHeightSource = 'surface';
                                if (obj.airBackrunEnabled === undefined) obj.airBackrunEnabled = false;
                                if (obj.airBackrun === undefined) obj.airBackrun = 55;
                                if (obj.airGravityDrip === undefined) obj.airGravityDrip = 0;
                                if (obj.airWaterTension === undefined) obj.airWaterTension = 55;
                            };
                            patchAirV5(migrated);
                            if (migrated.tips) {
                                Object.keys(migrated.tips).forEach(tid => patchAirV5(migrated.tips[tid]));
                            }
                        } else if (tool === TOOLS.FLUID) {
                            const patchFluidV5 = (obj) => {
                                if (!obj) return;
                                if (obj.speedHeight === undefined) obj.speedHeight = 0;
                                if (obj.fluidHeightShield === undefined) obj.fluidHeightShield = 65;
                            };
                            patchFluidV5(migrated);
                            if (migrated.tips) {
                                Object.keys(migrated.tips).forEach(tid => patchFluidV5(migrated.tips[tid]));
                            }
                        }
                        migrated._defaultsCalibratedV5 = true;
                        changed = true;
                    }
                    if (tool === TOOLS.LIQUIFY && !migrated._liquifySizeLockV1) {
                        migrated.speedSize = 0;
                        migrated.pressureSizeInfluence = 0.0;
                        if (migrated.tips) {
                            Object.keys(migrated.tips).forEach(tid => {
                                if (migrated.tips[tid]) {
                                    migrated.tips[tid].speedSize = 0;
                                    migrated.tips[tid].pressureSizeInfluence = 0.0;
                                }
                            });
                        }
                        migrated._liquifySizeLockV1 = true;
                        changed = true;
                    }
                    if (tool === TOOLS.SUMI && !migrated._sumiPressOpacV1) {
                        migrated.pressureOpacityInfluence = 0.0;
                        if (migrated.tips) {
                            Object.keys(migrated.tips).forEach(tid => {
                                if (migrated.tips[tid]) {
                                    migrated.tips[tid].pressureOpacityInfluence = 0.0;
                                }
                            });
                        }
                        migrated._sumiPressOpacV1 = true;
                        changed = true;
                    }
                    if (tool === TOOLS.SUMI && !migrated._sumiQualDefaultV1) {
                        if (migrated.sumiQuality === undefined || migrated.sumiQuality === 2) {
                            migrated.sumiQuality = 3;
                        }
                        if (migrated.tips) {
                            Object.keys(migrated.tips).forEach(tid => {
                                const tp = migrated.tips[tid];
                                if (tp && (tp.sumiQuality === undefined || tp.sumiQuality === 2)) {
                                    tp.sumiQuality = 3;
                                }
                            });
                        }
                        migrated._sumiQualDefaultV1 = true;
                        changed = true;
                    }
                    if (tool === TOOLS.SUMI && !migrated._sumiTurb15CalibratedV1) {
                        const patchTurb15 = (obj) => {
                            if (!obj || typeof obj !== 'object') return;
                            if (obj.sumiTurbulence === undefined || obj.sumiTurbulence === 0) {
                                obj.sumiTurbulence = 15;
                            }
                        };
                        patchTurb15(migrated);
                        if (migrated.tips) {
                            Object.keys(migrated.tips).forEach(tid => patchTurb15(migrated.tips[tid]));
                        }
                        if (migrated.sumiSubtools && typeof migrated.sumiSubtools === 'object') {
                            Object.keys(migrated.sumiSubtools).forEach(m => {
                                const sub = migrated.sumiSubtools[m];
                                patchTurb15(sub);
                                if (sub && sub.tips) {
                                    Object.keys(sub.tips).forEach(tid => patchTurb15(sub.tips[tid]));
                                }
                            });
                        }
                        migrated._sumiTurb15CalibratedV1 = true;
                        changed = true;
                    }
                    if ((tool === TOOLS.SUMI || tool === TOOLS.DRY) && 'sumiDryMediaMode' in migrated) {
                        delete migrated.sumiDryMediaMode;
                        changed = true;
                    }
                    if (tool === TOOLS.SUMI && migrated.tips) {
                        Object.keys(migrated.tips).forEach((tid) => {
                            const tp = migrated.tips[tid];
                            if (tp && 'sumiDryMediaMode' in tp) {
                                delete tp.sumiDryMediaMode;
                                changed = true;
                            }
                        });
                    }
                    const mergedTool = { ...this.brushSettings[tool], ...migrated };
                    if (tool === TOOLS.FLUID) {
                        this._migrateFluidSubtools(mergedTool, false);
                        if (!mergedTool._followStrokeDefaultOffV1) {
                            const resetFollowOff = (obj) => {
                                if (!obj || typeof obj !== 'object') return;
                                obj.oilFollowStroke = false;
                                obj.fluidFollowStroke = false;
                                if (obj.tips && typeof obj.tips === 'object') {
                                    Object.keys(obj.tips).forEach((tid) => {
                                        const tp = obj.tips[tid];
                                        if (tp && typeof tp === 'object') {
                                            tp.oilFollowStroke = false;
                                            tp.fluidFollowStroke = false;
                                        }
                                    });
                                }
                            };
                            resetFollowOff(mergedTool);
                            if (mergedTool.fluidSubtools && typeof mergedTool.fluidSubtools === 'object') {
                                Object.keys(mergedTool.fluidSubtools).forEach((m) => resetFollowOff(mergedTool.fluidSubtools[m]));
                            }
                            mergedTool._followStrokeDefaultOffV1 = true;
                            changed = true;
                        }
                        if (!mergedTool._fluidClassicPressOpacV1) {
                            if (mergedTool.pressureOpacityInfluence === undefined || Math.abs(mergedTool.pressureOpacityInfluence - 1.0) < 1e-4) {
                                mergedTool.pressureOpacityInfluence = 0.0;
                            }
                            const fluidSub = mergedTool.fluidSubtools?.fluid;
                            if (fluidSub && typeof fluidSub === 'object') {
                                if (fluidSub.pressureOpacityInfluence === undefined || Math.abs(fluidSub.pressureOpacityInfluence - 1.0) < 1e-4) {
                                    fluidSub.pressureOpacityInfluence = 0.0;
                                }
                                if (fluidSub.tips && typeof fluidSub.tips === 'object') {
                                    Object.keys(fluidSub.tips).forEach((tid) => {
                                        const tp = fluidSub.tips[tid];
                                        if (tp && typeof tp === 'object' && (tp.pressureOpacityInfluence === undefined || Math.abs(tp.pressureOpacityInfluence - 1.0) < 1e-4)) {
                                            tp.pressureOpacityInfluence = 0.0;
                                        }
                                    });
                                }
                            }
                            mergedTool._fluidClassicPressOpacV1 = true;
                            changed = true;
                        }
                    } else if (tool === TOOLS.DRY) {
                        if (!mergedTool._dryPressToothCalibratedV1) {
                            if (mergedTool.pressureOpacityInfluence === 0) {
                                mergedTool.pressureOpacityInfluence = 1.0;
                            }
                            mergedTool._dryPressToothCalibratedV1 = true;
                            changed = true;
                        }
                        if (this._migrateDrySubtools(mergedTool)) {
                            changed = true;
                        }
                    } else if (tool === TOOLS.SUMI) {
                        if (this._migrateSumiSubtools(mergedTool)) {
                            changed = true;
                        }
                    } else if (tool === TOOLS.AIR) {
                        if (!mergedTool._airDripSliderV2) {
                            const patchAirDrip = (obj) => {
                                if (!obj || typeof obj !== 'object') return;
                                if (obj.airGravityDripEnabled === false) obj.airGravityDrip = 0;
                                delete obj.airGravityDripEnabled;
                            };
                            patchAirDrip(mergedTool);
                            if (mergedTool.tips && typeof mergedTool.tips === 'object') {
                                Object.keys(mergedTool.tips).forEach((tid) => patchAirDrip(mergedTool.tips[tid]));
                            }
                            mergedTool._airDripSliderV2 = true;
                            changed = true;
                        }
                    } else if (mergedTool.tips && typeof mergedTool.tips === 'object') {
                        const baseDef = this.brushSettings[tool];
                        Object.keys(mergedTool.tips).forEach((tid) => {
                            const tp = mergedTool.tips[tid];
                            if (!tp || typeof tp !== 'object') return;
                            Object.keys(baseDef).forEach((k) => {
                                if (k === 'tips' || k === 'tip' || k === 'activeBankIndex' || k === 'activeGeneratedIndex' || k.startsWith('_')) return;
                                if (tp[k] === undefined && baseDef[k] !== undefined) {
                                    tp[k] = (k === 'dryToolConfigs' && typeof getDefaultDryToolConfigs === 'function')
                                        ? getDefaultDryToolConfigs()
                                        : baseDef[k];
                                }
                            });
                        });
                    }
                    this.brushSettings[tool] = mergedTool;
                    if (changed) {
                        this.storage.saveGlobalToolSetting(tool, this._serializeToolForStorage(this.brushSettings[tool]), false).catch(() => {});
                    }
                }
            });
        }

        // One-time migration of legacy global Fluid Tuning keys to TOOLS.FLUID settings if not yet saved
        const fluidCfg = this.brushSettings[TOOLS.FLUID];
        if (fluidCfg && (!savedBrushes || !savedBrushes[TOOLS.FLUID] || savedBrushes[TOOLS.FLUID].fluidFlow === undefined)) {
            const readLegacyNum = (k, def) => {
                try {
                    const raw = localStorage.getItem(k);
                    if (raw === null) return def;
                    localStorage.removeItem(k);
                    const n = parseFloat(raw);
                    return Number.isFinite(n) ? n : def;
                } catch (_) { return def; }
            };
            fluidCfg.fluidity = readLegacyNum('fluid_setting_slider-fluidity', fluidCfg.fluidity ?? 80);
            fluidCfg.bristles = readLegacyNum('fluid_setting_slider-bristles', fluidCfg.bristles ?? 10);
            fluidCfg.fluidFlow = readLegacyNum('fluid_setting_slider-fluid-flow', fluidCfg.fluidFlow ?? 100);
            fluidCfg.fluidVortex = readLegacyNum('fluid_setting_slider-fluid-vortex', fluidCfg.fluidVortex ?? 8);
            fluidCfg.fluidTurb = readLegacyNum('fluid_setting_slider-fluid-turb', fluidCfg.fluidTurb ?? 8);
            fluidCfg.fluidRetention = readLegacyNum('fluid_setting_slider-fluid-retention', fluidCfg.fluidRetention ?? 80);
            fluidCfg.fluidPickup = readLegacyNum('fluid_setting_slider-fluid-pickup', fluidCfg.fluidPickup ?? 80);
            fluidCfg.fluidDepth = readLegacyNum('fluid_setting_slider-fluid-depth', fluidCfg.fluidDepth ?? 30);
            fluidCfg.fluidGloss = readLegacyNum('fluid_setting_slider-fluid-gloss', fluidCfg.fluidGloss ?? 100);
            try {
                const rawShade = localStorage.getItem('fluid_setting_chk-surface-shading');
                if (rawShade !== null) {
                    fluidCfg.fluidShading = (rawShade === 'true');
                    localStorage.removeItem('fluid_setting_chk-surface-shading');
                }
            } catch (_) {}
            this._migrateFluidSubtools(fluidCfg, true);
        }

        if (migratedFromLegacyMonolith) {
            try { localStorage.removeItem('brushSettings'); } catch (_) {}
        }

    } catch (e) {
        console.warn("Settings load failed", e);
    }

    // 4. RENDER UI STATE
    this._renderPalette();
    this._initColorSelector();
    this._initGiDrawer();
    this._initLayerDrawer();

    if (this.cameraPerspective) {
        if (settings && settings['cameraPerspective']) {
            this.cameraPerspective.deserialize(settings['cameraPerspective'], { silent: true });
        } else {
            this.cameraPerspective.enabled = false;
            this.cameraPerspective.anchorX = 0;
            this.cameraPerspective.anchorY = 0;
            this.cameraPerspective.applyPreset('three_quarter_2pt', { silent: true });
        }
        this.cameraEditor?.init();
        this.cameraEditor?.syncUI();
    }

    // Retrieve last color value without triggering a redundant write
    const baseActive = this.palette.baseColors[this.palette.activeIndex] || this.palette.baseColors[0];
    const effectiveActive = this.palette.getEffectiveHex(baseActive);
    const savedLast = (settings && settings['lastColor']) ? normalizeHex(settings['lastColor'], null) : null;
    const lastColor = this.giEngine?.isEnabled()
        ? effectiveActive
        : (savedLast || effectiveActive);
    const initPickerHex = this.giEngine?.isEnabled() ? baseActive : lastColor;
    const isDetached = !this.giEngine?.isEnabled() && Boolean(savedLast && savedLast !== normalizeHex(baseActive, '#000000'));
    this.setColor(lastColor, { skipSave: true, baseHex: initPickerHex, detachedFromAnchor: isDetached });
    
    // 5. RESTORE LAST SELECTED TOOL & APPLY BRUSH (Sync UI sliders)
    try {
        let savedTool = await this.storage?.loadUiState('last_active_tool');
        if (savedTool === TOOLS.SUMI && migratedDryFromSumi) {
            savedTool = TOOLS.DRY;
        }
        if (savedTool && this.brushSettings[savedTool] && savedTool !== TOOLS.PICKER && savedTool !== TOOLS.REF_MOVE) {
            this.activeTool = savedTool;
        }
    } catch (_) {}
    this.setTool(this.activeTool, true);
  }

  _saveWindowPositions() {
      this.storage?.saveUiState('window_positions', this.windowPositions);
  }

  async _loadWindowPositions() {
      try {
          let saved = await this.storage.loadUiState('window_positions');
          if (!saved) {
              const raw = localStorage.getItem('window_positions');
              if (raw) {
                  saved = JSON.parse(raw);
                  this.storage.saveUiState('window_positions', saved).catch(() => {});
                  localStorage.removeItem('window_positions');
              }
          }
          if (saved && typeof saved === 'object') {
              this.windowPositions = saved;
          }
      } catch (e) {}
  }

  _restoreWindowPositions() {
      Object.keys(this.windowPositions).forEach(id => {
          if (id === 'modal-ref-editor' || id === 'modal-surface-creator' || id === 'modal-color-studio' || id === 'modal-layer-color' || id === 'modal-layer-branches' || id === 'modal-tip-branches' || id === 'modal-camera-editor' || id === 'modal-keybinds' || id === 'modal-new-project' || id === 'modal-project-details' || id === 'modal-export') return;
          const el = document.getElementById(id);
          if (!el) return;

          const pos = this.windowPositions[id];
          if (!pos || typeof pos.left !== 'number' || typeof pos.top !== 'number') return;

          el.style.top = `${pos.top}px`;
          el.style.left = `${pos.left}px`;
          el.style.right = 'auto';
          el.style.bottom = 'auto';
      });
      this.clampPanelsToView();
  }

  _getPanelDefaultDimensions(id, el) {
      const defaults = {
          'panel-color': [192, 290],
          'panel-images': [160, 210],
          'panel-brush-tips': [168, 420],
          'panel-layers': [160, 260],
          'panel-touch-shortcuts': [144, 240],
          'panel-settings': [320, 500],
          'panel-advanced-brush': [250, 420],
          'panel-recording': [290, 480],
          'panel-lazy-mouse': [248, 360],
          'panel-fluid': [216, 360],
          'panel-air': [184, 340],
          'panel-sumi': [196, 390],
          'panel-selection': [212, 300],
          'panel-perf-monitor': [320, 468]
      };
      const fallback = defaults[id] || [220, 240];
      const w = (el && el.offsetWidth > 0) ? el.offsetWidth : (parseInt(el?.style?.width, 10) || fallback[0]);
      const h = (el && el.offsetHeight > 0) ? el.offsetHeight : (parseInt(el?.style?.height, 10) || fallback[1]);
      return { w, h };
  }

  clampPanelsToView() {
      const panelIds = [
          'panel-color',
          'panel-images',
          'panel-brush-tips',
          'panel-layers',
          'panel-touch-shortcuts',
          'panel-settings',
          'panel-advanced-brush',
          'panel-recording',
          'panel-lazy-mouse',
          'panel-fluid',
          'panel-air',
          'panel-sumi',
          'panel-selection',
          'panel-perf-monitor'
      ];
      const canvasContainer = document.getElementById('canvas-container');
      const topBar = document.getElementById('top-bar');
      const topBarH = (topBar && topBar.offsetHeight > 0) ? topBar.offsetHeight : 48;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const pad = 8;

      panelIds.forEach(id => {
          const el = document.getElementById(id);
          if (!el) return;

          const inCanvasContainer = !!(canvasContainer && canvasContainer.contains(el));
          const maxW = inCanvasContainer ? (canvasContainer.clientWidth || vw) : vw;
          const maxH = inCanvasContainer ? (canvasContainer.clientHeight || (vh - topBarH)) : vh;
          const minX = pad;
          const minY = inCanvasContainer ? pad : (topBarH + pad);
          const { w, h } = this._getPanelDefaultDimensions(id, el);

          let curLeft, curTop;
          if (el.offsetWidth > 0 && el.offsetHeight > 0) {
              curLeft = el.offsetLeft;
              curTop = el.offsetTop;
          } else {
              curLeft = parseFloat(el.style.left);
              curTop = parseFloat(el.style.top);
              if (Number.isNaN(curLeft) || Number.isNaN(curTop)) return;
          }

          const maxLeft = Math.max(minX, maxW - w - pad);
          const maxTop = Math.max(minY, maxH - h - pad);
          const clampedLeft = Math.round(Math.max(minX, Math.min(maxLeft, curLeft)));
          const clampedTop = Math.round(Math.max(minY, Math.min(maxTop, curTop)));

          if (Math.abs(clampedLeft - curLeft) > 0.5 || Math.abs(clampedTop - curTop) > 0.5) {
              el.style.left = `${clampedLeft}px`;
              el.style.top = `${clampedTop}px`;
              el.style.right = 'auto';
              el.style.bottom = 'auto';
              if (this.windowPositions[id]) {
                  this.windowPositions[id] = { top: clampedTop, left: clampedLeft };
              }
          }
      });
  }

  resetUILayout() {
      this.windowPositions = {};
      this.storage?.deleteUiState('window_positions');

      const cssDefaultPanels = [
          'panel-color',
          'panel-images',
          'panel-brush-tips',
          'panel-layers',
          'panel-touch-shortcuts',
          'panel-settings',
          'panel-advanced-brush'
      ];
      cssDefaultPanels.forEach(id => {
          const el = document.getElementById(id);
          if (!el) return;
          el.style.top = '';
          el.style.left = '';
          el.style.right = '';
          el.style.bottom = '';
          el.style.transform = '';
      });
      this._updateLayerDrawerDirection?.();

      const inlineDefaults = {
          'panel-recording': { left: '340px', top: '180px' },
          'panel-lazy-mouse': { left: '320px', top: '140px' },
          'panel-fluid': { left: '20px', top: '120px' },
          'panel-air': { left: '20px', top: '120px' },
          'panel-sumi': { left: '20px', top: '120px' },
          'panel-selection': { left: '20px', top: '120px' },
          'panel-perf-monitor': { left: '280px', top: '80px' }
      };
      Object.entries(inlineDefaults).forEach(([id, coords]) => {
          const el = document.getElementById(id);
          if (!el) return;
          el.style.left = coords.left;
          el.style.top = coords.top;
          el.style.right = 'auto';
          el.style.bottom = 'auto';
      });

      this.clampPanelsToView();
      this._saveWindowPositions();
  }

  _updateZoomUI() {
      document.getElementById('zoom-val').innerText = `${Math.round(this.engine.zoom * 100)}%`;
  }

  _setupHotkeys() {
    window.addEventListener('keydown', (e) => {
      if (this.keybindsUI && this.keybindsUI.isOpen) {
        return;
      }
      if (this.layerColorController && this.layerColorController.isOpen) {
        if (e.key === 'Escape') {
          e.preventDefault();
          this.layerColorController.cancel();
        }
        return;
      }
      if (this.layerVersions && this.layerVersions.isOpen) {
        const key = e.key.toLowerCase();
        const hasCtrl = e.ctrlKey || e.metaKey;
        if (key === 'z' && hasCtrl) {
          e.preventDefault();
          if (e.shiftKey) this.layerVersions.redoInModal();
          else this.layerVersions.undoInModal();
        } else if (key === 'y' && hasCtrl) {
          e.preventDefault();
          this.layerVersions.redoInModal();
        } else if (key === 'delete' || key === 'backspace') {
          if (
            document.activeElement?.tagName !== 'INPUT' &&
            document.activeElement?.tagName !== 'TEXTAREA'
          ) {
            e.preventDefault();
            this.layerVersions._deleteSelectedNodeInModal?.();
          }
        } else if (e.key === 'Escape') {
          e.preventDefault();
          this.layerVersions.cancelModal();
        }
        return;
      }
      const refEditor = document.getElementById('modal-ref-editor');
      if (refEditor && !refEditor.classList.contains('hidden')) {
        const key = e.key.toLowerCase();
        if (key === 'z' && e.ctrlKey) {
          e.preventDefault();
          const btnKnifeUndo = document.getElementById('btn-knife-undo');
          if (btnKnifeUndo) btnKnifeUndo.click();
        } else if (key === 'escape') {
          e.preventDefault();
          const btnCancel = document.getElementById('btn-ref-editor-cancel');
          if (btnCancel) btnCancel.click();
        }
        return; // Block other hotkeys
      }
      if (this.surfaceCreator && this.surfaceCreator.isOpen) {
        if (e.key === 'Escape') {
          e.preventDefault();
          this.surfaceCreator.close();
        }
        return;
      }
      if (this.tipBranchesUI && this.tipBranchesUI.isOpen) {
        const key = e.key.toLowerCase();
        const hasCtrl = e.ctrlKey || e.metaKey;
        const activeEl = document.activeElement;
        const inInput = activeEl && (activeEl.tagName === 'INPUT' || activeEl.tagName === 'TEXTAREA');
        if (hasCtrl && key === 'z' && !inInput) {
          e.preventDefault();
          if (e.shiftKey) this.tipBranchesUI.redo();
          else this.tipBranchesUI.undo();
        } else if (hasCtrl && key === 'y' && !inInput) {
          e.preventDefault();
          this.tipBranchesUI.redo();
        } else if (e.key === 'Escape') {
          e.preventDefault();
          this.tipBranchesUI.closeModal();
        }
        return;
      }

      if (
          document.activeElement &&
          (document.activeElement.tagName === 'INPUT' ||
           document.activeElement.tagName === 'TEXTAREA' ||
           document.activeElement.tagName === 'SELECT' ||
           document.activeElement.isContentEditable)
      ) {
          if (document.activeElement.closest('.hidden') || document.activeElement.offsetParent === null) {
              document.activeElement.blur();
              window.focus();
          } else {
              return;
          }
      }

      if (document.activeElement && (document.activeElement.tagName === 'BUTTON' || document.activeElement.closest('.brutal-btn, .mini-btn, .tool-btn'))) {
          document.activeElement.blur();
      }

      const kb = this.keybinds;
      if (!kb) return;
      const hit = (id) => kb.matchesPress(id, e);

      // 1. Subtool & Tip Texture shortcuts
      const inkDryPairs = [
        ['subtool_inkdry_1', 'charcoal', 'draw'],
        ['subtool_inkdry_2', 'graphite', 'water'],
        ['subtool_inkdry_3', 'wax', 'blow'],
        ['subtool_inkdry_4', 'smudge', 'dry'],
        ['subtool_inkdry_5', 'eraser', 'eraser']
      ];
      for (let i = 0; i < inkDryPairs.length; i++) {
        const [actionId, dryMode, sumiMode] = inkDryPairs[i];
        if (hit(actionId)) {
          e.preventDefault();
          const isDryRemembered = (this.activeTool === TOOLS.DRY)
            || (this.activeTool !== TOOLS.SUMI && this._lastInkOrDryTool === TOOLS.DRY);
          if (isDryRemembered) this.setDrySubtool(dryMode);
          else this.setSumiMode(sumiMode);
          return;
        }
      }

      if (hit('subtool_sumi_stop_sim')) {
        if (e.repeat) return;
        e.preventDefault();
        stopSumiSimulation(this.engine);
        this._status('SUMI SIMULATION STOPPED (FULL DRY)');
        return;
      }

      if (hit('subtool_sumi_dry_toggle')) {
        if (e.repeat) return;
        e.preventDefault();
        this.toggleSumiDryMode();
        return;
      }

      const fluidPairs = [
        ['subtool_fluid_1', 'fluid'],
        ['subtool_fluid_2', 'oil'],
        ['subtool_fluid_3', 'spatula'],
        ['subtool_fluid_4', 'blender'],
        ['subtool_fluid_5', 'scraper']
      ];
      for (let i = 0; i < fluidPairs.length; i++) {
        if (hit(fluidPairs[i][0])) {
          e.preventDefault();
          this.setFluidMode(fluidPairs[i][1]);
          return;
        }
      }

      for (let tipIdx = 0; tipIdx < 6; tipIdx++) {
        if (hit(`tip_slot_${tipIdx + 1}`)) {
          e.preventDefault();
          if (this.tipManager?.selectMainTip?.(tipIdx)) {
            this._status(`BRUSH TIP ${tipIdx + 1}`);
          }
          return;
        }
      }

      // 2. Undo / Redo (with repeat guard & Tip Editor hover priority)
      if (hit('edit_undo')) {
        if (e.repeat) return;
        e.preventDefault();
        if (this.tipManager?.isPanelHovered?.()) {
          if (!this.tipManager.isDrawingEditor?.() && this.tipManager.undoEditor()) {
            this._status('TIP UNDO');
          }
          return;
        }
        if (this.engine.isDrawing || this.engine.lazyMouse?.isDragging || this.engine._isMovingSelection || this.engine._gizmoDrag || this.engine._stencilGizmoDrag || this.engine.isDraggingPin) {
          return;
        }
        this.engine.undo();
        return;
      }

      if (hit('edit_redo')) {
        if (e.repeat) return;
        e.preventDefault();
        if (this.tipManager?.isPanelHovered?.()) {
          if (!this.tipManager.isDrawingEditor?.() && this.tipManager.redoEditor()) {
            this._status('TIP REDO');
          }
          return;
        }
        if (this.engine.isDrawing || this.engine.lazyMouse?.isDragging || this.engine._isMovingSelection || this.engine._gizmoDrag || this.engine._stencilGizmoDrag || this.engine.isDraggingPin) {
          return;
        }
        this.engine.redo();
        return;
      }

      // 3. Clipboard & File Actions
      if (hit('file_export')) {
        e.preventDefault();
        if (this.engine.isStatic) {
          this._status('SAVING CODES TO INDEXED-DB...');
          saveProject(this).then(() => {
            const rect = {
              x: -this.engine.staticWidth / 2,
              y: -this.engine.staticHeight / 2,
              w: this.engine.staticWidth,
              h: this.engine.staticHeight
            };
            this._showExportModal(rect);
            this._status('PROJECT SAVED - EXPORT READY');
          });
        } else {
          this._startExportMode();
        }
        return;
      }

      if (hit('file_save')) {
        e.preventDefault();
        this.save();
        return;
      }

      if (hit('edit_copy')) {
        if (this.engine.activeSelectionPath || this.engine.floatingSelection) {
          this._lastInternalCopyAt = Date.now();
          this.engine.copy();
        }
        const isNativeCtrlC = (e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === 'c';
        if (!isNativeCtrlC) e.preventDefault();
        return;
      }

      if (hit('edit_cut')) {
        this.engine.cut();
        e.preventDefault();
        return;
      }

      if (hit('edit_paste')) {
        const isNativeCtrlV = (e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === 'v';
        if (!isNativeCtrlV) {
          e.preventDefault();
          this.engine.paste();
        }
        // Native Ctrl+V falls through so browser 'paste' event receives OS clipboard images
        return;
      }

      // 4. Selection, Transform & Stencil
      if (hit('sel_stencil_panel')) {
        e.preventDefault();
        this.toggleSelectionStencilPanel();
        return;
      }

      if (hit('sel_deselect_apply')) {
        if (this.engine.floatingSelection) {
          this.engine._applySelection();
        } else if (this.engine.activeSelectionPath) {
          const prevPath = cloneSelectionPath(this.engine.activeSelectionPath);
          this.engine._pushHistory({ type: 'selection', path: prevPath });
          this.engine.clearSelection();
        }
        e.preventDefault();
        return;
      }

      if (hit('sel_delete')) {
        if (this.engine.activeSelectionPath) {
          this.engine.deleteSelection();
          e.preventDefault();
          return;
        } else if (this.activeTool === TOOLS.REF_MOVE && this.engine.selectedRefIndex !== -1) {
          this.engine.removeReferenceImage(this.engine.selectedRefIndex);
          this._updateRefImageList();
          e.preventDefault();
          return;
        }
      }

      if (hit('sel_apply_enter')) {
        if (this.engine.floatingSelection) {
          this.engine._applySelection();
          e.preventDefault();
          return;
        }
      }

      if (hit('sel_start_transform')) {
        if (this.engine.activeSelectionPath && !this.engine.floatingSelection) {
          this.engine.startTransform();
        }
        return;
      }

      if (hit('cancel_close')) {
        if (this.stencilManager?.pickingColor) {
          this.stencilManager.togglePickColorMode(false);
        }
        if (this.engine.isExportMode) {
          this._endExportMode();
          this._status('EXPORT CANCELLED');
        }
        if (this.engine.activeSelectionPath || this.engine.floatingSelection) {
          const prevPath = cloneSelectionPath(this.engine.activeSelectionPath);
          this.engine._pushHistory({ type: 'selection', path: prevPath });
          this.engine.clearSelection();
        }
        this.settingsPanel.classList.add('hidden');
        document.getElementById('modal-new-project').classList.add('hidden');
        document.getElementById('modal-export').classList.add('hidden');
        closeProjectDetails();
        closeProjectContextMenu();
        this.isCapturingTip = false;
        this.engine.cancelTipCapture?.();
        document.getElementById('btn-tip-capture')?.classList.remove('active-btn');
        return;
      }

      // 5. View & Layer Toggles
      if (hit('toggle_ref_layer')) {
        if (this.engine.activeLayer === 0) {
          this.setLayer(this.lastPaintLayer || 2);
        } else {
          this.lastPaintLayer = this.engine.activeLayer;
          this.setLayer(0);
        }
        return;
      }

      if (hit('view_mirror')) {
        if (this.engine.floatingSelection) {
          this.engine.toggleFloatingSelectionMirrorX();
        } else if (this.activeTool === TOOLS.REF_MOVE && this.engine.selectedRefIndex !== -1) {
          const ref = this.engine.referenceImages[this.engine.selectedRefIndex];
          ref.mirrorX = !ref.mirrorX;
          this.engine.refresh();
          this._triggerAutoSave();
        } else {
          this.engine.toggleMirror();
        }
        return;
      }

      // 6. Main Tools
      if (hit('tool_brush')) { this.setTool(TOOLS.BRUSH); return; }
      if (hit('tool_wireframe')) { this.setTool(TOOLS.WIREFRAME); return; }
      if (hit('tool_lasso')) { this.setTool(TOOLS.LASSO); return; }
      if (hit('tool_smudge')) { this.setTool(TOOLS.SMUDGE); return; }
      if (hit('tool_eraser')) { this.setTool(TOOLS.ERASER); return; }
      if (hit('tool_liquify')) { this.setTool(TOOLS.LIQUIFY); return; }
      if (hit('tool_fluid')) { this.setTool(TOOLS.FLUID); return; }
      if (hit('tool_air')) { this.setTool(TOOLS.AIR); return; }
      if (hit('tool_sumi')) { this.selectSumiOrDryTool(false); return; }
      if (hit('tool_dry')) { this.selectSumiOrDryTool(true); return; }

      // 7. Brush Size & Opacity
      if (hit('brush_size_down')) {
        const delta = e.key === '[' ? -5 : -8;
        this._adjSize(delta, e.repeat);
        return;
      }
      if (hit('brush_size_up')) {
        const delta = e.key === ']' ? 5 : 8;
        this._adjSize(delta, e.repeat);
        return;
      }
      if (hit('brush_opacity_down')) {
        this._adjOpacity(-5);
        return;
      }
      if (hit('brush_opacity_up')) {
        this._adjOpacity(5);
        return;
      }
    });
  }

  _adjSize(delta, skipSave = false) {
    if (!this.activeTool) return;
    const el = document.getElementById('brush-size');
    const valEl = document.getElementById('size-val');
    
    const settings = (this.activeTool === TOOLS.FLUID) ? this._getFluidSubtoolConfig() : this.brushSettings[this.activeTool];
    const tipSettings = this.getCurrentTipSettings() || settings;
    const currentSize = tipSettings.size;
    
    // Low amount precision bias (shortcut keys)
    let effectiveDelta = delta;
    if (currentSize < 20) {
        effectiveDelta = Math.sign(delta) * Math.max(1, Math.floor(Math.abs(delta) / 4));
    }
    
    const maxSize = (this.activeTool === TOOLS.LIQUIFY) ? 1500 : 500;
    const newSize = Math.max(1, Math.min(maxSize, currentSize + effectiveDelta));
    
    this.updateActiveSetting('size', newSize, null, skipSave);
    
    if (el) el.value = this._mapSizeToSlider(newSize);
    if (valEl) valEl.innerText = newSize;

    const touchSizeInput = document.getElementById('touch-brush-size');
    if (touchSizeInput) touchSizeInput.value = this._mapSizeToSlider(newSize);
    const touchSizeRangeVal = document.getElementById('touch-size-val');
    if (touchSizeRangeVal) touchSizeRangeVal.innerText = newSize;
    
    if (this.engine) {
        this.engine._updateBrushCursor();
    }
  }

  _adjOpacity(delta) {
    if (!this.activeTool) return;
    const el = document.getElementById('brush-opacity');
    const valEl = document.getElementById('opacity-val');
    
    const settings = (this.activeTool === TOOLS.FLUID) ? this._getFluidSubtoolConfig() : this.brushSettings[this.activeTool];
    const tipSettings = this.getCurrentTipSettings() || settings;
    const pVal = Math.round(tipSettings.opacity * 100);
    
    // Low amount precision bias: if current value < 20, reduce delta effect
    let effectiveDelta = delta;
    if (pVal < 20) {
        effectiveDelta = Math.sign(delta) * Math.max(1, Math.floor(Math.abs(delta) / 4));
    }
    
    const newVal = Math.max(0, Math.min(100, pVal + effectiveDelta));
    if (el) el.value = newVal;
    
    this.updateActiveSetting('opacity', newVal / 100);
    
    if (valEl) valEl.innerText = `${newVal}%`;
  }

  _handleImport(e) {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      const img = new Image();
      img.onload = () => {
        const ref = this.engine.addReferenceImage(img, file.name);
        this._updateRefImageList();
        this._status('IMAGE IMPORTED');
        this.setLayer(0);
        this._triggerAutoSave();
      };
      img.src = event.target.result;
    };
    reader.readAsDataURL(file);
    e.target.value = ''; // Clear value
  }

  _initRefScrollControls() {
      if (this._refScrollBound) return;
      this._refScrollBound = true;
      const list = document.getElementById('image-list');
      const btnUp = document.getElementById('ref-scroll-up');
      const btnDown = document.getElementById('ref-scroll-down');
      if (!list) return;

      const startHoldScroll = (dir) => {
          list.scrollTop += dir * 32;
          this._updateRefScrollIndicators();
          let holdTimer = null;
          let repeatId = null;
          const stop = () => {
              if (holdTimer) clearTimeout(holdTimer);
              if (repeatId) clearInterval(repeatId);
              window.removeEventListener('pointerup', stop);
              window.removeEventListener('pointercancel', stop);
          };
          holdTimer = setTimeout(() => {
              repeatId = setInterval(() => {
                  list.scrollTop += dir * 18;
                  this._updateRefScrollIndicators();
              }, 45);
          }, 220);
          window.addEventListener('pointerup', stop, { once: true });
          window.addEventListener('pointercancel', stop, { once: true });
      };

      btnUp?.addEventListener('pointerdown', (e) => {
          e.preventDefault();
          e.stopPropagation();
          if (btnUp.classList.contains('is-disabled')) return;
          startHoldScroll(-1);
      });
      btnDown?.addEventListener('pointerdown', (e) => {
          e.preventDefault();
          e.stopPropagation();
          if (btnDown.classList.contains('is-disabled')) return;
          startHoldScroll(1);
      });
      list.addEventListener('scroll', () => {
          this._updateRefScrollIndicators();
      }, { passive: true });
  }

  _updateRefScrollIndicators() {
      const list = document.getElementById('image-list');
      const btnUp = document.getElementById('ref-scroll-up');
      const btnDown = document.getElementById('ref-scroll-down');
      if (!list || !btnUp || !btnDown) return;
      const canScroll = list.scrollHeight > list.clientHeight + 2;
      if (!canScroll) {
          btnUp.classList.add('hidden');
          btnDown.classList.add('hidden');
          btnUp.classList.remove('is-disabled');
          btnDown.classList.remove('is-disabled');
          return;
      }
      btnUp.classList.remove('hidden');
      btnDown.classList.remove('hidden');
      const atTop = list.scrollTop <= 1;
      const atBottom = (list.scrollTop + list.clientHeight) >= (list.scrollHeight - 1);
      btnUp.classList.toggle('is-disabled', atTop);
      btnDown.classList.toggle('is-disabled', atBottom);
  }

  _updateRefImageList() {
      this._initRefScrollControls();
      const list = document.getElementById('image-list');
      if (!list) return;
      list.innerHTML = '';
      
      if (this.engine.referenceImages.length === 0) {
          list.innerHTML = '<div class="empty-state">Empty</div>';
          this._updateRefScrollIndicators();
          return;
      }

      this.engine.referenceImages.forEach((ref, index) => {
          const item = document.createElement('div');
          item.className = 'image-item';
          if (index === this.engine.selectedRefIndex) item.classList.add('active-ref');

          item.onclick = (e) => {
              this.engine.selectedRefIndex = index;
              this.setLayer(0);
              this.engine.refresh();
              this._updateRefImageList();
          };

          // Drag and drop mechanics for item reordering
          item.draggable = true;
          item.dataset.index = index;

          item.addEventListener('dragstart', (e) => {
              e.dataTransfer.setData('text/plain', index);
              item.classList.add('dragging');
              e.dataTransfer.effectAllowed = 'move';
          });

          item.addEventListener('dragend', () => {
              item.classList.remove('dragging');
              list.querySelectorAll('.image-item').forEach(el => {
                  el.classList.remove('drag-over');
              });
          });

          item.addEventListener('dragover', (e) => {
              e.preventDefault();
              e.dataTransfer.dropEffect = 'move';
              item.classList.add('drag-over');
          });

          item.addEventListener('dragleave', () => {
              item.classList.remove('drag-over');
          });

          item.addEventListener('drop', (e) => {
              e.preventDefault();
              item.classList.remove('drag-over');
              const draggedIndex = parseInt(e.dataTransfer.getData('text/plain'), 10);
              if (isNaN(draggedIndex) || draggedIndex === index) return;

              // Record State / Undo History entry
              this.engine._pushHistory({
                  type: 'reference_change',
                  referenceImagesState: this.engine.captureReferenceImagesState()
              });
              this.engine._clearStack(this.engine.redoStack);

              // Reorder array list
              const draggedItem = this.engine.referenceImages[draggedIndex];
              const selectedRef = this.engine.referenceImages[this.engine.selectedRefIndex];

              this.engine.referenceImages.splice(draggedIndex, 1);
              this.engine.referenceImages.splice(index, 0, draggedItem);

              // Restore selection target
              if (selectedRef) {
                  this.engine.selectedRefIndex = this.engine.referenceImages.indexOf(selectedRef);
              } else {
                  this.engine.selectedRefIndex = -1;
              }

              this.engine.refsDirty = true;
              this.engine.refresh();
              this._updateRefImageList();
              this._triggerAutoSave();
          });

          if (ref.extractedPalette) {
              const palPreview = document.createElement('div');
              palPreview.className = 'ref-mini-palette';
              palPreview.style.marginRight = '6px';
              palPreview.style.flex = '1';
              palPreview.title = 'Click swatches to pick color; click outer border to select image';

              // Shield inner palette box so gaps between swatches never trigger selecting or dragging this reference image layer
              const shieldInner = (e) => {
                  e.stopPropagation();
              };
              palPreview.draggable = false;
              palPreview.addEventListener('pointerdown', shieldInner);
              palPreview.addEventListener('mousedown', shieldInner);
              palPreview.addEventListener('touchstart', shieldInner, { passive: true });
              palPreview.addEventListener('click', shieldInner);
              palPreview.addEventListener('dragstart', (e) => {
                  e.preventDefault();
                  e.stopPropagation();
              });

              ref.extractedPalette.forEach(c => {
                  const s = document.createElement('div');
                  s.style.backgroundColor = c;
                  s.title = `Use color ${c}`;
                  s.onclick = (e) => {
                      e.stopPropagation();
                      this.setColor(c, { detachedFromAnchor: true });
                      this._status(`COLOR SET: ${c}`);
                  };
                  palPreview.appendChild(s);
              });
              item.appendChild(palPreview);
          } else {
              const nameSpan = document.createElement('span');
              nameSpan.className = 'truncate';
              nameSpan.innerText = ref.name;
              item.appendChild(nameSpan);
          }

          const delBtn = document.createElement('button');
          delBtn.className = 'btn-del-img';
          delBtn.innerText = 'X';
          delBtn.title = 'Remove Reference';
          delBtn.onclick = (e) => {
              e.stopPropagation();
              this.engine.removeReferenceImage(index);
              this._updateRefImageList();
              this._triggerAutoSave();
          };
          item.appendChild(delBtn);

          list.appendChild(item);
      });
      requestAnimationFrame(() => this._updateRefScrollIndicators());
  }

  _renderPalette() {
    const paletteEl = document.getElementById('palette');
    if (!paletteEl) return;
    const cfg = this.palette.config || {};
    const swHeight = Math.max(12, Math.min(44, Number(cfg.swatchHeight) || 24));
    const swGap = Math.max(0, Math.min(10, Number(cfg.swatchGap) || 2));
    const swRadius = cfg.swatchShape === 'rounded' ? '4px' : '0px';

    paletteEl.style.gap = `${swGap}px`;
    const rows = this.palette.generate();

    // Fast path: patch existing swatch nodes in-place if layout structure matches (avoids DOM churn during 60fps wheel drag)
    const existingRows = paletteEl.children;
    let canPatch = existingRows.length === rows.length;
    if (canPatch) {
        for (let r = 0; r < rows.length; r++) {
            const rowEl = existingRows[r];
            const row = rows[r];
            if (!rowEl || rowEl.children.length !== row.length) {
                canPatch = false;
                break;
            }
            for (let c = 0; c < row.length; c++) {
                const sw = rowEl.children[c];
                if (!sw || sw.dataset.swType !== row[c].type || String(sw.dataset.swSpan || '') !== String(row[c].span || '')) {
                    canPatch = false;
                    break;
                }
            }
            if (!canPatch) break;
        }
    }

    if (canPatch) {
        for (let r = 0; r < rows.length; r++) {
            const rowEl = existingRows[r];
            rowEl.style.gap = `${swGap}px`;
            rowEl.style.minHeight = `${swHeight}px`;
            const row = rows[r];
            for (let c = 0; c < row.length; c++) {
                const sw = rowEl.children[c];
                const item = row[c];
                sw._swatchColor = item.color;
                sw._baseSwatchColor = item.baseColor || item.color;
                sw.style.backgroundColor = item.color;
                sw.style.height = `${swHeight}px`;
                sw.style.borderRadius = swRadius;
                sw.classList.toggle('active-swatch', !!item.active);
                sw.classList.toggle('locked-swatch', !!item.locked);
                sw.title = item.type === 'main'
                    ? `${item.color} (Anchor ${item.index + 1}${item.locked ? ' · Locked' : ''})`
                    : `${item.color} (Click to use · Shift+Click to set active anchor)`;
            }
        }
        return;
    }

    const frag = document.createDocumentFragment();
    rows.forEach((row) => {
        const rowEl = document.createElement('div');
        rowEl.className = 'palette-row';
        rowEl.style.gap = `${swGap}px`;
        rowEl.style.minHeight = `${swHeight}px`;

        row.forEach(item => {
            const swatch = document.createElement('div');
            swatch.className = `swatch ${item.type}`;
            swatch.dataset.swType = item.type;
            if (item.span) swatch.dataset.swSpan = String(item.span);
            if (item.active) swatch.classList.add('active-swatch');
            if (item.locked) swatch.classList.add('locked-swatch');
            swatch._swatchColor = item.color;
            swatch._baseSwatchColor = item.baseColor || item.color;
            swatch.style.backgroundColor = item.color;
            swatch.style.height = `${swHeight}px`;
            swatch.style.borderRadius = swRadius;
            if (item.span) swatch.style.flex = item.span;

            swatch.onclick = (e) => {
                e.stopPropagation();
                const col = swatch._swatchColor || item.color;
                const baseCol = swatch._baseSwatchColor || item.baseColor || col;
                if (item.type === 'main') {
                    this.palette.activeIndex = item.index;
                    this.setColor(col, { baseHex: baseCol, detachedFromAnchor: false });
                    this._renderPalette();
                    this.paletteStudio?.renderStudioDynamicSections({ includeHeavy: false });
                } else if (e.shiftKey) {
                    // Shift+Click promotes generated swatch into active main anchor
                    this.palette.setBaseColor(this.palette.activeIndex, baseCol);
                    this.setColor(col, { baseHex: baseCol, detachedFromAnchor: false });
                    this._renderPalette();
                    this.storage?.saveSetting('palette', this.palette.getSerializedState());
                    this.paletteStudio?.renderStudioDynamicSections({ includeHeavy: false });
                } else {
                    this.setColor(col, { baseHex: baseCol, detachedFromAnchor: true });
                }
            };

            swatch.title = item.type === 'main'
                ? `${item.color} (Anchor ${item.index + 1}${item.locked ? ' · Locked' : ''})`
                : `${item.color} (Click to use · Shift+Click to set active anchor)`;
            rowEl.appendChild(swatch);
        });

        frag.appendChild(rowEl);
    });

    paletteEl.innerHTML = '';
    paletteEl.appendChild(frag);
  }

  _initColorSelector() {
    this.paletteStudio?.init();
  }

  _initGiDrawer() {
    if (this._giDrawerBound) {
      this._syncGiDrawerUI();
      return;
    }
    this._giDrawerBound = true;

    const drawerEl = document.getElementById('panel-gi-drawer');
    const toggleArrowEl = drawerEl?.querySelector('.gi-handle-arrow');
    const btnHandle = document.getElementById('btn-gi-drawer-toggle');
    const btnBanner = document.getElementById('btn-gi-bar-banner');
    const btnGiToggle = document.getElementById('btn-gi-toggle');
    const btnGiDrawerToggle = document.getElementById('btn-gi-drawer-toggle-state');
    const btnUpload = document.getElementById('btn-gi-upload-skybox');
    const fileInput = document.getElementById('input-gi-skybox-file');
    const chkShowBar = document.getElementById('chk-gi-show-bar');

    const toggleDrawer = (e) => {
      if (e) {
        e.preventDefault();
        e.stopPropagation();
      }
      if (!drawerEl || !this.giEngine) return;
      this.giEngine.drawerOpen = !this.giEngine.drawerOpen;
      drawerEl.classList.toggle('open', this.giEngine.drawerOpen);
      if (toggleArrowEl) toggleArrowEl.textContent = this.giEngine.drawerOpen ? '▸' : '◂';
    };

    if (btnHandle) btnHandle.addEventListener('click', toggleDrawer);
    if (btnBanner) btnBanner.addEventListener('click', toggleDrawer);

    if (btnGiToggle) {
      btnGiToggle.addEventListener('click', (e) => {
        e.stopPropagation();
        this.giEngine?.toggleEnabled();
      });
    }
    if (btnGiDrawerToggle) {
      btnGiDrawerToggle.addEventListener('click', (e) => {
        e.stopPropagation();
        this.giEngine?.toggleEnabled();
      });
    }

    if (btnUpload && fileInput) {
      btnUpload.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.value = '';
        fileInput.click();
      });
      fileInput.addEventListener('change', async (e) => {
        const file = e.target.files?.[0];
        if (!file || !this.giEngine) return;
        try {
          await this.giEngine.addCustomSkyboxFromFile(file);
          this._renderGiSkyboxList();
          this._status?.('SKYBOX IMPORTED');
        } catch (err) {
          console.error('Skybox import failed:', err);
          this._status?.('INVALID SKYBOX IMAGE');
        }
      });
    }

    if (chkShowBar) {
      chkShowBar.addEventListener('change', () => {
        this.giEngine?.setShowGiBar(chkShowBar.checked);
      });
    }

    const sliders = [
      { id: 'slider-gi-strength', valId: 'val-gi-strength', key: 'strength' },
      { id: 'slider-gi-haze', valId: 'val-gi-haze', key: 'haze' },
      { id: 'slider-gi-sun', valId: 'val-gi-sun', key: 'sunInfluence' },
      { id: 'slider-gi-chroma-clamp', valId: 'val-gi-chroma-clamp', key: 'chromaClamp' }
    ];
    sliders.forEach(s => {
      const inp = document.getElementById(s.id);
      const valEl = document.getElementById(s.valId);
      if (!inp) return;
      inp.addEventListener('input', () => {
        const v = Number(inp.value) || 0;
        if (valEl) valEl.textContent = `${Math.round(v)}%`;
        this.giEngine?.setSliderValue(s.key, v, { persist: false });
      });
      inp.addEventListener('change', () => {
        const v = Number(inp.value) || 0;
        this.giEngine?.setSliderValue(s.key, v, { persist: true });
      });
    });

    this._renderGiSkyboxList();
    this._syncGiDrawerUI();
  }

  _syncGiDrawerUI() {
    if (!this.giEngine) return;
    const gi = this.giEngine;
    const sky = gi.getActiveSkybox();

    const bar = document.getElementById('palette-gi-bar');
    if (bar) bar.classList.toggle('hidden', !gi.showGiBar);

    const img = document.getElementById('img-gi-bar-thumb');
    const lbl = document.getElementById('lbl-gi-bar-name');
    if (sky) {
      const src = sky.dataUrl || sky.url;
      if (img && img.src !== src) img.src = src;
      if (lbl) lbl.textContent = `${sky.num}. ${sky.name}`;
    }

    const btnToggle = document.getElementById('btn-gi-toggle');
    if (btnToggle) {
      btnToggle.classList.toggle('gi-on', gi.isEnabled());
      btnToggle.textContent = gi.isEnabled() ? 'GI: ON' : 'GI: OFF';
    }
    const btnDrawerToggle = document.getElementById('btn-gi-drawer-toggle-state');
    if (btnDrawerToggle) {
      btnDrawerToggle.classList.toggle('gi-on', gi.isEnabled());
      btnDrawerToggle.textContent = gi.isEnabled() ? 'GI: ON' : 'GI: OFF';
    }

    const chkShowBar = document.getElementById('chk-gi-show-bar');
    if (chkShowBar) chkShowBar.checked = !!gi.showGiBar;

    const sliderPairs = [
      ['slider-gi-strength', 'val-gi-strength', gi.strength],
      ['slider-gi-haze', 'val-gi-haze', gi.haze],
      ['slider-gi-sun', 'val-gi-sun', gi.sunInfluence],
      ['slider-gi-chroma-clamp', 'val-gi-chroma-clamp', gi.chromaClamp]
    ];
    sliderPairs.forEach(([sid, vid, v]) => {
      const inp = document.getElementById(sid);
      const valEl = document.getElementById(vid);
      if (inp && document.activeElement !== inp) inp.value = String(Math.round(v));
      if (valEl) valEl.textContent = `${Math.round(v)}%`;
    });

    const cards = document.querySelectorAll('#gi-skybox-list .gi-skybox-card');
    if (cards.length) {
      cards.forEach(c => {
        c.classList.toggle('active', c.dataset.skyboxId === gi.activeSkyboxId);
      });
    }
  }

  _initLayerDrawer() {
    if (this._layerDrawerBound) {
      this.syncLayerDrawerUI();
      return;
    }
    this._layerDrawerBound = true;
    this.layerDrawerOpen = false;

    const btnHandle = document.getElementById('btn-layer-drawer-toggle');
    const btnClose = document.getElementById('btn-layer-drawer-close');
    const nameInput = document.getElementById('input-layer-name');
    const btnResetName = document.getElementById('btn-layer-name-reset');
    const opacitySlider = document.getElementById('slider-layer-opacity');
    const btnLayerBw = document.getElementById('btn-layer-bw-toggle');
    const btnCanvasBw = document.getElementById('btn-canvas-bw-toggle');

    if (btnHandle) {
      btnHandle.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.toggleLayerDrawer();
      });
    }
    if (btnClose) {
      btnClose.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.setLayerDrawerOpen(false);
      });
    }

    if (nameInput) {
      nameInput.addEventListener('keydown', (e) => {
        e.stopPropagation();
        if (e.key === 'Enter' || e.key === 'Escape') {
          nameInput.blur();
        }
      });
      nameInput.addEventListener('input', () => {
        const layerIdx = this.engine?.activeLayer ?? 0;
        const nextName = nameInput.value.trim().slice(0, 24) || this.engine.getDefaultLayerName(layerIdx);
        this.engine.setLayerName(layerIdx, nameInput.value);
        this._syncLayerButtonVisual(layerIdx, nextName);
        const titleEl = document.getElementById('layer-drawer-title');
        if (titleEl) titleEl.textContent = `LAYER // ${nextName}`;
      });
      nameInput.addEventListener('blur', () => {
        const layerIdx = this.engine?.activeLayer ?? 0;
        const finalName = this.engine.setLayerName(layerIdx, nameInput.value);
        nameInput.value = finalName;
        this._syncLayerButtonVisual(layerIdx, finalName);
        const titleEl = document.getElementById('layer-drawer-title');
        if (titleEl) titleEl.textContent = `LAYER // ${finalName}`;
        if (this.engine.layerSettingsDirty && this.autosaveEnabled) {
          this._triggerAutoSave();
        }
      });
    }

    if (btnResetName) {
      btnResetName.addEventListener('click', (e) => {
        e.stopPropagation();
        const layerIdx = this.engine?.activeLayer ?? 0;
        const defName = this.engine.setLayerName(layerIdx, '');
        if (nameInput) nameInput.value = defName;
        this._syncLayerButtonVisual(layerIdx, defName);
        const titleEl = document.getElementById('layer-drawer-title');
        if (titleEl) titleEl.textContent = `LAYER // ${defName}`;
        if (this.engine.layerSettingsDirty && this.autosaveEnabled) {
          this._triggerAutoSave();
        }
      });
    }

    if (opacitySlider) {
      opacitySlider.addEventListener('input', () => {
        const layerIdx = this.engine?.activeLayer ?? 0;
        const pct = Math.max(0, Math.min(100, Number(opacitySlider.value) || 0));
        this.engine.setLayerOpacity(layerIdx, pct / 100);
        const valEl = document.getElementById('val-layer-opacity');
        if (valEl) valEl.textContent = `${Math.round(pct)}%`;
        this._syncLayerButtonVisual(layerIdx);
      });
      opacitySlider.addEventListener('change', () => {
        if (this.engine.layerSettingsDirty && this.autosaveEnabled) {
          this._triggerAutoSave();
        }
      });
    }

    if (btnLayerBw) {
      btnLayerBw.addEventListener('click', (e) => {
        e.stopPropagation();
        const layerIdx = this.engine?.activeLayer ?? 0;
        const cur = !!(this.engine?.layerSettings?.[layerIdx]?.bw);
        const next = this.engine.setLayerBW(layerIdx, !cur);
        btnLayerBw.classList.toggle('active', next);
        this._syncLayerButtonVisual(layerIdx);
        if (this.engine.layerSettingsDirty && this.autosaveEnabled) {
          this._triggerAutoSave();
        }
      });
    }

    if (btnCanvasBw) {
      btnCanvasBw.addEventListener('click', (e) => {
        e.stopPropagation();
        const next = this.engine.setCanvasValueCheck(!this.engine.valueCheck);
        btnCanvasBw.classList.toggle('active', next);
        this._status(next ? 'VALUE CHECK: B&W' : 'VALUE CHECK: COLOR');
      });
    }

    this._updateLayerDrawerDirection();
    this.syncLayerDrawerUI();
  }

  _updateLayerDrawerDirection() {
    const panel = document.getElementById('panel-layers');
    const drawer = document.getElementById('panel-layer-drawer');
    if (!panel || !drawer) return;
    const rect = panel.getBoundingClientRect();
    const drawerWidth = 232;
    const shouldFlipLeft = (rect.right + drawerWidth) > window.innerWidth && (rect.left - drawerWidth) >= 4;
    drawer.classList.toggle('flip-left', shouldFlipLeft);
    const arrow = drawer.querySelector('.layer-drawer-handle-arrow');
    if (arrow) {
      if (shouldFlipLeft) {
        arrow.textContent = this.layerDrawerOpen ? '▸' : '◂';
      } else {
        arrow.textContent = this.layerDrawerOpen ? '◂' : '▸';
      }
    }
  }

  setLayerDrawerOpen(open) {
    this.layerDrawerOpen = !!open;
    const drawer = document.getElementById('panel-layer-drawer');
    if (drawer) {
      this._updateLayerDrawerDirection();
      drawer.classList.toggle('open', this.layerDrawerOpen);
    }
    this._updateLayerDrawerDirection();
    if (this.layerDrawerOpen) {
      this.syncLayerDrawerUI();
    }
  }

  toggleLayerDrawer(layerIndex = null) {
    if (layerIndex !== null && layerIndex !== undefined && this.engine && this.engine.activeLayer !== layerIndex) {
      this.setLayer(layerIndex);
      this.setLayerDrawerOpen(true);
      return;
    }
    this.setLayerDrawerOpen(!this.layerDrawerOpen);
  }

  _syncLayerButtonVisual(layerIndex, overrideName = null) {
    const btn = document.getElementById(`layer-btn-${layerIndex}`);
    if (!btn || !this.engine) return;
    const ls = this.engine.layerSettings?.[layerIndex];
    const name = overrideName || this.engine.getLayerName(layerIndex);
    const opPct = ls && ls.opacity !== undefined ? Math.round(ls.opacity * 100) : 100;
    const bw = !!(ls && ls.bw);

    let nameSpan = btn.querySelector('.layer-btn-name');
    if (!nameSpan) {
      btn.textContent = '';
      nameSpan = document.createElement('span');
      nameSpan.className = 'layer-btn-name';
      btn.appendChild(nameSpan);
    }
    nameSpan.textContent = name;

    let opBadge = btn.querySelector('.layer-btn-op-badge');
    if (opPct < 100) {
      if (!opBadge) {
        opBadge = document.createElement('span');
        opBadge.className = 'layer-btn-badge layer-btn-op-badge';
        btn.appendChild(opBadge);
      }
      opBadge.textContent = `${opPct}%`;
    } else if (opBadge) {
      opBadge.remove();
    }

    let bwBadge = btn.querySelector('.layer-btn-bw-badge');
    if (bw) {
      if (!bwBadge) {
        bwBadge = document.createElement('span');
        bwBadge.className = 'layer-btn-badge layer-btn-bw-badge';
        bwBadge.textContent = 'BW';
        btn.appendChild(bwBadge);
      }
    } else if (bwBadge) {
      bwBadge.remove();
    }

    btn.title = `${name} (${opPct}%${bw ? ', B&W' : ''}) — Click active layer again for settings`;
  }

  _updateLayerDrawerInfo(layerIndex = null) {
    if (!this.engine) return;
    const idx = (layerIndex !== null && layerIndex !== undefined) ? layerIndex : this.engine.activeLayer;
    const primaryEl = document.getElementById('layer-drawer-info-primary');
    const secondaryEl = document.getElementById('layer-drawer-info-secondary');
    if (!primaryEl || !secondaryEl) return;

    const stats = this.engine.getLayerStats ? this.engine.getLayerStats(idx) : { isRef: idx === 0, refCount: 0, chunks: 0, memKB: 0 };
    if (stats.isRef) {
      primaryEl.textContent = `REFS: ${stats.refCount}`;
      secondaryEl.textContent = 'LAYER 0';
    } else {
      const memStr = stats.memKB >= 1024 ? `${(stats.memKB / 1024).toFixed(1)}MB` : `${stats.memKB}KB`;
      primaryEl.textContent = `CHUNKS: ${stats.chunks} (${memStr})`;
      const tree = this.layerVersions?.trees?.get(idx);
      const verCount = tree && tree.nodes ? tree.nodes.size : 0;
      secondaryEl.textContent = `VER: ${verCount}`;
    }
  }

  syncLayerDrawerUI() {
    if (!this.engine) return;
    const layerIdx = this.engine.activeLayer ?? 0;
    const ls = this.engine.layerSettings?.[layerIdx];
    const layerName = this.engine.getLayerName ? this.engine.getLayerName(layerIdx) : `PAINT ${layerIdx}`;
    const opPct = ls && ls.opacity !== undefined ? Math.round(ls.opacity * 100) : 100;
    const layerBw = !!(ls && ls.bw);

    const titleEl = document.getElementById('layer-drawer-title');
    if (titleEl) titleEl.textContent = `LAYER // ${layerName}`;

    const nameInput = document.getElementById('input-layer-name');
    if (nameInput && document.activeElement !== nameInput) {
      nameInput.value = layerName;
    }

    const opacitySlider = document.getElementById('slider-layer-opacity');
    if (opacitySlider && document.activeElement !== opacitySlider) {
      opacitySlider.value = String(opPct);
    }
    const valEl = document.getElementById('val-layer-opacity');
    if (valEl) valEl.textContent = `${opPct}%`;

    const btnLayerBw = document.getElementById('btn-layer-bw-toggle');
    if (btnLayerBw) btnLayerBw.classList.toggle('active', layerBw);

    const btnCanvasBw = document.getElementById('btn-canvas-bw-toggle');
    if (btnCanvasBw) btnCanvasBw.classList.toggle('active', !!this.engine.valueCheck);

    this._updateLayerDrawerInfo(layerIdx);
  }

  _renderGiSkyboxList() {
    const list = document.getElementById('gi-skybox-list');
    if (!list || !this.giEngine) return;
    const all = this.giEngine.getAllSkyboxes();
    list.innerHTML = '';

    all.forEach(sky => {
      const card = document.createElement('div');
      card.className = 'gi-skybox-card' + (sky.id === this.giEngine.activeSkyboxId ? ' active' : '');
      card.dataset.skyboxId = sky.id;
      card.title = `${sky.num}. ${sky.name}`;

      const thumb = document.createElement('img');
      thumb.src = sky.dataUrl || sky.url;
      thumb.alt = sky.name;

      const scrim = document.createElement('span');
      scrim.className = 'gi-skybox-card-scrim';

      const name = document.createElement('span');
      name.className = 'gi-skybox-card-name';
      name.textContent = `${sky.num}. ${sky.name}`;

      const right = document.createElement('span');
      right.className = 'gi-skybox-card-right';
      const swatches = sky.stats?.swatches || sky.fallback?.swatches || [];
      swatches.slice(0, 4).forEach(hex => {
        const chip = document.createElement('i');
        chip.className = 'gi-skybox-chip';
        chip.style.backgroundColor = hex;
        right.appendChild(chip);
      });

      if (sky.custom) {
        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'gi-skybox-del';
        delBtn.textContent = '×';
        delBtn.title = 'Remove Custom Skybox';
        delBtn.onclick = (e) => {
          e.stopPropagation();
          this.giEngine?.removeCustomSkybox(sky.id);
          this._renderGiSkyboxList();
        };
        right.appendChild(delBtn);
      }

      card.append(thumb, scrim, name, right);
      card.onclick = () => {
        this.giEngine?.setActiveSkybox(sky.id);
      };
      list.appendChild(card);
    });
  }

  _updateGiSkyboxCardSwatches(entryId) {
    if (!entryId || !this.giEngine) return;
    const sky = this.giEngine.getSkyboxById(entryId);
    const list = document.getElementById('gi-skybox-list');
    if (!sky || !list) return;
    const card = list.querySelector(`.gi-skybox-card[data-skybox-id="${CSS.escape(entryId)}"]`);
    if (!card) return;
    const chips = card.querySelectorAll('.gi-skybox-chip');
    const swatches = sky.stats?.swatches || sky.fallback?.swatches || [];
    for (let i = 0; i < chips.length && i < swatches.length; i++) {
      chips[i].style.backgroundColor = swatches[i];
    }
  }

  _onGiChanged(meta = {}) {
    if (meta?.swatchesUpdated) {
      if (meta.entryId) {
        this._updateGiSkyboxCardSwatches(meta.entryId);
      } else {
        this._renderGiSkyboxList();
      }
    }
    this._syncGiDrawerUI();
    const shouldUpdatePalette = !!(
      meta?.toggled ||
      meta?.activeAffected ||
      (!meta || Object.keys(meta).length === 0)
    );
    if (!shouldUpdatePalette) return;

    this._renderPalette();
    if (!this.paletteStudio?._pickerDetachedFromAnchor) {
      const baseActive = this.palette.baseColors[this.palette.activeIndex] || this.palette.baseColors[0];
      const effActive = this.palette.getEffectiveHex(baseActive);
      this.setColor(effActive, { skipSave: true, baseHex: baseActive, detachedFromAnchor: false });
    }
    if (this.paletteStudio?.isOpen()) {
      this.paletteStudio.renderStudioDynamicSections({ includeHeavy: false });
    }
  }

  _applyHSV() {
    const rgb = hsvToRgb(this.hsv.h, this.hsv.s, this.hsv.v);
    const hex = rgbToHex(rgb.r, rgb.g, rgb.b);

    this.palette.setBaseColor(this.palette.activeIndex, hex);
    const effHex = this.palette.getEffectiveHex(hex);
    this.setColor(effHex, { baseHex: hex, detachedFromAnchor: false });
    this._renderPalette();
    this._updateColorUI({ pickerHex: hex, displayHex: effHex });
    this.palette.saveProjectPalette(this.currentProjectId);
    this.paletteStudio?.renderStudioDynamicSections();
  }

  _updateHSVFromHex(hex) {
    const rgb = hexToRgb(hex);
    this.hsv = rgbToHsv(rgb.r, rgb.g, rgb.b);
    this._updateColorUI({ pickerHex: hex, displayHex: this.engine?.brush?.color || hex });
  }

  _updateColorUI(opts = {}) {
    if (this.paletteStudio && this.paletteStudio._initialized) {
        const pickerTarget = opts.pickerHex || this.paletteStudio.getActivePickerHex() || this.engine?.brush?.color;
        this.paletteStudio.syncColorUI(pickerTarget, opts);
        return;
    }
    const svPicker = document.getElementById('sv-picker');
    const svCursor = svPicker?.querySelector('.sv-cursor');
    const hueSlider = document.getElementById('hue-slider');
    if (!svPicker || !svCursor || !hueSlider) return;

    const pureRgb = hsvToRgb(this.hsv.h, 100, 100);
    const pureHex = rgbToHex(pureRgb.r, pureRgb.g, pureRgb.b);
    svPicker.style.backgroundColor = pureHex;
    svCursor.style.left = `${this.hsv.s}%`;
    svCursor.style.top = `${100 - this.hsv.v}%`;
    hueSlider.value = this.hsv.h;
  }

  _updateBrushSettingsUI(tool) {
    if (!tool || this.activeTool !== tool) return;
    const settings = this._getActiveToolConfig(tool);
    const tipSettings = this.getCurrentTipSettings() || settings;
    const el = (id) => this._el(id);
    const setDisp = (id, disp) => {
        const node = el(id);
        if (node && node.style.display !== disp) {
            node.style.display = disp;
        }
        return node;
    };

    const isBrush = tool === TOOLS.BRUSH;
    const isSmudge = tool === TOOLS.SMUDGE;
    const isEraser = tool === TOOLS.ERASER;
    const isWire = tool === TOOLS.WIREFRAME;
    const isLiq = tool === TOOLS.LIQUIFY;
    const isFluid = tool === TOOLS.FLUID;
    const isAir = tool === TOOLS.AIR;
    const isSumi = tool === TOOLS.SUMI;
    const isDryMedia = tool === TOOLS.DRY;
    const isSumiOrDry = isSumi || isDryMedia;
    if (isDryMedia) {
        syncDrySettingsFromTip(tipSettings, true);
    } else if (isSumi) {
        syncSumiSettingsFromTip(tipSettings, this.engine);
    }
    if (isFluid) {
        syncOilSettingsFromTip(tipSettings);
    }
    const activeFluidMode = isFluid ? (tipSettings.fluidMode || oilSettings.mode || 'fluid') : 'fluid';
    const isClassicFluid = isFluid && activeFluidMode === 'fluid';
    const isOilFluid = isFluid && activeFluidMode !== 'fluid';
    const hasAdv = isBrush || isSmudge || isWire || isEraser || isFluid || isAir || isSumiOrDry;

    setDisp('height-control', isBrush ? 'block' : 'none');
    setDisp('oiliness-control', isBrush ? 'block' : 'none');
    setDisp('smudge-alpha-control', isSmudge ? 'block' : 'none');
    setDisp('smudge-pickup-control', isSmudge ? 'block' : 'none');
    setDisp('airbrush-control', (isBrush || isSmudge || isEraser) ? 'block' : 'none');
    setDisp('wire-density-control', isWire ? 'block' : 'none');
    setDisp('wire-range-control', isWire ? 'block' : 'none');
    setDisp('wire-min-dist-control', isWire ? 'block' : 'none');
    setDisp('air-tip-wetness-control', isAir ? 'block' : 'none');
    setDisp('air-tip-gravity-drip-control', isAir ? 'block' : 'none');
    setDisp('air-tip-pour-control', isAir ? 'block' : 'none');
    setDisp('fluid-tip-flow-control', isClassicFluid ? 'block' : 'none');
    setDisp('fluid-tip-pickup-control', isClassicFluid ? 'block' : 'none');
    setDisp('fluid-tip-depth-control', isClassicFluid ? 'block' : 'none');
    setDisp('oil-spatula-hold-control', (isFluid && activeFluidMode === 'spatula') ? 'block' : 'none');
    setDisp('oil-spatula-push-control', (isFluid && activeFluidMode === 'spatula') ? 'block' : 'none');
    setDisp('sumi-span-control', isSumi ? 'block' : 'none');
    setDisp('sumi-bristles-control', isSumiOrDry ? 'block' : 'none');
    const bristlesLbl = el('lbl-sumi-bristles');
    if (bristlesLbl && isSumiOrDry) bristlesLbl.innerText = isDryMedia ? 'GRAINS' : 'BRISTLES';
    const bristlesInput = el('brush-sumi-bristles');
    if (bristlesInput && isSumiOrDry) bristlesInput.max = isDryMedia ? '96' : '48';
    setDisp('sumi-split-control', isSumi ? 'block' : 'none');
    setDisp('dry-randomness-control', isDryMedia ? 'block' : 'none');
    setDisp('dry-load-control', isDryMedia ? 'block' : 'none');
    setDisp('dry-tooth-control', isDryMedia ? 'block' : 'none');
    setDisp('oil-row-impasto', (isOilFluid && activeFluidMode !== 'scraper') ? 'block' : 'none');
    setDisp('oil-row-load', (isOilFluid && activeFluidMode === 'oil') ? 'block' : 'none');
    setDisp('oil-row-clumps', (isOilFluid && activeFluidMode !== 'spatula' && activeFluidMode !== 'scraper') ? 'block' : 'none');
    setDisp('oil-row-clump-size', (isOilFluid && activeFluidMode !== 'spatula' && activeFluidMode !== 'scraper') ? 'block' : 'none');

    setDisp('control-opacity', (isLiq || isSumiOrDry) ? 'none' : 'block');
    setDisp('control-flow', isSumiOrDry ? 'none' : 'block');
    const flowLbl = el('lbl-flow');
    if (flowLbl) flowLbl.innerText = isLiq ? 'STRENGTH' : 'FLOW';

    setDisp('control-falloff', isLiq ? 'block' : 'none');
    setDisp('control-liquify-quality', isLiq ? 'block' : 'none');
    setDisp('control-fluidity', isClassicFluid ? 'block' : 'none');
    setDisp('control-bristles', isClassicFluid ? 'block' : 'none');
    setDisp('btn-advanced-brush', hasAdv ? 'block' : 'none');

    setDisp('cat-pressure', hasAdv ? 'block' : 'none');
    setDisp('group-fluid-pressure-height', isClassicFluid ? '' : 'none');
    setDisp('group-air-pressure-flow', isAir ? '' : 'none');
    setDisp('cat-jitter', (isBrush || isSmudge || isWire || isEraser || isAir || isFluid) ? 'block' : 'none');
    setDisp('group-jitter-hue', (isSmudge || isEraser) ? 'none' : '');
    setDisp('cat-smudge', (isBrush || isSmudge) ? 'block' : 'none');
    setDisp('cat-wireframe', 'none');
    setDisp('cat-fluid', isClassicFluid ? 'block' : 'none');
    setDisp('cat-oil', isOilFluid ? 'block' : 'none');
    setDisp('cat-air', isAir ? 'block' : 'none');
    setDisp('cat-sumi-brush', isSumi ? 'block' : 'none');
    setDisp('cat-sumi-paper', isSumi ? 'block' : 'none');
    setDisp('cat-dry-media', isDryMedia ? 'block' : 'none');
    setDisp('cat-speed-tuning', hasAdv ? 'block' : 'none');

    if (!this._advTitleEl) this._advTitleEl = document.querySelector('#panel-advanced-brush .panel-title');
    if (this._advTitleEl) {
        this._advTitleEl.innerText = isEraser
            ? 'ADVANCED ERASER'
            : (isOilFluid ? 'ADVANCED OIL PAINT' : (isFluid ? 'ADVANCED FLUID' : (isAir ? 'ADVANCED WATERCOLOR' : (isDryMedia ? 'ADVANCED DRY MEDIA' : (isSumi ? 'ADVANCED SUMI-E' : 'ADVANCED BRUSH')))));
    }

    const getVal = (key, defaultVal) => (tipSettings[key] !== undefined ? tipSettings[key] : defaultVal);
    const setValSlider = (sliderId, valId, v, formatter) => {
        const s = el(sliderId);
        if (!s) return;
        s.value = v;
        const lbl = valId ? el(valId) : null;
        if (lbl) lbl.innerText = formatter ? formatter(v) : String(v);
    };

    // Common Size / Flow / Opacity
    const mappedSize = this._mapSizeToSlider(tipSettings.size);
    const sizeInput = el('brush-size');
    if (sizeInput) sizeInput.value = mappedSize;
    const sizeValEl = el('size-val');
    if (sizeValEl) sizeValEl.innerText = tipSettings.size;

    const touchSizeInput = el('touch-brush-size');
    if (touchSizeInput) touchSizeInput.value = mappedSize;
    const touchSizeRangeVal = el('touch-size-val');
    if (touchSizeRangeVal) touchSizeRangeVal.innerText = tipSettings.size;

    if (!isLiq && !isSumiOrDry) {
        setValSlider('brush-opacity', 'opacity-val', tipSettings.opacity * 100, (v) => `${Math.round(v)}%`);
    }
    if (!isSumiOrDry) {
        setValSlider('brush-flow', 'flow-val', tipSettings.flow * 100, (v) => `${Math.round(v)}%`);
    }

    // Tool-specific primary controls (skip hidden tools completely)
    if (isLiq) {
        setValSlider('brush-falloff', 'falloff-val', (tipSettings.falloff ?? 0.50) * 100, (v) => `${Math.round(v)}%`);
        const liqQualEl = el('brush-liquify-quality');
        if (liqQualEl) {
            const qModeNames = { 1: 'FAST', 2: 'CRISP', 3: 'ULTRA' };
            const qVal = Math.max(1, Math.min(3, parseInt(tipSettings.liquifyQuality ?? 2, 10) || 2));
            liqQualEl.value = qVal;
            const liqQualDisplay = el('liquify-quality-val');
            if (liqQualDisplay) liqQualDisplay.innerText = qModeNames[qVal] || 'CRISP';
        }
    }

    if (isBrush || isSmudge || isEraser) {
        if (isBrush) {
            setValSlider('brush-height', 'height-val', (tipSettings.paintHeight || 0) * 100, (v) => `${Math.round(v)}%`);
            setValSlider('brush-oiliness', 'oiliness-val', (tipSettings.oiliness ?? 0.5) * 100, (v) => `${Math.round(v)}%`);
        }
        setValSlider('brush-airbrush', 'airbrush-val', (tipSettings.airbrush || 0) * 100, (v) => `${Math.round(v)}%`);

        if (isSmudge) {
            const smudgeAlphaEl = el('brush-smudge-alpha');
            if (smudgeAlphaEl) {
                const isAlphaOn = (tipSettings.smudgeAlpha !== undefined) ? !!tipSettings.smudgeAlpha : true;
                smudgeAlphaEl.value = isAlphaOn ? 1 : 0;
                const valEl = el('smudge-alpha-val');
                if (valEl) valEl.innerText = isAlphaOn ? 'ON' : 'OFF';
            }
            setValSlider('brush-smudge-pickup', 'smudge-pickup-val', tipSettings.smudgePickup ?? 2.0, (v) => v.toFixed(1));
            setValSlider('adv-smudge-flow-boost', 'adv-smudge-flow-boost-val', getVal('smudgeFlowBoost', 1.0), (v) => v.toFixed(1));
        }
    }

    if (hasAdv) {
        setValSlider('speed-size', 's-size-val', tipSettings.speedSize, (v) => String(Math.round(v)));
        setValSlider('speed-opacity', 's-opac-val', tipSettings.speedOpacity, (v) => String(Math.round(v)));
        setDisp('s-val-container', (isSmudge || isEraser) ? 'none' : '');
        setDisp('s-hue-container', (isSmudge || isEraser) ? 'none' : '');
        setValSlider('speed-value', 's-val-val', tipSettings.speedValue, (v) => String(Math.round(v)));
        setValSlider('speed-hue', 's-hue-val', tipSettings.speedHue, (v) => String(Math.round(v)));

        setDisp('s-height-container', isFluid ? '' : 'none');
        if (isFluid) {
            setValSlider('speed-height', 's-height-val', tipSettings.speedHeight ?? 0, (v) => String(Math.round(v)));
        }

        setDisp('s-water-container', (isAir || isSumi) ? '' : 'none');
        const sWaterLbl = el('lbl-s-water');
        if (sWaterLbl) {
            sWaterLbl.innerText = isAir ? 'S-FLOW' : 'S-WATER';
            sWaterLbl.title = isAir ? 'Speed Flow Sensitivity' : 'Speed Water Sensitivity';
        }
        if (isAir || isSumi) {
            setValSlider('speed-water', 's-water-val', tipSettings.speedWater ?? (isSumi ? -45 : 0), (v) => String(Math.round(v)));
        }

        setDisp('s-grip-container', isDryMedia ? '' : 'none');
        if (isDryMedia) {
            setValSlider('speed-grip', 's-grip-val', tipSettings.speedGrip ?? 0, (v) => String(Math.round(v)));
        }

        setDisp('max-water-container', isSumi ? '' : 'none');
        if (isSumi) {
            const mMode = getVal('sumiMode', 'draw');
            const maxWKey = mMode === 'eraser' ? 'sumiEraserMaxWater' : 'sumiMaxWater';
            setValSlider('sumi-max-water', 'max-water-val', getVal(maxWKey, 100), (v) => `${Math.round(v)}%`);
        }

        setValSlider('adv-brush-sharpen', 'adv-brush-sharpen-val', getVal('brushSharpen', 0.0), (v) => v.toFixed(2));
        setDisp('group-brush-spacing', isSumiOrDry ? 'none' : '');
        setDisp('group-sumi-pressure-gate', isSumi ? '' : 'none');
        if (!isSumiOrDry) {
            const spacingVal = getVal('spacing', 0.05);
            const spacingEl = el('settings-brush-spacing');
            if (spacingEl) spacingEl.value = spacingVal;
            const spacingValEl = el('brush-spacing-val');
            if (spacingValEl) spacingValEl.innerText = `${(parseFloat(spacingVal) * 100).toFixed(1)}%`;
        }

        const pressureEnable = el('settings-pressure-enable');
        if (pressureEnable) pressureEnable.checked = getVal('pressureEnabled', true);

        const isOilSub = (tool === TOOLS.FLUID && oilSettings && oilSettings.mode && oilSettings.mode !== 'fluid');
        const pressureOpacityLbl = el('lbl-pressure-opacity');
        if (pressureOpacityLbl) {
            pressureOpacityLbl.innerText = isDryMedia
                ? 'AFFECTED TOOTH CATCH'
                : (isSumi ? 'AFFECTED INK CONC.' : (isOilSub ? 'PRESSURE CRUSH' : 'AFFECTED OPACITY'));
            pressureOpacityLbl.title = isDryMedia
                ? 'How strongly pen pressure increases paper tooth catch and pigment pickup (0.0 = constant, 1.0 = proportional, 2.0 = steep light-to-heavy)'
                : '';
        }

        const defOpInf = (isSmudge || isWire || isSumi || (isFluid && activeFluidMode === 'fluid')) ? 0.0 : 1.0;
        setValSlider('settings-pressure-opacity-influence', 'pressure-opacity-val', getVal('pressureOpacityInfluence', defOpInf), (v) => v.toFixed(1));
        setValSlider('settings-pressure-size-influence', 'pressure-size-val', getVal('pressureSizeInfluence', 1.0), (v) => v.toFixed(1));
        setValSlider('adv-speed-max', 'adv-speed-max-val', getVal('speedMax', 5.0), (v) => v.toFixed(1));
    }

    if (hasAdv && !isSumiOrDry) {
        const jSizeVal = getVal('jitterSize', 0);
        const jitterSize = el('settings-jitter-size');
        if (jitterSize) {
            jitterSize.value = this._mapPrecisionToSlider(jSizeVal, 100);
            const valEl = el('jitter-size-val');
            if (valEl) valEl.innerText = `${jSizeVal}%`;
        }
        const jAngleVal = getVal('jitterAngle', 0);
        const jitterAngle = el('settings-jitter-angle');
        if (jitterAngle) {
            jitterAngle.value = this._mapPrecisionToSlider(jAngleVal, 180);
            const valEl = el('jitter-angle-val');
            if (valEl) valEl.innerText = `${jAngleVal}°`;
        }
        const jPosVal = getVal('jitterPos', 0);
        const jitterPos = el('settings-jitter-pos');
        if (jitterPos) {
            jitterPos.value = this._mapPrecisionToSlider(jPosVal, 200);
            const valEl = el('jitter-pos-val');
            if (valEl) valEl.innerText = `${jPosVal}%`;
        }
        const jHueVal = getVal('jitterHue', 0);
        const jitterHue = el('settings-jitter-hue');
        if (jitterHue) {
            jitterHue.value = this._mapPrecisionToSlider(jHueVal, 100);
            const valEl = el('jitter-hue-val');
            if (valEl) valEl.innerText = `${jHueVal}%`;
        }
    }

    if (isWire) {
        setValSlider('adv-wire-density', 'adv-wire-density-val', getVal('wireDensity', 30), (v) => String(v));
        setValSlider('adv-wire-range', 'adv-wire-range-val', getVal('wireRange', 4.0), (v) => v.toFixed(1));
        setValSlider('adv-wire-min-dist', 'adv-wire-min-dist-val', getVal('wireMinDist', 0.5), (v) => v.toFixed(1));
    }

    if (isAir) {
        const syncAirUi = (elId, valId, key, defVal) => {
            const val = getVal(key, defVal);
            setValSlider(elId, valId, val, (v) => `${v}%`);
            if (this.engine?.brush) this.engine.brush[key] = val;
        };
        syncAirUi('adv-air-wetness', 'adv-air-wetness-val', 'airWetness', 100);
        syncAirUi('adv-air-stream', 'adv-air-stream-val', 'airStreamFlow', 100);
        syncAirUi('adv-air-bloom', 'adv-air-bloom-val', 'airBloom', 50);
        syncAirUi('adv-air-edge', 'adv-air-edge-val', 'airEdge', 30);
        syncAirUi('adv-air-granulation', 'adv-air-granulation-val', 'airGranulation', 30);

        const airBackrunOn = !!getVal('airBackrunEnabled', false);
        const chkAirBackrun = el('chk-air-backruns');
        if (chkAirBackrun) chkAirBackrun.checked = airBackrunOn;
        syncAirUi('adv-air-backrun', 'adv-air-backrun-val', 'airBackrun', 55);
        const sliderAirBackrun = el('adv-air-backrun');
        if (sliderAirBackrun) sliderAirBackrun.style.opacity = airBackrunOn ? '1' : '0.45';
        if (this.engine?.brush) this.engine.brush.airBackrunEnabled = airBackrunOn;

        const dripVal = getVal('airGravityDrip', 0);
        syncAirUi('adv-air-gravity-drip', 'adv-air-gravity-drip-val', 'airGravityDrip', 0);
        syncAirUi('adv-air-water-tension', 'adv-air-water-tension-val', 'airWaterTension', 55);
        const sliderAirTension = el('adv-air-water-tension');
        if (sliderAirTension) sliderAirTension.style.opacity = dripVal > 0 ? '1' : '0.45';

        const airPourVal = getVal('airTipPour', 100);
        setValSlider('adv-air-tip-pour', 'adv-air-tip-pour-val', airPourVal, (v) => `${Math.round(v)}%`);
        setValSlider('slider-air-tip-pour', 'air-tip-pour-val', airPourVal, (v) => `${Math.round(v)}%`);

        const btnDraw = el('btn-air-mode-draw');
        const btnMix = el('btn-air-mode-mix');
        const btnPour = el('btn-air-mode-pour');
        if (btnDraw && btnMix && btnPour) {
            btnDraw.classList.toggle('active-btn', airPourVal <= 12);
            btnMix.classList.toggle('active-btn', airPourVal > 12 && airPourVal < 65);
            btnPour.classList.toggle('active-btn', airPourVal >= 65);
        }

        const airFollow = el('adv-air-follow-stroke');
        if (airFollow) airFollow.checked = !!getVal('airFollowStroke', false);
        setValSlider('adv-air-tip-angle', 'adv-air-tip-angle-val', getVal('airTipAngle', 0), (v) => `${Math.round(v)}°`);
        syncAirUi('adv-air-tip-hardness', 'adv-air-tip-hardness-val', 'airTipHardness', 55);
        syncAirUi('adv-air-pressure-flow', 'adv-air-pressure-flow-val', 'airPressureFlow', 35);

        const airUseH = !!getVal('airUseHeightmap', false);
        const rawAirHSrc = getVal('airHeightSource', 'surface');
        const airHSrc = (rawAirHSrc === 'layer' || rawAirHSrc === 'composite') ? rawAirHSrc : 'surface';
        const airHSrcLbl = airHSrc === 'composite' ? 'COMPOSITE' : (airHSrc === 'layer' ? 'LAYER' : 'SURFACE');
        const chkAirH = el('chk-air-use-heightmap');
        const advChkAirH = el('adv-air-use-heightmap');
        const btnAirSrc = el('btn-air-height-source');
        const advBtnAirSrc = el('adv-air-height-source');
        if (chkAirH) chkAirH.checked = airUseH;
        if (advChkAirH) advChkAirH.checked = airUseH;
        if (btnAirSrc) { btnAirSrc.innerText = airHSrcLbl; btnAirSrc.style.opacity = airUseH ? '1' : '0.45'; }
        if (advBtnAirSrc) { advBtnAirSrc.innerText = airHSrcLbl; advBtnAirSrc.style.opacity = airUseH ? '1' : '0.45'; }
        if (this.engine?.brush) {
            this.engine.brush.airUseHeightmap = airUseH;
            this.engine.brush.airHeightSource = airHSrc;
        }
    }

    if (isFluid) {
        const syncFluidUiSlider = (elId, valId, key, defVal, unit = '%') => {
            setValSlider(elId, valId, getVal(key, defVal), (v) => `${Math.round(v)}${unit}`);
        };
        syncFluidUiSlider('slider-fluidity', 'val-fluidity', 'fluidity', 80);
        syncFluidUiSlider('slider-bristles', 'val-bristles', 'bristles', 10, '');
        syncFluidUiSlider('slider-fluid-flow', 'val-fluid-flow', 'fluidFlow', 100);
        syncFluidUiSlider('slider-fluid-vortex', 'val-fluid-vortex', 'fluidVortex', 8);
        syncFluidUiSlider('slider-fluid-turb', 'val-fluid-turb', 'fluidTurb', 8);
        syncFluidUiSlider('slider-fluid-retention', 'val-fluid-retention', 'fluidRetention', 80);
        syncFluidUiSlider('slider-fluid-pickup', 'val-fluid-pickup', 'fluidPickup', 80);
        syncFluidUiSlider('slider-fluid-depth', 'val-fluid-depth', 'fluidDepth', 30);
        syncFluidUiSlider('slider-fluid-height-shield', 'val-fluid-height-shield', 'fluidHeightShield', 65);
        syncFluidUiSlider('slider-fluid-gloss', 'val-fluid-gloss', 'fluidGloss', 100);

        const chkShading = el('chk-surface-shading');
        if (chkShading) chkShading.checked = getVal('fluidShading', true);
        const chkFollow = el('adv-fluid-follow-stroke');
        if (chkFollow) chkFollow.checked = !!getVal('fluidFollowStroke', false);
        syncFluidUiSlider('adv-fluid-tip-angle', 'adv-fluid-tip-angle-val', 'fluidTipAngle', 0, '°');
        syncFluidUiSlider('adv-fluid-bristle-contrast', 'adv-fluid-bristle-contrast-val', 'fluidBristleContrast', 65);
        syncFluidUiSlider('adv-fluid-bleed', 'adv-fluid-bleed-val', 'fluidBleed', 50);
        syncFluidUiSlider('adv-fluid-tip-hardness', 'adv-fluid-tip-hardness-val', 'fluidTipHardness', 50);
        syncFluidUiSlider('adv-fluid-pressure-flow', 'adv-fluid-pressure-flow-val', 'fluidPressureFlow', 35);
        syncFluidUiSlider('adv-fluid-pressure-height', 'adv-fluid-pressure-height-val', 'fluidPressureHeight', 0);

        // Oil Paint (Subtools 2..5) UI Sync (each subtool reads strictly from its own isolated bucket)
        const isBlenderMode = activeFluidMode === 'blender';
        const isKnifeMode = activeFluidMode === 'spatula';
        const isScraperMode = activeFluidMode === 'scraper';
        syncFluidUiSlider('slider-oil-load', 'val-oil-load', 'oilLoadSpan', 750, 'px');
        const impSlider = el('slider-oil-impasto');
        if (impSlider) {
            impSlider.min = isBlenderMode ? '-50' : '0';
            impSlider.max = isBlenderMode ? '50' : '100';
            impSlider.step = '1';
            impSlider.classList.toggle('s-range', isBlenderMode);
        }
        const impResetBtn = el('btn-reset-oil-impasto');
        if (impResetBtn) {
            impResetBtn.style.display = isBlenderMode ? 'inline-flex' : 'none';
        }
        if (isBlenderMode) {
            setValSlider('slider-oil-impasto', 'val-oil-impasto', getVal('oilImpasto', 0), (v) => {
                const r = Math.round(v);
                return `${r > 0 ? '+' : ''}${r}%`;
            });
        } else {
            syncFluidUiSlider('slider-oil-impasto', 'val-oil-impasto', 'oilImpasto', 75);
        }
        syncFluidUiSlider('slider-oil-viscosity', 'val-oil-viscosity', 'oilViscosity', isBlenderMode ? 65 : 70);
        syncFluidUiSlider('slider-oil-pickup', 'val-oil-pickup', 'oilPickup', isBlenderMode ? 75 : 55);
        syncFluidUiSlider('slider-oil-clumps', 'val-oil-clumps', 'oilClumps', isBlenderMode ? 24 : 22, '');
        syncFluidUiSlider('slider-oil-clump-size', 'val-oil-clump-size', 'oilClumpSize', 100);
        syncFluidUiSlider(
            'slider-oil-pressure-crush',
            'val-oil-pressure-crush',
            'oilPressureCrush',
            isBlenderMode ? 60 : (isKnifeMode ? 85 : 65)
        );
        syncFluidUiSlider('slider-oil-gloss', 'val-oil-gloss', 'oilGloss', isScraperMode ? 0 : (isBlenderMode ? 45 : 85));
        syncFluidUiSlider('slider-oil-furrow', 'val-oil-furrow', 'oilFurrowDepth', isBlenderMode ? 55 : 42);
        syncFluidUiSlider('slider-oil-hair-contrast', 'val-oil-hair-contrast', 'oilHairContrast', isBlenderMode ? 55 : 48);
        syncFluidUiSlider('slider-oil-tip-hardness', 'val-oil-tip-hardness', 'oilTipHardness', isBlenderMode ? 55 : 75);
        syncFluidUiSlider('slider-oil-tip-angle', 'val-oil-tip-angle', 'oilTipAngle', 0, '°');
        syncFluidUiSlider('slider-oil-height-shield', 'val-oil-height-shield', 'fluidHeightShield', 65);
        const holdVal = Math.max(0, Math.min(10, Math.round(getVal('oilSpatulaHold', 0))));
        setValSlider('slider-oil-spatula-hold', 'val-oil-spatula-hold', holdVal, (v) => (v <= 0 ? 'AUTO CLEAN' : `${Math.round(v)}x`));
        syncFluidUiSlider('slider-oil-spatula-push', 'val-oil-spatula-push', 'oilSpatulaPush', 10);
        syncFluidUiSlider('slider-oil-spatula-spread', 'val-oil-spatula-spread', 'oilSpatulaSpread', 0);
        const spreadBarEl = el('slider-oil-spatula-spread');
        if (spreadBarEl) {
            const spV = Math.max(0, Math.min(100, Math.round(getVal('oilSpatulaSpread', 0))));
            spreadBarEl.style.setProperty('--fill', `${spV}%`);
        }

        const chkOilStack = el('chk-oil-stack');
        if (chkOilStack) chkOilStack.checked = getVal('oilStackHeight', true);
        const chkOilFollow = el('chk-oil-follow-stroke');
        if (chkOilFollow) chkOilFollow.checked = !!getVal('oilFollowStroke', false);
        const chkOilShading = el('chk-oil-shading');
        if (chkOilShading) chkOilShading.checked = getVal('fluidShading', true);
        const chkOilPhys = el('chk-oil-physical-mix');
        if (chkOilPhys && this.engine) chkOilPhys.checked = (this.engine.physicalColorMix !== false);
        const chkOilDeplete = el('chk-oil-deplete');
        if (chkOilDeplete) chkOilDeplete.checked = getVal('oilDeplete', true);
        const btnOilAutoReload = el('btn-oil-auto-reload');
        if (btnOilAutoReload) {
            const autoLoad = getVal('oilAutoReload', true);
            btnOilAutoReload.classList.toggle('active-btn', !!autoLoad);
            btnOilAutoReload.innerText = isBlenderMode
                ? (autoLoad ? 'AUTO WRING' : 'HOLD PAINT')
                : (isKnifeMode
                    ? (autoLoad ? 'AUTO CLEAN' : 'HOLD PAINT')
                    : (autoLoad ? 'AUTO LOAD' : 'MANUAL LOAD'));
        }
        updateOilSubtoolUI(activeFluidMode, this.engine);
    }

    if (isSumi) {
        const syncSumiSlider = (elId, valId, key, defVal, unit = '%') => {
            setValSlider(elId, valId, getVal(key, defVal), (v) => `${Math.round(v)}${unit}`);
        };
        const activeSumiMode = getVal('sumiMode', 'draw');
        const isSumiEraser = activeSumiMode === 'eraser';
        syncSumiSlider('brush-sumi-span', 'sumi-span-val', isSumiEraser ? 'sumiEraserSpan' : 'sumiSpan', 550, 'px');
        syncSumiSlider('brush-sumi-bristles', 'sumi-bristles-val', isSumiEraser ? 'sumiEraserBristles' : 'sumiBristles', 28, '');
        syncSumiSlider('brush-sumi-split', 'sumi-split-val', isSumiEraser ? 'sumiEraserSplit' : 'sumiSplit', 48, '%');
        const inkKey = activeSumiMode === 'water' ? 'sumiInkAffection' : (isSumiEraser ? 'sumiEraserInk' : 'sumiInk');
        const inkDef = activeSumiMode === 'water' ? 35 : (isSumiEraser ? 85 : 78);
        const watKey = activeSumiMode === 'water' ? 'sumiWaterWash' : (isSumiEraser ? 'sumiEraserWater' : 'sumiWater');
        const watDef = activeSumiMode === 'water' ? 75 : (isSumiEraser ? 25 : 65);
        const bleedKey = activeSumiMode === 'water' ? 'sumiBleedWater' : (isSumiEraser ? 'sumiBleedEraser' : 'sumiBleed');
        const bleedFallback = activeSumiMode === 'water' ? getVal('sumiBleed', 50) : 50;
        syncSumiSlider('slider-sumi-ink', 'val-sumi-ink', inkKey, inkDef, '%');
        syncSumiSlider('slider-sumi-water', 'val-sumi-water', watKey, watDef, '%');
        syncSumiSlider('slider-sumi-bleed', 'val-sumi-bleed', bleedKey, bleedFallback, '%');
        syncSumiSlider('adv-sumi-stiffness', 'adv-sumi-stiffness-val', 'sumiStiffness', 60, '%');
        syncSumiSlider('adv-sumi-glue', 'adv-sumi-glue-val', 'sumiGlue', 42, '%');
        syncSumiSlider('adv-sumi-warmth', 'adv-sumi-warmth-val', 'sumiWarmth', 0, '');
        const sumiColorMode = getVal('sumiColorMode', 'rgb') === 'km' ? 'km' : 'rgb';
        const btnKm = el('btn-sumi-color-km');
        const btnRgb = el('btn-sumi-color-rgb');
        if (btnKm) btnKm.classList.toggle('active-btn', sumiColorMode === 'km');
        if (btnRgb) btnRgb.classList.toggle('active-btn', sumiColorMode === 'rgb');
        const warmthGroup = el('adv-sumi-warmth-group');
        const warmthInput = el('adv-sumi-warmth');
        const warmthValEl = el('adv-sumi-warmth-val');
        if (warmthGroup) warmthGroup.style.opacity = sumiColorMode === 'rgb' ? '0.4' : '1';
        if (warmthInput) warmthInput.disabled = sumiColorMode === 'rgb';
        if (warmthValEl && sumiColorMode === 'rgb') warmthValEl.innerText = 'OFF (RGB)';
        syncSumiSlider('adv-sumi-evaporation', 'adv-sumi-evaporation-val', 'sumiEvaporation', 28, '%');
        syncSumiSlider('adv-sumi-capillarity', 'adv-sumi-capillarity-val', 'sumiCapillarity', 62, '%');
        syncSumiSlider('adv-sumi-backrun', 'adv-sumi-backrun-val', 'sumiBackrun', 68, '%');
        syncSumiSlider('adv-sumi-turbulence', 'adv-sumi-turbulence-val', 'sumiTurbulence', 15, '%');
        syncSumiSlider('adv-sumi-soot-snag', 'adv-sumi-soot-snag-val', 'sumiSootSnag', 55, '%');
        syncSumiSlider('adv-sumi-tip-angle', 'adv-sumi-tip-angle-val', 'sumiTipAngle', 0, '°');
        syncSumiSlider('adv-sumi-pressure-flow', 'adv-sumi-pressure-flow-val', 'sumiPressureFlow', 35, '%');
        syncSumiSlider('adv-sumi-pressure-gate', 'adv-sumi-pressure-gate-val', 'sumiPressureGate', 20, '%');

        const chkSumiDeplete = el('adv-sumi-deplete');
        if (chkSumiDeplete) chkSumiDeplete.checked = getVal('sumiDeplete', true);
        const chkSumiSplit = el('adv-sumi-split-enabled');
        if (chkSumiSplit) chkSumiSplit.checked = getVal('sumiSplitEnabled', true);
        const chkSumiTilt = el('adv-sumi-tilt');
        if (chkSumiTilt) chkSumiTilt.checked = getVal('sumiTilt', true);
        const chkSumiFollow = el('adv-sumi-follow-stroke');
        if (chkSumiFollow) chkSumiFollow.checked = !!getVal('sumiFollowStroke', false);

        const sumiUseH = !!getVal('sumiUseHeightmap', false);
        const rawSumiHSrc = getVal('sumiHeightSource', 'surface');
        const sumiHSrc = (rawSumiHSrc === 'layer' || rawSumiHSrc === 'composite') ? rawSumiHSrc : 'surface';
        const sumiHSrcLbl = sumiHSrc === 'composite' ? 'COMPOSITE' : (sumiHSrc === 'layer' ? 'LAYER' : 'SURFACE');
        const chkSumiH = el('chk-sumi-use-heightmap');
        const advChkSumiH = el('adv-sumi-use-heightmap');
        const btnSumiSrc = el('btn-sumi-height-source');
        const advBtnSumiSrc = el('adv-sumi-height-source');
        if (chkSumiH) chkSumiH.checked = sumiUseH;
        if (advChkSumiH) advChkSumiH.checked = sumiUseH;
        if (btnSumiSrc) { btnSumiSrc.innerText = sumiHSrcLbl; btnSumiSrc.style.opacity = sumiUseH ? '1' : '0.45'; }
        if (advBtnSumiSrc) { advBtnSumiSrc.innerText = sumiHSrcLbl; advBtnSumiSrc.style.opacity = sumiUseH ? '1' : '0.45'; }
        if (this.engine?.brush) {
            this.engine.brush.sumiUseHeightmap = sumiUseH;
            this.engine.brush.sumiHeightSource = sumiHSrc;
        }

        const btnAutoDip = el('btn-sumi-auto-redip');
        if (btnAutoDip) {
            const autoDip = getVal('sumiAutoReDip', true);
            btnAutoDip.classList.toggle('active-btn', !!autoDip);
            btnAutoDip.innerText = autoDip ? 'AUTO DIP' : 'MANUAL DIP';
        }
        const sumiQual = Math.max(1, Math.min(3, parseInt(getVal('sumiQuality', 3), 10) || 3));
        const sqNames = { 1: 'FAST 1/2', 2: 'CRISP 3/4', 3: 'FULL 1:1' };
        const sqValEl = el('val-sumi-quality');
        if (sqValEl) sqValEl.innerText = sqNames[sumiQual] || 'FULL 1:1';
        const advSqEl = el('adv-sumi-quality');
        if (advSqEl) advSqEl.value = sumiQual;
        const advSqValEl = el('adv-sumi-quality-val');
        if (advSqValEl) advSqValEl.innerText = sqNames[sumiQual] || 'FULL 1:1';
        for (let qi = 1; qi <= 3; qi++) {
            const qb = el(`btn-sumi-q-${qi}`);
            if (qb) qb.classList.toggle('active-btn', qi === sumiQual);
        }
        if (this.engine?.brush) {
            this.engine.brush.sumiQuality = sumiQual;
        }
        const sumiPause = !!getVal('sumiPauseWhilePainting', false);
        const chkSumiPause = el('chk-sumi-pause-paint');
        const advChkSumiPause = el('adv-sumi-pause-paint');
        if (chkSumiPause) chkSumiPause.checked = sumiPause;
        if (advChkSumiPause) advChkSumiPause.checked = sumiPause;
        if (this.engine?.brush) {
            this.engine.brush.sumiPauseWhilePainting = sumiPause;
        }
        updateSumiSubtoolUI(getVal('sumiMode', 'draw'));
        updateDryMediaUI(this);
    }

    if (isDryMedia) {
        const dryUseH = !!getVal('sumiUseHeightmap', false);
        const rawDryHSrc = getVal('sumiHeightSource', 'surface');
        const dryHSrc = (rawDryHSrc === 'layer' || rawDryHSrc === 'composite') ? rawDryHSrc : 'surface';
        if (this.engine?.brush) {
            this.engine.brush.sumiUseHeightmap = dryUseH;
            this.engine.brush.sumiHeightSource = dryHSrc;
        }
        setValSlider('brush-sumi-bristles', 'sumi-bristles-val', Math.min(96, Math.max(8, getVal('sumiBristles', 24))), (v) => `${Math.round(v)}`);
        setValSlider('slider-dry-randomness', 'val-dry-randomness', getVal('dryRandomness', 28), (v) => `${Math.round(v)}%`);
        updateDryMediaUI(this);
    }

    // Active tip label badge for visible panel
    let tipBadge = 'MAIN #1';
    if (this.tipManager) {
        if (this.tipManager.activeBankIndex >= 0) {
            tipBadge = `MAIN #${this.tipManager.activeBankIndex + 1}`;
        } else if (this.tipManager.activeGeneratedIndex >= 0) {
            tipBadge = `GEN #${this.tipManager.activeGeneratedIndex + 1}`;
        }
    }
    const advTipLbl = el('adv-active-tip-label');
    if (advTipLbl) advTipLbl.innerText = `TIP: ${tipBadge}`;
    if (isFluid) {
        const fldTipLbl = el('fluid-active-tip-label');
        if (fldTipLbl) fldTipLbl.innerText = tipBadge;
    } else if (isAir) {
        const airTipLbl = el('air-active-tip-label');
        if (airTipLbl) airTipLbl.innerText = tipBadge;
    }
  }

  getCurrentTipSettings() {
    if (!this.activeTool) return null;
    let bankIdx = 0;
    let genIdx = -1;
    if (this.tipManager) {
        bankIdx = this.tipManager.activeBankIndex;
        genIdx = this.tipManager.activeGeneratedIndex;
    }
    if (bankIdx < 0 && genIdx < 0) {
        bankIdx = 0;
    }
    const tipId = bankIdx >= 0 ? `main-${bankIdx}` : `gen-${genIdx}`;

    const isFluidTool = (this.activeTool === TOOLS.FLUID);
    const activeFluidMode = isFluidTool ? this._getFluidSubtoolMode() : 'fluid';
    const isDryTool = (this.activeTool === TOOLS.DRY);
    const activeDryKey = isDryTool ? this._getDrySubtoolKey() : 'charcoal';
    const isSumiTool = (this.activeTool === TOOLS.SUMI);
    const activeSumiMode = isSumiTool ? this._getSumiSubtoolMode() : 'draw';
    const settings = this._getActiveToolConfig(this.activeTool);
    if (!settings) return null;

    if (!settings.tips) settings.tips = {};
    if (!settings.tips[tipId]) {
        settings.tips[tipId] = {
            size: settings.size ?? 40,
            opacity: settings.opacity ?? 1.0,
            flow: settings.flow ?? 1.0,
            falloff: settings.falloff ?? 0.50,
            liquifyQuality: settings.liquifyQuality ?? 2,
            speedSize: settings.speedSize ?? 15,
            speedOpacity: settings.speedOpacity ?? 10,
            speedValue: settings.speedValue ?? -20,
            speedHue: settings.speedHue ?? -50,
            speedHeight: settings.speedHeight ?? 0,
            speedWater: settings.speedWater ?? (isSumiTool ? -45 : 0),
            speedGrip: settings.speedGrip ?? 0,
            speedMax: settings.speedMax ?? 5.0,
            paintHeight: settings.paintHeight ?? 0,
            oiliness: settings.oiliness ?? 0.5,
            airbrush: settings.airbrush ?? 0.0,
            smudgeFlowBoost: settings.smudgeFlowBoost ?? 1.0,
            _smudgeCalibratedV2: true,
            smudgePickup: settings.smudgePickup ?? 2.0,
            smudgeAlpha: settings.smudgeAlpha ?? true,
            brushSharpen: settings.brushSharpen ?? 0.0,
            wireDensity: settings.wireDensity ?? 30,
            wireRange: settings.wireRange ?? 4.0,
            wireMinDist: settings.wireMinDist ?? 0.5,
            spacing: settings.spacing ?? 0.05,
            pressureEnabled: settings.pressureEnabled ?? true,
            pressureOpacityInfluence: settings.pressureOpacityInfluence ?? ((isSumiTool || (isFluidTool && activeFluidMode === 'fluid')) ? 0.0 : 1.0),
            pressureSizeInfluence: settings.pressureSizeInfluence ?? 1.0,
            jitterSize: settings.jitterSize ?? 0,
            jitterAngle: settings.jitterAngle ?? 0,
            jitterPos: settings.jitterPos ?? 0,
            jitterHue: settings.jitterHue ?? 0,
            airWetness: settings.airWetness ?? 100,
            airStreamFlow: settings.airStreamFlow ?? 100,
            airBloom: settings.airBloom ?? 50,
            airEdge: settings.airEdge ?? 30,
            airGranulation: settings.airGranulation ?? 30,
            airBackrunEnabled: settings.airBackrunEnabled ?? false,
            airBackrun: settings.airBackrun ?? 55,
            airGravityDrip: settings.airGravityDrip ?? 0,
            airWaterTension: settings.airWaterTension ?? 55,
            airTipPour: settings.airTipPour ?? 100,
            airFollowStroke: settings.airFollowStroke ?? false,
            airTipAngle: settings.airTipAngle ?? 0,
            airTipHardness: settings.airTipHardness ?? 55,
            airPressureFlow: settings.airPressureFlow ?? 35,
            airUseHeightmap: settings.airUseHeightmap ?? false,
            airHeightSource: settings.airHeightSource || 'surface',
            fluidity: settings.fluidity ?? 80,
            bristles: settings.bristles ?? 10,
            fluidFlow: settings.fluidFlow ?? 100,
            fluidVortex: settings.fluidVortex ?? 8,
            fluidTurb: settings.fluidTurb ?? 8,
            fluidRetention: settings.fluidRetention ?? 80,
            fluidPickup: settings.fluidPickup ?? 80,
            fluidDepth: settings.fluidDepth ?? 30,
            fluidHeightShield: settings.fluidHeightShield ?? 65,
            fluidGloss: settings.fluidGloss ?? 100,
            fluidShading: settings.fluidShading ?? true,
            fluidFollowStroke: settings.fluidFollowStroke ?? false,
            fluidTipAngle: settings.fluidTipAngle ?? 0,
            fluidBristleContrast: settings.fluidBristleContrast ?? 65,
            fluidBleed: settings.fluidBleed ?? 50,
            fluidTipHardness: settings.fluidTipHardness ?? 50,
            fluidPressureFlow: settings.fluidPressureFlow ?? 35,
            fluidPressureHeight: settings.fluidPressureHeight ?? 0,
            fluidMode: isFluidTool ? activeFluidMode : (settings.fluidMode ?? 'fluid'),
            oilClumps: settings.oilClumps ?? (activeFluidMode === 'blender' ? 24 : 22),
            oilClumpSize: settings.oilClumpSize ?? 100,
            oilLoadSpan: settings.oilLoadSpan ?? 750,
            oilAutoReload: settings.oilAutoReload ?? true,
            oilSpatulaHold: settings.oilSpatulaHold ?? 0,
            oilSpatulaPush: settings.oilSpatulaPush ?? 10,
            oilSpatulaSpread: settings.oilSpatulaSpread ?? 0,
            oilDeplete: settings.oilDeplete ?? true,
            oilImpasto: settings.oilImpasto ?? (activeFluidMode === 'blender' ? 0 : 75),
            oilViscosity: settings.oilViscosity ?? (activeFluidMode === 'blender' ? 65 : 70),
            oilPickup: settings.oilPickup ?? (activeFluidMode === 'blender' ? 75 : 55),
            oilPressureCrush: settings.oilPressureCrush ?? (activeFluidMode === 'spatula' ? 85 : (activeFluidMode === 'blender' ? 60 : 65)),
            oilGloss: settings.oilGloss ?? (activeFluidMode === 'scraper' ? 0 : (activeFluidMode === 'blender' ? 45 : 85)),
            oilFurrowDepth: settings.oilFurrowDepth ?? (activeFluidMode === 'blender' ? 55 : 42),
            oilHairContrast: settings.oilHairContrast ?? (activeFluidMode === 'blender' ? 55 : 48),
            oilTipHardness: settings.oilTipHardness ?? (activeFluidMode === 'blender' ? 55 : 75),
            oilTipAngle: settings.oilTipAngle ?? 0,
            oilFollowStroke: settings.oilFollowStroke ?? false,
            oilStackHeight: settings.oilStackHeight ?? true,
            sumiMode: settings.sumiMode ?? 'draw',
            sumiInk: settings.sumiInk ?? 78,
            sumiInkAffection: settings.sumiInkAffection ?? 35,
            sumiWater: settings.sumiWater ?? 65,
            sumiWaterWash: settings.sumiWaterWash ?? settings.sumiWater ?? 75,
            sumiEraserInk: settings.sumiEraserInk ?? 85,
            sumiEraserWater: settings.sumiEraserWater ?? 25,
            sumiEraserMaxWater: settings.sumiEraserMaxWater ?? 100,
            sumiEraserSpan: settings.sumiEraserSpan ?? 550,
            sumiEraserBristles: settings.sumiEraserBristles ?? 28,
            sumiEraserSplit: settings.sumiEraserSplit ?? 48,
            sumiBleed: settings.sumiBleed ?? 50,
            sumiBleedWater: settings.sumiBleedWater ?? settings.sumiBleed ?? 50,
            sumiBleedEraser: settings.sumiBleedEraser ?? 50,
            sumiBristles: settings.sumiBristles ?? (this.activeTool === TOOLS.DRY ? 24 : 28),
            sumiStiffness: settings.sumiStiffness ?? 60,
            sumiSplit: settings.sumiSplit ?? 48,
            sumiSpan: settings.sumiSpan ?? 550,
            sumiGlue: settings.sumiGlue ?? 42,
            sumiWarmth: settings.sumiWarmth ?? 0,
            sumiColorMode: settings.sumiColorMode === 'km' ? 'km' : 'rgb',
            sumiEvaporation: settings.sumiEvaporation ?? 28,
            sumiCapillarity: settings.sumiCapillarity ?? 62,
            sumiBackrun: settings.sumiBackrun ?? 68,
            sumiTurbulence: settings.sumiTurbulence ?? 15,
            sumiSootSnag: settings.sumiSootSnag ?? 55,
            sumiDeplete: settings.sumiDeplete ?? true,
            sumiSplitEnabled: settings.sumiSplitEnabled ?? true,
            sumiTilt: settings.sumiTilt ?? true,
            sumiAutoReDip: settings.sumiAutoReDip ?? true,
            sumiFollowStroke: settings.sumiFollowStroke ?? false,
            sumiTipAngle: settings.sumiTipAngle ?? 0,
            sumiPressureFlow: settings.sumiPressureFlow ?? 35,
            sumiPressureGate: settings.sumiPressureGate ?? (this.activeTool === TOOLS.DRY ? 18 : 20),
            sumiMaxWater: settings.sumiMaxWater ?? 100,
            sumiUseHeightmap: settings.sumiUseHeightmap ?? false,
            sumiHeightSource: settings.sumiHeightSource || 'surface',
            sumiQuality: settings.sumiQuality ?? 3,
            sumiPauseWhilePainting: !!settings.sumiPauseWhilePainting,
            drySubTool: settings.drySubTool || 'draw',
            dryPreset: settings.dryPreset || 'charcoal',
            dryTuftShape: settings.dryTuftShape || 'mix',
            dryPigmentLoad: settings.dryPigmentLoad ?? 82,
            dryWaxiness: settings.dryWaxiness ?? 6,
            dryToothThreshold: settings.dryToothThreshold ?? 14,
            dryTipWearRate: settings.dryTipWearRate ?? 44,
            dryDustChipping: settings.dryDustChipping ?? 64,
            dryKnockAway: settings.dryKnockAway ?? 32,
            drySmudge: settings.drySmudge ?? 38,
            drySmudgeToolAmount: settings.drySmudgeToolAmount ?? 65,
            dryRandomness: settings.dryRandomness ?? 28,
            dryToolConfigs: settings.dryToolConfigs || getDefaultDryToolConfigs(),
            dryAutoSharpen: !!settings.dryAutoSharpen
        };
        if (genIdx >= 0) {
            const preset = this.tipManager?.generatedTips?.[genIdx]?.presetOverrides;
            if (preset && typeof preset === 'object') {
                const targetTip = settings.tips[tipId];
                const isSmudgeOrEraser = (this.activeTool === TOOLS.SMUDGE || this.activeTool === TOOLS.ERASER);
                const isSumiOrDry = (isSumiTool || isDryTool);
                const isWire = (this.activeTool === TOOLS.WIREFRAME);
                const colorKeys = new Set(['jitterHue', 'speedValue', 'speedHue']);
                const impastoKeys = new Set(['paintHeight', 'oiliness']);
                const sumiDrySkipKeys = new Set([
                    'opacity', 'flow', 'spacing', 'jitterSize', 'jitterAngle', 'jitterPos', 'jitterHue',
                    'paintHeight', 'oiliness', 'airbrush', 'brushSharpen'
                ]);
                Object.entries(preset).forEach(([pk, pv]) => {
                    if (pv === undefined) return;
                    if (isSmudgeOrEraser && (colorKeys.has(pk) || impastoKeys.has(pk) || pk === 'pressureOpacityInfluence')) return;
                    if (isSumiOrDry && sumiDrySkipKeys.has(pk)) return;
                    if (isWire && (impastoKeys.has(pk) || pk === 'airbrush' || pk === 'pressureOpacityInfluence')) return;
                    if ((pk === 'fluidity' || pk === 'fluidTurb') && !isFluidTool) return;
                    if (pk === 'airGranulation' && this.activeTool !== TOOLS.AIR) return;
                    if (pk === 'dryRandomness' && !isDryTool) return;
                    if (pk === 'sumiSplit' && !isSumiTool) return;
                    targetTip[pk] = pv;
                });
            }
        }
    }
    const existingTip = settings.tips[tipId];
    Object.keys(settings).forEach((k) => {
        if (k === 'tips' || k === 'tip' || k === 'fluidSubtools' || k === 'drySubtools' || k === 'sumiSubtools' || k === 'activeBankIndex' || k === 'activeGeneratedIndex' || k.startsWith('_')) return;
        if (existingTip[k] === undefined && settings[k] !== undefined) {
            existingTip[k] = (k === 'dryToolConfigs' && typeof getDefaultDryToolConfigs === 'function')
                ? getDefaultDryToolConfigs()
                : settings[k];
        }
    });
    if (isFluidTool) {
        existingTip.fluidMode = activeFluidMode;
    }
    if (isSumiTool) {
        existingTip.sumiMode = activeSumiMode;
    }
    if (isDryTool) {
        existingTip.drySubtoolKey = activeDryKey;
        existingTip.drySubTool = (activeDryKey === 'smudge' || activeDryKey === 'eraser') ? activeDryKey : 'draw';
        if (activeDryKey !== 'smudge' && activeDryKey !== 'eraser') {
            existingTip.dryPreset = activeDryKey;
        }
        if (existingTip.drySmudgeToolAmount === undefined) {
            existingTip.drySmudgeToolAmount = settings.drySmudgeToolAmount ?? 65;
        }
        if (existingTip.dryRandomness === undefined) {
            existingTip.dryRandomness = settings.dryRandomness ?? 28;
        }
        if (existingTip.speedGrip === undefined) {
            existingTip.speedGrip = settings.speedGrip ?? 0;
        }
    }
    return existingTip;
  }

  setFluidMode(mode) {
    const valid = FLUID_SUBTOOLS.includes(mode) ? mode : 'fluid';
    if (
      this.activeTool !== TOOLS.FLUID &&
      !this._isPrewarming &&
      !this.engine?._isLoadingProject &&
      this._unloadedHeavyTools?.has(TOOLS.FLUID) &&
      !this._isToolCompiled(TOOLS.FLUID)
    ) {
      this.setTool(TOOLS.FLUID, false, { onLoaded: () => this.setFluidMode(valid) });
      return;
    }
    const fluidRoot = this.brushSettings[TOOLS.FLUID];
    if (fluidRoot) {
      fluidRoot.fluidMode = valid;
    }
    oilSettings.mode = valid;

    if (this.activeTool !== TOOLS.FLUID) {
      this.setTool(TOOLS.FLUID);
    } else {
      if (this.engine) {
        if (this.engine.isDrawing) {
          try { this.engine._endStroke(); } catch (e) { this.engine.isDrawing = false; }
        }
        if (valid === 'fluid') {
          const oil = this.engine.gpuRenderer?.oilSolver;
          if (oil && (oil.active || oil.hasPendingCommits?.())) {
            oil.flushPendingCommits?.(this.engine);
          }
        }
      }
      const subCfg = this._getFluidSubtoolConfig(valid);
      if (subCfg) subCfg.fluidMode = valid;
      if (this.tipManager) {
        this.tipManager.activeBankIndex = subCfg?.activeBankIndex !== undefined ? subCfg.activeBankIndex : 0;
        this.tipManager.activeGeneratedIndex = subCfg?.activeGeneratedIndex !== undefined ? subCfg.activeGeneratedIndex : -1;
        this.tipManager._renderPalette(false);
        this.tipManager.refreshTip(true);
      } else {
        const tipSettings = this.getCurrentTipSettings();
        if (tipSettings) {
          tipSettings.fluidMode = valid;
          syncFluidSettingsFromTip(tipSettings);
          syncOilSettingsFromTip(tipSettings);
        }
        updateOilSubtoolUI(valid, this.engine);
        this._updateBrushSettingsUI(TOOLS.FLUID);
      }
      if (this.engine && this.engine._updateBrushCursor) {
        this.engine._updateBrushCursor();
      }
    }

    if (this.engine) {
      this._warmToolSolverAsync(TOOLS.FLUID, { fluidModeOverride: valid });
    }
    this._dirtyTools.add(TOOLS.FLUID);
    this._saveBrushSettings();

    const statusLabels = {
      fluid: 'CLASSIC FLUID PAINT',
      oil: 'OIL PAINT (BINGHAM IMPASTO)',
      spatula: 'OIL SPATULA KNIFE',
      blender: 'SPONGE BLENDER',
      scraper: 'OIL PAINT SCRAPER'
    };
    this._status(statusLabels[valid] || 'OIL PAINT');
  }

  setDrySubtool(subKey) {
    const valid = DRY_SUBTOOLS.includes(subKey) ? subKey : 'charcoal';
    if (
      this.activeTool !== TOOLS.DRY &&
      !this._isPrewarming &&
      !this.engine?._isLoadingProject &&
      this._unloadedHeavyTools?.has(TOOLS.DRY) &&
      !this._isToolCompiled(TOOLS.DRY)
    ) {
      this.setTool(TOOLS.DRY, false, { onLoaded: () => this.setDrySubtool(valid) });
      return;
    }
    const dryRoot = this.brushSettings[TOOLS.DRY];
    const isNonDraw = (valid === 'smudge' || valid === 'eraser');
    if (dryRoot) {
      dryRoot.drySubtoolKey = valid;
      dryRoot.drySubTool = isNonDraw ? valid : 'draw';
      if (!isNonDraw) dryRoot.dryPreset = valid;
    }
    const subCfg = this._getDrySubtoolConfig(valid);
    if (subCfg) {
      subCfg.drySubtoolKey = valid;
      subCfg.drySubTool = isNonDraw ? valid : 'draw';
      if (!isNonDraw) subCfg.dryPreset = valid;
    }

    if (this.activeTool !== TOOLS.DRY) {
      this.setTool(TOOLS.DRY);
    } else {
      if (this.engine) {
        if (this.engine.isDrawing) {
          try { this.engine._endStroke(); } catch (e) { this.engine.isDrawing = false; }
        }
      }
      if (this.tipManager) {
        this.tipManager.activeBankIndex = subCfg?.activeBankIndex !== undefined ? subCfg.activeBankIndex : 0;
        this.tipManager.activeGeneratedIndex = subCfg?.activeGeneratedIndex !== undefined ? subCfg.activeGeneratedIndex : -1;
        this.tipManager._renderPalette(false);
        this.tipManager.refreshTip(true);
      } else {
        const tipSettings = this.getCurrentTipSettings();
        if (tipSettings) {
          syncDrySettingsFromTip(tipSettings, true);
        }
        if (this.engine) syncDryTip(this.engine);
        updateDryMediaUI(this);
        this._updateBrushSettingsUI(TOOLS.DRY);
      }
      if (this.engine && this.engine._updateBrushCursor) {
        this.engine._updateBrushCursor();
      }
    }

    if (this.engine) {
      this._warmToolSolverAsync(TOOLS.DRY);
    }
    this._dirtyTools.add(TOOLS.DRY);
    this._saveBrushSettings();

    const statusLabels = {
      charcoal: 'DRY MEDIA: CHARCOAL DRAW',
      graphite: 'DRY MEDIA: GRAPHITE DRAW',
      wax: 'DRY MEDIA: WAX DRAW',
      smudge: 'DRY MEDIA: DRY SMUDGE',
      eraser: 'DRY MEDIA: DRY ERASER'
    };
    this._status(statusLabels[valid] || 'DRY MEDIA');
  }

  setSumiMode(mode) {
    const valid = SUMI_SUBTOOLS.includes(mode) ? mode : 'draw';
    if (
      this.activeTool !== TOOLS.SUMI &&
      !this._isPrewarming &&
      !this.engine?._isLoadingProject &&
      this._unloadedHeavyTools?.has(TOOLS.SUMI) &&
      !this._isToolCompiled(TOOLS.SUMI)
    ) {
      this.setTool(TOOLS.SUMI, false, { onLoaded: () => this.setSumiMode(valid) });
      return;
    }
    const sumiRoot = this.brushSettings[TOOLS.SUMI];
    if (sumiRoot) {
      sumiRoot.sumiMode = valid;
    }
    const subCfg = this._getSumiSubtoolConfig(valid);
    if (subCfg) subCfg.sumiMode = valid;
    sumiSettings.mode = valid;

    if (this.activeTool !== TOOLS.SUMI) {
      this.setTool(TOOLS.SUMI);
    } else {
      if (this.engine) {
        if (this.engine.isDrawing) {
          try { this.engine._endStroke(); } catch (e) { this.engine.isDrawing = false; }
        }
        this.engine.gpuRenderer?.sumiSolver?.pumpAsyncWork?.(this.engine);
      }
      if (this.tipManager) {
        this.tipManager.activeBankIndex = subCfg?.activeBankIndex !== undefined ? subCfg.activeBankIndex : 0;
        this.tipManager.activeGeneratedIndex = subCfg?.activeGeneratedIndex !== undefined ? subCfg.activeGeneratedIndex : -1;
        this.tipManager._renderPalette(false);
        this.tipManager.refreshTip(true);
      } else {
        const tipSettings = this.getCurrentTipSettings();
        if (tipSettings) {
          tipSettings.sumiMode = valid;
          syncSumiSettingsFromTip(tipSettings, this.engine);
        }
        if (this.engine) syncSumiTip(this.engine);
        updateSumiSubtoolUI(valid);
        this._updateBrushSettingsUI(TOOLS.SUMI);
      }
      if (this.engine && this.engine._updateBrushCursor) {
        this.engine._updateBrushCursor();
      }
    }

    if (this.engine) {
      this._warmToolSolverAsync(TOOLS.SUMI);
    }
    this._dirtyTools.add(TOOLS.SUMI);
    this._saveBrushSettings();
    this._status(`SUMI MODE: ${valid.toUpperCase()}`);
  }

  selectSumiOrDryTool(wantDry) {
    const targetTool = wantDry ? TOOLS.DRY : TOOLS.SUMI;
    this.setTool(targetTool);
  }

  toggleSumiDryMode() {
    let nextTool;
    if (this.activeTool === TOOLS.DRY) {
      nextTool = TOOLS.SUMI;
    } else if (this.activeTool === TOOLS.SUMI) {
      nextTool = TOOLS.DRY;
    } else {
      nextTool = (this._lastInkOrDryTool === TOOLS.DRY) ? TOOLS.SUMI : TOOLS.DRY;
    }
    this.setTool(nextTool);
  }

  updateActiveSetting(key, val, mappedVal = null, skipSave = false) {
    if (!this.activeTool) return;

    const tipSettings = this.getCurrentTipSettings();
    if (this.activeTool === TOOLS.FLUID) {
        if (key === 'fluidMode') {
            this.brushSettings[TOOLS.FLUID].fluidMode = val;
        } else {
            const subCfg = this._getFluidSubtoolConfig();
            if (subCfg) subCfg[key] = val;
        }
    } else if (this.activeTool === TOOLS.DRY) {
        if (key === 'drySubtoolKey') {
            this.brushSettings[TOOLS.DRY].drySubtoolKey = val;
        } else {
            const subCfg = this._getDrySubtoolConfig();
            if (subCfg) subCfg[key] = val;
        }
    } else if (this.activeTool === TOOLS.SUMI) {
        if (key === 'sumiMode') {
            this.brushSettings[TOOLS.SUMI].sumiMode = val;
        } else if (key === 'sumiColorMode') {
            const cm = val === 'km' ? 'km' : 'rgb';
            const sumiRoot = this.brushSettings[TOOLS.SUMI];
            if (sumiRoot) {
                sumiRoot.sumiColorMode = cm;
                if (sumiRoot.sumiSubtools) {
                    SUMI_SUBTOOLS.forEach((m) => {
                        const sc = sumiRoot.sumiSubtools[m];
                        if (!sc) return;
                        sc.sumiColorMode = cm;
                        if (sc.tips) {
                            Object.values(sc.tips).forEach((tp) => {
                                if (tp && typeof tp === 'object') tp.sumiColorMode = cm;
                            });
                        }
                    });
                }
            }
        } else {
            const subCfg = this._getSumiSubtoolConfig();
            if (subCfg) {
                subCfg[key] = val;
                if (this._getSumiSubtoolMode() === 'eraser') {
                    const eraserMirror = {
                        sumiBristles: 'sumiEraserBristles',
                        sumiSpan: 'sumiEraserSpan',
                        sumiSplit: 'sumiEraserSplit',
                        sumiMaxWater: 'sumiEraserMaxWater'
                    }[key];
                    if (eraserMirror) {
                        subCfg[eraserMirror] = val;
                        if (tipSettings) tipSettings[eraserMirror] = val;
                    }
                }
            }
        }
    } else {
        this.brushSettings[this.activeTool][key] = val;
    }

    if (tipSettings) {
        tipSettings[key] = val;
    }
    
    // Keep global TipManager slot metadata isolated from other tools (Sumi/Fluid/Air/Smudge/Eraser/etc.)
    if (this.tipManager && this.activeTool === TOOLS.BRUSH) {
        if (key === 'paintHeight' || key === 'oiliness' || key === 'airbrush') {
            this.tipManager.updateActiveTipSettings(
                key === 'paintHeight' ? val : undefined,
                key === 'oiliness' ? val : undefined,
                key === 'airbrush' ? val : undefined
            );
        } else {
            this.tipManager.updateActiveTipAdvancedSettings(key, val);
        }
    }
    
    const engineVal = (mappedVal !== null) ? mappedVal : val;
    this.engine.brush[key] = engineVal;
    
    this._dirtyTools.add(this.activeTool);
    if (
        key === 'size' || key === 'airbrush' || key === 'brushSharpen' ||
        key === 'paintHeight' || key === 'oiliness' ||
        key.startsWith('fluid') || key.startsWith('oil') || key.startsWith('blender') ||
        key.startsWith('air') || key.startsWith('sumi') || key.startsWith('smudge') || key.startsWith('dry')
    ) {
        this.scheduleTipWarmup(70);
    }
    if (!skipSave) {
        this._saveBrushSettings();
    } else {
        this._brushSettingsDirty = true;
    }
  }

  _syncExclusiveToolSubPanels(tool, prevTool = null) {
    const panelFluid = document.getElementById('panel-fluid');
    const panelAir = document.getElementById('panel-air');
    const panelSumi = document.getElementById('panel-sumi');
    if (tool !== TOOLS.FLUID && (prevTool === TOOLS.FLUID || (panelFluid && !panelFluid.classList.contains('hidden')))) {
        deactivateFluidPaint(this);
    }
    if (tool !== TOOLS.AIR && (prevTool === TOOLS.AIR || (panelAir && !panelAir.classList.contains('hidden')))) {
        deactivateAirPaint(this);
    }
    if (tool !== TOOLS.SUMI && (prevTool === TOOLS.SUMI || (tool !== TOOLS.DRY && panelSumi && !panelSumi.classList.contains('hidden')))) {
        deactivateSumiPaint(this, tool);
    }
    if (tool !== TOOLS.DRY && (prevTool === TOOLS.DRY || (tool !== TOOLS.SUMI && panelSumi && !panelSumi.classList.contains('hidden')))) {
        deactivateDryPaint(this, tool);
    }
    if (tool !== TOOLS.SUMI && tool !== TOOLS.DRY && panelSumi && !panelSumi.classList.contains('hidden')) {
        panelSumi.classList.add('hidden');
    }
    if (tool !== TOOLS.LASSO) {
        if (!this._selectionPanelPinned && !this.stencilManager?.state?.overlayVisible) {
            deactivateSelectionPanel(this);
        }
    }
  }

  setTool(tool, force = false, opts = {}) {
    if (this.activeTool === tool && !force) {
      this._syncExclusiveToolSubPanels(tool);
      if (typeof opts.onLoaded === 'function') opts.onLoaded();
      return;
    }
    if (
      !force &&
      !this._isPrewarming &&
      !this.engine?._isLoadingProject &&
      this._isHeavyTool(tool) &&
      this._unloadedHeavyTools?.has(tool) &&
      !this._isToolCompiled(tool)
    ) {
      this._compileAndOpenHeavyTool(tool, opts.onLoaded);
      return;
    }
    const prevTool = this.activeTool;

    // Reset any stuck stroke or pointing states & flush pending GPU commits BEFORE switching tools
    if (this.engine) {
        if (this.engine.isDrawing) {
            try { this.engine._endStroke(); } catch (e) { this.engine.isDrawing = false; }
        }
        this.engine._resetInteractionState({ cancelActive: false });
        if ((tool === TOOLS.EXPORT || tool === TOOLS.DEFORM) && this.engine.flushPendingGpuCommits) {
            this.engine.flushPendingGpuCommits({ keepSumiSession: false });
        }
    }

    // Deactivate outgoing tool panels & active tool buffers BEFORE loading incoming tool state
    this._syncExclusiveToolSubPanels(tool, prevTool);

    if (
        this._perfFlushOnToolChange === true &&
        !force &&
        prevTool &&
        prevTool !== tool &&
        this.engine &&
        !this.engine._isLoadingProject &&
        !this._isSwitchingProject &&
        !this._isPrewarming &&
        !this.engine.isDrawing
    ) {
        this.flushRuntimeResources({ reason: 'tool_change', compactRedo: false });
    } else if (
        !force &&
        prevTool &&
        prevTool !== tool &&
        this.engine &&
        !this.engine._isLoadingProject &&
        !this._isSwitchingProject &&
        !this._isPrewarming &&
        !this.engine.isDrawing &&
        typeof this.engine.flushTransientToolResources === 'function'
    ) {
        this.engine.flushTransientToolResources();
    }

    this.prevTool = prevTool;
    this.activeTool = tool;
    if (tool === TOOLS.SUMI || tool === TOOLS.DRY) {
        this._lastInkOrDryTool = tool;
    }
    if (!force && tool && tool !== TOOLS.PICKER && tool !== TOOLS.REF_MOVE) {
        this.storage?.saveUiState('last_active_tool', tool);
    }
    if (this.perfMonitor) this.perfMonitor.markToolChange(tool, this.prevTool);

    // Deselect reference image when switching to anything that isn't generic move, only if one was selected
    if (tool !== TOOLS.REF_MOVE && this.engine.selectedRefIndex !== -1) {
        this.engine.selectedRefIndex = -1;
        this.engine.refresh();
    }

    const isCanvasPaintTool = (
        tool === TOOLS.BRUSH ||
        tool === TOOLS.ERASER ||
        tool === TOOLS.WIREFRAME ||
        tool === TOOLS.LASSO ||
        tool === TOOLS.SMUDGE ||
        tool === TOOLS.LIQUIFY ||
        tool === TOOLS.FLUID ||
        tool === TOOLS.AIR ||
        tool === TOOLS.SUMI ||
        tool === TOOLS.DRY
    );
    if (tool === TOOLS.REF_MOVE) {
        if (this.engine.activeLayer !== 0) this.setLayer(0);
    } else if (isCanvasPaintTool && this.engine && this.engine.activeLayer === 0) {
        const targetLayer = (this.lastPaintLayer >= 1 && this.lastPaintLayer < LAYERS_COUNT) ? this.lastPaintLayer : 2;
        this.setLayer(targetLayer);
    }

    const sensitivityGroup = document.querySelector('.sensitivity-group');
    if (sensitivityGroup) {
        if (tool === TOOLS.BRUSH || tool === TOOLS.SMUDGE || tool === TOOLS.ERASER || tool === TOOLS.WIREFRAME || tool === TOOLS.FLUID || tool === TOOLS.AIR || tool === TOOLS.SUMI || tool === TOOLS.DRY) {
            sensitivityGroup.classList.remove('hidden');
        } else {
            sensitivityGroup.classList.add('hidden');
        }
    }
    
    if (!this._toolBtnList) {
        this._toolBtnList = Array.from(document.querySelectorAll('.tool-group .tool-btn'));
    }
    if (!tool) {
        for (let i = 0; i < this._toolBtnList.length; i++) {
            this._toolBtnList[i].classList.remove('active-tool');
        }
        return;
    }

    if (tool === TOOLS.BRUSH || tool === TOOLS.WIREFRAME) {
        this.lastBrush = tool;
    }
    
    // Apply per-brush settings cleanly
    const settings = this.brushSettings[tool];
    this.engine.brush.type = tool;

    // Lightweight CPU buffer prep immediately; heavy GPU solver compile runs right after UI paint
    if (tool === TOOLS.SMUDGE || tool === TOOLS.FLUID) {
        ensureSmudgeBuffers(this.engine);
    }
    if (this._toolWarmupTimer) {
        clearTimeout(this._toolWarmupTimer);
        this._toolWarmupTimer = null;
    }
    this._toolWarmGen = (this._toolWarmGen || 0) + 1;
    if (
        this.engine &&
        !this.engine._isLoadingProject &&
        (tool === TOOLS.BRUSH || tool === TOOLS.WIREFRAME || tool === TOOLS.LIQUIFY || tool === TOOLS.SMUDGE || tool === TOOLS.FLUID || tool === TOOLS.AIR || tool === TOOLS.SUMI || tool === TOOLS.DRY || tool === TOOLS.ERASER)
    ) {
        this._toolWarmupTimer = setTimeout(() => {
            this._toolWarmupTimer = null;
            if (this.activeTool === tool && this.engine && !this.engine.isDrawing && !this._isSwitchingProject) {
                this._warmToolSolverAsync(tool);
            }
        }, 0);
    }

    // Restore this tool's specific active tip & full brush configuration
    if (this.tipManager && (tool === TOOLS.BRUSH || tool === TOOLS.WIREFRAME || tool === TOOLS.ERASER || tool === TOOLS.SMUDGE || tool === TOOLS.FLUID || tool === TOOLS.AIR || tool === TOOLS.SUMI || tool === TOOLS.DRY)) {
        const tipOwner = this._getActiveToolConfig(tool);
        this.tipManager.activeBankIndex = tipOwner?.activeBankIndex !== undefined ? tipOwner.activeBankIndex : 0;
        this.tipManager.activeGeneratedIndex = tipOwner?.activeGeneratedIndex !== undefined ? tipOwner.activeGeneratedIndex : -1;
        this.tipManager._renderPalette(false);
        this.tipManager.refreshTip(true);
    } else if (settings) {
        this.engine.brush.tip = null;
        this.engine.brush.size = settings.size ?? 40;
        this.engine.brush.opacity = settings.opacity ?? 1.0;
        this.engine.brush.flow = settings.flow ?? 1.0;
        this.engine.brush.falloff = settings.falloff ?? 0.50;
        this.engine.brush.liquifyQuality = settings.liquifyQuality ?? 2;
        this.engine.brush.sumiQuality = settings.sumiQuality ?? 3;
        this.engine.brush.sumiPauseWhilePainting = !!settings.sumiPauseWhilePainting;
        this.engine.brush.paintHeight = 0;
        this.engine.brush.oiliness = 0;
        this.engine.brush.airbrush = 0;
        this.engine.brush.brushSharpen = 0;
        this.engine.brush.spacing = settings.spacing ?? 0.05;
        this.engine.brush.jitterSize = 0;
        this.engine.brush.jitterAngle = 0;
        this.engine.brush.jitterPos = 0;
        this.engine.brush.jitterHue = 0;
        this.engine.brush.speedSize = (tool === TOOLS.LIQUIFY) ? 0 : (settings.speedSize ?? 0);
        this.engine.brush.speedOpacity = (tool === TOOLS.LIQUIFY) ? 0 : (settings.speedOpacity ?? 0);
        this.engine.brush.speedValue = (tool === TOOLS.LIQUIFY) ? 0 : (settings.speedValue ?? 0);
        this.engine.brush.speedHue = (tool === TOOLS.LIQUIFY) ? 0 : (settings.speedHue ?? 0);
        this.engine.brush.speedHeight = (tool === TOOLS.LIQUIFY) ? 0 : (settings.speedHeight ?? 0);
        this.engine.brush.speedWater = (tool === TOOLS.LIQUIFY) ? 0 : (settings.speedWater ?? 0);
        this.engine.brush.speedGrip = (tool === TOOLS.LIQUIFY) ? 0 : (settings.speedGrip ?? 0);
        this.engine.brush.speedMax = settings.speedMax ?? 5.0;
        this.engine.brush.pressureEnabled = settings.pressureEnabled ?? true;
        this.engine.brush.pressureInfluence = (tool === TOOLS.LIQUIFY) ? 0.0 : (settings.pressureInfluence ?? 1.0);
        this.engine.brush.pressureSizeInfluence = (tool === TOOLS.LIQUIFY) ? 0.0 : (settings.pressureSizeInfluence ?? 1.0);
        this.engine.brush.pressureOpacityInfluence = (tool === TOOLS.LIQUIFY) ? 0.0 : (settings.pressureOpacityInfluence ?? ((tool === TOOLS.SUMI || (tool === TOOLS.FLUID && (oilSettings?.mode || 'fluid') === 'fluid')) ? 0.0 : 1.0));
        this._updateBrushSettingsUI(tool);
    }
    
    // Update UI Buttons
    for (let i = 0; i < this._toolBtnList.length; i++) {
        this._toolBtnList[i].classList.remove('active-tool');
    }

    const activeBtnId = `btn-${tool === TOOLS.AIR ? 'air' : tool}`;
    const btn = this._el(activeBtnId);
    if (btn) {
      btn.classList.add('active-tool');
    }

    // Update Touch Eyedropper highlight
    const touchPickerBtn = this._el('btn-touch-picker');
    if (touchPickerBtn) {
        touchPickerBtn.classList.toggle('active-tool', tool === TOOLS.PICKER);
    }

    if (tool === TOOLS.FLUID) {
        activateFluidPaint(this);
        updateOilSubtoolUI(oilSettings.mode, this.engine);
        if (oilSettings.mode && oilSettings.mode !== 'fluid') {
            this._status(`OIL: ${oilSettings.mode.toUpperCase()}`);
        }
    }
    if (tool === TOOLS.AIR) {
        activateAirPaint(this);
    }
    if (tool === TOOLS.SUMI) {
        activateSumiPaint(this);
    }
    if (tool === TOOLS.DRY) {
        activateDryPaint(this);
    }
    if (tool === TOOLS.LASSO) {
        activateSelectionPanel(this);
    }

    if (this.engine && this.engine._updateBrushCursor) {
        this.engine._updateBrushCursor();
    }
    if (tool && !(tool === TOOLS.FLUID && oilSettings.mode && oilSettings.mode !== 'fluid') && tool !== TOOLS.SUMI && tool !== TOOLS.DRY) {
        this._status(tool);
    }
  }

  setColor(color, { skipSave = false, preserveHsv = false, deferUi = false, baseHex = null, detachedFromAnchor = null } = {}) {
    this.engine.brush.color = color;
    const preview = document.getElementById('current-color-preview');
    if (preview) preview.style.backgroundColor = color;
    
    if (!skipSave && this.storage) this.storage.saveSetting('lastColor', color);

    const pickerTarget = normalizeHex(baseHex || color, '#000000');
    if (!preserveHsv) {
        const rgb = hexToRgb(pickerTarget);
        this.hsv = rgbToHsv(rgb.r, rgb.g, rgb.b);
        if (this.paletteStudio && this.paletteStudio._ringAngleState?.hex !== pickerTarget) {
            this.paletteStudio._ringAngleState = null;
        }
    }
    if (this.paletteStudio) {
        this.paletteStudio._activePickerHex = pickerTarget;
        if (detachedFromAnchor !== null) {
            this.paletteStudio._pickerDetachedFromAnchor = !!detachedFromAnchor;
        }
    }
    this._updateColorUI({ deferUi, pickerHex: pickerTarget, displayHex: color });
    this.scheduleTipWarmup(50);
    if (this.activeTool === TOOLS.FLUID && oilSettings.mode !== 'fluid') {
        renderOilBristlePreview(this.engine);
    }

    // Smart Switch check: if color picked while using non-painting tools, switch to last brush
    if (this.activeTool === TOOLS.ERASER || this.activeTool === TOOLS.LASSO || this.activeTool === TOOLS.SMUDGE || this.activeTool === TOOLS.PICKER) {
        this.setTool(this.lastBrush || TOOLS.BRUSH);
    }
  }

  openLayerColorCorrection(layerIndex) {
    if (!this.layerColorController || layerIndex <= 0) return;
    this.layerColorController.open(layerIndex);
  }

  setLayer(index) {
    const prevLayer = this.engine.activeLayer;
    if (prevLayer !== index && this.engine?.flushPendingGpuCommits) {
        this.engine.flushPendingGpuCommits();
    }
    this.engine.activeLayer = index;

    // Deselect reference when switching to paint layer
    if (index !== 0) {
        this.engine.selectedRefIndex = -1;
        this.engine.refresh();
        this._updateRefImageList();
        this.lastPaintLayer = index;
    }

    // Update UI
    for (let i = 0; i < LAYERS_COUNT; i++) {
        const btn = document.getElementById(`layer-btn-${i}`);
        const item = btn?.parentElement;
        if (item) item.classList.remove('active-layer');
    }
    const active = document.getElementById(`layer-btn-${index}`);
    const activeItem = active?.parentElement;
    if (activeItem) activeItem.classList.add('active-layer');

    if (index === 0) {
        if (this.activeTool !== TOOLS.REF_MOVE) this.setTool(TOOLS.REF_MOVE);
        this.imgHandler.activate();
    } else {
        if (this.activeTool === TOOLS.REF_MOVE) {
            this.setTool(this.lastBrush);
        }
        this.imgHandler.deactivate();
    }

    const layerDisplayName = this.engine.getLayerName ? this.engine.getLayerName(index) : (index === 0 ? 'IMG REF' : `L${index}`);
    this._status(layerDisplayName);

    const refToolbar = document.getElementById('top-bar-ref');
    const mainToolbar = document.getElementById('top-bar');
    if (index === 0) {
        if (refToolbar) refToolbar.classList.remove('hidden');
        if (mainToolbar) mainToolbar.classList.add('hidden');
    } else {
        if (refToolbar) refToolbar.classList.add('hidden');
        if (mainToolbar) mainToolbar.classList.remove('hidden');
    }

    this.layerVersions?.ensureQuickStripMounted?.();
    this.syncLayerDrawerUI?.();
  }

  setLayerOrder(newOrder) {
    if (!this.engine?.setLayerOrder) return;
    const changed = this.engine.setLayerOrder(newOrder, { markDirty: true });
    this._renderLayerStack?.();
    if (changed) {
      this._status('LAYER ORDER');
      if (this.autosaveEnabled) this._triggerAutoSave();
    }
  }

  async load(targetProjectId = null) {
    await loadProject(this, targetProjectId);
  }

  flushRuntimeResources(options = {}) {
    if (!this.engine || this.engine.isDrawing) return false;
    return !!this.engine.flushRuntimeResources?.(options);
  }

  async save(force = false, targetProjectId = null) {
    await saveProject(this, force, targetProjectId);
  }

  _showSaved() {
      const el = document.getElementById('save-status');
      if (!el) return;
      el.classList.remove('hidden');
      if (this.saveStatusTimeout) clearTimeout(this.saveStatusTimeout);
      this.saveStatusTimeout = setTimeout(() => {
          el.classList.add('hidden');
      }, 2000);
  }

  _status(text) {
    const el = document.getElementById('status');
    if (el) {
      el.innerText = text;
      el.title = text;
    }
  }

  _shouldDeferSettingsSave() {
    return !!(
      this.engine?.isDrawing ||
      this.engine?.isPanning ||
      this.engine?.isZooming ||
      (performance.now() - (this._lastCanvasActivityTime || 0) < 450)
    );
  }

  _serializeToolForStorage(s) {
    if (!s) return null;
    const stripTips = (obj) => {
      const c = { ...obj };
      if (c.tip instanceof HTMLCanvasElement) c.tip = null;
      if (obj.tips) {
        c.tips = {};
        const tipKeys = Object.keys(obj.tips);
        for (let i = 0; i < tipKeys.length; i++) {
          const tk = tipKeys[i];
          const ts = { ...obj.tips[tk] };
          if (ts.tip instanceof HTMLCanvasElement) ts.tip = null;
          c.tips[tk] = ts;
        }
      }
      return c;
    };
    const clean = stripTips(s);
    ['fluidSubtools', 'drySubtools', 'sumiSubtools'].forEach((subMapKey) => {
      if (s[subMapKey] && typeof s[subMapKey] === 'object') {
        clean[subMapKey] = {};
        const modes = Object.keys(s[subMapKey]);
        for (let i = 0; i < modes.length; i++) {
          const m = modes[i];
          clean[subMapKey][m] = stripTips(s[subMapKey][m]);
        }
      }
    });
    return clean;
  }

  _saveBrushSettings(immediate = false) {
    if (this._saveBrushSettingsTimeout) {
        clearTimeout(this._saveBrushSettingsTimeout);
        this._saveBrushSettingsTimeout = null;
    }
    if (this._saveBrushSettingsIdleId && typeof cancelIdleCallback === 'function') {
        cancelIdleCallback(this._saveBrushSettingsIdleId);
        this._saveBrushSettingsIdleId = null;
    }
    const flush = () => {
        this._saveBrushSettingsTimeout = null;
        this._saveBrushSettingsIdleId = null;
        if (!immediate && this._shouldDeferSettingsSave()) {
            this._saveBrushSettingsTimeout = setTimeout(scheduleIdleFlush, 400);
            return;
        }
        this._brushSettingsDirty = false;
        const dirtyList = (this._dirtyTools && this._dirtyTools.size > 0)
            ? Array.from(this._dirtyTools)
            : (this.activeTool ? [this.activeTool] : []);
        this._dirtyTools?.clear();

        for (let i = 0; i < dirtyList.length; i++) {
            const toolId = dirtyList[i];
            const raw = this.brushSettings[toolId];
            if (!raw) continue;
            const clean = this._serializeToolForStorage(raw);
            this.storage.saveGlobalToolSetting(toolId, clean, immediate).catch(() => {});
        }
    };
    const scheduleIdleFlush = () => {
        this._saveBrushSettingsTimeout = null;
        if (this._shouldDeferSettingsSave()) {
            this._saveBrushSettingsTimeout = setTimeout(scheduleIdleFlush, 400);
            return;
        }
        if (typeof requestIdleCallback === 'function') {
            this._saveBrushSettingsIdleId = requestIdleCallback(flush, { timeout: 900 });
        } else {
            flush();
        }
    };
    if (immediate) {
        flush();
    } else {
        this._brushSettingsDirty = true;
        this._saveBrushSettingsTimeout = setTimeout(scheduleIdleFlush, 260);
    }
  }

  saveCurrentTipPreset() {
    if (!this.activeTool) return null;
    const tipSettings = this.getCurrentTipSettings();
    if (this.activeTool === TOOLS.FLUID && tipSettings) {
        syncFluidSettingsFromTip(tipSettings);
        syncOilSettingsFromTip(tipSettings);
    }
    if (this.activeTool === TOOLS.AIR && tipSettings) {
        syncAirSettingsFromTip(tipSettings);
    }
    if (this.activeTool === TOOLS.SUMI && tipSettings) {
        syncSumiSettingsFromTip(tipSettings, this.engine);
        syncSumiTip(this.engine);
    }
    if (this.activeTool === TOOLS.DRY && tipSettings) {
        syncDrySettingsFromTip(tipSettings, true);
        syncDryTip(this.engine);
    }
    this._dirtyTools.add(this.activeTool);
    this._saveBrushSettings(true);
    let tipBadge = 'MAIN #1';
    if (this.tipManager) {
        if (this.tipManager.activeBankIndex >= 0) {
            tipBadge = `MAIN #${this.tipManager.activeBankIndex + 1}`;
        } else if (this.tipManager.activeGeneratedIndex >= 0) {
            tipBadge = `GEN #${this.tipManager.activeGeneratedIndex + 1}`;
        }
    }
    this._status(`SAVED PRESET -> ${tipBadge}`);
    return tipBadge;
  }

  resetCurrentTipPreset() {
    if (!this.activeTool) return;
    let bankIdx = this.tipManager ? this.tipManager.activeBankIndex : 0;
    let genIdx = this.tipManager ? this.tipManager.activeGeneratedIndex : -1;
    if (bankIdx < 0 && genIdx < 0) bankIdx = 0;
    const tipId = bankIdx >= 0 ? `main-${bankIdx}` : `gen-${genIdx}`;

    const settings = this.brushSettings[this.activeTool];
    if (settings) {
        if (this.activeTool === TOOLS.SMUDGE) {
            settings.opacity = 1.0;
            settings.flow = 1.0;
            settings.pressureOpacityInfluence = 0.0;
        } else if (this.activeTool === TOOLS.WIREFRAME) {
            settings.size = 20;
            settings.opacity = 1.0;
            settings.flow = 1.0;
            settings.pressureOpacityInfluence = 0.0;
        } else if (this.activeTool === TOOLS.FLUID) {
            const activeMode = this._getFluidSubtoolMode();
            const freshSub = this._createDefaultFluidSubtoolConfig(activeMode);
            freshSub.activeBankIndex = bankIdx;
            freshSub.activeGeneratedIndex = genIdx;
            if (!settings.fluidSubtools || typeof settings.fluidSubtools !== 'object') {
                settings.fluidSubtools = this._createDefaultFluidSubtools();
            }
            settings.fluidSubtools[activeMode] = freshSub;
        } else if (this.activeTool === TOOLS.AIR) {
            settings.size = 70;
            settings.opacity = 0.55;
            settings.flow = 0.70;
            settings.speedWater = 0;
            settings.airWetness = 100;
            settings.airStreamFlow = 100;
            settings.airBloom = 50;
            settings.airEdge = 30;
            settings.airGranulation = 30;
            settings.airBackrunEnabled = false;
            settings.airBackrun = 55;
            settings.airGravityDrip = 0;
            settings.airWaterTension = 55;
            settings.airTipPour = 100;
            settings.airFollowStroke = false;
            settings.airTipAngle = 0;
            settings.airTipHardness = 55;
            settings.airPressureFlow = 35;
            settings.airUseHeightmap = false;
            settings.airHeightSource = 'surface';
        } else if (this.activeTool === TOOLS.SUMI) {
            const activeSumiMode = this._getSumiSubtoolMode();
            const freshSumi = this._createDefaultSumiSubtoolConfig(activeSumiMode);
            freshSumi.activeBankIndex = bankIdx;
            freshSumi.activeGeneratedIndex = genIdx;
            if (!settings.sumiSubtools || typeof settings.sumiSubtools !== 'object') {
                settings.sumiSubtools = this._createDefaultSumiSubtools();
            }
            settings.sumiSubtools[activeSumiMode] = freshSumi;
        } else if (this.activeTool === TOOLS.DRY) {
            const activeDryKey = this._getDrySubtoolKey();
            const freshDry = this._createDefaultDrySubtoolConfig(activeDryKey);
            freshDry.activeBankIndex = bankIdx;
            freshDry.activeGeneratedIndex = genIdx;
            if (!settings.drySubtools || typeof settings.drySubtools !== 'object') {
                settings.drySubtools = this._createDefaultDrySubtools();
            }
            settings.drySubtools[activeDryKey] = freshDry;
        }
        if (settings.tips && settings.tips[tipId]) {
            delete settings.tips[tipId];
        }
        if (genIdx >= 0 && this.tipManager?.generatedTips?.[genIdx]) {
            this.tipManager.generatedTips[genIdx].presetOverrides = null;
            this.tipManager.generatedTips[genIdx]._settingsDirty = true;
        }
    }

    this._dirtyTools.add(this.activeTool);
    if (this.tipManager) {
        this.tipManager.refreshTip(false);
    } else {
        this._updateBrushSettingsUI(this.activeTool);
        this._saveBrushSettings(true);
    }
    this._status('TIP PRESET RESET');
  }

  async _generateThumbnail() {
    return await generateThumbnail(this);
  }

  async _updateStorageStat() {
    await updateStorageStat(this);
  }

  _showExportModal(rect) {
      if (!rect || rect.w <= 0 || rect.h <= 0) return;
      this.currentExportRect = rect;
      
      const modal = document.getElementById('modal-export');
      
      modal.style.left = '50%';
      modal.style.top = '50%';
      modal.style.transform = 'translate(-50%, -50%)';
      modal.style.right = 'auto';
      modal.style.bottom = 'auto';
      modal.style.display = '';
      
      modal.classList.remove('hidden');
      
      const wInput = document.getElementById('export-width');
      const hInput = document.getElementById('export-height');
      wInput.value = Math.round(rect.w);
      hInput.value = Math.round(rect.h);
      
      this.exportAspectRatio = rect.w / rect.h;
      
      document.getElementById('export-scale').value = 100;
      document.getElementById('export-scale-val').innerText = '100%';
  }

  _updateExportDimensions(ratioOnly = false) {
      if (!this.currentExportRect) return;
      
      const wInput = document.getElementById('export-width');
      const hInput = document.getElementById('export-height');
      const scaleInput = document.getElementById('export-scale');
      const keepRatio = document.getElementById('export-keep-ratio').checked;
      
      if (ratioOnly && keepRatio) {
          // If width changed, update height, and vice versa
          // We need to know which one was modified last. 
          // For simplicity, let's assume width is master if both changed?
          // Actually, let's just use the current active element.
          if (document.activeElement === wInput) {
              hInput.value = Math.round(wInput.value / this.exportAspectRatio);
          } else if (document.activeElement === hInput) {
              wInput.value = Math.round(hInput.value * this.exportAspectRatio);
          }
      } else {
          // Scale changed
          const scale = parseInt(scaleInput.value) / 100;
          wInput.value = Math.round(this.currentExportRect.w * scale);
          hInput.value = Math.round(this.currentExportRect.h * scale);
      }
  }

  async _performExport() {
    await performExport(this);
  }

  _startExportMode() {
      this.engine.isExportMode = true;
      this.engine.container.classList.add('export-mode');
      this.setTool(null);
      this.engine.refresh();
      this._status('DRAG TO SELECT EXPORT AREA (ESC TO CANCEL)');
  }

  _endExportMode() {
      const modal = document.getElementById('modal-export');
      if (modal) {
          modal.classList.add('hidden');
          modal.style.display = '';
      }
      this.engine.isExportMode = false;
      this.engine.exportRect = null;
      this.engine.container.classList.remove('export-mode');
      this.engine._drawSelectionViz?.();
      if (this.prevTool) this.setTool(this.prevTool);
      else this.setTool(TOOLS.BRUSH);
  }

  _mapSliderToSize(val) {
    if (this.activeTool === TOOLS.LIQUIFY) {
      if (val <= 100) return 1 + (val / 100) * (15 - 1);
      if (val <= 200) return 15 + ((val - 100) / 100) * (100 - 15);
      if (val <= 300) return 100 + ((val - 200) / 100) * (500 - 100);
      return 500 + ((val - 300) / 100) * (1500 - 500);
    } else {
      if (val <= 100) return 1 + (val / 100) * (10 - 1);
      if (val <= 200) return 10 + ((val - 100) / 100) * (30 - 10);
      if (val <= 300) return 30 + ((val - 200) / 100) * (100 - 30);
      return 100 + ((val - 300) / 100) * (500 - 100);
    }
  }

  _mapSizeToSlider(size) {
    if (this.activeTool === TOOLS.LIQUIFY) {
      if (size <= 15) return ((size - 1) / (15 - 1)) * 100;
      if (size <= 100) return 100 + ((size - 15) / (100 - 15)) * 100;
      if (size <= 500) return 200 + ((size - 100) / (500 - 100)) * 100;
      return 300 + ((size - 500) / (1500 - 500)) * 100;
    } else {
      if (size <= 10) return ((size - 1) / (10 - 1)) * 100;
      if (size <= 30) return 100 + ((size - 10) / (30 - 10)) * 100;
      if (size <= 100) return 200 + ((size - 30) / (100 - 30)) * 100;
      return 300 + ((size - 100) / (500 - 100)) * 100;
    }
  }

  _mapSliderToPrecision(val, rangeMax = 100) {
    const t = val; // Sliders are 0-100
    let res;
    if (t <= 25) {
        res = (t / 25) * 10;
    } else if (t <= 50) {
        res = 10 + ((t - 25) / 25) * 20;
    } else if (t <= 75) {
        res = 30 + ((t - 50) / 25) * 30;
    } else {
        res = 60 + ((t - 75) / 25) * 40;
    }
    return (res / 100) * rangeMax;
  }

  _mapPrecisionToSlider(val, rangeMax = 100) {
    const t = (val / rangeMax) * 100;
    if (t <= 10) {
        return (t / 10) * 25;
    } else if (t <= 30) {
        return 25 + ((t - 10) / 20) * 25;
    } else if (t <= 60) {
        return 50 + ((t - 30) / 30) * 25;
    } else {
        return 75 + ((t - 60) / 40) * 25;
    }
  }
}

new App();