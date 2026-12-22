import { LAYERS_COUNT, SECTOR_SIZE, TOOLS } from './constants.js';
import { isCanvasEmpty, isMobileDevice } from './colorUtils.js';
import { SURFACE_PRESETS } from './engine/canvasSurfaceGpu.js';
import { encodeCanvasInWorker } from './engine/saveEncodeWorker.js';

function yieldSaveSlice(shouldAbort = null) {
  return new Promise((resolve) => {
    if (typeof shouldAbort === 'function' && shouldAbort()) {
      resolve(false);
      return;
    }
    const done = () => {
      resolve(!(typeof shouldAbort === 'function' && shouldAbort()));
    };
    if (typeof requestIdleCallback === 'function') {
      requestIdleCallback(done, { timeout: 120 });
    } else {
      setTimeout(done, 12);
    }
  });
}

export function canvasToBlobAsync(canvas, type = 'image/webp', quality = 0.95) {
  if (!canvas || canvas.width <= 0 || canvas.height <= 0) {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    let settled = false;
    const done = (val) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(val);
    };
    const timer = setTimeout(() => done(null), 10000);
    try {
      canvas.toBlob((blob) => {
        done(blob || null);
      }, type, quality);
    } catch (e) {
      done(null);
    }
  });
}

export function canvasToDataURLAsync(canvas, type = 'image/png', quality) {
  if (!canvas || canvas.width <= 0 || canvas.height <= 0) {
    return Promise.resolve('');
  }
  return new Promise((resolve) => {
    let settled = false;
    const fallbackUrl = () => {
      try {
        return canvas.toDataURL(type, quality);
      } catch (e) {
        return '';
      }
    };
    const done = (val) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(val);
    };
    const timer = setTimeout(() => done(fallbackUrl()), 10000);
    try {
      canvas.toBlob((blob) => {
        if (settled) return;
        if (!blob) {
          done(fallbackUrl());
          return;
        }
        const reader = new FileReader();
        reader.onloadend = () => done(reader.result || '');
        reader.onerror = () => done(fallbackUrl());
        reader.readAsDataURL(blob);
      }, type, quality);
    } catch (e) {
      done(fallbackUrl());
    }
  });
}

export function detectSectorChunkKeyFormat(chunksObj, sx = undefined, sy = undefined) {
    if (!chunksObj || typeof chunksObj !== 'object') return 'l_cx_cy';
    const keys = Object.keys(chunksObj);
    if (keys.length === 0) return 'l_cx_cy';

    let structuralLCXCY = 0;
    let structuralCXYL = 0;
    let scoreLCXCY = 0;
    let scoreCXYL = 0;
    let hasNonModernSyntax = false;

    // Track layer occurrences per candidate chunk coordinate pair
    const countsByN0N1 = new Map(); // Candidate (cx, cy) -> set of n2 (layers)
    const countsByN1N2 = new Map(); // Candidate (cx, cy) -> set of n0 (layers)

    for (const key of keys) {
        if (!key || typeof key !== 'string') continue;
        if (!/^[1-3]_-?\d+_-?\d+$/.test(key)) {
            hasNonModernSyntax = true;
        }
        const normalized = key.replace(/minus/g, '-');

        // Keys with pipe '|' are self-describing
        if (normalized.includes('|')) {
            hasNonModernSyntax = true;
            continue;
        }

        const rawParts = normalized.split(/[,_]/).filter(p => p !== '' && p !== 'chunk');
        if (rawParts.length < 3) continue;

        const n0 = parseInt(rawParts[rawParts.length - 3], 10);
        const n1 = parseInt(rawParts[rawParts.length - 2], 10);
        const n2 = parseInt(rawParts[rawParts.length - 1], 10);

        if (isNaN(n0) || isNaN(n1) || isNaN(n2)) continue;

        const n0IsDrawLayer = (n0 >= 1 && n0 < LAYERS_COUNT);
        const n2IsDrawLayer = (n2 >= 1 && n2 < LAYERS_COUNT);

        // Clue 1: Layer 0 is IMG REF and is never drawn on with brush tools
        if (n0 === 0 && n2IsDrawLayer) {
            structuralCXYL += 15;
            scoreCXYL += 15;
        } else if (n2 === 0 && n0IsDrawLayer) {
            structuralLCXCY += 15;
            scoreLCXCY += 15;
        }

        // Clue 2: Out of layer bounds (<0 or >=LAYERS_COUNT)
        if (!n0IsDrawLayer && n0 !== 0 && n2IsDrawLayer) {
            structuralCXYL += 50; // n0 cannot be layer, so n2 must be layer
            scoreCXYL += 50;
        } else if (!n2IsDrawLayer && n2 !== 0 && n0IsDrawLayer) {
            structuralLCXCY += 50; // n2 cannot be layer, so n0 must be layer
            scoreLCXCY += 50;
        }

        // Clue 3: Track multiple layers sharing the same chunk coordinate pair
        if (n2IsDrawLayer) {
            const pairKey = `${n0},${n1}`;
            if (!countsByN0N1.has(pairKey)) countsByN0N1.set(pairKey, new Set());
            countsByN0N1.get(pairKey).add(n2);
        }
        if (n0IsDrawLayer) {
            const pairKey = `${n1},${n2}`;
            if (!countsByN1N2.has(pairKey)) countsByN1N2.set(pairKey, new Set());
            countsByN1N2.get(pairKey).add(n0);
        }

        // Clue 4: Sector matching when sx, sy are known
        if (sx !== undefined && sy !== undefined && !isNaN(sx) && !isNaN(sy)) {
            const inSectorA = (Math.floor(n1 / SECTOR_SIZE) === sx && Math.floor(n2 / SECTOR_SIZE) === sy);
            const inSectorB = (Math.floor(n0 / SECTOR_SIZE) === sx && Math.floor(n1 / SECTOR_SIZE) === sy);

            if (inSectorA && !inSectorB) {
                structuralLCXCY += 25;
                scoreLCXCY += 25;
            }
            if (inSectorB && !inSectorA) {
                structuralCXYL += 25;
                scoreCXYL += 25;
            }
        }
    }

    if (structuralCXYL > structuralLCXCY) return 'cx_cy_l';
    if (structuralLCXCY > structuralCXYL) return 'l_cx_cy';

    // When structural clues tie (e.g. modern keys like "2_1_1" & "2_1_2" inside sector (0,0)),
    // NEVER guess cx_cy_l solely from Clue 3 if all keys match modern `${l}_${cx}_${cy}` syntax.
    // Let project-wide consensus (defaulting to l_cx_cy) resolve ambiguous sectors safely.
    if (!hasNonModernSyntax) {
        return null;
    }

    // Legacy non-modern keys fallback: use multi-layer coordinate clustering tiebreaker
    for (const layers of countsByN0N1.values()) {
        if (layers.size > 1) {
            scoreCXYL += (layers.size * 20);
        }
    }
    for (const layers of countsByN1N2.values()) {
        if (layers.size > 1) {
            scoreLCXCY += (layers.size * 20);
        }
    }

    if (scoreCXYL > scoreLCXCY) return 'cx_cy_l';
    if (scoreLCXCY > scoreCXYL) return 'l_cx_cy';
    return null;
}

export function parseChunkKey(chunkKey, sx = undefined, sy = undefined, sectorFormatHint = null) {
    if (!chunkKey || typeof chunkKey !== 'string') return null;

    // Normalize any 'minus' string representation to '-'
    const normalized = chunkKey.replace(/minus/g, '-');

    let layerId = NaN, cx = NaN, cy = NaN;

    if (normalized.includes('|')) {
        // "cx,cy|layer" or "layer|cx,cy"
        const [p1, p2] = normalized.split('|');
        if (p1.includes(',')) {
            const [xStr, yStr] = p1.split(',');
            cx = parseInt(xStr, 10);
            cy = parseInt(yStr, 10);
            layerId = parseInt(p2, 10);
        } else if (p2.includes(',')) {
            layerId = parseInt(p1, 10);
            const [xStr, yStr] = p2.split(',');
            cx = parseInt(xStr, 10);
            cy = parseInt(yStr, 10);
        }
        if (!isNaN(layerId) && !isNaN(cx) && !isNaN(cy) && layerId >= 0 && layerId < LAYERS_COUNT) {
            return { layerId: Math.max(1, layerId), cx, cy };
        }
    }

    const rawParts = normalized.split(/[,_]/).filter(p => p !== '' && p !== 'chunk');
    const numParts = [];
    for (const p of rawParts) {
        const n = parseInt(p, 10);
        if (!isNaN(n)) numParts.push(n);
    }

    if (numParts.length === 2) {
        cx = numParts[0];
        cy = numParts[1];
        layerId = 1; // Default draw layer
    } else if (numParts.length >= 3) {
        const n0 = numParts[numParts.length - 3];
        const n1 = numParts[numParts.length - 2];
        const n2 = numParts[numParts.length - 1];

        const n0IsDrawLayer = (n0 >= 1 && n0 < LAYERS_COUNT);
        const n2IsDrawLayer = (n2 >= 1 && n2 < LAYERS_COUNT);

        let determinedFormat = sectorFormatHint;

        // Rule 1: Out-of-bounds layer values (<0 or >=LAYERS_COUNT)
        if ((n0 < 0 || n0 >= LAYERS_COUNT) && (n2 >= 0 && n2 < LAYERS_COUNT)) {
            determinedFormat = 'cx_cy_l';
        } else if ((n2 < 0 || n2 >= LAYERS_COUNT) && (n0 >= 0 && n0 < LAYERS_COUNT)) {
            determinedFormat = 'l_cx_cy';
        }
        // Rule 2: Layer 0 check (Paint chunks are NEVER drawn on Layer 0)
        else if (n0 === 0 && n2IsDrawLayer) {
            determinedFormat = 'cx_cy_l';
        } else if (n2 === 0 && n0IsDrawLayer) {
            determinedFormat = 'l_cx_cy';
        }
        // Rule 3: Sector matching when sx, sy are known
        else if (sx !== undefined && sy !== undefined && !isNaN(sx) && !isNaN(sy)) {
            const inSectorA = (Math.floor(n1 / SECTOR_SIZE) === sx && Math.floor(n2 / SECTOR_SIZE) === sy);
            const inSectorB = (Math.floor(n0 / SECTOR_SIZE) === sx && Math.floor(n1 / SECTOR_SIZE) === sy);
            if (inSectorB && !inSectorA) {
                determinedFormat = 'cx_cy_l';
            } else if (inSectorA && !inSectorB) {
                determinedFormat = 'l_cx_cy';
            }
        }

        if (determinedFormat === 'cx_cy_l') {
            cx = n0;
            cy = n1;
            layerId = n2;
        } else {
            // Default to modern standard: l_cx_cy
            layerId = n0;
            cx = n1;
            cy = n2;
        }
    }

    if (isNaN(layerId) || isNaN(cx) || isNaN(cy)) return null;
    if (layerId < 0 || layerId >= LAYERS_COUNT) return null;

    // Paint chunks can never be on Layer 0 (which is reserved for references)
    if (layerId === 0) layerId = 1;

    return { layerId, cx, cy };
}


export async function decodeChunkData(chunkData) {
    if (!chunkData) return null;
    if (chunkData instanceof Blob) {
        if (typeof createImageBitmap === 'function') {
            try {
                return await createImageBitmap(chunkData);
            } catch (e) {}
        }
        return new Promise(resolve => {
            const url = URL.createObjectURL(chunkData);
            const img = new Image();
            const timer = setTimeout(() => { URL.revokeObjectURL(url); resolve(null); }, 20000);
            img.onload = () => { clearTimeout(timer); URL.revokeObjectURL(url); resolve(img); };
            img.onerror = () => { clearTimeout(timer); URL.revokeObjectURL(url); resolve(null); };
            img.src = url;
        });
    }
    if (chunkData instanceof ArrayBuffer || ArrayBuffer.isView(chunkData)) {
        const blob = new Blob([chunkData], { type: 'image/webp' });
        if (typeof createImageBitmap === 'function') {
            try { return await createImageBitmap(blob); } catch (e) {}
        }
        return new Promise(resolve => {
            const url = URL.createObjectURL(blob);
            const img = new Image();
            const timer = setTimeout(() => { URL.revokeObjectURL(url); resolve(null); }, 20000);
            img.onload = () => { clearTimeout(timer); URL.revokeObjectURL(url); resolve(img); };
            img.onerror = () => { clearTimeout(timer); URL.revokeObjectURL(url); resolve(null); };
            img.src = url;
        });
    }
    if (typeof chunkData === 'string') {
        if (chunkData.startsWith('data:') && typeof createImageBitmap === 'function') {
            try {
                const res = await fetch(chunkData);
                const blob = await res.blob();
                return await createImageBitmap(blob);
            } catch (e) {}
        }
        return new Promise(resolve => {
            const img = new Image();
            const timer = setTimeout(() => { img.src = ''; resolve(null); }, 30000);
            img.onload = () => { clearTimeout(timer); resolve(img); };
            img.onerror = () => { clearTimeout(timer); resolve(null); };
            img.src = chunkData;
        });
    }
    return null;
}

export async function decodeAndDrawChunk(chunkData, chunk, layerId) {
    if (!chunk || !chunk.ctxs[layerId] || !chunkData) return;
    const bmp = await decodeChunkData(chunkData);
    if (bmp) {
        chunk.ctxs[layerId].drawImage(bmp, 0, 0, chunk.width, chunk.height);
        if (chunk.isEmpty) chunk.isEmpty[layerId] = false;
        if (chunk.gpuDirty) chunk.gpuDirty[layerId] = true;
        if (bmp.close) bmp.close();
    }
}

export async function saveProjectsMetadata(app, projects = null) {
    if (!app?.storage) return;
    const list = projects || app.projects || [];
    if (!app._projectThumbsCache) app._projectThumbsCache = new Map();
    const cleanList = list.map((p) => {
        if (!p) return p;
        if (p.thumbnail) {
            app._projectThumbsCache.set(p.id, p.thumbnail);
            app.storage.saveProjectThumb(p.id, p.thumbnail).catch(() => {});
            const { thumbnail: _omit, ...rest } = p;
            return rest;
        }
        return p;
    });
    await app.storage.saveUiState('projects_list', cleanList, true);
}

export async function initProjectSystem(app) {
    if (!app._projectThumbsCache) app._projectThumbsCache = new Map();
    if (!app._projectWeightsCache) app._projectWeightsCache = new Map();

    let [list, thumbsMap, currentId] = await Promise.all([
        app.storage.loadUiState('projects_list'),
        app.storage.loadAllProjectThumbs(),
        app.storage.loadUiState('current_project_id')
    ]);

    if (thumbsMap) {
        for (const pid in thumbsMap) {
            app._projectThumbsCache.set(pid, thumbsMap[pid]);
        }
    }

    // One-time migration from legacy settings/localStorage projects_list
    if (!list || !Array.isArray(list) || list.length === 0) {
        const legacyList = await app.storage.loadGlobalSetting('projects_list');
        if (legacyList && Array.isArray(legacyList) && legacyList.length > 0) {
            list = legacyList;
            await saveProjectsMetadata(app, list);
        } else {
            list = [{ id: 'default', name: 'ORIGINAL', createdAt: Date.now(), saveCount: 0, settings: { chunkSize: 1024, quality: 0.92 } }];
            await app.storage.saveUiState('projects_list', list, true);
        }
    } else {
        // Strip any stray inline thumbnails left in list into projectThumbs
        let stripped = false;
        for (let i = 0; i < list.length; i++) {
            if (list[i] && list[i].thumbnail) {
                app._projectThumbsCache.set(list[i].id, list[i].thumbnail);
                app.storage.saveProjectThumb(list[i].id, list[i].thumbnail).catch(() => {});
                const { thumbnail: _omit, ...rest } = list[i];
                list[i] = rest;
                stripped = true;
            }
        }
        if (stripped) {
            app.storage.saveUiState('projects_list', list, false).catch(() => {});
        }
    }
    app.projects = list;

    if (!currentId) {
        currentId = await app.storage.loadGlobalSetting('current_project_id');
        if (currentId) {
            app.storage.saveUiState('current_project_id', currentId, true).catch(() => {});
        }
    }
    if (!currentId || !app.projects.some(p => p.id === currentId)) {
        currentId = app.projects[0].id;
        await app.storage.saveUiState('current_project_id', currentId, true);
    }

    app.currentProjectId = currentId;
    app.storage.setProjectId(currentId);
    app.engine.currentProjectId = currentId;
    await app.engine.loadViewport(currentId);

    // Set Engine settings from current project
    const project = app.projects.find(p => p.id === currentId);
    if (project && project.settings) {
        app.engine.chunkSize = project.settings.chunkSize || 1024;
        app.engine.saveQuality = project.settings.quality || 0.92;
        app.engine.isStatic = project.settings.isStatic || false;
        app.engine.staticWidth = project.settings.width || 2400;
        app.engine.staticHeight = project.settings.height || 3600;
        app.engine.dpiScale = 1.0;
        if (app.engine.setupBoard) {
            app.engine.setupBoard();
        }
        syncStaticSettingsUI(app);
    }

    await renderProjectList(app);

    // Setup Cross-Tab BroadcastChannel sync
    if (typeof BroadcastChannel !== 'undefined' && !app._projectChannel) {
        try {
            app._projectChannel = new BroadcastChannel('concept_brute_sync');
            app._projectChannel.onmessage = async (event) => {
                const { type, projects } = event.data || {};
                if (type === 'PROJECTS_UPDATED' && projects && Array.isArray(projects)) {
                    app.projects = projects;
                    const updatedThumbs = await app.storage.loadAllProjectThumbs();
                    if (updatedThumbs) {
                        for (const pid in updatedThumbs) {
                            app._projectThumbsCache.set(pid, updatedThumbs[pid]);
                        }
                    }
                    await renderProjectList(app);
                    const detailsModal = document.getElementById('modal-project-details');
                    const openPid = detailsModal?.dataset?.projId;
                    if (detailsModal && !detailsModal.classList.contains('hidden') && openPid) {
                        if (app.projects.some(p => p.id === openPid)) {
                            openProjectDetails(app, openPid);
                        } else {
                            closeProjectDetails();
                        }
                    }
                }
            };
        } catch (e) {}
    }

    // Setup Tab Visibility / Wake-up sync (deferred to idle so Alt-Tab focus has zero frame spike)
    if (!app._visibilitySyncInitialized) {
        app._visibilitySyncInitialized = true;
        let wakeTimer = null;
        let lastWakeCheck = 0;
        const runDeferredWakeCheck = async () => {
            wakeTimer = null;
            if (document.hidden) return;
            const now = performance.now();
            if (now - lastWakeCheck < 1000) return;
            lastWakeCheck = now;
            try {
                await app.storage.ensureReady();
                const storedProjects = await app.storage.loadUiState('projects_list');
                if (storedProjects && Array.isArray(storedProjects) && storedProjects.length > 0) {
                    const storedStr = JSON.stringify(storedProjects.map(p => ({ id: p.id, name: p.name })));
                    const currentStr = JSON.stringify((app.projects || []).map(p => ({ id: p.id, name: p.name })));
                    if (storedStr !== currentStr) {
                        app.projects = storedProjects;
                        await renderProjectList(app);
                    }
                }
            } catch (e) {}
        };
        const handleWakeUp = () => {
            if (document.hidden) {
                if (wakeTimer) {
                    clearTimeout(wakeTimer);
                    wakeTimer = null;
                }
                return;
            }
            if (wakeTimer) clearTimeout(wakeTimer);
            wakeTimer = setTimeout(() => {
                if (typeof window.requestIdleCallback === 'function') {
                    window.requestIdleCallback(runDeferredWakeCheck, { timeout: 600 });
                } else {
                    runDeferredWakeCheck();
                }
            }, 500);
        };
        document.addEventListener('visibilitychange', handleWakeUp);
        window.addEventListener('focus', handleWakeUp);
    }
}

function _updateTransitionBanner(state) {
    const banner = document.getElementById('project-transition-banner');
    if (!banner) return;
    if (!state) {
        banner.classList.add('hidden');
        return;
    }
    banner.classList.remove('hidden');
    const labelEl = document.getElementById('project-transition-label');
    const pctEl = document.getElementById('project-transition-pct');
    const fillEl = document.getElementById('project-transition-fill');
    const pct = Math.max(0, Math.min(100, Math.round(state.progress || 0)));
    if (labelEl) labelEl.innerText = state.badge || 'LOADING...';
    if (pctEl) pctEl.innerText = `${pct}%`;
    if (fillEl) {
        fillEl.style.width = `${pct}%`;
        fillEl.style.background = state.mode === 'ready' ? '#00ff66' : '#ffffff';
    }
}

function _applySlotOverlayToElement(itemEl, state) {
    if (!itemEl) return;
    const thumbWrap = itemEl.querySelector('.project-thumb-wrap');
    if (!state) {
        itemEl.classList.remove('switching', 'creating');
        if (thumbWrap) {
            const existing = thumbWrap.querySelector('.project-slot-overlay');
            if (existing) existing.remove();
        }
        return;
    }

    itemEl.classList.add('active');
    itemEl.classList.toggle('creating', state.mode === 'creating');
    itemEl.classList.toggle('switching', state.mode !== 'creating');

    if (!thumbWrap) return;
    let overlay = thumbWrap.querySelector('.project-slot-overlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.className = 'project-slot-overlay';
        overlay.innerHTML = `
            <div class="project-slot-badge"></div>
            <div class="project-slot-sub"></div>
            <div class="project-slot-progress"><div class="project-slot-progress-bar"></div></div>
        `;
        thumbWrap.appendChild(overlay);
    }

    overlay.classList.toggle('is-ready', state.mode === 'ready');
    const badgeEl = overlay.querySelector('.project-slot-badge');
    const subEl = overlay.querySelector('.project-slot-sub');
    const barEl = overlay.querySelector('.project-slot-progress-bar');

    if (badgeEl) badgeEl.innerText = state.badge || 'LOADING...';
    if (subEl) {
        subEl.innerText = state.sub || '';
        subEl.style.display = state.sub ? 'block' : 'none';
    }
    if (barEl) {
        const pct = Math.max(0, Math.min(100, Math.round(state.progress || 0)));
        barEl.style.width = `${pct}%`;
    }
}

export function setProjectSlotVisual(app, id, state) {
    if (!app._projectSlotStates) {
        app._projectSlotStates = new Map();
    }

    if (!state) {
        if (id) {
            app._projectSlotStates.delete(id);
        } else {
            app._projectSlotStates.clear();
        }
    } else {
        if (!id) return;
        // Cancel any previous READY auto-clear timer whenever a new transition state starts
        if (state.mode !== 'ready' && app._slotReadyTimer) {
            clearTimeout(app._slotReadyTimer);
            app._slotReadyTimer = null;
        }
        // Single-active-slot invariant: only one project slot can own transition/ready UI at a time
        app._projectSlotStates.clear();
        app._projectSlotStates.set(id, state);
    }

    let bannerState = null;
    if (app._projectSlotStates.size > 0) {
        for (const v of app._projectSlotStates.values()) {
            bannerState = v;
        }
    }
    _updateTransitionBanner(bannerState);

    const container = document.getElementById('project-list');
    if (!container) return;

    let itemEl = id ? container.querySelector(`.project-item[data-proj-id="${id}"]`) : null;
    if (!itemEl && state) {
        renderProjectList(app);
        itemEl = container.querySelector(`.project-item[data-proj-id="${id}"]`);
    }

    const activeTargetId = app._projectSlotStates.size > 0
        ? Array.from(app._projectSlotStates.keys())[0]
        : app.currentProjectId;

    container.querySelectorAll('.project-item').forEach(el => {
        const elId = el.dataset.projId;
        const slotState = app._projectSlotStates.get(elId) || null;
        _applySlotOverlayToElement(el, slotState);
        el.classList.toggle('active', elId === activeTargetId);
    });

    if (itemEl && state && state.scrollIntoView) {
        try {
            itemEl.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        } catch (e) {
            itemEl.scrollIntoView({ block: 'nearest' });
        }
    }
}

function _formatBytesShort(bytes) {
    const n = Number(bytes) || 0;
    if (n <= 0) return '0 B';
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(n >= 100 * 1024 ? 0 : 1)} KB`;
    if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
    return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function _formatTimestamp(ts) {
    const num = Number(ts);
    if (!Number.isFinite(num) || num <= 0) return 'NOT RECORDED';
    const d = new Date(num);
    const pad = (v) => String(v).padStart(2, '0');
    const dateStr = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
    const diffMs = Math.max(0, Date.now() - num);
    const diffSec = Math.floor(diffMs / 1000);
    let rel = 'JUST NOW';
    if (diffSec >= 86400) rel = `${Math.floor(diffSec / 86400)}D AGO`;
    else if (diffSec >= 3600) rel = `${Math.floor(diffSec / 3600)}H AGO`;
    else if (diffSec >= 60) rel = `${Math.floor(diffSec / 60)}M AGO`;
    return `${dateStr} (${rel})`;
}

function _escapeHtml(str) {
    return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function _broadcastProjectsUpdated(app) {
    if (!app?._projectChannel) return;
    try {
        app._projectChannel.postMessage({
            type: 'PROJECTS_UPDATED',
            projects: app.projects,
            currentProjectId: app.currentProjectId
        });
    } catch (_) {}
}

function _updateTotalWeightBadge(app) {
    const totalEl = document.getElementById('projects-total-weight');
    if (!totalEl || !app?.projects) return;
    const cache = app._projectWeightsCache || new Map();
    let totalBytes = 0;
    let knownCount = 0;
    for (let i = 0; i < app.projects.length; i++) {
        const pid = app.projects[i].id;
        if (cache.has(pid)) {
            totalBytes += cache.get(pid) || 0;
            knownCount++;
        }
    }
    const suffix = knownCount < app.projects.length ? '+' : '';
    totalEl.innerText = `${_formatBytesShort(totalBytes)}${suffix} · ${app.projects.length}`;
}

export async function refreshProjectWeights(app, options = {}) {
    if (!app?.storage || !Array.isArray(app.projects)) return;
    if (!app._projectWeightsCache) app._projectWeightsCache = new Map();

    const forceAll = !!options.forceAll;
    const targetIds = options.targetIds ? new Set(options.targetIds) : null;
    const token = (app._weightsScanToken = (app._weightsScanToken || 0) + 1);

    const queue = app.projects
        .map(p => p.id)
        .filter(pid => {
            if (targetIds && !targetIds.has(pid)) return false;
            if (forceAll) return true;
            return !app._projectWeightsCache.has(pid);
        });

    _updateTotalWeightBadge(app);
    if (queue.length === 0) return;

    const batchSize = 3;
    for (let i = 0; i < queue.length; i += batchSize) {
        if (app._weightsScanToken !== token) return;
        const slice = queue.slice(i, i + batchSize);
        await Promise.all(slice.map(async (pid) => {
            try {
                const bytes = await app.storage.getProjectSizeBytes(pid);
                if (app._weightsScanToken !== token) return;
                app._projectWeightsCache.set(pid, bytes);
                const weightEl = document.querySelector(`.project-item[data-proj-id="${pid}"] .project-weight-tag`);
                if (weightEl) {
                    weightEl.innerText = _formatBytesShort(bytes);
                }
            } catch (_) {}
        }));
        _updateTotalWeightBadge(app);
    }
}

let _ctxMenuCleanup = null;
let _ctxConfirmTimer = null;

export function closeProjectContextMenu() {
    const menu = document.getElementById('project-context-menu');
    if (menu) menu.classList.add('hidden');
    if (_ctxConfirmTimer) {
        clearTimeout(_ctxConfirmTimer);
        _ctxConfirmTimer = null;
    }
    if (_ctxMenuCleanup) {
        _ctxMenuCleanup();
        _ctxMenuCleanup = null;
    }
}

export function closeProjectDetails() {
    const modal = document.getElementById('modal-project-details');
    if (modal) {
        modal.classList.add('hidden');
        delete modal.dataset.projId;
    }
}

export async function renameProject(app, projId, rawName) {
    if (!app || !projId) return false;
    const proj = app.projects?.find(p => p.id === projId);
    if (!proj) return false;
    const cleaned = String(rawName ?? '').trim().slice(0, 48);
    if (!cleaned || cleaned === proj.name) {
        await renderProjectList(app);
        return false;
    }
    proj.name = cleaned;
    await saveProjectsMetadata(app, app.projects);
    _broadcastProjectsUpdated(app);
    await renderProjectList(app);

    const detailsModal = document.getElementById('modal-project-details');
    if (detailsModal && !detailsModal.classList.contains('hidden') && detailsModal.dataset.projId === projId) {
        openProjectDetails(app, projId);
    }
    app._status(`RENAMED: ${cleaned.toUpperCase()}`);
    return true;
}

function _startInlineProjectRename(app, projId) {
    const container = document.getElementById('project-list');
    const item = container?.querySelector(`.project-item[data-proj-id="${projId}"]`);
    const proj = app.projects?.find(p => p.id === projId);
    if (!item || !proj) return;
    const nameEl = item.querySelector('.project-name');
    if (!nameEl) return;

    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'project-rename-input';
    input.value = proj.name || proj.id;
    input.maxLength = 48;

    let finished = false;
    const commit = async (saveChange) => {
        if (finished) return;
        finished = true;
        if (saveChange) {
            await renameProject(app, projId, input.value);
        } else {
            await renderProjectList(app);
        }
    };

    input.addEventListener('pointerdown', (e) => e.stopPropagation());
    input.addEventListener('click', (e) => e.stopPropagation());
    input.addEventListener('keydown', (e) => {
        e.stopPropagation();
        if (e.key === 'Enter') {
            e.preventDefault();
            commit(true);
        } else if (e.key === 'Escape') {
            e.preventDefault();
            commit(false);
        }
    });
    input.addEventListener('blur', () => commit(true));

    nameEl.replaceWith(input);
    input.focus();
    input.select();
}

function _openProjectContextMenu(app, projId, clientX, clientY) {
    closeProjectContextMenu();
    const menu = document.getElementById('project-context-menu');
    const proj = app.projects?.find(p => p.id === projId);
    if (!menu || !proj) return;

    const titleEl = document.getElementById('proj-ctx-title');
    const btnOpen = document.getElementById('proj-ctx-open');
    const btnRename = document.getElementById('proj-ctx-rename');
    const btnDetails = document.getElementById('proj-ctx-details');
    const btnDelete = document.getElementById('proj-ctx-delete');

    const isActive = proj.id === app.currentProjectId;
    const isDefault = proj.id === 'default';

    if (titleEl) titleEl.innerText = proj.name || proj.id;
    if (btnOpen) {
        btnOpen.disabled = isActive;
        btnOpen.innerText = isActive ? 'OPEN (ACTIVE)' : 'OPEN';
        btnOpen.onclick = (e) => {
            e.stopPropagation();
            closeProjectContextMenu();
            switchProject(app, proj.id);
        };
    }
    if (btnRename) {
        btnRename.onclick = (e) => {
            e.stopPropagation();
            closeProjectContextMenu();
            _startInlineProjectRename(app, proj.id);
        };
    }
    if (btnDetails) {
        btnDetails.onclick = (e) => {
            e.stopPropagation();
            closeProjectContextMenu();
            openProjectDetails(app, proj.id);
        };
    }
    if (btnDelete) {
        btnDelete.disabled = isDefault;
        btnDelete.classList.remove('is-confirming');
        btnDelete.innerText = isDefault ? 'DELETE (LOCKED)' : 'DELETE';
        btnDelete.onclick = (e) => {
            e.stopPropagation();
            if (isDefault) return;
            if (!btnDelete.classList.contains('is-confirming')) {
                btnDelete.classList.add('is-confirming');
                btnDelete.innerText = 'CONFIRM DELETE?';
                if (_ctxConfirmTimer) clearTimeout(_ctxConfirmTimer);
                _ctxConfirmTimer = setTimeout(() => {
                    btnDelete.classList.remove('is-confirming');
                    btnDelete.innerText = 'DELETE';
                }, 3000);
                return;
            }
            closeProjectContextMenu();
            deleteProject(app, proj.id);
        };
    }

    menu.classList.remove('hidden');
    menu.style.left = '0px';
    menu.style.top = '0px';
    const rect = menu.getBoundingClientRect();
    const x = Math.max(6, Math.min(clientX, window.innerWidth - rect.width - 8));
    const y = Math.max(6, Math.min(clientY, window.innerHeight - rect.height - 8));
    menu.style.left = `${x}px`;
    menu.style.top = `${y}px`;

    const onOutsideDown = (ev) => {
        if (!menu.contains(ev.target)) {
            closeProjectContextMenu();
        }
    };
    const onKeyDown = (ev) => {
        if (ev.key === 'Escape') closeProjectContextMenu();
    };
    const onScroll = () => closeProjectContextMenu();

    setTimeout(() => {
        window.addEventListener('pointerdown', onOutsideDown, true);
        window.addEventListener('keydown', onKeyDown, true);
        window.addEventListener('resize', onScroll);
        document.getElementById('project-list')?.addEventListener('scroll', onScroll, { passive: true });
    }, 0);

    _ctxMenuCleanup = () => {
        window.removeEventListener('pointerdown', onOutsideDown, true);
        window.removeEventListener('keydown', onKeyDown, true);
        window.removeEventListener('resize', onScroll);
        document.getElementById('project-list')?.removeEventListener('scroll', onScroll);
    };
}

export async function openProjectDetails(app, projId) {
    const modal = document.getElementById('modal-project-details');
    const body = document.getElementById('project-details-body');
    const proj = app.projects?.find(p => p.id === projId);
    if (!modal || !body || !proj) return;

    modal.dataset.projId = projId;
    modal.style.left = '50%';
    modal.style.top = '50%';
    modal.style.transform = 'translate(-50%, -50%)';
    modal.style.right = 'auto';
    modal.style.bottom = 'auto';
    modal.classList.remove('hidden');

    body.innerHTML = '<div style="font-size:9px;font-weight:900;padding:18px;text-align:center;">INSPECTING PROJECT STORAGE...</div>';

    let stats;
    try {
        stats = await app.storage.getProjectDetailsStats(projId);
    } catch (e) {
        stats = {
            projectId: projId,
            totalBytes: 0,
            breakdown: { canvasBytes: 0, layerVersionsBytes: 0, refsBytes: 0, recordingBytes: 0, historyBytes: 0, surfaceBytes: 0, otherBytes: 0 },
            sectors: 0,
            chunks: 0,
            historyCount: 0,
            redoCount: 0,
            refs: [],
            layerVersions: null,
            recording: null,
            canvasSurface: null
        };
    }
    if (modal.classList.contains('hidden') || modal.dataset.projId !== projId) return;

    if (!app._projectWeightsCache) app._projectWeightsCache = new Map();
    app._projectWeightsCache.set(projId, stats.totalBytes);
    const cardWeightEl = document.querySelector(`.project-item[data-proj-id="${projId}"] .project-weight-tag`);
    if (cardWeightEl) cardWeightEl.innerText = _formatBytesShort(stats.totalBytes);
    _updateTotalWeightBadge(app);

    const isActive = projId === app.currentProjectId;
    const s = proj.settings || {};
    const isStatic = isActive ? !!app.engine?.isStatic : !!s.isStatic;
    const width = isActive ? (app.engine?.staticWidth || s.width || 2400) : (s.width || 2400);
    const height = isActive ? (app.engine?.staticHeight || s.height || 3600) : (s.height || 3600);
    const chunkSize = isActive ? (app.engine?.chunkSize || s.chunkSize || 1024) : (s.chunkSize || 1024);
    const dpi = s.dpi || 300;
    const qualityPct = Math.round(((s.quality ?? 0.92) * 100));

    // Merge live in-memory state when inspecting the currently open canvas
    let historyCount = stats.historyCount;
    let redoCount = stats.redoCount;
    let refs = stats.refs || [];
    let layerVersions = stats.layerVersions;
    let recording = stats.recording;
    let canvasSurface = stats.canvasSurface;

    if (isActive && app.engine) {
        if (Array.isArray(app.engine.history)) historyCount = app.engine.history.length;
        if (Array.isArray(app.engine.redoStack)) redoCount = app.engine.redoStack.length;
        if (Array.isArray(app.engine.referenceImages) && app.engine.referenceImages.length > 0) {
            refs = app.engine.referenceImages.map((r, idx) => ({
                name: r?.name || `REF_${idx + 1}`
            }));
        }
        if (app.layerVersions?.trees && app.layerVersions.trees.size > 0) {
            const layersSummary = {};
            let totalNodes = 0;
            let nonEmptyNodes = 0;
            app.layerVersions.trees.forEach((tree, lIdx) => {
                const nodes = Array.from(tree.nodes.values());
                const activeCount = nodes.filter(n => n && !n.isEmpty).length;
                layersSummary[lIdx] = { total: nodes.length, nonEmpty: activeCount };
                totalNodes += nodes.length;
                nonEmptyNodes += activeCount;
            });
            layerVersions = { totalNodes, nonEmptyNodes, layers: layersSummary };
        }
        if (app.recorder && Array.isArray(app.recorder.frames) && app.recorder.frames.length > 0) {
            const frameCount = app.recorder.frames.length;
            const fps = Math.max(1, Number(app.recorder.playbackFps) || 24);
            recording = {
                frameCount,
                pageCount: app.recorder._persistedPageCount || 0,
                playbackFps: fps,
                strideInterval: app.recorder.strideInterval || 1,
                qualityScale: app.recorder.qualityScale || 1,
                isRecording: !!app.recorder.isRecording,
                durationSec: frameCount / fps
            };
        }
        if (app.engine.surfaceManager) {
            const liveSurf = app.engine.surfaceManager.serialize?.();
            if (liveSurf) canvasSurface = liveSurf;
        }
    }

    const thumbSrc = (app._projectThumbsCache && app._projectThumbsCache.get(projId)) || proj.thumbnail || '';
    const thumbHtml = thumbSrc
        ? `<img class="proj-det-thumb" src="${_escapeHtml(thumbSrc)}" alt="">`
        : `<div class="proj-det-thumb">${_escapeHtml((proj.name || '?')[0].toUpperCase())}</div>`;

    const sizeText = isStatic
        ? `STATIC ${width} × ${height} PX`
        : `INFINITE (${chunkSize}PX CHUNKS)`;

    const savedText = proj.lastSavedAt ? _formatTimestamp(proj.lastSavedAt) : 'NOT RECORDED YET';
    const createdText = proj.createdAt ? _formatTimestamp(proj.createdAt) : 'PRE-TRACKING';
    const saveCount = Number(proj.saveCount) || 0;

    let lvText = 'NONE';
    if (layerVersions && layerVersions.totalNodes > 0) {
        const perLayer = Object.keys(layerVersions.layers)
            .sort((a, b) => Number(a) - Number(b))
            .map(l => `L${l}:${layerVersions.layers[l].total}`)
            .join(' · ');
        lvText = `${layerVersions.totalNodes} VERSIONS (${perLayer})`;
    }

    let refsText = 'NONE';
    if (refs.length > 0) {
        const previewNames = refs.slice(0, 3).map(r => r.name).join(', ');
        const extra = refs.length > 3 ? ` +${refs.length - 3}` : '';
        refsText = `${refs.length} IMAGE${refs.length > 1 ? 'S' : ''} (${previewNames}${extra})`;
    }

    let recText = 'NONE';
    if (recording && recording.frameCount > 0) {
        const statusTag = recording.isRecording ? 'REC ACTIVE · ' : '';
        recText = `${statusTag}${recording.frameCount} FRAMES · ${recording.durationSec.toFixed(1)}S @ ${recording.playbackFps}FPS`;
    }

    let surfText = 'NONE (FLAT)';
    if (canvasSurface && canvasSurface.type && canvasSurface.type !== 'none') {
        const presetLabel = canvasSurface.type === 'created'
            ? (canvasSurface.customSurfaceName || 'CUSTOM CANVAS')
            : (SURFACE_PRESETS[canvasSurface.type]?.label || canvasSurface.type.toUpperCase());
        const scaleVal = Math.round(canvasSurface.scale || 0);
        const reliefPct = Math.round((canvasSurface.relief || 0) * 100);
        surfText = `${presetLabel} (SC ${scaleVal} · REL ${reliefPct}%)`;
    }

    const bd = stats.breakdown;
    const totalSafe = Math.max(1, stats.totalBytes);
    const segments = [
        { label: 'PAINT', bytes: bd.canvasBytes, color: '#000000' },
        { label: 'VERSIONS', bytes: bd.layerVersionsBytes, color: '#2563eb' },
        { label: 'REFS', bytes: bd.refsBytes, color: '#059669' },
        { label: 'REC', bytes: bd.recordingBytes, color: '#dc2626' },
        { label: 'HISTORY', bytes: bd.historyBytes, color: '#d97706' },
        { label: 'SURFACE', bytes: bd.surfaceBytes, color: '#7c3aed' },
        { label: 'OTHER', bytes: bd.otherBytes, color: '#6b7280' }
    ];
    const barHtml = segments
        .filter(seg => seg.bytes > 0)
        .map(seg => `<div class="proj-det-bar-seg" style="width:${((seg.bytes / totalSafe) * 100).toFixed(2)}%;background:${seg.color};" title="${seg.label}: ${_formatBytesShort(seg.bytes)}"></div>`)
        .join('');

    const storageSub = isStatic
        ? `${stats.chunks} LAYER CHUNKS`
        : `${stats.sectors} SECTORS · ${stats.chunks} CHUNKS`;

    body.innerHTML = `
        <div class="proj-det-head">
            ${thumbHtml}
            <div class="proj-det-title-wrap">
                <div class="proj-det-name-row">
                    <span id="proj-det-name-text" class="proj-det-name">${_escapeHtml(proj.name || proj.id)}</span>
                    ${isActive ? '<span class="proj-det-active-tag">ACTIVE</span>' : ''}
                </div>
                <div class="proj-det-sub">ID: ${_escapeHtml(proj.id)}</div>
            </div>
        </div>

        <div class="proj-det-grid">
            <div class="proj-det-card">
                <span class="proj-det-k">CANVAS SIZE</span>
                <span class="proj-det-v">${_escapeHtml(sizeText)}</span>
            </div>
            <div class="proj-det-card">
                <span class="proj-det-k">DPI / WEBP</span>
                <span class="proj-det-v">${dpi} DPI · ${qualityPct}%</span>
            </div>
            <div class="proj-det-card">
                <span class="proj-det-k">TOTAL WEIGHT</span>
                <span class="proj-det-v">${_formatBytesShort(stats.totalBytes)}</span>
            </div>
            <div class="proj-det-card">
                <span class="proj-det-k">CHUNKS / SECTORS</span>
                <span class="proj-det-v">${storageSub}</span>
            </div>
        </div>

        <div class="proj-det-section">
            <div class="proj-det-section-title">
                <span>TIMELINE &amp; ITERATIONS</span>
                <span>${saveCount} SAVES</span>
            </div>
            <div class="proj-det-row"><span>LAST SAVED</span><span class="proj-det-row-val">${_escapeHtml(savedText)}</span></div>
            <div class="proj-det-row"><span>CREATED</span><span class="proj-det-row-val">${_escapeHtml(createdText)}</span></div>
            <div class="proj-det-row"><span>UNDO / REDO</span><span class="proj-det-row-val">${historyCount} UNDO · ${redoCount} REDO STEPS</span></div>
        </div>

        <div class="proj-det-section">
            <div class="proj-det-section-title">
                <span>ASSETS &amp; GENERATED CANVAS</span>
            </div>
            <div class="proj-det-row"><span>LAYER VERSIONS</span><span class="proj-det-row-val">${_escapeHtml(lvText)}</span></div>
            <div class="proj-det-row"><span>REFERENCE IMAGES</span><span class="proj-det-row-val">${_escapeHtml(refsText)}</span></div>
            <div class="proj-det-row"><span>RECORDING</span><span class="proj-det-row-val">${_escapeHtml(recText)}</span></div>
            <div class="proj-det-row"><span>GENERATED CANVAS</span><span class="proj-det-row-val">${_escapeHtml(surfText)}</span></div>
        </div>

        <div class="proj-det-section">
            <div class="proj-det-section-title">
                <span>WEIGHT BREAKDOWN</span>
                <span>${stats.totalBytes.toLocaleString()} B</span>
            </div>
            <div class="proj-det-bar">${barHtml}</div>
            <div class="proj-det-row"><span>PAINT CHUNKS</span><span class="proj-det-row-val">${_formatBytesShort(bd.canvasBytes)}</span></div>
            <div class="proj-det-row"><span>LAYER VERSIONS</span><span class="proj-det-row-val">${_formatBytesShort(bd.layerVersionsBytes)}</span></div>
            <div class="proj-det-row"><span>REFERENCES / REC</span><span class="proj-det-row-val">${_formatBytesShort(bd.refsBytes)} / ${_formatBytesShort(bd.recordingBytes)}</span></div>
            <div class="proj-det-row"><span>HISTORY / SURFACE / META</span><span class="proj-det-row-val">${_formatBytesShort(bd.historyBytes)} / ${_formatBytesShort(bd.surfaceBytes)} / ${_formatBytesShort(bd.otherBytes)}</span></div>
        </div>

        <div class="proj-det-actions">
            <button type="button" id="btn-det-open" class="brutal-btn" ${isActive ? 'disabled' : ''}>${isActive ? 'OPENED' : 'OPEN'}</button>
            <button type="button" id="btn-det-rename" class="brutal-btn">RENAME</button>
            ${projId !== 'default' ? '<button type="button" id="btn-det-delete" class="brutal-btn" style="color:#c00;">DELETE</button>' : ''}
        </div>
    `;

    const btnOpen = document.getElementById('btn-det-open');
    if (btnOpen && !isActive) {
        btnOpen.onclick = () => {
            closeProjectDetails();
            switchProject(app, projId);
        };
    }

    const btnRename = document.getElementById('btn-det-rename');
    if (btnRename) {
        btnRename.onclick = () => {
            const nameTextEl = document.getElementById('proj-det-name-text');
            if (!nameTextEl) return;
            const input = document.createElement('input');
            input.type = 'text';
            input.className = 'proj-det-rename-input';
            input.value = proj.name || proj.id;
            input.maxLength = 48;
            let done = false;
            const commit = async (saveChange) => {
                if (done) return;
                done = true;
                if (saveChange) {
                    const changed = await renameProject(app, projId, input.value);
                    if (!changed) openProjectDetails(app, projId);
                } else {
                    openProjectDetails(app, projId);
                }
            };
            input.addEventListener('keydown', (e) => {
                e.stopPropagation();
                if (e.key === 'Enter') { e.preventDefault(); commit(true); }
                else if (e.key === 'Escape') { e.preventDefault(); commit(false); }
            });
            input.addEventListener('blur', () => commit(true));
            nameTextEl.replaceWith(input);
            input.focus();
            input.select();
        };
    }

    const btnDelete = document.getElementById('btn-det-delete');
    if (btnDelete) {
        btnDelete.onclick = () => {
            if (!btnDelete.classList.contains('is-confirming')) {
                btnDelete.classList.add('is-confirming');
                btnDelete.style.background = '#d00';
                btnDelete.style.color = '#fff';
                btnDelete.innerText = 'CONFIRM?';
                setTimeout(() => {
                    if (btnDelete.isConnected) {
                        btnDelete.classList.remove('is-confirming');
                        btnDelete.style.background = '';
                        btnDelete.style.color = '#c00';
                        btnDelete.innerText = 'DELETE';
                    }
                }, 3000);
                return;
            }
            closeProjectDetails();
            deleteProject(app, projId);
        };
    }
}

export async function renderProjectList(app) {
    const container = document.getElementById('project-list');
    if (!container) return;
    if (!app._projectWeightsCache) app._projectWeightsCache = new Map();
    const prevScrollTop = container.scrollTop;
    container.innerHTML = '';

    const activeTargetId = (app._projectSlotStates && app._projectSlotStates.size > 0)
        ? Array.from(app._projectSlotStates.keys())[0]
        : app.currentProjectId;

    let bannerState = null;
    if (app._projectSlotStates && app._projectSlotStates.size > 0) {
        for (const v of app._projectSlotStates.values()) {
            bannerState = v;
        }
    }
    _updateTransitionBanner(bannerState);

    app.projects.forEach(proj => {
        const item = document.createElement('div');
        item.className = 'project-item';
        item.dataset.projId = proj.id;
        item.title = 'CLICK TO OPEN · RIGHT-CLICK FOR OPTIONS';
        if (proj.id === activeTargetId) item.classList.add('active');

        const thumbContainer = document.createElement('div');
        thumbContainer.className = 'project-thumb-wrap';
        const thumbSrc = (app._projectThumbsCache && app._projectThumbsCache.get(proj.id)) || proj.thumbnail || '';

        if (thumbSrc) {
            const thumb = document.createElement('img');
            thumb.className = 'project-thumb';
            thumb.src = thumbSrc;
            thumb.style.width = '100%';
            thumb.style.height = '100%';
            thumb.style.objectFit = 'cover';
            thumb.style.marginBottom = '0';
            thumb.style.border = 'none';
            thumbContainer.appendChild(thumb);
        } else {
            const placeholder = document.createElement('div');
            placeholder.innerText = proj.name ? proj.name[0].toUpperCase() : '?';
            placeholder.style.fontSize = '24px';
            placeholder.style.fontWeight = '900';
            placeholder.style.opacity = '0.2';
            thumbContainer.appendChild(placeholder);
        }
        item.appendChild(thumbContainer);

        const name = document.createElement('div');
        name.className = 'project-name';
        name.innerText = proj.name || proj.id;
        item.appendChild(name);

        const metaRow = document.createElement('div');
        metaRow.className = 'project-meta-row';
        const dimSpan = document.createElement('span');
        dimSpan.className = 'project-dim-tag';
        dimSpan.innerText = proj.settings?.isStatic
            ? `${proj.settings.width || 2400}x${proj.settings.height || 3600}`
            : 'INF';
        const weightSpan = document.createElement('span');
        weightSpan.className = 'project-weight-tag';
        weightSpan.innerText = app._projectWeightsCache.has(proj.id)
            ? _formatBytesShort(app._projectWeightsCache.get(proj.id))
            : '...';
        metaRow.appendChild(dimSpan);
        metaRow.appendChild(weightSpan);
        item.appendChild(metaRow);

        if (proj.id !== 'default') {
            const delBtn = document.createElement('button');
            delBtn.className = 'btn-delete-proj';
            delBtn.innerText = 'X';
            delBtn.title = 'DELETE PROJECT';
            delBtn.onclick = (e) => {
                e.stopPropagation();
                if (item.classList.contains('switching') || item.classList.contains('creating')) return;
                if (delBtn.innerText === 'X') {
                    delBtn.innerText = '?';
                    delBtn.style.background = '#000';
                    delBtn.style.color = '#fff';
                    delBtn.title = 'CLICK AGAIN TO CONFIRM DELETION';
                    
                    // Reset to "X" if they don't click again within 3 seconds
                    setTimeout(() => {
                        if (delBtn.innerText === '?') {
                            delBtn.innerText = 'X';
                            delBtn.style.background = '#f00';
                            delBtn.style.color = '#fff';
                            delBtn.title = 'DELETE PROJECT';
                        }
                    }, 3000);
                } else {
                    deleteProject(app, proj.id);
                }
            };
            item.appendChild(delBtn);
        }

        item.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            e.stopPropagation();
            if (item.classList.contains('switching') || item.classList.contains('creating')) return;
            _openProjectContextMenu(app, proj.id, e.clientX, e.clientY);
        });

        // Instant visual tactile touch/click feedback on pointerdown without shifting layout
        item.addEventListener('pointerdown', (e) => {
            if (e.target.closest('.btn-delete-proj, .project-rename-input')) return;
            if (e.button !== undefined && e.button !== 0 && e.pointerType === 'mouse') return;
            if (proj.id !== app.currentProjectId && !app._isSwitchingProject) {
                setProjectSlotVisual(app, proj.id, {
                    mode: 'loading',
                    badge: 'LOADING...',
                    sub: proj.settings?.isStatic ? `${proj.settings.width}x${proj.settings.height}` : 'INFINITE',
                    progress: 10
                });

                const cleanupIfAborted = () => {
                    setTimeout(() => {
                        if (!app._isSwitchingProject && app.currentProjectId !== proj.id) {
                            const activeState = app._projectSlotStates?.get(proj.id);
                            if (activeState && activeState.progress === 10 && activeState.badge === 'LOADING...') {
                                setProjectSlotVisual(app, null, null);
                            }
                        }
                    }, 120);
                };
                window.addEventListener('pointerup', cleanupIfAborted, { once: true });
                window.addEventListener('pointercancel', cleanupIfAborted, { once: true });
                // Safety sweep in case pointerup occurs outside window or loses capture
                setTimeout(() => {
                    if (!app._isSwitchingProject && app.currentProjectId !== proj.id) {
                        const activeState = app._projectSlotStates?.get(proj.id);
                        if (activeState && activeState.progress === 10 && activeState.badge === 'LOADING...') {
                            setProjectSlotVisual(app, null, null);
                        }
                    }
                }, 600);
            }
        });

        item.onclick = (e) => {
            if (e.target.closest('.project-rename-input')) return;
            e.stopPropagation();
            closeProjectContextMenu();
            switchProject(app, proj.id);
        };

        const activeState = app._projectSlotStates ? app._projectSlotStates.get(proj.id) : null;
        if (activeState) {
            _applySlotOverlayToElement(item, activeState);
        }

        container.appendChild(item);
    });
    container.scrollTop = prevScrollTop;
    refreshProjectWeights(app);
}

export async function switchProject(app, id, options = {}) {
    const isNewProject = !!options.isNewProject;
    if (!id) return;
    if (!app._isSwitchingProject && id === app.currentProjectId && !isNewProject) return;

    // If user clicks the exact project currently mid-switch and nothing else is queued, avoid restarting it
    if (app._isSwitchingProject && id === app._activeSwitchTargetId && !isNewProject && !app._queuedSwitchId) {
        return;
    }

    if (app._slotReadyTimer) {
        clearTimeout(app._slotReadyTimer);
        app._slotReadyTimer = null;
    }

    // Increment generation synchronously BEFORE any async yield or queue handoff
    const switchToken = ++app._switchProjectGeneration;

    const targetProj = app.projects.find(p => p.id === id);
    const targetName = targetProj ? (targetProj.name || id) : id;
    const targetSub = targetProj?.settings?.isStatic
        ? `${targetProj.settings.width || 2400}x${targetProj.settings.height || 3600}`
        : 'INFINITE';

    // STEP 1: INSTANT VISUAL FEEDBACK (0 ms)
    // Highlight the new target and synchronously clear any stale overlay from previous projects
    setProjectSlotVisual(app, id, {
        mode: isNewProject ? 'creating' : 'loading',
        badge: isNewProject ? 'CREATING...' : 'LOADING...',
        sub: targetSub,
        progress: 15,
        scrollIntoView: isNewProject
    });
    app._status(isNewProject ? `CREATING ${targetName.toUpperCase()}...` : `LOADING ${targetName.toUpperCase()}...`);

    // If another switch is actively running, queue this target (latest click wins) and return immediately
    if (app._isSwitchingProject) {
        app._queuedSwitchId = id;
        app._queuedSwitchOptions = options;
        return;
    }

    app._isSwitchingProject = true;
    app._activeSwitchTargetId = id;
    if (app.layerColorController?.isOpen) {
        try { app.layerColorController.cancel(); } catch (_) {}
    }
    if (app.layerVersions?.isOpen) {
        try { app.layerVersions.cancelModal(); } catch (_) {}
    }
    if (app.imgHandler?.modal && !app.imgHandler.modal.classList.contains('hidden')) {
        try { app.imgHandler.closeEditor(); } catch (_) {}
    }
    if (app.engine) {
        app.engine._isLoadingProject = true;
    }

    try {
        // Yield a frame so the browser paints the active slot & progress UI immediately (capped so throttled rAF never stalls)
        await new Promise(r => {
            let done = false;
            const finish = () => {
                if (done) return;
                done = true;
                r();
            };
            const t = setTimeout(finish, 80);
            requestAnimationFrame(() => setTimeout(() => {
                clearTimeout(t);
                finish();
            }, 0));
        });

        if (switchToken !== app._switchProjectGeneration || app._queuedSwitchId) return;

        const outgoingId = app.currentProjectId;

        if (app.engine && app.engine.isDrawing) {
            app.engine._endStroke();
        }
        if (app._clearSaveTimer) {
            app._clearSaveTimer();
        }

        // Wait for any in-flight auto-save/hot-save to finish cleanly (bounded so a wedged save never deadlocks project switching)
        if (app._activeSavePromise) {
            setProjectSlotVisual(app, id, {
                mode: isNewProject ? 'creating' : 'loading',
                badge: 'FINISHING SAVE...',
                sub: targetSub,
                progress: 22
            });
            app._status('FINISHING SAVE...');
            try {
                await Promise.race([
                    app._activeSavePromise,
                    new Promise(r => setTimeout(r, 12000))
                ]);
            } catch (e) {}
            if (switchToken !== app._switchProjectGeneration || app._queuedSwitchId) return;
        }

        if (app.tipManager?.flushPendingSave) {
            app.tipManager.flushPendingSave();
        }
        if (app._brushSettingsDirty || (app._dirtyTools && app._dirtyTools.size > 0)) {
            app._saveBrushSettings?.(true);
        }
        if (app.storage?.flushPendingWrites) {
            await app.storage.flushPendingWrites().catch(() => {});
        }

        let shouldSaveProjectsList = !!options.projectsListDirty;

        // Save outgoing project ONLY if it actually has unsaved changes or completed loading without a thumbnail
        if (outgoingId && outgoingId !== id) {
            const hasDirtyChunks = app.engine && app.engine.dirtyChunks && app.engine.dirtyChunks.size > 0;
            const hasDirtyRefs = !!(app.engine && app.engine.refsDirty);
            const hasDirtyLayerOrder = !!(app.engine && app.engine.layerOrderDirty);
            const hasDirtyLayerSettings = !!(app.engine && app.engine.layerSettingsDirty);
            const hasDirtyLayerVersions = !!(app.layerVersions && app.layerVersions._dirtyPersist);
            const isDirty = hasDirtyChunks || hasDirtyRefs || hasDirtyLayerOrder || hasDirtyLayerSettings || hasDirtyLayerVersions;
            const currentProj = app.projects ? app.projects.find(p => p.id === outgoingId) : null;
            const outgoingReady = app._projectLoadedCompletely !== false;
            const existingThumb = (app._projectThumbsCache && app._projectThumbsCache.get(outgoingId)) || currentProj?.thumbnail;
            const needsThumb = outgoingReady && (!existingThumb);

            if (isDirty || needsThumb) {
                if (switchToken !== app._switchProjectGeneration || app._queuedSwitchId) {
                    // Still save dirty work before yielding if chunks/refs are dirty, but don't overwrite the newer card's badge
                } else {
                    setProjectSlotVisual(app, id, {
                        mode: isNewProject ? 'creating' : 'loading',
                        badge: 'SAVING PREV...',
                        sub: targetSub,
                        progress: 35
                    });
                    app._status(`SAVING PREVIOUS PROJECT...`);
                }

                if (outgoingReady && (needsThumb || isDirty)) {
                    const thumbnail = await generateThumbnail(app, { skipGpuPromote: true });
                    if (thumbnail) {
                        if (!app._projectThumbsCache) app._projectThumbsCache = new Map();
                        app._projectThumbsCache.set(outgoingId, thumbnail);
                        app.storage.saveProjectThumb(outgoingId, thumbnail).catch(() => {});
                    }
                }

                if (isDirty) {
                    // Save ONLY dirty chunks & refs (never force re-encoding clean chunks!)
                    await saveProject(app, false, outgoingId);
                }
            }

            if (outgoingReady && app.engine && app.engine.saveViewport) {
                app.engine.saveViewport(outgoingId);
            }
            if (app.layerVersions?.flushOutgoingProject) {
                await app.layerVersions.flushOutgoingProject(outgoingId);
            }
        }

        // Check if user clicked a different project while we were saving
        if (switchToken !== app._switchProjectGeneration || app._queuedSwitchId) return;

        // STEP 2: PREPARE & LOAD TARGET PROJECT
        setProjectSlotVisual(app, id, {
            mode: isNewProject ? 'creating' : 'loading',
            badge: isNewProject ? 'INIT CANVAS...' : 'LOADING...',
            sub: targetSub,
            progress: 65
        });
        app._status(isNewProject ? `INIT ${targetName.toUpperCase()}...` : `LOADING ${targetName.toUpperCase()}...`);

        // Safely set the new project ID across all subsystems
        app.currentProjectId = id;
        app.storage.setProjectId(id);
        if (app.engine) app.engine.currentProjectId = id;

        // Persist global metadata concurrently in IDB uiState compartment
        const metaSaves = [app.storage.saveUiState('current_project_id', id, true)];
        if (shouldSaveProjectsList) {
            metaSaves.push(saveProjectsMetadata(app, app.projects));
        }
        const metaSavePromise = Promise.all(metaSaves).then(() => {
            if (shouldSaveProjectsList && app._projectChannel) {
                try {
                    app._projectChannel.postMessage({
                        type: 'PROJECTS_UPDATED',
                        projects: app.projects,
                        currentProjectId: id
                    });
                } catch (e) {}
            }
        }).catch(() => {});

        // Load project settings (fast-path skips empty IDB read for brand-new projects)
        await app.loadProjectSettings(id, { isNewProject });

        if (switchToken !== app._switchProjectGeneration || app._queuedSwitchId) return;

        // Load project settings into engine
        const project = app.projects.find(p => p.id === id);
        const settings = project ? project.settings : {};

        app.engine.chunkSize = settings.chunkSize || 1024;
        app.engine.saveQuality = settings.quality || 0.92;
        app.engine.isStatic = settings.isStatic || false;
        app.engine.staticWidth = settings.width || 2400;
        app.engine.staticHeight = settings.height || 3600;
        app.engine.dpiScale = 1.0;

        // Mark partial until loadProject / new init finishes so an aborted load won't overwrite thumbnails
        app._projectLoadedCompletely = false;

        // Wipe engine & transient solver state cleanly while preserving compiled WebGL shader programs
        app.engine.resetEngineState(outgoingId);
        app.engine._updateSelectionPreview();
        await app.engine.loadViewport(id);
        if (app.engine.setupBoard) {
            app.engine.setupBoard();
        }
        syncStaticSettingsUI(app);

        // Sync UI settings
        const spacingEl = document.getElementById('settings-brush-spacing');
        if (spacingEl) spacingEl.value = app.engine.brush.spacing;
        const spacingValEl = document.getElementById('brush-spacing-val');
        if (spacingValEl && Number.isFinite(app.engine.brush.spacing)) {
            spacingValEl.innerText = `${(app.engine.brush.spacing * 100).toFixed(1)}%`;
        }

        if (isNewProject) {
            // Fast-path: brand-new project has 0 chunks, 0 refs, 0 history, 0 timelapse frames!
            if (app.layerVersions?.resetForProject) {
                app.layerVersions.resetForProject();
            }
            if (app.recorder && typeof app.recorder.resetSession === 'function') {
                app.recorder.resetSession();
            }
            if (app.engine) {
                try {
                    const initChunk = app.engine._getChunk(0, 0);
                    if (initChunk) {
                        app.engine._ensureStrokeCanvas(initChunk);
                    }
                    app.engine.refresh();
                } catch (err) {
                    console.warn('[NEW PROJECT] Chunk pre-warming notice:', err);
                }
            }
            app.layerVersions?.ensureQuickStripMounted?.({ allowDefaultInit: true });
            await metaSavePromise;
        } else {
            // Load incoming project data with live progress updates on the slot card
            await loadProject(app, id, switchToken, (pct) => {
                if (switchToken !== app._switchProjectGeneration || app._queuedSwitchId) return;
                setProjectSlotVisual(app, id, {
                    mode: 'loading',
                    badge: `LOADING ${pct}%`,
                    sub: targetSub,
                    progress: 65 + Math.round(pct * 0.30)
                });
            });

            if (switchToken !== app._switchProjectGeneration || app._queuedSwitchId) return;

            if (app.engine) {
                try {
                    const initChunk = app.engine._getChunk(0, 0);
                    if (initChunk) {
                        app.engine._ensureStrokeCanvas(initChunk);
                    }
                } catch (err) {
                    console.warn('[SWITCH] Chunk pre-warming notice:', err);
                }
            }

            if (app.recorder && typeof app.recorder.onProjectSwitched === 'function') {
                await app.recorder.onProjectSwitched(id);
            }
            await metaSavePromise;
        }

        if (switchToken !== app._switchProjectGeneration || app._queuedSwitchId) return;

        app._projectLoadedCompletely = true;
        app._updateRefImageList();

        // Show crisp completion state on the slot briefly while canvas is already interactive!
        setProjectSlotVisual(app, id, {
            mode: 'ready',
            badge: isNewProject ? 'CREATED ✓' : 'READY ✓',
            sub: targetSub,
            progress: 100
        });
        renderProjectList(app);

        app._status('READY');

        // Re-warm active brush/GPU pipelines after project switch or new canvas creation
        if (typeof app.schedulePostSwitchWarmup === 'function') {
            app.schedulePostSwitchWarmup();
        }

        app._slotReadyTimer = setTimeout(() => {
            app._slotReadyTimer = null;
            if (app._switchProjectGeneration === switchToken) {
                setProjectSlotVisual(app, null, null);
            }
        }, 450);
    } catch (err) {
        console.error("Project switch failed:", err);
        if (app._switchProjectGeneration === switchToken) {
            setProjectSlotVisual(app, null, null);
        }
        app._status('SWITCH ERROR');
    } finally {
        app._isSwitchingProject = false;
        app._activeSwitchTargetId = null;
        // If another switch was requested, process it immediately
        if (app._queuedSwitchId) {
            const nextId = app._queuedSwitchId;
            const nextOpts = app._queuedSwitchOptions || {};
            app._queuedSwitchId = null;
            app._queuedSwitchOptions = null;
            switchProject(app, nextId, nextOpts);
        } else {
            if (app.engine) {
                app.engine._isLoadingProject = false;
                app.engine._resetInteractionState({ cancelActive: false });
            }
            if (app._switchProjectGeneration === switchToken && !app._slotReadyTimer) {
                // If we exited early without hitting READY and without a queued switch, ensure overlays are cleared
                setProjectSlotVisual(app, null, null);
            }
        }
    }
}

export async function deleteProject(app, id) {
    if (id === 'default') {
        app._status('CANNOT DELETE STANDARD PROJECT');
        return;
    }

    closeProjectContextMenu();
    const detailsModal = document.getElementById('modal-project-details');
    if (detailsModal && detailsModal.dataset.projId === id) {
        closeProjectDetails();
    }
    
    app._status('DELETING...');
    try {
        if (app.storage && typeof app.storage.deleteProjectStoredData === 'function') {
            await app.storage.deleteProjectStoredData(id);
        }
    } catch (e) {
        console.error("Purging storage for deleted project failed", e);
    }
    
    app.projects = app.projects.filter(p => p.id !== id);
    if (app._projectThumbsCache) app._projectThumbsCache.delete(id);
    if (app._projectWeightsCache) app._projectWeightsCache.delete(id);
    await saveProjectsMetadata(app, app.projects);
    _broadcastProjectsUpdated(app);

    // If we deleted the active project, cleanly switch to default
    if (id === app.currentProjectId) {
        app._isSwitchingProject = false;
        await switchProject(app, 'default');
    } else {
        await renderProjectList(app);
        app._status('PROJECT DELETED');
    }
}

// Process tasks in controlled batches to avoid thread/layout exhaustion (especially on mobile devices!)
async function runInBatches(tasks, batchSize = 12, onProgress = null, shouldAbort = null) {
    for (let i = 0; i < tasks.length; i += batchSize) {
        if (shouldAbort && shouldAbort()) return;
        const batch = tasks.slice(i, i + batchSize);
        await Promise.all(batch.map(fn => fn()));
        if (shouldAbort && shouldAbort()) return;
        if (onProgress) {
            onProgress(i + batch.length, tasks.length);
        }
        // Yield to the main/UI thread with a microtask break to ensure the browser paints intermediate frames and processes inputs!
        await new Promise(resolve => setTimeout(resolve, 4));
    }
}

export async function loadProject(app, targetProjectId = null, switchToken = null, onProgress = null) {
    const projId = targetProjectId || app.currentProjectId;
    console.log(`[PERF] loadProject(${projId}) started`);
    const tLoadStart = performance.now();
    app._status('LOADING...');
    app.engine.selectedRefIndex = -1; // Ensure de-selected on load
    if (app.engine && app.engine.flushPendingGpuCommits) {
        app.engine.flushPendingGpuCommits();
    }
    try {
        if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;

        const tRefsStart = performance.now();
        const refs = await app.storage.loadSetting('referenceImages', projId);
        console.log(`[PERF] Loaded reference settings from storage in ${(performance.now() - tRefsStart).toFixed(2)}ms`);

        if (refs && Array.isArray(refs) && refs.length > 0) {
            if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;
            const tRefsImagesStart = performance.now();
            const refPromises = refs.map((r) => {
                return () => (async () => {
                    const img = new Image();
                    await new Promise(res => {
                        const timer = setTimeout(() => {
                            img.src = '';
                            res();
                        }, 1200);
                        img.onload = () => { clearTimeout(timer); res(); };
                        img.onerror = () => { clearTimeout(timer); res(); };
                        img.src = r.src;
                    });
                    if (img.width > 0) {
                        const refObj = app.engine.addReferenceImage(img, r.name, r.x, r.y, {
                            rotation: r.rotation,
                            scale: r.scale,
                            opacity: r.opacity,
                            mirrorX: r.mirrorX,
                            mirrorY: r.mirrorY
                        }, false);
                        if (refObj && r.extractedPalette) {
                            refObj.extractedPalette = r.extractedPalette;
                        }
                    }
                })();
            });
            await runInBatches(refPromises, 6);
            app._updateRefImageList();
            console.log(`[PERF] Reference images decoding and layout took ${(performance.now() - tRefsImagesStart).toFixed(2)}ms`);
        }

        if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;

        // 1. LEGACY MIGRATION
        const legacyKeys = await app.storage.getAllLegacyKeys(projId);
        if (legacyKeys.length > 0) {
            app._status('MIGRATING...');
            const legacyPromises = legacyKeys.map((key) => {
                return () => (async () => {
                    const normalizedKey = key.replace(/minus/g, '-');
                    const parts = normalizedKey.split('_');
                    const cy = parseInt(parts[parts.length - 1], 10);
                    const cx = parseInt(parts[parts.length - 2], 10);
                    const layerId = parseInt(parts[parts.length - 3], 10);
                    
                    if (isNaN(layerId) || layerId <= 0 || layerId >= LAYERS_COUNT) {
                        return;
                    }

                    const dataUrl = await app.storage.loadLegacyChunk(key);
                    if (dataUrl) {
                        const bmp = await decodeChunkData(dataUrl);
                        if (bmp) {
                            const chunk = app.engine._getChunk(cx, cy);
                            if (chunk && chunk.ctxs[layerId]) {
                                chunk.ctxs[layerId].drawImage(bmp, 0, 0);
                                if (chunk.isEmpty) chunk.isEmpty[layerId] = false;
                                if (chunk.gpuDirty) chunk.gpuDirty[layerId] = true;
                                if (app.engine.gpuRenderer) {
                                    app.engine.gpuRenderer.markChunkLayerDirty(chunk, layerId);
                                }
                                app.engine._markDirty(`${cx},${cy}`, layerId, false);
                            }
                            if (bmp.close) bmp.close();
                        }
                    }
                    await app.storage.deleteLegacyChunk(key);
                })();
            });
            await runInBatches(legacyPromises, 12);
        }

        if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;

        // 2. SECTOR LOADING
        const tSectorKeysStart = performance.now();
        const sectorKeys = await app.storage.getAllSectorKeys(projId);
        console.log(`[PERF] Retrieved ${sectorKeys.length} sector keys for ${projId} in ${(performance.now() - tSectorKeysStart).toFixed(2)}ms`);
        
        const tSectorsLoadStart = performance.now();
        // Load all sectors in a single batch transaction from the indexedDB store
        const batchResults = await app.storage.loadSectorsBatch(sectorKeys);
        const sectors = batchResults.map(({ key, sector }) => {
            if (!sector) return null;
            const parts = key.split('_'); 
            const sy = parseInt(parts[parts.length - 1].replace('minus', '-'), 10);
            const sx = parseInt(parts[parts.length - 2].replace('minus', '-'), 10);
            return { sx, sy, sector };
        }).filter(Boolean);
        console.log(`[PERF] Loading sector metadata took ${(performance.now() - tSectorsLoadStart).toFixed(2)}ms`);

        if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;

        // First pass: analyze project-wide chunk key format across all loaded sectors
        let projectVotesLCXCY = 0;
        let projectVotesCXYL = 0;
        for (const { sx, sy, sector } of sectors) {
            if (sector && sector.chunks) {
                const taggedFmt = (sector.keyFormat === 'l_cx_cy' || sector.keyFormat === 'cx_cy_l') ? sector.keyFormat : null;
                const sectorFmt = taggedFmt || detectSectorChunkKeyFormat(sector.chunks, sx, sy);
                if (sectorFmt === 'cx_cy_l') projectVotesCXYL++;
                else if (sectorFmt === 'l_cx_cy') projectVotesLCXCY++;
            }
        }
        const defaultProjectFormat = (projectVotesCXYL > projectVotesLCXCY) ? 'cx_cy_l' : 'l_cx_cy';
        console.log(`[LOAD] Detected project chunk format: ${defaultProjectFormat} (cx_cy_l: ${projectVotesCXYL}, l_cx_cy: ${projectVotesLCXCY})`);

        // Map and load all chunk images concurrently with high-speed bitmap decoding
        const chunkLoadPromises = [];
        const sectorsToMigrate = [];

        for (const { sx, sy, sector } of sectors) {
            if (sector && sector.chunks) {
                const taggedFmt = (sector.keyFormat === 'l_cx_cy' || sector.keyFormat === 'cx_cy_l') ? sector.keyFormat : null;
                const sectorFmt = taggedFmt || detectSectorChunkKeyFormat(sector.chunks, sx, sy) || defaultProjectFormat;

                // Sort keys: process legacy/non-standard keys first, modern standardized keys (l_cx_cy) second
                // so newer data takes precedence in case of duplicate chunk entries
                const allKeys = Object.keys(sector.chunks);
                allKeys.sort((a, b) => {
                    const aIsModern = /^[1-3]_-?\d+_-?\d+$/.test(a);
                    const bIsModern = /^[1-3]_-?\d+_-?\d+$/.test(b);
                    if (aIsModern === bIsModern) return 0;
                    return aIsModern ? 1 : -1;
                });

                let needsMigration = false;
                const normalizedSectorChunks = {};

                for (const chunkKey of allKeys) {
                    const parsed = parseChunkKey(chunkKey, sx, sy, sectorFmt);
                    if (!parsed) continue;
                    const { layerId, cx, cy } = parsed;
                    const chunkData = sector.chunks[chunkKey];

                    const modernKey = `${layerId}_${cx}_${cy}`;
                    if (chunkKey !== modernKey) {
                        needsMigration = true;
                    }
                    normalizedSectorChunks[modernKey] = chunkData;

                    if (chunkData) {
                        chunkLoadPromises.push(() => (async () => {
                            if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;
                            try {
                                const bmp = await decodeChunkData(chunkData);
                                if (bmp) {
                                    if (switchToken !== null && switchToken !== app._switchProjectGeneration) {
                                        if (bmp.close) bmp.close();
                                        return;
                                    }
                                    const chunk = app.engine._getChunk(cx, cy);
                                    if (chunk && chunk.ctxs[layerId]) {
                                        chunk.ctxs[layerId].drawImage(bmp, 0, 0, chunk.width, chunk.height);
                                        if (chunk.isEmpty) chunk.isEmpty[layerId] = false;
                                        if (chunk.gpuDirty) chunk.gpuDirty[layerId] = true;
                                        if (app.engine.gpuRenderer) {
                                            app.engine.gpuRenderer.markChunkLayerDirty(chunk, layerId);
                                        }
                                    }
                                    if (bmp.close) bmp.close();
                                }
                            } catch (err) {
                                console.warn(`[LOAD] Error decoding chunk ${cx},${cy} layer ${layerId}:`, err);
                            }
                        })());
                    }
                }

                if (needsMigration) {
                    sector.chunks = normalizedSectorChunks;
                    sector.keyFormat = 'l_cx_cy';
                    sectorsToMigrate.push({ sx, sy, sector });
                }
            }
        }
        
        console.log(`[PERF] Prepared ${chunkLoadPromises.length} chunk loaders. Starting runInBatches...`);
        const tBatchRunStart = performance.now();
        if (chunkLoadPromises.length > 0) {
            await runInBatches(
                chunkLoadPromises,
                24,
                (loaded, total) => {
                    if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;
                    const pct = Math.min(100, Math.round((loaded / total) * 100));
                    app._status(`LOADING (${pct}%)`);
                    if (onProgress) onProgress(pct);
                },
                switchToken !== null ? () => switchToken !== app._switchProjectGeneration : null
            );
        }
        console.log(`[PERF] runInBatches() completed in ${(performance.now() - tBatchRunStart).toFixed(2)}ms for ${chunkLoadPromises.length} chunks`);

        // Proactively persist migrated sectors with normalized standard keys so future loads are instant
        if (sectorsToMigrate.length > 0) {
            (async () => {
                try {
                    await Promise.all(sectorsToMigrate.map(s => app.storage.saveSector(s.sx, s.sy, s.sector, projId)));
                    console.log(`[LOAD] Migrated ${sectorsToMigrate.length} sectors to standard l_cx_cy format for ${projId}`);
                } catch (e) {
                    console.warn('[LOAD] Background sector migration save notice:', e);
                }
            })();
        }

        if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;

        // Force promote all loaded chunks to GPU so zero chunks/layers are left blank
        app.engine.chunks.forEach(chunk => {
            if (chunk.gpuDirty) {
                chunk.gpuDirty.fill(true);
            }
        });
        if (app.engine.gpuRenderer) {
            app.engine.gpuRenderer.markAllChunksDirty();
        }
        app.engine.refresh();
        if (app.engine.gpuRenderer) {
            app.engine.gpuRenderer.requestRender();
        }
        if (app.engine && app.engine.loadHistoryStackFromStorage) {
            await app.engine.loadHistoryStackFromStorage(projId);
        }
        if (app.layerVersions?.loadFromStorage) {
            await app.layerVersions.loadFromStorage(projId);
        }
        if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;
        const savedSumiPores = app.storage.isFallback ? null : await app.storage.loadSetting('sumiPores', projId);
        if (switchToken !== null && switchToken !== app._switchProjectGeneration) return;
        const grLoad = app.engine?.gpuRenderer;
        if (grLoad) {
            if (grLoad.sumiSolver && grLoad.sumiSolver.importPassiveArchiveFromStorage) {
                grLoad._pendingSumiPores = null;
                grLoad.sumiSolver.importPassiveArchiveFromStorage(app.engine, projId, savedSumiPores);
            } else {
                grLoad._pendingSumiPores = savedSumiPores ? { projId, payload: savedSumiPores } : null;
            }
        }

        // Pre-warm initial viewport chunk (0, 0) and strokeCanvas so the first user stroke
        // never suffers a multi-canvas VRAM allocation freeze
        if (app.engine) {
            try {
                if (!app._isSwitchingProject && app.engine.setupBoard) {
                    app.engine.setupBoard();
                }
                const initChunk = app.engine._getChunk(0, 0);
                if (initChunk) {
                    app.engine._ensureStrokeCanvas(initChunk);
                }
            } catch (err) {
                console.warn('[LOAD] Chunk pre-warming notice:', err);
            }
        }

        app._status('READY');
        console.log(`[PERF] loadProject(${projId}) completed in ${(performance.now() - tLoadStart).toFixed(2)}ms`);
    } catch (e) {
        console.error("Load failed", e);
        app._status('LOAD ERROR');
    }
}

export async function saveProject(app, force = false, targetProjectId = null) {
    const projId = targetProjectId || app.currentProjectId;
    const engine = app.engine;
    const fastMode = Boolean(force || app.saveMode === 'fast');
    const shouldAbort = () => !force && !!(engine && (engine.isDrawing || engine.isPanning || engine.isZooming));

    if (shouldAbort()) {
        app._triggerAutoSave();
        return;
    }
    if (engine.isDrawing && force) {
        engine._endStroke();
    }

    const sumi = engine?.gpuRenderer?.sumiSolver;
    if (!force && engine?.hasPendingGpuCommits) {
        // Only briefly defer if Liquify still has an in-flight lazy readback; Sumi syncs cleanly on readback at the user's autosave delay.
        const sumiOnly = sumi && sumi.active && app.activeTool === TOOLS.SUMI;
        if (!sumiOnly && engine.hasPendingGpuCommits()) {
            app._triggerAutoSave(350);
            return;
        }
    }

    const hasPendingTimelapse = !!(app.recorder && typeof app.recorder.hasPendingSave === 'function' && app.recorder.hasPendingSave());
    const sumiHasCpuDirty = !!(sumi && sumi.active && ((sumi.hasCpuDirtyTiles && sumi.hasCpuDirtyTiles()) || (sumi.hasPendingSyncs && sumi.hasPendingSyncs())));
    const sumiHasDirtyPores = !!(!app.storage.isFallback && sumi && sumi.hasDirtyPassiveForProject && sumi.hasDirtyPassiveForProject(projId, engine));
    const hasDirtyLayerVersions = !!(app.layerVersions && (app.layerVersions._dirtyPersist || app.layerVersions._dirtyActiveLayers?.size > 0));
    const preDirty = (engine.dirtyChunks && engine.dirtyChunks.size > 0) || engine.refsDirty || engine.layerOrderDirty || engine.layerSettingsDirty || hasDirtyLayerVersions || hasPendingTimelapse || sumiHasCpuDirty || sumiHasDirtyPores;
    if (!preDirty && !force) {
        app._status('SAVED');
        app._showSaved();
        return;
    }

    if (app._isSavingProject) {
        if (!force) {
            app._triggerAutoSave(400);
            return;
        }
        const waitStart = Date.now();
        while (app._isSavingProject && (Date.now() - waitStart) < 12000) {
            if (!app._activeSavePromise) {
                app._isSavingProject = false;
                break;
            }
            try {
                await Promise.race([
                    app._activeSavePromise,
                    new Promise(r => setTimeout(r, 12000))
                ]);
            } catch (e) {}
            if (app._isSavingProject && (Date.now() - waitStart) >= 12000) {
                console.warn('[SAVE] Timed out waiting for prior save lock; clearing stale lock.');
                app._isSavingProject = false;
                app._activeSavePromise = null;
                break;
            }
        }
    }

    let finishSave;
    app._activeSavePromise = new Promise(r => { finishSave = r; });
    app._isSavingProject = true;
    app._status('SAVING...');

    let dirty = null;
    const pendingItems = new Set();

    const persistSumiPoresIfNeeded = async () => {
        if (app.storage.isFallback || !sumi || !sumi.exportPassiveArchiveForStorage) {
            return { aborted: false };
        }
        const poresNeedSave = force || (sumi.hasDirtyPassiveForProject && sumi.hasDirtyPassiveForProject(projId, engine));
        if (!poresNeedSave) return { aborted: false };
        const exported = await sumi.exportPassiveArchiveForStorage(engine, projId, {
            background: !fastMode,
            shouldAbort
        });
        if (exported && exported.aborted) {
            return { aborted: true };
        }
        if (exported && exported.payload) {
            await app.storage.saveSetting('sumiPores', exported.payload, projId, true);
        } else {
            await app.storage.deleteSetting('sumiPores', projId);
        }
        if (sumi.markPassiveSavedForProject) {
            sumi.markPassiveSavedForProject(projId, exported.passiveVer, exported.tileWriteGen);
        }
        return { aborted: false };
    };

    try {
        if (engine && engine.flushPendingGpuCommits) {
            if (force) {
                engine.flushPendingGpuCommits();
            } else {
                engine.flushPendingGpuCommits({
                    keepSumiSession: app.activeTool === TOOLS.SUMI,
                    syncSumiForReadback: true
                });
            }
        }

        const sumiPoresDirtyNow = !!(!app.storage.isFallback && sumi && sumi.hasDirtyPassiveForProject && sumi.hasDirtyPassiveForProject(projId, engine));
        const hasDirtyLayerVersionsNow = !!(app.layerVersions && (app.layerVersions._dirtyPersist || app.layerVersions._dirtyActiveLayers?.size > 0));
        const isDirty = (engine.dirtyChunks && engine.dirtyChunks.size > 0) || engine.refsDirty || engine.layerOrderDirty || engine.layerSettingsDirty || hasDirtyLayerVersionsNow || hasPendingTimelapse || sumiPoresDirtyNow;
        if (!isDirty && !force) {
            app._status('SAVED');
            app._showSaved();
            return;
        }

        if (shouldAbort()) {
            app._status(app.activeTool || 'READY');
            app._triggerAutoSave();
            return;
        }

        if (app.recorder && typeof app.recorder.saveCurrentSession === 'function') {
            if (force || hasPendingTimelapse) {
                const recRes = await app.recorder.saveCurrentSession(projId, {
                    background: !fastMode,
                    shouldAbort
                });
                if ((recRes && recRes.aborted) || (!fastMode && !(await yieldSaveSlice(shouldAbort)))) {
                    app._status(app.activeTool || 'READY');
                    app._triggerAutoSave();
                    return;
                }
            }
        }

        if (engine && engine.saveHistoryStackToStorage) {
            const histRes = await engine.saveHistoryStackToStorage(projId, {
                background: !fastMode,
                shouldAbort
            });
            if (histRes && histRes.aborted) {
                app._status(app.activeTool || 'READY');
                app._triggerAutoSave();
                return;
            }
        }

        if (shouldAbort()) {
            app._status(app.activeTool || 'READY');
            app._triggerAutoSave();
            return;
        }

        if (engine.refsDirty) {
            const refData = engine.referenceImages.map(r => ({
                id: r.id,
                name: r.name,
                src: r.img.src,
                x: r.x,
                y: r.y,
                rotation: r.rotation,
                scale: r.scale,
                opacity: r.opacity,
                mirrorX: r.mirrorX,
                mirrorY: r.mirrorY,
                extractedPalette: r.extractedPalette || null
            }));
            await app.storage.saveSetting('referenceImages', refData, projId);
            engine.refsDirty = false;
        }
        if (engine.layerOrderDirty) {
            const order = engine.getLayerOrder ? engine.getLayerOrder() : (engine.layerOrder || [0, 1, 2, 3]);
            await app.storage.saveSetting('layerOrder', order, projId);
            engine.layerOrderDirty = false;
        }
        if (engine.layerSettingsDirty && engine.serializeLayerSettings) {
            await app.storage.saveSetting('layerSettings', engine.serializeLayerSettings(), projId);
            engine.layerSettingsDirty = false;
        }
        if (app.layerVersions && (app.layerVersions._dirtyPersist || app.layerVersions._dirtyActiveLayers?.size > 0)) {
            await app.layerVersions.saveToStorage(projId);
        }

        if (force) {
            engine.compact();
        }

        // When force is true (e.g. project switch or FORCE SAVE NOW),
        // queue resident chunks using fast metadata flags instead of main-thread getImageData() scans.
        // Ambiguous chunks are checked for emptiness off the main thread inside the encode Worker.
        if (force) {
            engine.chunks.forEach((chunk, chunkId) => {
                for (let l = 1; l < LAYERS_COUNT; l++) {
                    const canv = chunk.canvases[l];
                    if (!canv || canv.width === 0 || canv.height === 0) continue;
                    const needsCheck = !!(chunk._needsEmptyCheck && chunk._needsEmptyCheck[l]);
                    const gpuDirty = !!(chunk.gpuDirty && chunk.gpuDirty[l]);
                    const isKnownEmpty = !!(chunk.isEmpty && chunk.isEmpty[l] === true) && !needsCheck && !gpuDirty;
                    if (isKnownEmpty) continue;
                    engine.dirtyChunks.add(`${chunkId}|${l}`);
                }
            });
        }

        if (!engine.dirtyChunks || engine.dirtyChunks.size === 0) {
            const poreRes = await persistSumiPoresIfNeeded();
            if (poreRes.aborted) {
                app._status(app.activeTool || 'READY');
                app._triggerAutoSave();
                return;
            }
            const projMeta = app.projects?.find(p => p.id === projId);
            if (projMeta) {
                projMeta.lastSavedAt = Date.now();
                projMeta.saveCount = (Number(projMeta.saveCount) || 0) + 1;
                saveProjectsMetadata(app, app.projects).catch(() => {});
            }
            if (app._projectWeightsCache) {
                app._projectWeightsCache.delete(projId);
                refreshProjectWeights(app, { targetIds: [projId] }).catch(() => {});
            }
            if (!engine.isDrawing && app._perfFlushOnSave !== false) {
                app.flushRuntimeResources?.({ reason: 'save', compactRedo: !!force });
            }
            app._status('SAVED');
            app._showSaved();
            return;
        }

        dirty = Array.from(engine.dirtyChunks);
        engine.dirtyChunks.clear();
        for (let i = 0; i < dirty.length; i++) pendingItems.add(dirty[i]);

        const sectorGroups = new Map();

        for (const item of dirty) {
            const [chunkId] = item.split('|');
            const [cx, cy] = chunkId.split(',').map(Number);
            const sx = Math.floor(cx / SECTOR_SIZE);
            const sy = Math.floor(cy / SECTOR_SIZE);
            const sKey = `${sx},${sy}`;

            if (!sectorGroups.has(sKey)) sectorGroups.set(sKey, new Set());
            sectorGroups.get(sKey).add(item);
        }

        let interruptedByStroke = false;
        let groupIndex = 0;

        for (const [sKey, affectedItems] of sectorGroups) {
            if (shouldAbort()) {
                interruptedByStroke = true;
                break;
            }
            if (!fastMode && groupIndex > 0) {
                if (!(await yieldSaveSlice(shouldAbort))) {
                    interruptedByStroke = true;
                    break;
                }
            }
            groupIndex++;

            const [sx, sy] = sKey.split(',').map(Number);
            let sector = await app.storage.loadSector(sx, sy, projId);
            if (!sector || !sector.chunks) {
                sector = { keyFormat: 'l_cx_cy', chunks: {} };
            } else {
                sector.keyFormat = 'l_cx_cy';
            }

            if (fastMode) {
                // Fast main-thread mode: encode dirty chunks in this sector concurrently with zero idle yields
                const sectorTasks = [];
                for (const item of affectedItems) {
                    const [chunkId, layerStr] = item.split('|');
                    const l = parseInt(layerStr, 10);
                    const [cx, cy] = chunkId.split(',').map(Number);
                    const chunkKey = `${l}_${cx}_${cy}`;

                    delete sector.chunks[`${cx},${cy}|${l}`];
                    delete sector.chunks[`${l},${cx},${cy}`];
                    delete sector.chunks[`${cx}_${cy}_${l}`];

                    const chunk = engine.chunks.get(chunkId);
                    if (chunk && chunk.canvases && chunk.canvases[l]) {
                        const sourceCanvas = chunk.canvases[l];
                        if (sourceCanvas.width === 0 || sourceCanvas.height === 0) {
                            delete sector.chunks[chunkKey];
                            chunk.isEmpty[l] = true;
                            pendingItems.delete(item);
                            continue;
                        }
                        const needsCheck = !!(chunk._needsEmptyCheck && chunk._needsEmptyCheck[l]);
                        const knownEmpty = !needsCheck && chunk.isEmpty && chunk.isEmpty[l] === true;
                        const knownNonEmpty = !needsCheck && chunk._knownNonEmpty && chunk._knownNonEmpty[l] === true;
                        if (knownEmpty && !force) {
                            delete sector.chunks[chunkKey];
                            pendingItems.delete(item);
                            continue;
                        }
                        if (app.storage.isFallback) {
                            sectorTasks.push((async () => {
                                const empty = knownNonEmpty ? false : isCanvasEmpty(sourceCanvas);
                                chunk.isEmpty[l] = empty;
                                if (chunk._knownNonEmpty) chunk._knownNonEmpty[l] = !empty;
                                if (chunk._needsEmptyCheck) chunk._needsEmptyCheck[l] = false;
                                if (empty) delete sector.chunks[chunkKey];
                                else sector.chunks[chunkKey] = await canvasToDataURLAsync(sourceCanvas, 'image/png');
                                pendingItems.delete(item);
                            })());
                        } else {
                            sectorTasks.push((async () => {
                                const workerRes = await encodeCanvasInWorker(sourceCanvas, {
                                    type: 'image/webp',
                                    quality: 0.95,
                                    checkEmpty: !knownNonEmpty
                                });
                                if (workerRes) {
                                    chunk.isEmpty[l] = workerRes.empty;
                                    if (chunk._knownNonEmpty) chunk._knownNonEmpty[l] = !workerRes.empty;
                                    if (chunk._needsEmptyCheck) chunk._needsEmptyCheck[l] = false;
                                    if (workerRes.empty) delete sector.chunks[chunkKey];
                                    else sector.chunks[chunkKey] = workerRes.blob;
                                } else {
                                    const empty = knownNonEmpty ? false : isCanvasEmpty(sourceCanvas);
                                    chunk.isEmpty[l] = empty;
                                    if (chunk._knownNonEmpty) chunk._knownNonEmpty[l] = !empty;
                                    if (chunk._needsEmptyCheck) chunk._needsEmptyCheck[l] = false;
                                    if (empty) {
                                        delete sector.chunks[chunkKey];
                                    } else {
                                        const blob = await canvasToBlobAsync(sourceCanvas, 'image/webp', 0.95);
                                        sector.chunks[chunkKey] = blob || (await canvasToDataURLAsync(sourceCanvas, 'image/png'));
                                    }
                                }
                                pendingItems.delete(item);
                            })());
                        }
                    } else {
                        pendingItems.delete(item);
                    }
                }
                if (sectorTasks.length > 0) {
                    await Promise.all(sectorTasks);
                }
            } else {
                let itemIdx = 0;
                for (const item of affectedItems) {
                    if (shouldAbort()) {
                        interruptedByStroke = true;
                        break;
                    }
                    if (itemIdx > 0) {
                        if (!(await yieldSaveSlice(shouldAbort))) {
                            interruptedByStroke = true;
                            break;
                        }
                    }
                    itemIdx++;

                    const [chunkId, layerStr] = item.split('|');
                    const l = parseInt(layerStr, 10);
                    const [cx, cy] = chunkId.split(',').map(Number);
                    const chunkKey = `${l}_${cx}_${cy}`;

                    // Also remove any stale alternate representations of this chunk/layer
                    delete sector.chunks[`${cx},${cy}|${l}`];
                    delete sector.chunks[`${l},${cx},${cy}`];
                    delete sector.chunks[`${cx}_${cy}_${l}`];

                    const chunk = engine.chunks.get(chunkId);
                    if (chunk && chunk.canvases && chunk.canvases[l]) {
                        const sourceCanvas = chunk.canvases[l];
                        if (sourceCanvas.width === 0 || sourceCanvas.height === 0) {
                            delete sector.chunks[chunkKey];
                            chunk.isEmpty[l] = true;
                            pendingItems.delete(item);
                            continue;
                        }

                        const needsCheck = !!(chunk._needsEmptyCheck && chunk._needsEmptyCheck[l]);
                        const knownEmpty = !needsCheck && chunk.isEmpty && chunk.isEmpty[l] === true;
                        const knownNonEmpty = !needsCheck && chunk._knownNonEmpty && chunk._knownNonEmpty[l] === true;
                        if (knownEmpty && !force) {
                            delete sector.chunks[chunkKey];
                        } else if (app.storage.isFallback) {
                            const empty = knownNonEmpty ? false : isCanvasEmpty(sourceCanvas);
                            chunk.isEmpty[l] = empty;
                            if (chunk._knownNonEmpty) chunk._knownNonEmpty[l] = !empty;
                            if (chunk._needsEmptyCheck) chunk._needsEmptyCheck[l] = false;
                            if (empty) delete sector.chunks[chunkKey];
                            else sector.chunks[chunkKey] = await canvasToDataURLAsync(sourceCanvas, 'image/png');
                        } else {
                            // High-speed off-main-thread WebP encoding + alpha check (zero getImageData stall!)
                            const workerRes = await encodeCanvasInWorker(sourceCanvas, {
                                type: 'image/webp',
                                quality: 0.95,
                                checkEmpty: !knownNonEmpty
                            });
                            if (workerRes) {
                                chunk.isEmpty[l] = workerRes.empty;
                                if (chunk._knownNonEmpty) chunk._knownNonEmpty[l] = !workerRes.empty;
                                if (chunk._needsEmptyCheck) chunk._needsEmptyCheck[l] = false;
                                if (workerRes.empty) delete sector.chunks[chunkKey];
                                else sector.chunks[chunkKey] = workerRes.blob;
                            } else {
                                const empty = knownNonEmpty ? false : isCanvasEmpty(sourceCanvas);
                                chunk.isEmpty[l] = empty;
                                if (chunk._knownNonEmpty) chunk._knownNonEmpty[l] = !empty;
                                if (chunk._needsEmptyCheck) chunk._needsEmptyCheck[l] = false;
                                if (empty) {
                                    delete sector.chunks[chunkKey];
                                } else {
                                    const blob = await canvasToBlobAsync(sourceCanvas, 'image/webp', 0.95);
                                    sector.chunks[chunkKey] = blob || (await canvasToDataURLAsync(sourceCanvas, 'image/png'));
                                }
                            }
                        }
                    }
                    pendingItems.delete(item);
                }
            }

            await app.storage.saveSector(sx, sy, sector, projId);
            if (interruptedByStroke) break;
        }

        if (interruptedByStroke) {
            pendingItems.forEach(item => engine.dirtyChunks.add(item));
            app._status(app.activeTool || 'READY');
            app._triggerAutoSave();
            return;
        }

        const poreRes = await persistSumiPoresIfNeeded();
        if (poreRes.aborted) {
            app._status(app.activeTool || 'READY');
            app._triggerAutoSave();
            return;
        }

        if (!engine.isDrawing && app._perfFlushOnSave !== false) {
            app.flushRuntimeResources?.({ reason: 'save', compactRedo: !!force });
        } else if (force && engine && engine.clearAllOffscreenCanvases && !engine.isDrawing) {
            engine.clearAllOffscreenCanvases();
        }

        const projMeta = app.projects?.find(p => p.id === projId);
        if (projMeta) {
            projMeta.lastSavedAt = Date.now();
            projMeta.saveCount = (Number(projMeta.saveCount) || 0) + 1;
            saveProjectsMetadata(app, app.projects).catch(() => {});
        }
        if (app._projectWeightsCache) {
            app._projectWeightsCache.delete(projId);
            refreshProjectWeights(app, { targetIds: [projId] }).catch(() => {});
        }

        app._status('SAVED');
        app._showSaved();
        if (engine.dirtyChunks && engine.dirtyChunks.size > 0 && app.autosaveEnabled) {
            app._triggerAutoSave();
        }
        if (force && !engine.isDrawing) {
            await updateStorageStat(app);
        } else if (!engine.isDrawing) {
            const now = performance.now();
            if (!app._lastStorageStatUpdateTime || (now - app._lastStorageStatUpdateTime) > 25000) {
                app._lastStorageStatUpdateTime = now;
                const runStat = () => {
                    if (engine && !engine.isDrawing && !app._isSavingProject) {
                        updateStorageStat(app).catch(() => {});
                    }
                };
                if (typeof requestIdleCallback === 'function') {
                    requestIdleCallback(runStat, { timeout: 2500 });
                } else {
                    setTimeout(runStat, 120);
                }
            }
        }
    } catch (e) {
        console.error("Save failed", e);
        if (pendingItems.size > 0) {
            pendingItems.forEach(item => engine.dirtyChunks.add(item));
        } else if (dirty && dirty.length > 0) {
            dirty.forEach(item => engine.dirtyChunks.add(item));
        }
        app._status('SAVE ERROR');
    } finally {
        app._isSavingProject = false;
        app._activeSavePromise = null;
        if (finishSave) finishSave();
    }
}

export async function generateThumbnail(app, options = {}) {
    if (app.engine && app.engine.flushPendingGpuCommits) {
        app.engine.flushPendingGpuCommits();
    }
    const size = 128;
    const thumbCanvas = document.createElement('canvas');
    thumbCanvas.width = size;
    thumbCanvas.height = size;
    const tctx = thumbCanvas.getContext('2d');
    
    tctx.fillStyle = app.engine.canvasBg;
    tctx.fillRect(0, 0, size, size);

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    if (app.engine.isStatic) {
        minX = -app.engine.staticWidth / 2;
        minY = -app.engine.staticHeight / 2;
        maxX = app.engine.staticWidth / 2;
        maxY = app.engine.staticHeight / 2;
    } else {
        app.engine.chunks.forEach(c => {
            minX = Math.min(minX, c.cx * app.engine.chunkSize);
            minY = Math.min(minY, c.cy * app.engine.chunkSize);
            maxX = Math.max(maxX, (c.cx + 1) * app.engine.chunkSize);
            maxY = Math.max(maxY, (c.cy + 1) * app.engine.chunkSize);
        });
    }
    
    if (minX === Infinity) return '';
    
    const w = maxX - minX;
    const h = maxY - minY;
    const scale = Math.min(size / w, size / h, 1);
    
    tctx.save();
    tctx.translate(size/2, size/2);
    tctx.scale(scale, scale);
    tctx.translate(-(minX + w/2), -(minY + h/2));

    if (app.engine.surfaceManager && app.engine.surfaceManager.isActive && app.engine.surfaceManager.bgOpacity > 0.01) {
        const surfCanvas = app.engine.surfaceManager.getColorCanvas();
        if (surfCanvas) {
            const pat = tctx.createPattern(surfCanvas, 'repeat');
            if (pat) {
                const sc = (app.engine.surfaceManager.scale || 340) / surfCanvas.width;
                tctx.save();
                tctx.globalAlpha = app.engine.surfaceManager.bgOpacity;
                tctx.scale(sc, sc);
                tctx.fillStyle = pat;
                tctx.fillRect(minX / sc, minY / sc, w / sc, h / sc);
                tctx.restore();
            }
        }
    }
    
    const layerOrder = app.engine.getLayerOrder
        ? app.engine.getLayerOrder()
        : Array.from({ length: LAYERS_COUNT }, (_, i) => i);
    app.engine.chunks.forEach(chunk => {
        const lx = app.engine.isStatic ? -app.engine.staticWidth / 2 : chunk.cx * app.engine.chunkSize;
        const ly = app.engine.isStatic ? -app.engine.staticHeight / 2 : chunk.cy * app.engine.chunkSize;
        for (let oi = 0; oi < layerOrder.length; oi++) {
            const i = layerOrder[oi];
            if (i <= 0) continue;
            const ls = app.engine.layerSettings?.[i];
            if (ls && !ls.visible) continue;
            const layerOpacity = (ls && ls.opacity !== undefined) ? ls.opacity : 1.0;
            if (layerOpacity <= 0.001) continue;
            if (chunk.isEmpty && chunk.isEmpty[i]) continue;
            const layerCanvas = chunk.canvases ? chunk.canvases[i] : null;
            if (!layerCanvas || layerCanvas.width <= 0 || layerCanvas.height <= 0) continue;
            tctx.save();
            tctx.globalAlpha = layerOpacity;
            if (ls && ls.bw && 'filter' in tctx) tctx.filter = 'grayscale(100%)';
            tctx.drawImage(layerCanvas, lx, ly);
            tctx.restore();
        }
    });
    tctx.restore();
    
    // Sweep and promote all memory-loaded chunk canvases back to GPU after the readback
    if (!options.skipGpuPromote && app.engine.promoteAllToGPU) {
        app.engine.promoteAllToGPU();
    }
    
    return thumbCanvas.toDataURL('image/webp', 0.5);
}

export async function updateStorageStat(app) {
    const stats = await app.storage.getStorageStats(app.currentProjectId);
    
    const chunksEl = document.getElementById('storage-chunks');
    if (chunksEl) {
        if (app.engine.isStatic) {
            const project = app.projects.find(p => p.id === app.currentProjectId);
            const dpiVal = (project && project.settings && project.settings.dpi) ? project.settings.dpi : 300;
            chunksEl.innerText = `STATIC SHEET: ${app.engine.staticWidth} x ${app.engine.staticHeight} PX @ ${dpiVal} DPI`;
        } else {
            chunksEl.innerText = `${stats.chunks} CHUNKS (${stats.sectors} SECTORS)`;
        }
    }

    const sizeMB = (stats.size / (1024 * 1024)).toFixed(2);
    const sizeEl = document.getElementById('storage-size');
    if (sizeEl) sizeEl.innerText = sizeMB;
}

export async function performExport(app) {
    if (!app.currentExportRect) return;
    if (app.engine && app.engine.flushPendingGpuCommits) {
        app.engine.flushPendingGpuCommits();
    }
    
    const w = parseInt(document.getElementById('export-width').value);
    const h = parseInt(document.getElementById('export-height').value);
    const alpha = document.getElementById('export-alpha').checked;
    
    const rect = app.currentExportRect;
    
    const xStart = Math.floor(rect.x);
    const yStart = Math.floor(rect.y);
    const xEnd = Math.ceil(rect.x + rect.w);
    const yEnd = Math.ceil(rect.y + rect.h);
    const exactW = Math.max(1, xEnd - xStart);
    const exactH = Math.max(1, yEnd - yStart);
    
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = exactW;
    tempCanvas.height = exactH;
    const tempCtx = tempCanvas.getContext('2d');
    if (!tempCtx) return;
    
    // Draw background color, surface texture, and grid pattern if not exporting transparency (alpha)
    if (!alpha) {
        tempCtx.fillStyle = app.engine.canvasBg;
        tempCtx.fillRect(0, 0, exactW, exactH);

        if (app.engine.surfaceManager && app.engine.surfaceManager.isActive && app.engine.surfaceManager.bgOpacity > 0.01) {
            const surfCanvas = app.engine.surfaceManager.getColorCanvas();
            if (surfCanvas) {
                const surfPat = tempCtx.createPattern(surfCanvas, 'repeat');
                if (surfPat) {
                    const patScale = (app.engine.surfaceManager.scale || 340) / surfCanvas.width;
                    tempCtx.save();
                    tempCtx.globalAlpha = app.engine.surfaceManager.bgOpacity;
                    tempCtx.translate(-xStart, -yStart);
                    tempCtx.scale(patScale, patScale);
                    tempCtx.fillStyle = surfPat;
                    tempCtx.fillRect(xStart / patScale, yStart / patScale, exactW / patScale, exactH / patScale);
                    tempCtx.restore();
                }
            }
        }
        
        if (app.engine.showGrid) {
            if (!app.engine._gridCanvas) {
                app.engine._generateGridTexture();
            }
            if (app.engine._gridCanvas) {
                const pattern = tempCtx.createPattern(app.engine._gridCanvas, 'repeat');
                if (pattern) {
                    let originX = 0;
                    let originY = 0;
                    if (app.engine.isStatic) {
                        originX = -app.engine.staticWidth / 2;
                        originY = -app.engine.staticHeight / 2;
                    }
                    tempCtx.save();
                    tempCtx.translate(originX - xStart, originY - yStart);
                    tempCtx.fillStyle = pattern;
                    tempCtx.fillRect(xStart - originX, yStart - originY, exactW, exactH);
                    tempCtx.restore();
                }
            }
        }
    }
    
    // Composite reference images (0) and paint layers (1..3) in bottom-to-top layerOrder
    const exportOrder = app.engine.getLayerOrder
        ? app.engine.getLayerOrder()
        : Array.from({ length: LAYERS_COUNT }, (_, i) => i);
    const overlappingChunks = [];
    app.engine.chunks.forEach(chunk => {
        const lx = app.engine.isStatic ? -app.engine.staticWidth / 2 : chunk.cx * app.engine.chunkSize;
        const ly = app.engine.isStatic ? -app.engine.staticHeight / 2 : chunk.cy * app.engine.chunkSize;
        const chunkW = app.engine.isStatic ? app.engine.staticWidth : app.engine.chunkSize;
        const chunkH = app.engine.isStatic ? app.engine.staticHeight : app.engine.chunkSize;
        if (lx < xEnd && lx + chunkW > xStart && ly < yEnd && ly + chunkH > yStart) {
            overlappingChunks.push({ chunk, lx, ly, chunkW, chunkH });
        }
    });

    for (let oi = 0; oi < exportOrder.length; oi++) {
        const i = exportOrder[oi];
        const ls = app.engine.layerSettings[i];
        if (ls && !ls.visible) {
            continue;
        }
        const layerOpacity = (ls && ls.opacity !== undefined) ? ls.opacity : 1.0;
        if (layerOpacity <= 0.001) continue;
        const layerBw = !!(ls && ls.bw);
        if (i === 0) {
            tempCtx.save();
            tempCtx.translate(-xStart, -yStart);
            if (layerBw && 'filter' in tempCtx) tempCtx.filter = 'grayscale(100%)';
            app.engine.referenceImages.forEach(ref => {
                tempCtx.save();
                tempCtx.translate(ref.x, ref.y);
                tempCtx.rotate(ref.rotation);
                tempCtx.scale(ref.scale, ref.scale);
                if (ref.mirrorX) tempCtx.scale(-1, 1);
                if (ref.mirrorY) tempCtx.scale(1, -1);
                tempCtx.globalAlpha = (ref.opacity !== undefined ? ref.opacity : 1.0) * layerOpacity;
                tempCtx.drawImage(ref.img, -ref.img.width/2, -ref.img.height/2);
                tempCtx.restore();
            });
            tempCtx.restore();
        } else {
            tempCtx.save();
            tempCtx.globalAlpha = layerOpacity;
            if (layerBw && 'filter' in tempCtx) tempCtx.filter = 'grayscale(100%)';
            for (let ci = 0; ci < overlappingChunks.length; ci++) {
                const { chunk, lx, ly, chunkW, chunkH } = overlappingChunks[ci];
                if (chunk.isEmpty && chunk.isEmpty[i]) continue;
                const layerCanvas = chunk.canvases ? chunk.canvases[i] : null;
                if (!layerCanvas || layerCanvas.width <= 0 || layerCanvas.height <= 0) continue;
                tempCtx.drawImage(layerCanvas, lx - xStart, ly - yStart, chunkW, chunkH);
            }
            tempCtx.restore();
        }
    }
    
    const exportCanvas = document.createElement('canvas');
    exportCanvas.width = w;
    exportCanvas.height = h;
    const exCtx = exportCanvas.getContext('2d');
    if (!exCtx) return;
    
    if (!alpha) {
        exCtx.fillStyle = app.engine.canvasBg;
        exCtx.fillRect(0, 0, w, h);
    }
    
    const cropX = rect.x - xStart;
    const cropY = rect.y - yStart;
    
    exCtx.imageSmoothingEnabled = true;
    exCtx.imageSmoothingQuality = 'high';
    
    exCtx.drawImage(
        tempCanvas,
        cropX, cropY, rect.w, rect.h,
        0, 0, w, h
    );
    
    const link = document.createElement('a');
    link.download = `CONCEPT_BRUTE_${Date.now()}.png`;
    link.href = exportCanvas.toDataURL('image/png');
    link.click();
    
    // Sweep and promote all memory-loaded chunk canvases back to GPU after export readback
    if (app.engine.promoteAllToGPU) {
        app.engine.promoteAllToGPU();
    }

    app._endExportMode();
    app._status('EXPORTED');
}

export function syncStaticSettingsUI(app) {
    const staticSec = document.getElementById('settings-static-section');
    if (staticSec) {
        if (app.engine.isStatic) {
            staticSec.classList.remove('hidden');
            const wInput = document.getElementById('settings-static-width');
            const hInput = document.getElementById('settings-static-height');
            if (wInput) wInput.value = app.engine.staticWidth;
            if (hInput) hInput.value = app.engine.staticHeight;
        } else {
            staticSec.classList.add('hidden');
        }
    }
    app.cameraEditor?.syncUI?.();
}
