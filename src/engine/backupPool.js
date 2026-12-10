// Reusable chunk layer backup canvas pool & empty-chunk fast path.
// Eliminates per-stroke full-chunk/sheet <canvas> allocations (Skia/VRAM churn)
// and skips 100% of allocation/copy work when backing up known-empty chunks.

export const PATCH_TILE_SIZE = 256;

const MAX_POOL_PER_BUCKET = 32;
const MAX_LARGE_POOL_PER_BUCKET = 2; // >1.5M px (e.g., large static canvases)
const MAX_TOTAL_POOL_BYTES = 64 * 1024 * 1024; // 64 MB cap

function ensurePoolState(engine) {
    if (!engine._backupCanvasPool) {
        engine._backupCanvasPool = new Map();
        engine._backupPoolBytes = 0;
    }
    return engine._backupCanvasPool;
}

function estimateBytes(w, h) {
    return w * h * 4;
}

export function acquireBackupCanvas(engine, width, height, willReadFrequently = false) {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    const readFlag = willReadFrequently ? 1 : 0;

    if (engine) {
        const pool = ensurePoolState(engine);
        const key = `${w}x${h}_${readFlag}`;
        const bucket = pool.get(key);
        if (bucket && bucket.length > 0) {
            const canvas = bucket.pop();
            engine._backupPoolBytes = Math.max(0, (engine._backupPoolBytes || 0) - estimateBytes(w, h));
            return canvas;
        }
    }

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    canvas._poolReadBack = willReadFrequently;
    canvas._cached2dCtx = canvas.getContext('2d', willReadFrequently ? { willReadFrequently: true } : undefined);
    return canvas;
}

export function releaseBackupCanvas(engine, canvasOrEntry) {
    if (!canvasOrEntry) return;
    const canvas = canvasOrEntry.canvas !== undefined ? canvasOrEntry.canvas : canvasOrEntry;
    if (!canvas || canvas.width <= 1 || canvas.height <= 1) return;

    const w = canvas.width;
    const h = canvas.height;
    const bytes = estimateBytes(w, h);
    const readFlag = (canvas._poolReadBack || canvasOrEntry._willReadFrequently) ? 1 : 0;

    if (engine) {
        const pool = ensurePoolState(engine);
        const key = `${w}x${h}_${readFlag}`;
        let bucket = pool.get(key);
        if (!bucket) {
            bucket = [];
            pool.set(key, bucket);
        }
        const isLarge = (w * h) > 1500000;
        const maxCount = isLarge ? MAX_LARGE_POOL_PER_BUCKET : MAX_POOL_PER_BUCKET;
        if (bucket.length < maxCount && ((engine._backupPoolBytes || 0) + bytes) <= MAX_TOTAL_POOL_BYTES) {
            canvas._poolReadBack = !!readFlag;
            bucket.push(canvas);
            engine._backupPoolBytes = (engine._backupPoolBytes || 0) + bytes;
            return;
        }
    }

    // Pool cap reached: release backing store cleanly
    canvas._cached2dCtx = null;
    canvas.width = 1;
    canvas.height = 1;
}

export function clearBackupPool(engine) {
    if (!engine || !engine._backupCanvasPool) return;
    engine._backupCanvasPool.forEach((bucket) => {
        for (let i = 0; i < bucket.length; i++) {
            const c = bucket[i];
            if (c) {
                c._cached2dCtx = null;
                c.width = 1;
                c.height = 1;
            }
        }
    });
    engine._backupCanvasPool.clear();
    engine._backupPoolBytes = 0;
}

export function trimBackupPool(engine, maxBytes = 32 * 1024 * 1024) {
    if (!engine || !engine._backupCanvasPool) return;
    let totalBytes = engine._backupPoolBytes || 0;
    if (totalBytes <= maxBytes) return;

    for (const [key, bucket] of engine._backupCanvasPool) {
        if (!bucket || bucket.length === 0) {
            engine._backupCanvasPool.delete(key);
            continue;
        }
        while (bucket.length > 0 && totalBytes > maxBytes) {
            const c = bucket.pop();
            if (c) {
                totalBytes = Math.max(0, totalBytes - estimateBytes(c.width, c.height));
                c._cached2dCtx = null;
                c.width = 1;
                c.height = 1;
            }
        }
        if (bucket.length === 0) {
            engine._backupCanvasPool.delete(key);
        }
        if (totalBytes <= maxBytes) break;
    }
    engine._backupPoolBytes = totalBytes;
}

function _normalizeRectPx(rectPx, maxW, maxH) {
    if (!rectPx || maxW <= 0 || maxH <= 0) return null;
    let rx0, ry0, rx1, ry1;
    if (rectPx.w !== undefined && rectPx.h !== undefined) {
        rx0 = Math.floor(rectPx.x || 0);
        ry0 = Math.floor(rectPx.y || 0);
        rx1 = Math.ceil((rectPx.x || 0) + rectPx.w);
        ry1 = Math.ceil((rectPx.y || 0) + rectPx.h);
    } else if (rectPx.minX !== undefined && rectPx.maxX !== undefined) {
        rx0 = Math.floor(rectPx.minX);
        ry0 = Math.floor(rectPx.minY);
        rx1 = Math.ceil(rectPx.maxX);
        ry1 = Math.ceil(rectPx.maxY);
    } else {
        return null;
    }
    const x0 = Math.max(0, rx0);
    const y0 = Math.max(0, ry0);
    const x1 = Math.min(maxW, rx1);
    const y1 = Math.min(maxH, ry1);
    if (x1 <= x0 || y1 <= y0) return null;
    return { x0, y0, x1, y1 };
}

export function captureLayerSnapshot(engine, chunk, layer, options = {}) {
    const srcCanvas = chunk.canvases[layer];
    const willReadFrequently = !!options.willReadFrequently;
    const needCanvas = !!options.needCanvas;
    const wasChunkEmpty = options.wasEmpty !== undefined
        ? !!options.wasEmpty
        : !!(chunk.isEmpty && chunk.isEmpty[layer]);

    if (options.regionFrom && options.regionFrom.isPatchList && options.regionFrom.patches) {
        const patches = new Map();
        options.regionFrom.patches.forEach((p, pk) => {
            if (!p || p.rw <= 0 || p.rh <= 0) return;
            const patchCanvas = acquireBackupCanvas(engine, p.rw, p.rh, willReadFrequently);
            let pCtx = patchCanvas._cached2dCtx;
            if (!pCtx) {
                pCtx = patchCanvas.getContext('2d', willReadFrequently ? { willReadFrequently: true } : undefined);
                patchCanvas._cached2dCtx = pCtx;
            }
            pCtx.save();
            pCtx.setTransform(1, 0, 0, 1, 0, 0);
            pCtx.globalAlpha = 1.0;
            pCtx.globalCompositeOperation = 'copy';
            pCtx.drawImage(srcCanvas, p.rx, p.ry, p.rw, p.rh, 0, 0, p.rw, p.rh);
            pCtx.restore();
            patches.set(pk, {
                rx: p.rx,
                ry: p.ry,
                rw: p.rw,
                rh: p.rh,
                canvas: patchCanvas,
                ctx: pCtx,
                width: p.rw,
                height: p.rh,
                _willReadFrequently: willReadFrequently
            });
        });
        return {
            layer,
            isPatchList: true,
            wasEmpty: false,
            width: srcCanvas.width,
            height: srcCanvas.height,
            patches
        };
    }

    if (!needCanvas && wasChunkEmpty) {
        return {
            layer,
            canvas: null,
            ctx: null,
            wasEmpty: true,
            _willReadFrequently: willReadFrequently,
            width: srcCanvas.width,
            height: srcCanvas.height
        };
    }

    const backup = acquireBackupCanvas(engine, srcCanvas.width, srcCanvas.height, willReadFrequently);
    let bCtx = backup._cached2dCtx;
    if (!bCtx) {
        bCtx = backup.getContext('2d', willReadFrequently ? { willReadFrequently: true } : undefined);
        backup._cached2dCtx = bCtx;
    }
    bCtx.save();
    bCtx.setTransform(1, 0, 0, 1, 0, 0);
    bCtx.globalAlpha = 1.0;
    bCtx.globalCompositeOperation = 'copy';
    bCtx.drawImage(srcCanvas, 0, 0);
    bCtx.restore();

    return {
        layer,
        canvas: backup,
        ctx: bCtx,
        wasEmpty: false,
        _willReadFrequently: willReadFrequently,
        width: srcCanvas.width,
        height: srcCanvas.height
    };
}

function _attachContainerSyncHandlers(container) {
    if (!container || container._hasContainerSyncHandlers) return;
    container._hasContainerSyncHandlers = true;
    container._resolveSync = () => {
        if (!container.patches) return;
        container.patches.forEach((p) => {
            if (p && typeof p._resolveSync === 'function') {
                p._resolveSync();
            }
        });
    };
    container._cancelSync = () => {
        if (!container.patches) return;
        container.patches.forEach((p) => {
            if (p && typeof p._cancelSync === 'function') {
                p._cancelSync();
            }
        });
    };
}

export function backupChunkRect(engine, chunk, id, rectPx, options = {}) {
    if (!engine || !chunk) return null;
    const layer = options.layer !== undefined ? options.layer : engine.activeLayer;
    const srcCanvas = chunk.canvases ? chunk.canvases[layer] : null;
    if (!srcCanvas || srcCanvas.width <= 0 || srcCanvas.height <= 0) return null;

    const targetMap = options.targetMap || engine.currentStrokeDirtyChunks || (engine.currentStrokeDirtyChunks = new Map());
    const existing = targetMap.get(id);
    const needCanvas = !!options.needCanvas;
    const willReadFrequently = !!options.willReadFrequently;

    const commitQ = engine.gpuRenderer?.commitQueue;
    const projId = engine.currentProjectId || 'default';
    const hasGpuTex = !!(chunk.gpuTextures && chunk.gpuTextures[layer]);
    const gpuClean = hasGpuTex && !(chunk.gpuDirty && chunk.gpuDirty[layer]);
    const gpuAhead = !!(
        commitQ &&
        typeof commitQ.hasPendingForChunk === 'function' &&
        commitQ.hasPendingForChunk(chunk.cx, chunk.cy, layer, projId)
    );
    const allowGpuBackup = !options.fromSumi && !options.forceCpuBackup;
    const useGpuSnapshot = !!(
        allowGpuBackup &&
        gpuAhead &&
        gpuClean &&
        commitQ.canCaptureGpuBackup?.(engine, chunk, layer)
    );

    if (gpuAhead && !gpuClean && allowGpuBackup && !useGpuSnapshot && typeof commitQ.flushForChunk === 'function') {
        commitQ.flushForChunk(engine, chunk.cx, chunk.cy, layer, projId);
    }

    if (existing) {
        if (!existing.isPatchList) {
            return existing;
        }
    } else {
        const wasChunkEmpty = options.wasEmpty !== undefined
            ? !!options.wasEmpty
            : !!(chunk.isEmpty && chunk.isEmpty[layer]);
        const allowEmptyFastPath = !needCanvas && wasChunkEmpty && !(gpuAhead && options.wasEmpty === undefined);
        if (allowEmptyFastPath) {
            const emptyEntry = {
                layer,
                canvas: null,
                ctx: null,
                wasEmpty: true,
                _willReadFrequently: willReadFrequently,
                width: srcCanvas.width,
                height: srcCanvas.height
            };
            targetMap.set(id, emptyEntry);
            if (options.markDirty !== false) {
                const dirtyIsEmpty = options.dirtyIsEmpty !== undefined ? options.dirtyIsEmpty : false;
                engine._markDirty(id, layer, dirtyIsEmpty, !!options.fromSumi);
            }
            return emptyEntry;
        }

        if (!useGpuSnapshot && (!rectPx || (srcCanvas.width * srcCanvas.height) <= 512 * 512)) {
            return backupChunkLayer(engine, chunk, id, options);
        }
    }

    const effectiveRect = rectPx || { x: 0, y: 0, w: srcCanvas.width, h: srcCanvas.height };
    const bounds = _normalizeRectPx(effectiveRect, srcCanvas.width, srcCanvas.height);
    if (!bounds) {
        return existing || null;
    }

    let container = existing;
    if (!container) {
        container = {
            layer,
            isPatchList: true,
            wasEmpty: false,
            width: srcCanvas.width,
            height: srcCanvas.height,
            patches: new Map()
        };
        targetMap.set(id, container);
        if (options.markDirty !== false) {
            const dirtyIsEmpty = options.dirtyIsEmpty !== undefined ? options.dirtyIsEmpty : false;
            engine._markDirty(id, layer, dirtyIsEmpty, !!options.fromSumi);
        }
    }

    const tx0 = Math.floor(bounds.x0 / PATCH_TILE_SIZE);
    const tx1 = Math.floor((bounds.x1 - 1) / PATCH_TILE_SIZE);
    const ty0 = Math.floor(bounds.y0 / PATCH_TILE_SIZE);
    const ty1 = Math.floor((bounds.y1 - 1) / PATCH_TILE_SIZE);

    const gpuCaptureItems = useGpuSnapshot ? [] : null;

    for (let ty = ty0; ty <= ty1; ty++) {
        for (let tx = tx0; tx <= tx1; tx++) {
            const pk = `${tx},${ty}`;
            if (container.patches.has(pk)) continue;

            const rx = tx * PATCH_TILE_SIZE;
            const ry = ty * PATCH_TILE_SIZE;
            const rw = Math.min(PATCH_TILE_SIZE, srcCanvas.width - rx);
            const rh = Math.min(PATCH_TILE_SIZE, srcCanvas.height - ry);
            if (rw <= 0 || rh <= 0) continue;

            const patchCanvas = acquireBackupCanvas(engine, rw, rh, willReadFrequently);
            let pCtx = patchCanvas._cached2dCtx;
            if (!pCtx) {
                pCtx = patchCanvas.getContext('2d', willReadFrequently ? { willReadFrequently: true } : undefined);
                patchCanvas._cached2dCtx = pCtx;
            }

            const patchEntry = {
                rx,
                ry,
                rw,
                rh,
                canvas: patchCanvas,
                ctx: pCtx,
                width: rw,
                height: rh,
                _willReadFrequently: willReadFrequently
            };
            container.patches.set(pk, patchEntry);

            if (useGpuSnapshot) {
                gpuCaptureItems.push({ entry: patchEntry, rx, ry, rw, rh });
            } else {
                pCtx.save();
                pCtx.setTransform(1, 0, 0, 1, 0, 0);
                pCtx.globalAlpha = 1.0;
                pCtx.globalCompositeOperation = 'copy';
                pCtx.drawImage(srcCanvas, rx, ry, rw, rh, 0, 0, rw, rh);
                pCtx.restore();
            }
        }
    }

    if (gpuCaptureItems && gpuCaptureItems.length > 0) {
        const captured = commitQ.captureGpuBackupPatches(engine, chunk, layer, gpuCaptureItems);
        if (captured) {
            _attachContainerSyncHandlers(container);
        } else {
            // Safe fallback if GL backup capture could not initialize
            if (typeof commitQ.flushForChunk === 'function') {
                commitQ.flushForChunk(engine, chunk.cx, chunk.cy, layer, projId);
            }
            for (let i = 0; i < gpuCaptureItems.length; i++) {
                const { entry, rx, ry, rw, rh } = gpuCaptureItems[i];
                entry._pboPending = false;
                entry.ctx.save();
                entry.ctx.setTransform(1, 0, 0, 1, 0, 0);
                entry.ctx.globalAlpha = 1.0;
                entry.ctx.globalCompositeOperation = 'copy';
                entry.ctx.drawImage(srcCanvas, rx, ry, rw, rh, 0, 0, rw, rh);
                entry.ctx.restore();
            }
        }
    }

    return container;
}

export function backupChunkLayer(engine, chunk, id, options = {}) {
    if (!engine || !chunk) return null;
    if (options.rectPx) {
        return backupChunkRect(engine, chunk, id, options.rectPx, options);
    }
    const targetMap = options.targetMap || engine.currentStrokeDirtyChunks || (engine.currentStrokeDirtyChunks = new Map());
    if (!targetMap.has(id)) {
        const layer = options.layer !== undefined ? options.layer : engine.activeLayer;
        const srcCanvas = chunk.canvases ? chunk.canvases[layer] : null;
        const commitQ = engine.gpuRenderer?.commitQueue;
        const projId = engine.currentProjectId || 'default';
        const hasGpuTex = !!(chunk.gpuTextures && chunk.gpuTextures[layer]);
        const gpuClean = hasGpuTex && !(chunk.gpuDirty && chunk.gpuDirty[layer]);
        const gpuAhead = !!(
            commitQ &&
            typeof commitQ.hasPendingForChunk === 'function' &&
            commitQ.hasPendingForChunk(chunk.cx, chunk.cy, layer, projId)
        );
        const allowGpuBackup = !options.fromSumi && !options.forceCpuBackup;
        if (allowGpuBackup && gpuAhead && gpuClean && srcCanvas && commitQ.canCaptureGpuBackup?.(engine, chunk, layer)) {
            return backupChunkRect(
                engine,
                chunk,
                id,
                { x: 0, y: 0, w: srcCanvas.width, h: srcCanvas.height },
                options
            );
        }
        if (allowGpuBackup && gpuAhead && !gpuClean && typeof commitQ.flushForChunk === 'function') {
            commitQ.flushForChunk(engine, chunk.cx, chunk.cy, layer, projId);
        }
        const entry = captureLayerSnapshot(engine, chunk, layer, options);
        targetMap.set(id, entry);
        if (options.markDirty !== false) {
            const dirtyIsEmpty = options.dirtyIsEmpty !== undefined ? options.dirtyIsEmpty : false;
            engine._markDirty(id, layer, dirtyIsEmpty, !!options.fromSumi);
        }
        return entry;
    }
    return targetMap.get(id);
}

export function drawBackupRegionToCtx(backup, dstCtx, px, py, pw, ph) {
    if (!backup || !dstCtx || pw <= 0 || ph <= 0) return false;
    resolveBackupEntry(backup);
    if (backup.wasEmpty) {
        dstCtx.clearRect(px, py, pw, ph);
        return true;
    }
    if (backup.isPatchList && backup.patches) {
        const x0 = px;
        const y0 = py;
        const x1 = px + pw;
        const y1 = py + ph;
        const tx0 = Math.floor(x0 / PATCH_TILE_SIZE);
        const tx1 = Math.floor((x1 - 1) / PATCH_TILE_SIZE);
        const ty0 = Math.floor(y0 / PATCH_TILE_SIZE);
        const ty1 = Math.floor((y1 - 1) / PATCH_TILE_SIZE);
        let drewAny = false;
        for (let ty = ty0; ty <= ty1; ty++) {
            for (let tx = tx0; tx <= tx1; tx++) {
                const p = backup.patches.get(`${tx},${ty}`);
                if (!p || !p.canvas) continue;
                const ix0 = Math.max(x0, p.rx);
                const iy0 = Math.max(y0, p.ry);
                const ix1 = Math.min(x1, p.rx + p.rw);
                const iy1 = Math.min(y1, p.ry + p.rh);
                const iw = ix1 - ix0;
                const ih = iy1 - iy0;
                if (iw <= 0 || ih <= 0) continue;
                dstCtx.drawImage(p.canvas, ix0 - p.rx, iy0 - p.ry, iw, ih, ix0, iy0, iw, ih);
                drewAny = true;
            }
        }
        return drewAny;
    }
    if (backup.canvas) {
        dstCtx.drawImage(backup.canvas, px, py, pw, ph, px, py, pw, ph);
        return true;
    }
    return false;
}

let _patchReadScratch = null;
let _patchReadScratchCtx = null;

export function readBackupImageData(backup, sx, sy, w, h) {
    if (!backup || w <= 0 || h <= 0) return null;
    resolveBackupEntry(backup);
    if (backup.wasEmpty) {
        return new ImageData(w, h);
    }
    if (!backup.isPatchList && backup.ctx) {
        return backup.ctx.getImageData(sx, sy, w, h);
    }
    if (backup.isPatchList && backup.patches) {
        if (!_patchReadScratch) {
            _patchReadScratch = document.createElement('canvas');
            _patchReadScratch.width = Math.max(256, w);
            _patchReadScratch.height = Math.max(256, h);
            _patchReadScratchCtx = _patchReadScratch.getContext('2d', { willReadFrequently: true });
        } else if (_patchReadScratch.width < w || _patchReadScratch.height < h) {
            _patchReadScratch.width = Math.max(_patchReadScratch.width, w);
            _patchReadScratch.height = Math.max(_patchReadScratch.height, h);
            if (!_patchReadScratchCtx) {
                _patchReadScratchCtx = _patchReadScratch.getContext('2d', { willReadFrequently: true });
            }
        }
        const ctx = _patchReadScratchCtx;
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, w, h);
        const x1 = sx + w;
        const y1 = sy + h;
        const tx0 = Math.floor(sx / PATCH_TILE_SIZE);
        const tx1 = Math.floor((x1 - 1) / PATCH_TILE_SIZE);
        const ty0 = Math.floor(sy / PATCH_TILE_SIZE);
        const ty1 = Math.floor((y1 - 1) / PATCH_TILE_SIZE);
        for (let ty = ty0; ty <= ty1; ty++) {
            for (let tx = tx0; tx <= tx1; tx++) {
                const p = backup.patches.get(`${tx},${ty}`);
                if (!p || !p.canvas) continue;
                const ix0 = Math.max(sx, p.rx);
                const iy0 = Math.max(sy, p.ry);
                const ix1 = Math.min(x1, p.rx + p.rw);
                const iy1 = Math.min(y1, p.ry + p.rh);
                const iw = ix1 - ix0;
                const ih = iy1 - iy0;
                if (iw <= 0 || ih <= 0) continue;
                ctx.drawImage(p.canvas, ix0 - p.rx, iy0 - p.ry, iw, ih, ix0 - sx, iy0 - sy, iw, ih);
            }
        }
        ctx.restore();
        return ctx.getImageData(0, 0, w, h);
    }
    return null;
}

export function resolveBackupEntry(entry) {
    if (entry && typeof entry._resolveSync === 'function') {
        entry._resolveSync();
    }
    return entry;
}

export function restoreBackupToLayer(engine, chunk, id, data, options = {}) {
    if (!engine || !chunk || !data) return;
    resolveBackupEntry(data);
    const layer = data.layer;
    const dstCanvas = chunk.canvases[layer];
    const ctx = chunk.ctxs[layer];
    if (!dstCanvas || !ctx) return;

    const fromSumi = !!options.fromSumi;
    const fromOil = !!options.fromOil;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    if (data.isPatchList && data.patches) {
        let restoredAny = false;
        let minX = Infinity;
        let minY = Infinity;
        let maxX = -Infinity;
        let maxY = -Infinity;
        data.patches.forEach((p) => {
            if (!p || p.rw <= 0 || p.rh <= 0 || p._pboPending || p._pboAborted) return;
            ctx.clearRect(p.rx, p.ry, p.rw, p.rh);
            if (p.canvas) {
                ctx.globalAlpha = 1.0;
                ctx.globalCompositeOperation = 'source-over';
                ctx.imageSmoothingEnabled = false;
                ctx.drawImage(p.canvas, p.rx, p.ry);
            }
            if (p.rx < minX) minX = p.rx;
            if (p.ry < minY) minY = p.ry;
            if (p.rx + p.rw > maxX) maxX = p.rx + p.rw;
            if (p.ry + p.rh > maxY) maxY = p.ry + p.rh;
            restoredAny = true;
        });
        ctx.restore();
        if (restoredAny) {
            const dirtyRect = (minX < maxX && minY < maxY)
                ? { x: minX, y: minY, w: maxX - minX, h: maxY - minY }
                : null;
            engine._markDirty(id, layer, false, fromSumi, fromOil, false, dirtyRect);
        }
    } else if (data.wasEmpty || !data.canvas) {
        ctx.clearRect(0, 0, dstCanvas.width, dstCanvas.height);
        ctx.restore();
        engine._markDirty(id, layer, true, fromSumi, fromOil);
    } else if (!data._pboPending && !data._pboAborted) {
        ctx.globalAlpha = 1.0;
        ctx.globalCompositeOperation = 'copy';
        ctx.drawImage(data.canvas, 0, 0);
        ctx.restore();
        engine._markDirty(id, layer, false, fromSumi, fromOil);
    } else {
        ctx.restore();
    }
}

