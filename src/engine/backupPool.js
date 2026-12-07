// Reusable chunk layer backup canvas pool & empty-chunk fast path.
// Eliminates per-stroke full-chunk/sheet <canvas> allocations (Skia/VRAM churn)
// and skips 100% of allocation/copy work when backing up known-empty chunks.

const MAX_POOL_PER_BUCKET = 16;
const MAX_LARGE_POOL_PER_BUCKET = 4; // >1.5M px (e.g., large static canvases)
const MAX_TOTAL_POOL_BYTES = 128 * 1024 * 1024; // 128 MB cap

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

export function trimBackupPool(engine, maxBytes = 48 * 1024 * 1024) {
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

export function backupChunkLayer(engine, chunk, id, options = {}) {
    if (!engine || !chunk) return null;
    const targetMap = options.targetMap || engine.currentStrokeDirtyChunks || (engine.currentStrokeDirtyChunks = new Map());
    if (!targetMap.has(id)) {
        const layer = options.layer !== undefined ? options.layer : engine.activeLayer;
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
        data.patches.forEach((p) => {
            if (!p || p.rw <= 0 || p.rh <= 0 || p._pboPending || p._pboAborted) return;
            ctx.clearRect(p.rx, p.ry, p.rw, p.rh);
            if (p.canvas) {
                ctx.globalAlpha = 1.0;
                ctx.globalCompositeOperation = 'source-over';
                ctx.imageSmoothingEnabled = false;
                ctx.drawImage(p.canvas, p.rx, p.ry);
            }
            restoredAny = true;
        });
        ctx.restore();
        if (restoredAny) {
            engine._markDirty(id, layer, false, fromSumi, fromOil);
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
