import { LAYERS_COUNT } from '../constants.js';
import { captureLayerSnapshot } from '../engine/backupPool.js';

const ROTATE_BAND_PX = 90;
const _svgCursorCache = new Map();

export const selectionSettings = {
    subtool: 'lasso',       // 'lasso' | 'shape' | 'wand' | 'color'
    shapeType: 'rect',      // 'rect' | 'ellipse' | 'tri'
    tolerance: 24,          // 0..100 for wand / color
    sampleMerged: false,    // false = active layer only, true = merged visible layers
    contiguous: true,       // used by wand
    boundsMode: 'radius',   // 'radius' | 'viewport' (for infinite canvas safety)
    maxRadius: 1200,        // 256..3072 px around click
    keepAfterApply: true,   // Keep selection active as a mask after APPLY
    clipMode: 'mask'        // Live mask mode only
};

export function bumpSelectionVersion(engine) {
    if (!engine) return 0;
    engine._selectionVersion = (engine._selectionVersion || 0) + 1;
    engine._selMaskCache = null;
    return engine._selectionVersion;
}

export function hasActivePaintMask(engine) {
    return Boolean(engine && (engine.activeSelectionPath || engine.stencilManager?.isMaskActive?.()));
}

export function getTextureMaskParams(engine) {
    const pat = engine?.texturePattern || 'dot';
    let shapeIdx = 0;
    if (pat === 'square') shapeIdx = 1;
    else if (pat === 'line') shapeIdx = 2;
    else if (pat === 'triangle') shapeIdx = 3;
    const density = Math.max(0, Math.min(1, engine?.textureDensity ?? 0.5));
    const gridSize = Math.max(2, engine?.textureGridSize ?? 16);
    return { shapeIdx, density, gridSize };
}

export function getActivePaintMaskBounds(engine) {
    if (!engine) return null;
    const hasSel = !!engine.activeSelectionPath;
    const selB = hasSel ? getCachedSelectionBounds(engine) : null;
    if (hasSel && !selB) return { minX: 0, minY: 0, maxX: 0, maxY: 0, width: 0, height: 0, empty: true };
    const stMgr = engine.stencilManager;
    const stActive = !!(stMgr && stMgr.isMaskActive && stMgr.isMaskActive());
    const stB = stActive ? stMgr.getMaskWorldBounds() : null;
    if (selB && stB) {
        const minX = Math.max(selB.minX, stB.minX);
        const minY = Math.max(selB.minY, stB.minY);
        const maxX = Math.min(selB.maxX, stB.maxX);
        const maxY = Math.min(selB.maxY, stB.maxY);
        if (maxX <= minX || maxY <= minY) {
            return { minX: 0, minY: 0, maxX: 0, maxY: 0, width: 0, height: 0, empty: true };
        }
        return { minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY };
    }
    if (selB) return selB;
    if (stB) return stB;
    return null;
}

const SEL_MASK_TILE_SIZE = 256;
const _EMPTY_MASK_TILE = {
    allOutside: true,
    allInside: false,
    canvas: null,
    bits: null,
    pw: SEL_MASK_TILE_SIZE,
    ph: SEL_MASK_TILE_SIZE
};

let _gpuSelTileScratch = null;
let _tileRasterCanvas = null;
let _tileRasterCtx = null;
let _nextSelSubId = 1;
let _outlineExtractCanvas = null;

function _getSubpathBounds(sub) {
    if (!sub) return null;
    if (sub._bounds) return sub._bounds;
    let b = null;
    if (sub.kind === 'mask') {
        const w = sub.width || (sub.canvas ? sub.canvas.width : 0);
        const h = sub.height || (sub.canvas ? sub.canvas.height : 0);
        b = { minX: sub.x, minY: sub.y, maxX: sub.x + w, maxY: sub.y + h };
    } else if (Array.isArray(sub.points) && sub.points.length > 0) {
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (let j = 0; j < sub.points.length; j++) {
            const p = sub.points[j];
            if (p.x < minX) minX = p.x;
            if (p.y < minY) minY = p.y;
            if (p.x > maxX) maxX = p.x;
            if (p.y > maxY) maxY = p.y;
        }
        if (Number.isFinite(minX) && Number.isFinite(maxX)) {
            b = { minX, minY, maxX, maxY };
        }
    }
    if (b) sub._bounds = b;
    return b;
}

function _getSelectionCache(engine) {
    if (!engine || !engine.activeSelectionPath) return null;
    const ver = engine._selectionVersion || 0;
    const path = engine.activeSelectionPath;
    const cur = engine._selMaskCache;
    if (cur && cur.ver === ver && cur.pathRef === path) {
        return cur;
    }
    const bounds = getSelectionBounds(path);
    const next = {
        ver,
        pathRef: path,
        bounds,
        scaleMaps: new Map(),
        gpuMasks: new Map()
    };
    engine._selMaskCache = next;
    return next;
}

export function getCachedSelectionBounds(engine) {
    const cache = _getSelectionCache(engine);
    return cache ? cache.bounds : null;
}

export function getCachedSelectionMaskTile(engine, tx, ty, pixelScale = 1) {
    const cache = _getSelectionCache(engine);
    if (!cache || !cache.bounds) return _EMPTY_MASK_TILE;

    const wx = tx * SEL_MASK_TILE_SIZE;
    const wy = ty * SEL_MASK_TILE_SIZE;
    const b = cache.bounds;
    if (wx + SEL_MASK_TILE_SIZE <= b.minX || wx >= b.maxX || wy + SEL_MASK_TILE_SIZE <= b.minY || wy >= b.maxY) {
        return _EMPTY_MASK_TILE;
    }

    const scaleKey = pixelScale === 1 ? 1 : Math.round(pixelScale * 1000) / 1000;
    let tileMap = cache.scaleMaps.get(scaleKey);
    if (!tileMap) {
        tileMap = new Map();
        cache.scaleMaps.set(scaleKey, tileMap);
    }

    const key = `${tx},${ty}`;
    let tile = tileMap.get(key);
    if (tile) return tile;

    if (scaleKey !== 1) {
        const baseTile = getCachedSelectionMaskTile(engine, tx, ty, 1);
        if (baseTile.allOutside) {
            tileMap.set(key, _EMPTY_MASK_TILE);
            return _EMPTY_MASK_TILE;
        }
        if (baseTile.allInside) {
            const pwFull = Math.max(1, Math.round(SEL_MASK_TILE_SIZE * scaleKey));
            const phFull = Math.max(1, Math.round(SEL_MASK_TILE_SIZE * scaleKey));
            tile = {
                allOutside: false,
                allInside: true,
                canvas: null,
                bits: null,
                pw: pwFull,
                ph: phFull
            };
            tileMap.set(key, tile);
            return tile;
        }
    }

    const pw = Math.max(1, Math.round(SEL_MASK_TILE_SIZE * scaleKey));
    const ph = Math.max(1, Math.round(SEL_MASK_TILE_SIZE * scaleKey));
    if (!_tileRasterCanvas) {
        _tileRasterCanvas = document.createElement('canvas');
    }
    if (_tileRasterCanvas.width !== pw || _tileRasterCanvas.height !== ph || !_tileRasterCtx) {
        _tileRasterCanvas.width = pw;
        _tileRasterCanvas.height = ph;
        _tileRasterCtx = _tileRasterCanvas.getContext('2d', { willReadFrequently: true });
    }
    const rCtx = _tileRasterCtx;
    rCtx.save();
    rCtx.setTransform(scaleKey, 0, 0, scaleKey, 0, 0);
    rCtx.clearRect(0, 0, SEL_MASK_TILE_SIZE, SEL_MASK_TILE_SIZE);
    drawSelectionMask(rCtx, cache.pathRef, wx, wy, SEL_MASK_TILE_SIZE, SEL_MASK_TILE_SIZE);
    rCtx.restore();

    const img = rCtx.getImageData(0, 0, pw, ph);
    const d = img.data;
    const total = pw * ph;
    let anyOn = false;
    let allFull = true;

    for (let i = 3; i < d.length; i += 4) {
        const a = d[i];
        if (a > 0) anyOn = true;
        if (a < 255) allFull = false;
        if (anyOn && !allFull) break;
    }

    if (!anyOn) {
        tile = _EMPTY_MASK_TILE;
    } else if (allFull) {
        tile = {
            allOutside: false,
            allInside: true,
            canvas: null,
            bits: null,
            pw,
            ph
        };
    } else {
        const canvas = document.createElement('canvas');
        canvas.width = pw;
        canvas.height = ph;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        const bits = scaleKey === 1 ? new Uint8Array(total) : null;
        let binAny = false;
        let binAll = true;
        for (let p = 0, i = 0; p < total; p++, i += 4) {
            if (d[i + 3] >= 128) {
                d[i] = 255;
                d[i + 1] = 255;
                d[i + 2] = 255;
                d[i + 3] = 255;
                if (bits) bits[p] = 1;
                binAny = true;
            } else {
                d[i] = 0;
                d[i + 1] = 0;
                d[i + 2] = 0;
                d[i + 3] = 0;
                binAll = false;
            }
        }
        if (!binAny) {
            tile = _EMPTY_MASK_TILE;
        } else if (binAll) {
            tile = {
                allOutside: false,
                allInside: true,
                canvas: null,
                bits: null,
                pw,
                ph
            };
        } else {
            ctx.putImageData(img, 0, 0);
            tile = {
                allOutside: false,
                allInside: false,
                canvas,
                bits,
                pw,
                ph
            };
        }
    }

    tileMap.set(key, tile);
    return tile;
}

function _thresholdMaskCanvasAlphaInPlace(ctx, w, h) {
    if (!ctx || w <= 0 || h <= 0) return;
    const img = ctx.getImageData(0, 0, w, h);
    const d = img.data;
    for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] >= 128) {
            d[i] = 255;
            d[i + 1] = 255;
            d[i + 2] = 255;
            d[i + 3] = 255;
        } else {
            d[i] = 0;
            d[i + 1] = 0;
            d[i + 2] = 0;
            d[i + 3] = 0;
        }
    }
    ctx.putImageData(img, 0, 0);
}

export function buildBinarySelectionMaskCanvas(engine, worldX, worldY, width, height, pixelScale = 1) {
    const pw = Math.max(1, Math.round(width * pixelScale));
    const ph = Math.max(1, Math.round(height * pixelScale));
    const canvas = document.createElement('canvas');
    canvas.width = pw;
    canvas.height = ph;
    const ctx = canvas.getContext('2d');
    if (!engine || !engine.activeSelectionPath || width <= 0 || height <= 0) {
        return canvas;
    }
    const b = getCachedSelectionBounds(engine);
    if (!b || worldX + width <= b.minX || worldX >= b.maxX || worldY + height <= b.minY || worldY >= b.maxY) {
        return canvas;
    }
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = '#ffffff';
    const tx0 = Math.floor(worldX / SEL_MASK_TILE_SIZE);
    const tx1 = Math.floor((Math.max(worldX, worldX + width - 1e-4)) / SEL_MASK_TILE_SIZE);
    const ty0 = Math.floor(worldY / SEL_MASK_TILE_SIZE);
    const ty1 = Math.floor((Math.max(worldY, worldY + height - 1e-4)) / SEL_MASK_TILE_SIZE);
    for (let ty = ty0; ty <= ty1; ty++) {
        const wy = ty * SEL_MASK_TILE_SIZE;
        for (let tx = tx0; tx <= tx1; tx++) {
            const tile = getCachedSelectionMaskTile(engine, tx, ty, pixelScale);
            if (tile.allOutside) continue;
            const wx = tx * SEL_MASK_TILE_SIZE;
            const dx0 = Math.round((wx - worldX) * pixelScale);
            const dy0 = Math.round((wy - worldY) * pixelScale);
            const dx1 = Math.round((wx + SEL_MASK_TILE_SIZE - worldX) * pixelScale);
            const dy1 = Math.round((wy + SEL_MASK_TILE_SIZE - worldY) * pixelScale);
            const ox0 = Math.max(0, dx0);
            const oy0 = Math.max(0, dy0);
            const ox1 = Math.min(pw, dx1);
            const oy1 = Math.min(ph, dy1);
            const ow = ox1 - ox0;
            const oh = oy1 - oy0;
            if (ow <= 0 || oh <= 0) continue;
            if (tile.allInside) {
                ctx.fillRect(ox0, oy0, ow, oh);
            } else if (tile.canvas) {
                ctx.drawImage(tile.canvas, ox0 - dx0, oy0 - dy0, ow, oh, ox0, oy0, ow, oh);
            }
        }
    }
    ctx.restore();
    return canvas;
}

export function buildBinaryMaskCanvasForPath(path, worldX, worldY, width, height, pixelScale = 1) {
    const pw = Math.max(1, Math.round(width * pixelScale));
    const ph = Math.max(1, Math.round(height * pixelScale));
    const canvas = document.createElement('canvas');
    canvas.width = pw;
    canvas.height = ph;
    if (!path || width <= 0 || height <= 0) return canvas;
    const tempEngine = {
        activeSelectionPath: path,
        _selectionVersion: 1,
        _selMaskCache: null
    };
    const b = getCachedSelectionBounds(tempEngine);
    if (!b || worldX + width <= b.minX || worldX >= b.maxX || worldY + height <= b.minY || worldY >= b.maxY) {
        return canvas;
    }
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.save();
    ctx.setTransform(pw / width, 0, 0, ph / height, 0, 0);
    drawSelectionMask(ctx, path, worldX, worldY, width, height);
    ctx.restore();
    _thresholdMaskCanvasAlphaInPlace(ctx, pw, ph);
    return canvas;
}

export function applyBinaryMaskForPathToCtx(path, dstCtx, worldX, worldY, dstX, dstY, width, height, pixelScale = 1, op = 'destination-in') {
    if (!path || !dstCtx || width <= 0 || height <= 0) return true;
    const maskCanvas = buildBinaryMaskCanvasForPath(path, worldX, worldY, width / pixelScale, height / pixelScale, pixelScale);
    dstCtx.save();
    dstCtx.setTransform(1, 0, 0, 1, 0, 0);
    dstCtx.imageSmoothingEnabled = false;
    dstCtx.globalAlpha = 1.0;
    dstCtx.globalCompositeOperation = op;
    dstCtx.drawImage(maskCanvas, 0, 0, maskCanvas.width, maskCanvas.height, dstX, dstY, width, height);
    dstCtx.restore();
    return true;
}

export function doesBoxIntersectSelection(engine, minX, minY, maxX, maxY, _pixelScale = 1) {
    if (!engine) return true;
    const stMgr = engine.stencilManager;
    if (stMgr && stMgr.isMaskActive && stMgr.isMaskActive()) {
        if (!stMgr.doesBoxIntersectMask(minX, minY, maxX, maxY)) return false;
    }
    if (!engine.activeSelectionPath) return true;
    const b = getCachedSelectionBounds(engine);
    if (!b) return false;
    if (maxX <= b.minX || minX >= b.maxX || maxY <= b.minY || minY >= b.maxY) {
        return false;
    }
    const tx0 = Math.floor(minX / SEL_MASK_TILE_SIZE);
    const tx1 = Math.floor((Math.max(minX, maxX - 1e-4)) / SEL_MASK_TILE_SIZE);
    const ty0 = Math.floor(minY / SEL_MASK_TILE_SIZE);
    const ty1 = Math.floor((Math.max(minY, maxY - 1e-4)) / SEL_MASK_TILE_SIZE);
    if ((tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 16) {
        return true;
    }
    for (let ty = ty0; ty <= ty1; ty++) {
        for (let tx = tx0; tx <= tx1; tx++) {
            const tile = getCachedSelectionMaskTile(engine, tx, ty, 1);
            if (!tile.allOutside) return true;
        }
    }
    return false;
}

export function isWorldPixelInSelection(engine, ix, iy) {
    if (!engine) return true;
    const stMgr = engine.stencilManager;
    if (stMgr && stMgr.isMaskActive && stMgr.isMaskActive()) {
        if (stMgr.sampleMaskAlphaAtWorld(ix + 0.5, iy + 0.5) <= 0.008) return false;
    }
    if (!engine.activeSelectionPath) return true;
    const b = getCachedSelectionBounds(engine);
    if (!b || ix + 1 <= b.minX || ix >= b.maxX || iy + 1 <= b.minY || iy >= b.maxY) {
        return false;
    }
    const tx = Math.floor(ix / SEL_MASK_TILE_SIZE);
    const ty = Math.floor(iy / SEL_MASK_TILE_SIZE);
    const tile = getCachedSelectionMaskTile(engine, tx, ty, 1);
    if (tile.allInside) return true;
    if (tile.allOutside || !tile.bits) return false;
    const lx = ix - tx * SEL_MASK_TILE_SIZE;
    const ly = iy - ty * SEL_MASK_TILE_SIZE;
    return tile.bits[ly * SEL_MASK_TILE_SIZE + lx] === 1;
}

export function fillSelectionMaskForRect(engine, boxX, boxY, boxW, boxH, outArr) {
    if (!outArr || boxW <= 0 || boxH <= 0) return false;
    const total = boxW * boxH;
    const stMgr = engine?.stencilManager;
    const stActive = !!(stMgr && stMgr.isMaskActive && stMgr.isMaskActive());
    if (!engine || !engine.activeSelectionPath) {
        if (stActive) {
            return stMgr.fillStencilMaskArrayForRect(boxX, boxY, boxW, boxH, outArr, false);
        }
        outArr.fill(1, 0, total);
        return true;
    }
    const b = getCachedSelectionBounds(engine);
    if (!b || boxX + boxW <= b.minX || boxX >= b.maxX || boxY + boxH <= b.minY || boxY >= b.maxY) {
        outArr.fill(0, 0, total);
        return false;
    }

    const tx0 = Math.floor(boxX / SEL_MASK_TILE_SIZE);
    const tx1 = Math.floor((boxX + boxW - 1) / SEL_MASK_TILE_SIZE);
    const ty0 = Math.floor(boxY / SEL_MASK_TILE_SIZE);
    const ty1 = Math.floor((boxY + boxH - 1) / SEL_MASK_TILE_SIZE);
    let anyInside = false;

    for (let ty = ty0; ty <= ty1; ty++) {
        const wy = ty * SEL_MASK_TILE_SIZE;
        const oy0 = Math.max(boxY, wy);
        const oy1 = Math.min(boxY + boxH, wy + SEL_MASK_TILE_SIZE);
        const oh = oy1 - oy0;
        if (oh <= 0) continue;

        for (let tx = tx0; tx <= tx1; tx++) {
            const wx = tx * SEL_MASK_TILE_SIZE;
            const ox0 = Math.max(boxX, wx);
            const ox1 = Math.min(boxX + boxW, wx + SEL_MASK_TILE_SIZE);
            const ow = ox1 - ox0;
            if (ow <= 0) continue;

            const tile = getCachedSelectionMaskTile(engine, tx, ty, 1);
            const dstX = ox0 - boxX;
            const dstY = oy0 - boxY;

            if (tile.allOutside) {
                for (let row = 0; row < oh; row++) {
                    const start = (dstY + row) * boxW + dstX;
                    outArr.fill(0, start, start + ow);
                }
            } else if (tile.allInside) {
                anyInside = true;
                for (let row = 0; row < oh; row++) {
                    const start = (dstY + row) * boxW + dstX;
                    outArr.fill(1, start, start + ow);
                }
            } else if (tile.bits) {
                anyInside = true;
                const srcX = ox0 - wx;
                const srcY = oy0 - wy;
                for (let row = 0; row < oh; row++) {
                    const sStart = (srcY + row) * SEL_MASK_TILE_SIZE + srcX;
                    const dStart = (dstY + row) * boxW + dstX;
                    outArr.set(tile.bits.subarray(sStart, sStart + ow), dStart);
                }
            }
        }
    }
    if (stActive && anyInside) {
        return stMgr.fillStencilMaskArrayForRect(boxX, boxY, boxW, boxH, outArr, true);
    }
    return anyInside;
}

let _combinedMaskScratch = null;

function _applyPathSelectionMaskOnly(engine, dstCtx, worldX, worldY, dstX, dstY, width, height, pixelScale = 1, op = 'destination-in') {
    if (!engine || !engine.activeSelectionPath || !dstCtx || width <= 0 || height <= 0) {
        return true;
    }
    const worldW = width / pixelScale;
    const worldH = height / pixelScale;
    const b = getCachedSelectionBounds(engine);
    if (!b || worldX + worldW <= b.minX || worldX >= b.maxX || worldY + worldH <= b.minY || worldY >= b.maxY) {
        if (op === 'destination-in') {
            dstCtx.save();
            dstCtx.setTransform(1, 0, 0, 1, 0, 0);
            dstCtx.clearRect(dstX, dstY, width, height);
            dstCtx.restore();
        }
        return false;
    }
    const tx0 = Math.floor(worldX / SEL_MASK_TILE_SIZE);
    const tx1 = Math.floor((Math.max(worldX, worldX + worldW - 1e-4)) / SEL_MASK_TILE_SIZE);
    const ty0 = Math.floor(worldY / SEL_MASK_TILE_SIZE);
    const ty1 = Math.floor((Math.max(worldY, worldY + worldH - 1e-4)) / SEL_MASK_TILE_SIZE);

    let anyInside = false;
    let allInside = true;
    const tiles = [];

    for (let ty = ty0; ty <= ty1; ty++) {
        for (let tx = tx0; tx <= tx1; tx++) {
            const tile = getCachedSelectionMaskTile(engine, tx, ty, pixelScale);
            if (!tile.allOutside) anyInside = true;
            if (!tile.allInside) allInside = false;
            tiles.push({ tx, ty, tile });
        }
    }

    if (op === 'destination-in') {
        if (allInside) return true;
        if (!anyInside) {
            dstCtx.save();
            dstCtx.setTransform(1, 0, 0, 1, 0, 0);
            dstCtx.clearRect(dstX, dstY, width, height);
            dstCtx.restore();
            return false;
        }
    } else if (op === 'destination-out') {
        if (!anyInside) return false;
    }

    dstCtx.save();
    dstCtx.setTransform(1, 0, 0, 1, 0, 0);
    dstCtx.beginPath();
    dstCtx.rect(dstX, dstY, width, height);
    dstCtx.clip();
    dstCtx.imageSmoothingEnabled = false;
    dstCtx.globalAlpha = 1.0;

    for (let i = 0; i < tiles.length; i++) {
        const { tx, ty, tile } = tiles[i];
        const wx = tx * SEL_MASK_TILE_SIZE;
        const wy = ty * SEL_MASK_TILE_SIZE;
        const dx0 = dstX + Math.round((wx - worldX) * pixelScale);
        const dy0 = dstY + Math.round((wy - worldY) * pixelScale);
        const dx1 = dstX + Math.round((wx + SEL_MASK_TILE_SIZE - worldX) * pixelScale);
        const dy1 = dstY + Math.round((wy + SEL_MASK_TILE_SIZE - worldY) * pixelScale);

        const ox0 = Math.max(dstX, dx0);
        const oy0 = Math.max(dstY, dy0);
        const ox1 = Math.min(dstX + width, dx1);
        const oy1 = Math.min(dstY + height, dy1);
        const ow = ox1 - ox0;
        const oh = oy1 - oy0;
        if (ow <= 0 || oh <= 0) continue;

        if (op === 'destination-in') {
            if (tile.allInside) continue;
            if (tile.allOutside) {
                dstCtx.clearRect(ox0, oy0, ow, oh);
            } else if (tile.canvas) {
                dstCtx.globalCompositeOperation = 'destination-in';
                const sx = Math.max(0, ox0 - dx0);
                const sy = Math.max(0, oy0 - dy0);
                dstCtx.drawImage(tile.canvas, sx, sy, ow, oh, ox0, oy0, ow, oh);
            }
        } else {
            if (tile.allOutside) continue;
            if (tile.allInside) {
                dstCtx.clearRect(ox0, oy0, ow, oh);
            } else if (tile.canvas) {
                dstCtx.globalCompositeOperation = 'destination-out';
                const sx = Math.max(0, ox0 - dx0);
                const sy = Math.max(0, oy0 - dy0);
                dstCtx.drawImage(tile.canvas, sx, sy, ow, oh, ox0, oy0, ow, oh);
            }
        }
    }

    dstCtx.restore();
    return anyInside;
}

export function applySelectionMaskToCtx(engine, dstCtx, worldX, worldY, dstX, dstY, width, height, pixelScale = 1, op = 'destination-in') {
    if (!engine || !dstCtx || width <= 0 || height <= 0) {
        return true;
    }
    const hasPath = !!engine.activeSelectionPath;
    const stMgr = engine.stencilManager;
    const hasStencil = !!(stMgr && stMgr.isMaskActive && stMgr.isMaskActive());
    if (!hasPath && !hasStencil) {
        return true;
    }
    if (hasPath && !hasStencil) {
        return _applyPathSelectionMaskOnly(engine, dstCtx, worldX, worldY, dstX, dstY, width, height, pixelScale, op);
    }
    if (!hasPath && hasStencil) {
        return stMgr.applyStencilMaskTo2DCtx(dstCtx, worldX, worldY, dstX, dstY, width, height, pixelScale, op);
    }
    // Both activeSelectionPath AND active stencil mask
    if (op === 'destination-in') {
        const insidePath = _applyPathSelectionMaskOnly(engine, dstCtx, worldX, worldY, dstX, dstY, width, height, pixelScale, 'destination-in');
        if (!insidePath) return false;
        return stMgr.applyStencilMaskTo2DCtx(dstCtx, worldX, worldY, dstX, dstY, width, height, pixelScale, 'destination-in');
    }
    // op === 'destination-out': intersect path and stencil into scratch canvas, then punch out union of active mask
    if (!_combinedMaskScratch || _combinedMaskScratch.width !== width || _combinedMaskScratch.height !== height) {
        _combinedMaskScratch = document.createElement('canvas');
        _combinedMaskScratch.width = width;
        _combinedMaskScratch.height = height;
    }
    const mCtx = _combinedMaskScratch.getContext('2d');
    mCtx.save();
    mCtx.setTransform(1, 0, 0, 1, 0, 0);
    mCtx.globalCompositeOperation = 'source-over';
    mCtx.clearRect(0, 0, width, height);
    mCtx.fillStyle = '#ffffff';
    mCtx.fillRect(0, 0, width, height);
    mCtx.restore();
    const inPath = _applyPathSelectionMaskOnly(engine, mCtx, worldX, worldY, 0, 0, width, height, pixelScale, 'destination-in');
    if (!inPath) return false;
    const inStencil = stMgr.applyStencilMaskTo2DCtx(mCtx, worldX, worldY, 0, 0, width, height, pixelScale, 'destination-in');
    if (!inStencil) return false;
    dstCtx.save();
    dstCtx.setTransform(1, 0, 0, 1, 0, 0);
    dstCtx.beginPath();
    dstCtx.rect(dstX, dstY, width, height);
    dstCtx.clip();
    dstCtx.globalCompositeOperation = 'destination-out';
    dstCtx.drawImage(_combinedMaskScratch, 0, 0, width, height, dstX, dstY, width, height);
    dstCtx.restore();
    return true;
}

export function getCachedGpuSelectionMask(engine, maxDim = 2048) {
    const cache = _getSelectionCache(engine);
    if (!cache || !cache.bounds) return null;

    const existing = cache.gpuMasks.get(maxDim);
    if (existing) return existing;

    const bounds = cache.bounds;
    const rx = Math.floor(bounds.minX) - 2;
    const ry = Math.floor(bounds.minY) - 2;
    const rw = Math.max(2, Math.ceil(bounds.maxX) + 2 - rx);
    const rh = Math.max(2, Math.ceil(bounds.maxY) + 2 - ry);
    const scale = Math.min(1, maxDim / Math.max(rw, rh));
    const cw = Math.max(2, Math.round(rw * scale));
    const ch = Math.max(2, Math.round(rh * scale));

    if (!_gpuSelTileScratch) {
        _gpuSelTileScratch = document.createElement('canvas');
    }
    _gpuSelTileScratch.width = cw;
    _gpuSelTileScratch.height = ch;
    const ctx = _gpuSelTileScratch.getContext('2d', { willReadFrequently: true });

    if (scale === 1 && cw === rw && ch === rh) {
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, cw, ch);
        ctx.imageSmoothingEnabled = false;
        const tx0 = Math.floor(rx / SEL_MASK_TILE_SIZE);
        const tx1 = Math.floor((rx + rw - 1) / SEL_MASK_TILE_SIZE);
        const ty0 = Math.floor(ry / SEL_MASK_TILE_SIZE);
        const ty1 = Math.floor((ry + rh - 1) / SEL_MASK_TILE_SIZE);

        for (let ty = ty0; ty <= ty1; ty++) {
            const wy = ty * SEL_MASK_TILE_SIZE;
            const oy0 = Math.max(ry, wy);
            const oy1 = Math.min(ry + rh, wy + SEL_MASK_TILE_SIZE);
            const oh = oy1 - oy0;
            if (oh <= 0) continue;

            for (let tx = tx0; tx <= tx1; tx++) {
                const wx = tx * SEL_MASK_TILE_SIZE;
                const ox0 = Math.max(rx, wx);
                const ox1 = Math.min(rx + rw, wx + SEL_MASK_TILE_SIZE);
                const ow = ox1 - ox0;
                if (ow <= 0) continue;

                const tile = getCachedSelectionMaskTile(engine, tx, ty, 1);
                if (tile.allOutside) continue;
                if (tile.allInside) {
                    ctx.fillStyle = '#ffffff';
                    ctx.fillRect(ox0 - rx, oy0 - ry, ow, oh);
                } else if (tile.canvas) {
                    ctx.drawImage(tile.canvas, ox0 - wx, oy0 - wy, ow, oh, ox0 - rx, oy0 - ry, ow, oh);
                }
            }
        }
        ctx.restore();
    } else {
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, cw, ch);
        ctx.imageSmoothingEnabled = false;
        ctx.scale(cw / rw, ch / rh);
        drawSelectionMask(ctx, cache.pathRef, rx, ry);
        ctx.restore();
        _thresholdMaskCanvasAlphaInPlace(ctx, cw, ch);
    }

    const result = {
        ver: cache.ver,
        pathRef: cache.pathRef,
        canvas: _gpuSelTileScratch,
        rect: [rx, ry, rw, rh],
        bounds
    };
    cache.gpuMasks.set(maxDim, result);
    return result;
}

let _selPanelApp = null;

function _makeSvgCursor(svgBody, hotX = 12, hotY = 12, fallback = 'default') {
    const key = `${hotX},${hotY}|${svgBody}`;
    let cached = _svgCursorCache.get(key);
    if (!cached) {
        const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">${svgBody}</svg>`;
        cached = `url("data:image/svg+xml;utf8,${encodeURIComponent(svg)}") ${hotX} ${hotY}, ${fallback}`;
        _svgCursorCache.set(key, cached);
    }
    return cached;
}

function _getScaleCursor(angleRad, nonUniform = false) {
    const deg = Math.round((angleRad * 180) / Math.PI);
    const snapped = ((deg % 180) + 180) % 180;
    const accent = nonUniform ? '#00ffff' : '#ffff00';
    return _makeSvgCursor(
        `<g transform="rotate(${snapped} 12 12)">` +
        `<path d="M3 12 L8 7.5 L8 10.5 L16 10.5 L16 7.5 L21 12 L16 16.5 L16 13.5 L8 13.5 L8 16.5 Z" fill="${accent}" stroke="#000000" stroke-width="1.5" stroke-linejoin="round"/>` +
        `</g>`,
        12, 12, 'nesw-resize'
    );
}

function _getSkewCursor(angleRad) {
    const deg = Math.round((angleRad * 180) / Math.PI);
    const snapped = ((deg % 180) + 180) % 180;
    return _makeSvgCursor(
        `<g transform="rotate(${snapped} 12 12)">` +
        `<path d="M4 9 L17 9 L14 6 L20 9.8 L14 13.5 L17 10.5 L4 10.5 Z" fill="#00ffff" stroke="#000000" stroke-width="1.2" stroke-linejoin="round"/>` +
        `<path d="M20 15 L7 15 L10 18 L4 14.2 L10 10.5 L7 13.5 L20 13.5 Z" fill="#ffffff" stroke="#000000" stroke-width="1.2" stroke-linejoin="round"/>` +
        `</g>`,
        12, 12, 'ew-resize'
    );
}

function _getPerspectiveCornerCursor() {
    return _makeSvgCursor(
        `<path d="M12 2.5 L14.8 6 L13.1 6 L13.1 10.9 L18 10.9 L18 9.2 L21.5 12 L18 14.8 L18 13.1 L13.1 13.1 L13.1 18 L14.8 18 L12 21.5 L9.2 18 L10.9 18 L10.9 13.1 L6 13.1 L6 14.8 L2.5 12 L6 9.2 L6 10.9 L10.9 10.9 L10.9 6 L9.2 6 Z" fill="#00ffff" stroke="#000000" stroke-width="1.3" stroke-linejoin="round"/>`,
        12, 12, 'move'
    );
}

export function getRotateCursor(tangentAngleRad) {
    const deg = Math.round((tangentAngleRad * 180) / Math.PI);
    const qDeg = Math.round(deg / 5) * 5;
    return _makeSvgCursor(
        `<g transform="rotate(${qDeg} 12 12)">` +
        `<path d="M6.2 9.5 A6.8 6.8 0 0 1 17.8 9.5" fill="none" stroke="#000000" stroke-width="4" stroke-linecap="round"/>` +
        `<path d="M6.2 9.5 A6.8 6.8 0 0 1 17.8 9.5" fill="none" stroke="#ffff00" stroke-width="2" stroke-linecap="round"/>` +
        `<polygon points="3.5,8.5 8.5,6.5 7.5,11.8" fill="#ffff00" stroke="#000000" stroke-width="1.2" stroke-linejoin="round"/>` +
        `<polygon points="20.5,8.5 15.5,6.5 16.5,11.8" fill="#ffff00" stroke="#000000" stroke-width="1.2" stroke-linejoin="round"/>` +
        `</g>`,
        12, 12, 'grab'
    );
}
const _getRotateCursor = getRotateCursor;

export function getMoveCursor() {
    return _makeSvgCursor(
        `<path d="M12 2 L15 5.5 L13.2 5.5 L13.2 10.8 L18.5 10.8 L18.5 9 L22 12 L18.5 15 L18.5 13.2 L13.2 13.2 L13.2 18.5 L15 18.5 L12 22 L9 18.5 L10.8 18.5 L10.8 13.2 L5.5 13.2 L5.5 15 L2 12 L5.5 9 L5.5 10.8 L10.8 10.8 L10.8 5.5 L9 5.5 Z" fill="#ffffff" stroke="#000000" stroke-width="1.3" stroke-linejoin="round"/>`,
        12, 12, 'move'
    );
}
const _getMoveCursor = getMoveCursor;

export function isUnifiedTransformMode(mode) {
    return !mode || mode === 'move' || mode === 'transform' || mode === 'scale' || mode === 'rotate';
}

function _isPanZoomOrSecondaryPointer(engine, pe) {
    if (!engine) return true;
    if (pe && typeof pe.button === 'number' && pe.button !== 0) return true;
    if (
        engine.isPanning ||
        engine.isZooming ||
        engine.isGesture ||
        engine._gestureLockedUntilRelease ||
        engine.isPanningMode ||
        engine.isZoomingMode ||
        engine.keys?.[' '] ||
        engine.keys?.['z'] ||
        engine.keys?.['r']
    ) {
        return true;
    }
    if (engine.activePointers && engine.activePointers.size > 1) return true;
    return false;
}

function _evalIdwPin(ox, oy, pins) {
    if (!pins || pins.length === 0) return { x: ox, y: oy };
    let sumW = 0;
    let dispX = 0;
    let dispY = 0;
    for (let i = 0; i < pins.length; i++) {
        const pin = pins[i];
        const dx = ox - pin.ox;
        const dy = oy - pin.oy;
        const distSq = dx * dx + dy * dy;
        if (distSq < 0.0001) {
            return { x: ox + (pin.x - pin.ox), y: oy + (pin.y - pin.oy) };
        }
        const weight = 1.0 / distSq;
        sumW += weight;
        dispX += weight * (pin.x - pin.ox);
        dispY += weight * (pin.y - pin.oy);
    }
    if (sumW > 0) {
        return { x: ox + dispX / sumW, y: oy + dispY / sumW };
    }
    return { x: ox, y: oy };
}

export function cloneCornerOffsets(co) {
    if (!co) return null;
    return {
        tl: { x: co.tl?.x || 0, y: co.tl?.y || 0 },
        tr: { x: co.tr?.x || 0, y: co.tr?.y || 0 },
        bl: { x: co.bl?.x || 0, y: co.bl?.y || 0 },
        br: { x: co.br?.x || 0, y: co.br?.y || 0 }
    };
}

export function hasSelectionPerspective(sel) {
    const co = sel && sel.cornerOffsets;
    if (!co) return false;
    const keys = ['tl', 'tr', 'bl', 'br'];
    for (let i = 0; i < 4; i++) {
        const c = co[keys[i]];
        if (c && (Math.abs(c.x || 0) > 1e-4 || Math.abs(c.y || 0) > 1e-4)) {
            return true;
        }
    }
    return false;
}

export function getSelectionQuadCornersNorm(sel) {
    const co = (sel && sel.cornerOffsets) || {};
    return [
        { x: -1 + (co.tl?.x || 0), y: -1 + (co.tl?.y || 0) }, // 0: TL
        { x:  1 + (co.tr?.x || 0), y: -1 + (co.tr?.y || 0) }, // 1: TR
        { x:  1 + (co.br?.x || 0), y:  1 + (co.br?.y || 0) }, // 2: BR
        { x: -1 + (co.bl?.x || 0), y:  1 + (co.bl?.y || 0) }  // 3: BL
    ];
}

export function isQuadStrictlyConvexNorm(corners, minCross = 0.04) {
    if (!corners || corners.length !== 4) return false;
    for (let i = 0; i < 4; i++) {
        const a = corners[i];
        const b = corners[(i + 1) & 3];
        const c = corners[(i + 2) & 3];
        const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
        if (!Number.isFinite(cross) || cross <= minCross) return false;
    }
    const p0 = corners[0], p1 = corners[1], p2 = corners[2], p3 = corners[3];
    const dx1 = p1.x - p2.x, dx2 = p3.x - p2.x, dx3 = p0.x - p1.x + p2.x - p3.x;
    const dy1 = p1.y - p2.y, dy2 = p3.y - p2.y, dy3 = p0.y - p1.y + p2.y - p3.y;
    if (Math.abs(dx3) > 1e-6 || Math.abs(dy3) > 1e-6) {
        const det = dx1 * dy2 - dx2 * dy1;
        if (Math.abs(det) < 1e-5) return false;
        const g = (dx3 * dy2 - dx2 * dy3) / det;
        const h = (dx1 * dy3 - dx3 * dy1) / det;
        if (!Number.isFinite(g) || !Number.isFinite(h)) return false;
        if (1 + g <= 0.03 || 1 + h <= 0.03 || 1 + g + h <= 0.03) return false;
    }
    return true;
}

export function computeUnitToNormQuadHomographyFromCorners(corners) {
    const p0 = corners[0]; // TL (0,0)
    const p1 = corners[1]; // TR (1,0)
    const p2 = corners[2]; // BR (1,1)
    const p3 = corners[3]; // BL (0,1)
    const x0 = p0.x, y0 = p0.y;
    const x1 = p1.x, y1 = p1.y;
    const x2 = p2.x, y2 = p2.y;
    const x3 = p3.x, y3 = p3.y;

    const dx1 = x1 - x2;
    const dx2 = x3 - x2;
    const dx3 = x0 - x1 + x2 - x3;
    const dy1 = y1 - y2;
    const dy2 = y3 - y2;
    const dy3 = y0 - y1 + y2 - y3;

    let a, b, c, d, e, f, g, h;
    if (Math.abs(dx3) < 1e-6 && Math.abs(dy3) < 1e-6) {
        a = x1 - x0;
        b = x3 - x0;
        c = x0;
        d = y1 - y0;
        e = y3 - y0;
        f = y0;
        g = 0;
        h = 0;
    } else {
        const det = dx1 * dy2 - dx2 * dy1;
        if (Math.abs(det) < 1e-6) {
            return new Float32Array([2, 0, 0, 0, 2, 0, -1, -1, 1]);
        }
        g = (dx3 * dy2 - dx2 * dy3) / det;
        h = (dx1 * dy3 - dx3 * dy1) / det;
        a = x1 - x0 + g * x1;
        b = x3 - x0 + h * x3;
        c = x0;
        d = y1 - y0 + g * y1;
        e = y3 - y0 + h * y3;
        f = y0;
    }
    // Column-major 3x3 matrix for WebGL uniformMatrix3fv
    return new Float32Array([
        a, d, g,
        b, e, h,
        c, f, 1
    ]);
}

export function computeUnitToNormQuadHomography(sel) {
    return computeUnitToNormQuadHomographyFromCorners(getSelectionQuadCornersNorm(sel));
}

export function computeNormQuadToUnitInvHomography(homog) {
    const a = homog[0], d = homog[1], g = homog[2];
    const b = homog[3], e = homog[4], h = homog[5];
    const c = homog[6], f = homog[7], i = homog[8];

    const A = e * i - f * h;
    const B = c * h - b * i;
    const C = b * f - c * e;
    const D = f * g - d * i;
    const E = a * i - c * g;
    const F = c * d - a * f;
    const G = d * h - e * g;
    const H = b * g - a * h;
    const I = a * e - b * d;

    const detH = a * A + b * D + c * G;
    const s = detH < 0 ? -1 : 1;
    return new Float32Array([
        A * s, D * s, G * s,
        B * s, E * s, H * s,
        C * s, F * s, I * s
    ]);
}

export function evalNormQuadPoint(homog, u, v) {
    const X = homog[0] * u + homog[3] * v + homog[6];
    const Y = homog[1] * u + homog[4] * v + homog[7];
    const W = Math.max(0.001, homog[2] * u + homog[5] * v + homog[8]);
    return { x: X / W, y: Y / W };
}

export function cloneFloatingOp(src) {
    if (!src) return null;
    return {
        refX: src.refX !== undefined ? src.refX : (src._origX !== undefined ? src._origX : src.x),
        refY: src.refY !== undefined ? src.refY : (src._origY !== undefined ? src._origY : src.y),
        x: src.x,
        y: src.y,
        width: src.width || (src.originalCanvas || src.canvas)?.width || 1,
        height: src.height || (src.originalCanvas || src.canvas)?.height || 1,
        scale: src.scale !== undefined ? src.scale : 1,
        scaleX: src.scaleX !== undefined ? src.scaleX : (src.scale ?? 1),
        scaleY: src.scaleY !== undefined ? src.scaleY : (src.scale ?? 1),
        skewX: src.skewX || 0,
        skewY: src.skewY || 0,
        rotation: src.rotation || 0,
        mirrorX: !!src.mirrorX,
        mirrorY: !!src.mirrorY,
        deformMargin: src.deformMargin || 0,
        cornerOffsets: cloneCornerOffsets(src.cornerOffsets),
        pins: Array.isArray(src.pins) ? src.pins.map(p => ({ ...p })) : null
    };
}

export function getSelectionOpList(sel) {
    if (!sel) return [];
    const base = Array.isArray(sel.baseOps) ? sel.baseOps : [];
    return base.length > 0 ? [...base, sel] : [sel];
}

function _applySingleTransformOp(wxIn, wyIn, op, fallbackRefX, fallbackRefY) {
    const origW = op.width || (op.originalCanvas || op.canvas)?.width || 1;
    const origH = op.height || (op.originalCanvas || op.canvas)?.height || 1;
    const margin = op.deformMargin || 0;
    const refX = op.refX !== undefined ? op.refX : fallbackRefX;
    const refY = op.refY !== undefined ? op.refY : fallbackRefY;
    const scX = (op.scaleX !== undefined ? op.scaleX : (op.scale || 1)) * (op.mirrorX ? -1 : 1);
    const scY = (op.scaleY !== undefined ? op.scaleY : (op.scale || 1)) * (op.mirrorY ? -1 : 1);
    const skewX = op.skewX || 0;
    const skewY = op.skewY || 0;
    const rot = op.rotation || 0;
    const cosR = Math.cos(rot);
    const sinR = Math.sin(rot);

    let px = (wxIn - refX) + margin;
    let py = (wyIn - refY) + margin;
    if (op.pins && op.pins.length > 0) {
        const wp = _evalIdwPin(px, py, op.pins);
        px = wp.x;
        py = wp.y;
    }

    let cx, cy;
    if (hasSelectionPerspective(op)) {
        const homog = computeUnitToNormQuadHomography(op);
        const u = (px - margin) / origW;
        const v = (py - margin) / origH;
        const np = evalNormQuadPoint(homog, u, v);
        cx = np.x * (origW * 0.5) * scX;
        cy = np.y * (origH * 0.5) * scY;
    } else {
        cx = (px - margin - origW * 0.5) * scX;
        cy = (py - margin - origH * 0.5) * scY;
    }

    const kx = cx + skewX * cy;
    const ky = cy + skewY * cx;
    const rx = kx * cosR - ky * sinR;
    const ry = kx * sinR + ky * cosR;

    return {
        x: op.x + origW * 0.5 + rx,
        y: op.y + origH * 0.5 + ry
    };
}

function _mapLocalPointThroughSelection(localX, localY, sel) {
    const ops = getSelectionOpList(sel);
    const baseOx = sel._origX !== undefined
        ? sel._origX
        : (sel.refX !== undefined ? sel.refX : sel.x);
    const baseOy = sel._origY !== undefined
        ? sel._origY
        : (sel.refY !== undefined ? sel.refY : sel.y);

    let pt = { x: baseOx + localX, y: baseOy + localY };
    for (let i = 0; i < ops.length; i++) {
        pt = _applySingleTransformOp(pt.x, pt.y, ops[i], baseOx, baseOy);
    }
    return pt;
}

export function computeSelectionMeshGrid(sel, gridSize = 28) {
    const srcC = sel.originalCanvas || sel.canvas;
    const srcW = srcC ? srcC.width : (sel.width || 1);
    const srcH = srcC ? srcC.height : (sel.height || 1);
    const ops = getSelectionOpList(sel);
    const margin0 = (ops[0] && ops[0].deformMargin) ? ops[0].deformMargin : 0;
    const verts = new Array(gridSize + 1);
    for (let i = 0; i <= gridSize; i++) {
        verts[i] = new Array(gridSize + 1);
        const lx = (i / gridSize) * srcW - margin0;
        for (let j = 0; j <= gridSize; j++) {
            const ly = (j / gridSize) * srcH - margin0;
            verts[i][j] = _mapLocalPointThroughSelection(lx, ly, sel);
        }
    }
    return { verts, srcW, srcH, gridSize };
}

export function computeFloatingSelectionWorldBounds(sel) {
    if (!sel) return { minX: 0, minY: 0, maxX: 1, maxY: 1, width: 1, height: 1 };
    const srcC = sel.originalCanvas || sel.canvas;
    const texW = srcC ? srcC.width : (sel.width || 1);
    const texH = srcC ? srcC.height : (sel.height || 1);
    const ops = getSelectionOpList(sel);
    const margin0 = (ops[0] && ops[0].deformMargin) ? ops[0].deformMargin : 0;
    let complex = ops.length > 1 || hasSelectionPerspective(sel) || !!(sel.pins && sel.pins.length > 0);
    if (!complex) {
        for (let k = 0; k < ops.length; k++) {
            if (hasSelectionPerspective(ops[k]) || (ops[k].pins && ops[k].pins.length > 0)) {
                complex = true;
                break;
            }
        }
    }
    const steps = complex ? 28 : 2;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i <= steps; i++) {
        const lx = (i / steps) * texW - margin0;
        for (let j = 0; j <= steps; j++) {
            const ly = (j / steps) * texH - margin0;
            const wp = _mapLocalPointThroughSelection(lx, ly, sel);
            if (wp.x < minX) minX = wp.x;
            if (wp.y < minY) minY = wp.y;
            if (wp.x > maxX) maxX = wp.x;
            if (wp.y > maxY) maxY = wp.y;
        }
    }
    if (!Number.isFinite(minX)) {
        return { minX: sel.x || 0, minY: sel.y || 0, maxX: (sel.x || 0) + 1, maxY: (sel.y || 0) + 1, width: 1, height: 1 };
    }
    return {
        minX,
        minY,
        maxX,
        maxY,
        width: Math.max(1, maxX - minX),
        height: Math.max(1, maxY - minY)
    };
}

export function getFloatingSelectionVizKey(sel) {
    if (!sel) return '';
    const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
    const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
    const skewX = sel.skewX || 0;
    const skewY = sel.skewY || 0;
    const rot = sel.rotation || 0;
    const pins = sel.pins && sel.pins.length > 0 ? sel.pins : null;
    const pinSig = pins ? pins.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(';') : '';
    const hasPersp = hasSelectionPerspective(sel);
    const co = sel.cornerOffsets;
    const perspSig = hasPersp
        ? `${(co.tl?.x || 0).toFixed(3)},${(co.tl?.y || 0).toFixed(3)};${(co.tr?.x || 0).toFixed(3)},${(co.tr?.y || 0).toFixed(3)};${(co.br?.x || 0).toFixed(3)},${(co.br?.y || 0).toFixed(3)};${(co.bl?.x || 0).toFixed(3)},${(co.bl?.y || 0).toFixed(3)}`
        : '';
    const baseLen = Array.isArray(sel.baseOps) ? sel.baseOps.length : 0;
    const rev = sel._transformRev || 0;
    return `${sel.x.toFixed(2)},${sel.y.toFixed(2)}|${scX.toFixed(4)},${scY.toFixed(4)}|${skewX.toFixed(4)},${skewY.toFixed(4)}|${rot.toFixed(5)}|${sel.mirrorX ? 1 : 0}${sel.mirrorY ? 1 : 0}|${sel.width},${sel.height}|${(sel.refX || 0).toFixed(1)},${(sel.refY || 0).toFixed(1)}|${baseLen}|${rev}|${pinSig}|${perspSig}`;
}

function _opHasGeometricDeform(sel) {
    if (!sel) return false;
    const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
    const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
    if (Math.abs(scX - 1) > 1e-3 || Math.abs(scY - 1) > 1e-3) return true;
    if (Math.abs(sel.rotation || 0) > 1e-4) return true;
    if (Math.abs(sel.skewX || 0) > 1e-4 || Math.abs(sel.skewY || 0) > 1e-4) return true;
    if (sel.mirrorX || sel.mirrorY) return true;
    if (hasSelectionPerspective(sel)) return true;
    if (Array.isArray(sel.pins) && sel.pins.some(p => Math.hypot(p.x - p.ox, p.y - p.oy) > 0.01)) return true;
    return false;
}

export function _drawCanvasSelectionMesh(ctx, srcCanvas, sel, GRID = 20) {
    if (!ctx || !srcCanvas || !sel) return;
    const { verts, srcW, srcH, gridSize } = computeSelectionMeshGrid(sel, GRID);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    for (let i = 0; i < gridSize; i++) {
        const u0 = (i / gridSize) * srcW;
        const u1 = ((i + 1) / gridSize) * srcW;
        for (let j = 0; j < gridSize; j++) {
            const v0 = (j / gridSize) * srcH;
            const v1 = ((j + 1) / gridSize) * srcH;
            drawTriangle(ctx, srcCanvas, verts[i][j], verts[i + 1][j], verts[i][j + 1], u0, v0, u1, v0, u0, v1);
            drawTriangle(ctx, srcCanvas, verts[i + 1][j], verts[i + 1][j + 1], verts[i][j + 1], u1, v0, u1, v1, u0, v1);
        }
    }
}

export function rebaseFloatingSelection(engine) {
    const sel = engine && engine.floatingSelection;
    if (!sel) return false;
    if (!_opHasGeometricDeform(sel)) {
        return false;
    }

    const bounds = computeFloatingSelectionWorldBounds(sel);
    if (!Array.isArray(sel.baseOps)) sel.baseOps = [];

    // If chain reaches GPU uniform cap (11 baseOps + 1 active), collapse onto a crisp canvas snapshot
    if (sel.baseOps.length >= 11) {
        const selGpu = engine.gpuRenderer && engine.gpuRenderer.selectionGpu;
        let bakedCanvas = null;
        let bx = Math.floor(bounds.minX) - 2;
        let by = Math.floor(bounds.minY) - 2;
        let bw = Math.max(1, Math.ceil(bounds.maxX) + 2 - bx);
        let bh = Math.max(1, Math.ceil(bounds.maxY) + 2 - by);
        const savedOpacity = sel.opacity;
        sel.opacity = 1.0;
        if (selGpu) {
            const baked = selGpu.bakeSelectionWorldCanvas(engine, sel);
            if (baked && baked.canvas) {
                bakedCanvas = baked.canvas;
                bx = baked.worldX;
                by = baked.worldY;
                bw = baked.worldW;
                bh = baked.worldH;
            }
        }
        sel.opacity = savedOpacity;
        if (!bakedCanvas) {
            const tmp = document.createElement('canvas');
            tmp.width = bw;
            tmp.height = bh;
            const tCtx = tmp.getContext('2d');
            tCtx.save();
            tCtx.translate(-bx, -by);
            _drawCanvasSelectionMesh(tCtx, sel.originalCanvas || sel.canvas, sel, 20);
            tCtx.restore();
            bakedCanvas = tmp;
        }
        if (sel.sumiPoreData) {
            const sumiSolver = engine.gpuRenderer && engine.gpuRenderer.sumiSolver;
            if (sumiSolver && typeof sumiSolver.bakeSelectionPores === 'function') {
                sel.sumiPoreData = sumiSolver.bakeSelectionPores(engine, sel);
            }
        }
        if (sel.sourcePath) {
            sel.sourcePath = transformSelectionPath(sel.sourcePath, sel);
        }
        sel.originalCanvas = bakedCanvas;
        sel.canvas = bakedCanvas;
        sel._gpuTexVersion = (sel._gpuTexVersion || 0) + 1;
        sel.baseOps = [];
        sel._origX = bx;
        sel._origY = by;
        sel.refX = bx;
        sel.refY = by;
        sel.x = bx;
        sel.y = by;
        sel.width = bw;
        sel.height = bh;
    } else {
        const snapshotOp = cloneFloatingOp(sel);
        sel.baseOps.push(snapshotOp);
        sel.refX = bounds.minX;
        sel.refY = bounds.minY;
        sel.x = bounds.minX;
        sel.y = bounds.minY;
        sel.width = bounds.width;
        sel.height = bounds.height;
    }

    sel.scale = 1;
    sel.scaleX = 1;
    sel.scaleY = 1;
    sel.skewX = 0;
    sel.skewY = 0;
    sel.rotation = 0;
    sel.mirrorX = false;
    sel.mirrorY = false;
    sel.deformMargin = 0;
    sel.cornerOffsets = null;
    sel.pins = null;
    sel._transformRev = (sel._transformRev || 0) + 1;
    return true;
}

export function switchTransformMode(engine, nextMode) {
    if (!engine) return;
    const prevMode = engine.transformMode || 'move';
    const sel = engine.floatingSelection;
    if (sel) {
        const prevGeom = sel._geomMode || (prevMode === 'opacity' ? 'move' : prevMode);
        if (nextMode !== 'opacity' && prevGeom !== nextMode) {
            rebaseFloatingSelection(engine);
            sel._geomMode = nextMode;
        }
    }
    engine.transformMode = nextMode;
    clearGizmoHoverUI(engine);
    engine._immediateSelectionRender = true;
    try {
        if (engine._updateSelectionPreview) engine._updateSelectionPreview();
        if (engine._drawSelectionViz) engine._drawSelectionViz();
        else if (engine.refresh) engine.refresh();
    } finally {
        engine._immediateSelectionRender = false;
    }
}

function _computeTransformedMaskSubpath(sub, sel) {
    if (!sub || !sub.canvas) return null;
    const pins = sel.pins && sel.pins.length > 0 ? sel.pins : null;
    const hasPersp = hasSelectionPerspective(sel);
    const hasBaseOps = Array.isArray(sel.baseOps) && sel.baseOps.length > 0;
    const cacheKey = getFloatingSelectionVizKey(sel);
    if (sub._txCacheKey === cacheKey && sub._txCachedSub) {
        return sub._txCachedSub;
    }

    const baseOx = sel._origX !== undefined
        ? sel._origX
        : (sel.refX !== undefined ? sel.refX : sel.x);
    const baseOy = sel._origY !== undefined
        ? sel._origY
        : (sel.refY !== undefined ? sel.refY : sel.y);

    const lx0 = sub.x - baseOx;
    const ly0 = sub.y - baseOy;
    const sw = sub.width || sub.canvas.width;
    const sh = sub.height || sub.canvas.height;

    const steps = (pins || hasPersp || hasBaseOps) ? 20 : 2;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i <= steps; i++) {
        const lx = lx0 + (i / steps) * sw;
        for (let j = 0; j <= steps; j++) {
            const ly = ly0 + (j / steps) * sh;
            const wp = _mapLocalPointThroughSelection(lx, ly, sel);
            if (wp.x < minX) minX = wp.x;
            if (wp.y < minY) minY = wp.y;
            if (wp.x > maxX) maxX = wp.x;
            if (wp.y > maxY) maxY = wp.y;
        }
    }

    const outX = Math.floor(minX) - 2;
    const outY = Math.floor(minY) - 2;
    const outW = Math.max(1, Math.ceil(maxX) + 2 - outX);
    const outH = Math.max(1, Math.ceil(maxY) + 2 - outY);
    const maxPreviewDim = 2048;
    const scaleDown = Math.min(1.0, maxPreviewDim / Math.max(outW, outH));
    const cW = Math.max(1, Math.round(outW * scaleDown));
    const cH = Math.max(1, Math.round(outH * scaleDown));

    const outCanvas = document.createElement('canvas');
    outCanvas.width = cW;
    outCanvas.height = cH;
    const ctx = outCanvas.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.scale(cW / outW, cH / outH);
    ctx.translate(-outX, -outY);

    if (pins || hasPersp || hasBaseOps) {
        const GRID = 20;
        const verts = [];
        for (let i = 0; i <= GRID; i++) {
            verts[i] = [];
            const lx = lx0 + (i / GRID) * sw;
            for (let j = 0; j <= GRID; j++) {
                const ly = ly0 + (j / GRID) * sh;
                verts[i][j] = _mapLocalPointThroughSelection(lx, ly, sel);
            }
        }
        for (let i = 0; i < GRID; i++) {
            const u0 = (i / GRID) * sw;
            const u1 = ((i + 1) / GRID) * sw;
            for (let j = 0; j < GRID; j++) {
                const v0 = (j / GRID) * sh;
                const v1 = ((j + 1) / GRID) * sh;
                drawTriangle(ctx, sub.canvas, verts[i][j], verts[i + 1][j], verts[i][j + 1], u0, v0, u1, v0, u0, v1);
                drawTriangle(ctx, sub.canvas, verts[i + 1][j], verts[i + 1][j + 1], verts[i][j + 1], u1, v0, u1, v1, u0, v1);
            }
        }
    } else {
        const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
        const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
        const skewX = sel.skewX || 0;
        const skewY = sel.skewY || 0;
        const rot = sel.rotation || 0;
        const isMaskExact = Math.abs(scX - 1) <= 1e-4 &&
            Math.abs(scY - 1) <= 1e-4 &&
            Math.abs(rot) <= 1e-5 &&
            Math.abs(skewX) <= 1e-5 &&
            Math.abs(skewY) <= 1e-5;
        const origW = sel.width || (sel.originalCanvas || sel.canvas)?.width || sw;
        const origH = sel.height || (sel.originalCanvas || sel.canvas)?.height || sh;
        const pivotX = sel.x + origW * 0.5;
        const pivotY = sel.y + origH * 0.5;
        ctx.imageSmoothingEnabled = !isMaskExact;
        if (!isMaskExact) ctx.imageSmoothingQuality = 'high';
        ctx.translate(pivotX, pivotY);
        ctx.rotate(rot);
        ctx.transform(1, skewY, skewX, 1, 0, 0);
        ctx.scale(scX * (sel.mirrorX ? -1 : 1), scY * (sel.mirrorY ? -1 : 1));
        ctx.drawImage(sub.canvas, lx0 - origW * 0.5, ly0 - origH * 0.5, sw, sh);
    }

    const txSub = {
        kind: 'mask',
        x: outX,
        y: outY,
        width: outW,
        height: outH,
        canvas: outCanvas,
        type: sub.type || 'add'
    };
    sub._txCacheKey = cacheKey;
    sub._txCachedSub = txSub;
    return txSub;
}

export function transformSelectionPath(sourcePath, sel) {
    if (!sourcePath || !sel) return null;
    const norm = normalizeSelectionPath(sourcePath);
    if (!norm || norm.length === 0) return null;

    const baseOx = sel._origX !== undefined
        ? sel._origX
        : (sel.refX !== undefined ? sel.refX : sel.x);
    const baseOy = sel._origY !== undefined
        ? sel._origY
        : (sel.refY !== undefined ? sel.refY : sel.y);
    const origW = sel.width || (sel.originalCanvas || sel.canvas)?.width || 1;
    const origH = sel.height || (sel.originalCanvas || sel.canvas)?.height || 1;
    const hasPins = !!(sel.pins && sel.pins.length > 0);
    const hasPersp = hasSelectionPerspective(sel);
    const hasBaseOps = Array.isArray(sel.baseOps) && sel.baseOps.length > 0;
    const needsSubdiv = hasPins || hasPersp || hasBaseOps;
    const maxSegLen = needsSubdiv ? Math.max(8, Math.min(origW, origH) / 24) : Infinity;

    const out = [];
    for (let sIdx = 0; sIdx < norm.length; sIdx++) {
        const sub = norm[sIdx];
        if (!sub) continue;
        if (sub.kind === 'mask' && sub.canvas) {
            const txMask = _computeTransformedMaskSubpath(sub, sel);
            if (txMask) out.push(txMask);
            continue;
        }
        const pts = sub.points;
        if (!pts || pts.length < 3) continue;

        const mappedPts = [];
        for (let i = 0; i < pts.length; i++) {
            const p0 = pts[i];
            const lx0 = p0.x - baseOx;
            const ly0 = p0.y - baseOy;
            mappedPts.push(_mapLocalPointThroughSelection(lx0, ly0, sel));

            if (needsSubdiv && Number.isFinite(maxSegLen)) {
                const p1 = pts[(i + 1) % pts.length];
                const dx = p1.x - p0.x;
                const dy = p1.y - p0.y;
                const segLen = Math.hypot(dx, dy);
                if (segLen > maxSegLen) {
                    const div = Math.min(24, Math.ceil(segLen / maxSegLen));
                    for (let k = 1; k < div; k++) {
                        const t = k / div;
                        mappedPts.push(_mapLocalPointThroughSelection(lx0 + dx * t, ly0 + dy * t, sel));
                    }
                }
            }
        }
        out.push({ points: mappedPts, type: sub.type || 'add' });
    }
    return out.length > 0 ? out : null;
}

export function cloneSelectionPath(path) {
    if (!path) return null;
    const norm = normalizeSelectionPath(path);
    if (!norm) return null;
    return norm.map(sub => {
        if (sub && sub.kind === 'mask') {
            return {
                kind: 'mask',
                x: sub.x,
                y: sub.y,
                width: sub.width,
                height: sub.height,
                canvas: sub.canvas,
                type: sub.type || 'add'
            };
        }
        return {
            points: (sub && Array.isArray(sub.points)) ? sub.points.map(pt => ({ x: pt.x, y: pt.y })) : [],
            type: (sub && sub.type) || 'add'
        };
    });
}

export function getSelectionBounds(path) {
    const norm = normalizeSelectionPath(path);
    if (!norm || norm.length === 0) return null;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i < norm.length; i++) {
        const sub = norm[i];
        const sb = _getSubpathBounds(sub);
        if (!sb) continue;
        if (sb.minX < minX) minX = sb.minX;
        if (sb.minY < minY) minY = sb.minY;
        if (sb.maxX > maxX) maxX = sb.maxX;
        if (sb.maxY > maxY) maxY = sb.maxY;
    }
    if (!Number.isFinite(minX) || !Number.isFinite(maxX)) return null;
    return { minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY };
}

function _computePathTopoKey(norm) {
    if (!norm || norm.length === 0) return '0';
    let key = `${norm.length}`;
    for (let i = 0; i < norm.length; i++) {
        const sub = norm[i];
        if (!sub) continue;
        if (sub.kind === 'mask') {
            if (!sub._subId) sub._subId = _nextSelSubId++;
            const mw = sub.width || (sub.canvas ? sub.canvas.width : 0);
            const mh = sub.height || (sub.canvas ? sub.canvas.height : 0);
            key += `|M${sub._subId}:${sub.type || 'add'}:${mw}x${mh}:${Math.round((sub.x || 0) * 4)},${Math.round((sub.y || 0) * 4)}`;
        } else {
            const len = sub.points ? sub.points.length : 0;
            const p0 = len > 0 ? sub.points[0] : null;
            key += `|P:${sub.type || 'add'}:${len}:${p0 ? Math.round(p0.x * 4) + ',' + Math.round(p0.y * 4) : ''}`;
        }
    }
    return key;
}

export function extractStaticSelectionLoops(path) {
    if (!path) return null;
    const norm = normalizeSelectionPath(path);
    if (!norm || norm.length === 0) return null;

    const topoKey = _computePathTopoKey(norm);
    const existing = path._cachedOutlineData;
    if (existing && existing.topoKey === topoKey) {
        return existing;
    }

    // Fast single-polygon path: pure vector coordinates, zero rasterization
    if (norm.length === 1 && norm[0] && norm[0].kind !== 'mask') {
        const pts = norm[0].points;
        if (!pts || pts.length < 3) return null;
        const skip = Math.max(1, Math.floor(pts.length / 600));
        const sampled = [];
        for (let i = 0; i < pts.length; i++) {
            if (i % skip !== 0 && i !== pts.length - 1) continue;
            sampled.push(pts[i].x, pts[i].y);
        }
        if (sampled.length < 6) return null;
        const loopArr = new Float32Array(sampled);
        const data = {
            topoKey,
            ox: 0,
            oy: 0,
            isSinglePoly: true,
            loops: [loopArr]
        };
        path._cachedOutlineData = data;
        return data;
    }

    // Compound (add/subtract) or raster mask path: extract closed contour loops ONCE into compact Float32Arrays
    const bounds = getSelectionBounds(norm);
    if (!bounds) return null;
    const bw = Math.max(1, bounds.maxX - bounds.minX);
    const bh = Math.max(1, bounds.maxY - bounds.minY);
    const maxDim = 1280;
    const scale = Math.min(1.0, maxDim / Math.max(bw, bh));
    const cw = Math.max(2, Math.min(maxDim, Math.ceil(bw * scale)));
    const ch = Math.max(2, Math.min(maxDim, Math.ceil(bh * scale)));

    if (!_outlineExtractCanvas) {
        _outlineExtractCanvas = document.createElement('canvas');
    }
    if (_outlineExtractCanvas.width !== cw || _outlineExtractCanvas.height !== ch) {
        _outlineExtractCanvas.width = cw;
        _outlineExtractCanvas.height = ch;
    }
    const mCtx = _outlineExtractCanvas.getContext('2d', { willReadFrequently: true });
    mCtx.clearRect(0, 0, cw, ch);
    mCtx.save();
    mCtx.imageSmoothingEnabled = true;
    mCtx.imageSmoothingQuality = 'high';
    mCtx.scale(cw / bw, ch / bh);
    drawSelectionMask(mCtx, norm, bounds.minX, bounds.minY, bw, bh);
    mCtx.restore();

    const imgData = mCtx.getImageData(0, 0, cw, ch).data;
    const pw = cw + 2;
    const ph = ch + 2;
    const bin = new Uint8Array(pw * ph);
    let hasAny = false;
    for (let y = 0; y < ch; y++) {
        const srcRow = y * cw * 4 + 3;
        const dstRow = (y + 1) * pw + 1;
        for (let x = 0; x < cw; x++) {
            if (imgData[srcRow + x * 4] >= 128) {
                bin[dstRow + x] = 1;
                hasAny = true;
            }
        }
    }
    if (!hasAny) {
        const emptyData = { topoKey, ox: bounds.minX, oy: bounds.minY, isSinglePoly: false, loops: [] };
        path._cachedOutlineData = emptyData;
        return emptyData;
    }

    const stride = pw * 2 + 2;
    const edges = new Map();
    const addEdge = (cx, cy, e0, e1) => {
        const hx0 = e0 === 1 ? (cx * 2 + 2) : (e0 === 3 ? (cx * 2) : (cx * 2 + 1));
        const hy0 = e0 === 2 ? (cy * 2 + 2) : (e0 === 0 ? (cy * 2) : (cy * 2 + 1));
        const hx1 = e1 === 1 ? (cx * 2 + 2) : (e1 === 3 ? (cx * 2) : (cx * 2 + 1));
        const hy1 = e1 === 2 ? (cy * 2 + 2) : (e1 === 0 ? (cy * 2) : (cy * 2 + 1));
        edges.set(hy0 * stride + hx0, hy1 * stride + hx1);
    };

    for (let cy = 0; cy < ph - 1; cy++) {
        const row0 = cy * pw;
        const row1 = row0 + pw;
        for (let cx = 0; cx < pw - 1; cx++) {
            const tl = bin[row0 + cx];
            const tr = bin[row0 + cx + 1];
            const br = bin[row1 + cx + 1];
            const bl = bin[row1 + cx];
            const code = tl | (tr << 1) | (br << 2) | (bl << 3);
            if (code === 0 || code === 15) continue;
            switch (code) {
                case 1:  addEdge(cx, cy, 0, 3); break;
                case 2:  addEdge(cx, cy, 1, 0); break;
                case 3:  addEdge(cx, cy, 1, 3); break;
                case 4:  addEdge(cx, cy, 2, 1); break;
                case 5:  addEdge(cx, cy, 0, 3); addEdge(cx, cy, 2, 1); break;
                case 6:  addEdge(cx, cy, 2, 0); break;
                case 7:  addEdge(cx, cy, 2, 3); break;
                case 8:  addEdge(cx, cy, 3, 2); break;
                case 9:  addEdge(cx, cy, 0, 2); break;
                case 10: addEdge(cx, cy, 1, 0); addEdge(cx, cy, 3, 2); break;
                case 11: addEdge(cx, cy, 1, 2); break;
                case 12: addEdge(cx, cy, 3, 1); break;
                case 13: addEdge(cx, cy, 0, 1); break;
                case 14: addEdge(cx, cy, 3, 0); break;
            }
        }
    }

    const loops = [];
    const invSX = bw / cw;
    const invSY = bh / ch;
    while (edges.size > 0) {
        const startId = edges.keys().next().value;
        let cur = startId;
        const raw = [];
        while (edges.has(cur)) {
            const nxt = edges.get(cur);
            edges.delete(cur);
            const hy = Math.floor(cur / stride);
            const hx = cur - hy * stride;
            raw.push(hx, hy);
            cur = nxt;
            if (cur === startId) break;
        }
        const nPts = raw.length >> 1;
        if (nPts < 3) continue;
        const simp = [(raw[0] * 0.5 - 0.5) * invSX, (raw[1] * 0.5 - 0.5) * invSY];
        let prevX = raw[0];
        let prevY = raw[1];
        for (let i = 1; i < nPts; i++) {
            const cx = raw[i * 2];
            const cy = raw[i * 2 + 1];
            const ni = (i + 1 < nPts) ? i + 1 : 0;
            const nx = raw[ni * 2];
            const ny = raw[ni * 2 + 1];
            if ((cx - prevX) * (ny - cy) === (cy - prevY) * (nx - cx)) continue;
            simp.push((cx * 0.5 - 0.5) * invSX, (cy * 0.5 - 0.5) * invSY);
            prevX = cx;
            prevY = cy;
        }
        if (simp.length >= 6) {
            loops.push(new Float32Array(simp));
        }
    }

    const data = {
        topoKey,
        ox: bounds.minX,
        oy: bounds.minY,
        isSinglePoly: false,
        loops
    };
    path._cachedOutlineData = data;
    return data;
}

function _getEngineCameraMatrix(engine, rect) {
    const cx = Math.floor(rect.width / 2);
    const cy = Math.floor(rect.height / 2);
    const px = cx + Math.round(engine.pan.x);
    const py = cy + Math.round(engine.pan.y);
    const z = engine.zoom || 1;
    const mSign = engine.isMirrored ? -1 : 1;
    const cos = Math.cos(engine.rotation || 0);
    const sin = Math.sin(engine.rotation || 0);
    return [
        mSign * cos * z,
        mSign * sin * z,
        -sin * z,
        cos * z,
        px,
        py
    ];
}

function _emitLoopsAffineToPath2D(loops, ox, oy, mat) {
    const p2d = new Path2D();
    const a = mat[0], b = mat[1], c = mat[2], d = mat[3];
    const tx = a * ox + c * oy + mat[4];
    const ty = b * ox + d * oy + mat[5];
    let hasAny = false;
    for (let l = 0; l < loops.length; l++) {
        const arr = loops[l];
        const len = arr.length;
        if (len < 6) continue;
        p2d.moveTo(a * arr[0] + c * arr[1] + tx, b * arr[0] + d * arr[1] + ty);
        for (let i = 2; i < len; i += 2) {
            const x = arr[i];
            const y = arr[i + 1];
            p2d.lineTo(a * x + c * y + tx, b * x + d * y + ty);
        }
        p2d.closePath();
        hasAny = true;
    }
    return hasAny ? p2d : null;
}

export function buildSelectionOutlinePath2DFromCache(engine, path, rect) {
    const data = extractStaticSelectionLoops(path);
    if (!data || !data.loops || data.loops.length === 0) return null;
    const camMat = _getEngineCameraMatrix(engine, rect);
    return _emitLoopsAffineToPath2D(data.loops, data.ox, data.oy, camMat);
}

export function buildFloatingSelectionOutlinePath2D(engine, sel, rect) {
    if (!sel || !sel.sourcePath) return null;
    const data = extractStaticSelectionLoops(sel.sourcePath);
    if (!data || !data.loops || data.loops.length === 0) return null;

    const ops = getSelectionOpList(sel);
    const baseOx = sel._origX !== undefined
        ? sel._origX
        : (sel.refX !== undefined ? sel.refX : sel.x);
    const baseOy = sel._origY !== undefined
        ? sel._origY
        : (sel.refY !== undefined ? sel.refY : sel.y);

    let hasNonAffine = false;
    for (let k = 0; k < ops.length; k++) {
        const op = ops[k];
        if (hasSelectionPerspective(op) || (op.pins && op.pins.length > 0)) {
            hasNonAffine = true;
            break;
        }
    }

    const camMat = _getEngineCameraMatrix(engine, rect);
    if (!hasNonAffine) {
        // Collapse entire chained affine transforms + viewport camera matrix into one 2x3 matrix
        let ma = 1, mb = 0, mc = 0, md = 1, mtx = 0, mty = 0;
        for (let k = 0; k < ops.length; k++) {
            const op = ops[k];
            const origW = op.width || (op.originalCanvas || op.canvas)?.width || 1;
            const origH = op.height || (op.originalCanvas || op.canvas)?.height || 1;
            const refX = op.refX !== undefined ? op.refX : baseOx;
            const refY = op.refY !== undefined ? op.refY : baseOy;
            const scX = (op.scaleX !== undefined ? op.scaleX : (op.scale || 1)) * (op.mirrorX ? -1 : 1);
            const scY = (op.scaleY !== undefined ? op.scaleY : (op.scale || 1)) * (op.mirrorY ? -1 : 1);
            const skewX = op.skewX || 0;
            const skewY = op.skewY || 0;
            const rot = op.rotation || 0;
            const cosR = Math.cos(rot);
            const sinR = Math.sin(rot);

            const a0 = scX;
            const b0 = skewY * scX;
            const c0 = skewX * scY;
            const d0 = scY;

            const oa = cosR * a0 - sinR * b0;
            const ob = sinR * a0 + cosR * b0;
            const oc = cosR * c0 - sinR * d0;
            const od = sinR * c0 + cosR * d0;

            const px0 = refX + origW * 0.5;
            const py0 = refY + origH * 0.5;
            const otx = (op.x + origW * 0.5) - (oa * px0 + oc * py0);
            const oty = (op.y + origH * 0.5) - (ob * px0 + od * py0);

            const na = oa * ma + oc * mb;
            const nb = ob * ma + od * mb;
            const nc = oa * mc + oc * md;
            const nd = ob * mc + od * md;
            const ntx = oa * mtx + oc * mty + otx;
            const nty = ob * mtx + od * mty + oty;
            ma = na; mb = nb; mc = nc; md = nd; mtx = ntx; mty = nty;
        }
        const ca = camMat[0], cb = camMat[1], cc = camMat[2], cd = camMat[3], ctx = camMat[4], cty = camMat[5];
        const totalMat = [
            ca * ma + cc * mb,
            cb * ma + cd * mb,
            ca * mc + cc * md,
            cb * mc + cd * md,
            ca * mtx + cc * mty + ctx,
            cb * mtx + cd * mty + cty
        ];
        return _emitLoopsAffineToPath2D(data.loops, data.ox, data.oy, totalMat);
    }

    // Non-affine (Perspective / Deform pins): map pre-extracted loops in pure vector math (zero canvas readback)
    const origW = sel.width || (sel.originalCanvas || sel.canvas)?.width || 1;
    const origH = sel.height || (sel.originalCanvas || sel.canvas)?.height || 1;
    const maxSegLen = Math.max(8, Math.min(origW, origH) / 24);
    const p2d = new Path2D();
    const ca = camMat[0], cb = camMat[1], cc = camMat[2], cd = camMat[3], ctx = camMat[4], cty = camMat[5];
    const loops = data.loops;
    const ox = data.ox;
    const oy = data.oy;
    let hasAny = false;

    for (let l = 0; l < loops.length; l++) {
        const arr = loops[l];
        const nPts = arr.length >> 1;
        if (nPts < 3) continue;
        for (let i = 0; i < nPts; i++) {
            const x0 = ox + arr[i * 2];
            const y0 = oy + arr[i * 2 + 1];
            const wp = _mapLocalPointThroughSelection(x0 - baseOx, y0 - baseOy, sel);
            const sx = ca * wp.x + cc * wp.y + ctx;
            const sy = cb * wp.x + cd * wp.y + cty;
            if (i === 0) p2d.moveTo(sx, sy);
            else p2d.lineTo(sx, sy);

            const ni = (i + 1 < nPts) ? i + 1 : 0;
            const x1 = ox + arr[ni * 2];
            const y1 = oy + arr[ni * 2 + 1];
            const dx = x1 - x0;
            const dy = y1 - y0;
            const segLen = Math.hypot(dx, dy);
            if (segLen > maxSegLen) {
                const div = Math.min(24, Math.ceil(segLen / maxSegLen));
                for (let s = 1; s < div; s++) {
                    const t = s / div;
                    const wpMid = _mapLocalPointThroughSelection(x0 + dx * t - baseOx, y0 + dy * t - baseOy, sel);
                    p2d.lineTo(ca * wpMid.x + cc * wpMid.y + ctx, cb * wpMid.x + cd * wpMid.y + cty);
                }
            }
        }
        p2d.closePath();
        hasAny = true;
    }
    return hasAny ? p2d : null;
}

export function translateSelectionPath(path, dx, dy) {
    if (!path || (!dx && !dy)) return;
    const norm = normalizeSelectionPath(path);
    if (!norm) return;
    for (let i = 0; i < norm.length; i++) {
        const sub = norm[i];
        if (!sub) continue;
        if (sub.kind === 'mask') {
            sub.x += dx;
            sub.y += dy;
        } else if (Array.isArray(sub.points)) {
            for (let j = 0; j < sub.points.length; j++) {
                sub.points[j].x += dx;
                sub.points[j].y += dy;
            }
        }
        if (sub._bounds) {
            sub._bounds.minX += dx;
            sub._bounds.maxX += dx;
            sub._bounds.minY += dy;
            sub._bounds.maxY += dy;
        }
    }
    if (path._cachedOutlineData) {
        path._cachedOutlineData.ox += dx;
        path._cachedOutlineData.oy += dy;
        path._cachedOutlineData.topoKey = _computePathTopoKey(norm);
    }
}

export function hitTestTransformGizmo(engine, clientX, clientY) {
    const sel = engine && engine.floatingSelection;
    if (!sel || !(sel.originalCanvas || sel.canvas)) return null;

    const rect = engine.getContainerRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const world = engine._screenToWorld(sx, sy);
    const wx = world.wx;
    const wy = world.wy;

    const srcC = sel.originalCanvas || sel.canvas;
    const selW = sel.width || srcC.width;
    const selH = sel.height || srcC.height;
    const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
    const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
    const skewX = sel.skewX || 0;
    const skewY = sel.skewY || 0;
    const rot = sel.rotation || 0;
    const zoom = engine.zoom || 1;

    const pivotX = sel.x + selW * 0.5;
    const pivotY = sel.y + selH * 0.5;
    const hw = (selW * scX) * 0.5;
    const hh = (selH * scY) * 0.5;

    // World offset -> un-rotate -> un-skew into scaled local space
    const dx = wx - pivotX;
    const dy = wy - pivotY;
    const cosN = Math.cos(-rot);
    const sinN = Math.sin(-rot);
    const ux = dx * cosN - dy * sinN;
    const uy = dx * sinN + dy * cosN;

    let det = 1 - skewX * skewY;
    if (Math.abs(det) < 1e-4) det = det < 0 ? -1e-4 : 1e-4;
    const lx = (ux - skewX * uy) / det;
    const ly = (uy - skewY * ux) / det;

    const pxX = lx * zoom;
    const pxY = ly * zoom;
    const pxHW = hw * zoom;
    const pxHH = hh * zoom;

    // Helper: map un-mirrored local box coords into screen space matching selectionGpu.js exactly
    const mirrorXSign = sel.mirrorX ? -1 : 1;
    const mirrorYSign = sel.mirrorY ? -1 : 1;
    const cosP = Math.cos(rot);
    const sinP = Math.sin(rot);
    const pivotScreen = engine._worldToScreen(pivotX, pivotY);
    const localToScreen = (offX, offY) => {
        const mx = offX * mirrorXSign;
        const my = offY * mirrorYSign;
        const kx = mx + skewX * my;
        const ky = my + skewY * mx;
        const hwx = pivotX + kx * cosP - ky * sinP;
        const hwy = pivotY + kx * sinP + ky * cosP;
        return engine._worldToScreen(hwx, hwy);
    };
    const distToSegScreen = (px, py, ax, ay, bx, by) => {
        const abx = bx - ax;
        const aby = by - ay;
        const lenSq = abx * abx + aby * aby;
        if (lenSq < 1e-4) return Math.hypot(px - ax, py - ay);
        const t = Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby) / lenSq));
        return Math.hypot(px - (ax + t * abx), py - (ay + t * aby));
    };
    const pointInConvexQuad = (px, py, quad) => {
        let pos = false;
        let neg = false;
        for (let i = 0; i < 4; i++) {
            const a = quad[i];
            const b = quad[(i + 1) & 3];
            const cross = (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
            if (cross > 1e-3) pos = true;
            else if (cross < -1e-3) neg = true;
            if (pos && neg) return false;
        }
        return true;
    };

    const qCorners = getSelectionQuadCornersNorm(sel);
    const pTL = localToScreen(qCorners[0].x * hw, qCorners[0].y * hh);
    const pTR = localToScreen(qCorners[1].x * hw, qCorners[1].y * hh);
    const pBR = localToScreen(qCorners[2].x * hw, qCorners[2].y * hh);
    const pBL = localToScreen(qCorners[3].x * hw, qCorners[3].y * hh);
    const quadScreen = [pTL, pTR, pBR, pBL];

    const isInsideBox = pointInConvexQuad(sx, sy, quadScreen);
    let distOutside = 0;
    if (!isInsideBox) {
        distOutside = Math.min(
            distToSegScreen(sx, sy, pTL.x, pTL.y, pTR.x, pTR.y),
            distToSegScreen(sx, sy, pTR.x, pTR.y, pBR.x, pBR.y),
            distToSegScreen(sx, sy, pBR.x, pBR.y, pBL.x, pBL.y),
            distToSegScreen(sx, sy, pBL.x, pBL.y, pTL.x, pTL.y)
        );
    }

    const mode = engine.transformMode || 'move';
    const baseHit = {
        mode,
        selW,
        selH,
        scX,
        scY,
        skewX,
        skewY,
        rot,
        pivotX,
        pivotY,
        wx,
        wy,
        lx,
        ly,
        pxX,
        pxY,
        pxHW,
        pxHH,
        distOutside
    };

    if (mode === 'deform') {
        if (isInsideBox || distOutside <= 14) {
            return { ...baseHit, zone: 'deform', handle: null, cursorAngle: 0 };
        }
        const wb = computeFloatingSelectionWorldBounds(sel);
        const padW = 14 / zoom;
        if (wx >= wb.minX - padW && wx <= wb.maxX + padW && wy >= wb.minY - padW && wy <= wb.maxY + padW) {
            return { ...baseHit, zone: 'deform', handle: null, cursorAngle: 0 };
        }
        return { ...baseHit, zone: 'apply', handle: null, cursorAngle: 0 };
    }

    if (mode === 'opacity') {
        if (isInsideBox || distOutside <= 14) {
            return { ...baseHit, zone: 'opacity', handle: null, cursorAngle: 0 };
        }
        return { ...baseHit, zone: 'apply', handle: null, cursorAngle: 0 };
    }

    const lenTop = Math.hypot(pTR.x - pTL.x, pTR.y - pTL.y);
    const lenBot = Math.hypot(pBR.x - pBL.x, pBR.y - pBL.y);
    const lenLeft = Math.hypot(pBL.x - pTL.x, pBL.y - pTL.y);
    const lenRight = Math.hypot(pBR.x - pTR.x, pBR.y - pTR.y);
    const minDim = Math.min(lenTop, lenBot, lenLeft, lenRight);
    const cornerHitR = Math.min(14, Math.max(6, minDim * 0.35 + 4));

    const corners = [
        { id: 'tl', hx: -1, hy: -1, ax: 1, ay: 1, pt: pTL },
        { id: 'tr', hx: 1, hy: -1, ax: -1, ay: 1, pt: pTR },
        { id: 'bl', hx: -1, hy: 1, ax: 1, ay: -1, pt: pBL },
        { id: 'br', hx: 1, hy: 1, ax: -1, ay: -1, pt: pBR }
    ];

    let bestCorner = null;
    let bestCornerDist = Infinity;
    for (const c of corners) {
        const d = Math.hypot(sx - c.pt.x, sy - c.pt.y);
        if (d <= cornerHitR && d < bestCornerDist) {
            bestCornerDist = d;
            bestCorner = c;
        }
    }
    if (bestCorner) {
        return {
            ...baseHit,
            zone: mode === 'skew' ? 'skew' : 'scale',
            handleKind: 'corner',
            handle: bestCorner.id,
            hx: bestCorner.hx,
            hy: bestCorner.hy,
            ax: bestCorner.ax,
            ay: bestCorner.ay,
            cursorAngle: Math.atan2(bestCorner.pt.y - pivotScreen.y, bestCorner.pt.x - pivotScreen.x)
        };
    }

    const sides = [
        { id: 't', hx: 0, hy: -1, ax: 0, ay: 1, show: lenTop >= 26, pA: pTL, pB: pTR },
        { id: 'b', hx: 0, hy: 1, ax: 0, ay: -1, show: lenBot >= 26, pA: pBL, pB: pBR },
        { id: 'l', hx: -1, hy: 0, ax: 1, ay: 0, show: lenLeft >= 26, pA: pTL, pB: pBL },
        { id: 'r', hx: 1, hy: 0, ax: -1, ay: 0, show: lenRight >= 26, pA: pTR, pB: pBR }
    ];

    let bestSide = null;
    let bestSideDist = Infinity;
    for (const s of sides) {
        if (!s.show) continue;
        const ksX = (s.pA.x + s.pB.x) * 0.5;
        const ksY = (s.pA.y + s.pB.y) * 0.5;
        const dKnob = Math.hypot(sx - ksX, sy - ksY);
        const trim = 0.08;
        const sAx = s.pA.x + (s.pB.x - s.pA.x) * trim;
        const sAy = s.pA.y + (s.pB.y - s.pA.y) * trim;
        const sBx = s.pB.x - (s.pB.x - s.pA.x) * trim;
        const sBy = s.pB.y - (s.pB.y - s.pA.y) * trim;
        const dEdge = distToSegScreen(sx, sy, sAx, sAy, sBx, sBy);
        const effDist = Math.min(dKnob <= 14 ? dKnob : Infinity, dEdge <= 8 ? dEdge : Infinity);
        if (effDist < bestSideDist) {
            bestSideDist = effDist;
            bestSide = { ...s, ksX, ksY };
        }
    }
    if (bestSide) {
        const zone = (mode === 'skew') ? 'skew' : 'scale';
        const cAngle = (mode === 'skew')
            ? Math.atan2(bestSide.pB.y - bestSide.pA.y, bestSide.pB.x - bestSide.pA.x)
            : Math.atan2(bestSide.ksY - pivotScreen.y, bestSide.ksX - pivotScreen.x);
        return {
            ...baseHit,
            zone,
            handleKind: 'side',
            handle: bestSide.id,
            hx: bestSide.hx,
            hy: bestSide.hy,
            ax: bestSide.ax,
            ay: bestSide.ay,
            cursorAngle: cAngle
        };
    }

    if (isInsideBox) {
        return {
            ...baseHit,
            zone: 'move',
            handle: null,
            cursorAngle: 0
        };
    }

    if (distOutside <= ROTATE_BAND_PX) {
        const tangentAngle = Math.atan2(sy - pivotScreen.y, sx - pivotScreen.x) + Math.PI * 0.5;
        return {
            ...baseHit,
            zone: 'rotate',
            handle: null,
            cursorAngle: tangentAngle
        };
    }

    return {
        ...baseHit,
        zone: 'apply',
        handle: null,
        cursorAngle: 0
    };
}

function _ensureGizmoPrompt(engine) {
    if (!engine || !engine.uiLayer) return null;
    let prompt = document.getElementById('gizmo-prompt');
    if (!prompt) {
        prompt = document.createElement('div');
        prompt.id = 'gizmo-prompt';
        prompt.className = 'gizmo-prompt pointer-events-none hidden';
        engine.uiLayer.appendChild(prompt);
    }
    return prompt;
}

export function clearGizmoHoverUI(engine) {
    if (!engine) return;
    engine._gizmoCursor = null;
    engine._hoveredGizmoZone = null;
    const prompt = document.getElementById('gizmo-prompt');
    if (prompt) prompt.classList.add('hidden');
    if (engine.selectionOverlay) {
        engine.selectionOverlay.classList.remove('gizmo-rotate-hover');
    }
    const skewCage = document.getElementById('gizmo-skew-cage');
    if (skewCage) {
        skewCage.classList.remove('gizmo-rotate-hover');
    }
    const gizmoLayer = document.getElementById('gizmo-handles-layer') || engine.uiLayer;
    if (gizmoLayer) {
        const handles = gizmoLayer.querySelectorAll('.gizmo-handle');
        handles.forEach(h => {
            h.classList.remove('active-handle', 'alt-handle', 'skew-handle');
        });
    }
}

export function updateGizmoHoverUI(engine, clientX, clientY, isAltDown = false, hitOverride = null) {
    if (!engine || !engine.floatingSelection) {
        clearGizmoHoverUI(engine);
        return null;
    }

    const hit = hitOverride || hitTestTransformGizmo(engine, clientX, clientY);
    if (!hit) {
        clearGizmoHoverUI(engine);
        return null;
    }

    engine._hoveredGizmoZone = hit;

    const sel = engine.floatingSelection;
    const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
    const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
    const skewX = sel.skewX || 0;
    const skewY = sel.skewY || 0;
    const rotDeg = Math.round(((sel.rotation || 0) * 180) / Math.PI);
    const opPct = Math.round((sel.opacity !== undefined ? sel.opacity : 1) * 100);

    let cursor = 'crosshair';
    let label = '';
    let promptAccent = '';

    if (hit.zone === 'scale') {
        cursor = _getScaleCursor(hit.cursorAngle, isAltDown);
        if (engine.isDrawing && engine._gizmoDrag) {
            label = Math.abs(scX - scY) < 0.005
                ? `SCALE ${Math.round(scX * 100)}%`
                : `X:${Math.round(scX * 100)}% Y:${Math.round(scY * 100)}%`;
        } else {
            label = isAltDown ? 'NON-UNIFORM SCALE [ALT]' : 'SCALE (HOLD ALT: NON-UNIFORM)';
        }
        promptAccent = isAltDown ? 'alt' : 'active';
    } else if (hit.zone === 'skew') {
        if (hit.handleKind === 'corner') {
            cursor = _getPerspectiveCornerCursor();
            const co = (sel.cornerOffsets && sel.cornerOffsets[hit.handle]) || { x: 0, y: 0 };
            const px = Math.round((co.x || 0) * 100);
            const py = Math.round((co.y || 0) * 100);
            label = (engine.isDrawing && engine._gizmoDrag)
                ? `PERSPECTIVE ${hit.handle.toUpperCase()} (${px > 0 ? '+' : ''}${px}%, ${py > 0 ? '+' : ''}${py}%)`
                : 'PERSPECTIVE CORNER (SHIFT: AXIS)';
        } else {
            cursor = _getSkewCursor(hit.cursorAngle);
            const sxDeg = Math.round((Math.atan(skewX) * 180) / Math.PI);
            const syDeg = Math.round((Math.atan(skewY) * 180) / Math.PI);
            label = (engine.isDrawing && engine._gizmoDrag)
                ? `SKEW X:${sxDeg}° Y:${syDeg}°`
                : 'SKEW EDGE (SHIFT: SNAP)';
        }
        promptAccent = 'alt';
    } else if (hit.zone === 'rotate') {
        cursor = _getRotateCursor(hit.cursorAngle);
        label = (engine.isDrawing && engine._gizmoDrag)
            ? `↻ ${rotDeg}°`
            : '↻ ROTATE';
        promptAccent = 'active';
    } else if (hit.zone === 'move') {
        cursor = _getMoveCursor();
        label = (engine.isDrawing && engine._gizmoDrag) ? 'MOVING' : 'MOVE';
        promptAccent = '';
    } else if (hit.zone === 'opacity') {
        cursor = 'ns-resize';
        label = `OPACITY ${opPct}%`;
        promptAccent = '';
    } else if (hit.zone === 'deform') {
        cursor = 'crosshair';
        label = 'PIN WARP';
        promptAccent = '';
    } else if (hit.zone === 'apply') {
        cursor = 'pointer';
        label = 'CLICK TO APPLY';
        promptAccent = 'muted';
    }

    engine._gizmoCursor = cursor;
    const isPanHeld = engine._isActionKeyHeld ? engine._isActionKeyHeld('view_pan_drag') : Boolean(engine.keys[' ']);
    const isZoomHeld = engine._isActionKeyHeld ? engine._isActionKeyHeld('view_zoom_drag') : Boolean(engine.keys['z']);
    if (engine.container && !engine.isPanning && !engine.isZooming && !isPanHeld && !isZoomHeld) {
        engine.container.style.cursor = cursor;
    }

    const useSkewCage = (engine.transformMode || 'move') === 'skew' || hasSelectionPerspective(sel);
    if (engine.selectionOverlay) {
        engine.selectionOverlay.classList.toggle('gizmo-rotate-hover', !useSkewCage && hit.zone === 'rotate');
    }
    const skewCage = document.getElementById('gizmo-skew-cage');
    if (skewCage) {
        skewCage.classList.toggle('gizmo-rotate-hover', useSkewCage && hit.zone === 'rotate');
    }
    const gizmoLayer = document.getElementById('gizmo-handles-layer') || engine.uiLayer;
    if (gizmoLayer) {
        const handles = gizmoLayer.querySelectorAll('.gizmo-handle');
        handles.forEach(h => {
            const isScaleHit = hit.zone === 'scale' && h.dataset.handle === hit.handle;
            const isSkewHit = hit.zone === 'skew' && h.dataset.handle === hit.handle;
            h.classList.toggle('active-handle', isScaleHit && !isAltDown);
            h.classList.toggle('alt-handle', (isScaleHit && isAltDown) || isSkewHit);
            h.classList.toggle('skew-handle', engine.transformMode === 'skew');
        });
    }

    const prompt = _ensureGizmoPrompt(engine);
    if (prompt) {
        if (label) {
            const rect = engine.getContainerRect();
            const px = Math.max(8, Math.min(rect.width - 180, (clientX - rect.left) + 16));
            const py = Math.max(8, Math.min(rect.height - 28, (clientY - rect.top) + 18));
            prompt.textContent = label;
            prompt.style.left = `${px}px`;
            prompt.style.top = `${py}px`;
            prompt.dataset.accent = promptAccent;
            prompt.classList.remove('hidden');
        } else {
            prompt.classList.add('hidden');
        }
    }

    return hit;
}

export function drawLasso(engine, from, to) {
    if (!engine.lassoPath) {
        engine.lassoPath = [];
    }
    const rect = engine.getContainerRect ? engine.getContainerRect() : engine.container.getBoundingClientRect();
    const m = engine._getMousePos({
        clientX: to.x + rect.left,
        clientY: to.y + rect.top
    });
    engine.lassoPath.push({ x: m.wx, y: m.wy });
    if (engine._requestSelectionViz) engine._requestSelectionViz();
    else if (engine._drawSelectionViz) engine._drawSelectionViz();
    engine._status('LASSOING...');
}

export function createShapePolygon(shapeType, p0, p1, constrainSquare = false) {
    let x0 = p0.x;
    let y0 = p0.y;
    let x1 = p1.x;
    let y1 = p1.y;
    if (constrainSquare) {
        const dx = x1 - x0;
        const dy = y1 - y0;
        const size = Math.max(Math.abs(dx), Math.abs(dy));
        x1 = x0 + (dx >= 0 ? size : -size);
        y1 = y0 + (dy >= 0 ? size : -size);
    }
    const minX = Math.min(x0, x1);
    const maxX = Math.max(x0, x1);
    const minY = Math.min(y0, y1);
    const maxY = Math.max(y0, y1);

    if (shapeType === 'ellipse') {
        const cx = (minX + maxX) * 0.5;
        const cy = (minY + maxY) * 0.5;
        const rx = Math.max(1, (maxX - minX) * 0.5);
        const ry = Math.max(1, (maxY - minY) * 0.5);
        const pts = [];
        const segs = 48;
        for (let i = 0; i < segs; i++) {
            const a = (i / segs) * Math.PI * 2;
            pts.push({ x: cx + Math.cos(a) * rx, y: cy + Math.sin(a) * ry });
        }
        return pts;
    }

    if (shapeType === 'tri') {
        const cx = (minX + maxX) * 0.5;
        return [
            { x: cx, y: minY },
            { x: maxX, y: maxY },
            { x: minX, y: maxY }
        ];
    }

    return [
        { x: minX, y: minY },
        { x: maxX, y: minY },
        { x: maxX, y: maxY },
        { x: minX, y: maxY }
    ];
}

function _syncDeformPinPositions(engine) {
    const sel = engine && engine.floatingSelection;
    if (!sel || !sel.pins || !engine.selectionOverlay) return;
    const srcC = sel.originalCanvas || sel.canvas;
    const origW = sel.width || srcC.width;
    const origH = sel.height || srcC.height;
    const margin = sel.deformMargin || 0;
    const mirrorXSign = (sel.mirrorX ? -1 : 1) * (engine.isMirrored ? -1 : 1);
    const mirrorYSign = sel.mirrorY ? -1 : 1;

    const pinEls = engine.selectionOverlay.querySelectorAll('.brutal-pin');
    pinEls.forEach((pinEl, idx) => {
        const pin = sel.pins[idx];
        if (!pin) return;
        const uPct = ((pin.x - margin) / origW) * 100;
        const vPct = ((pin.y - margin) / origH) * 100;
        pinEl.style.left = `${mirrorXSign < 0 ? (100 - uPct) : uPct}%`;
        pinEl.style.top = `${mirrorYSign < 0 ? (100 - vPct) : vPct}%`;
    });
}

export function updateSelectionPreview(engine) {
    if (!engine.warpSelectionImage) {
        engine.warpSelectionImage = warpSelectionImage;
    }
    if (!engine.floatingSelection) {
        if (engine.selectionOverlay) engine.selectionOverlay.remove();
        engine.selectionOverlay = null;
        engine._hasDeformPinsDom = false;
        const staleHandles = document.getElementById('gizmo-handles-layer');
        if (staleHandles) staleHandles.remove();
        const staleSkewCage = document.getElementById('gizmo-skew-cage');
        if (staleSkewCage) staleSkewCage.remove();
        const staleToolbar = document.getElementById('selection-mode-toolbar');
        if (staleToolbar) staleToolbar.remove();
        clearGizmoHoverUI(engine);

        engine.chunks.forEach(chunk => {
            if (chunk.selectionCanvas) {
                chunk.selectionCanvas.remove();
                chunk.selectionCanvas = null;
                chunk.selectionCtx = null;
            }
        });
        if (engine.gpuRenderer && engine.gpuRenderer.supported) {
            engine.gpuRenderer.requestRender();
        }
        return;
    }

    const sel = engine.floatingSelection;
    const srcC = sel.originalCanvas || sel.canvas;
    const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
    const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
    const skewX = sel.skewX || 0;
    const skewY = sel.skewY || 0;

    const selW = sel.width || srcC.width;
    const selH = sel.height || srcC.height;
    const hasPersp = hasSelectionPerspective(sel);
    const qCorners = getSelectionQuadCornersNorm(sel);

    // Attach chunks overlapped by floating selection world bounds only in 2D DOM fallback mode
    const worldPivotX = sel.x + selW / 2;
    const worldPivotY = sel.y + selH / 2;
    if (!(engine.gpuRenderer && engine.gpuRenderer.supported)) {
        const wb = computeFloatingSelectionWorldBounds(sel);
        const startCX = engine.isStatic ? 0 : Math.floor(wb.minX / engine.chunkSize);
        const startCY = engine.isStatic ? 0 : Math.floor(wb.minY / engine.chunkSize);
        const endCX = engine.isStatic ? 0 : Math.floor(wb.maxX / engine.chunkSize);
        const endCY = engine.isStatic ? 0 : Math.floor(wb.maxY / engine.chunkSize);

        for (let cx = startCX; cx <= endCX; cx++) {
            for (let cy = startCY; cy <= endCY; cy++) {
                const chunk = engine._getChunk(cx, cy);
                if (chunk && !chunk.isAttached) {
                    engine.boardContainer.appendChild(chunk.element);
                    chunk.isAttached = true;
                    engine._updateChunkTransform(chunk);
                }
            }
        }
    }

    if (!engine.selectionOverlay) {
        engine.selectionOverlay = document.createElement('div');
        engine.selectionOverlay.className = 'absolute pointer-events-none selection-overlay-gpu';
        engine.selectionOverlay.style.boxSizing = 'border-box';
        engine.uiLayer.appendChild(engine.selectionOverlay);
    }

    const currentMode = engine.transformMode || 'move';
    const unified = isUnifiedTransformMode(currentMode);
    const showHandles = unified || currentMode === 'skew';

    if (currentMode === 'skew' || hasPersp) {
        engine.selectionOverlay.style.outline = 'none';
        engine.selectionOverlay.style.boxShadow = 'none';
    } else if (currentMode === 'deform') {
        engine.selectionOverlay.style.outline = '1px dashed rgba(255,255,255,0.45)';
        engine.selectionOverlay.style.boxShadow = '0 0 0 1px rgba(0,0,0,0.45)';
    } else {
        engine.selectionOverlay.style.outline = '1px dashed #ffffff';
        engine.selectionOverlay.style.boxShadow = '0 0 0 1px #000000, 0 0 0 2px #ffffff';
    }

    const boxW = Math.max(1, selW * scX * engine.zoom);
    const boxH = Math.max(1, selH * scY * engine.zoom);
    engine.selectionOverlay.style.width = `${boxW}px`;
    engine.selectionOverlay.style.height = `${boxH}px`;

    const s = engine._worldToScreen(worldPivotX, worldPivotY);

    const rot = sel.rotation || 0;
    const opacity = sel.opacity !== undefined ? sel.opacity : 1;
    const mirrorXSign = (sel.mirrorX ? -1 : 1) * (engine.isMirrored ? -1 : 1);
    const mirrorYSign = sel.mirrorY ? -1 : 1;
    const finalRot = engine.isMirrored ? (-rot + engine.rotation) : (rot + engine.rotation);

    // Compute exact CSS transform matching selectionGpu vertex pipeline
    const skewCssX = (sel.mirrorX ? -1 : 1) * (sel.mirrorY ? -1 : 1) * skewX;
    const skewCssY = (sel.mirrorX ? -1 : 1) * (sel.mirrorY ? -1 : 1) * skewY;
    const matrixPart = (Math.abs(skewCssX) > 1e-5 || Math.abs(skewCssY) > 1e-5)
        ? ` matrix(1, ${skewCssY}, ${skewCssX}, 1, 0, 0)`
        : '';

    engine.selectionOverlay.style.left = '0px';
    engine.selectionOverlay.style.top = '0px';
    engine.selectionOverlay.style.transformOrigin = 'center center';
    if (engine.isMirrored) {
        engine.selectionOverlay.style.transform =
            `translate3d(${s.x}px, ${s.y}px, 0px) translate3d(-50%, -50%, 0px) rotate(${engine.rotation || 0}rad) scaleX(-1) rotate(${rot}rad)${matrixPart}`;
    } else {
        engine.selectionOverlay.style.transform =
            `translate3d(${s.x}px, ${s.y}px, 0px) translate3d(-50%, -50%, 0px) rotate(${finalRot}rad)${matrixPart}`;
    }
    engine.selectionOverlay.style.opacity = '1';

    // Map local unscaled box coordinates cleanly into un-sheared screen space
    const selMirrorX = sel.mirrorX ? -1 : 1;
    const selMirrorY = sel.mirrorY ? -1 : 1;
    const cosRot = Math.cos(rot);
    const sinRot = Math.sin(rot);
    const hwLocal = selW * 0.5;
    const hhLocal = selH * 0.5;
    const localToScreen = (lx0, ly0) => {
        const sx0 = lx0 * scX * selMirrorX;
        const sy0 = ly0 * scY * selMirrorY;
        const kx = sx0 + skewX * sy0;
        const ky = sy0 + skewY * sx0;
        const wx0 = worldPivotX + kx * cosRot - ky * sinRot;
        const wy0 = worldPivotY + kx * sinRot + ky * cosRot;
        return engine._worldToScreen(wx0, wy0);
    };

    const pTL = localToScreen(qCorners[0].x * hwLocal, qCorners[0].y * hhLocal);
    const pTR = localToScreen(qCorners[1].x * hwLocal, qCorners[1].y * hhLocal);
    const pBR = localToScreen(qCorners[2].x * hwLocal, qCorners[2].y * hhLocal);
    const pBL = localToScreen(qCorners[3].x * hwLocal, qCorners[3].y * hhLocal);

    // Connected SVG wireframe quad for Skew mode or whenever perspective corner distortion is active
    let skewCage = document.getElementById('gizmo-skew-cage');
    if (currentMode === 'skew' || hasPersp) {
        if (!skewCage) {
            skewCage = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
            skewCage.id = 'gizmo-skew-cage';
            skewCage.setAttribute('class', 'gizmo-skew-cage');

            const ns = 'http://www.w3.org/2000/svg';
            const polyBg = document.createElementNS(ns, 'polygon');
            polyBg.setAttribute('class', 'gizmo-skew-rotate-bg');
            const polyFg = document.createElementNS(ns, 'polygon');
            polyFg.setAttribute('class', 'gizmo-skew-rotate-fg');
            skewCage.appendChild(polyBg);
            skewCage.appendChild(polyFg);

            const lines = [];
            for (let i = 0; i < 4; i++) {
                const lineBg = document.createElementNS(ns, 'line');
                lineBg.setAttribute('stroke', '#000000');
                lineBg.setAttribute('stroke-width', '3');
                lineBg.setAttribute('stroke-linecap', 'square');
                const lineFg = document.createElementNS(ns, 'line');
                lineFg.setAttribute('stroke', '#ffffff');
                lineFg.setAttribute('stroke-width', '1.5');
                lineFg.setAttribute('stroke-dasharray', '5 3');
                lineFg.setAttribute('stroke-linecap', 'square');
                skewCage.appendChild(lineBg);
                skewCage.appendChild(lineFg);
                lines.push([lineBg, lineFg]);
            }
            skewCage._els = { polyBg, polyFg, lines };
            engine.uiLayer.appendChild(skewCage);
        }
        const els = skewCage._els;
        const quadPtsStr = `${pTL.x.toFixed(1)},${pTL.y.toFixed(1)} ${pTR.x.toFixed(1)},${pTR.y.toFixed(1)} ${pBR.x.toFixed(1)},${pBR.y.toFixed(1)} ${pBL.x.toFixed(1)},${pBL.y.toFixed(1)}`;
        if (els) {
            els.polyBg.setAttribute('points', quadPtsStr);
            els.polyFg.setAttribute('points', quadPtsStr);
            const edges = [
                [pTL, pTR],
                [pTR, pBR],
                [pBR, pBL],
                [pBL, pTL]
            ];
            for (let i = 0; i < 4; i++) {
                const ax = edges[i][0].x.toFixed(1);
                const ay = edges[i][0].y.toFixed(1);
                const bx = edges[i][1].x.toFixed(1);
                const by = edges[i][1].y.toFixed(1);
                const pair = els.lines[i];
                for (let k = 0; k < 2; k++) {
                    pair[k].setAttribute('x1', ax);
                    pair[k].setAttribute('y1', ay);
                    pair[k].setAttribute('x2', bx);
                    pair[k].setAttribute('y2', by);
                }
            }
        }
        if (skewCage._lastDisplay !== 'block') {
            skewCage.style.display = 'block';
            skewCage._lastDisplay = 'block';
        }
    } else if (skewCage && skewCage._lastDisplay !== 'none') {
        skewCage.classList.remove('gizmo-rotate-hover');
        skewCage.style.display = 'none';
        skewCage._lastDisplay = 'none';
    }

    // Mount un-sheared handle layer directly inside uiLayer in screen space
    let gizmoLayer = document.getElementById('gizmo-handles-layer');
    if (gizmoLayer && gizmoLayer.parentElement !== engine.uiLayer) {
        engine.uiLayer.appendChild(gizmoLayer);
    }
    if (showHandles) {
        if (!gizmoLayer) {
            gizmoLayer = document.createElement('div');
            gizmoLayer.id = 'gizmo-handles-layer';
            gizmoLayer.className = 'gizmo-handles-layer';

            const pivot = document.createElement('div');
            pivot.className = 'gizmo-pivot';
            gizmoLayer.appendChild(pivot);
            gizmoLayer._pivotEl = pivot;
            gizmoLayer._handleEls = [];

            const handleSpecs = [
                { id: 'tl', kind: 'corner', hx: -1, hy: -1 },
                { id: 'tr', kind: 'corner', hx: 1, hy: -1 },
                { id: 'bl', kind: 'corner', hx: -1, hy: 1 },
                { id: 'br', kind: 'corner', hx: 1, hy: 1 },
                { id: 't', kind: 'edge-h', hx: 0, hy: -1 },
                { id: 'b', kind: 'edge-h', hx: 0, hy: 1 },
                { id: 'l', kind: 'edge-v', hx: -1, hy: 0 },
                { id: 'r', kind: 'edge-v', hx: 1, hy: 0 }
            ];
            handleSpecs.forEach(spec => {
                const h = document.createElement('div');
                h.className = `gizmo-handle gizmo-handle-${spec.kind}`;
                h.dataset.handle = spec.id;
                h.dataset.hx = String(spec.hx);
                h.dataset.hy = String(spec.hy);
                gizmoLayer.appendChild(h);
                gizmoLayer._handleEls.push(h);
            });
            engine.uiLayer.appendChild(gizmoLayer);
        }

        if (gizmoLayer._lastDisplay !== 'block') {
            gizmoLayer.style.display = 'block';
            gizmoLayer._lastDisplay = 'block';
        }
        const pivotEl = gizmoLayer._pivotEl || gizmoLayer.querySelector('.gizmo-pivot');
        if (pivotEl) {
            pivotEl.style.left = `${s.x}px`;
            pivotEl.style.top = `${s.y}px`;
        }

        const topDeg = (Math.atan2(pTR.y - pTL.y, pTR.x - pTL.x) * 180) / Math.PI;
        const botDeg = (Math.atan2(pBR.y - pBL.y, pBR.x - pBL.x) * 180) / Math.PI;
        const leftDeg = (Math.atan2(pBL.y - pTL.y, pBL.x - pTL.x) * 180) / Math.PI;
        const rightDeg = (Math.atan2(pBR.y - pTR.y, pBR.x - pTR.x) * 180) / Math.PI;
        const showTopEdge = Math.hypot(pTR.x - pTL.x, pTR.y - pTL.y) >= 26;
        const showBotEdge = Math.hypot(pBR.x - pBL.x, pBR.y - pBL.y) >= 26;
        const showLeftEdge = Math.hypot(pBL.x - pTL.x, pBL.y - pTL.y) >= 26;
        const showRightEdge = Math.hypot(pBR.x - pTR.x, pBR.y - pTR.y) >= 26;

        const handlePosMap = {
            tl: pTL,
            tr: pTR,
            br: pBR,
            bl: pBL,
            t: { x: (pTL.x + pTR.x) * 0.5, y: (pTL.y + pTR.y) * 0.5 },
            b: { x: (pBL.x + pBR.x) * 0.5, y: (pBL.y + pBR.y) * 0.5 },
            l: { x: (pTL.x + pBL.x) * 0.5, y: (pTL.y + pBL.y) * 0.5 },
            r: { x: (pTR.x + pBR.x) * 0.5, y: (pTR.y + pBR.y) * 0.5 }
        };

        const isSkewMode = currentMode === 'skew';
        const skewClassChanged = gizmoLayer._lastSkewClass !== isSkewMode;
        gizmoLayer._lastSkewClass = isSkewMode;
        const handleEls = gizmoLayer._handleEls || Array.from(gizmoLayer.querySelectorAll('.gizmo-handle'));

        for (let idx = 0; idx < handleEls.length; idx++) {
            const h = handleEls[idx];
            const id = h.dataset.handle;
            const pt = handlePosMap[id] || pTL;
            h.style.left = `${pt.x}px`;
            h.style.top = `${pt.y}px`;

            let rotDeg = 0;
            if (id === 't') {
                rotDeg = topDeg;
            } else if (id === 'b') {
                rotDeg = botDeg;
            } else if (id === 'l') {
                rotDeg = leftDeg - 90;
            } else if (id === 'r') {
                rotDeg = rightDeg - 90;
            } else {
                rotDeg = (Math.atan2(pt.y - s.y, pt.x - s.x) * 180) / Math.PI + 45;
            }
            h.style.setProperty('--gizmo-rot', `${rotDeg.toFixed(2)}deg`);
            if (skewClassChanged) {
                h.classList.toggle('skew-handle', isSkewMode);
            }

            let nextDisp = 'block';
            if (id === 't') nextDisp = showTopEdge ? 'block' : 'none';
            else if (id === 'b') nextDisp = showBotEdge ? 'block' : 'none';
            else if (id === 'l') nextDisp = showLeftEdge ? 'block' : 'none';
            else if (id === 'r') nextDisp = showRightEdge ? 'block' : 'none';

            if (h._lastDisplay !== nextDisp) {
                h.style.display = nextDisp;
                h._lastDisplay = nextDisp;
            }
        }
    } else if (gizmoLayer && gizmoLayer._lastDisplay !== 'none') {
        gizmoLayer.style.display = 'none';
        gizmoLayer._lastDisplay = 'none';
    }

    // Puppet pin drawing and locked interaction
    if (currentMode === 'deform') {
        const origW = sel.width || srcC.width;
        const origH = sel.height || srcC.height;
        const margin = sel.deformMargin || 0;

        if (!sel.pins) {
            sel.pins = [
                { id: '1', ox: margin, oy: margin, x: margin, y: margin, type: 'corner' },
                { id: '2', ox: margin + origW, oy: margin, x: margin + origW, y: margin, type: 'corner' },
                { id: '3', ox: margin, oy: margin + origH, x: margin, y: margin + origH, type: 'corner' },
                { id: '4', ox: margin + origW, oy: margin + origH, x: margin + origW, y: margin + origH, type: 'corner' },
                { id: '5', ox: margin + origW / 2, oy: margin + origH / 2, x: margin + origW / 2, y: margin + origH / 2, type: 'center' }
            ];
        }

        if (!engine._hasDeformPinsDom) {
            engine.selectionOverlay.style.pointerEvents = 'auto';
            engine._hasDeformPinsDom = true;
        }

        // Rebuild pin DOM nodes only when not actively dragging a pin (prevents dropping active pointer drag)
        if (!engine.isDraggingPin) {
            const existingPins = engine.selectionOverlay.querySelectorAll('.brutal-pin');
            existingPins.forEach(p => p.remove());

            sel.pins.forEach(pin => {
                const pinEl = document.createElement('div');
                pinEl.className = 'absolute brutal-pin';
                pinEl.style.width = '12px';
                pinEl.style.height = '12px';
                pinEl.style.borderRadius = '50%';
                pinEl.style.border = '2px solid black';

                if (pin.type === 'corner') {
                    pinEl.style.backgroundColor = '#00ffff';
                } else if (pin.type === 'center') {
                    pinEl.style.backgroundColor = '#ff00ff';
                } else {
                    pinEl.style.backgroundColor = '#00ff00';
                }

                const uPct = ((pin.x - margin) / origW) * 100;
                const vPct = ((pin.y - margin) / origH) * 100;
                pinEl.style.transform = 'translate(-50%, -50%)';
                pinEl.style.left = `${mirrorXSign < 0 ? (100 - uPct) : uPct}%`;
                pinEl.style.top = `${mirrorYSign < 0 ? (100 - vPct) : vPct}%`;
                pinEl.style.cursor = 'move';
                pinEl.style.pointerEvents = 'auto';
                pinEl.style.zIndex = '120';

                pinEl.onpointerdown = (pe) => {
                    // Never hijack panning, zooming, right-click, or multi-touch pinch gestures
                    if (_isPanZoomOrSecondaryPointer(engine, pe)) {
                        return;
                    }
                    pe.stopPropagation();
                    pe.preventDefault();
                    engine.isDraggingPin = pin;
                    engine.pinDragStartMouse = { x: pe.clientX, y: pe.clientY };
                    engine.pinDragStartPos = { x: pin.x, y: pin.y };

                    const stateBefore = engine.captureFloatingSelectionState ? engine.captureFloatingSelectionState() : null;
                    let moved = false;
                    let latestClientX = pe.clientX;
                    let latestClientY = pe.clientY;

                    const applyPinCoords = (cx, cy) => {
                        const dx = cx - engine.pinDragStartMouse.x;
                        const dy = cy - engine.pinDragStartMouse.y;
                        if (Math.abs(dx) > 0.5 || Math.abs(dy) > 0.5) {
                            moved = true;
                        }

                        const sX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
                        const sY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
                        const curRot = engine.isMirrored
                            ? (-(sel.rotation || 0) + (engine.rotation || 0))
                            : ((sel.rotation || 0) + (engine.rotation || 0));
                        const cosRot = Math.cos(-curRot);
                        const sinRot = Math.sin(-curRot);

                        let localDx = dx * cosRot - dy * sinRot;
                        let localDy = dx * sinRot + dy * cosRot;

                        // Undo screen skew if any
                        const kx = sel.skewX || 0;
                        const ky = sel.skewY || 0;
                        if (Math.abs(kx) > 1e-5 || Math.abs(ky) > 1e-5) {
                            let det = 1 - kx * ky;
                            if (Math.abs(det) < 1e-4) det = det < 0 ? -1e-4 : 1e-4;
                            const ux = (localDx - kx * localDy) / det;
                            const uy = (localDy - ky * localDx) / det;
                            localDx = ux;
                            localDy = uy;
                        }

                        localDx /= (sX * engine.zoom);
                        localDy /= (sY * engine.zoom);

                        if (sel.mirrorX) localDx *= -1;
                        if (sel.mirrorY) localDy *= -1;
                        if (engine.isMirrored) localDx *= -1;

                        pin.x = engine.pinDragStartPos.x + localDx;
                        pin.y = engine.pinDragStartPos.y + localDy;
                    };

                    const commitPinFrame = () => {
                        applyPinCoords(latestClientX, latestClientY);
                        _syncDeformPinPositions(engine);
                        if (engine.gpuRenderer && engine.gpuRenderer.supported) {
                            if (!engine.gpuRenderer.isGpuBackpressured(4)) {
                                engine.gpuRenderer.render();
                            } else {
                                engine.gpuRenderer.requestRender();
                            }
                            if (engine._drawSelectionViz) engine._drawSelectionViz();
                        } else {
                            warpSelectionImage(engine);
                            engine._updateSelectionPreview();
                            if (engine._drawSelectionViz) engine._drawSelectionViz();
                        }
                    };

                    const onPointerMove = (moveEv) => {
                        if (engine.isDraggingPin !== pin) return;
                        if (engine.isPanning || engine.isZooming || engine.isGesture) {
                            onPointerUp();
                            return;
                        }
                        latestClientX = moveEv.clientX;
                        latestClientY = moveEv.clientY;
                        if (!engine._pinDragRafId) {
                            engine._pinDragRafId = requestAnimationFrame(() => {
                                engine._pinDragRafId = 0;
                                if (engine.isDraggingPin !== pin) return;
                                commitPinFrame();
                            });
                        }
                    };

                    const onPointerUp = () => {
                        if (engine._pinDragRafId) {
                            cancelAnimationFrame(engine._pinDragRafId);
                            engine._pinDragRafId = 0;
                        }
                        commitPinFrame();
                        engine.isDraggingPin = null;
                        document.removeEventListener('pointermove', onPointerMove);
                        document.removeEventListener('pointerup', onPointerUp);
                        document.removeEventListener('pointercancel', onPointerUp);

                        if (moved && stateBefore) {
                            const stateAfter = engine.captureFloatingSelectionState ? engine.captureFloatingSelectionState() : null;
                            if (stateAfter) {
                                if (!engine.transformHistory) engine.transformHistory = [];
                                engine.transformHistory.push({
                                    before: stateBefore,
                                    after: stateAfter
                                });
                                engine.transformRedoHistory = [];
                            }
                        }
                        if (engine.refresh) engine.refresh();
                    };

                    document.addEventListener('pointermove', onPointerMove);
                    document.addEventListener('pointerup', onPointerUp);
                    document.addEventListener('pointercancel', onPointerUp);
                };

                if (pin.type !== 'corner' && pin.type !== 'center') {
                    pinEl.ondblclick = (e) => {
                        e.stopPropagation();
                        e.preventDefault();

                        const stateBefore = engine.captureFloatingSelectionState ? engine.captureFloatingSelectionState() : null;
                        sel.pins = sel.pins.filter(p => p !== pin);
                        if (!engine.gpuRenderer?.supported) {
                            warpSelectionImage(engine);
                        }
                        engine._updateSelectionPreview();
                        if (engine.refresh) engine.refresh();

                        const stateAfter = engine.captureFloatingSelectionState ? engine.captureFloatingSelectionState() : null;
                        if (stateBefore && stateAfter) {
                            if (!engine.transformHistory) engine.transformHistory = [];
                            engine.transformHistory.push({ before: stateBefore, after: stateAfter });
                            engine.transformRedoHistory = [];
                        }
                    };
                }

                engine.selectionOverlay.appendChild(pinEl);
            });
        } else {
            _syncDeformPinPositions(engine);
        }

        // Add custom pin ONLY on unmodified left click while NOT panning/zooming/gesturing
        engine.selectionOverlay.onpointerdown = (pe) => {
            if (_isPanZoomOrSecondaryPointer(engine, pe)) {
                return;
            }
            const sX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
            const sY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
            const kx = sel.skewX || 0;
            const ky = sel.skewY || 0;

            const m = engine._getMousePos(pe);
            const cx = sel.x + origW / 2;
            const cy = sel.y + origH / 2;
            const dx = m.wx - cx;
            const dy = m.wy - cy;

            const curRot = sel.rotation || 0;
            const rotX = dx * Math.cos(-curRot) - dy * Math.sin(-curRot);
            const rotY = dx * Math.sin(-curRot) + dy * Math.cos(-curRot);

            let det = 1 - kx * ky;
            if (Math.abs(det) < 1e-4) det = det < 0 ? -1e-4 : 1e-4;
            const unskewX = (rotX - kx * rotY) / det;
            const unskewY = (rotY - ky * rotX) / det;

            const mX = sel.mirrorX ? -1 : 1;
            const mY = sel.mirrorY ? -1 : 1;

            const localX = (unskewX / (sX * mX)) + origW / 2 + margin;
            const localY = (unskewY / (sY * mY)) + origH / 2 + margin;
            const boundW = origW + 2 * margin;
            const boundH = origH + 2 * margin;

            if (localX >= 0 && localX <= boundW && localY >= 0 && localY <= boundH) {
                const hitRadiusWorld = Math.max(8, 16 / (engine.zoom || 1));
                const clickedNearPin = sel.pins.some(p => Math.hypot(p.x - localX, p.y - localY) < hitRadiusWorld);

                if (!clickedNearPin) {
                    const stateBefore = engine.captureFloatingSelectionState ? engine.captureFloatingSelectionState() : null;
                    const newPin = {
                        id: Math.random().toString(),
                        ox: localX,
                        oy: localY,
                        x: localX,
                        y: localY,
                        type: 'custom'
                    };
                    sel.pins.push(newPin);
                    if (!engine.gpuRenderer?.supported) {
                        warpSelectionImage(engine);
                    }
                    engine._updateSelectionPreview();
                    if (engine.refresh) engine.refresh();

                    const stateAfter = engine.captureFloatingSelectionState ? engine.captureFloatingSelectionState() : null;
                    if (stateBefore && stateAfter) {
                        if (!engine.transformHistory) engine.transformHistory = [];
                        engine.transformHistory.push({ before: stateBefore, after: stateAfter });
                        engine.transformRedoHistory = [];
                    }
                }
            }
        };
    } else if (engine._hasDeformPinsDom) {
        const existingPins = engine.selectionOverlay.querySelectorAll('.brutal-pin');
        existingPins.forEach(p => p.remove());
        if (engine.selectionOverlay) {
            engine.selectionOverlay.style.pointerEvents = 'none';
            engine.selectionOverlay.onpointerdown = null;
        }
        engine._hasDeformPinsDom = false;
    }

    if (engine.gpuRenderer && engine.gpuRenderer.supported) {
        if ((engine._inActiveMoveRaf || engine._immediateSelectionRender) && !engine.gpuRenderer.isGpuBackpressured(4)) {
            engine.gpuRenderer.render();
        } else {
            engine.gpuRenderer.requestRender();
        }
    } else {
        const hasBaseOps = Array.isArray(sel.baseOps) && sel.baseOps.length > 0;
        engine.chunks.forEach(chunk => {
            if (!chunk.isAttached) {
                if (chunk.selectionCanvas) {
                    chunk.selectionCanvas.remove();
                    chunk.selectionCanvas = null;
                    chunk.selectionCtx = null;
                }
                return;
            }

            const scale = engine.isStatic ? engine.dpiScale : 1;
            if (!chunk.selectionCanvas) {
                const sCanv = document.createElement('canvas');
                sCanv.width = chunk.width * scale;
                sCanv.height = chunk.height * scale;
                sCanv.className = 'absolute inset-0';
                sCanv.style.imageRendering = 'auto';
                sCanv.style.backfaceVisibility = 'hidden';
                sCanv.style.webkitBackfaceVisibility = 'hidden';
                sCanv.style.transform = 'translate3d(0, 0, 0)';
                sCanv.style.willChange = 'transform';

                const sCtx = sCanv.getContext('2d', { alpha: true });
                if (scale !== 1) sCtx.scale(scale, scale);
                chunk.selectionCanvas = sCanv;
                chunk.selectionCtx = sCtx;
            }

            const nextCanvas = chunk.canvases[engine.activeLayer + 1];
            if (nextCanvas) {
                if (chunk.selectionCanvas.nextSibling !== nextCanvas) {
                    chunk.element.insertBefore(chunk.selectionCanvas, nextCanvas);
                }
            } else if (chunk.element.lastChild !== chunk.selectionCanvas) {
                chunk.element.appendChild(chunk.selectionCanvas);
            }

            const sCtx = chunk.selectionCtx;
            sCtx.clearRect(0, 0, chunk.width, chunk.height);

            const cxWorld = engine.isStatic ? -engine.staticWidth / 2 : chunk.cx * engine.chunkSize;
            const cyWorld = engine.isStatic ? -engine.staticHeight / 2 : chunk.cy * engine.chunkSize;

            sCtx.save();
            sCtx.imageSmoothingEnabled = true;
            sCtx.imageSmoothingQuality = 'high';
            sCtx.globalAlpha = opacity;
            sCtx.translate(-cxWorld, -cyWorld);
            if (hasBaseOps) {
                _drawCanvasSelectionMesh(sCtx, sel.originalCanvas || sel.canvas, sel, 20);
            } else if (hasPersp) {
                _drawCanvasQuadPerspective(sCtx, sel.canvas, sel, worldPivotX, worldPivotY);
            } else {
                sCtx.translate(worldPivotX, worldPivotY);
                if (sel.rotation) sCtx.rotate(sel.rotation);
                if (skewX || skewY) sCtx.transform(1, skewY, skewX, 1, 0, 0);
                const mX = sel.mirrorX ? -1 : 1;
                const mY = sel.mirrorY ? -1 : 1;
                sCtx.scale(scX * mX, scY * mY);
                sCtx.drawImage(sel.canvas, -sel.canvas.width / 2, -sel.canvas.height / 2);
            }
            sCtx.restore();
        });
    }

    // Create/update the screen-aligned floating mode toolbar below the selection's bounding box
    let toolbar = document.getElementById('selection-mode-toolbar');
    const toolbarBtns = [
        { id: 'move', label: 'TRANSFORM' },
        { id: 'skew', label: 'SKEW' },
        { id: 'opacity', label: 'OPACITY' },
        { id: 'deform', label: 'DEFORM' }
    ];

    if (!toolbar && engine.uiLayer) {
        toolbar = document.createElement('div');
        toolbar.id = 'selection-mode-toolbar';
        toolbar.className = 'absolute pointer-events-auto';
        toolbar.style.display = 'flex';
        toolbar.style.gap = '3px';
        toolbar.style.padding = '3px';
        toolbar.style.backgroundColor = '#ebebeb';
        toolbar.style.border = '2px solid black';
        toolbar.style.boxShadow = 'none';
        toolbar.style.zIndex = '115';

        const modesContainer = document.createElement('div');
        modesContainer.id = 'selection-modes-container';
        modesContainer.style.display = 'flex';
        modesContainer.style.gap = '3px';

        const makeToolbarBtn = (text) => {
            const b = document.createElement('button');
            b.className = 'brutal-btn';
            b.textContent = text;
            b.style.fontSize = '9px';
            b.style.fontFamily = 'monospace';
            b.style.fontWeight = '900';
            b.style.padding = '2px 6px';
            b.style.height = '20px';
            b.style.cursor = 'pointer';
            b.style.color = '#000000';
            b.style.border = '1px solid black';
            b.style.boxShadow = '1px 1px 0px 0px black';
            b.style.backgroundColor = '#ffffff';
            return b;
        };

        toolbar._modeBtns = [];
        toolbarBtns.forEach(item => {
            const btn = makeToolbarBtn(item.label);
            btn.dataset.mode = item.id;
            btn.onclick = (e) => {
                e.stopPropagation();
                e.preventDefault();
                switchTransformMode(engine, item.id);
            };
            modesContainer.appendChild(btn);
            toolbar._modeBtns.push(btn);
        });

        const mirrorBtn = makeToolbarBtn('MIRROR');
        mirrorBtn.onclick = (e) => {
            e.stopPropagation();
            e.preventDefault();
            engine.toggleFloatingSelectionMirrorX();
        };
        modesContainer.appendChild(mirrorBtn);

        const stencilBtn = makeToolbarBtn('STENCIL');
        stencilBtn.title = 'Save active transform to Stencil Library';
        stencilBtn.onclick = (e) => {
            e.stopPropagation();
            e.preventDefault();
            engine.stencilManager?.saveFromActiveTransform?.();
        };
        modesContainer.appendChild(stencilBtn);

        const applyBtn = makeToolbarBtn('APPLY');
        applyBtn.onclick = (e) => {
            e.stopPropagation();
            e.preventDefault();
            engine._applySelection();
        };
        modesContainer.appendChild(applyBtn);

        toolbar.appendChild(modesContainer);
        engine.uiLayer.appendChild(toolbar);
        toolbar._cachedW = toolbar.offsetWidth || 380;
        toolbar._cachedH = toolbar.offsetHeight || 28;
    }

    if (toolbar) {
        const activeModeKey = unified ? 'move' : currentMode;
        if (toolbar._lastActiveModeKey !== activeModeKey) {
            toolbar._lastActiveModeKey = activeModeKey;
            const modeBtns = toolbar._modeBtns || Array.from(toolbar.querySelectorAll('button[data-mode]'));
            for (let i = 0; i < modeBtns.length; i++) {
                const b = modeBtns[i];
                b.style.backgroundColor = (b.dataset.mode === activeModeKey) ? '#ffff00' : '#ffffff';
            }
        }

        // Compute lowest screen Y of the 4 distorted+skewed+rotated corners so toolbar stays cleanly underneath
        const maxScreenY = Math.max(s.y, pTL.y, pTR.y, pBR.y, pBL.y);

        const containerRect = engine.getContainerRect();
        const tbWidth = toolbar._cachedW || (toolbar._cachedW = toolbar.offsetWidth || 320);
        const tbHeight = toolbar._cachedH || (toolbar._cachedH = toolbar.offsetHeight || 28);
        const marginPx = 8;

        const targetX = Math.max(
            tbWidth * 0.5 + marginPx,
            Math.min((containerRect.width || 800) - tbWidth * 0.5 - marginPx, s.x)
        );
        const targetY = Math.max(
            marginPx,
            Math.min((containerRect.height || 600) - tbHeight - marginPx, maxScreenY + 14)
        );

        toolbar.style.left = `${targetX}px`;
        toolbar.style.top = `${targetY}px`;
        if (toolbar._lastTransform !== 'translateX(-50%)') {
            toolbar.style.bottom = 'auto';
            toolbar.style.transform = 'translateX(-50%)';
            toolbar._lastTransform = 'translateX(-50%)';
        }
    }

    const comboScale = Math.abs(scX - scY) < 0.005 ? `${Math.round(scX * 100)}%` : `X:${Math.round(scX * 100)}% Y:${Math.round(scY * 100)}%`;
    engine._status(`TRANSFORM: ${comboScale} | ${Math.round(rot * 180 / Math.PI)}° | OPACITY: ${Math.round(opacity * 100)}%`);
}

export function normalizeSelectionPath(path) {
    if (!path) return null;
    if (!Array.isArray(path)) {
        if (Array.isArray(path.subpaths)) {
            return normalizeSelectionPath(path.subpaths);
        }
        return null;
    }
    if (path.length === 0) return [];
    if (path[0] && (Array.isArray(path[0].points) || path[0].kind === 'mask')) {
        return path;
    }
    return [{ points: path, type: 'add' }];
}

export function drawSelectionMask(maskCtx, activeSelectionPath, lx, ly, worldViewW = null, worldViewH = null) {
    if (!activeSelectionPath) return;
    const norm = normalizeSelectionPath(activeSelectionPath);
    const hasView = worldViewW !== null && worldViewH !== null;
    const vx0 = lx;
    const vy0 = ly;
    const vx1 = hasView ? lx + worldViewW : Infinity;
    const vy1 = hasView ? ly + worldViewH : Infinity;

    for (let s = 0; s < norm.length; s++) {
        const sub = norm[s];
        if (!sub) continue;
        const sb = hasView ? _getSubpathBounds(sub) : null;
        if (sb && (sb.maxX <= vx0 || sb.minX >= vx1 || sb.maxY <= vy0 || sb.minY >= vy1)) {
            continue;
        }
        if (sub.kind === 'mask' && sub.canvas) {
            maskCtx.save();
            maskCtx.globalCompositeOperation = sub.type === 'subtract' ? 'destination-out' : 'source-over';
            const mw = sub.width || sub.canvas.width;
            const mh = sub.height || sub.canvas.height;
            if (hasView && mw > 0 && mh > 0 && sub.canvas.width > 0 && sub.canvas.height > 0) {
                const ox0 = Math.max(vx0, sub.x);
                const oy0 = Math.max(vy0, sub.y);
                const ox1 = Math.min(vx1, sub.x + mw);
                const oy1 = Math.min(vy1, sub.y + mh);
                const ow = ox1 - ox0;
                const oh = oy1 - oy0;
                if (ow > 0 && oh > 0) {
                    const scaleX = sub.canvas.width / mw;
                    const scaleY = sub.canvas.height / mh;
                    const sx = (ox0 - sub.x) * scaleX;
                    const sy = (oy0 - sub.y) * scaleY;
                    const sw = ow * scaleX;
                    const sh = oh * scaleY;
                    maskCtx.drawImage(sub.canvas, sx, sy, sw, sh, ox0 - lx, oy0 - ly, ow, oh);
                }
            } else {
                maskCtx.drawImage(sub.canvas, sub.x - lx, sub.y - ly, mw, mh);
            }
            maskCtx.restore();
            continue;
        }
        if (!sub.points || sub.points.length < 3) continue;
        maskCtx.save();
        maskCtx.globalCompositeOperation = sub.type === 'subtract' ? 'destination-out' : 'source-over';
        maskCtx.beginPath();
        const pts = sub.points;
        for (let i = 0; i < pts.length; i++) {
            const p = pts[i];
            if (i === 0) maskCtx.moveTo(p.x - lx, p.y - ly);
            else maskCtx.lineTo(p.x - lx, p.y - ly);
        }
        maskCtx.closePath();
        maskCtx.fillStyle = '#ffffff';
        maskCtx.fill();
        maskCtx.restore();
    }
}

export function commitSelectionPolygon(engine, points, e = null) {
    if (!points || points.length < 3) {
        engine.refresh();
        return;
    }
    const strokeMode = engine.lassoStrokeMode;
    const isShiftHeld = engine._isActionKeyHeld ? engine._isActionKeyHeld('lasso_add_hold', e) : Boolean(engine.keys['shift'] || (e && e.shiftKey));
    const isAltHeld = engine._isActionKeyHeld ? engine._isActionKeyHeld('lasso_sub_hold', e) : Boolean(engine.keys['alt'] || (e && e.altKey));
    const isAdditive = strokeMode === 'add' || (strokeMode === undefined && isShiftHeld);
    const isSubtractive = strokeMode === 'subtract' || (strokeMode === undefined && isAltHeld);

    const prevPath = engine._selectionBeforeStroke !== undefined
        ? cloneSelectionPath(engine._selectionBeforeStroke)
        : cloneSelectionPath(engine.activeSelectionPath);

    let newPathList = prevPath ? cloneSelectionPath(prevPath) : [];
    const clonedPts = points.map(p => ({ x: p.x, y: p.y }));

    if (isAdditive) {
        newPathList.push({ points: clonedPts, type: 'add' });
    } else if (isSubtractive) {
        newPathList.push({ points: clonedPts, type: 'subtract' });
    } else {
        newPathList = [{ points: clonedPts, type: 'add' }];
    }

    engine.gpuRenderer?.commitQueue?.flush?.(engine);
    engine.gpuRenderer?.sumiSolver?.onSelectionWillChange?.(engine);
    engine.activeSelectionPath = newPathList;
    bumpSelectionVersion(engine);
    engine._pushHistory({ type: 'selection', path: prevPath });
    engine.refresh();
}

export function processLassoSelection(engine, e = null) {
    if (!engine.lassoPath || engine.lassoPath.length < 3) {
        engine.lassoPath = null;
        engine.refresh();
        return;
    }
    const pts = engine.lassoPath;
    engine.lassoPath = null;
    commitSelectionPolygon(engine, pts, e);
}

function _commitSelectionMask(engine, maskSub, e = null) {
    if (!maskSub || !maskSub.canvas) {
        engine.refresh();
        return false;
    }
    const strokeMode = engine.lassoStrokeMode;
    const isShiftHeld = engine._isActionKeyHeld ? engine._isActionKeyHeld('lasso_add_hold', e) : Boolean(engine.keys['shift'] || (e && e.shiftKey));
    const isAltHeld = engine._isActionKeyHeld ? engine._isActionKeyHeld('lasso_sub_hold', e) : Boolean(engine.keys['alt'] || (e && e.altKey));
    const isAdditive = strokeMode === 'add' || (strokeMode === undefined && isShiftHeld);
    const isSubtractive = strokeMode === 'subtract' || (strokeMode === undefined && isAltHeld);

    const prevPath = engine._selectionBeforeStroke !== undefined
        ? cloneSelectionPath(engine._selectionBeforeStroke)
        : cloneSelectionPath(engine.activeSelectionPath);

    let newPathList = prevPath ? cloneSelectionPath(prevPath) : [];
    const entry = {
        kind: 'mask',
        x: maskSub.x,
        y: maskSub.y,
        width: maskSub.width,
        height: maskSub.height,
        canvas: maskSub.canvas,
        type: isSubtractive ? 'subtract' : 'add'
    };

    if (isAdditive || isSubtractive) {
        newPathList.push(entry);
    } else {
        newPathList = [entry];
    }

    engine.gpuRenderer?.commitQueue?.flush?.(engine);
    engine.gpuRenderer?.sumiSolver?.onSelectionWillChange?.(engine);
    engine.activeSelectionPath = newPathList;
    bumpSelectionVersion(engine);
    engine._pushHistory({ type: 'selection', path: prevPath });
    engine.refresh();
    return true;
}

function _computeFiniteSamplingBox(engine, wx, wy) {
    const rect = engine.getContainerRect();
    const maxR = Math.max(256, Math.min(3072, selectionSettings.maxRadius || 1200));

    let minX, minY, maxX, maxY;
    if (selectionSettings.boundsMode === 'viewport' && rect && rect.width > 0 && rect.height > 0) {
        const c0 = engine._screenToWorld(0, 0);
        const c1 = engine._screenToWorld(rect.width, 0);
        const c2 = engine._screenToWorld(0, rect.height);
        const c3 = engine._screenToWorld(rect.width, rect.height);
        minX = Math.floor(Math.min(c0.wx, c1.wx, c2.wx, c3.wx));
        minY = Math.floor(Math.min(c0.wy, c1.wy, c2.wy, c3.wy));
        maxX = Math.ceil(Math.max(c0.wx, c1.wx, c2.wx, c3.wx));
        maxY = Math.ceil(Math.max(c0.wy, c1.wy, c2.wy, c3.wy));
    } else {
        minX = Math.floor(wx - maxR);
        minY = Math.floor(wy - maxR);
        maxX = Math.ceil(wx + maxR);
        maxY = Math.ceil(wy + maxR);
    }

    if (engine.isStatic) {
        const hw = Math.floor(engine.staticWidth * 0.5);
        const hh = Math.floor(engine.staticHeight * 0.5);
        minX = Math.max(-hw, minX);
        minY = Math.max(-hh, minY);
        maxX = Math.min(hw, maxX);
        maxY = Math.min(hh, maxY);
    }

    // Clamp max dimension around seed so flood fill / color scan always runs instantly
    const MAX_DIM = 2560;
    let w = maxX - minX;
    let h = maxY - minY;
    if (w > MAX_DIM) {
        const half = Math.floor(MAX_DIM * 0.5);
        minX = Math.floor(wx - half);
        maxX = minX + MAX_DIM;
        w = MAX_DIM;
    }
    if (h > MAX_DIM) {
        const half = Math.floor(MAX_DIM * 0.5);
        minY = Math.floor(wy - half);
        maxY = minY + MAX_DIM;
        h = MAX_DIM;
    }

    if (w < 2 || h < 2) return null;
    if (wx < minX || wx >= maxX || wy < minY || wy >= maxY) return null;

    // On infinite canvas, check if any non-empty chunk overlaps this box (or clip non-empty region)
    if (!engine.isStatic) {
        const startCX = Math.floor(minX / engine.chunkSize);
        const endCX = Math.floor((maxX - 1) / engine.chunkSize);
        const startCY = Math.floor(minY / engine.chunkSize);
        const endCY = Math.floor((maxY - 1) / engine.chunkSize);
        let hasAnyChunk = false;
        const layersToCheck = selectionSettings.sampleMerged ? [1, 2, 3] : [engine.activeLayer];
        for (let cx = startCX; cx <= endCX; cx++) {
            for (let cy = startCY; cy <= endCY; cy++) {
                const chunk = engine.chunks.get(`${cx},${cy}`);
                if (!chunk) continue;
                for (let l = 0; l < layersToCheck.length; l++) {
                    const layerIdx = layersToCheck[l];
                    if (engine.layerSettings[layerIdx] && !engine.layerSettings[layerIdx].visible) continue;
                    if (!chunk.isEmpty || !chunk.isEmpty[layerIdx]) {
                        hasAnyChunk = true;
                        break;
                    }
                }
                if (hasAnyChunk) break;
            }
            if (hasAnyChunk) break;
        }
        if (!hasAnyChunk) {
            return { x: minX, y: minY, w, h, empty: true };
        }
    }

    return { x: minX, y: minY, w, h, empty: false };
}

function _sampleCompositeRegion(engine, box) {
    const c = document.createElement('canvas');
    c.width = box.w;
    c.height = box.h;
    const ctx = c.getContext('2d', { willReadFrequently: true });

    const startCX = engine.isStatic ? 0 : Math.floor(box.x / engine.chunkSize);
    const startCY = engine.isStatic ? 0 : Math.floor(box.y / engine.chunkSize);
    const endCX = engine.isStatic ? 0 : Math.floor((box.x + box.w - 1) / engine.chunkSize);
    const endCY = engine.isStatic ? 0 : Math.floor((box.y + box.h - 1) / engine.chunkSize);

    const layers = selectionSettings.sampleMerged
        ? Array.from({ length: LAYERS_COUNT - 1 }, (_, i) => i + 1)
        : [engine.activeLayer];

    for (let lIdx = 0; lIdx < layers.length; lIdx++) {
        const layer = layers[lIdx];
        if (engine.layerSettings[layer] && !engine.layerSettings[layer].visible) continue;
        for (let cx = startCX; cx <= endCX; cx++) {
            for (let cy = startCY; cy <= endCY; cy++) {
                const chunk = engine.chunks.get(`${cx},${cy}`);
                if (!chunk || !chunk.canvases || !chunk.canvases[layer]) continue;
                if (chunk.isEmpty && chunk.isEmpty[layer]) continue;
                const lx = engine.isStatic ? -engine.staticWidth / 2 : cx * engine.chunkSize;
                const ly = engine.isStatic ? -engine.staticHeight / 2 : cy * engine.chunkSize;
                ctx.drawImage(chunk.canvases[layer], lx - box.x, ly - box.y, chunk.width, chunk.height);
            }
        }
    }

    return ctx.getImageData(0, 0, box.w, box.h).data;
}

function _cropBinaryMaskToSub(maskArr, w, h, boxX, boxY, outMinX, outMinY, outMaxX, outMaxY, type = 'add') {
    if (outMaxX < outMinX || outMaxY < outMinY) return null;
    const cw = outMaxX - outMinX + 1;
    const ch = outMaxY - outMinY + 1;
    const mc = document.createElement('canvas');
    mc.width = cw;
    mc.height = ch;
    const mctx = mc.getContext('2d');
    const img = mctx.createImageData(cw, ch);
    const dst = img.data;

    for (let y = 0; y < ch; y++) {
        const srcRow = (outMinY + y) * w + outMinX;
        const dstRow = y * cw;
        for (let x = 0; x < cw; x++) {
            if (maskArr[srcRow + x]) {
                const di = (dstRow + x) * 4;
                dst[di] = 255;
                dst[di + 1] = 255;
                dst[di + 2] = 255;
                dst[di + 3] = 255;
            }
        }
    }
    mctx.putImageData(img, 0, 0);
    return {
        kind: 'mask',
        x: boxX + outMinX,
        y: boxY + outMinY,
        width: cw,
        height: ch,
        canvas: mc,
        type
    };
}

export function runMagicWandSelection(engine, wx, wy, e = null) {
    if (!engine) return false;
    if (engine.flushPendingGpuCommits) engine.flushPendingGpuCommits();

    const box = _computeFiniteSamplingBox(engine, wx, wy);
    if (!box) {
        engine._status('WAND: OUT OF BOUNDS');
        engine.refresh();
        return false;
    }

    if (box.empty && !engine.isStatic) {
        engine._status('WAND: NO PAINT WITHIN MAX RADIUS');
        engine.refresh();
        return false;
    }

    const pixels = _sampleCompositeRegion(engine, box);
    const w = box.w;
    const h = box.h;
    const sx = Math.max(0, Math.min(w - 1, Math.floor(wx) - box.x));
    const sy = Math.max(0, Math.min(h - 1, Math.floor(wy) - box.y));

    const seedIdx = (sy * w + sx) * 4;
    const sr = pixels[seedIdx];
    const sg = pixels[seedIdx + 1];
    const sb = pixels[seedIdx + 2];
    const sa = pixels[seedIdx + 3];

    const tol = Math.max(0, Math.min(100, selectionSettings.tolerance ?? 24));
    const maxDist = (tol / 100) * 255 * 1.45 + 2;
    const maxDistSq = maxDist * maxDist;

    const visited = new Uint8Array(w * h);
    let minX = sx, maxX = sx, minY = sy, maxY = sy;

    if (selectionSettings.contiguous) {
        const queue = new Int32Array(w * h);
        let head = 0;
        let tail = 0;
        const startPos = sy * w + sx;
        visited[startPos] = 1;
        queue[tail++] = startPos;

        while (head < tail) {
            const pos = queue[head++];
            const x = pos % w;
            const y = (pos - x) / w;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;

            // Check 4-neighbors
            if (x > 0) {
                const nPos = pos - 1;
                if (!visited[nPos]) {
                    const ni = nPos * 4;
                    const da = pixels[ni + 3] - sa;
                    const dr = pixels[ni] - sr;
                    const dg = pixels[ni + 1] - sg;
                    const db = pixels[ni + 2] - sb;
                    const distSq = sa < 8 && pixels[ni + 3] < 8 ? (da * da) : ((dr * dr + dg * dg + db * db) * 0.4 + da * da);
                    if (distSq <= maxDistSq) {
                        visited[nPos] = 1;
                        queue[tail++] = nPos;
                    }
                }
            }
            if (x < w - 1) {
                const nPos = pos + 1;
                if (!visited[nPos]) {
                    const ni = nPos * 4;
                    const da = pixels[ni + 3] - sa;
                    const dr = pixels[ni] - sr;
                    const dg = pixels[ni + 1] - sg;
                    const db = pixels[ni + 2] - sb;
                    const distSq = sa < 8 && pixels[ni + 3] < 8 ? (da * da) : ((dr * dr + dg * dg + db * db) * 0.4 + da * da);
                    if (distSq <= maxDistSq) {
                        visited[nPos] = 1;
                        queue[tail++] = nPos;
                    }
                }
            }
            if (y > 0) {
                const nPos = pos - w;
                if (!visited[nPos]) {
                    const ni = nPos * 4;
                    const da = pixels[ni + 3] - sa;
                    const dr = pixels[ni] - sr;
                    const dg = pixels[ni + 1] - sg;
                    const db = pixels[ni + 2] - sb;
                    const distSq = sa < 8 && pixels[ni + 3] < 8 ? (da * da) : ((dr * dr + dg * dg + db * db) * 0.4 + da * da);
                    if (distSq <= maxDistSq) {
                        visited[nPos] = 1;
                        queue[tail++] = nPos;
                    }
                }
            }
            if (y < h - 1) {
                const nPos = pos + w;
                if (!visited[nPos]) {
                    const ni = nPos * 4;
                    const da = pixels[ni + 3] - sa;
                    const dr = pixels[ni] - sr;
                    const dg = pixels[ni + 1] - sg;
                    const db = pixels[ni + 2] - sb;
                    const distSq = sa < 8 && pixels[ni + 3] < 8 ? (da * da) : ((dr * dr + dg * dg + db * db) * 0.4 + da * da);
                    if (distSq <= maxDistSq) {
                        visited[nPos] = 1;
                        queue[tail++] = nPos;
                    }
                }
            }
        }
    } else {
        minX = w; maxX = -1; minY = h; maxY = -1;
        for (let y = 0; y < h; y++) {
            const row = y * w;
            for (let x = 0; x < w; x++) {
                const pos = row + x;
                const ni = pos * 4;
                const da = pixels[ni + 3] - sa;
                const dr = pixels[ni] - sr;
                const dg = pixels[ni + 1] - sg;
                const db = pixels[ni + 2] - sb;
                const distSq = sa < 8 && pixels[ni + 3] < 8 ? (da * da) : ((dr * dr + dg * dg + db * db) * 0.4 + da * da);
                if (distSq <= maxDistSq) {
                    visited[pos] = 1;
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }
    }

    const maskSub = _cropBinaryMaskToSub(visited, w, h, box.x, box.y, minX, minY, maxX, maxY, 'add');
    const ok = _commitSelectionMask(engine, maskSub, e);
    if (ok) engine._status(`MAGIC WAND: ${maskSub.width}x${maskSub.height}PX`);
    return ok;
}

export function runColorKeySelection(engine, wx, wy, e = null) {
    if (!engine) return false;
    if (engine.flushPendingGpuCommits) engine.flushPendingGpuCommits();

    const box = _computeFiniteSamplingBox(engine, wx, wy);
    if (!box || (box.empty && !engine.isStatic)) {
        engine._status('COLOR KEY: NO PAINT WITHIN BOUNDS');
        engine.refresh();
        return false;
    }

    const pixels = _sampleCompositeRegion(engine, box);
    const w = box.w;
    const h = box.h;
    const sx = Math.max(0, Math.min(w - 1, Math.floor(wx) - box.x));
    const sy = Math.max(0, Math.min(h - 1, Math.floor(wy) - box.y));
    const seedIdx = (sy * w + sx) * 4;

    const sr = pixels[seedIdx];
    const sg = pixels[seedIdx + 1];
    const sb = pixels[seedIdx + 2];
    const sa = pixels[seedIdx + 3];

    if (sa < 4) {
        engine._status('COLOR KEY: CLICK ON PAINTED PIXEL');
        engine.refresh();
        return false;
    }

    const tol = Math.max(0, Math.min(100, selectionSettings.tolerance ?? 24));
    const maxDist = (tol / 100) * 255 * 1.35 + 2;
    const maxDistSq = maxDist * maxDist;

    const matched = new Uint8Array(w * h);
    let minX = w, maxX = -1, minY = h, maxY = -1;

    for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
            const pos = row + x;
            const ni = pos * 4;
            const pa = pixels[ni + 3];
            if (pa < 8) continue;
            const dr = pixels[ni] - sr;
            const dg = pixels[ni + 1] - sg;
            const db = pixels[ni + 2] - sb;
            const distSq = dr * dr + dg * dg + db * db;
            if (distSq <= maxDistSq) {
                matched[pos] = 1;
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
        }
    }

    if (maxX < minX) {
        engine._status('COLOR KEY: NO MATCHING PIXELS');
        engine.refresh();
        return false;
    }

    const maskSub = _cropBinaryMaskToSub(matched, w, h, box.x, box.y, minX, minY, maxX, maxY, 'add');
    const ok = _commitSelectionMask(engine, maskSub, e);
    if (ok) engine._status(`COLOR KEY: ${maskSub.width}x${maskSub.height}PX`);
    return ok;
}

export function invertSelection(engine) {
    if (!engine) return false;
    if (engine.floatingSelection) {
        applySelection(engine);
    }
    engine.gpuRenderer?.commitQueue?.flush?.(engine);
    engine.gpuRenderer?.sumiSolver?.onSelectionWillChange?.(engine);

    const prevPath = cloneSelectionPath(engine.activeSelectionPath);
    let bx0, by0, bx1, by1;
    if (engine.isStatic) {
        bx0 = Math.floor(-engine.staticWidth * 0.5);
        by0 = Math.floor(-engine.staticHeight * 0.5);
        bx1 = Math.ceil(engine.staticWidth * 0.5);
        by1 = Math.ceil(engine.staticHeight * 0.5);
    } else {
        const rect = engine.getContainerRect();
        const c0 = engine._screenToWorld(0, 0);
        const c1 = engine._screenToWorld(rect.width, 0);
        const c2 = engine._screenToWorld(0, rect.height);
        const c3 = engine._screenToWorld(rect.width, rect.height);
        bx0 = Math.floor(Math.min(c0.wx, c1.wx, c2.wx, c3.wx));
        by0 = Math.floor(Math.min(c0.wy, c1.wy, c2.wy, c3.wy));
        bx1 = Math.ceil(Math.max(c0.wx, c1.wx, c2.wx, c3.wx));
        by1 = Math.ceil(Math.max(c0.wy, c1.wy, c2.wy, c3.wy));
        const sb = getSelectionBounds(engine.activeSelectionPath);
        if (sb) {
            bx0 = Math.min(bx0, Math.floor(sb.minX) - 64);
            by0 = Math.min(by0, Math.floor(sb.minY) - 64);
            bx1 = Math.max(bx1, Math.ceil(sb.maxX) + 64);
            by1 = Math.max(by1, Math.ceil(sb.maxY) + 64);
        }
    }

    const bw = Math.max(1, Math.min(4096, bx1 - bx0));
    const bh = Math.max(1, Math.min(4096, by1 - by0));
    const mc = document.createElement('canvas');
    mc.width = bw;
    mc.height = bh;
    const mctx = mc.getContext('2d');
    mctx.fillStyle = '#ffffff';
    mctx.fillRect(0, 0, bw, bh);
    if (engine.activeSelectionPath) {
        const cutMask = buildBinarySelectionMaskCanvas(engine, bx0, by0, bw, bh, 1);
        mctx.save();
        mctx.imageSmoothingEnabled = false;
        mctx.globalCompositeOperation = 'destination-out';
        mctx.drawImage(cutMask, 0, 0);
        mctx.restore();
    }

    engine.activeSelectionPath = [{
        kind: 'mask',
        x: bx0,
        y: by0,
        width: bw,
        height: bh,
        canvas: mc,
        type: 'add'
    }];
    bumpSelectionVersion(engine);
    engine._pushHistory({ type: 'selection', path: prevPath });
    engine.refresh();
    engine._status('SELECTION INVERTED');
    return true;
}

export function bakeFloatingSelectionToCanvas(engine, sel) {
    if (!sel || !(sel.originalCanvas || sel.canvas)) return null;
    const selGpu = engine?.gpuRenderer && engine.gpuRenderer.selectionGpu;
    if (selGpu) {
        const baked = selGpu.bakeSelectionWorldCanvas(engine, sel);
        if (baked && baked.canvas) return baked;
    }

    const srcC = sel.originalCanvas || sel.canvas;
    const wb = computeFloatingSelectionWorldBounds(sel);
    const worldX = Math.floor(wb.minX) - 2;
    const worldY = Math.floor(wb.minY) - 2;
    const worldW = Math.max(1, Math.ceil(wb.maxX) + 2 - worldX);
    const worldH = Math.max(1, Math.ceil(wb.maxY) + 2 - worldY);

    const outCanvas = document.createElement('canvas');
    outCanvas.width = worldW;
    outCanvas.height = worldH;
    const ctx = outCanvas.getContext('2d');
    const op = sel.opacity !== undefined ? sel.opacity : 1;
    const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
    const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
    const skewX = sel.skewX || 0;
    const skewY = sel.skewY || 0;
    const rot = sel.rotation || 0;
    const selW = sel.width || srcC.width;
    const selH = sel.height || srcC.height;
    const hasPersp = hasSelectionPerspective(sel);
    const hasBaseOps = Array.isArray(sel.baseOps) && sel.baseOps.length > 0;
    const isPixelExact = !hasBaseOps && !hasPersp &&
        !(sel.pins && sel.pins.some(p => Math.hypot(p.x - p.ox, p.y - p.oy) > 0.01)) &&
        Math.abs(scX - 1) <= 1e-4 &&
        Math.abs(scY - 1) <= 1e-4 &&
        Math.abs(rot) <= 1e-5 &&
        Math.abs(skewX) <= 1e-5 &&
        Math.abs(skewY) <= 1e-5;

    ctx.save();
    ctx.globalAlpha = op;
    if (isPixelExact) {
        ctx.imageSmoothingEnabled = false;
        const drawC = sel.canvas || srcC;
        const px = Math.round(sel.x) - worldX;
        const py = Math.round(sel.y) - worldY;
        if (sel.mirrorX || sel.mirrorY) {
            ctx.translate(px + (sel.mirrorX ? drawC.width : 0), py + (sel.mirrorY ? drawC.height : 0));
            ctx.scale(sel.mirrorX ? -1 : 1, sel.mirrorY ? -1 : 1);
            ctx.drawImage(drawC, 0, 0);
        } else {
            ctx.drawImage(drawC, px, py);
        }
    } else {
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        if (hasBaseOps) {
            ctx.translate(-worldX, -worldY);
            _drawCanvasSelectionMesh(ctx, srcC, sel, 20);
        } else if (hasPersp) {
            ctx.translate(-worldX, -worldY);
            _drawCanvasQuadPerspective(ctx, sel.canvas || srcC, sel, sel.x + selW * 0.5, sel.y + selH * 0.5);
        } else {
            const worldPivotX = sel.x + selW * 0.5;
            const worldPivotY = sel.y + selH * 0.5;
            ctx.translate(worldPivotX - worldX, worldPivotY - worldY);
            if (rot) ctx.rotate(rot);
            if (skewX || skewY) ctx.transform(1, skewY, skewX, 1, 0, 0);
            ctx.scale(scX * (sel.mirrorX ? -1 : 1), scY * (sel.mirrorY ? -1 : 1));
            const drawC = sel.canvas || srcC;
            ctx.drawImage(drawC, -drawC.width * 0.5, -drawC.height * 0.5);
        }
    }
    ctx.restore();

    return { canvas: outCanvas, worldX, worldY, worldW, worldH };
}

function _trimTransparentCanvasMargins(srcCanvas, worldX, worldY) {
    const w = srcCanvas.width;
    const h = srcCanvas.height;
    const ctx = srcCanvas.getContext('2d', { willReadFrequently: true });
    const d = ctx.getImageData(0, 0, w, h).data;
    let minX = w, minY = h, maxX = -1, maxY = -1;
    for (let y = 0; y < h; y++) {
        const rowOff = y * w * 4;
        for (let x = 0; x < w; x++) {
            if (d[rowOff + x * 4 + 3] > 0) {
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
        }
    }
    if (maxX < minX || maxY < minY) {
        return { canvas: srcCanvas, worldX, worldY, worldW: w, worldH: h, empty: true };
    }
    const tw = maxX - minX + 1;
    const th = maxY - minY + 1;
    const trimmed = document.createElement('canvas');
    trimmed.width = tw;
    trimmed.height = th;
    trimmed.getContext('2d').drawImage(srcCanvas, minX, minY, tw, th, 0, 0, tw, th);
    return {
        canvas: trimmed,
        worldX: worldX + minX,
        worldY: worldY + minY,
        worldW: tw,
        worldH: th,
        empty: false
    };
}

export function applySelection(engine) {
    if (!engine.floatingSelection) return;
    if (engine.flushPendingGpuCommits) engine.flushPendingGpuCommits();
    if (engine.invalidateLiquifySession) engine.invalidateLiquifySession();

    const sel = engine.floatingSelection;
    const srcC = sel.originalCanvas || sel.canvas;
    const scX = sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1);
    const scY = sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1);
    const skewX = sel.skewX || 0;
    const skewY = sel.skewY || 0;
    const rot = sel.rotation || 0;
    const op = sel.opacity !== undefined ? sel.opacity : 1;
    const selW = sel.width || srcC.width;
    const selH = sel.height || srcC.height;

    // Static board: if floating selection was moved completely outside canvas bounds, promote it into IMG REF layer
    if (engine.isStatic) {
        const hw = (engine.staticWidth || 2400) * 0.5;
        const hh = (engine.staticHeight || 3600) * 0.5;
        const wb = computeFloatingSelectionWorldBounds(sel);
        const outsideStatic = (wb.maxX <= -hw || wb.minX >= hw || wb.maxY <= -hh || wb.minY >= hh);
        if (outsideStatic) {
            const baked = bakeFloatingSelectionToCanvas(engine, sel);
            if (baked && baked.canvas) {
                const scaleXWorld = baked.worldW / Math.max(1, baked.canvas.width);
                const scaleYWorld = baked.worldH / Math.max(1, baked.canvas.height);
                const trimmed = _trimTransparentCanvasMargins(baked.canvas, 0, 0);
                if (!trimmed.empty) {
                    const beforeRefs = engine.captureReferenceImagesState();
                    if (engine.layerSettings && engine.layerSettings[0] && !engine.layerSettings[0].visible) {
                        engine.setLayerVisibility(0, true);
                        engine.app?._renderLayerStack?.();
                    }
                    const refWX = baked.worldX + (trimmed.worldX + trimmed.worldW * 0.5) * scaleXWorld;
                    const refWY = baked.worldY + (trimmed.worldY + trimmed.worldH * 0.5) * scaleYWorld;
                    const worldScale = (scaleXWorld + scaleYWorld) * 0.5;

                    const refImg = new Image();
                    refImg.width = trimmed.canvas.width;
                    refImg.height = trimmed.canvas.height;
                    refImg.src = trimmed.canvas.toDataURL('image/png');

                    engine.addReferenceImage(
                        refImg,
                        'Selection Ref',
                        refWX,
                        refWY,
                        { opacity: 1.0, rotation: 0, scale: worldScale, preserveAlpha: true, maxDim: 2048 },
                        true,
                        false
                    );
                    const afterRefs = engine.captureReferenceImagesState();

                    engine._pushHistory({
                        type: 'stroke',
                        isSelectionApply: true,
                        promotedToRef: true,
                        chunks: new Map(),
                        selection: { ...engine.floatingSelection },
                        beforeReferenceImagesState: beforeRefs,
                        afterReferenceImagesState: afterRefs,
                        appliedPath: null,
                        beforePath: sel.sourcePath ? cloneSelectionPath(sel.sourcePath) : null
                    });

                    engine.floatingSelection = null;
                    engine._gizmoDrag = null;
                    engine.isDraggingPin = null;
                    engine.transformHistory = [];
                    engine.transformRedoHistory = [];
                    engine.activeSelectionPath = null;
                    bumpSelectionVersion(engine);
                    engine._updateSelectionPreview();
                    engine.app?._updateRefImageList?.();
                    engine.app?._triggerAutoSave?.();
                    engine.refresh();
                    engine._status('MOVED TO IMG REF');
                    if (engine.onDrawEnd) engine.onDrawEnd();

                    if (trimmed.canvas !== baked.canvas) {
                        trimmed.canvas.width = 1;
                        trimmed.canvas.height = 1;
                    }
                    baked.canvas.width = 1;
                    baked.canvas.height = 1;
                    return;
                }
                baked.canvas.width = 1;
                baked.canvas.height = 1;
            }
        }
    }

    const hasWarp = !!(sel.pins && sel.pins.length > 0);
    const hasSkew = Math.abs(skewX) > 1e-4 || Math.abs(skewY) > 1e-4;
    const hasPersp = hasSelectionPerspective(sel);
    const hasBaseOps = Array.isArray(sel.baseOps) && sel.baseOps.length > 0;
    const isPixelExact = !hasWarp && !hasSkew && !hasPersp && !hasBaseOps &&
        Math.abs(scX - 1) <= 1e-4 &&
        Math.abs(scY - 1) <= 1e-4 &&
        Math.abs(rot) <= 1e-5;
    if (isPixelExact) {
        // Snap sel.x/sel.y ONCE so pixels, Sumi-e pores, and keptPath share the exact same integer grid!
        sel.x = Math.round(sel.x);
        sel.y = Math.round(sel.y);
    }

    // Transform selection contour BEFORE baking so newly baked pixels are clipped to the exact keptPath mask!
    const keptPath = (selectionSettings.keepAfterApply && sel.sourcePath)
        ? transformSelectionPath(sel.sourcePath, sel)
        : null;

    const applyHistory = new Map();
    const sumiSolver = engine.gpuRenderer && engine.gpuRenderer.sumiSolver;
    const sumiApplyPre = (
        sel.sumiPoreData &&
        sumiSolver &&
        typeof sumiSolver.prepareApplySelectionPores === 'function'
    )
        ? sumiSolver.prepareApplySelectionPores(engine, engine.activeLayer, sel)
        : null;

    const compositeMaskedToChunk = (chunk, id, ox, oy, ow, oh, drawFn, useSmoothing = true) => {
        const ctx = chunk.ctxs[engine.activeLayer];
        const lx = engine.isStatic ? -engine.staticWidth / 2 : Number(id.split(',')[0]) * engine.chunkSize;
        const ly = engine.isStatic ? -engine.staticHeight / 2 : Number(id.split(',')[1]) * engine.chunkSize;
        const rx = Math.floor(ox);
        const ry = Math.floor(oy);
        const rw = Math.max(1, Math.ceil(ox + ow) - rx);
        const rh = Math.max(1, Math.ceil(oy + oh) - ry);
        if (!keptPath) {
            ctx.save();
            ctx.globalAlpha = op;
            drawFn(ctx, lx, ly);
            ctx.restore();
            return;
        }
        const scale = engine.isStatic ? (engine.dpiScale || 1) : 1;
        const pw = Math.max(1, Math.round(rw * scale));
        const ph = Math.max(1, Math.round(rh * scale));
        const tmp = document.createElement('canvas');
        tmp.width = pw;
        tmp.height = ph;
        const tCtx = tmp.getContext('2d');
        tCtx.save();
        tCtx.setTransform(pw / rw, 0, 0, ph / rh, 0, 0);
        tCtx.globalAlpha = op;
        drawFn(tCtx, rx, ry);
        tCtx.restore();
        applyBinaryMaskForPathToCtx(keptPath, tCtx, rx, ry, 0, 0, pw, ph, scale, 'destination-in');
        ctx.save();
        ctx.imageSmoothingEnabled = useSmoothing && scale !== 1;
        ctx.globalAlpha = 1.0;
        ctx.drawImage(tmp, 0, 0, pw, ph, rx - lx, ry - ly, rw, rh);
        ctx.restore();
        tmp.width = 1;
        tmp.height = 1;
    };

    // Fast seamless GPU bake path when pin-warped, skewed, perspectived, or multi-step rebased
    const selGpu = engine.gpuRenderer && engine.gpuRenderer.selectionGpu;
    if ((hasWarp || hasSkew || hasPersp || hasBaseOps) && selGpu) {
        const bakedToChunks = selGpu.bakeSelectionIntoChunks?.(engine, sel, applyHistory, keptPath);
        if (!bakedToChunks) {
            const baked = selGpu.bakeSelectionWorldCanvas(engine, sel);
            if (baked && baked.canvas) {
                const { canvas: bakedCanvas, worldX, worldY, worldW, worldH } = baked;
                const startCX = engine.isStatic ? 0 : Math.floor(worldX / engine.chunkSize);
                const startCY = engine.isStatic ? 0 : Math.floor(worldY / engine.chunkSize);
                const endCX = engine.isStatic ? 0 : Math.floor((worldX + worldW) / engine.chunkSize);
                const endCY = engine.isStatic ? 0 : Math.floor((worldY + worldH) / engine.chunkSize);
                const exactBaked = bakedCanvas.width === worldW && bakedCanvas.height === worldH;

                for (let cx = startCX; cx <= endCX; cx++) {
                    for (let cy = startCY; cy <= endCY; cy++) {
                        const id = `${cx},${cy}`;
                        const chunk = engine._getChunk(cx, cy);
                        const lx = engine.isStatic ? -engine.staticWidth / 2 : cx * engine.chunkSize;
                        const ly = engine.isStatic ? -engine.staticHeight / 2 : cy * engine.chunkSize;
                        if (!applyHistory.has(id)) {
                            applyHistory.set(id, captureLayerSnapshot(engine, chunk, engine.activeLayer));
                        }
                        const ox = Math.max(worldX, lx);
                        const oy = Math.max(worldY, ly);
                        const ow = Math.min(worldX + worldW, lx + chunk.width) - ox;
                        const oh = Math.min(worldY + worldH, ly + chunk.height) - oy;
                        if (ow > 0 && oh > 0) {
                            compositeMaskedToChunk(chunk, id, ox, oy, ow, oh, (targetCtx, oxBase, oyBase) => {
                                targetCtx.imageSmoothingEnabled = !exactBaked;
                                if (!exactBaked) targetCtx.imageSmoothingQuality = 'high';
                                targetCtx.globalAlpha = 1.0; // opacity already baked cleanly in world FBO
                                targetCtx.drawImage(bakedCanvas, worldX - oxBase, worldY - oyBase, worldW, worldH);
                            }, !exactBaked);
                            engine._markDirty(id, engine.activeLayer);
                        }
                    }
                }
                bakedCanvas.width = 1;
                bakedCanvas.height = 1;
            }
        }
    } else if (hasBaseOps) {
        const wb = computeFloatingSelectionWorldBounds(sel);
        const startCX = engine.isStatic ? 0 : Math.floor(wb.minX / engine.chunkSize);
        const startCY = engine.isStatic ? 0 : Math.floor(wb.minY / engine.chunkSize);
        const endCX = engine.isStatic ? 0 : Math.floor(wb.maxX / engine.chunkSize);
        const endCY = engine.isStatic ? 0 : Math.floor(wb.maxY / engine.chunkSize);

        for (let cx = startCX; cx <= endCX; cx++) {
            for (let cy = startCY; cy <= endCY; cy++) {
                const id = `${cx},${cy}`;
                const chunk = engine._getChunk(cx, cy);
                const lx = engine.isStatic ? -engine.staticWidth / 2 : cx * engine.chunkSize;
                const ly = engine.isStatic ? -engine.staticHeight / 2 : cy * engine.chunkSize;
                if (!applyHistory.has(id)) {
                    applyHistory.set(id, captureLayerSnapshot(engine, chunk, engine.activeLayer));
                }
                const ox = Math.max(wb.minX, lx);
                const oy = Math.max(wb.minY, ly);
                const ow = Math.min(wb.maxX, lx + chunk.width) - ox;
                const oh = Math.min(wb.maxY, ly + chunk.height) - oy;
                if (ow > 0 && oh > 0) {
                    compositeMaskedToChunk(chunk, id, ox, oy, ow, oh, (targetCtx, oxBase, oyBase) => {
                        targetCtx.translate(-oxBase, -oyBase);
                        _drawCanvasSelectionMesh(targetCtx, sel.originalCanvas || sel.canvas, sel, 20);
                    }, true);
                    engine._markDirty(id, engine.activeLayer);
                }
            }
        }
    } else if (hasPersp) {
        const worldPivotX = sel.x + selW * 0.5;
        const worldPivotY = sel.y + selH * 0.5;
        const homog = computeUnitToNormQuadHomography(sel);
        const cosR = Math.cos(rot);
        const sinR = Math.sin(rot);
        const mScX = scX * (sel.mirrorX ? -1 : 1);
        const mScY = scY * (sel.mirrorY ? -1 : 1);
        let minWX = Infinity, minWY = Infinity, maxWX = -Infinity, maxWY = -Infinity;
        for (const [u, v] of [[0, 0], [1, 0], [1, 1], [0, 1]]) {
            const np = evalNormQuadPoint(homog, u, v);
            const cx0 = np.x * (selW * 0.5) * mScX;
            const cy0 = np.y * (selH * 0.5) * mScY;
            const kx = cx0 + skewX * cy0;
            const ky = cy0 + skewY * cx0;
            const wx0 = worldPivotX + kx * cosR - ky * sinR;
            const wy0 = worldPivotY + kx * sinR + ky * cosR;
            if (wx0 < minWX) minWX = wx0;
            if (wy0 < minWY) minWY = wy0;
            if (wx0 > maxWX) maxWX = wx0;
            if (wy0 > maxWY) maxWY = wy0;
        }
        const startCX = engine.isStatic ? 0 : Math.floor(minWX / engine.chunkSize);
        const startCY = engine.isStatic ? 0 : Math.floor(minWY / engine.chunkSize);
        const endCX = engine.isStatic ? 0 : Math.floor(maxWX / engine.chunkSize);
        const endCY = engine.isStatic ? 0 : Math.floor(maxWY / engine.chunkSize);

        for (let cx = startCX; cx <= endCX; cx++) {
            for (let cy = startCY; cy <= endCY; cy++) {
                const id = `${cx},${cy}`;
                const chunk = engine._getChunk(cx, cy);
                const lx = engine.isStatic ? -engine.staticWidth / 2 : cx * engine.chunkSize;
                const ly = engine.isStatic ? -engine.staticHeight / 2 : cy * engine.chunkSize;
                if (!applyHistory.has(id)) {
                    applyHistory.set(id, captureLayerSnapshot(engine, chunk, engine.activeLayer));
                }
                const ox = Math.max(minWX, lx);
                const oy = Math.max(minWY, ly);
                const ow = Math.min(maxWX, lx + chunk.width) - ox;
                const oh = Math.min(maxWY, ly + chunk.height) - oy;
                if (ow > 0 && oh > 0) {
                    compositeMaskedToChunk(chunk, id, ox, oy, ow, oh, (targetCtx, oxBase, oyBase) => {
                        targetCtx.translate(-oxBase, -oyBase);
                        _drawCanvasQuadPerspective(targetCtx, sel.canvas, sel, worldPivotX, worldPivotY);
                    }, true);
                    engine._markDirty(id, engine.activeLayer);
                }
            }
        }
    } else {
        const cos = Math.abs(Math.cos(rot));
        const sin = Math.abs(Math.sin(rot));
        const bbW = (sel.canvas.width * scX * (1 + Math.abs(skewX)) * cos + sel.canvas.height * scY * (1 + Math.abs(skewY)) * sin);
        const bbH = (sel.canvas.width * scX * (1 + Math.abs(skewX)) * sin + sel.canvas.height * scY * (1 + Math.abs(skewY)) * cos);
        const bbMinX = sel.x + selW / 2 - bbW / 2;
        const bbMinY = sel.y + selH / 2 - bbH / 2;
        const bbMaxX = sel.x + selW / 2 + bbW / 2;
        const bbMaxY = sel.y + selH / 2 + bbH / 2;

        const startCX = engine.isStatic ? 0 : Math.floor(bbMinX / engine.chunkSize);
        const startCY = engine.isStatic ? 0 : Math.floor(bbMinY / engine.chunkSize);
        const endCX = engine.isStatic ? 0 : Math.floor(bbMaxX / engine.chunkSize);
        const endCY = engine.isStatic ? 0 : Math.floor(bbMaxY / engine.chunkSize);
        const drawX = Math.round(sel.x);
        const drawY = Math.round(sel.y);

        for (let cx = startCX; cx <= endCX; cx++) {
            for (let cy = startCY; cy <= endCY; cy++) {
                const id = `${cx},${cy}`;
                const chunk = engine._getChunk(cx, cy);
                const lx = engine.isStatic ? -engine.staticWidth / 2 : cx * engine.chunkSize;
                const ly = engine.isStatic ? -engine.staticHeight / 2 : cy * engine.chunkSize;

                if (!applyHistory.has(id)) {
                    applyHistory.set(id, captureLayerSnapshot(engine, chunk, engine.activeLayer));
                }

                const ox = Math.max(isPixelExact ? drawX : bbMinX, lx);
                const oy = Math.max(isPixelExact ? drawY : bbMinY, ly);
                const ow = Math.min(isPixelExact ? (drawX + sel.canvas.width) : bbMaxX, lx + chunk.width) - ox;
                const oh = Math.min(isPixelExact ? (drawY + sel.canvas.height) : bbMaxY, ly + chunk.height) - oy;
                if (ow > 0 && oh > 0) {
                    compositeMaskedToChunk(chunk, id, ox, oy, ow, oh, (targetCtx, oxBase, oyBase) => {
                        if (isPixelExact) {
                            targetCtx.imageSmoothingEnabled = false;
                            const px = drawX - oxBase;
                            const py = drawY - oyBase;
                            if (sel.mirrorX || sel.mirrorY) {
                                targetCtx.translate(px + (sel.mirrorX ? sel.canvas.width : 0), py + (sel.mirrorY ? sel.canvas.height : 0));
                                targetCtx.scale(sel.mirrorX ? -1 : 1, sel.mirrorY ? -1 : 1);
                                targetCtx.drawImage(sel.canvas, 0, 0);
                            } else {
                                targetCtx.drawImage(sel.canvas, px, py);
                            }
                        } else {
                            targetCtx.imageSmoothingEnabled = true;
                            targetCtx.imageSmoothingQuality = 'high';
                            const worldPivotX = sel.x + selW / 2;
                            const worldPivotY = sel.y + selH / 2;
                            targetCtx.translate(worldPivotX - oxBase, worldPivotY - oyBase);
                            if (rot) targetCtx.rotate(rot);
                            if (skewX || skewY) targetCtx.transform(1, skewY, skewX, 1, 0, 0);
                            targetCtx.scale(scX * (sel.mirrorX ? -1 : 1), scY * (sel.mirrorY ? -1 : 1));
                            targetCtx.drawImage(sel.canvas, -sel.canvas.width / 2, -sel.canvas.height / 2);
                        }
                    }, !isPixelExact);
                    engine._markDirty(id, engine.activeLayer);
                }
            }
        }
    }

    const applyAction = {
        type: 'stroke',
        isSelectionApply: true,
        chunks: applyHistory,
        selection: { ...engine.floatingSelection },
        appliedPath: keptPath ? cloneSelectionPath(keptPath) : null,
        beforePath: sel.sourcePath ? cloneSelectionPath(sel.sourcePath) : null
    };
    if (sel.sumiPoreData && sumiSolver && typeof sumiSolver.applySelectionPores === 'function') {
        sumiSolver.applySelectionPores(engine, engine.activeLayer, sel, applyAction, sumiApplyPre);
    }

    engine._pushHistory(applyAction);
    engine.floatingSelection = null;
    engine._gizmoDrag = null;
    engine.isDraggingPin = null;
    engine.transformHistory = [];
    engine.transformRedoHistory = [];
    engine.activeSelectionPath = keptPath;
    bumpSelectionVersion(engine);
    engine._updateSelectionPreview();
    engine.refresh();
    engine._status(keptPath ? 'APPLIED (MASK ACTIVE)' : 'APPLIED');
    if (engine.onDrawEnd) engine.onDrawEnd();
}

export function computePinWarpVertices(w, h, pins, GRID_SIZE = 10) {
    const vertices = [];
    for (let i = 0; i <= GRID_SIZE; i++) {
        vertices[i] = [];
        const u = i / GRID_SIZE;
        const ox = u * w;

        for (let j = 0; j <= GRID_SIZE; j++) {
            const v = j / GRID_SIZE;
            const oy = v * h;

            let sumW = 0;
            let dispX = 0;
            let dispY = 0;
            let exactMatch = false;

            if (pins && pins.length > 0) {
                for (const pin of pins) {
                    const dx = ox - pin.ox;
                    const dy = oy - pin.oy;
                    const distSq = dx * dx + dy * dy;

                    if (distSq < 0.0001) {
                        dispX = pin.x - pin.ox;
                        dispY = pin.y - pin.oy;
                        exactMatch = true;
                        break;
                    }

                    const weight = 1.0 / distSq;
                    sumW += weight;
                    dispX += weight * (pin.x - pin.ox);
                    dispY += weight * (pin.y - pin.oy);
                }
            }

            let vx = ox;
            let vy = oy;

            if (exactMatch) {
                vx += dispX;
                vy += dispY;
            } else if (sumW > 0) {
                vx += dispX / sumW;
                vy += dispY / sumW;
            }

            vertices[i][j] = { x: vx, y: vy };
        }
    }
    return vertices;
}

export function warpSelectionImage(engine) {
    const sel = engine.floatingSelection;
    if (!sel || !sel.originalCanvas) return;

    const w = sel.canvas.width;
    const h = sel.canvas.height;
    const ctx = sel.canvas.getContext('2d');

    if (!sel.pins || sel.pins.length === 0) {
        ctx.clearRect(0, 0, w, h);
        ctx.drawImage(sel.originalCanvas, 0, 0);
        return;
    }

    ctx.clearRect(0, 0, w, h);
    const GRID_SIZE = 10;
    const vertices = computePinWarpVertices(w, h, sel.pins, GRID_SIZE);

    for (let i = 0; i < GRID_SIZE; i++) {
        const u0 = (i / GRID_SIZE) * w;
        const u1 = ((i + 1) / GRID_SIZE) * w;

        for (let j = 0; j < GRID_SIZE; j++) {
            const v0 = (j / GRID_SIZE) * h;
            const v1 = ((j + 1) / GRID_SIZE) * h;
            const q00 = vertices[i][j];
            const q10 = vertices[i + 1][j];
            const q01 = vertices[i][j + 1];
            const q11 = vertices[i + 1][j + 1];
            drawTriangle(ctx, sel.originalCanvas, q00, q10, q01, u0, v0, u1, v0, u0, v1);
            drawTriangle(ctx, sel.originalCanvas, q10, q11, q01, u1, v0, u1, v1, u0, v1);
        }
    }
}

function drawTriangle(ctx, image, p0, p1, p2, u0, v0, u1, v1, u2, v2) {
    const delta = u0 * (v1 - v2) + u1 * (v2 - v0) + u2 * (v0 - v1);
    if (Math.abs(delta) < 0.001) return;

    const A = (p0.x * (v1 - v2) + p1.x * (v2 - v0) + p2.x * (v0 - v1)) / delta;
    const C = (p0.x * (u2 - u1) + p1.x * (u0 - u2) + p2.x * (u1 - u0)) / delta;
    const E = (p0.x * (u1 * v2 - u2 * v1) + p1.x * (u2 * v0 - u0 * v2) + p2.x * (u0 * v1 - u1 * v0)) / delta;
    const B = (p0.y * (v1 - v2) + p1.y * (v2 - v0) + p2.y * (v0 - v1)) / delta;
    const D = (p0.y * (u2 - u1) + p1.y * (u0 - u2) + p2.y * (u1 - u0)) / delta;
    const F = (p0.y * (u1 * v2 - u2 * v1) + p1.y * (u2 * v0 - u0 * v2) + p2.y * (u0 * v1 - u1 * v0)) / delta;

    ctx.save();
    const cx = (p0.x + p1.x + p2.x) / 3;
    const cy = (p0.y + p1.y + p2.y) / 3;
    const EXPAND = 0.25;

    const d0x = p0.x - cx, d0y = p0.y - cy, l0 = Math.hypot(d0x, d0y);
    const px0 = l0 > 0.001 ? p0.x + (d0x / l0) * EXPAND : p0.x;
    const py0 = l0 > 0.001 ? p0.y + (d0y / l0) * EXPAND : p0.y;
    const d1x = p1.x - cx, d1y = p1.y - cy, l1 = Math.hypot(d1x, d1y);
    const px1 = l1 > 0.001 ? p1.x + (d1x / l1) * EXPAND : p1.x;
    const py1 = l1 > 0.001 ? p1.y + (d1y / l1) * EXPAND : p1.y;
    const d2x = p2.x - cx, d2y = p2.y - cy, l2 = Math.hypot(d2x, d2y);
    const px2 = l2 > 0.001 ? p2.x + (d2x / l2) * EXPAND : p2.x;
    const py2 = l2 > 0.001 ? p2.y + (d2y / l2) * EXPAND : p2.y;

    ctx.beginPath();
    ctx.moveTo(px0, py0);
    ctx.lineTo(px1, py1);
    ctx.lineTo(px2, py2);
    ctx.closePath();
    ctx.clip();

    ctx.transform(A, B, C, D, E, F);
    ctx.drawImage(image, 0, 0);
    ctx.restore();
}

function _drawCanvasQuadPerspective(ctx, srcCanvas, sel, worldPivotX, worldPivotY, GRID = 12) {
    const homog = computeUnitToNormQuadHomography(sel);
    const origW = sel.width || srcCanvas.width;
    const origH = sel.height || srcCanvas.height;
    const scX = (sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1)) * (sel.mirrorX ? -1 : 1);
    const scY = (sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1)) * (sel.mirrorY ? -1 : 1);
    const skewX = sel.skewX || 0;
    const skewY = sel.skewY || 0;
    const rot = sel.rotation || 0;
    const cosR = Math.cos(rot);
    const sinR = Math.sin(rot);
    const sw = srcCanvas.width;
    const sh = srcCanvas.height;
    const margin = sel.deformMargin || 0;

    const verts = [];
    for (let i = 0; i <= GRID; i++) {
        verts[i] = [];
        const px = (i / GRID) * sw;
        const u = (px - margin) / origW;
        for (let j = 0; j <= GRID; j++) {
            const py = (j / GRID) * sh;
            const v = (py - margin) / origH;
            const np = evalNormQuadPoint(homog, u, v);
            const cx0 = np.x * (origW * 0.5) * scX;
            const cy0 = np.y * (origH * 0.5) * scY;
            const kx = cx0 + skewX * cy0;
            const ky = cy0 + skewY * cx0;
            verts[i][j] = {
                x: worldPivotX + kx * cosR - ky * sinR,
                y: worldPivotY + kx * sinR + ky * cosR
            };
        }
    }
    for (let i = 0; i < GRID; i++) {
        const u0 = (i / GRID) * sw;
        const u1 = ((i + 1) / GRID) * sw;
        for (let j = 0; j < GRID; j++) {
            const v0 = (j / GRID) * sh;
            const v1 = ((j + 1) / GRID) * sh;
            drawTriangle(ctx, srcCanvas, verts[i][j], verts[i + 1][j], verts[i][j + 1], u0, v0, u1, v0, u0, v1);
            drawTriangle(ctx, srcCanvas, verts[i + 1][j], verts[i + 1][j + 1], verts[i][j + 1], u1, v0, u1, v1, u0, v1);
        }
    }
}

// =============================================================
// SELECTION / TRAFARET SUBMENU PANEL CONTROLLER
// =============================================================

export function syncSelectionPanelUI() {
    const subtools = ['lasso', 'shape', 'wand', 'color'];
    subtools.forEach(st => {
        const b = document.getElementById(`btn-sel-sub-${st}`);
        if (b) b.classList.toggle('active-btn', selectionSettings.subtool === st);
    });

    const shapes = ['rect', 'ellipse', 'tri'];
    shapes.forEach(sh => {
        const b = document.getElementById(`btn-sel-shape-${sh}`);
        if (b) b.classList.toggle('active-btn', selectionSettings.shapeType === sh);
    });

    const secShape = document.getElementById('sel-group-shape');
    const secWand = document.getElementById('sel-group-tolerance');
    const rowContig = document.getElementById('sel-row-contiguous');

    if (secShape) secShape.style.display = selectionSettings.subtool === 'shape' ? 'flex' : 'none';
    if (secWand) secWand.style.display = (selectionSettings.subtool === 'wand' || selectionSettings.subtool === 'color') ? 'flex' : 'none';
    if (rowContig) rowContig.style.display = selectionSettings.subtool === 'wand' ? 'flex' : 'none';

    const tolSlider = document.getElementById('slider-sel-tolerance');
    const tolVal = document.getElementById('val-sel-tolerance');
    if (tolSlider) tolSlider.value = selectionSettings.tolerance;
    if (tolVal) tolVal.textContent = `${Math.round(selectionSettings.tolerance)}%`;

    const radSlider = document.getElementById('slider-sel-radius');
    const radVal = document.getElementById('val-sel-radius');
    if (radSlider) radSlider.value = selectionSettings.maxRadius;
    if (radVal) radVal.textContent = selectionSettings.boundsMode === 'viewport' ? 'VIEW' : `${selectionSettings.maxRadius}px`;

    const btnBounds = document.getElementById('btn-sel-bounds-mode');
    if (btnBounds) {
        btnBounds.textContent = selectionSettings.boundsMode === 'viewport' ? 'VIEWPORT' : 'RADIUS';
        btnBounds.classList.toggle('active-btn', selectionSettings.boundsMode === 'viewport');
    }

    const chkMerged = document.getElementById('chk-sel-merged');
    if (chkMerged) chkMerged.checked = !!selectionSettings.sampleMerged;

    const chkContig = document.getElementById('chk-sel-contiguous');
    if (chkContig) chkContig.checked = !!selectionSettings.contiguous;

    const chkKeep = document.getElementById('chk-sel-keep-apply');
    if (chkKeep) chkKeep.checked = !!selectionSettings.keepAfterApply;
}

export function initSelectionPanel(app) {
    _selPanelApp = app;
    const panel = document.getElementById('panel-selection');
    const handle = document.getElementById('handle-selection');
    const btnCollapse = document.getElementById('btn-selection-collapse');
    const content = document.getElementById('selection-content');

    if (app._makeDraggable && panel && handle) {
        app._makeDraggable(panel, handle);
    }

    if (btnCollapse && content) {
        btnCollapse.onclick = () => {
            const isCollapsed = content.classList.toggle('panel-subtools-collapsed');
            content.style.display = 'flex';
            btnCollapse.textContent = isCollapsed ? '+' : '_';
        };
    }

    ['lasso', 'shape', 'wand', 'color'].forEach(st => {
        const b = document.getElementById(`btn-sel-sub-${st}`);
        if (b) {
            b.onclick = () => {
                selectionSettings.subtool = st;
                syncSelectionPanelUI();
                if (app.engine?._updateBrushCursor) app.engine._updateBrushCursor();
                app._status(`SELECT MODE: ${st.toUpperCase()}`);
            };
        }
    });

    ['rect', 'ellipse', 'tri'].forEach(sh => {
        const b = document.getElementById(`btn-sel-shape-${sh}`);
        if (b) {
            b.onclick = () => {
                selectionSettings.shapeType = sh;
                syncSelectionPanelUI();
                app._status(`SHAPE: ${sh.toUpperCase()}`);
            };
        }
    });

    const tolSlider = document.getElementById('slider-sel-tolerance');
    if (tolSlider) {
        tolSlider.oninput = (e) => {
            selectionSettings.tolerance = parseInt(e.target.value, 10) || 0;
            const tv = document.getElementById('val-sel-tolerance');
            if (tv) tv.textContent = `${selectionSettings.tolerance}%`;
        };
    }

    const radSlider = document.getElementById('slider-sel-radius');
    if (radSlider) {
        radSlider.oninput = (e) => {
            selectionSettings.maxRadius = parseInt(e.target.value, 10) || 1200;
            selectionSettings.boundsMode = 'radius';
            syncSelectionPanelUI();
        };
    }

    const btnBounds = document.getElementById('btn-sel-bounds-mode');
    if (btnBounds) {
        btnBounds.onclick = () => {
            selectionSettings.boundsMode = selectionSettings.boundsMode === 'viewport' ? 'radius' : 'viewport';
            syncSelectionPanelUI();
        };
    }

    const chkMerged = document.getElementById('chk-sel-merged');
    if (chkMerged) {
        chkMerged.onchange = (e) => {
            selectionSettings.sampleMerged = !!e.target.checked;
        };
    }

    const chkContig = document.getElementById('chk-sel-contiguous');
    if (chkContig) {
        chkContig.onchange = (e) => {
            selectionSettings.contiguous = !!e.target.checked;
        };
    }

    const chkKeep = document.getElementById('chk-sel-keep-apply');
    if (chkKeep) {
        chkKeep.onchange = (e) => {
            selectionSettings.keepAfterApply = !!e.target.checked;
        };
    }

    const btnTransform = document.getElementById('btn-sel-transform');
    if (btnTransform) {
        btnTransform.onclick = () => {
            if (app.engine?.activeSelectionPath) {
                app.engine.startTransform();
            } else {
                app._status('CREATE A SELECTION FIRST');
            }
        };
    }

    const btnInvert = document.getElementById('btn-sel-invert');
    if (btnInvert) {
        btnInvert.onclick = () => {
            if (app.engine) invertSelection(app.engine);
        };
    }

    const btnDeselect = document.getElementById('btn-sel-deselect');
    if (btnDeselect) {
        btnDeselect.onclick = () => {
            if (!app.engine) return;
            if (app.engine.floatingSelection) {
                app.engine._applySelection();
            } else if (app.engine.activeSelectionPath) {
                app.engine._pushHistory({ type: 'selection', path: cloneSelectionPath(app.engine.activeSelectionPath) });
                app.engine.clearSelection();
            }
        };
    }

    syncSelectionPanelUI();
}

export function activateSelectionPanel(app) {
    _selPanelApp = app;
    const panel = document.getElementById('panel-selection');
    if (panel) panel.classList.remove('hidden');
    syncSelectionPanelUI();
    if (app && typeof app.clampPanelsToView === 'function') {
        app.clampPanelsToView();
    }
}

export function deactivateSelectionPanel() {
    const panel = document.getElementById('panel-selection');
    if (panel) panel.classList.add('hidden');
}
