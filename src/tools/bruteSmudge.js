import { isMobileDevice } from '../colorUtils.js';
import { backupChunkRect } from '../engine/backupPool.js';
import { doesBoxIntersectSelection, applySelectionMaskToCtx, hasActivePaintMask } from './selection.js';

function drawChunkSliceToSmudge(smudgeCtx, srcCanvas, px, py, sSz, srcW, srcH) {
    if (!srcCanvas || srcW <= 0 || srcH <= 0 || sSz <= 0) return false;
    const sR = sSz * 0.5;
    const reqX0 = px - sR;
    const reqY0 = py - sR;
    const reqX1 = px + sR;
    const reqY1 = py + sR;

    const clipX0 = Math.max(0, reqX0);
    const clipY0 = Math.max(0, reqY0);
    const clipX1 = Math.min(srcW, reqX1);
    const clipY1 = Math.min(srcH, reqY1);
    const clipW = clipX1 - clipX0;
    const clipH = clipY1 - clipY0;
    if (clipW <= 0 || clipH <= 0) return false;

    const scale = 128.0 / sSz;
    const dx = (clipX0 - reqX0) * scale;
    const dy = (clipY0 - reqY0) * scale;
    const dw = clipW * scale;
    const dh = clipH * scale;
    smudgeCtx.drawImage(srcCanvas, clipX0, clipY0, clipW, clipH, dx, dy, dw, dh);
    return true;
}

function maskSmudgeCanvasWithTip(smudgeCtx, tip) {
    smudgeCtx.globalCompositeOperation = 'destination-in';
    smudgeCtx.globalAlpha = 1.0;
    if (tip) {
        smudgeCtx.drawImage(tip, 0, 0, 128, 128);
    } else {
        smudgeCtx.beginPath();
        smudgeCtx.arc(64, 64, 63, 0, Math.PI * 2);
        smudgeCtx.fill();
    }
}

export function paintSmudgeOnChunks(engine, stamps, affectedChunks, flow, opacity, tip) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const s of stamps) {
        const sR = Math.max(1, s.size * 0.5);
        const padR = sR * ((s.angle || 0) !== 0 ? 1.45 : 1.05);
        minX = Math.min(minX, s.x - padR);
        minY = Math.min(minY, s.y - padR);
        maxX = Math.max(maxX, s.x + padR);
        maxY = Math.max(maxY, s.y + padR);
    }
    minX = Math.floor(minX - 4);
    minY = Math.floor(minY - 4);
    maxX = Math.ceil(maxX + 4);
    maxY = Math.ceil(maxY + 4);
    const w = maxX - minX, h = maxY - minY;

    const hasSel = hasActivePaintMask(engine);
    if (w > 0 && h > 0) {
        if (hasSel && !doesBoxIntersectSelection(engine, minX, minY, maxX, maxY, 1)) {
            return;
        }
        if (!engine.segmentCanvas) {
            engine.segmentCanvas = document.createElement('canvas');
            engine.segmentCtx = engine.segmentCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
        }
        if (engine.segmentCanvas.width < w || engine.segmentCanvas.height < h) {
            engine.segmentCanvas.width = Math.max(engine.segmentCanvas.width, w + 128);
            engine.segmentCanvas.height = Math.max(engine.segmentCanvas.height, h + 128);
        }
        engine.segmentCtx.clearRect(0, 0, w, h);

        const scale = engine.isStatic ? (engine.dpiScale || 1) : 1;
        affectedChunks.forEach((group, id) => {
            const chunk = engine._getChunk(group.cx, group.cy);
            if (chunk) {
                const lx = engine.isStatic ? -engine.staticWidth / 2 : group.cx * engine.chunkSize;
                const ly = engine.isStatic ? -engine.staticHeight / 2 : group.cy * engine.chunkSize;

                engine.segmentCtx.drawImage(chunk.canvases[engine.activeLayer], lx - minX, ly - minY, chunk.width, chunk.height);

                if (engine.isDrawing) {
                    const rectPx = {
                        x: (minX - lx) * scale,
                        y: (minY - ly) * scale,
                        w: w * scale,
                        h: h * scale
                    };
                    backupChunkRect(engine, chunk, id, rectPx, { layer: engine.activeLayer });
                }
            }
        });

        if (hasSel) {
            const anyInside = applySelectionMaskToCtx(engine, engine.segmentCtx, minX, minY, 0, 0, w, h, 1, 'destination-in');
            if (!anyInside) return;
        }

        const sCtx = engine.segmentCtx;
        const brushOpac = (engine.brush && engine.brush.opacity !== undefined) ? engine.brush.opacity : 1.0;

        for (const s of stamps) {
            const px = s.x - minX, py = s.y - minY;
            const sSz = Math.max(2, s.size);
            const sR = sSz * 0.5;
            const effOpac = Math.max(
                0.01,
                Math.min(1.0, (s.opacity !== undefined) ? (s.opacity * brushOpac) : opacity)
            );
            const angle = s.angle || 0;

            if (engine.smudgeDirty) {
                sCtx.save();
                sCtx.translate(px, py);
                if (angle !== 0) sCtx.rotate(angle);
                // Higher flow + pressure opacity = more opaque smudge stamp.
                sCtx.globalAlpha = Math.min(1.0, flow * (engine.brush.smudgeFlowBoost ?? 10.0) * effOpac);
                sCtx.drawImage(engine.smudgeCanvas, -sR, -sR, sSz, sSz);
                sCtx.restore();

                if (hasSel) {
                    const padR = Math.ceil(sR * (angle !== 0 ? 1.45 : 1.05)) + 1;
                    const sx0 = Math.max(0, Math.floor(px - padR));
                    const sy0 = Math.max(0, Math.floor(py - padR));
                    const sx1 = Math.min(w, Math.ceil(px + padR));
                    const sy1 = Math.min(h, Math.ceil(py + padR));
                    const sw = sx1 - sx0;
                    const sh = sy1 - sy0;
                    if (sw > 0 && sh > 0) {
                        applySelectionMaskToCtx(engine, sCtx, minX + sx0, minY + sy0, sx0, sy0, sw, sh, 1, 'destination-in');
                    }
                }
            }

            engine.smudgeCtx.save();
            engine.smudgeCtx.clearRect(0, 0, 128, 128);

            if (engine.smudgeDirty) {
                // Previous smudge content
                engine.smudgeCtx.globalAlpha = 1.0;
                engine.smudgeCtx.drawImage(engine.smudgeCanvas, 0, 0);

                // Pickup from segment.
                const pickupMul = engine.brush.smudgePickup ?? 2.0;
                const pickUpAlpha = (0.3 + flow * 0.4 * pickupMul) * (1.1 - effOpac * 0.8);
                engine.smudgeCtx.globalAlpha = Math.max(0.0, Math.min(1.0, pickUpAlpha));
            } else {
                engine.smudgeCtx.globalAlpha = 1.0;
            }

            // 1. Pick up color from the segment aligned with stamp rotation & pressure size
            if (angle !== 0) {
                engine.smudgeCtx.save();
                engine.smudgeCtx.translate(64, 64);
                engine.smudgeCtx.rotate(-angle);
                engine.smudgeCtx.scale(128 / sSz, 128 / sSz);
                engine.smudgeCtx.drawImage(engine.segmentCanvas, -px, -py);
                engine.smudgeCtx.restore();
            } else {
                engine.smudgeCtx.drawImage(engine.segmentCanvas, px - sR, py - sR, sSz, sSz, 0, 0, 128, 128);
            }

            // 2. MASK the smudge content strictly with the brush tip shape
            maskSmudgeCanvasWithTip(engine.smudgeCtx, tip);

            engine.smudgeCtx.restore();
            engine.smudgeDirty = true;
        }

        affectedChunks.forEach((group, id) => {
            const chunk = engine._getChunk(group.cx, group.cy);
            if (chunk) {
                const lx = engine.isStatic ? -engine.staticWidth / 2 : group.cx * engine.chunkSize;
                const ly = engine.isStatic ? -engine.staticHeight / 2 : group.cy * engine.chunkSize;
                const chunkW = engine.isStatic ? engine.staticWidth : engine.chunkSize;
                const chunkH = engine.isStatic ? engine.staticHeight : engine.chunkSize;
                const iMinX = Math.max(lx, minX), iMinY = Math.max(ly, minY);
                const iMaxX = Math.min(lx + chunkW, maxX), iMaxY = Math.min(ly + chunkH, maxY);
                if (iMaxX > iMinX && iMaxY > iMinY) {
                    if (hasSel && !doesBoxIntersectSelection(engine, iMinX, iMinY, iMaxX, iMaxY, 1)) {
                        return;
                    }
                    const lCtx = chunk.ctxs[engine.activeLayer];
                    const layerSet = engine.layerSettings[engine.activeLayer];

                    lCtx.save();
                    if (layerSet && layerSet.alphaLock) {
                        lCtx.globalCompositeOperation = 'source-atop';
                        lCtx.drawImage(engine.segmentCanvas, iMinX - minX, iMinY - minY, iMaxX - iMinX, iMaxY - iMinY, iMinX - lx, iMinY - ly, iMaxX - iMinX, iMaxY - iMinY);
                    } else if (hasSel) {
                        const cwPx = chunk.canvases[engine.activeLayer].width;
                        const chPx = chunk.canvases[engine.activeLayer].height;
                        const px0 = Math.max(0, Math.floor((iMinX - lx) * scale));
                        const py0 = Math.max(0, Math.floor((iMinY - ly) * scale));
                        const px1 = Math.min(cwPx, Math.ceil((iMaxX - lx) * scale));
                        const py1 = Math.min(chPx, Math.ceil((iMaxY - ly) * scale));
                        const pw = px1 - px0;
                        const ph = py1 - py0;
                        if (pw > 0 && ph > 0) {
                            applySelectionMaskToCtx(engine, lCtx, lx + px0 / scale, ly + py0 / scale, px0, py0, pw, ph, scale, 'destination-out');
                        }
                        lCtx.globalCompositeOperation = 'source-over';
                        lCtx.drawImage(engine.segmentCanvas, iMinX - minX, iMinY - minY, iMaxX - iMinX, iMaxY - iMinY, iMinX - lx, iMinY - ly, iMaxX - iMinX, iMaxY - iMinY);
                    } else {
                        lCtx.clearRect(iMinX - lx, iMinY - ly, iMaxX - iMinX, iMaxY - iMinY);
                        lCtx.drawImage(engine.segmentCanvas, iMinX - minX, iMinY - minY, iMaxX - iMinX, iMaxY - iMinY, iMinX - lx, iMinY - ly, iMaxX - iMinX, iMaxY - iMinY);
                    }
                    lCtx.restore();
                    const dirtyRectPx = {
                        x: (iMinX - lx) * scale,
                        y: (iMinY - ly) * scale,
                        w: (iMaxX - iMinX) * scale,
                        h: (iMaxY - iMinY) * scale
                    };
                    engine._markDirty(id, engine.activeLayer, false, false, false, false, dirtyRectPx);
                    if (engine.gpuRenderer) {
                        engine.gpuRenderer.markChunkLayerDirty(chunk, engine.activeLayer, dirtyRectPx);
                    }
                }
            }
        });
    }
}

/**
 * Pre-warms the smudge stroke on pointerdown.
 * Respects pressure-scaled worldPos.size, samples intersecting chunks cleanly,
 * and masks immediately with the brush tip shape so Stamp #1 is never an oversized square.
 */
export function startSmudgeStroke(engine, worldPos, tip = null) {
    if (!engine || !worldPos) return;
    if (!engine.segmentCanvas) {
        engine.segmentCanvas = document.createElement('canvas');
        engine.segmentCtx = engine.segmentCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
    }
    const sz = Math.max(2, worldPos.size || engine.brush.size || 50);
    const sR = sz * 0.5;
    const hasSel = hasActivePaintMask(engine);
    if (hasSel && !doesBoxIntersectSelection(engine, worldPos.x - sR, worldPos.y - sR, worldPos.x + sR, worldPos.y + sR, 1)) {
        engine.smudgeDirty = false;
        return;
    }

    const sCX = engine.isStatic ? 0 : Math.floor((worldPos.x - sR) / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor((worldPos.x + sR) / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor((worldPos.y - sR) / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor((worldPos.y + sR) / engine.chunkSize);

    let sampledAny = false;
    engine.smudgeCtx.save();
    engine.smudgeCtx.clearRect(0, 0, 128, 128);
    engine.smudgeCtx.globalCompositeOperation = 'source-over';
    engine.smudgeCtx.globalAlpha = 1.0;

    const startScale = engine.isStatic ? (engine.dpiScale || 1) : 1;
    for (let cy = sCY; cy <= eCY; cy++) {
        for (let cx = sCX; cx <= eCX; cx++) {
            const chunk = engine._getChunk(cx, cy);
            if (!chunk) continue;
            const id = `${cx},${cy}`;
            const lx = engine.isStatic ? -engine.staticWidth / 2 : cx * engine.chunkSize;
            const ly = engine.isStatic ? -engine.staticHeight / 2 : cy * engine.chunkSize;
            if (engine.isDrawing) {
                const rectPx = {
                    x: (worldPos.x - sR - lx) * startScale,
                    y: (worldPos.y - sR - ly) * startScale,
                    w: sz * startScale,
                    h: sz * startScale
                };
                backupChunkRect(engine, chunk, id, rectPx, { layer: engine.activeLayer });
            }
            const px = worldPos.x - lx;
            const py = worldPos.y - ly;
            if (drawChunkSliceToSmudge(engine.smudgeCtx, chunk.canvases[engine.activeLayer], px, py, sz, chunk.width, chunk.height)) {
                sampledAny = true;
            }
        }
    }

    if (sampledAny && hasSel) {
        sampledAny = applySelectionMaskToCtx(
            engine,
            engine.smudgeCtx,
            worldPos.x - sR,
            worldPos.y - sR,
            0, 0, 128, 128,
            128 / sz,
            'destination-in'
        );
    }

    if (sampledAny) {
        maskSmudgeCanvasWithTip(engine.smudgeCtx, tip);
        engine.smudgeDirty = true;
    } else {
        engine.smudgeDirty = false;
    }
    engine.smudgeCtx.restore();
}
