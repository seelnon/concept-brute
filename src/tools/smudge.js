import { isMobileDevice, mixRgb255Ryb } from '../colorUtils.js';
import { GpuSmudgeSolver } from './smudgeGpu.js';
import { backupChunkRect } from '../engine/backupPool.js';
import {
  paintSmudgeOnChunks as paintBruteSmudgeChunks,
  startSmudgeStroke as startBruteSmudgeStroke
} from './bruteSmudge.js';
import {
  hasActivePaintMask,
  getActivePaintMaskBounds,
  doesBoxIntersectSelection,
  fillSelectionMaskForRect
} from './selection.js';

const TILE_SIZE = 256;
const SMUDGE_RES = 64;
const SMUDGE_MAX = SMUDGE_RES - 1;
const _smudgeMixTmp = new Float32Array(4);

function mixPremul01Ryb(prA, pgA, pbA, aA, prB, pgB, pbB, aB, t, outArr, outOff) {
  const outA = aA + (aB - aA) * t;
  if (outA <= 0.0035) {
    outArr[outOff] = 0;
    outArr[outOff + 1] = 0;
    outArr[outOff + 2] = 0;
    outArr[outOff + 3] = 0;
    return;
  }
  if (aA <= 0.0035) {
    outArr[outOff] = prB * t;
    outArr[outOff + 1] = pgB * t;
    outArr[outOff + 2] = pbB * t;
    outArr[outOff + 3] = outA;
    return;
  }
  if (aB <= 0.0035) {
    const invT = 1.0 - t;
    outArr[outOff] = prA * invT;
    outArr[outOff + 1] = pgA * invT;
    outArr[outOff + 2] = pbA * invT;
    outArr[outOff + 3] = outA;
    return;
  }
  let wB = (aB * t) / outA;
  if (wB < 0) wB = 0;
  else if (wB > 1) wB = 1;
  const sA = 255.0 / aA;
  const sB = 255.0 / aB;
  mixRgb255Ryb(prA * sA, pgA * sA, pbA * sA, prB * sB, pgB * sB, pbB * sB, wB, _smudgeMixTmp, 0);
  const scale = outA / 255.0;
  outArr[outOff] = _smudgeMixTmp[0] * scale;
  outArr[outOff + 1] = _smudgeMixTmp[1] * scale;
  outArr[outOff + 2] = _smudgeMixTmp[2] * scale;
  outArr[outOff + 3] = outA;
}

function getGpuSmudgeSolver(engine, opts = {}) {
  const gr = engine && engine.gpuRenderer;
  if (!gr || !gr.supported || gr._contextLost || !gr.gl || gr.gl.isContextLost()) return null;
  if (!gr.smudgeSolver) {
    gr.smudgeSolver = new GpuSmudgeSolver(gr, opts);
  } else if (!opts.deferCompile && !gr.smudgeSolver.ready) {
    gr.smudgeSolver.ensureReadySync();
  }
  if (opts.deferCompile) return gr.smudgeSolver;
  return gr.smudgeSolver.ready ? gr.smudgeSolver : null;
}

// Cached smudge buffers & reusable patch arrays (zero per-stamp GC churn)
let _tipWorkCanvas = null;
let _tipWorkCtx = null;
let _cachedTipRef = null;
let _cachedTipVer = -1;
let _cachedTipBlur = -1;
let _smudgeTipVersionCounter = 0;
const _tipMask = new Float32Array(SMUDGE_RES * SMUDGE_RES);

let _airTipCanvas = null;
let _airTipCtx = null;
let _airTipSrcRef = null;
let _airTipSrcVer = -1;
let _airTipBlurBucket = -1;

let _tileReadCanvas = null;
let _tileReadCtx = null;
let _outCanvas = null;
let _outCtx = null;
let _outImageData = null;
let _scratchW = 0;
let _scratchH = 0;

let _patchOrig = new Uint8ClampedArray(0);
let _patchSim = new Float32Array(0);
let _patchCov = new Float32Array(0);
let _patchSelMask = new Uint8Array(0);
const _tmpSample = new Float32Array(SMUDGE_RES * SMUDGE_RES * 4);
const _tmpSampleMask = new Uint8Array(SMUDGE_RES * SMUDGE_RES);

function ensureEngineSmudgeCanvas(engine) {
  if (!engine.smudgeCanvas) {
    engine.smudgeCanvas = document.createElement('canvas');
    engine.smudgeCanvas.width = 128;
    engine.smudgeCanvas.height = 128;
    engine.smudgeCtx = engine.smudgeCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
  } else if (!engine.smudgeCtx) {
    engine.smudgeCtx = engine.smudgeCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
  }
}

function getEffectiveSmudgeTip(tip, airbrush) {
  const ab = Math.max(0, Math.min(1, airbrush || 0));
  if (ab <= 0.005) return tip;

  const targetRef = tip || 'circle';
  const tipVer = tip ? (tip._tipVersion || 0) : 0;
  const blurBucket = Math.round(ab * 100);
  if (_airTipCanvas && _airTipSrcRef === targetRef && _airTipSrcVer === tipVer && _airTipBlurBucket === blurBucket) {
    return _airTipCanvas;
  }

  _airTipSrcRef = targetRef;
  _airTipSrcVer = tipVer;
  _airTipBlurBucket = blurBucket;

  if (!_airTipCanvas) {
    _airTipCanvas = document.createElement('canvas');
    _airTipCanvas.width = 128;
    _airTipCanvas.height = 128;
    _airTipCtx = _airTipCanvas.getContext('2d');
  }
  const ctx = _airTipCtx;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, 128, 128);

  if (tip && tip.width > 0 && tip.height > 0) {
    const pad = Math.round(ab * 12);
    const drawSz = Math.max(16, 128 - pad * 2);
    const blurPx = (ab * 11).toFixed(2);
    ctx.filter = `blur(${blurPx}px)`;
    ctx.drawImage(tip, pad, pad, drawSz, drawSz);
    ctx.filter = 'none';
  } else {
    const innerR = Math.max(0, 62 * (1 - ab * 0.92));
    const grad = ctx.createRadialGradient(64, 64, innerR, 64, 64, 63);
    grad.addColorStop(0, 'rgba(0,0,0,1)');
    grad.addColorStop(Math.max(0.15, 1 - ab * 0.55), `rgba(0,0,0,${(0.65 - ab * 0.35).toFixed(3)})`);
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
  }
  ctx.restore();
  _airTipCanvas._tipVersion = (_airTipCanvas._tipVersion || 0) + 1;
  return _airTipCanvas;
}

function ensureScratch(w, h) {
  if (!_outCanvas) {
    _outCanvas = document.createElement('canvas');
  }
  if (w > _scratchW || h > _scratchH) {
    const newW = Math.max(_scratchW, w + 64);
    const newH = Math.max(_scratchH, h + 64);
    _scratchW = newW;
    _scratchH = newH;

    _outCanvas.width = newW;
    _outCanvas.height = newH;
    _outCtx = _outCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
    _outImageData = _outCtx.createImageData(newW, newH);

    const len = newW * newH;
    _patchOrig = new Uint8ClampedArray(len * 4);
    _patchSim = new Float32Array(len * 4);
    _patchCov = new Float32Array(len);
    _patchSelMask = new Uint8Array(len);
  } else if (!_outCtx) {
    _outCtx = _outCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
    _outImageData = _outCtx.createImageData(_scratchW, _scratchH);
  }
}

function updateTipMaskCache(tip, airbrush = 0) {
  const blurBucket = Math.round(Math.max(0, Math.min(1, airbrush || 0)) * 100);
  const targetRef = tip || 'circle';
  const tipVer = tip ? (tip._tipVersion || 0) : 0;
  if (_cachedTipRef === targetRef && _cachedTipVer === tipVer && _cachedTipBlur === blurBucket) return;
  _cachedTipRef = targetRef;
  _cachedTipVer = tipVer;
  _cachedTipBlur = blurBucket;
  _smudgeTipVersionCounter++;

  if (tip && tip.width > 0 && tip.height > 0) {
    if (!_tipWorkCanvas) {
      _tipWorkCanvas = document.createElement('canvas');
      _tipWorkCanvas.width = SMUDGE_RES;
      _tipWorkCanvas.height = SMUDGE_RES;
      _tipWorkCtx = _tipWorkCanvas.getContext('2d', { willReadFrequently: true });
    }
    _tipWorkCtx.clearRect(0, 0, SMUDGE_RES, SMUDGE_RES);
    _tipWorkCtx.drawImage(tip, 0, 0, SMUDGE_RES, SMUDGE_RES);
    const data = _tipWorkCtx.getImageData(0, 0, SMUDGE_RES, SMUDGE_RES).data;
    for (let i = 0; i < SMUDGE_RES * SMUDGE_RES; i++) {
      _tipMask[i] = data[i * 4 + 3] / 255.0;
    }
  } else {
    const half = (SMUDGE_RES - 1) * 0.5;
    for (let y = 0; y < SMUDGE_RES; y++) {
      const dy = (y - half) / half;
      for (let x = 0; x < SMUDGE_RES; x++) {
        const dx = (x - half) / half;
        const d = Math.hypot(dx, dy);
        // Smooth radial falloff inside unit circle
        _tipMask[y * SMUDGE_RES + x] = d >= 1.0 ? 0.0 : Math.max(0.0, 1.0 - d * d);
      }
    }
  }
}

function sampleTipMask(fx, fy) {
  const x0 = fx | 0;
  const y0 = fy | 0;
  const x1 = x0 < SMUDGE_MAX ? x0 + 1 : x0;
  const y1 = y0 < SMUDGE_MAX ? y0 + 1 : y0;
  const tx = fx - x0;
  const ty = fy - y0;
  const r0 = y0 * SMUDGE_RES;
  const r1 = y1 * SMUDGE_RES;
  const v0 = _tipMask[r0 + x0] * (1.0 - tx) + _tipMask[r0 + x1] * tx;
  const v1 = _tipMask[r1 + x0] * (1.0 - tx) + _tipMask[r1 + x1] * tx;
  return v0 * (1.0 - ty) + v1 * ty;
}

function ensureChunkBackup(engine, chunk, cx, cy, rectPx = null) {
  const id = `${cx},${cy}`;
  backupChunkRect(engine, chunk, id, rectPx, { layer: engine.activeLayer, dirtyIsEmpty: false });
}

function ensureSmudgeTile(engine, tx, ty) {
  if (!engine.smudgeTiles) {
    engine.smudgeTiles = new Map();
  }
  const key = `${tx},${ty}`;
  let tile = engine.smudgeTiles.get(key);
  if (tile) return tile;

  if (!_tileReadCanvas) {
    _tileReadCanvas = document.createElement('canvas');
    _tileReadCanvas.width = TILE_SIZE;
    _tileReadCanvas.height = TILE_SIZE;
    _tileReadCtx = _tileReadCanvas.getContext('2d', isMobileDevice ? undefined : { willReadFrequently: true });
  }

  const wx = tx * TILE_SIZE;
  const wy = ty * TILE_SIZE;
  _tileReadCtx.clearRect(0, 0, TILE_SIZE, TILE_SIZE);
  let hasPixels = false;
  const layer = engine.activeLayer;

  if (engine.isStatic) {
    const chunk = engine._getChunk(0, 0);
    if (chunk) {
      const lx = -engine.staticWidth / 2;
      const ly = -engine.staticHeight / 2;
      const ox = Math.max(wx, lx);
      const oy = Math.max(wy, ly);
      const ox2 = Math.min(wx + TILE_SIZE, lx + chunk.width);
      const oy2 = Math.min(wy + TILE_SIZE, ly + chunk.height);
      const ow = ox2 - ox;
      const oh = oy2 - oy;
      if (ow > 0 && oh > 0) {
        ensureChunkBackup(engine, chunk, 0, 0);
        if (!chunk.isEmpty || !chunk.isEmpty[layer]) {
          _tileReadCtx.drawImage(chunk.canvases[layer], ox - lx, oy - ly, ow, oh, ox - wx, oy - wy, ow, oh);
          hasPixels = true;
        }
      }
    }
  } else {
    const sCX = Math.floor(wx / engine.chunkSize);
    const eCX = Math.floor((wx + TILE_SIZE - 1) / engine.chunkSize);
    const sCY = Math.floor(wy / engine.chunkSize);
    const eCY = Math.floor((wy + TILE_SIZE - 1) / engine.chunkSize);
    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const chunk = engine._getChunk(cx, cy);
        if (!chunk) continue;
        ensureChunkBackup(engine, chunk, cx, cy);
        if (chunk.isEmpty && chunk.isEmpty[layer]) continue;
        const lx = cx * engine.chunkSize;
        const ly = cy * engine.chunkSize;
        const ox = Math.max(wx, lx);
        const oy = Math.max(wy, ly);
        const ox2 = Math.min(wx + TILE_SIZE, lx + chunk.width);
        const oy2 = Math.min(wy + TILE_SIZE, ly + chunk.height);
        const ow = ox2 - ox;
        const oh = oy2 - oy;
        if (ow > 0 && oh > 0) {
          _tileReadCtx.drawImage(chunk.canvases[layer], ox - lx, oy - ly, ow, oh, ox - wx, oy - wy, ow, oh);
          hasPixels = true;
        }
      }
    }
  }

  const len = TILE_SIZE * TILE_SIZE;
  const orig = hasPixels
    ? new Uint8ClampedArray(_tileReadCtx.getImageData(0, 0, TILE_SIZE, TILE_SIZE).data)
    : new Uint8ClampedArray(len * 4);
  const sim = new Float32Array(len * 4);
  if (hasPixels) {
    for (let i = 0; i < len; i++) {
      const i4 = i * 4;
      const a = orig[i4 + 3] / 255.0;
      if (a > 0) {
        sim[i4] = (orig[i4] / 255.0) * a;
        sim[i4 + 1] = (orig[i4 + 1] / 255.0) * a;
        sim[i4 + 2] = (orig[i4 + 2] / 255.0) * a;
        sim[i4 + 3] = a;
      }
    }
  }
  const cov = new Float32Array(len);

  tile = { tx, ty, wx, wy, orig, sim, cov };
  engine.smudgeTiles.set(key, tile);
  return tile;
}

function readPatch(engine, boxX, boxY, boxW, boxH) {
  const tx0 = Math.floor(boxX / TILE_SIZE);
  const tx1 = Math.floor((boxX + boxW - 1) / TILE_SIZE);
  const ty0 = Math.floor(boxY / TILE_SIZE);
  const ty1 = Math.floor((boxY + boxH - 1) / TILE_SIZE);

  const totalPx = boxW * boxH;
  _patchOrig.fill(0, 0, totalPx * 4);
  _patchSim.fill(0, 0, totalPx * 4);
  _patchCov.fill(0, 0, totalPx);

  for (let tx = tx0; tx <= tx1; tx++) {
    for (let ty = ty0; ty <= ty1; ty++) {
      const tile = ensureSmudgeTile(engine, tx, ty);
      const ox = Math.max(boxX, tile.wx);
      const oy = Math.max(boxY, tile.wy);
      const ox2 = Math.min(boxX + boxW, tile.wx + TILE_SIZE);
      const oy2 = Math.min(boxY + boxH, tile.wy + TILE_SIZE);
      const ow = ox2 - ox;
      const oh = oy2 - oy;
      if (ow <= 0 || oh <= 0) continue;

      const srcX = ox - tile.wx;
      const srcY = oy - tile.wy;
      const dstX = ox - boxX;
      const dstY = oy - boxY;

      for (let row = 0; row < oh; row++) {
        const sOff = (srcY + row) * TILE_SIZE + srcX;
        const dOff = (dstY + row) * boxW + dstX;
        _patchOrig.set(tile.orig.subarray(sOff * 4, (sOff + ow) * 4), dOff * 4);
        _patchSim.set(tile.sim.subarray(sOff * 4, (sOff + ow) * 4), dOff * 4);
        _patchCov.set(tile.cov.subarray(sOff, sOff + ow), dOff);
      }
    }
  }
}

function writePatch(engine, boxX, boxY, boxW, boxH, alphaLock) {
  const tx0 = Math.floor(boxX / TILE_SIZE);
  const tx1 = Math.floor((boxX + boxW - 1) / TILE_SIZE);
  const ty0 = Math.floor(boxY / TILE_SIZE);
  const ty1 = Math.floor((boxY + boxH - 1) / TILE_SIZE);

  for (let tx = tx0; tx <= tx1; tx++) {
    for (let ty = ty0; ty <= ty1; ty++) {
      const tile = engine.smudgeTiles ? engine.smudgeTiles.get(`${tx},${ty}`) : null;
      if (!tile) continue;
      const ox = Math.max(boxX, tile.wx);
      const oy = Math.max(boxY, tile.wy);
      const ox2 = Math.min(boxX + boxW, tile.wx + TILE_SIZE);
      const oy2 = Math.min(boxY + boxH, tile.wy + TILE_SIZE);
      const ow = ox2 - ox;
      const oh = oy2 - oy;
      if (ow <= 0 || oh <= 0) continue;

      const srcX = ox - boxX;
      const srcY = oy - boxY;
      const dstX = ox - tile.wx;
      const dstY = oy - tile.wy;

      for (let row = 0; row < oh; row++) {
        const sOff = (srcY + row) * boxW + srcX;
        const dOff = (dstY + row) * TILE_SIZE + dstX;
        tile.sim.set(_patchSim.subarray(sOff * 4, (sOff + ow) * 4), dOff * 4);
        tile.cov.set(_patchCov.subarray(sOff, sOff + ow), dOff);
      }
    }
  }

  // Reconstruct straight RGBA into _outImageData blending pre-stroke orig -> simulated smudge by stroke opacity envelope (_patchCov)
  const dstPixels = _outImageData.data;
  for (let y = 0; y < boxH; y++) {
    const srcRow = y * boxW;
    const dstRow = y * _scratchW;
    for (let x = 0; x < boxW; x++) {
      const si = srcRow + x;
      const si4 = si * 4;
      const di4 = (dstRow + x) * 4;

      const c = _patchCov[si];
      if (c <= 0.0005) {
        dstPixels[di4] = _patchOrig[si4];
        dstPixels[di4 + 1] = _patchOrig[si4 + 1];
        dstPixels[di4 + 2] = _patchOrig[si4 + 2];
        dstPixels[di4 + 3] = _patchOrig[si4 + 3];
        continue;
      }

      const oa = _patchOrig[si4 + 3] / 255.0;
      const opr = (_patchOrig[si4] / 255.0) * oa;
      const opg = (_patchOrig[si4 + 1] / 255.0) * oa;
      const opb = (_patchOrig[si4 + 2] / 255.0) * oa;

      const invC = 1.0 - c;
      const spr = _patchSim[si4];
      const spg = _patchSim[si4 + 1];
      const spb = _patchSim[si4 + 2];
      const sa = _patchSim[si4 + 3];

      let outPR, outPG, outPB, outA;
      if (engine.physicalColorMix !== false) {
        mixPremul01Ryb(opr, opg, opb, oa, spr, spg, spb, sa, c, _smudgeMixTmp, 0);
        outPR = _smudgeMixTmp[0];
        outPG = _smudgeMixTmp[1];
        outPB = _smudgeMixTmp[2];
        outA = _smudgeMixTmp[3];
      } else {
        outPR = opr * invC + spr * c;
        outPG = opg * invC + spg * c;
        outPB = opb * invC + spb * c;
        outA = oa * invC + sa * c;
      }

      if (alphaLock) {
        if (oa <= 0.003) {
          outPR = 0; outPG = 0; outPB = 0; outA = 0;
        } else {
          const ratio = outA > 0.003 ? (oa / outA) : 0;
          outPR = Math.min(oa, Math.max(0, outPR * ratio));
          outPG = Math.min(oa, Math.max(0, outPG * ratio));
          outPB = Math.min(oa, Math.max(0, outPB * ratio));
          outA = oa;
        }
      }

      if (outA <= 0.0035) {
        dstPixels[di4] = 0;
        dstPixels[di4 + 1] = 0;
        dstPixels[di4 + 2] = 0;
        dstPixels[di4 + 3] = 0;
      } else {
        const invA = 255.0 / outA;
        dstPixels[di4] = Math.min(255, Math.max(0, (outPR * invA + 0.5) | 0));
        dstPixels[di4 + 1] = Math.min(255, Math.max(0, (outPG * invA + 0.5) | 0));
        dstPixels[di4 + 2] = Math.min(255, Math.max(0, (outPB * invA + 0.5) | 0));
        dstPixels[di4 + 3] = Math.min(255, Math.max(0, (outA * 255.0 + 0.5) | 0));
      }
    }
  }

  _outCtx.putImageData(_outImageData, 0, 0, 0, 0, boxW, boxH);

  const layer = engine.activeLayer;
  const sCX = engine.isStatic ? 0 : Math.floor(boxX / engine.chunkSize);
  const eCX = engine.isStatic ? 0 : Math.floor((boxX + boxW - 1) / engine.chunkSize);
  const sCY = engine.isStatic ? 0 : Math.floor(boxY / engine.chunkSize);
  const eCY = engine.isStatic ? 0 : Math.floor((boxY + boxH - 1) / engine.chunkSize);

  for (let cx = sCX; cx <= eCX; cx++) {
    for (let cy = sCY; cy <= eCY; cy++) {
      const chunk = engine._getChunk(cx, cy);
      if (!chunk) continue;

      const lx = engine.isStatic ? -engine.staticWidth / 2 : cx * engine.chunkSize;
      const ly = engine.isStatic ? -engine.staticHeight / 2 : cy * engine.chunkSize;
      const ox = Math.max(boxX, lx);
      const oy = Math.max(boxY, ly);
      const ox2 = Math.min(boxX + boxW, lx + chunk.width);
      const oy2 = Math.min(boxY + boxH, ly + chunk.height);
      const ow = ox2 - ox;
      const oh = oy2 - oy;
      if (ow <= 0 || oh <= 0) continue;

      const scale = engine.isStatic ? (engine.dpiScale || 1.0) : 1.0;
      const pxX = Math.max(0, Math.floor((ox - lx) * scale));
      const pxY = Math.max(0, Math.floor((oy - ly) * scale));
      const pxW = Math.min(chunk.canvases[layer].width - pxX, Math.ceil(ow * scale));
      const pxH = Math.min(chunk.canvases[layer].height - pxY, Math.ceil(oh * scale));
      const dirtyRectPx = (pxW > 0 && pxH > 0) ? { x: pxX, y: pxY, w: pxW, h: pxH } : null;
      ensureChunkBackup(engine, chunk, cx, cy, dirtyRectPx);

      const srcX = ox - boxX;
      const srcY = oy - boxY;
      const dstX = ox - lx;
      const dstY = oy - ly;

      const lCtx = chunk.ctxs[layer];
      lCtx.save();
      lCtx.beginPath();
      lCtx.rect(0, 0, chunk.width, chunk.height);
      lCtx.clip();
      if (alphaLock) {
        lCtx.globalCompositeOperation = 'source-atop';
      } else {
        lCtx.clearRect(dstX, dstY, ow, oh);
        lCtx.globalCompositeOperation = 'source-over';
      }
      lCtx.drawImage(_outCanvas, srcX, srcY, ow, oh, dstX, dstY, ow, oh);
      lCtx.restore();

      if (chunk.isEmpty) chunk.isEmpty[layer] = false;
      const id = `${cx},${cy}`;
      engine._markDirty(id, layer, false, false, false, false, dirtyRectPx);

      if (engine.gpuRenderer) {
        if (typeof engine.gpuRenderer.updateChunkTextureSubRegion === 'function') {
          if (pxW > 0 && pxH > 0) {
            const subImg = lCtx.getImageData(pxX, pxY, pxW, pxH);
            engine.gpuRenderer.updateChunkTextureSubRegion(chunk, layer, pxX, pxY, pxW, pxH, subImg);
          }
        } else {
          engine.gpuRenderer.markChunkLayerDirty(chunk, layer, dirtyRectPx);
        }
      }
    }
  }
}

function samplePatchSimBilinear(boxW, boxH, fx, fy, outIdx) {
  const cx = fx < 0 ? 0 : (fx > boxW - 1.001 ? boxW - 1.001 : fx);
  const cy = fy < 0 ? 0 : (fy > boxH - 1.001 ? boxH - 1.001 : fy);
  const ix = cx | 0;
  const iy = cy | 0;
  const tx = cx - ix;
  const ty = cy - iy;
  const i00 = (iy * boxW + ix) * 4;
  const i10 = i00 + 4;
  const i01 = i00 + boxW * 4;
  const i11 = i01 + 4;
  const w00 = (1.0 - tx) * (1.0 - ty);
  const w10 = tx * (1.0 - ty);
  const w01 = (1.0 - tx) * ty;
  const w11 = tx * ty;

  _tmpSample[outIdx] = _patchSim[i00] * w00 + _patchSim[i10] * w10 + _patchSim[i01] * w01 + _patchSim[i11] * w11;
  _tmpSample[outIdx + 1] = _patchSim[i00 + 1] * w00 + _patchSim[i10 + 1] * w10 + _patchSim[i01 + 1] * w01 + _patchSim[i11 + 1] * w11;
  _tmpSample[outIdx + 2] = _patchSim[i00 + 2] * w00 + _patchSim[i10 + 2] * w10 + _patchSim[i01 + 2] * w01 + _patchSim[i11 + 2] * w11;
  _tmpSample[outIdx + 3] = _patchSim[i00 + 3] * w00 + _patchSim[i10 + 3] * w10 + _patchSim[i01 + 3] * w01 + _patchSim[i11 + 3] * w11;
}

export function ensureSmudgeBuffers(engine) {
  if (!engine.smudgeBuf) {
    engine.smudgeBuf = new Float32Array(SMUDGE_RES * SMUDGE_RES * 4);
    engine.smudgeDirty = false;
  }
}

export function warmSmudgeSolver(engine) {
  if (!engine) return null;
  ensureSmudgeBuffers(engine);
  const airbrush = (engine.brush && engine.brush.airbrush) || 0;
  const effectiveTip = getEffectiveSmudgeTip(engine.brush?.tip, airbrush);
  updateTipMaskCache(effectiveTip, airbrush);
  const solver = getGpuSmudgeSolver(engine);
  if (solver && solver.prewarmPipelines) {
    solver.prewarmPipelines(engine, _tipMask, _smudgeTipVersionCounter);
  }
  if (engine.gpuRenderer?.sumiSolver?.ready && typeof engine.gpuRenderer.sumiSolver.prewarmPipelines === 'function') {
    engine.gpuRenderer.sumiSolver.prewarmPipelines(engine);
  }
  return solver;
}

export async function warmSmudgeSolverAsync(engine, opts = {}) {
  if (!engine) return null;
  ensureSmudgeBuffers(engine);
  const airbrush = (engine.brush && engine.brush.airbrush) || 0;
  const effectiveTip = getEffectiveSmudgeTip(engine.brush?.tip, airbrush);
  updateTipMaskCache(effectiveTip, airbrush);
  const solver = getGpuSmudgeSolver(engine, { deferCompile: true });
  if (!solver) return null;
  const ready = await solver.ensureReadyAsync(opts);
  if (!ready || opts.shouldAbort?.()) return null;
  await solver.prewarmPipelinesAsync(engine, _tipMask, _smudgeTipVersionCounter, opts);
  if (opts.shouldAbort?.()) return solver;
  const sumi = engine.gpuRenderer?.sumiSolver;
  if (sumi?.ready && typeof sumi.prewarmPipelinesAsync === 'function') {
    await sumi.prewarmPipelinesAsync(engine, opts);
  }
  return solver;
}

export function paintSmudgeOnChunks(engine, stamps, affectedChunks, flow, opacity, tip) {
  if (!stamps || stamps.length === 0) return;
  if (opacity <= 0.001 || flow <= 0.001) return;

  const airbrush = (engine.brush && engine.brush.airbrush) || 0;
  const effectiveTip = airbrush > 0.005 ? getEffectiveSmudgeTip(tip, airbrush) : tip;
  updateTipMaskCache(effectiveTip, airbrush);

  const flowBoost = engine.brush.smudgeFlowBoost !== undefined ? engine.brush.smudgeFlowBoost : 1.0;
  const pickupSetting = engine.brush.smudgePickup !== undefined ? engine.brush.smudgePickup : 2.0;
  const rawStrength = Math.max(0.0, Math.min(1.0, flow * flowBoost));
  const depositBase = rawStrength > 0.001
    ? Math.min(0.95, 1.0 - Math.pow(1.0 - Math.min(0.98, rawStrength * 0.88), 0.35))
    : 0.0;
  const pickupNorm = Math.max(0.0, Math.min(1.0, pickupSetting / 4.0));
  const pickupDecayCurve = Math.pow(1.0 - pickupNorm, 2.2);
  const pickupBase = Math.max(0.015, Math.min(0.85, 0.015 + pickupDecayCurve * 0.80));
  const effOpacity = Math.max(0.0, Math.min(1.0, opacity));

  const useBrute = (engine._useBruteSmudge !== undefined)
    ? engine._useBruteSmudge
    : !!(engine.brush && engine.brush.smudgeAlpha === false);
  if (useBrute) {
    if (engine.perfMonitor) {
      engine.perfMonitor.markPhase('smudge_step', { stamps: stamps.length, chunks: affectedChunks ? affectedChunks.size : 1, brute: true });
    }
    ensureEngineSmudgeCanvas(engine);
    if (engine.gpuRenderer?.sumiSolver?.stepPassiveSmudge) {
      engine.gpuRenderer.sumiSolver.stepPassiveSmudge(engine, stamps, depositBase, pickupBase, effOpacity);
    }
    paintBruteSmudgeChunks(engine, stamps, affectedChunks, flow, opacity, effectiveTip);
    return;
  }

  if (engine.perfMonitor) {
    engine.perfMonitor.markPhase('smudge_step', { stamps: stamps.length, chunks: affectedChunks ? affectedChunks.size : 1 });
  }

  ensureSmudgeBuffers(engine);

  if (engine.gpuRenderer?.sumiSolver?.stepPassiveSmudge) {
    engine.gpuRenderer.sumiSolver.stepPassiveSmudge(engine, stamps, depositBase, pickupBase, effOpacity);
  }

  if (engine.useGpuSmudge) {
    const solver = getGpuSmudgeSolver(engine);
    if (solver && solver.active) {
      solver.stepStamps(engine, stamps, depositBase, pickupBase, effOpacity, pickupNorm);
      return;
    }
  }

  const hasSel = hasActivePaintMask(engine);
  const selBounds = hasSel ? getActivePaintMaskBounds(engine) : null;
  if (hasSel && selBounds && selBounds.empty) return;

  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const s of stamps) {
    const sR = Math.max(2, s.size * 0.5);
    const sx0 = s.x - sR;
    const sy0 = s.y - sR;
    const sx1 = s.x + sR;
    const sy1 = s.y + sR;
    if (selBounds && (sx1 <= selBounds.minX || sx0 >= selBounds.maxX || sy1 <= selBounds.minY || sy0 >= selBounds.maxY)) {
      continue;
    }
    minX = Math.min(minX, sx0);
    minY = Math.min(minY, sy0);
    maxX = Math.max(maxX, sx1);
    maxY = Math.max(maxY, sy1);
  }
  if (!Number.isFinite(minX)) return;

  const boxX = Math.floor(minX - 2);
  const boxY = Math.floor(minY - 2);
  const boxW = Math.ceil(maxX + 2) - boxX;
  const boxH = Math.ceil(maxY + 2) - boxY;
  if (boxW <= 0 || boxH <= 0) return;
  if (hasSel && !doesBoxIntersectSelection(engine, boxX, boxY, boxX + boxW, boxY + boxH, 1)) return;

  ensureScratch(boxW, boxH);
  if (hasSel) {
    const anyInside = fillSelectionMaskForRect(engine, boxX, boxY, boxW, boxH, _patchSelMask);
    if (!anyInside) return;
  }
  readPatch(engine, boxX, boxY, boxW, boxH);

  const layerSet = engine.layerSettings ? engine.layerSettings[engine.activeLayer] : null;
  const alphaLock = !!(layerSet && layerSet.alphaLock);

  const buf = engine.smudgeBuf;

  for (const s of stamps) {
    const sR = Math.max(2.0, s.size * 0.5);
    if (selBounds && (s.x + sR <= selBounds.minX || s.x - sR >= selBounds.maxX || s.y + sR <= selBounds.minY || s.y - sR >= selBounds.maxY)) {
      continue;
    }
    const invR = 1.0 / sR;
    const locX = s.x - boxX;
    const locY = s.y - boxY;
    const angle = s.angle || 0.0;
    const cosFwd = Math.cos(angle);
    const sinFwd = Math.sin(angle);
    const cosInv = cosFwd;
    const sinInv = -sinFwd;

    // 1. Sample pre-deposit patch pixels across the 64x64 brush buffer (fixed O(4096) cost)
    const halfGrid = SMUDGE_MAX * 0.5;
    let anySampleInSel = !hasSel;
    for (let gy = 0; gy < SMUDGE_RES; gy++) {
      const ny = (gy - halfGrid) / halfGrid;
      const ly = ny * sR;
      for (let gx = 0; gx < SMUDGE_RES; gx++) {
        const nx = (gx - halfGrid) / halfGrid;
        const lx = nx * sR;
        const wx = locX + (lx * cosFwd - ly * sinFwd);
        const wy = locY + (lx * sinFwd + ly * cosFwd);
        const sampleIdx = gy * SMUDGE_RES + gx;
        const i4 = sampleIdx * 4;
        if (hasSel) {
          const ix = Math.round(wx - 0.5);
          const iy = Math.round(wy - 0.5);
          const inMask = (ix >= 0 && iy >= 0 && ix < boxW && iy < boxH && _patchSelMask[iy * boxW + ix] === 1) ? 1 : 0;
          _tmpSampleMask[sampleIdx] = inMask;
          if (!inMask) {
            _tmpSample[i4] = 0;
            _tmpSample[i4 + 1] = 0;
            _tmpSample[i4 + 2] = 0;
            _tmpSample[i4 + 3] = 0;
            continue;
          }
          anySampleInSel = true;
        }
        samplePatchSimBilinear(boxW, boxH, wx - 0.5, wy - 0.5, i4);
      }
    }

    // 2. Deposit carried smudge buffer onto simulation patch via convex premultiplied LERP (zero alpha compounding!)
    if (engine.smudgeDirty && depositBase > 0.001) {
      const boundR = Math.ceil(sR * (angle === 0 ? 1.0 : 1.42)) + 1;
      const x0 = Math.max(0, Math.floor(locX - boundR));
      const y0 = Math.max(0, Math.floor(locY - boundR));
      const x1 = Math.min(boxW - 1, Math.ceil(locX + boundR));
      const y1 = Math.min(boxH - 1, Math.ceil(locY + boundR));

      for (let py = y0; py <= y1; py++) {
        const dy = py + 0.5 - locY;
        const rowOff = py * boxW;
        for (let px = x0; px <= x1; px++) {
          const si = rowOff + px;
          if (hasSel && _patchSelMask[si] === 0) continue;

          const dx = px + 0.5 - locX;
          const lx = dx * cosInv - dy * sinInv;
          const ly = dx * sinInv + dy * cosInv;
          const nx = lx * invR;
          const ny = ly * invR;
          if (nx <= -1.0 || nx >= 1.0 || ny <= -1.0 || ny >= 1.0) continue;

          const fu = (nx + 1.0) * 0.5 * SMUDGE_MAX;
          const fv = (ny + 1.0) * 0.5 * SMUDGE_MAX;
          const mask = sampleTipMask(fu, fv);
          if (mask <= 0.002) continue;

          // Bilinear sample carried smudge buffer
          const bx0 = fu | 0;
          const by0 = fv | 0;
          const bx1 = bx0 < SMUDGE_MAX ? bx0 + 1 : bx0;
          const by1 = by0 < SMUDGE_MAX ? by0 + 1 : by0;
          const tx = fu - bx0;
          const ty = fv - by0;
          const b00 = (by0 * SMUDGE_RES + bx0) * 4;
          const b10 = (by0 * SMUDGE_RES + bx1) * 4;
          const b01 = (by1 * SMUDGE_RES + bx0) * 4;
          const b11 = (by1 * SMUDGE_RES + bx1) * 4;
          const bw00 = (1.0 - tx) * (1.0 - ty);
          const bw10 = tx * (1.0 - ty);
          const bw01 = (1.0 - tx) * ty;
          const bw11 = tx * ty;

          const bPR = buf[b00] * bw00 + buf[b10] * bw10 + buf[b01] * bw01 + buf[b11] * bw11;
          const bPG = buf[b00 + 1] * bw00 + buf[b10 + 1] * bw10 + buf[b01 + 1] * bw01 + buf[b11 + 1] * bw11;
          const bPB = buf[b00 + 2] * bw00 + buf[b10 + 2] * bw10 + buf[b01 + 2] * bw01 + buf[b11 + 2] * bw11;
          const bA = buf[b00 + 3] * bw00 + buf[b10 + 3] * bw10 + buf[b01 + 3] * bw01 + buf[b11 + 3] * bw11;

          const si4 = si * 4;
          const w = depositBase * mask;
          const invW = 1.0 - w;
          const physMix = (engine.physicalColorMix !== false);

          if (alphaLock) {
            const dstA = _patchSim[si4 + 3];
            if (dstA > 0.003 && bA > 0.006) {
              const sD = 255.0 / dstA;
              const sB = 255.0 / bA;
              const bTrust = bA >= 0.035 ? 1.0 : Math.max(0.0, Math.min(1.0, (bA - 0.006) / 0.029));
              const wEff = w * bTrust;
              if (physMix) {
                mixRgb255Ryb(
                  _patchSim[si4] * sD, _patchSim[si4 + 1] * sD, _patchSim[si4 + 2] * sD,
                  bPR * sB, bPG * sB, bPB * sB,
                  wEff, _smudgeMixTmp, 0
                );
                const scaleD = dstA / 255.0;
                _patchSim[si4] = _smudgeMixTmp[0] * scaleD;
                _patchSim[si4 + 1] = _smudgeMixTmp[1] * scaleD;
                _patchSim[si4 + 2] = _smudgeMixTmp[2] * scaleD;
              } else {
                const invWEff = 1.0 - wEff;
                const dr = _patchSim[si4] / dstA;
                const dg = _patchSim[si4 + 1] / dstA;
                const db = _patchSim[si4 + 2] / dstA;
                const br = bPR / bA;
                const bg = bPG / bA;
                const bb = bPB / bA;
                _patchSim[si4] = (dr * invWEff + br * wEff) * dstA;
                _patchSim[si4 + 1] = (dg * invWEff + bg * wEff) * dstA;
                _patchSim[si4 + 2] = (db * invWEff + bb * wEff) * dstA;
              }
            }
          } else if (physMix) {
            mixPremul01Ryb(
              _patchSim[si4], _patchSim[si4 + 1], _patchSim[si4 + 2], _patchSim[si4 + 3],
              bPR, bPG, bPB, bA, w, _patchSim, si4
            );
          } else {
            _patchSim[si4] = _patchSim[si4] * invW + bPR * w;
            _patchSim[si4 + 1] = _patchSim[si4 + 1] * invW + bPG * w;
            _patchSim[si4 + 2] = _patchSim[si4 + 2] * invW + bPB * w;
            _patchSim[si4 + 3] = _patchSim[si4 + 3] * invW + bA * w;
          }

          const covTarget = effOpacity * mask;
          if (covTarget > _patchCov[si]) {
            _patchCov[si] = covTarget;
          }
        }
      }
    }

    // 3. Pick up pre-deposit canvas color into carried smudge buffer
    if (!engine.smudgeDirty) {
      if (anySampleInSel) {
        if (hasSel) {
          const cix = Math.round(locX - 0.5);
          const ciy = Math.round(locY - 0.5);
          const centerIn = (cix >= 0 && ciy >= 0 && cix < boxW && ciy < boxH && _patchSelMask[ciy * boxW + cix] === 1);
          if (centerIn) {
            const cOff = (ciy * boxW + cix) * 4;
            const cr = _patchSim[cOff], cg = _patchSim[cOff + 1], cb = _patchSim[cOff + 2], ca = _patchSim[cOff + 3];
            for (let i = 0; i < SMUDGE_RES * SMUDGE_RES; i++) {
              const i4 = i * 4;
              if (_tmpSampleMask[i]) {
                buf[i4] = _tmpSample[i4];
                buf[i4 + 1] = _tmpSample[i4 + 1];
                buf[i4 + 2] = _tmpSample[i4 + 2];
                buf[i4 + 3] = _tmpSample[i4 + 3];
              } else {
                buf[i4] = cr;
                buf[i4 + 1] = cg;
                buf[i4 + 2] = cb;
                buf[i4 + 3] = ca;
              }
            }
          } else {
            buf.set(_tmpSample);
          }
        } else {
          buf.set(_tmpSample);
        }
        engine.smudgeDirty = true;
      }
    } else if ((pickupBase > 0.001 || pickupNorm > 0.001) && anySampleInSel) {
      const physMix = (engine.physicalColorMix !== false);
      for (let i = 0; i < SMUDGE_RES * SMUDGE_RES; i++) {
        if (hasSel && _tmpSampleMask[i] === 0) continue;
        const mask = _tipMask[i];
        if (mask <= 0.002) continue;
        const i4 = i * 4;
        const sampA = _tmpSample[i4 + 3];
        const prevA = buf[i4 + 3];
        const baseP = pickupBase * (0.25 + 0.75 * mask);
        const grabBoost = sampA > prevA
          ? pickupNorm * 0.28 * Math.max(0.0, Math.min(1.0, (sampA - prevA) / 0.25))
          : 0.0;
        const p = Math.min(1.0, Math.max(baseP, grabBoost));
        if (physMix) {
          mixPremul01Ryb(
            buf[i4], buf[i4 + 1], buf[i4 + 2], buf[i4 + 3],
            _tmpSample[i4], _tmpSample[i4 + 1], _tmpSample[i4 + 2], _tmpSample[i4 + 3],
            p, buf, i4
          );
        } else {
          const invP = 1.0 - p;
          buf[i4] = buf[i4] * invP + _tmpSample[i4] * p;
          buf[i4 + 1] = buf[i4 + 1] * invP + _tmpSample[i4 + 1] * p;
          buf[i4 + 2] = buf[i4 + 2] * invP + _tmpSample[i4 + 2] * p;
          buf[i4 + 3] = buf[i4 + 3] * invP + _tmpSample[i4 + 3] * p;
        }
      }
    }
  }

  writePatch(engine, boxX, boxY, boxW, boxH, alphaLock);
}

/**
 * Pre-warms the smudge stroke on pointerdown.
 * Samples initial premultiplied RGBA at worldPos without inflating alpha.
 */
export function startSmudgeStroke(engine, worldPos) {
  const useBrute = !!(engine && engine.brush && engine.brush.smudgeAlpha === false);
  engine._useBruteSmudge = useBrute;

  const airbrush = (engine.brush && engine.brush.airbrush) || 0;
  const effectiveTip = airbrush > 0.005 ? getEffectiveSmudgeTip(engine.brush.tip, airbrush) : engine.brush.tip;
  updateTipMaskCache(effectiveTip, airbrush);

  if (useBrute) {
    ensureEngineSmudgeCanvas(engine);
    engine.smudgeDirty = false;
    engine.useGpuSmudge = false;
    if (engine.gpuRenderer?.sumiSolver?.beginPassiveSmudge) {
      engine.gpuRenderer.sumiSolver.beginPassiveSmudge(engine, worldPos, _tipMask, _smudgeTipVersionCounter);
    }
    startBruteSmudgeStroke(engine, worldPos, effectiveTip);
    return;
  }

  ensureSmudgeBuffers(engine);
  if (engine.smudgeTiles) {
    engine.smudgeTiles.clear();
  } else {
    engine.smudgeTiles = new Map();
  }
  engine.smudgeDirty = false;
  engine.smudgeBuf.fill(0);
  engine.useGpuSmudge = false;

  if (engine.gpuRenderer?.sumiSolver?.beginPassiveSmudge) {
    engine.gpuRenderer.sumiSolver.beginPassiveSmudge(engine, worldPos, _tipMask, _smudgeTipVersionCounter);
  }

  const solver = getGpuSmudgeSolver(engine);
  if (solver && solver.beginStroke(engine, worldPos, _tipMask, _smudgeTipVersionCounter)) {
    engine.useGpuSmudge = true;
    engine.smudgeDirty = true;
    return;
  }

  if (engine.gpuRenderer?.commitQueue?.hasPending?.()) {
    engine.gpuRenderer.commitQueue.flush(engine);
  }

  const sz = worldPos.size || engine.brush.size || 50;
  const sR = Math.max(2.0, sz * 0.5);
  const boxX = Math.floor(worldPos.x - sR - 2);
  const boxY = Math.floor(worldPos.y - sR - 2);
  const boxW = Math.ceil(worldPos.x + sR + 2) - boxX;
  const boxH = Math.ceil(worldPos.y + sR + 2) - boxY;
  if (boxW <= 0 || boxH <= 0) return;

  const hasSel = hasActivePaintMask(engine);
  if (hasSel && !doesBoxIntersectSelection(engine, boxX, boxY, boxX + boxW, boxY + boxH, 1)) return;

  ensureScratch(boxW, boxH);
  if (hasSel) {
    const anyInside = fillSelectionMaskForRect(engine, boxX, boxY, boxW, boxH, _patchSelMask);
    if (!anyInside) return;
  }
  readPatch(engine, boxX, boxY, boxW, boxH);

  const locX = worldPos.x - boxX;
  const locY = worldPos.y - boxY;
  const halfGrid = SMUDGE_MAX * 0.5;
  const buf = engine.smudgeBuf;
  let anyInsideSample = !hasSel;
  for (let gy = 0; gy < SMUDGE_RES; gy++) {
    const ny = (gy - halfGrid) / halfGrid;
    const wy = locY + ny * sR - 0.5;
    for (let gx = 0; gx < SMUDGE_RES; gx++) {
      const nx = (gx - halfGrid) / halfGrid;
      const wx = locX + nx * sR - 0.5;
      const idx = gy * SMUDGE_RES + gx;
      const i4 = idx * 4;
      if (hasSel) {
        const ix = Math.round(wx);
        const iy = Math.round(wy);
        const inMask = (ix >= 0 && iy >= 0 && ix < boxW && iy < boxH && _patchSelMask[iy * boxW + ix] === 1) ? 1 : 0;
        _tmpSampleMask[idx] = inMask;
        if (!inMask) {
          buf[i4] = 0;
          buf[i4 + 1] = 0;
          buf[i4 + 2] = 0;
          buf[i4 + 3] = 0;
          continue;
        }
        anyInsideSample = true;
      }
      samplePatchSimBilinear(boxW, boxH, wx, wy, i4);
      buf[i4] = _tmpSample[i4];
      buf[i4 + 1] = _tmpSample[i4 + 1];
      buf[i4 + 2] = _tmpSample[i4 + 2];
      buf[i4 + 3] = _tmpSample[i4 + 3];
    }
  }
  if (!anyInsideSample) return;
  if (hasSel) {
    const cix = Math.round(locX - 0.5);
    const ciy = Math.round(locY - 0.5);
    if (cix >= 0 && ciy >= 0 && cix < boxW && ciy < boxH && _patchSelMask[ciy * boxW + cix] === 1) {
      const cOff = (ciy * boxW + cix) * 4;
      const cr = _patchSim[cOff], cg = _patchSim[cOff + 1], cb = _patchSim[cOff + 2], ca = _patchSim[cOff + 3];
      for (let i = 0; i < SMUDGE_RES * SMUDGE_RES; i++) {
        if (!_tmpSampleMask[i]) {
          const i4 = i * 4;
          buf[i4] = cr;
          buf[i4 + 1] = cg;
          buf[i4 + 2] = cb;
          buf[i4 + 3] = ca;
        }
      }
    }
  }
  engine.smudgeDirty = true;
}

export function endSmudgeStroke(engine) {
  if (engine && engine._useBruteSmudge && engine.smudgeCtx) {
    engine.smudgeCtx.clearRect(0, 0, 128, 128);
  }
  if (engine && engine.useGpuSmudge) {
    const solver = engine.gpuRenderer && engine.gpuRenderer.smudgeSolver;
    if (solver) {
      solver.endStroke(engine);
    }
    engine.useGpuSmudge = false;
  }
  if (engine && engine.gpuRenderer?.sumiSolver?.endPassiveSmudge) {
    engine.gpuRenderer.sumiSolver.endPassiveSmudge(engine);
  }
  if (engine && engine.smudgeTiles) {
    engine.smudgeTiles.clear();
  }
  if (engine) {
    engine.smudgeDirty = false;
    engine._useBruteSmudge = undefined;
  }
}

export function cancelSmudgeStroke(engine) {
  if (!engine) return;
  if (engine._useBruteSmudge && engine.smudgeCtx) {
    engine.smudgeCtx.clearRect(0, 0, 128, 128);
  }
  if (engine.useGpuSmudge) {
    const solver = engine.gpuRenderer && engine.gpuRenderer.smudgeSolver;
    if (solver && typeof solver.cancel === 'function') {
      solver.cancel(engine);
    }
    engine.useGpuSmudge = false;
  }
  if (engine.gpuRenderer?.sumiSolver?.cancelPassiveSmudge) {
    engine.gpuRenderer.sumiSolver.cancelPassiveSmudge(engine);
  }
  if (engine.smudgeTiles) {
    engine.smudgeTiles.clear();
  }
  engine.smudgeDirty = false;
  engine._useBruteSmudge = undefined;
}

export function flushSmudgeCaches(engine = null) {
  cancelSmudgeStroke(engine);
  if (engine) {
    if (engine.smudgeCanvas) {
      engine.smudgeCanvas.width = 0;
      engine.smudgeCanvas.height = 0;
      engine.smudgeCanvas = null;
      engine.smudgeCtx = null;
    }
    engine.smudgeBuf = null;
  }
  if (_tileReadCanvas) { _tileReadCanvas.width = 0; _tileReadCanvas.height = 0; _tileReadCanvas = null; _tileReadCtx = null; }
  if (_outCanvas) { _outCanvas.width = 0; _outCanvas.height = 0; _outCanvas = null; _outCtx = null; _outImageData = null; }
  _scratchW = 0;
  _scratchH = 0;
  _patchOrig = new Uint8ClampedArray(0);
  _patchSim = new Float32Array(0);
  _patchCov = new Float32Array(0);
  _patchSelMask = new Uint8Array(0);
}

