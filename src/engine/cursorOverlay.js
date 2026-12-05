function isValidSource(src) {
  if (!src) return false;
  if (typeof HTMLImageElement !== 'undefined' && src instanceof HTMLImageElement) {
    return !!(src.complete && src.naturalWidth > 0 && src.naturalHeight > 0);
  }
  return ((src.width | 0) > 0 && (src.height | 0) > 0);
}

function rgba01ToCss(rgba) {
  if (!rgba) return 'rgba(0,0,0,0)';
  const r = Math.max(0, Math.min(255, Math.round((rgba[0] || 0) * 255)));
  const g = Math.max(0, Math.min(255, Math.round((rgba[1] || 0) * 255)));
  const b = Math.max(0, Math.min(255, Math.round((rgba[2] || 0) * 255)));
  const a = Math.max(0, Math.min(1, rgba[3] !== undefined ? rgba[3] : 1));
  return `rgba(${r},${g},${b},${a})`;
}

export class BrushCursorOverlay {
  constructor(engine) {
    this.engine = engine;
    this.canvas = document.createElement('canvas');
    this.canvas.id = 'brush-cursor-canvas';
    this.canvas.className = 'absolute inset-0 pointer-events-none';
    this.canvas.style.width = '100%';
    this.canvas.style.height = '100%';
    this.canvas.style.zIndex = '28';
    this.canvas.style.display = 'block';

    if (engine.container) {
      engine.container.appendChild(this.canvas);
    }

    this.ctx = this.canvas.getContext('2d', { alpha: true });
    this.visible = false;
    this._viewW = 0;
    this._viewH = 0;
    this._dpr = 1;
    this._dirtyRect = null;

    this._tintedTipCanvas = null;
    this._tintedTipCtx = null;
    this._tintedKey = '';
    this._tintedSrc = null;

    this._liquifyCacheCanvas = null;
    this._liquifyCacheCtx = null;
    this._liquifyCacheKey = '';
  }

  _syncSize() {
    const rect = this.engine.getContainerRect();
    if (!rect || !rect.width || !rect.height) return false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.max(1, Math.round(rect.width * dpr));
    const targetH = Math.max(1, Math.round(rect.height * dpr));
    if (this.canvas.width !== targetW || this.canvas.height !== targetH || this._dpr !== dpr) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
      this._dirtyRect = null;
    }
    this._viewW = rect.width;
    this._viewH = rect.height;
    this._dpr = dpr;
    return true;
  }

  _clearPrevious() {
    if (!this.ctx || !this._dirtyRect) return;
    const { x, y, w, h } = this._dirtyRect;
    if (w > 0 && h > 0) {
      this.ctx.save();
      this.ctx.setTransform(this._dpr, 0, 0, this._dpr, 0, 0);
      this.ctx.clearRect(x, y, w, h);
      this.ctx.restore();
    }
    this._dirtyRect = null;
  }

  _setDirtyBounds(cx, cy, halfExtent) {
    const pad = 4;
    const x0 = Math.max(0, Math.floor(cx - halfExtent - pad));
    const y0 = Math.max(0, Math.floor(cy - halfExtent - pad));
    const x1 = Math.min(this._viewW, Math.ceil(cx + halfExtent + pad));
    const y1 = Math.min(this._viewH, Math.ceil(cy + halfExtent + pad));
    if (x1 > x0 && y1 > y0) {
      this._dirtyRect = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    } else {
      this._dirtyRect = null;
    }
  }

  _getTintedTip(tipCanvas, tipKey, tintRgba) {
    if (!isValidSource(tipCanvas)) return null;
    const r = Math.max(0, Math.min(255, Math.round((tintRgba[0] || 0) * 255)));
    const g = Math.max(0, Math.min(255, Math.round((tintRgba[1] || 0) * 255)));
    const b = Math.max(0, Math.min(255, Math.round((tintRgba[2] || 0) * 255)));
    const a = Math.max(0, Math.min(1, tintRgba[3] !== undefined ? tintRgba[3] : 1));
    const fullKey = `${tipKey || ''}|${r},${g},${b},${a.toFixed(3)}`;

    if (
      this._tintedTipCanvas &&
      this._tintedSrc === tipCanvas &&
      this._tintedKey === fullKey &&
      this._tintedTipCanvas.width > 0 &&
      this._tintedTipCanvas.height > 0
    ) {
      return this._tintedTipCanvas;
    }

    const tw = Math.max(1, tipCanvas.naturalWidth || tipCanvas.width || 128);
    const th = Math.max(1, tipCanvas.naturalHeight || tipCanvas.height || 128);

    if (!this._tintedTipCanvas) {
      this._tintedTipCanvas = document.createElement('canvas');
      this._tintedTipCtx = this._tintedTipCanvas.getContext('2d', { alpha: true });
    }
    const tc = this._tintedTipCanvas;
    const tctx = this._tintedTipCtx;
    if (tc.width !== tw || tc.height !== th) {
      tc.width = tw;
      tc.height = th;
    }

    tctx.globalCompositeOperation = 'source-over';
    tctx.globalAlpha = 1.0;
    tctx.clearRect(0, 0, tw, th);
    tctx.drawImage(tipCanvas, 0, 0, tw, th);
    tctx.globalCompositeOperation = 'source-in';
    tctx.fillStyle = `rgba(${r},${g},${b},${a})`;
    tctx.fillRect(0, 0, tw, th);
    tctx.globalCompositeOperation = 'source-over';

    this._tintedSrc = tipCanvas;
    this._tintedKey = fullKey;
    return tc;
  }

  _drawLiquifyRings(ctx, cx, cy, outerR, falloff) {
    const rInnerRatio = Math.max(0, Math.min(1, 1.0 - Math.max(0, Math.min(1, falloff))));
    const innerR = rInnerRatio >= 0.96 ? Math.max(1.0, outerR - 3.5) : (outerR * rInnerRatio);

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Outer solid circle
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(cx, cy, outerR, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(15, 15, 15, 0.65)';
    ctx.lineWidth = 2.4;
    ctx.stroke();
    ctx.strokeStyle = 'rgba(250, 250, 250, 0.96)';
    ctx.lineWidth = 1.25;
    ctx.stroke();

    // Inner dashed plateau circle
    if (innerR >= 5.0) {
      const circum = Math.PI * 2 * innerR;
      const dashCount = Math.max(8, Math.floor(circum / 11.0));
      const period = circum / dashCount;
      const dashLen = period * 0.54;
      const gapLen = period - dashLen;
      ctx.setLineDash([dashLen, gapLen]);
      ctx.beginPath();
      ctx.arc(cx, cy, innerR, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(15, 15, 15, 0.65)';
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.strokeStyle = 'rgba(250, 250, 250, 0.94)';
      ctx.lineWidth = 1.15;
      ctx.stroke();
    }

    // Center "+" crosshair
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(cx - 4.5, cy);
    ctx.lineTo(cx + 4.5, cy);
    ctx.moveTo(cx, cy - 4.5);
    ctx.lineTo(cx, cy + 4.5);
    ctx.strokeStyle = 'rgba(15, 15, 15, 0.65)';
    ctx.lineWidth = 2.4;
    ctx.stroke();
    ctx.strokeStyle = 'rgba(250, 250, 250, 0.98)';
    ctx.lineWidth = 1.25;
    ctx.stroke();

    ctx.restore();
  }

  _getLiquifySprite(radiusCss, falloff) {
    const pad = 6;
    const boxCss = Math.ceil(radiusCss + pad) * 2;
    const pxSize = Math.ceil(boxCss * this._dpr);
    if (pxSize > 512) return null;

    const rBucket = Math.round(radiusCss * 2) / 2;
    const fBucket = Math.round(falloff * 100);
    const key = `${rBucket}|${fBucket}|${this._dpr}`;
    if (
      this._liquifyCacheCanvas &&
      this._liquifyCacheKey === key &&
      this._liquifyCacheCanvas.width === pxSize &&
      this._liquifyCacheCanvas.height === pxSize
    ) {
      return { canvas: this._liquifyCacheCanvas, boxCss };
    }

    if (!this._liquifyCacheCanvas) {
      this._liquifyCacheCanvas = document.createElement('canvas');
      this._liquifyCacheCtx = this._liquifyCacheCanvas.getContext('2d', { alpha: true });
    }
    const lc = this._liquifyCacheCanvas;
    const lctx = this._liquifyCacheCtx;
    if (lc.width !== pxSize || lc.height !== pxSize) {
      lc.width = pxSize;
      lc.height = pxSize;
    }
    lctx.setTransform(this._dpr, 0, 0, this._dpr, 0, 0);
    lctx.clearRect(0, 0, boxCss, boxCss);
    this._drawLiquifyRings(lctx, boxCss * 0.5, boxCss * 0.5, rBucket, falloff);
    this._liquifyCacheKey = key;
    return { canvas: lc, boxCss };
  }

  renderLiquify(lc) {
    if (!this.ctx || !lc || !lc.visible) {
      this.hide();
      return;
    }
    if (!this._syncSize()) return;

    this._clearPrevious();
    const outerR = Math.max(2.0, lc.radiusCss || 4.0);
    const falloff = lc.falloff !== undefined ? lc.falloff : 0.5;
    const mx = lc.mx;
    const my = lc.my;

    const ctx = this.ctx;
    ctx.save();
    ctx.setTransform(this._dpr, 0, 0, this._dpr, 0, 0);
    ctx.imageSmoothingEnabled = true;

    const sprite = this._getLiquifySprite(outerR, falloff);
    if (sprite) {
      const half = sprite.boxCss * 0.5;
      ctx.drawImage(sprite.canvas, mx - half, my - half, sprite.boxCss, sprite.boxCss);
    } else {
      this._drawLiquifyRings(ctx, mx, my, outerR, falloff);
    }

    ctx.restore();
    this._setDirtyBounds(mx, my, outerR + 6);
    this.visible = true;
  }

  renderBrushCursor(bc) {
    if (!this.ctx || !bc || !bc.visible) {
      this.hide();
      return;
    }
    if (!this._syncSize()) return;

    if (bc.mode === 0 && !isValidSource(bc.tipCanvas)) {
      this.engine._rebuildGpuBrushCursorTip?.();
    }
    const hasReadyTip = (bc.mode === 0 && isValidSource(bc.tipCanvas));
    if (bc.mode === 0 && !hasReadyTip) {
      this.hide();
      return;
    }

    this._clearPrevious();

    const cw = Math.max(1.0, bc.w || 1.0);
    const ch = Math.max(1.0, bc.h || 1.0);
    const bw = bc.mode === 1 ? (bc.borderWidth || 1.0) : 0.0;
    const halfDiag = Math.hypot(cw, ch) * 0.5 + bw + 3.0;
    const ang = bc.angle || 0.0;
    const mx = bc.mx;
    const my = bc.my;

    const ctx = this.ctx;
    ctx.save();
    ctx.setTransform(this._dpr, 0, 0, this._dpr, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.translate(mx, my);
    if (ang) ctx.rotate(ang);
    if (bc.mirrored) ctx.scale(-1, 1);

    if (bc.mode === 0) {
      const drawSrc = bc.precolored
        ? bc.tipCanvas
        : this._getTintedTip(bc.tipCanvas, bc.tipKey, bc.tintRgba || [1, 1, 1, 1]);
      if (drawSrc) {
        ctx.drawImage(drawSrc, -cw * 0.5, -ch * 0.5, cw, ch);
      }
    } else if (bc.mode === 1) {
      const fillA = bc.fillRgba ? (bc.fillRgba[3] || 0) : 0;
      const borderA = bc.borderRgba ? (bc.borderRgba[3] || 0) : 0;
      const hw = Math.max(0.75, cw * 0.5);
      const hh = Math.max(0.75, ch * 0.5);

      ctx.beginPath();
      if (bc.isRect) {
        ctx.rect(-hw, -hh, hw * 2, hh * 2);
      } else {
        ctx.ellipse(0, 0, hw, hh, 0, 0, Math.PI * 2);
      }

      if (fillA > 0.001) {
        ctx.fillStyle = rgba01ToCss(bc.fillRgba);
        ctx.fill();
      }

      if (borderA > 0.001) {
        if (bc.isDashed) {
          if (bc.isRect) {
            const perim = 4 * (hw + hh);
            const dashCount = Math.max(4, Math.floor(perim / 10.0));
            const period = perim / dashCount;
            ctx.setLineDash([period * 0.54, period * 0.46]);
          } else {
            const circum = Math.PI * (hw + hh);
            const dashCount = Math.max(8, Math.floor(circum / 9.5));
            const period = circum / dashCount;
            ctx.setLineDash([period * 0.54, period * 0.46]);
          }
        } else {
          ctx.setLineDash([]);
        }
        ctx.strokeStyle = rgba01ToCss(bc.borderRgba);
        ctx.lineWidth = Math.max(0.9, bw);
        ctx.stroke();
      }
    }

    ctx.restore();
    this._setDirtyBounds(mx, my, halfDiag);
    this.visible = true;
  }

  hide() {
    if (!this.visible && !this._dirtyRect) return;
    this._clearPrevious();
    this.visible = false;
  }

  releaseCaches() {
    if (this._tintedTipCanvas) {
      this._tintedTipCanvas.width = 0;
      this._tintedTipCanvas.height = 0;
      this._tintedTipCanvas = null;
      this._tintedTipCtx = null;
    }
    this._tintedSrc = null;
    this._tintedKey = '';

    if (this._liquifyCacheCanvas) {
      this._liquifyCacheCanvas.width = 0;
      this._liquifyCacheCanvas.height = 0;
      this._liquifyCacheCanvas = null;
      this._liquifyCacheCtx = null;
    }
    this._liquifyCacheKey = '';
  }

  dispose() {
    this.hide();
    this.releaseCaches();
    if (this.canvas && this.canvas.parentNode) {
      this.canvas.parentNode.removeChild(this.canvas);
    }
    this.ctx = null;
  }
}
