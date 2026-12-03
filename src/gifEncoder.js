// Lightweight, zero-dependency GIF89a showcase encoder
// Features:
// - Quality slider (0..100): scales smoothly from lightweight shared-GCT (~1x)
//   to adaptive regional LCT with fine diffing (~2x mid, ~4x high).
// - Two-pass global palette pre-analysis (6-6-6 perceptual Redmean median cut)
//   for jitter-free background/static colors, plus source-baseline diffing
//   (immune to quantization error & subtle JPEG noise) and RGB visual coalescing.
// - Tamed ordered dither at low quality and gentle clamped serpentine error
//   diffusion at mid/high quality (eliminates heavy 4x4 checkerboard texture).

const HASH_SIZE = 5003; // Prime >= 4096 for LZW table
const RGB_CACHE_SIZE = 65536; // Power of 2 persistent RGB -> index cache
const RGB_CACHE_MASK = RGB_CACHE_SIZE - 1;
const HIST6_SIZE = 262144; // 6-6-6 bit RGB histogram (64 * 64 * 64)

// Normalized 4x4 Bayer threshold matrix centered in [-0.5, +0.5)
const BAYER_4X4 = new Float32Array([
  -0.46875,  0.03125, -0.34375,  0.15625,
   0.28125, -0.21875,  0.40625, -0.09375,
  -0.28125,  0.21875, -0.40625,  0.09375,
   0.46875, -0.03125,  0.34375, -0.15625
]);

class ByteWriter {
  constructor(initialCapacity = 65536) {
    this.buf = new Uint8Array(initialCapacity);
    this.pos = 0;
  }

  ensure(extra) {
    const needed = this.pos + extra;
    if (needed <= this.buf.length) return;
    let nextCap = this.buf.length * 2;
    while (nextCap < needed) nextCap *= 2;
    const next = new Uint8Array(nextCap);
    next.set(this.buf.subarray(0, this.pos));
    this.buf = next;
  }

  writeByte(b) {
    this.ensure(1);
    this.buf[this.pos++] = b & 0xff;
  }

  writeU16(v) {
    this.ensure(2);
    this.buf[this.pos++] = v & 0xff;
    this.buf[this.pos++] = (v >> 8) & 0xff;
  }

  writeBytes(arr, offset = 0, length = arr.length) {
    this.ensure(length);
    this.buf.set(offset === 0 && length === arr.length ? arr : arr.subarray(offset, offset + length), this.pos);
    this.pos += length;
  }

  writeAscii(str) {
    this.ensure(str.length);
    for (let i = 0; i < str.length; i++) {
      this.buf[this.pos++] = str.charCodeAt(i) & 0xff;
    }
  }

  toUint8Array() {
    return this.buf.subarray(0, this.pos);
  }
}

export class GifEncoder {
  constructor(width, height, { loopCount = 0, quality = 50 } = {}) {
    this.width = Math.max(1, width | 0);
    this.height = Math.max(1, height | 0);
    this.loopCount = loopCount | 0;
    this.quality = Math.max(0, Math.min(100, Number(quality) || 0));
    const t = this.quality / 100;

    this.writer = new ByteWriter(262144);

    // Source RGB of last committed pixel update + actual rendered RGB on screen
    this.prevCommittedSrcRgb = new Uint8Array(this.width * this.height * 3);
    this.prevDisplayRgb = new Uint8Array(this.width * this.height * 3);
    this.prevIndices = new Uint8Array(this.width * this.height);
    this.frameScratchIndices = new Uint8Array(this.width * this.height);
    this.hasFirstFrame = false;
    this.headerWritten = false;

    // Quality-scaled encoding parameters (0% LOW -> 50% MID -> 100% HIGH)
    if (this.quality <= 50) {
      const k = this.quality / 50;
      this.diffMax = Math.round(5 - 3 * k);  // 5 -> 2
      this.diffSum = Math.round(11 - 6 * k); // 11 -> 5
    } else {
      const k = (this.quality - 50) / 50;
      this.diffMax = Math.round(2 - 1 * k);  // 2 -> 1
      this.diffSum = Math.round(5 - 3 * k);  // 5 -> 2
    }

    // Adaptive LCT turns on from MID-LOW upwards (q >= 30) to multiply palette precision per stroke
    this.useLct = this.quality >= 30;
    this.useFrame0Lct = this.quality >= 40;
    this.lctErrGate = this.quality >= 70
      ? 0
      : (this.quality >= 30 ? Math.round(55 * (1 - (this.quality - 30) / 40)) : 0x7fffffff);
    this.coalesceTol = this.quality >= 70 ? 0 : (this.quality >= 30 ? 1 : 0);

    // Tamed ordered dither at LOW vs clean clamped serpentine error diffusion at MID/HIGH
    this.bayerAmp = this.quality < 30 ? (7.5 - 3.0 * (this.quality / 30)) : 0;
    this.bayerErrSq = 420;
    this.fsDiffusion = this.quality >= 30 ? (0.20 + 0.18 * ((t - 0.30) / 0.70)) : 0;
    this.fsClamp = this.quality >= 70 ? 14 : 11;
    this.fsMinErrSq = 64;

    // Reusable serpentine error diffusion row buffers (lazy-allocated only when needed)
    this._fsCurR = null;
    this._fsCurG = null;
    this._fsCurB = null;
    this._fsNxtR = null;
    this._fsNxtG = null;
    this._fsNxtB = null;

    // Shared Global Color Table state
    this.globalPalette = null;
    this.opaqueCount = 0;
    this.transIndex = 255;
    this.gctMinCodeSize = 8;
    this.gctCount = 256;

    // Last emitted frame's GCE delay pointer so identical frames merge seamlessly
    this.lastDelayOffset = -1;
    this.lastDelayCs = 0;

    // Reusable LZW buffers
    this.lzwKeys = new Int32Array(HASH_SIZE);
    this.lzwCodes = new Uint16Array(HASH_SIZE);
    this.subBlock = new Uint8Array(256);

    // Persistent 24-bit RGB -> GCT index cache
    this.cacheKeys = new Int32Array(RGB_CACHE_SIZE);
    this.cacheVals = new Uint8Array(RGB_CACHE_SIZE);
    this.cacheErrs = new Int32Array(RGB_CACHE_SIZE);
    this.cacheKeys.fill(-1);

    // Generation-tagged 24-bit RGB -> LCT index cache (O(1) reset between LCT frames)
    this._lctCacheKeys = null;
    this._lctCacheGen = null;
    this._lctCacheVals = null;
    this._lctCacheErrs = null;
    this._lctGen = 0;

    this._lastLookupErr = 0;

    // Reusable 6-6-6 histogram accumulators (kept across LCT frames when useLct is enabled)
    this._histWeight = null;
    this._histSumR = null;
    this._histSumG = null;
    this._histSumB = null;
    this._usedCells = null;
    this._usedLen = 0;
    this._sortBuckets = null;
  }

  _ensureHistogramBuffers() {
    if (this._histWeight) return;
    this._histWeight = new Float64Array(HIST6_SIZE);
    this._histSumR = new Float64Array(HIST6_SIZE);
    this._histSumG = new Float64Array(HIST6_SIZE);
    this._histSumB = new Float64Array(HIST6_SIZE);
    this._usedCells = new Int32Array(HIST6_SIZE);
    this._usedLen = 0;
    this._sortBuckets = Array.from({ length: 64 }, () => []);
  }

  _resetHistogramUsed() {
    if (!this._histWeight) return;
    const hw = this._histWeight;
    const hr = this._histSumR;
    const hg = this._histSumG;
    const hb = this._histSumB;
    const used = this._usedCells;
    for (let i = 0; i < this._usedLen; i++) {
      const c = used[i];
      hw[c] = 0;
      hr[c] = 0;
      hg[c] = 0;
      hb[c] = 0;
    }
    this._usedLen = 0;
  }

  _releaseHistogramBuffers() {
    this._histWeight = null;
    this._histSumR = null;
    this._histSumG = null;
    this._histSumB = null;
    this._usedCells = null;
    this._usedLen = 0;
    this._sortBuckets = null;
  }

  _ensureLctCache() {
    if (!this._lctCacheKeys) {
      this._lctCacheKeys = new Int32Array(RGB_CACHE_SIZE);
      this._lctCacheGen = new Uint16Array(RGB_CACHE_SIZE);
      this._lctCacheVals = new Uint8Array(RGB_CACHE_SIZE);
      this._lctCacheErrs = new Int32Array(RGB_CACHE_SIZE);
    }
    this._lctGen++;
    if (this._lctGen >= 65535) {
      this._lctCacheGen.fill(0);
      this._lctGen = 1;
    }
  }

  _ensureFsBuffers() {
    if (this._fsCurR) return;
    const len = this.width + 2;
    this._fsCurR = new Float32Array(len);
    this._fsCurG = new Float32Array(len);
    this._fsCurB = new Float32Array(len);
    this._fsNxtR = new Float32Array(len);
    this._fsNxtG = new Float32Array(len);
    this._fsNxtB = new Float32Array(len);
  }

  /**
   * Pass-1 color analysis: accumulate pixels from a sampled timelapse frame.
   * When `prevSampleRgba` is supplied, newly changed pixels receive higher voting weight
   * so brief strokes and rare saturated accents stay represented in the shared 255-color palette.
   */
  collectPaletteSample(rgba, { baseWeight = 1, prevSampleRgba = null, isFinal = false } = {}) {
    this._ensureHistogramBuffers();
    const hw = this._histWeight;
    const hr = this._histSumR;
    const hg = this._histSumG;
    const hb = this._histSumB;
    const used = this._usedCells;
    let usedLen = this._usedLen;
    const pxCount = this.width * this.height;

    for (let p = 0; p < pxCount; p++) {
      const o = p << 2;
      const r = rgba[o];
      const g = rgba[o + 1];
      const b = rgba[o + 2];

      let w = baseWeight;
      if (prevSampleRgba) {
        const dr = r - prevSampleRgba[o];
        const dg = g - prevSampleRgba[o + 1];
        const db = b - prevSampleRgba[o + 2];
        const diff = dr > 4 || dr < -4 || dg > 4 || dg < -4 || db > 4 || db < -4;
        w = diff ? 4.0 : (isFinal ? 1.5 : 0.05);
      }

      const cell = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2);
      if (hw[cell] === 0) {
        used[usedLen++] = cell;
      }
      hw[cell] += w;
      hr[cell] += r * w;
      hg[cell] += g * w;
      hb[cell] += b * w;
    }

    this._usedLen = usedLen;
  }

  _buildPaletteFromHistogram(maxOpaque = 255) {
    if (!this._histWeight || this._usedLen === 0) {
      return new Uint8Array([255, 255, 255]);
    }
    if (this._usedLen <= maxOpaque) {
      const len = this._usedLen;
      const pal = new Uint8Array(len * 3);
      for (let i = 0; i < len; i++) {
        const c = this._usedCells[i];
        const w = this._histWeight[c] || 1;
        const o = i * 3;
        pal[o] = Math.min(255, Math.max(0, Math.round(this._histSumR[c] / w)));
        pal[o + 1] = Math.min(255, Math.max(0, Math.round(this._histSumG[c] / w)));
        pal[o + 2] = Math.min(255, Math.max(0, Math.round(this._histSumB[c] / w)));
      }
      return pal;
    }

    const boxes = [this._makeBox(0, this._usedLen)];
    while (boxes.length < maxOpaque) {
      let bestIdx = -1;
      let bestScore = -1;
      for (let i = 0; i < boxes.length; i++) {
        const bx = boxes[i];
        if (bx.end - bx.start < 2 || bx.maxSpan <= 0) continue;
        const score = bx.maxSpan * Math.pow(bx.pop, 0.30);
        if (score > bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;

      const box = boxes[bestIdx];
      this._sortCellsRange(box.start, box.end, box.axis);

      const halfPop = box.pop * 0.5;
      let accPop = 0;
      let splitAt = box.start + 1;
      for (let i = box.start; i < box.end - 1; i++) {
        accPop += this._histWeight[this._usedCells[i]];
        splitAt = i + 1;
        if (accPop >= halfPop) break;
      }

      boxes[bestIdx] = this._makeBox(box.start, splitAt);
      boxes.push(this._makeBox(splitAt, box.end));
    }

    const pal = new Uint8Array(boxes.length * 3);
    for (let i = 0; i < boxes.length; i++) {
      const bx = boxes[i];
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let tot = 0;
      for (let j = bx.start; j < bx.end; j++) {
        const c = this._usedCells[j];
        sr += this._histSumR[c];
        sg += this._histSumG[c];
        sb += this._histSumB[c];
        tot += this._histWeight[c];
      }
      const o = i * 3;
      if (tot > 0) {
        pal[o] = Math.min(255, Math.max(0, Math.round(sr / tot)));
        pal[o + 1] = Math.min(255, Math.max(0, Math.round(sg / tot)));
        pal[o + 2] = Math.min(255, Math.max(0, Math.round(sb / tot)));
      }
    }
    return pal;
  }

  /**
   * Finalize the 255-color Global Color Table (leaving 1 slot for transparency)
   * from all Pass-1 samples and write the GIF89a header + Global Color Table.
   */
  finalizeGlobalPalette() {
    if (this.headerWritten) return;

    const pal = this._buildPaletteFromHistogram(255);
    if (this.useLct) {
      this._resetHistogramUsed();
    } else {
      this._releaseHistogramBuffers();
    }

    this.globalPalette = pal;
    this.opaqueCount = pal.length / 3;
    this.transIndex = this.opaqueCount;

    const totalColors = this.opaqueCount + 1;
    this.gctMinCodeSize = Math.max(2, Math.ceil(Math.log2(Math.max(4, totalColors))));
    this.gctCount = 1 << this.gctMinCodeSize;

    this.cacheKeys.fill(-1);
    this._writeHeaderAndGct();
    this.headerWritten = true;
  }

  _makeBox(start, end) {
    const used = this._usedCells;
    const hw = this._histWeight;
    const hr = this._histSumR;
    const hg = this._histSumG;
    const hb = this._histSumB;

    let minR = 255, maxR = 0;
    let minG = 255, maxG = 0;
    let minB = 255, maxB = 0;
    let pop = 0;

    for (let i = start; i < end; i++) {
      const c = used[i];
      const n = hw[c];
      pop += n;
      const r = hr[c] / n;
      const g = hg[c] / n;
      const b = hb[c] / n;
      if (r < minR) minR = r;
      if (r > maxR) maxR = r;
      if (g < minG) minG = g;
      if (g > maxG) maxG = g;
      if (b < minB) minB = b;
      if (b > maxB) maxB = b;
    }

    // Perceptual Redmean-weighted span (~sqrt(2), 2, sqrt(3))
    const spanR = (maxR - minR) * 1.414;
    const spanG = (maxG - minG) * 2.0;
    const spanB = (maxB - minB) * 1.732;
    let axis = 0;
    let maxSpan = spanR;
    if (spanG > maxSpan) {
      maxSpan = spanG;
      axis = 1;
    }
    if (spanB > maxSpan) {
      maxSpan = spanB;
      axis = 2;
    }

    return { start, end, pop, maxSpan, axis };
  }

  _sortCellsRange(start, end, axis) {
    const used = this._usedCells;
    const shift = axis === 0 ? 12 : (axis === 1 ? 6 : 0);
    const len = end - start;
    if (len <= 24) {
      for (let i = start + 1; i < end; i++) {
        const val = used[i];
        const key = (val >> shift) & 63;
        let j = i - 1;
        while (j >= start && ((used[j] >> shift) & 63) > key) {
          used[j + 1] = used[j];
          j--;
        }
        used[j + 1] = val;
      }
      return;
    }

    const buckets = this._sortBuckets;
    for (let b = 0; b < 64; b++) buckets[b].length = 0;
    for (let i = start; i < end; i++) {
      const val = used[i];
      buckets[(val >> shift) & 63].push(val);
    }
    let write = start;
    for (let b = 0; b < 64; b++) {
      const list = buckets[b];
      for (let k = 0; k < list.length; k++) {
        used[write++] = list[k];
      }
    }
  }

  _writeHeaderAndGct() {
    const w = this.writer;
    w.writeAscii('GIF89a');
    w.writeU16(this.width);
    w.writeU16(this.height);

    const gctBits = (this.gctMinCodeSize - 1) & 0x07;
    w.writeByte(0x80 | 0x70 | gctBits);
    w.writeByte(0); // Background color index
    w.writeByte(0); // Pixel aspect ratio

    const pal = this.globalPalette;
    w.writeBytes(pal, 0, pal.length);
    const padBytes = this.gctCount * 3 - pal.length;
    if (padBytes > 0) {
      w.ensure(padBytes);
      w.buf.fill(0, w.pos, w.pos + padBytes);
      w.pos += padBytes;
    }

    if (this.loopCount >= 0) {
      w.writeByte(0x21);
      w.writeByte(0xff);
      w.writeByte(0x0b);
      w.writeAscii('NETSCAPE2.0');
      w.writeByte(0x03);
      w.writeByte(0x01);
      w.writeU16(this.loopCount);
      w.writeByte(0x00);
    }
  }

  _lookupPaletteColor(pal, count, r, g, b, isLocal) {
    const key = (r << 16) | (g << 8) | b;
    let slot = ((key * 2654435761) >>> 16) & RGB_CACHE_MASK;

    if (!isLocal) {
      const cacheKeys = this.cacheKeys;
      const cacheVals = this.cacheVals;
      const cacheErrs = this.cacheErrs;
      let probes = 0;
      while (cacheKeys[slot] !== -1 && probes < 12) {
        if (cacheKeys[slot] === key) {
          this._lastLookupErr = cacheErrs[slot];
          return cacheVals[slot];
        }
        slot = (slot + 1) & RGB_CACHE_MASK;
        probes++;
      }

      let bestDist = 0x7fffffff;
      let bestIdx = 0;
      for (let i = 0, o = 0; i < count; i++, o += 3) {
        const dr = r - pal[o];
        const distR = 2 * dr * dr;
        if (distR >= bestDist) continue;
        const dg = g - pal[o + 1];
        const distRG = distR + 4 * dg * dg;
        if (distRG >= bestDist) continue;
        const db = b - pal[o + 2];
        const dist = distRG + 3 * db * db;
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
          if (dist === 0) break;
        }
      }

      if (cacheKeys[slot] === -1) {
        cacheKeys[slot] = key;
        cacheVals[slot] = bestIdx;
        cacheErrs[slot] = bestDist;
      }
      this._lastLookupErr = bestDist;
      return bestIdx;
    }

    const gen = this._lctGen;
    const lKeys = this._lctCacheKeys;
    const lGen = this._lctCacheGen;
    const lVals = this._lctCacheVals;
    const lErrs = this._lctCacheErrs;
    let probes = 0;
    while (lGen[slot] === gen && probes < 12) {
      if (lKeys[slot] === key) {
        this._lastLookupErr = lErrs[slot];
        return lVals[slot];
      }
      slot = (slot + 1) & RGB_CACHE_MASK;
      probes++;
    }

    let bestDist = 0x7fffffff;
    let bestIdx = 0;
    for (let i = 0, o = 0; i < count; i++, o += 3) {
      const dr = r - pal[o];
      const distR = 2 * dr * dr;
      if (distR >= bestDist) continue;
      const dg = g - pal[o + 1];
      const distRG = distR + 4 * dg * dg;
      if (distRG >= bestDist) continue;
      const db = b - pal[o + 2];
      const dist = distRG + 3 * db * db;
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
        if (dist === 0) break;
      }
    }

    if (lGen[slot] !== gen) {
      lGen[slot] = gen;
      lKeys[slot] = key;
      lVals[slot] = bestIdx;
      lErrs[slot] = bestDist;
    }
    this._lastLookupErr = bestDist;
    return bestIdx;
  }

  /**
   * Append an RGBA frame (`width * height * 4` Uint8ClampedArray / Uint8Array).
   */
  addFrame(rgba, delayMs = 100) {
    if (!this.headerWritten) {
      this.collectPaletteSample(rgba, { baseWeight: 1 });
      this.finalizeGlobalPalette();
    }

    const delayCs = Math.max(1, Math.min(65535, Math.round(delayMs / 10)));
    const w = this.width;
    const h = this.height;
    const prevSrc = this.prevCommittedSrcRgb;
    const prevDisp = this.prevDisplayRgb;
    const prevIdx = this.prevIndices;
    const scratch = this.frameScratchIndices;
    const dm = this.diffMax;
    const ds = this.diffSum;

    let minX = 0;
    let minY = 0;
    let maxX = w - 1;
    let maxY = h - 1;
    let candCount = w * h;

    if (this.hasFirstFrame) {
      minX = w;
      minY = h;
      maxX = -1;
      maxY = -1;
      candCount = 0;

      for (let y = 0; y < h; y++) {
        const rowOff = y * w;
        for (let x = 0; x < w; x++) {
          const p = rowOff + x;
          const p4 = p << 2;
          const p3 = p * 3;
          const dr = rgba[p4] - prevSrc[p3];
          const dg = rgba[p4 + 1] - prevSrc[p3 + 1];
          const db = rgba[p4 + 2] - prevSrc[p3 + 2];
          const adR = dr < 0 ? -dr : dr;
          const adG = dg < 0 ? -dg : dg;
          const adB = db < 0 ? -db : db;
          const maxC = adR > adG ? (adR > adB ? adR : adB) : (adG > adB ? adG : adB);
          if (maxC > dm || (adR + adG + adB) > ds) {
            candCount++;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }

      if (maxX < minX) {
        if (this.lastDelayOffset >= 0 && this.lastDelayCs + delayCs <= 65535) {
          this.lastDelayCs += delayCs;
          this.writer.buf[this.lastDelayOffset] = this.lastDelayCs & 0xff;
          this.writer.buf[this.lastDelayOffset + 1] = (this.lastDelayCs >> 8) & 0xff;
          return;
        }
        minX = 0;
        minY = 0;
        maxX = 0;
        maxY = 0;
      }
    }

    // Decide whether to construct an adaptive Local Color Table tailored strictly to changed pixels
    let pal = this.globalPalette;
    let opaqueCount = this.opaqueCount;
    let transIndex = this.transIndex;
    let minCodeSize = this.gctMinCodeSize;
    let isLocal = false;
    let lctCount = 0;

    if ((!this.hasFirstFrame && this.useFrame0Lct) ||
        (this.hasFirstFrame && this.useLct && candCount >= 16)) {
      let needLct = !this.hasFirstFrame || this.lctErrGate === 0;
      if (!needLct) {
        let errSum = 0;
        let sampleCnt = 0;
        for (let y = minY; y <= maxY; y++) {
          const rowOff = y * w;
          for (let x = minX; x <= maxX; x++) {
            const p = rowOff + x;
            const p4 = p << 2;
            const p3 = p * 3;
            const dr = rgba[p4] - prevSrc[p3];
            const dg = rgba[p4 + 1] - prevSrc[p3 + 1];
            const db = rgba[p4 + 2] - prevSrc[p3 + 2];
            const adR = dr < 0 ? -dr : dr;
            const adG = dg < 0 ? -dg : dg;
            const adB = db < 0 ? -db : db;
            const maxC = adR > adG ? (adR > adB ? adR : adB) : (adG > adB ? adG : adB);
            if (maxC > dm || (adR + adG + adB) > ds) {
              if ((sampleCnt & 3) === 0) {
                this._lookupPaletteColor(this.globalPalette, this.opaqueCount, rgba[p4], rgba[p4 + 1], rgba[p4 + 2], false);
                errSum += this._lastLookupErr;
              }
              sampleCnt++;
            }
          }
        }
        const checked = Math.max(1, (sampleCnt + 3) >> 2);
        needLct = (errSum / checked) > this.lctErrGate;
      }

      if (needLct) {
        this._ensureHistogramBuffers();
        const hw = this._histWeight;
        const hr = this._histSumR;
        const hg = this._histSumG;
        const hb = this._histSumB;
        const used = this._usedCells;
        let usedLen = 0;

        for (let y = minY; y <= maxY; y++) {
          const rowOff = y * w;
          for (let x = minX; x <= maxX; x++) {
            const p = rowOff + x;
            const p4 = p << 2;
            if (this.hasFirstFrame) {
              const p3 = p * 3;
              const dr = rgba[p4] - prevSrc[p3];
              const dg = rgba[p4 + 1] - prevSrc[p3 + 1];
              const db = rgba[p4 + 2] - prevSrc[p3 + 2];
              const adR = dr < 0 ? -dr : dr;
              const adG = dg < 0 ? -dg : dg;
              const adB = db < 0 ? -db : db;
              const maxC = adR > adG ? (adR > adB ? adR : adB) : (adG > adB ? adG : adB);
              if (maxC <= dm && (adR + adG + adB) <= ds) continue;
            }
            const r = rgba[p4];
            const g = rgba[p4 + 1];
            const b = rgba[p4 + 2];
            const cell = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2);
            if (hw[cell] === 0) {
              used[usedLen++] = cell;
            }
            hw[cell] += 1;
            hr[cell] += r;
            hg[cell] += g;
            hb[cell] += b;
          }
        }
        this._usedLen = usedLen;

        if (usedLen > 0) {
          pal = this._buildPaletteFromHistogram(255);
          this._resetHistogramUsed();
          opaqueCount = pal.length / 3;
          transIndex = opaqueCount;
          minCodeSize = Math.max(2, Math.ceil(Math.log2(Math.max(4, opaqueCount + 1))));
          lctCount = 1 << minCodeSize;
          isLocal = true;
          this._ensureLctCache();
        } else {
          this._resetHistogramUsed();
        }
      }
    }

    const boxSpanW = maxX - minX + 1;
    const fsD = this.fsDiffusion;
    const fsClamp = this.fsClamp;
    const fsMinErrSq = this.fsMinErrSq;
    let curR = null, curG = null, curB = null;
    let nxtR = null, nxtG = null, nxtB = null;
    if (fsD > 0) {
      this._ensureFsBuffers();
      curR = this._fsCurR;
      curG = this._fsCurG;
      curB = this._fsCurB;
      nxtR = this._fsNxtR;
      nxtG = this._fsNxtG;
      nxtB = this._fsNxtB;
      curR.fill(0, 0, boxSpanW + 2);
      curG.fill(0, 0, boxSpanW + 2);
      curB.fill(0, 0, boxSpanW + 2);
    }

    let tightMinX = w;
    let tightMinY = h;
    let tightMaxX = -1;
    let tightMaxY = -1;
    let changedPixels = 0;
    const coalesceTol = this.coalesceTol;
    const bayerAmp = this.bayerAmp;
    const bayerErrSq = this.bayerErrSq;

    for (let y = minY; y <= maxY; y++) {
      const rowOff = y * w;
      const bayerRow = (y & 3) << 2;
      const rev = fsD > 0 && ((y - minY) & 1) === 1;
      if (fsD > 0) {
        nxtR.fill(0, 0, boxSpanW + 2);
        nxtG.fill(0, 0, boxSpanW + 2);
        nxtB.fill(0, 0, boxSpanW + 2);
      }

      const startX = rev ? maxX : minX;
      const endX = rev ? minX - 1 : maxX + 1;
      const stepX = rev ? -1 : 1;

      for (let x = startX; x !== endX; x += stepX) {
        const p = rowOff + x;
        const p4 = p << 2;
        const p3 = p * 3;
        const r = rgba[p4];
        const g = rgba[p4 + 1];
        const b = rgba[p4 + 2];

        if (this.hasFirstFrame) {
          const dr = r - prevSrc[p3];
          const dg = g - prevSrc[p3 + 1];
          const db = b - prevSrc[p3 + 2];
          const adR = dr < 0 ? -dr : dr;
          const adG = dg < 0 ? -dg : dg;
          const adB = db < 0 ? -db : db;
          const maxC = adR > adG ? (adR > adB ? adR : adB) : (adG > adB ? adG : adB);
          if (maxC <= dm && (adR + adG + adB) <= ds) {
            scratch[p] = transIndex;
            continue;
          }
        }

        let tr = r;
        let tg = g;
        let tb = b;
        const bx = x - minX + 1;
        if (fsD > 0) {
          tr = (r + curR[bx] + 0.5) | 0;
          tg = (g + curG[bx] + 0.5) | 0;
          tb = (b + curB[bx] + 0.5) | 0;
          if (tr < 0) tr = 0; else if (tr > 255) tr = 255;
          if (tg < 0) tg = 0; else if (tg > 255) tg = 255;
          if (tb < 0) tb = 0; else if (tb > 255) tb = 255;
        }

        let ci = this._lookupPaletteColor(pal, opaqueCount, tr, tg, tb, isLocal);
        const errSq = this._lastLookupErr;

        if (bayerAmp > 0 && errSq > bayerErrSq) {
          const amp = Math.min(1.0, (Math.sqrt(errSq) - 20.5) / 25.0) * bayerAmp;
          const off = BAYER_4X4[bayerRow | (x & 3)] * amp;
          let dr = (r + off + 0.5) | 0;
          let dg = (g + off + 0.5) | 0;
          let db = (b + off + 0.5) | 0;
          if (dr < 0) dr = 0; else if (dr > 255) dr = 255;
          if (dg < 0) dg = 0; else if (dg > 255) dg = 255;
          if (db < 0) db = 0; else if (db > 255) db = 255;
          ci = this._lookupPaletteColor(pal, opaqueCount, dr, dg, db, isLocal);
        }

        const co = ci * 3;
        const pr = pal[co];
        const pg = pal[co + 1];
        const pb = pal[co + 2];

        if (fsD > 0 && errSq > fsMinErrSq) {
          let er = (tr - pr) * fsD;
          let eg = (tg - pg) * fsD;
          let eb = (tb - pb) * fsD;
          if (er > fsClamp) er = fsClamp; else if (er < -fsClamp) er = -fsClamp;
          if (eg > fsClamp) eg = fsClamp; else if (eg < -fsClamp) eg = -fsClamp;
          if (eb > fsClamp) eb = fsClamp; else if (eb < -fsClamp) eb = -fsClamp;
          curR[bx + stepX] += er * 0.4375;
          curG[bx + stepX] += eg * 0.4375;
          curB[bx + stepX] += eb * 0.4375;
          nxtR[bx - stepX] += er * 0.1875;
          nxtG[bx - stepX] += eg * 0.1875;
          nxtB[bx - stepX] += eb * 0.1875;
          nxtR[bx] += er * 0.3125;
          nxtG[bx] += eg * 0.3125;
          nxtB[bx] += eb * 0.3125;
          nxtR[bx + stepX] += er * 0.0625;
          nxtG[bx + stepX] += eg * 0.0625;
          nxtB[bx + stepX] += eb * 0.0625;
        }

        let sameVisual = false;
        if (this.hasFirstFrame) {
          if (!isLocal && prevIdx[p] === ci && pr === prevDisp[p3] && pg === prevDisp[p3 + 1] && pb === prevDisp[p3 + 2]) {
            sameVisual = true;
          } else {
            const vdR = pr - prevDisp[p3];
            const vdG = pg - prevDisp[p3 + 1];
            const vdB = pb - prevDisp[p3 + 2];
            if ((vdR < 0 ? -vdR : vdR) <= coalesceTol &&
                (vdG < 0 ? -vdG : vdG) <= coalesceTol &&
                (vdB < 0 ? -vdB : vdB) <= coalesceTol) {
              sameVisual = true;
            }
          }
        }

        if (sameVisual) {
          scratch[p] = transIndex;
        } else {
          scratch[p] = ci;
          if (!isLocal) prevIdx[p] = ci;
          prevDisp[p3] = pr;
          prevDisp[p3 + 1] = pg;
          prevDisp[p3 + 2] = pb;
          prevSrc[p3] = r;
          prevSrc[p3 + 1] = g;
          prevSrc[p3 + 2] = b;
          changedPixels++;
          if (x < tightMinX) tightMinX = x;
          if (x > tightMaxX) tightMaxX = x;
          if (y < tightMinY) tightMinY = y;
          if (y > tightMaxY) tightMaxY = y;
        }
      }

      if (fsD > 0) {
        let tmp = curR; curR = nxtR; nxtR = tmp;
        tmp = curG; curG = nxtG; nxtG = tmp;
        tmp = curB; curB = nxtB; nxtB = tmp;
      }
    }

    if (this.hasFirstFrame && changedPixels === 0) {
      if (this.lastDelayOffset >= 0 && this.lastDelayCs + delayCs <= 65535) {
        this.lastDelayCs += delayCs;
        this.writer.buf[this.lastDelayOffset] = this.lastDelayCs & 0xff;
        this.writer.buf[this.lastDelayOffset + 1] = (this.lastDelayCs >> 8) & 0xff;
        return;
      }
      isLocal = false;
      pal = this.globalPalette;
      transIndex = this.transIndex;
      minCodeSize = this.gctMinCodeSize;
      tightMinX = 0;
      tightMinY = 0;
      tightMaxX = 0;
      tightMaxY = 0;
      scratch[0] = transIndex;
    }

    const boxW = tightMaxX - tightMinX + 1;
    const boxH = tightMaxY - tightMinY + 1;
    const indices = new Uint8Array(boxW * boxH);

    let outPos = 0;
    let hasAnyTrans = false;
    for (let y = tightMinY; y <= tightMaxY; y++) {
      const rowOff = y * w;
      for (let x = tightMinX; x <= tightMaxX; x++) {
        const idx = scratch[rowOff + x];
        if (idx === transIndex) hasAnyTrans = true;
        indices[outPos++] = idx;
      }
    }

    const useTrans = this.hasFirstFrame && hasAnyTrans;

    // Graphic Control Extension
    const wr = this.writer;
    wr.writeByte(0x21);
    wr.writeByte(0xf9);
    wr.writeByte(0x04);
    wr.writeByte(0x04 | (useTrans ? 0x01 : 0x00));
    this.lastDelayOffset = wr.pos;
    this.lastDelayCs = delayCs;
    wr.writeU16(delayCs);
    wr.writeByte(useTrans ? (transIndex & 0xff) : 0x00);
    wr.writeByte(0x00);

    // Image Descriptor (with optional Local Color Table for regional precision)
    wr.writeByte(0x2c);
    wr.writeU16(tightMinX);
    wr.writeU16(tightMinY);
    wr.writeU16(boxW);
    wr.writeU16(boxH);
    if (isLocal) {
      wr.writeByte(0x80 | ((minCodeSize - 1) & 0x07));
      wr.writeBytes(pal, 0, pal.length);
      const padBytes = lctCount * 3 - pal.length;
      if (padBytes > 0) {
        wr.ensure(padBytes);
        wr.buf.fill(0, wr.pos, wr.pos + padBytes);
        wr.pos += padBytes;
      }
    } else {
      wr.writeByte(0x00);
    }

    this._writeLzwImageData(indices, minCodeSize);
    this.hasFirstFrame = true;
  }

  _writeLzwImageData(indices, minCodeSize) {
    const wr = this.writer;
    wr.writeByte(minCodeSize);

    const clearCode = 1 << minCodeSize;
    const eoiCode = clearCode + 1;
    let nextCode = eoiCode + 1;
    let codeSize = minCodeSize + 1;

    const lzwKeys = this.lzwKeys;
    const lzwCodes = this.lzwCodes;
    lzwKeys.fill(-1);

    const subBlock = this.subBlock;
    let blockLen = 0;
    let bitBuf = 0;
    let bitCount = 0;

    const flushSubBlock = () => {
      if (blockLen > 0) {
        wr.writeByte(blockLen);
        wr.writeBytes(subBlock, 0, blockLen);
        blockLen = 0;
      }
    };

    const emitCode = (code) => {
      bitBuf |= code << bitCount;
      bitCount += codeSize;
      while (bitCount >= 8) {
        subBlock[blockLen++] = bitBuf & 0xff;
        if (blockLen === 255) flushSubBlock();
        bitBuf >>= 8;
        bitCount -= 8;
      }
    };

    emitCode(clearCode);

    let prefix = indices[0];
    for (let i = 1; i < indices.length; i++) {
      const k = indices[i];
      const key = (prefix << 8) | k;
      let slot = ((key * 40503) ^ (key >>> 7)) % HASH_SIZE;
      if (slot < 0) slot += HASH_SIZE;

      let hit = false;
      while (lzwKeys[slot] !== -1) {
        if (lzwKeys[slot] === key) {
          prefix = lzwCodes[slot];
          hit = true;
          break;
        }
        slot++;
        if (slot === HASH_SIZE) slot = 0;
      }

      if (!hit) {
        emitCode(prefix);
        if (nextCode < 4096) {
          lzwKeys[slot] = key;
          lzwCodes[slot] = nextCode;
          if (nextCode === (1 << codeSize) && codeSize < 12) {
            codeSize++;
          }
          nextCode++;
        } else {
          emitCode(clearCode);
          lzwKeys.fill(-1);
          nextCode = eoiCode + 1;
          codeSize = minCodeSize + 1;
        }
        prefix = k;
      }
    }

    emitCode(prefix);
    emitCode(eoiCode);

    if (bitCount > 0) {
      subBlock[blockLen++] = bitBuf & 0xff;
    }
    flushSubBlock();
    wr.writeByte(0x00);
  }

  finish() {
    this._releaseHistogramBuffers();
    this._lctCacheKeys = null;
    this._lctCacheGen = null;
    this._lctCacheVals = null;
    this._lctCacheErrs = null;
    this._fsCurR = null;
    this._fsCurG = null;
    this._fsCurB = null;
    this._fsNxtR = null;
    this._fsNxtG = null;
    this._fsNxtB = null;
    this.writer.writeByte(0x3b);
    return new Blob([this.writer.toUint8Array()], { type: 'image/gif' });
  }
}

/**
 * Compute target output dimensions where the longest side equals `maxSide` (default 450).
 */
export function computeTargetDimensions(srcWidth, srcHeight, maxSide = 450) {
  const sw = Math.max(1, srcWidth | 0);
  const sh = Math.max(1, srcHeight | 0);
  const scale = maxSide / Math.max(sw, sh);
  return {
    width: Math.max(1, Math.round(sw * scale)),
    height: Math.max(1, Math.round(sh * scale))
  };
}

/**
 * Sample source frame indices to target FPS (`10`) capped at `maxDurationSec` (`30s` -> 300 slots).
 * If the recorded sequence at `srcFps` exceeds `maxDurationSec`, the ENTIRE sequence from start
 * to end is uniformly resampled into 30 seconds at 10 FPS, collapsing identical consecutive indices
 * into longer frame delays to keep file size compact.
 */
export function buildGifSchedule(totalFrames, srcFps = 12, targetFps = 10, maxDurationSec = 30) {
  const n = Math.max(0, totalFrames | 0);
  if (n === 0) return [];
  if (n === 1) return [{ srcIndex: 0, delayMs: 1000 / targetFps }];

  const safeSrcFps = Math.max(1, Number(srcFps) || 12);
  const rawDuration = n / safeSrcFps;
  const outDuration = Math.min(maxDurationSec, rawDuration);
  const maxSlots = Math.round(maxDurationSec * targetFps);
  const slotDelayMs = 1000 / targetFps;

  let slotCount = Math.min(maxSlots, Math.round(outDuration * targetFps));
  if (slotCount < 2) slotCount = Math.min(n, 2);

  const schedule = [];
  for (let i = 0; i < slotCount; i++) {
    const t = slotCount === 1 ? 0 : i / (slotCount - 1);
    const srcIndex = Math.min(n - 1, Math.max(0, Math.round(t * (n - 1))));
    const prev = schedule[schedule.length - 1];
    if (prev && prev.srcIndex === srcIndex) {
      prev.delayMs += slotDelayMs;
    } else {
      schedule.push({ srcIndex, delayMs: slotDelayMs });
    }
  }
  return schedule;
}
