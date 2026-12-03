// Lightweight, zero-dependency GIF89a showcase encoder
// Features:
// - Two-pass global palette pre-selection (6-6-6 perceptual Redmean median cut across the full timelapse)
//   so a single shared Global Color Table eliminates palette-switching jitter across frames.
// - Source-baseline dirty-rect diffing (immune to quantization error & subtle JPEG noise)
//   plus visual-index coalescing for compact LZW file sizes.
// - Adaptive deterministic 4x4 Bayer ordered dithering (smooth gradients without shimmer).

const HASH_SIZE = 5003; // Prime >= 4096 for LZW table
const RGB_CACHE_SIZE = 65536; // Power of 2 persistent RGB -> GCT index cache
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
  constructor(width, height, { loopCount = 0 } = {}) {
    this.width = Math.max(1, width | 0);
    this.height = Math.max(1, height | 0);
    this.loopCount = loopCount | 0;
    this.writer = new ByteWriter(262144);

    // Source RGB of the last committed pixel update (immune to palette quantization drift)
    // and the currently displayed GCT palette index at each pixel.
    this.prevCommittedSrcRgb = new Uint8Array(this.width * this.height * 3);
    this.prevIndices = new Uint8Array(this.width * this.height);
    this.frameScratchIndices = new Uint8Array(this.width * this.height);
    this.hasFirstFrame = false;
    this.headerWritten = false;

    // Shared Global Color Table state
    this.globalPalette = null;
    this.opaqueCount = 0;
    this.transIndex = 255;
    this.gctMinCodeSize = 8;
    this.gctCount = 256;

    // Last emitted frame's GCE delay pointer so identical frames can merge seamlessly
    this.lastDelayOffset = -1;
    this.lastDelayCs = 0;

    // Reusable LZW buffers
    this.lzwKeys = new Int32Array(HASH_SIZE);
    this.lzwCodes = new Uint16Array(HASH_SIZE);
    this.subBlock = new Uint8Array(256);

    // Persistent 24-bit RGB -> GCT index cache (valid across all frames!)
    this.cacheKeys = new Int32Array(RGB_CACHE_SIZE);
    this.cacheVals = new Uint8Array(RGB_CACHE_SIZE);
    this.cacheErrs = new Int32Array(RGB_CACHE_SIZE);
    this.cacheKeys.fill(-1);
    this._lastLookupErr = 0;

    // Pass-1 global histogram accumulators (lazy-allocated, released on finalizeGlobalPalette)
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

  /**
   * Pass-1 color analysis: accumulate pixels from a sampled timelapse frame.
   * When `prevSampleRgba` is supplied, newly changed pixels receive higher voting weight
   * so brief strokes and rare saturated accents stay represented in the shared 255-color palette.
   *
   * @param {Uint8ClampedArray|Uint8Array} rgba
   * @param {object} [opts]
   * @param {number} [opts.baseWeight=1]
   * @param {Uint8ClampedArray|Uint8Array|null} [opts.prevSampleRgba=null]
   * @param {boolean} [opts.isFinal=false]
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

  /**
   * Finalize the 255-color Global Color Table (leaving 1 slot for transparency)
   * from all Pass-1 samples and write the GIF89a header + Global Color Table.
   */
  finalizeGlobalPalette() {
    if (this.headerWritten) return;

    const maxOpaque = 255;
    let pal;

    if (!this._histWeight || this._usedLen === 0) {
      pal = new Uint8Array([255, 255, 255]);
    } else if (this._usedLen <= maxOpaque) {
      const len = this._usedLen;
      pal = new Uint8Array(len * 3);
      for (let i = 0; i < len; i++) {
        const c = this._usedCells[i];
        const w = this._histWeight[c] || 1;
        const o = i * 3;
        pal[o] = Math.min(255, Math.max(0, Math.round(this._histSumR[c] / w)));
        pal[o + 1] = Math.min(255, Math.max(0, Math.round(this._histSumG[c] / w)));
        pal[o + 2] = Math.min(255, Math.max(0, Math.round(this._histSumB[c] / w)));
      }
    } else {
      this._sortBuckets = Array.from({ length: 64 }, () => []);
      const boxes = [this._makeBox(0, this._usedLen)];

      while (boxes.length < maxOpaque) {
        let bestIdx = -1;
        let bestScore = -1;
        for (let i = 0; i < boxes.length; i++) {
          const bx = boxes[i];
          if (bx.end - bx.start < 2 || bx.maxSpan <= 0) continue;
          // Sub-linear population weight preserves rare vivid brush hues & soft tonal nuances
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

      pal = new Uint8Array(boxes.length * 3);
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
    }

    this._releaseHistogramBuffers();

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
    // Packed: GCT=1, colorRes=7 (8-bit source), sort=0, gctSize=gctBits
    w.writeByte(0x80 | 0x70 | gctBits);
    w.writeByte(0); // Background color index
    w.writeByte(0); // Pixel aspect ratio

    // Global Color Table immediately follows Logical Screen Descriptor
    const pal = this.globalPalette;
    w.writeBytes(pal, 0, pal.length);
    const padBytes = this.gctCount * 3 - pal.length;
    if (padBytes > 0) {
      w.ensure(padBytes);
      w.buf.fill(0, w.pos, w.pos + padBytes);
      w.pos += padBytes;
    }

    // NETSCAPE2.0 application extension for looping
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

  _lookupGlobalColor(r, g, b) {
    const key = (r << 16) | (g << 8) | b;
    let slot = ((key * 2654435761) >>> 16) & RGB_CACHE_MASK;
    let probes = 0;
    const cacheKeys = this.cacheKeys;
    const cacheVals = this.cacheVals;
    const cacheErrs = this.cacheErrs;

    while (cacheKeys[slot] !== -1 && probes < 12) {
      if (cacheKeys[slot] === key) {
        this._lastLookupErr = cacheErrs[slot];
        return cacheVals[slot];
      }
      slot = (slot + 1) & RGB_CACHE_MASK;
      probes++;
    }

    const pal = this.globalPalette;
    const count = this.opaqueCount;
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

  /**
   * Append an RGBA frame (`width * height * 4` Uint8ClampedArray / Uint8Array).
   * @param {Uint8ClampedArray|Uint8Array} rgba
   * @param {number} delayMs Frame duration in milliseconds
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
    const prevIdx = this.prevIndices;
    const scratch = this.frameScratchIndices;
    const transIndex = this.transIndex;

    let minX = 0;
    let minY = 0;
    let maxX = w - 1;
    let maxY = h - 1;

    if (this.hasFirstFrame) {
      minX = w;
      minY = h;
      maxX = -1;
      maxY = -1;

      // Compare against last committed source RGB so palette error and faint JPEG wobble do not re-encode static canvas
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
          if (maxC > 5 || (adR + adG + adB) > 11) {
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

    // Map candidate pixels using adaptive deterministic 4x4 Bayer dithering + visual-index coalescing
    let tightMinX = w;
    let tightMinY = h;
    let tightMaxX = -1;
    let tightMaxY = -1;
    let changedPixels = 0;

    for (let y = minY; y <= maxY; y++) {
      const rowOff = y * w;
      const bayerRow = (y & 3) << 2;
      for (let x = minX; x <= maxX; x++) {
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
          if (maxC <= 5 && (adR + adG + adB) <= 11) {
            scratch[p] = transIndex;
            continue;
          }
        }

        let ci = this._lookupGlobalColor(r, g, b);
        const errSq = this._lastLookupErr;
        // Apply deterministic Bayer dithering only on colors falling between palette entries
        if (errSq > 180) {
          const amp = Math.min(1.0, (Math.sqrt(errSq) - 13.0) / 22.0) * 20.0;
          const off = BAYER_4X4[bayerRow | (x & 3)] * amp;
          let dr = (r + off + 0.5) | 0;
          let dg = (g + off + 0.5) | 0;
          let db = (b + off + 0.5) | 0;
          if (dr < 0) dr = 0; else if (dr > 255) dr = 255;
          if (dg < 0) dg = 0; else if (dg > 255) dg = 255;
          if (db < 0) db = 0; else if (db > 255) db = 255;
          ci = this._lookupGlobalColor(dr, dg, db);
        }

        if (this.hasFirstFrame && ci === prevIdx[p]) {
          scratch[p] = transIndex;
        } else {
          scratch[p] = ci;
          prevIdx[p] = ci;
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
    }

    if (this.hasFirstFrame && changedPixels === 0) {
      if (this.lastDelayOffset >= 0 && this.lastDelayCs + delayCs <= 65535) {
        this.lastDelayCs += delayCs;
        this.writer.buf[this.lastDelayOffset] = this.lastDelayCs & 0xff;
        this.writer.buf[this.lastDelayOffset + 1] = (this.lastDelayCs >> 8) & 0xff;
        return;
      }
      tightMinX = 0;
      tightMinY = 0;
      tightMaxX = 0;
      tightMaxY = 0;
      scratch[0] = transIndex;
    }

    const boxW = tightMaxX - tightMinX + 1;
    const boxH = tightMaxY - tightMinY + 1;
    const boxPixels = boxW * boxH;
    const indices = new Uint8Array(boxPixels);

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

    // Write Graphic Control Extension (GCE)
    const wr = this.writer;
    wr.writeByte(0x21);
    wr.writeByte(0xf9);
    wr.writeByte(0x04);
    // Disposal = 1 (leave in place), transparent flag = useTrans ? 1 : 0
    wr.writeByte(0x04 | (useTrans ? 0x01 : 0x00));
    this.lastDelayOffset = wr.pos;
    this.lastDelayCs = delayCs;
    wr.writeU16(delayCs);
    wr.writeByte(useTrans ? (transIndex & 0xff) : 0x00);
    wr.writeByte(0x00);

    // Write Image Descriptor using Global Color Table (LCT = 0)
    wr.writeByte(0x2c);
    wr.writeU16(tightMinX);
    wr.writeU16(tightMinY);
    wr.writeU16(boxW);
    wr.writeU16(boxH);
    wr.writeByte(0x00);

    // LZW compress and write image data blocks using shared GCT minCodeSize
    this._writeLzwImageData(indices, this.gctMinCodeSize);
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
    wr.writeByte(0x00); // Block terminator
  }

  finish() {
    this.writer.writeByte(0x3b); // GIF Trailer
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
 *
 * @param {number} totalFrames
 * @param {number} srcFps
 * @param {number} targetFps
 * @param {number} maxDurationSec
 * @returns {Array<{ srcIndex: number, delayMs: number }>}
 */
export function buildGifSchedule(totalFrames, srcFps = 12, targetFps = 10, maxDurationSec = 30) {
  const n = Math.max(0, totalFrames | 0);
  if (n === 0) return [];
  if (n === 1) return [{ srcIndex: 0, delayMs: 1000 / targetFps }];

  const safeSrcFps = Math.max(1, Number(srcFps) || 12);
  const rawDuration = n / safeSrcFps;
  const outDuration = Math.min(maxDurationSec, rawDuration);
  const maxSlots = Math.round(maxDurationSec * targetFps); // 300 slots
  const slotDelayMs = 1000 / targetFps; // 100ms per slot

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
