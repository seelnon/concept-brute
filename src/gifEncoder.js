// Lightweight, zero-dependency GIF89a showcase encoder
// Designed for crisp painting timelapses: per-frame optimal 256-color palette (no dithering),
// tight dirty-bounding-box cropping, unchanged-pixel transparency, and fast hash-table LZW compression.

const HASH_SIZE = 5003; // Prime >= 4096 for LZW table
const RGB_CACHE_SIZE = 16384; // Power of 2 open-addressed 24-bit RGB -> palette index cache
const RGB_CACHE_MASK = RGB_CACHE_SIZE - 1;
const EXACT_HASH_SIZE = 1024; // Quick exact-color collector for boxes with <= 255 unique RGBs
const EXACT_HASH_MASK = EXACT_HASH_SIZE - 1;
const HIST_SIZE = 32768; // 5-5-5 bit RGB histogram (32 * 32 * 32)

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

    // Virtual displayed RGB buffer (stores quantized pixels actually visible in GIF)
    this.prevDisplayRgb = new Uint8Array(this.width * this.height * 3);
    this.hasFirstFrame = false;

    // Last emitted frame's GCE delay pointer so identical frames can merge seamlessly
    this.lastDelayOffset = -1;
    this.lastDelayCs = 0;

    // Reusable LZW buffers
    this.lzwKeys = new Int32Array(HASH_SIZE);
    this.lzwCodes = new Uint16Array(HASH_SIZE);
    this.subBlock = new Uint8Array(256);

    // Reusable quantization buffers
    this.histCount = new Uint32Array(HIST_SIZE);
    this.histSumR = new Uint32Array(HIST_SIZE);
    this.histSumG = new Uint32Array(HIST_SIZE);
    this.histSumB = new Uint32Array(HIST_SIZE);
    this.usedCells = new Uint16Array(HIST_SIZE);

    this.exactKeys = new Int32Array(EXACT_HASH_SIZE);
    this.exactIdx = new Uint8Array(EXACT_HASH_SIZE);

    this.cacheKeys = new Int32Array(RGB_CACHE_SIZE);
    this.cacheVals = new Uint8Array(RGB_CACHE_SIZE);

    this._writeHeader();
  }

  _writeHeader() {
    const w = this.writer;
    w.writeAscii('GIF89a');
    w.writeU16(this.width);
    w.writeU16(this.height);
    // Packed: GCT=0, colorRes=7 (8-bit source), sort=0, gctSize=0 -> 0x70
    w.writeByte(0x70);
    w.writeByte(0); // Background color index
    w.writeByte(0); // Pixel aspect ratio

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

  /**
   * Append an RGBA frame (`width * height * 4` Uint8ClampedArray / Uint8Array).
   * @param {Uint8ClampedArray|Uint8Array} rgba
   * @param {number} delayMs Frame duration in milliseconds
   */
  addFrame(rgba, delayMs = 100) {
    const delayCs = Math.max(1, Math.min(65535, Math.round(delayMs / 10)));
    const w = this.width;
    const h = this.height;
    const prevRgb = this.prevDisplayRgb;

    let minX = 0;
    let minY = 0;
    let maxX = w - 1;
    let maxY = h - 1;
    let hasTransparency = false;

    if (this.hasFirstFrame) {
      minX = w;
      minY = h;
      maxX = -1;
      maxY = -1;

      // Scan for pixels visually differing from the currently displayed GIF screen
      for (let y = 0; y < h; y++) {
        const rowOff = y * w;
        for (let x = 0; x < w; x++) {
          const p = rowOff + x;
          const p4 = p << 2;
          const p3 = p * 3;
          const dr = rgba[p4] - prevRgb[p3];
          const dg = rgba[p4 + 1] - prevRgb[p3 + 1];
          const db = rgba[p4 + 2] - prevRgb[p3 + 2];
          if (dr > 2 || dr < -2 || dg > 2 || dg < -2 || db > 2 || db < -2) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          } else {
            hasTransparency = true;
          }
        }
      }

      // If nothing meaningfully changed, just extend the previous frame's hold time
      if (maxX < minX) {
        if (this.lastDelayOffset >= 0 && this.lastDelayCs + delayCs <= 65535) {
          this.lastDelayCs += delayCs;
          this.writer.buf[this.lastDelayOffset] = this.lastDelayCs & 0xff;
          this.writer.buf[this.lastDelayOffset + 1] = (this.lastDelayCs >> 8) & 0xff;
          return;
        }
        // Fallback if frame delay overflows 16-bit limit: emit a 1x1 transparent patch
        minX = 0;
        minY = 0;
        maxX = 0;
        maxY = 0;
        hasTransparency = true;
      }
    }

    const boxW = maxX - minX + 1;
    const boxH = maxY - minY + 1;
    const boxPixels = boxW * boxH;

    // Check if the tight bounding box actually contains any unchanged pixels
    let boxHasUnchanged = false;
    if (this.hasFirstFrame && hasTransparency) {
      outer: for (let y = minY; y <= maxY; y++) {
        const rowOff = y * w;
        for (let x = minX; x <= maxX; x++) {
          const p = rowOff + x;
          const p4 = p << 2;
          const p3 = p * 3;
          const dr = rgba[p4] - prevRgb[p3];
          const dg = rgba[p4 + 1] - prevRgb[p3 + 1];
          const db = rgba[p4 + 2] - prevRgb[p3 + 2];
          if (dr <= 2 && dr >= -2 && dg <= 2 && dg >= -2 && db <= 2 && db >= -2) {
            boxHasUnchanged = true;
            break outer;
          }
        }
      }
    }

    const useTrans = this.hasFirstFrame && boxHasUnchanged;
    const maxOpaqueColors = useTrans ? 255 : 256;

    // Build optimal local palette (<= maxOpaqueColors) for changed pixels in the bounding box
    const palette = this._buildBoxPalette(rgba, minX, minY, maxX, maxY, useTrans, maxOpaqueColors);
    const opaqueCount = palette.length / 3;
    const transIndex = useTrans ? opaqueCount : 0;
    const totalColorsNeeded = opaqueCount + (useTrans ? 1 : 0);

    // LCT size must be a power of 2 >= 4 (so minCodeSize >= 2 per GIF89a spec)
    const minCodeSize = Math.max(2, Math.ceil(Math.log2(Math.max(2, totalColorsNeeded))));
    const lctBits = minCodeSize - 1;
    const lctCount = 1 << minCodeSize;

    // Map pixels in the bounding box to palette indices (no dithering) and update virtual screen
    const indices = new Uint8Array(boxPixels);
    this._mapBoxPixels(rgba, minX, minY, maxX, maxY, useTrans, transIndex, palette, opaqueCount, indices);

    // Write Graphic Control Extension (GCE)
    const wr = this.writer;
    wr.writeByte(0x21);
    wr.writeByte(0xf9);
    wr.writeByte(0x04);
    // Disposal = 1 (leave in place), user input = 0, transparent flag = useTrans ? 1 : 0
    wr.writeByte(0x04 | (useTrans ? 0x01 : 0x00));
    this.lastDelayOffset = wr.pos;
    this.lastDelayCs = delayCs;
    wr.writeU16(delayCs);
    wr.writeByte(transIndex & 0xff);
    wr.writeByte(0x00);

    // Write Image Descriptor
    wr.writeByte(0x2c);
    wr.writeU16(minX);
    wr.writeU16(minY);
    wr.writeU16(boxW);
    wr.writeU16(boxH);
    // Packed: Local Color Table = 1, Interlace = 0, Sort = 0, LCT size = lctBits
    wr.writeByte(0x80 | (lctBits & 0x07));

    // Write Local Color Table padded to lctCount * 3 bytes
    wr.writeBytes(palette, 0, palette.length);
    const padBytes = lctCount * 3 - palette.length;
    if (padBytes > 0) {
      wr.ensure(padBytes);
      wr.buf.fill(0, wr.pos, wr.pos + padBytes);
      wr.pos += padBytes;
    }

    // LZW compress and write image data blocks
    this._writeLzwImageData(indices, minCodeSize);
    this.hasFirstFrame = true;
  }

  _buildBoxPalette(rgba, minX, minY, maxX, maxY, useTrans, maxColors) {
    const w = this.width;
    const prevRgb = this.prevDisplayRgb;

    // 1. Fast path: collect exact 24-bit colors if unique changed colors <= maxColors
    const exactKeys = this.exactKeys;
    const exactIdx = this.exactIdx;
    exactKeys.fill(-1);
    let uniqueCount = 0;
    let exactOverflow = false;

    // First try collecting exact colors; keep buffer of them in case uniqueCount <= maxColors
    const exactRgb = new Uint8Array(maxColors * 3);

    for (let y = minY; y <= maxY && !exactOverflow; y++) {
      const rowOff = y * w;
      for (let x = minX; x <= maxX; x++) {
        const p = rowOff + x;
        const p4 = p << 2;
        const r = rgba[p4];
        const g = rgba[p4 + 1];
        const b = rgba[p4 + 2];

        if (useTrans) {
          const p3 = p * 3;
          const dr = r - prevRgb[p3];
          const dg = g - prevRgb[p3 + 1];
          const db = b - prevRgb[p3 + 2];
          if (dr <= 2 && dr >= -2 && dg <= 2 && dg >= -2 && db <= 2 && db >= -2) {
            continue;
          }
        }

        const key = (r << 16) | (g << 8) | b;
        let slot = ((key * 2654435761) >>> 22) & EXACT_HASH_MASK;
        let found = false;
        while (exactKeys[slot] !== -1) {
          if (exactKeys[slot] === key) {
            found = true;
            break;
          }
          slot = (slot + 1) & EXACT_HASH_MASK;
        }
        if (!found) {
          if (uniqueCount >= maxColors) {
            exactOverflow = true;
            break;
          }
          exactKeys[slot] = key;
          exactIdx[slot] = uniqueCount;
          const off = uniqueCount * 3;
          exactRgb[off] = r;
          exactRgb[off + 1] = g;
          exactRgb[off + 2] = b;
          uniqueCount++;
        }
      }
    }

    if (!exactOverflow && uniqueCount > 0) {
      return exactRgb.subarray(0, uniqueCount * 3);
    }

    // 2. Median-cut over 5-5-5 bit histogram storing exact 8-bit channel sums
    const histCount = this.histCount;
    const histSumR = this.histSumR;
    const histSumG = this.histSumG;
    const histSumB = this.histSumB;
    const usedCells = this.usedCells;
    let usedLen = 0;

    for (let y = minY; y <= maxY; y++) {
      const rowOff = y * w;
      for (let x = minX; x <= maxX; x++) {
        const p = rowOff + x;
        const p4 = p << 2;
        const r = rgba[p4];
        const g = rgba[p4 + 1];
        const b = rgba[p4 + 2];

        if (useTrans) {
          const p3 = p * 3;
          const dr = r - prevRgb[p3];
          const dg = g - prevRgb[p3 + 1];
          const db = b - prevRgb[p3 + 2];
          if (dr <= 2 && dr >= -2 && dg <= 2 && dg >= -2 && db <= 2 && db >= -2) {
            continue;
          }
        }

        const cell = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
        if (histCount[cell] === 0) {
          usedCells[usedLen++] = cell;
        }
        histCount[cell]++;
        histSumR[cell] += r;
        histSumG[cell] += g;
        histSumB[cell] += b;
      }
    }

    if (usedLen === 0) {
      return new Uint8Array([0, 0, 0]);
    }

    // If populated 5-5-5 cells already fit within maxColors, emit their exact average RGBs
    if (usedLen <= maxColors) {
      const pal = new Uint8Array(usedLen * 3);
      for (let i = 0; i < usedLen; i++) {
        const c = usedCells[i];
        const n = histCount[c];
        const o = i * 3;
        pal[o] = Math.round(histSumR[c] / n);
        pal[o + 1] = Math.round(histSumG[c] / n);
        pal[o + 2] = Math.round(histSumB[c] / n);
        histCount[c] = 0;
        histSumR[c] = 0;
        histSumG[c] = 0;
        histSumB[c] = 0;
      }
      return pal;
    }

    // Create initial median-cut box over indices [0 .. usedLen) in usedCells
    const boxes = [this._makeBox(0, usedLen)];

    while (boxes.length < maxColors) {
      let bestIdx = -1;
      let bestScore = -1;
      for (let i = 0; i < boxes.length; i++) {
        const bx = boxes[i];
        if (bx.end - bx.start < 2 || bx.maxSpan === 0) continue;
        // Blend color span and sqrt(population) so both large gradients and crisp small brush accents stay represented
        const score = bx.maxSpan * Math.sqrt(bx.pop);
        if (score > bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;

      const box = boxes[bestIdx];
      const splitAxis = box.axis;
      this._sortCellsRange(box.start, box.end, splitAxis);

      const halfPop = box.pop * 0.5;
      let accPop = 0;
      let splitAt = box.start + 1;
      for (let i = box.start; i < box.end - 1; i++) {
        accPop += histCount[usedCells[i]];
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
        const c = usedCells[j];
        sr += histSumR[c];
        sg += histSumG[c];
        sb += histSumB[c];
        tot += histCount[c];
        histCount[c] = 0;
        histSumR[c] = 0;
        histSumG[c] = 0;
        histSumB[c] = 0;
      }
      const o = i * 3;
      if (tot > 0) {
        pal[o] = Math.round(sr / tot);
        pal[o + 1] = Math.round(sg / tot);
        pal[o + 2] = Math.round(sb / tot);
      }
    }

    return pal;
  }

  _makeBox(start, end) {
    const usedCells = this.usedCells;
    const histCount = this.histCount;
    const histSumR = this.histSumR;
    const histSumG = this.histSumG;
    const histSumB = this.histSumB;

    let minR = 255, maxR = 0;
    let minG = 255, maxG = 0;
    let minB = 255, maxB = 0;
    let pop = 0;

    for (let i = start; i < end; i++) {
      const c = usedCells[i];
      const n = histCount[c];
      pop += n;
      const r = histSumR[c] / n;
      const g = histSumG[c] / n;
      const b = histSumB[c] / n;
      if (r < minR) minR = r;
      if (r > maxR) maxR = r;
      if (g < minG) minG = g;
      if (g > maxG) maxG = g;
      if (b < minB) minB = b;
      if (b > maxB) maxB = b;
    }

    const spanR = maxR - minR;
    const spanG = maxG - minG;
    const spanB = maxB - minB;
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
    const usedCells = this.usedCells;
    const shift = axis === 0 ? 10 : (axis === 1 ? 5 : 0);
    // Insertion sort for tiny ranges, bucket sort over 0..31 for larger ranges (O(N)!)
    const len = end - start;
    if (len <= 24) {
      for (let i = start + 1; i < end; i++) {
        const val = usedCells[i];
        const key = (val >> shift) & 31;
        let j = i - 1;
        while (j >= start && ((usedCells[j] >> shift) & 31) > key) {
          usedCells[j + 1] = usedCells[j];
          j--;
        }
        usedCells[j + 1] = val;
      }
      return;
    }

    const buckets = new Array(32);
    for (let b = 0; b < 32; b++) buckets[b] = [];
    for (let i = start; i < end; i++) {
      const val = usedCells[i];
      buckets[(val >> shift) & 31].push(val);
    }
    let write = start;
    for (let b = 0; b < 32; b++) {
      const list = buckets[b];
      for (let k = 0; k < list.length; k++) {
        usedCells[write++] = list[k];
      }
    }
  }

  _mapBoxPixels(rgba, minX, minY, maxX, maxY, useTrans, transIndex, palette, opaqueCount, outIndices) {
    const w = this.width;
    const prevRgb = this.prevDisplayRgb;
    const cacheKeys = this.cacheKeys;
    const cacheVals = this.cacheVals;
    cacheKeys.fill(-1);

    let outPos = 0;

    for (let y = minY; y <= maxY; y++) {
      const rowOff = y * w;
      for (let x = minX; x <= maxX; x++) {
        const p = rowOff + x;
        const p4 = p << 2;
        const r = rgba[p4];
        const g = rgba[p4 + 1];
        const b = rgba[p4 + 2];
        const p3 = p * 3;

        if (useTrans) {
          const dr = r - prevRgb[p3];
          const dg = g - prevRgb[p3 + 1];
          const db = b - prevRgb[p3 + 2];
          if (dr <= 2 && dr >= -2 && dg <= 2 && dg >= -2 && db <= 2 && db >= -2) {
            outIndices[outPos++] = transIndex;
            continue;
          }
        }

        const key = (r << 16) | (g << 8) | b;
        let slot = ((key * 2654435761) >>> 18) & RGB_CACHE_MASK;
        let bestIdx = -1;
        let probes = 0;

        while (cacheKeys[slot] !== -1 && probes < 8) {
          if (cacheKeys[slot] === key) {
            bestIdx = cacheVals[slot];
            break;
          }
          slot = (slot + 1) & RGB_CACHE_MASK;
          probes++;
        }

        if (bestIdx === -1) {
          let bestDist = 0x7fffffff;
          bestIdx = 0;
          for (let i = 0, o = 0; i < opaqueCount; i++, o += 3) {
            const dr = r - palette[o];
            const distR = dr * dr;
            if (distR >= bestDist) continue;
            const dg = g - palette[o + 1];
            const distRG = distR + dg * dg;
            if (distRG >= bestDist) continue;
            const db = b - palette[o + 2];
            const dist = distRG + db * db;
            if (dist < bestDist) {
              bestDist = dist;
              bestIdx = i;
              if (dist === 0) break;
            }
          }
          if (cacheKeys[slot] === -1) {
            cacheKeys[slot] = key;
            cacheVals[slot] = bestIdx;
          }
        }

        outIndices[outPos++] = bestIdx;
        const palOff = bestIdx * 3;
        prevRgb[p3] = palette[palOff];
        prevRgb[p3 + 1] = palette[palOff + 1];
        prevRgb[p3 + 2] = palette[palOff + 2];
      }
    }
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
      // Double-hash / quadratic-free linear probing on prime HASH_SIZE = 5003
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
 * Compute target output dimensions where the longest side equals `maxSide` (default 300).
 */
export function computeTargetDimensions(srcWidth, srcHeight, maxSide = 300) {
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
