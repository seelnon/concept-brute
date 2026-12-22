/**
 * Shared WebGL2 Async PBO + fenceSync GPU-to-Canvas2D Commit Queue
 *
 * Moves synchronous end-of-stroke `gl.readPixels -> ImageData -> Canvas2D` baking
 * out of `_endStroke` into budgeted (~2ms/frame) background `requestAnimationFrame`
 * slices using pooled `PIXEL_PACK_BUFFER` slots and `gl.fenceSync`, while supporting
 * O(1)-fast targeted per-chunk flushes when a subsequent stroke touches a still-pending
 * chunk region.
 */

const TILE_SIZE = 256;
const TILE_BYTES = TILE_SIZE * TILE_SIZE * 4;
const MAX_PBO_SLOTS = 36;
const MAX_BACKUP_PBO_SLOTS = 24;
const MAX_BACKUP_TILE_POOL = 64;
const MAX_PENDING_BACKUP_OVERFLOW = 96;
const MAX_PENDING_JOBS = 192;
const MAX_PENDING_PINNED_JOBS = 64;
const ASYNC_FRAME_BUDGET_MS = 2.0;
const MAX_DISPATCH_PER_SLICE = 6;
const MAX_BACKUP_DISPATCH_PER_SLICE = 6;
const MAX_DRAIN_WAIT_FRAMES = 600;

const BACKUP_UNPREMULT_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_unitPos;
uniform vec4 u_pxRect; // [rx, ry, rw, rh]
out vec2 v_texPx;
void main() {
  v_texPx = u_pxRect.xy + a_unitPos * u_pxRect.zw;
  gl_Position = vec4(a_unitPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const BACKUP_UNPREMULT_FS = `#version 300 es
precision highp float;
in vec2 v_texPx;
uniform sampler2D u_tex;
out vec4 outColor;
void main() {
  ivec2 texSize = textureSize(u_tex, 0);
  ivec2 coord = clamp(ivec2(floor(v_texPx)), ivec2(0), texSize - ivec2(1));
  vec4 c = texelFetch(u_tex, coord, 0);
  if (c.a <= 0.001) {
    outColor = vec4(0.0);
    return;
  }
  outColor = vec4(clamp(c.rgb / c.a, 0.0, 1.0), c.a);
}
`;

export function collectChunkKeysForWorldRect(engine, worldMinX, worldMinY, rw, rh) {
  if (!engine) return ['0,0'];
  if (engine.isStatic) return ['0,0'];
  const cs = engine.chunkSize || 512;
  const sCX = Math.floor(worldMinX / cs);
  const eCX = Math.floor((worldMinX + Math.max(1, rw) - 1) / cs);
  const sCY = Math.floor(worldMinY / cs);
  const eCY = Math.floor((worldMinY + Math.max(1, rh) - 1) / cs);
  const keys = [];
  for (let cx = sCX; cx <= eCX; cx++) {
    for (let cy = sCY; cy <= eCY; cy++) {
      keys.push(`${cx},${cy}`);
    }
  }
  return keys;
}

export class GpuAsyncCommitQueue {
  constructor(gpuRenderer) {
    this.gpuRenderer = gpuRenderer;
    this._pboSlots = [];
    this._pboSupported = null;
    this._pboFailed = false;
    this._pending = [];
    this._inFlight = [];
    this._chunkCounts = new Map();
    this._pendingCoalesceMap = new Map();
    this._ownerCounts = new Map();
    this._ownerDoneCallbacks = new Map();
    this._doneCallbacks = [];
    this._pinnedCount = 0;
    this._pendingDuringStrokeCount = 0;
    this._rafId = null;
    this._disposed = false;
    this._readBuf = null;
    this._extraReadBufs = [];
    this._commitCanvas = null;
    this._commitCtx = null;
    this._commitImageData = null;

    // Async GPU pre-stroke backup pipeline state
    this._backupUnpremultProg = null;
    this._backupUnpremultLocs = null;
    this._backupScratchFbo = null;
    this._backupTilePool = [];
    this._backupPboSlots = [];
    this._inFlightBackups = [];
    this._pendingBackups = [];
    this._backupImgDataCache = new Map();
  }

  _getGl() {
    const gr = this.gpuRenderer;
    if (!gr || gr._contextLost || !gr.gl || gr.gl.isContextLost()) return null;
    return gr.gl;
  }

  isAsyncSupported() {
    if (this._disposed || this._pboFailed) return false;
    const gl = this._getGl();
    if (!gl) return false;
    if (this._pboSupported === null) {
      this._pboSupported = !!(
        typeof gl.createBuffer === 'function' &&
        typeof gl.fenceSync === 'function' &&
        typeof gl.clientWaitSync === 'function' &&
        typeof gl.getBufferSubData === 'function' &&
        gl.PIXEL_PACK_BUFFER !== undefined &&
        gl.STREAM_READ !== undefined &&
        gl.SYNC_GPU_COMMANDS_COMPLETE !== undefined
      );
    }
    return this._pboSupported;
  }

  canCaptureGpuBackup(engine, chunk, layer) {
    if (this._disposed || !engine || !chunk) return false;
    if (engine.currentProjectId === '__prewarm__') return false;
    const gl = this._getGl();
    if (!gl || !this.gpuRenderer?.vao) return false;
    return !!(chunk.gpuTextures && chunk.gpuTextures[layer]);
  }

  hasPending() {
    return (
      this._pending.length > 0 ||
      this._inFlight.length > 0 ||
      this._pendingBackups.length > 0 ||
      this._inFlightBackups.length > 0
    );
  }

  hasPendingForChunk(cx, cy, layer, projId = 'default') {
    if (this._pending.length === 0 && this._inFlight.length === 0) return false;
    const key = `${projId}|${layer}|${cx},${cy}`;
    return (this._chunkCounts.get(key) || 0) > 0;
  }

  hasPendingForOwner(owner) {
    if (!owner) return false;
    return (this._ownerCounts.get(owner) || 0) > 0;
  }

  getInFlightCountForOwner(owner) {
    if (!owner || this._inFlight.length === 0) return 0;
    let count = 0;
    for (let i = 0; i < this._inFlight.length; i++) {
      if (this._jobHasOwner(this._inFlight[i].job, owner)) count++;
    }
    return count;
  }

  _incOwnerCount(owner) {
    if (!owner) return;
    this._ownerCounts.set(owner, (this._ownerCounts.get(owner) || 0) + 1);
  }

  _decOwnerCount(owner) {
    if (!owner) return;
    const next = (this._ownerCounts.get(owner) || 0) - 1;
    if (next <= 0) {
      this._ownerCounts.delete(owner);
      const cbs = this._ownerDoneCallbacks.get(owner);
      if (cbs && cbs.length > 0) {
        this._ownerDoneCallbacks.delete(owner);
        for (let i = 0; i < cbs.length; i++) {
          try { cbs[i](); } catch (_) {}
        }
      }
    } else {
      this._ownerCounts.set(owner, next);
    }
  }

  _jobHasOwner(job, owner) {
    if (!job || !owner) return false;
    if (job.owners) return job.owners.has(owner);
    return job.owner === owner;
  }

  _addOwnerToJob(job, owner) {
    if (!job || !owner) return;
    if (!job.owner && !job.owners) {
      job.owner = owner;
      this._incOwnerCount(owner);
      return;
    }
    if (job.owners) {
      if (!job.owners.has(owner)) {
        job.owners.add(owner);
        this._incOwnerCount(owner);
      }
      return;
    }
    if (job.owner === owner) return;
    job.owners = new Set([job.owner, owner]);
    this._incOwnerCount(owner);
  }

  _addJobOwnerIndices(job) {
    if (job.owners) {
      job.owners.forEach((o) => this._incOwnerCount(o));
    } else if (job.owner) {
      this._incOwnerCount(job.owner);
    }
  }

  _removeJobOwnerIndices(job) {
    if (job.owners) {
      job.owners.forEach((o) => this._decOwnerCount(o));
    } else if (job.owner) {
      this._decOwnerCount(job.owner);
    }
  }

  _addChunkIndex(job, inPending = true) {
    const keys = job.chunkKeys;
    if (keys && keys.length > 0) {
      const prefix = `${job.projId}|${job.layer}|`;
      for (let i = 0; i < keys.length; i++) {
        const k = prefix + keys[i];
        this._chunkCounts.set(k, (this._chunkCounts.get(k) || 0) + 1);
      }
    }
    this._addJobOwnerIndices(job);
    if (job.pinsTiles) this._pinnedCount++;
    if (inPending && job.allowDuringStroke) this._pendingDuringStrokeCount++;
    if (inPending && job.coalesceKey) {
      this._pendingCoalesceMap.set(job.coalesceKey, job);
    }
  }

  _removePendingMeta(job) {
    if (job.coalesceKey && this._pendingCoalesceMap.get(job.coalesceKey) === job) {
      this._pendingCoalesceMap.delete(job.coalesceKey);
    }
    if (job.allowDuringStroke && this._pendingDuringStrokeCount > 0) {
      this._pendingDuringStrokeCount--;
    }
  }

  _removeChunkIndex(job) {
    const keys = job.chunkKeys;
    if (keys && keys.length > 0) {
      const prefix = `${job.projId}|${job.layer}|`;
      for (let i = 0; i < keys.length; i++) {
        const k = prefix + keys[i];
        const next = (this._chunkCounts.get(k) || 0) - 1;
        if (next <= 0) {
          this._chunkCounts.delete(k);
        } else {
          this._chunkCounts.set(k, next);
        }
      }
    }
    if (job.pinsTiles && this._pinnedCount > 0) {
      this._pinnedCount--;
    }
    this._removeJobOwnerIndices(job);
  }

  _finishJobBatch(job) {
    const batch = job && job.batch;
    if (!batch) return;
    batch.remaining--;
    if (batch.remaining <= 0 && !batch.released) {
      batch.releaseTiles();
    }
  }

  _getReadBufAt(index) {
    if (index === 0) {
      if (!this._readBuf) {
        this._readBuf = new Uint8Array(TILE_BYTES);
      }
      return this._readBuf;
    }
    let buf = this._extraReadBufs[index - 1];
    if (!buf) {
      buf = new Uint8Array(TILE_BYTES);
      this._extraReadBufs[index - 1] = buf;
    }
    return buf;
  }

  _ensureScratch() {
    if (!this._readBuf) {
      this._readBuf = new Uint8Array(TILE_BYTES);
    }
    if (!this._commitCanvas) {
      this._commitCanvas = document.createElement('canvas');
      this._commitCanvas.width = TILE_SIZE;
      this._commitCanvas.height = TILE_SIZE;
      this._commitCtx = this._commitCanvas.getContext('2d');
      this._commitImageData = this._commitCtx.createImageData(TILE_SIZE, TILE_SIZE);
    }
    return {
      readBuf: this._readBuf,
      canvas: this._commitCanvas,
      ctx: this._commitCtx,
      imgData: this._commitImageData
    };
  }

  putReadBytesToScratch(u8, rw, rh) {
    const { canvas, ctx, imgData } = this._ensureScratch();
    const dst = imgData.data;
    if (rw === TILE_SIZE && rh === TILE_SIZE) {
      dst.set(u8.subarray(0, TILE_BYTES));
    } else {
      const rowBytes = rw * 4;
      for (let row = 0; row < rh; row++) {
        const sOff = row * rowBytes;
        dst.set(u8.subarray(sOff, sOff + rowBytes), row * TILE_SIZE * 4);
      }
    }
    ctx.putImageData(imgData, 0, 0, 0, 0, rw, rh);
    return canvas;
  }

  _acquirePboSlot(gl) {
    for (let i = 0; i < this._pboSlots.length; i++) {
      if (!this._pboSlots[i].busy) {
        this._pboSlots[i].busy = true;
        return this._pboSlots[i];
      }
    }
    if (this._pboSlots.length < MAX_PBO_SLOTS) {
      const pbo = gl.createBuffer();
      if (!pbo) return null;
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, TILE_BYTES, gl.STREAM_READ);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const slot = { pbo, busy: true };
      this._pboSlots.push(slot);
      return slot;
    }
    return null;
  }

  _restoreGlStateAfterRender(gl) {
    if (!gl) return;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.activeTexture(gl.TEXTURE0);
  }

  _renderChunkTexSyncSource(gl, _engine, job) {
    const chunk = job.chunk;
    const layer = job.layer;
    const tex = chunk && chunk.gpuTextures ? chunk.gpuTextures[layer] : null;
    const canvas = chunk && chunk.canvases ? chunk.canvases[layer] : null;
    if (!tex || !canvas || canvas.width <= 0 || canvas.height <= 0) return null;
    if (!this._ensureBackupPipeline(gl)) return null;

    const rx = Math.max(0, Math.min(canvas.width - 1, job.rx | 0));
    const ry = Math.max(0, Math.min(canvas.height - 1, job.ry | 0));
    const rw = Math.max(0, Math.min(canvas.width - rx, job.rw | 0));
    const rh = Math.max(0, Math.min(canvas.height - ry, job.rh | 0));
    if (rw <= 0 || rh <= 0) return null;
    job.rx = rx;
    job.ry = ry;
    job.rw = rw;
    job.rh = rh;

    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, rw, rh);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._backupScratchFbo.fbo);
    gl.useProgram(this._backupUnpremultProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(this._backupUnpremultLocs.u_tex, 0);
    gl.uniform4f(this._backupUnpremultLocs.u_pxRect, rx, ry, rw, rh);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    return { readX: 0, readY: 0, fbo: this._backupScratchFbo.fbo };
  }

  _writeChunkTexSyncBytes(_engine, u8, w, h, job) {
    const chunk = job.chunk;
    const layer = job.layer;
    const canvas = chunk && chunk.canvases ? chunk.canvases[layer] : null;
    const ctx = chunk && chunk.ctxs ? chunk.ctxs[layer] : null;
    if (!ctx || !canvas || canvas.width <= 0 || canvas.height <= 0) return;

    // Fast alpha scan on the already-cached Uint8Array tile before writing (zero extra readback!)
    const byteLen = w * h * 4;
    let hasAlpha = false;
    for (let i = 3; i < byteLen; i += 4) {
      if (u8[i] !== 0) {
        hasAlpha = true;
        break;
      }
    }
    if (chunk) {
      const layerCount = (chunk.canvases && chunk.canvases.length) || 8;
      if (!chunk._knownNonEmpty) chunk._knownNonEmpty = new Array(layerCount).fill(false);
      if (!chunk._needsEmptyCheck) chunk._needsEmptyCheck = new Array(layerCount).fill(false);
      if (hasAlpha) {
        if (chunk.isEmpty) chunk.isEmpty[layer] = false;
        chunk._knownNonEmpty[layer] = true;
        chunk._needsEmptyCheck[layer] = false;
      } else {
        // One empty tile doesn't prove the whole chunk is empty; flag lazy worker check on save.
        chunk._needsEmptyCheck[layer] = true;
        chunk._knownNonEmpty[layer] = false;
      }
    }

    // Write directly into the target Canvas2D via putImageData (skips scratchCanvas drawImage + clearRect!)
    const { imgData } = this._ensureScratch();
    const dst = imgData.data;
    if (w === TILE_SIZE && h === TILE_SIZE) {
      dst.set(u8.subarray(0, TILE_BYTES));
    } else {
      const rowBytes = w * 4;
      for (let row = 0; row < h; row++) {
        const sOff = row * rowBytes;
        dst.set(u8.subarray(sOff, sOff + rowBytes), row * TILE_SIZE * 4);
      }
    }
    ctx.putImageData(imgData, job.rx | 0, job.ry | 0, 0, 0, w, h);
    if (chunk._cachedOffscreenImageData) {
      chunk._cachedOffscreenImageData[layer] = null;
    }
  }

  _executeJobSync(engine, job) {
    const gl = this._getGl();
    if (!gl || this._disposed) {
      this._finishJobBatch(job);
      return;
    }

    if (typeof job.renderMultiSources === 'function') {
      const buffers = [];
      const specs = [];
      let failed = false;
      const capture = (fbo, readX, readY, w, h) => {
        const iw = w | 0;
        const ih = h | 0;
        const byteLen = iw * ih * 4;
        if (iw <= 0 || ih <= 0 || byteLen <= 0 || byteLen > TILE_BYTES) {
          failed = true;
          return false;
        }
        const buf = this._getReadBufAt(buffers.length).subarray(0, byteLen);
        if (fbo) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        }
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
        gl.readPixels(readX | 0, readY | 0, iw, ih, gl.RGBA, gl.UNSIGNED_BYTE, buf);
        buffers.push(buf);
        specs.push({ rw: iw, rh: ih, byteLen });
        return true;
      };
      const ok = job.renderMultiSources(gl, engine, job, capture);
      this._restoreGlStateAfterRender(gl);
      if (ok === false || failed || specs.length === 0) {
        this._finishJobBatch(job);
        return;
      }
      try {
        job.writeBuffers(engine, buffers, specs, job, this);
      } finally {
        this._finishJobBatch(job);
      }
      return;
    }

    const renderFn = job.isChunkTexSync ? (g, e, j) => this._renderChunkTexSyncSource(g, e, j) : job.renderSource;
    const prep = renderFn(gl, engine, job);
    const rw = job.rw | 0;
    const rh = job.rh | 0;
    const byteLen = rw * rh * 4;
    if (!prep || rw <= 0 || rh <= 0 || byteLen <= 0 || byteLen > TILE_BYTES) {
      this._restoreGlStateAfterRender(gl);
      this._finishJobBatch(job);
      return;
    }

    const { readBuf } = this._ensureScratch();
    const view = readBuf.subarray(0, byteLen);
    if (prep.fbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, prep.fbo);
    }
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
    gl.readPixels(prep.readX | 0, prep.readY | 0, rw, rh, gl.RGBA, gl.UNSIGNED_BYTE, view);
    this._restoreGlStateAfterRender(gl);

    try {
      if (job.isChunkTexSync) {
        this._writeChunkTexSyncBytes(engine, view, rw, rh, job);
      } else {
        job.writeBytes(engine, view, rw, rh, job, this);
      }
    } finally {
      this._finishJobBatch(job);
    }
  }

  _dispatchJobAsync(gl, engine, job) {
    if (typeof job.renderMultiSources === 'function') {
      const neededSlots = Math.max(1, (job.bufferCount | 0) || 1);
      const reserved = [];
      for (let i = 0; i < neededSlots; i++) {
        const slot = this._acquirePboSlot(gl);
        if (!slot) {
          for (let j = 0; j < reserved.length; j++) reserved[j].busy = false;
          return false;
        }
        reserved.push(slot);
      }

      const usedSlots = [];
      const specs = [];
      let failed = false;
      const capture = (fbo, readX, readY, w, h) => {
        const iw = w | 0;
        const ih = h | 0;
        const byteLen = iw * ih * 4;
        if (iw <= 0 || ih <= 0 || byteLen <= 0 || byteLen > TILE_BYTES) {
          failed = true;
          return false;
        }
        let slot = reserved[usedSlots.length];
        if (!slot) {
          slot = this._acquirePboSlot(gl);
          if (!slot) {
            failed = true;
            return false;
          }
          reserved.push(slot);
        }
        if (fbo) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        }
        gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
        gl.readPixels(readX | 0, readY | 0, iw, ih, gl.RGBA, gl.UNSIGNED_BYTE, 0);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        usedSlots.push(slot);
        specs.push({ rw: iw, rh: ih, byteLen });
        return true;
      };

      const ok = job.renderMultiSources(gl, engine, job, capture);
      for (let i = usedSlots.length; i < reserved.length; i++) {
        reserved[i].busy = false;
      }
      if (ok === false || failed || specs.length === 0) {
        for (let i = 0; i < usedSlots.length; i++) usedSlots[i].busy = false;
        this._removeChunkIndex(job);
        this._finishJobBatch(job);
        return true;
      }

      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (!sync) {
        const buffers = [];
        for (let i = 0; i < specs.length; i++) {
          const buf = this._getReadBufAt(i).subarray(0, specs[i].byteLen);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, usedSlots[i].pbo);
          gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, buf);
          buffers.push(buf);
          usedSlots[i].busy = false;
        }
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        this._pboFailed = true;
        try {
          job.writeBuffers(engine, buffers, specs, job, this);
        } finally {
          this._removeChunkIndex(job);
          this._finishJobBatch(job);
        }
        return true;
      }

      this._inFlight.push({
        job,
        slots: usedSlots,
        specs,
        sync,
        waitFrames: 0,
        discarded: false
      });
      return true;
    }

    const slot = this._acquirePboSlot(gl);
    if (!slot) return false;

    const renderFn = job.isChunkTexSync ? (g, e, j) => this._renderChunkTexSyncSource(g, e, j) : job.renderSource;
    const prep = renderFn(gl, engine, job);
    const rw = job.rw | 0;
    const rh = job.rh | 0;
    const byteLen = rw * rh * 4;
    if (!prep || rw <= 0 || rh <= 0 || byteLen <= 0 || byteLen > TILE_BYTES) {
      slot.busy = false;
      this._removeChunkIndex(job);
      this._finishJobBatch(job);
      return true;
    }

    if (prep.fbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, prep.fbo);
    }
    gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
    gl.readPixels(prep.readX | 0, prep.readY | 0, rw, rh, gl.RGBA, gl.UNSIGNED_BYTE, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);

    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!sync) {
      // Driver could not create sync; read synchronously cleanly and fall back
      const { readBuf } = this._ensureScratch();
      const view = readBuf.subarray(0, byteLen);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, view);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      slot.busy = false;
      this._pboFailed = true;
      try {
        if (job.isChunkTexSync) {
          this._writeChunkTexSyncBytes(engine, view, rw, rh, job);
        } else {
          job.writeBytes(engine, view, rw, rh, job, this);
        }
      } finally {
        this._removeChunkIndex(job);
        this._finishJobBatch(job);
      }
      return true;
    }

    this._inFlight.push({
      job,
      slot,
      sync,
      byteLen,
      waitFrames: 0,
      discarded: false
    });
    return true;
  }

  enqueueImmediatePboRead(gl, engine, job, fbo, readX, readY, rw, rh) {
    if (!gl || !engine || !job || this._disposed || !this.isAsyncSupported()) return false;
    const iw = rw | 0;
    const ih = rh | 0;
    const byteLen = iw * ih * 4;
    if (iw <= 0 || ih <= 0 || byteLen <= 0 || byteLen > TILE_BYTES) return false;

    let slot = this._acquirePboSlot(gl);
    if (!slot && this._inFlight.length > 0) {
      this._drainSignaledCommits(gl, engine, 0, 0);
      slot = this._acquirePboSlot(gl);
    }
    if (!slot) return false;

    job.rw = iw;
    job.rh = ih;
    job.pinsTiles = !!job.pinsTiles;
    if (!job.projId) {
      job.projId = engine.currentProjectId || 'default';
    }
    if (job.layer === undefined) {
      job.layer = engine.activeLayer;
    }
    if (!job.chunkKeys) {
      job.chunkKeys = collectChunkKeysForWorldRect(
        engine,
        job.worldMinX,
        job.worldMinY,
        job.worldW !== undefined ? job.worldW : iw,
        job.worldH !== undefined ? job.worldH : ih
      );
    }

    if (fbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    }
    gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
    gl.readPixels(readX | 0, readY | 0, iw, ih, gl.RGBA, gl.UNSIGNED_BYTE, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);

    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!sync) {
      const { readBuf } = this._ensureScratch();
      const view = readBuf.subarray(0, byteLen);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, view);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      slot.busy = false;
      this._pboFailed = true;
      try {
        job.writeBytes(engine, view, iw, ih, job, this);
      } finally {
        this._finishJobBatch(job);
      }
      return true;
    }

    this._addChunkIndex(job, false);
    this._inFlight.push({
      job,
      slot,
      sync,
      byteLen,
      waitFrames: 0,
      discarded: false
    });
    this._schedulePump();
    return true;
  }

  _completeInFlightEntry(gl, engine, entry) {
    const { job, slot, slots, specs, sync, byteLen, discarded } = entry;
    if (sync && gl) {
      try { gl.deleteSync(sync); } catch (_) {}
    }
    try {
      if (!discarded && gl && !this._disposed) {
        if (slots && specs) {
          const buffers = [];
          for (let i = 0; i < specs.length; i++) {
            const buf = this._getReadBufAt(i).subarray(0, specs[i].byteLen);
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slots[i].pbo);
            gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, buf);
            buffers.push(buf);
          }
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
          job.writeBuffers(engine, buffers, specs, job, this);
        } else {
          const { readBuf } = this._ensureScratch();
          const view = readBuf.subarray(0, byteLen);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
          gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, view);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
          if (job.isChunkTexSync) {
            this._writeChunkTexSyncBytes(engine, view, job.rw | 0, job.rh | 0, job);
          } else {
            job.writeBytes(engine, view, job.rw | 0, job.rh | 0, job, this);
          }
        }
      }
    } finally {
      if (slots) {
        for (let i = 0; i < slots.length; i++) slots[i].busy = false;
      }
      if (slot) slot.busy = false;
      this._removeChunkIndex(job);
      this._finishJobBatch(job);
    }
  }

  _resolveDoneCallbacksIfIdle() {
    if (this.hasPending() || this._doneCallbacks.length === 0) return;
    const cbs = this._doneCallbacks.splice(0, this._doneCallbacks.length);
    for (let i = 0; i < cbs.length; i++) {
      try { cbs[i](); } catch (_) {}
    }
  }

  _schedulePump() {
    if (this._rafId !== null || this._disposed) return;
    if (!this.hasPending()) {
      this._resolveDoneCallbacksIfIdle();
      return;
    }
    this._rafId = requestAnimationFrame(() => {
      this._rafId = null;
      this.pump();
    });
  }

  _drainSignaledCommits(gl, engine, budgetMs = 0, t0 = 0) {
    let drainedAny = false;
    while (this._inFlight.length > 0 && (budgetMs <= 0 || (performance.now() - t0) < budgetMs)) {
      const entry = this._inFlight[0];
      let status = gl.SIGNALED;
      if (entry.sync) {
        status = gl.clientWaitSync(entry.sync, 0, 0);
      }
      if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED || status === gl.WAIT_FAILED) {
        this._inFlight.shift();
        this._completeInFlightEntry(gl, engine, entry);
        drainedAny = true;
      } else {
        entry.waitFrames++;
        if (entry.waitFrames >= MAX_DRAIN_WAIT_FRAMES) {
          this._inFlight.shift();
          this._completeInFlightEntry(gl, engine, entry);
          drainedAny = true;
        }
        break;
      }
    }
    return drainedAny;
  }

  _enforcePendingBudget(engine) {
    if (this._pending.length < MAX_PENDING_JOBS && this._pinnedCount < MAX_PENDING_PINNED_JOBS) {
      return;
    }
    const gl = this._getGl();
    if (!gl) return;

    if (this._inFlight.length > 0) {
      this._drainSignaledCommits(gl, engine, 0, 0);
    }
    if (this._pending.length < MAX_PENDING_JOBS && this._pinnedCount < MAX_PENDING_PINNED_JOBS) {
      return;
    }

    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const prevPbo = gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING);
    if (this._inFlight.length > 0) {
      gl.finish();
      while (this._inFlight.length > 0) {
        const entry = this._inFlight.shift();
        this._completeInFlightEntry(gl, engine, entry);
      }
    }

    const targetJobs = Math.floor(MAX_PENDING_JOBS * 0.75);
    const targetPinned = Math.floor(MAX_PENDING_PINNED_JOBS * 0.75);
    while (
      this._pending.length > 0 &&
      (this._pending.length > targetJobs || this._pinnedCount > targetPinned)
    ) {
      const job = this._pending.shift();
      this._removePendingMeta(job);
      this._removeChunkIndex(job);
      this._executeJobSync(engine, job);
    }
    this._restoreGlStateAfterRender(gl);
    if (prevFbo) gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
    if (prevPbo) gl.bindBuffer(gl.PIXEL_PACK_BUFFER, prevPbo);
  }

  enqueueChunkTexSync(engine, chunk, chunkId, layer, dirtyRectPx = null, options = {}) {
    if (this._disposed || !engine || !chunk) return;
    const tex = chunk.gpuTextures && chunk.gpuTextures[layer];
    const canvas = chunk.canvases && chunk.canvases[layer];
    const ctx = chunk.ctxs && chunk.ctxs[layer];
    if (!tex || !canvas || !ctx || canvas.width <= 0 || canvas.height <= 0) return;

    const texW = canvas.width | 0;
    const texH = canvas.height | 0;
    let rx0, ry0, rx1, ry1;
    if (dirtyRectPx) {
      const x0 = dirtyRectPx.x !== undefined ? dirtyRectPx.x : (dirtyRectPx.minX || 0);
      const y0 = dirtyRectPx.y !== undefined ? dirtyRectPx.y : (dirtyRectPx.minY || 0);
      const w0 = dirtyRectPx.w !== undefined ? dirtyRectPx.w : ((dirtyRectPx.maxX || 0) - x0);
      const h0 = dirtyRectPx.h !== undefined ? dirtyRectPx.h : ((dirtyRectPx.maxY || 0) - y0);
      rx0 = Math.max(0, Math.floor(x0));
      ry0 = Math.max(0, Math.floor(y0));
      rx1 = Math.min(texW, Math.ceil(x0 + w0));
      ry1 = Math.min(texH, Math.ceil(y0 + h0));
    } else {
      rx0 = 0;
      ry0 = 0;
      rx1 = texW;
      ry1 = texH;
    }
    if (rx1 <= rx0 || ry1 <= ry0) return;

    const projId = options.projId || (engine.currentProjectId ? engine.currentProjectId : 'default');
    const owner = options.owner || null;
    const syncImmediate = !!(
      options.syncImmediate ||
      engine.currentProjectId === '__prewarm__' ||
      !this.isAsyncSupported()
    );

    if (syncImmediate) {
      const sCX = engine.isStatic ? 0 : (chunk.cx | 0);
      const sCY = engine.isStatic ? 0 : (chunk.cy | 0);
      if (this.hasPendingForChunk(sCX, sCY, layer, projId)) {
        this.flushForChunk(engine, sCX, sCY, layer, projId);
      }
      const startTX = Math.floor(rx0 / TILE_SIZE);
      const endTX = Math.floor((rx1 - 1) / TILE_SIZE);
      const startTY = Math.floor(ry0 / TILE_SIZE);
      const endTY = Math.floor((ry1 - 1) / TILE_SIZE);
      for (let tyCell = startTY; tyCell <= endTY; tyCell++) {
        const cy0 = Math.max(ry0, tyCell * TILE_SIZE);
        const cy1 = Math.min(ry1, (tyCell + 1) * TILE_SIZE);
        for (let txCell = startTX; txCell <= endTX; txCell++) {
          const cx0 = Math.max(rx0, txCell * TILE_SIZE);
          const cx1 = Math.min(rx1, (txCell + 1) * TILE_SIZE);
          this._executeJobSync(engine, {
            isChunkTexSync: true,
            owner,
            projId,
            layer,
            chunk,
            chunkId,
            rx: cx0,
            ry: cy0,
            rw: cx1 - cx0,
            rh: cy1 - cy0
          });
        }
      }
      this._resolveDoneCallbacksIfIdle();
      return;
    }

    this._enforcePendingBudget(engine);

    const startTX = Math.floor(rx0 / TILE_SIZE);
    const endTX = Math.floor((rx1 - 1) / TILE_SIZE);
    const startTY = Math.floor(ry0 / TILE_SIZE);
    const endTY = Math.floor((ry1 - 1) / TILE_SIZE);

    for (let tyCell = startTY; tyCell <= endTY; tyCell++) {
      const cy0 = Math.max(ry0, tyCell * TILE_SIZE);
      const cy1 = Math.min(ry1, (tyCell + 1) * TILE_SIZE);
      const ch = cy1 - cy0;
      if (ch <= 0) continue;
      for (let txCell = startTX; txCell <= endTX; txCell++) {
        const cx0 = Math.max(rx0, txCell * TILE_SIZE);
        const cx1 = Math.min(rx1, (txCell + 1) * TILE_SIZE);
        const cw = cx1 - cx0;
        if (cw <= 0) continue;

        const coalesceKey = `cts|${projId}|${layer}|${chunkId}|${txCell},${tyCell}`;
        const existing = this._pendingCoalesceMap.get(coalesceKey);
        if (existing) {
          const nRx0 = Math.min(existing.rx, cx0);
          const nRy0 = Math.min(existing.ry, cy0);
          const nRx1 = Math.max(existing.rx + existing.rw, cx1);
          const nRy1 = Math.max(existing.ry + existing.rh, cy1);
          existing.rx = nRx0;
          existing.ry = nRy0;
          existing.rw = nRx1 - nRx0;
          existing.rh = nRy1 - nRy0;
          existing.chunk = chunk;
          if (owner) this._addOwnerToJob(existing, owner);
        } else {
          const job = {
            isChunkTexSync: true,
            coalesceKey,
            owner,
            owners: null,
            projId,
            layer,
            chunk,
            chunkId,
            chunkKeys: [chunkId],
            rx: cx0,
            ry: cy0,
            rw: cw,
            rh: ch,
            pinsTiles: false,
            allowDuringStroke: !!options.allowDuringStroke
          };
          this._pending.push(job);
          this._addChunkIndex(job);
        }
      }
    }

    this._schedulePump();
  }

  enqueueBatch(engine, jobs, options = {}) {
    if (!jobs || jobs.length === 0) {
      if (typeof options.releaseTiles === 'function') {
        options.releaseTiles();
      }
      return;
    }

    const releaseTilesFn = typeof options.releaseTiles === 'function' ? options.releaseTiles : null;
    const batch = {
      remaining: jobs.length,
      released: false,
      releaseTiles() {
        if (!this.released) {
          this.released = true;
          if (releaseTilesFn) releaseTilesFn();
        }
      }
    };

    const defaultPins = options.pinsTiles !== undefined ? !!options.pinsTiles : !!releaseTilesFn;
    for (let i = 0; i < jobs.length; i++) {
      const job = jobs[i];
      job.batch = batch;
      if (job.pinsTiles === undefined) {
        job.pinsTiles = defaultPins;
      }
      if (job.allowDuringStroke === undefined && options.allowDuringStroke) {
        job.allowDuringStroke = true;
      }
      if (!job.projId) {
        job.projId = (engine && engine.currentProjectId) ? engine.currentProjectId : 'default';
      }
      if (job.layer === undefined && engine) {
        job.layer = engine.activeLayer;
      }
      if (!job.chunkKeys) {
        job.chunkKeys = collectChunkKeysForWorldRect(engine, job.worldMinX, job.worldMinY, job.rw, job.rh);
      }
    }

    const syncImmediate = !!(
      options.syncImmediate ||
      (engine && engine.currentProjectId === '__prewarm__') ||
      !this.isAsyncSupported()
    );

    if (syncImmediate) {
      // Ensure prior queued work completes first in order
      if (this.hasPending()) {
        if (engine && engine.currentProjectId === '__prewarm__') {
          this.flushByProject(engine, '__prewarm__');
        } else {
          this.flush(engine);
        }
      }
      for (let i = 0; i < jobs.length; i++) {
        this._executeJobSync(engine, jobs[i]);
      }
      this._resolveDoneCallbacksIfIdle();
      return;
    }

    this._enforcePendingBudget(engine);

    for (let i = 0; i < jobs.length; i++) {
      const job = jobs[i];
      if (job.coalesceKey && job.coalesceMode === 'replace') {
        const oldJob = this._pendingCoalesceMap.get(job.coalesceKey);
        if (oldJob) {
          const oldIdx = this._pending.indexOf(oldJob);
          if (oldIdx !== -1) this._pending.splice(oldIdx, 1);
          this._removePendingMeta(oldJob);
          this._removeChunkIndex(oldJob);
          this._finishJobBatch(oldJob);
        }
      }
      this._pending.push(job);
      this._addChunkIndex(job);
    }
    this._schedulePump();
  }

  pump(budgetMs = ASYNC_FRAME_BUDGET_MS) {
    if (this._disposed) return false;
    const engine = this.gpuRenderer ? this.gpuRenderer.engine : null;
    const gl = this._getGl();
    if (!gl || !engine) {
      if (this.hasPending()) {
        this.onContextLost();
      }
      return false;
    }

    const t0 = performance.now();
    let drainedAny = false;
    let didGlWork = false;

    // 1. Poll & drain completed backup PBOs and commit PBOs within frame budget
    if (this._inFlightBackups.length > 0) {
      drainedAny = this._drainSignaledBackupPBOs(gl, budgetMs, t0) || drainedAny;
    }

    if (this._inFlight.length > 0 && (performance.now() - t0) < budgetMs) {
      drainedAny = this._drainSignaledCommits(gl, engine, budgetMs, t0) || drainedAny;
    }

    // 2. Dispatch queued overflow backup FBO tiles into freed backup PBO slots
    if (this._pendingBackups.length > 0 && !this._pboFailed && (performance.now() - t0) < budgetMs) {
      if (this._dispatchPendingBackups(gl, MAX_BACKUP_DISPATCH_PER_SLICE) > 0) {
        didGlWork = true;
      }
    }

    // 3. Dispatch next queued commit jobs (skip non-allowDuringStroke while actively drawing)
    if (this._pending.length > 0 && !this._pboFailed) {
      const allowAny = !engine.isDrawing;
      if (allowAny || this._pendingDuringStrokeCount > 0) {
        let dispatched = 0;
        let scanIdx = 0;
        while (
          scanIdx < this._pending.length &&
          dispatched < MAX_DISPATCH_PER_SLICE &&
          (performance.now() - t0) < budgetMs
        ) {
          const nextJob = this._pending[scanIdx];
          if (!allowAny && !nextJob.allowDuringStroke) {
            scanIdx++;
            continue;
          }
          if (!this._dispatchJobAsync(gl, engine, nextJob)) {
            break;
          }
          this._pending.splice(scanIdx, 1);
          this._removePendingMeta(nextJob);
          dispatched++;
          didGlWork = true;
        }
      }
    }

    if (didGlWork) {
      this._restoreGlStateAfterRender(gl);
      gl.flush();
    }

    if (drainedAny && this.gpuRenderer) {
      // Ensure cached chunk offscreen images/rendering stay fresh cleanly
    }

    if (this.hasPending()) {
      this._schedulePump();
    } else {
      this._resolveDoneCallbacksIfIdle();
    }
    return this.hasPending();
  }

  _createBackupTarget(gl) {
    const tex = gl.createTexture();
    if (!tex) return null;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, TILE_SIZE, TILE_SIZE, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    const fbo = gl.createFramebuffer();
    if (!fbo) {
      gl.deleteTexture(tex);
      return null;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      return null;
    }
    return { fbo, tex };
  }

  _destroyBackupTarget(gl, target) {
    if (!target || !gl) return;
    try { if (target.fbo) gl.deleteFramebuffer(target.fbo); } catch (_) {}
    try { if (target.tex) gl.deleteTexture(target.tex); } catch (_) {}
  }

  _ensureBackupPipeline(gl) {
    const gr = this.gpuRenderer;
    if (!gr || !gr.vao) return false;
    if (!this._backupUnpremultProg) {
      const prog = gr._createProgram(BACKUP_UNPREMULT_VS, BACKUP_UNPREMULT_FS);
      if (!prog) return false;
      this._backupUnpremultProg = prog;
      this._backupUnpremultLocs = {
        u_pxRect: gl.getUniformLocation(prog, 'u_pxRect'),
        u_tex: gl.getUniformLocation(prog, 'u_tex')
      };
    }
    if (!this._backupScratchFbo) {
      const target = this._createBackupTarget(gl);
      if (!target) return false;
      this._backupScratchFbo = target;
    }
    return true;
  }

  _acquireBackupTile(gl) {
    if (this._backupTilePool.length > 0) {
      return this._backupTilePool.pop();
    }
    return this._createBackupTarget(gl);
  }

  _releaseBackupTile(gl, tile) {
    if (!tile) return;
    if (!gl || this._disposed || this._backupTilePool.length >= MAX_BACKUP_TILE_POOL) {
      this._destroyBackupTarget(gl, tile);
      return;
    }
    this._backupTilePool.push(tile);
  }

  _acquireBackupPboSlot(gl) {
    for (let i = 0; i < this._backupPboSlots.length; i++) {
      if (!this._backupPboSlots[i].busy) {
        this._backupPboSlots[i].busy = true;
        return this._backupPboSlots[i];
      }
    }
    if (this._backupPboSlots.length < MAX_BACKUP_PBO_SLOTS) {
      const pbo = gl.createBuffer();
      if (!pbo) return null;
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, TILE_BYTES, gl.STREAM_READ);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const slot = { pbo, busy: true };
      this._backupPboSlots.push(slot);
      return slot;
    }
    return null;
  }

  _getBackupImageData(ctx, rw, rh) {
    const key = `${rw}x${rh}`;
    let imgData = this._backupImgDataCache.get(key);
    if (!imgData) {
      imgData = ctx.createImageData(rw, rh);
      if (this._backupImgDataCache.size >= 16) {
        const firstKey = this._backupImgDataCache.keys().next().value;
        if (firstKey !== undefined && firstKey !== `${TILE_SIZE}x${TILE_SIZE}`) {
          this._backupImgDataCache.delete(firstKey);
        }
      }
      this._backupImgDataCache.set(key, imgData);
    }
    return imgData;
  }

  _writeBackupFromPboSlot(gl, bEntry, saveState = false) {
    const { entry, slot, sync, rw, rh, byteLen, cancelled, resolved } = bEntry;
    if (sync && gl) {
      try { gl.deleteSync(sync); } catch (_) {}
      bEntry.sync = null;
    }
    try {
      if (!cancelled && !resolved && gl && !this._disposed && entry && entry.ctx && entry.canvas && entry.canvas.width > 1) {
        const prevPbo = saveState ? gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING) : null;
        const imgData = this._getBackupImageData(entry.ctx, rw, rh);
        const view = new Uint8Array(imgData.data.buffer, imgData.data.byteOffset, byteLen);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, view, 0, byteLen);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, saveState ? (prevPbo || null) : null);
        entry.ctx.putImageData(imgData, 0, 0);
      }
    } finally {
      if (slot) slot.busy = false;
      bEntry.slot = null;
      if (bEntry.snapTile) {
        this._releaseBackupTile(gl, bEntry.snapTile);
        bEntry.snapTile = null;
      }
      bEntry.resolved = true;
      if (entry) entry._pboPending = false;
    }
  }

  _readBackupTileSync(gl, bEntry, tile, saveState = false) {
    const { entry, rw, rh, byteLen, cancelled, resolved } = bEntry;
    if (cancelled || resolved || !gl || this._disposed || !entry || !entry.ctx || !entry.canvas || entry.canvas.width <= 1) {
      bEntry.resolved = true;
      if (entry) entry._pboPending = false;
      return;
    }
    const prevFbo = saveState ? gl.getParameter(gl.FRAMEBUFFER_BINDING) : null;
    const prevPbo = saveState ? gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING) : null;
    const prevPackAlign = saveState ? gl.getParameter(gl.PACK_ALIGNMENT) : 4;

    const imgData = this._getBackupImageData(entry.ctx, rw, rh);
    const view = new Uint8Array(imgData.data.buffer, imgData.data.byteOffset, byteLen);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.fbo);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
    gl.readPixels(0, 0, rw, rh, gl.RGBA, gl.UNSIGNED_BYTE, view);
    entry.ctx.putImageData(imgData, 0, 0);

    if (saveState) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo || null);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, prevPbo || null);
      gl.pixelStorei(gl.PACK_ALIGNMENT, prevPackAlign || 4);
    }
    bEntry.resolved = true;
    entry._pboPending = false;
  }

  _drainSignaledBackupPBOs(gl, budgetMs = 0, startTime = 0) {
    let drainedAny = false;
    while (this._inFlightBackups.length > 0) {
      const bEntry = this._inFlightBackups[0];
      if (bEntry.cancelled || bEntry.resolved) {
        this._inFlightBackups.shift();
        this._writeBackupFromPboSlot(gl, bEntry, false);
        continue;
      }
      let status = gl.SIGNALED;
      if (bEntry.sync) {
        status = gl.clientWaitSync(bEntry.sync, 0, 0);
      }
      if (
        status === gl.ALREADY_SIGNALED ||
        status === gl.CONDITION_SATISFIED ||
        status === gl.WAIT_FAILED
      ) {
        this._inFlightBackups.shift();
        this._writeBackupFromPboSlot(gl, bEntry, false);
        drainedAny = true;
        if (budgetMs > 0 && (performance.now() - startTime) >= budgetMs) {
          break;
        }
      } else {
        bEntry.waitFrames++;
        if (bEntry.waitFrames >= MAX_DRAIN_WAIT_FRAMES) {
          this._inFlightBackups.shift();
          this._writeBackupFromPboSlot(gl, bEntry, false);
          drainedAny = true;
        }
        break;
      }
    }
    return drainedAny;
  }

  _dispatchPendingBackups(gl, maxCount = MAX_BACKUP_DISPATCH_PER_SLICE) {
    let dispatched = 0;
    while (this._pendingBackups.length > 0 && dispatched < maxCount) {
      const bEntry = this._pendingBackups[0];
      if (bEntry.cancelled || bEntry.resolved || !bEntry.snapTile) {
        this._pendingBackups.shift();
        if (bEntry.snapTile) {
          this._releaseBackupTile(gl, bEntry.snapTile);
          bEntry.snapTile = null;
        }
        bEntry.resolved = true;
        if (bEntry.entry) bEntry.entry._pboPending = false;
        continue;
      }
      const slot = this._acquireBackupPboSlot(gl);
      if (!slot) break;
      this._pendingBackups.shift();

      gl.bindFramebuffer(gl.FRAMEBUFFER, bEntry.snapTile.fbo);
      gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
      gl.readPixels(0, 0, bEntry.rw, bEntry.rh, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);

      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (!sync) {
        this._pboFailed = true;
        bEntry.slot = slot;
        this._writeBackupFromPboSlot(gl, bEntry, false);
        break;
      }
      bEntry.slot = slot;
      bEntry.sync = sync;
      bEntry.waitFrames = 0;
      this._inFlightBackups.push(bEntry);
      dispatched++;
    }
    return dispatched;
  }

  _resolveBackupJobSync(bEntry) {
    if (!bEntry || bEntry.resolved || bEntry.cancelled) return;
    const gl = this._getGl();
    if (!gl || this._disposed) {
      bEntry.resolved = true;
      if (bEntry.entry) bEntry.entry._pboPending = false;
      return;
    }

    const inFlightIdx = this._inFlightBackups.indexOf(bEntry);
    if (inFlightIdx !== -1) {
      const prevPbo = gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING);
      gl.finish();
      // Drain in FIFO order up through target entry so freed slots stay contiguous
      for (let i = 0; i <= inFlightIdx; i++) {
        const item = this._inFlightBackups.shift();
        this._writeBackupFromPboSlot(gl, item, false);
      }
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, prevPbo || null);
      if (!this.hasPending()) {
        this._resolveDoneCallbacksIfIdle();
      }
      return;
    }

    const pendingIdx = this._pendingBackups.indexOf(bEntry);
    if (pendingIdx !== -1) {
      this._pendingBackups.splice(pendingIdx, 1);
      const tile = bEntry.snapTile;
      bEntry.snapTile = null;
      if (tile) {
        this._readBackupTileSync(gl, bEntry, tile, true);
        this._releaseBackupTile(gl, tile);
      } else {
        bEntry.resolved = true;
        if (bEntry.entry) bEntry.entry._pboPending = false;
      }
      if (!this.hasPending()) {
        this._resolveDoneCallbacksIfIdle();
      }
    }
  }

  _flushBackups(gl, projIdFilter = null) {
    if (this._inFlightBackups.length > 0) {
      let needFinish = !projIdFilter;
      if (projIdFilter) {
        for (let i = 0; i < this._inFlightBackups.length; i++) {
          if (this._inFlightBackups[i].projId === projIdFilter) {
            needFinish = true;
            break;
          }
        }
      }
      if (needFinish) {
        gl.finish();
        if (!projIdFilter) {
          while (this._inFlightBackups.length > 0) {
            const bEntry = this._inFlightBackups.shift();
            this._writeBackupFromPboSlot(gl, bEntry, false);
          }
        } else {
          // Drain up through the last matching in-flight entry in FIFO order
          let lastIdx = -1;
          for (let i = this._inFlightBackups.length - 1; i >= 0; i--) {
            if (this._inFlightBackups[i].projId === projIdFilter) {
              lastIdx = i;
              break;
            }
          }
          for (let i = 0; i <= lastIdx; i++) {
            const bEntry = this._inFlightBackups.shift();
            this._writeBackupFromPboSlot(gl, bEntry, false);
          }
        }
      }
    }

    if (this._pendingBackups.length > 0) {
      const kept = [];
      for (let i = 0; i < this._pendingBackups.length; i++) {
        const bEntry = this._pendingBackups[i];
        if (!projIdFilter || bEntry.projId === projIdFilter) {
          const tile = bEntry.snapTile;
          bEntry.snapTile = null;
          if (tile) {
            this._readBackupTileSync(gl, bEntry, tile, false);
            this._releaseBackupTile(gl, tile);
          } else {
            bEntry.resolved = true;
            if (bEntry.entry) bEntry.entry._pboPending = false;
          }
        } else {
          kept.push(bEntry);
        }
      }
      this._pendingBackups = kept;
    }
  }

  captureGpuBackupPatches(engine, chunk, layer, patchItems) {
    if (!patchItems || patchItems.length === 0) return false;
    const gl = this._getGl();
    const srcTex = chunk && chunk.gpuTextures ? chunk.gpuTextures[layer] : null;
    if (!gl || !srcTex || this._disposed || !this.gpuRenderer?.vao) return false;

    const projId = (engine && engine.currentProjectId) ? engine.currentProjectId : 'default';

    // Save GL state cleanly since callers may invoke backupChunkRect mid-shader-loop
    const prevProg = gl.getParameter(gl.CURRENT_PROGRAM);
    const prevVao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const prevActiveTex = gl.getParameter(gl.ACTIVE_TEXTURE);
    gl.activeTexture(gl.TEXTURE0);
    const prevTex0 = gl.getParameter(gl.TEXTURE_BINDING_2D);
    const prevViewport = gl.getParameter(gl.VIEWPORT);
    const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
    const prevBlend = gl.isEnabled(gl.BLEND);
    const prevPbo = gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING);
    const prevPackAlign = gl.getParameter(gl.PACK_ALIGNMENT);

    let queuedAnyAsync = false;
    try {
      if (!this._ensureBackupPipeline(gl)) return false;

      if (prevScissor) gl.disable(gl.SCISSOR_TEST);
      if (prevBlend) gl.disable(gl.BLEND);
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.useProgram(this._backupUnpremultProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, srcTex);
      gl.uniform1i(this._backupUnpremultLocs.u_tex, 0);
      gl.pixelStorei(gl.PACK_ALIGNMENT, 4);

      const asyncOk = this.isAsyncSupported();
      if (asyncOk && this._inFlightBackups.length > 0) {
        this._drainSignaledBackupPBOs(gl, 0, 0);
      }

      for (let i = 0; i < patchItems.length; i++) {
        const item = patchItems[i];
        const entry = item.entry;
        const rx = item.rx | 0;
        const ry = item.ry | 0;
        const rw = item.rw | 0;
        const rh = item.rh | 0;
        if (!entry || rw <= 0 || rh <= 0 || rw > TILE_SIZE || rh > TILE_SIZE) continue;

        const byteLen = rw * rh * 4;
        const bEntry = {
          entry,
          projId,
          rx,
          ry,
          rw,
          rh,
          byteLen,
          slot: null,
          sync: null,
          snapTile: null,
          waitFrames: 0,
          resolved: false,
          cancelled: false
        };

        entry._pboPending = true;
        entry._pboAborted = false;
        entry._resolveSync = () => {
          this._resolveBackupJobSync(bEntry);
        };
        entry._cancelSync = () => {
          bEntry.cancelled = true;
          entry._pboAborted = true;
          entry._pboPending = false;
          if (bEntry.snapTile && !bEntry.sync) {
            const pIdx = this._pendingBackups.indexOf(bEntry);
            if (pIdx !== -1) this._pendingBackups.splice(pIdx, 1);
            const g = this._getGl();
            const t = bEntry.snapTile;
            bEntry.snapTile = null;
            this._releaseBackupTile(g, t);
          }
        };

        let slot = asyncOk && !this._pboFailed ? this._acquireBackupPboSlot(gl) : null;
        if (!slot && asyncOk && !this._pboFailed && this._pendingBackups.length >= MAX_PENDING_BACKUP_OVERFLOW && this._inFlightBackups.length > 0) {
          gl.finish();
          const oldest = this._inFlightBackups.shift();
          this._writeBackupFromPboSlot(gl, oldest, false);
          slot = this._acquireBackupPboSlot(gl);
        }

        if (slot) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, this._backupScratchFbo.fbo);
          gl.viewport(0, 0, rw, rh);
          gl.uniform4f(this._backupUnpremultLocs.u_pxRect, rx, ry, rw, rh);
          gl.drawArrays(gl.TRIANGLES, 0, 6);

          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
          gl.readPixels(0, 0, rw, rh, gl.RGBA, gl.UNSIGNED_BYTE, 0);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);

          const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
          if (!sync) {
            this._pboFailed = true;
            bEntry.slot = slot;
            this._writeBackupFromPboSlot(gl, bEntry, false);
          } else {
            bEntry.slot = slot;
            bEntry.sync = sync;
            this._inFlightBackups.push(bEntry);
            queuedAnyAsync = true;
          }
        } else if (asyncOk && !this._pboFailed) {
          const snapTile = this._acquireBackupTile(gl);
          if (snapTile) {
            gl.bindFramebuffer(gl.FRAMEBUFFER, snapTile.fbo);
            gl.viewport(0, 0, rw, rh);
            gl.uniform4f(this._backupUnpremultLocs.u_pxRect, rx, ry, rw, rh);
            gl.drawArrays(gl.TRIANGLES, 0, 6);
            bEntry.snapTile = snapTile;
            this._pendingBackups.push(bEntry);
            queuedAnyAsync = true;
          } else {
            gl.bindFramebuffer(gl.FRAMEBUFFER, this._backupScratchFbo.fbo);
            gl.viewport(0, 0, rw, rh);
            gl.uniform4f(this._backupUnpremultLocs.u_pxRect, rx, ry, rw, rh);
            gl.drawArrays(gl.TRIANGLES, 0, 6);
            this._readBackupTileSync(gl, bEntry, this._backupScratchFbo, false);
          }
        } else {
          gl.bindFramebuffer(gl.FRAMEBUFFER, this._backupScratchFbo.fbo);
          gl.viewport(0, 0, rw, rh);
          gl.uniform4f(this._backupUnpremultLocs.u_pxRect, rx, ry, rw, rh);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
          this._readBackupTileSync(gl, bEntry, this._backupScratchFbo, false);
        }
      }

      if (queuedAnyAsync) {
        gl.flush();
      }
      return true;
    } finally {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, prevPbo || null);
      gl.pixelStorei(gl.PACK_ALIGNMENT, prevPackAlign || 4);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, prevTex0 || null);
      gl.activeTexture(prevActiveTex);
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo || null);
      if (prevViewport && prevViewport.length === 4) {
        gl.viewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
      }
      if (prevScissor) gl.enable(gl.SCISSOR_TEST);
      else gl.disable(gl.SCISSOR_TEST);
      if (prevBlend) gl.enable(gl.BLEND);
      else gl.disable(gl.BLEND);
      gl.useProgram(prevProg || null);
      gl.bindVertexArray(prevVao || null);

      if (queuedAnyAsync) {
        this._schedulePump();
      }
    }
  }

  _jobMatchesChunk(job, cxCyKey, layer, projId) {
    if (job.layer !== layer || job.projId !== projId) return false;
    const keys = job.chunkKeys;
    for (let i = 0; i < keys.length; i++) {
      if (keys[i] === cxCyKey) return true;
    }
    return false;
  }

  // Non-blocking drain first, then wait/drain ONLY up to the last matching FIFO entry
  // so unrelated trailing PBOs remain in flight asynchronously.
  _drainInFlightUpTo(gl, targetEngine, matchFn) {
    if (this._inFlight.length === 0) return false;
    let drainedAny = this._drainSignaledCommits(gl, targetEngine, 0, 0);
    let lastIdx = -1;
    for (let i = this._inFlight.length - 1; i >= 0; i--) {
      if (matchFn(this._inFlight[i])) {
        lastIdx = i;
        break;
      }
    }
    if (lastIdx === -1) return drainedAny;
    gl.finish();
    for (let i = 0; i <= lastIdx; i++) {
      const entry = this._inFlight.shift();
      this._completeInFlightEntry(gl, targetEngine, entry);
      drainedAny = true;
    }
    return drainedAny;
  }

  flushForChunk(engine, cx, cy, layer, projId = null) {
    if (!this.hasPending()) return false;
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const pid = projId || (targetEngine && targetEngine.currentProjectId) || 'default';
    if (!this.hasPendingForChunk(cx, cy, layer, pid)) return false;

    const gl = this._getGl();
    if (!gl) {
      this.onContextLost();
      return false;
    }

    const cxCyKey = `${cx},${cy}`;
    let hasInFlightMatch = false;
    for (let i = 0; i < this._inFlight.length; i++) {
      if (this._jobMatchesChunk(this._inFlight[i].job, cxCyKey, layer, pid)) {
        hasInFlightMatch = true;
        break;
      }
    }
    let hasPendingMatch = false;
    if (this._pending.length > 0) {
      for (let i = 0; i < this._pending.length; i++) {
        if (this._jobMatchesChunk(this._pending[i], cxCyKey, layer, pid)) {
          hasPendingMatch = true;
          break;
        }
      }
    }
    if (!hasInFlightMatch && !hasPendingMatch) return false;

    // Save caller GL state so callers invoking flushForChunk mid-shader-loop never get viewport/FBO/program clobbered
    const prevProg = gl.getParameter(gl.CURRENT_PROGRAM);
    const prevVao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const prevActiveTex = gl.getParameter(gl.ACTIVE_TEXTURE);
    gl.activeTexture(gl.TEXTURE0);
    const prevTex0 = gl.getParameter(gl.TEXTURE_BINDING_2D);
    const prevViewport = gl.getParameter(gl.VIEWPORT);
    const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
    const prevScissorBox = prevScissor ? gl.getParameter(gl.SCISSOR_BOX) : null;
    const prevBlend = gl.isEnabled(gl.BLEND);
    const prevPbo = gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING);
    const prevPackAlign = gl.getParameter(gl.PACK_ALIGNMENT);
    const prevClearColor = gl.getParameter(gl.COLOR_CLEAR_VALUE);

    let didWork = false;
    try {
      // 1. Drain only up through the last matching in-flight entry (preserves trailing async PBOs!)
      if (hasInFlightMatch) {
        didWork = this._drainInFlightUpTo(
          gl,
          targetEngine,
          (entry) => this._jobMatchesChunk(entry.job, cxCyKey, layer, pid)
        ) || didWork;
      }

      // 2. Drain ONLY matching pending jobs in FIFO order, leaving other chunks queued asynchronously
      if (hasPendingMatch && this._pending.length > 0 && this.hasPendingForChunk(cx, cy, layer, pid)) {
        const kept = [];
        for (let i = 0; i < this._pending.length; i++) {
          const job = this._pending[i];
          if (this._jobMatchesChunk(job, cxCyKey, layer, pid)) {
            this._removePendingMeta(job);
            this._removeChunkIndex(job);
            this._executeJobSync(targetEngine, job);
            didWork = true;
          } else {
            kept.push(job);
          }
        }
        this._pending = kept;
      }
    } finally {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, prevPbo || null);
      gl.pixelStorei(gl.PACK_ALIGNMENT, prevPackAlign || 4);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, prevTex0 || null);
      gl.activeTexture(prevActiveTex);
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo || null);
      if (prevViewport && prevViewport.length === 4) {
        gl.viewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
      }
      if (prevScissor) {
        gl.enable(gl.SCISSOR_TEST);
        if (prevScissorBox && prevScissorBox.length === 4) {
          gl.scissor(prevScissorBox[0], prevScissorBox[1], prevScissorBox[2], prevScissorBox[3]);
        }
      } else {
        gl.disable(gl.SCISSOR_TEST);
      }
      if (prevBlend) gl.enable(gl.BLEND);
      else gl.disable(gl.BLEND);
      if (prevClearColor && prevClearColor.length === 4) {
        gl.clearColor(prevClearColor[0], prevClearColor[1], prevClearColor[2], prevClearColor[3]);
      }
      gl.useProgram(prevProg || null);
      gl.bindVertexArray(prevVao || null);
    }

    if (!this.hasPending()) {
      this._resolveDoneCallbacksIfIdle();
    }
    return didWork;
  }

  flushByOwner(engine, owner, predicate = null) {
    if (!owner || !this.hasPendingForOwner(owner)) return;
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const gl = this._getGl();
    if (!gl) {
      this.onContextLost();
      return;
    }

    let hasInFlightMatch = false;
    for (let i = 0; i < this._inFlight.length; i++) {
      const job = this._inFlight[i].job;
      if (this._jobHasOwner(job, owner) && (!predicate || predicate(job))) {
        hasInFlightMatch = true;
        break;
      }
    }
    if (hasInFlightMatch) {
      this._drainInFlightUpTo(
        gl,
        targetEngine,
        (entry) => this._jobHasOwner(entry.job, owner) && (!predicate || predicate(entry.job))
      );
    }

    if (this._pending.length > 0 && this.hasPendingForOwner(owner)) {
      const kept = [];
      let ranRender = false;
      for (let i = 0; i < this._pending.length; i++) {
        const job = this._pending[i];
        if (this._jobHasOwner(job, owner) && (!predicate || predicate(job))) {
          this._removePendingMeta(job);
          this._removeChunkIndex(job);
          this._executeJobSync(targetEngine, job);
          ranRender = true;
        } else {
          kept.push(job);
        }
      }
      this._pending = kept;
      if (ranRender) {
        this._restoreGlStateAfterRender(gl);
      }
    }

    if (!this.hasPending()) {
      this._resolveDoneCallbacksIfIdle();
    }
  }

  flushAndDiscardByOwner(engine, owner, keepPredicate) {
    if (!owner || !this.hasPendingForOwner(owner)) return;
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const gl = this._getGl();
    if (!gl) {
      this.onContextLost();
      return;
    }

    let hasKeepInFlight = false;
    for (let i = 0; i < this._inFlight.length; i++) {
      const entry = this._inFlight[i];
      if (!this._jobHasOwner(entry.job, owner)) continue;
      if (keepPredicate && keepPredicate(entry.job)) {
        hasKeepInFlight = true;
      } else {
        entry.discarded = true;
      }
    }
    if (hasKeepInFlight) {
      this._drainInFlightUpTo(
        gl,
        targetEngine,
        (entry) => !entry.discarded && this._jobHasOwner(entry.job, owner) && (!keepPredicate || keepPredicate(entry.job))
      );
    }

    if (this._pending.length > 0 && this.hasPendingForOwner(owner)) {
      const kept = [];
      let ranRender = false;
      for (let i = 0; i < this._pending.length; i++) {
        const job = this._pending[i];
        if (this._jobHasOwner(job, owner)) {
          this._removePendingMeta(job);
          this._removeChunkIndex(job);
          if (keepPredicate && keepPredicate(job)) {
            this._executeJobSync(targetEngine, job);
            ranRender = true;
          } else {
            this._finishJobBatch(job);
          }
        } else {
          kept.push(job);
        }
      }
      this._pending = kept;
      if (ranRender) {
        this._restoreGlStateAfterRender(gl);
      }
    }

    if (!this.hasPending()) {
      this._resolveDoneCallbacksIfIdle();
    }
  }

  forEachInFlightForOwner(owner, fn) {
    if (!owner || typeof fn !== 'function') return;
    for (let i = 0; i < this._inFlight.length; i++) {
      const job = this._inFlight[i].job;
      if (this._jobHasOwner(job, owner)) fn(job, true);
    }
    for (let i = 0; i < this._pending.length; i++) {
      const job = this._pending[i];
      if (this._jobHasOwner(job, owner)) fn(job, false);
    }
  }

  flushByProject(engine, projId) {
    if (!this.hasPending()) return;
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const gl = this._getGl();
    if (!gl) {
      this.onContextLost();
      return;
    }

    this._flushBackups(gl, projId);

    let hasInFlightProj = false;
    for (let i = 0; i < this._inFlight.length; i++) {
      if (this._inFlight[i].job.projId === projId) {
        hasInFlightProj = true;
        break;
      }
    }
    if (hasInFlightProj) {
      this._drainInFlightUpTo(
        gl,
        targetEngine,
        (entry) => entry.job.projId === projId
      );
    }

    if (this._pending.length > 0) {
      const kept = [];
      for (let i = 0; i < this._pending.length; i++) {
        const job = this._pending[i];
        if (job.projId === projId) {
          this._removePendingMeta(job);
          this._removeChunkIndex(job);
          this._executeJobSync(targetEngine, job);
        } else {
          kept.push(job);
        }
      }
      this._pending = kept;
      this._restoreGlStateAfterRender(gl);
    }

    this._resolveDoneCallbacksIfIdle();
  }

  flush(engine = null) {
    if (!this.hasPending()) {
      this._resolveDoneCallbacksIfIdle();
      return;
    }
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const gl = this._getGl();
    if (!gl) {
      this.onContextLost();
      return;
    }

    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }

    this._flushBackups(gl, null);

    if (this._inFlight.length > 0) {
      gl.finish();
      while (this._inFlight.length > 0) {
        const entry = this._inFlight.shift();
        this._completeInFlightEntry(gl, targetEngine, entry);
      }
    }

    while (this._pending.length > 0) {
      const job = this._pending.shift();
      this._removePendingMeta(job);
      this._removeChunkIndex(job);
      this._executeJobSync(targetEngine, job);
    }

    this._chunkCounts.clear();
    this._pendingCoalesceMap.clear();
    this._ownerCounts.clear();
    this._pinnedCount = 0;
    this._pendingDuringStrokeCount = 0;
    this._restoreGlStateAfterRender(gl);
    this._resolveDoneCallbacksIfIdle();
  }

  whenDone(cb) {
    if (typeof cb !== 'function') return;
    if (!this.hasPending()) {
      cb();
      return;
    }
    this._doneCallbacks.push(cb);
    this._schedulePump();
  }

  whenDoneForOwner(owner, cb) {
    if (typeof cb !== 'function') return;
    if (!owner || !this.hasPendingForOwner(owner)) {
      cb();
      return;
    }
    let list = this._ownerDoneCallbacks.get(owner);
    if (!list) {
      list = [];
      this._ownerDoneCallbacks.set(owner, list);
    }
    list.push(cb);
    this._schedulePump();
  }

  discardByOwner(owner) {
    if (!owner) return;
    for (let i = 0; i < this._inFlight.length; i++) {
      if (this._jobHasOwner(this._inFlight[i].job, owner)) {
        this._inFlight[i].discarded = true;
      }
    }
    if (this._pending.length > 0) {
      const kept = [];
      for (let i = 0; i < this._pending.length; i++) {
        const job = this._pending[i];
        if (this._jobHasOwner(job, owner)) {
          this._removePendingMeta(job);
          this._removeChunkIndex(job);
          this._finishJobBatch(job);
        } else {
          kept.push(job);
        }
      }
      this._pending = kept;
    }
    const cbs = this._ownerDoneCallbacks.get(owner);
    if (cbs && !this.hasPendingForOwner(owner)) {
      this._ownerDoneCallbacks.delete(owner);
      for (let i = 0; i < cbs.length; i++) {
        try { cbs[i](); } catch (_) {}
      }
    }
    if (!this.hasPending()) {
      this._resolveDoneCallbacksIfIdle();
    }
  }

  onContextLost() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    while (this._inFlight.length > 0) {
      const entry = this._inFlight.shift();
      this._finishJobBatch(entry.job);
    }
    while (this._pending.length > 0) {
      const job = this._pending.shift();
      this._finishJobBatch(job);
    }
    while (this._inFlightBackups.length > 0) {
      const bEntry = this._inFlightBackups.shift();
      bEntry.cancelled = true;
      bEntry.resolved = true;
      if (bEntry.entry) {
        bEntry.entry._pboAborted = true;
        bEntry.entry._pboPending = false;
      }
    }
    while (this._pendingBackups.length > 0) {
      const bEntry = this._pendingBackups.shift();
      bEntry.cancelled = true;
      bEntry.resolved = true;
      bEntry.snapTile = null;
      if (bEntry.entry) {
        bEntry.entry._pboAborted = true;
        bEntry.entry._pboPending = false;
      }
    }
    this._chunkCounts.clear();
    this._pendingCoalesceMap.clear();
    this._ownerCounts.clear();
    this._pinnedCount = 0;
    this._pendingDuringStrokeCount = 0;
    if (this._ownerDoneCallbacks.size > 0) {
      this._ownerDoneCallbacks.forEach((cbs) => {
        for (let i = 0; i < cbs.length; i++) {
          try { cbs[i](); } catch (_) {}
        }
      });
      this._ownerDoneCallbacks.clear();
    }
    this._pboSlots = [];
    this._backupPboSlots = [];
    this._backupTilePool = [];
    this._backupScratchFbo = null;
    this._backupUnpremultProg = null;
    this._backupUnpremultLocs = null;
    this._resolveDoneCallbacksIfIdle();
  }

  trimPooledResources({ aggressive = true } = {}) {
    if (this.hasPending()) return;
    const gl = this._getGl();
    if (aggressive) {
      if (gl) {
        for (let i = 0; i < this._pboSlots.length; i++) {
          try { gl.deleteBuffer(this._pboSlots[i].pbo); } catch (_) {}
        }
        this._pboSlots = [];
        for (let i = 0; i < this._backupPboSlots.length; i++) {
          try { gl.deleteBuffer(this._backupPboSlots[i].pbo); } catch (_) {}
        }
        this._backupPboSlots = [];
        while (this._backupTilePool.length > 0) {
          this._destroyBackupTarget(gl, this._backupTilePool.pop());
        }
        if (this._backupScratchFbo) {
          this._destroyBackupTarget(gl, this._backupScratchFbo);
          this._backupScratchFbo = null;
        }
      }
      if (this._commitCanvas) {
        this._commitCanvas.width = 0;
        this._commitCanvas.height = 0;
        this._commitCanvas = null;
        this._commitCtx = null;
      }
      this._commitImageData = null;
      this._backupImgDataCache.clear();
      this._readBuf = null;
      this._extraReadBufs = [];
    } else if (gl) {
      while (this._pboSlots.length > 8) {
        const slot = this._pboSlots.pop();
        try { gl.deleteBuffer(slot.pbo); } catch (_) {}
      }
      while (this._backupPboSlots.length > 8) {
        const slot = this._backupPboSlots.pop();
        try { gl.deleteBuffer(slot.pbo); } catch (_) {}
      }
      while (this._backupTilePool.length > 8) {
        this._destroyBackupTarget(gl, this._backupTilePool.pop());
      }
    }
  }

  dispose() {
    this._disposed = true;
    const gl = this._getGl();
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    while (this._inFlight.length > 0) {
      const entry = this._inFlight.shift();
      if (gl && entry.sync) {
        try { gl.deleteSync(entry.sync); } catch (_) {}
      }
      this._finishJobBatch(entry.job);
    }
    while (this._pending.length > 0) {
      const job = this._pending.shift();
      this._finishJobBatch(job);
    }
    while (this._inFlightBackups.length > 0) {
      const bEntry = this._inFlightBackups.shift();
      if (gl && bEntry.sync) {
        try { gl.deleteSync(bEntry.sync); } catch (_) {}
      }
      if (gl && bEntry.snapTile) {
        this._destroyBackupTarget(gl, bEntry.snapTile);
      }
      bEntry.cancelled = true;
      bEntry.resolved = true;
      if (bEntry.entry) {
        bEntry.entry._pboAborted = true;
        bEntry.entry._pboPending = false;
      }
    }
    while (this._pendingBackups.length > 0) {
      const bEntry = this._pendingBackups.shift();
      if (gl && bEntry.snapTile) {
        this._destroyBackupTarget(gl, bEntry.snapTile);
      }
      bEntry.cancelled = true;
      bEntry.resolved = true;
      if (bEntry.entry) {
        bEntry.entry._pboAborted = true;
        bEntry.entry._pboPending = false;
      }
    }
    this._chunkCounts.clear();
    this._pendingCoalesceMap.clear();
    this._ownerCounts.clear();
    this._pinnedCount = 0;
    this._pendingDuringStrokeCount = 0;
    if (this._ownerDoneCallbacks.size > 0) {
      this._ownerDoneCallbacks.forEach((cbs) => {
        for (let i = 0; i < cbs.length; i++) {
          try { cbs[i](); } catch (_) {}
        }
      });
      this._ownerDoneCallbacks.clear();
    }
    if (gl) {
      for (let i = 0; i < this._pboSlots.length; i++) {
        try { gl.deleteBuffer(this._pboSlots[i].pbo); } catch (_) {}
      }
      for (let i = 0; i < this._backupPboSlots.length; i++) {
        try { gl.deleteBuffer(this._backupPboSlots[i].pbo); } catch (_) {}
      }
      while (this._backupTilePool.length > 0) {
        this._destroyBackupTarget(gl, this._backupTilePool.pop());
      }
      if (this._backupScratchFbo) {
        this._destroyBackupTarget(gl, this._backupScratchFbo);
      }
      if (this._backupUnpremultProg) {
        try { gl.deleteProgram(this._backupUnpremultProg); } catch (_) {}
      }
    }
    this._pboSlots = [];
    this._backupPboSlots = [];
    this._backupTilePool = [];
    this._backupScratchFbo = null;
    this._backupUnpremultProg = null;
    this._backupUnpremultLocs = null;
    if (this._commitCanvas) {
      this._commitCanvas.width = 0;
      this._commitCanvas.height = 0;
      this._commitCanvas = null;
      this._commitCtx = null;
    }
    this._commitImageData = null;
    this._backupImgDataCache.clear();
    this._readBuf = null;
    this._extraReadBufs = [];
    this._resolveDoneCallbacksIfIdle();
  }
}
