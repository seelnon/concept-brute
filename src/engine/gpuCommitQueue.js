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
const MAX_PBO_SLOTS = 24;
const ASYNC_FRAME_BUDGET_MS = 2.0;
const MAX_DISPATCH_PER_SLICE = 6;
const MAX_DRAIN_WAIT_FRAMES = 600;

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
    this._doneCallbacks = [];
    this._rafId = null;
    this._disposed = false;
    this._readBuf = null;
    this._commitCanvas = null;
    this._commitCtx = null;
    this._commitImageData = null;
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

  hasPending() {
    return this._pending.length > 0 || this._inFlight.length > 0;
  }

  hasPendingForChunk(cx, cy, layer, projId = 'default') {
    if (this._pending.length === 0 && this._inFlight.length === 0) return false;
    const key = `${projId}|${layer}|${cx},${cy}`;
    return (this._chunkCounts.get(key) || 0) > 0;
  }

  _addChunkIndex(job) {
    const keys = job.chunkKeys;
    if (!keys || keys.length === 0) return;
    const prefix = `${job.projId}|${job.layer}|`;
    for (let i = 0; i < keys.length; i++) {
      const k = prefix + keys[i];
      this._chunkCounts.set(k, (this._chunkCounts.get(k) || 0) + 1);
    }
  }

  _removeChunkIndex(job) {
    const keys = job.chunkKeys;
    if (!keys || keys.length === 0) return;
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

  _finishJobBatch(job) {
    const batch = job && job.batch;
    if (!batch) return;
    batch.remaining--;
    if (batch.remaining <= 0 && !batch.released) {
      batch.releaseTiles();
    }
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

  _executeJobSync(engine, job) {
    const gl = this._getGl();
    if (!gl || this._disposed) {
      this._finishJobBatch(job);
      return;
    }
    const rw = job.rw | 0;
    const rh = job.rh | 0;
    const byteLen = rw * rh * 4;
    if (rw <= 0 || rh <= 0 || byteLen <= 0 || byteLen > TILE_BYTES) {
      this._finishJobBatch(job);
      return;
    }

    const prep = job.renderSource(gl, engine, job);
    if (!prep) {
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
      job.writeBytes(engine, view, rw, rh, job, this);
    } finally {
      this._finishJobBatch(job);
    }
  }

  _dispatchJobAsync(gl, engine, job) {
    const rw = job.rw | 0;
    const rh = job.rh | 0;
    const byteLen = rw * rh * 4;
    if (rw <= 0 || rh <= 0 || byteLen <= 0 || byteLen > TILE_BYTES) {
      this._removeChunkIndex(job);
      this._finishJobBatch(job);
      return true;
    }

    const slot = this._acquirePboSlot(gl);
    if (!slot) return false;

    const prep = job.renderSource(gl, engine, job);
    if (!prep) {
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
        job.writeBytes(engine, view, rw, rh, job, this);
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

  _completeInFlightEntry(gl, engine, entry) {
    const { job, slot, sync, byteLen, discarded } = entry;
    if (sync && gl) {
      try { gl.deleteSync(sync); } catch (_) {}
    }
    try {
      if (!discarded && gl && !this._disposed) {
        const { readBuf } = this._ensureScratch();
        const view = readBuf.subarray(0, byteLen);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, view);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        job.writeBytes(engine, view, job.rw | 0, job.rh | 0, job, this);
      }
    } finally {
      slot.busy = false;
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

    for (let i = 0; i < jobs.length; i++) {
      const job = jobs[i];
      job.batch = batch;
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
      // Ensure prior queued work affecting these chunks completes first in order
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

    for (let i = 0; i < jobs.length; i++) {
      const job = jobs[i];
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

    // 1. Poll & drain completed PBOs within frame budget
    while (this._inFlight.length > 0) {
      const entry = this._inFlight[0];
      let status = gl.SIGNALED;
      if (entry.sync) {
        status = gl.clientWaitSync(entry.sync, 0, 0);
      }
      if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
        this._inFlight.shift();
        this._completeInFlightEntry(gl, engine, entry);
        drainedAny = true;
        if ((performance.now() - t0) >= budgetMs && this._inFlight.length > 0) {
          break;
        }
      } else if (status === gl.WAIT_FAILED) {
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

    // 2. Dispatch next queued jobs only when not mid-stroke to avoid mid-stroke GPU stalls
    if (!engine.isDrawing && this._pending.length > 0 && !this._pboFailed) {
      let dispatched = 0;
      while (
        this._pending.length > 0 &&
        dispatched < MAX_DISPATCH_PER_SLICE &&
        (performance.now() - t0) < budgetMs
      ) {
        const nextJob = this._pending[0];
        if (!this._dispatchJobAsync(gl, engine, nextJob)) {
          break;
        }
        this._pending.shift();
        dispatched++;
        didGlWork = true;
      }
      if (didGlWork) {
        this._restoreGlStateAfterRender(gl);
        gl.flush();
      }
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

  _jobMatchesChunk(job, cxCyKey, layer, projId) {
    if (job.layer !== layer || job.projId !== projId) return false;
    const keys = job.chunkKeys;
    for (let i = 0; i < keys.length; i++) {
      if (keys[i] === cxCyKey) return true;
    }
    return false;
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
    let didWork = false;

    // 1. If any in-flight PBO touches this chunk, finish & drain in-flight jobs in FIFO order
    let hasInFlightMatch = false;
    for (let i = 0; i < this._inFlight.length; i++) {
      if (this._jobMatchesChunk(this._inFlight[i].job, cxCyKey, layer, pid)) {
        hasInFlightMatch = true;
        break;
      }
    }
    if (hasInFlightMatch) {
      gl.finish();
      while (this._inFlight.length > 0) {
        const entry = this._inFlight.shift();
        this._completeInFlightEntry(gl, targetEngine, entry);
        didWork = true;
      }
    }

    // 2. Drain ONLY matching pending jobs in FIFO order, leaving other chunks queued asynchronously
    if (this._pending.length > 0 && this.hasPendingForChunk(cx, cy, layer, pid)) {
      const kept = [];
      let ranRender = false;
      for (let i = 0; i < this._pending.length; i++) {
        const job = this._pending[i];
        if (this._jobMatchesChunk(job, cxCyKey, layer, pid)) {
          this._removeChunkIndex(job);
          this._executeJobSync(targetEngine, job);
          ranRender = true;
          didWork = true;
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
    return didWork;
  }

  flushByProject(engine, projId) {
    if (!this.hasPending()) return;
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const gl = this._getGl();
    if (!gl) {
      this.onContextLost();
      return;
    }

    let hasInFlightProj = false;
    for (let i = 0; i < this._inFlight.length; i++) {
      if (this._inFlight[i].job.projId === projId) {
        hasInFlightProj = true;
        break;
      }
    }
    if (hasInFlightProj) {
      gl.finish();
      while (this._inFlight.length > 0) {
        const entry = this._inFlight.shift();
        this._completeInFlightEntry(gl, targetEngine, entry);
      }
    }

    if (this._pending.length > 0) {
      const kept = [];
      for (let i = 0; i < this._pending.length; i++) {
        const job = this._pending[i];
        if (job.projId === projId) {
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

    if (this._inFlight.length > 0) {
      gl.finish();
      while (this._inFlight.length > 0) {
        const entry = this._inFlight.shift();
        this._completeInFlightEntry(gl, targetEngine, entry);
      }
    }

    while (this._pending.length > 0) {
      const job = this._pending.shift();
      this._removeChunkIndex(job);
      this._executeJobSync(targetEngine, job);
    }

    this._chunkCounts.clear();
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

  discardByOwner(owner) {
    if (!owner) return;
    for (let i = 0; i < this._inFlight.length; i++) {
      if (this._inFlight[i].job.owner === owner) {
        this._inFlight[i].discarded = true;
      }
    }
    if (this._pending.length > 0) {
      const kept = [];
      for (let i = 0; i < this._pending.length; i++) {
        const job = this._pending[i];
        if (job.owner === owner) {
          this._removeChunkIndex(job);
          this._finishJobBatch(job);
        } else {
          kept.push(job);
        }
      }
      this._pending = kept;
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
    this._chunkCounts.clear();
    this._pboSlots = [];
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
      }
      if (this._commitCanvas) {
        this._commitCanvas.width = 0;
        this._commitCanvas.height = 0;
        this._commitCanvas = null;
        this._commitCtx = null;
      }
      this._commitImageData = null;
      this._readBuf = null;
    } else if (gl && this._pboSlots.length > 8) {
      while (this._pboSlots.length > 8) {
        const slot = this._pboSlots.pop();
        try { gl.deleteBuffer(slot.pbo); } catch (_) {}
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
    this._chunkCounts.clear();
    if (gl) {
      for (let i = 0; i < this._pboSlots.length; i++) {
        try { gl.deleteBuffer(this._pboSlots[i].pbo); } catch (_) {}
      }
    }
    this._pboSlots = [];
    if (this._commitCanvas) {
      this._commitCanvas.width = 0;
      this._commitCanvas.height = 0;
      this._commitCanvas = null;
      this._commitCtx = null;
    }
    this._commitImageData = null;
    this._readBuf = null;
    this._resolveDoneCallbacksIfIdle();
  }
}
