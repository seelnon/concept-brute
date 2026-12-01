/**
 * Non-Blocking WebGL2 Parallel & Lazy Shader Compiler
 *
 * Uses KHR_parallel_shader_compile + time-sliced micro-batches (1-2 programs
 * in flight at a time) so shader compilation and linking never freeze the main
 * thread, loading UI, or other browser tabs (e.g., video playback).
 *
 * If a tool is invoked synchronously before background compilation finishes,
 * ensureSpecSync / ensureSpecsSync seamlessly finalizes any in-flight programs
 * and compiles only the remaining required ones on demand.
 */

const _parallelExtCache = new WeakMap();

export function getParallelCompileExt(gl) {
  if (!gl || gl.isContextLost()) return null;
  if (_parallelExtCache.has(gl)) return _parallelExtCache.get(gl);
  const ext = gl.getExtension('KHR_parallel_shader_compile') || null;
  _parallelExtCache.set(gl, ext);
  return ext;
}

export function yieldBrowserSlice(ms = 14, preferRaf = false) {
  return new Promise((resolve) => {
    if (preferRaf && typeof requestAnimationFrame === 'function' && (typeof document === 'undefined' || !document.hidden)) {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        resolve();
      };
      requestAnimationFrame(() => setTimeout(finish, 0));
      setTimeout(finish, Math.max(24, ms * 2));
    } else {
      setTimeout(resolve, Math.max(1, ms));
    }
  });
}

function compileShaderRaw(gl, type, source) {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  return shader;
}

export function startProgramCompile(gl, vsSrc, fsSrc) {
  if (!gl || gl.isContextLost()) return null;
  const vs = compileShaderRaw(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShaderRaw(gl, gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const prog = gl.createProgram();
  if (!prog) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  return { prog, vs, fs, polls: 0 };
}

export function finalizePendingProgram(gl, pending, label = '') {
  if (!pending || !gl || gl.isContextLost()) return null;
  const { prog, vs, fs } = pending;
  const linked = gl.getProgramParameter(prog, gl.LINK_STATUS);
  if (!linked) {
    const vsOk = vs ? gl.getShaderParameter(vs, gl.COMPILE_STATUS) : true;
    const fsOk = fs ? gl.getShaderParameter(fs, gl.COMPILE_STATUS) : true;
    if (!vsOk) console.error(`WebGL2 VS Error (${label}):`, gl.getShaderInfoLog(vs));
    if (!fsOk) console.error(`WebGL2 FS Error (${label}):`, gl.getShaderInfoLog(fs));
    console.error(`WebGL2 Program Link Error (${label}):`, gl.getProgramInfoLog(prog));
    gl.deleteProgram(prog);
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  if (vs) gl.deleteShader(vs);
  if (fs) gl.deleteShader(fs);
  return prog;
}

export function compileProgramSync(gl, vsSrc, fsSrc, label = '') {
  const pending = startProgramCompile(gl, vsSrc, fsSrc);
  if (!pending) return null;
  return finalizePendingProgram(gl, pending, label);
}

export function cacheUniforms(gl, prog, names) {
  const locs = {};
  if (!gl || !prog || !names) return locs;
  for (let i = 0; i < names.length; i++) {
    locs[names[i]] = gl.getUniformLocation(prog, names[i]);
  }
  return locs;
}

function attachLinkedProgram(gl, target, spec, prog) {
  if (!prog) return null;
  target[spec.prop] = prog;
  if (spec.locsProp && spec.uniforms) {
    target[spec.locsProp] = cacheUniforms(gl, prog, spec.uniforms);
  }
  if (typeof spec.onLinked === 'function') {
    spec.onLinked(prog, gl);
  }
  return prog;
}

export function ensureSpecSync(gl, target, spec) {
  if (!gl || gl.isContextLost() || !target || !spec) return null;
  if (target[spec.prop]) return target[spec.prop];

  const pendingMap = target._pendingProgs;
  if (pendingMap && pendingMap.has(spec.prop)) {
    const pending = pendingMap.get(spec.prop);
    pendingMap.delete(spec.prop);
    const prog = finalizePendingProgram(gl, pending, spec.label || spec.prop);
    return attachLinkedProgram(gl, target, spec, prog);
  }

  const prog = compileProgramSync(gl, spec.vs, spec.fs, spec.label || spec.prop);
  return attachLinkedProgram(gl, target, spec, prog);
}

export function ensureSpecsSync(gl, target, specs, tier = 'core') {
  if (!gl || gl.isContextLost() || !target || !Array.isArray(specs)) return false;
  for (let i = 0; i < specs.length; i++) {
    const spec = specs[i];
    if (tier !== null && (spec.tier || 'core') !== tier) continue;
    const prog = ensureSpecSync(gl, target, spec);
    if (!prog) return false;
  }
  return true;
}

export async function compileSpecsAsync(gl, target, specs, opts = {}) {
  if (!gl || gl.isContextLost() || !target || !Array.isArray(specs)) return false;

  const tier = opts.tier !== undefined ? opts.tier : 'core';
  const concurrency = Math.max(1, Math.min(2, opts.concurrency || 1));
  const yieldMs = opts.yieldMs !== undefined ? opts.yieldMs : 14;
  const preferRaf = !!opts.preferRaf;
  const shouldAbort = opts.shouldAbort || null;
  const onProgress = opts.onProgress || null;

  if (!target._pendingProgs) {
    target._pendingProgs = new Map();
  }

  const todo = [];
  for (let i = 0; i < specs.length; i++) {
    const spec = specs[i];
    if (tier !== null && (spec.tier || 'core') !== tier) continue;
    if (!target[spec.prop]) {
      todo.push(spec);
    }
  }

  const total = todo.length;
  if (total === 0) return true;

  const ext = getParallelCompileExt(gl);
  const inFlight = [];
  let cursor = 0;
  let done = 0;
  let lastProgressVal = 0;
  const emitProgress = (val, label) => {
    if (!onProgress) return;
    const clamped = Math.max(lastProgressVal, Math.min(total, val));
    lastProgressVal = clamped;
    onProgress(clamped, total, label);
  };

  while (done < total) {
    if (gl.isContextLost() || shouldAbort?.()) {
      return false;
    }

    // Fill sliding window up to `concurrency`
    while (inFlight.length < concurrency && cursor < todo.length) {
      const spec = todo[cursor++];
      const label = spec.label || spec.prop;
      if (target[spec.prop]) {
        done++;
        emitProgress(done, label);
        continue;
      }
      let pending = target._pendingProgs.get(spec.prop);
      if (!pending) {
        pending = startProgramCompile(gl, spec.vs, spec.fs);
        if (!pending) return false;
        target._pendingProgs.set(spec.prop, pending);
      }
      inFlight.push({ spec, pending });
    }

    if (inFlight.length === 0) break;

    if (onProgress && inFlight.length > 0) {
      let inFlightFrac = 0;
      for (let i = 0; i < inFlight.length; i++) {
        inFlightFrac += 0.08 + 0.78 * (1 - Math.exp(-inFlight[i].pending.polls * 0.16));
      }
      const activeSpec = inFlight[0].spec;
      emitProgress(
        Math.min(total - 0.02, done + Math.min(inFlight.length * 0.85, inFlightFrac)),
        activeSpec.label || activeSpec.prop
      );
    }

    // Yield control so browser paint, UI updates, and other tabs run smoothly
    await yieldBrowserSlice(yieldMs, preferRaf);

    if (gl.isContextLost() || shouldAbort?.()) {
      return false;
    }

    // Poll completion status without stalling the GPU/main thread
    for (let i = inFlight.length - 1; i >= 0; i--) {
      const item = inFlight[i];
      const { spec, pending } = item;
      const label = spec.label || spec.prop;

      // Sync fallback may have completed this spec during the yield
      if (target[spec.prop]) {
        inFlight.splice(i, 1);
        done++;
        emitProgress(done, label);
        continue;
      }

      pending.polls++;
      let ready = true;
      if (ext && pending.polls < 120) {
        ready = !!gl.getProgramParameter(pending.prog, ext.COMPLETION_STATUS_KHR);
      }
      if (ready) {
        target._pendingProgs.delete(spec.prop);
        const prog = finalizePendingProgram(gl, pending, label);
        inFlight.splice(i, 1);
        if (!prog) return false;
        attachLinkedProgram(gl, target, spec, prog);
        done++;
        emitProgress(done, label);
      }
    }
  }

  return true;
}

export function cleanupPendingProgs(gl, target) {
  if (!target || !target._pendingProgs) return;
  if (gl && !gl.isContextLost()) {
    target._pendingProgs.forEach((pending) => {
      if (pending?.prog) gl.deleteProgram(pending.prog);
      if (pending?.vs) gl.deleteShader(pending.vs);
      if (pending?.fs) gl.deleteShader(pending.fs);
    });
  }
  target._pendingProgs.clear();
}
