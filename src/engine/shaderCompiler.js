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
      const gapMs = Math.max(6, Math.min(12, ms * 0.5));
      requestAnimationFrame(() => setTimeout(finish, gapMs));
      setTimeout(finish, Math.max(180, ms * 12));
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
  return { prog, vs, fs, polls: 0, phase: 'link' };
}

export function finalizePendingProgram(gl, pending, label = '', spec = null) {
  if (!pending || !gl || gl.isContextLost()) return null;
  if (!pending.vs && spec) {
    pending.vs = compileShaderRaw(gl, gl.VERTEX_SHADER, spec.vs);
  }
  if (!pending.fs && spec) {
    pending.fs = compileShaderRaw(gl, gl.FRAGMENT_SHADER, spec.fs);
  }
  if (!pending.prog) {
    if (!pending.vs || !pending.fs) {
      if (pending.vs) gl.deleteShader(pending.vs);
      if (pending.fs) gl.deleteShader(pending.fs);
      return null;
    }
    const prog = gl.createProgram();
    if (!prog) {
      gl.deleteShader(pending.vs);
      gl.deleteShader(pending.fs);
      return null;
    }
    gl.attachShader(prog, pending.vs);
    gl.attachShader(prog, pending.fs);
    gl.linkProgram(prog);
    pending.prog = prog;
    pending.phase = 'link';
  }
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
    const prog = finalizePendingProgram(gl, pending, spec.label || spec.prop, spec);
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
  const concurrency = Math.max(1, Math.min(6, opts.concurrency || 1));
  const yieldMs = opts.yieldMs !== undefined ? opts.yieldMs : 14;
  const preferRaf = !!opts.preferRaf;
  const splitCompile = opts.splitCompile !== undefined ? !!opts.splitCompile : (concurrency === 1 && preferRaf);
  const frameBudgetMs = Math.max(4, Number.isFinite(opts.frameBudgetMs) ? opts.frameBudgetMs : 14);
  const shouldAbort = opts.shouldAbort || null;
  const onProgress = opts.onProgress || null;
  const onStageTick = opts.onStageTick || null;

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
  const maxPolls = ext ? 900 : 120;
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

    const fillStart = (typeof performance !== 'undefined') ? performance.now() : 0;

    // Fill sliding window up to `concurrency`, stopping early if ANGLE parse spent frameBudgetMs
    let didHeavyCompile = false;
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
        if (splitCompile) {
          const vs = compileShaderRaw(gl, gl.VERTEX_SHADER, spec.vs);
          if (!vs) return false;
          pending = { prog: null, vs, fs: null, polls: 0, phase: 'vs' };
          target._pendingProgs.set(spec.prop, pending);
          didHeavyCompile = true;
        } else {
          pending = startProgramCompile(gl, spec.vs, spec.fs);
          if (!pending) return false;
          target._pendingProgs.set(spec.prop, pending);
          didHeavyCompile = true;
        }
      }
      inFlight.push({ spec, pending });
      if (didHeavyCompile && splitCompile) break;
      if (typeof performance !== 'undefined' && (performance.now() - fillStart) >= frameBudgetMs) {
        break;
      }
    }

    if (inFlight.length === 0) break;

    if (onProgress && inFlight.length > 0) {
      let inFlightFrac = 0;
      for (let i = 0; i < inFlight.length; i++) {
        const p = inFlight[i].pending;
        if (p.phase === 'vs') inFlightFrac += 0.12;
        else if (p.phase === 'fs') inFlightFrac += 0.30;
        else inFlightFrac += 0.42 + 0.46 * (1 - Math.exp(-p.polls * 0.16));
      }
      const activeSpec = inFlight[0].spec;
      emitProgress(
        Math.min(total - 0.02, done + Math.min(inFlight.length * 0.88, inFlightFrac)),
        activeSpec.label || activeSpec.prop
      );
    }

    // Yield control so browser paint, pointer cursor, and interactive canvas respond smoothly
    await yieldBrowserSlice(yieldMs, preferRaf);
    onStageTick?.();

    if (gl.isContextLost() || shouldAbort?.()) {
      return false;
    }

    const advanceStart = (typeof performance !== 'undefined') ? performance.now() : 0;

    // Advance split stages or poll completion status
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

      if (pending.phase === 'vs') {
        if (typeof performance !== 'undefined' && (performance.now() - advanceStart) >= frameBudgetMs) {
          continue;
        }
        const fs = compileShaderRaw(gl, gl.FRAGMENT_SHADER, spec.fs);
        if (!fs) return false;
        pending.fs = fs;
        pending.phase = 'fs';
        continue;
      }

      if (pending.phase === 'fs') {
        if (typeof performance !== 'undefined' && (performance.now() - advanceStart) >= frameBudgetMs) {
          continue;
        }
        const prog = gl.createProgram();
        if (!prog) return false;
        gl.attachShader(prog, pending.vs);
        gl.attachShader(prog, pending.fs);
        gl.linkProgram(prog);
        pending.prog = prog;
        pending.phase = 'link';
        continue;
      }

      pending.polls++;
      let ready = true;
      if (ext && pending.polls < maxPolls) {
        ready = !!gl.getProgramParameter(pending.prog, ext.COMPLETION_STATUS_KHR);
      }
      if (ready) {
        target._pendingProgs.delete(spec.prop);
        const prog = finalizePendingProgram(gl, pending, label, spec);
        inFlight.splice(i, 1);
        if (!prog) return false;
        attachLinkedProgram(gl, target, spec, prog);
        done++;
        emitProgress(done, label);
        if (done < total && (splitCompile || (typeof performance !== 'undefined' && (performance.now() - advanceStart) >= frameBudgetMs))) {
          break;
        }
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
