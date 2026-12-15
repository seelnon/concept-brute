/**
 * Zero-Overlay, Zero-Readback WebGL2 GPU Smudge Engine
 * Architecture:
 * - No 1024x1024 sliding window (eliminates all mid-stroke recentering / readPixels baking stalls).
 * - No gpuRenderer.smudgeOverlay or u_excludeActive cutout (eliminates all white GPU transition seams).
 * - Sparse 256x256 GPU tile cache drawn from a reusable tile pool (orig RGBA8, sim RGBA16F/RGBA8, cov RGBA8).
 * - Pre-allocated 1024x1024 work FBOs assemble only touched 256x256 tiles per move, run 64x64 pickup
 *   + convex premultiplied deposit + coverage envelope compositing entirely on GPU, store updated tiles,
 *   and blit the dirty sub-rect directly into chunk.gpuTextures[layer] on GPU.
 * - Canvas2D chunk synchronization runs once on endStroke() with full Undo & Selection fidelity.
 */

import { backupChunkRect } from '../engine/backupPool.js';
import { collectChunkKeysForWorldRect } from '../engine/gpuCommitQueue.js';
import { GLSL_RYB_MIX } from '../colorUtils.js';
import { hasActivePaintMask, getActivePaintMaskBounds, doesBoxIntersectSelection } from './selection.js';
import {
  compileSpecsAsync,
  ensureSpecsSync,
  cleanupPendingProgs,
  yieldBrowserSlice
} from '../engine/shaderCompiler.js';

const TILE_SIZE = 256;
const WORK_SIZE = 1024;
const MAX_POOL_TILES = 48;

const QUAD_UNIT_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_unitPos;
out vec2 v_uv;
void main() {
  v_uv = a_unitPos;
  gl_Position = vec4(a_unitPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

// Maps world rect u_srcRect ([wx, wy, w, h]) into target world rect u_dstRect ([dx, dy, dw, dh])
const RECT_MAP_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_unitPos;
uniform vec4 u_srcRect;
uniform vec4 u_dstRect;
uniform vec4 u_uvSubRect;
out vec2 v_uv;
void main() {
  v_uv = u_uvSubRect.xy + a_unitPos * u_uvSubRect.zw;
  vec2 worldPos = u_srcRect.xy + a_unitPos * u_srcRect.zw;
  vec2 normDst = (worldPos - u_dstRect.xy) / u_dstRect.zw;
  gl_Position = vec4(normDst * 2.0 - 1.0, 0.0, 1.0);
}
`;

const BLIT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 outColor;
void main() {
  outColor = texture(u_tex, v_uv);
}
`;

// Pass A: Pick up pre-deposit workSim pixels across rotated 64x64 carried smudge buffer
const PICKUP_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_sim;
uniform sampler2D u_prevBuf;
uniform sampler2D u_tip;
uniform vec2 u_workOrigin;
uniform vec2 u_workSize;
uniform vec4 u_uvClamp;
uniform vec2 u_stampPos;
uniform float u_radius;
uniform float u_cosFwd;
uniform float u_sinFwd;
uniform float u_pickupBase;
uniform float u_pickupCarry;
uniform int u_isFirstPickup;
uniform int u_physicalMix;
uniform int u_hasSelMask;
uniform sampler2D u_selMask;
uniform vec4 u_selMaskRect;

${GLSL_RYB_MIX}

out vec4 outBuf;

void main() {
  vec2 n = v_uv * 2.0 - 1.0;
  vec2 local = n * u_radius;
  vec2 worldPos = u_stampPos + vec2(
    local.x * u_cosFwd - local.y * u_sinFwd,
    local.x * u_sinFwd + local.y * u_cosFwd
  );
  bool inSel = true;
  float selA = 1.0;
  if (u_hasSelMask == 1) {
    vec2 mUv = (worldPos - u_selMaskRect.xy) / u_selMaskRect.zw;
    selA = (mUv.x >= 0.0 && mUv.y >= 0.0 && mUv.x <= 1.0 && mUv.y <= 1.0) ? texture(u_selMask, mUv).a : 0.0;
    inSel = selA >= 0.004;
  }

  vec2 workUv = clamp((worldPos - u_workOrigin) / u_workSize, u_uvClamp.xy, u_uvClamp.zw);
  vec4 sampled = texture(u_sim, workUv);

  if (u_isFirstPickup == 1) {
    if (!inSel) {
      vec2 cUv = (u_stampPos - u_selMaskRect.xy) / u_selMaskRect.zw;
      if (cUv.x >= 0.0 && cUv.y >= 0.0 && cUv.x <= 1.0 && cUv.y <= 1.0 && texture(u_selMask, cUv).a >= 0.004) {
        vec2 centerUv = clamp((u_stampPos - u_workOrigin) / u_workSize, u_uvClamp.xy, u_uvClamp.zw);
        outBuf = texture(u_sim, centerUv);
      } else {
        outBuf = vec4(0.0);
      }
      return;
    }
    outBuf = sampled;
    return;
  }

  vec4 prevBuf = texture(u_prevBuf, v_uv);
  if (!inSel || (u_pickupBase <= 0.001 && u_pickupCarry <= 0.001)) {
    outBuf = prevBuf;
    return;
  }

  float mask = texture(u_tip, v_uv).r;
  if (mask <= 0.002) {
    outBuf = prevBuf;
    return;
  }

  float baseP = u_pickupBase * (0.25 + 0.75 * mask) * selA;
  float grabBoost = (sampled.a > prevBuf.a)
    ? (u_pickupCarry * 0.28 * clamp((sampled.a - prevBuf.a) / 0.25, 0.0, 1.0) * selA)
    : 0.0;
  float p = clamp(max(baseP, grabBoost), 0.0, 1.0);
  outBuf = mixPremulPaint(prevBuf, sampled, p, u_physicalMix);
}
`;

// Pass B (MRT): Deposit carried smudge buffer onto workSim via convex premultiplied lerp + monotonic coverage
const DEPOSIT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_sim;
uniform sampler2D u_cov;
uniform sampler2D u_buf;
uniform sampler2D u_tip;
uniform vec2 u_workOrigin;
uniform vec2 u_stampPos;
uniform float u_radius;
uniform float u_cosInv;
uniform float u_sinInv;
uniform float u_depositBase;
uniform float u_effOpacity;
uniform int u_alphaLock;
uniform int u_physicalMix;
uniform int u_hasSelMask;
uniform sampler2D u_selMask;
uniform vec4 u_selMaskRect;

${GLSL_RYB_MIX}

layout(location = 0) out vec4 outSim;
layout(location = 1) out vec4 outCov;

void main() {
  vec4 sim = texture(u_sim, v_uv);
  vec4 cov = texture(u_cov, v_uv);

  if (u_depositBase <= 0.001) {
    outSim = sim;
    outCov = cov;
    return;
  }

  vec2 worldPos = u_workOrigin + gl_FragCoord.xy;
  float selA = 1.0;
  if (u_hasSelMask == 1) {
    vec2 mUv = (worldPos - u_selMaskRect.xy) / u_selMaskRect.zw;
    selA = (mUv.x >= 0.0 && mUv.y >= 0.0 && mUv.x <= 1.0 && mUv.y <= 1.0) ? texture(u_selMask, mUv).a : 0.0;
    if (selA <= 0.004) {
      outSim = sim;
      outCov = cov;
      return;
    }
  }
  vec2 d = worldPos - u_stampPos;
  vec2 local = vec2(
    d.x * u_cosInv - d.y * u_sinInv,
    d.x * u_sinInv + d.y * u_cosInv
  );
  vec2 n = local / max(2.0, u_radius);
  if (n.x <= -1.0 || n.x >= 1.0 || n.y <= -1.0 || n.y >= 1.0) {
    outSim = sim;
    outCov = cov;
    return;
  }

  vec2 tipUv = n * 0.5 + 0.5;
  float mask = texture(u_tip, tipUv).r;
  if (mask <= 0.002) {
    outSim = sim;
    outCov = cov;
    return;
  }

  vec4 carried = texture(u_buf, tipUv);
  float w = clamp(u_depositBase * mask * selA, 0.0, 1.0);
  vec4 nextSim = sim;

  if (u_alphaLock == 1) {
    if (sim.a > 0.003 && carried.a > 0.003) {
      vec3 rawD = clamp(sim.rgb / sim.a, 0.0, 1.0);
      vec3 rawB = clamp(carried.rgb / carried.a, 0.0, 1.0);
      vec3 dCol = mix(rawB, rawD, smoothstep(0.008, 0.035, sim.a));
      vec3 bCol = mix(rawD, rawB, smoothstep(0.008, 0.035, carried.a));
      vec3 mixCol = clamp(mixPaintCol(dCol, bCol, w, u_physicalMix), 0.0, 1.0);
      nextSim = vec4(mixCol * sim.a, sim.a);
    }
  } else {
    nextSim = mixPremulPaint(sim, carried, w, u_physicalMix);
  }

  nextSim = clamp(nextSim, 0.0, 1.0);
  nextSim.rgb = min(nextSim.rgb, vec3(nextSim.a));

  float covVal = max(cov.r, clamp(u_effOpacity * mask, 0.0, 1.0));
  outSim = nextSim;
  outCov = vec4(covVal, 0.0, 0.0, 1.0);
}
`;

// Pass C: Composite final = lerp(orig, sim, cov) honoring alphaLock
const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_orig;
uniform sampler2D u_sim;
uniform sampler2D u_cov;
uniform int u_alphaLock;
uniform int u_physicalMix;

${GLSL_RYB_MIX}

out vec4 outColor;

void main() {
  vec4 orig = texture(u_orig, v_uv);
  float c = texture(u_cov, v_uv).r;
  if (c <= 0.0005) {
    outColor = orig;
    return;
  }

  vec4 sim = texture(u_sim, v_uv);
  vec4 res = mixPremulPaint(orig, sim, c, u_physicalMix);

  if (u_alphaLock == 1) {
    if (orig.a <= 0.003) {
      res = vec4(0.0);
    } else {
      vec3 rawRes = res.a > 0.003 ? clamp(res.rgb / res.a, 0.0, 1.0) : clamp(orig.rgb / orig.a, 0.0, 1.0);
      vec3 safeOrig = clamp(orig.rgb / orig.a, 0.0, 1.0);
      vec3 finalRgb = mix(safeOrig, rawRes, smoothstep(0.008, 0.035, res.a));
      res = vec4(clamp(finalRgb * orig.a, 0.0, orig.a), orig.a);
    }
  }

  res = clamp(res, 0.0, 1.0);
  if (res.a <= 0.0035) res = vec4(0.0);
  else res.rgb = min(res.rgb, vec3(res.a));
  outColor = res;
}
`;

// Pass D (endStroke commit only): Unpremultiply -> straight RGBA for Canvas2D chunks
const UNPREMULT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 outRgba;
void main() {
  vec4 p = texture(u_tex, v_uv);
  if (p.a <= 0.0035) {
    outRgba = vec4(0.0);
  } else {
    outRgba = vec4(clamp(p.rgb / p.a, 0.0, 1.0), p.a);
  }
}
`;

export class GpuSmudgeSolver {
  constructor(gpuRenderer, opts = {}) {
    this.gpuRenderer = gpuRenderer;
    this.gl = gpuRenderer.gl;
    this.ready = false;
    this._resourcesReady = false;
    this._pipelinesWarmed = false;
    this._pendingProgs = new Map();

    this.bufRes = 64;
    this.active = false;
    this.isFloat = false;
    this.dirtyBuf = false;
    this.curWorkIdx = 0;
    this.curBufIdx = 0;

    this.activeTiles = new Map(); // key "tx,ty" -> tile object
    this.tilePool = [];           // reusable GPU tiles (0 stroke-time allocation after warmup)
    this.touchedChunks = new Map(); // id -> { cx, cy, chunk }

    if (!opts.deferCompile) {
      this.ensureReadySync();
    }
  }

  _getProgramSpecs() {
    if (this._programSpecs) return this._programSpecs;
    this._programSpecs = [
      {
        prop: 'progRectMap',
        locsProp: 'rectLocs',
        vs: RECT_MAP_VS,
        fs: BLIT_FS,
        label: 'Smudge:rectMap',
        uniforms: ['u_srcRect', 'u_dstRect', 'u_uvSubRect', 'u_tex']
      },
      {
        prop: 'progBlit',
        locsProp: 'blitLocs',
        vs: QUAD_UNIT_VS,
        fs: BLIT_FS,
        label: 'Smudge:blit',
        uniforms: ['u_tex']
      },
      {
        prop: 'progPickup',
        locsProp: 'pickupLocs',
        vs: QUAD_UNIT_VS,
        fs: PICKUP_FS,
        label: 'Smudge:pickup',
        uniforms: [
          'u_sim', 'u_prevBuf', 'u_tip', 'u_workOrigin', 'u_workSize',
          'u_uvClamp', 'u_stampPos', 'u_radius', 'u_cosFwd', 'u_sinFwd',
          'u_pickupBase', 'u_pickupCarry', 'u_isFirstPickup', 'u_physicalMix',
          'u_hasSelMask', 'u_selMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progDeposit',
        locsProp: 'depositLocs',
        vs: QUAD_UNIT_VS,
        fs: DEPOSIT_FS,
        label: 'Smudge:deposit',
        uniforms: [
          'u_sim', 'u_cov', 'u_buf', 'u_tip', 'u_workOrigin', 'u_stampPos',
          'u_radius', 'u_cosInv', 'u_sinInv', 'u_depositBase', 'u_effOpacity',
          'u_alphaLock', 'u_physicalMix', 'u_hasSelMask', 'u_selMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progComposite',
        locsProp: 'compLocs',
        vs: QUAD_UNIT_VS,
        fs: COMPOSITE_FS,
        label: 'Smudge:composite',
        uniforms: ['u_orig', 'u_sim', 'u_cov', 'u_alphaLock', 'u_physicalMix']
      },
      {
        prop: 'progUnpremult',
        locsProp: 'unpremultLocs',
        vs: QUAD_UNIT_VS,
        fs: UNPREMULT_FS,
        label: 'Smudge:unpremult',
        uniforms: ['u_tex']
      }
    ];
    return this._programSpecs;
  }

  _makeTexFBO(w, h, useFloat, linear = true) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const filter = linear ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);

    if (useFloat) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      return null;
    }
    return { tex, fbo };
  }

  _makeMrtFbo(texA, texB) {
    const gl = this.gl;
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texA, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, texB, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.deleteFramebuffer(fbo);
      return null;
    }
    return fbo;
  }

  _initResources() {
    if (this._resourcesReady) return true;
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return false;

    const hasColorFloat = !!gl.getExtension('EXT_color_buffer_float');
    const hasHalfFloat = hasColorFloat || !!gl.getExtension('EXT_color_buffer_half_float');

    let useFloat = hasHalfFloat;
    let testSim = useFloat ? this._makeTexFBO(WORK_SIZE, WORK_SIZE, true, true) : null;
    if (!testSim) {
      useFloat = false;
      testSim = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false, true);
    }
    this.isFloat = useFloat;
    this.workSimA = testSim;
    this.workSimB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workOrig = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workCovA = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false, true);
    this.workCovB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false, true);
    this.workOut = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);

    this.bufA = this._makeTexFBO(this.bufRes, this.bufRes, useFloat, true);
    this.bufB = this._makeTexFBO(this.bufRes, this.bufRes, useFloat, true);

    // Scratch FBOs for endStroke 256x256 tile commit + GPU chunk texture attach
    this.tileCommitPre = this._makeTexFBO(TILE_SIZE, TILE_SIZE, useFloat, true);
    this.tileCommitStraight = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false, true);
    this.chunkBlitFbo = gl.createFramebuffer();

    if (!this.workSimA || !this.workSimB || !this.workOrig || !this.workCovA || !this.workCovB ||
        !this.workOut || !this.bufA || !this.bufB || !this.tileCommitPre || !this.tileCommitStraight || !this.chunkBlitFbo) {
      this.dispose();
      return false;
    }

    this.mrtWorkA = this._makeMrtFbo(this.workSimA.tex, this.workCovA.tex);
    this.mrtWorkB = this._makeMrtFbo(this.workSimB.tex, this.workCovB.tex);
    if (!this.mrtWorkA || !this.mrtWorkB) {
      this.dispose();
      return false;
    }

    this.tipTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, this.bufRes, this.bufRes, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    this.tipUploadBytes = new Uint8Array(this.bufRes * this.bufRes * 4);

    // Pre-warm 4 pooled 256x256 tiles so first stroke has zero FBO creation lag
    for (let i = 0; i < 4; i++) {
      const t = this._allocTileGpu();
      if (t) this.tilePool.push(t);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this._resourcesReady = true;
    return true;
  }

  ensureReadySync() {
    if (this.ready) return true;
    if (!this._initResources()) return false;
    const ok = ensureSpecsSync(this.gl, this, this._getProgramSpecs(), 'core');
    if (!ok) {
      this.dispose();
      return false;
    }
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
    this.ready = true;
    return true;
  }

  async ensureReadyAsync(opts = {}) {
    if (this.ready) return true;
    if (!this._initResources()) return false;
    const ok = await compileSpecsAsync(this.gl, this, this._getProgramSpecs(), {
      tier: 'core',
      ...opts
    });
    if (!ok || !this.gl || this.gl.isContextLost() || opts.shouldAbort?.()) {
      return false;
    }
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
    this.ready = true;
    return true;
  }

  _restoreDefaultGlState() {
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindVertexArray(null);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.activeTexture(gl.TEXTURE0);
  }

  _preparePrewarmState(tipMaskFloat32, tipVersion) {
    if (!this._commitCanvas) {
      this._commitCanvas = document.createElement('canvas');
      this._commitCanvas.width = TILE_SIZE;
      this._commitCanvas.height = TILE_SIZE;
      this._commitCtx = this._commitCanvas.getContext('2d');
      this._readBuf = new Uint8Array(TILE_SIZE * TILE_SIZE * 4);
    }
    if (tipMaskFloat32) {
      this.uploadTipMask(tipMaskFloat32, tipVersion);
    }
  }

  _runPrewarmClear(gl) {
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, 4, 4);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
    gl.clearColor(0, 0, 0, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workSimA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrig.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workCovA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.viewport(0, 0, this.bufRes, this.bufRes);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.bufA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  _runPrewarmStep(gl, stepIdx) {
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, 4, 4);
    gl.bindVertexArray(this.gpuRenderer.vao);

    if (stepIdx === 0) {
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workSimB.fbo);
      gl.useProgram(this.progRectMap);
      gl.uniform4f(this.rectLocs.u_srcRect, 0, 0, TILE_SIZE, TILE_SIZE);
      gl.uniform4f(this.rectLocs.u_dstRect, 0, 0, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workSimA.tex);
      gl.uniform1i(this.rectLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 1) {
      gl.viewport(0, 0, this.bufRes, this.bufRes);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.bufB.fbo);
      gl.useProgram(this.progBlit);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.bufA.tex);
      gl.uniform1i(this.blitLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 2) {
      gl.viewport(0, 0, this.bufRes, this.bufRes);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.bufB.fbo);
      gl.useProgram(this.progPickup);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workSimA.tex);
      gl.uniform1i(this.pickupLocs.u_sim, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.bufA.tex);
      gl.uniform1i(this.pickupLocs.u_prevBuf, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.pickupLocs.u_tip, 2);
      gl.uniform2f(this.pickupLocs.u_workOrigin, 0, 0);
      gl.uniform2f(this.pickupLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.pickupLocs.u_uvClamp, 0.001, 0.001, 0.999, 0.999);
      gl.uniform2f(this.pickupLocs.u_stampPos, 2, 2);
      gl.uniform1f(this.pickupLocs.u_radius, 12.0);
      gl.uniform1f(this.pickupLocs.u_cosFwd, 1.0);
      gl.uniform1f(this.pickupLocs.u_sinFwd, 0.0);
      gl.uniform1f(this.pickupLocs.u_pickupBase, 0.5);
      gl.uniform1f(this.pickupLocs.u_pickupCarry, 0.5);
      gl.uniform1i(this.pickupLocs.u_isFirstPickup, 1);
      gl.uniform1i(this.pickupLocs.u_physicalMix, 0);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.pickupLocs.u_selMask, 3);
      gl.uniform1i(this.pickupLocs.u_hasSelMask, 0);
      gl.uniform4f(this.pickupLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 3) {
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.mrtWorkB);
      gl.useProgram(this.progDeposit);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workSimA.tex);
      gl.uniform1i(this.depositLocs.u_sim, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workCovA.tex);
      gl.uniform1i(this.depositLocs.u_cov, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.bufB.tex);
      gl.uniform1i(this.depositLocs.u_buf, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.depositLocs.u_tip, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.depositLocs.u_selMask, 4);
      gl.uniform1i(this.depositLocs.u_hasSelMask, 0);
      gl.uniform4f(this.depositLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.uniform2f(this.depositLocs.u_workOrigin, 0, 0);
      gl.uniform2f(this.depositLocs.u_stampPos, 2, 2);
      gl.uniform1f(this.depositLocs.u_radius, 12.0);
      gl.uniform1f(this.depositLocs.u_cosInv, 1.0);
      gl.uniform1f(this.depositLocs.u_sinInv, 0.0);
      gl.uniform1f(this.depositLocs.u_depositBase, 0.5);
      gl.uniform1f(this.depositLocs.u_effOpacity, 1.0);
      gl.uniform1i(this.depositLocs.u_alphaLock, 0);
      gl.uniform1i(this.depositLocs.u_physicalMix, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 4) {
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOut.fbo);
      gl.useProgram(this.progComposite);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.compLocs.u_orig, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workSimB.tex);
      gl.uniform1i(this.compLocs.u_sim, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.workCovB.tex);
      gl.uniform1i(this.compLocs.u_cov, 2);
      gl.uniform1i(this.compLocs.u_alphaLock, 0);
      gl.uniform1i(this.compLocs.u_physicalMix, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 5) {
      gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.tileCommitStraight.fbo);
      gl.useProgram(this.progUnpremult);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.tileCommitPre.tex);
      gl.uniform1i(this.unpremultLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
  }

  prewarmPipelines(engine = null, tipMaskFloat32 = null, tipVersion = null) {
    const gl = this.gl;
    if (!this.ready && !this.ensureReadySync()) return;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao) return;

    this._preparePrewarmState(tipMaskFloat32, tipVersion);
    if (this._pipelinesWarmed) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.activeTexture(gl.TEXTURE0);
      return;
    }

    this._runPrewarmClear(gl);
    for (let s = 0; s < 6; s++) {
      this._runPrewarmStep(gl, s);
    }
    this._restoreDefaultGlState();
    this._pipelinesWarmed = true;
  }

  async prewarmPipelinesAsync(engine = null, tipMaskFloat32 = null, tipVersion = null, opts = {}) {
    const gl = this.gl;
    if (!this.ready && !(await this.ensureReadyAsync(opts))) return false;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao || opts.shouldAbort?.()) return false;

    this._preparePrewarmState(tipMaskFloat32, tipVersion);
    if (this._pipelinesWarmed) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.activeTexture(gl.TEXTURE0);
      return true;
    }

    const yieldMs = opts.yieldMs !== undefined ? opts.yieldMs : 10;
    const preferRaf = !!opts.preferRaf;
    this._runPrewarmClear(gl);
    this._restoreDefaultGlState();

    for (let s = 0; s < 6; s++) {
      await yieldBrowserSlice(yieldMs, preferRaf);
      if (!this.ready || gl.isContextLost() || opts.shouldAbort?.()) return false;
      this._runPrewarmStep(gl, s);
      this._restoreDefaultGlState();
      opts.onPipelineProgress?.(s + 1, 6);
    }
    this._pipelinesWarmed = true;
    return true;
  }

  _allocTileGpu() {
    const orig = this._makeTexFBO(TILE_SIZE, TILE_SIZE, this.isFloat, false);
    const sim = this._makeTexFBO(TILE_SIZE, TILE_SIZE, this.isFloat, false);
    const cov = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false, false);
    if (!orig || !sim || !cov) {
      const gl = this.gl;
      if (orig) { gl.deleteFramebuffer(orig.fbo); gl.deleteTexture(orig.tex); }
      if (sim) { gl.deleteFramebuffer(sim.fbo); gl.deleteTexture(sim.tex); }
      if (cov) { gl.deleteFramebuffer(cov.fbo); gl.deleteTexture(cov.tex); }
      return null;
    }
    return { orig, sim, cov, tx: 0, ty: 0, wx: 0, wy: 0, dirty: false, minX: TILE_SIZE, minY: TILE_SIZE, maxX: 0, maxY: 0 };
  }

  _destroyTileGpu(t) {
    if (!t || !this.gl) return;
    const gl = this.gl;
    for (const o of [t.orig, t.sim, t.cov]) {
      if (!o) continue;
      if (o.fbo) gl.deleteFramebuffer(o.fbo);
      if (o.tex) gl.deleteTexture(o.tex);
    }
  }

  _releaseTileToPool(tile) {
    if (!tile) return;
    if (this.tilePool.length < MAX_POOL_TILES) {
      tile.dirty = false;
      tile.minX = TILE_SIZE;
      tile.minY = TILE_SIZE;
      tile.maxX = 0;
      tile.maxY = 0;
      this.tilePool.push(tile);
    } else {
      this._destroyTileGpu(tile);
    }
  }

  _releaseAllTiles() {
    this.activeTiles.forEach((tile) => {
      this._releaseTileToPool(tile);
    });
    this.activeTiles.clear();
  }

  _srcSim() { return this.curWorkIdx === 0 ? this.workSimA : this.workSimB; }
  _dstSim() { return this.curWorkIdx === 0 ? this.workSimB : this.workSimA; }
  _srcCov() { return this.curWorkIdx === 0 ? this.workCovA : this.workCovB; }
  _dstCov() { return this.curWorkIdx === 0 ? this.workCovB : this.workCovA; }
  _dstMrt() { return this.curWorkIdx === 0 ? this.mrtWorkB : this.mrtWorkA; }
  _swapWork() { this.curWorkIdx = 1 - this.curWorkIdx; }

  _srcBuf() { return this.curBufIdx === 0 ? this.bufA : this.bufB; }
  _dstBuf() { return this.curBufIdx === 0 ? this.bufB : this.bufA; }
  _swapBuf() { this.curBufIdx = 1 - this.curBufIdx; }

  uploadTipMask(tipMaskFloat32, tipVersion = null) {
    if (!this.ready || !this.tipTex || !tipMaskFloat32) return;
    if (tipVersion !== null && this._uploadedTipVersion === tipVersion) return;
    this._uploadedTipVersion = tipVersion;
    const bytes = this.tipUploadBytes;
    const len = this.bufRes * this.bufRes;
    for (let i = 0; i < len; i++) {
      const v = tipMaskFloat32[i] <= 0 ? 0 : (tipMaskFloat32[i] >= 1 ? 255 : (tipMaskFloat32[i] * 255.0 + 0.5) | 0);
      const i4 = i * 4;
      bytes[i4] = v;
      bytes[i4 + 1] = v;
      bytes[i4 + 2] = v;
      bytes[i4 + 3] = 255;
    }
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.bufRes, this.bufRes, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  }

  _ensureChunkBackup(engine, chunk, cx, cy, wasEmptyOverride = undefined, rectPx = null, markDirty = true) {
    const id = `${cx},${cy}`;
    const touched = this.touchedChunks.get(id);
    const wasEmpty = wasEmptyOverride !== undefined
      ? wasEmptyOverride
      : (touched ? touched.wasEmpty : undefined);
    backupChunkRect(engine, chunk, id, rectPx, {
      layer: engine.activeLayer,
      dirtyIsEmpty: false,
      wasEmpty,
      markDirty
    });
  }

  _ensureTile(engine, tx, ty) {
    const key = `${tx},${ty}`;
    let tile = this.activeTiles.get(key);
    if (tile) return tile;

    const layer = engine.activeLayer;
    const wx = tx * TILE_SIZE;
    const wy = ty * TILE_SIZE;

    const sCX = engine.isStatic ? 0 : Math.floor(wx / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor((wx + TILE_SIZE - 1) / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor(wy / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor((wy + TILE_SIZE - 1) / engine.chunkSize);

    const commitQ = this.gpuRenderer?.commitQueue;
    if (commitQ && commitQ.hasPending() && typeof engine.flushPendingGpuCommitsForChunk === 'function') {
      const projId = engine.currentProjectId || 'default';
      for (let cx = sCX; cx <= eCX; cx++) {
        for (let cy = sCY; cy <= eCY; cy++) {
          const ch = engine.isStatic ? engine._getChunk(0, 0) : engine.chunks.get(`${cx},${cy}`);
          if (ch && (!ch.gpuTextures?.[layer] || ch.gpuDirty?.[layer]) &&
              commitQ.hasPendingForChunk(cx, cy, layer, projId)) {
            engine.flushPendingGpuCommitsForChunk(cx, cy, layer);
          }
        }
      }
    }

    tile = this.tilePool.length > 0 ? this.tilePool.pop() : this._allocTileGpu();
    if (!tile) return null;

    const gl = this.gl;
    tile.tx = tx;
    tile.ty = ty;
    tile.wx = wx;
    tile.wy = wy;
    tile.dirty = false;
    tile.minX = TILE_SIZE;
    tile.minY = TILE_SIZE;
    tile.maxX = 0;
    tile.maxY = 0;

    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);

    // Clear tile cov and orig
    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.cov.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.orig.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);

    // Seed tile.orig directly from chunk GPU textures (no readback)
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_dstRect, tile.wx, tile.wy, TILE_SIZE, TILE_SIZE);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.uniform1i(this.rectLocs.u_tex, 0);

    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const chunk = engine.isStatic ? engine._getChunk(0, 0) : engine.chunks.get(`${cx},${cy}`);
        if (!chunk) continue;

        const isEmpty = chunk.isEmpty && chunk.isEmpty[layer] && (!chunk.gpuDirty || !chunk.gpuDirty[layer]);
        if (isEmpty && (!chunk.gpuTextures || !chunk.gpuTextures[layer])) continue;

        if (!chunk.gpuTextures) chunk.gpuTextures = new Array(engine.layerSettings.length).fill(null);
        if (!chunk.gpuDirty) chunk.gpuDirty = new Array(engine.layerSettings.length).fill(true);
        if (chunk.gpuDirty[layer] || !chunk.gpuTextures[layer]) {
          chunk.gpuTextures[layer] = this.gpuRenderer._createOrUpdateTexture(
            chunk.gpuTextures[layer],
            chunk.canvases[layer],
            true
          );
          chunk.gpuDirty[layer] = false;
        }

        const wx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
        const wy = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
        gl.uniform4f(this.rectLocs.u_srcRect, wx, wy, chunk.width, chunk.height);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, chunk.gpuTextures[layer]);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
    }

    // Mirror tile.orig -> tile.sim
    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.sim.fbo);
    gl.useProgram(this.progBlit);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tile.orig.tex);
    gl.uniform1i(this.blitLocs.u_tex, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    this.activeTiles.set(key, tile);
    return tile;
  }

  _assembleWorkBox(engine, workX, workY, boxW, boxH) {
    const gl = this.gl;
    const tx0 = Math.floor(workX / TILE_SIZE);
    const tx1 = Math.floor((workX + boxW - 1) / TILE_SIZE);
    const ty0 = Math.floor(workY / TILE_SIZE);
    const ty1 = Math.floor((workY + boxH - 1) / TILE_SIZE);

    // Ensure all tiles exist before rendering into work FBOs
    const tiles = [];
    for (let tx = tx0; tx <= tx1; tx++) {
      for (let ty = ty0; ty <= ty1; ty++) {
        const t = this._ensureTile(engine, tx, ty);
        if (t) tiles.push(t);
      }
    }
    if (tiles.length === 0) return tiles;

    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, boxW, boxH);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

    this.curWorkIdx = 0;
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_dstRect, workX, workY, WORK_SIZE, WORK_SIZE);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.uniform1i(this.rectLocs.u_tex, 0);

    // Clear just in case a tile allocation failed
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workCovA.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrig.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workSimA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);

    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      gl.uniform4f(this.rectLocs.u_srcRect, t.wx, t.wy, TILE_SIZE, TILE_SIZE);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrig.fbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, t.orig.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workSimA.fbo);
      gl.bindTexture(gl.TEXTURE_2D, t.sim.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workCovA.fbo);
      gl.bindTexture(gl.TEXTURE_2D, t.cov.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    return tiles;
  }

  _storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH) {
    const gl = this.gl;
    const simTex = this._srcSim().tex;
    const covTex = this._srcCov().tex;

    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);

    // 1. Write updated workSim & workCov back into active sparse tiles
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_srcRect, workX, workY, WORK_SIZE, WORK_SIZE);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.uniform1i(this.rectLocs.u_tex, 0);

    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      const ox = Math.max(workX, t.wx);
      const oy = Math.max(workY, t.wy);
      const ox2 = Math.min(workX + boxW, t.wx + TILE_SIZE);
      const oy2 = Math.min(workY + boxH, t.wy + TILE_SIZE);
      const ow = ox2 - ox;
      const oh = oy2 - oy;
      if (ow <= 0 || oh <= 0) continue;

      const lx0 = ox - t.wx;
      const ly0 = oy - t.wy;
      t.dirty = true;
      if (lx0 < t.minX) t.minX = lx0;
      if (ly0 < t.minY) t.minY = ly0;
      if (lx0 + ow > t.maxX) t.maxX = lx0 + ow;
      if (ly0 + oh > t.maxY) t.maxY = ly0 + oh;

      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(lx0, ly0, ow, oh);
      gl.uniform4f(this.rectLocs.u_dstRect, t.wx, t.wy, TILE_SIZE, TILE_SIZE);

      gl.bindFramebuffer(gl.FRAMEBUFFER, t.sim.fbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, simTex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, t.cov.fbo);
      gl.bindTexture(gl.TEXTURE_2D, covTex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    // 2. Blit composited workOut straight onto chunk.gpuTextures[layer] on GPU (0 readback, 0 overlay seams)
    const layer = engine.activeLayer;
    const sCX = engine.isStatic ? 0 : Math.floor(workX / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor((workX + boxW - 1) / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor(workY / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor((workY + boxH - 1) / engine.chunkSize);
    const uvScaleX = boxW / WORK_SIZE;
    const uvScaleY = boxH / WORK_SIZE;

    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_srcRect, workX, workY, boxW, boxH);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, uvScaleX, uvScaleY);
    gl.uniform1i(this.rectLocs.u_tex, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.workOut.tex);

    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const chunk = engine._getChunk(cx, cy);
        if (!chunk) continue;

        if (!chunk.gpuTextures) chunk.gpuTextures = new Array(engine.layerSettings.length).fill(null);
        if (!chunk.gpuDirty) chunk.gpuDirty = new Array(engine.layerSettings.length).fill(false);
        if (!chunk.gpuTextures[layer] || chunk.gpuDirty[layer]) {
          chunk.gpuTextures[layer] = this.gpuRenderer._createOrUpdateTexture(
            chunk.gpuTextures[layer],
            chunk.canvases[layer],
            true
          );
          chunk.gpuDirty[layer] = false;
        }

        const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
        const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
        const ox = Math.max(workX, lx);
        const oy = Math.max(workY, ly);
        const ox2 = Math.min(workX + boxW, lx + chunk.width);
        const oy2 = Math.min(workY + boxH, ly + chunk.height);
        const ow = ox2 - ox;
        const oh = oy2 - oy;
        if (ow <= 0 || oh <= 0) continue;

        const texW = chunk.canvases[layer].width;
        const texH = chunk.canvases[layer].height;
        const scaleX = texW / chunk.width;
        const scaleY = texH / chunk.height;

        const sx = Math.max(0, Math.floor((ox - lx) * scaleX));
        const sy = Math.max(0, Math.floor((oy - ly) * scaleY));
        const ex = Math.min(texW, Math.ceil((ox2 - lx) * scaleX));
        const ey = Math.min(texH, Math.ceil((oy2 - ly) * scaleY));
        const sw = ex - sx;
        const sh = ey - sy;
        if (sw <= 0 || sh <= 0) continue;

        const id = `${cx},${cy}`;
        const wasEmpty = !!(chunk.isEmpty && chunk.isEmpty[layer]);
        this._ensureChunkBackup(engine, chunk, cx, cy, wasEmpty, { x: sx, y: sy, w: sw, h: sh }, false);
        if (!this.touchedChunks.has(id)) {
          this.touchedChunks.set(id, { cx, cy, chunk, wasEmpty });
        }
        if (chunk.isEmpty) chunk.isEmpty[layer] = false;

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.workOut.tex);

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.chunkBlitFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, chunk.gpuTextures[layer], 0);
        gl.viewport(0, 0, texW, texH);
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(sx, sy, sw, sh);
        gl.uniform4f(this.rectLocs.u_dstRect, lx, ly, chunk.width, chunk.height);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
    }

    // Detach chunk texture cleanly
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.chunkBlitFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  _runBatch(engine, stamps, minX, minY, maxX, maxY, depositBase, pickupBase, effOpacity, pickupCarry = 0.5) {
    const workX = Math.floor(minX) - 2;
    const workY = Math.floor(minY) - 2;
    const boxW = Math.min(WORK_SIZE, Math.max(4, Math.ceil(maxX) + 2 - workX));
    const boxH = Math.min(WORK_SIZE, Math.max(4, Math.ceil(maxY) + 2 - workY));

    const selInfo = (hasActivePaintMask(engine) && this.gpuRenderer?.prepareWorkSelectionMask)
      ? this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE)
      : { mode: 'none', tex: null, rect: null };
    if (selInfo.mode === 'allOutside') return;

    const tiles = this._assembleWorkBox(engine, workX, workY, boxW, boxH);
    if (tiles.length === 0) return;

    const gl = this.gl;
    const layerSet = engine.layerSettings ? engine.layerSettings[engine.activeLayer] : null;
    const alphaLock = layerSet && layerSet.alphaLock ? 1 : 0;
    const physicalMix = (engine.physicalColorMix !== false) ? 1 : 0;
    const hasSelMask = (selInfo.mode === 'mask' && selInfo.tex) ? 1 : 0;
    const selTex = hasSelMask ? selInfo.tex : this.tipTex;
    const selRect = selInfo.rect || [0, 0, 1, 1];
    const texel = 1.0 / WORK_SIZE;
    const uvClampMinX = 0.5 * texel;
    const uvClampMinY = 0.5 * texel;
    const uvClampMaxX = Math.max(uvClampMinX, (boxW - 0.5) * texel);
    const uvClampMaxY = Math.max(uvClampMinY, (boxH - 0.5) * texel);

    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);

    for (let i = 0; i < stamps.length; i++) {
      const s = stamps[i];
      const sR = Math.max(2.0, s.size * 0.5);
      const angle = s.angle || 0.0;
      const cosFwd = Math.cos(angle);
      const sinFwd = Math.sin(angle);
      const isFirst = !this.dirtyBuf;

      // 1. Sample PRE-deposit workSim into 64x64 carried buffer
      if (isFirst || pickupBase > 0.001 || pickupCarry > 0.001) {
        gl.disable(gl.SCISSOR_TEST);
        gl.viewport(0, 0, this.bufRes, this.bufRes);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstBuf().fbo);
        gl.useProgram(this.progPickup);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._srcSim().tex);
        gl.uniform1i(this.pickupLocs.u_sim, 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this._srcBuf().tex);
        gl.uniform1i(this.pickupLocs.u_prevBuf, 1);

        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
        gl.uniform1i(this.pickupLocs.u_tip, 2);

        gl.activeTexture(gl.TEXTURE3);
        gl.bindTexture(gl.TEXTURE_2D, selTex);
        gl.uniform1i(this.pickupLocs.u_selMask, 3);
        gl.uniform1i(this.pickupLocs.u_hasSelMask, hasSelMask);
        gl.uniform4f(this.pickupLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);

        gl.uniform2f(this.pickupLocs.u_workOrigin, workX, workY);
        gl.uniform2f(this.pickupLocs.u_workSize, WORK_SIZE, WORK_SIZE);
        gl.uniform4f(this.pickupLocs.u_uvClamp, uvClampMinX, uvClampMinY, uvClampMaxX, uvClampMaxY);
        gl.uniform2f(this.pickupLocs.u_stampPos, s.x, s.y);
        gl.uniform1f(this.pickupLocs.u_radius, sR);
        gl.uniform1f(this.pickupLocs.u_cosFwd, cosFwd);
        gl.uniform1f(this.pickupLocs.u_sinFwd, sinFwd);
        gl.uniform1f(this.pickupLocs.u_pickupBase, pickupBase);
        gl.uniform1f(this.pickupLocs.u_pickupCarry, pickupCarry);
        gl.uniform1i(this.pickupLocs.u_isFirstPickup, isFirst ? 1 : 0);
        gl.uniform1i(this.pickupLocs.u_physicalMix, physicalMix);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }

      // 2. Deposit carried srcBuf onto workSim + update cov envelope
      if (!isFirst && depositBase > 0.001) {
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(0, 0, boxW, boxH);
        gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstMrt());
        gl.useProgram(this.progDeposit);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._srcSim().tex);
        gl.uniform1i(this.depositLocs.u_sim, 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this._srcCov().tex);
        gl.uniform1i(this.depositLocs.u_cov, 1);

        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this._srcBuf().tex);
        gl.uniform1i(this.depositLocs.u_buf, 2);

        gl.activeTexture(gl.TEXTURE3);
        gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
        gl.uniform1i(this.depositLocs.u_tip, 3);

        gl.activeTexture(gl.TEXTURE4);
        gl.bindTexture(gl.TEXTURE_2D, selTex);
        gl.uniform1i(this.depositLocs.u_selMask, 4);
        gl.uniform1i(this.depositLocs.u_hasSelMask, hasSelMask);
        gl.uniform4f(this.depositLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);

        gl.uniform2f(this.depositLocs.u_workOrigin, workX, workY);
        gl.uniform2f(this.depositLocs.u_stampPos, s.x, s.y);
        gl.uniform1f(this.depositLocs.u_radius, sR);
        gl.uniform1f(this.depositLocs.u_cosInv, cosFwd);
        gl.uniform1f(this.depositLocs.u_sinInv, -sinFwd);
        gl.uniform1f(this.depositLocs.u_depositBase, depositBase);
        gl.uniform1f(this.depositLocs.u_effOpacity, effOpacity);
        gl.uniform1i(this.depositLocs.u_alphaLock, alphaLock);
        gl.uniform1i(this.depositLocs.u_physicalMix, physicalMix);
        gl.drawArrays(gl.TRIANGLES, 0, 6);

        this._swapWork();
      }

      if (isFirst || pickupBase > 0.001 || pickupCarry > 0.001) {
        this._swapBuf();
        this.dirtyBuf = true;
      }
    }

    // 3. Composite final = lerp(workOrig, workSim, workCov) once per move batch
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, boxW, boxH);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOut.fbo);
    gl.useProgram(this.progComposite);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
    gl.uniform1i(this.compLocs.u_orig, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._srcSim().tex);
    gl.uniform1i(this.compLocs.u_sim, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this._srcCov().tex);
    gl.uniform1i(this.compLocs.u_cov, 2);
    gl.uniform1i(this.compLocs.u_alphaLock, alphaLock);
    gl.uniform1i(this.compLocs.u_physicalMix, physicalMix);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // 4. Persist tiles + update chunk.gpuTextures[layer] on GPU
    this._storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH);
  }

  beginStroke(engine, worldPos, tipMaskFloat32, tipVersion = null) {
    if (!this.ready || !this.gl || this.gl.isContextLost()) return false;
    this._releaseAllTiles();
    this.touchedChunks.clear();
    this.uploadTipMask(tipMaskFloat32, tipVersion);

    this.curWorkIdx = 0;
    this.curBufIdx = 0;
    this.dirtyBuf = false;
    this.active = true;
    this.gpuRenderer.smudgeOverlay = null;

    // Pre-warm carried 64x64 buffer at initial pointerdown coordinates
    const sz = worldPos.size || engine.brush.size || 50;
    const sR = Math.max(2.0, sz * 0.5);
    const pad = Math.ceil(sR) + 4;
    const workX = Math.floor(worldPos.x - pad);
    const workY = Math.floor(worldPos.y - pad);
    const boxW = Math.min(WORK_SIZE, Math.max(8, pad * 2));
    const boxH = Math.min(WORK_SIZE, Math.max(8, pad * 2));

    if (hasActivePaintMask(engine) && !doesBoxIntersectSelection(engine, workX, workY, workX + boxW, workY + boxH, 1)) {
      return true;
    }

    const selInfo = (hasActivePaintMask(engine) && this.gpuRenderer?.prepareWorkSelectionMask)
      ? this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE)
      : { mode: 'none', tex: null, rect: null };
    if (selInfo.mode === 'allOutside') return true;

    const initTiles = this._assembleWorkBox(engine, workX, workY, boxW, boxH);
    if (initTiles.length === 0) return true;

    const gl = this.gl;
    const angle = engine.rotation || 0.0;
    const texel = 1.0 / WORK_SIZE;
    const hasSelMask = (selInfo.mode === 'mask' && selInfo.tex) ? 1 : 0;
    const selTex = hasSelMask ? selInfo.tex : this.tipTex;
    const selRect = selInfo.rect || [0, 0, 1, 1];
    const physicalMix = (engine.physicalColorMix !== false) ? 1 : 0;

    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, this.bufRes, this.bufRes);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this._srcBuf().fbo);
    gl.useProgram(this.progPickup);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._srcSim().tex);
    gl.uniform1i(this.pickupLocs.u_sim, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._dstBuf().tex);
    gl.uniform1i(this.pickupLocs.u_prevBuf, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.uniform1i(this.pickupLocs.u_tip, 2);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, selTex);
    gl.uniform1i(this.pickupLocs.u_selMask, 3);
    gl.uniform1i(this.pickupLocs.u_hasSelMask, hasSelMask);
    gl.uniform4f(this.pickupLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);
    gl.uniform2f(this.pickupLocs.u_workOrigin, workX, workY);
    gl.uniform2f(this.pickupLocs.u_workSize, WORK_SIZE, WORK_SIZE);
    gl.uniform4f(this.pickupLocs.u_uvClamp, 0.5 * texel, 0.5 * texel, (boxW - 0.5) * texel, (boxH - 0.5) * texel);
    gl.uniform2f(this.pickupLocs.u_stampPos, worldPos.x, worldPos.y);
    gl.uniform1f(this.pickupLocs.u_radius, sR);
    gl.uniform1f(this.pickupLocs.u_cosFwd, Math.cos(angle));
    gl.uniform1f(this.pickupLocs.u_sinFwd, Math.sin(angle));
    gl.uniform1f(this.pickupLocs.u_pickupBase, 1.0);
    gl.uniform1f(this.pickupLocs.u_pickupCarry, 1.0);
    gl.uniform1i(this.pickupLocs.u_isFirstPickup, 1);
    gl.uniform1i(this.pickupLocs.u_physicalMix, physicalMix);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    this.dirtyBuf = true;
    return true;
  }

  stepStamps(engine, stamps, depositBase, pickupBase, effOpacity, pickupCarry = 0.5) {
    if (!this.ready || !this.active || !this.gl || this.gl.isContextLost() || !stamps || stamps.length === 0) return;

    const selBounds = hasActivePaintMask(engine) ? getActivePaintMaskBounds(engine) : null;
    if (selBounds && selBounds.empty) return;

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const activeStamps = selBounds ? [] : stamps;
    for (let i = 0; i < stamps.length; i++) {
      const s = stamps[i];
      const sR = Math.max(2.0, s.size * 0.5);
      const boundR = Math.ceil(sR * (s.angle ? 1.42 : 1.02)) + 4;
      const sx0 = s.x - boundR;
      const sy0 = s.y - boundR;
      const sx1 = s.x + boundR;
      const sy1 = s.y + boundR;
      if (selBounds) {
        if (sx1 <= selBounds.minX || sx0 >= selBounds.maxX || sy1 <= selBounds.minY || sy0 >= selBounds.maxY) {
          continue;
        }
        activeStamps.push(s);
      }
      if (sx0 < minX) minX = sx0;
      if (sy0 < minY) minY = sy0;
      if (sx1 > maxX) maxX = sx1;
      if (sy1 > maxY) maxY = sy1;
    }

    if (activeStamps.length === 0) return;

    if (selBounds) {
      minX = Math.max(minX, Math.floor(selBounds.minX) - 2);
      minY = Math.max(minY, Math.floor(selBounds.minY) - 2);
      maxX = Math.min(maxX, Math.ceil(selBounds.maxX) + 2);
      maxY = Math.min(maxY, Math.ceil(selBounds.maxY) + 2);
      if (maxX <= minX || maxY <= minY) return;
    }

    const maxSpan = WORK_SIZE - 8;
    if ((Math.ceil(maxX) - Math.floor(minX) + 6) <= WORK_SIZE &&
        (Math.ceil(maxY) - Math.floor(minY) + 6) <= WORK_SIZE) {
      this._runBatch(engine, activeStamps, minX, minY, maxX, maxY, depositBase, pickupBase, effOpacity, pickupCarry);
    } else {
      let subBatch = [];
      let bMinX = Infinity, bMinY = Infinity, bMaxX = -Infinity, bMaxY = -Infinity;
      for (let i = 0; i < activeStamps.length; i++) {
        const s = activeStamps[i];
        const sR = Math.max(2.0, s.size * 0.5);
        const boundR = Math.ceil(sR * (s.angle ? 1.42 : 1.02)) + 4;
        let sx0 = s.x - boundR;
        let sy0 = s.y - boundR;
        let sx1 = s.x + boundR;
        let sy1 = s.y + boundR;
        if (selBounds) {
          sx0 = Math.max(sx0, Math.floor(selBounds.minX) - 2);
          sy0 = Math.max(sy0, Math.floor(selBounds.minY) - 2);
          sx1 = Math.min(sx1, Math.ceil(selBounds.maxX) + 2);
          sy1 = Math.min(sy1, Math.ceil(selBounds.maxY) + 2);
          if (sx1 <= sx0 || sy1 <= sy0) continue;
        }
        if (subBatch.length > 0) {
          const nextMinX = Math.min(bMinX, sx0);
          const nextMinY = Math.min(bMinY, sy0);
          const nextMaxX = Math.max(bMaxX, sx1);
          const nextMaxY = Math.max(bMaxY, sy1);
          if ((Math.ceil(nextMaxX) - Math.floor(nextMinX)) > maxSpan ||
              (Math.ceil(nextMaxY) - Math.floor(nextMinY)) > maxSpan) {
            this._runBatch(engine, subBatch, bMinX, bMinY, bMaxX, bMaxY, depositBase, pickupBase, effOpacity, pickupCarry);
            subBatch = [s];
            bMinX = sx0;
            bMinY = sy0;
            bMaxX = sx1;
            bMaxY = sy1;
            continue;
          }
        }
        subBatch.push(s);
        if (sx0 < bMinX) bMinX = sx0;
        if (sy0 < bMinY) bMinY = sy0;
        if (sx1 > bMaxX) bMaxX = sx1;
        if (sy1 > bMaxY) bMaxY = sy1;
      }
      if (subBatch.length > 0) {
        this._runBatch(engine, subBatch, bMinX, bMinY, bMaxX, bMaxY, depositBase, pickupBase, effOpacity, pickupCarry);
      }
    }

    this.gpuRenderer.requestRender();
  }

  _commitTilesToChunks(engine) {
    if (this.activeTiles.size === 0) return;

    const layer = engine.activeLayer;
    const projId = (engine && engine.currentProjectId) ? engine.currentProjectId : 'default';
    const layerSet = engine.layerSettings ? engine.layerSettings[layer] : null;
    const alphaLock = layerSet && layerSet.alphaLock ? 1 : 0;
    const physicalMix = (engine.physicalColorMix !== false) ? 1 : 0;
    const queue = this.gpuRenderer && this.gpuRenderer.commitQueue;

    const jobs = [];
    const batchTiles = [];

    this.activeTiles.forEach((t) => {
      if (!t.dirty || t.maxX <= t.minX || t.maxY <= t.minY) {
        this._releaseTileToPool(t);
        return;
      }

      const rx0 = Math.max(0, t.minX | 0);
      const ry0 = Math.max(0, t.minY | 0);
      const rx1 = Math.min(TILE_SIZE, Math.ceil(t.maxX));
      const ry1 = Math.min(TILE_SIZE, Math.ceil(t.maxY));
      const rw = rx1 - rx0;
      const rh = ry1 - ry0;
      if (rw <= 0 || rh <= 0) {
        this._releaseTileToPool(t);
        return;
      }

      const worldMinX = t.wx + rx0;
      const worldMinY = t.wy + ry0;
      engine.strokeMinX = Math.min(engine.strokeMinX ?? Infinity, worldMinX);
      engine.strokeMaxX = Math.max(engine.strokeMaxX ?? -Infinity, worldMinX + rw);
      engine.strokeMinY = Math.min(engine.strokeMinY ?? Infinity, worldMinY);
      engine.strokeMaxY = Math.max(engine.strokeMaxY ?? -Infinity, worldMinY + rh);

      const sCX = engine.isStatic ? 0 : Math.floor(worldMinX / engine.chunkSize);
      const eCX = engine.isStatic ? 0 : Math.floor((worldMinX + rw - 1) / engine.chunkSize);
      const sCY = engine.isStatic ? 0 : Math.floor(worldMinY / engine.chunkSize);
      const eCY = engine.isStatic ? 0 : Math.floor((worldMinY + rh - 1) / engine.chunkSize);
      const scale = engine.isStatic ? (engine.dpiScale || 1) : 1;

      const fallbackSlices = [];
      for (let cx = sCX; cx <= eCX; cx++) {
        for (let cy = sCY; cy <= eCY; cy++) {
          const chunk = engine._getChunk(cx, cy);
          if (!chunk) continue;

          const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
          const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
          const ox = Math.max(worldMinX, lx);
          const oy = Math.max(worldMinY, ly);
          const ox2 = Math.min(worldMinX + rw, lx + chunk.width);
          const oy2 = Math.min(worldMinY + rh, ly + chunk.height);
          const ow = ox2 - ox;
          const oh = oy2 - oy;
          if (ow <= 0 || oh <= 0) continue;

          const id = `${cx},${cy}`;
          const dirtyRectPx = {
            x: (ox - lx) * scale,
            y: (oy - ly) * scale,
            w: ow * scale,
            h: oh * scale
          };
          this._ensureChunkBackup(engine, chunk, cx, cy, undefined, dirtyRectPx, false);
          if (chunk.isEmpty) chunk.isEmpty[layer] = false;
          const keepGpuClean = !!(chunk.gpuTextures && chunk.gpuTextures[layer]);
          engine._markDirty(id, layer, false, false, false, keepGpuClean, dirtyRectPx);

          if (queue && keepGpuClean) {
            queue.enqueueChunkTexSync(engine, chunk, id, layer, dirtyRectPx, { owner: this, projId });
          } else {
            fallbackSlices.push({ chunk, lx, ly, ox, oy, ow, oh });
          }
        }
      }

      if (fallbackSlices.length === 0) {
        this._releaseTileToPool(t);
        return;
      }

      batchTiles.push(t);
      jobs.push({
        owner: this,
        projId,
        layer,
        worldMinX,
        worldMinY,
        rw,
        rh,
        chunkKeys: collectChunkKeysForWorldRect(engine, worldMinX, worldMinY, rw, rh),
        renderSource: (gl) => {
          if (!this.ready || !this.tileCommitPre || !this.tileCommitStraight || !this.progComposite || !this.progUnpremult) {
            return null;
          }
          gl.disable(gl.BLEND);
          gl.bindVertexArray(this.gpuRenderer.vao);
          gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
          gl.enable(gl.SCISSOR_TEST);
          gl.scissor(rx0, ry0, rw, rh);

          // Composite orig -> sim by cov inside tile sub-rect
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.tileCommitPre.fbo);
          gl.useProgram(this.progComposite);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, t.orig.tex);
          gl.uniform1i(this.compLocs.u_orig, 0);
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, t.sim.tex);
          gl.uniform1i(this.compLocs.u_sim, 1);
          gl.activeTexture(gl.TEXTURE2);
          gl.bindTexture(gl.TEXTURE_2D, t.cov.tex);
          gl.uniform1i(this.compLocs.u_cov, 2);
          gl.uniform1i(this.compLocs.u_alphaLock, alphaLock);
          gl.uniform1i(this.compLocs.u_physicalMix, physicalMix);
          gl.drawArrays(gl.TRIANGLES, 0, 6);

          // Unpremultiply for Canvas2D chunk commit
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.tileCommitStraight.fbo);
          gl.useProgram(this.progUnpremult);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, this.tileCommitPre.tex);
          gl.uniform1i(this.unpremultLocs.u_tex, 0);
          gl.drawArrays(gl.TRIANGLES, 0, 6);

          return { readX: rx0, readY: ry0, fbo: this.tileCommitStraight.fbo };
        },
        writeBytes: (_eng, u8, w, h, _job, q) => {
          const canvas = q.putReadBytesToScratch(u8, w, h);
          for (let i = 0; i < fallbackSlices.length; i++) {
            const s = fallbackSlices[i];
            const ctx = s.chunk.ctxs[layer];
            ctx.save();
            ctx.beginPath();
            ctx.rect(0, 0, s.chunk.width, s.chunk.height);
            ctx.clip();
            ctx.clearRect(s.ox - s.lx, s.oy - s.ly, s.ow, s.oh);
            ctx.globalCompositeOperation = 'source-over';
            ctx.globalAlpha = 1.0;
            ctx.drawImage(canvas, s.ox - worldMinX, s.oy - worldMinY, s.ow, s.oh, s.ox - s.lx, s.oy - s.ly, s.ow, s.oh);
            ctx.restore();
            if (s.chunk._cachedOffscreenImageData) {
              s.chunk._cachedOffscreenImageData[layer] = null;
            }
          }
        }
      });
    });

    this.activeTiles.clear();

    const releaseBatchTiles = () => {
      for (let i = 0; i < batchTiles.length; i++) {
        this._releaseTileToPool(batchTiles[i]);
      }
      batchTiles.length = 0;
    };

    if (jobs.length > 0 && queue) {
      queue.enqueueBatch(engine, jobs, { releaseTiles: releaseBatchTiles });
    } else {
      releaseBatchTiles();
    }
  }

  endStroke(engine) {
    if (!this.ready || !this.active) return;

    this._commitTilesToChunks(engine);
    this._releaseAllTiles();
    this.touchedChunks.clear();

    this.active = false;
    this.dirtyBuf = false;
    this.gpuRenderer.smudgeOverlay = null;
    this.gpuRenderer.requestRender();
  }

  cancel(engine = null) {
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const layer = targetEngine ? targetEngine.activeLayer : -1;
    if (layer >= 0 && this.touchedChunks.size > 0) {
      this.touchedChunks.forEach(({ chunk }) => {
        if (chunk && chunk.gpuDirty) {
          chunk.gpuDirty[layer] = true;
        }
      });
    }
    this._releaseAllTiles();
    this.touchedChunks.clear();
    this.active = false;
    this.dirtyBuf = false;
    if (this.gl) {
      this.gl.disable(this.gl.SCISSOR_TEST);
      this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
    }
    if (this.gpuRenderer) {
      this.gpuRenderer.smudgeOverlay = null;
      this.gpuRenderer.requestRender();
    }
  }

  resetProjectState() {
    this.cancel(null);
    while (this.tilePool.length > 4) {
      this._destroyTileGpu(this.tilePool.pop());
    }
  }

  trimPooledResources({ aggressive = true } = {}) {
    if (this.active) return;
    const keep = aggressive ? 0 : 2;
    while (this.tilePool.length > keep) {
      this._destroyTileGpu(this.tilePool.pop());
    }
    if (aggressive) {
      if (this._commitCanvas) {
        this._commitCanvas.width = 0;
        this._commitCanvas.height = 0;
        this._commitCanvas = null;
        this._commitCtx = null;
      }
      this._readBuf = null;
    }
  }

  dispose() {
    const gl = this.gl;
    if (!gl) return;
    this.gpuRenderer?.commitQueue?.discardByOwner?.(this);
    cleanupPendingProgs(gl, this);
    this._releaseAllTiles();
    for (const t of this.tilePool) {
      this._destroyTileGpu(t);
    }
    this.tilePool = [];

    const delTexFbo = (o) => {
      if (!o) return;
      if (o.fbo) gl.deleteFramebuffer(o.fbo);
      if (o.tex) gl.deleteTexture(o.tex);
    };
    [
      this.workSimA, this.workSimB, this.workOrig, this.workCovA, this.workCovB,
      this.workOut, this.bufA, this.bufB, this.tileCommitPre, this.tileCommitStraight
    ].forEach(delTexFbo);
    if (this.mrtWorkA) gl.deleteFramebuffer(this.mrtWorkA);
    if (this.mrtWorkB) gl.deleteFramebuffer(this.mrtWorkB);
    if (this.chunkBlitFbo) gl.deleteFramebuffer(this.chunkBlitFbo);
    if (this.tipTex) gl.deleteTexture(this.tipTex);
    [this.progRectMap, this.progBlit, this.progPickup, this.progDeposit, this.progComposite, this.progUnpremult].forEach(p => {
      if (p) gl.deleteProgram(p);
    });
    this.progRectMap = null;
    this.progBlit = null;
    this.progPickup = null;
    this.progDeposit = null;
    this.progComposite = null;
    this.progUnpremult = null;
    this._commitCanvas = null;
    this._commitCtx = null;
    this._readBuf = null;
    this.ready = false;
    this._resourcesReady = false;
    this.active = false;
    this._pipelinesWarmed = false;
  }
}
