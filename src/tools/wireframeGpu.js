/**
 * Zero-Overlay, Zero-Readback WebGL2 GPU Wireframe Brush Engine
 * Architecture:
 * - Sparse 256x256 GPU tile cache from reusable tile pool (orig RGBA8, ink RGBA8, web RGBA8).
 * - Analytic anti-aliased tapered capsule evaluator (progInkEval) using exact MAX-alpha
 *   rule matching CPU wireframe rasterizer so overlapping joints never double-darken or bead.
 * - Instanced round-capped web connection lines (progWebLine) merged per node fan via gl.MAX
 *   and composited source-over into workWeb, eliminating Canvas2D path overhead.
 * - Atomic selection masking via gpuRenderer.prepareWorkSelectionMask, alphaLock support,
 *   live compositing into chunk.gpuTextures[layer], and Canvas2D commit on endStroke().
 */

import { backupChunkRect } from '../engine/backupPool.js';
import { collectChunkKeysForWorldRect } from '../engine/gpuCommitQueue.js';
import { hasActivePaintMask, getActivePaintMaskBounds } from './selection.js';
import {
  compileSpecsAsync,
  ensureSpecsSync,
  cleanupPendingProgs,
  yieldBrowserSlice
} from '../engine/shaderCompiler.js';

const TILE_SIZE = 256;
const WORK_SIZE = 1024;
const MAX_POOL_TILES = 48;
const MAX_INK_SEGS_PER_PASS = 16;
const FLOATS_PER_WEBLINE = 12; // [x0, y0, x1, y1, radius, alpha, pad0, pad1, r, g, b, pad2]
const INITIAL_WEBLINE_CAP = 256;

const QUAD_UNIT_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_unitPos;
out vec2 v_uv;
void main() {
  v_uv = a_unitPos;
  gl_Position = vec4(a_unitPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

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

// Analytic MAX-alpha capsule evaluator over [0..WORK_SIZE] reading u_prevInk + u_selMask
const INK_EVAL_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_prevInk;
uniform vec2 u_workOrigin;
uniform float u_workSize;
uniform int u_segCount;
uniform vec4 u_segBounds; // [minX, minY, maxX, maxY]
uniform vec4 u_seg0[${MAX_INK_SEGS_PER_PASS}];    // [x0, y0, r0, a0]
uniform vec4 u_seg1[${MAX_INK_SEGS_PER_PASS}];    // [x1, y1, r1, a1]
uniform vec4 u_segCol0[${MAX_INK_SEGS_PER_PASS}]; // [r, g, b, 1]
uniform vec4 u_segCol1[${MAX_INK_SEGS_PER_PASS}]; // [r, g, b, 1]

uniform int u_hasSelMask;
uniform sampler2D u_selMask;
uniform vec4 u_selMaskRect;

out vec4 outColor;

void main() {
  vec4 prev = texture(u_prevInk, v_uv);
  vec2 worldPos = u_workOrigin + v_uv * u_workSize;

  float selA = 1.0;
  if (u_hasSelMask == 1) {
    vec2 mUv = (worldPos - u_selMaskRect.xy) / u_selMaskRect.zw;
    if (mUv.x < 0.0 || mUv.y < 0.0 || mUv.x > 1.0 || mUv.y > 1.0) {
      outColor = prev;
      return;
    }
    selA = texture(u_selMask, mUv).a;
    if (selA <= 0.002) {
      outColor = prev;
      return;
    }
  }

  if (u_segCount <= 0 ||
      worldPos.x < u_segBounds.x || worldPos.y < u_segBounds.y ||
      worldPos.x > u_segBounds.z || worldPos.y > u_segBounds.w) {
    outColor = prev;
    return;
  }

  float prevA = prev.a;
  vec3 bestRgb = (prevA > 0.001) ? clamp(prev.rgb / prevA, 0.0, 1.0) : vec3(0.0);
  float bestA = prevA;

  for (int i = 0; i < ${MAX_INK_SEGS_PER_PASS}; i++) {
    if (i >= u_segCount) break;
    vec4 s0 = u_seg0[i];
    vec4 s1 = u_seg1[i];
    vec2 dxy = s1.xy - s0.xy;
    float lenSq = dot(dxy, dxy);
    float t = (lenSq > 1e-6) ? clamp(dot(worldPos - s0.xy, dxy) / lenSq, 0.0, 1.0) : 0.0;
    vec2 closest = s0.xy + dxy * t;
    float dist = length(worldPos - closest);
    float r = mix(s0.z, s1.z, t);

    float edge = 0.5 + (r - dist);
    if (edge > 0.0) {
      float cov = min(1.0, edge);
      if (r < 0.5) {
        cov *= max(0.05, r * 2.0);
      }
      float baseA = mix(s0.w, s1.w, t);
      float targetA = clamp(cov * baseA * selA, 0.0, 1.0);
      if (targetA > 0.001 && (targetA > bestA || (cov >= 0.99 && targetA >= bestA && lenSq > 0.0))) {
        bestRgb = mix(u_segCol0[i].rgb, u_segCol1[i].rgb, t);
        bestA = targetA;
      }
    }
  }

  outColor = (bestA > 0.001) ? vec4(bestRgb * bestA, bestA) : vec4(0.0);
}
`;

// Instanced oriented round-capped line segment for structural wireframe web
const WEBLINE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_unitPos;
layout(location = 1) in vec4 a_seg;   // [x0, y0, x1, y1]
layout(location = 2) in vec4 a_style; // [radius, alpha, 0, 0]
layout(location = 3) in vec4 a_color; // [r, g, b, 1]

uniform vec4 u_dstRect; // [workX, workY, WORK_SIZE, WORK_SIZE]

out vec2 v_worldPos;
out vec2 v_p0;
out vec2 v_p1;
out float v_radius;
out float v_alpha;
out vec3 v_rgb;

void main() {
  vec2 p0 = a_seg.xy;
  vec2 p1 = a_seg.zw;
  vec2 d = p1 - p0;
  float len = length(d);
  vec2 dir = (len > 1e-4) ? (d / len) : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);

  float r = a_style.x;
  float pad = max(2.0, r + 1.5);
  float uX = a_unitPos.x; // 0..1 along segment
  float uY = a_unitPos.y * 2.0 - 1.0; // -1..1 across normal

  vec2 worldPos = mix(p0, p1, uX) + dir * ((uX * 2.0 - 1.0) * pad) + nrm * (uY * pad);
  v_worldPos = worldPos;
  v_p0 = p0;
  v_p1 = p1;
  v_radius = r;
  v_alpha = a_style.y;
  v_rgb = a_color.rgb;

  vec2 norm = (worldPos - u_dstRect.xy) / u_dstRect.zw;
  gl_Position = vec4(norm * 2.0 - 1.0, 0.0, 1.0);
}
`;

const WEBLINE_FS = `#version 300 es
precision highp float;
in vec2 v_worldPos;
in vec2 v_p0;
in vec2 v_p1;
in float v_radius;
in float v_alpha;
in vec3 v_rgb;

uniform int u_hasSelMask;
uniform sampler2D u_selMask;
uniform vec4 u_selMaskRect;

out vec4 outColor;

void main() {
  float selA = 1.0;
  if (u_hasSelMask == 1) {
    vec2 mUv = (v_worldPos - u_selMaskRect.xy) / u_selMaskRect.zw;
    if (mUv.x < 0.0 || mUv.y < 0.0 || mUv.x > 1.0 || mUv.y > 1.0) discard;
    selA = texture(u_selMask, mUv).a;
    if (selA <= 0.002) discard;
  }

  vec2 dxy = v_p1 - v_p0;
  float lenSq = dot(dxy, dxy);
  float t = (lenSq > 1e-6) ? clamp(dot(v_worldPos - v_p0, dxy) / lenSq, 0.0, 1.0) : 0.0;
  vec2 closest = v_p0 + dxy * t;
  float dist = length(v_worldPos - closest);

  float edge = 0.5 + (v_radius - dist);
  if (edge <= 0.0) discard;
  float cov = min(1.0, edge);
  if (v_radius < 0.5) {
    cov *= max(0.1, v_radius * 2.0);
  }
  float a = clamp(cov * v_alpha * selA, 0.0, 1.0);
  if (a <= 0.001) discard;
  outColor = vec4(v_rgb * a, a);
}
`;

// Composite (ink over web) * brushOpacity over orig (respecting alphaLock)
const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_orig;
uniform sampler2D u_web;
uniform sampler2D u_ink;
uniform float u_brushOpacity;
uniform int u_alphaLock;

out vec4 outColor;

void main() {
  vec4 orig = texture(u_orig, v_uv);
  vec4 web = texture(u_web, v_uv);
  vec4 ink = texture(u_ink, v_uv);
  vec4 s = (ink + web * (1.0 - ink.a)) * clamp(u_brushOpacity, 0.0, 1.0);
  if (s.a <= 0.0005) {
    outColor = orig;
    return;
  }
  if (u_alphaLock == 1) {
    if (orig.a <= 0.0005) {
      outColor = vec4(0.0);
    } else {
      outColor = s * orig.a + orig * (1.0 - s.a);
    }
  } else {
    outColor = s + orig * (1.0 - s.a);
  }
}
`;

// Combine (ink over web) * brushOpacity and unpremultiply to straight RGBA8 for Canvas2D commit
const COMMIT_UNPREMULT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_web;
uniform sampler2D u_ink;
uniform float u_brushOpacity;

out vec4 outColor;

void main() {
  vec4 web = texture(u_web, v_uv);
  vec4 ink = texture(u_ink, v_uv);
  vec4 s = (ink + web * (1.0 - ink.a)) * clamp(u_brushOpacity, 0.0, 1.0);
  if (s.a <= 0.001) {
    outColor = vec4(0.0);
    return;
  }
  outColor = vec4(clamp(s.rgb / s.a, 0.0, 1.0), s.a);
}
`;

export class GpuWireframeSolver {
  constructor(gpuRenderer, opts = {}) {
    this.gpuRenderer = gpuRenderer;
    this.gl = gpuRenderer.gl;
    this.ready = false;
    this._resourcesReady = false;
    this._pipelinesWarmed = false;
    this._pendingProgs = new Map();

    this.active = false;
    this.lastBrushOpacity = 1.0;

    this.activeTiles = new Map();
    this.tilePool = [];
    this.touchedChunks = new Map();

    this.curInkIdx = 0;

    this.webCap = INITIAL_WEBLINE_CAP;
    this.webData = new Float32Array(this.webCap * FLOATS_PER_WEBLINE);

    this.seg0Buf = new Float32Array(MAX_INK_SEGS_PER_PASS * 4);
    this.seg1Buf = new Float32Array(MAX_INK_SEGS_PER_PASS * 4);
    this.segCol0Buf = new Float32Array(MAX_INK_SEGS_PER_PASS * 4);
    this.segCol1Buf = new Float32Array(MAX_INK_SEGS_PER_PASS * 4);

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
        label: 'Wireframe:rectMap',
        uniforms: ['u_srcRect', 'u_dstRect', 'u_uvSubRect', 'u_tex']
      },
      {
        prop: 'progBlit',
        locsProp: 'blitLocs',
        vs: QUAD_UNIT_VS,
        fs: BLIT_FS,
        label: 'Wireframe:blit',
        uniforms: ['u_tex']
      },
      {
        prop: 'progInkEval',
        locsProp: 'inkLocs',
        vs: QUAD_UNIT_VS,
        fs: INK_EVAL_FS,
        label: 'Wireframe:inkEval',
        uniforms: [
          'u_prevInk', 'u_workOrigin', 'u_workSize', 'u_segCount',
          'u_segBounds', 'u_seg0', 'u_seg1', 'u_segCol0', 'u_segCol1',
          'u_hasSelMask', 'u_selMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progWebLine',
        locsProp: 'webLocs',
        vs: WEBLINE_VS,
        fs: WEBLINE_FS,
        label: 'Wireframe:webLine',
        uniforms: ['u_dstRect', 'u_hasSelMask', 'u_selMask', 'u_selMaskRect']
      },
      {
        prop: 'progComposite',
        locsProp: 'compLocs',
        vs: QUAD_UNIT_VS,
        fs: COMPOSITE_FS,
        label: 'Wireframe:composite',
        uniforms: ['u_orig', 'u_web', 'u_ink', 'u_brushOpacity', 'u_alphaLock']
      },
      {
        prop: 'progCommitUnpremult',
        locsProp: 'commitLocs',
        vs: QUAD_UNIT_VS,
        fs: COMMIT_UNPREMULT_FS,
        label: 'Wireframe:commitUnpremult',
        uniforms: ['u_web', 'u_ink', 'u_brushOpacity']
      }
    ];
    return this._programSpecs;
  }

  _makeTexFBO(w, h, linear = true) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const filter = linear ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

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

  _initResources() {
    if (this._resourcesReady) return true;
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return false;

    this.workOrig = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true);
    this.workInkA = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false);
    this.workInkB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false);
    this.workWeb = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true);
    this.workWebBatch = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false);
    this.workOut = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true);
    this.tileCommitStraight = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false);
    this.chunkBlitFbo = gl.createFramebuffer();

    if (
      !this.workOrig ||
      !this.workInkA ||
      !this.workInkB ||
      !this.workWeb ||
      !this.workWebBatch ||
      !this.workOut ||
      !this.tileCommitStraight ||
      !this.chunkBlitFbo
    ) {
      this.dispose();
      return false;
    }

    // 2x2 white dummy tex for unbound sampler slots
    this.dummyTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 2, 2, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(16).fill(255));

    // Instanced VAO for web line segments
    this.webVao = gl.createVertexArray();
    gl.bindVertexArray(this.webVao);

    this.webQuadVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.webQuadVbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1]),
      gl.STATIC_DRAW
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);

    this.webInstVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.webInstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.webData.byteLength, gl.DYNAMIC_DRAW);

    const stride = FLOATS_PER_WEBLINE * 4;
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 0);
    gl.vertexAttribDivisor(1, 1);

    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, 16);
    gl.vertexAttribDivisor(2, 1);

    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, 32);
    gl.vertexAttribDivisor(3, 1);

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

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

  _srcInk() { return this.curInkIdx === 0 ? this.workInkA : this.workInkB; }
  _dstInk() { return this.curInkIdx === 0 ? this.workInkB : this.workInkA; }
  _swapInk() { this.curInkIdx = 1 - this.curInkIdx; }

  _ensureWebCapacity(count) {
    if (count <= this.webCap) return;
    let nextCap = this.webCap;
    while (nextCap < count) nextCap *= 2;
    this.webCap = nextCap;
    this.webData = new Float32Array(nextCap * FLOATS_PER_WEBLINE);
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.webInstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.webData.byteLength, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  _restoreDefaultGlState() {
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return;
    gl.blendEquation(gl.FUNC_ADD);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindVertexArray(null);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.activeTexture(gl.TEXTURE0);
  }

  _preparePrewarmState() {
    if (!this._commitCanvas) {
      this._commitCanvas = document.createElement('canvas');
      this._commitCanvas.width = TILE_SIZE;
      this._commitCanvas.height = TILE_SIZE;
      this._commitCtx = this._commitCanvas.getContext('2d');
      this._readBuf = new Uint8Array(TILE_SIZE * TILE_SIZE * 4);
    }
  }

  _runPrewarmClear(gl) {
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, 4, 4);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
    gl.clearColor(0, 0, 0, 0);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrig.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workInkA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workInkB.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workWeb.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workWebBatch.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  _runPrewarmStep(gl, stepIdx) {
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, 4, 4);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

    if (stepIdx === 0) {
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOut.fbo);
      gl.useProgram(this.progRectMap);
      gl.uniform4f(this.rectLocs.u_srcRect, 0, 0, TILE_SIZE, TILE_SIZE);
      gl.uniform4f(this.rectLocs.u_dstRect, 0, 0, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.rectLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 1) {
      this.seg0Buf.fill(0);
      this.seg1Buf.fill(0);
      this.segCol0Buf.fill(0);
      this.segCol1Buf.fill(0);
      this.seg0Buf[0] = 1; this.seg0Buf[1] = 1; this.seg0Buf[2] = 2; this.seg0Buf[3] = 1;
      this.seg1Buf[0] = 3; this.seg1Buf[1] = 3; this.seg1Buf[2] = 2; this.seg1Buf[3] = 1;
      this.segCol0Buf[3] = 1;
      this.segCol1Buf[3] = 1;

      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workInkB.fbo);
      gl.useProgram(this.progInkEval);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workInkA.tex);
      gl.uniform1i(this.inkLocs.u_prevInk, 0);
      gl.uniform2f(this.inkLocs.u_workOrigin, 0, 0);
      gl.uniform1f(this.inkLocs.u_workSize, WORK_SIZE);
      gl.uniform1i(this.inkLocs.u_segCount, 1);
      gl.uniform4f(this.inkLocs.u_segBounds, 0, 0, 8, 8);
      gl.uniform4fv(this.inkLocs.u_seg0, this.seg0Buf);
      gl.uniform4fv(this.inkLocs.u_seg1, this.seg1Buf);
      gl.uniform4fv(this.inkLocs.u_segCol0, this.segCol0Buf);
      gl.uniform4fv(this.inkLocs.u_segCol1, this.segCol1Buf);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
      gl.uniform1i(this.inkLocs.u_selMask, 1);
      gl.uniform1i(this.inkLocs.u_hasSelMask, 0);
      gl.uniform4f(this.inkLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 2) {
      this.webData[0] = 0; this.webData[1] = 0; this.webData[2] = 4; this.webData[3] = 4;
      this.webData[4] = 1; this.webData[5] = 0.2; this.webData[6] = 0; this.webData[7] = 0;
      this.webData[8] = 0; this.webData[9] = 0; this.webData[10] = 0; this.webData[11] = 1;

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workWebBatch.fbo);
      gl.useProgram(this.progWebLine);
      gl.uniform4f(this.webLocs.u_dstRect, 0, 0, WORK_SIZE, WORK_SIZE);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
      gl.uniform1i(this.webLocs.u_selMask, 0);
      gl.uniform1i(this.webLocs.u_hasSelMask, 0);
      gl.uniform4f(this.webLocs.u_selMaskRect, 0, 0, 1, 1);

      gl.bindVertexArray(this.webVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.webInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.webData.subarray(0, FLOATS_PER_WEBLINE));
      gl.bindBuffer(gl.ARRAY_BUFFER, null);

      gl.enable(gl.BLEND);
      gl.blendEquation(gl.MAX);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, 1);

      gl.blendEquation(gl.FUNC_ADD);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workWeb.fbo);
      gl.useProgram(this.progBlit);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workWebBatch.tex);
      gl.uniform1i(this.blitLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.disable(gl.BLEND);
    } else if (stepIdx === 3) {
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOut.fbo);
      gl.useProgram(this.progComposite);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.compLocs.u_orig, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workWeb.tex);
      gl.uniform1i(this.compLocs.u_web, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.workInkB.tex);
      gl.uniform1i(this.compLocs.u_ink, 2);
      gl.uniform1f(this.compLocs.u_brushOpacity, 1.0);
      gl.uniform1i(this.compLocs.u_alphaLock, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 4) {
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.tileCommitStraight.fbo);
      gl.useProgram(this.progCommitUnpremult);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workWeb.tex);
      gl.uniform1i(this.commitLocs.u_web, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workInkB.tex);
      gl.uniform1i(this.commitLocs.u_ink, 1);
      gl.uniform1f(this.commitLocs.u_brushOpacity, 1.0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
  }

  prewarmPipelines() {
    const gl = this.gl;
    if (!this.ready && !this.ensureReadySync()) return;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao) return;

    this._preparePrewarmState();
    if (this._pipelinesWarmed) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.activeTexture(gl.TEXTURE0);
      return;
    }

    this._runPrewarmClear(gl);
    for (let s = 0; s < 5; s++) {
      this._runPrewarmStep(gl, s);
    }
    this._restoreDefaultGlState();
    this._pipelinesWarmed = true;
  }

  async prewarmPipelinesAsync(opts = {}) {
    const gl = this.gl;
    if (!this.ready && !(await this.ensureReadyAsync(opts))) return false;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao || opts.shouldAbort?.()) return false;

    this._preparePrewarmState();
    if (this._pipelinesWarmed) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.activeTexture(gl.TEXTURE0);
      return true;
    }

    const yieldMs = opts.yieldMs !== undefined ? opts.yieldMs : 10;
    const preferRaf = !!opts.preferRaf;
    this._runPrewarmClear(gl);
    this._restoreDefaultGlState();

    for (let s = 0; s < 5; s++) {
      await yieldBrowserSlice(yieldMs, preferRaf);
      if (!this.ready || gl.isContextLost() || opts.shouldAbort?.()) return false;
      this._runPrewarmStep(gl, s);
      this._restoreDefaultGlState();
      opts.onPipelineProgress?.(s + 1, 5);
    }
    this._pipelinesWarmed = true;
    return true;
  }

  _allocTileGpu() {
    const orig = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false);
    const ink = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false);
    const web = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false);
    if (!orig || !ink || !web) {
      const gl = this.gl;
      [orig, ink, web].forEach((o) => {
        if (o) { gl.deleteFramebuffer(o.fbo); gl.deleteTexture(o.tex); }
      });
      return null;
    }
    return {
      orig,
      ink,
      web,
      tx: 0,
      ty: 0,
      wx: 0,
      wy: 0,
      dirty: false,
      minX: TILE_SIZE,
      minY: TILE_SIZE,
      maxX: 0,
      maxY: 0
    };
  }

  _destroyTileGpu(t) {
    if (!t || !this.gl) return;
    const gl = this.gl;
    [t.orig, t.ink, t.web].forEach((o) => {
      if (o) {
        if (o.fbo) gl.deleteFramebuffer(o.fbo);
        if (o.tex) gl.deleteTexture(o.tex);
      }
    });
  }

  _releaseAllTiles() {
    this.activeTiles.forEach((tile) => {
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
    });
    this.activeTiles.clear();
  }

  _releaseTileToPool(tile) {
    if (!tile) return;
    if (this.gl && this.ready && this.tilePool.length < MAX_POOL_TILES) {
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

  _ensureChunkBackup(engine, chunk, cx, cy, wasEmptyOverride = false, rectPx = null, markDirty = true) {
    const id = `${cx},${cy}`;
    const touched = this.touchedChunks.get(id);
    const wasEmpty = touched ? touched.wasEmpty : wasEmptyOverride;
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

    let contentChunks = null;
    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const chunk = engine.isStatic ? engine._getChunk(0, 0) : engine.chunks.get(`${cx},${cy}`);
        if (!chunk) continue;
        const isEmpty = chunk.isEmpty && chunk.isEmpty[layer] &&
          (!chunk.gpuDirty || !chunk.gpuDirty[layer]) &&
          (!chunk.gpuTextures || !chunk.gpuTextures[layer]);
        if (isEmpty) continue;
        if (!contentChunks) contentChunks = [];
        contentChunks.push({ chunk, cx, cy });
      }
    }

    tile = this.tilePool.length > 0 ? this.tilePool.pop() : this._allocTileGpu();
    if (!tile) return null;

    tile.tx = tx;
    tile.ty = ty;
    tile.wx = wx;
    tile.wy = wy;
    tile.dirty = false;
    tile.minX = TILE_SIZE;
    tile.minY = TILE_SIZE;
    tile.maxX = 0;
    tile.maxY = 0;

    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
    gl.clearColor(0, 0, 0, 0);

    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.ink.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.web.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.orig.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (contentChunks) {
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.useProgram(this.progRectMap);
      gl.uniform4f(this.rectLocs.u_dstRect, wx, wy, TILE_SIZE, TILE_SIZE);
      gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
      gl.uniform1i(this.rectLocs.u_tex, 0);

      for (let i = 0; i < contentChunks.length; i++) {
        const { chunk, cx, cy } = contentChunks[i];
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

        const cwx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
        const cwy = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
        gl.uniform4f(this.rectLocs.u_srcRect, cwx, cwy, chunk.width, chunk.height);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, chunk.gpuTextures[layer]);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
    }

    this.activeTiles.set(key, tile);
    return tile;
  }

  _assembleWorkBox(engine, workX, workY, boxW, boxH) {
    const tx0 = Math.floor(workX / TILE_SIZE);
    const tx1 = Math.floor((workX + boxW - 1) / TILE_SIZE);
    const ty0 = Math.floor(workY / TILE_SIZE);
    const ty1 = Math.floor((workY + boxH - 1) / TILE_SIZE);

    const tiles = [];
    for (let tx = tx0; tx <= tx1; tx++) {
      for (let ty = ty0; ty <= ty1; ty++) {
        const t = this._ensureTile(engine, tx, ty);
        if (t) tiles.push(t);
      }
    }
    if (tiles.length === 0) return null;

    this.curInkIdx = 0;
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, boxW, boxH);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

    gl.clearColor(0, 0, 0, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrig.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workInkA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workWeb.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_dstRect, workX, workY, WORK_SIZE, WORK_SIZE);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.uniform1i(this.rectLocs.u_tex, 0);

    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      gl.uniform4f(this.rectLocs.u_srcRect, t.wx, t.wy, TILE_SIZE, TILE_SIZE);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrig.fbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, t.orig.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workInkA.fbo);
      gl.bindTexture(gl.TEXTURE_2D, t.ink.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workWeb.fbo);
      gl.bindTexture(gl.TEXTURE_2D, t.web.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    gl.disable(gl.SCISSOR_TEST);
    return tiles;
  }

  _storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH, hasNewInk, hasNewWeb) {
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);

    const srcInkTex = this._srcInk().tex;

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

      if (hasNewInk) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, srcInkTex);
        gl.bindFramebuffer(gl.FRAMEBUFFER, t.ink.fbo);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
      if (hasNewWeb) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.workWeb.tex);
        gl.bindFramebuffer(gl.FRAMEBUFFER, t.web.fbo);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
    }

    const layer = engine.activeLayer;
    const layerSet = engine.layerSettings ? engine.layerSettings[layer] : null;
    const alphaLock = !!(layerSet && layerSet.alphaLock);
    const sCX = engine.isStatic ? 0 : Math.floor(workX / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor((workX + boxW - 1) / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor(workY / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor((workY + boxH - 1) / engine.chunkSize);

    gl.uniform4f(this.rectLocs.u_srcRect, workX, workY, boxW, boxH);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, boxW / WORK_SIZE, boxH / WORK_SIZE);
    gl.uniform1i(this.rectLocs.u_tex, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.workOut.tex);

    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const chunk = engine._getChunk(cx, cy);
        if (!chunk) continue;

        const isEmptyChunk = !!(chunk.isEmpty && chunk.isEmpty[layer] &&
          (!chunk.gpuDirty || !chunk.gpuDirty[layer]) &&
          (!chunk.gpuTextures || !chunk.gpuTextures[layer]));
        if (alphaLock && isEmptyChunk) continue;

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

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.chunkBlitFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    this._restoreDefaultGlState();
  }

  _runBatch(engine, inkSegs, webSegs, minX, minY, maxX, maxY, brushOpacity) {
    const workX = Math.floor(minX) - 2;
    const workY = Math.floor(minY) - 2;
    const boxW = Math.min(WORK_SIZE, Math.max(4, Math.ceil(maxX) + 2 - workX));
    const boxH = Math.min(WORK_SIZE, Math.max(4, Math.ceil(maxY) + 2 - workY));

    const selInfo = (hasActivePaintMask(engine) && this.gpuRenderer?.prepareWorkSelectionMask)
      ? this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE)
      : { mode: 'none', tex: null, rect: null };
    if (selInfo.mode === 'allOutside') return;

    const tiles = this._assembleWorkBox(engine, workX, workY, boxW, boxH);
    if (!tiles) return;

    const gl = this.gl;
    const layerSet = engine.layerSettings ? engine.layerSettings[engine.activeLayer] : null;
    const alphaLock = (layerSet && layerSet.alphaLock) ? 1 : 0;
    const hasSelMask = (selInfo.mode === 'mask' && selInfo.tex) ? 1 : 0;
    const selTex = hasSelMask ? selInfo.tex : this.dummyTex;
    const selRect = selInfo.rect || [0, 0, 1, 1];

    const hasInk = inkSegs && inkSegs.length > 0;
    const hasWeb = webSegs && webSegs.length > 0;

    try {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, boxW, boxH);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

      // 1. Evaluate analytic ink capsules in batches of up to 16
      if (hasInk) {
        gl.disable(gl.BLEND);
        gl.bindVertexArray(this.gpuRenderer.vao);
        gl.useProgram(this.progInkEval);
        gl.uniform2f(this.inkLocs.u_workOrigin, workX, workY);
        gl.uniform1f(this.inkLocs.u_workSize, WORK_SIZE);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, selTex);
        gl.uniform1i(this.inkLocs.u_selMask, 1);
        gl.uniform1i(this.inkLocs.u_hasSelMask, hasSelMask);
        gl.uniform4f(this.inkLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);

        for (let offset = 0; offset < inkSegs.length; offset += MAX_INK_SEGS_PER_PASS) {
          const batchLen = Math.min(MAX_INK_SEGS_PER_PASS, inkSegs.length - offset);
          let bMinX = Infinity, bMinY = Infinity, bMaxX = -Infinity, bMaxY = -Infinity;
          for (let i = 0; i < batchLen; i++) {
            const s = inkSegs[offset + i];
            const b4 = i * 4;
            this.seg0Buf[b4] = s.x0;
            this.seg0Buf[b4 + 1] = s.y0;
            this.seg0Buf[b4 + 2] = s.r0;
            this.seg0Buf[b4 + 3] = s.a0;

            this.seg1Buf[b4] = s.x1;
            this.seg1Buf[b4 + 1] = s.y1;
            this.seg1Buf[b4 + 2] = s.r1;
            this.seg1Buf[b4 + 3] = s.a1;

            this.segCol0Buf[b4] = s.rC0;
            this.segCol0Buf[b4 + 1] = s.gC0;
            this.segCol0Buf[b4 + 2] = s.bC0;
            this.segCol0Buf[b4 + 3] = 1.0;

            this.segCol1Buf[b4] = s.rC1;
            this.segCol1Buf[b4 + 1] = s.gC1;
            this.segCol1Buf[b4 + 2] = s.bC1;
            this.segCol1Buf[b4 + 3] = 1.0;

            const pad = Math.max(s.r0, s.r1) + 2.0;
            bMinX = Math.min(bMinX, Math.min(s.x0, s.x1) - pad);
            bMinY = Math.min(bMinY, Math.min(s.y0, s.y1) - pad);
            bMaxX = Math.max(bMaxX, Math.max(s.x0, s.x1) + pad);
            bMaxY = Math.max(bMaxY, Math.max(s.y0, s.y1) + pad);
          }

          gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstInk().fbo);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, this._srcInk().tex);
          gl.uniform1i(this.inkLocs.u_prevInk, 0);
          gl.uniform1i(this.inkLocs.u_segCount, batchLen);
          gl.uniform4f(this.inkLocs.u_segBounds, bMinX, bMinY, bMaxX, bMaxY);
          gl.uniform4fv(this.inkLocs.u_seg0, this.seg0Buf);
          gl.uniform4fv(this.inkLocs.u_seg1, this.seg1Buf);
          gl.uniform4fv(this.inkLocs.u_segCol0, this.segCol0Buf);
          gl.uniform4fv(this.inkLocs.u_segCol1, this.segCol1Buf);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
          this._swapInk();
        }
      }

      // 2. Render structural web fan with gl.MAX into workWebBatch, then source-over into workWeb
      if (hasWeb) {
        const wCount = webSegs.length;
        this._ensureWebCapacity(wCount);
        const wData = this.webData;
        for (let i = 0; i < wCount; i++) {
          const w = webSegs[i];
          const b = i * FLOATS_PER_WEBLINE;
          wData[b] = w.x0;
          wData[b + 1] = w.y0;
          wData[b + 2] = w.x1;
          wData[b + 3] = w.y1;
          wData[b + 4] = w.radius;
          wData[b + 5] = w.alpha;
          wData[b + 6] = 0;
          wData[b + 7] = 0;
          wData[b + 8] = w.r;
          wData[b + 9] = w.g;
          wData[b + 10] = w.b;
          wData[b + 11] = 1;
        }

        gl.disable(gl.BLEND);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.workWebBatch.fbo);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);

        gl.useProgram(this.progWebLine);
        gl.uniform4f(this.webLocs.u_dstRect, workX, workY, WORK_SIZE, WORK_SIZE);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, selTex);
        gl.uniform1i(this.webLocs.u_selMask, 0);
        gl.uniform1i(this.webLocs.u_hasSelMask, hasSelMask);
        gl.uniform4f(this.webLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);

        gl.bindVertexArray(this.webVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.webInstVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, wData.subarray(0, wCount * FLOATS_PER_WEBLINE));
        gl.bindBuffer(gl.ARRAY_BUFFER, null);

        gl.enable(gl.BLEND);
        gl.blendEquation(gl.MAX);
        gl.blendFunc(gl.ONE, gl.ONE);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, wCount);

        gl.blendEquation(gl.FUNC_ADD);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.bindVertexArray(this.gpuRenderer.vao);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.workWeb.fbo);
        gl.useProgram(this.progBlit);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.workWebBatch.tex);
        gl.uniform1i(this.blitLocs.u_tex, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.disable(gl.BLEND);
      }

      // 3. Composite orig + (ink over web) * brushOpacity -> workOut
      gl.disable(gl.BLEND);
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOut.fbo);
      gl.useProgram(this.progComposite);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.compLocs.u_orig, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workWeb.tex);
      gl.uniform1i(this.compLocs.u_web, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this._srcInk().tex);
      gl.uniform1i(this.compLocs.u_ink, 2);
      gl.uniform1f(this.compLocs.u_brushOpacity, brushOpacity);
      gl.uniform1i(this.compLocs.u_alphaLock, alphaLock);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } finally {
      gl.blendEquation(gl.FUNC_ADD);
      gl.disable(gl.BLEND);
    }

    this._storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH, hasInk, hasWeb);
  }

  beginStroke() {
    if (!this.ready || !this.gl || this.gl.isContextLost()) return false;
    this._releaseAllTiles();
    this.touchedChunks.clear();
    this.lastBrushOpacity = 1.0;
    this.curInkIdx = 0;
    this.active = true;
    return true;
  }

  stepGeometry(engine, inkSegs, webSegs, brushOpacity) {
    if (!this.ready || !this.active || !this.gl || this.gl.isContextLost()) return;
    if ((!inkSegs || inkSegs.length === 0) && (!webSegs || webSegs.length === 0)) return;

    const selBounds = hasActivePaintMask(engine) ? getActivePaintMaskBounds(engine) : null;
    if (selBounds && selBounds.empty) return;

    this.lastBrushOpacity = Math.max(0.0, Math.min(1.0, brushOpacity));
    const staticHalfW = engine.isStatic ? engine.staticWidth * 0.5 : 0;
    const staticHalfH = engine.isStatic ? engine.staticHeight * 0.5 : 0;

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const activeInk = [];
    const activeWeb = [];

    if (inkSegs) {
      for (let i = 0; i < inkSegs.length; i++) {
        const s = inkSegs[i];
        const pad = Math.max(s.r0, s.r1) + 2.5;
        const sx0 = Math.min(s.x0, s.x1) - pad;
        const sy0 = Math.min(s.y0, s.y1) - pad;
        const sx1 = Math.max(s.x0, s.x1) + pad;
        const sy1 = Math.max(s.y0, s.y1) + pad;
        if (engine.isStatic && (sx1 < -staticHalfW || sx0 > staticHalfW || sy1 < -staticHalfH || sy0 > staticHalfH)) continue;
        if (selBounds && (sx1 <= selBounds.minX || sx0 >= selBounds.maxX || sy1 <= selBounds.minY || sy0 >= selBounds.maxY)) continue;
        activeInk.push(s);
        if (sx0 < minX) minX = sx0;
        if (sy0 < minY) minY = sy0;
        if (sx1 > maxX) maxX = sx1;
        if (sy1 > maxY) maxY = sy1;
      }
    }

    if (webSegs) {
      for (let i = 0; i < webSegs.length; i++) {
        const w = webSegs[i];
        const pad = w.radius + 2.5;
        const sx0 = Math.min(w.x0, w.x1) - pad;
        const sy0 = Math.min(w.y0, w.y1) - pad;
        const sx1 = Math.max(w.x0, w.x1) + pad;
        const sy1 = Math.max(w.y0, w.y1) + pad;
        if (engine.isStatic && (sx1 < -staticHalfW || sx0 > staticHalfW || sy1 < -staticHalfH || sy0 > staticHalfH)) continue;
        if (selBounds && (sx1 <= selBounds.minX || sx0 >= selBounds.maxX || sy1 <= selBounds.minY || sy0 >= selBounds.maxY)) continue;
        activeWeb.push(w);
        if (sx0 < minX) minX = sx0;
        if (sy0 < minY) minY = sy0;
        if (sx1 > maxX) maxX = sx1;
        if (sy1 > maxY) maxY = sy1;
      }
    }

    if ((activeInk.length === 0 && activeWeb.length === 0) || minX >= maxX || minY >= maxY) return;

    if (selBounds) {
      minX = Math.max(minX, Math.floor(selBounds.minX) - 2);
      minY = Math.max(minY, Math.floor(selBounds.minY) - 2);
      maxX = Math.min(maxX, Math.ceil(selBounds.maxX) + 2);
      maxY = Math.min(maxY, Math.ceil(selBounds.maxY) + 2);
      if (minX >= maxX || minY >= maxY) return;
    }

    const totalW = Math.ceil(maxX) - Math.floor(minX) + 6;
    const totalH = Math.ceil(maxY) - Math.floor(minY) + 6;

    if (totalW <= WORK_SIZE && totalH <= WORK_SIZE) {
      this._runBatch(engine, activeInk, activeWeb, minX, minY, maxX, maxY, this.lastBrushOpacity);
    } else {
      const xStart = Math.floor(minX);
      const yStart = Math.floor(minY);
      const xEnd = Math.ceil(maxX);
      const yEnd = Math.ceil(maxY);
      const stepSpan = WORK_SIZE - 8;

      for (let wy = yStart; wy < yEnd; wy += stepSpan) {
        const wy2 = Math.min(yEnd, wy + stepSpan);
        for (let wx = xStart; wx < xEnd; wx += stepSpan) {
          const wx2 = Math.min(xEnd, wx + stepSpan);
          const subInk = [];
          const subWeb = [];
          for (let i = 0; i < activeInk.length; i++) {
            const s = activeInk[i];
            const pad = Math.max(s.r0, s.r1) + 3.0;
            if (Math.max(s.x0, s.x1) + pad >= wx && Math.min(s.x0, s.x1) - pad <= wx2 &&
                Math.max(s.y0, s.y1) + pad >= wy && Math.min(s.y0, s.y1) - pad <= wy2) {
              subInk.push(s);
            }
          }
          for (let i = 0; i < activeWeb.length; i++) {
            const w = activeWeb[i];
            const pad = w.radius + 3.0;
            if (Math.max(w.x0, w.x1) + pad >= wx && Math.min(w.x0, w.x1) - pad <= wx2 &&
                Math.max(w.y0, w.y1) + pad >= wy && Math.min(w.y0, w.y1) - pad <= wy2) {
              subWeb.push(w);
            }
          }
          if (subInk.length > 0 || subWeb.length > 0) {
            this._runBatch(engine, subInk, subWeb, wx, wy, wx2, wy2, this.lastBrushOpacity);
          }
        }
      }
    }

    this.gpuRenderer.requestRender();
  }

  _commitTilesToChunks(engine) {
    if (this.activeTiles.size === 0) return;

    const layer = engine.activeLayer;
    const projId = (engine && engine.currentProjectId) ? engine.currentProjectId : 'default';
    const layerSet = engine.layerSettings ? engine.layerSettings[layer] : null;
    const alphaLock = !!(layerSet && layerSet.alphaLock);
    const brushOpacity = this.lastBrushOpacity;
    const touchedSet = new Set(this.touchedChunks.keys());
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
          const id = `${cx},${cy}`;
          if (alphaLock && chunk.isEmpty && chunk.isEmpty[layer] && !touchedSet.has(id)) continue;

          const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
          const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
          const ox = Math.max(worldMinX, lx);
          const oy = Math.max(worldMinY, ly);
          const ox2 = Math.min(worldMinX + rw, lx + chunk.width);
          const oy2 = Math.min(worldMinY + rh, ly + chunk.height);
          const ow = ox2 - ox;
          const oh = oy2 - oy;
          if (ow <= 0 || oh <= 0) continue;

          const pxMinX = Math.max(0, Math.floor((ox - lx) * scale));
          const pxMinY = Math.max(0, Math.floor((oy - ly) * scale));
          const pxMaxX = Math.min(chunk.canvases[layer].width, Math.ceil((ox2 - lx) * scale));
          const pxMaxY = Math.min(chunk.canvases[layer].height, Math.ceil((oy2 - ly) * scale));
          const pxW = pxMaxX - pxMinX;
          const pxH = pxMaxY - pxMinY;
          const dirtyRectPx = {
            x: pxW > 0 ? pxMinX : (ox - lx) * scale,
            y: pxH > 0 ? pxMinY : (oy - ly) * scale,
            w: pxW > 0 ? pxW : ow * scale,
            h: pxH > 0 ? pxH : oh * scale
          };

          this._ensureChunkBackup(engine, chunk, cx, cy, !!(chunk.isEmpty && chunk.isEmpty[layer]), dirtyRectPx, false);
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
          if (!this.ready || !this.tileCommitStraight || !this.progCommitUnpremult) return null;
          gl.disable(gl.BLEND);
          gl.bindVertexArray(this.gpuRenderer.vao);
          gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
          gl.enable(gl.SCISSOR_TEST);
          gl.scissor(rx0, ry0, rw, rh);
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.tileCommitStraight.fbo);
          gl.useProgram(this.progCommitUnpremult);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, t.web.tex);
          gl.uniform1i(this.commitLocs.u_web, 0);
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, t.ink.tex);
          gl.uniform1i(this.commitLocs.u_ink, 1);
          gl.uniform1f(this.commitLocs.u_brushOpacity, brushOpacity);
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
            ctx.globalAlpha = 1.0;
            ctx.globalCompositeOperation = alphaLock ? 'source-atop' : 'source-over';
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
    this.gpuRenderer.requestRender();
  }

  cancel(engine = null) {
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const layer = targetEngine ? targetEngine.activeLayer : -1;
    if (layer >= 0 && this.touchedChunks.size > 0) {
      this.touchedChunks.forEach(({ chunk, wasEmpty }) => {
        if (chunk) {
          if (chunk.isEmpty && wasEmpty) {
            chunk.isEmpty[layer] = true;
          }
          if (chunk.gpuDirty) {
            chunk.gpuDirty[layer] = true;
          }
        }
      });
    }
    this._releaseAllTiles();
    this.touchedChunks.clear();
    this.active = false;
    this._restoreDefaultGlState();
    if (this.gpuRenderer) {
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
      this.workOrig,
      this.workInkA,
      this.workInkB,
      this.workWeb,
      this.workWebBatch,
      this.workOut,
      this.tileCommitStraight
    ].forEach(delTexFbo);
    if (this.chunkBlitFbo) gl.deleteFramebuffer(this.chunkBlitFbo);
    if (this.webInstVbo) gl.deleteBuffer(this.webInstVbo);
    if (this.webQuadVbo) gl.deleteBuffer(this.webQuadVbo);
    if (this.webVao) gl.deleteVertexArray(this.webVao);
    if (this.dummyTex) gl.deleteTexture(this.dummyTex);
    [
      this.progRectMap,
      this.progBlit,
      this.progInkEval,
      this.progWebLine,
      this.progComposite,
      this.progCommitUnpremult
    ].forEach((p) => {
      if (p) gl.deleteProgram(p);
    });
    this.progRectMap = null;
    this.progBlit = null;
    this.progInkEval = null;
    this.progWebLine = null;
    this.progComposite = null;
    this.progCommitUnpremult = null;
    this._commitCanvas = null;
    this._commitCtx = null;
    this._readBuf = null;
    this.ready = false;
    this._resourcesReady = false;
    this.active = false;
    this._pipelinesWarmed = false;
  }
}
