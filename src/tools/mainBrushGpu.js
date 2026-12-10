/**
 * Zero-Overlay, Zero-Readback WebGL2 GPU Main Brush Engine
 * Architecture:
 * - Sparse 256x256 GPU tile cache from reusable tile pool (orig RGBA8, stroke RGBA8).
 * - Pre-allocated 1024x1024 work FBOs (workOrig, workStrokeA, workStrokeB, workBatch, workOut).
 * - Supports custom tips (with CPU airbrush/sharpen mask cache independent of color!),
 *   per-stamp color/hue/value/size/angle jitter & velocity modulation, exact non-stacking
 *   coverage mode, additive stacking mode, 3D Impasto/Oiliness shadow+highlight relief passes,
 *   world-space 45-deg Texture Mode patterns, alphaLock, and atomic selection masking.
 * - Composites live directly onto chunk.gpuTextures[layer] via chunkBlitFbo; commits dirty
 *   tile sub-rects to Canvas2D on endStroke() with backupChunkLayer undo fidelity.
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
const FLOATS_PER_STAMP = 12; // [cx, cy, halfW, halfH, cosA, sinA, gain, pad, r, g, b, a]
const INITIAL_STAMP_CAP = 256;
const TIP_RES = 128;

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

const STAMP_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_unitPos;
layout(location = 1) in vec4 a_inst0; // [cx, cy, halfW, halfH]
layout(location = 2) in vec4 a_inst1; // [cosA, sinA, gain, halfSize]
layout(location = 3) in vec4 a_inst2; // [r, g, b, a]

uniform vec4 u_dstRect; // [workX, workY, WORK_SIZE, WORK_SIZE]
uniform int u_useUniformInst;
uniform vec4 u_inst0;
uniform vec4 u_inst1;
uniform vec4 u_inst2;

out vec2 v_uv;
out vec2 v_worldPos;
out float v_gain;
out float v_halfSize;
out vec4 v_color;

void main() {
  vec4 inst0 = (u_useUniformInst == 1) ? u_inst0 : a_inst0;
  vec4 inst1 = (u_useUniformInst == 1) ? u_inst1 : a_inst1;
  vec4 inst2 = (u_useUniformInst == 1) ? u_inst2 : a_inst2;

  v_uv = a_unitPos;
  v_gain = inst1.z;
  v_halfSize = inst1.w;
  v_color = inst2;

  vec2 local = (a_unitPos * 2.0 - 1.0) * inst0.zw;
  float cosA = inst1.x;
  float sinA = inst1.y;
  vec2 worldPos = inst0.xy + vec2(
    local.x * cosA - local.y * sinA,
    local.x * sinA + local.y * cosA
  );
  v_worldPos = worldPos;
  vec2 norm = (worldPos - u_dstRect.xy) / u_dstRect.zw;
  gl_Position = vec4(norm * 2.0 - 1.0, 0.0, 1.0);
}
`;

const STAMP_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec2 v_worldPos;
in float v_gain;
in float v_halfSize;
in vec4 v_color;

uniform sampler2D u_tip;
uniform sampler2D u_shadowTex;
uniform sampler2D u_highlightTex;
uniform int u_mode;        // 0 = rect chisel, 1 = tip texture, 2 = world texture pattern circle, 3 = relief shadow/highlight
uniform int u_hasSelMask;
uniform sampler2D u_selMask;
uniform vec4 u_selMaskRect;
uniform vec3 u_texParams;  // [shapeIdx (0=dot,1=square,2=line,3=triangle), density, gridSize]
uniform float u_reliefWeight;
uniform int u_reliefIsHighlight;

out vec4 outColor;

float evalTexturePattern(vec2 wp, int shape, float dens, float gs) {
  float ux = (wp.x + wp.y) * 0.70710678118;
  float uy = (-wp.x + wp.y) * 0.70710678118;
  vec2 cell = mod(vec2(ux, uy), gs);
  float halfGs = gs * 0.5;
  vec2 center = vec2(halfGs);

  if (shape == 0) {
    // dot
    if (dens <= 0.5) {
      float r = gs * sqrt(max(0.0, dens) / 3.14159265);
      return clamp(0.5 + r - length(cell - center), 0.0, 1.0);
    } else {
      float r = gs * sqrt(max(0.0, 1.0 - dens) / 3.14159265);
      return clamp(0.5 + length(cell - center) - r, 0.0, 1.0);
    }
  } else if (shape == 1) {
    // square
    if (dens <= 0.5) {
      float hs = gs * sqrt(max(0.0, dens)) * 0.5;
      vec2 d = abs(cell - center) - vec2(hs);
      return clamp(0.5 - max(d.x, d.y), 0.0, 1.0);
    } else {
      float hs = gs * sqrt(max(0.0, 1.0 - dens)) * 0.5;
      vec2 d = abs(cell - center) - vec2(hs);
      return clamp(0.5 + max(d.x, d.y), 0.0, 1.0);
    }
  } else if (shape == 2) {
    // line
    float ht = gs * dens * 0.5;
    return clamp(0.5 + ht - abs(cell.y - halfGs), 0.0, 1.0);
  } else {
    // triangle (inverted fill when dens > 0.5 matching engine._getTexturePattern)
    float factor = 0.57735;
    bool inv = dens > 0.5;
    float dEff = inv ? (1.0 - dens) : dens;
    float h = gs * sqrt(max(0.0, dEff) / factor);
    float b = h * 1.1547;
    float halfB = max(0.001, b * 0.5);
    float yTop = inv ? (halfGs + h * 0.333333) : (halfGs - h * 0.666667);
    float yBot = inv ? (halfGs - h * 0.666667) : (halfGs + h * 0.333333);
    float ySpan = max(0.001, abs(yBot - yTop));
    float ty = inv ? ((yTop - cell.y) / ySpan) : ((cell.y - yTop) / ySpan);
    float halfWidthAtY = ty * halfB;
    float distSide = abs(cell.x - halfGs) - halfWidthAtY;
    float distBot = inv ? (yBot - cell.y) : (cell.y - yBot);
    float distTop = inv ? (cell.y - yTop) : (yTop - cell.y);
    float sd = max(max(distSide * 0.866025, distBot), distTop);
    float cov = clamp(0.5 - sd, 0.0, 1.0);
    return inv ? (1.0 - cov) : cov;
  }
}

void main() {
  float selA = 1.0;
  if (u_hasSelMask == 1) {
    vec2 mUv = (v_worldPos - u_selMaskRect.xy) / u_selMaskRect.zw;
    if (mUv.x < 0.0 || mUv.y < 0.0 || mUv.x > 1.0 || mUv.y > 1.0) discard;
    selA = texture(u_selMask, mUv).a;
    if (selA <= 0.002) discard;
  }

  if (u_mode == 3) {
    float rA = (u_reliefIsHighlight == 1)
      ? texture(u_highlightTex, v_uv).a
      : texture(u_shadowTex, v_uv).a;
    float a = clamp(rA * v_gain * u_reliefWeight * selA, 0.0, 1.0);
    if (a <= 0.001) discard;
    if (u_reliefIsHighlight == 1) {
      outColor = vec4(a, a, a, a);
    } else {
      outColor = vec4(0.0, 0.0, 0.0, a);
    }
    return;
  }

  float maskA = 1.0;
  if (u_mode == 1) {
    maskA = texture(u_tip, v_uv).a;
  } else if (u_mode == 2) {
    float rPx = length((v_uv * 2.0 - 1.0) * v_halfSize);
    float edge = 0.5 + (v_halfSize - rPx);
    if (edge <= 0.0) discard;
    float circA = min(1.0, edge);
    float patA = evalTexturePattern(v_worldPos, int(u_texParams.x + 0.5), u_texParams.y, max(2.0, u_texParams.z));
    maskA = circA * patA;
  }

  float a = clamp(maskA * v_gain * selA, 0.0, 1.0);
  if (a <= 0.001) discard;
  outColor = vec4(v_color.rgb * a, a);
}
`;

// Exact non-stacking merge matching stroke.js CPU loop (without coin stacking)
const NONSTACK_MERGE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_prevStroke;
uniform sampler2D u_batch;
uniform float u_strokeGain;

out vec4 outColor;

void main() {
  vec4 dst = texture(u_prevStroke, v_uv);
  vec4 src = texture(u_batch, v_uv);
  float sa = src.a;
  if (sa <= 0.001) {
    outColor = dst;
    return;
  }
  float targetA = clamp(sa * u_strokeGain, 0.0, 1.0);
  if (targetA <= 0.001) {
    outColor = dst;
    return;
  }
  float oldA = dst.a;
  if (targetA > oldA) {
    vec3 srcRgb = clamp(src.rgb / sa, 0.0, 1.0);
    if (oldA <= 0.001) {
      outColor = vec4(srcRgb * targetA, targetA);
    } else {
      vec3 oldRgb = clamp(dst.rgb / oldA, 0.0, 1.0);
      float w = (targetA - oldA) / targetA;
      vec3 mixedRgb = mix(oldRgb, srcRgb, w);
      outColor = vec4(mixedRgb * targetA, targetA);
    }
  } else {
    outColor = dst;
  }
}
`;

// Premultiplied live preview composite: stroke * brushOpacity over orig (respecting alphaLock)
const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_orig;
uniform sampler2D u_stroke;
uniform float u_brushOpacity;
uniform int u_alphaLock;

out vec4 outColor;

void main() {
  vec4 orig = texture(u_orig, v_uv);
  vec4 s = texture(u_stroke, v_uv) * clamp(u_brushOpacity, 0.0, 1.0);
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

// Scale stroke by brushOpacity and unpremultiply to straight RGBA8 for Canvas2D drawImage commit
const COMMIT_UNPREMULT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_stroke;
uniform float u_brushOpacity;

out vec4 outColor;

void main() {
  vec4 s = texture(u_stroke, v_uv) * clamp(u_brushOpacity, 0.0, 1.0);
  if (s.a <= 0.001) {
    outColor = vec4(0.0);
    return;
  }
  outColor = vec4(clamp(s.rgb / s.a, 0.0, 1.0), s.a);
}
`;

const _parsedColorCache = new Map();
function parseColorNormalized(colorStr) {
  if (!colorStr || typeof colorStr !== 'string') return [0, 0, 0];
  let cached = _parsedColorCache.get(colorStr);
  if (cached) return cached;

  const s = colorStr.trim();
  let r = 0, g = 0, b = 0;
  if (s[0] === '#') {
    if (s.length === 4) {
      r = (parseInt(s[1] + s[1], 16) || 0) / 255;
      g = (parseInt(s[2] + s[2], 16) || 0) / 255;
      b = (parseInt(s[3] + s[3], 16) || 0) / 255;
    } else if (s.length >= 7) {
      r = (parseInt(s.slice(1, 3), 16) || 0) / 255;
      g = (parseInt(s.slice(3, 5), 16) || 0) / 255;
      b = (parseInt(s.slice(5, 7), 16) || 0) / 255;
    }
  } else if (s.startsWith('rgb')) {
    const parts = s.match(/[\d.]+/g);
    if (parts && parts.length >= 3) {
      r = Math.max(0, Math.min(1, parseFloat(parts[0]) / 255));
      g = Math.max(0, Math.min(1, parseFloat(parts[1]) / 255));
      b = Math.max(0, Math.min(1, parseFloat(parts[2]) / 255));
    }
  }
  if (_parsedColorCache.size > 512) _parsedColorCache.clear();
  cached = [r, g, b];
  _parsedColorCache.set(colorStr, cached);
  return cached;
}

export class GpuMainBrushSolver {
  constructor(gpuRenderer, opts = {}) {
    this.gpuRenderer = gpuRenderer;
    this.gl = gpuRenderer.gl;
    this.ready = false;
    this._resourcesReady = false;
    this._pipelinesWarmed = false;
    this._pendingProgs = new Map();

    this.active = false;
    this.lastBrushOpacity = 1.0;
    this._uploadedTipKey = null;
    this._uploadedReliefKey = null;
    this._uploadedTipCanvas = null;
    this._uploadedShadowCanvas = null;
    this._uploadedHighlightCanvas = null;

    this.activeTiles = new Map();
    this.tilePool = [];
    this.touchedChunks = new Map();

    this.curStrokeIdx = 0;

    this.instanceCap = INITIAL_STAMP_CAP;
    this.instanceData = new Float32Array(this.instanceCap * FLOATS_PER_STAMP);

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
        label: 'MainBrush:rectMap',
        uniforms: ['u_srcRect', 'u_dstRect', 'u_uvSubRect', 'u_tex']
      },
      {
        prop: 'progStamp',
        locsProp: 'stampLocs',
        vs: STAMP_VS,
        fs: STAMP_FS,
        label: 'MainBrush:stamp',
        uniforms: [
          'u_dstRect', 'u_useUniformInst', 'u_inst0', 'u_inst1', 'u_inst2',
          'u_tip', 'u_shadowTex', 'u_highlightTex', 'u_mode',
          'u_hasSelMask', 'u_selMask', 'u_selMaskRect',
          'u_texParams', 'u_reliefWeight', 'u_reliefIsHighlight'
        ]
      },
      {
        prop: 'progNonStackMerge',
        locsProp: 'mergeLocs',
        vs: QUAD_UNIT_VS,
        fs: NONSTACK_MERGE_FS,
        label: 'MainBrush:nonStackMerge',
        uniforms: ['u_prevStroke', 'u_batch', 'u_strokeGain']
      },
      {
        prop: 'progComposite',
        locsProp: 'compLocs',
        vs: QUAD_UNIT_VS,
        fs: COMPOSITE_FS,
        label: 'MainBrush:composite',
        uniforms: ['u_orig', 'u_stroke', 'u_brushOpacity', 'u_alphaLock']
      },
      {
        prop: 'progCommitUnpremult',
        locsProp: 'commitLocs',
        vs: QUAD_UNIT_VS,
        fs: COMMIT_UNPREMULT_FS,
        label: 'MainBrush:commitUnpremult',
        uniforms: ['u_stroke', 'u_brushOpacity']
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

  _makeEmptyMaskTex() {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      2,
      2,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255])
    );
    return tex;
  }

  _initResources() {
    if (this._resourcesReady) return true;
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return false;

    this.workOrig = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true);
    this.workStrokeA = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false);
    this.workStrokeB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false);
    this.workBatch = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false);
    this.workOut = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true);
    this.tileCommitStraight = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false);
    this.chunkBlitFbo = gl.createFramebuffer();

    if (
      !this.workOrig ||
      !this.workStrokeA ||
      !this.workStrokeB ||
      !this.workBatch ||
      !this.workOut ||
      !this.tileCommitStraight ||
      !this.chunkBlitFbo
    ) {
      this.dispose();
      return false;
    }

    // Instanced VAO for batched stamp quads
    this.stampVao = gl.createVertexArray();
    gl.bindVertexArray(this.stampVao);

    this.stampQuadVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.stampQuadVbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1]),
      gl.STATIC_DRAW
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);

    this.stampInstVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.instanceData.byteLength, gl.DYNAMIC_DRAW);

    const stride = FLOATS_PER_STAMP * 4;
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

    this.tipTex = this._makeEmptyMaskTex();
    this.shadowTex = this._makeEmptyMaskTex();
    this.highlightTex = this._makeEmptyMaskTex();

    // Pre-warm 4 pooled 256x256 tiles so first stroke has zero FBO creation hitch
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

  _srcStroke() { return this.curStrokeIdx === 0 ? this.workStrokeA : this.workStrokeB; }
  _dstStroke() { return this.curStrokeIdx === 0 ? this.workStrokeB : this.workStrokeA; }
  _swapStroke() { this.curStrokeIdx = 1 - this.curStrokeIdx; }

  _ensureInstanceCapacity(count) {
    if (count <= this.instanceCap) return;
    let nextCap = this.instanceCap;
    while (nextCap < count) nextCap *= 2;
    this.instanceCap = nextCap;
    this.instanceData = new Float32Array(nextCap * FLOATS_PER_STAMP);
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.instanceData.byteLength, gl.DYNAMIC_DRAW);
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

  _preparePrewarmState(gl, tipCanvas, tipKey) {
    if (!this._commitCanvas) {
      this._commitCanvas = document.createElement('canvas');
      this._commitCanvas.width = TILE_SIZE;
      this._commitCanvas.height = TILE_SIZE;
      this._commitCtx = this._commitCanvas.getContext('2d');
      this._readBuf = new Uint8Array(TILE_SIZE * TILE_SIZE * 4);
    }
    if (tipCanvas && tipKey !== null) {
      this.uploadTipCanvas(tipCanvas, tipKey);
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
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStrokeA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStrokeB.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workBatch.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  _runPrewarmDraws(gl, stepIdx) {
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, 4, 4);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

    if (stepIdx === 0) {
      // 1. progRectMap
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
      // 2. progStamp
      this.instanceData[0] = 2;
      this.instanceData[1] = 2;
      this.instanceData[2] = 4;
      this.instanceData[3] = 4;
      this.instanceData[4] = 1;
      this.instanceData[5] = 0;
      this.instanceData[6] = 1;
      this.instanceData[7] = 4;
      this.instanceData[8] = 1;
      this.instanceData[9] = 0;
      this.instanceData[10] = 0;
      this.instanceData[11] = 1;

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workBatch.fbo);
      gl.useProgram(this.progStamp);
      gl.uniform4f(this.stampLocs.u_dstRect, 0, 0, WORK_SIZE, WORK_SIZE);
      gl.uniform1i(this.stampLocs.u_useUniformInst, 0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.stampLocs.u_tip, 0);
      gl.uniform1i(this.stampLocs.u_mode, 1);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.stampLocs.u_selMask, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
      gl.uniform1i(this.stampLocs.u_shadowTex, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.highlightTex);
      gl.uniform1i(this.stampLocs.u_highlightTex, 3);
      gl.uniform1i(this.stampLocs.u_hasSelMask, 0);
      gl.uniform4f(this.stampLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.uniform3f(this.stampLocs.u_texParams, 0, 0.5, 8);
      gl.uniform1f(this.stampLocs.u_reliefWeight, 1.0);
      gl.uniform1i(this.stampLocs.u_reliefIsHighlight, 0);
      gl.activeTexture(gl.TEXTURE0);

      gl.bindVertexArray(this.stampVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.instanceData.subarray(0, FLOATS_PER_STAMP));
      gl.bindBuffer(gl.ARRAY_BUFFER, null);

      gl.enable(gl.BLEND);
      gl.blendEquation(gl.FUNC_ADD);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, 1);
      gl.disable(gl.BLEND);
    } else if (stepIdx === 2) {
      // 3. progNonStackMerge
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStrokeA.fbo);
      gl.useProgram(this.progNonStackMerge);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workStrokeB.tex);
      gl.uniform1i(this.mergeLocs.u_prevStroke, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workBatch.tex);
      gl.uniform1i(this.mergeLocs.u_batch, 1);
      gl.uniform1f(this.mergeLocs.u_strokeGain, 0.5);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 3) {
      // 4. progComposite
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOut.fbo);
      gl.useProgram(this.progComposite);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.compLocs.u_orig, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workStrokeA.tex);
      gl.uniform1i(this.compLocs.u_stroke, 1);
      gl.uniform1f(this.compLocs.u_brushOpacity, 1.0);
      gl.uniform1i(this.compLocs.u_alphaLock, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 4) {
      // 5. progCommitUnpremult
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.tileCommitStraight.fbo);
      gl.useProgram(this.progCommitUnpremult);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workStrokeA.tex);
      gl.uniform1i(this.commitLocs.u_stroke, 0);
      gl.uniform1f(this.commitLocs.u_brushOpacity, 1.0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
  }

  prewarmPipelines(tipCanvas = null, tipKey = null) {
    const gl = this.gl;
    if (!this.ready && !this.ensureReadySync()) return;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao) return;

    this._preparePrewarmState(gl, tipCanvas, tipKey);
    if (this._pipelinesWarmed) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.activeTexture(gl.TEXTURE0);
      return;
    }

    this._runPrewarmClear(gl);
    for (let s = 0; s < 5; s++) {
      this._runPrewarmDraws(gl, s);
    }
    this._restoreDefaultGlState();
    this._pipelinesWarmed = true;
  }

  async prewarmPipelinesAsync(tipCanvas = null, tipKey = null, opts = {}) {
    const gl = this.gl;
    if (!this.ready && !(await this.ensureReadyAsync(opts))) return false;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao || opts.shouldAbort?.()) return false;

    this._preparePrewarmState(gl, tipCanvas, tipKey);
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
      this._runPrewarmDraws(gl, s);
      this._restoreDefaultGlState();
      opts.onPipelineProgress?.(s + 1, 5);
    }
    this._pipelinesWarmed = true;
    return true;
  }

  _allocTileGpu() {
    const orig = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false);
    const stroke = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false);
    if (!orig || !stroke) {
      const gl = this.gl;
      if (orig) { gl.deleteFramebuffer(orig.fbo); gl.deleteTexture(orig.tex); }
      if (stroke) { gl.deleteFramebuffer(stroke.fbo); gl.deleteTexture(stroke.tex); }
      return null;
    }
    return {
      orig,
      stroke,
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
    if (t.orig) {
      if (t.orig.fbo) gl.deleteFramebuffer(t.orig.fbo);
      if (t.orig.tex) gl.deleteTexture(t.orig.tex);
    }
    if (t.stroke) {
      if (t.stroke.fbo) gl.deleteFramebuffer(t.stroke.fbo);
      if (t.stroke.tex) gl.deleteTexture(t.stroke.tex);
    }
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

  uploadTipCanvas(tipCanvasOrImg, tipKey) {
    if (!this.ready || !this.tipTex || !tipCanvasOrImg) return;
    if (
      tipKey !== null &&
      tipKey !== undefined &&
      this._uploadedTipKey === tipKey &&
      this._uploadedTipCanvas === tipCanvasOrImg
    ) return;
    const w = tipCanvasOrImg.width || tipCanvasOrImg.naturalWidth || 0;
    const h = tipCanvasOrImg.height || tipCanvasOrImg.naturalHeight || 0;
    if (w <= 0 || h <= 0) return;

    this._uploadedTipKey = tipKey;
    this._uploadedTipCanvas = tipCanvasOrImg;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tipCanvasOrImg);
  }

  uploadReliefCanvases(shadowCanvas, highlightCanvas, reliefKey) {
    if (!this.ready || !this.shadowTex || !this.highlightTex || !shadowCanvas || !highlightCanvas) return false;
    if (
      reliefKey &&
      this._uploadedReliefKey === reliefKey &&
      this._uploadedShadowCanvas === shadowCanvas &&
      this._uploadedHighlightCanvas === highlightCanvas
    ) return true;
    if ((shadowCanvas.width || 0) <= 0 || (highlightCanvas.width || 0) <= 0) return false;

    this._uploadedReliefKey = reliefKey;
    this._uploadedShadowCanvas = shadowCanvas;
    this._uploadedHighlightCanvas = highlightCanvas;
    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);

    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, shadowCanvas);

    gl.bindTexture(gl.TEXTURE_2D, this.highlightTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, highlightCanvas);
    return true;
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

    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.stroke.fbo);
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

    this.curStrokeIdx = 0;
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, boxW, boxH);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

    gl.clearColor(0, 0, 0, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrig.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStrokeA.fbo);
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

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStrokeA.fbo);
      gl.bindTexture(gl.TEXTURE_2D, t.stroke.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    gl.disable(gl.SCISSOR_TEST);
    return tiles;
  }

  _storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH) {
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);

    const srcStrokeTex = this._srcStroke().tex;

    // 1. Write updated stroke accumulation back into sparse tiles
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_srcRect, workX, workY, WORK_SIZE, WORK_SIZE);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.uniform1i(this.rectLocs.u_tex, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcStrokeTex);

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
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.stroke.fbo);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    // 2. Blit composited workOut straight onto chunk.gpuTextures[layer] on GPU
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

  _runBatch(engine, stamps, minX, minY, maxX, maxY, flow, brushOpacity, mode, texUniforms, reliefOpts) {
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

    const count = stamps.length;
    this._ensureInstanceCapacity(count);

    const hasRelief = !!(reliefOpts && reliefOpts.enabled);
    let minGain = 1.0;
    for (let i = 0; i < count; i++) {
      const g = Math.max(0.0, Math.min(1.0, (stamps[i].opacity !== undefined ? stamps[i].opacity : 1.0) * flow));
      if (g < minGain) minGain = g;
    }
    const useNonStackingMask = (mode !== 2 && !hasRelief && minGain < 0.995);

    const data = this.instanceData;
    const aspectY = (mode === 0) ? 0.25 : 0.5;
    for (let i = 0; i < count; i++) {
      const s = stamps[i];
      const base = i * FLOATS_PER_STAMP;
      const curSize = Math.max(1.0, s.size);
      const halfW = curSize * 0.5;
      const halfH = curSize * aspectY;
      const angle = (mode === 2) ? 0.0 : (s.angle || 0.0);
      const stampGain = useNonStackingMask
        ? 1.0
        : Math.max(0.0, Math.min(1.0, (s.opacity !== undefined ? s.opacity : 1.0) * flow));
      const rgb = parseColorNormalized(s.color || engine.brush?.color || '#000000');

      data[base] = s.x;
      data[base + 1] = s.y;
      data[base + 2] = halfW;
      data[base + 3] = halfH;
      data[base + 4] = angle === 0.0 ? 1.0 : Math.cos(angle);
      data[base + 5] = angle === 0.0 ? 0.0 : Math.sin(angle);
      data[base + 6] = stampGain;
      data[base + 7] = halfW;
      data[base + 8] = rgb[0];
      data[base + 9] = rgb[1];
      data[base + 10] = rgb[2];
      data[base + 11] = 1.0;
    }

    const gl = this.gl;
    const layerSet = engine.layerSettings ? engine.layerSettings[engine.activeLayer] : null;
    const alphaLock = (layerSet && layerSet.alphaLock) ? 1 : 0;
    const stride = FLOATS_PER_STAMP * 4;
    let dirtyOffsets = false;

    try {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, boxW, boxH);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

      // Prepare stamp shader uniforms & keep all sampler units bound across the batch
      gl.useProgram(this.progStamp);
      gl.uniform4f(this.stampLocs.u_dstRect, workX, workY, WORK_SIZE, WORK_SIZE);
      gl.uniform1i(this.stampLocs.u_useUniformInst, 0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.stampLocs.u_tip, 0);
      gl.uniform1i(this.stampLocs.u_mode, mode);
      gl.uniform3f(this.stampLocs.u_texParams, texUniforms[0], texUniforms[1], texUniforms[2]);
      gl.uniform1f(this.stampLocs.u_reliefWeight, 1.0);
      gl.uniform1i(this.stampLocs.u_reliefIsHighlight, 0);

      gl.activeTexture(gl.TEXTURE1);
      if (selInfo.mode === 'mask' && selInfo.tex) {
        gl.bindTexture(gl.TEXTURE_2D, selInfo.tex);
        gl.uniform1i(this.stampLocs.u_selMask, 1);
        gl.uniform1i(this.stampLocs.u_hasSelMask, 1);
        gl.uniform4f(this.stampLocs.u_selMaskRect, selInfo.rect[0], selInfo.rect[1], selInfo.rect[2], selInfo.rect[3]);
      } else {
        gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
        gl.uniform1i(this.stampLocs.u_selMask, 1);
        gl.uniform1i(this.stampLocs.u_hasSelMask, 0);
        gl.uniform4f(this.stampLocs.u_selMaskRect, 0, 0, 1, 1);
      }

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
      gl.uniform1i(this.stampLocs.u_shadowTex, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.highlightTex);
      gl.uniform1i(this.stampLocs.u_highlightTex, 3);
      gl.activeTexture(gl.TEXTURE0);

      gl.bindVertexArray(this.stampVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, data.subarray(0, count * FLOATS_PER_STAMP));

      if (useNonStackingMask) {
        // Split smoothly along opacity transitions (<= 0.012 step) so varying pen pressure never snaps per-batch
        let runStart = 0;
        while (runStart < count) {
          const g0 = Math.max(0.0, Math.min(1.0, (stamps[runStart].opacity !== undefined ? stamps[runStart].opacity : 1.0) * flow));
          let gMin = g0;
          let gMax = g0;
          let runEnd = runStart + 1;
          while (runEnd < count) {
            const g = Math.max(0.0, Math.min(1.0, (stamps[runEnd].opacity !== undefined ? stamps[runEnd].opacity : 1.0) * flow));
            const nextMin = g < gMin ? g : gMin;
            const nextMax = g > gMax ? g : gMax;
            if ((nextMax - nextMin) > 0.012) break;
            gMin = nextMin;
            gMax = nextMax;
            runEnd++;
          }
          const subCount = runEnd - runStart;
          const runGain = (gMin + gMax) * 0.5;

          gl.bindVertexArray(this.stampVao);
          gl.useProgram(this.progStamp);
          if (runStart > 0) {
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, (selInfo.mode === 'mask' && selInfo.tex) ? selInfo.tex : this.tipTex);
            gl.activeTexture(gl.TEXTURE0);
          }
          if (runStart > 0 || dirtyOffsets) {
            const byteOff = runStart * stride;
            gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
            gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, byteOff);
            gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, byteOff + 16);
            gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, byteOff + 32);
            dirtyOffsets = true;
          }

          gl.disable(gl.BLEND);
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.workBatch.fbo);
          gl.clearColor(0, 0, 0, 0);
          gl.clear(gl.COLOR_BUFFER_BIT);

          gl.enable(gl.BLEND);
          gl.blendEquation(gl.FUNC_ADD);
          gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, subCount);
          gl.disable(gl.BLEND);

          gl.bindVertexArray(this.gpuRenderer.vao);
          gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstStroke().fbo);
          gl.useProgram(this.progNonStackMerge);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, this._srcStroke().tex);
          gl.uniform1i(this.mergeLocs.u_prevStroke, 0);
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, this.workBatch.tex);
          gl.uniform1i(this.mergeLocs.u_batch, 1);
          gl.uniform1f(this.mergeLocs.u_strokeGain, runGain);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
          this._swapStroke();

          runStart = runEnd;
        }
      } else if (hasRelief) {
        // Interleave Color -> Shadow -> Highlight PER STAMP so subsequent opaque paint masks prior relief interiors
        const shadowW = reliefOpts.shadowWeight || 0;
        const highlightW = reliefOpts.highlightWeight || 0;
        const doShadow = shadowW > 0.005;
        const doHighlight = highlightW > 0.005;

        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._srcStroke().fbo);
        gl.enable(gl.BLEND);
        gl.blendEquation(gl.FUNC_ADD);
        gl.uniform1i(this.stampLocs.u_useUniformInst, 1);

        for (let i = 0; i < count; i++) {
          const base = i * FLOATS_PER_STAMP;
          gl.uniform4f(this.stampLocs.u_inst0, data[base], data[base + 1], data[base + 2], data[base + 3]);
          gl.uniform4f(this.stampLocs.u_inst1, data[base + 4], data[base + 5], data[base + 6], data[base + 7]);
          gl.uniform4f(this.stampLocs.u_inst2, data[base + 8], data[base + 9], data[base + 10], data[base + 11]);

          gl.uniform1i(this.stampLocs.u_mode, mode);
          gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
          gl.drawArrays(gl.TRIANGLES, 0, 6);

          if (doShadow) {
            gl.uniform1i(this.stampLocs.u_mode, 3);
            gl.uniform1f(this.stampLocs.u_reliefWeight, shadowW);
            gl.uniform1i(this.stampLocs.u_reliefIsHighlight, 0);
            gl.blendFuncSeparate(gl.ZERO, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
            gl.drawArrays(gl.TRIANGLES, 0, 6);
          }
          if (doHighlight) {
            gl.uniform1i(this.stampLocs.u_mode, 3);
            gl.uniform1f(this.stampLocs.u_reliefWeight, highlightW);
            gl.uniform1i(this.stampLocs.u_reliefIsHighlight, 1);
            gl.blendFuncSeparate(gl.ONE_MINUS_DST_COLOR, gl.ONE, gl.ZERO, gl.ONE);
            gl.drawArrays(gl.TRIANGLES, 0, 6);
          }
        }
        gl.uniform1i(this.stampLocs.u_useUniformInst, 0);
        gl.disable(gl.BLEND);
      } else {
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        // Additive source-over into active stroke buffer (all opaque / texture mode stamps)
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._srcStroke().fbo);
        gl.enable(gl.BLEND);
        gl.blendEquation(gl.FUNC_ADD);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
        gl.disable(gl.BLEND);
      }
    } finally {
      if (dirtyOffsets) {
        gl.bindVertexArray(this.stampVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
        gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 0);
        gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, 16);
        gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, 32);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.blendEquation(gl.FUNC_ADD);
      gl.disable(gl.BLEND);
    }

    // Composite orig + stroke * brushOpacity -> workOut
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOut.fbo);
    gl.useProgram(this.progComposite);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
    gl.uniform1i(this.compLocs.u_orig, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._srcStroke().tex);
    gl.uniform1i(this.compLocs.u_stroke, 1);
    gl.uniform1f(this.compLocs.u_brushOpacity, brushOpacity);
    gl.uniform1i(this.compLocs.u_alphaLock, alphaLock);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // Persist stroke -> tiles & blit workOut -> chunk.gpuTextures[layer]
    this._storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH);
  }

  beginStroke() {
    if (!this.ready || !this.gl || this.gl.isContextLost()) return false;
    this._releaseAllTiles();
    this.touchedChunks.clear();
    this.lastBrushOpacity = 1.0;
    this.curStrokeIdx = 0;
    this.active = true;
    return true;
  }

  stepStamps(engine, stamps, flow, brushOpacity, tipCanvas = null, tipKey = null, reliefOpts = null) {
    if (!this.ready || !this.active || !this.gl || this.gl.isContextLost() || !stamps || stamps.length === 0) return;

    const selBounds = hasActivePaintMask(engine) ? getActivePaintMaskBounds(engine) : null;
    if (selBounds && selBounds.empty) return;

    this.lastBrushOpacity = Math.max(0.0, Math.min(1.0, brushOpacity));
    const texMode = !!engine.textureModeEnabled;
    const hasTip = !texMode && !!(tipCanvas && (tipCanvas.width || tipCanvas.naturalWidth || 0) > 0);
    if (hasTip) {
      this.uploadTipCanvas(tipCanvas, tipKey);
    }

    let useRelief = false;
    if (reliefOpts && reliefOpts.enabled && hasTip && reliefOpts.shadowCanvas && reliefOpts.highlightCanvas) {
      useRelief = this.uploadReliefCanvases(reliefOpts.shadowCanvas, reliefOpts.highlightCanvas, reliefOpts.key);
    }

    const mode = texMode ? 2 : (hasTip ? 1 : 0);
    let shapeIdx = 0;
    if (engine.texturePattern === 'square') shapeIdx = 1;
    else if (engine.texturePattern === 'line') shapeIdx = 2;
    else if (engine.texturePattern === 'triangle') shapeIdx = 3;
    const texUniforms = [
      shapeIdx,
      engine.textureDensity !== undefined ? engine.textureDensity : 0.5,
      engine.textureGridSize !== undefined ? engine.textureGridSize : 8
    ];

    const reliefCfg = useRelief
      ? {
          enabled: true,
          shadowWeight: reliefOpts.shadowWeight || 0,
          highlightWeight: reliefOpts.highlightWeight || 0
        }
      : { enabled: false, shadowWeight: 0, highlightWeight: 0 };

    const staticHalfW = engine.isStatic ? engine.staticWidth * 0.5 : 0;
    const staticHalfH = engine.isStatic ? engine.staticHeight * 0.5 : 0;

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const activeStamps = (selBounds || engine.isStatic) ? [] : stamps;
    for (let i = 0; i < stamps.length; i++) {
      const s = stamps[i];
      const sR = Math.max(1.0, s.size * 0.5);
      const boundR = Math.ceil(sR * (s.angle ? 1.45 : 1.02)) + 4;
      const sx0 = s.x - boundR;
      const sy0 = s.y - boundR;
      const sx1 = s.x + boundR;
      const sy1 = s.y + boundR;

      if (engine.isStatic) {
        if (sx1 < -staticHalfW || sx0 > staticHalfW || sy1 < -staticHalfH || sy0 > staticHalfH) {
          continue;
        }
      }
      if (selBounds) {
        if (sx1 <= selBounds.minX || sx0 >= selBounds.maxX || sy1 <= selBounds.minY || sy0 >= selBounds.maxY) {
          continue;
        }
      }
      if (selBounds || engine.isStatic) {
        activeStamps.push(s);
      }
      if (sx0 < minX) minX = sx0;
      if (sy0 < minY) minY = sy0;
      if (sx1 > maxX) maxX = sx1;
      if (sy1 > maxY) maxY = sy1;
    }

    if (activeStamps.length === 0 || minX >= maxX || minY >= maxY) return;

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
      this._runBatch(engine, activeStamps, minX, minY, maxX, maxY, flow, this.lastBrushOpacity, mode, texUniforms, reliefCfg);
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
          const sub = [];
          for (let i = 0; i < activeStamps.length; i++) {
            const s = activeStamps[i];
            const sR = Math.max(1.0, s.size * 0.5);
            const boundR = Math.ceil(sR * (s.angle ? 1.45 : 1.02)) + 4;
            if (s.x + boundR >= wx && s.x - boundR <= wx2 &&
                s.y + boundR >= wy && s.y - boundR <= wy2) {
              sub.push(s);
            }
          }
          if (sub.length > 0) {
            this._runBatch(engine, sub, wx, wy, wx2, wy2, flow, this.lastBrushOpacity, mode, texUniforms, reliefCfg);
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
          gl.bindTexture(gl.TEXTURE_2D, t.stroke.tex);
          gl.uniform1i(this.commitLocs.u_stroke, 0);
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
    this._uploadedTipKey = null;
    this._uploadedReliefKey = null;
    this._uploadedTipCanvas = null;
    this._uploadedShadowCanvas = null;
    this._uploadedHighlightCanvas = null;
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
      this.workStrokeA,
      this.workStrokeB,
      this.workBatch,
      this.workOut,
      this.tileCommitStraight
    ].forEach(delTexFbo);
    if (this.chunkBlitFbo) gl.deleteFramebuffer(this.chunkBlitFbo);
    if (this.stampInstVbo) gl.deleteBuffer(this.stampInstVbo);
    if (this.stampQuadVbo) gl.deleteBuffer(this.stampQuadVbo);
    if (this.stampVao) gl.deleteVertexArray(this.stampVao);
    if (this.tipTex) gl.deleteTexture(this.tipTex);
    if (this.shadowTex) gl.deleteTexture(this.shadowTex);
    if (this.highlightTex) gl.deleteTexture(this.highlightTex);
    [
      this.progRectMap,
      this.progStamp,
      this.progNonStackMerge,
      this.progComposite,
      this.progCommitUnpremult
    ].forEach((p) => {
      if (p) gl.deleteProgram(p);
    });
    this.progRectMap = null;
    this.progStamp = null;
    this.progNonStackMerge = null;
    this.progComposite = null;
    this.progCommitUnpremult = null;
    this._commitCanvas = null;
    this._commitCtx = null;
    this._readBuf = null;
    this.ready = false;
    this._resourcesReady = false;
    this.active = false;
    this._pipelinesWarmed = false;
    this._uploadedTipKey = null;
    this._uploadedReliefKey = null;
    this._uploadedTipCanvas = null;
    this._uploadedShadowCanvas = null;
    this._uploadedHighlightCanvas = null;
  }
}

// Color-independent CPU mask cache for Main Brush tip (avoids per-hue tip rebuilds!)
let _brushTipWorkCanvas = null;
let _brushTipWorkCtx = null;
let _brushTipSubCanvas = null;
let _brushTipSubCtx = null;
let _cachedBrushKey = null;
let _cachedBrushHasTip = false;
let _cachedBrushTipVersion = 0;

function getGpuMainBrushSolver(engine, opts = {}) {
  const gr = engine && engine.gpuRenderer;
  if (!gr || !gr.supported || gr._contextLost || !gr.gl || gr.gl.isContextLost()) return null;
  if (!gr.mainBrushSolver) {
    gr.mainBrushSolver = new GpuMainBrushSolver(gr, opts);
  } else if (!opts.deferCompile && !gr.mainBrushSolver.ready) {
    gr.mainBrushSolver.ensureReadySync();
  }
  if (opts.deferCompile) return gr.mainBrushSolver;
  return gr.mainBrushSolver.ready ? gr.mainBrushSolver : null;
}

function getEffectiveBrushTipMask(tip, airbrush = 0, sharpen = 0) {
  if (!tip || (tip.width || tip.naturalWidth || 0) <= 0) {
    return { canvas: null, key: 'none' };
  }

  const ab = Math.max(0, Math.min(1, airbrush || 0));
  const sh = Math.max(0, Math.min(1, sharpen || 0));
  const tipVer = tip._tipVersion || 0;

  if (ab <= 0.005 && sh <= 0.005) {
    return {
      canvas: tip,
      key: tip,
      version: `raw_${tipVer}`
    };
  }

  const abBucket = Math.round(ab * 100);
  const shBucket = Math.round(sh * 100);
  if (
    _brushTipWorkCanvas &&
    _cachedBrushHasTip &&
    _cachedBrushKey &&
    _cachedBrushKey.tip === tip &&
    _cachedBrushKey.tipVer === tipVer &&
    _cachedBrushKey.ab === abBucket &&
    _cachedBrushKey.sh === shBucket
  ) {
    return {
      canvas: _brushTipWorkCanvas,
      key: `fx_${_cachedBrushTipVersion}`
    };
  }

  if (!_brushTipWorkCanvas) {
    _brushTipWorkCanvas = document.createElement('canvas');
    _brushTipWorkCanvas.width = TIP_RES;
    _brushTipWorkCanvas.height = TIP_RES;
    _brushTipWorkCtx = _brushTipWorkCanvas.getContext('2d', { alpha: true });
  }

  const ctx = _brushTipWorkCtx;
  const blur = ab * TIP_RES * 0.45;
  const scale = 1.0 / (1.0 + ab * 1.5);
  const dSize = Math.max(1, Math.round(TIP_RES * scale));
  const pad = (TIP_RES - dSize) * 0.5;

  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const isSafari = /^((?!chrome|android).)*safari/i.test(navigator.userAgent);
  const supportsFilters = typeof ctx.filter !== 'undefined' && !isIOS && !isSafari;

  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, TIP_RES, TIP_RES);

  if (ab > 0.005 && blur > 0) {
    if (!_brushTipSubCanvas) {
      _brushTipSubCanvas = document.createElement('canvas');
      _brushTipSubCtx = _brushTipSubCanvas.getContext('2d', { alpha: true });
    }
    if (_brushTipSubCanvas.width !== dSize || _brushTipSubCanvas.height !== dSize) {
      _brushTipSubCanvas.width = dSize;
      _brushTipSubCanvas.height = dSize;
    }
    const sCtx = _brushTipSubCtx;
    sCtx.save();
    sCtx.setTransform(1, 0, 0, 1, 0, 0);
    sCtx.clearRect(0, 0, dSize, dSize);
    sCtx.drawImage(tip, 0, 0, dSize, dSize);
    sCtx.globalCompositeOperation = 'source-in';
    sCtx.fillStyle = '#ffffff';
    sCtx.fillRect(0, 0, dSize, dSize);
    sCtx.restore();

    if (supportsFilters) {
      ctx.filter = `blur(${blur.toFixed(2)}px)`;
      ctx.drawImage(_brushTipSubCanvas, pad, pad);
    } else {
      ctx.shadowBlur = blur;
      ctx.shadowColor = '#ffffff';
      ctx.shadowOffsetX = TIP_RES;
      ctx.shadowOffsetY = 0;
      ctx.drawImage(_brushTipSubCanvas, pad - TIP_RES, pad);
    }
    ctx.filter = 'none';
    ctx.shadowBlur = 0;
    ctx.shadowColor = 'transparent';
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = 0;
    ctx.globalCompositeOperation = 'source-in';
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, TIP_RES, TIP_RES);
  } else {
    if (sh > 0.005 && supportsFilters) {
      ctx.filter = `contrast(${100 + sh * 900}%)`;
    }
    ctx.drawImage(tip, pad, pad, dSize, dSize);
    ctx.filter = 'none';
    ctx.globalCompositeOperation = 'source-in';
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, TIP_RES, TIP_RES);
  }
  ctx.restore();

  _cachedBrushKey = { tip, tipVer, ab: abBucket, sh: shBucket };
  _cachedBrushHasTip = true;
  _cachedBrushTipVersion++;
  return {
    canvas: _brushTipWorkCanvas,
    key: `fx_${_cachedBrushTipVersion}`
  };
}

function resolveBrushTipUploadKey(eff) {
  if (!eff || !eff.canvas) return null;
  if (typeof eff.key === 'string') return eff.key;
  if (!eff.canvas._mainBrushGpuId) {
    eff.canvas._mainBrushGpuId = ++_cachedBrushTipVersion;
  }
  return `raw_${eff.canvas._mainBrushGpuId}_${eff.canvas._tipVersion || 0}`;
}

function buildReliefOpts(engine, _dist) {
  const b = engine.brush || {};
  const oil = b.oiliness || 0;
  const height = b.paintHeight || 0;
  if (!b.tip || engine.textureModeEnabled || (oil <= 0.005 && height <= 0.005)) {
    return null;
  }
  const cacheSize = engine._getCacheSize(Math.max(1, Math.round(b.size || 20)));
  const airbrush = b.airbrush || 0;
  const reliefBlur = Math.max(0.2, (height * 0.1 + oil * 0.02)) * 4 * (1 - airbrush * 0.4);
  const reliefCache = typeof engine._ensureReliefCache === 'function'
    ? engine._ensureReliefCache(cacheSize, reliefBlur)
    : engine._reliefCache;
  if (!reliefCache) return null;

  if (!b.tip._mainBrushGpuId) {
    b.tip._mainBrushGpuId = ++_cachedBrushTipVersion;
  }

  const shadowWeight = height > 0.005 ? (height * 0.22) : 0;
  const baseHighlight = height * 0.15;
  const oilOpacity = oil * 0.35;
  let highlightWeight = 0;
  if (baseHighlight > 0.005) {
    highlightWeight = Math.min(1.0, baseHighlight);
  }
  if (oilOpacity > 0.005) {
    const oilW = Math.min(0.95, oilOpacity * 1.25);
    highlightWeight = 1.0 - (1.0 - highlightWeight) * (1.0 - oilW);
  }

  return {
    enabled: shadowWeight > 0.005 || highlightWeight > 0.005,
    shadowCanvas: reliefCache.shadow,
    highlightCanvas: reliefCache.highlight,
    key: `${reliefCache.id || 0}_${b.tip._mainBrushGpuId}_${b.tip._tipVersion || 0}_${reliefCache.key}`,
    shadowWeight,
    highlightWeight
  };
}

export function warmMainBrushSolver(engine) {
  if (!engine) return null;
  const solver = getGpuMainBrushSolver(engine);
  if (!solver) return null;
  const b = engine.brush || {};
  const eff = getEffectiveBrushTipMask(b.tip, b.airbrush || 0, b.brushSharpen || 0);
  const tipKey = eff.canvas ? resolveBrushTipUploadKey(eff) : null;
  solver.prewarmPipelines(eff.canvas, tipKey);
  const reliefOpts = buildReliefOpts(engine, 0);
  if (reliefOpts && reliefOpts.enabled && reliefOpts.shadowCanvas && reliefOpts.highlightCanvas) {
    solver.uploadReliefCanvases(reliefOpts.shadowCanvas, reliefOpts.highlightCanvas, reliefOpts.key);
  }
  return solver;
}

export async function warmMainBrushSolverAsync(engine, opts = {}) {
  if (!engine) return null;
  const solver = getGpuMainBrushSolver(engine, { deferCompile: true });
  if (!solver) return null;
  const ready = await solver.ensureReadyAsync(opts);
  if (!ready || opts.shouldAbort?.()) return null;
  const b = engine.brush || {};
  const eff = getEffectiveBrushTipMask(b.tip, b.airbrush || 0, b.brushSharpen || 0);
  const tipKey = eff.canvas ? resolveBrushTipUploadKey(eff) : null;
  await solver.prewarmPipelinesAsync(eff.canvas, tipKey, opts);
  if (opts.shouldAbort?.()) return solver;
  const reliefOpts = buildReliefOpts(engine, 0);
  if (reliefOpts && reliefOpts.enabled && reliefOpts.shadowCanvas && reliefOpts.highlightCanvas) {
    solver.uploadReliefCanvases(reliefOpts.shadowCanvas, reliefOpts.highlightCanvas, reliefOpts.key);
  }
  return solver;
}

export function startMainBrushStroke(engine) {
  if (!engine) return false;
  engine.useGpuMainBrush = false;
  engine._mainBrushBatchDepth = 0;
  engine._mainBrushPendingStamps = null;
  engine._mainBrushPendingFlow = 1.0;
  engine._mainBrushPendingDist = 0;

  if (engine.activeLayer === 0) return false;

  const solver = getGpuMainBrushSolver(engine);
  if (solver && solver.beginStroke()) {
    engine.useGpuMainBrush = true;
    return true;
  }
  return false;
}

export function beginMainBrushBatch(engine) {
  if (!engine || !engine.useGpuMainBrush) return;
  const prevDepth = engine._mainBrushBatchDepth || 0;
  engine._mainBrushBatchDepth = prevDepth + 1;
  if (!engine._mainBrushPendingStamps) {
    engine._mainBrushPendingStamps = [];
    engine._mainBrushPendingDist = 0;
  } else if (prevDepth === 0) {
    engine._mainBrushPendingStamps.length = 0;
    engine._mainBrushPendingDist = 0;
  }
}

export function flushMainBrushBatch(engine) {
  if (!engine || !engine.useGpuMainBrush) return;
  if ((engine._mainBrushBatchDepth || 0) > 0) {
    engine._mainBrushBatchDepth--;
  }
  if (engine._mainBrushBatchDepth > 0) return;

  const pending = engine._mainBrushPendingStamps;
  if (!pending || pending.length === 0) return;

  const solver = getGpuMainBrushSolver(engine);
  if (solver && solver.active) {
    const b = engine.brush || {};
    const brushOpac = b.opacity !== undefined ? b.opacity : 1.0;
    const eff = getEffectiveBrushTipMask(b.tip, b.airbrush || 0, b.brushSharpen || 0);
    const tipKey = eff.canvas ? resolveBrushTipUploadKey(eff) : null;
    const reliefOpts = buildReliefOpts(engine, engine._mainBrushPendingDist || 0);
    solver.stepStamps(engine, pending, engine._mainBrushPendingFlow, brushOpac, eff.canvas, tipKey, reliefOpts);
  }
  pending.length = 0;
  engine._mainBrushPendingDist = 0;
}

export function paintMainBrushOnChunks(engine, stamps, flow, dist = 0) {
  if (!engine || !stamps || stamps.length === 0) return false;
  if (engine.activeLayer === 0) return true;

  if (!engine.useGpuMainBrush) return false;
  const solver = getGpuMainBrushSolver(engine);
  if (!solver || !solver.active) {
    engine.useGpuMainBrush = false;
    return false;
  }

  if ((engine._mainBrushBatchDepth || 0) > 0 && engine._mainBrushPendingStamps) {
    engine._mainBrushPendingFlow = flow;
    engine._mainBrushPendingDist = Math.max(engine._mainBrushPendingDist || 0, dist);
    const pending = engine._mainBrushPendingStamps;
    for (let i = 0; i < stamps.length; i++) {
      pending.push(stamps[i]);
    }
    return true;
  }

  const b = engine.brush || {};
  const brushOpac = b.opacity !== undefined ? b.opacity : 1.0;
  const eff = getEffectiveBrushTipMask(b.tip, b.airbrush || 0, b.brushSharpen || 0);
  const tipKey = eff.canvas ? resolveBrushTipUploadKey(eff) : null;
  const reliefOpts = buildReliefOpts(engine, dist);
  solver.stepStamps(engine, stamps, flow, brushOpac, eff.canvas, tipKey, reliefOpts);
  return true;
}

export function endMainBrushStroke(engine) {
  if (!engine) return false;
  if ((engine._mainBrushBatchDepth || 0) > 0) {
    engine._mainBrushBatchDepth = 0;
    flushMainBrushBatch(engine);
  }
  if (engine._mainBrushPendingStamps) {
    engine._mainBrushPendingStamps.length = 0;
    engine._mainBrushPendingStamps = null;
  }
  if (engine.useGpuMainBrush) {
    const solver = engine.gpuRenderer && engine.gpuRenderer.mainBrushSolver;
    if (solver) {
      solver.endStroke(engine);
    }
    engine.useGpuMainBrush = false;
    return true;
  }
  return false;
}

export function cancelMainBrushStroke(engine) {
  if (!engine) return;
  engine._mainBrushBatchDepth = 0;
  if (engine._mainBrushPendingStamps) {
    engine._mainBrushPendingStamps.length = 0;
    engine._mainBrushPendingStamps = null;
  }
  if (engine.useGpuMainBrush) {
    const solver = engine.gpuRenderer && engine.gpuRenderer.mainBrushSolver;
    if (solver && typeof solver.cancel === 'function') {
      solver.cancel(engine);
    }
    engine.useGpuMainBrush = false;
  }
}

export function flushMainBrushCaches(engine = null) {
  cancelMainBrushStroke(engine);
  _cachedBrushKey = null;
  _cachedBrushHasTip = false;
  if (_brushTipWorkCanvas) {
    _brushTipWorkCanvas.width = 0;
    _brushTipWorkCanvas.height = 0;
    _brushTipWorkCanvas = null;
    _brushTipWorkCtx = null;
  }
  if (_brushTipSubCanvas) {
    _brushTipSubCanvas.width = 0;
    _brushTipSubCanvas.height = 0;
    _brushTipSubCanvas = null;
    _brushTipSubCtx = null;
  }
}
