import { LAYERS_COUNT, TOOLS } from '../constants.js';
import { GLSL_SURFACE_BIOME_SAMPLER, getDummySurfaceArrayTex } from './canvasSurfaceGpu.js';
import { GpuAsyncCommitQueue } from './gpuCommitQueue.js';
import { SelectionGpuRenderer } from '../tools/selectionGpu.js';
import {
  getCachedSelectionBounds,
  getCachedSelectionMaskTile,
  getActivePaintMaskBounds,
  getTextureMaskParams
} from '../tools/selection.js';

const QUAD_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_unitPos; // [0..1, 0..1]

uniform vec2 u_viewport;
uniform vec2 u_viewCenter;
uniform vec2 u_pan;
uniform float u_zoom;
uniform float u_cosR;
uniform float u_sinR;
uniform float u_isMirrored;

// Quad world transform:
// Mode 0: axis-aligned world rect (u_rect = [wx, wy, w, h])
// Mode 1: centered rotated/scaled quad (u_rect = [cx, cy, w, h], u_localTransform = [scaleX, scaleY, cosL, sinL])
uniform int u_mode;
uniform vec4 u_rect;
uniform vec4 u_localTransform;
uniform vec4 u_uvRect;

out vec2 v_uv;
out vec2 v_worldPos;

void main() {
    v_uv = u_uvRect.xy + a_unitPos * u_uvRect.zw;
    vec2 worldPos;

    if (u_mode == 0) {
        worldPos = u_rect.xy + a_unitPos * u_rect.zw;
    } else {
        vec2 local = (a_unitPos - 0.5) * u_rect.zw;
        local *= u_localTransform.xy; // scaleX (with mirrorX sign), scaleY (with mirrorY sign)
        float cosL = u_localTransform.z;
        float sinL = u_localTransform.w;
        vec2 rotated = vec2(
            local.x * cosL - local.y * sinL,
            local.x * sinL + local.y * cosL
        );
        worldPos = u_rect.xy + rotated;
    }

    v_worldPos = worldPos;

    float mx = u_isMirrored > 0.5 ? -worldPos.x : worldPos.x;
    float my = worldPos.y;

    float rx = mx * u_cosR - my * u_sinR;
    float ry = mx * u_sinR + my * u_cosR;

    vec2 screenPos = u_viewCenter + u_pan + vec2(rx, ry) * u_zoom;
    vec2 clipPos = vec2(
        (screenPos.x / u_viewport.x) * 2.0 - 1.0,
        1.0 - (screenPos.y / u_viewport.y) * 2.0
    );

    gl_Position = vec4(clipPos, 0.0, 1.0);
}
`;

const QUAD_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;

in vec2 v_uv;
in vec2 v_worldPos;

uniform sampler2D u_tex;
uniform vec4 u_solidColor;
uniform int u_useSolidColor;
uniform float u_opacity;
uniform int u_clipToBoard;
uniform vec2 u_boardHalfSize;
uniform int u_excludeActive;
uniform vec4 u_excludeRect;
uniform vec4 u_uvClamp;

uniform vec2 u_viewport;
uniform vec2 u_invDpr;
uniform vec2 u_viewCenter;
uniform vec2 u_pan;
uniform float u_zoom;
uniform float u_cosR;
uniform float u_sinR;
uniform float u_isMirrored;

uniform sampler2DArray u_surfaceColorTex;
uniform int u_useSurfaceBg;
uniform float u_surfaceInvScale;
uniform float u_surfaceBgOpacity;
uniform float u_surfaceBiomeMix;
uniform float u_surfaceAllowRotate;
uniform float u_surfaceScaleSpread;
uniform float u_surfacePatchMix;

uniform sampler2D u_ccLut;
uniform int u_ccActive;
uniform float u_ccLutSize;
uniform int u_bw;

out vec4 outColor;

${GLSL_SURFACE_BIOME_SAMPLER}

void main() {
    if (u_clipToBoard == 1) {
        if (abs(v_worldPos.x) > u_boardHalfSize.x || abs(v_worldPos.y) > u_boardHalfSize.y) {
            discard;
        }
    }

    if (u_excludeActive != 0) {
        // Compute world coordinate identically from gl_FragCoord for both chunk & overlay
        // so boundary pixels never suffer MSAA triangle-edge / float-interpolation 1px seams.
        vec2 cssPos = vec2(gl_FragCoord.x * u_invDpr.x, u_viewport.y - gl_FragCoord.y * u_invDpr.y);
        vec2 d = (cssPos - u_viewCenter - u_pan) / u_zoom;
        vec2 fragWorldPos = vec2(
            d.x * u_cosR + d.y * u_sinR,
            -d.x * u_sinR + d.y * u_cosR
        );
        if (u_isMirrored > 0.5) {
            fragWorldPos.x = -fragWorldPos.x;
        }
        bool inBox = (fragWorldPos.x >= u_excludeRect.x && fragWorldPos.x < u_excludeRect.z &&
                      fragWorldPos.y >= u_excludeRect.y && fragWorldPos.y < u_excludeRect.w);
        if (u_excludeActive == 1 && inBox) {
            discard;
        }
        if (u_excludeActive == 2 && !inBox) {
            discard;
        }
    }

    if (u_useSurfaceBg == 1) {
        vec3 texCol = sampleSurfaceColorBiome(
            u_surfaceColorTex,
            v_worldPos,
            u_surfaceInvScale,
            u_surfaceBiomeMix,
            u_surfaceAllowRotate,
            u_surfaceScaleSpread,
            u_surfacePatchMix
        );
        // Blend cleanly with user's chosen canvasBg color while letting dark/bright bg tint grain
        vec3 baseBg = u_solidColor.rgb;
        float bgLum = dot(baseBg, vec3(0.299, 0.587, 0.114));
        vec3 tinted = mix(baseBg * texCol * 1.06, mix(baseBg, texCol, 0.85), clamp((1.0 - bgLum) * 0.4 + 0.5, 0.0, 1.0));
        vec3 finalBg = clamp(mix(baseBg, tinted, u_surfaceBgOpacity), 0.0, 1.0);
        if (u_bw == 1) {
            finalBg = vec3(dot(finalBg, vec3(0.2126, 0.7152, 0.0722)));
        }
        outColor = vec4(finalBg, 1.0);
    } else if (u_useSolidColor == 1) {
        vec4 solid = vec4(u_solidColor.rgb * u_solidColor.a * u_opacity, u_solidColor.a * u_opacity);
        if (u_bw == 1) {
            solid.rgb = vec3(dot(solid.rgb, vec3(0.2126, 0.7152, 0.0722)));
        }
        outColor = solid;
    } else if (u_useSolidColor == 2) {
        if (v_uv.x > u_uvClamp.x && v_uv.x < u_uvClamp.z && v_uv.y > u_uvClamp.y && v_uv.y < u_uvClamp.w) {
            discard;
        }
        vec4 solid2 = vec4(u_solidColor.rgb * u_solidColor.a * u_opacity, u_solidColor.a * u_opacity);
        if (u_bw == 1) {
            solid2.rgb = vec3(dot(solid2.rgb, vec3(0.2126, 0.7152, 0.0722)));
        }
        outColor = solid2;
    } else {
        vec2 uv = (u_excludeActive == 2) ? clamp(v_uv, u_uvClamp.xy, u_uvClamp.zw) : v_uv;
        vec4 texColor = texture(u_tex, uv);
        if (u_ccActive == 1 && texColor.a > 0.001) {
            vec3 straight = clamp(texColor.rgb / texColor.a, 0.0, 1.0);
            float lutN = max(2.0, u_ccLutSize);
            float lutMax = lutN - 1.0;
            float bScaled = straight.b * lutMax;
            float b0 = floor(bScaled);
            float b1 = min(lutMax, b0 + 1.0);
            float bFrac = bScaled - b0;

            float uInner = (straight.r * lutMax + 0.5) / lutN;
            float vCoord = (straight.g * lutMax + 0.5) / lutN;

            vec3 c0 = texture(u_ccLut, vec2((b0 + uInner) / lutN, vCoord)).rgb;
            vec3 c1 = texture(u_ccLut, vec2((b1 + uInner) / lutN, vCoord)).rgb;
            vec3 mapped = mix(c0, c1, bFrac);
            texColor.rgb = mapped * texColor.a;
        }
        if (u_bw == 1) {
            texColor.rgb = vec3(dot(texColor.rgb, vec3(0.2126, 0.7152, 0.0722)));
        }
        outColor = texColor * u_opacity;
    }
}
`;

const GRID_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_unitPos; // [0..1, 0..1]

uniform vec2 u_viewport;
uniform vec2 u_viewCenter;
uniform vec2 u_pan;
uniform float u_zoom;
uniform float u_cosR;
uniform float u_sinR;
uniform float u_isMirrored;

out vec2 v_worldPos;

void main() {
    vec2 screenPos = a_unitPos * u_viewport;
    vec2 d = (screenPos - u_viewCenter - u_pan) / u_zoom;
    // Inverse rotation (-R)
    vec2 unrot = vec2(
        d.x * u_cosR + d.y * u_sinR,
        -d.x * u_sinR + d.y * u_cosR
    );
    if (u_isMirrored > 0.5) {
        unrot.x = -unrot.x;
    }
    v_worldPos = unrot;

    vec2 clipPos = vec2(
        a_unitPos.x * 2.0 - 1.0,
        1.0 - a_unitPos.y * 2.0
    );
    gl_Position = vec4(clipPos, 0.0, 1.0);
}
`;

const GRID_FS = `#version 300 es
precision highp float;

in vec2 v_worldPos;

uniform float u_gridSize;
uniform float u_gridThickness;
uniform vec4 u_gridColor; // rgb + intensity in a
uniform int u_pattern; // 0: dots, 1: lines, 2: squares, 3: crosses
uniform float u_zoom;
uniform int u_clipToBoard;
uniform vec2 u_boardHalfSize;
uniform int u_bw;

out vec4 outColor;

void main() {
    if (u_clipToBoard == 1) {
        if (abs(v_worldPos.x) > u_boardHalfSize.x || abs(v_worldPos.y) > u_boardHalfSize.y) {
            discard;
        }
    }

    float stepSize = max(2.0, u_gridSize);
    vec2 cell = v_worldPos - floor(v_worldPos / stepSize) * stepSize;
    vec2 center = vec2(stepSize * 0.5);
    float aa = max(0.5 / max(u_zoom, 0.05), 0.35);
    float alpha = 0.0;

    if (u_pattern == 0) {
        // Dots at cell center
        float radius = max(0.5, u_gridThickness);
        float dist = length(cell - center);
        alpha = 1.0 - smoothstep(radius - aa, radius + aa, dist);
    } else if (u_pattern == 1) {
        // Horizontal lines
        float distY = min(cell.y, stepSize - cell.y);
        float halfW = max(0.5, u_gridThickness * 0.5);
        alpha = 1.0 - smoothstep(halfW - aa, halfW + aa, distY);
    } else if (u_pattern == 2) {
        // Squares (horizontal + vertical lines)
        float distX = min(cell.x, stepSize - cell.x);
        float distY = min(cell.y, stepSize - cell.y);
        float dist = min(distX, distY);
        float halfW = max(0.5, u_gridThickness * 0.5);
        alpha = 1.0 - smoothstep(halfW - aa, halfW + aa, dist);
    } else if (u_pattern == 3) {
        // Crosses at cell center
        float arm = max(1.0, u_gridThickness);
        vec2 d = abs(cell - center);
        float halfStroke = 0.65;
        float hBar = (1.0 - smoothstep(arm - aa, arm + aa, d.x)) * (1.0 - smoothstep(halfStroke - aa, halfStroke + aa, d.y));
        float vBar = (1.0 - smoothstep(arm - aa, arm + aa, d.y)) * (1.0 - smoothstep(halfStroke - aa, halfStroke + aa, d.x));
        alpha = max(hBar, vBar);
    }

    float finalA = alpha * u_gridColor.a;
    if (finalA <= 0.002) {
        discard;
    }
    vec3 col = u_gridColor.rgb * finalA;
    if (u_bw == 1) {
        col = vec3(dot(col, vec3(0.2126, 0.7152, 0.0722)));
    }
    outColor = vec4(col, finalA);
}
`;

const CAM_LINE_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec4 a_seg;  // (ax, ay, bx, by) in world coords
layout(location = 1) in vec4 a_meta; // (u in {0,1}, v in {-1,+1}, widthScale, signedAlpha)

uniform vec2 u_viewport;
uniform vec2 u_viewCenter;
uniform vec2 u_pan;
uniform float u_zoom;
uniform float u_cosR;
uniform float u_sinR;
uniform float u_isMirrored;
uniform float u_lineWidth;
uniform float u_opacity;

out float v_alongPx;
out float v_edgeDist;
out float v_halfCore;
out float v_alpha;
out float v_dashed;

vec2 worldToScreen(vec2 w) {
    float mx = u_isMirrored > 0.5 ? -w.x : w.x;
    float my = w.y;
    vec2 rot = vec2(mx * u_cosR - my * u_sinR, mx * u_sinR + my * u_cosR);
    return u_viewCenter + u_pan + rot * u_zoom;
}

void main() {
    vec2 sA = worldToScreen(a_seg.xy);
    vec2 sB = worldToScreen(a_seg.zw);
    vec2 delta = sB - sA;
    float segLen = length(delta);

    if (segLen < 1e-4) {
        v_alongPx = 0.0;
        v_edgeDist = 0.0;
        v_halfCore = 0.5;
        v_alpha = 0.0;
        v_dashed = 0.0;
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    vec2 dir = delta / segLen;
    vec2 perp = vec2(-dir.y, dir.x);

    float strokeW = max(0.75, a_meta.z * u_lineWidth);
    float halfCore = strokeW * 0.5;
    float halfOuter = halfCore + 0.75;

    float isDashed = a_meta.w < 0.0 ? 1.0 : 0.0;
    float capPad = isDashed > 0.5 ? 0.0 : 0.35;
    float endSign = a_meta.x * 2.0 - 1.0;

    v_alongPx = a_meta.x * segLen;
    v_edgeDist = a_meta.y * halfOuter;
    v_halfCore = halfCore;
    v_alpha = abs(a_meta.w) * u_opacity;
    v_dashed = isDashed;

    vec2 screenPos = mix(sA, sB, a_meta.x) + dir * (endSign * capPad) + perp * (a_meta.y * halfOuter);
    vec2 clipPos = vec2(
        (screenPos.x / u_viewport.x) * 2.0 - 1.0,
        1.0 - (screenPos.y / u_viewport.y) * 2.0
    );
    gl_Position = vec4(clipPos, 0.0, 1.0);
}
`;

const CAM_LINE_FS = `#version 300 es
precision highp float;

in float v_alongPx;
in float v_edgeDist;
in float v_halfCore;
in float v_alpha;
in float v_dashed;

uniform vec3 u_color;
uniform float u_isInvert;

out vec4 outColor;

void main() {
    float dist = abs(v_edgeDist);
    float edgeCov = 1.0 - smoothstep(max(0.0, v_halfCore - 0.55), v_halfCore + 0.75, dist);
    if (v_dashed > 0.5) {
        float cycle = mod(v_alongPx, 10.0);
        float dashCov = min(smoothstep(0.0, 0.45, cycle), 1.0 - smoothstep(5.55, 6.0, cycle));
        edgeCov *= dashCov;
    }
    float a = clamp(edgeCov * v_alpha, 0.0, 1.0);
    if (a <= 0.002) {
        discard;
    }
    outColor = u_isInvert > 0.5 ? vec4(a, a, a, a) : vec4(u_color * a, a);
}
`;

function parseHexColor(hex) {
  if (!hex || typeof hex !== 'string') return [1, 1, 1];
  const s = hex.trim();
  if (s.startsWith('#')) {
    if (s.length === 4) {
      return [
        parseInt(s[1] + s[1], 16) / 255,
        parseInt(s[2] + s[2], 16) / 255,
        parseInt(s[3] + s[3], 16) / 255
      ];
    }
    if (s.length >= 7) {
      return [
        parseInt(s.slice(1, 3), 16) / 255,
        parseInt(s.slice(3, 5), 16) / 255,
        parseInt(s.slice(5, 7), 16) / 255
      ];
    }
  }
  return [1, 1, 1];
}

export class GPURenderer {
  constructor(engine) {
    this.engine = engine;
    this.canvas = document.createElement('canvas');
    this.canvas.id = 'gpu-viewport-canvas';
    this.canvas.className = 'absolute inset-0 pointer-events-none';
    this.canvas.style.width = '100%';
    this.canvas.style.height = '100%';
    this.canvas.style.zIndex = '1';

    // Insert before canvasWrapper so UI overlays remain on top
    if (engine.container.firstChild) {
      engine.container.insertBefore(this.canvas, engine.container.firstChild);
    } else {
      engine.container.appendChild(this.canvas);
    }

    this.gl = this.canvas.getContext('webgl2', {
      alpha: false,
      antialias: true,
      depth: false,
      stencil: false,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance'
    });

    this.supported = !!this.gl;
    this.commitQueue = this.gl ? new GpuAsyncCommitQueue(this) : null;
    this._renderPending = false;
    this._contextLost = false;
    this._frameSyncQueue = [];
    this._backpressureSkips = 0;
    this.selectionTexture = null;
    this.selectionGpu = new SelectionGpuRenderer(this);
    this._selTileTexMap = new Map();
    this._selCacheVer = -1;
    this._selCachePathRef = null;
    this._selCacheTexVer = -1;
    this._workSelMask = null;
    this._workSelMaskSize = 0;
    this._selMaskProg = null;
    this._selMaskLocs = null;
    this._texMaskProg = null;
    this._texMaskLocs = null;
    this.ccLutTex = null;
    this.ccPreviewEnabled = false;
    this.ccPreviewPaused = false;
    this.ccPreviewLayer = -1;
    this.ccLutSize = 21;
    this._floatingBgFbo = null;
    this._floatingBgTex = null;
    this._floatingFgFbo = null;
    this._floatingFgTex = null;
    this._floatingCacheW = 0;
    this._floatingCacheH = 0;
    this._floatingBgDirty = true;
    this._floatingBgKey = '';
    this._floatingFgHasContent = false;
    this._blitProg = null;
    this._blitTexLoc = null;
    this._camGuideProg = null;
    this._camGuideLocs = null;
    this._camGuideVao = null;
    this._camGuideVbo = null;
    this._camGuideVersion = -1;
    this._camGuideVertCount = 0;
    this._lazyVao = null;
    this._lazyVbo = null;
    this._lazyVersion = -1;
    this._lazyVertCount = 0;

    this.canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.supported = false;
      this._contextLost = true;
      this._renderPending = false;
      this._frameSyncQueue = [];
      this._backpressureSkips = 0;
      if (this.commitQueue) {
        this.commitQueue.onContextLost();
      }
      if (this.liquifySolver && this.liquifySolver.onContextLost) {
        this.liquifySolver.onContextLost();
      }
      if (this.smudgeSolver) {
        this.smudgeSolver.active = false;
        this.smudgeSolver.ready = false;
      }
      if (this.fluidSolver) {
        this.fluidSolver.active = false;
        this.fluidSolver.ready = false;
      }
      if (this.oilSolver) {
        if (this.oilSolver.onContextLost) {
          this.oilSolver.onContextLost();
        } else {
          this.oilSolver.active = false;
          this.oilSolver.ready = false;
        }
      }
      if (this.airSolver) {
        if (this.airSolver.onContextLost) {
          this.airSolver.onContextLost();
        } else {
          this.airSolver.active = false;
          this.airSolver.ready = false;
        }
      }
      if (this.sumiSolver) {
        if (this.sumiSolver.onContextLost) {
          this.sumiSolver.onContextLost();
        } else {
          this.sumiSolver.active = false;
          this.sumiSolver.ready = false;
        }
      }
      if (this.eraserSolver) {
        this.eraserSolver.active = false;
        this.eraserSolver.ready = false;
      }
      if (this.mainBrushSolver) {
        this.mainBrushSolver.active = false;
        this.mainBrushSolver.ready = false;
      }
      if (this.wireframeSolver) {
        this.wireframeSolver.active = false;
        this.wireframeSolver.ready = false;
      }
      if (this.dryBrushSolver) {
        this.dryBrushSolver.active = false;
        this.dryBrushSolver.ready = false;
      }
      if (this.selectionGpu) {
        this.selectionGpu.onContextLost();
      }
      this._camGuideProg = null;
      this._camGuideLocs = null;
      this._camGuideVao = null;
      this._camGuideVbo = null;
      this._camGuideVersion = -1;
      this._camGuideVertCount = 0;
      this._lazyVao = null;
      this._lazyVbo = null;
      this._lazyVersion = -1;
      this._lazyVertCount = 0;
      this.canvas.style.display = 'none';
      if (this.engine) {
        if (typeof this.engine._resetInteractionState === 'function') {
          this.engine._resetInteractionState({ cancelActive: false });
        }
        if (typeof this.engine._enableDomFallback === 'function') {
          this.engine._enableDomFallback();
        } else if (this.engine.canvasWrapper) {
          this.engine.canvasWrapper.style.display = '';
        }
      }
    });

    this.canvas.addEventListener('webglcontextrestored', () => {
      this._handleContextRestored();
    });

    if (this.supported) {
      this._initGL();
    }
  }

  _handleContextRestored() {
    if (!this.gl || this.gl.isContextLost()) return;
    this._contextLost = false;
    this.supported = true;
    this._frameSyncQueue = [];
    this._backpressureSkips = 0;

    this.selectionTexture = null;
    this.ccLutTex = null;
    this._clearFbo = null;
    this._selTileTexMap = new Map();
    this._selCacheVer = -1;
    this._selCachePathRef = null;
    this._selCacheTexVer = -1;
    this._workSelMask = null;
    this._workSelMaskSize = 0;
    this._selMaskProg = null;
    this._selMaskLocs = null;
    this._texMaskProg = null;
    this._texMaskLocs = null;
    this.ccPreviewEnabled = false;
    this.ccPreviewPaused = false;
    this.ccPreviewLayer = -1;
    this.ccLutSize = 21;
    this._floatingBgFbo = null;
    this._floatingBgTex = null;
    this._floatingFgFbo = null;
    this._floatingFgTex = null;
    this._floatingCacheW = 0;
    this._floatingCacheH = 0;
    this._floatingBgDirty = true;
    this._floatingBgKey = '';
    this._floatingFgHasContent = false;
    this._blitProg = null;
    this._blitTexLoc = null;
    this._camGuideProg = null;
    this._camGuideLocs = null;
    this._camGuideVao = null;
    this._camGuideVbo = null;
    this._camGuideVersion = -1;
    this._camGuideVertCount = 0;
    this._lazyVao = null;
    this._lazyVbo = null;
    this._lazyVersion = -1;
    this._lazyVertCount = 0;
    this.airSolver = null;
    this.airOverlay = null;
    this.fluidSolver = null;
    this.fluidOverlay = null;
    this.oilSolver = null;
    this.smudgeSolver = null;
    this.smudgeOverlay = null;
    this.liquifySolver = null;
    this.sumiSolver = null;
    this.eraserSolver = null;
    this.mainBrushSolver = null;
    this.wireframeSolver = null;
    this.dryBrushSolver = null;

    if (this.engine && this.engine.chunks) {
      this.engine.chunks.forEach(chunk => {
        if (chunk.gpuTextures) chunk.gpuTextures.fill(null);
        chunk.gpuStrokeTexture = null;
        chunk.gpuStrokeDirtyRect = null;
        chunk.gpuStrokeFullUpload = true;
        chunk.gpuStrokeNeedsClear = false;
      });
    }
    if (this.engine && this.engine.referenceImages) {
      this.engine.referenceImages.forEach(ref => {
        ref.gpuTexture = null;
        ref.gpuDirty = true;
      });
    }

    this._initGL();
    if (this.supported) {
      this.canvas.style.display = '';
      if (this.engine && this.engine.canvasWrapper) {
        this.engine.canvasWrapper.style.display = 'none';
      }
      this.markAllChunksDirty();
      this.requestRender();
      if (this.engine && this.engine.app) {
        if (this.engine.app._warmedTools) this.engine.app._warmedTools.clear();
        this.engine.app._allToolsPrewarmed = false;
        if (typeof this.engine.app._scheduleLazyHotTools === 'function') {
          this.engine.app._scheduleLazyHotTools(180);
        }
      }
    }
  }

  _compileShader(type, source) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      console.error('WebGL2 Shader Error:', gl.getShaderInfoLog(shader));
      gl.deleteShader(shader);
      return null;
    }
    return shader;
  }

  _createProgram(vsSource, fsSource) {
    const gl = this.gl;
    const vs = this._compileShader(gl.VERTEX_SHADER, vsSource);
    const fs = this._compileShader(gl.FRAGMENT_SHADER, fsSource);
    if (!vs || !fs) return null;
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error('WebGL2 Program Link Error:', gl.getProgramInfoLog(prog));
      return null;
    }
    return prog;
  }

  _initGL() {
    const gl = this.gl;
    if (!gl || gl.isContextLost()) {
      this.supported = false;
      return;
    }
    this.quadProgram = this._createProgram(QUAD_VS, QUAD_FS);
    this.gridProgram = this._createProgram(GRID_VS, GRID_FS);
    if (!this.quadProgram || !this.gridProgram) {
      this.supported = false;
      return;
    }

    // Cache uniform locations for quadProgram
    this.quadLocs = {
      u_viewport: gl.getUniformLocation(this.quadProgram, 'u_viewport'),
      u_viewCenter: gl.getUniformLocation(this.quadProgram, 'u_viewCenter'),
      u_pan: gl.getUniformLocation(this.quadProgram, 'u_pan'),
      u_zoom: gl.getUniformLocation(this.quadProgram, 'u_zoom'),
      u_cosR: gl.getUniformLocation(this.quadProgram, 'u_cosR'),
      u_sinR: gl.getUniformLocation(this.quadProgram, 'u_sinR'),
      u_isMirrored: gl.getUniformLocation(this.quadProgram, 'u_isMirrored'),
      u_mode: gl.getUniformLocation(this.quadProgram, 'u_mode'),
      u_rect: gl.getUniformLocation(this.quadProgram, 'u_rect'),
      u_localTransform: gl.getUniformLocation(this.quadProgram, 'u_localTransform'),
      u_uvRect: gl.getUniformLocation(this.quadProgram, 'u_uvRect'),
      u_tex: gl.getUniformLocation(this.quadProgram, 'u_tex'),
      u_solidColor: gl.getUniformLocation(this.quadProgram, 'u_solidColor'),
      u_useSolidColor: gl.getUniformLocation(this.quadProgram, 'u_useSolidColor'),
      u_opacity: gl.getUniformLocation(this.quadProgram, 'u_opacity'),
      u_clipToBoard: gl.getUniformLocation(this.quadProgram, 'u_clipToBoard'),
      u_boardHalfSize: gl.getUniformLocation(this.quadProgram, 'u_boardHalfSize'),
      u_excludeActive: gl.getUniformLocation(this.quadProgram, 'u_excludeActive'),
      u_excludeRect: gl.getUniformLocation(this.quadProgram, 'u_excludeRect'),
      u_uvClamp: gl.getUniformLocation(this.quadProgram, 'u_uvClamp'),
      u_invDpr: gl.getUniformLocation(this.quadProgram, 'u_invDpr'),
      u_surfaceColorTex: gl.getUniformLocation(this.quadProgram, 'u_surfaceColorTex'),
      u_useSurfaceBg: gl.getUniformLocation(this.quadProgram, 'u_useSurfaceBg'),
      u_surfaceInvScale: gl.getUniformLocation(this.quadProgram, 'u_surfaceInvScale'),
      u_surfaceBgOpacity: gl.getUniformLocation(this.quadProgram, 'u_surfaceBgOpacity'),
      u_surfaceBiomeMix: gl.getUniformLocation(this.quadProgram, 'u_surfaceBiomeMix'),
      u_surfaceAllowRotate: gl.getUniformLocation(this.quadProgram, 'u_surfaceAllowRotate'),
      u_surfaceScaleSpread: gl.getUniformLocation(this.quadProgram, 'u_surfaceScaleSpread'),
      u_surfacePatchMix: gl.getUniformLocation(this.quadProgram, 'u_surfacePatchMix'),
      u_surfaceSeed: gl.getUniformLocation(this.quadProgram, 'u_surfaceSeed'),
      u_surfaceDebrisOffMask: gl.getUniformLocation(this.quadProgram, 'u_surfaceDebrisOffMask'),
      u_ccLut: gl.getUniformLocation(this.quadProgram, 'u_ccLut'),
      u_ccActive: gl.getUniformLocation(this.quadProgram, 'u_ccActive'),
      u_ccLutSize: gl.getUniformLocation(this.quadProgram, 'u_ccLutSize'),
      u_bw: gl.getUniformLocation(this.quadProgram, 'u_bw')
    };

    // Cache uniform locations for gridProgram
    this.gridLocs = {
      u_viewport: gl.getUniformLocation(this.gridProgram, 'u_viewport'),
      u_viewCenter: gl.getUniformLocation(this.gridProgram, 'u_viewCenter'),
      u_pan: gl.getUniformLocation(this.gridProgram, 'u_pan'),
      u_zoom: gl.getUniformLocation(this.gridProgram, 'u_zoom'),
      u_cosR: gl.getUniformLocation(this.gridProgram, 'u_cosR'),
      u_sinR: gl.getUniformLocation(this.gridProgram, 'u_sinR'),
      u_isMirrored: gl.getUniformLocation(this.gridProgram, 'u_isMirrored'),
      u_gridSize: gl.getUniformLocation(this.gridProgram, 'u_gridSize'),
      u_gridThickness: gl.getUniformLocation(this.gridProgram, 'u_gridThickness'),
      u_gridColor: gl.getUniformLocation(this.gridProgram, 'u_gridColor'),
      u_pattern: gl.getUniformLocation(this.gridProgram, 'u_pattern'),
      u_clipToBoard: gl.getUniformLocation(this.gridProgram, 'u_clipToBoard'),
      u_boardHalfSize: gl.getUniformLocation(this.gridProgram, 'u_boardHalfSize'),
      u_bw: gl.getUniformLocation(this.gridProgram, 'u_bw')
    };

    // Unit quad VAO [0,0] -> [1,1]
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    const verts = new Float32Array([
      0, 0,
      1, 0,
      0, 1,
      0, 1,
      1, 0,
      1, 1
    ]);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  }

  _clearTexture(tex) {
    if (!tex || !this.gl || this.gl.isContextLost()) return;
    const gl = this.gl;
    if (!this._clearFbo) {
      this._clearFbo = gl.createFramebuffer();
    }
    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
    if (prevScissor) gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._clearFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
    if (prevScissor) gl.enable(gl.SCISSOR_TEST);
  }

  _createEmptyTexture(w, h, useLinear = true) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, useLinear ? gl.LINEAR : gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, useLinear ? gl.LINEAR : gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    this._clearTexture(tex);
    return tex;
  }

  _isValidTexSource(sourceCanvasOrImg) {
    if (!sourceCanvasOrImg) return false;
    if (typeof HTMLImageElement !== 'undefined' && sourceCanvasOrImg instanceof HTMLImageElement) {
      return !!(sourceCanvasOrImg.complete && sourceCanvasOrImg.naturalWidth > 0 && sourceCanvasOrImg.naturalHeight > 0);
    }
    const w = sourceCanvasOrImg.width | 0;
    const h = sourceCanvasOrImg.height | 0;
    return w > 0 && h > 0;
  }

  _createOrUpdateTexture(existingTex, sourceCanvasOrImg, useLinear = true) {
    if (!this._isValidTexSource(sourceCanvasOrImg)) {
      return existingTex || null;
    }
    const gl = this.gl;
    const isStaticImg = (typeof HTMLImageElement !== 'undefined' && sourceCanvasOrImg instanceof HTMLImageElement);
    const minFilter = !useLinear ? gl.NEAREST : (isStaticImg ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    const magFilter = useLinear ? gl.LINEAR : gl.NEAREST;
    gl.activeTexture(gl.TEXTURE0);
    let tex = existingTex;
    if (!tex) {
      tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);
    } else {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      if (isStaticImg) {
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);
      }
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvasOrImg);
    if (useLinear && isStaticImg) {
      gl.generateMipmap(gl.TEXTURE_2D);
    }
    tex._texW = sourceCanvasOrImg.width || sourceCanvasOrImg.videoWidth || 0;
    tex._texH = sourceCanvasOrImg.height || sourceCanvasOrImg.videoHeight || 0;
    return tex;
  }

  invalidateFloatingBgCache() {
    this._floatingBgDirty = true;
  }

  _disposeFloatingBgCache() {
    const gl = this.gl;
    if (gl && !this._contextLost && !gl.isContextLost()) {
      if (this._floatingBgFbo) gl.deleteFramebuffer(this._floatingBgFbo);
      if (this._floatingBgTex) gl.deleteTexture(this._floatingBgTex);
      if (this._floatingFgFbo) gl.deleteFramebuffer(this._floatingFgFbo);
      if (this._floatingFgTex) gl.deleteTexture(this._floatingFgTex);
    }
    this._floatingBgFbo = null;
    this._floatingBgTex = null;
    this._floatingFgFbo = null;
    this._floatingFgTex = null;
    this._floatingCacheW = 0;
    this._floatingCacheH = 0;
    this._floatingBgDirty = true;
    this._floatingBgKey = '';
    this._floatingFgHasContent = false;
  }

  _ensureBlitProg() {
    if (this._blitProg) return true;
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return false;
    const vs = `#version 300 es
    precision highp float;
    layout(location = 0) in vec2 a_unitPos;
    out vec2 v_uv;
    void main() {
      v_uv = vec2(a_unitPos.x, 1.0 - a_unitPos.y);
      gl_Position = vec4(a_unitPos.x * 2.0 - 1.0, 1.0 - a_unitPos.y * 2.0, 0.0, 1.0);
    }`;
    const fs = `#version 300 es
    precision highp float;
    in vec2 v_uv;
    uniform sampler2D u_tex;
    out vec4 outColor;
    void main() {
      outColor = texture(u_tex, v_uv);
    }`;
    this._blitProg = this._createProgram(vs, fs);
    if (!this._blitProg) return false;
    this._blitTexLoc = gl.getUniformLocation(this._blitProg, 'u_tex');
    return true;
  }

  _ensureCameraGuidePipeline() {
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return false;
    if (this._camGuideProg && this._camGuideVao && this._camGuideVbo) return true;
    const prog = this._createProgram(CAM_LINE_VS, CAM_LINE_FS);
    if (!prog) return false;
    this._camGuideProg = prog;
    this._camGuideLocs = {
      u_viewport: gl.getUniformLocation(prog, 'u_viewport'),
      u_viewCenter: gl.getUniformLocation(prog, 'u_viewCenter'),
      u_pan: gl.getUniformLocation(prog, 'u_pan'),
      u_zoom: gl.getUniformLocation(prog, 'u_zoom'),
      u_cosR: gl.getUniformLocation(prog, 'u_cosR'),
      u_sinR: gl.getUniformLocation(prog, 'u_sinR'),
      u_isMirrored: gl.getUniformLocation(prog, 'u_isMirrored'),
      u_lineWidth: gl.getUniformLocation(prog, 'u_lineWidth'),
      u_opacity: gl.getUniformLocation(prog, 'u_opacity'),
      u_color: gl.getUniformLocation(prog, 'u_color'),
      u_isInvert: gl.getUniformLocation(prog, 'u_isInvert')
    };
    this._camGuideVao = gl.createVertexArray();
    this._camGuideVbo = gl.createBuffer();
    gl.bindVertexArray(this._camGuideVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._camGuideVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 16);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this._camGuideVersion = -1;
    return true;
  }

  _renderCameraGuides(viewW, viewH, cx, cy, px, py, zoom, cosR, sinR, isMirrored) {
    const engine = this.engine;
    const cam = engine?.cameraPerspective;
    if (!cam || !cam.enabled) return;
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return;
    const baked = cam.getBakedWorldLines(engine);
    if (!baked || !baked.vertexCount) return;
    if (!this._ensureCameraGuidePipeline()) return;

    if (this._camGuideVersion !== baked.version) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._camGuideVbo);
      gl.bufferData(gl.ARRAY_BUFFER, baked.vertices, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      this._camGuideVersion = baked.version;
      this._camGuideVertCount = baked.vertexCount;
    }
    if (!this._camGuideVertCount) return;

    const isInvert = cam.colorMode === 'invert';
    const col = isInvert ? [1.0, 1.0, 1.0] : parseHexColor(cam.customColor || '#2563eb');

    gl.bindVertexArray(this._camGuideVao);
    gl.useProgram(this._camGuideProg);
    gl.uniform2f(this._camGuideLocs.u_viewport, viewW, viewH);
    gl.uniform2f(this._camGuideLocs.u_viewCenter, cx, cy);
    gl.uniform2f(this._camGuideLocs.u_pan, px, py);
    gl.uniform1f(this._camGuideLocs.u_zoom, zoom);
    gl.uniform1f(this._camGuideLocs.u_cosR, cosR);
    gl.uniform1f(this._camGuideLocs.u_sinR, sinR);
    gl.uniform1f(this._camGuideLocs.u_isMirrored, isMirrored);
    gl.uniform1f(this._camGuideLocs.u_lineWidth, Math.max(0.8, cam.lineWidth || 1.25));
    gl.uniform1f(this._camGuideLocs.u_opacity, Math.max(0.05, Math.min(1.0, cam.opacity ?? 0.72)));
    gl.uniform3f(this._camGuideLocs.u_color, col[0], col[1], col[2]);
    gl.uniform1f(this._camGuideLocs.u_isInvert, isInvert ? 1.0 : 0.0);

    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    if (isInvert) {
      gl.blendFuncSeparate(gl.ONE_MINUS_DST_COLOR, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
    } else {
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    }
    gl.drawArrays(gl.TRIANGLES, 0, this._camGuideVertCount);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  _ensureLazyPipeline() {
    if (!this._ensureCameraGuidePipeline()) return false;
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return false;
    if (this._lazyVao && this._lazyVbo) return true;
    this._lazyVao = gl.createVertexArray();
    this._lazyVbo = gl.createBuffer();
    gl.bindVertexArray(this._lazyVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._lazyVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 16);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this._lazyVersion = -1;
    this._lazyVertCount = 0;
    return true;
  }

  _renderLazyMouse(viewW, viewH, cx, cy, px, py, zoom, cosR, sinR, isMirrored) {
    const engine = this.engine;
    const lazy = engine?.lazyMouse;
    if (!lazy || !lazy.isDragging) return;
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return;
    const baked = lazy.getBakedOverlayData();
    if (!baked || !baked.vertexCount) return;
    if (!this._ensureLazyPipeline()) return;

    if (this._lazyVersion !== baked.version) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._lazyVbo);
      gl.bufferData(gl.ARRAY_BUFFER, baked.vertices, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      this._lazyVersion = baked.version;
      this._lazyVertCount = baked.vertexCount;
    }
    if (!this._lazyVertCount) return;

    const isInvert = lazy.colorMode === 'invert';
    const col = isInvert ? [1.0, 1.0, 1.0] : parseHexColor(lazy.customColor || '#2563eb');

    gl.bindVertexArray(this._lazyVao);
    gl.useProgram(this._camGuideProg);
    gl.uniform2f(this._camGuideLocs.u_viewport, viewW, viewH);
    gl.uniform2f(this._camGuideLocs.u_viewCenter, cx, cy);
    gl.uniform2f(this._camGuideLocs.u_pan, px, py);
    gl.uniform1f(this._camGuideLocs.u_zoom, zoom);
    gl.uniform1f(this._camGuideLocs.u_cosR, cosR);
    gl.uniform1f(this._camGuideLocs.u_sinR, sinR);
    gl.uniform1f(this._camGuideLocs.u_isMirrored, isMirrored);
    gl.uniform1f(this._camGuideLocs.u_lineWidth, 1.35);
    gl.uniform1f(this._camGuideLocs.u_opacity, 1.0);
    gl.uniform3f(this._camGuideLocs.u_color, col[0], col[1], col[2]);
    gl.uniform1f(this._camGuideLocs.u_isInvert, isInvert ? 1.0 : 0.0);

    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    if (isInvert) {
      gl.blendFuncSeparate(gl.ONE_MINUS_DST_COLOR, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
    } else {
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    }
    gl.drawArrays(gl.TRIANGLES, 0, this._lazyVertCount);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  _ensureFloatingTarget(w, h, needFg = false) {
    const gl = this.gl;
    if (!gl || gl.isContextLost() || w <= 0 || h <= 0) return false;
    if (!this._ensureBlitProg()) return false;

    if (this._floatingCacheW !== w || this._floatingCacheH !== h) {
      if (this._floatingBgFbo) gl.deleteFramebuffer(this._floatingBgFbo);
      if (this._floatingBgTex) gl.deleteTexture(this._floatingBgTex);
      if (this._floatingFgFbo) gl.deleteFramebuffer(this._floatingFgFbo);
      if (this._floatingFgTex) gl.deleteTexture(this._floatingFgTex);
      this._floatingBgFbo = null;
      this._floatingBgTex = null;
      this._floatingFgFbo = null;
      this._floatingFgTex = null;
      this._floatingCacheW = w;
      this._floatingCacheH = h;
      this._floatingBgDirty = true;
    }

    const createTarget = () => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.bindTexture(gl.TEXTURE_2D, null);
      if (!ok) {
        gl.deleteFramebuffer(fbo);
        gl.deleteTexture(tex);
        return null;
      }
      return { fbo, tex };
    };

    if (!this._floatingBgFbo) {
      const bg = createTarget();
      if (!bg) return false;
      this._floatingBgFbo = bg.fbo;
      this._floatingBgTex = bg.tex;
    }
    if (needFg && !this._floatingFgFbo) {
      const fg = createTarget();
      if (!fg) return false;
      this._floatingFgFbo = fg.fbo;
      this._floatingFgTex = fg.tex;
    }
    return true;
  }

  markChunkLayerDirty(chunk, layer, dirtyRect = null) {
    if (!chunk) return;
    if (!chunk.gpuDirty) {
      chunk.gpuDirty = new Array(LAYERS_COUNT).fill(true);
    }
    if (!chunk.gpuDirtyRects) {
      chunk.gpuDirtyRects = new Array(LAYERS_COUNT).fill(null);
    }
    const wasAlreadyDirty = !!chunk.gpuDirty[layer];
    chunk.gpuDirty[layer] = true;

    if (!dirtyRect) {
      chunk.gpuDirtyRects[layer] = null;
    } else if (!wasAlreadyDirty || chunk.gpuDirtyRects[layer]) {
      const rx0 = Math.floor(dirtyRect.x !== undefined ? dirtyRect.x : (dirtyRect.minX || 0));
      const ry0 = Math.floor(dirtyRect.y !== undefined ? dirtyRect.y : (dirtyRect.minY || 0));
      const rx1 = Math.ceil(dirtyRect.w !== undefined ? (rx0 + dirtyRect.w) : (dirtyRect.maxX || 0));
      const ry1 = Math.ceil(dirtyRect.h !== undefined ? (ry0 + dirtyRect.h) : (dirtyRect.maxY || 0));
      if (rx1 > rx0 && ry1 > ry0) {
        const prev = chunk.gpuDirtyRects[layer];
        if (!prev) {
          chunk.gpuDirtyRects[layer] = { minX: rx0, minY: ry0, maxX: rx1, maxY: ry1 };
        } else {
          if (rx0 < prev.minX) prev.minX = rx0;
          if (ry0 < prev.minY) prev.minY = ry0;
          if (rx1 > prev.maxX) prev.maxX = rx1;
          if (ry1 > prev.maxY) prev.maxY = ry1;
        }
      }
    }
    this._floatingBgDirty = true;
    this.requestRender();
  }

  updateChunkTextureSubRegion(chunk, layer, x, y, width, height, dataOrImageData) {
    if (!this.gl || !chunk || !this.supported || width <= 0 || height <= 0) return false;
    const gl = this.gl;
    if (!chunk.gpuTextures) {
      chunk.gpuTextures = new Array(LAYERS_COUNT).fill(null);
    }
    let tex = chunk.gpuTextures[layer];
    if (!tex) {
      tex = this._createOrUpdateTexture(null, chunk.canvases[layer], true);
      chunk.gpuTextures[layer] = tex;
      if (chunk.gpuDirty) chunk.gpuDirty[layer] = false;
      this._floatingBgDirty = true;
      return true;
    }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    if (dataOrImageData instanceof ImageData) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, width, height, gl.RGBA, gl.UNSIGNED_BYTE, dataOrImageData.data);
    } else if (dataOrImageData instanceof Uint8Array || dataOrImageData instanceof Uint8ClampedArray) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, width, height, gl.RGBA, gl.UNSIGNED_BYTE, dataOrImageData);
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, gl.RGBA, gl.UNSIGNED_BYTE, dataOrImageData);
    }
    if (chunk.gpuDirty) {
      chunk.gpuDirty[layer] = false;
    }
    this._floatingBgDirty = true;
    return true;
  }

  clearSelectionMaskCache() {
    if (this.gl && this._selTileTexMap && this._selTileTexMap.size > 0) {
      this._selTileTexMap.forEach((tex) => {
        if (tex) this.gl.deleteTexture(tex);
      });
    }
    if (this._selTileTexMap) {
      this._selTileTexMap.clear();
    }
    if (this._workSelMasks) {
      this._workSelMasks.forEach((entry) => {
        if (entry) {
          entry.lastKey = null;
          entry.lastPathRef = null;
        }
      });
    }
    this._selCacheVer = -1;
    this._selCachePathRef = null;
    this._selCacheTexVer = -1;
  }

  _ensureWorkSelectionMaskPipeline(workSize = 1024) {
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return false;
    if (!this._selMaskProg) {
      const vsSrc = `#version 300 es
      precision highp float;
      layout(location = 0) in vec2 a_unitPos;
      uniform vec4 u_srcRect;
      uniform vec4 u_dstRect;
      out vec2 v_uv;
      void main() {
        v_uv = a_unitPos;
        vec2 worldPos = u_srcRect.xy + a_unitPos * u_srcRect.zw;
        vec2 normDst = (worldPos - u_dstRect.xy) / u_dstRect.zw;
        gl_Position = vec4(normDst * 2.0 - 1.0, 0.0, 1.0);
      }`;
      const fsSrc = `#version 300 es
      precision highp float;
      in vec2 v_uv;
      uniform sampler2D u_tex;
      uniform int u_solid;
      out vec4 outColor;
      void main() {
        if (u_solid == 1) {
          outColor = vec4(1.0);
        } else {
          outColor = texture(u_tex, v_uv);
        }
      }`;
      this._selMaskProg = this._createProgram(vsSrc, fsSrc);
      if (!this._selMaskProg) return false;
      this._selMaskLocs = {
        u_srcRect: gl.getUniformLocation(this._selMaskProg, 'u_srcRect'),
        u_dstRect: gl.getUniformLocation(this._selMaskProg, 'u_dstRect'),
        u_tex: gl.getUniformLocation(this._selMaskProg, 'u_tex'),
        u_solid: gl.getUniformLocation(this._selMaskProg, 'u_solid')
      };
    }
    if (!this._workSelMasks) {
      this._workSelMasks = new Map();
    }
    if (!this._workSelMasks.has(workSize)) {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, workSize, workSize, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this._workSelMasks.set(workSize, { tex, fbo, lastKey: null, lastPathRef: null });
    }
    if (!this._stencilMaskProg) {
      const stVsSrc = `#version 300 es
      precision highp float;
      layout(location = 0) in vec2 a_unitPos;
      out vec2 v_uv;
      void main() {
        v_uv = a_unitPos;
        gl_Position = vec4(a_unitPos * 2.0 - 1.0, 0.0, 1.0);
      }`;
      const stFsSrc = `#version 300 es
      precision highp float;
      in vec2 v_uv;
      uniform vec4 u_dstRect;
      uniform vec4 u_stencilPose;
      uniform vec4 u_stencilSize;
      uniform vec4 u_stencilFlags;
      uniform sampler2D u_maskTex;
      out vec4 outColor;
      void main() {
        vec2 worldPos = u_dstRect.xy + v_uv * u_dstRect.zw;
        vec2 d = worldPos - u_stencilPose.xy;
        float c = u_stencilPose.z;
        float s = u_stencilPose.w;
        vec2 r = vec2(d.x * c - d.y * s, d.x * s + d.y * c);
        float absSx = abs(u_stencilSize.z);
        float absSy = abs(u_stencilSize.w);
        float artHalfW = u_stencilSize.x * absSx * 0.5;
        float artHalfH = u_stencilSize.y * absSy * 0.5;
        float a = 0.0;
        if (abs(r.x) <= artHalfW && abs(r.y) <= artHalfH) {
          vec2 texUv = vec2(
            r.x / (u_stencilSize.x * u_stencilSize.z) + 0.5,
            r.y / (u_stencilSize.y * u_stencilSize.w) + 0.5
          );
          a = texture(u_maskTex, clamp(texUv, 0.0, 1.0)).a;
        } else {
          float pad = u_stencilFlags.x;
          if (abs(r.x) <= artHalfW + pad && abs(r.y) <= artHalfH + pad) {
            a = u_stencilFlags.y;
          } else {
            a = u_stencilFlags.z;
          }
        }
        outColor = vec4(1.0, 1.0, 1.0, a);
      }`;
      this._stencilMaskProg = this._createProgram(stVsSrc, stFsSrc);
      if (!this._stencilMaskProg) return false;
      this._stencilMaskLocs = {
        u_dstRect: gl.getUniformLocation(this._stencilMaskProg, 'u_dstRect'),
        u_stencilPose: gl.getUniformLocation(this._stencilMaskProg, 'u_stencilPose'),
        u_stencilSize: gl.getUniformLocation(this._stencilMaskProg, 'u_stencilSize'),
        u_stencilFlags: gl.getUniformLocation(this._stencilMaskProg, 'u_stencilFlags'),
        u_maskTex: gl.getUniformLocation(this._stencilMaskProg, 'u_maskTex')
      };
    }
    if (!this._texMaskProg) {
      const texVsSrc = `#version 300 es
      precision highp float;
      layout(location = 0) in vec2 a_unitPos;
      out vec2 v_uv;
      void main() {
        v_uv = a_unitPos;
        gl_Position = vec4(a_unitPos * 2.0 - 1.0, 0.0, 1.0);
      }`;
      const texFsSrc = `#version 300 es
      precision highp float;
      in vec2 v_uv;
      uniform vec4 u_dstRect;
      uniform vec3 u_texParams; // [shapeIdx, density, gridSize]
      out vec4 outColor;

      float evalTexturePattern(vec2 wp, int shape, float dens, float gs) {
        if (dens <= 0.001) return 0.0;
        if (dens >= 0.999) return 1.0;
        float ux = (wp.x + wp.y) * 0.70710678118;
        float uy = (-wp.x + wp.y) * 0.70710678118;
        vec2 cell = mod(vec2(ux, uy), gs);
        float halfGs = gs * 0.5;
        vec2 center = vec2(halfGs);

        if (shape == 0) {
          if (dens <= 0.5) {
            float r = gs * sqrt(max(0.0, dens) / 3.14159265);
            return clamp(0.5 + r - length(cell - center), 0.0, 1.0);
          } else {
            float r = gs * sqrt(max(0.0, 1.0 - dens) / 3.14159265);
            return clamp(0.5 + length(cell - center) - r, 0.0, 1.0);
          }
        } else if (shape == 1) {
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
          float ht = gs * dens * 0.5;
          return clamp(0.5 + ht - abs(cell.y - halfGs), 0.0, 1.0);
        } else {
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
        vec2 worldPos = u_dstRect.xy + v_uv * u_dstRect.zw;
        float a = evalTexturePattern(worldPos, int(u_texParams.x + 0.5), u_texParams.y, max(2.0, u_texParams.z));
        outColor = vec4(1.0, 1.0, 1.0, a);
      }`;
      this._texMaskProg = this._createProgram(texVsSrc, texFsSrc);
      if (!this._texMaskProg) return false;
      this._texMaskLocs = {
        u_dstRect: gl.getUniformLocation(this._texMaskProg, 'u_dstRect'),
        u_texParams: gl.getUniformLocation(this._texMaskProg, 'u_texParams')
      };
    }
    return true;
  }

  prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, workSize = 1024) {
    const hasPath = !!(engine && engine.activeSelectionPath);
    const stMgr = engine?.stencilManager;
    const hasStencil = !!(stMgr && stMgr.isMaskActive && stMgr.isMaskActive());
    const hasTexMask = !!(engine && engine.textureModeEnabled);
    if (!hasPath && !hasStencil && !hasTexMask) {
      return { mode: 'none', tex: null, rect: null };
    }

    const texP = hasTexMask ? getTextureMaskParams(engine) : null;
    if (hasTexMask && texP.density <= 0.001) {
      return { mode: 'allOutside', tex: null, rect: null };
    }

    const bounds = getActivePaintMaskBounds(engine);
    if (bounds && (bounds.empty || workX + boxW <= bounds.minX || workX >= bounds.maxX || workY + boxH <= bounds.minY || workY >= bounds.maxY)) {
      return { mode: 'allOutside', tex: null, rect: null };
    }

    const ver = engine._selectionVersion || 0;
    const pathRef = engine.activeSelectionPath;
    const stVer = hasStencil ? stMgr.getStateVersion() : 'off';
    const texVer = hasTexMask ? (engine._textureMaskVersion || 0) : -1;
    if (ver !== this._selCacheVer || pathRef !== this._selCachePathRef || stVer !== this._selCacheStencilVer || texVer !== this._selCacheTexVer) {
      this.clearSelectionMaskCache();
      this._selCacheVer = ver;
      this._selCachePathRef = pathRef;
      this._selCacheStencilVer = stVer;
      this._selCacheTexVer = texVer;
    }

    let anyInside = true;
    let allInside = true;
    const tiles = [];
    const TILE = 256;

    if (hasPath) {
      const tx0 = Math.floor(workX / TILE);
      const tx1 = Math.floor((workX + boxW - 1) / TILE);
      const ty0 = Math.floor(workY / TILE);
      const ty1 = Math.floor((workY + boxH - 1) / TILE);

      anyInside = false;
      allInside = true;

      for (let ty = ty0; ty <= ty1; ty++) {
        for (let tx = tx0; tx <= tx1; tx++) {
          const tile = getCachedSelectionMaskTile(engine, tx, ty, 1);
          if (!tile.allOutside) anyInside = true;
          if (!tile.allInside) allInside = false;
          tiles.push({ tx, ty, tile });
        }
      }

      if (!anyInside) {
        return { mode: 'allOutside', tex: null, rect: null };
      }
      if (allInside && !hasStencil && (!hasTexMask || texP.density >= 0.999)) {
        return { mode: 'allInside', tex: null, rect: null };
      }
    } else if (!hasStencil && hasTexMask && texP.density >= 0.999) {
      return { mode: 'allInside', tex: null, rect: null };
    }

    const gl = this.gl;
    if (!gl || gl.isContextLost() || !this.vao || !this._ensureWorkSelectionMaskPipeline(workSize)) {
      return { mode: 'none', tex: null, rect: null };
    }
    const workEntry = this._workSelMasks.get(workSize);
    if (!workEntry) {
      return { mode: 'none', tex: null, rect: null };
    }

    const maskRenderKey = `${workX},${workY},${boxW},${boxH}|${ver}|${stVer}|${texVer}|${hasTexMask ? `${texP.shapeIdx},${texP.density},${texP.gridSize}` : ''}`;
    if (workEntry.lastPathRef === pathRef && workEntry.lastKey === maskRenderKey) {
      return { mode: 'mask', tex: workEntry.tex, rect: [workX, workY, workSize, workSize] };
    }

    if (hasPath && !allInside) {
      // Lazily upload only touched boundary 256x256 tiles to GPU
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      for (let i = 0; i < tiles.length; i++) {
        const { tx, ty, tile } = tiles[i];
        if (tile.allOutside || tile.allInside || !tile.canvas) continue;
        const key = `${tx},${ty}`;
        if (!this._selTileTexMap.has(key)) {
          const tex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tile.canvas);
          this._selTileTexMap.set(key, tex);
        }
      }
    }

    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, boxW, boxH);
    gl.viewport(0, 0, workSize, workSize);
    gl.bindFramebuffer(gl.FRAMEBUFFER, workEntry.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.bindVertexArray(this.vao);
    let wroteMask = false;

    if (hasPath && !allInside) {
      gl.useProgram(this._selMaskProg);
      gl.uniform4f(this._selMaskLocs.u_dstRect, workX, workY, workSize, workSize);
      gl.uniform1i(this._selMaskLocs.u_tex, 0);
      gl.activeTexture(gl.TEXTURE0);

      for (let i = 0; i < tiles.length; i++) {
        const { tx, ty, tile } = tiles[i];
        if (tile.allOutside) continue;
        gl.uniform4f(this._selMaskLocs.u_srcRect, tx * TILE, ty * TILE, TILE, TILE);
        if (tile.allInside) {
          gl.uniform1i(this._selMaskLocs.u_solid, 1);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
        } else {
          const tex = this._selTileTexMap.get(`${tx},${ty}`);
          if (!tex) continue;
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.uniform1i(this._selMaskLocs.u_solid, 0);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
        }
      }
      wroteMask = true;
    }

    if (hasStencil) {
      const stencil = stMgr.getActiveStencil();
      const { maskTex } = stMgr.ensureGpuTextures(gl);
      if (stencil && maskTex) {
        const st = stMgr.state;
        const sc = st.scale || 1;
        const sx = sc * (st.mirrorX ? -1 : 1);
        const sy = sc * (st.mirrorY ? -1 : 1);
        const cosNeg = Math.cos(-(st.rotation || 0));
        const sinNeg = Math.sin(-(st.rotation || 0));

        if (wroteMask) {
          gl.enable(gl.BLEND);
          gl.blendEquation(gl.FUNC_ADD);
          gl.blendFuncSeparate(gl.ZERO, gl.SRC_ALPHA, gl.ZERO, gl.SRC_ALPHA);
        } else {
          gl.disable(gl.BLEND);
        }

        gl.useProgram(this._stencilMaskProg);
        gl.uniform4f(this._stencilMaskLocs.u_dstRect, workX, workY, workSize, workSize);
        gl.uniform4f(this._stencilMaskLocs.u_stencilPose, st.x, st.y, cosNeg, sinNeg);
        gl.uniform4f(this._stencilMaskLocs.u_stencilSize, stencil.width, stencil.height, sx, sy);
        gl.uniform4f(
          this._stencilMaskLocs.u_stencilFlags,
          (st.shieldPad || 0) * sc,
          st.invert ? 1.0 : 0.0,
          st.outsideMode === 'open' ? 1.0 : 0.0,
          0.0
        );
        gl.uniform1i(this._stencilMaskLocs.u_maskTex, 0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, maskTex);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        wroteMask = true;
      }
    }

    if (hasTexMask && texP.density < 0.999) {
      if (wroteMask) {
        gl.enable(gl.BLEND);
        gl.blendEquation(gl.FUNC_ADD);
        gl.blendFuncSeparate(gl.ZERO, gl.SRC_ALPHA, gl.ZERO, gl.SRC_ALPHA);
      } else {
        gl.disable(gl.BLEND);
      }
      gl.useProgram(this._texMaskProg);
      gl.uniform4f(this._texMaskLocs.u_dstRect, workX, workY, workSize, workSize);
      gl.uniform3f(this._texMaskLocs.u_texParams, texP.shapeIdx, texP.density, texP.gridSize);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindVertexArray(null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.activeTexture(gl.TEXTURE0);

    workEntry.lastKey = maskRenderKey;
    workEntry.lastPathRef = pathRef;
    return { mode: 'mask', tex: workEntry.tex, rect: [workX, workY, workSize, workSize] };
  }

  markChunkStrokeDirty(chunk, active = true, dirtyRect = null) {
    if (!chunk) return;
    chunk.gpuStrokeDirty = true;
    chunk.gpuStrokeActive = !!active;
    if (!active) {
      chunk.gpuStrokeDirtyRect = null;
      chunk.gpuStrokeFullUpload = false;
      chunk.gpuStrokeNeedsClear = !!chunk.gpuStrokeTexture;
    } else if (dirtyRect && dirtyRect.w > 0 && dirtyRect.h > 0 && chunk.gpuStrokeTexture && !chunk.gpuStrokeFullUpload) {
      const rx0 = dirtyRect.x;
      const ry0 = dirtyRect.y;
      const rx1 = rx0 + dirtyRect.w;
      const ry1 = ry0 + dirtyRect.h;
      if (!chunk.gpuStrokeDirtyRect) {
        chunk.gpuStrokeDirtyRect = { minX: rx0, minY: ry0, maxX: rx1, maxY: ry1 };
      } else {
        const r = chunk.gpuStrokeDirtyRect;
        if (rx0 < r.minX) r.minX = rx0;
        if (ry0 < r.minY) r.minY = ry0;
        if (rx1 > r.maxX) r.maxX = rx1;
        if (ry1 > r.maxY) r.maxY = ry1;
      }
    } else {
      chunk.gpuStrokeFullUpload = true;
      chunk.gpuStrokeDirtyRect = null;
    }
    this._floatingBgDirty = true;
    this.requestRender();
  }

  markAllChunksDirty() {
    this.engine.chunks.forEach(chunk => {
      if (!chunk.gpuDirty) {
        chunk.gpuDirty = new Array(LAYERS_COUNT).fill(false);
      }
      for (let l = 0; l < LAYERS_COUNT; l++) {
        if (!chunk.isEmpty || !chunk.isEmpty[l] || (chunk.gpuTextures && chunk.gpuTextures[l])) {
          chunk.gpuDirty[l] = true;
        }
      }
      if (chunk.strokeCanvas) {
        chunk.gpuStrokeDirty = true;
        chunk.gpuStrokeFullUpload = true;
        chunk.gpuStrokeDirtyRect = null;
      }
    });
    this._floatingBgDirty = true;
    this.requestRender();
  }

  disposeChunkTextures(chunk) {
    if (!this.gl || !chunk) return;
    this._floatingBgDirty = true;
    const gl = this.gl;
    if (chunk.gpuTextures) {
      for (const tex of chunk.gpuTextures) {
        if (tex) gl.deleteTexture(tex);
      }
      chunk.gpuTextures = null;
    }
    if (chunk.gpuStrokeTexture) {
      gl.deleteTexture(chunk.gpuStrokeTexture);
      chunk.gpuStrokeTexture = null;
    }
  }

  flushProjectResources(prevProjId = null) {
    if (!this.gl) return;
    this._disposeFloatingBgCache();
    this.engine.chunks.forEach(chunk => this.disposeChunkTextures(chunk));
    this.engine.referenceImages.forEach(ref => {
      if (ref.gpuTexture) {
        this.gl.deleteTexture(ref.gpuTexture);
        ref.gpuTexture = null;
      }
    });
    if (this.selectionTexture) {
      this.gl.deleteTexture(this.selectionTexture);
      this.selectionTexture = null;
    }
    this.clearSelectionMaskCache();
    if (this.selectionGpu) {
      this.selectionGpu.dispose();
    }
    this.airOverlay = null;
    this.fluidOverlay = null;
    this.smudgeOverlay = null;
    this._pendingSumiPores = null;
    if (this.airSolver?.resetProjectState) this.airSolver.resetProjectState(prevProjId);
    if (this.fluidSolver?.resetProjectState) this.fluidSolver.resetProjectState(prevProjId);
    if (this.oilSolver?.resetProjectState) this.oilSolver.resetProjectState(prevProjId);
    if (this.smudgeSolver?.resetProjectState) this.smudgeSolver.resetProjectState();
    if (this.liquifySolver?.resetProjectState) this.liquifySolver.resetProjectState();
    if (this.sumiSolver?.resetProjectState) this.sumiSolver.resetProjectState(prevProjId);
    if (this.eraserSolver?.resetProjectState) this.eraserSolver.resetProjectState();
    if (this.mainBrushSolver?.resetProjectState) this.mainBrushSolver.resetProjectState();
    if (this.wireframeSolver?.resetProjectState) this.wireframeSolver.resetProjectState();
    if (this.dryBrushSolver?.resetProjectState) this.dryBrushSolver.resetProjectState();
    if (this.engine && this.engine.surfaceManager) {
      this.engine.surfaceManager.dispose();
    }
    this.clearFrameSyncs();
  }

  flushTransientResources({ aggressive = true } = {}) {
    if (!this.gl || this._contextLost || this.gl.isContextLost()) return;
    const gl = this.gl;
    this.clearSelectionMaskCache();
    if (!this.engine?.floatingSelection) {
      this._disposeFloatingBgCache();
      if (this.selectionGpu) {
        this.selectionGpu.dispose();
      }
    }
    if (!this.engine?.activeSelectionPath && this.selectionTexture) {
      gl.deleteTexture(this.selectionTexture);
      this.selectionTexture = null;
    }
    if (aggressive && !this.engine?.activeSelectionPath && !this.engine?.stencilManager?.isMaskActive?.() && !this.engine?.textureModeEnabled && this._workSelMasks && this._workSelMasks.size > 0) {
      this._workSelMasks.forEach((entry) => {
        if (entry?.fbo) gl.deleteFramebuffer(entry.fbo);
        if (entry?.tex) gl.deleteTexture(entry.tex);
      });
      this._workSelMasks.clear();
    }
    const opts = { aggressive };
    this.airSolver?.trimPooledResources?.(opts);
    this.fluidSolver?.trimPooledResources?.(opts);
    this.oilSolver?.trimPooledResources?.(opts);
    this.smudgeSolver?.trimPooledResources?.(opts);
    this.liquifySolver?.trimPooledResources?.(opts);
    this.sumiSolver?.trimPooledResources?.(opts);
    this.eraserSolver?.trimPooledResources?.(opts);
    this.mainBrushSolver?.trimPooledResources?.(opts);
    this.wireframeSolver?.trimPooledResources?.(opts);
    this.dryBrushSolver?.trimPooledResources?.(opts);
    this.commitQueue?.trimPooledResources?.(opts);
  }

  disposeAllTextures() {
    if (!this.gl) return;
    if (this.commitQueue) {
      this.commitQueue.dispose();
      this.commitQueue = null;
    }
    this.clearFrameSyncs();
    this._disposeFloatingBgCache();
    if (this._blitProg) {
      this.gl.deleteProgram(this._blitProg);
      this._blitProg = null;
      this._blitTexLoc = null;
    }
    if (this._camGuideProg) {
      this.gl.deleteProgram(this._camGuideProg);
      this._camGuideProg = null;
      this._camGuideLocs = null;
    }
    if (this._camGuideVao) {
      this.gl.deleteVertexArray(this._camGuideVao);
      this._camGuideVao = null;
    }
    if (this._camGuideVbo) {
      this.gl.deleteBuffer(this._camGuideVbo);
      this._camGuideVbo = null;
    }
    if (this._lazyVao) {
      this.gl.deleteVertexArray(this._lazyVao);
      this._lazyVao = null;
    }
    if (this._lazyVbo) {
      this.gl.deleteBuffer(this._lazyVbo);
      this._lazyVbo = null;
    }
    this._camGuideVersion = -1;
    this._camGuideVertCount = 0;
    this._lazyVersion = -1;
    this._lazyVertCount = 0;
    this.engine.chunks.forEach(chunk => this.disposeChunkTextures(chunk));
    this.engine.referenceImages.forEach(ref => {
      if (ref.gpuTexture) {
        this.gl.deleteTexture(ref.gpuTexture);
        ref.gpuTexture = null;
      }
    });
    if (this.selectionTexture) {
      this.gl.deleteTexture(this.selectionTexture);
      this.selectionTexture = null;
    }
    this.clearSelectionMaskCache();
    if (this._workSelMasks && this._workSelMasks.size > 0) {
      this._workSelMasks.forEach((entry) => {
        if (entry?.fbo) this.gl.deleteFramebuffer(entry.fbo);
        if (entry?.tex) this.gl.deleteTexture(entry.tex);
      });
      this._workSelMasks.clear();
    }
    if (this._selMaskProg) {
      this.gl.deleteProgram(this._selMaskProg);
      this._selMaskProg = null;
      this._selMaskLocs = null;
    }
    if (this._stencilMaskProg) {
      this.gl.deleteProgram(this._stencilMaskProg);
      this._stencilMaskProg = null;
      this._stencilMaskLocs = null;
    }
    if (this._texMaskProg) {
      this.gl.deleteProgram(this._texMaskProg);
      this._texMaskProg = null;
      this._texMaskLocs = null;
    }
    if (this.selectionGpu) {
      this.selectionGpu.dispose();
    }
    if (this.ccLutTex) {
      this.gl.deleteTexture(this.ccLutTex);
      this.ccLutTex = null;
    }
    if (this._clearFbo) {
      this.gl.deleteFramebuffer(this._clearFbo);
      this._clearFbo = null;
    }
    if (this.airSolver) {
      this.airSolver.dispose();
      this.airSolver = null;
    }
    this.airOverlay = null;
    if (this.fluidSolver) {
      this.fluidSolver.dispose();
      this.fluidSolver = null;
    }
    this.fluidOverlay = null;
    if (this.oilSolver) {
      this.oilSolver.dispose();
      this.oilSolver = null;
    }
    if (this.smudgeSolver) {
      this.smudgeSolver.dispose();
      this.smudgeSolver = null;
    }
    this.smudgeOverlay = null;
    if (this.liquifySolver) {
      this.liquifySolver.dispose();
      this.liquifySolver = null;
    }
    if (this.sumiSolver) {
      this.sumiSolver.dispose();
      this.sumiSolver = null;
    }
    this._pendingSumiPores = null;
    if (this.eraserSolver) {
      this.eraserSolver.dispose();
      this.eraserSolver = null;
    }
    if (this.mainBrushSolver) {
      this.mainBrushSolver.dispose();
      this.mainBrushSolver = null;
    }
    if (this.wireframeSolver) {
      this.wireframeSolver.dispose();
      this.wireframeSolver = null;
    }
    if (this.dryBrushSolver) {
      this.dryBrushSolver.dispose();
      this.dryBrushSolver = null;
    }
    if (this.engine && this.engine.surfaceManager) {
      this.engine.surfaceManager.dispose();
    }
  }

  setColorCorrectionPreview(layer, rgbaUint8StripLut, lutSize = 21) {
    if (!this.supported || this._contextLost || !this.gl || this.gl.isContextLost()) return false;
    const gl = this.gl;
    const stripW = lutSize * lutSize;
    const stripH = lutSize;
    gl.activeTexture(gl.TEXTURE1);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    if (!this.ccLutTex || this.ccLutSize !== lutSize) {
      if (this.ccLutTex) gl.deleteTexture(this.ccLutTex);
      this.ccLutTex = gl.createTexture();
      this.ccLutSize = lutSize;
      gl.bindTexture(gl.TEXTURE_2D, this.ccLutTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, stripW, stripH, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgbaUint8StripLut);
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.ccLutTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, stripW, stripH, gl.RGBA, gl.UNSIGNED_BYTE, rgbaUint8StripLut);
    }
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.activeTexture(gl.TEXTURE0);
    this.ccPreviewLayer = layer;
    this.ccPreviewEnabled = true;
    this.ccPreviewPaused = false;
    this._floatingBgDirty = true;
    this.requestRender();
    return true;
  }

  setColorCorrectionCompare(showOriginal) {
    this.ccPreviewPaused = !!showOriginal;
    this._floatingBgDirty = true;
    this.requestRender();
  }

  clearColorCorrectionPreview() {
    this.ccPreviewLayer = -1;
    this.ccPreviewEnabled = false;
    this.ccPreviewPaused = false;
    this._floatingBgDirty = true;
    this.requestRender();
  }

  clearFrameSyncs() {
    if (!this._frameSyncQueue || this._frameSyncQueue.length === 0) return;
    const gl = this.gl;
    if (gl && !this._contextLost && !gl.isContextLost()) {
      for (let i = 0; i < this._frameSyncQueue.length; i++) {
        try { gl.deleteSync(this._frameSyncQueue[i]); } catch (_) {}
      }
    }
    this._frameSyncQueue.length = 0;
    this._backpressureSkips = 0;
  }

  pollCompletedFrames() {
    const gl = this.gl;
    const q = this._frameSyncQueue;
    if (!q || q.length === 0) return 0;
    if (!gl || this._contextLost || gl.isContextLost() || typeof gl.clientWaitSync !== 'function') {
      q.length = 0;
      return 0;
    }
    while (q.length > 0) {
      const sync = q[0];
      let status = gl.ALREADY_SIGNALED;
      try {
        status = gl.clientWaitSync(sync, 0, 0);
      } catch (_) {
        status = gl.WAIT_FAILED;
      }
      if (status === gl.TIMEOUT_EXPIRED) {
        break;
      }
      q.shift();
      try { gl.deleteSync(sync); } catch (_) {}
    }
    return q.length;
  }

  getInFlightFrameCount() {
    return this.pollCompletedFrames();
  }

  isGpuBackpressured(maxInFlight = 2) {
    return this.pollCompletedFrames() >= maxInFlight;
  }

  requestRender() {
    if (!this.supported || this._contextLost || this._renderPending || !this.gl || this.gl.isContextLost()) return;
    this._renderPending = true;
    this._renderRafId = requestAnimationFrame(() => {
      this._renderPending = false;
      this._renderRafId = 0;
      if (!this.supported || this._contextLost || !this.gl || this.gl.isContextLost()) return;
      const maxInFlight = (this.engine && this.engine.floatingSelection) ? 4 : 2;
      if (this.isGpuBackpressured(maxInFlight) && this._backpressureSkips < 3) {
        this._backpressureSkips++;
        this.requestRender();
        return;
      }
      this._backpressureSkips = 0;
      this.render();
    });
  }

  render() {
    if (this._renderRafId) {
      cancelAnimationFrame(this._renderRafId);
      this._renderRafId = 0;
    }
    this._renderPending = false;
    if (!this.supported || this._contextLost || !this.gl || this.gl.isContextLost()) return;
    const gl = this.gl;
    const engine = this.engine;
    this.pollCompletedFrames();
    const rect = engine.getContainerRect();
    if (!rect || !rect.width || !rect.height) return;

    const _pm = (engine && engine.perfMonitor && engine.perfMonitor.enabled) ? engine.perfMonitor : null;
    const _sumiPerf = (engine && engine.perfMonitor && engine.perfMonitor.sumiFrameStats && this.sumiSolver && this.sumiSolver.active)
      ? engine.perfMonitor.sumiFrameStats
      : null;
    const _tRender0 = (_sumiPerf || _pm) ? performance.now() : 0;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }

    const viewW = rect.width;
    const viewH = rect.height;
    const cx = Math.floor(viewW / 2);
    const cy = Math.floor(viewH / 2);
    const px = Math.round(engine.pan.x);
    const py = Math.round(engine.pan.y);
    const cosR = Math.cos(engine.rotation || 0);
    const sinR = Math.sin(engine.rotation || 0);
    const isMirrored = engine.isMirrored ? 1.0 : 0.0;
    const zoom = engine.zoom || 1.0;

    const hasFloatingSel = !!(engine.floatingSelection && (engine.floatingSelection.originalCanvas || engine.floatingSelection.canvas));
    if (!hasFloatingSel && this._floatingBgFbo) {
      this._disposeFloatingBgCache();
    }

    const activePaintOverlay = !!(
      (this.airOverlay && this.airOverlay.active && this.airOverlay.tex) ||
      (this.fluidOverlay && this.fluidOverlay.active && this.fluidOverlay.tex) ||
      (this.smudgeOverlay && this.smudgeOverlay.active && this.smudgeOverlay.tex) ||
      (engine.isDrawing && !engine._gizmoDrag && !engine.isDraggingPin)
    );

    let bgKey = '';
    let canUseFloatingCache = false;
    const surfMgr = engine.surfaceManager;
    if (hasFloatingSel && !activePaintOverlay) {
      const surfStateKey = surfMgr
        ? `${surfMgr.isActive ? 1 : 0},${surfMgr.presetId || ''},${surfMgr.bgOpacity || 0},${surfMgr.scale || 0},${surfMgr.seed || 0},${surfMgr.biomeMix || 0},${surfMgr.patchMix || 0},${surfMgr.version || 0}`
        : '0';
      let layerVisSig = '';
      for (let l = 0; l < LAYERS_COUNT; l++) {
        const ls = engine.layerSettings[l];
        const vis = !ls || ls.visible ? '1' : '0';
        const op = ls && ls.opacity !== undefined ? Math.round(ls.opacity * 100) : 100;
        const bw = ls && ls.bw ? '1' : '0';
        layerVisSig += `${vis}:${op}:${bw};`;
      }
      const layerOrderSig = (engine.getLayerOrder ? engine.getLayerOrder() : (engine.layerOrder || [0, 1, 2, 3])).join(',');
      let refSig = '0';
      if (engine.referenceImages && engine.referenceImages.length > 0) {
        const refs = engine.referenceImages;
        refSig = `${refs.length}:${engine.selectedRefIndex}`;
        for (let i = 0; i < refs.length; i++) {
          const r = refs[i];
          refSig += `;${r.x},${r.y},${r.scale},${r.rotation},${r.opacity},${r.mirrorX ? 1 : 0},${r.mirrorY ? 1 : 0},${r.gpuDirty ? 1 : 0},${r.img && r.img.complete ? 1 : 0}`;
        }
      }
      bgKey = `${targetW}x${targetH}|${viewW}x${viewH}|${px},${py},${zoom},${cosR.toFixed(6)},${sinR.toFixed(6)},${isMirrored}|${engine.isStatic ? 1 : 0},${engine.staticWidth},${engine.staticHeight}|${engine.canvasBg}|${engine.showGrid ? 1 : 0},${engine.gridPattern},${engine.gridSize},${engine.gridThickness},${engine.gridColor},${engine.gridIntensity}|${engine.activeLayer}|${engine.valueCheck ? 1 : 0}|${layerVisSig}|${layerOrderSig}|${surfStateKey}|${refSig}|${this.ccPreviewEnabled ? 1 : 0},${this.ccPreviewPaused ? 1 : 0},${this.ccPreviewLayer}|${engine.chunks.size}`;
      if (
        !this._floatingBgDirty &&
        this._floatingBgFbo &&
        this._floatingCacheW === targetW &&
        this._floatingCacheH === targetH &&
        this._floatingBgKey === bgKey
      ) {
        canUseFloatingCache = true;
      }
    }

    const renderFloatingLayer = () => {
      if (!hasFloatingSel) return;
      if (this.selectionGpu) {
        this.selectionGpu.renderFloatingSelection(engine, {
          viewW,
          viewH,
          cx,
          cy,
          px,
          py,
          zoom,
          cosR,
          sinR,
          isMirrored
        });
      } else {
        const sel = engine.floatingSelection;
        this.selectionTexture = this._createOrUpdateTexture(this.selectionTexture, sel.canvas, true);

        const selW = sel.width || sel.canvas.width;
        const selH = sel.height || sel.canvas.height;
        const pivotX = sel.x + selW * 0.5;
        const pivotY = sel.y + selH * 0.5;
        const scX = (sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1.0)) * (sel.mirrorX ? -1.0 : 1.0);
        const scY = (sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1.0)) * (sel.mirrorY ? -1.0 : 1.0);
        const rot = sel.rotation || 0;

        const activeLs = engine.layerSettings?.[engine.activeLayer];
        const layerOp = activeLs && activeLs.opacity !== undefined ? activeLs.opacity : 1.0;
        const layerBw = !!(activeLs && activeLs.bw) || !!engine.valueCheck;

        gl.useProgram(this.quadProgram);
        gl.bindVertexArray(this.vao);
        gl.uniform1i(this.quadLocs.u_mode, 1);
        gl.uniform1i(this.quadLocs.u_useSolidColor, 0);
        gl.uniform1f(this.quadLocs.u_opacity, (sel.opacity !== undefined ? sel.opacity : 1.0) * layerOp);
        gl.uniform1i(this.quadLocs.u_bw, layerBw ? 1 : 0);
        gl.uniform4f(this.quadLocs.u_rect, pivotX, pivotY, sel.canvas.width, sel.canvas.height);
        gl.uniform4f(this.quadLocs.u_localTransform, scX, scY, Math.cos(rot), Math.sin(rot));
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.selectionTexture);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.uniform1i(this.quadLocs.u_mode, 0);
        gl.uniform1i(this.quadLocs.u_bw, 0);
      }
    };

    const renderStencilOverlay = () => {
      const stMgr = engine.stencilManager;
      if (!stMgr || !stMgr.state?.overlayVisible) return;
      const stencil = stMgr.getActiveStencil();
      if (!stencil || !stencil.canvas) return;
      const { artTex } = stMgr.ensureGpuTextures(gl);
      if (!artTex) return;

      const st = stMgr.state;
      const sc = st.scale || 1;
      const sx = (st.mirrorX ? -1.0 : 1.0) * sc;
      const sy = (st.mirrorY ? -1.0 : 1.0) * sc;
      const cosL = Math.cos(st.rotation || 0);
      const sinL = Math.sin(st.rotation || 0);
      const padW = (st.shieldPad || 0) * sc;

      gl.bindVertexArray(this.vao);
      gl.useProgram(this.quadProgram);
      gl.uniform2f(this.quadLocs.u_viewport, viewW, viewH);
      gl.uniform2f(this.quadLocs.u_invDpr, viewW / targetW, viewH / targetH);
      gl.uniform2f(this.quadLocs.u_viewCenter, cx, cy);
      gl.uniform2f(this.quadLocs.u_pan, px, py);
      gl.uniform1f(this.quadLocs.u_zoom, zoom);
      gl.uniform1f(this.quadLocs.u_cosR, cosR);
      gl.uniform1f(this.quadLocs.u_sinR, sinR);
      gl.uniform1f(this.quadLocs.u_isMirrored, isMirrored);
      gl.uniform1i(this.quadLocs.u_tex, 0);
      gl.uniform4f(this.quadLocs.u_uvRect, 0, 0, 1, 1);
      gl.uniform4f(this.quadLocs.u_uvClamp, 0, 0, 1, 1);
      gl.uniform2f(this.quadLocs.u_boardHalfSize, engine.staticWidth * 0.5, engine.staticHeight * 0.5);
      gl.uniform1i(this.quadLocs.u_excludeActive, 0);
      gl.uniform1i(this.quadLocs.u_ccActive, 0);
      gl.uniform1i(this.quadLocs.u_clipToBoard, 0);
      gl.uniform1i(this.quadLocs.u_useSurfaceBg, 0);
      gl.uniform1i(this.quadLocs.u_bw, 0);
      gl.uniform1i(this.quadLocs.u_mode, 1);
      gl.enable(gl.BLEND);
      gl.blendEquation(gl.FUNC_ADD);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      const cardW = stencil.width * sc + padW * 2;
      const cardH = stencil.height * sc + padW * 2;
      const shieldAlpha = st.maskEnabled ? 0.22 : 0.08;
      gl.uniform1i(this.quadLocs.u_useSolidColor, 1);
      gl.uniform1f(this.quadLocs.u_opacity, shieldAlpha);
      gl.uniform4f(this.quadLocs.u_solidColor, 0.08, 0.1, 0.14, 1.0);
      gl.uniform4f(this.quadLocs.u_rect, st.x, st.y, cardW, cardH);
      gl.uniform4f(this.quadLocs.u_localTransform, 1.0, 1.0, cosL, sinL);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.uniform1i(this.quadLocs.u_useSolidColor, 0);
      gl.uniform1f(this.quadLocs.u_opacity, st.overlayOpacity ?? 0.5);
      gl.uniform4f(this.quadLocs.u_rect, st.x, st.y, stencil.width, stencil.height);
      gl.uniform4f(this.quadLocs.u_localTransform, sx, sy, cosL, sinL);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, artTex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.uniform1i(this.quadLocs.u_mode, 0);
    };

    const renderCameraGuides = () => {
      this._renderCameraGuides(viewW, viewH, cx, cy, px, py, zoom, cosR, sinR, isMirrored);
    };

    const renderLazyMouse = () => {
      this._renderLazyMouse(viewW, viewH, cx, cy, px, py, zoom, cosR, sinR, isMirrored);
    };

    const presentFloatingSnapshot = () => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.disable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, targetW, targetH);
      gl.bindVertexArray(this.vao);
      gl.useProgram(this._blitProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._floatingBgTex);
      gl.uniform1i(this._blitTexLoc, 0);
      gl.disable(gl.BLEND);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.enable(gl.BLEND);
      gl.blendEquation(gl.FUNC_ADD);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      if (!this.selectionGpu) {
        gl.useProgram(this.quadProgram);
        gl.uniform2f(this.quadLocs.u_viewport, viewW, viewH);
        gl.uniform2f(this.quadLocs.u_invDpr, viewW / targetW, viewH / targetH);
        gl.uniform2f(this.quadLocs.u_viewCenter, cx, cy);
        gl.uniform2f(this.quadLocs.u_pan, px, py);
        gl.uniform1f(this.quadLocs.u_zoom, zoom);
        gl.uniform1f(this.quadLocs.u_cosR, cosR);
        gl.uniform1f(this.quadLocs.u_sinR, sinR);
        gl.uniform1f(this.quadLocs.u_isMirrored, isMirrored);
        gl.uniform1i(this.quadLocs.u_tex, 0);
        gl.uniform4f(this.quadLocs.u_uvRect, 0, 0, 1, 1);
        gl.uniform4f(this.quadLocs.u_uvClamp, 0, 0, 1, 1);
        gl.uniform2f(this.quadLocs.u_boardHalfSize, engine.staticWidth * 0.5, engine.staticHeight * 0.5);
        gl.uniform1i(this.quadLocs.u_excludeActive, 0);
        gl.uniform1i(this.quadLocs.u_ccActive, 0);
        gl.uniform1i(this.quadLocs.u_clipToBoard, engine.isStatic ? 1 : 0);
      }
      renderFloatingLayer();

      if (this._floatingFgHasContent && this._floatingFgTex) {
        gl.bindVertexArray(this.vao);
        gl.useProgram(this._blitProg);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._floatingFgTex);
        gl.uniform1i(this._blitTexLoc, 0);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
      renderStencilOverlay();
      renderCameraGuides();
      renderLazyMouse();
      gl.bindVertexArray(null);
    };

    if (canUseFloatingCache) {
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      presentFloatingSnapshot();

      if (typeof gl.fenceSync === 'function' && !gl.isContextLost()) {
        while (this._frameSyncQueue.length >= 6) {
          const dropped = this._frameSyncQueue.shift();
          try { gl.deleteSync(dropped); } catch (_) {}
        }
        const frameSync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (frameSync) {
          this._frameSyncQueue.push(frameSync);
        }
        gl.flush();
      }

      if (_sumiPerf || _pm) {
        const renderDt = performance.now() - _tRender0;
        if (_sumiPerf) _sumiPerf.gpuRenderMs += renderDt;
        if (_pm) _pm.recordWork(renderDt, 'gpu_render');
      }
      return;
    }

    // Compute visible world bounds early (for frustum culling + infinite tiled surface quad)
    const c0 = engine._screenToWorld(0, 0);
    const c1 = engine._screenToWorld(viewW, 0);
    const c2 = engine._screenToWorld(0, viewH);
    const c3 = engine._screenToWorld(viewW, viewH);
    const pad = 256 / zoom;
    const viewMinX = Math.min(c0.wx, c1.wx, c2.wx, c3.wx) - pad;
    const viewMaxX = Math.max(c0.wx, c1.wx, c2.wx, c3.wx) + pad;
    const viewMinY = Math.min(c0.wy, c1.wy, c2.wy, c3.wy) - pad;
    const viewMaxY = Math.max(c0.wy, c1.wy, c2.wy, c3.wy) + pad;

    const layerOrder = engine.getLayerOrder
      ? engine.getLayerOrder()
      : Array.from({ length: LAYERS_COUNT }, (_, i) => i);
    const activeOrderIdx = layerOrder.indexOf(engine.activeLayer);
    const refLayerVisibleForCache = !engine.layerSettings[0] || engine.layerSettings[0].visible;
    const refOrderIdx = layerOrder.indexOf(0);
    const hasUpperRef = !!(
      hasFloatingSel &&
      activeOrderIdx >= 0 &&
      refOrderIdx > activeOrderIdx &&
      refLayerVisibleForCache &&
      engine.referenceImages.length > 0
    );

    // 5a. Gather visible chunks up front so we know if upper overlay FBO is needed
    const visibleChunks = [];
    let hasUpperChunks = hasUpperRef;
    engine.chunks.forEach(chunk => {
      const wx = engine.isStatic ? -engine.staticWidth * 0.5 : chunk.cx * engine.chunkSize;
      const wy = engine.isStatic ? -engine.staticHeight * 0.5 : chunk.cy * engine.chunkSize;
      const cw = chunk.width;
      const ch = chunk.height;

      if (wx + cw >= viewMinX && wx <= viewMaxX && wy + ch >= viewMinY && wy <= viewMaxY) {
        visibleChunks.push({ chunk, wx, wy, cw, ch });
        if (hasFloatingSel && !hasUpperChunks && activeOrderIdx >= 0) {
          for (let oi = activeOrderIdx + 1; oi < layerOrder.length; oi++) {
            const l = layerOrder[oi];
            if (l <= 0) continue;
            if (engine.layerSettings[l] && !engine.layerSettings[l].visible) continue;
            const empty = chunk.isEmpty && chunk.isEmpty[l] && !(chunk.gpuDirty && chunk.gpuDirty[l]);
            if (!empty || (chunk.gpuTextures && chunk.gpuTextures[l])) {
              hasUpperChunks = true;
              break;
            }
          }
        }
      }
    });

    const captureFloatingCache = (
      hasFloatingSel &&
      !activePaintOverlay &&
      this._ensureFloatingTarget(targetW, targetH, hasUpperChunks)
    );

    // Bind destination framebuffer: offscreen backdrop FBO if capturing, else screen
    gl.bindFramebuffer(gl.FRAMEBUFFER, captureFloatingCache ? this._floatingBgFbo : null);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.activeTexture(gl.TEXTURE0);
    gl.viewport(0, 0, targetW, targetH);

    const globalValueCheck = !!engine.valueCheck;

    // 1. Clear Desk / Infinite Canvas Background
    const bgRgb = parseHexColor(engine.canvasBg || '#ffffff');
    if (engine.isStatic) {
      gl.clearColor(24 / 255, 24 / 255, 28 / 255, 1.0);
    } else if (globalValueCheck) {
      const bgLum = bgRgb[0] * 0.2126 + bgRgb[1] * 0.7152 + bgRgb[2] * 0.0722;
      gl.clearColor(bgLum, bgLum, bgLum, 1.0);
    } else {
      gl.clearColor(bgRgb[0], bgRgb[1], bgRgb[2], 1.0);
    }
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.bindVertexArray(this.vao);
    gl.useProgram(this.quadProgram);

    gl.uniform2f(this.quadLocs.u_viewport, viewW, viewH);
    gl.uniform2f(this.quadLocs.u_invDpr, viewW / targetW, viewH / targetH);
    gl.uniform2f(this.quadLocs.u_viewCenter, cx, cy);
    gl.uniform2f(this.quadLocs.u_pan, px, py);
    gl.uniform1f(this.quadLocs.u_zoom, zoom);
    gl.uniform1f(this.quadLocs.u_cosR, cosR);
    gl.uniform1f(this.quadLocs.u_sinR, sinR);
    gl.uniform1f(this.quadLocs.u_isMirrored, isMirrored);
    gl.uniform1i(this.quadLocs.u_tex, 0);
    gl.uniform4f(this.quadLocs.u_uvRect, 0, 0, 1, 1);
    gl.uniform4f(this.quadLocs.u_uvClamp, 0, 0, 1, 1);
    gl.uniform2f(this.quadLocs.u_boardHalfSize, engine.staticWidth * 0.5, engine.staticHeight * 0.5);
    gl.uniform1i(this.quadLocs.u_excludeActive, 0);
    gl.uniform1i(this.quadLocs.u_ccActive, 0);
    gl.uniform1i(this.quadLocs.u_ccLut, 1);
    gl.uniform1f(this.quadLocs.u_ccLutSize, this.ccLutSize || 21);
    gl.uniform1i(this.quadLocs.u_bw, globalValueCheck ? 1 : 0);

    // Resolve cached tiled surface GPU texture (0 allocations during painting)
    const surfUniforms = surfMgr ? surfMgr.getShaderUniforms() : { active: false };
    const surfTexPair = surfUniforms.active ? surfMgr.ensureGpuTextures(gl) : { colorTex: null, mapTex: null };
    const hasSurfaceBg = !!(surfUniforms.active && surfTexPair.colorTex && surfUniforms.bgOpacity > 0.005);

    gl.uniform1i(this.quadLocs.u_useSurfaceBg, 0);
    gl.uniform1i(this.quadLocs.u_surfaceColorTex, 2);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, hasSurfaceBg ? surfTexPair.colorTex : getDummySurfaceArrayTex(gl));
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1f(this.quadLocs.u_surfaceInvScale, surfUniforms.invScale || (1.0 / 320.0));
    gl.uniform1f(this.quadLocs.u_surfaceBgOpacity, surfUniforms.bgOpacity || 0.0);
    gl.uniform1f(this.quadLocs.u_surfaceBiomeMix, surfUniforms.biomeMix ?? 0.88);
    gl.uniform1f(this.quadLocs.u_surfaceAllowRotate, surfUniforms.allowRotate ?? 1.0);
    gl.uniform1f(this.quadLocs.u_surfaceScaleSpread, surfUniforms.scaleSpread ?? 1.0);
    gl.uniform1f(this.quadLocs.u_surfacePatchMix, surfUniforms.patchMix ?? 0.58);
    gl.uniform1f(this.quadLocs.u_surfaceSeed, surfUniforms.seed ?? 1337);
    gl.uniform1f(this.quadLocs.u_surfaceDebrisOffMask, surfUniforms.debrisOffMask ?? 0.0);

    // 2. Static Mode: Drop Shadow, Brutalist Border, and Paper/Material Surface
    //    Infinite Mode: Full-viewport tiled material quad (if active & visible)
    if (engine.isStatic) {
      const halfW = engine.staticWidth * 0.5;
      const halfH = engine.staticHeight * 0.5;
      const minBoardDim = Math.max(64.0, Math.min(engine.staticWidth, engine.staticHeight));
      const maxWorldBorder = Math.max(4.0, minBoardDim * 0.004);
      const maxWorldShadow = Math.max(12.0, minBoardDim * 0.012);
      const borderW = Math.max(1.0 / zoom, Math.min(maxWorldBorder, 3.0 / zoom));
      const shadowOffset = Math.min(maxWorldShadow, 14.0 / zoom);

      gl.uniform1i(this.quadLocs.u_mode, 0);
      gl.uniform1i(this.quadLocs.u_useSolidColor, 1);
      gl.uniform1f(this.quadLocs.u_opacity, 1.0);
      gl.uniform1i(this.quadLocs.u_clipToBoard, 0);

      // Shadow
      gl.uniform4f(this.quadLocs.u_solidColor, 0, 0, 0, 1);
      gl.uniform4f(
        this.quadLocs.u_rect,
        -halfW - borderW + shadowOffset,
        -halfH - borderW + shadowOffset,
        engine.staticWidth + borderW * 2.0,
        engine.staticHeight + borderW * 2.0
      );
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      // Black Outline
      gl.uniform4f(
        this.quadLocs.u_rect,
        -halfW - borderW,
        -halfH - borderW,
        engine.staticWidth + borderW * 2.0,
        engine.staticHeight + borderW * 2.0
      );
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      // Paper / Material Surface
      gl.uniform4f(this.quadLocs.u_solidColor, bgRgb[0], bgRgb[1], bgRgb[2], 1.0);
      if (hasSurfaceBg) {
        gl.uniform1i(this.quadLocs.u_useSurfaceBg, 1);
      }
      gl.uniform4f(this.quadLocs.u_rect, -halfW, -halfH, engine.staticWidth, engine.staticHeight);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.uniform1i(this.quadLocs.u_useSurfaceBg, 0);
    } else if (hasSurfaceBg) {
      gl.uniform1i(this.quadLocs.u_mode, 0);
      gl.uniform1i(this.quadLocs.u_useSolidColor, 1);
      gl.uniform1i(this.quadLocs.u_useSurfaceBg, 1);
      gl.uniform1f(this.quadLocs.u_opacity, 1.0);
      gl.uniform1i(this.quadLocs.u_clipToBoard, 0);
      gl.uniform4f(this.quadLocs.u_solidColor, bgRgb[0], bgRgb[1], bgRgb[2], 1.0);
      gl.uniform4f(this.quadLocs.u_rect, viewMinX, viewMinY, viewMaxX - viewMinX, viewMaxY - viewMinY);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.uniform1i(this.quadLocs.u_useSurfaceBg, 0);
    }

    // 3. Procedural World-Space Grid Shader (if visible)
    if (engine.showGrid && zoom > 0.01) {
      gl.useProgram(this.gridProgram);
      gl.uniform2f(this.gridLocs.u_viewport, viewW, viewH);
      gl.uniform2f(this.gridLocs.u_viewCenter, cx, cy);
      gl.uniform2f(this.gridLocs.u_pan, px, py);
      gl.uniform1f(this.gridLocs.u_zoom, zoom);
      gl.uniform1f(this.gridLocs.u_cosR, cosR);
      gl.uniform1f(this.gridLocs.u_sinR, sinR);
      gl.uniform1f(this.gridLocs.u_isMirrored, isMirrored);
      gl.uniform1f(this.gridLocs.u_gridSize, engine.gridSize || 20);
      gl.uniform1f(this.gridLocs.u_gridThickness, engine.gridThickness !== undefined ? engine.gridThickness : 2);

      const gRgb = parseHexColor(engine.gridColor || '#cccccc');
      const gInt = engine.gridIntensity !== undefined ? engine.gridIntensity : 1.0;
      gl.uniform4f(this.gridLocs.u_gridColor, gRgb[0], gRgb[1], gRgb[2], gInt);

      let pat = 0;
      if (engine.gridPattern === 'lines') pat = 1;
      else if (engine.gridPattern === 'squares') pat = 2;
      else if (engine.gridPattern === 'crosses') pat = 3;
      gl.uniform1i(this.gridLocs.u_pattern, pat);
      gl.uniform1i(this.gridLocs.u_clipToBoard, engine.isStatic ? 1 : 0);
      gl.uniform2f(this.gridLocs.u_boardHalfSize, engine.staticWidth * 0.5, engine.staticHeight * 0.5);
      gl.uniform1i(this.gridLocs.u_bw, globalValueCheck ? 1 : 0);

      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.useProgram(this.quadProgram);
    }

    // 4 & 5. Render Reference Layer (0) and Paint Layers (1..3) in bottom-to-top layerOrder
    let switchedToFgFbo = false;
    let drewFgLayer = false;

    for (let oi = 0; oi < layerOrder.length; oi++) {
      const layer = layerOrder[oi];
      if (captureFloatingCache && activeOrderIdx >= 0 && oi > activeOrderIdx) {
        if (!hasUpperChunks) break;
        if (!switchedToFgFbo) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, this._floatingFgFbo);
          gl.viewport(0, 0, targetW, targetH);
          gl.clearColor(0, 0, 0, 0);
          gl.clear(gl.COLOR_BUFFER_BIT);
          switchedToFgFbo = true;
        }
      }

      const layerSettings = engine.layerSettings[layer];
      if (layerSettings && !layerSettings.visible) {
        continue;
      }
      const layerOpacity = (layerSettings && layerSettings.opacity !== undefined) ? layerSettings.opacity : 1.0;
      const layerBw = !!(layerSettings && layerSettings.bw) || globalValueCheck;
      if (layerOpacity <= 0.0005 && !(layer === engine.activeLayer && (engine.isDrawing || hasFloatingSel))) {
        continue;
      }

      if (layer === 0) {
        if (engine.referenceImages.length > 0) {
          gl.uniform1i(this.quadLocs.u_mode, 1);
          gl.uniform1i(this.quadLocs.u_clipToBoard, 0);
          gl.uniform1i(this.quadLocs.u_excludeActive, 0);
          gl.uniform1i(this.quadLocs.u_ccActive, 0);

          for (let i = 0; i < engine.referenceImages.length; i++) {
            const ref = engine.referenceImages[i];
            if (!ref.img || !ref.img.complete || !ref.img.width) continue;

            const imgW = ref.img.width;
            const imgH = ref.img.height;
            const halfDiag = Math.hypot(imgW, imgH) * (ref.scale || 1) * 0.5;

            if (
              ref.x + halfDiag < viewMinX ||
              ref.x - halfDiag > viewMaxX ||
              ref.y + halfDiag < viewMinY ||
              ref.y - halfDiag > viewMaxY
            ) {
              continue;
            }

            if (!ref.gpuTexture || ref.gpuDirty) {
              ref.gpuTexture = this._createOrUpdateTexture(ref.gpuTexture, ref.img, true);
              ref.gpuDirty = false;
            }

            const sc = ref.scale || 1.0;
            const sx = (ref.mirrorX ? -1.0 : 1.0) * sc;
            const sy = (ref.mirrorY ? -1.0 : 1.0) * sc;
            const cosL = Math.cos(ref.rotation || 0);
            const sinL = Math.sin(ref.rotation || 0);

            if (switchedToFgFbo) drewFgLayer = true;

            // Selected reference outline (outward border only, no interior fill)
            if (i === engine.selectedRefIndex) {
              const borderScreenPx = 2.5;
              const padLocal = borderScreenPx / Math.max(1e-4, zoom * sc);
              const boxW = imgW + padLocal * 2.0;
              const boxH = imgH + padLocal * 2.0;
              const padU = padLocal / boxW;
              const padV = padLocal / boxH;
              gl.uniform1i(this.quadLocs.u_useSolidColor, 2);
              gl.uniform1f(this.quadLocs.u_opacity, 0.9);
              gl.uniform1i(this.quadLocs.u_bw, 0);
              gl.uniform4f(this.quadLocs.u_solidColor, 0.95, 0.78, 0.35, 1.0);
              gl.uniform4f(this.quadLocs.u_uvRect, 0, 0, 1, 1);
              gl.uniform4f(this.quadLocs.u_uvClamp, padU, padV, 1.0 - padU, 1.0 - padV);
              gl.uniform4f(this.quadLocs.u_rect, ref.x, ref.y, boxW, boxH);
              gl.uniform4f(this.quadLocs.u_localTransform, sx, sy, cosL, sinL);
              gl.drawArrays(gl.TRIANGLES, 0, 6);
              gl.uniform4f(this.quadLocs.u_uvClamp, 0, 0, 1, 1);
            }

            gl.uniform1i(this.quadLocs.u_useSolidColor, 0);
            gl.uniform1f(this.quadLocs.u_opacity, (ref.opacity !== undefined ? ref.opacity : 1.0) * layerOpacity);
            gl.uniform1i(this.quadLocs.u_bw, layerBw ? 1 : 0);
            gl.uniform4f(this.quadLocs.u_rect, ref.x, ref.y, imgW, imgH);
            gl.uniform4f(this.quadLocs.u_localTransform, sx, sy, cosL, sinL);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, ref.gpuTexture);
            gl.drawArrays(gl.TRIANGLES, 0, 6);
          }

          gl.uniform1i(this.quadLocs.u_mode, 0);
          gl.uniform1i(this.quadLocs.u_useSolidColor, 0);
          gl.uniform1i(this.quadLocs.u_bw, 0);
          gl.uniform1i(this.quadLocs.u_clipToBoard, engine.isStatic ? 1 : 0);
        }
        continue;
      }

      gl.uniform1i(this.quadLocs.u_mode, 0);
      gl.uniform1i(this.quadLocs.u_useSolidColor, 0);
      gl.uniform1i(this.quadLocs.u_clipToBoard, engine.isStatic ? 1 : 0);
      gl.uniform1f(this.quadLocs.u_opacity, layerOpacity);
      gl.uniform1i(this.quadLocs.u_bw, layerBw ? 1 : 0);

      const activeOverlay = (layer === engine.activeLayer)
        ? (this.airOverlay && this.airOverlay.active && this.airOverlay.tex ? this.airOverlay
          : (this.fluidOverlay && this.fluidOverlay.active && this.fluidOverlay.tex ? this.fluidOverlay
            : (this.smudgeOverlay && this.smudgeOverlay.active && this.smudgeOverlay.tex ? this.smudgeOverlay : null)))
        : null;
      const exX = activeOverlay ? (activeOverlay.exX ?? activeOverlay.x) : 0;
      const exY = activeOverlay ? (activeOverlay.exY ?? activeOverlay.y) : 0;
      const exW = activeOverlay ? (activeOverlay.exW ?? activeOverlay.w) : 0;
      const exH = activeOverlay ? (activeOverlay.exH ?? activeOverlay.h) : 0;

      if (activeOverlay) {
        gl.uniform1i(this.quadLocs.u_excludeActive, 1);
        gl.uniform4f(this.quadLocs.u_excludeRect, exX, exY, exX + exW, exY + exH);
      } else {
        gl.uniform1i(this.quadLocs.u_excludeActive, 0);
      }

      const useCC = !!(this.ccPreviewEnabled && !this.ccPreviewPaused && this.ccLutTex && layer === this.ccPreviewLayer);
      if (useCC) {
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.ccLutTex);
        gl.uniform1i(this.quadLocs.u_ccActive, 1);
        gl.activeTexture(gl.TEXTURE0);
      }

      for (let i = 0; i < visibleChunks.length; i++) {
        const { chunk, wx, wy, cw, ch } = visibleChunks[i];
        if (!chunk.gpuTextures) {
          chunk.gpuTextures = new Array(LAYERS_COUNT).fill(null);
        }
        if (!chunk.gpuDirty) {
          chunk.gpuDirty = new Array(LAYERS_COUNT).fill(true);
        }

        const isEmpty = chunk.isEmpty && chunk.isEmpty[layer] && !chunk.gpuDirty[layer];
        if (isEmpty && !chunk.gpuTextures[layer]) continue;

        if (chunk.gpuDirty[layer] && chunk.isEmpty && chunk.isEmpty[layer]) {
          if (chunk.gpuTextures[layer]) {
            gl.deleteTexture(chunk.gpuTextures[layer]);
            chunk.gpuTextures[layer] = null;
          }
          chunk.gpuDirty[layer] = false;
          if (chunk.gpuDirtyRects) chunk.gpuDirtyRects[layer] = null;
          continue;
        }

        if (chunk.gpuDirty[layer] || !chunk.gpuTextures[layer]) {
          const srcCv = chunk.canvases[layer];
          const srcCtx = chunk.ctxs ? chunk.ctxs[layer] : null;
          const existingTex = chunk.gpuTextures[layer];
          const dr = chunk.gpuDirtyRects ? chunk.gpuDirtyRects[layer] : null;
          let didPartial = false;

          if (
            chunk.gpuDirty[layer] &&
            existingTex &&
            dr &&
            srcCv &&
            srcCtx &&
            existingTex._texW === srcCv.width &&
            existingTex._texH === srcCv.height
          ) {
            const rx = Math.max(0, Math.floor(dr.minX));
            const ry = Math.max(0, Math.floor(dr.minY));
            const rx2 = Math.min(srcCv.width, Math.ceil(dr.maxX));
            const ry2 = Math.min(srcCv.height, Math.ceil(dr.maxY));
            const rw = rx2 - rx;
            const rh = ry2 - ry;
            if (rw > 0 && rh > 0 && (rw * rh) < (srcCv.width * srcCv.height * 0.55)) {
              const imgData = srcCtx.getImageData(rx, ry, rw, rh);
              gl.bindTexture(gl.TEXTURE_2D, existingTex);
              gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
              gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
              gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
              gl.texSubImage2D(gl.TEXTURE_2D, 0, rx, ry, rw, rh, gl.RGBA, gl.UNSIGNED_BYTE, imgData.data);
              didPartial = true;
            }
          }

          if (!didPartial) {
            chunk.gpuTextures[layer] = this._createOrUpdateTexture(
              existingTex,
              srcCv,
              true
            );
          }
          chunk.gpuDirty[layer] = false;
          if (chunk.gpuDirtyRects) chunk.gpuDirtyRects[layer] = null;
        }

        if (switchedToFgFbo) drewFgLayer = true;
        gl.uniform4f(this.quadLocs.u_rect, wx, wy, cw, ch);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, chunk.gpuTextures[layer]);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }

      if (useCC) {
        gl.uniform1i(this.quadLocs.u_ccActive, 0);
      }

      if (activeOverlay) {
        gl.uniform1i(this.quadLocs.u_excludeActive, 2);
        gl.uniform4f(this.quadLocs.u_excludeRect, exX, exY, exX + exW, exY + exH);
        gl.uniform4f(
          this.quadLocs.u_uvClamp,
          activeOverlay.uMin ?? 0,
          activeOverlay.vMin ?? 0,
          activeOverlay.uMax ?? 1,
          activeOverlay.vMax ?? 1
        );
        gl.uniform4f(
          this.quadLocs.u_uvRect,
          activeOverlay.u0 ?? 0,
          activeOverlay.v0 ?? 0,
          activeOverlay.uw ?? 1,
          activeOverlay.vh ?? 1
        );
        gl.uniform4f(
          this.quadLocs.u_rect,
          activeOverlay.x,
          activeOverlay.y,
          activeOverlay.w,
          activeOverlay.h
        );
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, activeOverlay.tex);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.uniform1i(this.quadLocs.u_excludeActive, 0);
        gl.uniform4f(this.quadLocs.u_uvRect, 0, 0, 1, 1);
      }

      // Render active strokeCanvas immediately above activeLayer
      if (layer === engine.activeLayer && engine.isDrawing) {
        const strokeOpacity = engine.brush.type === TOOLS.AIR ? 1.0 : (engine.brush.opacity ?? 1.0);
        gl.uniform1f(this.quadLocs.u_opacity, strokeOpacity * layerOpacity);

        for (let i = 0; i < visibleChunks.length; i++) {
          const { chunk, wx, wy, cw, ch } = visibleChunks[i];
          if (!chunk.strokeCanvas || !chunk.gpuStrokeActive) continue;

          if (chunk.gpuStrokeDirty || !chunk.gpuStrokeTexture) {
            if (!chunk.gpuStrokeTexture || chunk.gpuStrokeFullUpload || !chunk.gpuStrokeDirtyRect) {
              chunk.gpuStrokeTexture = this._createOrUpdateTexture(
                chunk.gpuStrokeTexture,
                chunk.strokeCanvas,
                true
              );
              chunk.gpuStrokeNeedsClear = false;
            } else {
              if (chunk.gpuStrokeNeedsClear) {
                this._clearTexture(chunk.gpuStrokeTexture);
                chunk.gpuStrokeNeedsClear = false;
              }
              const r = chunk.gpuStrokeDirtyRect;
              const cwPx = chunk.strokeCanvas.width;
              const chPx = chunk.strokeCanvas.height;
              const rx = Math.max(0, Math.floor(r.minX));
              const ry = Math.max(0, Math.floor(r.minY));
              const rx2 = Math.min(cwPx, Math.ceil(r.maxX));
              const ry2 = Math.min(chPx, Math.ceil(r.maxY));
              const rw = rx2 - rx;
              const rh = ry2 - ry;
              if (rw > 0 && rh > 0) {
                const imgData = chunk.strokeCtx.getImageData(rx, ry, rw, rh);
                gl.bindTexture(gl.TEXTURE_2D, chunk.gpuStrokeTexture);
                gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
                gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
                gl.texSubImage2D(gl.TEXTURE_2D, 0, rx, ry, rw, rh, gl.RGBA, gl.UNSIGNED_BYTE, imgData.data);
              }
            }
            chunk.gpuStrokeDirty = false;
            chunk.gpuStrokeFullUpload = false;
            chunk.gpuStrokeDirtyRect = null;
          }

          gl.uniform4f(this.quadLocs.u_rect, wx, wy, cw, ch);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, chunk.gpuStrokeTexture);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
        }
      }

      // Render Floating Selection immediately above activeLayer when drawing straight to screen
      if (!captureFloatingCache && layer === engine.activeLayer && hasFloatingSel) {
        renderFloatingLayer();
        gl.useProgram(this.quadProgram);
        gl.bindVertexArray(this.vao);
      }
    }
    gl.uniform1i(this.quadLocs.u_bw, 0);

    if (captureFloatingCache) {
      this._floatingFgHasContent = drewFgLayer;
      this._floatingBgDirty = false;
      this._floatingBgKey = bgKey;
      presentFloatingSnapshot();
    } else {
      renderStencilOverlay();
      renderCameraGuides();
      renderLazyMouse();
      gl.bindVertexArray(null);
    }

    if (typeof gl.fenceSync === 'function' && !gl.isContextLost()) {
      while (this._frameSyncQueue.length >= 6) {
        const dropped = this._frameSyncQueue.shift();
        try { gl.deleteSync(dropped); } catch (_) {}
      }
      const frameSync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (frameSync) {
        this._frameSyncQueue.push(frameSync);
      }
      gl.flush();
    }

    if (_sumiPerf || _pm) {
      const renderDt = performance.now() - _tRender0;
      if (_sumiPerf) _sumiPerf.gpuRenderMs += renderDt;
      if (_pm) _pm.recordWork(renderDt, 'gpu_render');
    }
  }
}
