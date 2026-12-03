import { LAYERS_COUNT, TOOLS } from '../constants.js';
import { GLSL_SURFACE_BIOME_SAMPLER, getDummySurfaceArrayTex } from './canvasSurfaceGpu.js';
import { SelectionGpuRenderer } from '../tools/selectionGpu.js';
import {
  getCachedSelectionBounds,
  getCachedSelectionMaskTile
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
        vec3 finalBg = mix(baseBg, tinted, u_surfaceBgOpacity);
        outColor = vec4(clamp(finalBg, 0.0, 1.0), 1.0);
    } else if (u_useSolidColor == 1) {
        outColor = vec4(u_solidColor.rgb * u_solidColor.a * u_opacity, u_solidColor.a * u_opacity);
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
    outColor = vec4(u_gridColor.rgb * finalA, finalA);
}
`;

const LIQUIFY_CURSOR_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_unitPos;

uniform vec2 u_viewport;
uniform vec4 u_cursorRect;   // [leftCss, topCss, widthCss, heightCss]
uniform vec2 u_cursorCenter; // [mxCss, myCss]

out vec2 v_localPos;

void main() {
    vec2 screenPos = u_cursorRect.xy + a_unitPos * u_cursorRect.zw;
    v_localPos = screenPos - u_cursorCenter;
    vec2 clipPos = vec2(
        (screenPos.x / u_viewport.x) * 2.0 - 1.0,
        1.0 - (screenPos.y / u_viewport.y) * 2.0
    );
    gl_Position = vec4(clipPos, 0.0, 1.0);
}
`;

const LIQUIFY_CURSOR_FS = `#version 300 es
precision highp float;

in vec2 v_localPos;

uniform float u_cursorRadius;
uniform float u_falloff;

out vec4 outColor;

void main() {
    float outerR = max(2.0, u_cursorRadius);
    float r = length(v_localPos);

    // Outer solid circle at full brush radius
    float dOuter = abs(r - outerR);
    float darkOuter = 1.0 - smoothstep(0.95, 1.65, dOuter);
    float whiteOuter = 1.0 - smoothstep(0.35, 1.05, dOuter);

    // Inner dashed plateau circle showing hard-edge vs falloff zone
    float rInnerRatio = clamp(1.0 - clamp(u_falloff, 0.0, 1.0), 0.0, 1.0);
    float innerR = (rInnerRatio >= 0.96) ? max(1.0, outerR - 3.5) : (outerR * rInnerRatio);

    float darkInner = 0.0;
    float whiteInner = 0.0;
    if (innerR >= 5.0) {
        float dInner = abs(r - innerR);
        float circum = 6.2831853 * innerR;
        float dashCount = max(8.0, floor(circum / 11.0));
        float dashPeriod = circum / dashCount;
        float ang = atan(v_localPos.y, v_localPos.x) + 3.14159265;
        float sArc = fract((ang / 6.2831853) * dashCount) * dashPeriod;
        float signedArcD = abs(sArc - dashPeriod * 0.5) - dashPeriod * 0.27;
        float dDash2D = length(vec2(max(0.0, signedArcD), dInner));
        darkInner = 1.0 - smoothstep(0.95, 1.65, dDash2D);
        whiteInner = 1.0 - smoothstep(0.35, 1.05, dDash2D);
    }

    // Center "+" crosshair
    float dH = length(vec2(max(0.0, abs(v_localPos.x) - 4.5), abs(v_localPos.y)));
    float dV = length(vec2(abs(v_localPos.x), max(0.0, abs(v_localPos.y) - 4.5)));
    float dCross = min(dH, dV);
    float darkCross = 1.0 - smoothstep(0.95, 1.65, dCross);
    float whiteCross = 1.0 - smoothstep(0.35, 1.05, dCross);

    float totalDark = max(darkOuter, max(darkInner, darkCross)) * 0.65;
    float totalWhite = max(whiteOuter, max(whiteInner, whiteCross));
    float a = clamp(max(totalDark, totalWhite), 0.0, 1.0);
    if (a <= 0.002) {
        discard;
    }

    vec3 rgb = mix(vec3(0.06), vec3(0.98), clamp(totalWhite, 0.0, 1.0));
    outColor = vec4(rgb * a, a);
}
`;

const BRUSH_CURSOR_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_unitPos;

uniform vec2 u_viewport;
uniform vec4 u_cursorRect;   // [leftCss, topCss, widthCss, heightCss]
uniform vec2 u_cursorCenter; // [mxCss, myCss]

out vec2 v_localPos;

void main() {
    vec2 screenPos = u_cursorRect.xy + a_unitPos * u_cursorRect.zw;
    v_localPos = screenPos - u_cursorCenter;
    vec2 clipPos = vec2(
        (screenPos.x / u_viewport.x) * 2.0 - 1.0,
        1.0 - (screenPos.y / u_viewport.y) * 2.0
    );
    gl_Position = vec4(clipPos, 0.0, 1.0);
}
`;

const BRUSH_CURSOR_FS = `#version 300 es
precision highp float;

in vec2 v_localPos;

uniform int u_mode;         // 0 = tip texture, 1 = procedural shape (ellipse/rect)
uniform vec2 u_size;        // [wCss, hCss]
uniform float u_cosA;       // cos(angle)
uniform float u_sinA;       // sin(angle)
uniform float u_mirrored;   // 0.0 or 1.0

uniform sampler2D u_tex;
uniform int u_precolored;   // 1 = precolored contour canvas, 0 = tint via tex.a
uniform vec4 u_tintColor;   // straight rgba

uniform int u_isRect;       // 0 = ellipse/circle, 1 = rect/square
uniform int u_isDashed;     // 0 = solid border, 1 = dashed border
uniform vec4 u_fillColor;   // straight rgba
uniform vec4 u_borderColor; // straight rgba
uniform float u_borderWidth;

out vec4 outColor;

void main() {
    vec2 p = vec2(
        v_localPos.x * u_cosA + v_localPos.y * u_sinA,
        -v_localPos.x * u_sinA + v_localPos.y * u_cosA
    );
    if (u_mirrored > 0.5) {
        p.x = -p.x;
    }

    if (u_mode == 0) {
        vec2 uv = p / max(vec2(1.0), u_size) + 0.5;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
            discard;
        }
        vec4 texel = texture(u_tex, uv);
        if (u_precolored == 1) {
            if (texel.a <= 0.002) discard;
            outColor = texel;
        } else {
            float a = texel.a * u_tintColor.a;
            if (a <= 0.002) discard;
            outColor = vec4(u_tintColor.rgb * a, a);
        }
        return;
    }

    vec2 halfSz = max(vec2(0.75), u_size * 0.5);
    float sd;
    float dStroke;

    if (u_isRect == 1) {
        vec2 q = abs(p) - halfSz;
        sd = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
        if (u_isDashed == 1) {
            float w = halfSz.x * 2.0;
            float h = halfSz.y * 2.0;
            float perim = 2.0 * (w + h);
            float dashCount = max(4.0, floor(perim / 10.0));
            float period = perim / dashCount;
            float arc;
            if (abs(p.y) * halfSz.x >= abs(p.x) * halfSz.y) {
                arc = (p.y < 0.0) ? (p.x + halfSz.x) : (w + h + (halfSz.x - p.x));
            } else {
                arc = (p.x >= 0.0) ? (w + (p.y + halfSz.y)) : (2.0 * w + h + (halfSz.y - p.y));
            }
            float sArc = fract(arc / period) * period;
            float dArc = abs(sArc - period * 0.5) - period * 0.27;
            dStroke = length(vec2(max(0.0, dArc), abs(sd)));
        } else {
            dStroke = abs(sd);
        }
    } else {
        vec2 ap = abs(p) / halfSz;
        float lenAp = length(ap);
        if (lenAp < 0.0001) {
            sd = -min(halfSz.x, halfSz.y);
        } else {
            float gradLen = length(ap / halfSz);
            sd = ((lenAp - 1.0) * lenAp) / max(1e-5, gradLen);
        }
        if (u_isDashed == 1) {
            float circum = 3.14159265 * (halfSz.x + halfSz.y);
            float dashCount = max(8.0, floor(circum / 9.5));
            float period = circum / dashCount;
            float ang = atan(p.y / halfSz.y, p.x / halfSz.x) + 3.14159265;
            float sArc = fract((ang / 6.2831853) * dashCount) * period;
            float dArc = abs(sArc - period * 0.5) - period * 0.27;
            dStroke = length(vec2(max(0.0, dArc), abs(sd)));
        } else {
            dStroke = abs(sd);
        }
    }

    float fillMask = (u_fillColor.a > 0.001) ? (1.0 - smoothstep(-0.5, 0.5, sd)) : 0.0;
    float halfBW = max(0.45, u_borderWidth * 0.5);
    float borderMask = (u_borderColor.a > 0.001) ? (1.0 - smoothstep(halfBW - 0.5, halfBW + 0.5, dStroke)) : 0.0;

    vec4 fillPremul = vec4(u_fillColor.rgb * u_fillColor.a, u_fillColor.a) * fillMask;
    vec4 borderPremul = vec4(u_borderColor.rgb * u_borderColor.a, u_borderColor.a) * borderMask;
    vec4 combined = borderPremul + fillPremul * (1.0 - borderPremul.a);
    if (combined.a <= 0.002) {
        discard;
    }
    outColor = combined;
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
    this._renderPending = false;
    this._contextLost = false;
    this.selectionTexture = null;
    this.selectionGpu = new SelectionGpuRenderer(this);
    this._selTileTexMap = new Map();
    this._selCacheVer = -1;
    this._selCachePathRef = null;
    this._workSelMask = null;
    this._workSelMaskSize = 0;
    this._selMaskProg = null;
    this._selMaskLocs = null;
    this.ccLutTex = null;
    this.ccPreviewEnabled = false;
    this.ccPreviewPaused = false;
    this.ccPreviewLayer = -1;
    this.ccLutSize = 21;
    this._brushCursorTipTex = null;
    this._brushCursorTipKey = '';
    this._brushCursorTipCanvas = null;
    this._brushCursorTipValid = false;

    this.canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.supported = false;
      this._contextLost = true;
      this._renderPending = false;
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
      this._brushCursorTipTex = null;
      this._brushCursorTipKey = '';
      this._brushCursorTipCanvas = null;
      this._brushCursorTipValid = false;
      if (this.airSolver) {
        this.airSolver.active = false;
        this.airSolver.ready = false;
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
      this.sumiOverlay = null;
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

    this.selectionTexture = null;
    this.ccLutTex = null;
    this._clearFbo = null;
    this._selTileTexMap = new Map();
    this._selCacheVer = -1;
    this._selCachePathRef = null;
    this._workSelMask = null;
    this._workSelMaskSize = 0;
    this._selMaskProg = null;
    this._selMaskLocs = null;
    this.ccPreviewEnabled = false;
    this.ccPreviewPaused = false;
    this.ccPreviewLayer = -1;
    this.ccLutSize = 21;
    this._brushCursorTipTex = null;
    this._brushCursorTipKey = '';
    this._brushCursorTipCanvas = null;
    this._brushCursorTipValid = false;
    this.airSolver = null;
    this.airOverlay = null;
    this.fluidSolver = null;
    this.fluidOverlay = null;
    this.oilSolver = null;
    this.smudgeSolver = null;
    this.smudgeOverlay = null;
    this.liquifySolver = null;
    this.sumiSolver = null;
    this.sumiOverlay = null;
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
      u_surfaceDebrisInvScale: gl.getUniformLocation(this.quadProgram, 'u_surfaceDebrisInvScale'),
      u_surfaceDebrisSpread: gl.getUniformLocation(this.quadProgram, 'u_surfaceDebrisSpread'),
      u_ccLut: gl.getUniformLocation(this.quadProgram, 'u_ccLut'),
      u_ccActive: gl.getUniformLocation(this.quadProgram, 'u_ccActive'),
      u_ccLutSize: gl.getUniformLocation(this.quadProgram, 'u_ccLutSize')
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
      u_boardHalfSize: gl.getUniformLocation(this.gridProgram, 'u_boardHalfSize')
    };

    this.liquifyCursorProgram = this._createProgram(LIQUIFY_CURSOR_VS, LIQUIFY_CURSOR_FS);
    if (this.liquifyCursorProgram) {
      this.liquifyCursorLocs = {
        u_viewport: gl.getUniformLocation(this.liquifyCursorProgram, 'u_viewport'),
        u_cursorRect: gl.getUniformLocation(this.liquifyCursorProgram, 'u_cursorRect'),
        u_cursorCenter: gl.getUniformLocation(this.liquifyCursorProgram, 'u_cursorCenter'),
        u_cursorRadius: gl.getUniformLocation(this.liquifyCursorProgram, 'u_cursorRadius'),
        u_falloff: gl.getUniformLocation(this.liquifyCursorProgram, 'u_falloff')
      };
    }

    this.brushCursorProgram = this._createProgram(BRUSH_CURSOR_VS, BRUSH_CURSOR_FS);
    if (this.brushCursorProgram) {
      this.brushCursorLocs = {
        u_viewport: gl.getUniformLocation(this.brushCursorProgram, 'u_viewport'),
        u_cursorRect: gl.getUniformLocation(this.brushCursorProgram, 'u_cursorRect'),
        u_cursorCenter: gl.getUniformLocation(this.brushCursorProgram, 'u_cursorCenter'),
        u_mode: gl.getUniformLocation(this.brushCursorProgram, 'u_mode'),
        u_size: gl.getUniformLocation(this.brushCursorProgram, 'u_size'),
        u_cosA: gl.getUniformLocation(this.brushCursorProgram, 'u_cosA'),
        u_sinA: gl.getUniformLocation(this.brushCursorProgram, 'u_sinA'),
        u_mirrored: gl.getUniformLocation(this.brushCursorProgram, 'u_mirrored'),
        u_tex: gl.getUniformLocation(this.brushCursorProgram, 'u_tex'),
        u_precolored: gl.getUniformLocation(this.brushCursorProgram, 'u_precolored'),
        u_tintColor: gl.getUniformLocation(this.brushCursorProgram, 'u_tintColor'),
        u_isRect: gl.getUniformLocation(this.brushCursorProgram, 'u_isRect'),
        u_isDashed: gl.getUniformLocation(this.brushCursorProgram, 'u_isDashed'),
        u_fillColor: gl.getUniformLocation(this.brushCursorProgram, 'u_fillColor'),
        u_borderColor: gl.getUniformLocation(this.brushCursorProgram, 'u_borderColor'),
        u_borderWidth: gl.getUniformLocation(this.brushCursorProgram, 'u_borderWidth')
      };
    }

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
    gl.activeTexture(gl.TEXTURE0);
    let tex = existingTex;
    if (!tex) {
      tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, useLinear ? gl.LINEAR : gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, useLinear ? gl.LINEAR : gl.NEAREST);
    } else {
      gl.bindTexture(gl.TEXTURE_2D, tex);
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvasOrImg);
    return tex;
  }

  markChunkLayerDirty(chunk, layer) {
    if (!chunk) return;
    if (!chunk.gpuDirty) {
      chunk.gpuDirty = new Array(LAYERS_COUNT).fill(true);
    }
    chunk.gpuDirty[layer] = true;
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
    this._selCacheVer = -1;
    this._selCachePathRef = null;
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
    if (!this._workSelMask || this._workSelMaskSize !== workSize) {
      if (this._workSelMask) {
        if (this._workSelMask.fbo) gl.deleteFramebuffer(this._workSelMask.fbo);
        if (this._workSelMask.tex) gl.deleteTexture(this._workSelMask.tex);
      }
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
      this._workSelMask = { tex, fbo };
      this._workSelMaskSize = workSize;
    }
    return true;
  }

  prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, workSize = 1024) {
    if (!engine || !engine.activeSelectionPath) {
      return { mode: 'none', tex: null, rect: null };
    }
    const bounds = getCachedSelectionBounds(engine);
    if (!bounds || workX + boxW <= bounds.minX || workX >= bounds.maxX || workY + boxH <= bounds.minY || workY >= bounds.maxY) {
      return { mode: 'allOutside', tex: null, rect: null };
    }

    const ver = engine._selectionVersion || 0;
    const pathRef = engine.activeSelectionPath;
    if (ver !== this._selCacheVer || pathRef !== this._selCachePathRef) {
      this.clearSelectionMaskCache();
      this._selCacheVer = ver;
      this._selCachePathRef = pathRef;
    }

    const TILE = 256;
    const tx0 = Math.floor(workX / TILE);
    const tx1 = Math.floor((workX + boxW - 1) / TILE);
    const ty0 = Math.floor(workY / TILE);
    const ty1 = Math.floor((workY + boxH - 1) / TILE);

    let anyInside = false;
    let allInside = true;
    const tiles = [];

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
    if (allInside) {
      return { mode: 'allInside', tex: null, rect: null };
    }

    const gl = this.gl;
    if (!gl || gl.isContextLost() || !this.vao || !this._ensureWorkSelectionMaskPipeline(workSize)) {
      return { mode: 'none', tex: null, rect: null };
    }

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

    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, boxW, boxH);
    gl.viewport(0, 0, workSize, workSize);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._workSelMask.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.bindVertexArray(this.vao);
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

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindVertexArray(null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.activeTexture(gl.TEXTURE0);

    return { mode: 'mask', tex: this._workSelMask.tex, rect: [workX, workY, workSize, workSize] };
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
    this.requestRender();
  }

  disposeChunkTextures(chunk) {
    if (!this.gl || !chunk) return;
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
    this.sumiOverlay = null;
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
  }

  flushTransientResources({ aggressive = true } = {}) {
    if (!this.gl || this._contextLost || this.gl.isContextLost()) return;
    const gl = this.gl;
    this.clearSelectionMaskCache();
    if (!this.engine?.floatingSelection && this.selectionGpu) {
      this.selectionGpu.dispose();
    }
    if (!this.engine?.activeSelectionPath && this.selectionTexture) {
      gl.deleteTexture(this.selectionTexture);
      this.selectionTexture = null;
    }
    if (aggressive && !this.engine?.activeSelectionPath && this._workSelMask) {
      if (this._workSelMask.fbo) gl.deleteFramebuffer(this._workSelMask.fbo);
      if (this._workSelMask.tex) gl.deleteTexture(this._workSelMask.tex);
      this._workSelMask = null;
      this._workSelMaskSize = 0;
    }
    if (aggressive && this._brushCursorTipTex) {
      gl.deleteTexture(this._brushCursorTipTex);
      this._brushCursorTipTex = null;
      this._brushCursorTipKey = '';
      this._brushCursorTipCanvas = null;
      this._brushCursorTipValid = false;
    } else if (!this.engine?._gpuBrushCursor?.tipCanvas) {
      this._brushCursorTipCanvas = null;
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
  }

  disposeAllTextures() {
    if (!this.gl) return;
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
    if (this._workSelMask) {
      if (this._workSelMask.fbo) this.gl.deleteFramebuffer(this._workSelMask.fbo);
      if (this._workSelMask.tex) this.gl.deleteTexture(this._workSelMask.tex);
      this._workSelMask = null;
      this._workSelMaskSize = 0;
    }
    if (this._selMaskProg) {
      this.gl.deleteProgram(this._selMaskProg);
      this._selMaskProg = null;
      this._selMaskLocs = null;
    }
    if (this.selectionGpu) {
      this.selectionGpu.dispose();
    }
    if (this.ccLutTex) {
      this.gl.deleteTexture(this.ccLutTex);
      this.ccLutTex = null;
    }
    if (this._brushCursorTipTex) {
      this.gl.deleteTexture(this._brushCursorTipTex);
      this._brushCursorTipTex = null;
      this._brushCursorTipKey = '';
      this._brushCursorTipCanvas = null;
      this._brushCursorTipValid = false;
    }
    if (this.brushCursorProgram) {
      this.gl.deleteProgram(this.brushCursorProgram);
      this.brushCursorProgram = null;
      this.brushCursorLocs = null;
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
    this.sumiOverlay = null;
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
    this.requestRender();
    return true;
  }

  setColorCorrectionCompare(showOriginal) {
    this.ccPreviewPaused = !!showOriginal;
    this.requestRender();
  }

  clearColorCorrectionPreview() {
    this.ccPreviewLayer = -1;
    this.ccPreviewEnabled = false;
    this.ccPreviewPaused = false;
    this.requestRender();
  }

  requestRender() {
    if (!this.supported || this._contextLost || this._renderPending || !this.gl || this.gl.isContextLost()) return;
    this._renderPending = true;
    requestAnimationFrame(() => {
      this._renderPending = false;
      this.render();
    });
  }

  render() {
    if (!this.supported || this._contextLost || !this.gl || this.gl.isContextLost()) return;
    const gl = this.gl;
    const engine = this.engine;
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

    // Guarantee clean default screen framebuffer and compositor state regardless of tool passes
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.activeTexture(gl.TEXTURE0);
    gl.viewport(0, 0, targetW, targetH);

    // 1. Clear Desk / Infinite Canvas Background
    const bgRgb = parseHexColor(engine.canvasBg || '#ffffff');
    if (engine.isStatic) {
      // Desk dark background #18181c
      gl.clearColor(24 / 255, 24 / 255, 28 / 255, 1.0);
    } else {
      gl.clearColor(bgRgb[0], bgRgb[1], bgRgb[2], 1.0);
    }
    gl.clear(gl.COLOR_BUFFER_BIT);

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

    // Resolve cached tiled surface GPU texture (0 allocations during painting)
    const surfMgr = engine.surfaceManager;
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
    gl.uniform1f(this.quadLocs.u_surfaceDebrisInvScale, surfUniforms.debrisInvScale ?? (1.0 / 380.0));
    gl.uniform1f(this.quadLocs.u_surfaceDebrisSpread, surfUniforms.debrisSpread ?? 0.45);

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

      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.useProgram(this.quadProgram);
    }

    // 4. Render Reference Images (Layer 0)
    const refLayerVisible = !engine.layerSettings[0] || engine.layerSettings[0].visible;
    if (refLayerVisible && engine.referenceImages.length > 0) {
      gl.uniform1i(this.quadLocs.u_mode, 1);
      gl.uniform1i(this.quadLocs.u_clipToBoard, 0);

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

        // Selected reference outline
        if (i === engine.selectedRefIndex) {
          const outPad = 4.0 / zoom;
          gl.uniform1i(this.quadLocs.u_useSolidColor, 1);
          gl.uniform1f(this.quadLocs.u_opacity, 0.9);
          gl.uniform4f(this.quadLocs.u_solidColor, 0.95, 0.78, 0.35, 1.0);
          gl.uniform4f(this.quadLocs.u_rect, ref.x, ref.y, imgW + outPad / sc, imgH + outPad / sc);
          gl.uniform4f(this.quadLocs.u_localTransform, sx, sy, cosL, sinL);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
        }

        gl.uniform1i(this.quadLocs.u_useSolidColor, 0);
        gl.uniform1f(this.quadLocs.u_opacity, ref.opacity !== undefined ? ref.opacity : 1.0);
        gl.uniform4f(this.quadLocs.u_rect, ref.x, ref.y, imgW, imgH);
        gl.uniform4f(this.quadLocs.u_localTransform, sx, sy, cosL, sinL);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, ref.gpuTexture);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
    }

    // 5. Gather visible chunks for Paint Layers (1 .. LAYERS_COUNT - 1)
    const visibleChunks = [];
    engine.chunks.forEach(chunk => {
      const wx = engine.isStatic ? -engine.staticWidth * 0.5 : chunk.cx * engine.chunkSize;
      const wy = engine.isStatic ? -engine.staticHeight * 0.5 : chunk.cy * engine.chunkSize;
      const cw = chunk.width;
      const ch = chunk.height;

      if (wx + cw >= viewMinX && wx <= viewMaxX && wy + ch >= viewMinY && wy <= viewMaxY) {
        visibleChunks.push({ chunk, wx, wy, cw, ch });
      }
    });

    gl.uniform1i(this.quadLocs.u_mode, 0);
    gl.uniform1i(this.quadLocs.u_useSolidColor, 0);
    gl.uniform1i(this.quadLocs.u_clipToBoard, engine.isStatic ? 1 : 0);

    for (let layer = 1; layer < LAYERS_COUNT; layer++) {
      if (engine.layerSettings[layer] && !engine.layerSettings[layer].visible) {
        continue;
      }

      gl.uniform1f(this.quadLocs.u_opacity, 1.0);

      const activeOverlay = (layer === engine.activeLayer)
        ? (this.sumiOverlay && this.sumiOverlay.active && this.sumiOverlay.tex ? this.sumiOverlay
          : (this.airOverlay && this.airOverlay.active && this.airOverlay.tex ? this.airOverlay
            : (this.fluidOverlay && this.fluidOverlay.active && this.fluidOverlay.tex ? this.fluidOverlay
              : (this.smudgeOverlay && this.smudgeOverlay.active && this.smudgeOverlay.tex ? this.smudgeOverlay : null))))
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
          continue;
        }

        if (chunk.gpuDirty[layer] || !chunk.gpuTextures[layer]) {
          chunk.gpuTextures[layer] = this._createOrUpdateTexture(
            chunk.gpuTextures[layer],
            chunk.canvases[layer],
            true
          );
          chunk.gpuDirty[layer] = false;
        }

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
        gl.uniform1f(this.quadLocs.u_opacity, strokeOpacity);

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

      // Render Floating Selection immediately above activeLayer via cached GPU mesh shader
      if (layer === engine.activeLayer && engine.floatingSelection && (engine.floatingSelection.originalCanvas || engine.floatingSelection.canvas)) {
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

          gl.uniform1i(this.quadLocs.u_mode, 1);
          gl.uniform1f(this.quadLocs.u_opacity, sel.opacity !== undefined ? sel.opacity : 1.0);
          gl.uniform4f(this.quadLocs.u_rect, pivotX, pivotY, sel.canvas.width, sel.canvas.height);
          gl.uniform4f(this.quadLocs.u_localTransform, scX, scY, Math.cos(rot), Math.sin(rot));
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, this.selectionTexture);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
          gl.uniform1i(this.quadLocs.u_mode, 0);
        }
      }
    }

    // 6. Dual-ring dotted Liquify brush cursor overlay (zero DOM layout/box-shadow overhead)
    const lc = engine._liquifyCursor;
    if (
      this.liquifyCursorProgram &&
      lc &&
      lc.visible &&
      engine.brush.type === TOOLS.LIQUIFY &&
      !engine.isExportMode &&
      !engine.floatingSelection
    ) {
      const outerR = Math.max(2.0, lc.radiusCss || 4.0);
      const padCss = 6.0;
      const boxHalf = outerR + padCss;
      gl.useProgram(this.liquifyCursorProgram);
      gl.uniform2f(this.liquifyCursorLocs.u_viewport, viewW, viewH);
      gl.uniform4f(
        this.liquifyCursorLocs.u_cursorRect,
        lc.mx - boxHalf,
        lc.my - boxHalf,
        boxHalf * 2.0,
        boxHalf * 2.0
      );
      gl.uniform2f(this.liquifyCursorLocs.u_cursorCenter, lc.mx, lc.my);
      gl.uniform1f(this.liquifyCursorLocs.u_cursorRadius, outerR);
      gl.uniform1f(this.liquifyCursorLocs.u_falloff, lc.falloff !== undefined ? lc.falloff : 0.5);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    // 7. Zero-DOM GPU brush cursor preview (eliminates 240Hz DOM layer compositing lag)
    const bc = engine._gpuBrushCursor;
    if (
      this.brushCursorProgram &&
      bc &&
      bc.visible &&
      !engine.isExportMode &&
      !engine.floatingSelection
    ) {
      if (bc.mode === 0 && (!bc.tipCanvas || !this._isValidTexSource(bc.tipCanvas))) {
        engine._rebuildGpuBrushCursorTip?.();
      }
      const hasReadyTipSource = (bc.mode === 0 && this._isValidTexSource(bc.tipCanvas));
      if (bc.mode !== 0 || hasReadyTipSource) {
        const cw = Math.max(1.0, bc.w || 1.0);
        const ch = Math.max(1.0, bc.h || 1.0);
        const bw = bc.mode === 1 ? (bc.borderWidth || 1.0) : 0.0;
        const halfDiag = Math.hypot(cw, ch) * 0.5 + bw + 3.0;
        const ang = bc.angle || 0.0;

        gl.enable(gl.BLEND);
        gl.blendEquation(gl.FUNC_ADD);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(this.brushCursorProgram);
        gl.uniform2f(this.brushCursorLocs.u_viewport, viewW, viewH);
        gl.uniform4f(
          this.brushCursorLocs.u_cursorRect,
          bc.mx - halfDiag,
          bc.my - halfDiag,
          halfDiag * 2.0,
          halfDiag * 2.0
        );
        gl.uniform2f(this.brushCursorLocs.u_cursorCenter, bc.mx, bc.my);
        gl.uniform1i(this.brushCursorLocs.u_mode, bc.mode);
        gl.uniform2f(this.brushCursorLocs.u_size, cw, ch);
        gl.uniform1f(this.brushCursorLocs.u_cosA, Math.cos(ang));
        gl.uniform1f(this.brushCursorLocs.u_sinA, Math.sin(ang));
        gl.uniform1f(this.brushCursorLocs.u_mirrored, bc.mirrored ? 1.0 : 0.0);

        if (bc.mode === 0) {
          if (
            !this._brushCursorTipTex ||
            !this._brushCursorTipValid ||
            this._brushCursorTipKey !== bc.tipKey ||
            this._brushCursorTipCanvas !== bc.tipCanvas
          ) {
            const uploaded = this._createOrUpdateTexture(this._brushCursorTipTex, bc.tipCanvas, true);
            if (uploaded) {
              this._brushCursorTipTex = uploaded;
              this._brushCursorTipKey = bc.tipKey || '';
              this._brushCursorTipCanvas = bc.tipCanvas;
              this._brushCursorTipValid = true;
            } else {
              this._brushCursorTipValid = false;
            }
          }
          if (this._brushCursorTipTex && this._brushCursorTipValid) {
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, this._brushCursorTipTex);
            gl.uniform1i(this.brushCursorLocs.u_tex, 0);
            gl.uniform1i(this.brushCursorLocs.u_precolored, bc.precolored ? 1 : 0);
            const tr = bc.tintRgba || [1, 1, 1, 1];
            gl.uniform4f(this.brushCursorLocs.u_tintColor, tr[0], tr[1], tr[2], tr[3]);
            gl.drawArrays(gl.TRIANGLES, 0, 6);
          }
        } else if (bc.mode === 1) {
          gl.uniform1i(this.brushCursorLocs.u_isRect, bc.isRect ? 1 : 0);
          gl.uniform1i(this.brushCursorLocs.u_isDashed, bc.isDashed ? 1 : 0);
          const fc = bc.fillRgba || [0, 0, 0, 0];
          const sc = bc.borderRgba || [0, 0, 0, 0.4];
          gl.uniform4f(this.brushCursorLocs.u_fillColor, fc[0], fc[1], fc[2], fc[3]);
          gl.uniform4f(this.brushCursorLocs.u_borderColor, sc[0], sc[1], sc[2], sc[3]);
          gl.uniform1f(this.brushCursorLocs.u_borderWidth, bw);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
        }
      }
    }

    gl.bindVertexArray(null);
    if (_sumiPerf || _pm) {
      const renderDt = performance.now() - _tRender0;
      if (_sumiPerf) _sumiPerf.gpuRenderMs += renderDt;
      if (_pm) _pm.recordWork(renderDt, 'gpu_render');
    }
  }
}
