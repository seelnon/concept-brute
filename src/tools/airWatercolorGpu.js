/**
 * Zero-Overlay, Zero-Readback WebGL2 GPU Navier-Stokes Watercolor Engine
 * Architecture:
 * - No 1024x1024 sliding window (eliminates mid-stroke recentering / readPixels baking stalls).
 * - No gpuRenderer.airOverlay or u_excludeActive cutout (eliminates white GPU transition seams).
 * - Sparse 256x256 pooled GPU tiles (pig RGBA8, vel RGBA16F/RGBA8) seeded lazily from chunk.gpuTextures[layer].
 * - Pre-allocated 1024x1024 work FBOs scissor strictly to active stroke bbox, run batched segment injection,
 *   vorticity confinement, 4 Jacobi pressure passes, streamline advection, dendritic bloom, edge rings,
 *   and blit pigment directly into chunk.gpuTextures[layer] via chunkBlitFbo.
 * - End-of-stroke DRY_SHARPEN_FS and Canvas2D synchronization run once on endStroke() with Undo & Selection fidelity.
 */

import { backupChunkRect } from '../engine/backupPool.js';
import { collectChunkKeysForWorldRect } from '../engine/gpuCommitQueue.js';
import { GLSL_RYB_MIX } from '../colorUtils.js';
import { GLSL_SURFACE_BIOME_SAMPLER, getDummySurfaceArrayTex } from '../engine/canvasSurfaceGpu.js';
import { hasActivePaintMask, doesBoxIntersectSelection, applySelectionMaskToCtx } from './selection.js';
import {
  ensureSpecsSync,
  compileSpecsAsync,
  yieldBrowserSlice,
  cleanupPendingProgs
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

const WATERCOLOR_GLSL_COMMON = `
float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float samplePaperTooth(vec2 wp) {
  // Golden-angle rotated 2-octave domain-warped value noise (zero diamond/grid artifacts, faster than trig fibers)
  vec2 p1 = vec2(wp.x * 0.80 - wp.y * 0.60, wp.x * 0.60 + wp.y * 0.80) * 0.11;
  float nCoarse = valueNoise(p1);
  vec2 p2 = vec2(wp.x * 0.39 + wp.y * 0.92, -wp.x * 0.92 + wp.y * 0.39) * 0.31;
  float nFine = valueNoise(p2 + vec2(nCoarse * 1.35 + 17.3, nCoarse * 0.95 + 9.1));
  return clamp(0.12 + 0.54 * nCoarse + 0.34 * nFine, 0.0, 1.0);
}

vec2 sampleCurl(vec2 wp, float t, float freq) {
  // 3 non-orthogonal rotated & mutually warped wave directions (~22 deg, ~123 deg, ~251 deg) — no 45-deg rhombi
  vec2 p = wp * freq;
  float a = (p.x * 0.927 + p.y * 0.375) + t * 0.68;
  float b = (-p.x * 0.545 + p.y * 0.838) * 1.37 - t * 0.53;
  float c = (-p.x * 0.312 - p.y * 0.950) * 2.13 + t * 0.81;

  float sa = sin(a);
  float sb = sin(b + 0.62 * sa);
  float sc = sin(c + 0.58 * sb);

  float w1 = cos(a + 0.55 * sc);
  float w2 = cos(b + 0.62 * sa);
  float w3 = cos(c + 0.58 * sb);

  return vec2(
    0.72 * w1 - 0.64 * w2 + 0.48 * w3,
    -0.58 * w1 - 0.71 * w2 - 0.52 * w3
  );
}

vec2 decodeVel(vec4 vTex, int isFloat, float maxVel) {
  if (isFloat == 1) return vTex.xy;
  float zeroPt = 127.0 / 255.0;
  return (vTex.xy - zeroPt) * (2.0 * maxVel);
}

vec2 encodeVel(vec2 vel, int isFloat, float maxVel) {
  vec2 cv = clamp(vel, vec2(-maxVel), vec2(maxVel));
  if (isFloat == 1) return cv;
  float zeroPt = 127.0 / 255.0;
  return clamp(cv / (2.0 * maxVel) + zeroPt, 0.0, 1.0);
}

vec3 concentratePigmentCol(vec3 col, float amt) {
  float a = clamp(amt, 0.0, 1.5);
  float maxC = max(0.004, max(col.r, max(col.g, col.b)));
  float minC = min(col.r, min(col.g, col.b));
  float sat = clamp((maxC - minC) / maxC, 0.0, 1.0);
  vec3 normC = col / maxC;
  vec3 absorbed = pow(max(normC, vec3(0.005)), vec3(1.0 + a * 1.9));
  float peakKeep = maxC * (1.0 - a * mix(0.48, 0.10, smoothstep(0.0, 0.50, sat)));
  return clamp(absorbed * peakKeep, vec3(0.0), vec3(1.0));
}

float wcPigHeight(vec4 p) {
  vec3 straight = (p.a > 0.002) ? (p.rgb / p.a) : vec3(0.0);
  return p.a * (0.35 + 0.65 * dot(straight, vec3(0.299, 0.587, 0.114)));
}
`;

const WATERCOLOR_GLSL_PIGMENT = `
vec4 wcMixPremulKeep(vec4 base, vec4 src, float t, int phys, float keepRatio) {
  vec4 blended = mixPremulPaint(base, src, t, phys);
  if (base.a > 0.01 && blended.a < base.a) {
    float keepA = max(base.a * keepRatio, blended.a);
    if (blended.a > 0.002) {
      blended.rgb = clamp(blended.rgb * (keepA / blended.a), 0.0, keepA);
    }
    blended.a = keepA;
  }
  return blended;
}
`;

// Pass 1 (MRT): Inject capsule brush pigment, Beer-Lambert optical glazing, meniscus edge, velocity & water
const INJECT_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;
in vec2 v_uv;

uniform sampler2D u_pigment;
uniform sampler2D u_vel;
uniform sampler2D u_tip;
uniform vec2 u_simOrigin;
uniform vec2 u_from;
uniform vec2 u_to;
uniform vec2 u_dir;
uniform float u_radius;
uniform vec3 u_color;
uniform float u_opacity;
uniform float u_flow;
uniform float u_wetness;
uniform float u_streamFlow;
uniform float u_bloom;
uniform float u_edge;
uniform float u_granulation;
uniform float u_time;
uniform float u_segLen;
uniform float u_maxVel;
uniform int u_isFloat;
uniform int u_alphaLock;
uniform int u_hasTip;
uniform int u_isDab;
uniform float u_rotCos;
uniform float u_rotSin;
uniform float u_tipPour;
uniform int u_physicalMix;
uniform sampler2DArray u_surfaceMap;
uniform sampler2DArray u_poreMap;
uniform int u_hasSurface;
uniform int u_useHeightmap;
uniform int u_heightSource;
uniform vec2 u_texel;
uniform vec4 u_uvClamp;
uniform float u_surfaceInvScale;
uniform float u_surfaceBiomeMix;
uniform float u_surfaceAllowRotate;
uniform float u_surfaceScaleSpread;
uniform float u_surfacePatchMix;
uniform float u_surfSlip;
uniform float u_surfResist;
uniform float u_surfChannel;
uniform float u_surfRelief;
uniform float u_pressure;
uniform sampler2D u_selMask;
uniform int u_hasSelMask;
uniform vec4 u_selMaskRect;

layout(location = 0) out vec4 outPigment;
layout(location = 1) out vec4 outVel;

${WATERCOLOR_GLSL_COMMON}
${GLSL_RYB_MIX}
${WATERCOLOR_GLSL_PIGMENT}
${GLSL_SURFACE_BIOME_SAMPLER}

float selMaskAlpha(vec2 wp) {
  if (u_hasSelMask == 0) return 1.0;
  vec2 mUv = (wp - u_selMaskRect.xy) / u_selMaskRect.zw;
  if (mUv.x < 0.0 || mUv.x > 1.0 || mUv.y < 0.0 || mUv.y > 1.0) return 0.0;
  return texture(u_selMask, mUv).a;
}

bool inSelWorld(vec2 wp) {
  return selMaskAlpha(wp) >= 0.004;
}

void main() {
  vec4 pig = texture(u_pigment, v_uv);
  vec4 vTex = texture(u_vel, v_uv);

  vec2 vel = decodeVel(vTex, u_isFloat, u_maxVel);
  float water = vTex.z;
  float prevCov = vTex.w;

  vec2 worldPos = u_simOrigin + gl_FragCoord.xy;
  float selA = selMaskAlpha(worldPos);
  if (selA <= 0.004 || (u_alphaLock == 1 && pig.a <= 0.004)) {
    outPigment = pig;
    outVel = vTex;
    return;
  }
  vec2 seg = u_to - u_from;
  float segL2 = dot(seg, seg);
  float tSeg = segL2 > 0.0001 ? clamp(dot(worldPos - u_from, seg) / segL2, 0.0, 1.0) : 0.0;
  vec2 closest = u_from + seg * tSeg;
  float dist = length(worldPos - closest);

  float bleedSpread = (u_hasTip == 1)
    ? (0.06 + u_tipPour * (0.20 + u_bloom * 0.28))
    : (0.20 + u_bloom * 0.28);
  float bleedReach = u_radius * (1.02 + bleedSpread);
  if (dist >= bleedReach) {
    outPigment = pig;
    outVel = vTex;
    return;
  }

  float curlFreq = 1.0 / max(12.0, u_radius * 0.72);
  vec2 curl = sampleCurl(worldPos, u_time, curlFreq);
  float tooth = 0.5;
  vec2 surfSlope = vec2(0.0);
  float surfCavity = 0.0;
  if (u_hasSurface == 1) {
    vec4 pore = sampleSurfacePoreBiome(u_poreMap, worldPos, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix);
    tooth = clamp(mix(0.5, pore.a, clamp(0.25 + 0.85 * u_surfRelief, 0.0, 1.25)), 0.0, 1.0);
    surfCavity = clamp((1.0 - pore.g) * 0.55 + (1.0 - pore.r) * 0.25, 0.0, 1.0);
  } else {
    tooth = samplePaperTooth(worldPos);
  }
  if (u_useHeightmap == 1) {
    if ((u_heightSource == 0 || u_heightSource == 2) && u_hasSurface == 1) {
      vec4 surf = sampleSurfaceMapBiome(u_surfaceMap, worldPos, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix);
      tooth = clamp(mix(tooth, surf.r, 0.35), 0.0, 1.0);
      surfSlope = (surf.gb - 0.5) * 2.0;
      surfCavity = clamp(mix(surfCavity, surf.a, 0.50), 0.0, 1.0);
    }
    if (u_heightSource == 1 || u_heightSource == 2) {
      vec2 uvL = vec2(max(u_uvClamp.x, v_uv.x - u_texel.x), v_uv.y);
      vec2 uvR = vec2(min(u_uvClamp.z, v_uv.x + u_texel.x), v_uv.y);
      vec2 uvT = vec2(v_uv.x, max(u_uvClamp.y, v_uv.y - u_texel.y));
      vec2 uvB = vec2(v_uv.x, min(u_uvClamp.w, v_uv.y + u_texel.y));
      vec4 pL = inSelWorld(u_simOrigin + uvL * 1024.0) ? texture(u_pigment, uvL) : pig;
      vec4 pR = inSelWorld(u_simOrigin + uvR * 1024.0) ? texture(u_pigment, uvR) : pig;
      vec4 pT = inSelWorld(u_simOrigin + uvT * 1024.0) ? texture(u_pigment, uvT) : pig;
      vec4 pB = inSelWorld(u_simOrigin + uvB * 1024.0) ? texture(u_pigment, uvB) : pig;
      float hL = wcPigHeight(pL);
      float hR = wcPigHeight(pR);
      float hT = wcPigHeight(pT);
      float hB = wcPigHeight(pB);
      vec2 layerSlope = vec2(hR - hL, hB - hT) * 2.2;
      float ridgeH = clamp(wcPigHeight(pig), 0.0, 1.0);
      float layerCav = (1.0 - ridgeH) * pig.a * 0.45;
      float maxNbA = max(pig.a, max(max(pL.a, pR.a), max(pT.a, pB.a)));
      float slopeCov = smoothstep(0.02, 0.35, maxNbA);
      float centerCov = smoothstep(0.02, 0.35, pig.a);
      if (u_heightSource == 2 && u_hasSurface == 1) {
        surfSlope = mix(surfSlope, layerSlope, slopeCov);
        tooth = mix(tooth, ridgeH, centerCov);
        surfCavity = mix(surfCavity, layerCav, centerCov);
      } else {
        surfSlope = layerSlope;
        tooth = mix(samplePaperTooth(worldPos), ridgeH, centerCov);
        surfCavity = layerCav;
      }
    }
  }

  float dNormRaw = dist / max(1.0, u_radius);
  float edgeWobble = (curl.x * 0.10 + (tooth - 0.5) * (0.14 + 0.08 * u_surfRelief)) * (0.25 + 0.75 * u_bloom);
  float dNorm = max(0.0, dNormRaw + edgeWobble);

  float maxTipA = 0.0;
  float maxTipBump = 0.0;
  vec2 bestGrad = vec2(0.0);

  if (u_hasTip == 1) {
    float invRadius = 1.0 / max(1.0, u_radius);
    vec2 uvWarp = (u_tipPour > 0.03)
      ? ((curl * 0.032 + vec2(tooth - 0.5, 0.5 - tooth) * 0.045) * u_tipPour)
      : vec2(0.0);

    if (u_isDab == 1 || u_segLen < 0.02) {
      vec2 dtx = worldPos - u_to;
      vec2 tipUv = vec2(
        ((dtx.x * u_rotCos - dtx.y * u_rotSin) * invRadius + 1.0) * 0.5,
        ((dtx.x * u_rotSin + dtx.y * u_rotCos) * invRadius + 1.0) * 0.5
      ) + uvWarp;
      if (tipUv.x >= 0.0 && tipUv.x <= 1.0 && tipUv.y >= 0.0 && tipUv.y <= 1.0) {
        vec4 ts = texture(u_tip, tipUv);
        maxTipA = ts.r;
        maxTipBump = ts.g;
        bestGrad = (ts.ba - 0.5) * 2.0;
      }
    } else {
      vec2 ap = worldPos - u_from;
      float proj = dot(ap, u_dir);
      float sMin = max(0.0, proj - bleedReach);
      float sMax = min(u_segLen, proj + bleedReach);
      float sSpan = max(0.0, sMax - sMin);
      int nSteps = clamp(int(ceil(sSpan / max(1.5, u_radius * 0.16))), 1, 16);
      float sStep = sSpan / float(nSteps);

      vec2 dtx0 = worldPos - (u_from + u_dir * sMin);
      vec2 curUv = vec2(
        ((dtx0.x * u_rotCos - dtx0.y * u_rotSin) * invRadius + 1.0) * 0.5,
        ((dtx0.x * u_rotSin + dtx0.y * u_rotCos) * invRadius + 1.0) * 0.5
      ) + uvWarp;
      vec2 stepUv = vec2(
        -(u_dir.x * u_rotCos - u_dir.y * u_rotSin) * invRadius * 0.5 * sStep,
        -(u_dir.x * u_rotSin + u_dir.y * u_rotCos) * invRadius * 0.5 * sStep
      );

      for (int k = 0; k <= 16; k++) {
        if (k > nSteps) break;
        if (curUv.x >= 0.0 && curUv.x <= 1.0 && curUv.y >= 0.0 && curUv.y <= 1.0) {
          vec4 ts = texture(u_tip, curUv);
          if (ts.r > maxTipA) maxTipA = ts.r;
          if (ts.g > maxTipBump) {
            maxTipBump = ts.g;
            bestGrad = (ts.ba - 0.5) * 2.0;
          }
        }
        curUv += stepUv;
      }
    }
  }

  float activeMask = (u_hasTip == 1) ? max(maxTipA, maxTipBump * u_tipPour) : 1.0;
  float prox = max(0.0, 1.0 - dNormRaw / 1.15) * (0.25 + 0.75 * activeMask);
  float pushAmp = min(3.2, u_segLen * 0.28 + 0.45) * (0.30 + 1.45 * u_streamFlow) * (0.35 + 0.65 * u_wetness);
  float curlAmp = (0.35 + 1.35 * u_streamFlow) * (0.35 + 0.65 * u_wetness);
  vec2 tipPourPush = vec2(0.0);
  if (u_hasTip == 1 && u_tipPour > 0.02) {
    vec2 gWorld = vec2(
      bestGrad.x * u_rotCos + bestGrad.y * u_rotSin,
      -bestGrad.x * u_rotSin + bestGrad.y * u_rotCos
    );
    float gLen = length(gWorld);
    if (gLen > 0.01) {
      gWorld /= gLen;
      float pourAmp = (0.55 + 1.65 * u_streamFlow) * u_tipPour * (0.35 + 0.65 * maxTipBump) * (0.4 + 0.6 * u_wetness);
      tipPourPush = -gWorld * pourAmp;
    }
  }
  float slipVelMult = (u_hasSurface == 1) ? mix(0.68, 1.58, u_surfSlip) : 1.0;
  vec2 surfChannelPush = (u_hasSurface == 1)
    ? (surfSlope * (-0.50 - 1.45 * u_surfChannel) * (0.35 + 0.65 * u_wetness) * prox)
    : vec2(0.0);
  vel += ((u_dir * pushAmp * prox * prox + curl * curlAmp * prox + tipPourPush) * slipVelMult + surfChannelPush) * selA;
  vel = clamp(vel, vec2(-u_maxVel), vec2(u_maxVel));

  float meniscus;
  if (u_hasTip == 1) {
    float drawSilhouette = maxTipA;
    float pourBody = smoothstep(0.05, 0.56, maxTipBump * (0.80 + 0.36 * tooth) + maxTipA * 0.38);
    meniscus = clamp(mix(drawSilhouette, max(drawSilhouette, pourBody), u_tipPour), 0.0, 1.0);
    dNorm = clamp(1.0 - mix(maxTipA * 0.85, maxTipBump * 0.90, u_tipPour), 0.0, 1.05);
  } else {
    float aa = max(0.035, 1.6 / max(2.0, u_radius));
    meniscus = 1.0 - smoothstep(1.0 - aa, 1.0 + aa * 0.35, dNorm);
  }

  if (meniscus > 0.004) {
    float toothCatch = 1.0;
    if (u_hasSurface == 1 && u_surfResist > 0.01) {
      float valleyDepth = clamp(1.0 - tooth + surfCavity * 0.45, 0.0, 1.0);
      float pressFill = clamp(0.18 + 0.65 * clamp(u_pressure, 0.05, 1.0) + 0.42 * prevCov + 0.45 * u_wetness, 0.0, 1.0);
      float resistGate = smoothstep(0.0, 0.72, valleyDepth * u_surfResist * 1.15 - pressFill * 0.48);
      toothCatch = clamp(1.0 - resistGate * (0.45 + 0.45 * u_surfResist), 0.14, 1.0);
    }

    float waterScale = ((u_hasTip == 1) ? mix(0.24, 1.0, u_tipPour) : 1.0) * (0.35 + 0.65 * toothCatch);
    float tipWaterMass = (u_hasTip == 1) ? mix(maxTipA, max(maxTipA * 0.6, maxTipBump), u_tipPour) : meniscus;
    float baseInjW = clamp(tipWaterMass * (0.24 + 0.56 * u_wetness) * (0.48 + 0.52 * u_flow) * waterScale * selA, 0.0, 0.78);
    float rewetRoom = 1.0 - 0.65 * smoothstep(0.10, 0.65, prevCov);
    float accumW = (water > 0.05) ? min(1.0, water + baseInjW * 0.24 * rewetRoom * u_wetness) : baseInjW;
    water = max(water, max(baseInjW, accumW));

    float rimMask = (u_hasTip == 1)
      ? smoothstep(0.18, 0.72, dNorm) * meniscus * (1.0 - 0.55 * maxTipBump * (1.0 - u_tipPour))
      : smoothstep(0.68, 0.96, dNorm) * meniscus;
    float centerThin = clamp(1.0 - u_edge * 0.18 * (1.0 - smoothstep(0.0, 0.85, dNorm)) * u_wetness, 0.25, 1.0);
    float rimBoost = 1.0 + rimMask * u_edge * 0.22;

    vec2 fineCurl = sampleCurl(worldPos + curl * 6.0, u_time * 0.4, curlFreq * 1.65);
    float mottle = (tooth - 0.5) * (0.65 + 0.30 * u_surfRelief) + fineCurl.y * 0.35;
    float ribbon = 0.94 + 0.08 * mottle * (0.25 + 0.75 * u_streamFlow);
    float granEff = u_granulation + ((u_hasSurface == 1) ? u_surfRelief * 0.18 : 0.0);
    float gran = clamp(1.0 - granEff * (0.24 * tooth + 0.16 * (1.0 - surfCavity)), 0.45, 1.05);

    float targetA = clamp(meniscus * u_opacity * u_flow * centerThin * rimBoost * ribbon * gran * toothCatch * selA, 0.0, 1.0);
    float stepA = (targetA > prevCov && prevCov < 0.992)
      ? clamp((targetA - prevCov) / (1.0 - prevCov), 0.0, 1.0)
      : 0.0;

    if (stepA > 0.002) {
      vec3 srcCol = u_color;
      float rimConc = clamp(rimMask * u_edge * 0.14 + u_granulation * 0.08 * (1.0 - tooth), 0.0, 0.24);
      if (rimConc > 0.002) {
        srcCol = concentratePigmentCol(srcCol, rimConc);
      }

      vec3 mixedCol = srcCol;
      if (pig.a > 0.015) {
        vec3 dstCol = pig.rgb / max(0.001, pig.a);
        float optW = clamp(0.28 + 0.44 * u_wetness, 0.0, 1.0);
        if (u_physicalMix == 1) {
          vec3 midMix = mixboxLerp(dstCol, srcCol, 0.55);
          vec3 pigMix = concentratePigmentCol(midMix, 0.08);
          mixedCol = mixboxLerp(srcCol, pigMix, optW);
        } else {
          vec3 multCol = dstCol * srcCol;
          mixedCol = mix(srcCol, multCol, optW);
        }
      }

      vec4 outPigMix = mixPremulPaint(pig, vec4(mixedCol, 1.0), stepA, u_physicalMix);
      float outA = outPigMix.a;
      vec3 outPR = outPigMix.rgb;

      if (u_alphaLock == 1) {
        outPR = (outA > 0.001) ? (outPR * (pig.a / outA)) : vec3(0.0);
        outA = pig.a;
      } else if (outA < targetA) {
        float scaleUp = (outA > 0.001) ? (targetA / outA) : 1.0;
        outPR = mixPremulPaint(vec4(outPR * scaleUp, targetA), vec4(mixedCol * targetA, targetA), 0.25, u_physicalMix).rgb;
        outA = targetA;
      }

      float outAClamp = clamp(outA, 0.0, 1.0);
      vec3 outPRClamp = min(clamp(outPR, 0.0, 1.0), vec3(outAClamp));
      pig = vec4(outPRClamp, outAClamp);
      if (targetA > prevCov) prevCov = targetA;
    }
  }

  outPigment = pig;
  outVel = vec4(encodeVel(vel, u_isFloat, u_maxVel), water, prevCov);
}
`;

const VORTICITY_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_vel;
uniform vec2 u_texel;
uniform vec4 u_uvClamp;
uniform float u_maxVel;
uniform int u_isFloat;
out vec4 outVort;

${WATERCOLOR_GLSL_COMMON}

void main() {
  vec2 uvL = vec2(max(u_uvClamp.x, v_uv.x - u_texel.x), v_uv.y);
  vec2 uvR = vec2(min(u_uvClamp.z, v_uv.x + u_texel.x), v_uv.y);
  vec2 uvT = vec2(v_uv.x, max(u_uvClamp.y, v_uv.y - u_texel.y));
  vec2 uvB = vec2(v_uv.x, min(u_uvClamp.w, v_uv.y + u_texel.y));
  vec2 vL = decodeVel(texture(u_vel, uvL), u_isFloat, u_maxVel);
  vec2 vR = decodeVel(texture(u_vel, uvR), u_isFloat, u_maxVel);
  vec2 vT = decodeVel(texture(u_vel, uvT), u_isFloat, u_maxVel);
  vec2 vB = decodeVel(texture(u_vel, uvB), u_isFloat, u_maxVel);
  float omega = 0.5 * ((vR.y - vL.y) - (vB.x - vT.x));
  outVort = vec4(omega, abs(omega), 0.0, 1.0);
}
`;

const CONFINEMENT_AND_DIV_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_vel;
uniform sampler2D u_vort;
uniform vec2 u_texel;
uniform vec4 u_uvClamp;
uniform float u_vortAmp;
uniform float u_maxVel;
uniform int u_isFloat;

layout(location = 0) out vec4 outVel;
layout(location = 1) out vec4 outDiv;

${WATERCOLOR_GLSL_COMMON}

void main() {
  vec4 cV = texture(u_vel, v_uv);
  vec2 vel = decodeVel(cV, u_isFloat, u_maxVel);

  vec2 uvL = vec2(max(u_uvClamp.x, v_uv.x - u_texel.x), v_uv.y);
  vec2 uvR = vec2(min(u_uvClamp.z, v_uv.x + u_texel.x), v_uv.y);
  vec2 uvT = vec2(v_uv.x, max(u_uvClamp.y, v_uv.y - u_texel.y));
  vec2 uvB = vec2(v_uv.x, min(u_uvClamp.w, v_uv.y + u_texel.y));

  float oL = texture(u_vort, uvL).y;
  float oR = texture(u_vort, uvR).y;
  float oT = texture(u_vort, uvT).y;
  float oB = texture(u_vort, uvB).y;
  float omega = texture(u_vort, v_uv).x;

  vec2 grad = vec2(oR - oL, oB - oT) * 0.5;
  float gLen = length(grad) + 1e-4;
  vec2 nrm = grad / gLen;
  vel += vec2(nrm.y, -nrm.x) * omega * u_vortAmp;
  vel = clamp(vel, vec2(-u_maxVel), vec2(u_maxVel));

  vec2 vL = decodeVel(texture(u_vel, uvL), u_isFloat, u_maxVel);
  vec2 vR = decodeVel(texture(u_vel, uvR), u_isFloat, u_maxVel);
  vec2 vT = decodeVel(texture(u_vel, uvT), u_isFloat, u_maxVel);
  vec2 vB = decodeVel(texture(u_vel, uvB), u_isFloat, u_maxVel);
  float div = -0.5 * ((vR.x - vL.x) + (vB.y - vT.y));
  float outD = (u_isFloat == 1) ? div : clamp(div / (2.0 * u_maxVel) + (127.0 / 255.0), 0.0, 1.0);

  outVel = vec4(encodeVel(vel, u_isFloat, u_maxVel), cV.zw);
  outDiv = vec4(outD, 0.0, 0.0, 1.0);
}
`;

const JACOBI_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_press;
uniform sampler2D u_div;
uniform vec2 u_texel;
uniform vec4 u_uvClamp;
uniform float u_maxVel;
uniform int u_isFloat;
out vec4 outPress;
void main() {
  float zeroPt = 127.0 / 255.0;
  vec2 uvL = vec2(max(u_uvClamp.x, v_uv.x - u_texel.x), v_uv.y);
  vec2 uvR = vec2(min(u_uvClamp.z, v_uv.x + u_texel.x), v_uv.y);
  vec2 uvT = vec2(v_uv.x, max(u_uvClamp.y, v_uv.y - u_texel.y));
  vec2 uvB = vec2(v_uv.x, min(u_uvClamp.w, v_uv.y + u_texel.y));
  float pL = texture(u_press, uvL).x;
  float pR = texture(u_press, uvR).x;
  float pT = texture(u_press, uvT).x;
  float pB = texture(u_press, uvB).x;
  float d = texture(u_div, v_uv).x;
  if (u_isFloat == 0) {
    pL = (pL - zeroPt) * (2.0 * u_maxVel);
    pR = (pR - zeroPt) * (2.0 * u_maxVel);
    pT = (pT - zeroPt) * (2.0 * u_maxVel);
    pB = (pB - zeroPt) * (2.0 * u_maxVel);
    d = (d - zeroPt) * (2.0 * u_maxVel);
  }
  float p = (d + pL + pR + pT + pB) * 0.25;
  float outP = (u_isFloat == 1) ? p : clamp(p / (2.0 * u_maxVel) + zeroPt, 0.0, 1.0);
  outPress = vec4(outP, 0.0, 0.0, 1.0);
}
`;

const FLOW_AND_EDGE_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;
in vec2 v_uv;

uniform sampler2D u_pigment;
uniform sampler2D u_vel;
uniform sampler2D u_press;
uniform vec2 u_texel;
uniform vec4 u_uvClamp;
uniform vec2 u_simOrigin;
uniform float u_wetness;
uniform float u_streamFlow;
uniform float u_bloom;
uniform float u_edge;
uniform float u_granulation;
uniform float u_backrun;
uniform float u_gravityDrip;
uniform float u_waterTension;
uniform float u_maxVel;
uniform float u_dt;
uniform int u_isFloat;
uniform int u_alphaLock;
uniform int u_physicalMix;
uniform sampler2DArray u_surfaceMap;
uniform sampler2DArray u_poreMap;
uniform int u_hasSurface;
uniform int u_useHeightmap;
uniform int u_heightSource;
uniform float u_surfaceInvScale;
uniform float u_surfaceBiomeMix;
uniform float u_surfaceAllowRotate;
uniform float u_surfaceScaleSpread;
uniform float u_surfacePatchMix;
uniform float u_surfSlip;
uniform float u_surfResist;
uniform float u_surfChannel;
uniform float u_surfRelief;
uniform float u_surfAbsorb;
uniform sampler2D u_selMask;
uniform int u_hasSelMask;
uniform vec4 u_selMaskRect;

layout(location = 0) out vec4 outPigment;
layout(location = 1) out vec4 outVel;

${WATERCOLOR_GLSL_COMMON}
${GLSL_RYB_MIX}
${WATERCOLOR_GLSL_PIGMENT}
${GLSL_SURFACE_BIOME_SAMPLER}

float selMaskAlpha(vec2 wp) {
  if (u_hasSelMask == 0) return 1.0;
  vec2 mUv = (wp - u_selMaskRect.xy) / u_selMaskRect.zw;
  if (mUv.x < 0.0 || mUv.x > 1.0 || mUv.y < 0.0 || mUv.y > 1.0) return 0.0;
  return texture(u_selMask, mUv).a;
}

bool inSelWorld(vec2 wp) {
  return selMaskAlpha(wp) >= 0.004;
}

bool inMaskWorld(vec2 wp, vec2 uv) {
  return inSelWorld(wp) && (u_alphaLock == 0 || texture(u_pigment, uv).a > 0.004);
}

void evalDripTier(
  vec2 wp,
  float gDrip,
  float tensionBase,
  float gRelief,
  float resistBias,
  float W,
  float xShift,
  vec4 seedsA,
  vec4 waveFreqs,
  vec4 waveAmps,
  vec4 hwParams,
  vec4 extraParams,
  bool ph3UsesPh1,
  inout float bestWallMask,
  inout float bestSlopeX,
  inout float bestThresh,
  inout float bestSiteRun,
  inout float bestScore,
  inout float nearChanX,
  inout float nearChanThresh,
  inout float nearChanDist,
  inout float nearChanHalfW,
  inout float nearChanSiteRun,
  inout float nearChanSlopeX
) {
  float cid = floor((wp.x + xShift) / W);
  for (int k = -1; k <= 1; k++) {
    float id = cid + float(k);
    float baseX = (id + 0.5 + (hash21(vec2(id, seedsA.x)) - 0.5) * seedsA.y) * W - xShift;
    float ph1 = hash21(vec2(id, seedsA.z)) * 6.28318;
    float ph2 = hash21(vec2(id, seedsA.w)) * 6.28318;
    float y1 = wp.y * waveFreqs.x + ph1;
    float y2 = wp.y * waveFreqs.y + ph2;
    float y3 = wp.y * waveFreqs.z + (ph3UsesPh1 ? ph1 * 0.7 : ph2 * 0.6);
    float cx = baseX + sin(y1) * waveAmps.x + sin(y2) * waveAmps.y + sin(y3) * waveAmps.z;
    float sl = cos(y1) * (waveAmps.x * waveFreqs.x) + cos(y2) * (waveAmps.y * waveFreqs.y) + cos(y3) * (waveAmps.z * waveFreqs.z);
    float halfW = mix(hwParams.x, hwParams.y, hash21(vec2(id, hwParams.z))) * (0.86 + waveAmps.w * gDrip)
      + sin(wp.y * waveFreqs.w + (ph3UsesPh1 ? ph2 : ph1)) * hwParams.w;
    float chanVar = mix(extraParams.x, extraParams.y, hash21(vec2(id, extraParams.z)));
    float thresh = clamp(tensionBase + extraParams.w + chanVar + gRelief + resistBias, ph3UsesPh1 ? 0.14 : 0.22, ph3UsesPh1 ? 1.42 : 1.52);
    float siteRun = mix(ph3UsesPh1 ? 0.30 : 0.20, ph3UsesPh1 ? 1.0 : 0.88, hash21(vec2(id, ph3UsesPh1 ? 311.9 : 509.3)));
    float dPx = abs(wp.x - cx);
    float wm = smoothstep(halfW + (ph3UsesPh1 ? 1.20 : 1.10), max(0.25, halfW - (ph3UsesPh1 ? 1.05 : 1.00)), dPx);
    if (wm > bestWallMask) {
      bestWallMask = wm;
      bestSlopeX = sl;
      bestThresh = thresh;
      bestSiteRun = siteRun;
    }
    if (dPx < 28.0) {
      float sc = thresh + dPx * 0.006;
      if (sc < bestScore) {
        bestScore = sc;
        nearChanX = cx;
        nearChanThresh = thresh;
        nearChanDist = dPx;
        nearChanHalfW = halfW;
        nearChanSiteRun = siteRun;
        nearChanSlopeX = sl;
      }
    }
  }
}

// Evaluate discrete least-resistance paper/layer channels (fixed line width, analytical meander slope, threshold & funnel target)
void evalDripChannels(
  vec2 wp,
  float gDrip,
  float wTension,
  float tooth,
  float surfCavity,
  float surfResist,
  out float bestWallMask,
  out float bestSlopeX,
  out float bestThresh,
  out float bestSiteRun,
  out float nearChanX,
  out float nearChanThresh,
  out float nearChanDist,
  out float nearChanHalfW,
  out float nearChanSiteRun,
  out float nearChanSlopeX
) {
  bestWallMask = 0.0;
  bestSlopeX = 0.0;
  bestThresh = 0.5;
  bestSiteRun = 0.5;
  nearChanX = wp.x;
  nearChanThresh = 1.0;
  nearChanDist = 999.0;
  nearChanHalfW = 2.4;
  nearChanSiteRun = 0.5;
  nearChanSlopeX = 0.0;

  float bestScore = 999.0;
  float resistBias = surfResist * 0.14 + (tooth - 0.5) * 0.08 - surfCavity * 0.08;
  float gRelief = (0.5 - gDrip) * 0.14;
  float tensionCurve = wTension * wTension * 0.45 + wTension * 0.55;
  float tensionBase = mix(0.20, 1.18, tensionCurve);

  // Tier 1: Primary lowest-resistance paths (~72px spacing)
  evalDripTier(
    wp, gDrip, tensionBase, gRelief, resistBias, 72.0, 0.0,
    vec4(13.7, 0.62, 73.1, 191.3),
    vec4(0.0085, 0.023, 0.049, 0.037),
    vec4(3.6, 1.7, 0.65, 0.22),
    vec4(1.75, 2.95, 47.3, 0.22),
    vec4(-0.06, 0.14, 91.1, 0.0),
    true,
    bestWallMask, bestSlopeX, bestThresh, bestSiteRun, bestScore,
    nearChanX, nearChanThresh, nearChanDist, nearChanHalfW, nearChanSiteRun, nearChanSlopeX
  );

  // Tier 2: Secondary overflow paths (~42px spacing)
  evalDripTier(
    wp, gDrip, tensionBase, gRelief, resistBias, 42.0, 11.7,
    vec4(203.9, 0.60, 251.1, 389.7),
    vec4(0.010, 0.027, 0.055, 0.043),
    vec4(2.8, 1.3, 0.55, 0.18),
    vec4(1.35, 2.25, 317.5, 0.18),
    vec4(-0.04, 0.12, 419.2, 0.14),
    false,
    bestWallMask, bestSlopeX, bestThresh, bestSiteRun, bestScore,
    nearChanX, nearChanThresh, nearChanDist, nearChanHalfW, nearChanSiteRun, nearChanSlopeX
  );
}

void main() {
  vec2 worldPos = u_simOrigin + gl_FragCoord.xy;
  vec4 pigC = texture(u_pigment, v_uv);
  vec4 cV = texture(u_vel, v_uv);
  if (!inMaskWorld(worldPos, v_uv)) {
    outPigment = pigC;
    outVel = cV;
    return;
  }

  vec2 vel = decodeVel(cV, u_isFloat, u_maxVel);
  float water = cV.z;
  float strokeCov = cV.w;

  vec2 uvL = vec2(max(u_uvClamp.x, v_uv.x - u_texel.x), v_uv.y);
  vec2 uvR = vec2(min(u_uvClamp.z, v_uv.x + u_texel.x), v_uv.y);
  vec2 uvT = vec2(v_uv.x, max(u_uvClamp.y, v_uv.y - u_texel.y));
  vec2 uvB = vec2(v_uv.x, min(u_uvClamp.w, v_uv.y + u_texel.y));

  bool inL = inMaskWorld(u_simOrigin + uvL * 1024.0, uvL);
  bool inR = inMaskWorld(u_simOrigin + uvR * 1024.0, uvR);
  bool inT = inMaskWorld(u_simOrigin + uvT * 1024.0, uvT);
  bool inB = inMaskWorld(u_simOrigin + uvB * 1024.0, uvB);

  float zeroPt = 127.0 / 255.0;
  float pC_raw = texture(u_press, v_uv).x;
  float pL = inL ? texture(u_press, uvL).x : pC_raw;
  float pR = inR ? texture(u_press, uvR).x : pC_raw;
  float pT = inT ? texture(u_press, uvT).x : pC_raw;
  float pB = inB ? texture(u_press, uvB).x : pC_raw;
  if (u_isFloat == 0) {
    pL = (pL - zeroPt) * (2.0 * u_maxVel);
    pR = (pR - zeroPt) * (2.0 * u_maxVel);
    pT = (pT - zeroPt) * (2.0 * u_maxVel);
    pB = (pB - zeroPt) * (2.0 * u_maxVel);
  }
  vel -= 0.5 * vec2(pR - pL, pB - pT);
  vel = clamp(vel, vec2(-u_maxVel), vec2(u_maxVel));

  float surfDampBias = (u_hasSurface == 1) ? ((u_surfSlip - 0.5) * 0.09 - u_surfAbsorb * 0.03) : 0.0;
  float damp = clamp(0.78 + 0.16 * u_wetness + surfDampBias, 0.62, 0.985);
  vec2 advVelUv = clamp(v_uv - vel * u_texel * 0.65 * u_dt, u_uvClamp.xy, u_uvClamp.zw);
  bool inAdvVel = inMaskWorld(u_simOrigin + advVelUv * 1024.0, advVelUv);
  vec2 velNext = (inAdvVel ? decodeVel(texture(u_vel, advVelUv), u_isFloat, u_maxVel) : vel) * damp;

  vec4 vL_tex = inL ? texture(u_vel, uvL) : vec4(0.0);
  vec4 vR_tex = inR ? texture(u_vel, uvR) : vec4(0.0);
  vec4 vT_tex = inT ? texture(u_vel, uvT) : vec4(0.0);
  vec4 vB_tex = inB ? texture(u_vel, uvB) : vec4(0.0);
  float wL = vL_tex.z;
  float wR = vR_tex.z;
  float wT = vT_tex.z;
  float wB = vB_tex.z;
  float maxNbW = max(water, max(max(wL, wR), max(wT, wB)));
  float maxCheckW = maxNbW;
  vec2 dripUv1 = clamp(v_uv - vec2(0.0, u_texel.y * 2.0), u_uvClamp.xy, u_uvClamp.zw);
  vec2 dripUv2 = clamp(v_uv - vec2(0.0, u_texel.y * 4.0), u_uvClamp.xy, u_uvClamp.zw);
  vec2 dripUvL3 = clamp(v_uv - vec2(u_texel.x * 3.0, 0.0), u_uvClamp.xy, u_uvClamp.zw);
  vec2 dripUvR3 = clamp(v_uv + vec2(u_texel.x * 3.0, 0.0), u_uvClamp.xy, u_uvClamp.zw);
  if (u_gravityDrip > 0.01) {
    if (inMaskWorld(u_simOrigin + dripUv1 * 1024.0, dripUv1)) maxCheckW = max(maxCheckW, texture(u_vel, dripUv1).z);
    if (inMaskWorld(u_simOrigin + dripUv2 * 1024.0, dripUv2)) maxCheckW = max(maxCheckW, texture(u_vel, dripUv2).z);
    if (inMaskWorld(u_simOrigin + dripUvL3 * 1024.0, dripUvL3)) maxCheckW = max(maxCheckW, texture(u_vel, dripUvL3).z);
    if (inMaskWorld(u_simOrigin + dripUvR3 * 1024.0, dripUvR3)) maxCheckW = max(maxCheckW, texture(u_vel, dripUvR3).z);
  }

  if (maxCheckW <= 0.015) {
    outPigment = pigC;
    outVel = vec4(encodeVel(velNext, u_isFloat, u_maxVel), 0.0, strokeCov);
    return;
  }

  float tooth = 0.5;
  vec2 surfSlope = vec2(0.0);
  float surfCavity = 0.0;
  if (u_hasSurface == 1) {
    vec4 pore = sampleSurfacePoreBiome(u_poreMap, worldPos, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix);
    tooth = clamp(mix(0.5, pore.a, clamp(0.25 + 0.85 * u_surfRelief, 0.0, 1.25)), 0.0, 1.0);
    surfCavity = clamp((1.0 - pore.g) * 0.55 + (1.0 - pore.r) * 0.25, 0.0, 1.0);
    // Pore-fiber wicking anisotropy without forced steep terrain cliff bounce
    vec2 poreGrad = vec2(pore.r - 0.5, pore.g - 0.5) * (0.28 * u_surfChannel);
    velNext = clamp(velNext + poreGrad * smoothstep(0.015, 0.35, maxNbW) * u_dt, vec2(-u_maxVel), vec2(u_maxVel));
  } else {
    tooth = samplePaperTooth(worldPos);
  }
  if (u_useHeightmap == 1) {
    if ((u_heightSource == 0 || u_heightSource == 2) && u_hasSurface == 1) {
      vec4 surf = sampleSurfaceMapBiome(u_surfaceMap, worldPos, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix);
      tooth = clamp(mix(tooth, surf.r, 0.35), 0.0, 1.0);
      surfSlope = (surf.gb - 0.5) * 2.0;
      surfCavity = clamp(mix(surfCavity, surf.a, 0.50), 0.0, 1.0);
    }
    if (u_heightSource == 1 || u_heightSource == 2) {
      vec4 pL_s = inL ? texture(u_pigment, uvL) : pigC;
      vec4 pR_s = inR ? texture(u_pigment, uvR) : pigC;
      vec4 pT_s = inT ? texture(u_pigment, uvT) : pigC;
      vec4 pB_s = inB ? texture(u_pigment, uvB) : pigC;
      float hL = wcPigHeight(pL_s);
      float hR = wcPigHeight(pR_s);
      float hT = wcPigHeight(pT_s);
      float hB = wcPigHeight(pB_s);
      vec2 layerSlope = vec2(hR - hL, hB - hT) * 2.2;
      float ridgeH = clamp(wcPigHeight(pigC), 0.0, 1.0);
      float layerCav = (1.0 - ridgeH) * pigC.a * 0.45;
      float maxNbA = max(pigC.a, max(max(pL_s.a, pR_s.a), max(pT_s.a, pB_s.a)));
      float slopeCov = smoothstep(0.02, 0.35, maxNbA);
      float centerCov = smoothstep(0.02, 0.35, pigC.a);
      if (u_heightSource == 2 && u_hasSurface == 1) {
        surfSlope = mix(surfSlope, layerSlope, slopeCov);
        tooth = mix(tooth, ridgeH, centerCov);
        surfCavity = mix(surfCavity, layerCav, centerCov);
      } else {
        surfSlope = layerSlope;
        tooth = mix(samplePaperTooth(worldPos), ridgeH, centerCov);
        surfCavity = layerCav;
      }
    }
    if (dot(surfSlope, surfSlope) > 1e-6) {
      // Channel liquid along height slopes and grooves
      vec2 surfTan = vec2(-surfSlope.y, surfSlope.x);
      float tanAlign = dot(velNext, surfTan) >= 0.0 ? 1.0 : -1.0;
      vec2 grainForce = (-surfSlope * (0.45 + 0.85 * u_surfChannel) + surfTan * tanAlign * (0.75 * u_surfChannel)) * smoothstep(0.015, 0.35, maxNbW);
      velNext = clamp(velNext + grainForce * u_dt, vec2(-u_maxVel), vec2(u_maxVel));
    }
  }

  // Pre-evaluate discrete drip channels & wide smooth paper-wall confinement below the wash.
  // Inside the wet wash footprint (where water continues below), water settles uniformly and is unaware of channels.
  float chWallMask = 0.0;
  float chSlopeX = 0.0;
  float chThresh = 0.5;
  float chSiteRun = 0.5;
  float nearChanX = worldPos.x;
  float nearChanThresh = 1.0;
  float nearChanDist = 999.0;
  float nearChanHalfW = 2.4;
  float nearChanSiteRun = 0.5;
  float nearChanSlopeX = 0.0;
  float effChannelMask = 0.0;
  float isBeadZone = 0.0;
  float teardropZone = 0.0;
  float slowOrStopped = 0.0;
  float paperResist = 0.22;
  float inDripLine = 0.0;
  float dryFlankBarrier = 0.0;
  vec2 dn3Uv = clamp(v_uv + vec2(0.0, u_texel.y * 3.0), u_uvClamp.xy, u_uvClamp.zw);
  vec2 dn6Uv = clamp(v_uv + vec2(0.0, u_texel.y * 6.0), u_uvClamp.xy, u_uvClamp.zw);
  float wDn3 = inMaskWorld(u_simOrigin + dn3Uv * 1024.0, dn3Uv) ? texture(u_vel, dn3Uv).z : 0.0;
  float wDn6 = inMaskWorld(u_simOrigin + dn6Uv * 1024.0, dn6Uv) ? texture(u_vel, dn6Uv).z : 0.0;
  float inWashFootprint = smoothstep(0.012, 0.07, strokeCov);
  float outsideWash = 1.0 - inWashFootprint;
  float dryBelow = smoothstep(0.14, 0.03, min(wB, min(wDn3, wDn6)));

  float nearChanW = 0.0;
  float nearChanVelY = 0.0;
  float nearChanDnW = 0.0;
  float nearChanDnVelY = 0.0;
  float nearChanUp3W = 0.0;
  float nearChanUp3VelY = 0.0;
  float nearChanUp6W = 0.0;
  float nearChanBroken = 0.0;
  float nearChanDomeW = 0.0;
  float distFromBottom = 20.0;
  float teardropEffHalfW = 2.4;
  if (u_gravityDrip > 0.01) {
    evalDripChannels(
      worldPos, u_gravityDrip, u_waterTension, tooth, surfCavity, (u_hasSurface == 1) ? u_surfResist : 0.0,
      chWallMask, chSlopeX, chThresh, chSiteRun,
      nearChanX, nearChanThresh, nearChanDist, nearChanHalfW, nearChanSiteRun, nearChanSlopeX
    );
    effChannelMask = chWallMask;
    teardropEffHalfW = nearChanHalfW;
    float chanTooth = samplePaperTooth(vec2(nearChanX, worldPos.y));
    paperResist = clamp(
      0.24 + (1.0 - u_gravityDrip) * 0.12 +
      ((u_hasSurface == 1) ? (u_surfResist * 0.12 + u_surfAbsorb * 0.07) : 0.0) +
      (1.0 - nearChanSiteRun) * 0.10 + (chanTooth - 0.5) * 0.04,
      0.20, 0.54
    );

    if (nearChanDist < 28.0) {
      vec2 nearChanUv = clamp(v_uv + vec2(nearChanX - worldPos.x, 0.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
      vec2 nearChanDnUv = clamp(nearChanUv + vec2(nearChanSlopeX * 3.0, 3.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
      vec2 nearChanUp3Uv = clamp(nearChanUv - vec2(nearChanSlopeX * 3.0, 3.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
      vec2 nearChanUp6Uv = clamp(nearChanUv - vec2(nearChanSlopeX * 6.0, 6.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
      vec2 nearChanL4Uv = clamp(nearChanUv - vec2(4.0, 0.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
      vec2 nearChanR4Uv = clamp(nearChanUv + vec2(4.0, 0.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);

      vec4 nearChanTex = inMaskWorld(u_simOrigin + nearChanUv * 1024.0, nearChanUv) ? texture(u_vel, nearChanUv) : vec4(0.0);
      vec4 nearChanDnTex = inMaskWorld(u_simOrigin + nearChanDnUv * 1024.0, nearChanDnUv) ? texture(u_vel, nearChanDnUv) : vec4(0.0);
      vec4 nearChanUp3Tex = inMaskWorld(u_simOrigin + nearChanUp3Uv * 1024.0, nearChanUp3Uv) ? texture(u_vel, nearChanUp3Uv) : vec4(0.0);
      nearChanW = nearChanTex.z;
      nearChanVelY = max(0.0, decodeVel(nearChanTex, u_isFloat, u_maxVel).y);
      nearChanDnW = nearChanDnTex.z;
      nearChanDnVelY = max(0.0, decodeVel(nearChanDnTex, u_isFloat, u_maxVel).y);
      nearChanUp3W = nearChanUp3Tex.z;
      nearChanUp3VelY = max(0.0, decodeVel(nearChanUp3Tex, u_isFloat, u_maxVel).y);
      nearChanUp6W = inMaskWorld(u_simOrigin + nearChanUp6Uv * 1024.0, nearChanUp6Uv) ? texture(u_vel, nearChanUp6Uv).z : 0.0;
      vec2 nearChanUp14Uv = clamp(nearChanUv - vec2(nearChanSlopeX * 14.0, 14.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
      vec2 nearChanUp24Uv = clamp(nearChanUv - vec2(nearChanSlopeX * 24.0, 24.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
      float nearChanUp14W = inMaskWorld(u_simOrigin + nearChanUp14Uv * 1024.0, nearChanUp14Uv) ? texture(u_vel, nearChanUp14Uv).z : 0.0;
      float nearChanUp24W = inMaskWorld(u_simOrigin + nearChanUp24Uv * 1024.0, nearChanUp24Uv) ? texture(u_vel, nearChanUp24Uv).z : 0.0;
      float nearChanL4W = inMaskWorld(u_simOrigin + nearChanL4Uv * 1024.0, nearChanL4Uv) ? texture(u_vel, nearChanL4Uv).z : nearChanW;
      float nearChanR4W = inMaskWorld(u_simOrigin + nearChanR4Uv * 1024.0, nearChanR4Uv) ? texture(u_vel, nearChanR4Uv).z : nearChanW;
      nearChanDomeW = (nearChanW + nearChanL4W + nearChanR4W) / 3.0;

      float chanColDepth = 0.25 * (
        smoothstep(0.18, 0.82, nearChanUp3W) +
        smoothstep(0.18, 0.82, nearChanUp6W) +
        smoothstep(0.18, 0.82, nearChanUp14W) +
        smoothstep(0.18, 0.82, nearChanUp24W)
      );
      float chanPoolW = mix(nearChanW, min(nearChanW, nearChanDomeW + 0.05), 0.40 * u_waterTension);
      float nearChanHead = chanPoolW * 0.72 + chanColDepth * 0.40 + smoothstep(0.84, 1.0, chanPoolW) * 0.16;

      float snapH = mix(0.055, 0.015, u_waterTension);
      float breachMouth = smoothstep(nearChanThresh - snapH, nearChanThresh + snapH * 1.3, nearChanHead);
      nearChanBroken = clamp(max(
        breachMouth * 0.90,
        max(smoothstep(0.08, 0.20, nearChanDnW), smoothstep(0.32, 0.70, nearChanDnVelY) * smoothstep(0.06, 0.16, nearChanDnW))
      ), 0.0, 1.0);

      // Continuous downward scan along centerline gives true distance to drip tip (for rounded teardrop arc, never square slab)
      float wetBelow = 0.0;
      if (max(nearChanW, nearChanUp3W) > 0.04 && outsideWash > 0.06) {
        for (int dy = 1; dy <= 14; dy++) {
          vec2 dUv = clamp(nearChanUv + vec2(nearChanSlopeX * float(dy), float(dy)) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
          float dw = inMaskWorld(u_simOrigin + dUv * 1024.0, dUv) ? texture(u_vel, dUv).z : 0.0;
          wetBelow += smoothstep(0.04, 0.16, dw);
        }
      } else {
        wetBelow = 14.0;
      }
      distFromBottom = wetBelow + smoothstep(0.04, 0.16, nearChanW) * 0.5;

      float chanSupply = max(nearChanW, max(nearChanUp3W, nearChanUp6W * 0.96));
      float chanHeadV = max(nearChanVelY, nearChanUp3VelY);
      float chanDrive = chanSupply + clamp(chanHeadV * 0.09, 0.0, 0.12) + u_gravityDrip * 0.06;
      float frontPresence = smoothstep(0.05, 0.16, max(nearChanW, nearChanUp3W));
      teardropZone = clamp(outsideWash * frontPresence * smoothstep(14.5, 2.0, distFromBottom), 0.0, 1.0);

      float slowingAtTip = smoothstep(paperResist + 0.20, paperResist - 0.02, chanDrive) * smoothstep(paperResist - 0.12, paperResist + 0.02, chanDrive);
      float stalledFront = smoothstep(0.58, 0.08, chanHeadV) * frontPresence;
      slowOrStopped = clamp(max(slowingAtTip, 0.65 * stalledFront), 0.0, 1.0);
      isBeadZone = clamp(teardropZone * (0.42 + 0.58 * slowOrStopped), 0.0, 1.0);

      // True teardrop radius profile: rounded semicircular nose (∪) swelling into belly then tapering smoothly into stem
      float rStem = nearChanHalfW;
      float rBulb = rStem * mix(1.16, 1.62, slowOrStopped);
      float capHalfW = rBulb;
      if (distFromBottom < rBulb) {
        float dyCirc = max(0.0, rBulb - (distFromBottom + 0.22));
        capHalfW = sqrt(max(0.16, rBulb * rBulb - dyCirc * dyCirc));
      } else {
        capHalfW = mix(rBulb, rStem, smoothstep(rBulb, 13.5, distFromBottom));
      }
      teardropEffHalfW = mix(rStem, capHalfW, outsideWash * frontPresence);
      float beadMask = smoothstep(teardropEffHalfW + 0.85, max(0.15, teardropEffHalfW - 0.65), nearChanDist);
      float headBlend = smoothstep(14.5, 2.0, distFromBottom) * outsideWash * frontPresence;
      if (headBlend > 0.02) {
        effChannelMask = mix(chWallMask, beadMask, headBlend);
        if (effChannelMask > chWallMask) {
          chSlopeX = nearChanSlopeX;
          chSiteRun = nearChanSiteRun;
          chThresh = nearChanThresh;
        }
      }
    }

    float vLy = inL ? max(0.0, decodeVel(vL_tex, u_isFloat, u_maxVel).y) : 0.0;
    float vRy = inR ? max(0.0, decodeVel(vR_tex, u_isFloat, u_maxVel).y) : 0.0;
    float vTy = inT ? max(0.0, decodeVel(vT_tex, u_isFloat, u_maxVel).y) : 0.0;
    float runningDripCol = max(
      smoothstep(0.22, 0.54, max(vel.y, max(vTy, nearChanVelY))) * smoothstep(0.04, 0.14, max(water, max(wT, nearChanW))),
      teardropZone * 0.90
    );
    if (effChannelMask > 0.02 && outsideWash > 0.15 && runningDripCol > 0.05) {
      inDripLine = effChannelMask * outsideWash * runningDripCol;
      velNext.x = mix(velNext.x, max(velNext.y, 0.0) * chSlopeX, 0.88 * inDripLine);
    }

    // Wide smooth dry-paper barrier hugs the curved teardrop silhouette so meniscus stays crisp
    float adjFast = max(
      smoothstep(0.24, 0.54, vLy) * smoothstep(0.04, 0.14, wL),
      smoothstep(0.24, 0.54, vRy) * smoothstep(0.04, 0.14, wR)
    );
    float flankOuterR = teardropEffHalfW + 6.5;
    float flankInnerR = teardropEffHalfW + 0.65;
    float flankZone = smoothstep(0.16, 0.01, effChannelMask) * smoothstep(flankOuterR, flankInnerR, nearChanDist);
    float dryMargin = smoothstep(0.16, 0.04, water) * outsideWash;
    float tipPerimeterLock = max(nearChanBroken, max(adjFast, teardropZone * smoothstep(0.14, 0.01, effChannelMask)));
    dryFlankBarrier = clamp(flankZone * tipPerimeterLock * dryMargin, 0.0, 1.0);
    if (dryFlankBarrier > 0.05) {
      velNext.x *= (1.0 - dryFlankBarrier);
      vel.x *= (1.0 - dryFlankBarrier);
    }
  }
  float dripWallSuppress = clamp(max(inDripLine * 0.86, max(dryFlankBarrier * 0.98, teardropZone * 0.84)), 0.0, 0.98);

  float mob = smoothstep(0.015, 0.40, maxNbW) * (0.20 + 0.80 * u_wetness) * ((u_hasSurface == 1) ? mix(0.75, 1.32, u_surfSlip) : 1.0);

  float spd = length(vel);
  float advScale = min(3.2, (0.35 + 0.95 * u_streamFlow) * mob * u_dt);
  vec2 advVel = (inDripLine > 0.15 || dryFlankBarrier > 0.15) ? vec2(vel.y * chSlopeX * inDripLine, vel.y) : vel;
  vec2 backUv = clamp(v_uv - advVel * u_texel * advScale, u_uvClamp.xy, u_uvClamp.zw);
  bool inBack = inMaskWorld(u_simOrigin + backUv * 1024.0, backUv);
  vec4 pigAdv = inBack ? texture(u_pigment, backUv) : pigC;
  float waterAdv = inBack ? texture(u_vel, backUv).z : water;

  float streamMix = clamp(spd * 0.34 * advScale, 0.0, 0.42) * (1.0 - dryFlankBarrier * 0.96);
  vec4 pigOut = pigC;
  if (pigAdv.a > 0.004 && streamMix > 0.002) {
    pigOut = wcMixPremulKeep(pigC, pigAdv, streamMix, u_physicalMix, 0.992);
  }
  float waterOut = mix(water, waterAdv, streamMix);

  vec4 pL_c = inL ? texture(u_pigment, uvL) : pigOut;
  vec4 pR_c = inR ? texture(u_pigment, uvR) : pigOut;
  vec4 pT_c = inT ? texture(u_pigment, uvT) : pigOut;
  vec4 pB_c = inB ? texture(u_pigment, uvB) : pigOut;

  // Left/right paper wall resistance blocks horizontal capillary leak out of narrow drip lines
  float allowHorizWick = 1.0 - dripWallSuppress;
  float bestW = water;
  vec4 bestPig = pigOut;
  if (allowHorizWick > 0.12 && inL && wL > bestW && pL_c.a > 0.004) { bestW = wL; bestPig = pL_c; }
  if (allowHorizWick > 0.12 && inR && wR > bestW && pR_c.a > 0.004) { bestW = wR; bestPig = pR_c; }
  if (inT && wT > bestW && pT_c.a > 0.004) { bestW = wT; bestPig = pT_c; }
  if (inB && wB > bestW && pB_c.a > 0.004) { bestW = wB; bestPig = pB_c; }

  float poreOpen = (u_hasSurface == 1) ? mix(0.55, 1.25, u_surfAbsorb) * (0.75 + 0.65 * surfCavity + 0.35 * u_surfChannel) : 1.0;
  float channelOpen = smoothstep(0.22, 0.88, tooth + u_bloom * 0.32 - 0.15) * clamp(poreOpen, 0.25, 1.35);
  float grainDiff = 1.0 - (u_granulation + ((u_hasSurface == 1) ? u_surfResist * 0.25 : 0.0)) * 0.28 * (1.0 - tooth);
  float wickBase = clamp(u_bloom * 0.22 * mob * channelOpen * grainDiff * u_dt, 0.0, 0.24) * (1.0 - dripWallSuppress);
  float wickAmt = wickBase * max(0.0, (bestW - water) * 2.2 + 0.20);
  if (wickAmt > 0.002 && bestW > 0.04 && bestPig.a > 0.004) {
    if (bestPig.a >= pigOut.a * 0.85) {
      pigOut = wcMixPremulKeep(pigOut, bestPig, wickAmt, u_physicalMix, 0.992);
      waterOut = mix(waterOut, bestW, wickAmt * 0.85);
    } else if (pigOut.a > 0.01 && bestW > water + 0.04) {
      pigOut = wcMixPremulKeep(pigOut, bestPig, wickAmt * 0.50, u_physicalMix, 0.99);
      waterOut = mix(waterOut, bestW, wickAmt * 0.68);
    }
  }

  // Wet-to-wet contact mixing: wherever neighboring pixels share live water, blend contacted pigments without losing richness
  float maxShareW = max(
    allowHorizWick * min(waterOut, inL ? wL : 0.0),
    max(allowHorizWick * min(waterOut, inR ? wR : 0.0), max(min(waterOut, inT ? wT : 0.0), min(waterOut, inB ? wB : 0.0)))
  );
  if (maxShareW > 0.05 && dryFlankBarrier < 0.4) {
    float wetMixW = 0.0;
    vec4 wetNbSum = vec4(0.0);
    if (allowHorizWick > 0.12 && inL && wL > 0.04 && pL_c.a > 0.003) { float ww = min(waterOut, wL) * allowHorizWick; wetNbSum += pL_c * ww; wetMixW += ww; }
    if (allowHorizWick > 0.12 && inR && wR > 0.04 && pR_c.a > 0.003) { float ww = min(waterOut, wR) * allowHorizWick; wetNbSum += pR_c * ww; wetMixW += ww; }
    if (inT && wT > 0.04 && pT_c.a > 0.003) { float ww = min(waterOut, wT); wetNbSum += pT_c * ww; wetMixW += ww; }
    if (inB && wB > 0.04 && pB_c.a > 0.003) { float ww = min(waterOut, wB); wetNbSum += pB_c * ww; wetMixW += ww; }
    if (wetMixW > 0.005) {
      vec4 wetNbAvg = wetNbSum / wetMixW;
      float contactBlend = clamp((0.06 + 0.14 * u_wetness + 0.10 * u_bloom) * smoothstep(0.05, 0.50, maxShareW) * u_dt, 0.0, 0.22);
      pigOut = wcMixPremulKeep(pigOut, wetNbAvg, contactBlend, u_physicalMix, 0.992);
    }
  }

  float wL_edge = inL ? wL : water;
  float wR_edge = inR ? wR : water;
  float wT_edge = inT ? wT : water;
  float wB_edge = inB ? wB : water;
  float gradW = length(vec2((wR_edge - wL_edge) * allowHorizWick, wB_edge - wT_edge));
  if (u_edge > 0.02 && gradW > 0.08 && pigOut.a > 0.02 && dryFlankBarrier < 0.25) {
    float rimStr = clamp(gradW * 0.12 * u_edge * mob * u_dt, 0.0, 0.024);
    float dA = rimStr * 0.24 * (1.0 - pigOut.a);
    if (dA > 0.0003) {
      float newA = clamp(pigOut.a + dA, 0.0, 1.0);
      vec3 straight = clamp(pigOut.rgb / max(0.001, pigOut.a), 0.0, 1.0);
      vec3 richCol = concentratePigmentCol(straight, dA * 0.35);
      pigOut.rgb = clamp(richCol * newA, 0.0, newA);
      pigOut.a = newA;
    }
  }

  // Backruns (Cauliflowers): strictly suppressed on drip walls/flanks so drips stay crisp without cauliflower halos
  if (u_backrun > 0.01 && maxNbW > 0.06 && dripWallSuppress < 0.25 && inDripLine < 0.15) {
    float brMask = 1.0 - max(dripWallSuppress, inDripLine);
    vec2 brOffX = vec2(u_texel.x * 2.5, 0.0);
    vec2 brOffY = vec2(0.0, u_texel.y * 2.5);
    vec2 brUvL = clamp(v_uv - brOffX, u_uvClamp.xy, u_uvClamp.zw);
    vec2 brUvR = clamp(v_uv + brOffX, u_uvClamp.xy, u_uvClamp.zw);
    vec2 brUvT = clamp(v_uv - brOffY, u_uvClamp.xy, u_uvClamp.zw);
    vec2 brUvB = clamp(v_uv + brOffY, u_uvClamp.xy, u_uvClamp.zw);
    float wL2 = inMaskWorld(u_simOrigin + brUvL * 1024.0, brUvL) ? texture(u_vel, brUvL).z : waterOut;
    float wR2 = inMaskWorld(u_simOrigin + brUvR * 1024.0, brUvR) ? texture(u_vel, brUvR).z : waterOut;
    float wT2 = inMaskWorld(u_simOrigin + brUvT * 1024.0, brUvT) ? texture(u_vel, brUvT).z : waterOut;
    float wB2 = inMaskWorld(u_simOrigin + brUvB * 1024.0, brUvB) ? texture(u_vel, brUvB).z : waterOut;
    vec2 broadWGrad = vec2(wR2 - wL2, wB2 - wT2);
    float broadLen = length(broadWGrad);

    vec2 cfCurl = sampleCurl(worldPos, 1.35, 0.038);
    float cfN1 = valueNoise(worldPos * 0.062 + cfCurl * 1.10);
    float cfN2 = valueNoise(worldPos * 0.18 - cfCurl * 0.80 + vec2(11.4, 27.9));
    float cfLobe = smoothstep(0.24, 0.85, cfN1 * 0.56 + cfN2 * 0.30 + tooth * 0.14 - surfCavity * 0.08);
    float cfRimMask = smoothstep(0.32, 0.64, cfN1 * 0.65 + cfN2 * 0.35);
    float wetMob = (0.18 + 0.82 * u_wetness) * smoothstep(0.05, 0.42, maxNbW);

    if (broadLen > 0.015) {
      vec2 pushDir = -broadWGrad / broadLen;
      velNext = clamp(velNext + pushDir * (u_backrun * brMask * (0.35 + 0.95 * cfLobe) * wetMob * 0.68 * u_dt), vec2(-u_maxVel), vec2(u_maxVel));

      float pullDist = (1.0 + 2.4 * u_backrun * cfLobe) * u_dt;
      vec2 backCfUv = clamp(v_uv - pushDir * u_texel * pullDist, u_uvClamp.xy, u_uvClamp.zw);
      if (inMaskWorld(u_simOrigin + backCfUv * 1024.0, backCfUv)) {
        vec4 pigIn = texture(u_pigment, backCfUv);
        float waterIn = texture(u_vel, backCfUv).z;
        float pushStrength = smoothstep(0.02, 0.24, broadLen) * u_backrun * brMask * (0.25 + 0.75 * cfLobe) * wetMob;
        float sweepAmt = clamp(pushStrength * 0.42, 0.0, 0.48);
        if (pigIn.a > 0.004 && waterIn >= waterOut * 0.88) {
          pigOut = wcMixPremulKeep(pigOut, pigIn, sweepAmt, u_physicalMix, 0.992);
          waterOut = max(waterOut, mix(waterOut, waterIn, sweepAmt * 0.78));
        }
      }
    }

    float minW2 = min(min(wL2, wR2), min(wT2, wB2));
    float minPigA = min(min(pL_c.a, pR_c.a), min(pT_c.a, pB_c.a));
    float maxPigA = max(max(pL_c.a, pR_c.a), max(pT_c.a, pB_c.a));
    float frontBoundary = max(smoothstep(0.05, 0.28, waterOut - minW2), smoothstep(0.04, 0.20, maxPigA - minPigA));
    float avgW2 = 0.25 * (wL2 + wR2 + wT2 + wB2);
    float tideSignal = smoothstep(0.03, 0.22, broadLen + abs(waterOut - avgW2) * 1.4) * frontBoundary;
    if (pigOut.a > 0.16 && tideSignal > 0.01) {
      if (dryBelow < 0.15) {
        float flushZone = smoothstep(0.28, 0.82, waterOut) * (1.0 - tideSignal * 0.72) * u_backrun * brMask * (0.35 + 0.65 * cfLobe);
        float flushAlpha = clamp(flushZone * 0.012 * u_dt, 0.0, 0.016) * smoothstep(0.22, 0.65, pigOut.a);
        if (flushAlpha > 0.001) {
          float keep = 1.0 - flushAlpha;
          pigOut.rgb *= keep;
          pigOut.a *= keep;
        }
      }
      float rimBand = tideSignal * (0.30 + 0.70 * cfRimMask) * smoothstep(0.05, 0.42, maxNbW) * u_backrun * brMask;
      float rimBoost = clamp(rimBand * 0.14 * u_dt, 0.0, 0.16);
      float dA = rimBoost * 0.24 * (1.0 - pigOut.a);
      if (dA > 0.0005 && pigOut.a > 0.004) {
        float newA = clamp(pigOut.a + dA, 0.0, 1.0);
        vec3 straight = clamp(pigOut.rgb / pigOut.a, 0.0, 1.0);
        vec3 richCol = concentratePigmentCol(straight, dA * 0.35);
        pigOut.rgb = clamp(richCol * newA, 0.0, newA);
        pigOut.a = newA;
      }
    }
  }

  // Gravity Drips:
  // 1) Wet wash interior: uniform sheet settling down (unaware of channels — never slices upper/middle wash).
  // 2) Bottom rim: paper resistance holds water; open drains pull queued water through a tapered triangle funnel;
  //    when traffic backs up and gravity overpowers resistance, nearby overflow sites open a new drip.
  // 3) Below rim: smooth anti-aliased parallel-walled drips with continuous overlap and zero white outlines.
  if (u_gravityDrip > 0.01) {
    vec2 chanStepUv = vec2(chSlopeX, 1.0) * u_texel;
    vec2 chUpUv1 = clamp(v_uv - chanStepUv * 1.6, u_uvClamp.xy, u_uvClamp.zw);
    vec2 chUpUv2 = clamp(v_uv - chanStepUv * 3.2, u_uvClamp.xy, u_uvClamp.zw);
    bool inUp1 = inMaskWorld(u_simOrigin + chUpUv1 * 1024.0, chUpUv1);
    bool inUp2 = inMaskWorld(u_simOrigin + chUpUv2 * 1024.0, chUpUv2);
    vec4 vUp1 = inUp1 ? texture(u_vel, chUpUv1) : vec4(0.0);
    vec4 vUp2 = inUp2 ? texture(u_vel, chUpUv2) : vec4(0.0);
    vec4 pUp1 = inUp1 ? texture(u_pigment, chUpUv1) : pigOut;
    vec4 pUp2 = inUp2 ? texture(u_pigment, chUpUv2) : pigOut;

    float upHead = max(wT, max(vUp1.z, vUp2.z * 0.97));
    float dripSupplyW = max(waterOut, upHead);
    float dripSupplyA = max(pigOut.a, max(pUp1.a, max(inT ? pT_c.a : 0.0, pUp2.a)));

    if (dripSupplyW > 0.04 && dripSupplyA > 0.004) {
      float upVel1Y = max(0.0, inUp1 ? decodeVel(vUp1, u_isFloat, u_maxVel).y : 0.0);
      float upVelTY = max(0.0, inT ? decodeVel(vT_tex, u_isFloat, u_maxVel).y : 0.0);
      float upDropVel = max(upVel1Y, max(upVelTY, max(nearChanVelY, nearChanUp3VelY)));
      float belowVelY = max(0.0, inB ? decodeVel(vB_tex, u_isFloat, u_maxVel).y : 0.0);

      float wetMob = (0.34 + 0.66 * u_wetness) * smoothstep(0.04, 0.28, max(dripSupplyW, nearChanUp3W));
      float drainRate = u_gravityDrip * (0.085 + 0.145 * u_wetness) * clamp(u_dt, 0.25, 1.5);

      float isDryBelowWash = outsideWash * smoothstep(0.16, 0.03, waterOut);
      float isBottomRim = dryBelow * smoothstep(0.09, 0.22, waterOut) * (1.0 - smoothstep(0.30, 0.68, upDropVel) * outsideWash * smoothstep(0.15, 0.45, nearChanBroken));
      float isAlreadyDrip = smoothstep(0.22, 0.58, upDropVel) * smoothstep(0.18, 0.55, outsideWash) * smoothstep(0.15, 0.45, nearChanBroken);

      // Measure hydrostatic water column directly above this rim pixel
      vec2 wUp8Uv = clamp(v_uv - chanStepUv * 8.0, u_uvClamp.xy, u_uvClamp.zw);
      vec2 wUp18Uv = clamp(v_uv - chanStepUv * 18.0, u_uvClamp.xy, u_uvClamp.zw);
      float wUp8 = inMaskWorld(u_simOrigin + wUp8Uv * 1024.0, wUp8Uv) ? texture(u_vel, wUp8Uv).z : 0.0;
      float wUp18 = inMaskWorld(u_simOrigin + wUp18Uv * 1024.0, wUp18Uv) ? texture(u_vel, wUp18Uv).z : 0.0;
      float localColDepth = 0.25 * (
        smoothstep(0.18, 0.82, wT) +
        smoothstep(0.18, 0.82, vUp2.z) +
        smoothstep(0.18, 0.82, wUp8) +
        smoothstep(0.18, 0.82, wUp18)
      );

      // Inside the wet wash interior: gentle uniform gravity settling (unaware of channels!)
      if (inWashFootprint > 0.10 && dryBelow < 0.85) {
        velNext.y = clamp(velNext.y + u_gravityDrip * 0.22 * wetMob * (1.0 - dryBelow) * u_dt, -u_maxVel, min(u_maxVel, 0.62));
      }

      // 1. Drain downward inside wet wash & stockpile against dry bottom rim surface-tension resistance
      float belowWet = smoothstep(0.05, 0.16, wB) * (1.0 - 0.48 * smoothstep(0.76, 0.98, wB));
      float belowStream = smoothstep(0.42, 1.10, belowVelY);
      float drainOutOpen = max(belowWet, belowStream * 0.95);
      float drainIn = (inT && wT > 0.06) ? max(0.0, wT - 0.06) * drainRate * smoothstep(1.0, 0.72, waterOut) : 0.0;
      float drainOut = max(0.0, waterOut - 0.06) * drainRate * drainOutOpen;
      waterOut = clamp(waterOut + drainIn - drainOut, 0.0, 1.0);

      // 2. Bottom-rim surface tension: collects & pools water laterally in a cohesive dome ("water head") before snapping through
      if (isBottomRim > 0.08 && nearChanBroken < 0.25 && u_waterTension > 0.05 && wL > 0.08 && wR > 0.08) {
        float domeEq = clamp(u_waterTension * 0.14 * (1.0 - nearChanBroken * 4.0) * isBottomRim * clamp(u_dt, 0.25, 1.5), 0.0, 0.16);
        waterOut = mix(waterOut, 0.5 * (wL + wR), domeEq);
      }

      float trafficRoom = smoothstep(0.95, 0.44, nearChanW);
      float trafficCongestion = (1.0 - trafficRoom) * nearChanBroken;
      if (isBottomRim > 0.08 && nearChanDist < 28.0) {
        if (effChannelMask < 0.25 && waterOut > 0.10 && nearChanDist > 1.6) {
          if (nearChanBroken > 0.05) {
            float trafficQueue = nearChanBroken * smoothstep(0.18, 0.78, nearChanW);
            float funnelW = mix(10.0, 26.0 + 16.0 * u_waterTension, max(trafficQueue, smoothstep(0.22, 0.72, waterOut)));
            float fTri = clamp(1.0 - nearChanDist / funnelW, 0.0, 1.0);
            float fShape = fTri * fTri * (3.0 - 2.0 * fTri);
            float dirToChan = (nearChanX >= worldPos.x) ? 1.0 : -1.0;

            if (trafficRoom > 0.04) {
              float siphonGain = 0.75 + 0.75 * u_waterTension;
              float funnelOutAmt = isBottomRim * nearChanBroken * trafficRoom * fShape * u_gravityDrip * 0.24 * siphonGain * clamp(u_dt, 0.25, 1.5);
              float takeW = max(0.0, waterOut - 0.08) * min(0.52, funnelOutAmt);
              waterOut = max(0.0, waterOut - takeW);
              velNext.x = clamp(velNext.x + dirToChan * min(0.95, funnelOutAmt * 2.4) * wetMob, -u_maxVel, u_maxVel);
            }

            if (fShape > 0.05) {
              float sagVel = u_gravityDrip * (0.28 + 0.58 * max(trafficQueue, 0.25)) * fShape * nearChanBroken * wetMob * u_dt;
              velNext.y = clamp(velNext.y + sagVel, -u_maxVel, min(u_maxVel, 0.85));
              if (wB < 0.14 && inT && wT > 0.10 && pT_c.a > 0.005) {
                float pouchPull = clamp(fShape * nearChanBroken * u_gravityDrip * 0.20 * wetMob * u_dt, 0.0, 0.24);
                pigOut = mixPremulPaint(pigOut, pT_c, pouchPull, u_physicalMix);
                waterOut = max(waterOut, wT * (0.94 + 0.04 * fShape));
              }
            }
          } else {
            // Before any drain breaks open, rim tension slides pooled edge water gently toward the nearest pocket without over-inflating
            float dirToChan = (nearChanX >= worldPos.x) ? 1.0 : -1.0;
            float prePull = smoothstep(26.0, 3.0, nearChanDist) * smoothstep(0.22, 0.62, waterOut) * isBottomRim * u_gravityDrip * (0.05 + 0.06 * u_waterTension) * clamp(u_dt, 0.25, 1.5);
            float takeRimW = max(0.0, waterOut - 0.16) * min(0.20, prePull);
            waterOut = max(0.0, waterOut - takeRimW);
            velNext.x = clamp(velNext.x + dirToChan * min(0.42, prePull * 2.0) * wetMob, -u_maxVel, u_maxVel);
          }
        }
      }

      if (isBottomRim > 0.08 && effChannelMask > 0.25 && nearChanBroken > 0.05 && waterOut < 0.98 && (wL > 0.10 || wR > 0.10)) {
        vec2 bankL = clamp(v_uv - vec2(u_texel.x * 5.0, 0.0), u_uvClamp.xy, u_uvClamp.zw);
        vec2 bankR = clamp(v_uv + vec2(u_texel.x * 5.0, 0.0), u_uvClamp.xy, u_uvClamp.zw);
        float wBankL = inMaskWorld(u_simOrigin + bankL * 1024.0, bankL) ? texture(u_vel, bankL).z : 0.0;
        float wBankR = inMaskWorld(u_simOrigin + bankR * 1024.0, bankR) ? texture(u_vel, bankR).z : 0.0;
        if (strokeCov > 0.02 || (wBankL > 0.10 && wBankR > 0.10)) {
          float rimSupply = max(max(wL, wR), max(wBankL, wBankR));
          float feedCap = min(0.98, max(waterOut, rimSupply * 0.98));
          float selfTrafficRoom = smoothstep(feedCap, 0.42, waterOut);
          if (rimSupply > 0.14 && selfTrafficRoom > 0.04) {
            float funnelFeed = clamp(rimSupply * (0.12 + 0.12 * u_waterTension) * nearChanBroken * isBottomRim * u_gravityDrip * selfTrafficRoom * clamp(u_dt, 0.25, 1.5), 0.0, 0.16);
            waterOut = min(feedCap, waterOut + funnelFeed);
          }
        }
      }

      if (isBottomRim > 0.08 && effChannelMask < 0.15 && waterOut < 0.95) {
        float funnelRelief = (nearChanBroken > 0.05 && nearChanDist < 18.0) ? smoothstep(18.0, 2.0, nearChanDist) * (0.35 + 0.20 * u_waterTension) : 0.0;
        velNext.y *= (1.0 - clamp(0.84 + 0.10 * u_waterTension - funnelRelief, 0.28, 0.94) * isBottomRim);
      }

      float rimHold = smoothstep(0.16, 0.04, wB) * smoothstep(0.14, 0.56, waterOut);
      if (rimHold > 0.02 && inT && wT > 0.10 && pT_c.a > 0.005) {
        float rimMix = clamp(u_gravityDrip * 0.11 * rimHold * wetMob * u_dt, 0.0, 0.15);
        pigOut = mixPremulPaint(pigOut, pT_c, rimMix, u_physicalMix);
        waterOut = min(1.0, max(waterOut, wT * 0.96) + max(0.0, wT - 0.10) * 0.018 * rimHold * u_gravityDrip * clamp(u_dt, 0.25, 1.5));
        float dA = rimMix * 0.18 * (1.0 - pigOut.a);
        if (pigOut.a > 0.01 && dA > 0.0003) {
          float beadA = clamp(pigOut.a + dA, 0.0, 1.0);
          vec3 straight = clamp(pigOut.rgb / pigOut.a, 0.0, 1.0);
          vec3 richCol = concentratePigmentCol(straight, dA * 0.28);
          pigOut.rgb = clamp(richCol * beadA, 0.0, beadA);
          pigOut.a = beadA;
        }
      }

      // 3. Rim breakthrough against water tension (hydrostatic dome water head vs surface tension threshold)
      float trScale = 0.14 + 0.24 * u_waterTension;
      float tensionRelief = (nearChanBroken > 0.15 && nearChanDist > nearChanHalfW + 1.5 && trafficCongestion < 0.45)
        ? nearChanBroken * (1.0 - trafficCongestion) * trScale * smoothstep(28.0 + 12.0 * u_waterTension, 4.0, nearChanDist)
        : 0.0;
      float openHysteresis = chThresh * (1.0 - 0.34 * u_waterTension * nearChanBroken);
      float rimOverflowGate = (effChannelMask > 0.06) ? (openHysteresis + tensionRelief) : mix(0.92, 1.48, u_waterTension);
      float effBreakThresh = mix(rimOverflowGate, paperResist, isAlreadyDrip);
      float overflowBoost = trafficCongestion * smoothstep(0.32, 0.78, waterOut) * u_gravityDrip * 0.22;
      float chanSupplyW = max(upHead, max(nearChanW, nearChanUp3W));
      float localPoolW = (nearChanDist < 28.0) ? mix(waterOut, min(waterOut, nearChanDomeW + 0.05), 0.40 * u_waterTension * (1.0 - nearChanBroken)) : waterOut;
      float rimHydroHead = localPoolW * 0.72 + localColDepth * 0.40 + smoothstep(0.84, 1.0, localPoolW) * 0.16;
      float rimCollectedW = mix(rimHydroHead, chanSupplyW, isAlreadyDrip);
      float headPressure = rimCollectedW + (clamp(upDropVel * 0.08, 0.0, 0.11) + u_gravityDrip * 0.05) * isAlreadyDrip + overflowBoost;
      float snapHalf = mix(0.060, 0.015, u_waterTension);
      float breakout = smoothstep(effBreakThresh - snapHalf, effBreakThresh + snapHalf * 1.4, headPressure);
      float canRunDrip = max(
        isBottomRim * smoothstep(openHysteresis + tensionRelief - snapHalf, openHysteresis + tensionRelief + snapHalf * 1.3, rimHydroHead + overflowBoost),
        max(isDryBelowWash * isAlreadyDrip, outsideWash * isAlreadyDrip)
      );
      float activeGate = effChannelMask * breakout * canRunDrip;

      // Pin downward momentum at the bottom rim until water tension actually snaps
      if (isBottomRim > 0.08 && isAlreadyDrip < 0.25) {
        float pinMin = mix(0.28, 0.04, u_waterTension);
        velNext.y *= mix(pinMin, 1.0, breakout * effChannelMask);
      }

      if (activeGate > 0.04) {
        float excessDrive = smoothstep(0.04, 0.88, breakout);
        float tensionSurge = 1.0 + 0.55 * u_waterTension * nearChanBroken;
        float streamDrive = u_gravityDrip * (0.80 + 1.45 * chSiteRun) * wetMob * excessDrive * tensionSurge * u_dt;
        velNext.y = mix(velNext.y * 0.40, clamp(velNext.y + streamDrive, -u_maxVel, u_maxVel), breakout);
        velNext.x = mix(velNext.x, velNext.y * chSlopeX, 0.90);

        // Stride scales organically with excess weight above resistance & sudden dome burst
        float dropPullPx = (0.75 + 1.65 * u_gravityDrip) * wetMob * excessDrive * tensionSurge * u_dt;
        vec2 dropBackUv = clamp(v_uv - vec2(chSlopeX, 1.0) * dropPullPx * u_texel, u_uvClamp.xy, u_uvClamp.zw);
        vec2 chanBackUv = clamp(v_uv + vec2(nearChanX - worldPos.x - chSlopeX * dropPullPx, -dropPullPx) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
        if (inMaskWorld(u_simOrigin + dropBackUv * 1024.0, dropBackUv)) {
          vec4 pigDrop = texture(u_pigment, dropBackUv);
          float wDrop = texture(u_vel, dropBackUv).z;
          if (wDrop < 0.05 && inT && wT > 0.05 && pT_c.a > 0.008) {
            pigDrop = pT_c;
            wDrop = wT;
          }
          if (nearChanDist < 12.0 && inMaskWorld(u_simOrigin + chanBackUv * 1024.0, chanBackUv)) {
            vec4 pigChan = texture(u_pigment, chanBackUv);
            float wChan = texture(u_vel, chanBackUv).z;
            if (wChan > 0.05 && pigChan.a > 0.008) {
              float edgeCohesion = 0.74 * outsideWash;
              pigDrop = mix(pigDrop, pigChan, edgeCohesion);
              wDrop = mix(wDrop, wChan, edgeCohesion);
            }
          }

          float wallMix = clamp(effChannelMask * smoothstep(0.05, 0.10, wDrop), 0.0, 0.98);
          if (wallMix > 0.004 && pigDrop.a > 0.008 && wDrop > 0.05) {
            float absPenalty = (u_hasSurface == 1) ? clamp(u_surfAbsorb * 0.012, 0.0, 0.018) : 0.0;
            float carryDecay = mix(0.958, 0.988, clamp(chSiteRun * 0.65 + u_gravityDrip * 0.35, 0.0, 1.0)) - absPenalty;
            if (pigOut.a <= 0.018) {
              pigOut = mixPremulPaint(pigOut, pigDrop, wallMix, u_physicalMix);
              waterOut = max(waterOut, wDrop * carryDecay);
            } else {
              // Inside the pigment-collecting teardrop, never dilute existing rich pigment back down toward lighter stem alpha
              float hueMix = clamp(wallMix * (teardropZone > 0.1 ? 0.32 : 0.68), 0.0, 0.66);
              pigOut = wcMixPremulKeep(pigOut, pigDrop, hueMix, u_physicalMix, 0.994);
              waterOut = max(waterOut, wDrop * carryDecay);
            }
          }
        }
      }

      // Teardrop droplet head & capillary rim: stacks optical pigment concentration & saturation without black multiply
      if (teardropZone > 0.04 && effChannelMask > 0.06 && max(waterOut, nearChanW) > 0.05) {
        if (pigOut.a <= 0.025 && nearChanDist < 12.0 && nearChanW > 0.06) {
          vec2 beadCenterUv = clamp(v_uv + vec2(nearChanX - worldPos.x, 0.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
          if (inMaskWorld(u_simOrigin + beadCenterUv * 1024.0, beadCenterUv)) {
            vec4 pBeadCenter = texture(u_pigment, beadCenterUv);
            if (pBeadCenter.a > 0.012) {
              float swellMix = clamp(effChannelMask * max(isBeadZone, teardropZone * 0.75) * 0.82, 0.0, 0.96);
              pigOut = mixPremulPaint(pigOut, pBeadCenter, swellMix, u_physicalMix);
              waterOut = max(waterOut, nearChanW * 0.94);
            }
          }
        }
        if (waterOut > 0.04 && pigOut.a > 0.012) {
          float edgeBand = smoothstep(0.96, 0.36, effChannelMask) * smoothstep(0.06, 0.44, effChannelMask);
          float bottomMeniscus = smoothstep(2.2, 0.3, distFromBottom) * smoothstep(0.04, 0.14, max(nearChanW, nearChanUp3W));
          float capRim = clamp(max(edgeBand, bottomMeniscus * 0.92), 0.0, 1.0);
          float beadStrength = teardropZone * (0.44 + 0.56 * slowOrStopped);
          float poolAmt = clamp((0.12 * beadStrength + 0.22 * capRim * teardropZone) * (0.55 + 0.45 * u_gravityDrip) * clamp(u_dt, 0.25, 1.5), 0.0, 0.28);
          float dA = poolAmt * 0.78 * max(0.0, 0.97 - pigOut.a);
          if (poolAmt > 0.004) {
            float nA = clamp(pigOut.a + dA, 0.0, 1.0);
            vec3 straight = clamp(pigOut.rgb / max(0.004, pigOut.a), 0.0, 1.0);
            // Reference unmodified upstream stem centerline pigment & concentrate chromatically (preserve peak channel -> "more pigment", zero black!)
            vec2 chanBaseUv = clamp(v_uv + vec2(nearChanX - worldPos.x, 0.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
            vec2 stemUp16Uv = clamp(chanBaseUv - vec2(nearChanSlopeX * 16.0, 16.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
            vec2 stemUp8Uv = clamp(chanBaseUv - vec2(nearChanSlopeX * 8.0, 8.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
            vec4 pRef = inMaskWorld(u_simOrigin + stemUp16Uv * 1024.0, stemUp16Uv) ? texture(u_pigment, stemUp16Uv) : vec4(0.0);
            if (pRef.a <= 0.04 && inMaskWorld(u_simOrigin + stemUp8Uv * 1024.0, stemUp8Uv)) pRef = texture(u_pigment, stemUp8Uv);
            if (pRef.a <= 0.04 && inMaskWorld(u_simOrigin + chanBaseUv * 1024.0, chanBaseUv)) pRef = texture(u_pigment, chanBaseUv);
            vec3 nextCol = straight;
            if (pRef.a > 0.04) {
              vec3 refCol = clamp(pRef.rgb / pRef.a, 0.0, 1.0);
              float maxCh = max(0.004, max(refCol.r, max(refCol.g, refCol.b)));
              vec3 normC = refCol / maxCh;
              float concBoost = 0.24 * beadStrength + 0.42 * capRim * teardropZone;
              vec3 absorbedNorm = pow(max(normC, vec3(0.005)), vec3(1.0 + concBoost));
              float peakKeep = maxCh * (1.0 - 0.07 * clamp(concBoost, 0.0, 1.0));
              vec3 targetDeep = clamp(absorbedNorm * peakKeep, refCol * 0.66, refCol);
              nextCol = clamp(mix(straight, targetDeep, clamp(poolAmt * 0.72, 0.05, 0.25)), refCol * 0.66, vec3(1.0));
            }
            pigOut.rgb = clamp(nextCol * nA, 0.0, nA);
            pigOut.a = nA;
          }
        }
      } else if (inDripLine > 0.12 && effChannelMask > 0.06 && waterOut > 0.05 && pigOut.a > 0.015) {
        // Crisp capillary boundary along stem walls: pure chromatic concentration anchored to centerline
        float stemEdge = smoothstep(0.96, 0.40, effChannelMask) * smoothstep(0.06, 0.45, effChannelMask);
        if (stemEdge > 0.05) {
          float sPool = clamp(stemEdge * inDripLine * 0.075 * clamp(u_dt, 0.25, 1.5), 0.0, 0.08);
          float dA = sPool * 0.44 * max(0.0, 0.93 - pigOut.a);
          float nA = clamp(pigOut.a + dA, 0.0, 1.0);
          vec3 straight = clamp(pigOut.rgb / max(0.004, pigOut.a), 0.0, 1.0);
          vec2 chanCenterUv = clamp(v_uv + vec2(nearChanX - worldPos.x, 0.0) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
          vec4 pStemCenter = inMaskWorld(u_simOrigin + chanCenterUv * 1024.0, chanCenterUv) ? texture(u_pigment, chanCenterUv) : vec4(0.0);
          vec3 nextCol = straight;
          if (pStemCenter.a > 0.04) {
            vec3 stemCol = clamp(pStemCenter.rgb / pStemCenter.a, 0.0, 1.0);
            float maxCh = max(0.004, max(stemCol.r, max(stemCol.g, stemCol.b)));
            vec3 normC = stemCol / maxCh;
            vec3 stemTarget = clamp(pow(max(normC, vec3(0.005)), vec3(1.24)) * (maxCh * 0.96), stemCol * 0.74, stemCol);
            nextCol = clamp(mix(straight, stemTarget, clamp(sPool * 1.4, 0.03, 0.14)), stemCol * 0.74, vec3(1.0));
          }
          pigOut.rgb = clamp(nextCol * nA, 0.0, nA);
          pigOut.a = nA;
        }
      }
    }
  }

  float effGran = clamp(u_granulation + ((u_hasSurface == 1) ? u_surfRelief * 0.35 : 0.0), 0.0, 1.25);
  if (effGran > 0.02 && pigOut.a > 0.04 && mob > 0.002) {
    float valleyWeight = clamp((0.52 - tooth) + surfCavity * 0.35, -0.45, 0.85);
    float valleyBias = clamp(valleyWeight * effGran * 0.025 * mob, -0.015, 0.02);
    vec3 gStraight = clamp(pigOut.rgb / max(0.004, pigOut.a), 0.0, 1.0);
    float nextGranA = clamp(pigOut.a + valleyBias * pigOut.a * (1.0 - pigOut.a), 0.0, 1.0);
    if (valleyWeight > 0.0) {
      float gConc = clamp(valleyWeight * effGran * 0.032 * mob, 0.0, 0.05);
      gStraight = mix(gStraight, concentratePigmentCol(gStraight, gConc), 0.85);
    }
    pigOut.rgb = clamp(gStraight * nextGranA, 0.0, nextGranA);
    pigOut.a = nextGranA;
  }

  if (u_alphaLock == 1) {
    pigOut.rgb = (pigOut.a > 0.001 && pigC.a > 0.001) ? clamp(pigOut.rgb * (pigC.a / pigOut.a), 0.0, 1.0) : pigC.rgb;
    pigOut.a = pigC.a;
  }

  pigOut = clamp(pigOut, 0.0, 1.0);
  pigOut.rgb = min(pigOut.rgb, vec3(pigOut.a));
  outPigment = pigOut;
  outVel = vec4(encodeVel(velNext, u_isFloat, u_maxVel), clamp(waterOut, 0.0, 1.0), strokeCov);
}
`;

const DRY_SHARPEN_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_pigment;
uniform sampler2D u_vel;
uniform vec2 u_simOrigin;
uniform vec2 u_texel;
uniform vec4 u_uvClamp;
uniform float u_edge;
uniform float u_wetness;
uniform float u_backrun;
uniform sampler2D u_selMask;
uniform int u_hasSelMask;
uniform vec4 u_selMaskRect;

out vec4 outPigment;

${WATERCOLOR_GLSL_COMMON}

float selMaskAlpha(vec2 wp) {
  if (u_hasSelMask == 0) return 1.0;
  vec2 mUv = (wp - u_selMaskRect.xy) / u_selMaskRect.zw;
  if (mUv.x < 0.0 || mUv.x > 1.0 || mUv.y < 0.0 || mUv.y > 1.0) return 0.0;
  return texture(u_selMask, mUv).a;
}

bool inSelWorld(vec2 wp) {
  return selMaskAlpha(wp) >= 0.004;
}

void main() {
  vec4 c = texture(u_pigment, v_uv);
  float water = texture(u_vel, v_uv).z;

  if (!inSelWorld(u_simOrigin + gl_FragCoord.xy) || water <= 0.015 || c.a <= 0.004) {
    outPigment = c;
    return;
  }

  vec2 uvL = vec2(max(u_uvClamp.x, v_uv.x - u_texel.x), v_uv.y);
  vec2 uvR = vec2(min(u_uvClamp.z, v_uv.x + u_texel.x), v_uv.y);
  vec2 uvT = vec2(v_uv.x, max(u_uvClamp.y, v_uv.y - u_texel.y));
  vec2 uvB = vec2(v_uv.x, min(u_uvClamp.w, v_uv.y + u_texel.y));

  vec4 pL = inSelWorld(u_simOrigin + uvL * 1024.0) ? texture(u_pigment, uvL) : c;
  vec4 pR = inSelWorld(u_simOrigin + uvR * 1024.0) ? texture(u_pigment, uvR) : c;
  vec4 pT = inSelWorld(u_simOrigin + uvT * 1024.0) ? texture(u_pigment, uvT) : c;
  vec4 pB = inSelWorld(u_simOrigin + uvB * 1024.0) ? texture(u_pigment, uvB) : c;

  float minA = min(c.a, min(min(pL.a, pR.a), min(pT.a, pB.a)));
  float validEdge = smoothstep(0.03, 0.16, minA);
  if (validEdge <= 0.001) {
    outPigment = c;
    return;
  }

  vec3 cStraight = c.rgb / max(0.004, c.a);
  vec3 avgStraight = (
    (pL.a > 0.04 ? pL.rgb / pL.a : cStraight) +
    (pR.a > 0.04 ? pR.rgb / pR.a : cStraight) +
    (pT.a > 0.04 ? pT.rgb / pT.a : cStraight) +
    (pB.a > 0.04 ? pB.rgb / pB.a : cStraight)
  ) * 0.25;

  // Chromatic pigment-preserving edge finish without greyscale luminance offset
  float lumC = dot(cStraight, vec3(0.299, 0.587, 0.114));
  float lumAvg = dot(avgStraight, vec3(0.299, 0.587, 0.114));
  float sharpAmt = (0.06 + 0.10 * u_edge + 0.12 * u_backrun) * validEdge;
  float dLum = clamp((lumC - lumAvg) * sharpAmt, -0.06, 0.06);
  vec3 sharpStraight = cStraight;
  if (dLum < 0.0) {
    sharpStraight = concentratePigmentCol(cStraight, (-dLum) * 2.2);
  } else if (dLum > 0.0) {
    sharpStraight = clamp(cStraight * (1.0 + dLum * 0.65), 0.0, 1.0);
  }
  outPigment = vec4(sharpStraight * c.a, c.a);
}
`;

const UNPREMULT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 outRgba;
void main() {
  vec4 p = texture(u_tex, v_uv);
  if (p.a <= 0.002) {
    outRgba = vec4(0.0);
  } else {
    outRgba = vec4(clamp(p.rgb / p.a, 0.0, 1.0), p.a);
  }
}
`;

const PROBE_BOTTOM_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_vel;
uniform sampler2D u_pigment;
uniform vec4 u_probeRect;
out vec4 outProbe;
void main() {
  float maxW = 0.0;
  float maxA = 0.0;
  for (int iy = 0; iy < 3; iy++) {
    float fy = (float(iy) + 0.5) / 3.0;
    float v = u_probeRect.y + fy * u_probeRect.w;
    for (int ix = 0; ix < 64; ix++) {
      float fx = (float(ix) + 0.5) / 64.0;
      float u = u_probeRect.x + fx * u_probeRect.z;
      float w = texture(u_vel, vec2(u, v)).z;
      float a = texture(u_pigment, vec2(u, v)).a;
      maxW = max(maxW, w);
      if (w > 0.03) maxA = max(maxA, a);
    }
  }
  outProbe = vec4(maxW, maxA, 0.0, 1.0);
}
`;

export class GpuWatercolorSolver {
  constructor(gpuRenderer, opts = {}) {
    this.gpuRenderer = gpuRenderer;
    this.gl = gpuRenderer.gl;
    this.ready = false;
    this._pipelinesWarmed = false;

    this.active = false;
    this.activeLayer = -1;
    this.activeProj = null;
    this.curWorkIdx = 0;

    this.batchActive = false;
    this.batchAbortedOutside = false;
    this.batchSelInfo = null;
    this.batchSurfState = null;
    this.batchWorkX = 0;
    this.batchWorkY = 0;
    this.batchBoxW = 0;
    this.batchBoxH = 0;
    this.batchApron = 8;
    this.batchTiles = [];

    this.isFloatVel = false;
    this.maxVel = 4.5;

    this.activeTiles = new Map();
    this.tilePool = [];
    this.touchedChunks = new Map();
    this._resourcesReady = false;
    this._pendingProgs = new Map();
    this._initPromise = null;

    this._pboSupported = !!(
      this.gl &&
      typeof WebGL2RenderingContext !== 'undefined' &&
      this.gl instanceof WebGL2RenderingContext &&
      typeof this.gl.fenceSync === 'function' &&
      typeof this.gl.getBufferSubData === 'function'
    );
    this._probePboRing = [];
    this._inFlightProbes = [];
    this._lastProbeResult = null;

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
        label: 'Air:rectMap',
        tier: 'core',
        uniforms: ['u_srcRect', 'u_dstRect', 'u_uvSubRect', 'u_tex']
      },
      {
        prop: 'progInject',
        locsProp: 'injectLocs',
        vs: QUAD_UNIT_VS,
        fs: INJECT_FS,
        label: 'Air:inject',
        tier: 'core',
        uniforms: [
          'u_pigment', 'u_vel', 'u_tip', 'u_simOrigin', 'u_from', 'u_to', 'u_dir', 'u_radius',
          'u_color', 'u_opacity', 'u_flow', 'u_wetness', 'u_streamFlow', 'u_bloom', 'u_edge',
          'u_granulation', 'u_time', 'u_segLen', 'u_maxVel', 'u_isFloat', 'u_alphaLock',
          'u_hasTip', 'u_isDab', 'u_rotCos', 'u_rotSin', 'u_tipPour', 'u_physicalMix',
          'u_surfaceMap', 'u_poreMap', 'u_hasSurface', 'u_useHeightmap', 'u_heightSource',
          'u_texel', 'u_uvClamp', 'u_surfaceInvScale', 'u_surfaceBiomeMix', 'u_surfaceAllowRotate', 'u_surfaceScaleSpread', 'u_surfacePatchMix',
          'u_surfaceSeed', 'u_surfaceDebrisOffMask',
          'u_surfSlip', 'u_surfResist', 'u_surfChannel', 'u_surfRelief', 'u_pressure',
          'u_selMask', 'u_hasSelMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progVort',
        locsProp: 'vortLocs',
        vs: QUAD_UNIT_VS,
        fs: VORTICITY_FS,
        label: 'Air:vort',
        tier: 'core',
        uniforms: ['u_vel', 'u_texel', 'u_uvClamp', 'u_maxVel', 'u_isFloat']
      },
      {
        prop: 'progConfDiv',
        locsProp: 'confDivLocs',
        vs: QUAD_UNIT_VS,
        fs: CONFINEMENT_AND_DIV_FS,
        label: 'Air:confDiv',
        tier: 'core',
        uniforms: ['u_vel', 'u_vort', 'u_texel', 'u_uvClamp', 'u_vortAmp', 'u_maxVel', 'u_isFloat']
      },
      {
        prop: 'progJacobi',
        locsProp: 'jacobiLocs',
        vs: QUAD_UNIT_VS,
        fs: JACOBI_FS,
        label: 'Air:jacobi',
        tier: 'core',
        uniforms: ['u_press', 'u_div', 'u_texel', 'u_uvClamp', 'u_maxVel', 'u_isFloat']
      },
      {
        prop: 'progFlowEdge',
        locsProp: 'flowEdgeLocs',
        vs: QUAD_UNIT_VS,
        fs: FLOW_AND_EDGE_FS,
        label: 'Air:flowEdge',
        tier: 'core',
        uniforms: [
          'u_pigment', 'u_vel', 'u_press', 'u_texel', 'u_uvClamp', 'u_simOrigin',
          'u_wetness', 'u_streamFlow', 'u_bloom', 'u_edge', 'u_granulation', 'u_backrun', 'u_gravityDrip', 'u_waterTension',
          'u_maxVel', 'u_dt', 'u_isFloat', 'u_alphaLock', 'u_physicalMix',
          'u_surfaceMap', 'u_poreMap', 'u_hasSurface', 'u_useHeightmap', 'u_heightSource',
          'u_surfaceInvScale', 'u_surfaceBiomeMix', 'u_surfaceAllowRotate', 'u_surfaceScaleSpread', 'u_surfacePatchMix',
          'u_surfaceSeed', 'u_surfaceDebrisOffMask',
          'u_surfSlip', 'u_surfResist', 'u_surfChannel', 'u_surfRelief', 'u_surfAbsorb',
          'u_selMask', 'u_hasSelMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progDrySharpen',
        locsProp: 'drySharpenLocs',
        vs: QUAD_UNIT_VS,
        fs: DRY_SHARPEN_FS,
        label: 'Air:drySharpen',
        tier: 'core',
        uniforms: [
          'u_pigment', 'u_vel', 'u_simOrigin', 'u_texel', 'u_uvClamp', 'u_edge', 'u_wetness', 'u_backrun',
          'u_selMask', 'u_hasSelMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progUnpremult',
        locsProp: 'unpremultLocs',
        vs: QUAD_UNIT_VS,
        fs: UNPREMULT_FS,
        label: 'Air:unpremult',
        tier: 'core',
        uniforms: ['u_tex']
      },
      {
        prop: 'progProbeBottom',
        locsProp: 'probeBottomLocs',
        vs: QUAD_UNIT_VS,
        fs: PROBE_BOTTOM_FS,
        label: 'Air:probeBottom',
        tier: 'core',
        uniforms: ['u_vel', 'u_pigment', 'u_probeRect']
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
    let testVel = useFloat ? this._makeTexFBO(WORK_SIZE, WORK_SIZE, true, true) : null;
    if (!testVel) {
      useFloat = false;
      testVel = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false, true);
    }
    this.isFloatVel = useFloat;

    this.workVelA = testVel;
    this.workVelB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workVelTmp = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workPigA = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workPigB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workCommit = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false, false);
    this.workDiv = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workPressA = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workPressB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workCurl = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.probe1x1 = this._makeTexFBO(1, 1, false, false);
    this._probeBuf = new Uint8Array(4);
    this.chunkBlitFbo = gl.createFramebuffer();

    if (!this.workVelA || !this.workVelB || !this.workVelTmp || !this.workPigA || !this.workPigB ||
        !this.workCommit || !this.workDiv || !this.workPressA || !this.workPressB || !this.workCurl ||
        !this.probe1x1 || !this.chunkBlitFbo) {
      this.dispose();
      return false;
    }

    this.mrtWorkA = this._makeMrtFbo(this.workPigA.tex, this.workVelA.tex);
    this.mrtWorkB = this._makeMrtFbo(this.workPigB.tex, this.workVelB.tex);
    this.mrtTmpDiv = this._makeMrtFbo(this.workVelTmp.tex, this.workDiv.tex);

    if (!this.mrtWorkA || !this.mrtWorkB || !this.mrtTmpDiv) {
      this.dispose();
      return false;
    }

    this.tipRes = 64;
    this.hasTip = false;
    this.tipTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, this.tipRes, this.tipRes, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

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
    if (this._initPromise) return this._initPromise;
    this._initPromise = (async () => {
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
    })();
    try {
      return await this._initPromise;
    } finally {
      this._initPromise = null;
    }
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

  _preparePrewarmState(tipRgbaBytes, res, tipVersion) {
    if (!this._commitCanvas) {
      this._commitCanvas = document.createElement('canvas');
      this._commitCanvas.width = TILE_SIZE;
      this._commitCanvas.height = TILE_SIZE;
      this._commitCtx = this._commitCanvas.getContext('2d');
      this._commitImageData = this._commitCtx.createImageData(TILE_SIZE, TILE_SIZE);
      this._readBuf = new Uint8Array(TILE_SIZE * TILE_SIZE * 4);
    }
    if (tipRgbaBytes) {
      this.uploadTipMaps(tipRgbaBytes, res, tipVersion);
    }
  }

  _runPrewarmClear(gl) {
    const zeroVel = this.isFloatVel ? 0.0 : (127.0 / 255.0);
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, 4, 4);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

    gl.clearColor(0, 0, 0, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPigA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPressA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.clearColor(zeroVel, zeroVel, 0, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workVelA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  _runPrewarmStep(gl, stepIdx) {
    const texel = 1.0 / WORK_SIZE;
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, 4, 4);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

    if (stepIdx === 0) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPigB.fbo);
      gl.useProgram(this.progRectMap);
      gl.uniform4f(this.rectLocs.u_srcRect, 0, 0, TILE_SIZE, TILE_SIZE);
      gl.uniform4f(this.rectLocs.u_dstRect, 0, 0, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPigA.tex);
      gl.uniform1i(this.rectLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 1) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.mrtWorkB);
      gl.useProgram(this.progInject);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPigA.tex);
      gl.uniform1i(this.injectLocs.u_pigment, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workVelA.tex);
      gl.uniform1i(this.injectLocs.u_vel, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.injectLocs.u_tip, 2);
      gl.uniform2f(this.injectLocs.u_simOrigin, 0, 0);
      gl.uniform2f(this.injectLocs.u_from, 1, 1);
      gl.uniform2f(this.injectLocs.u_to, 2, 2);
      gl.uniform2f(this.injectLocs.u_dir, 1, 0);
      gl.uniform1f(this.injectLocs.u_radius, 12.0);
      gl.uniform3f(this.injectLocs.u_color, 0, 0, 0);
      gl.uniform1f(this.injectLocs.u_opacity, 0.5);
      gl.uniform1f(this.injectLocs.u_flow, 0.5);
      gl.uniform1f(this.injectLocs.u_wetness, 0.5);
      gl.uniform1f(this.injectLocs.u_streamFlow, 0.5);
      gl.uniform1f(this.injectLocs.u_bloom, 0.3);
      gl.uniform1f(this.injectLocs.u_edge, 0.3);
      gl.uniform1f(this.injectLocs.u_granulation, 0.2);
      gl.uniform1f(this.injectLocs.u_time, 0.0);
      gl.uniform1f(this.injectLocs.u_segLen, 1.0);
      gl.uniform1f(this.injectLocs.u_maxVel, this.maxVel);
      gl.uniform1i(this.injectLocs.u_isFloat, this.isFloatVel ? 1 : 0);
      gl.uniform1i(this.injectLocs.u_alphaLock, 0);
      gl.uniform1i(this.injectLocs.u_hasTip, this.hasTip ? 1 : 0);
      gl.uniform1i(this.injectLocs.u_isDab, 0);
      gl.uniform1f(this.injectLocs.u_rotCos, 1.0);
      gl.uniform1f(this.injectLocs.u_rotSin, 0.0);
      gl.uniform1f(this.injectLocs.u_tipPour, 0.5);
      gl.uniform1i(this.injectLocs.u_physicalMix, 0);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, getDummySurfaceArrayTex(gl));
      gl.uniform1i(this.injectLocs.u_surfaceMap, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, getDummySurfaceArrayTex(gl));
      gl.uniform1i(this.injectLocs.u_poreMap, 4);
      gl.uniform1i(this.injectLocs.u_hasSurface, 0);
      gl.uniform1i(this.injectLocs.u_useHeightmap, 0);
      gl.uniform1i(this.injectLocs.u_heightSource, 0);
      gl.uniform2f(this.injectLocs.u_texel, texel, texel);
      gl.uniform4f(this.injectLocs.u_uvClamp, 0.001, 0.001, 0.999, 0.999);
      gl.uniform1f(this.injectLocs.u_surfaceInvScale, 1.0 / 320.0);
      gl.uniform1f(this.injectLocs.u_surfaceBiomeMix, 0.0);
      gl.uniform1f(this.injectLocs.u_surfaceAllowRotate, 1.0);
      gl.uniform1f(this.injectLocs.u_surfaceScaleSpread, 1.0);
      gl.uniform1f(this.injectLocs.u_surfacePatchMix, 0.0);
      gl.uniform1f(this.injectLocs.u_surfaceSeed, 1337.0);
      gl.uniform1f(this.injectLocs.u_surfaceDebrisOffMask, 0.0);
      gl.uniform1f(this.injectLocs.u_surfSlip, 0.5);
      gl.uniform1f(this.injectLocs.u_surfResist, 0.0);
      gl.uniform1f(this.injectLocs.u_surfChannel, 0.0);
      gl.uniform1f(this.injectLocs.u_surfRelief, 0.0);
      gl.uniform1f(this.injectLocs.u_pressure, 1.0);
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.injectLocs.u_selMask, 5);
      gl.uniform1i(this.injectLocs.u_hasSelMask, 0);
      gl.uniform4f(this.injectLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 2) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workCurl.fbo);
      gl.useProgram(this.progVort);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workVelB.tex);
      gl.uniform1i(this.vortLocs.u_vel, 0);
      gl.uniform2f(this.vortLocs.u_texel, texel, texel);
      gl.uniform4f(this.vortLocs.u_uvClamp, 0.001, 0.001, 0.999, 0.999);
      gl.uniform1f(this.vortLocs.u_maxVel, this.maxVel);
      gl.uniform1i(this.vortLocs.u_isFloat, this.isFloatVel ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 3) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.mrtTmpDiv);
      gl.useProgram(this.progConfDiv);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workVelB.tex);
      gl.uniform1i(this.confDivLocs.u_vel, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workCurl.tex);
      gl.uniform1i(this.confDivLocs.u_vort, 1);
      gl.uniform2f(this.confDivLocs.u_texel, texel, texel);
      gl.uniform4f(this.confDivLocs.u_uvClamp, 0.001, 0.001, 0.999, 0.999);
      gl.uniform1f(this.confDivLocs.u_vortAmp, 0.3);
      gl.uniform1f(this.confDivLocs.u_maxVel, this.maxVel);
      gl.uniform1i(this.confDivLocs.u_isFloat, this.isFloatVel ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 4) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPressB.fbo);
      gl.useProgram(this.progJacobi);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPressA.tex);
      gl.uniform1i(this.jacobiLocs.u_press, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workDiv.tex);
      gl.uniform1i(this.jacobiLocs.u_div, 1);
      gl.uniform2f(this.jacobiLocs.u_texel, texel, texel);
      gl.uniform4f(this.jacobiLocs.u_uvClamp, 0.001, 0.001, 0.999, 0.999);
      gl.uniform1f(this.jacobiLocs.u_maxVel, this.maxVel);
      gl.uniform1i(this.jacobiLocs.u_isFloat, this.isFloatVel ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 5) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.mrtWorkA);
      gl.useProgram(this.progFlowEdge);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPigB.tex);
      gl.uniform1i(this.flowEdgeLocs.u_pigment, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workVelTmp.tex);
      gl.uniform1i(this.flowEdgeLocs.u_vel, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.workPressB.tex);
      gl.uniform1i(this.flowEdgeLocs.u_press, 2);
      gl.uniform2f(this.flowEdgeLocs.u_texel, texel, texel);
      gl.uniform4f(this.flowEdgeLocs.u_uvClamp, 0.001, 0.001, 0.999, 0.999);
      gl.uniform2f(this.flowEdgeLocs.u_simOrigin, 0, 0);
      gl.uniform1f(this.flowEdgeLocs.u_wetness, 0.5);
      gl.uniform1f(this.flowEdgeLocs.u_streamFlow, 0.5);
      gl.uniform1f(this.flowEdgeLocs.u_bloom, 0.3);
      gl.uniform1f(this.flowEdgeLocs.u_edge, 0.3);
      gl.uniform1f(this.flowEdgeLocs.u_granulation, 0.2);
      gl.uniform1f(this.flowEdgeLocs.u_backrun, 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_gravityDrip, 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_waterTension, 0.55);
      gl.uniform1f(this.flowEdgeLocs.u_maxVel, this.maxVel);
      gl.uniform1f(this.flowEdgeLocs.u_dt, 1.0);
      gl.uniform1i(this.flowEdgeLocs.u_isFloat, this.isFloatVel ? 1 : 0);
      gl.uniform1i(this.flowEdgeLocs.u_alphaLock, 0);
      gl.uniform1i(this.flowEdgeLocs.u_physicalMix, 0);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, getDummySurfaceArrayTex(gl));
      gl.uniform1i(this.flowEdgeLocs.u_surfaceMap, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, getDummySurfaceArrayTex(gl));
      gl.uniform1i(this.flowEdgeLocs.u_poreMap, 4);
      gl.uniform1i(this.flowEdgeLocs.u_hasSurface, 0);
      gl.uniform1i(this.flowEdgeLocs.u_useHeightmap, 0);
      gl.uniform1i(this.flowEdgeLocs.u_heightSource, 0);
      gl.uniform1f(this.flowEdgeLocs.u_surfaceInvScale, 1.0 / 320.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfaceBiomeMix, 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfaceAllowRotate, 1.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfaceScaleSpread, 1.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfacePatchMix, 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfaceSeed, 1337.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfaceDebrisOffMask, 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfSlip, 0.5);
      gl.uniform1f(this.flowEdgeLocs.u_surfResist, 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfChannel, 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfRelief, 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_surfAbsorb, 0.5);
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.flowEdgeLocs.u_selMask, 5);
      gl.uniform1i(this.flowEdgeLocs.u_hasSelMask, 0);
      gl.uniform4f(this.flowEdgeLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 6) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPigB.fbo);
      gl.useProgram(this.progDrySharpen);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPigA.tex);
      gl.uniform1i(this.drySharpenLocs.u_pigment, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workVelA.tex);
      gl.uniform1i(this.drySharpenLocs.u_vel, 1);
      gl.uniform2f(this.drySharpenLocs.u_simOrigin, 0, 0);
      gl.uniform2f(this.drySharpenLocs.u_texel, texel, texel);
      gl.uniform4f(this.drySharpenLocs.u_uvClamp, 0.001, 0.001, 0.999, 0.999);
      gl.uniform1f(this.drySharpenLocs.u_edge, 0.3);
      gl.uniform1f(this.drySharpenLocs.u_wetness, 0.5);
      gl.uniform1f(this.drySharpenLocs.u_backrun, 0.0);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.drySharpenLocs.u_selMask, 2);
      gl.uniform1i(this.drySharpenLocs.u_hasSelMask, 0);
      gl.uniform4f(this.drySharpenLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 7) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPigA.fbo);
      gl.useProgram(this.progUnpremult);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPigB.tex);
      gl.uniform1i(this.unpremultLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 8 && this.probe1x1 && this.progProbeBottom) {
      gl.disable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, 1, 1);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.probe1x1.fbo);
      gl.useProgram(this.progProbeBottom);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workVelA.tex);
      gl.uniform1i(this.probeBottomLocs.u_vel, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workPigA.tex);
      gl.uniform1i(this.probeBottomLocs.u_pigment, 1);
      gl.uniform4f(this.probeBottomLocs.u_probeRect, 0, 0, 0.01, 0.01);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
  }

  prewarmPipelines(engine = null, tipRgbaBytes = null, res = 64, tipVersion = null) {
    const gl = this.gl;
    if (!this.ready && !this.ensureReadySync()) return;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao) return;

    this._preparePrewarmState(tipRgbaBytes, res, tipVersion);
    if (this._pipelinesWarmed) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.activeTexture(gl.TEXTURE0);
      return;
    }

    this._runPrewarmClear(gl);
    for (let s = 0; s < 9; s++) {
      this._runPrewarmStep(gl, s);
    }
    this._restoreDefaultGlState();
    this._pipelinesWarmed = true;
  }

  async prewarmPipelinesAsync(engine = null, tipRgbaBytes = null, res = 64, tipVersion = null, opts = {}) {
    const gl = this.gl;
    if (!this.ready && !(await this.ensureReadyAsync(opts))) return false;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao || opts.shouldAbort?.()) return false;

    this._preparePrewarmState(tipRgbaBytes, res, tipVersion);
    if (this._pipelinesWarmed) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.activeTexture(gl.TEXTURE0);
      return true;
    }

    const yieldMs = opts.yieldMs !== undefined ? opts.yieldMs : 10;
    const preferRaf = !!opts.preferRaf;
    this._runPrewarmClear(gl);
    this._restoreDefaultGlState();

    for (let s = 0; s < 9; s++) {
      await yieldBrowserSlice(yieldMs, preferRaf);
      if (!this.ready || gl.isContextLost() || opts.shouldAbort?.()) return false;
      this._runPrewarmStep(gl, s);
      this._restoreDefaultGlState();
      opts.onPipelineProgress?.(s + 1, 9);
    }
    this._pipelinesWarmed = true;
    return true;
  }

  _allocTileGpu() {
    const pig = this._makeTexFBO(TILE_SIZE, TILE_SIZE, this.isFloatVel, true);
    const vel = this._makeTexFBO(TILE_SIZE, TILE_SIZE, this.isFloatVel, true);
    if (!pig || !vel) {
      const gl = this.gl;
      if (pig) { gl.deleteFramebuffer(pig.fbo); gl.deleteTexture(pig.tex); }
      if (vel) { gl.deleteFramebuffer(vel.fbo); gl.deleteTexture(vel.tex); }
      return null;
    }
    return { pig, vel, tx: 0, ty: 0, wx: 0, wy: 0, dirty: false, minX: TILE_SIZE, minY: TILE_SIZE, maxX: 0, maxY: 0 };
  }

  _destroyTileGpu(t) {
    if (!t || !this.gl) return;
    const gl = this.gl;
    for (const o of [t.pig, t.vel]) {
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

  _srcPig() { return this.curWorkIdx === 0 ? this.workPigA : this.workPigB; }
  _dstPig() { return this.curWorkIdx === 0 ? this.workPigB : this.workPigA; }
  _srcVel() { return this.curWorkIdx === 0 ? this.workVelA : this.workVelB; }
  _dstVel() { return this.curWorkIdx === 0 ? this.workVelB : this.workVelA; }
  _dstMrt() { return this.curWorkIdx === 0 ? this.mrtWorkB : this.mrtWorkA; }
  _swapWork() { this.curWorkIdx = 1 - this.curWorkIdx; }

  uploadTipMaps(tipRgbaBytes, res = 64, tipVersion = null) {
    if (!this.ready || !this.tipTex) return;
    if (!tipRgbaBytes || res <= 0) {
      this.hasTip = false;
      this._uploadedTipVersion = tipVersion;
      return;
    }
    if (tipVersion !== null && this._uploadedTipVersion === tipVersion && this.hasTip) {
      return;
    }
    this._uploadedTipVersion = tipVersion;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    if (res !== this.tipRes) {
      this.tipRes = res;
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, res, res, 0, gl.RGBA, gl.UNSIGNED_BYTE, tipRgbaBytes);
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, res, res, gl.RGBA, gl.UNSIGNED_BYTE, tipRgbaBytes);
    }
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    this.hasTip = true;
  }

  _ensureBackedUp(engine, chunk, cx, cy, wasEmptyOverride = undefined, rectPx = null, markDirty = true) {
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

    // Each stroke starts on cleanly baked dry chunks (zero lingering water/velocity)
    const clearZ = this.isFloatVel ? 0.0 : (127.0 / 255.0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.vel.fbo);
    gl.clearColor(clearZ, clearZ, 0.0, 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    // Seed tile.pig directly from chunk GPU textures (zero readback)
    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.pig.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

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

    this.activeTiles.set(key, tile);
    return tile;
  }

  _assembleWorkBox(engine, workX, workY, boxW, boxH) {
    const gl = this.gl;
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

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPigA.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const clearZ = this.isFloatVel ? 0.0 : (127.0 / 255.0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workVelA.fbo);
    gl.clearColor(clearZ, clearZ, 0.0, 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      gl.uniform4f(this.rectLocs.u_srcRect, t.wx, t.wy, TILE_SIZE, TILE_SIZE);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPigA.fbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, t.pig.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workVelA.fbo);
      gl.bindTexture(gl.TEXTURE_2D, t.vel.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    return tiles;
  }

  _storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH, apron) {
    const gl = this.gl;
    const pigTex = this._srcPig().tex;
    const velTex = this._srcVel().tex;

    const innerX = workX + apron;
    const innerY = workY + apron;
    const innerW = Math.max(1, boxW - apron * 2);
    const innerH = Math.max(1, boxH - apron * 2);

    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);

    // 1. Write updated workPig & workVel back into active sparse tiles inside interior box
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_srcRect, workX, workY, WORK_SIZE, WORK_SIZE);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.uniform1i(this.rectLocs.u_tex, 0);

    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      const ox = Math.max(innerX, t.wx);
      const oy = Math.max(innerY, t.wy);
      const ox2 = Math.min(innerX + innerW, t.wx + TILE_SIZE);
      const oy2 = Math.min(innerY + innerH, t.wy + TILE_SIZE);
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

      gl.bindFramebuffer(gl.FRAMEBUFFER, t.pig.fbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, pigTex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, t.vel.fbo);
      gl.bindTexture(gl.TEXTURE_2D, velTex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    // 2. Blit workPig straight into chunk.gpuTextures[layer] on GPU (0 readback, 0 overlay seams)
    const layer = engine.activeLayer;
    const sCX = engine.isStatic ? 0 : Math.floor(innerX / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor((innerX + innerW - 1) / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor(innerY / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor((innerY + innerH - 1) / engine.chunkSize);

    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_srcRect, innerX, innerY, innerW, innerH);
    gl.uniform4f(
      this.rectLocs.u_uvSubRect,
      apron / WORK_SIZE,
      apron / WORK_SIZE,
      innerW / WORK_SIZE,
      innerH / WORK_SIZE
    );
    gl.uniform1i(this.rectLocs.u_tex, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, pigTex);

    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const chunk = engine._getChunk(cx, cy);
        if (!chunk) continue;

        const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
        const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
        const ox = Math.max(innerX, lx);
        const oy = Math.max(innerY, ly);
        const ox2 = Math.min(innerX + innerW, lx + chunk.width);
        const oy2 = Math.min(innerY + innerH, ly + chunk.height);
        const ow = ox2 - ox;
        const oh = oy2 - oy;
        if (ow <= 0 || oh <= 0) continue;
        if (hasActivePaintMask(engine) && !doesBoxIntersectSelection(engine, ox, oy, ox2, oy2)) continue;

        if (!chunk.gpuTextures) chunk.gpuTextures = new Array(engine.layerSettings.length).fill(null);
        if (!chunk.gpuDirty) chunk.gpuDirty = new Array(engine.layerSettings.length).fill(true);
        if (!chunk.gpuTextures[layer] || chunk.gpuDirty[layer]) {
          chunk.gpuTextures[layer] = this.gpuRenderer._createOrUpdateTexture(
            chunk.gpuTextures[layer],
            chunk.canvases[layer],
            true
          );
          chunk.gpuDirty[layer] = false;
        }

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
        this._ensureBackedUp(engine, chunk, cx, cy, wasEmpty, { x: sx, y: sy, w: sw, h: sh }, false);
        if (!this.touchedChunks.has(id)) {
          this.touchedChunks.set(id, { cx, cy, chunk, wasEmpty });
        }
        if (chunk.isEmpty) chunk.isEmpty[layer] = false;

        // Re-bind pigTex on TEXTURE0 because _createOrUpdateTexture binds chunk.gpuTextures[layer]
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, pigTex);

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

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  _resolveSurfaceState(engine) {
    const surfMgr = engine.surfaceManager;
    const surfU = surfMgr ? surfMgr.getShaderUniforms() : null;
    const surfTex = (surfU && surfU.active) ? surfMgr.ensureGpuTextures(this.gl) : null;
    const hasSurf = !!(surfTex && surfTex.mapTex);
    const dummyArr = getDummySurfaceArrayTex(this.gl);
    return {
      surfU,
      hasSurf,
      mapTex: hasSurf ? surfTex.mapTex : dummyArr,
      poreTex: (hasSurf && surfTex.poreTex) ? surfTex.poreTex : dummyArr
    };
  }

  _bindSurfaceAndSelection(locs, surfState, params, selInfo, includeAbsorb = false) {
    const gl = this.gl;
    const { surfU, hasSurf, mapTex, poreTex } = surfState;
    const hasSelMask = (selInfo && selInfo.mode === 'mask' && selInfo.tex) ? 1 : 0;
    const selTex = hasSelMask ? selInfo.tex : this.tipTex;
    const selRect = (selInfo && selInfo.rect) ? selInfo.rect : [0, 0, 1, 1];

    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, mapTex);
    gl.uniform1i(locs.u_surfaceMap, 3);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, poreTex);
    gl.uniform1i(locs.u_poreMap, 4);
    gl.uniform1i(locs.u_hasSurface, hasSurf ? 1 : 0);
    gl.uniform1i(locs.u_useHeightmap, params.useHeightmap ? 1 : 0);
    gl.uniform1i(locs.u_heightSource, params.heightSource === 2 ? 2 : (params.heightSource === 1 ? 1 : 0));
    gl.uniform1f(locs.u_surfaceInvScale, surfU ? surfU.invScale : 1.0 / 320.0);
    gl.uniform1f(locs.u_surfaceBiomeMix, surfU ? surfU.biomeMix : 0.88);
    gl.uniform1f(locs.u_surfaceAllowRotate, surfU ? surfU.allowRotate : 1.0);
    gl.uniform1f(locs.u_surfaceScaleSpread, surfU ? surfU.scaleSpread : 1.0);
    gl.uniform1f(locs.u_surfacePatchMix, surfU ? (surfU.patchMix ?? 0.58) : 0.58);
    gl.uniform1f(locs.u_surfaceSeed, surfU ? (surfU.seed ?? 1337) : 1337);
    gl.uniform1f(locs.u_surfaceDebrisOffMask, surfU ? (surfU.debrisOffMask ?? 0.0) : 0.0);
    gl.uniform1f(locs.u_surfSlip, surfU ? surfU.slip : 0.5);
    gl.uniform1f(locs.u_surfResist, surfU ? surfU.resist : 0.0);
    gl.uniform1f(locs.u_surfChannel, surfU ? surfU.channel : 0.0);
    gl.uniform1f(locs.u_surfRelief, surfU ? surfU.relief : 0.0);
    if (includeAbsorb) {
      gl.uniform1f(locs.u_surfAbsorb, surfU ? surfU.absorb : 0.5);
    }

    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D, selTex);
    gl.uniform1i(locs.u_selMask, 5);
    gl.uniform1i(locs.u_hasSelMask, hasSelMask);
    gl.uniform4f(locs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);
  }

  beginStroke(engine, _startPoint, _wetnessNorm) {
    if (!this.ready || !this.gl || this.gl.isContextLost()) return false;
    this._releaseAllTiles();
    this.touchedChunks.clear();

    this.activeProj = engine.currentProjectId || 'default';
    this.activeLayer = engine.activeLayer;
    this.batchActive = false;
    this.batchAbortedOutside = false;
    this.batchSelInfo = null;
    this.batchSurfState = null;
    this.batchTiles = [];
    this.curWorkIdx = 0;
    this.active = true;
    this.gpuRenderer.airOverlay = null;
    return true;
  }

  beginStepBatch(engine, minX, minY, maxX, maxY) {
    if (!this.ready || !this.active || !this.gl || this.gl.isContextLost()) return;
    const apron = 8;
    const rawMinX = Math.floor(minX) - apron;
    const rawMinY = Math.floor(minY) - apron;
    const rawMaxX = Math.ceil(maxX) + apron;
    const rawMaxY = Math.ceil(maxY) + apron;
    const spanX = rawMaxX - rawMinX;
    const spanY = rawMaxY - rawMinY;
    const boxW = Math.min(WORK_SIZE, Math.max(16, spanX));
    const boxH = Math.min(WORK_SIZE, Math.max(16, spanY));
    const workX = spanX > WORK_SIZE ? Math.floor((rawMinX + rawMaxX - boxW) * 0.5) : rawMinX;
    const workY = spanY > WORK_SIZE ? Math.floor((rawMinY + rawMaxY - boxH) * 0.5) : rawMinY;

    const selInfo = this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE);
    this.batchSelInfo = selInfo;
    if (selInfo.mode === 'allOutside') {
      this.batchAbortedOutside = true;
      this.batchActive = false;
      this.batchSurfState = null;
      this.batchTiles = [];
      return;
    }
    this.batchAbortedOutside = false;

    this.batchWorkX = workX;
    this.batchWorkY = workY;
    this.batchBoxW = boxW;
    this.batchBoxH = boxH;
    this.batchApron = apron;
    this.batchTiles = this._assembleWorkBox(engine, workX, workY, boxW, boxH);
    this.batchActive = this.batchTiles.length > 0;
    this.batchSurfState = this.batchActive ? this._resolveSurfaceState(engine) : null;
  }

  injectSegment(engine, from, to, radius, colorRgb, opacity, flow, params, timeSec, tipInfo = null) {
    if (!this.ready || !this.active || !this.gl || this.gl.isContextLost()) return;
    if (this.batchAbortedOutside) return;

    const tipPour = tipInfo ? tipInfo.tipPour : (params.tipPour ?? 1.0);
    const pad = Math.ceil(radius * (1.10 + params.bloom * 0.35 + tipPour * 0.22)) + 16;

    let standalone = false;
    let workX = this.batchWorkX;
    let workY = this.batchWorkY;
    let boxW = this.batchBoxW;
    let boxH = this.batchBoxH;
    let apron = this.batchApron;
    let tiles = this.batchTiles;
    let selInfo = this.batchSelInfo;
    let surfState = this.batchSurfState;

    if (!this.batchActive) {
      standalone = true;
      apron = 6;
      const rawMinX = Math.floor(Math.min(from.x, to.x) - pad) - apron;
      const rawMinY = Math.floor(Math.min(from.y, to.y) - pad) - apron;
      const rawMaxX = Math.ceil(Math.max(from.x, to.x) + pad) + apron;
      const rawMaxY = Math.ceil(Math.max(from.y, to.y) + pad) + apron;
      const spanX = rawMaxX - rawMinX;
      const spanY = rawMaxY - rawMinY;
      boxW = Math.min(WORK_SIZE, Math.max(16, spanX));
      boxH = Math.min(WORK_SIZE, Math.max(16, spanY));
      workX = spanX > WORK_SIZE ? Math.floor((rawMinX + rawMaxX - boxW) * 0.5) : rawMinX;
      workY = spanY > WORK_SIZE ? Math.floor((rawMinY + rawMaxY - boxH) * 0.5) : rawMinY;
      selInfo = this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE);
      if (selInfo.mode === 'allOutside') return;
      tiles = this._assembleWorkBox(engine, workX, workY, boxW, boxH);
      if (tiles.length === 0) return;
      surfState = this._resolveSurfaceState(engine);
    }

    const gl = this.gl;
    const segLen = Math.hypot(to.x - from.x, to.y - from.y);
    const dirX = segLen > 0.0001 ? (to.x - from.x) / segLen : 1.0;
    const dirY = segLen > 0.0001 ? (to.y - from.y) / segLen : 0.0;
    const layerSet = engine.layerSettings ? engine.layerSettings[engine.activeLayer] : null;
    const alphaLock = (layerSet && layerSet.alphaLock) ? 1 : 0;

    const hasTip = (this.hasTip && tipInfo && tipInfo.hasTip) ? 1 : 0;
    const cosR = tipInfo ? tipInfo.cosR : 1.0;
    const sinR = tipInfo ? tipInfo.sinR : 0.0;
    const isDab = tipInfo && tipInfo.isDab ? 1 : 0;

    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, boxW, boxH);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstMrt());
    gl.useProgram(this.progInject);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._srcPig().tex);
    gl.uniform1i(this.injectLocs.u_pigment, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._srcVel().tex);
    gl.uniform1i(this.injectLocs.u_vel, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.uniform1i(this.injectLocs.u_tip, 2);

    gl.uniform2f(this.injectLocs.u_simOrigin, workX, workY);
    gl.uniform2f(this.injectLocs.u_from, from.x, from.y);
    gl.uniform2f(this.injectLocs.u_to, to.x, to.y);
    gl.uniform2f(this.injectLocs.u_dir, dirX, dirY);
    gl.uniform1f(this.injectLocs.u_radius, radius);
    gl.uniform3f(this.injectLocs.u_color, colorRgb.r / 255.0, colorRgb.g / 255.0, colorRgb.b / 255.0);
    gl.uniform1f(this.injectLocs.u_opacity, opacity);
    gl.uniform1f(this.injectLocs.u_flow, flow);
    gl.uniform1f(this.injectLocs.u_wetness, params.wetness);
    gl.uniform1f(this.injectLocs.u_streamFlow, params.streamFlow);
    gl.uniform1f(this.injectLocs.u_bloom, params.bloom);
    gl.uniform1f(this.injectLocs.u_edge, params.edge);
    gl.uniform1f(this.injectLocs.u_granulation, params.granulation);
    gl.uniform1f(this.injectLocs.u_time, timeSec);
    gl.uniform1f(this.injectLocs.u_segLen, segLen);
    gl.uniform1f(this.injectLocs.u_maxVel, this.maxVel);
    gl.uniform1i(this.injectLocs.u_isFloat, this.isFloatVel ? 1 : 0);
    gl.uniform1i(this.injectLocs.u_alphaLock, alphaLock);
    gl.uniform1i(this.injectLocs.u_hasTip, hasTip);
    gl.uniform1i(this.injectLocs.u_isDab, isDab);
    gl.uniform1f(this.injectLocs.u_rotCos, cosR);
    gl.uniform1f(this.injectLocs.u_rotSin, sinR);
    gl.uniform1f(this.injectLocs.u_tipPour, tipPour);
    gl.uniform1i(this.injectLocs.u_physicalMix, (engine.physicalColorMix !== false) ? 1 : 0);

    const texel = 1.0 / WORK_SIZE;
    const minU = 0.5 * texel;
    const minV = 0.5 * texel;
    const maxU = Math.max(minU, (boxW - 0.5) * texel);
    const maxV = Math.max(minV, (boxH - 0.5) * texel);
    gl.uniform2f(this.injectLocs.u_texel, texel, texel);
    gl.uniform4f(this.injectLocs.u_uvClamp, minU, minV, maxU, maxV);
    gl.uniform1f(this.injectLocs.u_pressure, (tipInfo && tipInfo.pressure !== undefined) ? tipInfo.pressure : (params.pressure ?? 1.0));
    this._bindSurfaceAndSelection(this.injectLocs, surfState || this._resolveSurfaceState(engine), params, selInfo, false);

    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.activeTexture(gl.TEXTURE0);
    this._swapWork();

    if (standalone) {
      this._storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH, apron);
      this.gpuRenderer.requestRender();
    }
  }

  _ensureProbePboRing() {
    const gl = this.gl;
    if (!gl || !this._pboSupported || gl.isContextLost() || this._probePboRing.length > 0) return;
    for (let i = 0; i < 2; i++) {
      const pbo = gl.createBuffer();
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, 4, gl.STREAM_READ);
      this._probePboRing.push({ pbo, inUse: false, _needsRecreate: false });
    }
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  }

  _drainProbePBOs() {
    const gl = this.gl;
    if (!gl || gl.isContextLost() || this._inFlightProbes.length === 0) return;
    let boundPbo = false;
    while (this._inFlightProbes.length > 0) {
      const head = this._inFlightProbes[0];
      const status = gl.clientWaitSync(head.sync, 0, 0);
      if (status === gl.TIMEOUT_EXPIRED) break;
      this._inFlightProbes.shift();
      gl.deleteSync(head.sync);
      if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, head.slot.pbo);
        boundPbo = true;
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this._probeBuf, 0, 4);
        this._lastProbeResult = {
          bottomHit: this._probeBuf[0] > 10 && this._probeBuf[1] > 4,
          maxWater: this._probeBuf[0] / 255.0,
          bottomY: head.bottomY
        };
      } else {
        head.slot._needsRecreate = true;
      }
      head.slot.inUse = false;
    }
    if (boundPbo) {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }
  }

  consumeCompletedProbe() {
    if (this._inFlightProbes.length > 0) {
      this._drainProbePBOs();
    }
    const res = this._lastProbeResult;
    this._lastProbeResult = null;
    return res;
  }

  _discardProbeReads() {
    const gl = this.gl;
    if (gl && !gl.isContextLost()) {
      for (let i = 0; i < this._inFlightProbes.length; i++) {
        try { gl.deleteSync(this._inFlightProbes[i].sync); } catch (_) {}
      }
    }
    for (let i = 0; i < this._probePboRing.length; i++) {
      if (this._probePboRing[i].inUse) {
        this._probePboRing[i]._needsRecreate = true;
      }
      this._probePboRing[i].inUse = false;
    }
    this._inFlightProbes.length = 0;
    this._lastProbeResult = null;
  }

  solveAndFlowStep(engine, minX, minY, maxX, maxY, params, dt = 1.0, opts = null) {
    if (!this.ready || !this.active || !this.gl || this.gl.isContextLost()) return null;
    if (this.batchAbortedOutside) {
      this.batchAbortedOutside = false;
      this.batchActive = false;
      this.batchTiles = [];
      this.batchSelInfo = null;
      this.batchSurfState = null;
      return null;
    }

    let workX = this.batchWorkX;
    let workY = this.batchWorkY;
    let boxW = this.batchBoxW;
    let boxH = this.batchBoxH;
    let apron = this.batchApron;
    let tiles = this.batchTiles;
    let selInfo = this.batchSelInfo;
    let surfState = this.batchSurfState;

    if (!this.batchActive) {
      apron = 8;
      const rawMinX = Math.floor(minX) - apron;
      const rawMinY = Math.floor(minY) - apron;
      const rawMaxX = Math.ceil(maxX) + apron;
      const rawMaxY = Math.ceil(maxY) + apron;
      const spanX = rawMaxX - rawMinX;
      const spanY = rawMaxY - rawMinY;
      boxW = Math.min(WORK_SIZE, Math.max(16, spanX));
      boxH = Math.min(WORK_SIZE, Math.max(16, spanY));
      workX = spanX > WORK_SIZE ? Math.floor((rawMinX + rawMaxX - boxW) * 0.5) : rawMinX;
      workY = spanY > WORK_SIZE ? Math.floor((rawMinY + rawMaxY - boxH) * 0.5) : rawMinY;
      selInfo = this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE);
      if (selInfo.mode === 'allOutside') return null;
      tiles = this._assembleWorkBox(engine, workX, workY, boxW, boxH);
    }

    this.batchActive = false;
    this.batchAbortedOutside = false;
    this.batchTiles = [];
    this.batchSelInfo = null;
    this.batchSurfState = null;
    if (!tiles || tiles.length === 0) return null;

    const hasSelMask = (selInfo && selInfo.mode === 'mask' && selInfo.tex) ? 1 : 0;
    const selTex = hasSelMask ? selInfo.tex : this.tipTex;
    const selRect = (selInfo && selInfo.rect) ? selInfo.rect : [0, 0, 1, 1];

    const gl = this.gl;
    const texel = 1.0 / WORK_SIZE;
    const minU = 0.5 * texel;
    const minV = 0.5 * texel;
    const maxU = Math.max(minU, (boxW - 0.5) * texel);
    const maxV = Math.max(minV, (boxH - 0.5) * texel);
    const layerSet = engine.layerSettings ? engine.layerSettings[engine.activeLayer] : null;
    const alphaLock = (layerSet && layerSet.alphaLock) ? 1 : 0;

    if (params.streamFlow > 0.02 || params.wetness > 0.15 || params.backrun > 0.01 || params.gravityDrip > 0.01) {
      gl.disable(gl.BLEND);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, boxW, boxH);
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

      // 1. Vorticity -> workCurl
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workCurl.fbo);
      gl.useProgram(this.progVort);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._srcVel().tex);
      gl.uniform1i(this.vortLocs.u_vel, 0);
      gl.uniform2f(this.vortLocs.u_texel, texel, texel);
      gl.uniform4f(this.vortLocs.u_uvClamp, minU, minV, maxU, maxV);
      gl.uniform1f(this.vortLocs.u_maxVel, this.maxVel);
      gl.uniform1i(this.vortLocs.u_isFloat, this.isFloatVel ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      // 2. Vorticity confinement + divergence -> (workVelTmp, workDiv)
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.mrtTmpDiv);
      gl.useProgram(this.progConfDiv);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._srcVel().tex);
      gl.uniform1i(this.confDivLocs.u_vel, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workCurl.tex);
      gl.uniform1i(this.confDivLocs.u_vort, 1);
      gl.uniform2f(this.confDivLocs.u_texel, texel, texel);
      gl.uniform4f(this.confDivLocs.u_uvClamp, minU, minV, maxU, maxV);
      gl.uniform1f(this.confDivLocs.u_vortAmp, 0.12 + 0.52 * params.streamFlow);
      gl.uniform1f(this.confDivLocs.u_maxVel, this.maxVel);
      gl.uniform1i(this.confDivLocs.u_isFloat, this.isFloatVel ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      // 3. Clear workPressA inside scissor + 4 Jacobi iterations
      const clearP = this.isFloatVel ? 0.0 : (127.0 / 255.0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPressA.fbo);
      gl.clearColor(clearP, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(this.progJacobi);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workDiv.tex);
      gl.uniform1i(this.jacobiLocs.u_div, 1);
      gl.uniform2f(this.jacobiLocs.u_texel, texel, texel);
      gl.uniform4f(this.jacobiLocs.u_uvClamp, minU, minV, maxU, maxV);
      gl.uniform1f(this.jacobiLocs.u_maxVel, this.maxVel);
      gl.uniform1i(this.jacobiLocs.u_isFloat, this.isFloatVel ? 1 : 0);

      let srcP = this.workPressA;
      let dstP = this.workPressB;
      for (let it = 0; it < 4; it++) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, dstP.fbo);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, srcP.tex);
        gl.uniform1i(this.jacobiLocs.u_press, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        const tmp = srcP;
        srcP = dstP;
        dstP = tmp;
      }

      // 4. Project + Advect Pigment & Capillary Bloom -> _dstMrt() (zero copy pass needed!)
      gl.scissor(1, 1, Math.max(1, boxW - 2), Math.max(1, boxH - 2));
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstMrt());
      gl.useProgram(this.progFlowEdge);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._srcPig().tex);
      gl.uniform1i(this.flowEdgeLocs.u_pigment, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workVelTmp.tex);
      gl.uniform1i(this.flowEdgeLocs.u_vel, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, srcP.tex);
      gl.uniform1i(this.flowEdgeLocs.u_press, 2);

      gl.uniform2f(this.flowEdgeLocs.u_texel, texel, texel);
      gl.uniform4f(this.flowEdgeLocs.u_uvClamp, minU, minV, maxU, maxV);
      gl.uniform2f(this.flowEdgeLocs.u_simOrigin, workX, workY);
      gl.uniform1f(this.flowEdgeLocs.u_wetness, params.wetness);
      gl.uniform1f(this.flowEdgeLocs.u_streamFlow, params.streamFlow);
      gl.uniform1f(this.flowEdgeLocs.u_bloom, params.bloom);
      gl.uniform1f(this.flowEdgeLocs.u_edge, params.edge);
      gl.uniform1f(this.flowEdgeLocs.u_granulation, params.granulation);
      gl.uniform1f(this.flowEdgeLocs.u_backrun, params.backrun || 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_gravityDrip, params.gravityDrip || 0.0);
      gl.uniform1f(this.flowEdgeLocs.u_waterTension, params.waterTension ?? 0.55);
      gl.uniform1f(this.flowEdgeLocs.u_maxVel, this.maxVel);
      gl.uniform1f(this.flowEdgeLocs.u_dt, dt);
      gl.uniform1i(this.flowEdgeLocs.u_isFloat, this.isFloatVel ? 1 : 0);
      gl.uniform1i(this.flowEdgeLocs.u_alphaLock, alphaLock);
      gl.uniform1i(this.flowEdgeLocs.u_physicalMix, (engine.physicalColorMix !== false) ? 1 : 0);
      this._bindSurfaceAndSelection(this.flowEdgeLocs, surfState || this._resolveSurfaceState(engine), params, selInfo, true);

      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.activeTexture(gl.TEXTURE0);
      this._swapWork();
    }

    if (this._inFlightProbes.length > 0) {
      this._drainProbePBOs();
    }

    let probeRes = null;
    if (opts && opts.probeBottom && this.probe1x1 && this.progProbeBottom) {
      const stripH = Math.min(34, Math.max(4, boxH - apron * 2));
      const u0 = apron * texel;
      const v0 = Math.max(apron, boxH - apron - stripH) * texel;
      const uW = Math.max(1, boxW - apron * 2) * texel;
      const vH = stripH * texel;
      const bottomY = workY + boxH - apron;

      gl.disable(gl.BLEND);
      gl.disable(gl.SCISSOR_TEST);
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.viewport(0, 0, 1, 1);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.probe1x1.fbo);
      gl.useProgram(this.progProbeBottom);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._srcVel().tex);
      gl.uniform1i(this.probeBottomLocs.u_vel, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._srcPig().tex);
      gl.uniform1i(this.probeBottomLocs.u_pigment, 1);
      gl.uniform4f(this.probeBottomLocs.u_probeRect, u0, v0, uW, vH);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      if (this._pboSupported) {
        this._ensureProbePboRing();
        let slot = null;
        for (let i = 0; i < this._probePboRing.length; i++) {
          if (!this._probePboRing[i].inUse) {
            slot = this._probePboRing[i];
            break;
          }
        }
        if (slot) {
          slot.inUse = true;
          if (slot._needsRecreate || !slot.pbo) {
            if (slot.pbo) gl.deleteBuffer(slot.pbo);
            slot.pbo = gl.createBuffer();
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
            gl.bufferData(gl.PIXEL_PACK_BUFFER, 4, gl.STREAM_READ);
            slot._needsRecreate = false;
          } else {
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
          }
          gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, 0);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
          const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
          if (sync) {
            this._inFlightProbes.push({ slot, sync, bottomY });
            gl.flush();
          } else {
            slot.inUse = false;
          }
        }
        probeRes = this.consumeCompletedProbe();
      } else {
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this._probeBuf);
        probeRes = {
          bottomHit: this._probeBuf[0] > 10 && this._probeBuf[1] > 4,
          maxWater: this._probeBuf[0] / 255.0,
          bottomY
        };
      }
      gl.activeTexture(gl.TEXTURE0);
    }

    this._storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH, Math.min(apron, 2));
    this.gpuRenderer.requestRender();
    return probeRes;
  }

  _commitTilesToChunks(engine, params) {
    if (this.activeTiles.size === 0) return;

    const gl = this.gl;
    const layer = engine.activeLayer;
    const projId = (engine && engine.currentProjectId) ? engine.currentProjectId : 'default';
    const edgeVal = params ? params.edge : 0.30;
    const wetnessVal = params ? params.wetness : 1.0;
    const backrunVal = params ? (params.backrun || 0.0) : 0.0;
    const texel = 1.0 / WORK_SIZE;
    const queue = this.gpuRenderer && this.gpuRenderer.commitQueue;

    const dirtyTiles = [];
    this.activeTiles.forEach((t) => {
      if (t.dirty && t.maxX > t.minX && t.maxY > t.minY) {
        dirtyTiles.push(t);
      }
    });

    const jobs = [];
    const batchTilesMap = new Map();

    for (let i = 0; i < dirtyTiles.length; i++) {
      const t = dirtyTiles[i];
      const rx0 = Math.max(0, t.minX | 0);
      const ry0 = Math.max(0, t.minY | 0);
      const rx1 = Math.min(TILE_SIZE, Math.ceil(t.maxX));
      const ry1 = Math.min(TILE_SIZE, Math.ceil(t.maxY));
      const rw = rx1 - rx0;
      const rh = ry1 - ry0;
      if (rw <= 0 || rh <= 0) continue;

      const worldMinX = t.wx + rx0;
      const worldMinY = t.wy + ry0;
      if (hasActivePaintMask(engine) && !doesBoxIntersectSelection(engine, worldMinX, worldMinY, worldMinX + rw, worldMinY + rh)) {
        continue;
      }

      // Assemble tile + 1px neighbor apron for seamless DRY_SHARPEN_FS edge polish
      const workX = worldMinX - 1;
      const workY = worldMinY - 1;
      const boxW = rw + 2;
      const boxH = rh + 2;

      const selInfo = this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE);
      if (selInfo.mode === 'allOutside') continue;
      const hasSelMask = (selInfo.mode === 'mask' && selInfo.tex) ? 1 : 0;
      const selTex = hasSelMask ? selInfo.tex : this.tipTex;
      const selRect = selInfo.rect || [0, 0, 1, 1];

      const tx0 = Math.floor(workX / TILE_SIZE);
      const tx1 = Math.floor((workX + boxW - 1) / TILE_SIZE);
      const ty0 = Math.floor(workY / TILE_SIZE);
      const ty1 = Math.floor((workY + boxH - 1) / TILE_SIZE);

      const neighborTiles = [];
      for (let nx = tx0; nx <= tx1; nx++) {
        for (let ny = ty0; ny <= ty1; ny++) {
          const nKey = `${nx},${ny}`;
          const nt = this.activeTiles.get(nKey);
          if (nt) neighborTiles.push(nt);
        }
      }
      if (neighborTiles.length === 0) continue;

      // Run synchronous GPU-only DRY_SHARPEN_FS + chunk.gpuTextures blit (zero gl.readPixels stall)
      gl.disable(gl.BLEND);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, boxW, boxH);
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPigA.fbo);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const clearZ = this.isFloatVel ? 0.0 : (127.0 / 255.0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workVelA.fbo);
      gl.clearColor(clearZ, clearZ, 0.0, 0.0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(this.progRectMap);
      gl.uniform4f(this.rectLocs.u_dstRect, workX, workY, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
      gl.uniform1i(this.rectLocs.u_tex, 0);

      for (let ni = 0; ni < neighborTiles.length; ni++) {
        const nt = neighborTiles[ni];
        gl.uniform4f(this.rectLocs.u_srcRect, nt.wx, nt.wy, TILE_SIZE, TILE_SIZE);

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPigA.fbo);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, nt.pig.tex);
        gl.drawArrays(gl.TRIANGLES, 0, 6);

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.workVelA.fbo);
        gl.bindTexture(gl.TEXTURE_2D, nt.vel.tex);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }

      gl.scissor(1, 1, rw, rh);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPigB.fbo);
      gl.useProgram(this.progDrySharpen);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPigA.tex);
      gl.uniform1i(this.drySharpenLocs.u_pigment, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workVelA.tex);
      gl.uniform1i(this.drySharpenLocs.u_vel, 1);
      gl.uniform2f(this.drySharpenLocs.u_simOrigin, workX, workY);
      gl.uniform2f(this.drySharpenLocs.u_texel, texel, texel);
      gl.uniform4f(this.drySharpenLocs.u_uvClamp, 0.5 * texel, 0.5 * texel, (boxW - 0.5) * texel, (boxH - 0.5) * texel);
      gl.uniform1f(this.drySharpenLocs.u_edge, edgeVal);
      gl.uniform1f(this.drySharpenLocs.u_wetness, wetnessVal);
      gl.uniform1f(this.drySharpenLocs.u_backrun, backrunVal);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, selTex);
      gl.uniform1i(this.drySharpenLocs.u_selMask, 2);
      gl.uniform1i(this.drySharpenLocs.u_hasSelMask, hasSelMask);
      gl.uniform4f(this.drySharpenLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.activeTexture(gl.TEXTURE0);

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
          if (hasActivePaintMask(engine) && !doesBoxIntersectSelection(engine, ox, oy, ox2, oy2)) continue;

          const pxMinX = Math.max(0, Math.floor((ox - lx) * scale));
          const pxMinY = Math.max(0, Math.floor((oy - ly) * scale));
          const pxMaxX = Math.min(chunk.canvases[layer].width, Math.ceil((ox2 - lx) * scale));
          const pxMaxY = Math.min(chunk.canvases[layer].height, Math.ceil((oy2 - ly) * scale));
          const pxW = pxMaxX - pxMinX;
          const pxH = pxMaxY - pxMinY;
          if (pxW <= 0 || pxH <= 0) continue;

          const id = `${cx},${cy}`;
          const dirtyRectPx = { x: pxMinX, y: pxMinY, w: pxW, h: pxH };
          this._ensureBackedUp(engine, chunk, cx, cy, undefined, dirtyRectPx, false);

          // Sync live GPU chunk texture with sharpened edge finish immediately
          let blittedGpuTex = false;
          if (chunk.gpuTextures && chunk.gpuTextures[layer]) {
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
            if (sw > 0 && sh > 0) {
              const uvX = (1 + (ox - worldMinX)) * texel;
              const uvY = (1 + (oy - worldMinY)) * texel;
              const uvW = ow * texel;
              const uvH = oh * texel;
              gl.useProgram(this.progRectMap);
              gl.uniform4f(this.rectLocs.u_srcRect, ox, oy, ow, oh);
              gl.uniform4f(this.rectLocs.u_dstRect, lx, ly, chunk.width, chunk.height);
              gl.uniform4f(this.rectLocs.u_uvSubRect, uvX, uvY, uvW, uvH);
              gl.uniform1i(this.rectLocs.u_tex, 0);
              gl.activeTexture(gl.TEXTURE0);
              gl.bindTexture(gl.TEXTURE_2D, this.workPigB.tex);

              gl.bindFramebuffer(gl.FRAMEBUFFER, this.chunkBlitFbo);
              gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, chunk.gpuTextures[layer], 0);
              gl.viewport(0, 0, texW, texH);
              gl.enable(gl.SCISSOR_TEST);
              gl.scissor(sx, sy, sw, sh);
              gl.drawArrays(gl.TRIANGLES, 0, 6);
              blittedGpuTex = true;
            }
          }

          if (chunk.isEmpty) chunk.isEmpty[layer] = false;
          const keepGpuClean = !!blittedGpuTex;
          engine._markDirty(id, layer, false, false, false, keepGpuClean, dirtyRectPx);

          if (queue && keepGpuClean) {
            queue.enqueueChunkTexSync(engine, chunk, id, layer, dirtyRectPx, { owner: this, projId });
          } else {
            fallbackSlices.push({ chunk, lx, ly, ox, oy, ow, oh, pxMinX, pxMinY, pxW, pxH });
          }
        }
      }

      if (fallbackSlices.length === 0) continue;

      for (let ni = 0; ni < neighborTiles.length; ni++) {
        const nt = neighborTiles[ni];
        const nKey = `${nt.tx},${nt.ty}`;
        if (!batchTilesMap.has(nKey)) {
          batchTilesMap.set(nKey, nt);
        }
      }

      jobs.push({
        owner: this,
        projId,
        layer,
        worldMinX,
        worldMinY,
        rw,
        rh,
        chunkKeys: collectChunkKeysForWorldRect(engine, worldMinX, worldMinY, rw, rh),
        renderSource: (glCtx, eng) => {
          if (!this.ready || !this.workPigA || !this.workPigB || !this.workVelA || !this.progRectMap || !this.progDrySharpen || !this.progUnpremult) {
            return null;
          }
          const jobSel = this.gpuRenderer.prepareWorkSelectionMask(eng, workX, workY, boxW, boxH, WORK_SIZE);
          if (jobSel.mode === 'allOutside') return null;
          const jHasSel = (jobSel.mode === 'mask' && jobSel.tex) ? 1 : 0;
          const jSelTex = jHasSel ? jobSel.tex : this.tipTex;
          const jSelRect = jobSel.rect || [0, 0, 1, 1];

          glCtx.disable(glCtx.BLEND);
          glCtx.enable(glCtx.SCISSOR_TEST);
          glCtx.scissor(0, 0, boxW, boxH);
          glCtx.bindVertexArray(this.gpuRenderer.vao);
          glCtx.viewport(0, 0, WORK_SIZE, WORK_SIZE);

          glCtx.bindFramebuffer(glCtx.FRAMEBUFFER, this.workPigA.fbo);
          glCtx.clearColor(0, 0, 0, 0);
          glCtx.clear(glCtx.COLOR_BUFFER_BIT);
          const clearVel = this.isFloatVel ? 0.0 : (127.0 / 255.0);
          glCtx.bindFramebuffer(glCtx.FRAMEBUFFER, this.workVelA.fbo);
          glCtx.clearColor(clearVel, clearVel, 0.0, 0.0);
          glCtx.clear(glCtx.COLOR_BUFFER_BIT);

          glCtx.useProgram(this.progRectMap);
          glCtx.uniform4f(this.rectLocs.u_dstRect, workX, workY, WORK_SIZE, WORK_SIZE);
          glCtx.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
          glCtx.uniform1i(this.rectLocs.u_tex, 0);

          for (let ni = 0; ni < neighborTiles.length; ni++) {
            const nt = neighborTiles[ni];
            glCtx.uniform4f(this.rectLocs.u_srcRect, nt.wx, nt.wy, TILE_SIZE, TILE_SIZE);

            glCtx.bindFramebuffer(glCtx.FRAMEBUFFER, this.workPigA.fbo);
            glCtx.activeTexture(glCtx.TEXTURE0);
            glCtx.bindTexture(glCtx.TEXTURE_2D, nt.pig.tex);
            glCtx.drawArrays(glCtx.TRIANGLES, 0, 6);

            glCtx.bindFramebuffer(glCtx.FRAMEBUFFER, this.workVelA.fbo);
            glCtx.bindTexture(glCtx.TEXTURE_2D, nt.vel.tex);
            glCtx.drawArrays(glCtx.TRIANGLES, 0, 6);
          }

          glCtx.scissor(1, 1, rw, rh);
          glCtx.bindFramebuffer(glCtx.FRAMEBUFFER, this.workPigB.fbo);
          glCtx.useProgram(this.progDrySharpen);
          glCtx.activeTexture(glCtx.TEXTURE0);
          glCtx.bindTexture(glCtx.TEXTURE_2D, this.workPigA.tex);
          glCtx.uniform1i(this.drySharpenLocs.u_pigment, 0);
          glCtx.activeTexture(glCtx.TEXTURE1);
          glCtx.bindTexture(glCtx.TEXTURE_2D, this.workVelA.tex);
          glCtx.uniform1i(this.drySharpenLocs.u_vel, 1);
          glCtx.uniform2f(this.drySharpenLocs.u_simOrigin, workX, workY);
          glCtx.uniform2f(this.drySharpenLocs.u_texel, texel, texel);
          glCtx.uniform4f(this.drySharpenLocs.u_uvClamp, 0.5 * texel, 0.5 * texel, (boxW - 0.5) * texel, (boxH - 0.5) * texel);
          glCtx.uniform1f(this.drySharpenLocs.u_edge, edgeVal);
          glCtx.uniform1f(this.drySharpenLocs.u_wetness, wetnessVal);
          glCtx.uniform1f(this.drySharpenLocs.u_backrun, backrunVal);
          glCtx.activeTexture(glCtx.TEXTURE2);
          glCtx.bindTexture(glCtx.TEXTURE_2D, jSelTex);
          glCtx.uniform1i(this.drySharpenLocs.u_selMask, 2);
          glCtx.uniform1i(this.drySharpenLocs.u_hasSelMask, jHasSel);
          glCtx.uniform4f(this.drySharpenLocs.u_selMaskRect, jSelRect[0], jSelRect[1], jSelRect[2], jSelRect[3]);
          glCtx.drawArrays(glCtx.TRIANGLES, 0, 6);
          glCtx.activeTexture(glCtx.TEXTURE0);

          if (!this.workCommit) return null;
          glCtx.viewport(0, 0, WORK_SIZE, WORK_SIZE);
          glCtx.scissor(1, 1, rw, rh);
          glCtx.bindFramebuffer(glCtx.FRAMEBUFFER, this.workCommit.fbo);
          glCtx.useProgram(this.progUnpremult);
          glCtx.activeTexture(glCtx.TEXTURE0);
          glCtx.bindTexture(glCtx.TEXTURE_2D, this.workPigB.tex);
          glCtx.uniform1i(this.unpremultLocs.u_tex, 0);
          glCtx.drawArrays(glCtx.TRIANGLES, 0, 6);

          return { readX: 1, readY: 1, fbo: this.workCommit.fbo };
        },
        writeBytes: (eng, u8, w, h, _job, q) => {
          const canvas = q.putReadBytesToScratch(u8, w, h);
          const hasMask = hasActivePaintMask(eng);
          if (hasMask) {
            const hasInside = applySelectionMaskToCtx(eng, canvas.getContext('2d'), worldMinX, worldMinY, 0, 0, w, h, 1, 'destination-in');
            if (!hasInside) return;
          }
          for (let si = 0; si < fallbackSlices.length; si++) {
            const s = fallbackSlices[si];
            const ctx = s.chunk.ctxs[layer];
            ctx.save();
            ctx.beginPath();
            ctx.rect(0, 0, s.chunk.width, s.chunk.height);
            ctx.clip();
            if (hasMask) {
              applySelectionMaskToCtx(eng, ctx, s.lx + s.pxMinX / scale, s.ly + s.pxMinY / scale, s.pxMinX, s.pxMinY, s.pxW, s.pxH, scale, 'destination-out');
            } else {
              ctx.clearRect(s.ox - s.lx, s.oy - s.ly, s.ow, s.oh);
            }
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
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.chunkBlitFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    this.activeTiles.forEach((t, key) => {
      if (!batchTilesMap.has(key)) {
        this._releaseTileToPool(t);
      }
    });
    this.activeTiles.clear();

    const releaseBatchTiles = () => {
      batchTilesMap.forEach((t) => {
        this._releaseTileToPool(t);
      });
      batchTilesMap.clear();
    };

    if (jobs.length > 0 && queue) {
      queue.enqueueBatch(engine, jobs, { releaseTiles: releaseBatchTiles });
    } else {
      releaseBatchTiles();
    }
  }

  endStroke(engine, params) {
    if (!this.ready || !this.active) return;

    this._discardProbeReads();
    this._commitTilesToChunks(engine, params);
    this._releaseAllTiles();
    this.touchedChunks.clear();

    this.active = false;
    this.batchActive = false;
    this.batchAbortedOutside = false;
    this.batchSelInfo = null;
    this.batchSurfState = null;
    this.batchTiles = [];
    this.gpuRenderer.airOverlay = null;
    this.gpuRenderer.requestRender();
  }

  cancel(engine = null) {
    this._discardProbeReads();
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
    this.batchActive = false;
    this.batchAbortedOutside = false;
    this.batchSelInfo = null;
    this.batchSurfState = null;
    this.batchTiles = [];
    if (this.gl) {
      this.gl.disable(this.gl.SCISSOR_TEST);
      this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
    }
    if (this.gpuRenderer) {
      this.gpuRenderer.airOverlay = null;
      this.gpuRenderer.requestRender();
    }
  }

  onContextLost() {
    this._discardProbeReads();
    this.gpuRenderer?.commitQueue?.discardByOwner?.(this);
    cleanupPendingProgs(null, this);
    this._probePboRing = [];
    this.activeTiles.clear();
    this.tilePool = [];
    this.touchedChunks.clear();
    this.active = false;
    this.ready = false;
    this._resourcesReady = false;
    this._pipelinesWarmed = false;
  }

  resetProjectState(_prevProjId = null) {
    this.cancel(null);
    while (this.tilePool.length > 4) {
      this._destroyTileGpu(this.tilePool.pop());
    }
  }

  trimPooledResources({ aggressive = true } = {}) {
    if (this.active) return;
    const keepTiles = aggressive ? 0 : 2;
    while (this.tilePool.length > keepTiles) {
      this._destroyTileGpu(this.tilePool.pop());
    }
  }

  dispose() {
    const gl = this.gl;
    if (!gl) return;
    this._discardProbeReads();
    this.gpuRenderer?.commitQueue?.discardByOwner?.(this);
    cleanupPendingProgs(gl, this);
    this._releaseAllTiles();
    for (let i = 0; i < this.tilePool.length; i++) {
      this._destroyTileGpu(this.tilePool[i]);
    }
    this.tilePool = [];
    for (let i = 0; i < this._probePboRing.length; i++) {
      if (this._probePboRing[i].pbo) gl.deleteBuffer(this._probePboRing[i].pbo);
    }
    this._probePboRing = [];
    this.touchedChunks.clear();

    const delTexFbo = (o) => {
      if (!o) return;
      if (o.fbo) gl.deleteFramebuffer(o.fbo);
      if (o.tex) gl.deleteTexture(o.tex);
    };
    [
      this.workVelA, this.workVelB, this.workVelTmp, this.workPigA, this.workPigB, this.workCommit,
      this.workDiv, this.workPressA, this.workPressB, this.workCurl, this.probe1x1
    ].forEach(delTexFbo);
    this.workCommit = null;
    this.probe1x1 = null;
    this._probeBuf = null;
    if (this.tipTex) {
      gl.deleteTexture(this.tipTex);
      this.tipTex = null;
    }
    [this.mrtWorkA, this.mrtWorkB, this.mrtTmpDiv, this.chunkBlitFbo].forEach(f => {
      if (f) gl.deleteFramebuffer(f);
    });
    [
      this.progRectMap, this.progInject, this.progVort,
      this.progConfDiv, this.progJacobi, this.progFlowEdge, this.progDrySharpen, this.progUnpremult,
      this.progProbeBottom
    ].forEach(p => {
      if (p) gl.deleteProgram(p);
    });
    this._commitCanvas = null;
    this._commitCtx = null;
    this._commitImageData = null;
    this._readBuf = null;
    this.ready = false;
    this._resourcesReady = false;
    this._initPromise = null;
    this.active = false;
    this._pipelinesWarmed = false;
  }
}
