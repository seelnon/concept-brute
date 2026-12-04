/**
 * Physical Open-Cell Sponge Blender (Ctrl+4) GPU & CPU Simulation
 *
 * Built from scratch specifically for isotropic porous sponge blending:
 * - Multi-scale open-cell Worley/cellular foam structure + pressure squish compression
 *   (light pressure = lacy sea-sponge pores catching peaks; heavy squish = pores collapse
 *    into broad soft homogenizing contact).
 * - Spatial 6x6 (36-zone) Sponge Belly reservoir inside the shared 48x2 RGBA16F reservoir:
 *   each zone absorbs canvas color/height/wetness under its portion of the tip silhouette,
 *   wicks pigment laterally into adjacent cells via capillary diffusion, and squeezes paint
 *   back out onto the canvas under compression.
 * - Isotropic 8-tap radial neighborhood mixing + physical RYB pigment mixing + progressive
 *   height-to-surface shielding + cellular stipple / blot heightfield response.
 */

import { GLSL_RYB_MIX } from '../colorUtils.js';
import { GLSL_SURFACE_BIOME_SAMPLER } from '../engine/canvasSurfaceGpu.js';
import { backupChunkLayer } from '../engine/backupPool.js';

export const SPONGE_GRID_N = 6;
export const SPONGE_ZONES = SPONGE_GRID_N * SPONGE_GRID_N; // 36 spatial belly cells
const MAX_HEIGHT = 64.0;
const MAX_TEX_ZONES = 48;

export function buildSpongeZoneLayout({
  buf,
  tipRaw,
  tipRes = 64,
  fromX,
  fromY,
  toX,
  toY,
  radius,
  rotAngle,
  strokeSeed = 0.0
}) {
  buf.fill(0);
  const cosA = Math.cos(rotAngle);
  const sinA = Math.sin(rotAngle);
  const span = 1.68;
  const halfSpan = span * 0.5;
  const probeR = Math.max(1.5, Math.min(12.0, radius * 0.24));

  let minX = Math.min(fromX, toX) - radius * 1.18;
  let minY = Math.min(fromY, toY) - radius * 1.18;
  let maxX = Math.max(fromX, toX) + radius * 1.18;
  let maxY = Math.max(fromY, toY) + radius * 1.18;

  for (let gy = 0; gy < SPONGE_GRID_N; gy++) {
    const ly = ((gy + 0.5) / SPONGE_GRID_N - 0.5) * span;
    for (let gx = 0; gx < SPONGE_GRID_N; gx++) {
      const lx = ((gx + 0.5) / SPONGE_GRID_N - 0.5) * span;
      const rDist = Math.hypot(lx, ly);

      let tipW = Math.max(0.0, 1.0 - Math.max(0.0, rDist - 0.55) / 0.45);
      if (tipRaw && tipRaw.length >= tipRes * tipRes) {
        const tx = Math.max(0, Math.min(tipRes - 1, Math.round(((lx / halfSpan) * 0.5 + 0.5) * (tipRes - 1))));
        const ty = Math.max(0, Math.min(tipRes - 1, Math.round(((ly / halfSpan) * 0.5 + 0.5) * (tipRes - 1))));
        tipW = tipRaw[ty * tipRes + tx];
      }

      const rx = lx * cosA - ly * sinA;
      const ry = lx * sinA + ly * cosA;
      const sx = toX + rx * radius;
      const sy = toY + ry * radius;

      if (tipW > 0.04) {
        const pad = probeR * 1.3;
        if (sx - pad < minX) minX = sx - pad;
        if (sx + pad > maxX) maxX = sx + pad;
        if (sy - pad < minY) minY = sy - pad;
        if (sy + pad > maxY) maxY = sy + pad;
      }

      const idx = gy * SPONGE_GRID_N + gx;
      const r0 = idx * 4;
      buf[r0] = lx;
      buf[r0 + 1] = ly;
      buf[r0 + 2] = sx;
      buf[r0 + 3] = sy;

      const r1 = (MAX_TEX_ZONES + idx) * 4;
      buf[r1] = tipW;
      buf[r1 + 1] = probeR;
      buf[r1 + 2] = rDist;
      buf[r1 + 3] = strokeSeed;
    }
  }

  return {
    minX,
    minY,
    maxX,
    maxY,
    zoneCount: SPONGE_ZONES
  };
}

// ---------------------------------------------------------------------------
// 36-Zone Spatial Sponge Belly Pickup & Lateral Capillary Wicking Shader
// ---------------------------------------------------------------------------
export const SPONGE_PICKUP_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_reservoirPrev;
uniform sampler2D u_clumpTex;
uniform sampler2D u_paint;
uniform sampler2D u_state;
uniform sampler2D u_selMask;

uniform vec2 u_workOrigin;
uniform vec2 u_workSize;
uniform vec4 u_uvClamp;
uniform int u_clumpCount;
uniform float u_pickupRatio;
uniform float u_viscosity;
uniform float u_pressure;
uniform float u_pressureCrush;
uniform float u_loadSpan;
uniform int u_depleteEnabled;
uniform int u_physicalMix;
uniform int u_stackHeight;
uniform int u_hasSelMask;
uniform vec4 u_selMaskRect;
uniform float u_radius;
uniform float u_safeDist;
uniform float u_prevDistTotal;

${GLSL_RYB_MIX}

bool inSelWorld(vec2 wp) {
  if (u_hasSelMask == 0) return true;
  vec2 mUv = (wp - u_selMaskRect.xy) / u_selMaskRect.zw;
  if (mUv.x < 0.0 || mUv.x > 1.0 || mUv.y < 0.0 || mUv.y > 1.0) return false;
  return texture(u_selMask, mUv).a >= 0.5;
}

out vec4 outRes;

void main() {
  int idx = int(gl_FragCoord.x);
  int row = int(gl_FragCoord.y);
  if (idx < 0 || idx >= u_clumpCount) {
    outRes = vec4(0.0);
    return;
  }

  vec4 prev = texelFetch(u_reservoirPrev, ivec2(idx, 0), 0);
  vec4 prevZ = texelFetch(u_reservoirPrev, ivec2(idx, 1), 0);
  vec3 resCol = prev.rgb;
  float resVol = clamp(prev.a, 0.0, 1.0);
  float resH = max(0.0, prevZ.r);
  float resWet = clamp(prevZ.g, 0.0, 1.0);

  vec4 c0 = texelFetch(u_clumpTex, ivec2(idx, 0), 0);
  vec4 c1 = texelFetch(u_clumpTex, ivec2(idx, 1), 0);
  float zoneWeight = clamp(c1.x, 0.0, 1.0);
  float probeR = max(1.5, c1.y);
  vec2 sampleCenter = c0.zw;

  if (zoneWeight <= 0.015) {
    outRes = vec4(0.0);
    return;
  }

  // Non-destructive capillary internal wicking across 6x6 neighboring foam zones:
  // Loaded zones spread pigment and fluid into adjacent drier zones without letting
  // empty rim zones erase stored belly paint.
  int gx = idx % ${SPONGE_GRID_N};
  int gy = idx / ${SPONGE_GRID_N};
  float dampness = clamp(u_viscosity, 0.0, 1.0);
  float stepMove = (u_prevDistTotal <= 0.001)
    ? 0.85
    : clamp(u_safeDist / max(1.6, u_radius * 0.18), 0.10, 1.0);
  float wickRate = clamp((0.06 + dampness * 0.24) * stepMove, 0.02, 0.34);

  vec4 wickWAccum = vec4(0.0);
  vec3 wickRAccum = vec3(0.0);
  float wickW = 0.0;
  float wickVolSum = 0.0;
  float wickHSum = 0.0;
  float wickWetSum = 0.0;
  float loadedW = 0.0;

  ivec2 nOff[4] = ivec2[4](ivec2(-1, 0), ivec2(1, 0), ivec2(0, -1), ivec2(0, 1));
  for (int k = 0; k < 4; k++) {
    int nx = gx + nOff[k].x;
    int ny = gy + nOff[k].y;
    if (nx < 0 || nx >= ${SPONGE_GRID_N} || ny < 0 || ny >= ${SPONGE_GRID_N}) continue;
    int nIdx = ny * ${SPONGE_GRID_N} + nx;
    vec4 np = texelFetch(u_reservoirPrev, ivec2(nIdx, 0), 0);
    vec4 nz = texelFetch(u_reservoirPrev, ivec2(nIdx, 1), 0);
    float nw = clamp(texelFetch(u_clumpTex, ivec2(nIdx, 1), 0).x, 0.0, 1.0);
    if (nw <= 0.015 || np.a <= 0.004) continue;

    float cw = nw * (0.25 + 0.75 * np.a);
    wickVolSum += np.a * cw;
    wickHSum += max(0.0, nz.r) * cw;
    wickWetSum += clamp(nz.g, 0.0, 1.0) * cw;
    loadedW += cw;

    float cColW = np.a * nw;
    if (u_physicalMix == 1) {
      MixboxLatent lat = mixboxToLatent(np.rgb);
      wickWAccum += lat.w * cColW;
      wickRAccum += lat.r * cColW;
    } else {
      wickRAccum += np.rgb * cColW;
    }
    wickW += cColW;
  }

  if (loadedW > 0.004 && wickW > 0.002) {
    float avgNVol = wickVolSum / loadedW;
    float avgNH = wickHSum / loadedW;
    float avgNWet = wickWetSum / loadedW;
    float invWickW = 1.0 / wickW;
    vec3 avgNCol = (u_physicalMix == 1)
      ? mixboxFromAccum(wickWAccum, wickRAccum, invWickW)
      : clamp(wickRAccum * invWickW, 0.0, 1.0);

    if (resVol <= 0.006) {
      float inVol = avgNVol * wickRate * 0.85;
      resVol = inVol;
      resCol = avgNCol;
      resH = avgNH * 0.85;
      resWet = avgNWet * 0.85;
    } else {
      float volDiff = avgNVol - resVol;
      float vMix = (volDiff > 0.0) ? (wickRate * 0.85) : (wickRate * 0.18);
      resVol = mix(resVol, avgNVol, vMix);
      resH = mix(resH, avgNH, wickRate * 0.45);
      resWet = mix(resWet, avgNWet, wickRate * 0.55);
      float cMix = wickRate * clamp(avgNVol / max(resVol + avgNVol, 0.001), 0.12, 0.82);
      resCol = mixPaintCol(resCol, avgNCol, cMix, u_physicalMix);
    }
  }

  // Sample 3x3 patch under this sponge cell (ignoring current-stroke blank-canvas trail so sponge depletes smoothly)
  vec4 pickWAccum = vec4(0.0);
  vec3 pickRAccum = vec3(0.0);
  float pickW = 0.0;
  float pickA = 0.0;
  float pickH = 0.0;
  float pickWet = 0.0;
  float realPaintA = 0.0;
  float sampleCount = 0.0;
  float spongeWakeSpan = max(u_radius * 2.2, 26.0);

  for (int sy = -1; sy <= 1; sy++) {
    for (int sx = -1; sx <= 1; sx++) {
      vec2 wp = sampleCenter + vec2(float(sx), float(sy)) * probeR;
      if (!inSelWorld(wp)) continue;
      sampleCount += 1.0;
      vec2 wUv = clamp((wp - u_workOrigin) / u_workSize, u_uvClamp.xy, u_uvClamp.zw);
      vec4 p = texture(u_paint, wUv);
      vec4 st = texture(u_state, wUv);
      bool isFreshBlankTrail = (st.b >= 0.0) && (st.a < -0.5);
      bool isMyWake = (u_prevDistTotal > 0.001) && (st.b >= 0.0) && (u_prevDistTotal >= st.b) && ((u_prevDistTotal - st.b) <= spongeWakeSpan);
      if (p.a > 0.015 && !isFreshBlankTrail) {
        realPaintA += p.a;
        if (!isMyWake || u_prevDistTotal <= 0.001) {
          vec3 sampleCol = clamp(p.rgb / p.a, 0.0, 1.0);
          float alphaTrust = smoothstep(0.012, 0.09, p.a);
          float w = p.a * alphaTrust * (0.45 + 0.55 * clamp(st.g + 0.35, 0.0, 1.0));
          if (u_physicalMix == 1) {
            MixboxLatent lat = mixboxToLatent(sampleCol);
            pickWAccum += lat.w * w;
            pickRAccum += lat.r * w;
          } else {
            pickRAccum += sampleCol * w;
          }
          pickW += w;
          pickA += p.a;
          if (u_stackHeight == 1) pickH += max(0.0, st.r) * p.a;
          pickWet += clamp(st.g, 0.0, 1.0) * p.a;
        }
      }
    }
  }

  float squish = clamp(u_pressure * (0.40 + 0.75 * u_pressureCrush), 0.0, 1.0);
  float travelRatio = (u_prevDistTotal <= 0.001)
    ? 0.90
    : clamp(u_safeDist / max(1.6, u_radius * 0.16), 0.14, 1.0);
  float meanA = sampleCount > 0.0 ? (pickA / sampleCount) : 0.0;
  float meanRealA = sampleCount > 0.0 ? (realPaintA / sampleCount) : 0.0;
  float absorbPower = clamp(
    (0.28 + 0.68 * u_pickupRatio) * (0.45 + 0.55 * max(u_pressure, squish)) * (0.65 + 0.35 * dampness) * (0.35 + 0.65 * zoneWeight),
    0.04,
    0.94
  );

  if (pickW > 0.008 && meanA > 0.015 && u_pickupRatio > 0.005) {
    float invPickW = 1.0 / pickW;
    vec3 pickedCol = (u_physicalMix == 1)
      ? mixboxFromAccum(pickWAccum, pickRAccum, invPickW)
      : clamp(pickRAccum * invPickW, 0.0, 1.0);
    float avgCanvasH = pickA > 0.01 ? (pickH / pickA) : 0.0;
    float avgCanvasWet = pickA > 0.01 ? (pickWet / pickA) : 0.0;
    float thickGain = (u_stackHeight == 1) ? clamp(avgCanvasH * 0.16, 0.0, 0.28) : 0.0;

    float absorbStep = clamp(absorbPower * travelRatio, 0.05, 0.88);
    float covFactor = smoothstep(0.015, 0.60, meanA);
    float capTarget = clamp(covFactor * (0.68 + 0.32 * u_pickupRatio) + thickGain * u_pickupRatio, 0.0, 0.96);

    float nextVol = (resVol < capTarget)
      ? mix(resVol, capTarget, absorbStep)
      : mix(resVol, capTarget, absorbStep * 0.07);

    if (resVol <= 0.012) {
      resCol = pickedCol;
      resH = avgCanvasH;
      resWet = max(avgCanvasWet, dampness * 0.35);
    } else {
      float colTransfer = clamp(absorbStep * (0.42 + 0.58 * covFactor), 0.05, 0.84);
      resCol = mixPaintCol(resCol, pickedCol, colTransfer, u_physicalMix);
      resH = mix(resH, avgCanvasH, clamp(absorbStep * 0.62, 0.05, 0.72));
      resWet = mix(resWet, max(avgCanvasWet, dampness * 0.35), clamp(absorbStep * 0.72, 0.05, 0.78));
    }
    resVol = clamp(nextVol, 0.0, 0.96);
  } else if (resVol > 0.002 && u_depleteEnabled == 1) {
    // Distance-consistent gentle release onto blank/thin canvas (soft knife carry span)
    float emptyFrac = clamp(1.0 - meanRealA * 2.0, 0.0, 1.0);
    float sizeScale = clamp((u_radius * 2.0) / 50.0, 0.45, 2.5);
    float carrySpan = max(85.0, max(120.0, u_loadSpan) * 0.42 * sizeScale * mix(0.60, 1.45, max(u_pickupRatio, dampness * 0.65)));
    float pressMult = 0.65 + 0.55 * max(u_pressure, squish);
    float drainFrac = clamp((u_safeDist / carrySpan) * pressMult * mix(1.18, 0.76, dampness) * emptyFrac, 0.0, 0.22);

    resVol = max(0.0, resVol * (1.0 - drainFrac) - drainFrac * 0.14);
    if (resVol <= 0.002) {
      resVol = 0.0;
      resCol = vec3(0.0);
      resH = 0.0;
      resWet = 0.0;
    } else {
      resH *= (1.0 - drainFrac * 0.50);
      resWet *= (1.0 - drainFrac * 0.32);
    }
  }

  if (row == 1) {
    outRes = vec4(clamp(resH, 0.0, ${MAX_HEIGHT.toFixed(1)}), clamp(resWet, 0.0, 1.0), zoneWeight, 1.0);
  } else {
    outRes = vec4(clamp(resCol, 0.0, 1.0), clamp(resVol, 0.0, 1.0));
  }
}
`;

// ---------------------------------------------------------------------------
// Open-Cell Porous Sponge Blender Deposition & Homogenization Shader
// ---------------------------------------------------------------------------
export const SPONGE_DEPOSIT_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;
in vec2 v_uv;

uniform sampler2D u_paint;
uniform sampler2D u_state;
uniform sampler2D u_tip;
uniform sampler2D u_clumpTex;
uniform sampler2D u_reservoir;
uniform sampler2DArray u_surfaceMap;
uniform sampler2D u_selMask;

uniform vec2 u_simOrigin;
uniform vec2 u_texel;
uniform vec4 u_uvClamp;

uniform vec2 u_from;
uniform vec2 u_to;
uniform vec2 u_dir;
uniform vec2 u_prevDir;
uniform float u_safeDist;
uniform float u_prevDistTotal;
uniform float u_radius;
uniform float u_coarseReachR;
uniform float u_rotCos;
uniform float u_rotSin;

uniform int u_clumpCount;      // 36 zones for reservoir
uniform float u_poreDensity;   // 8..48 from slider-oil-clumps
uniform float u_wallBalance;   // 0.25..2.50 from slider-oil-clump-size
uniform float u_impasto;       // -1..+1 (-50% flatten/blot .. 0% preserve .. +50% stipple peaks)
uniform float u_viscosity;     // Dampness / radial diffusion (0..1)
uniform float u_pickupRatio;   // Belly absorption / carry (0..1)
uniform float u_pressure;      // Active pen/pointer pressure (0..1)
uniform float u_pressureCrush; // Sponge compression / squish ease (0..1)
uniform float u_poreDepth;     // Sponge pore indent & relief stipple (0..1 from u_furrowDepth)
uniform float u_poreContrast;  // Open-cell pore contrast (0..1 from u_hairContrast)
uniform float u_strokeOpacity;
uniform float u_paintSupply;
uniform float u_surfToothWeight;
uniform float u_heightShield;
uniform int u_stackHeight;
uniform int u_alphaLock;
uniform int u_physicalMix;

uniform int u_hasSurface;
uniform float u_surfaceInvScale;
uniform float u_surfaceBiomeMix;
uniform float u_surfaceAllowRotate;
uniform float u_surfaceScaleSpread;
uniform float u_surfacePatchMix;
uniform float u_surfSlip;
uniform float u_surfResist;
uniform float u_surfChannel;
uniform float u_surfRelief;

uniform int u_hasSelMask;
uniform vec4 u_selMaskRect;
uniform int u_nSteps;

${GLSL_RYB_MIX}
${GLSL_SURFACE_BIOME_SAMPLER}

bool inSelWorld(vec2 wp) {
  if (u_hasSelMask == 0) return true;
  vec2 mUv = (wp - u_selMaskRect.xy) / u_selMaskRect.zw;
  if (mUv.x < 0.0 || mUv.x > 1.0 || mUv.y < 0.0 || mUv.y > 1.0) return false;
  return texture(u_selMask, mUv).a >= 0.5;
}

vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

// Dual-distance Worley cellular noise returning (F1, F2 - F1, cellRand)
vec3 worleyCell(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  float f1 = 8.0;
  float f2 = 8.0;
  float cellRand = 0.5;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 g = vec2(float(x), float(y));
      vec2 h = hash22(i + g);
      vec2 r = g + (0.14 + 0.72 * h) - f;
      float d = dot(r, r);
      if (d < f1) {
        f2 = f1;
        f1 = d;
        cellRand = h.x;
      } else if (d < f2) {
        f2 = d;
      }
    }
  }
  f1 = sqrt(f1);
  f2 = sqrt(f2);
  return vec3(f1, f2 - f1, cellRand);
}

layout(location = 0) out vec4 outPaint;
layout(location = 1) out vec4 outState;

void main() {
  vec4 srcP = texture(u_paint, v_uv);
  vec4 srcS = texture(u_state, v_uv);

  vec2 wp = u_simOrigin + gl_FragCoord.xy;
  if (!inSelWorld(wp)) {
    outPaint = srcP;
    outState = srcS;
    return;
  }

  vec2 ap = wp - u_from;
  float proj = dot(ap, u_dir);
  float tSeg = clamp(proj / u_safeDist, 0.0, 1.0);
  vec2 closestSeg = u_from + u_dir * (u_safeDist * tSeg);
  vec2 segRVec = wp - closestSeg;
  float d2 = dot(segRVec, segRVec);

  if (d2 >= u_coarseReachR * u_coarseReachR) {
    outPaint = srcP;
    outState = srcS;
    return;
  }

  // Soft squish expansion under heavy sponge compression
  float squish = clamp(u_pressure * (0.40 + 0.75 * u_pressureCrush), 0.0, 1.0);
  float spreadScale = 1.0 + squish * 0.16;
  float invR = 1.0 / max(2.0, u_radius * spreadScale);

  // Sample swept u_tip silhouette cleanly along u_from -> u_to
  float sMin = max(0.0, proj - u_radius * spreadScale * 1.10);
  float sMax = min(u_safeDist, proj + u_radius * spreadScale * 1.10);
  float sSpan = max(0.0, sMax - sMin);
  int nSteps = max(1, u_nSteps);
  float sStep = sSpan / float(nSteps);

  vec2 dtx0 = wp - (u_from + u_dir * sMin);
  vec2 uv0 = vec2(
    ((dtx0.x * u_rotCos - dtx0.y * u_rotSin) * invR + 1.0) * 0.5,
    ((dtx0.x * u_rotSin + dtx0.y * u_rotCos) * invR + 1.0) * 0.5
  );
  vec2 stepUv = vec2(
    -(u_dir.x * u_rotCos - u_dir.y * u_rotSin) * invR * 0.5 * sStep,
    -(u_dir.x * u_rotSin + u_dir.y * u_rotCos) * invR * 0.5 * sStep
  );

  float maxTipA = 0.0;
  float bumpSum = 0.0;
  float alphaSum = 0.0;
  vec2 curUv = uv0;

  for (int k = 0; k <= 30; k++) {
    if (k > nSteps) break;
    if (curUv.x >= 0.0 && curUv.x <= 1.0 && curUv.y >= 0.0 && curUv.y <= 1.0) {
      vec3 tSamp = texture(u_tip, curUv).rgb;
      if (tSamp.r > 0.015) {
        maxTipA = max(maxTipA, tSamp.r);
        bumpSum += tSamp.g * tSamp.r;
        alphaSum += tSamp.r;
      }
    }
    curUv += stepUv;
  }

  float tipBump = alphaSum > 0.001 ? (bumpSum / alphaSum) : 0.5;
  float radDist = length(segRVec) * invR;
  float cushionRim = smoothstep(1.06, 0.54, radDist);
  float tipCov = clamp(maxTipA * (0.72 + 0.28 * tipBump) * mix(0.68, 1.0, cushionRim), 0.0, 1.0);

  if (tipCov <= 0.006) {
    outPaint = srcP;
    outState = srcS;
    return;
  }

  // Wake convergence rate ONLY (never scales down target deposited paint alpha!)
  float wakeWindow = max(u_radius * 2.2, 24.0);
  bool isSameWake = (u_prevDistTotal > 0.001) && (srcS.b >= 0.0) && ((u_prevDistTotal - srcS.b) <= wakeWindow);
  float stepTravelFrac = (u_prevDistTotal <= 0.001) ? 1.0 : clamp(u_safeDist / max(1.8, u_radius * 0.22), 0.14, 1.0);
  float leadSweep = smoothstep(-u_radius * 0.42, u_safeDist + 0.5, proj);
  float wakeRate = isSameWake
    ? clamp(mix(0.32 * stepTravelFrac, 0.94, leadSweep * (0.45 + 0.55 * stepTravelFrac)), 0.16, 0.96)
    : 1.0;

  // Spatial 6x6 Sponge Belly Reservoir lookup (in brush-local coords + global foam diffusion)
  vec2 locCoord = vec2(
    (segRVec.x * u_rotCos - segRVec.y * u_rotSin) * invR,
    (segRVec.x * u_rotSin + segRVec.y * u_rotCos) * invR
  );
  float strokeSeed = texelFetch(u_clumpTex, ivec2(0, 1), 0).w;

  float gxF = clamp((locCoord.x / 1.68 + 0.5) * float(${SPONGE_GRID_N}) - 0.5, 0.0, float(${SPONGE_GRID_N - 1}));
  float gyF = clamp((locCoord.y / 1.68 + 0.5) * float(${SPONGE_GRID_N}) - 0.5, 0.0, float(${SPONGE_GRID_N - 1}));
  int gx0 = int(floor(gxF));
  int gy0 = int(floor(gyF));
  int gx1 = min(${SPONGE_GRID_N - 1}, gx0 + 1);
  int gy1 = min(${SPONGE_GRID_N - 1}, gy0 + 1);
  float fx = gxF - float(gx0);
  float fy = gyF - float(gy0);

  int bIdx[4] = int[4](
    gy0 * ${SPONGE_GRID_N} + gx0,
    gy0 * ${SPONGE_GRID_N} + gx1,
    gy1 * ${SPONGE_GRID_N} + gx0,
    gy1 * ${SPONGE_GRID_N} + gx1
  );
  float bw[4] = float[4](
    (1.0 - fx) * (1.0 - fy),
    fx * (1.0 - fy),
    (1.0 - fx) * fy,
    fx * fy
  );

  vec4 localBellyWAccum = vec4(0.0);
  vec3 localBellyRAccum = vec3(0.0);
  float localBellyW = 0.0;
  float bellyVol = 0.0;
  float bellyH = 0.0;
  float bellyWet = 0.0;
  float wSum = 0.0;

  for (int b = 0; b < 4; b++) {
    vec4 br = texelFetch(u_reservoir, ivec2(bIdx[b], 0), 0);
    vec4 bz = texelFetch(u_reservoir, ivec2(bIdx[b], 1), 0);
    float cw = bw[b];
    wSum += cw;
    bellyVol += br.a * cw;
    bellyH += bz.r * cw;
    bellyWet += bz.g * cw;
    if (br.a > 0.004) {
      float colW = cw * br.a;
      if (u_physicalMix == 1) {
        MixboxLatent lat = mixboxToLatent(br.rgb);
        localBellyWAccum += lat.w * colW;
        localBellyRAccum += lat.r * colW;
      } else {
        localBellyRAccum += br.rgb * colW;
      }
      localBellyW += colW;
    }
  }
  if (wSum > 0.001) {
    bellyVol /= wSum;
    bellyH /= wSum;
    bellyWet /= wSum;
  }

  // Global sponge mean across loaded zones (capillary sharing across the soft foam face)
  vec4 meanBellyWAccum = vec4(0.0);
  vec3 meanBellyRAccum = vec3(0.0);
  float meanBellyW = 0.0;
  float meanBellyVolSum = 0.0;
  float meanBellyHSum = 0.0;
  float meanBellyWetSum = 0.0;
  float activeZones = 0.0;
  float maxBellyVol = bellyVol;

  for (int i = 0; i < ${SPONGE_ZONES}; i++) {
    vec4 zr = texelFetch(u_reservoir, ivec2(i, 0), 0);
    vec4 zz = texelFetch(u_reservoir, ivec2(i, 1), 0);
    float zw = clamp(texelFetch(u_clumpTex, ivec2(i, 1), 0).x, 0.0, 1.0);
    if (zw > 0.015) {
      activeZones += zw;
      meanBellyVolSum += zr.a * zw;
    }
    maxBellyVol = max(maxBellyVol, zr.a);
    if (zr.a > 0.004) {
      float cw = zr.a * max(0.2, zw);
      if (u_physicalMix == 1) {
        MixboxLatent lat = mixboxToLatent(zr.rgb);
        meanBellyWAccum += lat.w * cw;
        meanBellyRAccum += lat.r * cw;
      } else {
        meanBellyRAccum += zr.rgb * cw;
      }
      meanBellyW += cw;
      meanBellyHSum += max(0.0, zz.r) * cw;
      meanBellyWetSum += clamp(zz.g, 0.0, 1.0) * cw;
    }
  }

  float meanBellyVol = activeZones > 0.01 ? clamp(meanBellyVolSum / activeZones, 0.0, 1.0) : bellyVol;
  float meanBellyH = meanBellyW > 0.004 ? (meanBellyHSum / meanBellyW) : bellyH;
  float meanBellyWet = meanBellyW > 0.004 ? (meanBellyWetSum / meanBellyW) : bellyWet;

  vec3 bellyCol = vec3(0.0);
  bool hasBellyPaint = (localBellyW > 0.001) || (meanBellyW > 0.004);
  if (localBellyW > 0.001) {
    float invLB = 1.0 / localBellyW;
    bellyCol = (u_physicalMix == 1)
      ? mixboxFromAccum(localBellyWAccum, localBellyRAccum, invLB)
      : clamp(localBellyRAccum * invLB, 0.0, 1.0);
  }
  if (meanBellyW > 0.004) {
    float invMB = 1.0 / meanBellyW;
    vec3 gCol = (u_physicalMix == 1)
      ? mixboxFromAccum(meanBellyWAccum, meanBellyRAccum, invMB)
      : clamp(meanBellyRAccum * invMB, 0.0, 1.0);
    if (localBellyW <= 0.001) {
      bellyCol = gCol;
    } else {
      float dampMix = clamp(0.18 + 0.48 * u_viscosity, 0.18, 0.66);
      bellyCol = mixPaintCol(bellyCol, gCol, dampMix, u_physicalMix);
    }
  }

  float dampness = clamp(u_viscosity, 0.0, 1.0);
  float wickReach = mix(0.28, 0.64, dampness);
  float effBellyVol = clamp(mix(bellyVol, max(bellyVol, meanBellyVol), wickReach), 0.0, 1.0);
  float effBellyH = mix(bellyH, max(bellyH, meanBellyH), wickReach);
  float effBellyWet = mix(bellyWet, max(bellyWet, meanBellyWet), wickReach);

  // Motion & drag classification
  float strokeMotion = clamp(u_prevDistTotal / max(3.5, u_radius * 0.22), 0.0, 1.0);
  float moveActive = smoothstep(0.02, 0.35, u_safeDist);
  float dragWeight = max(strokeMotion, moveActive * 0.65);

  // World-coherent Organic Open-Cell Sea-Sponge Foam Structure:
  // Eliminates discrete u_to pointer-step horizontal/vertical banding while keeping natural
  // porous sponge mottling across empty canvas and soft homogenization over paint.
  float cellPx = clamp((u_radius * 1.85) / max(4.0, u_poreDensity * 0.45), 3.2, 34.0);
  vec2 rotWp = vec2(
    wp.x * u_rotCos - wp.y * u_rotSin,
    wp.x * u_rotSin + wp.y * u_rotCos
  ) / cellPx;
  vec2 organicWarp = vec2(
    sin(rotWp.y * 1.37 + strokeSeed * 3.11) + 0.5 * cos(rotWp.x * 0.83 - strokeSeed * 1.73),
    cos(rotWp.x * 1.29 - strokeSeed * 2.47) + 0.5 * sin(rotWp.y * 0.91 + strokeSeed * 4.19)
  ) * 0.22;
  vec2 spongeCoord = rotWp + organicWarp + vec2(strokeSeed * 17.31, fract(strokeSeed * 1.6180339) * 23.17);

  vec3 cMacro = worleyCell(spongeCoord);
  vec3 cMicro = worleyCell(spongeCoord * 2.35 + vec2(5.2, 8.7));

  // Wall balance (u_wallBalance 0.25..2.5): higher = thicker plush foam septa, lower = lacy sea-sponge holes
  float wallBias = clamp((u_wallBalance - 0.25) / 2.25, 0.0, 1.0);
  float holeRadius = mix(0.54, 0.22, wallBias) * (0.78 + 0.38 * cMacro.z);
  holeRadius *= mix(1.0, 0.40, squish * 0.85);
  float rimSoft = mix(0.16, 0.30, dampness);

  // Cellular septa walls + radial open pores
  float ridgeWall = 1.0 - smoothstep(0.02, mix(0.20, 0.50, max(wallBias, squish * 0.7)), cMacro.y);
  float discMatrix = smoothstep(holeRadius - rimSoft, holeRadius + rimSoft, cMacro.x);
  float macroMatrix = max(ridgeWall * mix(0.76, 1.0, squish), discMatrix);

  // Secondary micro-pores pierced inside thicker walls
  float microHoleR = mix(0.35, 0.14, wallBias) * mix(1.0, 0.30, squish);
  float microMatrix = smoothstep(microHoleR - 0.10, microHoleR + 0.12, cMicro.x);
  float rawFoam = macroMatrix * mix(0.48, 1.0, microMatrix);

  // Dabbing gives crisp porous sea-sponge stipple; dragging raises contact floor into a soft porous knife veil
  float dabFloor = mix(0.08, 0.72, squish * 0.85);
  float moveFloor = mix(0.46, 0.92, max(squish * 0.85, dampness * 0.65));
  float poreFloor = mix(dabFloor, moveFloor, dragWeight);
  float poreShape = mix(poreFloor, 1.0, rawFoam);
  float poreMask = mix(1.0, poreShape, clamp(u_poreContrast, 0.0, 1.0));

  float blendSupply = u_strokeOpacity * (u_paintSupply <= 0.001 ? 0.0 : (0.14 + 0.86 * u_paintSupply));
  float contactW = clamp(tipCov * poreMask * blendSupply, 0.0, 1.0);

  // Soft-knife upstream drag: pulls paint forward along stroke direction smoothly
  float wallGrip = mix(0.48, 1.0, rawFoam) * mix(0.60, 1.0, poreMask);
  float pushReach = clamp(
    max(1.8, u_radius * 0.22) * (0.45 + 0.55 * squish) * (0.38 + 0.62 * dampness) * wallGrip * dragWeight,
    0.0,
    min(14.0, u_radius * 0.36)
  );
  vec2 uPerp = vec2(-u_dir.y, u_dir.x);
  float cellSwirl = (cMacro.z - 0.5) * 1.6 * (1.0 - squish * 0.68) * clamp(u_poreContrast, 0.10, 1.0);
  vec2 pullVec = u_dir * pushReach + uPerp * (cellSwirl * pushReach * 0.28);

  vec2 advUv1 = clamp(v_uv - pullVec * 0.50 * u_texel, u_uvClamp.xy, u_uvClamp.zw);
  vec2 advUv2 = clamp(v_uv - pullVec * u_texel, u_uvClamp.xy, u_uvClamp.zw);
  if (!inSelWorld(u_simOrigin + advUv1 * 1024.0)) advUv1 = v_uv;
  if (!inSelWorld(u_simOrigin + advUv2 * 1024.0)) advUv2 = advUv1;
  vec4 pAdv1 = texture(u_paint, advUv1);
  vec4 pAdv2 = texture(u_paint, advUv2);
  vec4 sAdv1 = texture(u_state, advUv1);
  vec4 sAdv2 = texture(u_state, advUv2);
  vec4 advP = mixPremulPaint(pAdv1, pAdv2, 0.45, u_physicalMix);
  float advH = (u_stackHeight == 1) ? mix(max(0.0, sAdv1.r), max(0.0, sAdv2.r), 0.45) : 0.0;
  float advWet = mix(clamp(sAdv1.g, 0.0, 1.0), clamp(sAdv2.g, 0.0, 1.0), 0.45);

  // Broad 12-tap dual-ring isotropic neighborhood averaging (smoothly averages colors, edges & height)
  float mixRadius = clamp(u_radius * mix(0.13, 0.32, dampness) * (0.76 + 0.32 * squish), 2.0, 18.0);
  vec2 tapCenter = clamp(v_uv - pullVec * 0.38 * u_texel, u_uvClamp.xy, u_uvClamp.zw);
  if (!inSelWorld(u_simOrigin + tapCenter * 1024.0)) tapCenter = v_uv;

  vec2 offs[12] = vec2[12](
    vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0),
    vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0),
    vec2(0.7071, 0.7071), vec2(-0.7071, 0.7071), vec2(0.7071, -0.7071), vec2(-0.7071, -0.7071)
  );

  vec4 nbWAccum = vec4(0.0);
  vec3 nbRAccum = vec3(0.0);
  float nbColW = 0.0;
  float nbAlphaSum = 0.0;
  float nbHSum = 0.0;
  float nbWetSum = 0.0;
  float nbCount = 0.0;

  if (srcP.a > 0.012) {
    vec3 sc = clamp(srcP.rgb / srcP.a, 0.0, 1.0);
    float cw = srcP.a * smoothstep(0.010, 0.08, srcP.a) * 0.80;
    if (u_physicalMix == 1) {
      MixboxLatent lat = mixboxToLatent(sc);
      nbWAccum += lat.w * cw;
      nbRAccum += lat.r * cw;
    } else {
      nbRAccum += sc * cw;
    }
    nbColW += cw;
    nbAlphaSum += srcP.a * 0.80;
    if (u_stackHeight == 1) nbHSum += max(0.0, srcS.r) * 0.80;
    nbWetSum += clamp(srcS.g, 0.0, 1.0) * 0.80;
    nbCount += 0.80;
  } else {
    nbCount += 0.80;
  }

  for (int i = 0; i < 12; i++) {
    float ringScale = (i < 4) ? 0.48 : 1.0;
    float rwTap = (i < 4) ? 1.0 : 0.72;
    vec2 nUv = clamp(tapCenter + offs[i] * (mixRadius * ringScale) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
    if (!inSelWorld(u_simOrigin + nUv * 1024.0)) continue;
    vec4 np = texture(u_paint, nUv);
    vec4 ns = texture(u_state, nUv);
    nbCount += rwTap;
    nbAlphaSum += np.a * rwTap;
    if (u_stackHeight == 1) nbHSum += max(0.0, ns.r) * rwTap;
    nbWetSum += clamp(ns.g, 0.0, 1.0) * rwTap;
    if (np.a > 0.012) {
      vec3 nc = clamp(np.rgb / np.a, 0.0, 1.0);
      float cw = np.a * smoothstep(0.010, 0.08, np.a) * rwTap;
      if (u_physicalMix == 1) {
        MixboxLatent lat = mixboxToLatent(nc);
        nbWAccum += lat.w * cw;
        nbRAccum += lat.r * cw;
      } else {
        nbRAccum += nc * cw;
      }
      nbColW += cw;
    }
  }

  float nbAvgA = nbCount > 0.001 ? clamp(nbAlphaSum / nbCount, 0.0, 1.0) : srcP.a;
  float nbAvgH = nbCount > 0.001 ? max(0.0, nbHSum / nbCount) : max(0.0, srcS.r);
  float nbAvgWet = nbCount > 0.001 ? clamp(nbWetSum / nbCount, 0.0, 1.0) : srcS.g;

  if (srcP.a <= 0.002 && nbAvgA <= 0.002 && advP.a <= 0.002 && effBellyVol <= 0.003 && maxBellyVol <= 0.003) {
    outPaint = srcP;
    outState = srcS;
    return;
  }

  // Paper / surface tooth interaction & progressive height shielding
  float srcH = (u_stackHeight == 1) ? max(0.0, srcS.r) : 0.0;
  float existH = max(srcH, max(nbAvgH, advH) * 0.85);
  float shieldBias = smoothstep(0.0, 0.12, u_heightShield);
  float sealFloor = mix(0.28, 0.06, u_heightShield);
  float sealTop = mix(4.2, 0.72, u_heightShield) * (0.82 + 0.26 * u_surfRelief);
  float surfExpose = 1.0 - smoothstep(sealFloor, sealTop, existH) * shieldBias;

  vec4 surf = (u_hasSurface == 1)
    ? sampleSurfaceMapBiome(u_surfaceMap, wp, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix)
    : vec4(0.5, 0.5, 0.5, 0.0);
  float sHeight = surf.r;
  float sCavity = surf.a;
  float resistVal = (u_hasSurface == 1) ? clamp(u_surfResist, 0.0, 1.0) : 0.45;
  float toothSig = clamp(sHeight * 0.84 + (1.0 - sCavity) * 0.16, 0.0, 1.0);
  float toothPass = smoothstep(mix(0.48, 0.08, squish), mix(0.86, 0.54, squish), toothSig);
  float toothCatch = (u_hasSurface == 1)
    ? mix(1.0, mix(0.28, 1.0, toothPass), clamp(resistVal * u_surfToothWeight * surfExpose, 0.0, 0.90))
    : 1.0;

  float effContact = clamp(contactW * toothCatch, 0.0, 1.0);

  // Fuse dragged upstream foam paint (advP), local radial average (nbCol), and carried sponge belly color
  bool hasNbCol = (nbColW > 0.002) || (srcP.a > 0.012);
  vec3 nbCol = bellyCol;
  if (nbColW > 0.002) {
    float invNbW = 1.0 / nbColW;
    nbCol = (u_physicalMix == 1)
      ? mixboxFromAccum(nbWAccum, nbRAccum, invNbW)
      : clamp(nbRAccum * invNbW, 0.0, 1.0);
  } else if (srcP.a > 0.012) {
    nbCol = clamp(srcP.rgb / srcP.a, 0.0, 1.0);
  }
  float advShare = clamp(dragWeight * (0.44 + 0.36 * rawFoam) * (0.55 + 0.45 * squish), 0.0, 0.78);
  if (advP.a > 0.012) {
    vec3 advCol = clamp(advP.rgb / advP.a, 0.0, 1.0);
    float advTrust = smoothstep(0.010, 0.06, advP.a);
    if (hasNbCol) {
      nbCol = mixPaintCol(nbCol, advCol, advShare * advTrust, u_physicalMix);
    } else if (hasBellyPaint && effBellyVol > 0.004) {
      nbCol = mixPaintCol(bellyCol, advCol, advShare * advTrust, u_physicalMix);
    } else {
      nbCol = advCol;
    }
  }

  float bellyRatio = (hasBellyPaint && effBellyVol > 0.004)
    ? clamp(u_pickupRatio * (0.34 + 0.62 * effBellyVol) * (0.52 + 0.48 * squish), 0.0, 0.85)
    : 0.0;
  float canvasColorTrust = smoothstep(0.005, 0.08, max(nbColW, advP.a));
  vec3 targetCol = (hasBellyPaint && effBellyVol > 0.004)
    ? mixPaintCol(nbCol, bellyCol, mix(1.0, bellyRatio, canvasColorTrust), u_physicalMix)
    : nbCol;

  // Soft-knife homogenization rate + gentle carried belly film target for empty canvas distribution
  float homogenizeRate = clamp(effContact * wakeRate * (0.38 + 0.56 * dampness) * (0.62 + 0.38 * squish), 0.0, 0.92);
  float bellyStrength = smoothstep(0.005, 0.055, effBellyVol) * mix(0.28, 0.90, pow(effBellyVol, 0.62));
  float softKnifeFilm = bellyStrength * (0.58 + 0.42 * max(u_pressure, squish)) * (0.45 + 0.55 * u_pickupRatio);
  float movedSrcA = mix(nbAvgA, max(nbAvgA, advP.a), advShare);
  float dragEdgeCarry = clamp(movedSrcA * (0.48 + 0.46 * max(dampness, dragWeight * 0.55)), 0.0, 0.88);
  float targetCoatA = clamp(max(softKnifeFilm, dragEdgeCarry) * effContact, 0.0, 0.94);

  vec4 finalP = srcP;
  if (u_alphaLock == 1) {
    if (srcP.a > 0.002) {
      vec3 curCol = clamp(srcP.rgb / srcP.a, 0.0, 1.0);
      vec3 outC = mixPaintCol(curCol, targetCol, homogenizeRate, u_physicalMix);
      finalP = vec4(clamp(outC, 0.0, 1.0) * srcP.a, srcP.a);
    }
  } else if (srcP.a < targetCoatA) {
    // Gently distribute carried paint onto empty/thin canvas cleanly (zero wakeW starvation & zero white alpha bleed)
    float coatRate = clamp(mix(0.32, 0.88, wakeRate) * (0.48 + 0.52 * effContact), 0.10, 0.94);
    float outA = clamp(mix(srcP.a, targetCoatA, coatRate), 0.0, 0.96);
    vec3 outC = targetCol;
    if (srcP.a > 0.015) {
      vec3 srcCol = clamp(srcP.rgb / srcP.a, 0.0, 1.0);
      float srcTrust = smoothstep(0.012, 0.08, srcP.a);
      float colTransfer = clamp(max(homogenizeRate, (outA - srcP.a * 0.5) / max(outA, 0.001)), 0.0, 0.96);
      outC = mixPaintCol(srcCol, targetCol, mix(1.0, colTransfer, srcTrust), u_physicalMix);
    }
    finalP = outA > 0.002 ? vec4(clamp(outC, 0.0, 1.0) * outA, outA) : vec4(0.0);
  } else {
    // Soften & average existing painted areas while preserving solid paint body
    float eqA = mix(srcP.a, max(movedSrcA, targetCoatA), clamp(effContact * wakeRate * (0.22 + 0.34 * dampness), 0.0, 0.52));
    float bodyHold = srcP.a * mix(0.84, 0.99, clamp(effBellyVol + smoothstep(0.04, 0.35, existH), 0.0, 1.0));
    float outA = clamp(max(eqA, max(bodyHold, targetCoatA)), 0.0, 1.0);
    vec3 srcCol = clamp(srcP.rgb / srcP.a, 0.0, 1.0);
    vec3 outC = mixPaintCol(srcCol, targetCol, homogenizeRate, u_physicalMix);
    finalP = vec4(clamp(outC, 0.0, 1.0) * outA, outA);
  }

  // Impasto Relief Behavior (-50% Flatten/Blot .. 0% Push & Smooth .. +50% Cellular Stipple Peaks)
  float nextH = 0.0;
  if (u_stackHeight == 1 && finalP.a > 0.002) {
    float movedH = mix(nbAvgH, advH, advShare * 0.75);
    float safeBellyH = min(effBellyH * 0.72, finalP.a * 1.45);
    float carryH = mix(movedH, max(movedH, safeBellyH), clamp(bellyRatio * 0.72, 0.0, 0.78));
    float eqH = mix(srcH, carryH, clamp(effContact * wakeRate * (0.40 + 0.45 * max(dampness, dragWeight * 0.40)), 0.0, 0.84));

    float wallPeak = (rawFoam - 0.52) * 2.0;
    float stippleDepth = clamp(u_poreDepth, 0.0, 1.0);
    float poreHMod = tipCov * wakeRate * toothCatch;
    float baseDab = (eqH > 0.04)
      ? (wallPeak * stippleDepth * 0.10 * poreHMod * min(1.0, eqH * 0.35) * (1.0 - dragWeight * 0.85))
      : 0.0;

    // Rescale ±50% slider to previous ±10% max strength (0.20) with a smooth ease-in slope at ±1%..±10%
    float reliefMag = clamp(abs(u_impasto), 0.0, 1.0);
    float reliefCurve = pow(reliefMag, 1.75) * 0.20;
    float reliefBlend = clamp(reliefCurve / 0.20, 0.0, 1.0);

    if (u_impasto < -0.005) {
      float blotW = clamp(effContact * wakeRate * reliefCurve * (0.45 + 0.55 * squish), 0.0, 0.90);
      float dimple = baseDab * (1.0 - reliefBlend * 0.78);
      nextH = max(0.0, eqH * (1.0 - blotW) + dimple);
    } else if (u_impasto > 0.005) {
      float liftAmp = reliefCurve * (0.55 + 2.15 * max(0.20, stippleDepth)) * (0.45 + 0.55 * clamp(finalP.a, 0.0, 1.0));
      float dabGate = mix(1.0, 0.48, dragWeight * 0.70);
      float peakDelta = max(0.0, wallPeak + 0.25) * liftAmp * poreHMod * dabGate;
      float poreIndent = min(0.0, wallPeak) * stippleDepth * 0.28 * reliefBlend * min(1.0, eqH * 0.5) * poreHMod * dabGate;
      nextH = max(0.0, eqH + baseDab * (1.0 - reliefBlend) + peakDelta + poreIndent);
    } else {
      nextH = max(0.0, eqH + baseDab);
    }
  }

  float prevWet = (srcS.b < -150000.0) ? 0.0 : clamp(srcS.g, 0.0, 1.0);
  float carryWet = mix(mix(nbAvgWet, advWet, advShare * 0.65), effBellyWet, bellyRatio * 0.65);
  float dampWetFloor = clamp(dampness * 0.52 * max(effBellyVol, smoothstep(0.05, 0.5, movedSrcA)), 0.0, 0.72);
  float nextWet = finalP.a > 0.002
    ? clamp(mix(prevWet, max(carryWet, dampWetFloor), effContact * wakeRate * 0.68), 0.0, 1.0)
    : 0.0;
  if (nextH <= 0.004 && prevWet <= 0.004 && u_impasto <= 0.02) {
    nextWet *= 0.35;
  }

  bool wasBlank = (srcP.a <= 0.015 && srcH <= 0.002) || (srcS.b >= 0.0 && srcS.a < -0.5);
  bool didTouch = (effContact > 0.004 && finalP.a > 0.002) || (finalP.a > srcP.a + 0.002);
  float outDist = didTouch ? u_prevDistTotal : srcS.b;
  float outReserve = wasBlank
    ? (didTouch ? -1.0 : srcS.a)
    : (didTouch ? max(srcS.b < -50000.0 ? max(srcP.a, nextH) : max(0.0, srcS.a), 0.02) : srcS.a);

  outPaint = finalP;
  outState = vec4(clamp(nextH, 0.0, ${MAX_HEIGHT.toFixed(1)}), nextWet, outDist, outReserve);
}
`;

// ---------------------------------------------------------------------------
// Live Porous Sponge Preview Canvas Renderer
// ---------------------------------------------------------------------------
function hash2dJs(x, y) {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

export function renderSpongePreviewCanvas(ctx, w, h, engine, spongeState, oilSettings) {
  const tip = engine?.brush?.tip || null;
  const cx = w * 0.5;
  const cy = h * 0.5;
  const maxR = w * 0.36;

  // Determine tip mask silhouette in preview space
  const rotRad = ((oilSettings.tipAngle || 0) * Math.PI) / 180;
  let maskData = null;
  if (tip && tip.width > 0 && tip.height > 0) {
    const tmp = document.createElement('canvas');
    tmp.width = w;
    tmp.height = h;
    const tctx = tmp.getContext('2d', { willReadFrequently: true });
    if (tctx) {
      tctx.translate(cx, cy);
      tctx.rotate(rotRad);
      const drawS = w * 0.76;
      tctx.drawImage(tip, -drawS * 0.5, -drawS * 0.5, drawS, drawS);
      maskData = tctx.getImageData(0, 0, w, h).data;
    }
  }

  const poreDensity = Math.max(8, Math.min(48, oilSettings.clumps ?? 24));
  const squish = Math.max(0, Math.min(1, (oilSettings.pressureCrush ?? 60) / 100));
  const contrast = Math.max(0, Math.min(1, (oilSettings.hairContrast ?? 55) / 100));
  const avgLoad = Math.max(0, Math.min(1, spongeState?.avgLoad ?? 0));
  const pickCol = spongeState?.pickupColor || null;

  // Natural unbleached sponge buff mixed with any absorbed pigment
  const baseR = pickCol ? Math.round(226 * (1 - avgLoad * 0.78) + pickCol.r * (avgLoad * 0.78)) : 226;
  const baseG = pickCol ? Math.round(204 * (1 - avgLoad * 0.78) + pickCol.g * (avgLoad * 0.78)) : 204;
  const baseB = pickCol ? Math.round(148 * (1 - avgLoad * 0.78) + pickCol.b * (avgLoad * 0.78)) : 148;

  const img = ctx.getImageData(0, 0, w, h);
  const data = img.data;
  const cellScale = Math.max(4.5, (w * 0.72) / (poreDensity * 0.36));

  for (let py = 0; py < h; py++) {
    for (let px = 0; px < w; px++) {
      const i4 = (py * w + px) * 4;
      let cov = 0;
      if (maskData) {
        cov = maskData[i4 + 3] / 255;
      } else {
        const dx = (px - cx) / maxR;
        const dy = (py - cy) / maxR;
        const d = Math.hypot(dx, dy);
        cov = d >= 1 ? 0 : Math.min(1, (1 - d) * 3.2);
      }
      if (cov <= 0.05) continue;

      // Quick 2D cellular sponge pore test for preview
      const sx = px / cellScale;
      const sy = py / cellScale;
      const ix = Math.floor(sx);
      const iy = Math.floor(sy);
      const fx = sx - ix;
      const fy = sy - iy;
      let f1 = 9.0;
      let cellId = 0.5;
      for (let oy = -1; oy <= 1; oy++) {
        for (let ox = -1; ox <= 1; ox++) {
          const rx = ox + 0.18 + 0.64 * hash2dJs(ix + ox, iy + oy) - fx;
          const ry = oy + 0.18 + 0.64 * hash2dJs(ix + ox + 19.3, iy + oy + 7.1) - fy;
          const d = Math.hypot(rx, ry);
          if (d < f1) {
            f1 = d;
            cellId = hash2dJs(ix + ox + 3.7, iy + oy + 11.9);
          }
        }
      }

      const holeR = (0.28 + 0.16 * cellId) * (1.0 - squish * 0.45);
      const isPore = f1 < holeR;
      const shade = isPore
        ? (1.0 - contrast * (0.45 + 0.25 * (1.0 - f1 / Math.max(0.05, holeR))))
        : (0.94 + 0.08 * hash2dJs(px * 0.7, py * 0.7));

      const rCol = Math.max(0, Math.min(255, Math.round(baseR * shade)));
      const gCol = Math.max(0, Math.min(255, Math.round(baseG * shade)));
      const bCol = Math.max(0, Math.min(255, Math.round(baseB * shade)));

      data[i4] = Math.round(data[i4] * (1 - cov) + rCol * cov);
      data[i4 + 1] = Math.round(data[i4 + 1] * (1 - cov) + gCol * cov);
      data[i4 + 2] = Math.round(data[i4 + 2] * (1 - cov) + bCol * cov);
      data[i4 + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

// ---------------------------------------------------------------------------
// CPU Canvas2D Fallback for Sponge Blender (when WebGL2 Float FBO unavailable)
// ---------------------------------------------------------------------------
export function runCpuSpongeFallbackStep(engine, to, radius, opacity, pressureCrush, poreContrast) {
  if (!engine) return;
  const r = Math.max(3, Math.ceil(radius));
  const minX = Math.floor(to.x - r);
  const minY = Math.floor(to.y - r);
  const maxX = Math.ceil(to.x + r);
  const maxY = Math.ceil(to.y + r);
  const sCX = engine.isStatic ? 0 : Math.floor(minX / engine.chunkSize);
  const eCX = engine.isStatic ? 0 : Math.floor(maxX / engine.chunkSize);
  const sCY = engine.isStatic ? 0 : Math.floor(minY / engine.chunkSize);
  const eCY = engine.isStatic ? 0 : Math.floor(maxY / engine.chunkSize);
  const layer = engine.activeLayer;

  // Simple spatial neighborhood average blur + porous stipple mask inside brush disc
  const mixRate = Math.max(0.08, Math.min(0.65, opacity * (0.35 + 0.5 * pressureCrush)));

  for (let cx = sCX; cx <= eCX; cx++) {
    for (let cy = sCY; cy <= eCY; cy++) {
      const chunk = engine._getChunk(cx, cy);
      if (!chunk || !chunk.ctxs || !chunk.ctxs[layer]) continue;
      backupChunkLayer(engine, chunk, `${cx},${cy}`, { layer, dirtyIsEmpty: false });
      const ctx = chunk.ctxs[layer];
      const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
      const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;

      const x0 = Math.max(0, Math.floor(minX - lx));
      const y0 = Math.max(0, Math.floor(minY - ly));
      const x1 = Math.min(chunk.width, Math.ceil(maxX - lx));
      const y1 = Math.min(chunk.height, Math.ceil(maxY - ly));
      const bw = x1 - x0;
      const bh = y1 - y0;
      if (bw <= 2 || bh <= 2) continue;

      const img = ctx.getImageData(x0, y0, bw, bh);
      const src = new Uint8ClampedArray(img.data);
      const dst = img.data;
      const step = Math.max(1, Math.min(3, Math.floor(r * 0.18)));

      for (let py = 0; py < bh; py++) {
        const wy = y0 + py + ly;
        const dy = wy - to.y;
        for (let px = 0; px < bw; px++) {
          const wx = x0 + px + lx;
          const dx = wx - to.x;
          const dist = Math.hypot(dx, dy);
          if (dist >= r) continue;

          const fall = 1.0 - dist / r;
          const h = hash2dJs(Math.floor(wx / 3), Math.floor(wy / 3));
          const pore = 1.0 - poreContrast * (h > 0.65 ? 0.85 : 0.0);
          const w = fall * pore * mixRate;
          if (w <= 0.01) continue;

          let accR = 0;
          let accG = 0;
          let accB = 0;
          let accA = 0;
          let cnt = 0;
          for (let oy = -step; oy <= step; oy += step) {
            const sy = Math.max(0, Math.min(bh - 1, py + oy));
            for (let ox = -step; ox <= step; ox += step) {
              const sx = Math.max(0, Math.min(bw - 1, px + ox));
              const sp4 = (sy * bw + sx) * 4;
              const a = src[sp4 + 3];
              accR += src[sp4] * a;
              accG += src[sp4 + 1] * a;
              accB += src[sp4 + 2] * a;
              accA += a;
              cnt++;
            }
          }
          if (accA > 0) {
            const avgR = accR / accA;
            const avgG = accG / accA;
            const avgB = accB / accA;
            const avgA = accA / cnt;
            const dp4 = (py * bw + px) * 4;
            dst[dp4] = Math.round(src[dp4] * (1 - w) + avgR * w);
            dst[dp4 + 1] = Math.round(src[dp4 + 1] * (1 - w) + avgG * w);
            dst[dp4 + 2] = Math.round(src[dp4 + 2] * (1 - w) + avgB * w);
            dst[dp4 + 3] = Math.round(src[dp4 + 3] * (1 - w * 0.5) + avgA * (w * 0.5));
          }
        }
      }
      ctx.putImageData(img, x0, y0);
      if (chunk.isEmpty) chunk.isEmpty[layer] = false;
      engine._markDirty(`${cx},${cy}`, layer, false);
    }
  }
}
