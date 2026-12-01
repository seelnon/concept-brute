/**
 * Non-Newtonian Bingham Plastic 2.5D Heightfield Oil Paint & Spatula GPU Engine
 *
 * Physics & Shading Architecture:
 * - Zero Navier-Stokes spread: paint freezes rigidly outside active bristle / blade contact (yield stress).
 * - Sparse 256x256 GPU pooled tiles (paint RGBA8 unlit + state RGBA16F) paired with a compact persistent
 *   per-layer passive archive (unlit RGBA8 + 16-bit packed heightfield) so impasto height stacks cleanly
 *   across strokes and supports Spatula / Blender / Scraper sculpting + Undo/Redo.
 * - Tracked Deformable Bristle Clumps (up to 48 clumps in RGBA32F data texture + 48x1 RGBA16F per-clump
 *   pigment & paint-volume reservoir): lateral clumps pick up & deposit independent colors.
 * - Volume displacement & furrowing: bristles carve furrows, displace displaced paint laterally to
 *   inter-clump impasto ridges, and obey the Artist Pressure Curve (light pressure = narrow tall peaks;
 *   heavy pressure = splayed flattening + deep surface pore intrusion).
 * - Spatula / Palette Knife mode interprets tip grayscale luminance + alpha as 3D blade verticality,
 *   scraping, shearing, and piling crisp beveled impasto ridges without wiping out stacked thickness.
 */

import { backupChunkLayer } from '../engine/backupPool.js';
import { GLSL_RYB_MIX } from '../colorUtils.js';
import { GLSL_SURFACE_BIOME_SAMPLER, getDummySurfaceArrayTex } from '../engine/canvasSurfaceGpu.js';
import { doesBoxIntersectSelection, applySelectionMaskToCtx } from './selection.js';
import {
  ensureSpecSync,
  ensureSpecsSync,
  compileSpecsAsync,
  yieldBrowserSlice,
  cleanupPendingProgs
} from '../engine/shaderCompiler.js';

const TILE_SIZE = 256;
const WORK_SIZE = 1024;
const MAX_CLUMPS = 48;
const MAX_POOL_TILES = 48;
const MAX_HEIGHT = 64.0;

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

const SEED_HEIGHT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_paint;
out vec4 outState;
void main() {
  vec4 p = texture(u_paint, v_uv);
  float h = p.a > 0.02 ? (p.a * 1.6) : 0.0;
  float wet = p.a > 0.02 ? (0.08 * p.a) : 0.0;
  outState = vec4(h, wet, -200000.0, 0.0);
}
`;

const PACK_STATE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_state;
out vec4 outPacked;
void main() {
  vec4 st = texture(u_state, v_uv);
  float hNorm = clamp(st.r / ${MAX_HEIGHT.toFixed(1)}, 0.0, 1.0);
  float hScaled = floor(hNorm * 65535.0 + 0.5);
  float hi = floor(hScaled / 256.0);
  float lo = hScaled - hi * 256.0;
  float wet = clamp(st.g, 0.0, 1.0);
  outPacked = vec4(hi / 255.0, lo / 255.0, wet, 1.0);
}
`;

const UNPACK_STATE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_packed;
out vec4 outState;
void main() {
  vec4 pk = texture(u_packed, v_uv);
  float hi = floor(pk.r * 255.0 + 0.5);
  float lo = floor(pk.g * 255.0 + 0.5);
  float h = ((hi * 256.0 + lo) / 65535.0) * ${MAX_HEIGHT.toFixed(1)};
  outState = vec4(h, pk.b, -100000.0, 0.0);
}
`;

// Per-Clump / Blade-Slot Mass-Conserving Pickup & Reservoir Shader (48 x 1 RGBA16F)
const OIL_PICKUP_FS = `#version 300 es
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
uniform int u_mode; // 0=oil, 1=spatula, 2=blender, 3=scraper
uniform float u_pickupRatio;
uniform float u_viscosity;
uniform float u_pressure;
uniform float u_pressureCrush;
uniform float u_impasto;
uniform float u_depleteStep;
uniform int u_depleteEnabled;
uniform int u_physicalMix;
uniform int u_stackHeight;
uniform int u_hasSelMask;
uniform vec4 u_selMaskRect;
uniform vec3 u_tubeColor;
uniform vec3 u_prevTubeColor;
uniform vec2 u_to;
uniform float u_radius;
uniform float u_safeDist;
uniform float u_prevDistTotal;
uniform float u_stepJitter;

${GLSL_RYB_MIX}

bool inSelWorld(vec2 wp) {
  if (u_hasSelMask == 0) return true;
  vec2 mUv = (wp - u_selMaskRect.xy) / u_selMaskRect.zw;
  if (mUv.x < 0.0 || mUv.x > 1.0 || mUv.y < 0.0 || mUv.y > 1.0) return false;
  return texture(u_selMask, mUv).a >= 0.5;
}

float sampleBladeMaxZ(vec2 wp, float wakeSpan) {
  if (!inSelWorld(wp)) return 0.0;
  if (u_stackHeight == 0) return 0.0;
  vec2 wUv = clamp((wp - u_workOrigin) / u_workSize, u_uvClamp.xy, u_uvClamp.zw);
  vec4 st = texture(u_state, wUv);
  if (st.b >= 0.0 && st.a < -0.5) return 0.0; // knife-deposited carry on blank canvas never inflates localMaxZ
  bool isMyWake = (u_prevDistTotal > 0.001) && (st.b >= 0.0) && (u_prevDistTotal >= st.b) && ((u_prevDistTotal - st.b) <= wakeSpan);
  if (isMyWake && st.a > 0.0) return st.a;
  return max(0.0, st.r);
}

out vec4 outRes;

void main() {
  int idx = int(gl_FragCoord.x);
  int row = int(gl_FragCoord.y);
  if (idx < 0 || idx >= u_clumpCount) {
    outRes = (row == 1 || u_mode == 1 || u_mode == 2 || u_mode == 3) ? vec4(0.0) : vec4(u_tubeColor, 0.0);
    return;
  }

  vec4 prev = texelFetch(u_reservoirPrev, ivec2(idx, 0), 0);
  vec3 resCol = prev.rgb;
  float resVol = clamp(prev.a, 0.0, 1.0);
  if (u_mode == 1 && resVol <= 0.004) {
    resCol = vec3(0.0);
    resVol = 0.0;
  }
  vec4 prevZState = texelFetch(u_reservoirPrev, ivec2(idx, 1), 0);
  float resZ = max(0.0, prevZState.r);
  float resWet = clamp(prevZState.g, 0.0, 1.0);
  float resContam = clamp(prevZState.b, 0.0, 1.0);

  if (u_mode == 0 && resVol > 0.004) {
    if (resContam < 0.02) {
      resCol = mix(resCol, u_tubeColor, smoothstep(0.004, 0.05, resVol));
    } else {
      resCol = clamp(resCol + (u_tubeColor - u_prevTubeColor) * (1.0 - resContam * 0.65) * smoothstep(0.02, 0.35, resVol), 0.0, 1.0);
    }
  }

  vec4 c0 = texelFetch(u_clumpTex, ivec2(idx, 0), 0);
  vec4 c1 = texelFetch(u_clumpTex, ivec2(idx, 1), 0);
  vec2 sampleCenter = c0.zw;
  float probeR = (u_mode == 1) ? clamp(u_radius * 0.08, 1.0, 3.2) : max(1.5, c1.x * 0.55);

  vec3 pickAccum = vec3(0.0);
  float pickLuma = 0.0;
  float pickW = 0.0;
  float pickA = 0.0;
  float pickH = 0.0;
  float pickWet = 0.0;
  float pickExcessH = 0.0;
  float pickDeficitH = 0.0;
  float sampleCount = 0.0;

  float knifeWakeSpan = max(u_radius * 2.5, 32.0);
  float localMaxZ = 0.0;
  if (u_mode == 1) {
    for (int j = 0; j < ${MAX_CLUMPS}; j++) {
      if (j >= u_clumpCount) break;
      vec2 sp = texelFetch(u_clumpTex, ivec2(j, 0), 0).zw;
      localMaxZ = max(localMaxZ, sampleBladeMaxZ(sp, knifeWakeSpan));
    }
    float rProbe = u_radius * 0.45;
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to, knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to + vec2(rProbe, 0.0), knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to - vec2(rProbe, 0.0), knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to + vec2(0.0, rProbe), knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to - vec2(0.0, rProbe), knifeWakeSpan));
  }

  float digFrac = clamp(u_pressureCrush, 0.0, 1.0);
  float hoverMargin = 0.12;
  float digCurve = pow(digFrac, 1.12);
  float targetZ = localMaxZ * max(0.0, 1.0 - digCurve);
  float engageW = smoothstep(0.0, 0.004, digFrac);
  float knifeZ = mix(localMaxZ + hoverMargin, targetZ, engageW);

  vec3 extPickAccum = vec3(0.0);
  float extPickLuma = 0.0;
  float extPickW = 0.0;
  float extPickA = 0.0;
  float extPickH = 0.0;
  float extPickWet = 0.0;
  float oilWakeSpan = max(u_radius * 1.9, 26.0);

  for (int sy = -1; sy <= 1; sy++) {
    for (int sx = -1; sx <= 1; sx++) {
      vec2 wp = sampleCenter + vec2(float(sx), float(sy)) * probeR;
      if (!inSelWorld(wp)) continue;
      sampleCount += 1.0;
      vec2 wUv = clamp((wp - u_workOrigin) / u_workSize, u_uvClamp.xy, u_uvClamp.zw);
      vec4 p = texture(u_paint, wUv);
      vec4 st = texture(u_state, wUv);
      float effH = (u_stackHeight == 1) ? max(0.0, st.r) : 0.0;
      float physH = (u_mode == 2 && st.b >= -50000.0) ? st.a : st.r;

      if (u_mode == 1) {
        bool isMyWake = (u_prevDistTotal > 0.001) && (st.b >= 0.0) && (u_prevDistTotal >= st.b) && ((u_prevDistTotal - st.b) <= knifeWakeSpan);
        bool isDepositedTrail = (st.b >= 0.0) && (st.a < -0.5);
        bool canLift = !isMyWake && !isDepositedTrail;
        if (p.a > 0.025) {
          pickA += p.a;
          float flatScrape = (u_stackHeight == 0 || (effH <= 0.002 && localMaxZ <= 0.05 && digFrac >= 0.72))
            ? (0.45 * smoothstep(0.70, 1.0, digFrac))
            : 0.0;
          float excess = canLift
            ? (effH > knifeZ ? (effH - knifeZ) : flatScrape)
            : 0.0;
          if (excess > 0.002) {
            vec3 straight = clamp(p.rgb / p.a, 0.0, 1.0);
            float w = p.a * (0.45 + 0.55 * clamp(st.g + 0.35, 0.0, 1.0));
            if (u_physicalMix == 1) {
              pickAccum += rgbToRyb01(straight) * w;
              pickLuma += rgbLuma(straight) * w;
            } else {
              pickAccum += straight * w;
            }
            pickW += w;
            pickExcessH += excess * p.a;
          } else {
            pickDeficitH += max(0.25, knifeZ - effH);
          }
        } else {
          pickDeficitH += max(0.35, knifeZ + 0.25);
        }
      } else if (p.a > 0.025) {
        vec3 straight = clamp(p.rgb / p.a, 0.0, 1.0);
        float w = p.a * (0.45 + 0.55 * clamp(st.g + 0.35, 0.0, 1.0));
        if (u_physicalMix == 1) {
          pickAccum += rgbToRyb01(straight) * w;
          pickLuma += rgbLuma(straight) * w;
        } else {
          pickAccum += straight * w;
        }
        pickW += w;
        pickA += p.a;
        pickH += physH * p.a;
        pickWet += st.g * p.a;

        bool isOldStroke = (st.b < -50000.0);
        bool isAgedSelfStroke = (u_prevDistTotal > oilWakeSpan) && (st.b >= 0.0) && (u_prevDistTotal >= st.b) && ((u_prevDistTotal - st.b) > oilWakeSpan);
        bool hasMoundReserve = (st.b >= 0.0) && (st.a > 0.04);
        if (isOldStroke || isAgedSelfStroke || hasMoundReserve) {
          float reserveH = (isOldStroke || isAgedSelfStroke) ? physH : min(physH, st.a);
          if (u_physicalMix == 1) {
            extPickAccum += rgbToRyb01(straight) * w;
            extPickLuma += rgbLuma(straight) * w;
          } else {
            extPickAccum += straight * w;
          }
          extPickW += w;
          extPickA += p.a;
          extPickH += reserveH * p.a;
          extPickWet += st.g * p.a;
        }
      }
    }
  }

  float travelRatio = clamp(u_safeDist / max(4.0, u_radius * 0.58), 0.0, 1.0);

  if (u_mode == 1) {
    // SPATULA KNIFE Z-HEIGHT CONSERVATION + STRICT NON-SELF-REFILLING BLADE:
    // Never carries palette/tube color and never re-lifts its own deposited trail / recent wake.
    float moveGate = smoothstep(0.01, 0.14, u_safeDist);
    float bladeTravel = travelRatio * moveGate * engageW;
    float meanA = sampleCount > 0.0 ? (pickA / sampleCount) : 0.0;
    float avgExcessH = sampleCount > 0.0 ? (pickExcessH / sampleCount) : 0.0;

    float liftRate = clamp((0.45 + 0.55 * max(u_pickupRatio, 0.35)) * (0.45 + 0.55 * max(u_pressure, digFrac)) * bladeTravel, 0.0, 0.94);
    float availCap = max(0.0, 1.0 - resVol);
    float sliceRef = max(0.65, min(4.2, max(0.65, localMaxZ * 0.55)));
    float lifted = (pickW > 0.02 && avgExcessH > 0.002)
      ? min(availCap, (avgExcessH / sliceRef) * liftRate * 1.25)
      : 0.0;
    float swapMass = (pickW > 0.02 && meanA > 0.02 && avgExcessH > 0.002)
      ? (min(resVol, meanA) * liftRate * 0.38)
      : 0.0;

    if (pickW > 0.02 && (lifted + swapMass) > 0.0005) {
      vec3 pickedCol = clamp(pickAccum / pickW, 0.0, 1.0);
      if (u_physicalMix == 1) pickedCol = rybToRgb01Match(pickedCol, pickLuma / pickW);
      float colTransfer = lifted + swapMass;
      float totalMass = resVol + colTransfer;
      if (resVol <= 0.006) {
        resCol = pickedCol;
      } else if (totalMass > 0.001) {
        resCol = mixPaintCol(resCol, pickedCol, clamp(colTransfer / totalMass, 0.0, 1.0), u_physicalMix);
      }
    }

    float excessSuppress = clamp(1.0 - avgExcessH / max(0.20, min(0.35, max(0.5, localMaxZ) * 0.25)), 0.0, 1.0);
    float bareFactor = mix(1.0, 0.48, smoothstep(0.08, 0.70, meanA));
    float viscHold = mix(1.15, 0.72, u_viscosity);
    float dirtyFilmSlowdown = mix(0.42, 1.0, smoothstep(0.04, 0.24, resVol));
    float releaseRate = clamp((0.15 + 0.20 * max(u_pressure, digFrac)) * bareFactor * viscHold * dirtyFilmSlowdown * bladeTravel * excessSuppress, 0.0, 0.65);
    float floorDrain = (resVol > 0.0 && avgExcessH <= 0.002) ? (0.0085 * bladeTravel * excessSuppress) : 0.0;
    float depleted = min(resVol, resVol * releaseRate + floorDrain);
    resVol = clamp(resVol + lifted - depleted, 0.0, 1.0);
    if (resVol <= 0.004) {
      resVol = 0.0;
      resCol = vec3(0.0);
    }
    outRes = (row == 1) ? vec4(0.0) : vec4(clamp(resCol, 0.0, 1.0), resVol);
    return;
  }

  if (pickW > 0.03 && (u_pickupRatio > 0.005 || u_mode == 2)) {
    vec3 pickedCol = clamp(pickAccum / pickW, 0.0, 1.0);
    if (u_physicalMix == 1) {
      pickedCol = rybToRgb01Match(pickedCol, pickLuma / pickW);
    }
    float avgH = pickH / max(0.04, pickW);
    float thickFactor = clamp(0.45 + avgH * 0.08, 0.45, 1.25);

    if (u_mode == 2) {
      // Blender: adopts canvas color, opacity volume, AND exact physical z-height under the tuft
      float meanA = sampleCount > 0.0 ? (pickA / sampleCount) : 0.0;
      float avgCanvasZ = pickA > 0.02 ? (pickH / pickA) : 0.0;
      float avgCanvasWet = pickA > 0.02 ? (pickWet / pickA) : 0.0;
      float pickRate = clamp((0.30 + u_pickupRatio * 0.50) * (0.50 + 0.50 * u_pressure) * thickFactor * max(0.04, travelRatio), 0.04, 0.82);
      float avail = max(0.0, 1.0 - resVol);
      float lifted = min(avail, meanA * pickRate);
      if (resVol < 0.04) {
        resCol = pickedCol;
        resZ = avgCanvasZ;
        resWet = avgCanvasWet;
      } else {
        resCol = mixPaintCol(resCol, pickedCol, pickRate * 0.72, u_physicalMix);
        float zRate = clamp(pickRate * (0.68 + 0.32 * meanA), 0.08, 0.88);
        resZ = mix(resZ, avgCanvasZ, zRate);
        resWet = mix(resWet, avgCanvasWet, zRate);
      }
      float depRate = (0.08 + 0.24 * u_pressure) * max(0.04, travelRatio) * (1.0 - meanA * 0.7);
      float depleted = resVol * depRate;
      resVol = clamp(resVol + lifted - depleted, 0.0, 0.92);
      resZ = max(0.0, resZ * (1.0 - depRate * 0.35));
    } else {
      // Oil Brush: bidirectional pigment contamination + z-height load absorption from non-self-wake canvas paint
      float meanA = sampleCount > 0.0 ? (pickA / sampleCount) : 0.0;
      float avgCanvasZ = pickA > 0.02 ? (pickH / pickA) : 0.0;
      float lowLoadBoost = 1.0 + (1.0 - resVol) * 0.95;
      float stiffShield = 1.0 - u_viscosity * 0.35;
      float pickRate = clamp(u_pickupRatio * 0.34 * (0.4 + 0.6 * u_pressure) * thickFactor * lowLoadBoost * stiffShield * max(0.04, travelRatio), 0.0, 0.72);

      float prevResVol = resVol;
      float prevResWet = resWet;
      float liftedVol = 0.0;
      float liftedSmudge = 0.0;
      vec3 extPickedCol = pickedCol;
      if (u_depleteEnabled == 1 && extPickW > 0.02 && u_pickupRatio > 0.005) {
        extPickedCol = clamp(extPickAccum / extPickW, 0.0, 1.0);
        if (u_physicalMix == 1) extPickedCol = rybToRgb01Match(extPickedCol, extPickLuma / extPickW);
        float extMeanA = sampleCount > 0.0 ? (extPickA / sampleCount) : 0.0;
        float extAvgZ = extPickA > 0.02 ? (extPickH / extPickA) : 0.0;
        float extAvgWet = extPickA > 0.02 ? (extPickWet / extPickA) : 0.0;
        float zSupply = clamp(extAvgZ / 1.65, 0.0, 1.0);
        float softWet = mix(0.48, 1.0, max(extAvgWet, zSupply * 0.78));
        float maxFromZ = clamp(extMeanA * (0.10 + 0.78 * zSupply) * softWet * (0.30 + 0.70 * u_pickupRatio), 0.0, 0.85);
        float moveGate = smoothstep(0.01, 0.35, u_safeDist);
        float stepMove = clamp(u_safeDist / max(3.0, u_radius * 0.45), 0.06, 1.0) * moveGate;
        float radialPush = 1.0 - 0.35 * clamp(length(sampleCenter - u_to) / max(u_radius, 2.0), 0.0, 1.0);
        float crushCurve = smoothstep(0.04, 0.92, clamp(u_pressureCrush, 0.0, 1.0));
        float pressForce = clamp((0.14 + 0.86 * crushCurve) * (0.25 + 0.75 * u_pressure), 0.05, 1.0);
        float stepCrushFrac = clamp(pressForce * (0.16 + 0.34 * u_pickupRatio) * stepMove * radialPush, 0.0, 0.60);
        float estFlatH = extAvgZ * extMeanA * stepCrushFrac;
        if (resVol < maxFromZ && estFlatH > 0.0005) {
          float loadGainPerH = 0.40 * (0.40 + 0.60 * u_pickupRatio);
          liftedVol = min(maxFromZ - resVol, estFlatH * loadGainPerH);
          resVol = clamp(resVol + liftedVol, 0.0, 0.85);
          resZ = mix(resZ, max(resZ, extAvgZ * (0.45 + 0.55 * zSupply)), clamp((liftedVol * 1.8) / max(resVol, 0.05), 0.12, 0.88));
        }
      }

      if (u_depleteEnabled == 1 && meanA > 0.02 && u_pickupRatio > 0.005) {
        float dryWeight = 1.0 - smoothstep(0.06, 0.50, resVol);
        float carryCap = clamp(meanA * (0.04 + 0.22 * u_pickupRatio) * (0.45 + 0.55 * max(u_pressure, u_pressureCrush * 0.80)), 0.0, 0.24) * dryWeight;
        float liftRate = clamp((0.16 + 0.38 * u_pickupRatio) * (0.45 + 0.55 * u_pressure) * max(0.05, travelRatio), 0.0, 0.60);
        float nextWet = resWet;
        if (resWet < carryCap) {
          nextWet = min(carryCap, resWet + (carryCap - resWet) * liftRate);
          liftedSmudge = max(0.0, nextWet - resWet);
        } else {
          nextWet = mix(resWet, carryCap, liftRate * 0.30);
        }
        resWet = nextWet;
        if (liftedVol <= 0.0005) {
          resZ = (resWet <= 0.01) ? avgCanvasZ : mix(resZ, avgCanvasZ, clamp(liftRate * 0.78, 0.10, 0.82));
        }
      } else if (u_depleteEnabled == 0 || u_pickupRatio <= 0.005) {
        resWet = 0.0;
        resZ = 0.0;
      }

      float smudgeDom = liftedSmudge > 0.001 ? clamp((liftedSmudge * 1.35) / max(resVol + resWet, 0.002), 0.0, 0.92) : 0.0;
      float volLiftDom = liftedVol > 0.0005 ? clamp((liftedVol * 1.35) / max(resVol, 0.002), 0.0, 0.96) : 0.0;
      float effPickRate = clamp(max(pickRate, max(smudgeDom, volLiftDom)), 0.0, 0.96);
      resContam = clamp(mix(resContam, 1.0, max(effPickRate, volLiftDom)), 0.0, 1.0);
      vec3 targetPickCol = (volLiftDom >= pickRate && extPickW > 0.02) ? extPickedCol : pickedCol;
      if (prevResVol <= 0.004 && prevResWet <= 0.004) {
        resCol = targetPickCol;
      } else {
        resCol = mixPaintCol(resCol, targetPickCol, effPickRate, u_physicalMix);
      }
    }
  } else if (u_mode == 2 && resVol > 0.004) {
    float drain = max(0.014, u_depleteStep * 1.45);
    resVol = max(0.0, resVol - drain);
    if (resVol <= 0.004) {
      resVol = 0.0;
      resCol = vec3(0.0);
      resZ = 0.0;
      resWet = 0.0;
    } else {
      resZ = max(0.0, resZ * 0.92);
    }
  } else if (u_mode == 0 && resWet > 0.002) {
    float wetCling = mix(0.22, 1.0, smoothstep(0.02, 0.36, resWet));
    float smudgeDrain = (max(0.004, u_depleteStep * 0.58) * (0.45 + 0.55 * u_pressure) + 0.006 * travelRatio) * wetCling;
    resWet = max(0.0, resWet - smudgeDrain);
    resZ = resWet <= 0.005 ? 0.0 : max(0.0, resZ * (1.0 - min(0.22, smudgeDrain * 1.2)));
  }

  if (u_mode == 0 && u_depleteEnabled == 1) {
    // Common-pool coupled & normalized bristle depletion:
    // Bristles that empty earlier than the active pool slow/pause while greater mass remains,
    // letting fuller bristles take over with higher depletion; normalized so brush load span stays consistent.
    float activeSum = 0.0;
    float activeCount = 0.0;
    for (int j = 0; j < ${MAX_CLUMPS}; j++) {
      if (j >= u_clumpCount) break;
      float vJ = clamp(texelFetch(u_reservoirPrev, ivec2(j, 0), 0).a, 0.0, 1.0);
      if (vJ > 0.002) {
        activeSum += vJ;
        activeCount += 1.0;
      }
    }
    float activeMean = activeCount > 0.5 ? (activeSum / activeCount) : 0.0;
    float shieldStrength = smoothstep(0.05, 0.30, activeMean);

    float myRawWeight = 1.0;
    float weightSum = 0.0;
    for (int j = 0; j < ${MAX_CLUMPS}; j++) {
      if (j >= u_clumpCount) break;
      float vJ = clamp(texelFetch(u_reservoirPrev, ivec2(j, 0), 0).a, 0.0, 1.0);
      if (vJ <= 0.002) continue;

      vec4 c1J = texelFetch(u_clumpTex, ivec2(j, 1), 0);
      float wildJ = clamp(c1J.z > 0.001 ? c1J.z : 1.0, 0.32, 1.95);
      float radJ = mix(1.10, 0.88, clamp(c1J.y, 0.0, 1.0));
      float stepHashJ = fract(sin(float(j) * 12.9898 + c1J.w * 4.1414 + u_stepJitter * 78.233) * 43758.5453);
      float flJ = 0.72 + stepHashJ * 0.56;

      float relJ = vJ - activeMean;
      float poolFactJ;
      if (relJ < 0.0) {
        float restF = clamp(1.0 + relJ * 2.4, 0.25, 1.0);
        poolFactJ = mix(1.0, restF, shieldStrength);
      } else {
        poolFactJ = 1.0 + clamp(relJ * 1.35, 0.0, 0.72);
      }

      float wJ = wildJ * radJ * flJ * poolFactJ;
      weightSum += wJ;
      if (j == idx) myRawWeight = wJ;
    }

    float normScale = (activeCount > 0.5 && weightSum > 0.001)
      ? clamp(activeCount / weightSum, 0.25, 2.50)
      : 1.0;
    // Capillary / dry-film retention: loaded paint sheds freely, clings through a long dry scumble,
    // lingers briefly as a shallow ~0.8% ghost tint, and eventually drains cleanly to 0.0
    float dryCling = mix(0.14, 1.0, smoothstep(0.005, 0.46, resVol));
    float pDeplete = u_depleteStep * (0.42 + 0.68 * u_pressure) * (myRawWeight * normScale) * dryCling;
    resVol = max(0.0, resVol - pDeplete);
    if (resVol <= 0.0004) resVol = 0.0;
  }

  if (row == 1) {
    outRes = (u_mode == 0 || u_mode == 2)
      ? vec4(clamp(resZ, 0.0, ${MAX_HEIGHT.toFixed(1)}), clamp(resWet, 0.0, 1.0), clamp(resContam, 0.0, 1.0), 1.0)
      : vec4(0.0);
  } else {
    outRes = vec4(clamp(resCol, 0.0, 1.0), resVol);
  }
}
`;

// Unified Viscoplastic Oil Furrowing / Lateral Displacement / Spatula Bevel / Scraper Shader
const OIL_DEPOSIT_FS = `#version 300 es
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

uniform int u_mode; // 0=oil, 1=spatula, 2=blender, 3=scraper
uniform int u_clumpCount;
uniform float u_clumpSizeScale;
uniform float u_impasto;
uniform float u_viscosity;
uniform float u_pickupRatio;
uniform float u_pressure;
uniform float u_pressureCrush;
uniform float u_furrowDepth;
uniform float u_hairContrast;
uniform float u_strokeOpacity;
uniform float u_paintSupply;
uniform float u_tipHardness;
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

vec3 u_tubeColorFallback() {
  return texelFetch(u_reservoir, ivec2(0, 0), 0).rgb;
}

float samplePhysH(vec2 uv) {
  if (u_stackHeight == 0) return 0.0;
  vec4 st = texture(u_state, uv);
  return (u_mode == 2 && st.b >= -50000.0) ? st.a : st.r;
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

  vec2 sDir = mix(u_prevDir, u_dir, tSeg);
  float sdLen = length(sDir);
  sDir = sdLen > 0.0001 ? (sDir / sdLen) : u_dir;
  vec2 sPerp = vec2(-sDir.y, sDir.x);

  // Sample swept u_tip silhouette along u_from -> u_to for ALL modes so oil brushes
  // produce cohesive creamy slabs with crisp perimeter lips and zero ///// banding.
  float spreadScale = (u_mode == 0 || u_mode == 2) ? (1.0 + pow(u_pressure, 1.25) * u_pressureCrush * 0.14) : 1.0;
  float invR = 1.0 / max(2.0, u_radius * spreadScale);
  float sMin = max(0.0, proj - u_radius * spreadScale * 1.12);
  float sMax = min(u_safeDist, proj + u_radius * spreadScale * 1.12);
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
  float maxBladeVert = 0.0;
  float bumpSum = 0.0;
  float alphaSum = 0.0;
  vec2 uvAccum = vec2(0.0);
  vec2 curUv = uv0;

  for (int k = 0; k <= 30; k++) {
    if (k > nSteps) break;
    if (curUv.x >= 0.0 && curUv.x <= 1.0 && curUv.y >= 0.0 && curUv.y <= 1.0) {
      vec3 tSamp = texture(u_tip, curUv).rgb;
      if (tSamp.r > 0.015) {
        float grayVert = mix(1.0 - tSamp.b * 0.55, tSamp.g, 0.35);
        float vert = tSamp.r * clamp(0.35 + 0.85 * grayVert, 0.20, 1.25);
        bumpSum += tSamp.g * tSamp.r;
        uvAccum += curUv * tSamp.r;
        alphaSum += tSamp.r;
        maxTipA = max(maxTipA, tSamp.r);
        maxBladeVert = max(maxBladeVert, vert);
      }
    }
    curUv += stepUv;
  }
  float bestBump = alphaSum > 0.001 ? (bumpSum / alphaSum) : 0.5;
  vec2 bestTipUv = alphaSum > 0.001 ? (uvAccum / alphaSum) : vec2(0.5);

  // Smooth longitudinal wake continuity + bridging along sDir so moving patterned tips flow like creamy paint
  float wakeWindow = max(u_radius * 2.4, 28.0);
  bool isSameWake = (u_prevDistTotal > 0.001) && (srcS.b >= 0.0) && ((u_prevDistTotal - srcS.b) <= wakeWindow);
  if (isSameWake && maxTipA > 0.005) {
    vec2 dirUvDelta = vec2(
      (sDir.x * u_rotCos - sDir.y * u_rotSin),
      (sDir.x * u_rotSin + sDir.y * u_rotCos)
    ) * 0.085;
    float aLong1 = texture(u_tip, clamp(bestTipUv + dirUvDelta, 0.0, 1.0)).r;
    float aLong2 = texture(u_tip, clamp(bestTipUv - dirUvDelta, 0.0, 1.0)).r;
    float aLong3 = texture(u_tip, clamp(bestTipUv + dirUvDelta * 2.0, 0.0, 1.0)).r;
    float aLong4 = texture(u_tip, clamp(bestTipUv - dirUvDelta * 2.0, 0.0, 1.0)).r;
    float smoothBridge = max(maxTipA, max(max(aLong1, aLong2), max(aLong3, aLong4) * 0.90));
    maxTipA = mix(maxTipA, smoothBridge, 0.82);
  }

  // Lateral-only perimeter edge detector (perpendicular to stroke direction):
  // Builds crisp side berms WITHOUT stamping cross-stroke waffle/staircase ridges!
  float absPerp = abs(dot(segRVec, sPerp)) * invR;
  float edgePileFactor = 0.0;
  vec2 worldTipPush = vec2(0.0);
  if (maxTipA > 0.015) {
    vec2 perpUvDelta = vec2(
      (sPerp.x * u_rotCos - sPerp.y * u_rotSin),
      (sPerp.x * u_rotSin + sPerp.y * u_rotCos)
    ) * 0.055;
    float aLatP = texture(u_tip, clamp(bestTipUv + perpUvDelta, 0.0, 1.0)).r;
    float aLatM = texture(u_tip, clamp(bestTipUv - perpUvDelta, 0.0, 1.0)).r;
    float latDrop = max(0.0, maxTipA - aLatP) + max(0.0, maxTipA - aLatM);
    edgePileFactor = clamp(latDrop * 1.45, 0.0, 1.0) * smoothstep(0.08, 0.65, maxTipA) * smoothstep(0.42, 0.88, absPerp);
    worldTipPush = sPerp * (aLatP - aLatM);
  }

  // Sample paper surface biome
  vec4 surf = (u_hasSurface == 1)
    ? sampleSurfaceMapBiome(u_surfaceMap, wp, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix)
    : vec4(0.5, 0.5, 0.5, 0.0);
  float sHeight = surf.r;
  vec2 sSlope = (surf.gb - 0.5) * 2.0;
  float sCavity = surf.a;
  vec2 sTangent = vec2(-sSlope.y, sSlope.x);

  // =========================================================================
  // MODE 0 (UNIFIED OIL: IMPASTO + KNIFE + BLENDER) & MODE 2 (WET BLENDER)
  // =========================================================================
  if (u_mode == 0 || u_mode == 2) {
    float covSum = 0.0;
    float loadedCovSum = 0.0;
    float hairFactorSum = 0.0;
    float loadWeightedSum = 0.0;
    float smudgeWeightedSum = 0.0;
    float maxClumpLoad = 0.0;
    float maxClumpSmudge = 0.0;
    vec3 clumpColAccum = vec3(0.0);
    float clumpLumaAccum = 0.0;
    float clumpZAccum = 0.0;
    float clumpZWeight = 0.0;
    float clumpWetAccum = 0.0;
    float clumpContamAccum = 0.0;
    float clumpColW = 0.0;

    for (int i = 0; i < ${MAX_CLUMPS}; i++) {
      if (i >= u_clumpCount) break;
      vec4 c0 = texelFetch(u_clumpTex, ivec2(i, 0), 0);
      vec4 c1 = texelFetch(u_clumpTex, ivec2(i, 1), 0);

      vec2 pA = c0.xy;
      vec2 pB = c0.zw;
      float clR = max(1.4, c1.x);
      vec2 cSeg = pB - pA;
      float cLen = length(cSeg);
      vec2 cDir = cLen > 0.0005 ? (cSeg / cLen) : sDir;
      vec2 cPerp = vec2(-cDir.y, cDir.x);

      float cProj = dot(wp - pA, cDir);
      if (cProj < -clR || cProj > cLen + clR) continue;
      float cT = clamp(cProj / max(0.001, cLen), 0.0, 1.0);
      vec2 cClosest = pA + cSeg * cT;
      vec2 cR = wp - cClosest;
      float cDist = length(cR);
      if (cDist >= clR) continue;

      float normD = cDist / clR;
      float coreW = clamp(1.0 - normD, 0.0, 1.0);
      coreW = coreW * coreW * (3.0 - 2.0 * coreW);
      float perpSigned = clamp(dot(cR, cPerp) / clR, -1.0, 1.0);

      float wEffCheck = coreW * c1.y;
      vec4 res = texelFetch(u_reservoir, ivec2(i, 0), 0);
      vec4 resZ = texelFetch(u_reservoir, ivec2(i, 1), 0);
      float clLoad = res.a;
      float clSmudge = (u_mode == 0) ? clamp(resZ.g, 0.0, 1.0) : 0.0;
      maxClumpLoad = max(maxClumpLoad, clLoad);
      maxClumpSmudge = max(maxClumpSmudge, clSmudge);

      // As paint dries out (u_mode == 0), paint cohesion breaks: each large wet tuft contracts
      // and splits progressively into 2 -> 4 -> 8 crisp individual dry bristle lines!
      float clDry = (u_mode == 2) ? 0.0 : (1.0 - smoothstep(0.04, 0.56, clLoad));
      float shrinkScale = mix(1.0, 0.60, clDry * 0.74);
      float tightNormD = clamp(normD / shrinkScale, 0.0, 1.0);
      float tightCoreW = clamp(1.0 - tightNormD, 0.0, 1.0);
      tightCoreW = tightCoreW * tightCoreW * (3.0 - 2.0 * tightCoreW);

      float phase = c1.w;
      float effFiberSpan = clR * shrinkScale;
      float fade4 = smoothstep(2.2, 4.8, effFiberSpan);
      float fade8 = smoothstep(4.2, 9.5, effFiberSpan);
      float pShift = (perpSigned / shrinkScale) + (phase - 2.0) * 0.11;
      float split2 = 0.5 + 0.5 * cos(pShift * 6.2831853 + phase * 1.7);
      float split4 = 0.5 + 0.5 * cos(pShift * 12.5663706 - phase * 2.3);
      float split8 = 0.5 + 0.5 * cos(pShift * 25.1327412 + phase * 3.1);
      float s4 = mix(split2, split4, fade4);
      float s8 = mix(s4, split8, fade8);

      float t24 = smoothstep(0.08, 0.50, clDry);
      float t48 = smoothstep(0.42, 0.90, clDry);
      float fiberField = mix(split2, mix(split2 * 0.30 + s4 * 0.70, s4 * 0.25 + s8 * 0.75, t48), t24);
      float fiberSharp = smoothstep(mix(0.06, 0.34, clDry), mix(0.92, 0.72, clDry), fiberField);
      float hairMix = mix(u_hairContrast * 0.45, max(0.76, u_hairContrast), smoothstep(0.12, 0.80, clDry));
      float hairShaped = mix(1.0, fiberSharp, clamp(hairMix, 0.0, 0.98));

      float dryCoreW = mix(coreW, tightCoreW, clDry);
      float wEff = dryCoreW * c1.y;

      if (wEffCheck > 0.001 && wEff > 0.001) {
        covSum += wEff;
        float clHasPaint = (u_mode == 2) ? 1.0 : clamp((clLoad - 0.0004) / 0.34, 0.0, 1.0);
        float clHasSmudge = (u_mode == 0) ? clamp((clSmudge - 0.0004) / 0.28, 0.0, 1.0) : 0.0;
        float gapFloor = (u_mode == 2) ? 0.45 : mix(0.50, 0.03, clDry);
        float hairMask = gapFloor + (1.0 - gapFloor) * hairShaped;
        loadedCovSum += wEff * clHasPaint * hairMask;
        hairFactorSum += wEff * hairShaped;
        loadWeightedSum += wEff * clLoad;
        smudgeWeightedSum += wEff * clSmudge;

        float colActive = (u_mode == 2) ? (clLoad > 0.004 ? clLoad : 0.0) : max(clHasPaint, clHasSmudge);
        float cW = wEff * hairMask * colActive;
        if (cW > 0.0001) {
          if (u_physicalMix == 1) {
            clumpColAccum += rgbToRyb01(res.rgb) * cW;
            clumpLumaAccum += rgbLuma(res.rgb) * cW;
          } else {
            clumpColAccum += res.rgb * cW;
          }
          if (u_mode == 2) {
            clumpZAccum += resZ.r * cW;
            clumpWetAccum += resZ.g * cW;
          } else {
            clumpContamAccum += clamp(resZ.b, 0.0, 1.0) * cW;
          }
          clumpColW += cW;
        }
        if (u_mode != 2) {
          float carryW = wEff * hairMask * max(clHasPaint * clamp(resZ.b, 0.0, 1.0), clHasSmudge);
          if (carryW > 0.001) {
            clumpZAccum += resZ.r * carryW;
            clumpZWeight += carryW;
          }
        }
      }
    }

    // Cohesive body when loaded & packed -> separates cleanly into small tufts & dry 2/4/8 bristle lines!
    float clumpCov = clamp(covSum * 0.88, 0.0, 1.0);
    float loadAvg = covSum > 0.001 ? clamp(loadWeightedSum / covSum, 0.0, 1.0) : texelFetch(u_reservoir, ivec2(0, 0), 0).a;
    float smudgeAvg = (u_mode == 0 && covSum > 0.001) ? clamp(smudgeWeightedSum / covSum, 0.0, 1.0) : 0.0;
    float clumpZCarry = (u_mode == 0 && clumpZWeight > 0.003) ? max(0.0, clumpZAccum / clumpZWeight) : 0.0;
    float contamAvg = (u_mode == 0 && clumpColW > 0.0005) ? clamp(clumpContamAccum / clumpColW, 0.0, 1.0) : 0.0;
    float activeLoadedLoad = loadedCovSum > 0.005 ? clamp(loadWeightedSum / max(loadedCovSum, 0.005), 0.0, 1.0) : 0.0;
    float loadedMarksCov = clamp(loadedCovSum * 1.15, 0.0, 1.0) * smoothstep(0.01, 0.25, maxTipA + clumpCov * 0.35);
    float effLoad = (u_mode == 2)
      ? loadAvg
      : mix(loadAvg, max(loadAvg, activeLoadedLoad), smoothstep(0.04, 0.32, loadedMarksCov) * 0.72);
    float dryCov = (u_mode == 2) ? 0.0 : (1.0 - smoothstep(0.06, 0.56, effLoad));
    float tipMaskScale = (u_mode == 2) ? 1.0 : (smoothstep(0.35, 0.92, u_clumpSizeScale) * (1.0 - dryCov * 0.72));
    float rawBodyCov = clamp(max(maxTipA * tipMaskScale, clumpCov * smoothstep(0.01, 0.25, maxTipA + clumpCov * 0.35)), 0.0, 1.0);
    float bodyCohesion = smoothstep(0.16, 0.68, clumpCov);
    float solidFullBodyW = (u_mode == 2) ? 1.0 : (smoothstep(0.32, 0.72, effLoad) * bodyCohesion);
    float normCov = (u_mode == 2)
      ? rawBodyCov
      : clamp(mix(loadedMarksCov, rawBodyCov, solidFullBodyW), 0.0, 1.0);

    if (rawBodyCov <= 0.008) {
      outPaint = srcP;
      outState = srcS;
      return;
    }

    float centerMask = smoothstep(0.92, 0.18, absPerp);
    float sideBermMask = smoothstep(0.55, 0.94, absPerp) * smoothstep(1.22, 0.95, absPerp) * rawBodyCov;
    float outerBermMask = clamp(max(edgePileFactor * 0.92, sideBermMask * 0.85), 0.0, 1.0);

    // Continuous across-brush subtle hair grain blended with splitting clump fibers
    float acrossU = dot(segRVec, sPerp) * invR;
    float maxSafeFreq = max(14.0, (u_radius * 0.85) / max(0.45, u_clumpSizeScale));
    float f1Freq = min(maxSafeFreq, 28.0 / clamp(u_clumpSizeScale, 0.45, 2.0));
    float f2Freq = min(maxSafeFreq * 1.7, 62.0 / clamp(u_clumpSizeScale, 0.45, 2.0));
    float fineHair = 0.5 + 0.34 * sin(acrossU * f1Freq) + 0.16 * sin(acrossU * f2Freq + 1.3);
    float dryStage = (u_mode == 2) ? 0.0 : (1.0 - smoothstep(0.03, 0.50, effLoad));
    float clumpHair = covSum > 0.001 ? clamp(hairFactorSum / covSum, 0.0, 1.0) : 0.75;
    float rawHair = mix(clumpHair, fineHair, mix(0.32, 0.28, dryStage));

    // PRESSURE CRUSH TOPOLOGY:
    // Light touch / low crush = CONVEX ROUNDED HILL peaking in center with soft clean sides!
    // Heavy pressure / high crush = CONCAVE CRUSHED TROUGH pushing paint out to side berms!
    float crushAmt = clamp(u_pressureCrush, 0.0, 1.0);
    float crushCurve = smoothstep(0.04, 0.92, crushAmt);
    float hairVisibility = clamp(mix(0.18, 0.92, max(max(crushCurve, u_furrowDepth * 0.58), dryStage * 0.92)), 0.14, 0.98);
    float dryHairSharp = smoothstep(mix(0.0, 0.22, dryStage), mix(1.0, 0.82, dryStage), rawHair);
    float hairAvg = mix(1.0, mix(0.62, 1.0, dryHairSharp) * mix(1.0, dryHairSharp, dryStage * 0.72), hairVisibility * mix(u_hairContrast, 1.0, dryStage * 0.65));

    // Continuous capsule sweep weight -> ZERO 3.5px discrete cap striping!
    float stepTravelFrac = (u_prevDistTotal <= 0.001) ? 1.0 : clamp(u_safeDist / max(2.2, u_radius * 0.30), 0.08, 1.0);
    float leadSweep = smoothstep(-u_radius * 0.35, u_safeDist + 0.5, proj);
    float wakeUpdateW = isSameWake
      ? clamp(normCov * mix(0.28 * stepTravelFrac, 1.0, leadSweep * stepTravelFrac), 0.0, normCov)
      : normCov;
    float physWakeW = isSameWake
      ? clamp(rawBodyCov * mix(0.28 * stepTravelFrac, 1.0, leadSweep * stepTravelFrac), 0.0, rawBodyCov)
      : rawBodyCov;

    // Directional shear & multi-tap smudge advection + symmetric local equilibrium:
    // Dry bristles comb crisp streaks and move existing paint + height forward without blowing out holes.
    float shearBaseH = (u_stackHeight == 1) ? max(0.0, srcS.r) : 0.0;
    float shearSurfExpose = 1.0 - smoothstep(mix(0.28, 0.06, u_heightShield), mix(4.2, 0.72, u_heightShield) * (0.82 + 0.26 * u_surfRelief), shearBaseH) * smoothstep(0.0, 0.12, u_heightShield);
    float dryShearContract = mix(1.0, 0.68, dryStage * 0.65);
    float dispScale = mix(0.95, 0.48, u_viscosity) * (0.35 + 0.65 * clamp(srcS.r * 0.22 + srcS.g, 0.0, 1.0)) * dryShearContract;
    float slipVelMult = (u_hasSurface == 1) ? mix(1.0, mix(0.70, 1.45, u_surfSlip), shearSurfExpose) : 1.0;
    float tanSign = (dot(sTangent, sDir) >= 0.0) ? 1.0 : -1.0;
    vec2 grainPush = (u_hasSurface == 1)
      ? (sTangent * (tanSign * u_surfChannel * 0.90) - sSlope * (u_surfChannel * 0.45)) * (1.0 - u_viscosity * 0.45) * rawBodyCov * shearSurfExpose
      : vec2(0.0);
    float latNorm = clamp(dot(segRVec, sPerp) * invR * 2.0, -1.0, 1.0);
    vec2 pullVec = (sDir * (1.2 + min(4.5, u_safeDist * 0.35)) + sPerp * (latNorm * crushCurve * 1.4) - worldTipPush * 1.4) * dispScale * slipVelMult + grainPush;
    float advLen = length(pullVec);
    if (advLen > 6.0) pullVec *= (6.0 / advLen);
    vec2 advUv = clamp(v_uv - pullVec * u_texel, u_uvClamp.xy, u_uvClamp.zw);
    if (!inSelWorld(u_simOrigin + advUv * 1024.0)) advUv = v_uv;

    vec4 advP = texture(u_paint, advUv);
    float advH = samplePhysH(advUv);
    float advWet = texture(u_state, advUv).g;
    float baseH = (u_stackHeight == 1) ? ((u_mode == 2 && srcS.b >= -50000.0) ? srcS.a : srcS.r) : 0.0;
    float blendH = mix(baseH, advH, clamp(rawBodyCov * (0.28 + 0.42 * max(srcS.g, 0.2)) * mix(1.0, 0.65, dryStage), 0.0, 0.75));

    // Multi-tap upstream carry along -sDir for real paint & height spreading on canvas
    float reachBase = clamp(2.0 + min(u_safeDist, 14.0) * 0.65, 2.2, 10.5) * mix(1.0, 0.85, dryStage);
    vec2 uvU2 = clamp(v_uv - (sDir * (reachBase * 0.55) + sPerp * (latNorm * crushCurve * 0.8)) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
    vec2 uvU3 = clamp(v_uv - (sDir * reachBase) * u_texel, u_uvClamp.xy, u_uvClamp.zw);
    if (!inSelWorld(u_simOrigin + uvU2 * 1024.0)) uvU2 = advUv;
    if (!inSelWorld(u_simOrigin + uvU3 * 1024.0)) uvU3 = advUv;
    vec4 pU2 = texture(u_paint, uvU2);
    vec4 pU3 = texture(u_paint, uvU3);
    vec4 stU2 = texture(u_state, uvU2);
    vec4 stU3 = texture(u_state, uvU3);
    vec4 dirCarryP = advP * 0.50 + pU2 * 0.32 + pU3 * 0.18;
    float hU2 = samplePhysH(uvU2);
    float hU3 = samplePhysH(uvU3);
    float dirCarryH = advH * 0.50 + hU2 * 0.32 + hU3 * 0.18;
    float dirCarryWet = advWet * 0.50 + stU2.g * 0.32 + stU3.g * 0.18;

    // Symmetric local 4-neighbor average so thick regions conserve paint mass & z-height without wiping holes
    float locStep = mix(1.8, 3.2, crushCurve);
    vec4 locPSum = srcP * 0.36;
    float locHSum = baseH * 0.36;
    float locW = 0.36;
    vec2 nOff[4] = vec2[4](
      vec2(locStep, 0.0), vec2(-locStep, 0.0),
      vec2(0.0, locStep), vec2(0.0, -locStep)
    );
    for (int nk = 0; nk < 4; nk++) {
      vec2 nUv = clamp(v_uv + nOff[nk] * u_texel, u_uvClamp.xy, u_uvClamp.zw);
      if (inSelWorld(u_simOrigin + nUv * 1024.0)) {
        locPSum += texture(u_paint, nUv) * 0.16;
        locHSum += samplePhysH(nUv) * 0.16;
        locW += 0.16;
      }
    }
    vec4 localAvgP = locPSum / max(locW, 0.001);
    float localAvgH = locHSum / max(locW, 0.001);

    // Progressive Height-to-Surface Interaction:
    // High z-height / fresh impasto seals smooth paint on top (surfExpose -> 0),
    // while lower paint approaching the canvas surface progressively grabs tooth & weave (surfExpose -> 1).
    float existH = max(baseH, localAvgH * 0.85);
    float loadFactor = (u_mode == 0) ? clamp(smoothstep(0.10, 0.44, effLoad) * (0.32 + 0.68 * effLoad), 0.0, 1.0) : 0.0;
    float denseFlow = clamp(u_paintSupply * u_strokeOpacity, 0.0, 1.0);
    float rawSlabH = (u_mode == 0) ? (max(0.0, u_impasto) * 5.0 * (0.45 + 0.55 * bestBump) * normCov * loadFactor * denseFlow) : 0.0;
    float hillDome = pow(clamp(1.0 - absPerp * absPerp, 0.0, 1.0), 0.72);
    float convexProfile = mix(0.32, 1.38, hillDome);
    float concaveProfile = mix(1.0, 0.20, centerMask);
    float shapeProfile = mix(convexProfile, concaveProfile, crushCurve);
    float sideExtrudeBoost = 1.0 + outerBermMask * crushCurve * 1.45;
    float bermLipH = outerBermMask * crushCurve * u_impasto * (4.2 + 5.2 * crushCurve) * loadFactor * denseFlow;
    float estFreshH = rawSlabH * shapeProfile + bermLipH * sideExtrudeBoost * 0.48;
    float projH = max(existH, existH * 0.65 + estFreshH * (1.0 - dryStage * 0.55));

    float shieldBias = smoothstep(0.0, 0.12, u_heightShield);
    float sealFloor = mix(0.28, 0.06, u_heightShield);
    float sealTop = mix(4.2, 0.72, u_heightShield) * (0.82 + 0.26 * u_surfRelief);
    float surfExpose = 1.0 - smoothstep(sealFloor, sealTop, projH) * shieldBias;

    float resistVal = (u_hasSurface == 1) ? clamp(u_surfResist, 0.0, 1.0) : 0.55;
    float toothSignal = (u_hasSurface == 1)
      ? clamp(sHeight * (1.0 - 0.14 * resistVal) + 0.14 * (1.0 - sCavity) + 0.14 * u_surfRelief * (sHeight - 0.5) - sCavity * 0.22 * resistVal, 0.0, 1.0)
      : clamp(0.50 + 0.26 * sin(wp.x * 0.72 + wp.y * 0.19) * sin(wp.y * 0.74 - wp.x * 0.17) + 0.14 * sin(wp.x * 1.45 - wp.y * 1.32), 0.0, 1.0);

    float localDepositDrive = clamp(normCov * (0.42 + 0.58 * bestBump) * (0.55 + 0.45 * hairAvg), 0.0, 1.0);
    float dryToothExhaust = dryStage * (1.0 - smoothstep(0.005, 0.26, max(effLoad, maxClumpLoad * 0.65)));
    float workEffort = clamp(u_pressure * 0.48 + crushCurve * 0.22 + u_paintSupply * 0.26 + srcP.a * 0.28, 0.0, 1.35);
    float localPush = workEffort * (0.24 + 0.76 * localDepositDrive);
    float wetFloor = clamp((0.82 - localPush * 0.62) * (0.28 + 0.72 * resistVal), 0.12, 0.78);
    float dryFloor = clamp(0.46 + 0.26 * dryToothExhaust - u_pressure * 0.12, 0.26, 0.82);
    float valleyFloor = mix(wetFloor, dryFloor, dryStage);

    float featherHalf = mix(0.16, 0.11, dryStage);
    float valleyPass = smoothstep(valleyFloor - featherHalf, valleyFloor + featherHalf, toothSignal);
    float valleyKeepFloor = mix(0.18, 0.04, dryStage);
    float softTooth = valleyKeepFloor + (1.0 - valleyKeepFloor) * valleyPass;
    float toothInfluence = (u_hasSurface == 1)
      ? clamp(mix(resistVal * max(0.65, u_surfToothWeight), max(resistVal, 0.72), dryStage) * surfExpose, 0.0, 1.0)
      : clamp(0.85 * dryStage * surfExpose, 0.0, 1.0);
    float toothCatch = mix(1.0, softTooth, toothInfluence);
    toothCatch = clamp(mix(toothCatch, 1.0, crushCurve * (1.0 - dryStage) * (1.0 - surfExpose * 0.55) * 0.45), 0.04, 1.0);

    if (u_mode == 2) {
      // OIL BLENDER (Ctrl+4):
      // u_impasto in [-1..+1] (-50%..0%..+50%):
      //   0.0  = grabs & preserves exact physical z-height of underlying/carried paint
      //  -1.0  = flattens impasto smooth during blending
      //  +1.0  = builds/amplifies impasto relief while blending
      if (loadAvg <= 0.005 && maxClumpLoad <= 0.005 && srcP.a <= 0.003 && dirCarryP.a <= 0.003) {
        outPaint = srcP;
        outState = srcS;
        return;
      }

      float blendRate = u_strokeOpacity * (u_paintSupply <= 0.001 ? 0.0 : (0.15 + 0.85 * u_paintSupply));
      float mixW = clamp(wakeUpdateW * (0.35 + 0.50 * u_pickupRatio) * (0.50 + 0.50 * u_pressure) * blendRate, 0.0, 0.82);
      vec4 blendSrcP = mixPremulPaint(advP, dirCarryP, 0.45, u_physicalMix);
      vec4 smearedP = mixPremulPaint(srcP, blendSrcP, mixW, u_physicalMix);
      if (srcP.a > 0.04 && smearedP.a < srcP.a) {
        float holdA = mix(smearedP.a, max(smearedP.a, localAvgP.a * 0.96), 0.65);
        vec3 sC = smearedP.a > 0.002 ? clamp(smearedP.rgb / smearedP.a, 0.0, 1.0) : clamp(srcP.rgb / srcP.a, 0.0, 1.0);
        smearedP = vec4(sC * holdA, holdA);
      }

      float carryZMix = 0.0;
      float clumpCarryZ = 0.0;
      float clumpCarryWet = 0.0;
      if (clumpColW > 0.0005 && loadAvg > 0.004) {
        vec3 clCol = clamp(clumpColAccum / clumpColW, 0.0, 1.0);
        if (u_physicalMix == 1) clCol = rybToRgb01Match(clCol, clumpLumaAccum / clumpColW);
        clumpCarryZ = (u_stackHeight == 1) ? max(0.0, clumpZAccum / clumpColW) : 0.0;
        clumpCarryWet = clamp(clumpWetAccum / clumpColW, 0.0, 1.0);
        float carryAlpha = clamp(loadAvg * normCov * 0.58 * (0.65 + 0.35 * hairAvg) * blendRate, 0.0, 0.72);
        vec4 carryPremul = vec4(clCol * carryAlpha, carryAlpha);
        float colBlend = clamp(u_pickupRatio * 0.58 * wakeUpdateW * smoothstep(0.004, 0.06, loadAvg) * blendRate, 0.0, 0.75);
        if (smearedP.a < 0.05) {
          float emptyMix = colBlend * (0.25 + 0.75 * loadAvg);
          smearedP = mixPremulPaint(smearedP, carryPremul, emptyMix, u_physicalMix);
          carryZMix = clamp(emptyMix * 1.15, 0.0, 0.85);
        } else if (colBlend > 0.001) {
          vec3 curS = clamp(smearedP.rgb / smearedP.a, 0.0, 1.0);
          vec3 newC = mixPaintCol(curS, clCol, colBlend * 0.60, u_physicalMix);
          smearedP.rgb = newC * smearedP.a;
          carryZMix = clamp(colBlend * 0.48, 0.0, 0.65);
        }
      }

      float physicalH = 0.0;
      float targetH = 0.0;
      float paintExist = smoothstep(0.015, 0.22, smearedP.a);
      if (u_stackHeight == 1 && smearedP.a > 0.002) {
        float dragH = mix(advH, dirCarryH, 0.45);
        float blH = mix(baseH, dragH, clamp(mixW * 1.05, 0.0, 0.85));
        float eqH = mix(blH, localAvgH, clamp(wakeUpdateW * 0.28, 0.0, 0.45));
        float scaledCarryZ = clumpCarryZ * clamp(smearedP.a / max(0.22, loadAvg), 0.0, 1.0);
        physicalH = clamp(mix(eqH, scaledCarryZ, carryZMix), 0.0, ${MAX_HEIGHT.toFixed(1)});
        // At 0% relief: purely physical displacement using only existing conserved z-height
        float zeroReliefH = physicalH * mix(1.0, 0.86, crushCurve * centerMask) + outerBermMask * crushCurve * physicalH * 0.18;

        if (u_impasto < 0.0) {
          float flatT = clamp(-u_impasto, 0.0, 1.0);
          float pressFlat = 0.55 + 0.45 * max(u_pressure, crushCurve);
          float desiredFlatH = max(0.0, zeroReliefH * (1.0 - flatT * pressFlat));
          float prevVisualH = (srcS.b >= -50000.0) ? srcS.r : zeroReliefH;
          targetH = max(desiredFlatH, mix(prevVisualH, desiredFlatH, clamp(wakeUpdateW * 0.85 + 0.15, 0.0, 1.0)));
        } else {
          float boostT = clamp(u_impasto, 0.0, 1.0);
          float relMult = 1.0 + boostT * 0.50;
          float boostFurrow = (hairAvg - 0.58) * boostT * 1.15 * max(0.30, u_furrowDepth) * paintExist * rawBodyCov;
          float boostBerm = outerBermMask * boostT * (0.35 + min(1.6, zeroReliefH * 0.18)) * max(0.25, crushCurve) * paintExist;
          float boostSlab = boostT * 0.35 * normCov * bestBump * paintExist * (0.35 + 0.65 * max(u_pressure, 0.35));
          float desiredBoostH = max(0.0, zeroReliefH * relMult + boostBerm + boostSlab + boostFurrow);
          if (srcS.b < -50000.0) {
            targetH = mix(baseH, desiredBoostH, clamp(normCov * 1.25 + 0.15, 0.0, 1.0));
          } else {
            float prevVisualH = srcS.r;
            float stepFollow = (desiredBoostH >= prevVisualH)
              ? clamp(0.35 + 0.65 * normCov, 0.0, 1.0)
              : clamp(wakeUpdateW * 0.22, 0.0, 0.30);
            targetH = mix(prevVisualH, desiredBoostH, stepFollow);
          }
        }
      }

      if (u_alphaLock == 1) {
        float lockA = srcP.a;
        vec3 cOut = smearedP.a > 0.002 ? clamp(smearedP.rgb / smearedP.a, 0.0, 1.0) : vec3(0.0);
        outPaint = lockA > 0.002 ? vec4(cOut * lockA, lockA) : vec4(0.0);
        if (lockA <= 0.002) {
          targetH = 0.0;
          physicalH = 0.0;
        }
      } else {
        outPaint = smearedP;
      }
      float blendWet = mix(srcS.g, dirCarryWet, mixW);
      float wetOut = outPaint.a > 0.002 ? clamp(max(blendWet, max(clumpCarryWet * carryZMix, normCov * 0.65 * paintExist)), 0.0, 1.0) : 0.0;
      outState = vec4(clamp(targetH, 0.0, ${MAX_HEIGHT.toFixed(1)}), wetOut, u_prevDistTotal, clamp(physicalH, 0.0, ${MAX_HEIGHT.toFixed(1)}));
      return;
    }

    // MODE 0: UNIFIED OIL PAINT (CONVEX HILL -> CONCAVE CRUSH + CONSERVING DRY SMUDGE + MATTE EXHAUSTION)
    // When brush is out of paint & smudge carry over blank canvas, leave pixel untouched!
    if (loadAvg <= 0.0005 && maxClumpLoad <= 0.0005 && smudgeAvg <= 0.001 && maxClumpSmudge <= 0.001 && srcP.a <= 0.003 && dirCarryP.a <= 0.003) {
      outPaint = srcP;
      outState = srcS;
      return;
    }

    vec3 brushCol = u_tubeColorFallback();
    if (clumpColW > 0.0005) {
      brushCol = clamp(clumpColAccum / clumpColW, 0.0, 1.0);
      if (u_physicalMix == 1) brushCol = rybToRgb01Match(brushCol, clumpLumaAccum / clumpColW);
    }
    if (u_hasSurface == 1) {
      float surfTone = (sHeight - 0.5) * u_surfRelief * surfExpose * (10.0 / 255.0);
      brushCol = clamp(brushCol + vec3(surfTone), 0.0, 1.0);
    }

    // Natural exhaustion gating: full wet -> uneven bristles -> long dry scumble -> shallow ~0.8% ghost tint -> zero
    // At 100% Opacity & 100% Flow, preserves full solid impasto coverage; below 100% Opacity uses normalized glaze density
    float tailLoad = max(effLoad, maxClumpLoad * 0.65);
    float loadAlphaGate = smoothstep(0.0004, 0.006, tailLoad);
    float dryScumbleAlpha = mix(1.0, 0.10 + 0.90 * smoothstep(0.012, 0.36, tailLoad), dryStage);
    float hairOpacityMod = mix(0.45 + 0.55 * hairAvg, 0.74 + 0.26 * hairAvg, dryStage);
    float flowRate = u_paintSupply <= 0.001 ? 0.0 : clamp(0.05 + 0.95 * pow(u_paintSupply, 1.1), 0.0, 1.0);
    float fullRaw = normCov * hairOpacityMod * toothCatch * dryScumbleAlpha * loadAlphaGate;
    float fullStep = isSameWake
      ? clamp(fullRaw * max(0.24, wakeUpdateW / max(0.01, normCov)), 0.0, 1.0)
      : clamp(fullRaw, 0.0, 1.0);
    float opacCeil = clamp(u_strokeOpacity, 0.0, 0.995);
    float glazeStep;
    if (!isSameWake) {
      glazeStep = clamp(opacCeil * flowRate * fullRaw, 0.0, 1.0);
    } else {
      float ds = clamp(u_safeDist / max(3.5, u_radius * 1.15), 0.004, 0.65);
      float wakeW = mix(0.32, 1.0, clamp(wakeUpdateW / max(0.01, normCov), 0.0, 1.0));
      float rateK = -log(max(0.005, 1.0 - opacCeil * flowRate));
      float glazeShape = clamp(normCov * mix(1.0, hairOpacityMod * toothCatch, 0.30) * dryScumbleAlpha * loadAlphaGate, 0.0, 1.0);
      glazeStep = clamp((1.0 - exp(-rateK * ds * wakeW)) * glazeShape, 0.0, 1.0);
    }
    float freshAlpha = mix(glazeStep, clamp(fullStep * flowRate, 0.0, 1.0), smoothstep(0.85, 0.995, u_strokeOpacity));

    // Energy-conserving directional paint smudge + carried dry smudge (on thin/blank canvas only) + bristle-fiber raking
    float bareCanvasCarry = 1.0 - smoothstep(0.06, 0.55, srcP.a);
    float dryCarryTarget = max(smudgeAvg, maxClumpSmudge * 0.45) * rawBodyCov * (0.35 + 0.65 * dryHairSharp) * toothCatch * dryStage * bareCanvasCarry;
    vec4 smudgeEffP = (dirCarryP.a > 0.012) ? dirCarryP : localAvgP;
    float smudgeAvail = smoothstep(0.008, 0.08, max(dirCarryP.a, localAvgP.a));
    float dryFiberRake = mix(1.0, clamp(dryHairSharp * 1.25 * (0.32 + 0.68 * toothCatch), 0.0, 1.0), dryStage);
    float visMove = mix(0.28 + 0.44 * (1.0 - u_viscosity) + 0.28 * u_pickupRatio, 0.58 + 0.42 * u_pickupRatio, dryStage);
    float smudgeMoveW = clamp(
      max(wakeUpdateW, physWakeW * (0.35 + 0.65 * max(u_pressure, crushCurve * 0.85))) * dryFiberRake * visMove * smudgeAvail,
      0.0,
      0.86
    );

    vec4 basePremul = srcP;
    float srcColTrust = smoothstep(0.012, 0.055, srcP.a);
    float dragColTrust = smoothstep(0.012, 0.055, smudgeEffP.a);
    vec3 safeDragCol = smudgeEffP.a > 0.006 ? clamp(smudgeEffP.rgb / smudgeEffP.a, 0.0, 1.0) : brushCol;
    vec3 dragCol = mix(brushCol, safeDragCol, dragColTrust);

    if ((smudgeAvail > 0.002 && smudgeEffP.a > 0.006 && smudgeMoveW > 0.001) || dryCarryTarget > 0.004) {
      if (u_alphaLock == 1) {
        if (srcP.a > 0.002) {
          vec3 safeSrcCol = clamp(srcP.rgb / srcP.a, 0.0, 1.0);
          vec3 curCol = mix(dragCol, safeSrcCol, srcColTrust);
          float cMix = smudgeMoveW * clamp(smudgeEffP.a / max(srcP.a * 1.15 + smudgeEffP.a, 0.001), 0.08, 0.80);
          vec3 mCol = mixPaintCol(curCol, dragCol, cMix, u_physicalMix);
          if (dryCarryTarget > 0.004 && clumpColW > 0.0005) {
            mCol = mixPaintCol(mCol, brushCol, clamp(dryCarryTarget * 0.55, 0.0, 0.65), u_physicalMix);
          }
          basePremul = vec4(clamp(mCol, 0.0, 1.0) * srcP.a, srcP.a);
        }
      } else {
        float pressScale = mix(0.98, 0.86 + 0.14 * u_pressure, dryStage);
        float dragToothGate = mix(1.0, toothCatch, clamp(surfExpose * toothInfluence * (0.45 + 0.55 * bareCanvasCarry), 0.0, 0.92));
        float targetDragA = dirCarryP.a * pressScale * dragToothGate;
        float avgToothA = localAvgP.a * mix(0.98, 0.78 * dragToothGate, bareCanvasCarry * clamp(surfExpose * toothInfluence, 0.0, 1.0));
        float depositTarget = max(max(targetDragA, avgToothA), dryCarryTarget);
        float outBaseA = srcP.a;
        if (srcP.a < depositTarget) {
          float pullRate = max(smudgeMoveW * 0.78, dryCarryTarget * (0.42 + 0.45 * u_pressure));
          outBaseA = mix(srcP.a, depositTarget, clamp(pullRate, 0.0, 0.88));
        } else {
          // Conserving Z-to-Canvas Distribution: never erode painted pixels into white holes!
          // Flattening thick z-height keeps paint opaque as it spreads into a thinner weave-hugging coat.
          float zCoverFloor = smoothstep(0.015, 0.22, existH);
          float conservEqA = max(max(localAvgP.a, dirCarryP.a), zCoverFloor);
          float thinWipe = (1.0 - zCoverFloor) * clamp(crushCurve * u_pressure * dryStage * 0.12, 0.0, 0.12);
          float eqA = clamp(conservEqA * (1.0 - thinWipe), 0.0, 1.0);
          outBaseA = (srcP.a > eqA)
            ? mix(srcP.a, eqA, clamp(smudgeMoveW * 0.22, 0.0, 0.25))
            : srcP.a;
        }
        vec3 safeSrcCol = srcP.a > 0.006 ? clamp(srcP.rgb / srcP.a, 0.0, 1.0) : dragCol;
        vec3 curCol = mix(dragCol, safeSrcCol, srcColTrust);
        float cMix = srcP.a > 0.006
          ? (smudgeMoveW * clamp(smudgeEffP.a / max(srcP.a * 1.15 + smudgeEffP.a, 0.001), 0.08, 0.80))
          : 1.0;
        vec3 mCol = mixPaintCol(curCol, dragCol, cMix, u_physicalMix);
        if (dryCarryTarget > 0.004 && clumpColW > 0.0005) {
          float carryBlend = clamp((dryCarryTarget / max(outBaseA, 0.015)) * (0.45 + 0.40 * u_pickupRatio), 0.0, 0.78);
          mCol = mixPaintCol(mCol, brushCol, carryBlend, u_physicalMix);
        }
        basePremul = vec4(clamp(mCol, 0.0, 1.0) * outBaseA, outBaseA);
      }
    }

    vec4 finalP;
    if (freshAlpha <= 0.00015) {
      finalP = basePremul;
    } else if (basePremul.a <= 0.0005) {
      finalP = vec4(brushCol * freshAlpha, freshAlpha);
    } else {
      float outA = clamp(freshAlpha + basePremul.a * (1.0 - freshAlpha * (0.85 + 0.14 * u_viscosity)), 0.0, 1.0);
      float depositMix = clamp((freshAlpha / max(0.001, outA)) * mix(1.0, 0.58, u_pickupRatio * 0.55), 0.0, 1.0);
      vec3 rawBaseCol = clamp(basePremul.rgb / basePremul.a, 0.0, 1.0);
      vec3 baseCol = mix(brushCol, rawBaseCol, smoothstep(0.008, 0.04, basePremul.a));
      vec3 mixedCol = mixPaintCol(baseCol, brushCol, depositMix, u_physicalMix);
      finalP = vec4(clamp(mixedCol * outA, 0.0, outA), outA);
    }

    if (u_alphaLock == 1) {
      float lockA = srcP.a;
      vec3 cOut = finalP.a > 0.002 ? clamp(finalP.rgb / finalP.a, 0.0, 1.0) : vec3(0.0);
      finalP = lockA > 0.002 ? vec4(cOut * lockA, lockA) : vec4(0.0);
    }

    // Heightfield Geometry & Mass-Conserving Spread:
    // Fresh impasto relief ONLY applies while brush holds paint mass; at <= 10% (8% dirty ghost tail), mass is 0!
    float freshMicroTex = (hairAvg - 0.85) * u_impasto * (0.85 + 3.0 * crushCurve) * u_furrowDepth * loadFactor * denseFlow;

    float toothRelief = (u_hasSurface == 1) ? mix(1.0, 0.72 + 0.56 * sHeight, clamp(u_surfRelief * surfExpose, 0.0, 1.0)) : 1.0;
    float baseSlabH = rawSlabH * toothRelief;
    float freshSlabTarget = max(0.0, baseSlabH * shapeProfile + bermLipH * sideExtrudeBoost * 0.48 + freshMicroTex);

    float dragH = mix(advH, dirCarryH, 0.45);
    float maxExistH = max(baseH, max(dragH, max(localAvgH, clumpZCarry)));
    float advectedH = mix(baseH, dragH, clamp(smudgeMoveW * 0.72, 0.0, 0.78));
    if (dryCarryTarget > 0.002 && clumpZCarry > 0.002) {
      float carryTargetH = clumpZCarry * clamp(finalP.a / max(max(smudgeAvg, dryCarryTarget), 0.18), 0.0, 1.0);
      float carryPullW = clamp(dryCarryTarget * 0.78 * dryStage, 0.0, 0.68);
      advectedH = mix(advectedH, max(advectedH, carryTargetH), carryPullW);
    }
    float crushDrop = crushCurve * centerMask * (0.08 + 0.40 * u_pressure) * physWakeW;
    float crushedCenterH = advectedH * (1.0 - clamp(crushDrop, 0.0, 0.62));
    float displacedPool = advectedH * crushCurve * (0.12 + 0.24 * u_pressure);
    float bermLift = outerBermMask * physWakeW * displacedPool * 0.52;
    float pushedH = min(maxExistH, crushedCenterH + bermLift);
    float dryFurrowDepth = clamp(u_furrowDepth * 0.44 + crushCurve * 0.14, 0.04, 0.42);
    float furrowFactor = 1.0 - (1.0 - clamp(hairAvg, 0.25, 1.0)) * dryFurrowDepth * physWakeW * dryStage;
    float emptyConservedH = clamp(pushedH * furrowFactor, 0.0, maxExistH);

    float carriedHeightCap = max(0.14, clumpZCarry * 0.85);
    float contamSuppressOnThick = mix(1.0, 1.0 - smoothstep(0.08, 0.85, existH), contamAvg * 0.88);
    float effFreshSlabTarget = mix(freshSlabTarget, min(freshSlabTarget, carriedHeightCap) * contamSuppressOnThick, contamAvg);

    float nextH;
    if (!isSameWake) {
      nextH = max(0.0, emptyConservedH + effFreshSlabTarget);
    } else {
      vec2 stepS1 = sDir * (1.5 * u_texel);
      vec2 stepS2 = sDir * (3.0 * u_texel);
      float hL1 = texture(u_state, clamp(v_uv - stepS1, u_uvClamp.xy, u_uvClamp.zw)).r;
      float hR1 = texture(u_state, clamp(v_uv + stepS1, u_uvClamp.xy, u_uvClamp.zw)).r;
      float hL2 = texture(u_state, clamp(v_uv - stepS2, u_uvClamp.xy, u_uvClamp.zw)).r;
      float hR2 = texture(u_state, clamp(v_uv + stepS2, u_uvClamp.xy, u_uvClamp.zw)).r;
      float smoothLongH = srcS.r * 0.36 + (hL1 + hR1) * 0.22 + (hL2 + hR2) * 0.10;
      float wakeConservedH = mix(smoothLongH, emptyConservedH, clamp(physWakeW * 0.68 + 0.16, 0.0, 0.82));
      float slabMixW = clamp(wakeUpdateW * 0.72, 0.0, 1.0);
      float loadedH = mix(smoothLongH, max(wakeConservedH, effFreshSlabTarget), slabMixW);
      nextH = mix(wakeConservedH, loadedH, smoothstep(0.01, 0.12, loadFactor));
    }
    if (finalP.a <= 0.002) nextH = 0.0;

    // Gate specular gloss strictly to genuinely loaded paint; empty/drying bristles progressively dry scuffed paint
    float freshWetLoad = smoothstep(0.45, 0.85, loadAvg);
    float freshWet = normCov * freshWetLoad * loadFactor * smoothstep(0.05, 0.30, u_impasto) * denseFlow;
    float baseWet = mix(srcS.g, dirCarryWet * mix(0.92, 0.16, dryStage), clamp(smudgeMoveW * 1.15, 0.0, 1.0));
    float wipeDry = clamp(dryStage * physWakeW * (0.45 + 0.55 * max(u_pressure, crushCurve)), 0.0, 0.94);
    float scuffedWet = baseWet * (1.0 - wipeDry);
    float wetBlend = finalP.a > 0.002 ? clamp(max(scuffedWet, freshWet), 0.0, 1.0) : 0.0;
    float reserveWakeSpan = max(u_radius * 1.9, 26.0);
    float preReserve = (srcS.b < -50000.0 || ((u_prevDistTotal > reserveWakeSpan) && (u_prevDistTotal >= srcS.b) && ((u_prevDistTotal - srcS.b) > reserveWakeSpan)))
      ? max(0.0, srcS.r)
      : max(0.0, srcS.a);
    float outReserve = (contamAvg < 0.35 && freshAlpha > 0.20 && nextH >= srcS.r - 0.05)
      ? 0.0
      : clamp(min(preReserve, nextH), 0.0, ${MAX_HEIGHT.toFixed(1)});
    outPaint = finalP;
    outState = vec4(clamp(nextH, 0.0, ${MAX_HEIGHT.toFixed(1)}), wetBlend, u_prevDistTotal, outReserve);
    return;
  }

  // =========================================================================
  // MODE 1 (SPATULA / PALETTE KNIFE) & MODE 3 (SCRAPER) — Mass-Conserving Blade
  // =========================================================================
  if (maxTipA <= 0.01) {
    outPaint = srcP;
    outState = srcS;
    return;
  }

  if (u_mode == 3) {
    // MODE 3: PAINT SCRAPER / IMPASTO CARVER
    float crush = pow(u_pressure, 1.15) * (0.45 + 0.55 * u_pressureCrush);
    float poreStay = (u_hasSurface == 1) ? clamp((1.0 - sHeight) * (1.0 - crush) * 0.65, 0.0, 0.60) : 0.0;
    float scrapePow = clamp(maxBladeVert * (0.40 + 0.60 * u_pressure) * u_strokeOpacity * (u_paintSupply <= 0.001 ? 0.0 : (0.15 + 0.85 * u_paintSupply)) * (1.0 - poreStay), 0.0, 1.0);
    float nextH = max(0.0, srcS.r * (1.0 - scrapePow * 0.92));
    float nextA = max(0.0, srcP.a * (1.0 - scrapePow * (0.55 + 0.45 * crush)));
    if (u_alphaLock == 1) nextA = srcP.a;
    float nextDistTag = scrapePow > 0.01 ? max(srcS.b, u_prevDistTotal) : srcS.b;
    if (nextA <= 0.002) {
      outPaint = vec4(0.0);
      outState = vec4(0.0, 0.0, nextDistTag, 0.0);
    } else {
      vec3 baseCol = srcP.a > 0.002 ? clamp(srcP.rgb / srcP.a, 0.0, 1.0) : vec3(0.0);
      outPaint = vec4(baseCol * nextA, nextA);
      outState = vec4(nextH, srcS.g * (1.0 - scrapePow * 0.5), nextDistTag, srcS.a);
    }
    return;
  }

  // MODE 1: RIGID RELATIVE AUTO-HOVER PALETTE KNIFE
  // Auto-hover senses localMaxZ across the blade footprint: knife always hovers just above localMaxZ at 0% dig,
  // immediately digs into the top paint with any press, and scrapes down to canvas floor (0.0) at 100% crush.
  // Surface heightmap sync: hovering/mid pass catches on canvas hills; scraping at canvas level packs paint into valleys!
  vec3 bladeRgbAccum = vec3(0.0);
  float bladeLumaAccum = 0.0;
  float bladeColW = 0.0;
  float bladeVolAccum = 0.0;
  float bladeWAccum = 0.0;
  float localMaxZ = 0.0;
  float knifeWakeSpan = max(u_radius * 2.5, 32.0);

  for (int i = 0; i < ${MAX_CLUMPS}; i++) {
    if (i >= u_clumpCount) break;
    vec4 c0 = texelFetch(u_clumpTex, ivec2(i, 0), 0);
    vec4 c1 = texelFetch(u_clumpTex, ivec2(i, 1), 0);
    vec2 sp = c0.zw;
    if (inSelWorld(sp) && u_stackHeight == 1) {
      vec2 spUv = clamp((sp - u_simOrigin) / 1024.0, u_uvClamp.xy, u_uvClamp.zw);
      vec4 stJ = texture(u_state, spUv);
      if (!(stJ.b >= 0.0 && stJ.a < -0.5)) {
        bool wakeJ = (u_prevDistTotal > 0.001) && (stJ.b >= 0.0) && (u_prevDistTotal >= stJ.b) && ((u_prevDistTotal - stJ.b) <= knifeWakeSpan);
        float zJ = (wakeJ && stJ.a > 0.0) ? stJ.a : max(0.0, stJ.r);
        localMaxZ = max(localMaxZ, zJ);
      }
    }

    float dBlade = length(wp - sp);
    float bw = exp(-(dBlade * dBlade) / max(3.5, c1.x * c1.x * 0.72));
    if (bw > 0.005) {
      vec4 slotRes = texelFetch(u_reservoir, ivec2(i, 0), 0);
      float slotVol = clamp(slotRes.a, 0.0, 1.0);
      if (slotVol > 0.002) {
        float cw = bw * slotVol;
        if (u_physicalMix == 1) {
          bladeRgbAccum += rgbToRyb01(slotRes.rgb) * cw;
          bladeLumaAccum += rgbLuma(slotRes.rgb) * cw;
        } else {
          bladeRgbAccum += slotRes.rgb * cw;
        }
        bladeColW += cw;
      }
      bladeVolAccum += slotVol * bw;
      bladeWAccum += bw;
    }
  }

  if (u_stackHeight == 1) {
    float rProbe = u_radius * 0.45;
    vec2 probeOffsets[5] = vec2[5](
      vec2(0.0, 0.0), vec2(rProbe, 0.0), vec2(-rProbe, 0.0), vec2(0.0, rProbe), vec2(0.0, -rProbe)
    );
    for (int k = 0; k < 5; k++) {
      vec2 sp = u_to + probeOffsets[k];
      if (inSelWorld(sp)) {
        vec2 spUv = clamp((sp - u_simOrigin) / 1024.0, u_uvClamp.xy, u_uvClamp.zw);
        vec4 stC = texture(u_state, spUv);
        if (!(stC.b >= 0.0 && stC.a < -0.5)) {
          bool wakeC = (u_prevDistTotal > 0.001) && (stC.b >= 0.0) && (u_prevDistTotal >= stC.b) && ((u_prevDistTotal - stC.b) <= knifeWakeSpan);
          float zC = (wakeC && stC.a > 0.0) ? stC.a : max(0.0, stC.r);
          localMaxZ = max(localMaxZ, zC);
        }
      }
    }
  }

  vec3 bladeCol = bladeColW > 0.0001 ? clamp(bladeRgbAccum / bladeColW, 0.0, 1.0) : vec3(0.0);
  if (bladeColW > 0.0001 && u_physicalMix == 1) bladeCol = rybToRgb01Match(bladeCol, bladeLumaAccum / bladeColW);
  float bladeMass = (bladeColW > 0.0001 && bladeWAccum > 0.01) ? clamp(bladeVolAccum / bladeWAccum, 0.0, 1.0) : 0.0;

  float bladeCov = smoothstep(0.16, 0.48, maxTipA);
  float bladeMove = smoothstep(0.01, 0.14, u_safeDist);
  float digFrac = clamp(u_pressureCrush, 0.0, 1.0);
  float curH = (u_stackHeight == 1) ? max(0.0, srcS.r) : 0.0;

  if (bladeCov <= 0.005) {
    outPaint = srcP;
    outState = srcS;
    return;
  }

  float hoverMargin = 0.12;
  float digCurve = pow(digFrac, 1.12);
  float targetZ = localMaxZ * max(0.0, 1.0 - digCurve);
  float engageW = smoothstep(0.0, 0.004, digFrac);
  float knifeZ = mix(localMaxZ + hoverMargin, targetZ, engageW);
  float hitTall = smoothstep(knifeZ, knifeZ + max(0.12, min(0.35, localMaxZ * 0.18)), curH);

  // If blade is clean (no picked-up paint) AND canvas height is at/below knifeZ (or hovering at 0%), glide untouched!
  if ((bladeMass <= 0.005 || engageW <= 0.005) && curH <= knifeZ + 0.002 && (u_stackHeight == 1 || digFrac < 0.72)) {
    outPaint = srcP;
    outState = srcS;
    return;
  }

  if (bladeMove <= 0.005) {
    float initFlatH = (curH > knifeZ) ? mix(curH, knifeZ, bladeCov) : curH;
    if (u_stackHeight == 0) initFlatH = 0.0;
    bool dabCut = curH > knifeZ;
    float dabB = dabCut ? max(srcS.b, u_prevDistTotal) : srcS.b;
    float dabA = dabCut ? max(srcS.b < -50000.0 ? curH : max(0.0, srcS.a), curH) : srcS.a;
    outPaint = srcP;
    outState = vec4(initFlatH, srcS.g, dabB, dabA);
    return;
  }

  // Canvas-level scrape factor: active only when blade presses down right onto/into canvas relief
  float nearCanvas = 1.0 - smoothstep(0.08, 0.95, knifeZ);
  float pressDown = smoothstep(0.55, 0.96, digFrac);
  float scrapeCanvas = nearCanvas * pressDown;

  // Crisp short-step forward directional cut + slight lateral push when heavily loaded
  float pushLatSign = dot(segRVec, sPerp) >= 0.0 ? 1.0 : -1.0;
  float cutContact = max(hitTall, scrapeCanvas * smoothstep(0.015, 0.12, srcP.a));
  float forwardDrag = clamp(max(u_safeDist, 0.65) * (0.48 + 0.34 * digFrac) * (1.02 - u_viscosity * 0.14), 0.0, 2.8) * bladeMove;
  float lateralPush = (0.15 + 0.95 * bladeMass) * (0.25 + 0.65 * digFrac) * smoothstep(0.20, 0.95, absPerp) * bladeMove;
  vec2 pullVec = sDir * forwardDrag + sPerp * (pushLatSign * lateralPush);
  vec2 uvBack = clamp(v_uv - pullVec * u_texel, u_uvClamp.xy, u_uvClamp.zw);
  if (!inSelWorld(u_simOrigin + uvBack * 1024.0)) uvBack = v_uv;

  vec4 pBack = texture(u_paint, uvBack);
  float hBack = (u_stackHeight == 1) ? texture(u_state, uvBack).r : 0.0;

  // Heightmap Sync:
  // - Hovering above canvas valleys (scrapeCanvas low): high hills of canvas heightmap grab paint from the blade;
  // - Scraping at canvas level (scrapeCanvas high): blade rides on peaks and pushes/packs paint into valleys/holes!
  float paperHeight = (u_hasSurface == 1)
    ? clamp(sHeight * 0.84 + (1.0 - sCavity) * 0.16, 0.0, 1.0)
    : clamp(0.50 + 0.26 * sin(wp.x * 0.72 + wp.y * 0.19) * sin(wp.y * 0.74 - wp.x * 0.17) + 0.14 * sin(wp.x * 1.45 - wp.y * 1.32), 0.0, 1.0);
  float knifeDry = 1.0 - smoothstep(0.02, 0.34, bladeMass);
  float peakLo = mix(0.24 - digFrac * 0.18, 0.54, knifeDry);
  float peakHi = mix(0.76 - digFrac * 0.18, 0.88, knifeDry);
  float peakGrab = smoothstep(peakLo, peakHi, paperHeight);
  float valleyPack = clamp(0.12 + 0.88 * smoothstep(0.86, 0.22, paperHeight), 0.12, 1.0);
  float rawGrainMask = mix(peakGrab, valleyPack, scrapeCanvas);

  float knifeResist = (u_hasSurface == 1) ? clamp(0.32 + 0.68 * u_surfResist, 0.0, 1.0) : 1.0;
  float knifeShieldBias = smoothstep(0.0, 0.12, u_heightShield);
  float knifeSealFloor = mix(0.28, 0.06, u_heightShield);
  float knifeSealTop = mix(4.2, 0.72, u_heightShield) * (0.82 + 0.26 * u_surfRelief);
  float knifeHShield = 1.0 - smoothstep(knifeSealFloor, knifeSealTop, max(curH, knifeZ)) * knifeShieldBias;
  float effCushion = (1.0 - knifeHShield) * (1.0 - scrapeCanvas);
  float grainMask = mix(rawGrainMask, 1.0, effCushion);
  float toothInfluence = (u_hasSurface == 1)
    ? mix(u_surfToothWeight * 0.58, 0.98, max(knifeDry, scrapeCanvas)) * knifeResist * (1.0 - effCushion)
    : (knifeDry > 0.02 ? 0.88 * knifeDry * (1.0 - effCushion) : 0.0);
  float knifeTooth = mix(1.0, grainMask, clamp(toothInfluence, 0.0, 1.0));

  // Shear existing paint ONLY where the steel blade actually cuts/scrapes into it (peaks > knifeZ, or canvas-level scrape)
  float shearStepScale = (u_prevDistTotal <= 0.001) ? 1.0 : clamp(u_safeDist / max(1.8, u_radius * 0.22), 0.18, 0.78);
  float localShearW = clamp(bladeCov * cutContact * (0.28 + 0.40 * digFrac) * (0.72 + 0.28 * u_pickupRatio) * shearStepScale, 0.0, 0.72);

  vec4 smeared = mixPremulPaint(srcP, pBack, localShearW, u_physicalMix);
  float thickCoverageLock = smoothstep(0.10, 0.95, max(curH, srcP.a));
  float valleyHold = (u_hasSurface == 1) ? mix(0.94, mix(0.28, 0.94, valleyPack), scrapeCanvas * knifeResist) : 0.92;
  float minWallA = srcP.a * mix(0.96, valleyHold, digFrac * cutContact);
  if (srcP.a > 0.01 && smeared.a < minWallA && thickCoverageLock > 0.01) {
    float holdA = mix(smeared.a, minWallA, thickCoverageLock * bladeCov);
    vec3 blendCol = smeared.a > 0.002 ? clamp(smeared.rgb / smeared.a, 0.0, 1.0) : clamp(srcP.rgb / srcP.a, 0.0, 1.0);
    smeared = vec4(blendCol * holdA, holdA);
  }

  // Spread carried paint from blade cleanly forward (never tube color);
  // above canvas -> catches on paper hills; at canvas scrape -> pushes paint into valleys/holes!
  float depGate = smoothstep(0.004, 0.045, bladeMass) * bladeMove * engageW;
  float depAlpha = 0.0;
  if (depGate > 0.002) {
    float depScale = (u_prevDistTotal <= 0.001) ? 1.0 : clamp(u_safeDist / max(1.5, u_radius * 0.16), 0.24, 1.0);
    float bladeCarryStrength = smoothstep(0.004, 0.24, bladeMass);
    float dirtyPeakBoost = mix(1.0, 0.72 * smoothstep(0.004, 0.18, bladeMass), knifeDry);
    float coatAlpha = mix(bladeCarryStrength, dirtyPeakBoost, knifeDry);
    depAlpha = clamp(
      coatAlpha * bladeCov * u_paintSupply * u_strokeOpacity *
      (0.45 + 0.55 * max(u_pressure, digFrac)) * knifeTooth * depGate * depScale,
      0.0,
      mix(0.95, 0.68, knifeDry * (1.0 - scrapeCanvas * 0.6))
    );
    if (depAlpha > 0.002) {
      if (smeared.a <= 0.004) {
        smeared = vec4(bladeCol * depAlpha, depAlpha);
      } else {
        float outA = clamp(depAlpha + smeared.a * (1.0 - depAlpha * 0.65), 0.0, 1.0);
        float blendT = clamp((depAlpha / max(0.001, outA)) * (isSameWake ? 0.58 : 0.78), 0.0, 0.88);
        vec3 rawSCol = clamp(smeared.rgb / smeared.a, 0.0, 1.0);
        vec3 sCol = mix(bladeCol, rawSCol, smoothstep(0.008, 0.04, smeared.a));
        vec3 outC = mixPaintCol(sCol, bladeCol, blendT, u_physicalMix);
        smeared = vec4(outC * outA, outA);
      }
    }
  }

  if (u_alphaLock == 1) {
    float lockA = srcP.a;
    vec3 cOut = smeared.a > 0.002 ? clamp(smeared.rgb / smeared.a, 0.0, 1.0) : vec3(0.0);
    smeared = lockA > 0.002 ? vec4(cOut * lockA, lockA) : vec4(0.0);
  }

  // Mass-conserving Heightfield Slice & Bounded Spread (never creates tall impasto out of nowhere)
  bool wasBlank = (srcP.a <= 0.02 && curH <= 0.002) || (srcS.b >= 0.0 && srcS.a < -0.5);
  float clampedCurH = (curH > knifeZ) ? mix(curH, knifeZ, bladeCov) : curH;
  float clampedBackH = (curH > knifeZ) ? min(hBack, knifeZ) : curH;
  float shearedH = mix(clampedCurH, clampedBackH, clamp(localShearW * 0.70, 0.0, 0.80));
  float carriedSpreadH = bladeMass * bladeCov * u_impasto * (0.52 * (1.0 - digFrac * 0.65)) * knifeTooth * depGate;
  float fillRoom = max(0.0, knifeZ - shearedH);
  float thinCarryFilm = wasBlank ? min(0.32, carriedSpreadH * 0.55) : 0.0;
  float addedH = max(min(fillRoom, carriedSpreadH), thinCarryFilm);
  float sideRimMask = wasBlank
    ? 0.0
    : (edgePileFactor * 0.85 * bladeMove * smoothstep(0.75, 1.0, absPerp) * hitTall);
  float rimFade = 1.0 - smoothstep(0.84, 1.0, digFrac);
  float relCutThickness = clamp((curH - clampedCurH) / max(0.6, localMaxZ), 0.0, 1.0);
  float outerKnifeRidge = sideRimMask * u_impasto * (1.0 - digFrac * 0.55) * rimFade * min(1.6, relCutThickness * 1.35 + bladeMass * 0.45);
  float targetKnifeH = clamp(shearedH + addedH + outerKnifeRidge * 0.40, 0.0, ${MAX_HEIGHT.toFixed(1)});

  float nextH;
  if (isSameWake && (hitTall > 0.05 || scrapeCanvas > 0.05)) {
    vec2 stepS1 = sDir * (1.25 * u_texel);
    float hL1 = texture(u_state, clamp(v_uv - stepS1, u_uvClamp.xy, u_uvClamp.zw)).r;
    float hR1 = texture(u_state, clamp(v_uv + stepS1, u_uvClamp.xy, u_uvClamp.zw)).r;
    float capNbr = max(knifeZ, carriedSpreadH);
    float smoothLongH = clampedCurH * 0.56 + (min(hL1, capNbr) + min(hR1, capNbr)) * 0.22;
    nextH = mix(smoothLongH, targetKnifeH, bladeCov);
  } else {
    nextH = targetKnifeH;
  }

  float maxPlanarH = max(max(knifeZ, thinCarryFilm), outerKnifeRidge * 0.40);
  nextH = mix(nextH, min(nextH, maxPlanarH), bladeCov);
  if (digFrac >= 0.995) {
    float valleyResidualH = (u_hasSurface == 1) ? (0.08 * valleyPack * clamp(smeared.a, 0.0, 1.0)) : 0.0;
    nextH = mix(nextH, valleyResidualH, bladeCov);
  }
  if (u_stackHeight == 0 || smeared.a <= 0.002) nextH = 0.0;

  bool didModify = (cutContact > 0.01) || (depAlpha > 0.002) || (curH > knifeZ);
  float nextTagB = didModify ? u_prevDistTotal : srcS.b;
  float nextTagA = wasBlank
    ? (depAlpha > 0.002 ? -1.0 : srcS.a)
    : (didModify ? max(srcS.b < -50000.0 ? curH : max(0.0, srcS.a), curH) : srcS.a);
  float knifeWet = bladeCov * clamp(bladeMass * (1.0 - knifeDry * 0.8) + hitTall * 0.35, 0.0, 1.0) * smoothstep(0.01, 0.25, u_impasto);
  outPaint = smeared;
  outState = vec4(nextH, max(srcS.g * 0.94, knifeWet), nextTagB, nextTagA);
}
`;

// Real-time 3x3 Sobel + Cavity Ambient Occlusion + Glossy Oil Specular Lighting Shader
const OIL_LIGHT_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;
in vec2 v_uv;

uniform sampler2D u_paint;
uniform sampler2D u_state;
uniform sampler2DArray u_surfaceMap;
uniform sampler2D u_selMask;
uniform sampler2D u_origLit;

uniform vec2 u_texel;
uniform vec4 u_uvClamp;
uniform int u_doShade;
uniform float u_bumpScale;
uniform float u_diffIntensity;
uniform float u_rimMax;
uniform float u_specScale;
uniform int u_hasSurface;
uniform vec2 u_simOrigin;
uniform float u_surfaceInvScale;
uniform float u_surfaceBiomeMix;
uniform float u_surfaceAllowRotate;
uniform float u_surfaceScaleSpread;
uniform float u_surfacePatchMix;
uniform float u_surfRelief;
uniform float u_heightShield;
uniform int u_hasSelMask;
uniform vec4 u_selMaskRect;

out vec4 outLit;

${GLSL_SURFACE_BIOME_SAMPLER}

bool inSelWorld(vec2 wp) {
  if (u_hasSelMask == 0) return true;
  vec2 mUv = (wp - u_selMaskRect.xy) / u_selMaskRect.zw;
  if (mUv.x < 0.0 || mUv.x > 1.0 || mUv.y < 0.0 || mUv.y > 1.0) return false;
  return texture(u_selMask, mUv).a >= 0.5;
}

float sampleSelHeight(vec2 uv, float fallbackH) {
  if (u_hasSelMask == 1 && !inSelWorld(u_simOrigin + uv * 1024.0)) return fallbackH;
  return texture(u_state, uv).r;
}

void main() {
  vec4 st = texture(u_state, v_uv);
  // Any pixel not modified in the current stroke keeps exact pre-stroke canvas color
  // -> ZERO visible square solver box & ZERO double-shading!
  if (st.b < -50000.0) {
    outLit = texture(u_origLit, v_uv);
    return;
  }

  vec4 p = texture(u_paint, v_uv);
  vec2 wp = u_simOrigin + gl_FragCoord.xy;
  if (!inSelWorld(wp)) {
    outLit = texture(u_origLit, v_uv);
    return;
  }
  if (p.a <= 0.002) {
    outLit = vec4(0.0);
    return;
  }

  vec3 col = clamp(p.rgb / p.a, 0.0, 1.0);
  if (u_doShade == 0) {
    outLit = p;
    return;
  }

  float h = st.r;
  float wet = clamp(st.g, 0.0, 1.0);
  if (h <= 0.004 && (u_hasSurface == 0 || u_surfRelief <= 0.01)) {
    outLit = p;
    return;
  }

  float uL = max(u_uvClamp.x, v_uv.x - u_texel.x);
  float uR = min(u_uvClamp.z, v_uv.x + u_texel.x);
  float vT = max(u_uvClamp.y, v_uv.y - u_texel.y);
  float vB = min(u_uvClamp.w, v_uv.y + u_texel.y);

  float tl = sampleSelHeight(vec2(uL, vT), h);
  float tc = sampleSelHeight(vec2(v_uv.x, vT), h);
  float tr = sampleSelHeight(vec2(uR, vT), h);
  float ml = sampleSelHeight(vec2(uL, v_uv.y), h);
  float mr = sampleSelHeight(vec2(uR, v_uv.y), h);
  float bl = sampleSelHeight(vec2(uL, vB), h);
  float bc = sampleSelHeight(vec2(v_uv.x, vB), h);
  float br = sampleSelHeight(vec2(uR, vB), h);

  float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
  float gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);

  float alphaRelief = smoothstep(0.06, 0.55, p.a);
  vec2 nxy = vec2(-gx, -gy) * (u_bumpScale * mix(0.32, 1.0, alphaRelief));
  float surfVis = 0.0;
  if (u_hasSurface == 1 && u_surfRelief > 0.01) {
    vec4 sSample = sampleSurfaceMapBiome(u_surfaceMap, wp, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix);
    vec2 surfSlope = (sSample.gb - 0.5) * 2.0;
    float shieldBias = smoothstep(0.0, 0.12, u_heightShield);
    float sealFloor = mix(0.28, 0.06, u_heightShield);
    float sealTop = mix(4.2, 0.72, u_heightShield) * (0.82 + 0.26 * u_surfRelief);
    float shieldFade = 1.0 - smoothstep(sealFloor, sealTop, h) * shieldBias;
    float bumpGate = smoothstep(0.002, 0.05, u_bumpScale);
    float paintVisGate = smoothstep(0.015, 0.14, p.a);
    surfVis = clamp(u_surfRelief * shieldFade * bumpGate * paintVisGate, 0.0, 1.0);
    nxy += -surfSlope * (surfVis * 0.74);
  }
  float nMag = length(nxy);
  if (nMag > 0.001) {
    nxy *= (nMag / (1.0 + nMag * 0.32)) / nMag;
  }
  float invLen = inversesqrt(dot(nxy, nxy) + 1.0);
  vec3 n = vec3(nxy * invLen, invLen);

  float avgNbrH = (tl + tc + tr + ml + mr + bl + bc + br) * 0.125;
  float minAxisH = max(min(ml, mr), min(tc, bc));
  float interiorCavity = smoothstep(0.0, 0.45, minAxisH);
  float reliefExist = smoothstep(0.35, 1.8, max(h, avgNbrH));
  float cavityOcc = clamp((avgNbrH - h) * 0.032, 0.0, 0.14) * reliefExist * interiorCavity * alphaRelief;

  // Gate specular & rim white glow strictly by actual paint opacity, height, and true wetness
  // so dry/scumbled strokes, matte media, and empty-brush pressure crushes NEVER emit white gloss!
  float thinGate = smoothstep(0.20, 0.72, p.a) * smoothstep(0.24, 1.45, h);
  float wetSpec = smoothstep(0.28, 0.72, wet);

  float dryMatte = 1.0 - wetSpec;
  float maxLocalH = max(h, avgNbrH);
  float nzBiasW = mix(0.08, 0.496, max(wetSpec, smoothstep(0.8, 2.8, h)));
  float dDot = n.x * -0.54 + n.y * -0.68 + (n.z - 1.0) * nzBiasW;
  float dryFloorLift = mix(0.84, 0.93, dryMatte * (1.0 - smoothstep(0.6, 2.6, maxLocalH)));
  float baseShadowFloor = mix(dryFloorLift, 0.66, smoothstep(0.4, 3.8, maxLocalH) * mix(0.45, 1.0, wetSpec));
  float shadowFloor = mix(mix(0.96, 0.80, surfVis), baseShadowFloor, alphaRelief);
  float dryDiffScale = mix(1.0, mix(0.42, 0.82, smoothstep(0.4, 2.6, maxLocalH)), dryMatte);
  float effDiff = max(u_diffIntensity * mix(0.28, 1.0, alphaRelief) * dryDiffScale, u_diffIntensity * 0.78 * surfVis);
  float effCavity = cavityOcc * mix(0.35, 1.0, wetSpec);
  float shade = clamp(1.0 + dDot * effDiff - effCavity, shadowFloor, 1.50);
  float rimLift = dDot > 0.0 ? (dDot * u_rimMax / 255.0) * thinGate * wetSpec : 0.0;

  float spec = 0.0;
  if (u_specScale > 0.005 && u_bumpScale > 0.005) {
    float ndoth = n.x * -0.305 + n.y * -0.384 + n.z * 0.871;
    if (ndoth > 0.0) {
      float nd2 = ndoth * ndoth;
      float nd4 = nd2 * nd2;
      float nd8 = nd4 * nd4;
      float nd24 = nd8 * nd8 * nd8;
      float hMask = h > 2.2 ? 1.0 : (h * 0.45);
      spec = (nd24 * (135.0 / 255.0) + nd4 * (22.0 / 255.0)) * u_specScale * hMask * wetSpec * thinGate * smoothstep(0.01, 0.08, u_bumpScale);
    }
  }

  vec3 litRgb = clamp(col * shade + vec3(rimLift + spec), 0.0, 1.0);
  outLit = vec4(litRgb * p.a, p.a);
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

export class GpuOilSolver {
  constructor(gpuRenderer, opts = {}) {
    this.gpuRenderer = gpuRenderer;
    this.gl = gpuRenderer.gl;
    this.ready = false;
    this._resourcesReady = false;
    this._pipelinesWarmed = false;
    this._pendingProgs = new Map();
    this._initPromise = null;

    this.active = false;
    this.activeLayer = -1;
    this.activeProjId = 'default';
    this.curWorkIdx = 0;
    this.curResIdx = 0;
    this.hasReservoir = false;

    this.lastShadeParams = { isShading: true, impasto: 0.75, gloss: 0.85, heightShield: 0.65 };
    this.activeTiles = new Map();
    this.tilePool = [];
    this.touchedChunks = new Map();

    // Persistent stackable archive: key = `${projId}|${layer}|${tx},${ty}`
    this.passiveTiles = new Map();
    this._passiveTick = 0;
    this._beforePassiveSnap = null;
    this._strokeProjId = 'default';
    this._strokeLayer = -1;

    this.tipBuf = new Uint8Array(64 * 64 * 4);
    this.clumpUploadBuf = new Float32Array(MAX_CLUMPS * 2 * 4);
    this._packReadBuf = new Uint8Array(TILE_SIZE * TILE_SIZE * 4);
    this._resReadBuf = new Uint8Array(MAX_CLUMPS * 4);
    this._lastResSyncTime = 0;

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
        label: 'Oil:rectMap',
        tier: 'core',
        uniforms: ['u_srcRect', 'u_dstRect', 'u_uvSubRect', 'u_tex']
      },
      {
        prop: 'progSeedHeight',
        locsProp: 'seedLocs',
        vs: QUAD_UNIT_VS,
        fs: SEED_HEIGHT_FS,
        label: 'Oil:seedHeight',
        tier: 'core',
        uniforms: ['u_paint']
      },
      {
        prop: 'progPickup',
        locsProp: 'pickupLocs',
        vs: QUAD_UNIT_VS,
        fs: OIL_PICKUP_FS,
        label: 'Oil:pickup',
        tier: 'core',
        uniforms: [
          'u_reservoirPrev', 'u_clumpTex', 'u_paint', 'u_state', 'u_selMask',
          'u_workOrigin', 'u_workSize', 'u_uvClamp', 'u_clumpCount', 'u_mode',
          'u_pickupRatio', 'u_viscosity', 'u_pressure', 'u_pressureCrush', 'u_impasto', 'u_depleteStep', 'u_depleteEnabled',
          'u_physicalMix', 'u_stackHeight', 'u_hasSelMask', 'u_selMaskRect', 'u_tubeColor', 'u_prevTubeColor', 'u_to', 'u_radius', 'u_safeDist', 'u_prevDistTotal', 'u_stepJitter'
        ]
      },
      {
        prop: 'progDeposit',
        locsProp: 'depositLocs',
        vs: QUAD_UNIT_VS,
        fs: OIL_DEPOSIT_FS,
        label: 'Oil:deposit',
        tier: 'core',
        uniforms: [
          'u_paint', 'u_state', 'u_tip', 'u_clumpTex', 'u_reservoir', 'u_surfaceMap', 'u_selMask',
          'u_simOrigin', 'u_texel', 'u_uvClamp', 'u_from', 'u_to', 'u_dir', 'u_prevDir',
          'u_safeDist', 'u_prevDistTotal', 'u_radius', 'u_coarseReachR', 'u_rotCos', 'u_rotSin',
          'u_mode', 'u_clumpCount', 'u_clumpSizeScale', 'u_impasto', 'u_viscosity', 'u_pickupRatio', 'u_pressure',
          'u_pressureCrush', 'u_furrowDepth', 'u_hairContrast', 'u_strokeOpacity', 'u_paintSupply',
          'u_tipHardness', 'u_surfToothWeight', 'u_heightShield', 'u_stackHeight', 'u_alphaLock', 'u_physicalMix',
          'u_hasSurface', 'u_surfaceInvScale', 'u_surfaceBiomeMix', 'u_surfaceAllowRotate',
          'u_surfaceScaleSpread', 'u_surfacePatchMix', 'u_surfaceSeed', 'u_surfaceDebrisOffMask',
          'u_surfSlip', 'u_surfResist', 'u_surfChannel', 'u_surfRelief',
          'u_hasSelMask', 'u_selMaskRect', 'u_nSteps'
        ]
      },
      {
        prop: 'progLight',
        locsProp: 'lightLocs',
        vs: QUAD_UNIT_VS,
        fs: OIL_LIGHT_FS,
        label: 'Oil:light',
        tier: 'core',
        uniforms: [
          'u_paint', 'u_state', 'u_surfaceMap', 'u_selMask', 'u_origLit', 'u_texel', 'u_uvClamp', 'u_doShade',
          'u_bumpScale', 'u_diffIntensity', 'u_rimMax', 'u_specScale',
          'u_hasSurface', 'u_simOrigin', 'u_surfaceInvScale', 'u_surfaceBiomeMix',
          'u_surfaceAllowRotate', 'u_surfaceScaleSpread', 'u_surfacePatchMix', 'u_surfaceSeed', 'u_surfaceDebrisOffMask',
          'u_surfRelief', 'u_heightShield',
          'u_hasSelMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progUnpremult',
        locsProp: 'unpremultLocs',
        vs: QUAD_UNIT_VS,
        fs: UNPREMULT_FS,
        label: 'Oil:unpremult',
        tier: 'core',
        uniforms: ['u_tex']
      },
      {
        prop: 'progPackState',
        locsProp: 'packLocs',
        vs: QUAD_UNIT_VS,
        fs: PACK_STATE_FS,
        label: 'Oil:packState',
        tier: 'aux',
        uniforms: ['u_state']
      },
      {
        prop: 'progUnpackState',
        locsProp: 'unpackLocs',
        vs: QUAD_UNIT_VS,
        fs: UNPACK_STATE_FS,
        label: 'Oil:unpackState',
        tier: 'aux',
        uniforms: ['u_packed']
      }
    ];
    return this._programSpecs;
  }

  _ensureAux(prop) {
    if (this[prop]) return true;
    const specs = this._getProgramSpecs();
    const spec = specs.find((s) => s.prop === prop);
    if (!spec) return false;
    return !!ensureSpecSync(this.gl, this, spec);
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
    if (!hasHalfFloat) return false;

    this.workStateA = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true, true);
    this.workStateB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true, true);
    this.workPaintA = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true, true);
    this.workPaintB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true, true);
    this.workOrigLit = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false, true);
    this.workLit = this._makeTexFBO(WORK_SIZE, WORK_SIZE, true, true);
    this.workUnpremult = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false, false);
    this.packScratch = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false, false);

    this.resA = this._makeTexFBO(MAX_CLUMPS, 2, true, false);
    this.resB = this._makeTexFBO(MAX_CLUMPS, 2, true, false);
    this.resReadTex = this._makeTexFBO(MAX_CLUMPS, 1, false, false);
    this.chunkBlitFbo = gl.createFramebuffer();

    if (!this.workStateA || !this.workStateB || !this.workPaintA || !this.workPaintB ||
        !this.workOrigLit || !this.workLit || !this.workUnpremult || !this.packScratch || !this.resA || !this.resB || !this.resReadTex || !this.chunkBlitFbo) {
      this.dispose();
      return false;
    }

    this.mrtWorkA = this._makeMrtFbo(this.workPaintA.tex, this.workStateA.tex);
    this.mrtWorkB = this._makeMrtFbo(this.workPaintB.tex, this.workStateB.tex);
    if (!this.mrtWorkA || !this.mrtWorkB) {
      this.dispose();
      return false;
    }

    // 64x64 bilinear tip mask: R=alpha, G=density bump, B=grayscale luminance
    this.tipTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 64, 64, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    // 48x2 RGBA32F clump state texture (NEAREST, non-color-attachment core WebGL2!)
    this.clumpTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, MAX_CLUMPS, 2, 0, gl.RGBA, gl.FLOAT, null);

    // 256x256 passive unpack staging texture
    this.unpackUploadTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.unpackUploadTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, TILE_SIZE, TILE_SIZE, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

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

  _allocTileGpu() {
    const paint = this._makeTexFBO(TILE_SIZE, TILE_SIZE, true, true);
    if (!paint) return null;
    const state = this._makeTexFBO(TILE_SIZE, TILE_SIZE, true, true);
    if (!state) {
      this.gl.deleteFramebuffer(paint.fbo);
      this.gl.deleteTexture(paint.tex);
      return null;
    }
    const origLit = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false, true);
    if (!origLit) {
      this.gl.deleteFramebuffer(paint.fbo);
      this.gl.deleteTexture(paint.tex);
      this.gl.deleteFramebuffer(state.fbo);
      this.gl.deleteTexture(state.tex);
      return null;
    }
    return {
      tx: 0, ty: 0, wx: 0, wy: 0,
      dirty: false, minX: TILE_SIZE, minY: TILE_SIZE, maxX: 0, maxY: 0,
      paint, state, origLit
    };
  }

  _destroyTileGpu(t) {
    if (!t || !this.gl) return;
    if (t.paint) {
      if (t.paint.fbo) this.gl.deleteFramebuffer(t.paint.fbo);
      if (t.paint.tex) this.gl.deleteTexture(t.paint.tex);
    }
    if (t.state) {
      if (t.state.fbo) this.gl.deleteFramebuffer(t.state.fbo);
      if (t.state.tex) this.gl.deleteTexture(t.state.tex);
    }
    if (t.origLit) {
      if (t.origLit.fbo) this.gl.deleteFramebuffer(t.origLit.fbo);
      if (t.origLit.tex) this.gl.deleteTexture(t.origLit.tex);
    }
  }

  _releaseAllTiles() {
    this.activeTiles.forEach((t) => {
      if (this.tilePool.length < MAX_POOL_TILES) {
        this.tilePool.push(t);
      } else {
        this._destroyTileGpu(t);
      }
    });
    this.activeTiles.clear();
  }

  _srcPaint() { return this.curWorkIdx === 0 ? this.workPaintA : this.workPaintB; }
  _dstPaint() { return this.curWorkIdx === 0 ? this.workPaintB : this.workPaintA; }
  _srcState() { return this.curWorkIdx === 0 ? this.workStateA : this.workStateB; }
  _dstState() { return this.curWorkIdx === 0 ? this.workStateB : this.workStateA; }
  _dstMrt() { return this.curWorkIdx === 0 ? this.mrtWorkB : this.mrtWorkA; }
  _swapWork() { this.curWorkIdx = 1 - this.curWorkIdx; }

  _srcRes() { return this.curResIdx === 0 ? this.resA : this.resB; }
  _dstRes() { return this.curResIdx === 0 ? this.resB : this.resA; }
  _swapRes() { this.curResIdx = 1 - this.curResIdx; }

  _getPassiveKey(projId, layer, tx, ty) {
    return `${projId || 'default'}|${layer}|${tx},${ty}`;
  }

  _captureTileChunkRevs(engine, layer, wx, wy) {
    const revs = [];
    if (!engine) return revs;
    const sCX = engine.isStatic ? 0 : Math.floor(wx / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor((wx + TILE_SIZE - 1) / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor(wy / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor((wy + TILE_SIZE - 1) / engine.chunkSize);
    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const id = engine.isStatic ? '0,0' : `${cx},${cy}`;
        const chunk = engine.isStatic ? engine._getChunk(0, 0) : engine.chunks.get(id);
        const rev = chunk
          ? (chunk.nonOilRev ? (chunk.nonOilRev[layer] || 0) : 0)
          : -1;
        revs.push(id, rev);
      }
    }
    return revs;
  }

  _revsMatchPassive(engine, layer, entry) {
    if (!engine || !entry || !entry.chunkRevs) return false;
    const revs = entry.chunkRevs;
    let allChunksEmpty = true;
    let checkedChunk = false;
    for (let i = 0; i < revs.length; i += 2) {
      const id = revs[i];
      const expected = revs[i + 1];
      const chunk = engine.isStatic ? engine._getChunk(0, 0) : engine.chunks.get(id);
      if (!chunk) return expected === -1;
      checkedChunk = true;
      if (!chunk.isEmpty || !chunk.isEmpty[layer]) {
        allChunksEmpty = false;
      }
      const actual = chunk.nonOilRev ? (chunk.nonOilRev[layer] || 0) : 0;
      if (actual !== expected) return false;
    }
    // Never re-hydrate passive paint over chunks that are now completely empty (e.g. after Undo/Clear)
    if (checkedChunk && allChunksEmpty) return false;
    return true;
  }

  getValidPassiveEntry(engine, layer, tx, ty, projId = null) {
    const pId = projId || engine?.currentProjectId || 'default';
    const key = this._getPassiveKey(pId, layer, tx, ty);
    const entry = this.passiveTiles.get(key) || null;
    if (!entry) return null;
    if (!this._revsMatchPassive(engine, layer, entry)) {
      this.passiveTiles.delete(key);
      return null;
    }
    return entry;
  }

  uploadTipMaps(tipRaw, tipBump, tipGray, res = 64, tipVersion = null) {
    if (!this.ready || !this.tipTex || !tipRaw || !tipBump) return;
    if (tipVersion !== null && this._uploadedTipVersion === tipVersion) return;
    this._uploadedTipVersion = tipVersion;
    const gl = this.gl;
    const len = res * res;
    for (let i = 0; i < len; i++) {
      const p4 = i * 4;
      const a = tipRaw[i] <= 0 ? 0 : (tipRaw[i] >= 1 ? 255 : (tipRaw[i] * 255.0 + 0.5) | 0);
      const b = tipBump[i] <= 0 ? 0 : (tipBump[i] >= 1 ? 255 : (tipBump[i] * 255.0 + 0.5) | 0);
      const g = tipGray ? (tipGray[i] <= 0 ? 0 : (tipGray[i] >= 1 ? 255 : (tipGray[i] * 255.0 + 0.5) | 0)) : 128;
      this.tipBuf[p4] = a;
      this.tipBuf[p4 + 1] = b;
      this.tipBuf[p4 + 2] = g;
      this.tipBuf[p4 + 3] = 255;
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, res, res, gl.RGBA, gl.UNSIGNED_BYTE, this.tipBuf);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  }

  reloadReservoir(r01, g01, b01, load01 = 1.0) {
    if (!this.ready || !this.gl || this.gl.isContextLost()) return;
    const gl = this.gl;
    gl.enable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.viewport(0, 0, MAX_CLUMPS, 2);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.resA.fbo);
    gl.scissor(0, 0, MAX_CLUMPS, 1);
    gl.clearColor(r01, g01, b01, load01);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.scissor(0, 1, MAX_CLUMPS, 1);
    gl.clearColor(0.0, 0.0, 0.0, 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.resB.fbo);
    gl.scissor(0, 0, MAX_CLUMPS, 1);
    gl.clearColor(r01, g01, b01, load01);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.scissor(0, 1, MAX_CLUMPS, 1);
    gl.clearColor(0.0, 0.0, 0.0, 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.curResIdx = 0;
    this.hasReservoir = true;
    this._lastResSyncTime = 0;
  }

  readReservoirSummary(clumpCount = 22, force = false) {
    const gl = this.gl;
    if (!this.ready || !this.hasReservoir || !this.resReadTex || !gl || gl.isContextLost()) return null;
    const now = performance.now();
    if (!force && (now - this._lastResSyncTime) < 90) return null;
    this._lastResSyncTime = now;

    const count = Math.max(1, Math.min(MAX_CLUMPS, clumpCount | 0));
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, MAX_CLUMPS, 1);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.resReadTex.fbo);
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_srcRect, 0, 0, MAX_CLUMPS, 1);
    gl.uniform4f(this.rectLocs.u_dstRect, 0, 0, MAX_CLUMPS, 1);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 0.5);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._srcRes().tex);
    gl.uniform1i(this.rectLocs.u_tex, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.readPixels(0, 0, count, 1, gl.RGBA, gl.UNSIGNED_BYTE, this._resReadBuf);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    let sumLoad = 0;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let colW = 0;
    const loads = new Array(count);
    for (let i = 0; i < count; i++) {
      const p4 = i * 4;
      const a = this._resReadBuf[p4 + 3] / 255.0;
      loads[i] = a;
      sumLoad += a;
      if (a > 0.005) {
        sumR += this._resReadBuf[p4] * a;
        sumG += this._resReadBuf[p4 + 1] * a;
        sumB += this._resReadBuf[p4 + 2] * a;
        colW += a;
      }
    }
    return {
      avgLoad: sumLoad / count,
      loads,
      color: colW > 0.005
        ? { r: Math.round(sumR / colW), g: Math.round(sumG / colW), b: Math.round(sumB / colW) }
        : null
    };
  }

  _preparePrewarmState(tipRaw, tipBump, tipGray, tipVersion) {
    if (!this._commitCanvas) {
      this._commitCanvas = document.createElement('canvas');
      this._commitCanvas.width = TILE_SIZE;
      this._commitCanvas.height = TILE_SIZE;
      this._commitCtx = this._commitCanvas.getContext('2d');
      this._readBuf = new Uint8Array(TILE_SIZE * TILE_SIZE * 4);
    }
    if (tipRaw && tipBump) {
      this.uploadTipMaps(tipRaw, tipBump, tipGray, 64, tipVersion);
    }
  }

  _runPrewarmClear(gl) {
    this.reloadReservoir(0.8, 0.25, 0.12, 1.0);
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, 4, 4);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPaintA.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateA.fbo);
    gl.clearColor(0, 0, -100000.0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  _runPrewarmStep(gl, stepIdx) {
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);

    if (stepIdx === 0) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, 4, 4);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateB.fbo);
      gl.useProgram(this.progSeedHeight);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPaintA.tex);
      gl.uniform1i(this.seedLocs.u_paint, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 1) {
      gl.disable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, 4, 1);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.resB.fbo);
      gl.useProgram(this.progPickup);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.resA.tex);
      gl.uniform1i(this.pickupLocs.u_reservoirPrev, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
      gl.uniform1i(this.pickupLocs.u_clumpTex, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.workPaintA.tex);
      gl.uniform1i(this.pickupLocs.u_paint, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.workStateA.tex);
      gl.uniform1i(this.pickupLocs.u_state, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.pickupLocs.u_selMask, 4);
      gl.uniform1i(this.pickupLocs.u_clumpCount, 4);
      gl.uniform1i(this.pickupLocs.u_mode, 0);
      gl.uniform1i(this.pickupLocs.u_hasSelMask, 0);
      gl.uniform1i(this.pickupLocs.u_physicalMix, 1);
      gl.uniform1i(this.pickupLocs.u_stackHeight, 1);
      gl.uniform2f(this.pickupLocs.u_workOrigin, 0, 0);
      gl.uniform2f(this.pickupLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.pickupLocs.u_uvClamp, 0, 0, 1, 1);
      gl.uniform3f(this.pickupLocs.u_tubeColor, 0.8, 0.25, 0.12);
      gl.uniform3f(this.pickupLocs.u_prevTubeColor, 0.8, 0.25, 0.12);
      gl.uniform1f(this.pickupLocs.u_safeDist, 1.0);
      gl.uniform1f(this.pickupLocs.u_prevDistTotal, 0.0);
      gl.uniform1f(this.pickupLocs.u_pressureCrush, 0.5);
      gl.uniform1f(this.pickupLocs.u_impasto, 0.75);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 2) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, 4, 4);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.mrtWorkB);
      gl.useProgram(this.progDeposit);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPaintA.tex);
      gl.uniform1i(this.depositLocs.u_paint, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workStateA.tex);
      gl.uniform1i(this.depositLocs.u_state, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.depositLocs.u_tip, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
      gl.uniform1i(this.depositLocs.u_clumpTex, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.resB.tex);
      gl.uniform1i(this.depositLocs.u_reservoir, 4);
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, getDummySurfaceArrayTex(gl));
      gl.uniform1i(this.depositLocs.u_surfaceMap, 5);
      gl.uniform1f(this.depositLocs.u_surfacePatchMix, 0.0);
      gl.uniform1f(this.depositLocs.u_surfaceSeed, 1337.0);
      gl.uniform1f(this.depositLocs.u_surfaceDebrisOffMask, 0.0);
      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.depositLocs.u_selMask, 6);
      gl.uniform1f(this.depositLocs.u_safeDist, 1.0);
      gl.uniform1f(this.depositLocs.u_radius, 10.0);
      gl.uniform1f(this.depositLocs.u_coarseReachR, 12.0);
      gl.uniform1i(this.depositLocs.u_nSteps, 1);
      gl.uniform1i(this.depositLocs.u_clumpCount, 1);
      gl.uniform1f(this.depositLocs.u_clumpSizeScale, 1.0);
      gl.uniform1f(this.depositLocs.u_heightShield, 0.65);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 3) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, 4, 4);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workLit.fbo);
      gl.useProgram(this.progLight);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPaintB.tex);
      gl.uniform1i(this.lightLocs.u_paint, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workStateB.tex);
      gl.uniform1i(this.lightLocs.u_state, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, getDummySurfaceArrayTex(gl));
      gl.uniform1i(this.lightLocs.u_surfaceMap, 2);
      gl.uniform1f(this.lightLocs.u_surfacePatchMix, 0.0);
      gl.uniform1f(this.lightLocs.u_surfaceSeed, 1337.0);
      gl.uniform1f(this.lightLocs.u_surfaceDebrisOffMask, 0.0);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.lightLocs.u_selMask, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrigLit.tex);
      gl.uniform1i(this.lightLocs.u_origLit, 4);
      gl.uniform1i(this.lightLocs.u_doShade, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 4) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, 4, 4);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workUnpremult.fbo);
      gl.useProgram(this.progUnpremult);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workLit.tex);
      gl.uniform1i(this.unpremultLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
  }

  prewarmPipelines(engine = null, tipRaw = null, tipBump = null, tipGray = null, tipVersion = null) {
    const gl = this.gl;
    if (!this.ready && !this.ensureReadySync()) return;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao) return;
    this._preparePrewarmState(tipRaw, tipBump, tipGray, tipVersion);
    if (this._pipelinesWarmed) return;

    this._runPrewarmClear(gl);
    for (let s = 0; s < 5; s++) {
      this._runPrewarmStep(gl, s);
    }
    this._restoreDefaultGlState();
    this._pipelinesWarmed = true;
  }

  async prewarmPipelinesAsync(engine = null, tipRaw = null, tipBump = null, tipGray = null, tipVersion = null, opts = {}) {
    const gl = this.gl;
    if (!this.ready && !(await this.ensureReadyAsync(opts))) return false;
    if (!gl || gl.isContextLost() || !this.gpuRenderer?.vao || opts.shouldAbort?.()) return false;
    this._preparePrewarmState(tipRaw, tipBump, tipGray, tipVersion);
    if (this._pipelinesWarmed) return true;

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

  _ensureBackedUp(engine, chunk, cx, cy, wasEmptyOverride = undefined, layerOverride = undefined, markDirty = true) {
    const id = `${cx},${cy}`;
    const touched = this.touchedChunks.get(id);
    const layer = layerOverride !== undefined
      ? layerOverride
      : (this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer);
    const wasEmpty = wasEmptyOverride !== undefined
      ? wasEmptyOverride
      : (touched ? touched.wasEmpty : undefined);
    backupChunkLayer(engine, chunk, id, {
      layer,
      dirtyIsEmpty: false,
      wasEmpty,
      markDirty
    });
  }

  _ensureTile(engine, tx, ty) {
    const key = `${tx},${ty}`;
    let tile = this.activeTiles.get(key);
    if (tile) return tile;

    tile = this.tilePool.length > 0 ? this.tilePool.pop() : this._allocTileGpu();
    if (!tile) return null;

    const gl = this.gl;
    const layer = this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer;
    const projId = this._strokeProjId || engine.currentProjectId || 'default';
    const passiveKey = this._getPassiveKey(projId, layer, tx, ty);
    const passiveEntry = this.passiveTiles.get(passiveKey) || null;

    const exactPassive = !!(passiveEntry && this._revsMatchPassive(engine, layer, passiveEntry));
    if (passiveEntry && !exactPassive) {
      // Drop stale passive cache entry immediately so undo/redo never resurrects outdated tiles
      this.passiveTiles.delete(passiveKey);
    }

    if (this._beforePassiveSnap && !this._beforePassiveSnap.has(passiveKey)) {
      this._beforePassiveSnap.set(passiveKey, exactPassive ? passiveEntry : null);
    }

    tile.tx = tx;
    tile.ty = ty;
    tile.wx = tx * TILE_SIZE;
    tile.wy = ty * TILE_SIZE;
    tile.dirty = false;
    tile.minX = TILE_SIZE;
    tile.minY = TILE_SIZE;
    tile.maxX = 0;
    tile.maxY = 0;

    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);

    // Always snapshot exact pre-stroke lit chunk pixels into tile.origLit
    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.origLit.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_dstRect, tile.wx, tile.wy, TILE_SIZE, TILE_SIZE);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.uniform1i(this.rectLocs.u_tex, 0);

    const sCX = engine.isStatic ? 0 : Math.floor(tile.wx / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor((tile.wx + TILE_SIZE - 1) / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor(tile.wy / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor((tile.wy + TILE_SIZE - 1) / engine.chunkSize);

    for (let cx = sCX; cx <= eCX; cx++) {
      for (let cy = sCY; cy <= eCY; cy++) {
        const chunk = engine.isStatic ? engine._getChunk(0, 0) : engine.chunks.get(`${cx},${cy}`);
        if (!chunk) continue;

        if (chunk.isEmpty && chunk.isEmpty[layer]) {
          if (chunk.gpuDirty && chunk.gpuDirty[layer] && chunk.gpuTextures && chunk.gpuTextures[layer]) {
            gl.deleteTexture(chunk.gpuTextures[layer]);
            chunk.gpuTextures[layer] = null;
            chunk.gpuDirty[layer] = false;
          }
          if (!chunk.gpuTextures || !chunk.gpuTextures[layer]) continue;
        }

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

    const fluidSeed = (!exactPassive && this.gpuRenderer?.fluidSolver?.getValidPassiveEntry)
      ? this.gpuRenderer.fluidSolver.getValidPassiveEntry(engine, layer, tx, ty, projId)
      : null;
    const seedEntry = exactPassive ? passiveEntry : fluidSeed;

    if (seedEntry && seedEntry.unlitBytes && seedEntry.packedStateBytes) {
      // Seed exact unlit pigment & cumulative heightfield for seamless stacking!
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.unpackUploadTex);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, seedEntry.unlitBytes);

      gl.bindFramebuffer(gl.FRAMEBUFFER, tile.paint.fbo);
      gl.useProgram(this.progRectMap);
      gl.uniform4f(this.rectLocs.u_srcRect, 0, 0, 1, 1);
      gl.uniform4f(this.rectLocs.u_dstRect, 0, 0, 1, 1);
      gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
      gl.uniform1i(this.rectLocs.u_tex, 0);
      gl.bindTexture(gl.TEXTURE_2D, this.unpackUploadTex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindTexture(gl.TEXTURE_2D, this.unpackUploadTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, seedEntry.packedStateBytes);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);

      if (!this._ensureAux('progUnpackState')) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        return null;
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, tile.state.fbo);
      gl.useProgram(this.progUnpackState);
      gl.bindTexture(gl.TEXTURE_2D, this.unpackUploadTex);
      gl.uniform1i(this.unpackLocs.u_packed, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      seedEntry.lastUsed = ++this._passiveTick;
    } else {
      // Seed pigment from pre-stroke canvas snapshot & infer baseline thickness from alpha
      gl.bindFramebuffer(gl.FRAMEBUFFER, tile.paint.fbo);
      gl.useProgram(this.progRectMap);
      gl.uniform4f(this.rectLocs.u_srcRect, tile.wx, tile.wy, TILE_SIZE, TILE_SIZE);
      gl.uniform4f(this.rectLocs.u_dstRect, tile.wx, tile.wy, TILE_SIZE, TILE_SIZE);
      gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
      gl.uniform1i(this.rectLocs.u_tex, 0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tile.origLit.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, tile.state.fbo);
      gl.useProgram(this.progSeedHeight);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tile.paint.tex);
      gl.uniform1i(this.seedLocs.u_paint, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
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

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPaintA.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateA.fbo);
    gl.clearColor(0.0, 0.0, -200000.0, 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrigLit.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      gl.uniform4f(this.rectLocs.u_srcRect, t.wx, t.wy, TILE_SIZE, TILE_SIZE);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPaintA.fbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, t.paint.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateA.fbo);
      gl.bindTexture(gl.TEXTURE_2D, t.state.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrigLit.fbo);
      gl.bindTexture(gl.TEXTURE_2D, t.origLit.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    return tiles;
  }

  _storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH, apron) {
    const gl = this.gl;
    const paintTex = this._srcPaint().tex;
    const stateTex = this._srcState().tex;

    const innerX = workX + apron;
    const innerY = workY + apron;
    const innerW = Math.max(1, boxW - apron * 2);
    const innerH = Math.max(1, boxH - apron * 2);

    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);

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

      gl.bindFramebuffer(gl.FRAMEBUFFER, t.paint.fbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, paintTex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, t.state.fbo);
      gl.bindTexture(gl.TEXTURE_2D, stateTex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    const layer = this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer;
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
    gl.bindTexture(gl.TEXTURE_2D, this.workLit.tex);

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
        if (engine.activeSelectionPath && !doesBoxIntersectSelection(engine, ox, oy, ox2, oy2)) continue;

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
        // Capture clean pre-stroke chunk backup BEFORE mutating chunk.gpuTextures[layer] or chunk.isEmpty[layer]!
        this._ensureBackedUp(engine, chunk, cx, cy, wasEmpty, layer, false);
        if (!this.touchedChunks.has(id)) {
          this.touchedChunks.set(id, { cx, cy, chunk, wasEmpty, committed: false });
        }
        if (chunk.isEmpty) chunk.isEmpty[layer] = false;

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.workLit.tex);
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

  beginStroke(engine, _startPoint, tipRaw, tipBump, tipGray, tipVersion, initColor01, initLoad01, resetReservoir) {
    if (!this.ready || !this.gl || this.gl.isContextLost()) return false;
    this._releaseAllTiles();
    this.touchedChunks.clear();
    this.uploadTipMaps(tipRaw, tipBump, tipGray, 64, tipVersion);

    this.activeLayer = engine.activeLayer;
    this._strokeLayer = engine.activeLayer;
    this._strokeProjId = engine.currentProjectId || 'default';
    this._beforePassiveSnap = new Map();
    this.curWorkIdx = 0;
    this.active = true;

    if (resetReservoir || !this.hasReservoir) {
      this.reloadReservoir(initColor01.r, initColor01.g, initColor01.b, initLoad01);
    }
    return true;
  }

  runStep(engine, params) {
    if (!this.ready || !this.active || !this.gl || this.gl.isContextLost()) return;

    const shadeImpasto = params.shadeImpasto !== undefined ? params.shadeImpasto : params.impasto;
    this.lastShadeParams = {
      isShading: params.isShading,
      impasto: shadeImpasto,
      gloss: params.gloss,
      heightShield: params.heightShield !== undefined ? params.heightShield : 0.65
    };

    const apron = 2;
    const pad = (params.extraPad || 14) + apron;
    const needMinX = Math.floor(params.minX - pad);
    const needMinY = Math.floor(params.minY - pad);
    const needMaxX = Math.ceil(params.maxX + pad);
    const needMaxY = Math.ceil(params.maxY + pad);

    const spanX = needMaxX - needMinX;
    const spanY = needMaxY - needMinY;
    const boxW = Math.min(WORK_SIZE, Math.max(8, spanX));
    const boxH = Math.min(WORK_SIZE, Math.max(8, spanY));
    const workX = spanX > WORK_SIZE ? Math.floor((needMinX + needMaxX - boxW) * 0.5) : needMinX;
    const workY = spanY > WORK_SIZE ? Math.floor((needMinY + needMaxY - boxH) * 0.5) : needMinY;

    if (engine.isStatic) {
      const halfW = engine.staticWidth * 0.5;
      const halfH = engine.staticHeight * 0.5;
      if (workX + boxW <= -halfW || workX >= halfW || workY + boxH <= -halfH || workY >= halfH) return;
    }

    const selInfo = this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE);
    if (selInfo.mode === 'allOutside') return;
    const hasSelMask = (selInfo.mode === 'mask' && selInfo.tex) ? 1 : 0;
    const selTex = hasSelMask ? selInfo.tex : this.tipTex;
    const selRect = selInfo.rect || [0, 0, 1, 1];

    const tiles = this._assembleWorkBox(engine, workX, workY, boxW, boxH);
    if (tiles.length === 0) return;

    const gl = this.gl;
    const texel = 1.0 / WORK_SIZE;
    const minU = 0.5 * texel;
    const minV = 0.5 * texel;
    const maxU = (boxW - 0.5) * texel;
    const maxV = (boxH - 0.5) * texel;
    const layer = this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer;
    const layerSet = engine.layerSettings ? engine.layerSettings[layer] : null;
    const alphaLock = (layerSet && layerSet.alphaLock) ? 1 : 0;
    const physicalMix = (engine.physicalColorMix !== false) ? 1 : 0;

    // 1. Upload clump state into 48x2 RGBA32F clumpTex
    const clumpCount = Math.max(1, Math.min(MAX_CLUMPS, params.clumpCount || 22));
    if (params.clumpBuf) {
      this.clumpUploadBuf.set(params.clumpBuf);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MAX_CLUMPS, 2, gl.RGBA, gl.FLOAT, this.clumpUploadBuf);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    }

    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);

    // 2. Per-Clump Pickup & Reservoir Contamination Pass (48x2: row 0 = color/vol, row 1 = z-height/wet)
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, clumpCount, 2);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstRes().fbo);
    gl.useProgram(this.progPickup);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._srcRes().tex);
    gl.uniform1i(this.pickupLocs.u_reservoirPrev, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
    gl.uniform1i(this.pickupLocs.u_clumpTex, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this._srcPaint().tex);
    gl.uniform1i(this.pickupLocs.u_paint, 2);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this._srcState().tex);
    gl.uniform1i(this.pickupLocs.u_state, 3);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, selTex);
    gl.uniform1i(this.pickupLocs.u_selMask, 4);

    gl.uniform2f(this.pickupLocs.u_workOrigin, workX, workY);
    gl.uniform2f(this.pickupLocs.u_workSize, WORK_SIZE, WORK_SIZE);
    gl.uniform4f(this.pickupLocs.u_uvClamp, minU, minV, maxU, maxV);
    gl.uniform1i(this.pickupLocs.u_clumpCount, clumpCount);
    gl.uniform1i(this.pickupLocs.u_mode, params.modeInt);
    gl.uniform1f(this.pickupLocs.u_pickupRatio, params.pickupRatio);
    gl.uniform1f(this.pickupLocs.u_viscosity, params.viscosity);
    gl.uniform1f(this.pickupLocs.u_pressure, params.pressure);
    gl.uniform1f(this.pickupLocs.u_pressureCrush, params.pressureCrush);
    gl.uniform1f(this.pickupLocs.u_impasto, params.impasto);
    gl.uniform1f(this.pickupLocs.u_depleteStep, params.depleteStep);
    gl.uniform1i(this.pickupLocs.u_depleteEnabled, params.depleteEnabled ? 1 : 0);
    gl.uniform1i(this.pickupLocs.u_physicalMix, physicalMix);
    gl.uniform1i(this.pickupLocs.u_stackHeight, params.stackHeight ? 1 : 0);
    gl.uniform1i(this.pickupLocs.u_hasSelMask, hasSelMask);
    gl.uniform4f(this.pickupLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);
    gl.uniform3f(this.pickupLocs.u_tubeColor, params.paintR / 255.0, params.paintG / 255.0, params.paintB / 255.0);
    gl.uniform3f(
      this.pickupLocs.u_prevTubeColor,
      params.prevPaintR01 ?? (params.paintR / 255.0),
      params.prevPaintG01 ?? (params.paintG / 255.0),
      params.prevPaintB01 ?? (params.paintB / 255.0)
    );
    gl.uniform2f(this.pickupLocs.u_to, params.toX, params.toY);
    gl.uniform1f(this.pickupLocs.u_radius, params.radius);
    gl.uniform1f(this.pickupLocs.u_safeDist, params.safeDist);
    gl.uniform1f(this.pickupLocs.u_prevDistTotal, params.prevDistTotal || 0.0);
    gl.uniform1f(this.pickupLocs.u_stepJitter, Math.random());

    gl.drawArrays(gl.TRIANGLES, 0, 6);
    this._swapRes();

    // 3. Viscoplastic Displacement & Deposition Pass (strictly bounded scissor)
    const surfMgr = engine.surfaceManager;
    const surfU = surfMgr ? surfMgr.getShaderUniforms() : { active: false };
    const surfTex = surfU.active ? surfMgr.ensureGpuTextures(gl) : { mapTex: null };
    const hasSurf = !!(surfU.active && surfTex.mapTex);

    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, boxW, boxH);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstMrt());
    gl.useProgram(this.progDeposit);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._srcPaint().tex);
    gl.uniform1i(this.depositLocs.u_paint, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._srcState().tex);
    gl.uniform1i(this.depositLocs.u_state, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
    gl.uniform1i(this.depositLocs.u_tip, 2);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
    gl.uniform1i(this.depositLocs.u_clumpTex, 3);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, this._srcRes().tex);
    gl.uniform1i(this.depositLocs.u_reservoir, 4);
    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, hasSurf ? surfTex.mapTex : getDummySurfaceArrayTex(gl));
    gl.uniform1i(this.depositLocs.u_surfaceMap, 5);
    gl.activeTexture(gl.TEXTURE6);
    gl.bindTexture(gl.TEXTURE_2D, selTex);
    gl.uniform1i(this.depositLocs.u_selMask, 6);

    gl.uniform2f(this.depositLocs.u_simOrigin, workX, workY);
    gl.uniform2f(this.depositLocs.u_texel, texel, texel);
    gl.uniform4f(this.depositLocs.u_uvClamp, minU, minV, maxU, maxV);
    gl.uniform2f(this.depositLocs.u_from, params.fromX, params.fromY);
    gl.uniform2f(this.depositLocs.u_to, params.toX, params.toY);
    gl.uniform2f(this.depositLocs.u_dir, params.dirX, params.dirY);
    gl.uniform2f(this.depositLocs.u_prevDir, params.prevDX, params.prevDY);
    gl.uniform1f(this.depositLocs.u_safeDist, params.safeDist);
    gl.uniform1f(this.depositLocs.u_prevDistTotal, params.prevDistTotal);
    gl.uniform1f(this.depositLocs.u_radius, params.radius);
    gl.uniform1f(this.depositLocs.u_coarseReachR, params.coarseReachR);
    gl.uniform1f(this.depositLocs.u_rotCos, params.cosR);
    gl.uniform1f(this.depositLocs.u_rotSin, params.sinR);

    gl.uniform1i(this.depositLocs.u_mode, params.modeInt);
    gl.uniform1i(this.depositLocs.u_clumpCount, clumpCount);
    gl.uniform1f(this.depositLocs.u_clumpSizeScale, params.clumpSizeScale ?? 1.0);
    gl.uniform1f(this.depositLocs.u_impasto, params.impasto);
    gl.uniform1f(this.depositLocs.u_viscosity, params.viscosity);
    gl.uniform1f(this.depositLocs.u_pickupRatio, params.pickupRatio);
    gl.uniform1f(this.depositLocs.u_pressure, params.pressure);
    gl.uniform1f(this.depositLocs.u_pressureCrush, params.pressureCrush);
    gl.uniform1f(this.depositLocs.u_furrowDepth, params.furrowDepth);
    gl.uniform1f(this.depositLocs.u_hairContrast, params.hairContrast);
    gl.uniform1f(this.depositLocs.u_strokeOpacity, params.strokeOpacity);
    gl.uniform1f(this.depositLocs.u_paintSupply, params.paintSupply);
    gl.uniform1f(this.depositLocs.u_tipHardness, params.tipHardness);
    gl.uniform1f(this.depositLocs.u_surfToothWeight, params.surfToothWeight);
    gl.uniform1f(this.depositLocs.u_heightShield, params.heightShield !== undefined ? params.heightShield : 0.65);
    gl.uniform1i(this.depositLocs.u_stackHeight, params.stackHeight ? 1 : 0);
    gl.uniform1i(this.depositLocs.u_alphaLock, alphaLock);
    gl.uniform1i(this.depositLocs.u_physicalMix, physicalMix);

    gl.uniform1i(this.depositLocs.u_hasSurface, hasSurf ? 1 : 0);
    gl.uniform1f(this.depositLocs.u_surfaceInvScale, surfU.invScale || (1.0 / 320.0));
    gl.uniform1f(this.depositLocs.u_surfaceBiomeMix, surfU.biomeMix ?? 0.88);
    gl.uniform1f(this.depositLocs.u_surfaceAllowRotate, surfU.allowRotate ?? 1.0);
    gl.uniform1f(this.depositLocs.u_surfaceScaleSpread, surfU.scaleSpread ?? 1.0);
    gl.uniform1f(this.depositLocs.u_surfacePatchMix, surfU.patchMix ?? 0.58);
    gl.uniform1f(this.depositLocs.u_surfaceSeed, surfU.seed ?? 1337);
    gl.uniform1f(this.depositLocs.u_surfaceDebrisOffMask, surfU.debrisOffMask ?? 0.0);
    gl.uniform1f(this.depositLocs.u_surfSlip, surfU.slip ?? 0.5);
    gl.uniform1f(this.depositLocs.u_surfResist, surfU.resist ?? 0.0);
    gl.uniform1f(this.depositLocs.u_surfChannel, surfU.channel ?? 0.0);
    gl.uniform1f(this.depositLocs.u_surfRelief, surfU.relief ?? 0.0);

    gl.uniform1i(this.depositLocs.u_hasSelMask, hasSelMask);
    gl.uniform4f(this.depositLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);
    const nSteps = Math.max(1, Math.min(30, Math.ceil(params.safeDist / 0.55)));
    gl.uniform1i(this.depositLocs.u_nSteps, nSteps);

    gl.drawArrays(gl.TRIANGLES, 0, 6);
    this._swapWork();

    // 4. 3x3 Sobel + Cavity AO + Wet Specular Lighting Pass
    const imp = shadeImpasto <= 0.005 ? 0.0 : shadeImpasto;
    const doShade = (params.isShading && (imp > 0.005 || params.gloss > 0.005)) ? 1 : 0;
    gl.scissor(apron, apron, Math.max(1, boxW - apron * 2), Math.max(1, boxH - apron * 2));
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workLit.fbo);
    gl.useProgram(this.progLight);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._srcPaint().tex);
    gl.uniform1i(this.lightLocs.u_paint, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._srcState().tex);
    gl.uniform1i(this.lightLocs.u_state, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, hasSurf ? surfTex.mapTex : getDummySurfaceArrayTex(gl));
    gl.uniform1i(this.lightLocs.u_surfaceMap, 2);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, selTex);
    gl.uniform1i(this.lightLocs.u_selMask, 3);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, this.workOrigLit.tex);
    gl.uniform1i(this.lightLocs.u_origLit, 4);

    gl.uniform2f(this.lightLocs.u_texel, texel, texel);
    gl.uniform4f(this.lightLocs.u_uvClamp, minU, minV, maxU, maxV);
    gl.uniform1i(this.lightLocs.u_doShade, doShade);
    gl.uniform1f(this.lightLocs.u_bumpScale, imp * 0.52);
    gl.uniform1f(this.lightLocs.u_diffIntensity, imp * 1.15);
    gl.uniform1f(this.lightLocs.u_rimMax, imp * 32.0);
    gl.uniform1f(this.lightLocs.u_specScale, imp <= 0.005 ? 0.0 : params.gloss);
    gl.uniform1i(this.lightLocs.u_hasSurface, hasSurf ? 1 : 0);
    gl.uniform2f(this.lightLocs.u_simOrigin, workX, workY);
    gl.uniform1f(this.lightLocs.u_surfaceInvScale, surfU.invScale || (1.0 / 320.0));
    gl.uniform1f(this.lightLocs.u_surfaceBiomeMix, surfU.biomeMix ?? 0.88);
    gl.uniform1f(this.lightLocs.u_surfaceAllowRotate, surfU.allowRotate ?? 1.0);
    gl.uniform1f(this.lightLocs.u_surfaceScaleSpread, surfU.scaleSpread ?? 1.0);
    gl.uniform1f(this.lightLocs.u_surfacePatchMix, surfU.patchMix ?? 0.58);
    gl.uniform1f(this.lightLocs.u_surfaceSeed, surfU.seed ?? 1337);
    gl.uniform1f(this.lightLocs.u_surfaceDebrisOffMask, surfU.debrisOffMask ?? 0.0);
    gl.uniform1f(this.lightLocs.u_surfRelief, surfU.relief ?? 0.0);
    gl.uniform1f(this.lightLocs.u_heightShield, params.heightShield !== undefined ? params.heightShield : 0.65);
    gl.uniform1i(this.lightLocs.u_hasSelMask, hasSelMask);
    gl.uniform4f(this.lightLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);

    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.activeTexture(gl.TEXTURE0);

    // 5. Save tile state & update chunk textures immediately
    this._storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH, apron);
    this.gpuRenderer.requestRender();
  }

  _packTileEntry(engine, tile, layer, projId) {
    const gl = this.gl;
    if (!gl || !tile || !engine) return null;
    const byteLen = TILE_SIZE * TILE_SIZE * 4;

    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.packScratch.fbo);
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_srcRect, 0, 0, 1, 1);
    gl.uniform4f(this.rectLocs.u_dstRect, 0, 0, 1, 1);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tile.paint.tex);
    gl.uniform1i(this.rectLocs.u_tex, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.readPixels(0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, this._packReadBuf);
    let anyPaint = false;
    for (let i = 3; i < byteLen; i += 4) {
      if (this._packReadBuf[i] > 0) {
        anyPaint = true;
        break;
      }
    }
    if (!anyPaint) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return null;
    }
    const unlitBytes = new Uint8Array(this._packReadBuf);

    if (!this._ensureAux('progPackState')) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return null;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.packScratch.fbo);
    gl.useProgram(this.progPackState);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tile.state.tex);
    gl.uniform1i(this.packLocs.u_state, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.readPixels(0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, this._packReadBuf);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const packedStateBytes = new Uint8Array(this._packReadBuf);

    const chunkRevs = this._captureTileChunkRevs(engine, layer, tile.wx, tile.wy);
    return {
      key: this._getPassiveKey(projId, layer, tile.tx, tile.ty),
      projId,
      layer,
      tx: tile.tx,
      ty: tile.ty,
      unlitBytes,
      packedStateBytes,
      chunkRevs,
      lastUsed: ++this._passiveTick
    };
  }

  _commitTilesToChunks(engine) {
    if (this.activeTiles.size === 0) return;

    const gl = this.gl;
    const layer = this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer;
    const projId = this._strokeProjId || engine.currentProjectId || 'default';
    const layerSet = engine.layerSettings ? engine.layerSettings[layer] : null;
    const alphaLock = !!(layerSet && layerSet.alphaLock);
    const { isShading, impasto, gloss, heightShield = 0.65 } = this.lastShadeParams;
    const doShade = (isShading && (impasto > 0.005 || gloss > 0.005)) ? 1 : 0;

    if (!this._commitCanvas) {
      this._commitCanvas = document.createElement('canvas');
      this._commitCanvas.width = TILE_SIZE;
      this._commitCanvas.height = TILE_SIZE;
      this._commitCtx = this._commitCanvas.getContext('2d');
      this._readBuf = new Uint8Array(TILE_SIZE * TILE_SIZE * 4);
    }

    const texel = 1.0 / WORK_SIZE;
    const dirtyTiles = [];
    this.activeTiles.forEach((t) => {
      if (t.dirty && t.maxX > t.minX && t.maxY > t.minY) {
        dirtyTiles.push(t);
      }
    });

    for (let i = 0; i < dirtyTiles.length; i++) {
      const t = dirtyTiles[i];
      const rx0 = Math.max(0, t.minX | 0);
      const ry0 = Math.max(0, t.minY | 0);
      const rx1 = Math.min(TILE_SIZE, Math.ceil(t.maxX));
      const ry1 = Math.min(TILE_SIZE, Math.ceil(t.maxY));
      const rw = rx1 - rx0;
      const rh = ry1 - ry0;
      if (rw <= 0 || rh <= 0) continue;

      const workX = t.wx + rx0 - 1;
      const workY = t.wy + ry0 - 1;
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

      gl.disable(gl.BLEND);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, boxW, boxH);
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPaintA.fbo);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateA.fbo);
      gl.clearColor(0.0, 0.0, -200000.0, 0.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrigLit.fbo);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(this.progRectMap);
      gl.uniform4f(this.rectLocs.u_dstRect, workX, workY, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
      gl.uniform1i(this.rectLocs.u_tex, 0);

      for (let nx = tx0; nx <= tx1; nx++) {
        for (let ny = ty0; ny <= ty1; ny++) {
          const nt = this.activeTiles.get(`${nx},${ny}`);
          if (!nt) continue;
          gl.uniform4f(this.rectLocs.u_srcRect, nt.wx, nt.wy, TILE_SIZE, TILE_SIZE);

          gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPaintA.fbo);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, nt.paint.tex);
          gl.drawArrays(gl.TRIANGLES, 0, 6);

          gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateA.fbo);
          gl.bindTexture(gl.TEXTURE_2D, nt.state.tex);
          gl.drawArrays(gl.TRIANGLES, 0, 6);

          gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrigLit.fbo);
          gl.bindTexture(gl.TEXTURE_2D, nt.origLit.tex);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
        }
      }

      const surfMgr = engine.surfaceManager;
      const surfU = surfMgr ? surfMgr.getShaderUniforms() : { active: false };
      const surfTex = surfU.active ? surfMgr.ensureGpuTextures(gl) : { mapTex: null };
      const hasSurf = !!(surfU.active && surfTex.mapTex);

      gl.scissor(1, 1, rw, rh);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workLit.fbo);
      gl.useProgram(this.progLight);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPaintA.tex);
      gl.uniform1i(this.lightLocs.u_paint, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workStateA.tex);
      gl.uniform1i(this.lightLocs.u_state, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, hasSurf ? surfTex.mapTex : getDummySurfaceArrayTex(gl));
      gl.uniform1i(this.lightLocs.u_surfaceMap, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, selTex);
      gl.uniform1i(this.lightLocs.u_selMask, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrigLit.tex);
      gl.uniform1i(this.lightLocs.u_origLit, 4);
      gl.uniform1i(this.lightLocs.u_hasSelMask, hasSelMask);
      gl.uniform4f(this.lightLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);
      gl.uniform1i(this.lightLocs.u_hasSurface, hasSurf ? 1 : 0);
      gl.uniform2f(this.lightLocs.u_simOrigin, workX, workY);
      gl.uniform1f(this.lightLocs.u_surfaceInvScale, surfU.invScale || (1.0 / 320.0));
      gl.uniform1f(this.lightLocs.u_surfaceBiomeMix, surfU.biomeMix ?? 0.88);
      gl.uniform1f(this.lightLocs.u_surfaceAllowRotate, surfU.allowRotate ?? 1.0);
      gl.uniform1f(this.lightLocs.u_surfaceScaleSpread, surfU.scaleSpread ?? 1.0);
      gl.uniform1f(this.lightLocs.u_surfacePatchMix, surfU.patchMix ?? 0.58);
      gl.uniform1f(this.lightLocs.u_surfaceSeed, surfU.seed ?? 1337);
      gl.uniform1f(this.lightLocs.u_surfaceDebrisOffMask, surfU.debrisOffMask ?? 0.0);
      gl.uniform1f(this.lightLocs.u_surfRelief, surfU.relief ?? 0.0);
      gl.uniform1f(this.lightLocs.u_heightShield, heightShield);
      gl.uniform2f(this.lightLocs.u_texel, texel, texel);
      gl.uniform4f(this.lightLocs.u_uvClamp, 0.5 * texel, 0.5 * texel, (boxW - 0.5) * texel, (boxH - 0.5) * texel);
      const impCommit = impasto <= 0.005 ? 0.0 : impasto;
      gl.uniform1i(this.lightLocs.u_doShade, doShade);
      gl.uniform1f(this.lightLocs.u_bumpScale, impCommit * 0.52);
      gl.uniform1f(this.lightLocs.u_diffIntensity, impCommit * 1.15);
      gl.uniform1f(this.lightLocs.u_rimMax, impCommit * 32.0);
      gl.uniform1f(this.lightLocs.u_specScale, impCommit <= 0.005 ? 0.0 : gloss);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.scissor(1, 1, rw, rh);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workUnpremult.fbo);
      gl.useProgram(this.progUnpremult);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workLit.tex);
      gl.uniform1i(this.unpremultLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      const byteLen = rw * rh * 4;
      const view = this._readBuf.subarray(0, byteLen);
      gl.readPixels(1, 1, rw, rh, gl.RGBA, gl.UNSIGNED_BYTE, view);
      const imgData = new ImageData(new Uint8ClampedArray(view), rw, rh);
      this._commitCtx.putImageData(imgData, 0, 0);

      const worldMinX = t.wx + rx0;
      const worldMinY = t.wy + ry0;
      if (engine.activeSelectionPath) {
        const hasInside = applySelectionMaskToCtx(engine, this._commitCtx, worldMinX, worldMinY, 0, 0, rw, rh, 1, 'destination-in');
        if (!hasInside) continue;
      }

      engine.strokeMinX = Math.min(engine.strokeMinX ?? Infinity, worldMinX);
      engine.strokeMaxX = Math.max(engine.strokeMaxX ?? -Infinity, worldMinX + rw);
      engine.strokeMinY = Math.min(engine.strokeMinY ?? Infinity, worldMinY);
      engine.strokeMaxY = Math.max(engine.strokeMaxY ?? -Infinity, worldMinY + rh);

      const sCX = engine.isStatic ? 0 : Math.floor(worldMinX / engine.chunkSize);
      const eCX = engine.isStatic ? 0 : Math.floor((worldMinX + rw - 1) / engine.chunkSize);
      const sCY = engine.isStatic ? 0 : Math.floor(worldMinY / engine.chunkSize);
      const eCY = engine.isStatic ? 0 : Math.floor((worldMinY + rh - 1) / engine.chunkSize);
      const scale = engine.isStatic ? (engine.dpiScale || 1) : 1;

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
          if (engine.activeSelectionPath && !doesBoxIntersectSelection(engine, ox, oy, ox2, oy2)) continue;

          const ctx = chunk.ctxs[layer];
          const pxMinX = Math.max(0, Math.floor((ox - lx) * scale));
          const pxMinY = Math.max(0, Math.floor((oy - ly) * scale));
          const pxMaxX = Math.min(chunk.canvases[layer].width, Math.ceil((ox2 - lx) * scale));
          const pxMaxY = Math.min(chunk.canvases[layer].height, Math.ceil((oy2 - ly) * scale));
          const pxW = pxMaxX - pxMinX;
          const pxH = pxMaxY - pxMinY;
          if (pxW <= 0 || pxH <= 0) continue;

          const id = `${cx},${cy}`;
          this._ensureBackedUp(engine, chunk, cx, cy, undefined, layer, true);

          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, chunk.width, chunk.height);
          ctx.clip();
          if (alphaLock) {
            ctx.globalCompositeOperation = 'source-atop';
          } else {
            if (engine.activeSelectionPath) {
              applySelectionMaskToCtx(engine, ctx, lx + pxMinX / scale, ly + pxMinY / scale, pxMinX, pxMinY, pxW, pxH, scale, 'destination-out');
            } else {
              ctx.clearRect(ox - lx, oy - ly, ow, oh);
            }
            ctx.globalCompositeOperation = 'source-over';
          }
          ctx.drawImage(this._commitCanvas, ox - worldMinX, oy - worldMinY, ow, oh, ox - lx, oy - ly, ow, oh);
          ctx.restore();

          if (chunk.isEmpty) chunk.isEmpty[layer] = false;
          const touched = this.touchedChunks.get(id);
          if (touched) touched.committed = true;
          engine._markDirty(id, layer, false, false, true);
        }
      }
    }

    // Reconcile any touched chunks that were blitted live on GPU during runStep but skipped
    // during final Canvas2D commit (e.g., clipped out by active selection mask).
    this.touchedChunks.forEach((info, id) => {
      if (!info || info.committed || !info.chunk) return;
      const chunk = info.chunk;
      if (chunk.isEmpty) chunk.isEmpty[layer] = !!info.wasEmpty;
      engine._markDirty(id, layer, !!info.wasEmpty, false, true);
    });

    // Store persistent unlit + heightfield tiles AFTER chunk revisions have bumped so revisions match!
    for (let i = 0; i < dirtyTiles.length; i++) {
      const t = dirtyTiles[i];
      const packed = this._packTileEntry(engine, t, layer, projId);
      const pKey = this._getPassiveKey(projId, layer, t.tx, t.ty);
      if (packed) {
        this.passiveTiles.set(pKey, packed);
      } else {
        this.passiveTiles.delete(pKey);
      }
    }

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  hasPendingOilHistory() {
    return !!(this._beforePassiveSnap && this._beforePassiveSnap.size > 0);
  }

  attachHistoryAction(engine, action) {
    if (!action || !engine || !this._beforePassiveSnap || this._beforePassiveSnap.size === 0) return;
    action.isOilStroke = true;
    action.oilLayer = this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer;
    action.oilProjId = this._strokeProjId || engine.currentProjectId || 'default';
    action.oilPassive = this._beforePassiveSnap;
    this._beforePassiveSnap = null;
  }

  captureLayerPassiveSnapshot(engine, projId = 'default', layer = 0) {
    const map = new Map();
    this.passiveTiles.forEach((entry, k) => {
      if (entry && entry.projId === projId && entry.layer === layer) {
        map.set(k, entry);
      }
    });
    return map;
  }

  capturePassiveAfterForAction(engine, action) {
    const result = new Map();
    if (!engine || !action || !action.oilPassive) return result;
    action.oilPassive.forEach((_val, key) => {
      result.set(key, this.passiveTiles.get(key) || null);
    });
    return result;
  }

  restorePassiveSnapshot(engine, snapshotMap, layerOverride = null) {
    if (!snapshotMap) return;
    snapshotMap.forEach((entry, key) => {
      if (entry) {
        if (engine) {
          const lay = layerOverride !== null && layerOverride !== undefined ? layerOverride : entry.layer;
          const wx = entry.tx * TILE_SIZE;
          const wy = entry.ty * TILE_SIZE;
          const sCX = engine.isStatic ? 0 : Math.floor(wx / engine.chunkSize);
          const eCX = engine.isStatic ? 0 : Math.floor((wx + TILE_SIZE - 1) / engine.chunkSize);
          const sCY = engine.isStatic ? 0 : Math.floor(wy / engine.chunkSize);
          const eCY = engine.isStatic ? 0 : Math.floor((wy + TILE_SIZE - 1) / engine.chunkSize);
          let hasNonEmpty = false;
          for (let cx = sCX; cx <= eCX && !hasNonEmpty; cx++) {
            for (let cy = sCY; cy <= eCY; cy++) {
              const chunk = engine.isStatic ? engine._getChunk(0, 0) : engine.chunks.get(`${cx},${cy}`);
              if (chunk && (!chunk.isEmpty || !chunk.isEmpty[lay])) {
                hasNonEmpty = true;
                break;
              }
            }
          }
          if (!hasNonEmpty) {
            this.passiveTiles.delete(key);
            return;
          }
          const cloned = { ...entry };
          cloned.chunkRevs = this._captureTileChunkRevs(engine, lay, wx, wy);
          this.passiveTiles.set(key, cloned);
        } else {
          this.passiveTiles.set(key, { ...entry });
        }
      } else {
        this.passiveTiles.delete(key);
      }
    });
  }

  clearPassiveArchive(engine, layerIndex = null) {
    const projId = engine?.currentProjectId || this._strokeProjId || 'default';
    if (layerIndex === null || layerIndex === undefined) {
      const del = [];
      this.passiveTiles.forEach((v, k) => {
        if (!engine || v.projId === projId) del.push(k);
      });
      for (let i = 0; i < del.length; i++) this.passiveTiles.delete(del[i]);
    } else {
      const del = [];
      this.passiveTiles.forEach((v, k) => {
        if (v.projId === projId && v.layer === layerIndex) del.push(k);
      });
      for (let i = 0; i < del.length; i++) this.passiveTiles.delete(del[i]);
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

  cancel(engine = null, restoreDirty = true) {
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const layer = this._strokeLayer >= 0 ? this._strokeLayer : (targetEngine ? targetEngine.activeLayer : -1);
    if (restoreDirty && layer >= 0 && this.touchedChunks.size > 0) {
      this.touchedChunks.forEach(({ chunk, wasEmpty }) => {
        if (chunk) {
          if (chunk.isEmpty && wasEmpty) chunk.isEmpty[layer] = true;
          if (chunk.gpuDirty) chunk.gpuDirty[layer] = true;
          if (wasEmpty && chunk.gpuTextures && chunk.gpuTextures[layer] && this.gl) {
            this.gl.deleteTexture(chunk.gpuTextures[layer]);
            chunk.gpuTextures[layer] = null;
          }
        }
      });
    }
    if (restoreDirty && this._beforePassiveSnap && this._beforePassiveSnap.size > 0) {
      this.restorePassiveSnapshot(targetEngine, this._beforePassiveSnap, layer >= 0 ? layer : null);
    }
    this._releaseAllTiles();
    this.touchedChunks.clear();
    this._beforePassiveSnap = null;
    this.active = false;
    if (this.gl) {
      this.gl.disable(this.gl.SCISSOR_TEST);
      this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
    }
    if (this.gpuRenderer) {
      this.gpuRenderer.requestRender();
    }
  }

  resetProjectState(prevProjId = null) {
    this.cancel(null);
    if (prevProjId) {
      const del = [];
      this.passiveTiles.forEach((v, k) => {
        if (v.projId === prevProjId) del.push(k);
      });
      for (let i = 0; i < del.length; i++) this.passiveTiles.delete(del[i]);
    } else {
      this.passiveTiles.clear();
    }
    this.hasReservoir = false;
    while (this.tilePool.length > 4) {
      this._destroyTileGpu(this.tilePool.pop());
    }
  }

  dispose() {
    const gl = this.gl;
    if (!gl) return;
    cleanupPendingProgs(gl, this);
    this._releaseAllTiles();
    for (let i = 0; i < this.tilePool.length; i++) {
      this._destroyTileGpu(this.tilePool[i]);
    }
    this.tilePool = [];
    this.touchedChunks.clear();
    this.passiveTiles.clear();

    const delTexFbo = (o) => {
      if (!o) return;
      if (o.fbo) gl.deleteFramebuffer(o.fbo);
      if (o.tex) gl.deleteTexture(o.tex);
    };
    [
      this.workStateA, this.workStateB, this.workPaintA, this.workPaintB,
      this.workOrigLit, this.workLit, this.workUnpremult, this.packScratch, this.resA, this.resB, this.resReadTex
    ].forEach(delTexFbo);
    if (this.mrtWorkA) gl.deleteFramebuffer(this.mrtWorkA);
    if (this.mrtWorkB) gl.deleteFramebuffer(this.mrtWorkB);
    if (this.chunkBlitFbo) gl.deleteFramebuffer(this.chunkBlitFbo);
    if (this.tipTex) gl.deleteTexture(this.tipTex);
    if (this.clumpTex) gl.deleteTexture(this.clumpTex);
    if (this.unpackUploadTex) gl.deleteTexture(this.unpackUploadTex);
    [
      this.progRectMap, this.progSeedHeight, this.progPackState, this.progUnpackState,
      this.progPickup, this.progDeposit, this.progLight, this.progUnpremult
    ].forEach(p => { if (p) gl.deleteProgram(p); });

    this._commitCanvas = null;
    this._commitCtx = null;
    this._readBuf = null;
    this.ready = false;
    this._resourcesReady = false;
    this._initPromise = null;
    this.active = false;
    this.hasReservoir = false;
    this._pipelinesWarmed = false;
  }
}
