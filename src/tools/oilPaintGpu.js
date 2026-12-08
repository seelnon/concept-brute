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

import { backupChunkRect } from '../engine/backupPool.js';
import { GLSL_RYB_MIX } from '../colorUtils.js';
import { GLSL_SURFACE_BIOME_SAMPLER, getDummySurfaceArrayTex, SURFACE_PRESETS } from '../engine/canvasSurfaceGpu.js';
import { hasActivePaintMask, doesBoxIntersectSelection, applySelectionMaskToCtx } from './selection.js';
import {
  ensureSpecSync,
  ensureSpecsSync,
  compileSpecsAsync,
  yieldBrowserSlice,
  cleanupPendingProgs
} from '../engine/shaderCompiler.js';
import { SPONGE_PICKUP_FS, SPONGE_DEPOSIT_FS, SPONGE_ZONES } from './spongeBlenderGpu.js';

const TILE_SIZE = 256;
const WORK_SIZE = 1024;
const MAX_CLUMPS = 48;
const MAX_POOL_TILES = 48;
const MAX_HEIGHT = 64.0;
const PBO_RING_SIZE = 12;
const ASYNC_FRAME_BUDGET_MS = 5.0;
const MAX_PASSIVE_TILES = 160;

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

const COPY_MRT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_paint;
uniform sampler2D u_state;
layout(location = 0) out vec4 outPaint;
layout(location = 1) out vec4 outState;
void main() {
  outPaint = texture(u_paint, v_uv);
  outState = texture(u_state, v_uv);
}
`;

const SEED_PAINT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_origLit;
uniform vec2 u_texel;
out vec4 outPaint;
void main() {
  vec4 p = texture(u_origLit, v_uv);
  if (p.a <= 0.002) {
    outPaint = vec4(0.0);
    return;
  }
  vec3 c = clamp(p.rgb / p.a, 0.0, 1.0);
  float cLuma = dot(c, vec3(0.299, 0.587, 0.114));
  float cMax = max(c.r, max(c.g, c.b));
  float cMin = min(c.r, min(c.g, c.b));
  float cChroma = cMax - cMin;

  // Dampen isolated baked white Blinn-Phong specular highlights when seeding from Canvas2D
  if (cLuma > 0.42) {
    vec2 r1 = u_texel * 3.0;
    vec2 r2 = u_texel * 6.0;
    vec3 refSum = vec3(0.0);
    float refW = 0.0;
    float minNbrLuma = cLuma;
    float maxNbrChroma = cChroma;
    vec2 offs[8];
    offs[0] = vec2(r1.x, 0.0);
    offs[1] = vec2(-r1.x, 0.0);
    offs[2] = vec2(0.0, r1.y);
    offs[3] = vec2(0.0, -r1.y);
    offs[4] = vec2(r2.x * 0.707, r2.y * 0.707);
    offs[5] = vec2(-r2.x * 0.707, r2.y * 0.707);
    offs[6] = vec2(r2.x * 0.707, -r2.y * 0.707);
    offs[7] = vec2(-r2.x * 0.707, -r2.y * 0.707);
    for (int i = 0; i < 8; i++) {
      vec4 np = texture(u_origLit, clamp(v_uv + offs[i], vec2(0.001), vec2(0.999)));
      if (np.a > 0.18) {
        vec3 nc = clamp(np.rgb / np.a, 0.0, 1.0);
        float nl = dot(nc, vec3(0.299, 0.587, 0.114));
        float nch = max(nc.r, max(nc.g, nc.b)) - min(nc.r, min(nc.g, nc.b));
        minNbrLuma = min(minNbrLuma, nl);
        maxNbrChroma = max(maxNbrChroma, nch);
        // Weight toward non-specular darker/more saturated neighbors in the stroke
        float w = np.a * (1.0 + nch * 2.5) * (1.0 - smoothstep(0.75, 0.98, nl) * 0.65);
        refSum += nc * w;
        refW += w;
      }
    }
    if (refW > 0.1) {
      vec3 refCol = clamp(refSum / refW, 0.0, 1.0);
      float refLuma = dot(refCol, vec3(0.299, 0.587, 0.114));
      float lumaExcess = cLuma - refLuma;
      float dropFromNbr = max(0.0, cLuma - minNbrLuma);
      // True white brushstrokes have high neighborhood luma too; specular ridges show sharp local spikes
      float specSpike = smoothstep(0.10, 0.28, lumaExcess) * smoothstep(0.14, 0.34, dropFromNbr);
      float chromaGap = max(0.0, maxNbrChroma - cChroma);
      float specGate = specSpike * clamp(0.45 + chromaGap * 1.4, 0.0, 1.0);
      if (specGate > 0.005) {
        float lift = max(0.0, lumaExcess) * 0.90 * specGate;
        vec3 deSpec = max(vec3(0.0), c - vec3(lift));
        float chRatio = clamp((cChroma < maxNbrChroma * 0.75) ? (1.0 - cChroma / max(0.08, maxNbrChroma)) : 0.0, 0.0, 1.0);
        c = mix(deSpec, refCol, clamp(specGate * (0.35 + 0.55 * chRatio), 0.0, 0.85));
      }
    }
  }
  outPaint = vec4(clamp(c * p.a, 0.0, p.a), p.a);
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
uniform int u_mode; // 0=oil, 1=spatula, 3=scraper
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
uniform vec3 u_canvasBg;
uniform int u_hasBelow;
uniform float u_spatulaHold;

${GLSL_RYB_MIX}

float selMaskAlpha(vec2 wp) {
  if (u_hasSelMask == 0) return 1.0;
  vec2 mUv = (wp - u_selMaskRect.xy) / u_selMaskRect.zw;
  if (mUv.x < 0.0 || mUv.x > 1.0 || mUv.y < 0.0 || mUv.y > 1.0) return 0.0;
  return texture(u_selMask, mUv).a;
}

bool inSelWorld(vec2 wp) {
  return selMaskAlpha(wp) >= 0.004;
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
    outRes = (row == 1 || u_mode == 1 || u_mode == 3) ? vec4(0.0) : vec4(u_tubeColor, 0.0);
    return;
  }

  vec4 prev = texelFetch(u_reservoirPrev, ivec2(idx, 0), 0);
  vec3 resCol = prev.rgb;
  float resVol = clamp(prev.a, 0.0, 1.0);
  vec4 prevZState = texelFetch(u_reservoirPrev, ivec2(idx, 1), 0);
  float resZ = max(0.0, prevZState.r);
  float resWet = clamp(prevZState.g, 0.0, 1.0);
  float resContam = clamp(prevZState.b, 0.0, 1.0);
  float resAlpha = (u_mode == 1) ? clamp(prevZState.b, 0.0, 1.0) : 1.0;
  if (u_mode == 1 && (resVol <= 0.005 || resAlpha <= 0.002)) {
    resCol = vec3(0.0);
    resVol = 0.0;
    resZ = 0.0;
    resAlpha = 0.0;
  }

  if (u_mode == 0 && resVol > 0.004) {
    if (resContam < 0.02) {
      resCol = mix(resCol, u_tubeColor, smoothstep(0.004, 0.05, resVol));
    } else {
      resCol = clamp(resCol + (u_tubeColor - u_prevTubeColor) * smoothstep(0.02, 0.35, resVol), 0.0, 1.0);
    }
  }

  vec4 c0 = texelFetch(u_clumpTex, ivec2(idx, 0), 0);
  vec4 c1 = texelFetch(u_clumpTex, ivec2(idx, 1), 0);
  vec2 sampleCenter = c0.zw;
  float probeR = (u_mode == 1) ? clamp(u_radius * 0.16, 1.5, 5.5) : max(1.5, c1.x * 0.55);

  vec4 pickWAccum = vec4(0.0);
  vec3 pickRAccum = vec3(0.0);
  float pickW = 0.0;
  float pickA = 0.0;
  float pickRawAlpha = 0.0;
  float pickAlphaW = 0.0;
  float pickH = 0.0;
  float pickWet = 0.0;
  float pickExcessH = 0.0;
  float pickDeficitH = 0.0;
  float sampleCount = 0.0;

  float knifeWakeSpan = max(u_radius * 2.5, 32.0);
  float localMaxZ = 0.0;
  if (u_mode == 1 && u_stackHeight == 1) {
    for (int j = 0; j < ${MAX_CLUMPS}; j++) {
      if (j >= u_clumpCount) break;
      vec2 sp = texelFetch(u_clumpTex, ivec2(j, 0), 0).zw;
      localMaxZ = max(localMaxZ, sampleBladeMaxZ(sp, knifeWakeSpan));
    }
    float rProbe1 = u_radius * 0.45;
    float rProbe2 = u_radius * 0.78;
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to, knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to + vec2(rProbe1, 0.0), knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to - vec2(rProbe1, 0.0), knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to + vec2(0.0, rProbe1), knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to - vec2(0.0, rProbe1), knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to + vec2(rProbe2, rProbe2) * 0.7071, knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to + vec2(-rProbe2, rProbe2) * 0.7071, knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to + vec2(rProbe2, -rProbe2) * 0.7071, knifeWakeSpan));
    localMaxZ = max(localMaxZ, sampleBladeMaxZ(u_to + vec2(-rProbe2, -rProbe2) * 0.7071, knifeWakeSpan));
  }

  float viscKnife = clamp(u_viscosity, 0.0, 1.0);
  float digFrac = clamp(u_pressureCrush * clamp(1.28 - 0.40 * viscKnife, 0.88, 1.28), 0.0, 1.0);
  float hoverMargin = 0.12;
  float digCurve = pow(digFrac, 1.12);
  float targetZ = localMaxZ * max(0.0, 1.0 - digCurve);
  float engageW = smoothstep(0.0, 0.004, digFrac);
  float knifeZ = mix(localMaxZ + hoverMargin, targetZ, engageW);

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
      float physH = st.r;

      if (u_mode == 1) {
        bool isMyWake = (u_prevDistTotal > 0.001) && (st.b >= 0.0) && (u_prevDistTotal >= st.b) && ((u_prevDistTotal - st.b) <= knifeWakeSpan);
        bool isDepositedTrail = (st.b >= 0.0) && (st.a < -0.5);
        // Any uncut Z-height STILL standing above knifeZ under the blade is actively sliced this step
        bool hasHeightExcess = (u_stackHeight == 1) && (effH > knifeZ + 0.002) && !isDepositedTrail;
        float flatScrape = (!isMyWake && !isDepositedTrail && (u_stackHeight == 0 || (effH <= 0.002 && localMaxZ <= 0.05 && digFrac >= 0.72)))
          ? (0.28 * smoothstep(0.70, 1.0, digFrac))
          : 0.0;
        if (p.a > 0.025) {
          pickA += p.a;
          float excess = hasHeightExcess ? (effH - knifeZ) : flatScrape;
          if (excess > 0.002) {
            vec3 straight = clamp(p.rgb / p.a, 0.0, 1.0);
            float alphaTrust = smoothstep(0.022, 0.075, p.a);
            float w = p.a * alphaTrust * (0.45 + 0.55 * clamp(st.g + 0.35, 0.0, 1.0));
            if (u_physicalMix == 1) {
              MixboxLatent lat = mixboxToLatent(straight);
              pickWAccum += lat.w * w;
              pickRAccum += lat.r * w;
            } else {
              pickRAccum += straight * w;
            }
            pickW += w;
            float aW = alphaTrust * (0.35 + 0.65 * clamp(excess, 0.0, 1.0));
            pickRawAlpha += p.a * aW;
            pickAlphaW += aW;
            pickH += effH * p.a;
            pickExcessH += excess * smoothstep(0.022, 0.085, p.a);
            pickWet += 1.0;
          } else {
            pickDeficitH += max(0.25, knifeZ - effH);
          }
        } else {
          pickDeficitH += max(0.35, knifeZ + 0.25);
        }
      } else if (p.a > 0.025) {
        vec3 straight = clamp(p.rgb / p.a, 0.0, 1.0);
        float w = p.a * (0.45 + 0.55 * clamp(st.g + 0.35, 0.0, 1.0));

        bool isOldStroke = (st.b < -50000.0);
        bool isAgedSelfStroke = (u_prevDistTotal > oilWakeSpan) && (st.b >= 0.0) && (u_prevDistTotal >= st.b) && ((u_prevDistTotal - st.b) > oilWakeSpan);
        bool hasMoundReserve = (st.b >= 0.0) && (st.a > 0.04);

        if (isOldStroke || isAgedSelfStroke) {
          if (u_physicalMix == 1) {
            MixboxLatent lat = mixboxToLatent(straight);
            pickWAccum += lat.w * w;
            pickRAccum += lat.r * w;
          } else {
            pickRAccum += straight * w;
          }
          pickW += w;
          pickA += p.a;
          pickH += physH * p.a;
          pickWet += st.g * p.a;
        }

        if (isOldStroke || isAgedSelfStroke || hasMoundReserve) {
          float reserveH = (isOldStroke || isAgedSelfStroke) ? physH : min(physH, st.a);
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
    // SPATULA KNIFE: PROPORTIONAL Z-HEIGHT PICKUP + EVEN BLADE EQUALIZATION + PHYSICAL DEPLETION
    float moveGate = (u_prevDistTotal <= 0.001) ? 1.0 : smoothstep(0.01, 0.14, u_safeDist);
    float depositTravel = clamp(u_safeDist / max(5.0, u_radius * 0.34), 0.0, 1.0) * smoothstep(0.01, 0.14, u_safeDist) * engageW;
    float meanA = sampleCount > 0.0 ? (pickA / sampleCount) : 0.0;
    float cutAreaFrac = sampleCount > 0.0 ? clamp(pickWet / sampleCount, 0.0, 1.0) : 0.0;
    float meanCutH = pickWet > 0.5 ? (pickExcessH / pickWet) : 0.0;
    float avgExcessH = sampleCount > 0.0 ? (pickExcessH / sampleCount) : 0.0;

    float prevSumVol = 0.0;
    float prevSumZ = 0.0;
    float prevSumEx = 0.0;
    float prevCnt = 0.0;

    float eqVolSum = 0.0;
    float eqZSum = 0.0;
    float eqWSum = 0.0;

    vec4 nbrWAccum = vec4(0.0);
    vec3 nbrRAccum = vec3(0.0);
    float nbrAlphaAccum = 0.0;
    float nbrColW = 0.0;

    vec4 wideWAccum = vec4(0.0);
    vec3 wideRAccum = vec3(0.0);
    float wideAlphaAccum = 0.0;
    float wideColW = 0.0;

    float nbrVolSum = 0.0;
    float nbrExSum = 0.0;
    float nbrWSum = 0.0;

    float colKernSq = max(10.0, u_radius * u_radius * 0.055);
    float volKernSq = max(24.0, u_radius * u_radius * 0.16);

    for (int j = 0; j < ${MAX_CLUMPS}; j++) {
      if (j >= u_clumpCount) break;
      vec2 spJ = texelFetch(u_clumpTex, ivec2(j, 0), 0).zw;
      vec4 rp = texelFetch(u_reservoirPrev, ivec2(j, 0), 0);
      vec4 rz = texelFetch(u_reservoirPrev, ivec2(j, 1), 0);
      float slotVol = clamp(rp.a, 0.0, 1.0);
      float slotAlpha = clamp(rz.b, 0.0, 1.0);
      bool slotValid = (slotVol > 0.005 && slotAlpha > 0.002);
      float effSlotVol = slotValid ? slotVol : 0.0;
      prevSumVol += effSlotVol;
      prevSumZ += slotValid ? max(0.0, rz.r) : 0.0;
      prevSumEx += slotValid ? max(0.0, rz.g) : 0.0;
      prevCnt += 1.0;

      vec2 dVec = sampleCenter - spJ;
      float d2 = dot(dVec, dVec);
      float cw = exp(-d2 / colKernSq);
      float vw = exp(-d2 / volKernSq);

      nbrVolSum += effSlotVol * vw;
      nbrExSum += (slotValid ? max(0.0, rz.g) : 0.0) * vw;
      nbrWSum += vw;
      if (slotValid) {
        eqVolSum += effSlotVol * vw;
        eqZSum += max(0.0, rz.r) * vw;
        eqWSum += vw;
        float ncw = cw * effSlotVol;
        float wcw = vw * effSlotVol;
        if (u_physicalMix == 1) {
          MixboxLatent lat = mixboxToLatent(rp.rgb);
          nbrWAccum += lat.w * ncw;
          nbrRAccum += lat.r * ncw;
          wideWAccum += lat.w * wcw;
          wideRAccum += lat.r * wcw;
        } else {
          nbrRAccum += rp.rgb * ncw;
          wideRAccum += rp.rgb * wcw;
        }
        nbrAlphaAccum += slotAlpha * ncw;
        nbrColW += ncw;
        wideAlphaAccum += slotAlpha * wcw;
        wideColW += wcw;
      }
    }
    float nbrMeanVol = nbrWSum > 0.002 ? (nbrVolSum / nbrWSum) : resVol;
    float eqMeanVol = eqWSum > 0.002 ? (eqVolSum / eqWSum) : resVol;
    float eqMeanZ = eqWSum > 0.002 ? (eqZSum / eqWSum) : resZ;
    float prevMeanEx = nbrWSum > 0.002 ? (nbrExSum / nbrWSum) : clamp(prevZState.g, 0.0, 1.0);
    bool hasNbrCol = (nbrColW > 0.00001);
    bool hasWideCol = (wideColW > 0.00001);
    vec3 nbrMeanCol = resCol;
    float nbrMeanAlpha = resAlpha;
    if (hasNbrCol) {
      float invNcw = 1.0 / nbrColW;
      nbrMeanCol = (u_physicalMix == 1) ? mixboxFromAccum(nbrWAccum, nbrRAccum, invNcw) : clamp(nbrRAccum * invNcw, 0.0, 1.0);
      nbrMeanAlpha = clamp(nbrAlphaAccum * invNcw, 0.0, 1.0);
    } else if (hasWideCol) {
      float invWcw = 1.0 / wideColW;
      nbrMeanCol = (u_physicalMix == 1) ? mixboxFromAccum(wideWAccum, wideRAccum, invWcw) : clamp(wideRAccum * invWcw, 0.0, 1.0);
      nbrMeanAlpha = clamp(wideAlphaAccum * invWcw, 0.0, 1.0);
    }

    // Track whether this slot genuinely holds valid pigment BEFORE neighbor volume bleed!
    float prevSelfVol = resVol;
    bool hasSelfCol = (prevSelfVol > 0.005 && resAlpha > 0.002);

    // Equalize volume locally across loaded steel regions ONLY when backed by real neighbor/self pigment!
    if (hasSelfCol || hasNbrCol || hasWideCol) {
      float volEq = clamp(0.32 + 0.28 * moveGate, 0.32, 0.60);
      float targetVolRef = (eqWSum > 0.002 && resVol > 0.008) ? eqMeanVol : mix(resVol, nbrMeanVol, 0.55);
      resVol = mix(resVol, targetVolRef, volEq);
      resZ = mix(resZ, eqMeanZ, volEq);
      if (!hasSelfCol) {
        resCol = nbrMeanCol;
        resAlpha = nbrMeanAlpha;
        hasSelfCol = (resAlpha > 0.002);
      } else if (hasNbrCol) {
        // Gentle local seam soften only between immediate neighbor zones — never averages whole blade!
        float nbrBlend = clamp(0.04 + 0.07 * moveGate, 0.04, 0.11);
        resCol = mixPaintCol(resCol, nbrMeanCol, nbrBlend, u_physicalMix);
        resAlpha = mix(resAlpha, nbrMeanAlpha, nbrBlend);
      }
    } else {
      resVol = 0.0;
      resZ = 0.0;
    }

    // Reservoir target & pickup proportional to actual uncut Z-height sliced under the blade
    float pickedAlpha = pickAlphaW > 0.002 ? clamp(pickRawAlpha / pickAlphaW, 0.0, 1.0) : clamp(meanA, 0.0, 1.0);
    float liftEff = clamp((0.35 + 0.65 * max(u_pickupRatio, 0.25)) * (0.45 + 0.55 * max(u_pressure, digFrac)) * engageW, 0.05, 1.0);
    float sliceCapBase = 0.95 * mix(0.42, 1.0, pickedAlpha);
    float sliceCapRef = max(mix(0.32, 0.55, pickedAlpha), min(1.8, max(localMaxZ * 0.42, sliceCapBase)));
    float maxLoadFromZ = (pickWet > 0.5 && meanCutH > 0.002)
      ? clamp(meanCutH / sliceCapRef, 0.06, 1.0)
      : 0.0;
    float stepAdvance = (u_prevDistTotal <= 0.001)
      ? 1.0
      : clamp(u_safeDist / max(3.5, u_radius * 0.14), 0.14, 1.0);
    float cutFillRate = clamp(liftEff * max(cutAreaFrac * 1.35, stepAdvance * smoothstep(0.0, 0.10, cutAreaFrac)), 0.0, 1.0);
    float lifted = (pickW > 0.006 && maxLoadFromZ > resVol)
      ? min(maxLoadFromZ - resVol, maxLoadFromZ * cutFillRate)
      : 0.0;
    float swapMass = (pickW > 0.006 && pickWet > 0.5 && meanA > 0.015)
      ? (min(resVol, max(meanA, cutAreaFrac * 0.35)) * clamp(cutFillRate * (0.35 + 0.55 * u_pickupRatio), 0.0, 0.85))
      : 0.0;

    if (pickW > 0.006 && (lifted + swapMass) > 0.0005) {
      float invPw = 1.0 / pickW;
      vec3 pickedCol = (u_physicalMix == 1) ? mixboxFromAccum(pickWAccum, pickRAccum, invPw) : clamp(pickRAccum * invPw, 0.0, 1.0);
      float colTransfer = lifted + swapMass;
      float colorBase = max(prevSelfVol, resVol * (hasSelfCol ? 1.0 : 0.0));
      float totalMass = colorBase + colTransfer;
      if (!hasSelfCol) {
        resCol = pickedCol;
        resAlpha = pickedAlpha;
        resZ = meanCutH;
        hasSelfCol = true;
      } else if (totalMass > 0.001) {
        float mixRatio = clamp(colTransfer / totalMass, 0.0, 1.0);
        resCol = mixPaintCol(resCol, pickedCol, mixRatio, u_physicalMix);
        resAlpha = mix(resAlpha, pickedAlpha, mixRatio);
        resZ = mix(resZ, max(resZ, meanCutH), mixRatio);
      }
    }

    // Track genuine squeezed excess thickness (cutting tall mounds or heavily overloaded blade crush)
    float activeCutEx = (pickW > 0.006 && meanCutH > 0.06)
      ? clamp((meanCutH / max(0.7, sliceCapRef)) * (0.30 + 0.70 * digFrac) * smoothstep(0.02, 0.25, cutAreaFrac), 0.0, 1.0)
      : 0.0;
    float overloadEx = (resVol > 0.74 && digFrac > 0.58)
      ? clamp(((resVol - 0.74) / 0.26) * ((digFrac - 0.58) / 0.42) * 0.75, 0.0, 0.85)
      : 0.0;
    float instEx = max(activeCutEx, overloadEx);
    float nextEx = (instEx > 0.02)
      ? mix(prevMeanEx, instEx, clamp(0.35 + 0.55 * stepAdvance, 0.30, 0.90))
      : max(0.0, prevMeanEx * (1.0 - clamp(0.35 + 0.45 * depositTravel, 0.25, 0.90)));

    // Steady, physical film transfer across the entire blade as paint coats the canvas (~2-3x blade widths)
    float viscHold = mix(1.18, 0.76, u_viscosity);
    float cutShield = 1.0 - smoothstep(0.02, 0.22, cutAreaFrac);
    float holdDiv = max(1.0, u_spatulaHold);
    float releaseRate = clamp((0.085 + 0.115 * max(u_pressure, digFrac)) * viscHold * depositTravel * cutShield, 0.0, 0.48) / holdDiv;
    float floorDrain = (resVol > 0.0 && pickWet < 0.5) ? ((0.014 * depositTravel * viscHold) / holdDiv) : 0.0;
    float depleted = min(resVol, resVol * releaseRate + floorDrain);
    resVol = clamp(resVol + lifted - depleted, 0.0, 1.0);
    if (resVol <= 0.005 || !hasSelfCol || resAlpha <= 0.002) {
      resVol = 0.0;
      resCol = vec3(0.0);
      resZ = 0.0;
      resAlpha = 0.0;
    }
    outRes = (row == 1)
      ? vec4(clamp(resZ, 0.0, ${MAX_HEIGHT.toFixed(1)}), clamp(nextEx, 0.0, 1.0), clamp(resAlpha, 0.0, 1.0), clamp(localMaxZ, 0.0, ${MAX_HEIGHT.toFixed(1)}))
      : vec4(clamp(resCol, 0.0, 1.0), resVol);
    return;
  }

  if ((pickW > 0.03 || (u_mode == 0 && extPickW > 0.03)) && u_pickupRatio > 0.005) {
    vec3 pickedCol = resCol;
    if (pickW > 0.03) {
      float invPw = 1.0 / pickW;
      pickedCol = (u_physicalMix == 1) ? mixboxFromAccum(pickWAccum, pickRAccum, invPw) : clamp(pickRAccum * invPw, 0.0, 1.0);
    }
    float avgH = (pickW > 0.03) ? (pickH / max(0.04, pickW)) : (extPickH / max(0.04, extPickW));
    float thickFactor = clamp(0.45 + avgH * 0.08, 0.45, 1.25);

    {
      // Oil Brush: bidirectional pigment contamination + z-height load absorption from non-self-wake canvas paint
      float meanA = sampleCount > 0.0 ? (pickA / sampleCount) : 0.0;
      float avgCanvasZ = pickA > 0.02 ? (pickH / pickA) : 0.0;
      float covGate = smoothstep(0.025, 0.55, meanA);
      float lowLoadBoost = 1.0 + (1.0 - resVol) * 0.95;
      float stiffShield = mix(1.24, 0.56, clamp(u_viscosity, 0.0, 1.0));
      float pickRate = (pickW > 0.03)
        ? clamp(u_pickupRatio * 0.34 * (0.4 + 0.6 * u_pressure) * thickFactor * lowLoadBoost * stiffShield * max(0.04, travelRatio) * mix(0.22, 1.0, covGate), 0.0, 0.72)
        : 0.0;

      float prevResVol = resVol;
      float prevResWet = resWet;
      float liftedVol = 0.0;
      float liftedSmudge = 0.0;
      if (u_depleteEnabled == 1 && extPickW > 0.02 && u_pickupRatio > 0.005) {
        float extMeanA = sampleCount > 0.0 ? (extPickA / sampleCount) : 0.0;
        float extAvgZ = extPickA > 0.02 ? (extPickH / extPickA) : 0.0;
        float extAvgWet = extPickA > 0.02 ? (extPickWet / extPickA) : 0.0;
        float zSupply = clamp(extAvgZ / 1.65, 0.0, 1.0);
        float softWet = mix(0.48, 1.0, max(extAvgWet, zSupply * 0.78));
        float maxFromZ = clamp(extMeanA * (0.10 + 0.78 * zSupply) * softWet * (0.30 + 0.70 * u_pickupRatio), 0.0, 0.85);
        float moveGate = smoothstep(0.01, 0.35, u_safeDist);
        float stepMove = clamp(u_safeDist / max(3.0, u_radius * 0.45), 0.06, 1.0) * moveGate;
        float radialPush = 1.0 - 0.35 * clamp(length(sampleCenter - u_to) / max(u_radius, 2.0), 0.0, 1.0);
        float vPick = clamp(u_viscosity, 0.0, 1.0);
        float viscPickCrush = clamp(1.50 - 0.18 * vPick - 1.08 * vPick * vPick * vPick, 0.24, 1.50);
        float crushCurve = clamp(smoothstep(0.04, 0.92, clamp(u_pressureCrush, 0.0, 1.0)) * viscPickCrush, 0.0, 1.0);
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

      if (pickW > 0.03) {
        float smudgeDom = liftedSmudge > 0.001 ? clamp((liftedSmudge * 1.35) / max(resVol + resWet, 0.002), 0.0, 0.92) : 0.0;
        float volLiftDom = liftedVol > 0.0005 ? clamp((liftedVol * 1.35) / max(resVol, 0.002), 0.0, 0.96) : 0.0;
        float effPickRate = clamp(max(pickRate, max(smudgeDom, volLiftDom)) * mix(0.25, 1.0, covGate), 0.0, 0.96);
        resContam = clamp(mix(resContam, 1.0, max(effPickRate, volLiftDom * covGate)), 0.0, 1.0);
        if (prevResVol <= 0.004 && prevResWet <= 0.004) {
          resCol = (meanA >= 0.18) ? pickedCol : mix(u_tubeColor, pickedCol, smoothstep(0.02, 0.18, meanA));
        } else {
          resCol = mixPaintCol(resCol, pickedCol, effPickRate, u_physicalMix);
        }
      }
    }
  } else if (u_mode == 0 && resWet > 0.002) {
    float wetCling = mix(0.75, 1.0, smoothstep(0.03, 0.28, resWet));
    float smudgeDrain = (max(0.004, u_depleteStep * 0.58) * (0.45 + 0.55 * u_pressure) + 0.006 * travelRatio) * wetCling;
    resWet = max(0.0, resWet - smudgeDrain);
    if (resWet <= 0.005) resWet = 0.0;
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
    float pDeplete = u_depleteStep * (0.42 + 0.68 * u_pressure) * (myRawWeight * normScale);
    resVol = max(0.0, resVol - pDeplete);
    if (resVol <= 0.008) resVol = 0.0;
  }

  if (row == 1) {
    outRes = (u_mode == 0)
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
uniform sampler2D u_noiseLut;

uniform vec2 u_simOrigin;
uniform vec2 u_texel;
uniform vec4 u_uvClamp;
uniform vec4 u_tipUvBounds;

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

uniform int u_mode; // 0=oil, 1=spatula, 3=scraper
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
uniform vec3 u_canvasBg;
uniform int u_hasBelow;

${GLSL_RYB_MIX}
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

float sampleNoiseLut(vec2 p, int ch) {
  vec2 cell = mod(floor(p), 256.0);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  vec4 n = texture(u_noiseLut, (cell + f + 0.5) / 256.0);
  return (ch == 0) ? n.r : ((ch == 1) ? n.g : n.b);
}

vec3 u_tubeColorFallback() {
  return texelFetch(u_reservoir, ivec2(0, 0), 0).rgb;
}

float samplePhysH(vec2 uv) {
  if (u_stackHeight == 0) return 0.0;
  return texture(u_state, uv).r;
}

layout(location = 0) out vec4 outPaint;
layout(location = 1) out vec4 outState;

void main() {
  vec4 srcP = texture(u_paint, v_uv);
  vec4 srcS = texture(u_state, v_uv);

  vec2 wp = u_simOrigin + gl_FragCoord.xy;
  float selA = selMaskAlpha(wp);
  if (selA <= 0.004) {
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
  float visc = clamp(u_viscosity, 0.0, 1.0);
  float waterFluid = 1.0 - smoothstep(0.0, 0.70, visc);
  float honeyCohes = smoothstep(0.70, 1.0, visc);
  float viscPushScale = clamp(0.42 - 0.34 * visc - 0.06 * visc * visc, 0.02, 0.42);
  float spreadScale = (u_mode == 0) ? (1.0 + pow(u_pressure, 1.15) * u_pressureCrush * viscPushScale) : 1.0;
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

  if (u_mode == 1 || u_mode == 3) {
    vec2 uvEnd = uv0 + stepUv * float(nSteps);
    vec2 uvSeg = vec2(
      ((segRVec.x * u_rotCos - segRVec.y * u_rotSin) * invR + 1.0) * 0.5,
      ((segRVec.x * u_rotSin + segRVec.y * u_rotCos) * invR + 1.0) * 0.5
    );
    vec2 uvBoxMin = min(uvSeg, min(uv0, uvEnd));
    vec2 uvBoxMax = max(uvSeg, max(uv0, uvEnd));
    float uvSpanPad = (u_mode == 1) ? (10.5 * 0.5 * invR) : 0.002;
    if (uvBoxMax.x < u_tipUvBounds.x - uvSpanPad || uvBoxMin.x > u_tipUvBounds.z + uvSpanPad ||
        uvBoxMax.y < u_tipUvBounds.y - uvSpanPad || uvBoxMin.y > u_tipUvBounds.w + uvSpanPad) {
      outPaint = srcP;
      outState = srcS;
      return;
    }
  }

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

  // Surface biome sampling is deferred inside each mode after cheap coverage early-outs!

  // =========================================================================
  // MODE 0 (OIL IMPASTO BRUSH)
  // =========================================================================
  if (u_mode == 0) {
    float covSum = 0.0;
    float loadedCovSum = 0.0;
    float hairFactorSum = 0.0;
    float loadWeightedSum = 0.0;
    float smudgeWeightedSum = 0.0;
    float maxClumpLoad = 0.0;
    float maxClumpSmudge = 0.0;
    vec4 clumpColWAccum = vec4(0.0);
    vec3 clumpColRAccum = vec3(0.0);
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
      float clSmudge = clamp(resZ.g, 0.0, 1.0);
      maxClumpLoad = max(maxClumpLoad, clLoad);
      maxClumpSmudge = max(maxClumpSmudge, clSmudge);

      // As paint dries out, paint cohesion breaks: each large wet tuft contracts
      // and splits progressively into 2 -> 4 -> 8 crisp individual dry bristle lines!
      // High viscosity honey resists breaking apart and coherently bridges minor splits.
      float clDry = 1.0 - smoothstep(0.04, 0.56, clLoad);
      float honeyCohesion = honeyCohes * (1.0 - clDry * 0.65);
      float shrinkScale = mix(mix(1.0, 0.60, clDry * 0.74), 1.0, honeyCohesion * 0.62);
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
      float hairMix = mix(u_hairContrast * 0.45, max(0.76, u_hairContrast), smoothstep(0.12, 0.80, clDry)) * (1.0 - honeyCohesion * 0.65);
      float hairShaped = mix(1.0, fiberSharp, clamp(hairMix, 0.0, 0.98));

      float dryCoreW = mix(coreW, tightCoreW, clDry);
      float wEff = dryCoreW * c1.y;

      if (wEffCheck > 0.001 && wEff > 0.001) {
        covSum += wEff;
        float clHasPaint = clamp((clLoad - 0.008) / 0.14, 0.0, 1.0);
        float clHasSmudge = clamp((clSmudge - 0.004) / 0.22, 0.0, 1.0);
        float gapFloor = mix(mix(0.76, 0.03, clDry), 0.94, honeyCohesion * 0.75);
        float hairMask = gapFloor + (1.0 - gapFloor) * hairShaped;
        loadedCovSum += wEff * clHasPaint * hairMask;
        hairFactorSum += wEff * hairShaped;
        loadWeightedSum += wEff * clLoad;
        smudgeWeightedSum += wEff * clSmudge;

        float colActive = max(clHasPaint, clHasSmudge);
        float cW = wEff * hairMask * colActive;
        if (cW > 0.0001) {
          if (u_physicalMix == 1) {
            MixboxLatent lat = mixboxToLatent(res.rgb);
            clumpColWAccum += lat.w * cW;
            clumpColRAccum += lat.r * cW;
          } else {
            clumpColRAccum += res.rgb * cW;
          }
          clumpContamAccum += clamp(resZ.b, 0.0, 1.0) * cW;
          clumpColW += cW;
        }
        float carryW = wEff * hairMask * max(clHasPaint * clamp(resZ.b, 0.0, 1.0), clHasSmudge);
        if (carryW > 0.001) {
          clumpZAccum += resZ.r * carryW;
          clumpZWeight += carryW;
        }
      }
    }

    // Cohesive knife-like body when loaded -> breaks sharply into jagged bristle notches & tooth specks on exit
    float clumpCov = clamp(covSum * 0.92, 0.0, 1.0);
    float loadAvg = covSum > 0.001 ? clamp(loadWeightedSum / covSum, 0.0, 1.0) : texelFetch(u_reservoir, ivec2(0, 0), 0).a;
    float smudgeAvg = covSum > 0.001 ? clamp(smudgeWeightedSum / covSum, 0.0, 1.0) : 0.0;
    float clumpZCarry = clumpZWeight > 0.003 ? max(0.0, clumpZAccum / clumpZWeight) : 0.0;
    float contamAvg = clumpColW > 0.0005 ? clamp(clumpContamAccum / clumpColW, 0.0, 1.0) : 0.0;
    float activeLoadedLoad = loadedCovSum > 0.005 ? clamp(loadWeightedSum / max(loadedCovSum, 0.005), 0.0, 1.0) : 0.0;
    float loadedMarksCov = clamp(loadedCovSum * 1.22, 0.0, 1.0) * smoothstep(0.01, 0.22, maxTipA + clumpCov * 0.35);
    float effLoad = mix(loadAvg, max(loadAvg, activeLoadedLoad), smoothstep(0.04, 0.28, loadedMarksCov) * 0.76);
    float dryCov = 1.0 - smoothstep(0.03, 0.36, effLoad);
    float tipMaskScale = smoothstep(0.35, 0.92, u_clumpSizeScale) * (1.0 - dryCov * 0.68);
    float rawBodyCov = clamp(max(maxTipA * tipMaskScale, clumpCov * smoothstep(0.01, 0.25, maxTipA + clumpCov * 0.35)), 0.0, 1.0);
    float bodyCohesion = smoothstep(0.14, 0.60, clumpCov);
    float solidFullBodyW = smoothstep(0.14, 0.44, effLoad) * bodyCohesion;
    float normCov = clamp(mix(loadedMarksCov, rawBodyCov, solidFullBodyW), 0.0, 1.0);

    if (rawBodyCov <= 0.008) {
      outPaint = srcP;
      outState = srcS;
      return;
    }

    vec4 surf = (u_hasSurface == 1)
      ? sampleSurfaceMapBiome(u_surfaceMap, wp, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix)
      : vec4(0.5, 0.5, 0.5, 0.0);
    float sHeight = surf.r;
    vec2 sSlope = (surf.gb - 0.5) * 2.0;
    float sCavity = surf.a;
    vec2 sTangent = vec2(-sSlope.y, sSlope.x);

    float centerMask = smoothstep(0.92, 0.18, absPerp);
    float sideBermMask = smoothstep(0.55, 0.94, absPerp) * smoothstep(1.22, 0.95, absPerp) * rawBodyCov;
    float outerBermMask = clamp(max(edgePileFactor * 0.92, sideBermMask * 0.85), 0.0, 1.0);

    // Continuous across-brush subtle hair grain blended with splitting clump fibers
    float acrossU = dot(segRVec, sPerp) * invR;
    float maxSafeFreq = max(14.0, (u_radius * 0.85) / max(0.45, u_clumpSizeScale));
    float f1Freq = min(maxSafeFreq, 28.0 / clamp(u_clumpSizeScale, 0.45, 2.0));
    float f2Freq = min(maxSafeFreq * 1.7, 62.0 / clamp(u_clumpSizeScale, 0.45, 2.0));
    float fineHair = 0.5 + 0.34 * sin(acrossU * f1Freq) + 0.16 * sin(acrossU * f2Freq + 1.3);
    float dryStage = 1.0 - smoothstep(0.015, 0.44, effLoad);
    float clumpHair = covSum > 0.001 ? clamp(hairFactorSum / covSum, 0.0, 1.0) : 0.75;
    float rawHair = mix(clumpHair, fineHair, mix(0.28, 0.22, dryStage));

    // PRESSURE CRUSH & BINGHAM VISCOSITY TOPOLOGY:
    // Watery paint (0%) obeys pressure crush strongly -> flattens & pushes out to the edges.
    // Buttery oil (70%) keeps balanced sculptural hills & berms.
    // Heavy honey (100%) resists flattening and coherently reassembles into a smooth convex dome!
    float crushAmt = clamp(u_pressureCrush, 0.0, 1.0);
    float baseCrushCurve = smoothstep(0.04, 0.92, crushAmt);
    float viscCrushMult = clamp(1.50 - 0.18 * visc - 1.08 * visc * visc * visc, 0.24, 1.50);
    float crushCurve = clamp(baseCrushCurve * viscCrushMult, 0.0, 1.0);
    float hairReassemble = honeyCohes * 0.72 * (1.0 - dryStage * 0.60);
    float hairVisibility = clamp(mix(0.18, 0.92, max(max(crushCurve, u_furrowDepth * 0.58), dryStage * 0.92)) * (1.0 - hairReassemble * 0.65), 0.10, 0.98);
    float dryHairSharp = smoothstep(mix(0.04, 0.26, dryStage), mix(0.96, 0.76, dryStage), rawHair);
    float hairAvg = mix(1.0, mix(0.62, 1.0, dryHairSharp) * mix(1.0, dryHairSharp, dryStage * 0.72), hairVisibility * mix(u_hairContrast, 1.0, dryStage * 0.65));
    hairAvg = mix(hairAvg, 1.0, hairReassemble);

    // Continuous capsule sweep weight -> ZERO 3.5px discrete cap striping!
    float stepTravelFrac = (u_prevDistTotal <= 0.001) ? 1.0 : clamp(u_safeDist / max(1.8, u_radius * 0.28), 0.06, 1.0);
    float leadSweep = smoothstep(-u_radius * 0.85, u_safeDist + u_radius * 0.25, proj);
    float wakeUpdateW = isSameWake
      ? clamp(normCov * mix(0.42 * stepTravelFrac + 0.18, 1.0, leadSweep * stepTravelFrac), 0.0, normCov)
      : normCov;
    float physWakeW = isSameWake
      ? clamp(rawBodyCov * mix(0.42 * stepTravelFrac + 0.18, 1.0, leadSweep * stepTravelFrac), 0.0, rawBodyCov)
      : rawBodyCov;

    // Directional shear & multi-tap smudge advection + symmetric local equilibrium:
    // Dry bristles comb crisp streaks and move existing paint + height forward without blowing out holes.
    float shearBaseH = (u_stackHeight == 1) ? max(0.0, srcS.r) : 0.0;
    float shearSurfExpose = 1.0 - smoothstep(mix(0.28, 0.06, u_heightShield), mix(4.2, 0.72, u_heightShield) * (0.82 + 0.26 * u_surfRelief), shearBaseH) * smoothstep(0.0, 0.12, u_heightShield);
    float dryShearContract = mix(1.0, 0.68, dryStage * 0.65);
    float dispScale = mix(1.38, 0.42, visc) * (0.35 + 0.65 * clamp(srcS.r * 0.22 + srcS.g, 0.0, 1.0)) * dryShearContract;
    float slipVelMult = (u_hasSurface == 1) ? mix(1.0, mix(0.70, 1.45, u_surfSlip), shearSurfExpose) : 1.0;
    float tanSign = (dot(sTangent, sDir) >= 0.0) ? 1.0 : -1.0;
    vec2 grainPush = (u_hasSurface == 1)
      ? (sTangent * (tanSign * u_surfChannel * 0.90) - sSlope * (u_surfChannel * 0.45)) * (1.15 - visc * 0.60) * rawBodyCov * shearSurfExpose
      : vec2(0.0);
    float latNorm = clamp(dot(segRVec, sPerp) * invR * 2.0, -1.0, 1.0);
    vec2 pullVec = (sDir * (1.2 + min(4.5, u_safeDist * 0.35)) + sPerp * (latNorm * crushCurve * mix(1.4, 2.2, waterFluid)) - worldTipPush * 1.4) * dispScale * slipVelMult + grainPush;
    float advLen = length(pullVec);
    if (advLen > 6.0) pullVec *= (6.0 / advLen);
    vec2 advUv = clamp(v_uv - pullVec * u_texel, u_uvClamp.xy, u_uvClamp.zw);
    if (!inSelWorld(u_simOrigin + advUv * 1024.0)) advUv = v_uv;

    vec4 advP = texture(u_paint, advUv);
    float advH = samplePhysH(advUv);
    float advWet = texture(u_state, advUv).g;
    float baseH = (u_stackHeight == 1) ? srcS.r : 0.0;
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
    float loadFactor = clamp(smoothstep(0.10, 0.44, effLoad) * (0.32 + 0.68 * effLoad), 0.0, 1.0);
    float denseFlow = clamp(u_paintSupply * u_strokeOpacity, 0.0, 1.0);
    float viscHeightScale = clamp(0.16 + 1.20 * pow(visc, 1.02), 0.16, 1.38);
    float domeRebound = honeyCohes * 0.42 * (1.0 - dryStage * 0.55);
    float effShapeCrush = clamp(crushCurve * (1.0 - domeRebound), 0.0, 1.0);
    float rawSlabH = max(0.0, u_impasto) * 5.0 * (0.45 + 0.55 * bestBump) * normCov * loadFactor * denseFlow * viscHeightScale * selA;
    float hillDome = pow(clamp(1.0 - absPerp * absPerp, 0.0, 1.0), mix(0.72, 0.56, honeyCohes));
    float convexProfile = mix(0.32, 1.38, hillDome);
    float concaveProfile = mix(1.0, mix(0.20, 0.08, waterFluid), effShapeCrush);
    float shapeProfile = mix(convexProfile, concaveProfile, effShapeCrush);
    float sideExtrudeBoost = 1.0 + outerBermMask * crushCurve * mix(1.45, 0.65, honeyCohes);
    float bermLipH = outerBermMask * crushCurve * u_impasto * (4.2 + 5.2 * crushCurve) * loadFactor * denseFlow * viscHeightScale;
    float estFreshH = rawSlabH * shapeProfile + bermLipH * sideExtrudeBoost * 0.48;
    float projH = max(existH, existH * 0.65 + estFreshH * (1.0 - dryStage * 0.55));

    float shieldBias = smoothstep(0.0, 0.12, u_heightShield);
    float sealFloor = mix(0.28, 0.06, u_heightShield);
    float sealTop = mix(4.2, 0.72, u_heightShield) * (0.82 + 0.26 * u_surfRelief);
    float surfExpose = (1.0 - smoothstep(sealFloor, sealTop, projH) * shieldBias) * (1.0 - honeyCohes * 0.45 * (1.0 - dryStage));

    // Organic multi-scale canvas grain + directional drag fibers (matches knife tooth grip)
    float fineGrain = sampleNoiseLut(wp * 0.55, 0);
    float broadGrain = sampleNoiseLut(wp * 0.085, 1);
    vec2 odCoord = vec2(dot(wp, sDir) * 0.052, dot(wp, sPerp) * 0.76);
    float dragFibers = sampleNoiseLut(odCoord, 2);

    float resistVal = (u_hasSurface == 1) ? clamp(u_surfResist, 0.0, 1.0) : 0.72;
    float rawPaperH = (u_hasSurface == 1)
      ? clamp(sHeight * (0.82 - 0.08 * resistVal) + (1.0 - sCavity) * 0.18 + 0.14 * u_surfRelief * (sHeight - 0.5) - sCavity * 0.18 * resistVal, 0.0, 1.0)
      : clamp(0.24 + 0.46 * fineGrain + 0.30 * broadGrain, 0.0, 1.0);
    float basePaperTooth = (u_hasSurface == 1)
      ? clamp(rawPaperH * 0.76 + fineGrain * 0.16 + broadGrain * 0.08, 0.0, 1.0)
      : rawPaperH;

    // Combine surface tooth with bristle notches & outer edge breakup so exit splits crisply into tooth islands
    float bristleNotch = (dryHairSharp - 0.46) * mix(0.06, 0.34, dryStage) + (dragFibers - 0.50) * 0.14 * dryStage;
    float edgeBreak = smoothstep(0.66, 1.0, absPerp) * (0.08 + 0.16 * dryStage);
    float gripRelief = clamp(basePaperTooth + bristleNotch - edgeBreak, 0.0, 1.0);

    float tailLoad = max(effLoad, maxClumpLoad * 0.65);
    float workEffort = clamp(u_pressure * 0.48 + crushCurve * 0.22 + u_paintSupply * 0.26 + srcP.a * 0.28, 0.0, 1.35);
    float wetThresh = clamp((0.26 - workEffort * 0.44) * resistVal + waterFluid * crushCurve * centerMask * 0.24, -0.25, 0.46);
    float dryThresh = clamp(0.34 + 0.59 * dryStage - u_pressure * 0.08, 0.26, 0.94);
    float toothThresh = mix(wetThresh, dryThresh, pow(dryStage, 0.78));

    float toothEdge = mix(0.09, 0.032, smoothstep(0.15, 0.75, dryStage));
    float crispTooth = smoothstep(toothThresh - toothEdge, toothThresh + toothEdge, gripRelief);
    float valleyKeepFloor = mix(0.28, 0.0, smoothstep(0.06, 0.38, dryStage));
    float softTooth = valleyKeepFloor + (1.0 - valleyKeepFloor) * crispTooth;
    float dryGate = max(surfExpose, dryStage * 0.90);
    float toothInfluence = (u_hasSurface == 1)
      ? clamp(mix(resistVal * max(0.55, u_surfToothWeight), max(resistVal, 0.85), dryStage) * dryGate, 0.0, 1.0)
      : clamp(mix(0.22, 0.96, dryStage) * dryGate, 0.0, 1.0);
    float toothCatch = mix(1.0, softTooth, toothInfluence);
    float dryMinFloor = mix(0.04, 0.0, dryStage);
    toothCatch = clamp(mix(toothCatch, 1.0, crushCurve * (1.0 - dryStage) * (1.0 - surfExpose * 0.55) * 0.45), dryMinFloor, 1.0);

    // MODE 0: UNIFIED OIL PAINT (CONVEX HILL -> CONCAVE CRUSH + KNIFE DISTRIBUTION + CRISP TOOTH EXIT)
    // When brush is out of paint & smudge carry over blank canvas, leave pixel untouched!
    if (loadAvg <= 0.008 && maxClumpLoad <= 0.008 && smudgeAvg <= 0.004 && maxClumpSmudge <= 0.004 && srcP.a <= 0.003 && dirCarryP.a <= 0.003) {
      outPaint = srcP;
      outState = srcS;
      return;
    }

    vec3 brushCol = u_tubeColorFallback();
    if (clumpColW > 0.0005) {
      float invCcw = 1.0 / clumpColW;
      brushCol = (u_physicalMix == 1) ? mixboxFromAccum(clumpColWAccum, clumpColRAccum, invCcw) : clamp(clumpColRAccum * invCcw, 0.0, 1.0);
    }
    if (u_hasSurface == 1) {
      float surfTone = (sHeight - 0.5) * u_surfRelief * surfExpose * (10.0 / 255.0);
      brushCol = clamp(brushCol + vec3(surfTone), 0.0, 1.0);
    }

    // Cohesive knife-like solid coat while loaded; on exit, caught teeth stay crisp & opaque and stop cleanly at 0.8%
    float loadAlphaGate = smoothstep(0.008, 0.024, tailLoad);
    float dryScumbleAlpha = mix(1.0, 0.28 + 0.72 * smoothstep(0.012, 0.16, tailLoad), dryStage);
    float hairOpacityMod = mix(mix(0.88, 1.0, hairAvg), 0.78 + 0.22 * dryHairSharp, dryStage);
    float flowRate = (u_paintSupply <= 0.001 ? 0.0 : clamp(0.05 + 0.95 * pow(u_paintSupply, 1.1), 0.0, 1.0)) * selA;
    // Under heavy crush, watery (0%) paint squeezes thinner in the center & pools at pushed edges;
    // viscous oil/honey retains opaque body across the stroke.
    float centerPushThin = waterFluid * crushCurve * centerMask * (0.26 + 0.22 * u_pressure) * (1.0 - dryStage * 0.65);
    float rimPoolBoost = waterFluid * crushCurve * smoothstep(0.42, 0.92, absPerp) * 0.18;
    float viscCoatMod = clamp((1.0 - centerPushThin) + rimPoolBoost, 0.38, 1.15);

    float fullRaw = clamp(normCov * viscCoatMod, 0.0, 1.0) * hairOpacityMod * toothCatch * dryScumbleAlpha * loadAlphaGate;
    float fullStep = isSameWake
      ? clamp(fullRaw * max(mix(0.45, 0.72, dryStage), wakeUpdateW / max(0.01, normCov)), 0.0, 1.0)
      : clamp(fullRaw, 0.0, 1.0);
    float opacCeil = clamp(u_strokeOpacity, 0.0, 0.995);
    float glazeStep;
    if (!isSameWake) {
      glazeStep = clamp(opacCeil * flowRate * fullRaw, 0.0, 1.0);
    } else {
      float ds = clamp(u_safeDist / max(3.5, u_radius * 1.15), 0.004, 0.65);
      float wakeW = mix(0.45, 1.0, clamp(wakeUpdateW / max(0.01, normCov), 0.0, 1.0));
      float rateK = -log(max(0.005, 1.0 - opacCeil * flowRate));
      float glazeShape = clamp(normCov * viscCoatMod * mix(1.0, hairOpacityMod * toothCatch, mix(0.30, 0.92, dryStage)) * dryScumbleAlpha * loadAlphaGate, 0.0, 1.0);
      glazeStep = clamp((1.0 - exp(-rateK * ds * wakeW)) * glazeShape, 0.0, 1.0);
    }
    float freshAlpha = mix(glazeStep, clamp(fullStep * flowRate, 0.0, 1.0), smoothstep(0.85, 0.995, u_strokeOpacity));

    // Energy-conserving directional paint smudge + carried dry smudge (on thin/blank canvas only) + bristle-fiber raking
    float bareCanvasCarry = 1.0 - smoothstep(0.06, 0.55, srcP.a);
    float dryCarryTarget = max(smudgeAvg, maxClumpSmudge * 0.45) * rawBodyCov * (0.35 + 0.65 * dryHairSharp) * toothCatch * dryStage * bareCanvasCarry * selA;
    vec4 smudgeEffP = (dirCarryP.a > 0.012) ? dirCarryP : localAvgP;
    float smudgeAvail = smoothstep(0.008, 0.08, max(dirCarryP.a, localAvgP.a));
    float dryFiberRake = mix(1.0, clamp(dryHairSharp * 1.25 * (0.32 + 0.68 * toothCatch), 0.0, 1.0), dryStage);
    float visMove = mix(0.24 + 0.56 * (1.0 - visc) + 0.24 * u_pickupRatio, 0.58 + 0.42 * u_pickupRatio, dryStage);
    float smudgeMoveW = clamp(
      max(wakeUpdateW, physWakeW * (0.35 + 0.65 * max(u_pressure, crushCurve * 0.85))) * dryFiberRake * visMove * smudgeAvail * selA,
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
          float thinWipe = (1.0 - zCoverFloor * (1.0 - waterFluid * 0.45)) * clamp(crushCurve * u_pressure * mix(0.12, 0.34, waterFluid) * (1.0 - honeyCohes * 0.75), 0.0, 0.34);
          float eqA = clamp(conservEqA * (1.0 - thinWipe), 0.0, 1.0);
          outBaseA = (srcP.a > eqA)
            ? mix(srcP.a, eqA, clamp(smudgeMoveW * mix(0.22, 0.48, waterFluid), 0.0, 0.48))
            : srcP.a;
        }
        vec3 safeSrcCol = srcP.a > 0.006 ? clamp(srcP.rgb / srcP.a, 0.0, 1.0) : dragCol;
        vec3 effSrcCol = safeSrcCol;
        vec3 effDragCol = dragCol;
        vec3 curCol = mix(effDragCol, effSrcCol, srcColTrust);
        float cMix = srcP.a > 0.006
          ? (smudgeMoveW * clamp(smudgeEffP.a / max(srcP.a * 1.15 + smudgeEffP.a, 0.001), 0.08, 0.80))
          : 1.0;
        vec3 mCol = mixPaintCol(curCol, effDragCol, cMix, u_physicalMix);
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
      float stirShield = smoothstep(0.25, 0.92, basePremul.a);
      float depositMix = clamp((freshAlpha / max(0.001, outA)) * mix(1.0, mix(1.0, 0.58, u_pickupRatio * 0.55), stirShield), 0.0, 1.0);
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
    float furrowViscMod = mix(0.45, 1.0, smoothstep(0.0, 0.55, visc)) * (1.0 - honeyCohes * 0.52 * (1.0 - dryStage));
    float freshMicroTex = (hairAvg - 0.85) * u_impasto * (0.85 + 3.0 * effShapeCrush) * u_furrowDepth * loadFactor * denseFlow * viscHeightScale * furrowViscMod;

    float toothRelief = (u_hasSurface == 1) ? mix(1.0, 0.72 + 0.56 * sHeight, clamp(u_surfRelief * surfExpose, 0.0, 1.0)) : 1.0;
    float baseSlabH = rawSlabH * toothRelief * mix(1.0, toothCatch, dryStage * 0.85);
    float freshSlabTarget = max(0.0, baseSlabH * shapeProfile + bermLipH * sideExtrudeBoost * 0.48 + freshMicroTex * mix(1.0, toothCatch, dryStage * 0.85));

    float dragH = mix(advH, dirCarryH, 0.45);
    float maxExistH = max(baseH, max(dragH, max(localAvgH, clumpZCarry)));
    float advectedH = mix(baseH, dragH, clamp(smudgeMoveW * 0.72, 0.0, 0.78));
    if (dryCarryTarget > 0.002 && clumpZCarry > 0.002) {
      float carryTargetH = clumpZCarry * clamp(finalP.a / max(max(smudgeAvg, dryCarryTarget), 0.18), 0.0, 1.0);
      float carryPullW = clamp(dryCarryTarget * 0.78 * dryStage, 0.0, 0.68);
      advectedH = mix(advectedH, max(advectedH, carryTargetH), carryPullW);
    }
    float crushDrop = crushCurve * centerMask * (0.08 + 0.40 * u_pressure) * physWakeW * mix(1.0, 0.35, honeyCohes);
    float crushedCenterH = advectedH * (1.0 - clamp(crushDrop, 0.0, mix(0.62, 0.80, waterFluid)));
    float displacedPool = advectedH * crushCurve * (0.12 + 0.24 * u_pressure) * mix(1.0, 0.45, honeyCohes);
    float bermLift = outerBermMask * physWakeW * displacedPool * mix(0.52, 0.24, waterFluid);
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
      if (honeyCohes > 0.01 || waterFluid > 0.01) {
        vec2 stepP1 = sPerp * (1.6 * u_texel);
        float hP1 = texture(u_state, clamp(v_uv + stepP1, u_uvClamp.xy, u_uvClamp.zw)).r;
        float hM1 = texture(u_state, clamp(v_uv - stepP1, u_uvClamp.xy, u_uvClamp.zw)).r;
        float smoothAcrossH = (hP1 + hM1) * 0.5;
        float interiorGate = smoothstep(0.28, 0.72, rawBodyCov);
        if (honeyCohes > 0.01) {
          nextH = mix(nextH, max(nextH * 0.94, smoothAcrossH), honeyCohes * 0.36 * interiorGate);
        }
        if (waterFluid > 0.01) {
          nextH = mix(nextH, min(nextH, smoothAcrossH * 0.88), waterFluid * 0.30 * interiorGate);
        }
      }
    }
    if (finalP.a <= 0.002) nextH = 0.0;

    // Gate specular gloss strictly to genuinely loaded paint; empty/drying bristles progressively dry scuffed paint
    float freshWetLoad = smoothstep(0.45, 0.85, loadAvg);
    float freshWet = normCov * freshWetLoad * loadFactor * smoothstep(0.05, 0.30, u_impasto) * denseFlow * toothCatch * selA;
    freshWet = clamp(freshWet * mix(0.68, 1.24, visc), 0.0, 1.0);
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
  if (u_mode == 3) {
    if (maxTipA <= 0.01) {
      outPaint = srcP;
      outState = srcS;
      return;
    }
    // MODE 3: PAINT SCRAPER / IMPASTO CARVER
    float sHeight = (u_hasSurface == 1)
      ? sampleSurfaceMapBiome(u_surfaceMap, wp, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix).r
      : 0.5;
    float crush = pow(u_pressure, 1.15) * (0.45 + 0.55 * u_pressureCrush);
    float poreStay = (u_hasSurface == 1) ? clamp((1.0 - sHeight) * (1.0 - crush) * 0.65, 0.0, 0.60) : 0.0;
    float scrapePow = clamp(maxBladeVert * (0.40 + 0.60 * u_pressure) * u_strokeOpacity * (u_paintSupply <= 0.001 ? 0.0 : (0.15 + 0.85 * u_paintSupply)) * (1.0 - poreStay) * selA, 0.0, 1.0);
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

  // MODE 1: RIGID RELATIVE AUTO-HOVER PALETTE KNIFE (EVEN Z-HEIGHT DISTRIBUTION + EXCESS SQUEEZE)
  // Auto-hover reads precomputed localMaxZ from OIL_PICKUP_FS row 1 (.a) to avoid 33 redundant texture fetches per fragment.
  float localMaxZ = (u_stackHeight == 1) ? texelFetch(u_reservoir, ivec2(0, 1), 0).a : 0.0;
  float bladeCov = smoothstep(0.16, 0.48, maxTipA);
  float bladeMove = smoothstep(0.01, 0.14, u_safeDist);
  float digFrac = clamp(u_pressureCrush * clamp(1.28 - 0.40 * visc, 0.88, 1.28), 0.0, 1.0);
  float curH = (u_stackHeight == 1) ? max(0.0, srcS.r) : 0.0;

  float hoverMargin = 0.12;
  float digCurve = pow(digFrac, 1.12);
  float targetZ = localMaxZ * max(0.0, 1.0 - digCurve);
  float engageW = smoothstep(0.0, 0.004, digFrac);
  float knifeZ = mix(localMaxZ + hoverMargin, targetZ, engageW);
  float hitTall = smoothstep(knifeZ, knifeZ + max(0.12, min(0.35, localMaxZ * 0.18)), curH);

  // Stationary dab/press: skip clump color math and surface sampling cleanly
  if (bladeCov > 0.005 && bladeMove <= 0.005) {
    float initFlatH = (curH > knifeZ) ? mix(curH, knifeZ, bladeCov) : curH;
    if (u_stackHeight == 0) initFlatH = 0.0;
    bool dabCut = curH > knifeZ;
    float dabB = dabCut ? max(srcS.b, u_prevDistTotal) : srcS.b;
    float dabA = dabCut ? max(srcS.b < -50000.0 ? curH : max(0.0, srcS.a), curH) : srcS.a;
    outPaint = srcP;
    outState = vec4(initFlatH, srcS.g, dabB, dabA);
    return;
  }

  float localKernSq = max(12.0, u_radius * u_radius * 0.048);

  // Lateral Excess Squeeze ONLY outside the active knife shape when plowing thick impasto or overfull crush
  if (bladeCov <= 0.005) {
    if (bladeMove <= 0.01 || engageW <= 0.01) {
      outPaint = srcP;
      outState = srcS;
      return;
    }
    // Probe perpendicular alignment before scanning reservoir slots
    float segRLen = length(segRVec);
    float latAlign = segRLen > 0.001 ? abs(dot(segRVec, sPerp)) / segRLen : 0.0;
    float latGate = smoothstep(0.28, 0.65, latAlign);
    if (latGate <= 0.005) {
      outPaint = srcP;
      outState = srcS;
      return;
    }

    float sqGlobalVolSum = 0.0;
    float sqGlobalExSum = 0.0;
    float sqGlobalCnt = 0.0;
    float sqGlobalValidW = 0.0;
    float sqLocalVolAccum = 0.0;
    float sqLocalWAccum = 0.0;
    float sqLocalValidW = 0.0;

    for (int i = 0; i < ${MAX_CLUMPS}; i++) {
      if (i >= u_clumpCount) break;
      vec2 sp = texelFetch(u_clumpTex, ivec2(i, 0), 0).zw;
      vec4 slotRes = texelFetch(u_reservoir, ivec2(i, 0), 0);
      vec4 slotZ = texelFetch(u_reservoir, ivec2(i, 1), 0);
      float slotVol = clamp(slotRes.a, 0.0, 1.0);
      float slotAlpha = clamp(slotZ.b, 0.0, 1.0);
      bool slotValid = (slotVol > 0.005 && slotAlpha > 0.002);
      float effSlotVol = slotValid ? slotVol : 0.0;
      sqGlobalVolSum += effSlotVol;
      sqGlobalExSum += slotValid ? clamp(slotZ.g, 0.0, 1.0) : 0.0;
      sqGlobalCnt += 1.0;
      if (slotValid) sqGlobalValidW += effSlotVol;

      vec2 dVec = wp - sp;
      float d2 = dot(dVec, dVec);
      if (d2 < localKernSq * 5.3) {
        float bw = exp(-d2 / localKernSq);
        if (bw > 0.005) {
          if (slotValid) sqLocalValidW += bw * effSlotVol;
          sqLocalVolAccum += effSlotVol * bw;
          sqLocalWAccum += bw;
        }
      }
    }

    float sqGlobalMass = sqGlobalCnt > 0.5 ? clamp(sqGlobalVolSum / sqGlobalCnt, 0.0, 1.0) : 0.0;
    float sqLocalMass = sqLocalWAccum > 0.01 ? clamp(sqLocalVolAccum / sqLocalWAccum, 0.0, 1.0) : sqGlobalMass;
    float sqBladeMass = (sqLocalWAccum > 0.01 && sqLocalValidW > 0.0001)
      ? mix(sqLocalMass, sqGlobalMass, 0.14)
      : ((sqGlobalValidW > 0.0001) ? sqGlobalMass * 0.25 : 0.0);
    float sqCutExcess = sqGlobalCnt > 0.5 ? clamp(sqGlobalExSum / sqGlobalCnt, 0.0, 1.0) : 0.0;
    float squeezeSource = max(
      sqCutExcess,
      hitTall * (0.45 + 0.55 * digFrac)
    );
    if (squeezeSource <= 0.05 || sqBladeMass <= 0.01) {
      outPaint = srcP;
      outState = srcS;
      return;
    }

    // Probe inward perpendicular to stroke direction toward the knife body to find lateral edge proximity
    float latSignOut = dot(segRVec, sPerp) >= 0.0 ? 1.0 : -1.0;
    vec2 inwardDirWorld = -sPerp * latSignOut;
    float reachPx = clamp(2.0 + squeezeSource * min(7.0, u_radius * 0.14) * mix(1.30, 0.78, visc), 2.0, 9.5);
    float inTipHit = 0.0;
    float edgeProx = 0.0;
    for (int m = 1; m <= 3; m++) {
      float f = float(m) / 3.0;
      vec2 probeW = segRVec + inwardDirWorld * (reachPx * f);
      vec2 pUv = vec2(
        ((probeW.x * u_rotCos - probeW.y * u_rotSin) * invR + 1.0) * 0.5,
        ((probeW.x * u_rotSin + probeW.y * u_rotCos) * invR + 1.0) * 0.5
      );
      if (pUv.x >= 0.0 && pUv.x <= 1.0 && pUv.y >= 0.0 && pUv.y <= 1.0) {
        float ta = texture(u_tip, pUv).r;
        if (ta > 0.24) {
          inTipHit = max(inTipHit, smoothstep(0.22, 0.54, ta));
          edgeProx = max(edgeProx, (1.0 - f * 0.72));
        }
      }
    }
    float beadMask = inTipHit * edgeProx * clamp((squeezeSource - 0.05) / 0.45, 0.0, 1.0) * latGate;
    if (beadMask <= 0.015) {
      outPaint = srcP;
      outState = srcS;
      return;
    }

    vec4 sqWAccum = vec4(0.0);
    vec3 sqRAccum = vec3(0.0);
    float sqAlphaAccum = 0.0;
    float sqColW = 0.0;
    bool useLocalCol = (sqLocalValidW > 0.0001);
    for (int i = 0; i < ${MAX_CLUMPS}; i++) {
      if (i >= u_clumpCount) break;
      vec4 slotRes = texelFetch(u_reservoir, ivec2(i, 0), 0);
      vec4 slotZ = texelFetch(u_reservoir, ivec2(i, 1), 0);
      float slotVol = clamp(slotRes.a, 0.0, 1.0);
      float slotAlpha = clamp(slotZ.b, 0.0, 1.0);
      if (slotVol <= 0.005 || slotAlpha <= 0.002) continue;
      float cw = slotVol;
      if (useLocalCol) {
        vec2 sp = texelFetch(u_clumpTex, ivec2(i, 0), 0).zw;
        vec2 dVec = wp - sp;
        float d2 = dot(dVec, dVec);
        if (d2 >= localKernSq * 5.3) continue;
        float bw = exp(-d2 / localKernSq);
        if (bw <= 0.005) continue;
        cw = bw * slotVol;
      }
      if (u_physicalMix == 1) {
        MixboxLatent lat = mixboxToLatent(slotRes.rgb);
        sqWAccum += lat.w * cw;
        sqRAccum += lat.r * cw;
      } else {
        sqRAccum += slotRes.rgb * cw;
      }
      sqAlphaAccum += slotAlpha * cw;
      sqColW += cw;
    }
    vec3 bladeCol = vec3(0.0);
    if (sqColW > 0.0001) {
      float invSq = 1.0 / sqColW;
      bladeCol = (u_physicalMix == 1) ? mixboxFromAccum(sqWAccum, sqRAccum, invSq) : clamp(sqRAccum * invSq, 0.0, 1.0);
    }
    float bladeAlpha = sqColW > 0.0001 ? clamp(sqAlphaAccum / sqColW, 0.0, 1.0) : 0.0;

    float squeezeStep = (u_prevDistTotal <= 0.001) ? 1.0 : clamp(u_safeDist / max(2.0, u_radius * 0.22), 0.16, 0.85);
    float beadSrcA = clamp(max(bladeAlpha, srcP.a * hitTall), 0.0, 1.0);
    float beadA = clamp(beadMask * (0.32 + 0.62 * sqBladeMass) * u_paintSupply * u_strokeOpacity * squeezeStep * beadSrcA, 0.0, 0.94);
    float beadH = (u_stackHeight == 1)
      ? clamp(beadMask * squeezeSource * u_impasto * (0.60 + 0.40 * sqBladeMass) * clamp(0.18 + 0.82 * beadSrcA, 0.0, 1.0) * clamp(0.35 + 0.93 * visc, 0.35, 1.32), 0.0, 4.5)
      : 0.0;
    vec4 nextBeadP = srcP;
    if (beadA > 0.004 && u_alphaLock == 0) {
      if (srcP.a <= 0.004) {
        nextBeadP = vec4(bladeCol * beadA, beadA);
      } else {
        float outA = clamp(max(srcP.a, beadA), 0.0, 1.0);
        vec3 sc = clamp(srcP.rgb / srcP.a, 0.0, 1.0);
        vec3 oc = mixPaintCol(sc, bladeCol, clamp((beadA / max(0.001, outA)) * 0.72, 0.0, 0.85), u_physicalMix);
        nextBeadP = vec4(oc * outA, outA);
      }
    }
    bool beadWasBlank = (srcP.a <= 0.02 && curH <= 0.002) || (srcS.b >= 0.0 && srcS.a < -0.5);
    float beadTagB = (beadA > 0.004 || beadH > 0.004) ? u_prevDistTotal : srcS.b;
    float beadTagA = beadWasBlank ? -1.0 : max(srcS.b < -50000.0 ? curH : max(0.0, srcS.a), curH);
    outPaint = nextBeadP;
    outState = vec4(clamp(max(curH, beadH), 0.0, ${MAX_HEIGHT.toFixed(1)}), max(srcS.g, beadMask * 0.55), beadTagB, beadTagA);
    return;
  }

  if (engageW <= 0.005 && curH <= knifeZ + 0.002 && (u_stackHeight == 1 || digFrac < 0.72)) {
    outPaint = srcP;
    outState = srcS;
    return;
  }

  vec4 localRgbWAccum = vec4(0.0);
  vec3 localRgbRAccum = vec3(0.0);
  float localAlphaAccum = 0.0;
  float localColW = 0.0;
  float localVolAccum = 0.0;
  float localWAccum = 0.0;

  vec4 globalRgbWAccum = vec4(0.0);
  vec3 globalRgbRAccum = vec3(0.0);
  float globalAlphaAccum = 0.0;
  float globalColW = 0.0;
  float globalVolSum = 0.0;
  float globalZSum = 0.0;
  float globalCnt = 0.0;

  for (int i = 0; i < ${MAX_CLUMPS}; i++) {
    if (i >= u_clumpCount) break;
    vec2 sp = texelFetch(u_clumpTex, ivec2(i, 0), 0).zw;
    vec4 slotRes = texelFetch(u_reservoir, ivec2(i, 0), 0);
    vec4 slotZ = texelFetch(u_reservoir, ivec2(i, 1), 0);
    float slotVol = clamp(slotRes.a, 0.0, 1.0);
    float slotAlpha = clamp(slotZ.b, 0.0, 1.0);
    bool slotValid = (slotVol > 0.005 && slotAlpha > 0.002);
    float effSlotVol = slotValid ? slotVol : 0.0;
    globalVolSum += effSlotVol;
    globalZSum += slotValid ? max(0.0, slotZ.r) : 0.0;
    globalCnt += 1.0;

    vec2 dVec = wp - sp;
    float d2 = dot(dVec, dVec);
    float bw = (d2 < localKernSq * 5.3) ? exp(-d2 / localKernSq) : 0.0;
    if (slotValid) {
      if (u_physicalMix == 1) {
        MixboxLatent lat = mixboxToLatent(slotRes.rgb);
        globalRgbWAccum += lat.w * effSlotVol;
        globalRgbRAccum += lat.r * effSlotVol;
        if (bw > 0.005) {
          float cw = bw * effSlotVol;
          localRgbWAccum += lat.w * cw;
          localRgbRAccum += lat.r * cw;
          localAlphaAccum += slotAlpha * cw;
          localColW += cw;
        }
      } else {
        globalRgbRAccum += slotRes.rgb * effSlotVol;
        if (bw > 0.005) {
          float cw = bw * effSlotVol;
          localRgbRAccum += slotRes.rgb * cw;
          localAlphaAccum += slotAlpha * cw;
          localColW += cw;
        }
      }
      globalAlphaAccum += slotAlpha * effSlotVol;
      globalColW += effSlotVol;
    }
    if (bw > 0.005) {
      localVolAccum += effSlotVol * bw;
      localWAccum += bw;
    }
  }

  float globalMass = globalCnt > 0.5 ? clamp(globalVolSum / globalCnt, 0.0, 1.0) : 0.0;
  float localMass = localWAccum > 0.01 ? clamp(localVolAccum / localWAccum, 0.0, 1.0) : globalMass;
  // Distribute picked-up Z-height paint volume smoothly across loaded blade regions,
  // while keeping pigment color & translucency strictly spatial so left & right sides smear simultaneously!
  float bladeMass = (localWAccum > 0.01 && localColW > 0.0001)
    ? mix(localMass, globalMass, 0.14)
    : ((globalColW > 0.0001) ? globalMass * 0.25 : 0.0);

  // If blade is clean (no picked-up paint) AND canvas height is at/below knifeZ (or hovering at 0%), glide untouched!
  if ((bladeMass <= 0.005 || engageW <= 0.005) && curH <= knifeZ + 0.002 && (u_stackHeight == 1 || digFrac < 0.72)) {
    outPaint = srcP;
    outState = srcS;
    return;
  }

  vec3 bladeCol;
  float bladeAlpha;
  if (localColW > 0.0001) {
    float invLcw = 1.0 / localColW;
    bladeCol = (u_physicalMix == 1) ? mixboxFromAccum(localRgbWAccum, localRgbRAccum, invLcw) : clamp(localRgbRAccum * invLcw, 0.0, 1.0);
    bladeAlpha = clamp(localAlphaAccum * invLcw, 0.0, 1.0);
  } else if (globalColW > 0.0001) {
    float invGcw = 1.0 / globalColW;
    bladeCol = (u_physicalMix == 1) ? mixboxFromAccum(globalRgbWAccum, globalRgbRAccum, invGcw) : clamp(globalRgbRAccum * invGcw, 0.0, 1.0);
    bladeAlpha = clamp(globalAlphaAccum * invGcw, 0.0, 1.0);
  } else {
    bladeCol = vec3(0.0);
    bladeAlpha = 0.0;
  }
  float bladeZCarry = globalCnt > 0.5 ? max(0.0, globalZSum / globalCnt) : 0.0;

  // Canvas-level scrape factor: active only when blade presses down right onto/into canvas relief
  float nearCanvas = 1.0 - smoothstep(0.08, 0.95, knifeZ);
  float pressDown = smoothstep(0.55, 0.96, digFrac);
  float scrapeCanvas = nearCanvas * pressDown;

  // Pure stroke-aligned forward shear (zero unprovoked lateralPush -> zero bell shape or interior streaks!)
  float cutContact = max(hitTall, scrapeCanvas * smoothstep(0.015, 0.12, srcP.a));
  float forwardDrag = clamp(max(u_safeDist, 0.65) * (0.48 + 0.34 * digFrac) * mix(1.42, 0.68, visc), 0.0, 3.6) * bladeMove;
  vec2 pullVec = sDir * forwardDrag;
  vec2 uvBack = clamp(v_uv - pullVec * u_texel, u_uvClamp.xy, u_uvClamp.zw);
  if (!inSelWorld(u_simOrigin + uvBack * 1024.0)) uvBack = v_uv;

  vec4 pBack = texture(u_paint, uvBack);
  float hBack = (u_stackHeight == 1) ? texture(u_state, uvBack).r : 0.0;

  // Surface Relief, Directional Knife Drag Wisps & Organic Peak Catching
  // Palette knives distribute OPAQUE paint; as carried film thins out (or along outer blade edges),
  // paint catches raised canvas peaks & crisp directional drag fibers with zero translucent wash!
  float fineGrain = sampleNoiseLut(wp * 0.55, 0);
  float broadGrain = sampleNoiseLut(wp * 0.085, 1);

  // Longitudinal drag wisps aligned strictly along stroke direction (sDir / sPerp)
  // Active only in dry-knife breakup tails & organic perimeter feathering (zero interior streaks when loaded!)
  vec2 dragCoord = vec2(dot(wp, sDir) * 0.045, dot(wp, sPerp) * 0.72);
  float dragFibers = sampleNoiseLut(dragCoord, 2);

  // Determine whether canvas surface texture is covered by an existing paint layer
  // On bare canvas -> break on canvas surface texture. On existing paint -> break on layer heightmap!
  float layerCover = clamp(max(smoothstep(0.10, 0.58, srcP.a), smoothstep(0.03, 0.28, curH)), 0.0, 1.0);
  float sHeight = 0.5;
  float sCavity = 0.0;
  if (u_hasSurface == 1 && layerCover < 0.999) {
    vec4 surf = sampleSurfaceMapBiome(u_surfaceMap, wp, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix);
    sHeight = surf.r;
    sCavity = surf.a;
  }

  float rawPaperH = (u_hasSurface == 1)
    ? clamp(sHeight * 0.80 + (1.0 - sCavity) * 0.20, 0.0, 1.0)
    : clamp(0.28 + 0.44 * fineGrain + 0.28 * broadGrain, 0.0, 1.0);
  float filmLevel = clamp(bladeMass * (0.82 + 0.18 * max(u_pressure, digFrac)), 0.0, 1.0);
  float dryProg = clamp((0.72 - filmLevel) / 0.70, 0.0, 1.0);

  float knifeResist = (u_hasSurface == 1) ? clamp(0.32 + 0.68 * u_surfResist, 0.0, 1.0) : 1.0;
  float knifeShieldBias = smoothstep(0.0, 0.12, u_heightShield);
  float knifeSealFloor = mix(0.28, 0.06, u_heightShield);
  float knifeSealTop = mix(4.2, 0.72, u_heightShield) * (0.82 + 0.26 * u_surfRelief);
  float knifeHShield = 1.0 - smoothstep(knifeSealFloor, knifeSealTop, curH) * knifeShieldBias;
  float effCushion = (1.0 - knifeHShield) * (1.0 - scrapeCanvas);

  float paperToothActive = (u_hasSurface == 1)
    ? clamp(mix(0.42 + 0.58 * knifeResist * max(0.55, u_surfToothWeight), 1.0, dryProg) * (1.0 - effCushion * 0.55), 0.30, 1.0)
    : clamp(1.0 - effCushion * 0.55, 0.35, 1.0);
  float toothActive = mix(paperToothActive, 1.0, layerCover);

  // Sample existing paint layer heightmap via 4 opposite-pair bridge checks:
  // Only true interior impasto furrows (where ridges rise ABOVE curH on both opposite sides) skip paint;
  // sloped outer edges next to bare canvas have zero bridge pocket -> ZERO deadzone moat!
  float paintLayerRelief = clamp(0.76 + 0.16 * dragFibers + 0.08 * broadGrain, 0.0, 1.0);
  if (layerCover > 0.005 && u_stackHeight == 1) {
    float maxPocketDepth = 0.0;
    float localSpan = 0.0;
    vec2 hAxes[4] = vec2[4](
      vec2(4.0, 0.0), vec2(0.0, 4.0),
      vec2(7.5, 7.5), vec2(-7.5, 7.5)
    );
    for (int hi = 0; hi < 4; hi++) {
      vec2 off = hAxes[hi] * u_texel;
      vec2 uvPos = clamp(v_uv + off, u_uvClamp.xy, u_uvClamp.zw);
      vec2 uvNeg = clamp(v_uv - off, u_uvClamp.xy, u_uvClamp.zw);
      float hPos = inSelWorld(u_simOrigin + uvPos * 1024.0) ? max(0.0, texture(u_state, uvPos).r) : curH;
      float hNeg = inSelWorld(u_simOrigin + uvNeg * 1024.0) ? max(0.0, texture(u_state, uvNeg).r) : curH;
      float bridgeSupport = min(hPos, hNeg);
      maxPocketDepth = max(maxPocketDepth, max(0.0, bridgeSupport - curH));
      float pairMax = max(curH, max(hPos, hNeg));
      float pairMin = min(curH, min(hPos, hNeg));
      localSpan = max(localSpan, pairMax - pairMin);
    }
    float ridgeContrast = smoothstep(0.04, 0.24, localSpan);
    float furrowMask = smoothstep(0.04, max(0.28, localSpan * 0.65), maxPocketDepth);
    float impPeak = 1.0 - furrowMask;
    float flatLayerRelief = clamp(0.76 + 0.16 * dragFibers + 0.08 * broadGrain, 0.0, 1.0);
    paintLayerRelief = clamp(mix(flatLayerRelief, clamp(impPeak * 0.88 + dragFibers * 0.12, 0.0, 1.0), ridgeContrast), 0.0, 1.0);
  }

  // Taper drag wisps gently in along outer knife edge and dry breakup tail
  float edgeBand = 1.0 - smoothstep(0.36, 0.76, maxTipA);
  float dragMix = clamp(max(smoothstep(0.18, 0.72, dryProg) * 0.34, edgeBand * 0.36), 0.0, 0.42);
  float basePaperRelief = (u_hasSurface == 1)
    ? clamp(rawPaperH * 0.68 + fineGrain * 0.20 + broadGrain * 0.12, 0.0, 1.0)
    : rawPaperH;
  float paperKnifeRelief = clamp(mix(basePaperRelief, dragFibers * 0.65 + fineGrain * 0.35, dragMix), 0.0, 1.0);
  float knifeRelief = mix(paperKnifeRelief, paintLayerRelief, layerCover);
  knifeRelief = clamp(knifeRelief - smoothstep(0.76, 1.0, absPerp) * 0.15 * (1.0 - bladeMass * 0.60), 0.0, 1.0);

  // Break soft feathered tip alpha organically into crisp peaks/wisps instead of a fuzzy rectangle halo
  float edgePerturb = (knifeRelief - 0.46) * (0.34 + 0.24 * edgeBand);
  float bladeMask = smoothstep(0.22, 0.34, maxTipA + edgePerturb * edgeBand);
  bladeCov = max(smoothstep(0.46, 0.74, maxTipA), bladeMask * smoothstep(0.10, 0.22, maxTipA));

  // Threshold before masking -> ridges always coat crisply & opaquely; skipped valleys drop cleanly to 0
  float dryEff = pow(dryProg, 0.85) * mix(0.68, 1.0, toothActive);
  float toothThresh = mix(-0.10, 0.93, dryEff);
  float toothEdge = mix(0.08, 0.042, smoothstep(0.15, 0.75, dryProg));
  float contactMask = smoothstep(toothThresh - toothEdge, toothThresh + toothEdge, knifeRelief);

  float paperValleyPack = clamp(0.24 + 0.76 * smoothstep(0.86, 0.22, rawPaperH), 0.24, 1.0);
  float valleyPack = mix(paperValleyPack, 0.88, layerCover);

  // Shear existing paint cleanly along stroke direction where blade actually cuts/scrapes
  float shearStepScale = (u_prevDistTotal <= 0.001) ? 1.0 : clamp(u_safeDist / max(1.8, u_radius * 0.22), 0.18, 0.78);
  float localShearW = clamp(bladeCov * cutContact * (0.28 + 0.40 * digFrac) * (0.72 + 0.28 * u_pickupRatio) * shearStepScale * selA, 0.0, 0.72);

  vec4 smeared = mixPremulPaint(srcP, pBack, localShearW, u_physicalMix);
  float thickCoverageLock = smoothstep(0.10, 0.95, max(curH, srcP.a));
  float paperValleyHold = (u_hasSurface == 1) ? mix(0.94, mix(0.32, 0.94, valleyPack), scrapeCanvas * knifeResist) : 0.92;
  float valleyHold = mix(paperValleyHold, 0.94, layerCover);
  float minWallA = srcP.a * mix(0.96, valleyHold, digFrac * cutContact);
  if (srcP.a > 0.01 && smeared.a < minWallA && thickCoverageLock > 0.01) {
    float holdA = mix(smeared.a, minWallA, thickCoverageLock * bladeCov);
    vec3 blendCol = smeared.a > 0.002 ? clamp(smeared.rgb / smeared.a, 0.0, 1.0) : clamp(srcP.rgb / srcP.a, 0.0, 1.0);
    smeared = vec4(blendCol * holdA, holdA);
  }

  // Spread carried paint across canvas peaks matching film-thickness break-up & carried translucency
  float knifeDry = 1.0 - smoothstep(0.04, 0.28, bladeMass);
  float depActive = (bladeMass > 0.005 && bladeAlpha > 0.002) ? (smoothstep(0.005, 0.009, bladeMass) * bladeMove * engageW) : 0.0;
  float depAlpha = 0.0;
  if (depActive > 0.002 && contactMask > 0.002 && bladeCov > 0.002 && bladeAlpha > 0.002) {
    float targetCoatA = clamp(
      contactMask * bladeCov * u_paintSupply * u_strokeOpacity * depActive * bladeAlpha * selA,
      0.0,
      1.0
    );
    float settleRate = !isSameWake
      ? 1.0
      : clamp(u_safeDist / max(1.0, u_radius * 0.10), 0.72, 1.0);
    depAlpha = targetCoatA;
    if (targetCoatA > 0.002) {
      if (smeared.a <= 0.004) {
        smeared = vec4(bladeCol * targetCoatA, targetCoatA);
      } else {
        float desiredA = max(smeared.a, targetCoatA);
        float outA = clamp(mix(smeared.a, desiredA, settleRate), 0.0, 1.0);
        float alphaRatio = clamp(targetCoatA / max(0.001, outA), 0.0, 1.0);
        float stepColorRate = !isSameWake
          ? 0.90
          : clamp(settleRate * mix(0.32, 0.85, alphaRatio), 0.22, 0.85);
        float blendT = clamp(alphaRatio * stepColorRate, 0.0, 0.96);
        vec3 rawSCol = clamp(smeared.rgb / smeared.a, 0.0, 1.0);
        vec3 sCol = mix(bladeCol, rawSCol, smoothstep(0.016, 0.055, smeared.a));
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

  // Mass-conserving Heightfield Slice & Even Blade Film (no artificial left/right streaks inside blade)
  bool wasBlank = (srcP.a <= 0.02 && curH <= 0.002) || (srcS.b >= 0.0 && srcS.a < -0.5);
  float clampedCurH = (curH > knifeZ) ? mix(curH, knifeZ, bladeCov) : curH;
  float clampedBackH = (curH > knifeZ) ? min(hBack, knifeZ) : curH;
  float shearedH = mix(clampedCurH, clampedBackH, clamp(localShearW * 0.70, 0.0, 0.80));
  float alphaThickness = clamp(0.18 + 0.82 * bladeAlpha, 0.0, 1.0);
  float knifeHeightVisc = clamp(0.28 + 1.03 * pow(visc, 1.02), 0.28, 1.32);
  float carriedSpreadH = bladeMass * contactMask * bladeCov * u_impasto * (0.50 * (1.0 - digFrac * 0.42) + min(0.35, bladeZCarry * 0.09)) * depActive * alphaThickness * knifeHeightVisc * selA;
  float fillRoom = max(0.0, knifeZ - shearedH);
  float carriedFilmH = clamp(carriedSpreadH * 0.78, 0.0, 1.25);
  float addedH = max(min(fillRoom, carriedSpreadH), carriedFilmH);
  float targetKnifeH = clamp(shearedH + addedH, 0.0, ${MAX_HEIGHT.toFixed(1)});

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

  float maxPlanarH = max(knifeZ, carriedFilmH);
  nextH = mix(nextH, min(nextH, maxPlanarH), bladeCov);
  if (digFrac >= 0.995 && bladeMass <= 0.02) {
    float valleyResidualH = (u_hasSurface == 1) ? (0.08 * valleyPack * clamp(smeared.a, 0.0, 1.0)) : 0.0;
    nextH = mix(nextH, valleyResidualH, bladeCov);
  }
  if (u_stackHeight == 0 || smeared.a <= 0.002) nextH = 0.0;

  bool didModify = (cutContact > 0.01) || (depAlpha > 0.002) || (curH > knifeZ);
  float nextTagB = didModify ? u_prevDistTotal : srcS.b;
  float nextTagA = wasBlank
    ? (depAlpha > 0.002 ? -1.0 : srcS.a)
    : (didModify ? max(srcS.b < -50000.0 ? curH : max(0.0, srcS.a), curH) : srcS.a);
  float knifeWet = bladeCov * contactMask * clamp(bladeMass * (1.0 - knifeDry * 0.75) + hitTall * 0.35, 0.0, 1.0) * smoothstep(0.01, 0.25, u_impasto);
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

float selMaskAlpha(vec2 wp) {
  if (u_hasSelMask == 0) return 1.0;
  vec2 mUv = (wp - u_selMaskRect.xy) / u_selMaskRect.zw;
  if (mUv.x < 0.0 || mUv.x > 1.0 || mUv.y < 0.0 || mUv.y > 1.0) return 0.0;
  return texture(u_selMask, mUv).a;
}

bool inSelWorld(vec2 wp) {
  return selMaskAlpha(wp) >= 0.004;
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

  float avgNbrH = (tl + tc + tr + ml + mr + bl + bc + br) * 0.125;
  if (h <= 0.004 && avgNbrH <= 0.004) {
    outLit = p;
    return;
  }

  float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
  float gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);

  float alphaRelief = smoothstep(0.06, 0.55, p.a);
  vec2 nxy = vec2(-gx, -gy) * (u_bumpScale * mix(0.32, 1.0, alphaRelief));
  float maxLocalH = max(h, avgNbrH);
  float surfVis = 0.0;
  if (u_hasSurface == 1 && u_surfRelief > 0.01) {
    vec4 sSample = sampleSurfaceMapBiome(u_surfaceMap, wp, u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix);
    vec2 surfSlope = (sSample.gb - 0.5) * 2.0;
    float shieldBias = smoothstep(0.0, 0.12, u_heightShield);
    float sealFloor = mix(0.28, 0.06, u_heightShield);
    float sealTop = mix(4.2, 0.72, u_heightShield) * (0.82 + 0.26 * u_surfRelief);
    float shieldFade = 1.0 - smoothstep(sealFloor, sealTop, h) * shieldBias;
    float bumpGate = smoothstep(0.002, 0.05, u_bumpScale);
    float paintVisGate = smoothstep(0.08, 0.55, p.a) * smoothstep(0.01, 0.28, maxLocalH);
    surfVis = clamp(u_surfRelief * shieldFade * bumpGate * paintVisGate, 0.0, 1.0);
    nxy += -surfSlope * (surfVis * 0.20);
  }
  float nMag = length(nxy);
  if (nMag > 0.001) {
    nxy *= (nMag / (1.0 + nMag * 0.32)) / nMag;
  }
  float invLen = inversesqrt(dot(nxy, nxy) + 1.0);
  vec3 n = vec3(nxy * invLen, invLen);

  float minAxisH = max(min(ml, mr), min(tc, bc));
  float interiorCavity = smoothstep(0.0, 0.45, minAxisH);
  float reliefExist = smoothstep(0.35, 1.8, maxLocalH);
  float cavityOcc = clamp((avgNbrH - h) * 0.018, 0.0, 0.08) * reliefExist * interiorCavity * alphaRelief;

  // Gate specular & rim white glow strictly by actual paint opacity, height, and true wetness
  // so dry/scumbled strokes, matte media, and empty-brush pressure crushes NEVER emit white gloss!
  float thinGate = smoothstep(0.20, 0.72, p.a) * smoothstep(0.24, 1.45, h);
  float wetSpec = smoothstep(0.28, 0.72, wet);

  float dryMatte = 1.0 - wetSpec;
  float nzBiasW = mix(0.0, 0.12, max(wetSpec * smoothstep(0.3, 1.5, maxLocalH), smoothstep(0.8, 2.8, h)));
  float dDot = n.x * -0.54 + n.y * -0.68 + (n.z - 1.0) * nzBiasW;
  float dryFloorLift = mix(0.88, 0.95, dryMatte * (1.0 - smoothstep(0.6, 2.6, maxLocalH)));
  float baseShadowFloor = mix(dryFloorLift, 0.74, smoothstep(0.4, 3.8, maxLocalH) * mix(0.45, 1.0, wetSpec));
  float shadowFloor = mix(mix(0.97, 0.88, surfVis), baseShadowFloor, alphaRelief);
  float dryDiffScale = mix(1.0, mix(0.42, 0.82, smoothstep(0.4, 2.6, maxLocalH)), dryMatte);
  float effDiff = u_diffIntensity * mix(0.26, 1.0, alphaRelief) * dryDiffScale + u_diffIntensity * 0.14 * surfVis;
  float effCavity = cavityOcc * mix(0.35, 1.0, wetSpec);
  float maxCol = max(col.r, max(col.g, col.b));
  float brightClipBalance = mix(1.0, 0.68, smoothstep(0.65, 0.98, maxCol));
  float slopeTerm = dDot < 0.0 ? (dDot * effDiff * brightClipBalance) : (dDot * effDiff);
  float shade = clamp(1.0 + slopeTerm - effCavity, shadowFloor, 1.50);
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
    this._inMoveBatch = false;
    this._moveBatchDepth = 0;
    this._batchStepCount = 0;
    this._batchBounds = null;
    this._batchSingleWork = null;
    this._batchWork = null;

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

    // Async PBO commit & reservoir readback rings (zero blocking gl.readPixels on pen-up)
    const gl = this.gl;
    this._pboSupported = !!(
      gl &&
      typeof WebGL2RenderingContext !== 'undefined' &&
      gl instanceof WebGL2RenderingContext &&
      typeof gl.fenceSync === 'function' &&
      typeof gl.getBufferSubData === 'function'
    );
    this._tilePboRing = [];
    this._pendingTileQueue = [];
    this._inFlightTilePBOs = [];
    this._commitBatchTilesMap = null;
    this._commitBatchTileList = [];
    this._commitRafId = null;
    this._commitEngineRef = null;
    this._onAllCommitsDone = [];
    this._litImgDataMap = new Map();

    this._resPboRing = [];
    this._resInFlight = [];
    this._latestResSummary = null;
    this._resOnReady = [];
    this._resPollRafId = null;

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
        prop: 'progSeedPaint',
        locsProp: 'seedPaintLocs',
        vs: QUAD_UNIT_VS,
        fs: SEED_PAINT_FS,
        label: 'Oil:seedPaint',
        tier: 'core',
        uniforms: ['u_origLit', 'u_texel']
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
          'u_physicalMix', 'u_stackHeight', 'u_hasSelMask', 'u_selMaskRect', 'u_tubeColor', 'u_prevTubeColor', 'u_to', 'u_radius', 'u_safeDist', 'u_prevDistTotal', 'u_stepJitter',
          'u_canvasBg', 'u_hasBelow', 'u_spatulaHold'
        ]
      },
      {
        prop: 'progCopyMrt',
        locsProp: 'copyMrtLocs',
        vs: QUAD_UNIT_VS,
        fs: COPY_MRT_FS,
        label: 'Oil:copyMrt',
        tier: 'core',
        uniforms: ['u_paint', 'u_state']
      },
      {
        prop: 'progDeposit',
        locsProp: 'depositLocs',
        vs: QUAD_UNIT_VS,
        fs: OIL_DEPOSIT_FS,
        label: 'Oil:deposit',
        tier: 'core',
        uniforms: [
          'u_paint', 'u_state', 'u_tip', 'u_clumpTex', 'u_reservoir', 'u_surfaceMap', 'u_selMask', 'u_noiseLut',
          'u_simOrigin', 'u_texel', 'u_uvClamp', 'u_tipUvBounds', 'u_from', 'u_to', 'u_dir', 'u_prevDir',
          'u_safeDist', 'u_prevDistTotal', 'u_radius', 'u_coarseReachR', 'u_rotCos', 'u_rotSin',
          'u_mode', 'u_clumpCount', 'u_clumpSizeScale', 'u_impasto', 'u_viscosity', 'u_pickupRatio', 'u_pressure',
          'u_pressureCrush', 'u_furrowDepth', 'u_hairContrast', 'u_strokeOpacity', 'u_paintSupply',
          'u_tipHardness', 'u_surfToothWeight', 'u_heightShield', 'u_stackHeight', 'u_alphaLock', 'u_physicalMix',
          'u_hasSurface', 'u_surfaceInvScale', 'u_surfaceBiomeMix', 'u_surfaceAllowRotate',
          'u_surfaceScaleSpread', 'u_surfacePatchMix', 'u_surfaceSeed', 'u_surfaceDebrisOffMask',
          'u_surfSlip', 'u_surfResist', 'u_surfChannel', 'u_surfRelief',
          'u_hasSelMask', 'u_selMaskRect', 'u_nSteps', 'u_canvasBg', 'u_hasBelow'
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
        prop: 'progSpongePickup',
        locsProp: 'spongePickupLocs',
        vs: QUAD_UNIT_VS,
        fs: SPONGE_PICKUP_FS,
        label: 'Sponge:pickup',
        tier: 'core',
        uniforms: [
          'u_reservoirPrev', 'u_clumpTex', 'u_paint', 'u_state', 'u_selMask',
          'u_workOrigin', 'u_workSize', 'u_uvClamp', 'u_clumpCount',
          'u_pickupRatio', 'u_viscosity', 'u_pressure', 'u_pressureCrush', 'u_loadSpan', 'u_depleteEnabled',
          'u_physicalMix', 'u_stackHeight', 'u_hasSelMask', 'u_selMaskRect',
          'u_radius', 'u_safeDist', 'u_prevDistTotal'
        ]
      },
      {
        prop: 'progSpongeDeposit',
        locsProp: 'spongeDepositLocs',
        vs: QUAD_UNIT_VS,
        fs: SPONGE_DEPOSIT_FS,
        label: 'Sponge:deposit',
        tier: 'core',
        uniforms: [
          'u_paint', 'u_state', 'u_tip', 'u_clumpTex', 'u_reservoir', 'u_surfaceMap', 'u_selMask',
          'u_simOrigin', 'u_texel', 'u_uvClamp', 'u_from', 'u_to', 'u_dir', 'u_prevDir',
          'u_safeDist', 'u_prevDistTotal', 'u_radius', 'u_coarseReachR', 'u_rotCos', 'u_rotSin',
          'u_clumpCount', 'u_poreDensity', 'u_wallBalance', 'u_impasto', 'u_viscosity', 'u_pickupRatio',
          'u_pressure', 'u_pressureCrush', 'u_poreDepth', 'u_poreContrast',
          'u_strokeOpacity', 'u_paintSupply', 'u_surfToothWeight', 'u_heightShield',
          'u_stackHeight', 'u_alphaLock', 'u_physicalMix',
          'u_hasSurface', 'u_surfaceInvScale', 'u_surfaceBiomeMix', 'u_surfaceAllowRotate',
          'u_surfaceScaleSpread', 'u_surfacePatchMix', 'u_surfaceSeed', 'u_surfaceDebrisOffMask',
          'u_surfSlip', 'u_surfResist', 'u_surfChannel', 'u_surfRelief',
          'u_hasSelMask', 'u_selMaskRect', 'u_nSteps'
        ]
      },
      {
        prop: 'progPackState',
        locsProp: 'packLocs',
        vs: QUAD_UNIT_VS,
        fs: PACK_STATE_FS,
        label: 'Oil:packState',
        tier: 'core',
        uniforms: ['u_state']
      },
      {
        prop: 'progUnpackState',
        locsProp: 'unpackLocs',
        vs: QUAD_UNIT_VS,
        fs: UNPACK_STATE_FS,
        label: 'Oil:unpackState',
        tier: 'core',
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

    // 256x256 seamless RGBA8 3-channel value-noise LUT (replaces 12x sin() hashes in OIL_DEPOSIT_FS)
    const LUT_RES = 256;
    const lutData = new Uint8Array(LUT_RES * LUT_RES * 4);
    const hashByte = (x, y, seed) => {
      let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041)) | 0;
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      return ((h ^ (h >>> 16)) >>> 24) & 255;
    };
    for (let y = 0; y < LUT_RES; y++) {
      for (let x = 0; x < LUT_RES; x++) {
        const p = (y * LUT_RES + x) * 4;
        lutData[p] = hashByte(x, y, 1);
        lutData[p + 1] = hashByte(x, y, 2);
        lutData[p + 2] = hashByte(x, y, 3);
        lutData[p + 3] = 255;
      }
    }
    this.noiseLutTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.noiseLutTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, LUT_RES, LUT_RES, 0, gl.RGBA, gl.UNSIGNED_BYTE, lutData);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);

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

  _ensureResPboRing() {
    const gl = this.gl;
    if (!this._pboSupported || !gl || gl.isContextLost() || this._resPboRing.length > 0) return;
    const byteLen = MAX_CLUMPS * 4;
    for (let i = 0; i < 2; i++) {
      const pbo = gl.createBuffer();
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, byteLen, gl.STREAM_READ);
      this._resPboRing.push({ pbo, inUse: false, _needsRecreate: false });
    }
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  }

  _parseResBuffer(count) {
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

  _drainReservoirPbo() {
    const gl = this.gl;
    if (!gl || gl.isContextLost() || this._resInFlight.length === 0) return false;
    let updated = false;
    let bound = false;
    while (this._resInFlight.length > 0) {
      const head = this._resInFlight[0];
      const status = gl.clientWaitSync(head.sync, 0, 0);
      if (status === gl.TIMEOUT_EXPIRED) break;
      this._resInFlight.shift();
      gl.deleteSync(head.sync);
      if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
        const byteLen = head.count * 4;
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, head.slot.pbo);
        bound = true;
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this._resReadBuf, 0, byteLen);
        this._latestResSummary = this._parseResBuffer(head.count);
        updated = true;
      } else {
        head.slot._needsRecreate = true;
      }
      head.slot.inUse = false;
    }
    if (bound) {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }
    if (updated && this._resOnReady.length > 0) {
      const cbs = this._resOnReady.splice(0, this._resOnReady.length);
      for (let i = 0; i < cbs.length; i++) {
        try { cbs[i](this._latestResSummary); } catch (_) {}
      }
    }
    return updated;
  }

  _scheduleResPoll() {
    if (this._resPollRafId !== null || this._resInFlight.length === 0) return;
    this._resPollRafId = requestAnimationFrame(() => {
      this._resPollRafId = null;
      this._drainReservoirPbo();
      if (this._resInFlight.length > 0) {
        this._scheduleResPoll();
      }
    });
  }

  _discardReservoirReads() {
    if (this._resPollRafId !== null) {
      cancelAnimationFrame(this._resPollRafId);
      this._resPollRafId = null;
    }
    const gl = this.gl;
    if (gl && !gl.isContextLost()) {
      for (let i = 0; i < this._resInFlight.length; i++) {
        try { gl.deleteSync(this._resInFlight[i].sync); } catch (_) {}
      }
    }
    for (let i = 0; i < this._resPboRing.length; i++) {
      if (this._resPboRing[i].inUse) {
        this._resPboRing[i]._needsRecreate = true;
      }
      this._resPboRing[i].inUse = false;
    }
    this._resInFlight.length = 0;
    this._resOnReady.length = 0;
  }

  readReservoirSummary(clumpCount = 22, force = false, onAsyncSummary = null) {
    const gl = this.gl;
    if (!this.ready || !this.hasReservoir || !this.resReadTex || !gl || gl.isContextLost()) return null;

    const drained = this._drainReservoirPbo();
    const now = performance.now();
    if (!force && (now - this._lastResSyncTime) < 90) {
      return drained ? this._latestResSummary : null;
    }
    this._lastResSyncTime = now;

    const count = Math.max(1, Math.min(MAX_CLUMPS, clumpCount | 0));
    if (this._pboSupported) {
      this._ensureResPboRing();
      let slot = null;
      for (let i = 0; i < this._resPboRing.length; i++) {
        if (!this._resPboRing[i].inUse) {
          slot = this._resPboRing[i];
          break;
        }
      }
      if (!slot) {
        if (typeof onAsyncSummary === 'function' && this._resInFlight.length > 0) {
          this._resOnReady.push(onAsyncSummary);
          this._scheduleResPoll();
        }
        return drained ? this._latestResSummary : null;
      }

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

      slot.inUse = true;
      if (slot._needsRecreate || !slot.pbo) {
        if (slot.pbo) gl.deleteBuffer(slot.pbo);
        slot.pbo = gl.createBuffer();
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
        gl.bufferData(gl.PIXEL_PACK_BUFFER, MAX_CLUMPS * 4, gl.STREAM_READ);
        slot._needsRecreate = false;
      } else {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
      }
      gl.readPixels(0, 0, count, 1, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      this._resInFlight.push({ slot, sync, count });

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      if (typeof onAsyncSummary === 'function') {
        this._resOnReady.push(onAsyncSummary);
        this._scheduleResPoll();
      } else if (force) {
        this._scheduleResPoll();
      }
      return drained ? this._latestResSummary : null;
    }

    // Fallback when WebGL2 PBO/fenceSync unavailable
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

    this._latestResSummary = this._parseResBuffer(count);
    return this._latestResSummary;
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
    gl.clearColor(0.45, 0.28, 0.18, 0.85);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateA.fbo);
    gl.clearColor(0.8, 0.55, -100000.0, 0.5);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrigLit.fbo);
    gl.clearColor(0.45, 0.28, 0.18, 0.85);
    gl.clear(gl.COLOR_BUFFER_BIT);

    this.clumpUploadBuf.fill(0);
    this.clumpUploadBuf[0] = 1.0;
    this.clumpUploadBuf[1] = 1.0;
    this.clumpUploadBuf[2] = 2.0;
    this.clumpUploadBuf[3] = 2.0;
    const row1 = MAX_CLUMPS * 4;
    this.clumpUploadBuf[row1] = 8.0;
    this.clumpUploadBuf[row1 + 1] = 1.0;
    this.clumpUploadBuf[row1 + 2] = 1.0;
    this.clumpUploadBuf[row1 + 3] = 0.25;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MAX_CLUMPS, 2, gl.RGBA, gl.FLOAT, this.clumpUploadBuf);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  }

  _uploadPrewarmSpongeZones(gl) {
    this.clumpUploadBuf.fill(0);
    const gridN = 6;
    for (let gy = 0; gy < gridN; gy++) {
      const ly = ((gy + 0.5) / gridN - 0.5) * 1.68;
      for (let gx = 0; gx < gridN; gx++) {
        const lx = ((gx + 0.5) / gridN - 0.5) * 1.68;
        const idx = gy * gridN + gx;
        const r0 = idx * 4;
        this.clumpUploadBuf[r0] = lx;
        this.clumpUploadBuf[r0 + 1] = ly;
        this.clumpUploadBuf[r0 + 2] = 2.0;
        this.clumpUploadBuf[r0 + 3] = 2.0;
        const r1 = (MAX_CLUMPS + idx) * 4;
        this.clumpUploadBuf[r1] = 1.0;
        this.clumpUploadBuf[r1 + 1] = 2.0;
        this.clumpUploadBuf[r1 + 2] = Math.min(1.0, Math.hypot(lx, ly));
        this.clumpUploadBuf[r1 + 3] = 1.0;
      }
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MAX_CLUMPS, 2, gl.RGBA, gl.FLOAT, this.clumpUploadBuf);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  }

  _runPrewarmStep(gl, stepIdx) {
    const texel = 1.0 / WORK_SIZE;
    const minUv = 0.5 * texel;
    const maxUv = 1.0 - minUv;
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
      gl.uniform4f(this.pickupLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.uniform1i(this.pickupLocs.u_physicalMix, 1);
      gl.uniform1i(this.pickupLocs.u_stackHeight, 1);
      gl.uniform2f(this.pickupLocs.u_workOrigin, 0, 0);
      gl.uniform2f(this.pickupLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.pickupLocs.u_uvClamp, minUv, minUv, maxUv, maxUv);
      gl.uniform3f(this.pickupLocs.u_tubeColor, 0.8, 0.25, 0.12);
      gl.uniform3f(this.pickupLocs.u_prevTubeColor, 0.8, 0.25, 0.12);
      gl.uniform2f(this.pickupLocs.u_to, 2.0, 2.0);
      gl.uniform1f(this.pickupLocs.u_radius, 10.0);
      gl.uniform1f(this.pickupLocs.u_safeDist, 1.0);
      gl.uniform1f(this.pickupLocs.u_prevDistTotal, 0.0);
      gl.uniform1f(this.pickupLocs.u_pickupRatio, 0.55);
      gl.uniform1f(this.pickupLocs.u_viscosity, 0.70);
      gl.uniform1f(this.pickupLocs.u_pressure, 0.85);
      gl.uniform1f(this.pickupLocs.u_pressureCrush, 0.5);
      gl.uniform1f(this.pickupLocs.u_impasto, 0.75);
      gl.uniform1f(this.pickupLocs.u_depleteStep, 0.01);
      gl.uniform1i(this.pickupLocs.u_depleteEnabled, 1);
      gl.uniform1f(this.pickupLocs.u_stepJitter, 0.5);
      gl.uniform3f(this.pickupLocs.u_canvasBg, 1.0, 1.0, 1.0);
      gl.uniform1i(this.pickupLocs.u_hasBelow, 0);
      gl.uniform1f(this.pickupLocs.u_spatulaHold, 0.0);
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
      gl.uniform1i(this.depositLocs.u_hasSurface, 0);
      gl.uniform1f(this.depositLocs.u_surfaceInvScale, 1.0 / 320.0);
      gl.uniform1f(this.depositLocs.u_surfaceBiomeMix, 0.88);
      gl.uniform1f(this.depositLocs.u_surfaceAllowRotate, 1.0);
      gl.uniform1f(this.depositLocs.u_surfaceScaleSpread, 1.0);
      gl.uniform1f(this.depositLocs.u_surfacePatchMix, 0.0);
      gl.uniform1f(this.depositLocs.u_surfaceSeed, 1337.0);
      gl.uniform1f(this.depositLocs.u_surfaceDebrisOffMask, 0.0);
      gl.uniform1f(this.depositLocs.u_surfSlip, 0.5);
      gl.uniform1f(this.depositLocs.u_surfResist, 0.0);
      gl.uniform1f(this.depositLocs.u_surfChannel, 0.0);
      gl.uniform1f(this.depositLocs.u_surfRelief, 0.0);
      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.depositLocs.u_selMask, 6);
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, this.noiseLutTex);
      gl.uniform1i(this.depositLocs.u_noiseLut, 7);
      gl.uniform2f(this.depositLocs.u_simOrigin, 0, 0);
      gl.uniform2f(this.depositLocs.u_texel, texel, texel);
      gl.uniform4f(this.depositLocs.u_uvClamp, minUv, minUv, maxUv, maxUv);
      gl.uniform4f(this.depositLocs.u_tipUvBounds, 0.0, 0.0, 1.0, 1.0);
      gl.uniform2f(this.depositLocs.u_from, 1.0, 1.0);
      gl.uniform2f(this.depositLocs.u_to, 2.0, 2.0);
      gl.uniform2f(this.depositLocs.u_dir, 1.0, 0.0);
      gl.uniform2f(this.depositLocs.u_prevDir, 1.0, 0.0);
      gl.uniform1f(this.depositLocs.u_safeDist, 1.0);
      gl.uniform1f(this.depositLocs.u_prevDistTotal, 0.0);
      gl.uniform1f(this.depositLocs.u_radius, 10.0);
      gl.uniform1f(this.depositLocs.u_coarseReachR, 12.0);
      gl.uniform1f(this.depositLocs.u_rotCos, 1.0);
      gl.uniform1f(this.depositLocs.u_rotSin, 0.0);
      gl.uniform1i(this.depositLocs.u_mode, 0);
      gl.uniform1i(this.depositLocs.u_nSteps, 1);
      gl.uniform1i(this.depositLocs.u_clumpCount, 1);
      gl.uniform1f(this.depositLocs.u_clumpSizeScale, 1.0);
      gl.uniform1f(this.depositLocs.u_impasto, 0.75);
      gl.uniform1f(this.depositLocs.u_viscosity, 0.70);
      gl.uniform1f(this.depositLocs.u_pickupRatio, 0.55);
      gl.uniform1f(this.depositLocs.u_pressure, 0.85);
      gl.uniform1f(this.depositLocs.u_pressureCrush, 0.65);
      gl.uniform1f(this.depositLocs.u_furrowDepth, 0.42);
      gl.uniform1f(this.depositLocs.u_hairContrast, 0.48);
      gl.uniform1f(this.depositLocs.u_strokeOpacity, 1.0);
      gl.uniform1f(this.depositLocs.u_paintSupply, 1.0);
      gl.uniform1f(this.depositLocs.u_tipHardness, 0.75);
      gl.uniform1f(this.depositLocs.u_surfToothWeight, 0.72);
      gl.uniform1f(this.depositLocs.u_heightShield, 0.65);
      gl.uniform1i(this.depositLocs.u_stackHeight, 1);
      gl.uniform1i(this.depositLocs.u_alphaLock, 0);
      gl.uniform1i(this.depositLocs.u_physicalMix, 1);
      gl.uniform1i(this.depositLocs.u_hasSelMask, 0);
      gl.uniform4f(this.depositLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.uniform3f(this.depositLocs.u_canvasBg, 1.0, 1.0, 1.0);
      gl.uniform1i(this.depositLocs.u_hasBelow, 0);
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
      gl.uniform1i(this.lightLocs.u_hasSurface, 0);
      gl.uniform2f(this.lightLocs.u_simOrigin, 0, 0);
      gl.uniform1f(this.lightLocs.u_surfaceInvScale, 1.0 / 320.0);
      gl.uniform1f(this.lightLocs.u_surfaceBiomeMix, 0.88);
      gl.uniform1f(this.lightLocs.u_surfaceAllowRotate, 1.0);
      gl.uniform1f(this.lightLocs.u_surfaceScaleSpread, 1.0);
      gl.uniform1f(this.lightLocs.u_surfacePatchMix, 0.0);
      gl.uniform1f(this.lightLocs.u_surfaceSeed, 1337.0);
      gl.uniform1f(this.lightLocs.u_surfaceDebrisOffMask, 0.0);
      gl.uniform1f(this.lightLocs.u_surfRelief, 0.0);
      gl.uniform1f(this.lightLocs.u_heightShield, 0.65);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.lightLocs.u_selMask, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrigLit.tex);
      gl.uniform1i(this.lightLocs.u_origLit, 4);
      gl.uniform2f(this.lightLocs.u_texel, texel, texel);
      gl.uniform4f(this.lightLocs.u_uvClamp, minUv, minUv, maxUv, maxUv);
      gl.uniform1i(this.lightLocs.u_doShade, 1);
      gl.uniform1f(this.lightLocs.u_bumpScale, 0.4);
      gl.uniform1f(this.lightLocs.u_diffIntensity, 0.85);
      gl.uniform1f(this.lightLocs.u_rimMax, 24.0);
      gl.uniform1f(this.lightLocs.u_specScale, 0.85);
      gl.uniform1i(this.lightLocs.u_hasSelMask, 0);
      gl.uniform4f(this.lightLocs.u_selMaskRect, 0, 0, 1, 1);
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
    } else if (stepIdx === 5 && this.progSpongePickup) {
      this._uploadPrewarmSpongeZones(gl);
      gl.disable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, SPONGE_ZONES, 2);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.resB.fbo);
      gl.useProgram(this.progSpongePickup);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.resA.tex);
      gl.uniform1i(this.spongePickupLocs.u_reservoirPrev, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
      gl.uniform1i(this.spongePickupLocs.u_clumpTex, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.workPaintA.tex);
      gl.uniform1i(this.spongePickupLocs.u_paint, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.workStateA.tex);
      gl.uniform1i(this.spongePickupLocs.u_state, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.spongePickupLocs.u_selMask, 4);
      gl.uniform1i(this.spongePickupLocs.u_clumpCount, SPONGE_ZONES);
      gl.uniform1i(this.spongePickupLocs.u_hasSelMask, 0);
      gl.uniform4f(this.spongePickupLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.uniform1i(this.spongePickupLocs.u_physicalMix, 1);
      gl.uniform1i(this.spongePickupLocs.u_stackHeight, 1);
      gl.uniform2f(this.spongePickupLocs.u_workOrigin, 0, 0);
      gl.uniform2f(this.spongePickupLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.spongePickupLocs.u_uvClamp, minUv, minUv, maxUv, maxUv);
      gl.uniform1f(this.spongePickupLocs.u_pickupRatio, 0.75);
      gl.uniform1f(this.spongePickupLocs.u_viscosity, 0.65);
      gl.uniform1f(this.spongePickupLocs.u_pressure, 0.85);
      gl.uniform1f(this.spongePickupLocs.u_pressureCrush, 0.60);
      gl.uniform1f(this.spongePickupLocs.u_radius, 12.0);
      gl.uniform1f(this.spongePickupLocs.u_safeDist, 1.0);
      gl.uniform1f(this.spongePickupLocs.u_prevDistTotal, 0.0);
      gl.uniform1f(this.spongePickupLocs.u_loadSpan, 750.0);
      gl.uniform1i(this.spongePickupLocs.u_depleteEnabled, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 6 && this.progSpongeDeposit) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, 4, 4);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.mrtWorkB);
      gl.useProgram(this.progSpongeDeposit);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPaintA.tex);
      gl.uniform1i(this.spongeDepositLocs.u_paint, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workStateA.tex);
      gl.uniform1i(this.spongeDepositLocs.u_state, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.spongeDepositLocs.u_tip, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
      gl.uniform1i(this.spongeDepositLocs.u_clumpTex, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.resB.tex);
      gl.uniform1i(this.spongeDepositLocs.u_reservoir, 4);
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, getDummySurfaceArrayTex(gl));
      gl.uniform1i(this.spongeDepositLocs.u_surfaceMap, 5);
      gl.uniform1i(this.spongeDepositLocs.u_hasSurface, 0);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceInvScale, 1.0 / 320.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceBiomeMix, 0.88);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceAllowRotate, 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceScaleSpread, 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfacePatchMix, 0.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceSeed, 1337.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceDebrisOffMask, 0.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfSlip, 0.5);
      gl.uniform1f(this.spongeDepositLocs.u_surfResist, 0.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfChannel, 0.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfRelief, 0.0);
      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.spongeDepositLocs.u_selMask, 6);
      gl.uniform2f(this.spongeDepositLocs.u_simOrigin, 0, 0);
      gl.uniform2f(this.spongeDepositLocs.u_texel, texel, texel);
      gl.uniform4f(this.spongeDepositLocs.u_uvClamp, minUv, minUv, maxUv, maxUv);
      gl.uniform2f(this.spongeDepositLocs.u_from, 1.0, 1.0);
      gl.uniform2f(this.spongeDepositLocs.u_to, 2.0, 2.0);
      gl.uniform2f(this.spongeDepositLocs.u_dir, 1.0, 0.0);
      gl.uniform2f(this.spongeDepositLocs.u_prevDir, 1.0, 0.0);
      gl.uniform1f(this.spongeDepositLocs.u_safeDist, 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_prevDistTotal, 0.0);
      gl.uniform1f(this.spongeDepositLocs.u_radius, 12.0);
      gl.uniform1f(this.spongeDepositLocs.u_coarseReachR, 14.0);
      gl.uniform1f(this.spongeDepositLocs.u_rotCos, 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_rotSin, 0.0);
      gl.uniform1i(this.spongeDepositLocs.u_nSteps, 1);
      gl.uniform1i(this.spongeDepositLocs.u_clumpCount, SPONGE_ZONES);
      gl.uniform1f(this.spongeDepositLocs.u_poreDensity, 24.0);
      gl.uniform1f(this.spongeDepositLocs.u_wallBalance, 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_impasto, 0.25);
      gl.uniform1f(this.spongeDepositLocs.u_viscosity, 0.65);
      gl.uniform1f(this.spongeDepositLocs.u_pickupRatio, 0.75);
      gl.uniform1f(this.spongeDepositLocs.u_pressure, 0.85);
      gl.uniform1f(this.spongeDepositLocs.u_pressureCrush, 0.60);
      gl.uniform1f(this.spongeDepositLocs.u_poreDepth, 0.55);
      gl.uniform1f(this.spongeDepositLocs.u_poreContrast, 0.55);
      gl.uniform1f(this.spongeDepositLocs.u_strokeOpacity, 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_paintSupply, 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfToothWeight, 0.72);
      gl.uniform1f(this.spongeDepositLocs.u_heightShield, 0.65);
      gl.uniform1i(this.spongeDepositLocs.u_stackHeight, 1);
      gl.uniform1i(this.spongeDepositLocs.u_alphaLock, 0);
      gl.uniform1i(this.spongeDepositLocs.u_physicalMix, 1);
      gl.uniform1i(this.spongeDepositLocs.u_hasSelMask, 0);
      gl.uniform4f(this.spongeDepositLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 7 && this.progPackState) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, 4, 4);
      gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.packScratch.fbo);
      gl.useProgram(this.progPackState);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workStateB.tex);
      gl.uniform1i(this.packLocs.u_state, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 8 && this.progUnpackState) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, 4, 4);
      gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateB.fbo);
      gl.useProgram(this.progUnpackState);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.unpackUploadTex);
      gl.uniform1i(this.unpackLocs.u_packed, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 9 && this.progCopyMrt) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, 4, 4);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.mrtWorkB);
      gl.useProgram(this.progCopyMrt);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workPaintA.tex);
      gl.uniform1i(this.copyMrtLocs.u_paint, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workStateA.tex);
      gl.uniform1i(this.copyMrtLocs.u_state, 1);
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
    let pipeSteps = 5;
    if (this.progSpongePickup && this.progSpongeDeposit) {
      pipeSteps = (this.progPackState && this.progUnpackState) ? (this.progCopyMrt ? 10 : 9) : 7;
    }
    for (let s = 0; s < pipeSteps; s++) {
      this._runPrewarmStep(gl, s);
    }
    if (pipeSteps < 10 && this.progCopyMrt) {
      this._runPrewarmStep(gl, 9);
    }
    this.hasReservoir = false;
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

    const stepList = [0, 1, 2, 3, 4];
    if (this.progSpongePickup && this.progSpongeDeposit) {
      stepList.push(5, 6);
      if (this.progPackState && this.progUnpackState) stepList.push(7, 8);
    }
    if (this.progCopyMrt) stepList.push(9);
    for (let idx = 0; idx < stepList.length; idx++) {
      await yieldBrowserSlice(yieldMs, preferRaf);
      if (!this.ready || gl.isContextLost() || opts.shouldAbort?.()) return false;
      this._runPrewarmStep(gl, stepList[idx]);
      this._restoreDefaultGlState();
      opts.onPipelineProgress?.(idx + 1, stepList.length);
    }
    this.hasReservoir = false;
    this._pipelinesWarmed = true;
    return true;
  }

  _getEffectiveCanvasBgRgb01(engine) {
    let r = 1.0, g = 1.0, b = 1.0;
    const hex = engine?.canvasBg || '#ffffff';
    if (typeof hex === 'string' && hex.startsWith('#')) {
      if (hex.length === 4) {
        r = parseInt(hex[1] + hex[1], 16) / 255;
        g = parseInt(hex[2] + hex[2], 16) / 255;
        b = parseInt(hex[3] + hex[3], 16) / 255;
      } else if (hex.length >= 7) {
        r = parseInt(hex.slice(1, 3), 16) / 255;
        g = parseInt(hex.slice(3, 5), 16) / 255;
        b = parseInt(hex.slice(5, 7), 16) / 255;
      }
    }
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
      r = 1.0; g = 1.0; b = 1.0;
    }
    const surfMgr = engine?.surfaceManager;
    if (surfMgr && surfMgr.isActive && surfMgr.bgOpacity > 0.005) {
      const preset = typeof surfMgr.getActivePreset === 'function' ? surfMgr.getActivePreset() : SURFACE_PRESETS[surfMgr.type];
      if (preset && Array.isArray(preset.tint) && preset.tint.length >= 3) {
        const tr = preset.tint[0] / 255.0;
        const tg = preset.tint[1] / 255.0;
        const tb = preset.tint[2] / 255.0;
        const bgLum = r * 0.299 + g * 0.587 + b * 0.114;
        const tMix = Math.max(0.0, Math.min(1.0, (1.0 - bgLum) * 0.4 + 0.5));
        const mixCh = (base, tex) => {
          const mult = base * tex * 1.06;
          const lin = base * 0.15 + tex * 0.85;
          return Math.max(0.0, Math.min(1.0, mult * (1.0 - tMix) + lin * tMix));
        };
        const op = Math.max(0.0, Math.min(1.0, surfMgr.bgOpacity));
        r = r * (1.0 - op) + mixCh(r, tr) * op;
        g = g * (1.0 - op) + mixCh(g, tg) * op;
        b = b * (1.0 - op) + mixCh(b, tb) * op;
      }
    }
    return [r, g, b];
  }

  _hasVisiblePaintBelowLayer(engine, layer, workX, workY, boxW, boxH) {
    if (!engine || layer <= 0) return false;
    const refVisible = !engine.layerSettings?.[0] || engine.layerSettings[0].visible !== false;
    if (refVisible && engine.referenceImages && engine.referenceImages.length > 0) {
      for (let i = 0; i < engine.referenceImages.length; i++) {
        const ref = engine.referenceImages[i];
        if (!ref?.img?.width) continue;
        const halfDiag = Math.hypot(ref.img.width, ref.img.height) * (ref.scale || 1) * 0.5;
        if (ref.x + halfDiag >= workX && ref.x - halfDiag <= workX + boxW &&
            ref.y + halfDiag >= workY && ref.y - halfDiag <= workY + boxH) {
          return true;
        }
      }
    }
    const sCX = engine.isStatic ? 0 : Math.floor(workX / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor((workX + boxW - 1) / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor(workY / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor((workY + boxH - 1) / engine.chunkSize);
    for (let l = 1; l < layer; l++) {
      if (engine.layerSettings?.[l] && engine.layerSettings[l].visible === false) continue;
      for (let cx = sCX; cx <= eCX; cx++) {
        for (let cy = sCY; cy <= eCY; cy++) {
          const chunk = engine.isStatic ? engine._getChunk(0, 0) : engine.chunks.get(`${cx},${cy}`);
          if (chunk && (!chunk.isEmpty || !chunk.isEmpty[l])) {
            return true;
          }
        }
      }
    }
    return false;
  }

  _ensureBackedUp(engine, chunk, cx, cy, wasEmptyOverride = undefined, layerOverride = undefined, markDirty = true, rectPx = null) {
    const id = `${cx},${cy}`;
    const touched = this.touchedChunks.get(id);
    const layer = layerOverride !== undefined
      ? layerOverride
      : (this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer);
    const wasEmpty = wasEmptyOverride !== undefined
      ? wasEmptyOverride
      : (touched ? touched.wasEmpty : undefined);
    backupChunkRect(engine, chunk, id, rectPx, {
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
      // Seed pigment from pre-stroke canvas snapshot (stripping baked specular glints) & infer baseline thickness from alpha
      gl.bindFramebuffer(gl.FRAMEBUFFER, tile.paint.fbo);
      if (this.progSeedPaint) {
        gl.useProgram(this.progSeedPaint);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, tile.origLit.tex);
        gl.uniform1i(this.seedPaintLocs.u_origLit, 0);
        gl.uniform2f(this.seedPaintLocs.u_texel, 1 / TILE_SIZE, 1 / TILE_SIZE);
      } else {
        gl.useProgram(this.progRectMap);
        gl.uniform4f(this.rectLocs.u_srcRect, tile.wx, tile.wy, TILE_SIZE, TILE_SIZE);
        gl.uniform4f(this.rectLocs.u_dstRect, tile.wx, tile.wy, TILE_SIZE, TILE_SIZE);
        gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
        gl.uniform1i(this.rectLocs.u_tex, 0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, tile.origLit.tex);
      }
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

  _hydrateBatchTiles(engine, bw, wx0, wy0, wx1, wy1, toBoth = true) {
    const gl = this.gl;
    const tx0 = Math.floor(wx0 / TILE_SIZE);
    const tx1 = Math.floor((wx1 - 1) / TILE_SIZE);
    const ty0 = Math.floor(wy0 / TILE_SIZE);
    const ty1 = Math.floor((wy1 - 1) / TILE_SIZE);

    const newTiles = [];
    for (let tx = tx0; tx <= tx1; tx++) {
      for (let ty = ty0; ty <= ty1; ty++) {
        const key = `${tx},${ty}`;
        if (bw.loadedTileKeys.has(key)) continue;
        const t = this._ensureTile(engine, tx, ty);
        if (!t) continue;
        bw.loadedTileKeys.add(key);
        bw.tiles.push(t);
        newTiles.push(t);
      }
    }
    if (newTiles.length === 0) return;

    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_dstRect, bw.workX, bw.workY, WORK_SIZE, WORK_SIZE);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.uniform1i(this.rectLocs.u_tex, 0);

    const srcPaintFbo = this._srcPaint().fbo;
    const dstPaintFbo = this._dstPaint().fbo;
    const srcStateFbo = this._srcState().fbo;
    const dstStateFbo = this._dstState().fbo;

    for (let i = 0; i < newTiles.length; i++) {
      const t = newTiles[i];
      gl.uniform4f(this.rectLocs.u_srcRect, t.wx, t.wy, TILE_SIZE, TILE_SIZE);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, t.paint.tex);
      gl.bindFramebuffer(gl.FRAMEBUFFER, srcPaintFbo);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      if (toBoth) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, dstPaintFbo);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }

      gl.bindTexture(gl.TEXTURE_2D, t.state.tex);
      gl.bindFramebuffer(gl.FRAMEBUFFER, srcStateFbo);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      if (toBoth) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, dstStateFbo);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }

      gl.bindTexture(gl.TEXTURE_2D, t.origLit.tex);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrigLit.fbo);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.BLEND);
  }

  _syncBatchPrevRect(bw) {
    if (!bw || !bw.prevRect || bw.prevRect.w <= 0 || bw.prevRect.h <= 0) return;
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(bw.prevRect.x, bw.prevRect.y, bw.prevRect.w, bw.prevRect.h);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstMrt());
    gl.useProgram(this.progCopyMrt);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._srcPaint().tex);
    gl.uniform1i(this.copyMrtLocs.u_paint, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._srcState().tex);
    gl.uniform1i(this.copyMrtLocs.u_state, 1);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _storeTilesFromWorkRect(tiles, workX, workY, innerX, innerY, innerW, innerH) {
    const gl = this.gl;
    const paintTex = this._srcPaint().tex;
    const stateTex = this._srcState().tex;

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
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _storeTilesFromWork(tiles, workX, workY, boxW, boxH, apron) {
    const innerX = workX + apron;
    const innerY = workY + apron;
    const innerW = Math.max(1, boxW - apron * 2);
    const innerH = Math.max(1, boxH - apron * 2);
    this._storeTilesFromWorkRect(tiles, workX, workY, innerX, innerY, innerW, innerH);
  }

  _blitLitToChunksRect(engine, innerX, innerY, innerW, innerH, localX, localY) {
    const gl = this.gl;
    const layer = this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer;
    const sCX = engine.isStatic ? 0 : Math.floor(innerX / engine.chunkSize);
    const eCX = engine.isStatic ? 0 : Math.floor((innerX + innerW - 1) / engine.chunkSize);
    const sCY = engine.isStatic ? 0 : Math.floor(innerY / engine.chunkSize);
    const eCY = engine.isStatic ? 0 : Math.floor((innerY + innerH - 1) / engine.chunkSize);

    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_srcRect, innerX, innerY, innerW, innerH);
    gl.uniform4f(
      this.rectLocs.u_uvSubRect,
      localX / WORK_SIZE,
      localY / WORK_SIZE,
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
        // Capture clean pre-stroke chunk backup BEFORE mutating chunk.gpuTextures[layer] or chunk.isEmpty[layer]!
        this._ensureBackedUp(engine, chunk, cx, cy, wasEmpty, layer, false, { x: sx, y: sy, w: sw, h: sh });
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

  _blitLitToChunks(engine, workX, workY, boxW, boxH, apron) {
    const innerX = workX + apron;
    const innerY = workY + apron;
    const innerW = Math.max(1, boxW - apron * 2);
    const innerH = Math.max(1, boxH - apron * 2);
    this._blitLitToChunksRect(engine, innerX, innerY, innerW, innerH, apron, apron);
  }

  _storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH, apron) {
    this._storeTilesFromWork(tiles, workX, workY, boxW, boxH, apron);
    this._blitLitToChunks(engine, workX, workY, boxW, boxH, apron);
  }

  _runLightPass(workX, workY, boxW, boxH, apron, selInfo, hasSurf, surfU, surfTex, shadeParams, scX = null, scY = null, scW = null, scH = null) {
    const gl = this.gl;
    const texel = 1.0 / WORK_SIZE;
    const minU = 0.5 * texel;
    const minV = 0.5 * texel;
    const maxU = (boxW - 0.5) * texel;
    const maxV = (boxH - 0.5) * texel;
    const hasSelMask = (selInfo && selInfo.mode === 'mask' && selInfo.tex) ? 1 : 0;
    const selTex = hasSelMask ? selInfo.tex : this.tipTex;
    const selRect = (selInfo && selInfo.rect) ? selInfo.rect : [0, 0, 1, 1];
    const lx = scX !== null ? scX : apron;
    const ly = scY !== null ? scY : apron;
    const lw = scW !== null ? scW : Math.max(1, boxW - apron * 2);
    const lh = scH !== null ? scH : Math.max(1, boxH - apron * 2);

    const imp = shadeParams.impasto <= 0.005 ? 0.0 : shadeParams.impasto;
    const doShade = (shadeParams.isShading && (imp > 0.005 || shadeParams.gloss > 0.005)) ? 1 : 0;
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(lx, ly, lw, lh);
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
    gl.uniform1f(this.lightLocs.u_specScale, imp <= 0.005 ? 0.0 : shadeParams.gloss);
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
    gl.uniform1f(this.lightLocs.u_heightShield, shadeParams.heightShield !== undefined ? shadeParams.heightShield : 0.65);
    gl.uniform1i(this.lightLocs.u_hasSelMask, hasSelMask);
    gl.uniform4f(this.lightLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);

    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.activeTexture(gl.TEXTURE0);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _resetMoveBatch() {
    this._inMoveBatch = false;
    this._moveBatchDepth = 0;
    this._batchStepCount = 0;
    this._batchBounds = null;
    this._batchSingleWork = null;
    this._batchWork = null;
  }

  beginMoveBatch() {
    if (this._moveBatchDepth === 0) {
      this._inMoveBatch = true;
      this._batchStepCount = 0;
      this._batchBounds = null;
      this._batchSingleWork = null;
      this._batchWork = null;
    }
    this._moveBatchDepth++;
  }

  _flushMoveBatch(engine) {
    const count = this._batchStepCount;
    const bounds = this._batchBounds;
    const single = this._batchSingleWork;
    const bw = this._batchWork;
    this._batchStepCount = 0;
    this._batchBounds = null;
    this._batchSingleWork = null;
    this._batchWork = null;
    if (count <= 0 || !bounds || !engine || !this.ready || !this.gl || this.gl.isContextLost()) return;

    const apron = 2;
    if (bw) {
      const fx0 = Math.max(bw.workX, Math.floor(bounds.minX));
      const fy0 = Math.max(bw.workY, Math.floor(bounds.minY));
      const fx1 = Math.min(bw.workX + WORK_SIZE, Math.ceil(bounds.maxX));
      const fy1 = Math.min(bw.workY + WORK_SIZE, Math.ceil(bounds.maxY));
      const fw = Math.max(1, fx1 - fx0);
      const fh = Math.max(1, fy1 - fy0);
      const localX = fx0 - bw.workX;
      const localY = fy0 - bw.workY;

      this._hydrateBatchTiles(
        engine, bw,
        Math.max(bw.workX, fx0 - apron),
        Math.max(bw.workY, fy0 - apron),
        Math.min(bw.workX + WORK_SIZE, fx1 + apron),
        Math.min(bw.workY + WORK_SIZE, fy1 + apron),
        false
      );
      this._runLightPass(
        bw.workX, bw.workY, WORK_SIZE, WORK_SIZE, apron,
        bw.selInfo, bw.hasSurf, bw.surfU, bw.surfTex,
        this.lastShadeParams,
        localX, localY, fw, fh
      );
      this._storeTilesFromWorkRect(bw.tiles, bw.workX, bw.workY, fx0, fy0, fw, fh);
      this._blitLitToChunksRect(engine, fx0, fy0, fw, fh, localX, localY);
      this.gpuRenderer.requestRender();
      return;
    }

    if (count === 1 && single) {
      this._runLightPass(
        single.workX, single.workY, single.boxW, single.boxH, apron,
        single.selInfo, single.hasSurf, single.surfU, single.surfTex,
        this.lastShadeParams
      );
      this._blitLitToChunks(engine, single.workX, single.workY, single.boxW, single.boxH, apron);
      this.gpuRenderer.requestRender();
      return;
    }

    const workX = bounds.minX - apron;
    const workY = bounds.minY - apron;
    const boxW = Math.min(WORK_SIZE, Math.max(8, (bounds.maxX - bounds.minX) + apron * 2));
    const boxH = Math.min(WORK_SIZE, Math.max(8, (bounds.maxY - bounds.minY) + apron * 2));
    const selInfo = this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE);
    if (selInfo.mode === 'allOutside') return;

    const tiles = this._assembleWorkBox(engine, workX, workY, boxW, boxH);
    if (tiles.length === 0) return;

    const gl = this.gl;
    const surfMgr = engine.surfaceManager;
    const surfU = surfMgr ? surfMgr.getShaderUniforms() : { active: false };
    const surfTex = surfU.active ? surfMgr.ensureGpuTextures(gl) : { mapTex: null };
    const hasSurf = !!(surfU.active && surfTex.mapTex);

    this._runLightPass(
      workX, workY, boxW, boxH, apron,
      selInfo, hasSurf, surfU, surfTex,
      this.lastShadeParams
    );
    this._blitLitToChunks(engine, workX, workY, boxW, boxH, apron);
    this.gpuRenderer.requestRender();
  }

  endMoveBatch(engine) {
    if (this._moveBatchDepth > 0) {
      this._moveBatchDepth--;
      if (this._moveBatchDepth > 0) return;
    }
    this._flushMoveBatch(engine);
    this._inMoveBatch = false;
  }

  beginStroke(engine, _startPoint, tipRaw, tipBump, tipGray, tipVersion, initColor01, initLoad01, resetReservoir) {
    if (!this.ready || !this.gl || this.gl.isContextLost()) return false;
    if (this.hasPendingCommits()) {
      this.flushPendingCommits(engine);
    }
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
    const depBoxW = Math.min(WORK_SIZE, Math.max(8, spanX));
    const depBoxH = Math.min(WORK_SIZE, Math.max(8, spanY));
    const depWorkX = spanX > WORK_SIZE ? Math.floor((needMinX + needMaxX - depBoxW) * 0.5) : needMinX;
    const depWorkY = spanY > WORK_SIZE ? Math.floor((needMinY + needMaxY - depBoxH) * 0.5) : needMinY;

    if (engine.isStatic) {
      const halfW = engine.staticWidth * 0.5;
      const halfH = engine.staticHeight * 0.5;
      if (depWorkX + depBoxW <= -halfW || depWorkX >= halfW || depWorkY + depBoxH <= -halfH || depWorkY >= halfH) return;
    }

    const innerMinX = depWorkX + apron;
    const innerMinY = depWorkY + apron;
    const innerMaxX = depWorkX + depBoxW - apron;
    const innerMaxY = depWorkY + depBoxH - apron;

    let hydMinX = depWorkX;
    let hydMinY = depWorkY;
    let hydMaxX = depWorkX + depBoxW;
    let hydMaxY = depWorkY + depBoxH;
    if (params.pickupMinX !== undefined) {
      const rawHMinX = Math.min(hydMinX, Math.floor(params.pickupMinX - 8));
      const rawHMaxX = Math.max(hydMaxX, Math.ceil(params.pickupMaxX + 8));
      if (rawHMaxX - rawHMinX <= WORK_SIZE) {
        hydMinX = rawHMinX;
        hydMaxX = rawHMaxX;
      } else {
        const extraX = WORK_SIZE - depBoxW;
        const leftAvail = Math.min(depWorkX - rawHMinX, Math.floor(extraX * 0.5));
        hydMinX = depWorkX - leftAvail;
        hydMaxX = hydMinX + WORK_SIZE;
      }
      const rawHMinY = Math.min(hydMinY, Math.floor(params.pickupMinY - 8));
      const rawHMaxY = Math.max(hydMaxY, Math.ceil(params.pickupMaxY + 8));
      if (rawHMaxY - rawHMinY <= WORK_SIZE) {
        hydMinY = rawHMinY;
        hydMaxY = rawHMaxY;
      } else {
        const extraY = WORK_SIZE - depBoxH;
        const topAvail = Math.min(depWorkY - rawHMinY, Math.floor(extraY * 0.5));
        hydMinY = depWorkY - topAvail;
        hydMaxY = hydMinY + WORK_SIZE;
      }
    }

    const gl = this.gl;
    const layer = this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer;
    const layerSet = engine.layerSettings ? engine.layerSettings[layer] : null;
    const alphaLock = (layerSet && layerSet.alphaLock) ? 1 : 0;
    const physicalMix = (engine.physicalColorMix !== false) ? 1 : 0;

    let workX;
    let workY;
    let workBoxW;
    let workBoxH;
    let selInfo;
    let tiles;
    let scX;
    let scY;
    let scW;
    let scH;
    let surfU;
    let surfTex;
    let hasSurf;
    let canvasBg01;
    let hasBelow;

    if (this._inMoveBatch) {
      let bw = this._batchWork;
      if (bw && (
        hydMinX < bw.workX || hydMaxX > bw.workX + WORK_SIZE ||
        hydMinY < bw.workY || hydMaxY > bw.workY + WORK_SIZE
      )) {
        this._flushMoveBatch(engine);
        bw = null;
      }

      if (!bw) {
        const hydW = hydMaxX - hydMinX;
        const hydH = hydMaxY - hydMinY;
        const freeW = Math.max(0, WORK_SIZE - hydW);
        const freeH = Math.max(0, WORK_SIZE - hydH);
        const biasX = Math.max(0.15, Math.min(0.85, 0.5 - 0.24 * (params.dirX || 0)));
        const biasY = Math.max(0.15, Math.min(0.85, 0.5 - 0.24 * (params.dirY || 0)));
        const bwWorkX = Math.floor(hydMinX - freeW * biasX);
        const bwWorkY = Math.floor(hydMinY - freeH * biasY);

        const bwSelInfo = this.gpuRenderer.prepareWorkSelectionMask(engine, bwWorkX, bwWorkY, WORK_SIZE, WORK_SIZE, WORK_SIZE);
        if (bwSelInfo.mode === 'allOutside') return;

        const surfMgr = engine.surfaceManager;
        const bwSurfU = surfMgr ? surfMgr.getShaderUniforms() : { active: false };
        const bwSurfTex = bwSurfU.active ? surfMgr.ensureGpuTextures(gl) : { mapTex: null };
        const bwHasSurf = !!(bwSurfU.active && bwSurfTex.mapTex);

        gl.disable(gl.BLEND);
        gl.disable(gl.SCISSOR_TEST);
        gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPaintA.fbo);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.workPaintB.fbo);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateA.fbo);
        gl.clearColor(0.0, 0.0, -200000.0, 0.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStateB.fbo);
        gl.clearColor(0.0, 0.0, -200000.0, 0.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrigLit.fbo);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        this.curWorkIdx = 0;

        bw = {
          workX: bwWorkX,
          workY: bwWorkY,
          loadedTileKeys: new Set(),
          tiles: [],
          prevRect: null,
          selInfo: bwSelInfo,
          hasSurf: bwHasSurf,
          surfU: bwSurfU,
          surfTex: bwSurfTex,
          canvasBg01: this._getEffectiveCanvasBgRgb01(engine),
          hasBelow: this._hasVisiblePaintBelowLayer(engine, layer, bwWorkX, bwWorkY, WORK_SIZE, WORK_SIZE) ? 1 : 0
        };
        this._batchWork = bw;
      }

      this._hydrateBatchTiles(engine, bw, hydMinX, hydMinY, hydMaxX, hydMaxY, true);
      if (bw.tiles.length === 0) return;
      this._syncBatchPrevRect(bw);

      workX = bw.workX;
      workY = bw.workY;
      workBoxW = WORK_SIZE;
      workBoxH = WORK_SIZE;
      selInfo = bw.selInfo;
      tiles = bw.tiles;
      scX = Math.max(0, depWorkX - bw.workX);
      scY = Math.max(0, depWorkY - bw.workY);
      scW = Math.min(WORK_SIZE - scX, depBoxW);
      scH = Math.min(WORK_SIZE - scY, depBoxH);
      hasSurf = bw.hasSurf;
      surfU = bw.surfU;
      surfTex = bw.surfTex;
      canvasBg01 = bw.canvasBg01;
      hasBelow = bw.hasBelow;
    } else {
      workX = hydMinX;
      workY = hydMinY;
      workBoxW = Math.min(WORK_SIZE, Math.max(8, hydMaxX - hydMinX));
      workBoxH = Math.min(WORK_SIZE, Math.max(8, hydMaxY - hydMinY));

      selInfo = this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, workBoxW, workBoxH, WORK_SIZE);
      if (selInfo.mode === 'allOutside') return;

      tiles = this._assembleWorkBox(engine, workX, workY, workBoxW, workBoxH);
      if (tiles.length === 0) return;

      scX = Math.max(0, depWorkX - workX);
      scY = Math.max(0, depWorkY - workY);
      scW = Math.min(workBoxW - scX, depBoxW);
      scH = Math.min(workBoxH - scY, depBoxH);
      const surfMgr = engine.surfaceManager;
      surfU = surfMgr ? surfMgr.getShaderUniforms() : { active: false };
      surfTex = surfU.active ? surfMgr.ensureGpuTextures(gl) : { mapTex: null };
      hasSurf = !!(surfU.active && surfTex.mapTex);
      canvasBg01 = this._getEffectiveCanvasBgRgb01(engine);
      hasBelow = this._hasVisiblePaintBelowLayer(engine, layer, workX, workY, workBoxW, workBoxH) ? 1 : 0;
    }

    const hasSelMask = (selInfo.mode === 'mask' && selInfo.tex) ? 1 : 0;
    const selTex = hasSelMask ? selInfo.tex : this.tipTex;
    const selRect = selInfo.rect || [0, 0, 1, 1];

    const texel = 1.0 / WORK_SIZE;
    const minU = 0.5 * texel;
    const minV = 0.5 * texel;
    const maxU = (workBoxW - 0.5) * texel;
    const maxV = (workBoxH - 0.5) * texel;

    const isSponge = params.modeInt === 2;
    const clumpCount = isSponge
      ? SPONGE_ZONES
      : Math.max(1, Math.min(MAX_CLUMPS, params.clumpCount || 22));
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

    const tipStepPx = Math.max(0.42, Math.min(2.0, (params.radius || 10) * 0.014));
    const nSteps = Math.max(1, Math.min(28, Math.ceil(params.safeDist / tipStepPx)));

    if (isSponge) {
      if (!this._ensureAux('progSpongePickup') || !this._ensureAux('progSpongeDeposit')) return false;
      // 2S. Spatial 6x6 Sponge Belly Absorption & Internal Wicking Pass
      gl.disable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, clumpCount, 2);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstRes().fbo);
      gl.useProgram(this.progSpongePickup);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._srcRes().tex);
      gl.uniform1i(this.spongePickupLocs.u_reservoirPrev, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
      gl.uniform1i(this.spongePickupLocs.u_clumpTex, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this._srcPaint().tex);
      gl.uniform1i(this.spongePickupLocs.u_paint, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this._srcState().tex);
      gl.uniform1i(this.spongePickupLocs.u_state, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, selTex);
      gl.uniform1i(this.spongePickupLocs.u_selMask, 4);

      gl.uniform2f(this.spongePickupLocs.u_workOrigin, workX, workY);
      gl.uniform2f(this.spongePickupLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.spongePickupLocs.u_uvClamp, minU, minV, maxU, maxV);
      gl.uniform1i(this.spongePickupLocs.u_clumpCount, clumpCount);
      gl.uniform1f(this.spongePickupLocs.u_pickupRatio, params.pickupRatio);
      gl.uniform1f(this.spongePickupLocs.u_viscosity, params.viscosity);
      gl.uniform1f(this.spongePickupLocs.u_pressure, params.pressure);
      gl.uniform1f(this.spongePickupLocs.u_pressureCrush, params.pressureCrush);
      gl.uniform1f(this.spongePickupLocs.u_loadSpan, params.loadSpan !== undefined ? params.loadSpan : 750.0);
      gl.uniform1i(this.spongePickupLocs.u_depleteEnabled, params.depleteEnabled ? 1 : 0);
      gl.uniform1i(this.spongePickupLocs.u_physicalMix, physicalMix);
      gl.uniform1i(this.spongePickupLocs.u_stackHeight, params.stackHeight ? 1 : 0);
      gl.uniform1i(this.spongePickupLocs.u_hasSelMask, hasSelMask);
      gl.uniform4f(this.spongePickupLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);
      gl.uniform1f(this.spongePickupLocs.u_radius, params.radius);
      gl.uniform1f(this.spongePickupLocs.u_safeDist, params.safeDist);
      gl.uniform1f(this.spongePickupLocs.u_prevDistTotal, params.prevDistTotal || 0.0);

      gl.drawArrays(gl.TRIANGLES, 0, 6);
      this._swapRes();

      // 3S. Open-Cell Porous Sponge Homogenization & Relief Pass
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(scX, scY, scW, scH);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstMrt());
      gl.useProgram(this.progSpongeDeposit);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._srcPaint().tex);
      gl.uniform1i(this.spongeDepositLocs.u_paint, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._srcState().tex);
      gl.uniform1i(this.spongeDepositLocs.u_state, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.tipTex);
      gl.uniform1i(this.spongeDepositLocs.u_tip, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.clumpTex);
      gl.uniform1i(this.spongeDepositLocs.u_clumpTex, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this._srcRes().tex);
      gl.uniform1i(this.spongeDepositLocs.u_reservoir, 4);
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, hasSurf ? surfTex.mapTex : getDummySurfaceArrayTex(gl));
      gl.uniform1i(this.spongeDepositLocs.u_surfaceMap, 5);
      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, selTex);
      gl.uniform1i(this.spongeDepositLocs.u_selMask, 6);

      gl.uniform2f(this.spongeDepositLocs.u_simOrigin, workX, workY);
      gl.uniform2f(this.spongeDepositLocs.u_texel, texel, texel);
      gl.uniform4f(this.spongeDepositLocs.u_uvClamp, minU, minV, maxU, maxV);
      gl.uniform2f(this.spongeDepositLocs.u_from, params.fromX, params.fromY);
      gl.uniform2f(this.spongeDepositLocs.u_to, params.toX, params.toY);
      gl.uniform2f(this.spongeDepositLocs.u_dir, params.dirX, params.dirY);
      gl.uniform2f(this.spongeDepositLocs.u_prevDir, params.prevDX, params.prevDY);
      gl.uniform1f(this.spongeDepositLocs.u_safeDist, params.safeDist);
      gl.uniform1f(this.spongeDepositLocs.u_prevDistTotal, params.prevDistTotal);
      gl.uniform1f(this.spongeDepositLocs.u_radius, params.radius);
      gl.uniform1f(this.spongeDepositLocs.u_coarseReachR, params.coarseReachR);
      gl.uniform1f(this.spongeDepositLocs.u_rotCos, params.cosR);
      gl.uniform1f(this.spongeDepositLocs.u_rotSin, params.sinR);

      gl.uniform1i(this.spongeDepositLocs.u_clumpCount, clumpCount);
      gl.uniform1f(this.spongeDepositLocs.u_poreDensity, params.poreDensity ?? 24.0);
      gl.uniform1f(this.spongeDepositLocs.u_wallBalance, params.clumpSizeScale ?? 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_impasto, params.impasto);
      gl.uniform1f(this.spongeDepositLocs.u_viscosity, params.viscosity);
      gl.uniform1f(this.spongeDepositLocs.u_pickupRatio, params.pickupRatio);
      gl.uniform1f(this.spongeDepositLocs.u_pressure, params.pressure);
      gl.uniform1f(this.spongeDepositLocs.u_pressureCrush, params.pressureCrush);
      gl.uniform1f(this.spongeDepositLocs.u_poreDepth, params.furrowDepth);
      gl.uniform1f(this.spongeDepositLocs.u_poreContrast, params.hairContrast);
      gl.uniform1f(this.spongeDepositLocs.u_strokeOpacity, params.strokeOpacity);
      gl.uniform1f(this.spongeDepositLocs.u_paintSupply, params.paintSupply);
      gl.uniform1f(this.spongeDepositLocs.u_surfToothWeight, params.surfToothWeight);
      gl.uniform1f(this.spongeDepositLocs.u_heightShield, params.heightShield !== undefined ? params.heightShield : 0.65);
      gl.uniform1i(this.spongeDepositLocs.u_stackHeight, params.stackHeight ? 1 : 0);
      gl.uniform1i(this.spongeDepositLocs.u_alphaLock, alphaLock);
      gl.uniform1i(this.spongeDepositLocs.u_physicalMix, physicalMix);

      gl.uniform1i(this.spongeDepositLocs.u_hasSurface, hasSurf ? 1 : 0);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceInvScale, surfU.invScale || (1.0 / 320.0));
      gl.uniform1f(this.spongeDepositLocs.u_surfaceBiomeMix, surfU.biomeMix ?? 0.88);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceAllowRotate, surfU.allowRotate ?? 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceScaleSpread, surfU.scaleSpread ?? 1.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfacePatchMix, surfU.patchMix ?? 0.58);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceSeed, surfU.seed ?? 1337);
      gl.uniform1f(this.spongeDepositLocs.u_surfaceDebrisOffMask, surfU.debrisOffMask ?? 0.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfSlip, surfU.slip ?? 0.5);
      gl.uniform1f(this.spongeDepositLocs.u_surfResist, surfU.resist ?? 0.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfChannel, surfU.channel ?? 0.0);
      gl.uniform1f(this.spongeDepositLocs.u_surfRelief, surfU.relief ?? 0.0);

      gl.uniform1i(this.spongeDepositLocs.u_hasSelMask, hasSelMask);
      gl.uniform4f(this.spongeDepositLocs.u_selMaskRect, selRect[0], selRect[1], selRect[2], selRect[3]);
      gl.uniform1i(this.spongeDepositLocs.u_nSteps, nSteps);

      gl.drawArrays(gl.TRIANGLES, 0, 6);
      this._swapWork();
    } else {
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
      gl.uniform3f(this.pickupLocs.u_canvasBg, canvasBg01[0], canvasBg01[1], canvasBg01[2]);
      gl.uniform1i(this.pickupLocs.u_hasBelow, hasBelow);
      gl.uniform1f(this.pickupLocs.u_spatulaHold, params.spatulaHold || 0.0);

      gl.drawArrays(gl.TRIANGLES, 0, 6);
      this._swapRes();

      // 3. Viscoplastic Displacement & Deposition Pass (strictly bounded scissor)
      const tipUvB = params.tipUvBounds || [0, 0, 1, 1];
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(scX, scY, scW, scH);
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
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, this.noiseLutTex);
      gl.uniform1i(this.depositLocs.u_noiseLut, 7);

      gl.uniform2f(this.depositLocs.u_simOrigin, workX, workY);
      gl.uniform2f(this.depositLocs.u_texel, texel, texel);
      gl.uniform4f(this.depositLocs.u_uvClamp, minU, minV, maxU, maxV);
      gl.uniform4f(this.depositLocs.u_tipUvBounds, tipUvB[0], tipUvB[1], tipUvB[2], tipUvB[3]);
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
      gl.uniform1i(this.depositLocs.u_nSteps, nSteps);
      gl.uniform3f(this.depositLocs.u_canvasBg, canvasBg01[0], canvasBg01[1], canvasBg01[2]);
      gl.uniform1i(this.depositLocs.u_hasBelow, hasBelow);

      gl.drawArrays(gl.TRIANGLES, 0, 6);
      this._swapWork();
    }

    if (this._inMoveBatch) {
      if (this._batchWork) {
        this._batchWork.prevRect = { x: scX, y: scY, w: scW, h: scH };
      } else {
        this._storeTilesFromWorkRect(tiles, workX, workY, innerMinX, innerMinY, innerMaxX - innerMinX, innerMaxY - innerMinY);
      }
      this._batchStepCount++;
      if (!this._batchBounds) {
        this._batchBounds = { minX: innerMinX, minY: innerMinY, maxX: innerMaxX, maxY: innerMaxY };
      } else {
        if (innerMinX < this._batchBounds.minX) this._batchBounds.minX = innerMinX;
        if (innerMinY < this._batchBounds.minY) this._batchBounds.minY = innerMinY;
        if (innerMaxX > this._batchBounds.maxX) this._batchBounds.maxX = innerMaxX;
        if (innerMaxY > this._batchBounds.maxY) this._batchBounds.maxY = innerMaxY;
      }
      this._batchSingleWork = (!this._batchWork && this._batchStepCount === 1)
        ? { workX, workY, boxW: workBoxW, boxH: workBoxH, selInfo, hasSurf, surfU, surfTex }
        : null;
      return;
    }

    const innerW = Math.max(1, innerMaxX - innerMinX);
    const innerH = Math.max(1, innerMaxY - innerMinY);
    const localX = innerMinX - workX;
    const localY = innerMinY - workY;

    // 4. 3x3 Sobel + Cavity AO + Wet Specular Lighting Pass
    this._runLightPass(
      workX, workY, workBoxW, workBoxH, apron,
      selInfo, hasSurf, surfU, surfTex,
      this.lastShadeParams,
      localX, localY, innerW, innerH
    );

    // 5. Save tile state & update chunk textures immediately
    this._storeTilesFromWorkRect(tiles, workX, workY, innerMinX, innerMinY, innerW, innerH);
    this._blitLitToChunksRect(engine, innerMinX, innerMinY, innerW, innerH, localX, localY);
    this.gpuRenderer.requestRender();
  }

  hasPendingCommits() {
    return this._pendingTileQueue.length > 0 || this._inFlightTilePBOs.length > 0;
  }

  whenCommitsDone(cb) {
    if (typeof cb !== 'function') return;
    if (!this.hasPendingCommits()) {
      cb();
      return;
    }
    this._onAllCommitsDone.push(cb);
  }

  _notifyAllCommitsDone() {
    if (this._onAllCommitsDone.length === 0) return;
    const cbs = this._onAllCommitsDone.slice();
    this._onAllCommitsDone.length = 0;
    for (let i = 0; i < cbs.length; i++) {
      try {
        cbs[i]();
      } catch (e) {
        console.warn('GPU oil commit callback error:', e);
      }
    }
  }

  _ensureCommitResources() {
    const gl = this.gl;
    if (!this._commitCanvas) {
      this._commitCanvas = document.createElement('canvas');
      this._commitCanvas.width = TILE_SIZE;
      this._commitCanvas.height = TILE_SIZE;
      this._commitCtx = this._commitCanvas.getContext('2d');
      this._readBuf = new Uint8Array(TILE_SIZE * TILE_SIZE * 4);
    }
    if (this._pboSupported && this._tilePboRing.length === 0 && gl && !gl.isContextLost()) {
      const maxBytes = TILE_SIZE * TILE_SIZE * 4;
      for (let i = 0; i < PBO_RING_SIZE; i++) {
        const pbo = gl.createBuffer();
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
        gl.bufferData(gl.PIXEL_PACK_BUFFER, maxBytes, gl.STREAM_READ);
        this._tilePboRing.push({ pbo, inUse: false, _needsRecreate: false });
      }
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }
  }

  _getLitImgData(rw, rh) {
    const key = `${rw}x${rh}`;
    let entry = this._litImgDataMap.get(key);
    if (!entry) {
      if (this._litImgDataMap.size >= 16) {
        this._litImgDataMap.clear();
      }
      const imgData = this._commitCtx.createImageData(rw, rh);
      entry = {
        imgData,
        u8: new Uint8Array(imgData.data.buffer)
      };
      this._litImgDataMap.set(key, entry);
    }
    return entry;
  }

  _releaseBatchTiles() {
    if (this._commitBatchTileList && this._commitBatchTileList.length > 0) {
      for (let i = 0; i < this._commitBatchTileList.length; i++) {
        const t = this._commitBatchTileList[i];
        if (this.tilePool.length < MAX_POOL_TILES) {
          this.tilePool.push(t);
        } else {
          this._destroyTileGpu(t);
        }
      }
      this._commitBatchTileList.length = 0;
    }
    if (this._commitBatchTilesMap) {
      this._commitBatchTilesMap.clear();
      this._commitBatchTilesMap = null;
    }
  }

  _renderTileCommitSourcesToFbos(job) {
    const gl = this.gl;
    const {
      t, rw, rh, workX, workY, boxW, boxH,
      hasSelMask, selTex, selRect,
      hasSurf, surfU, surfTex,
      doShade, impasto, gloss, heightShield,
      tilesMap
    } = job;
    const texel = 1.0 / WORK_SIZE;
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
        const nt = tilesMap.get(`${nx},${ny}`);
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
  }

  _writeLitTileToCanvas2D(engine, job, imgData) {
    const { worldMinX, worldMinY, rw, rh, layer, alphaLock } = job;
    this._commitCtx.putImageData(imgData, 0, 0);

    if (engine.activeSelectionPath) {
      const hasInside = applySelectionMaskToCtx(engine, this._commitCtx, worldMinX, worldMinY, 0, 0, rw, rh, 1, 'destination-in');
      if (!hasInside) return;
    }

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
        if (hasActivePaintMask(engine) && !doesBoxIntersectSelection(engine, ox, oy, ox2, oy2)) continue;

        const ctx = chunk.ctxs[layer];
        const pxMinX = Math.max(0, Math.floor((ox - lx) * scale));
        const pxMinY = Math.max(0, Math.floor((oy - ly) * scale));
        const pxMaxX = Math.min(chunk.canvases[layer].width, Math.ceil((ox2 - lx) * scale));
        const pxMaxY = Math.min(chunk.canvases[layer].height, Math.ceil((oy2 - ly) * scale));
        const pxW = pxMaxX - pxMinX;
        const pxH = pxMaxY - pxMinY;
        if (pxW <= 0 || pxH <= 0) continue;

        const id = `${cx},${cy}`;
        const dirtyRectPx = { x: pxMinX, y: pxMinY, w: pxW, h: pxH };
        this._ensureBackedUp(engine, chunk, cx, cy, false, layer, false, dirtyRectPx);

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
        const keepGpuClean = !!(chunk.gpuTextures && chunk.gpuTextures[layer]);
        engine._markDirty(id, layer, false, false, true, keepGpuClean, dirtyRectPx);
      }
    }
  }

  _storePassiveEntryFromBuffers(engine, job, unlitBuf, packedStateBytes) {
    const { t, layer, projId } = job;
    const byteLen = TILE_SIZE * TILE_SIZE * 4;
    let anyPaint = false;
    for (let i = 3; i < byteLen; i += 4) {
      if (unlitBuf[i] > 0) {
        anyPaint = true;
        break;
      }
    }
    const pKey = this._getPassiveKey(projId, layer, t.tx, t.ty);
    if (!anyPaint || !packedStateBytes) {
      this.passiveTiles.delete(pKey);
      return;
    }
    const unlitBytes = new Uint8Array(unlitBuf);
    const chunkRevs = this._captureTileChunkRevs(engine, layer, t.wx, t.ty * TILE_SIZE);
    this.passiveTiles.set(pKey, {
      key: pKey,
      projId,
      layer,
      tx: t.tx,
      ty: t.ty,
      unlitBytes,
      packedStateBytes,
      chunkRevs,
      lastUsed: ++this._passiveTick
    });
    this._trimPassiveArchive();
  }

  _trimPassiveArchive() {
    if (this.passiveTiles.size <= MAX_PASSIVE_TILES) return;
    const entries = [];
    this.passiveTiles.forEach((v, k) => {
      if (v) entries.push({ k, lastUsed: v.lastUsed || 0 });
    });
    if (entries.length <= MAX_PASSIVE_TILES) return;
    entries.sort((a, b) => a.lastUsed - b.lastUsed);
    const toRemove = entries.length - MAX_PASSIVE_TILES;
    for (let i = 0; i < toRemove; i++) {
      this.passiveTiles.delete(entries[i].k);
    }
  }

  _dispatchNextTilePBOs(maxTiles = 2) {
    const gl = this.gl;
    if (!gl || !this._pboSupported || this._pendingTileQueue.length === 0) return 0;

    let freeCount = 0;
    for (let i = 0; i < this._tilePboRing.length; i++) {
      if (!this._tilePboRing[i].inUse) freeCount++;
    }
    const canTiles = Math.min(maxTiles, Math.floor(freeCount / 3), this._pendingTileQueue.length);
    if (canTiles <= 0) return 0;

    const allocSlot = () => {
      for (let i = 0; i < this._tilePboRing.length; i++) {
        if (!this._tilePboRing[i].inUse) {
          const s = this._tilePboRing[i];
          s.inUse = true;
          return s;
        }
      }
      return null;
    };

    const bindPackPbo = (slot) => {
      const maxBytes = TILE_SIZE * TILE_SIZE * 4;
      if (slot._needsRecreate || !slot.pbo) {
        if (slot.pbo) gl.deleteBuffer(slot.pbo);
        slot.pbo = gl.createBuffer();
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
        gl.bufferData(gl.PIXEL_PACK_BUFFER, maxBytes, gl.STREAM_READ);
        slot._needsRecreate = false;
      } else {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
      }
    };

    let dispatched = 0;
    const hasPackProg = this._ensureAux('progPackState');

    while (dispatched < canTiles && this._pendingTileQueue.length > 0) {
      const job = this._pendingTileQueue.shift();
      const slotLit = allocSlot();
      const slotPaint = allocSlot();
      const slotState = allocSlot();
      if (!slotLit || !slotPaint || !slotState) {
        if (slotLit) slotLit.inUse = false;
        if (slotPaint) slotPaint.inUse = false;
        if (slotState) slotState.inUse = false;
        this._pendingTileQueue.unshift(job);
        break;
      }

      // 1. Render lit & unpremult -> PBO slotLit
      this._renderTileCommitSourcesToFbos(job);
      bindPackPbo(slotLit);
      gl.readPixels(1, 1, job.rw, job.rh, gl.RGBA, gl.UNSIGNED_BYTE, 0);

      // 2. Render tile.paint -> PBO slotPaint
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
      gl.bindTexture(gl.TEXTURE_2D, job.t.paint.tex);
      gl.uniform1i(this.rectLocs.u_tex, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      bindPackPbo(slotPaint);
      gl.readPixels(0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, 0);

      // 3. Render packed tile.state -> PBO slotState
      if (hasPackProg) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.packScratch.fbo);
        gl.useProgram(this.progPackState);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, job.t.state.tex);
        gl.uniform1i(this.packLocs.u_state, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        bindPackPbo(slotState);
        gl.readPixels(0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      }

      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      this._inFlightTilePBOs.push({ job, slotLit, slotPaint, slotState, hasPackProg, sync });
      dispatched++;
    }

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    if (dispatched > 0) {
      gl.flush();
    }
    return dispatched;
  }

  _scheduleCommitPump(engine = null) {
    if (engine) this._commitEngineRef = engine;
    if (this._commitRafId !== null) return;
    if (!this.hasPendingCommits()) return;
    this._commitRafId = requestAnimationFrame(() => {
      this._commitRafId = null;
      this._pumpAsyncCommits(this._commitEngineRef || this.gpuRenderer?.engine);
    });
  }

  _pumpAsyncCommits(engine) {
    const gl = this.gl;
    if (!this.ready || !gl || gl.isContextLost() || !engine) {
      this._discardPendingCommits();
      return;
    }

    const tStart = performance.now();
    this._ensureCommitResources();

    const byteLenFull = TILE_SIZE * TILE_SIZE * 4;
    let boundPbo = false;
    while (this._inFlightTilePBOs.length > 0) {
      const head = this._inFlightTilePBOs[0];
      const status = gl.clientWaitSync(head.sync, 0, 0);
      if (status === gl.TIMEOUT_EXPIRED) {
        break;
      }
      this._inFlightTilePBOs.shift();
      gl.deleteSync(head.sync);

      if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
        const { job, slotLit, slotPaint, slotState, hasPackProg } = head;
        const { imgData, u8 } = this._getLitImgData(job.rw, job.rh);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slotLit.pbo);
        boundPbo = true;
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, u8, 0, job.rw * job.rh * 4);
        this._writeLitTileToCanvas2D(engine, job, imgData);

        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slotPaint.pbo);
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this._packReadBuf, 0, byteLenFull);
        let packedStateBytes = null;
        if (hasPackProg) {
          packedStateBytes = new Uint8Array(byteLenFull);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slotState.pbo);
          gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, packedStateBytes, 0, byteLenFull);
        }
        this._storePassiveEntryFromBuffers(engine, job, this._packReadBuf, packedStateBytes);
      } else {
        head.slotLit._needsRecreate = true;
        head.slotPaint._needsRecreate = true;
        head.slotState._needsRecreate = true;
      }

      head.slotLit.inUse = false;
      head.slotPaint.inUse = false;
      head.slotState.inUse = false;

      if ((performance.now() - tStart) >= ASYNC_FRAME_BUDGET_MS) {
        break;
      }
    }
    if (boundPbo) {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }

    if (this._pendingTileQueue.length > 0 && (performance.now() - tStart) < ASYNC_FRAME_BUDGET_MS) {
      this._dispatchNextTilePBOs(4);
    }

    if (this.hasPendingCommits()) {
      this._scheduleCommitPump(engine);
    } else {
      this._releaseBatchTiles();
      this._notifyAllCommitsDone();
    }
  }

  flushPendingCommits(engine = null) {
    if (this._commitRafId !== null) {
      cancelAnimationFrame(this._commitRafId);
      this._commitRafId = null;
    }
    const targetEngine = engine || this._commitEngineRef || this.gpuRenderer?.engine;
    if (!this.hasPendingCommits()) {
      this._releaseBatchTiles();
      this._notifyAllCommitsDone();
      return;
    }

    const gl = this.gl;
    if (!this.ready || !gl || gl.isContextLost() || !targetEngine) {
      this._discardPendingCommits();
      return;
    }

    this._ensureCommitResources();
    const byteLenFull = TILE_SIZE * TILE_SIZE * 4;

    if (this._inFlightTilePBOs.length > 0) {
      gl.finish();
      let boundPbo = false;
      while (this._inFlightTilePBOs.length > 0) {
        const head = this._inFlightTilePBOs.shift();
        const status = gl.clientWaitSync(head.sync, 0, 0);
        gl.deleteSync(head.sync);
        if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
          const { job, slotLit, slotPaint, slotState, hasPackProg } = head;
          const { imgData, u8 } = this._getLitImgData(job.rw, job.rh);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slotLit.pbo);
          boundPbo = true;
          gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, u8, 0, job.rw * job.rh * 4);
          this._writeLitTileToCanvas2D(targetEngine, job, imgData);

          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slotPaint.pbo);
          gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this._packReadBuf, 0, byteLenFull);
          let packedStateBytes = null;
          if (hasPackProg) {
            packedStateBytes = new Uint8Array(byteLenFull);
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slotState.pbo);
            gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, packedStateBytes, 0, byteLenFull);
          }
          this._storePassiveEntryFromBuffers(targetEngine, job, this._packReadBuf, packedStateBytes);
        } else {
          head.slotLit._needsRecreate = true;
          head.slotPaint._needsRecreate = true;
          head.slotState._needsRecreate = true;
        }
        head.slotLit.inUse = false;
        head.slotPaint.inUse = false;
        head.slotState.inUse = false;
      }
      if (boundPbo) {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      }
    }

    if (this._pendingTileQueue.length > 0) {
      const hasPackProg = this._ensureAux('progPackState');
      while (this._pendingTileQueue.length > 0) {
        const job = this._pendingTileQueue.shift();
        this._renderTileCommitSourcesToFbos(job);
        const { imgData, u8 } = this._getLitImgData(job.rw, job.rh);
        gl.readPixels(1, 1, job.rw, job.rh, gl.RGBA, gl.UNSIGNED_BYTE, u8);
        this._writeLitTileToCanvas2D(targetEngine, job, imgData);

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
        gl.bindTexture(gl.TEXTURE_2D, job.t.paint.tex);
        gl.uniform1i(this.rectLocs.u_tex, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.readPixels(0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, this._packReadBuf);

        let packedStateBytes = null;
        if (hasPackProg) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.packScratch.fbo);
          gl.useProgram(this.progPackState);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, job.t.state.tex);
          gl.uniform1i(this.packLocs.u_state, 0);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
          packedStateBytes = new Uint8Array(byteLenFull);
          gl.readPixels(0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, packedStateBytes);
        }
        this._storePassiveEntryFromBuffers(targetEngine, job, this._packReadBuf, packedStateBytes);
      }
      gl.disable(gl.SCISSOR_TEST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    }

    this._releaseBatchTiles();
    this._notifyAllCommitsDone();
  }

  _discardPendingCommits() {
    if (this._commitRafId !== null) {
      cancelAnimationFrame(this._commitRafId);
      this._commitRafId = null;
    }
    const gl = this.gl;
    if (gl && !gl.isContextLost()) {
      for (let i = 0; i < this._inFlightTilePBOs.length; i++) {
        try { gl.deleteSync(this._inFlightTilePBOs[i].sync); } catch (_) {}
      }
    }
    for (let i = 0; i < this._tilePboRing.length; i++) {
      if (this._tilePboRing[i].inUse) {
        this._tilePboRing[i]._needsRecreate = true;
      }
      this._tilePboRing[i].inUse = false;
    }
    this._inFlightTilePBOs.length = 0;
    this._pendingTileQueue.length = 0;
    this._releaseBatchTiles();
    this._notifyAllCommitsDone();
  }

  _commitTilesToChunks(engine, syncImmediate = false) {
    if (this.activeTiles.size === 0) return;

    const gl = this.gl;
    const layer = this._strokeLayer >= 0 ? this._strokeLayer : engine.activeLayer;
    const projId = this._strokeProjId || engine.currentProjectId || 'default';
    const layerSet = engine.layerSettings ? engine.layerSettings[layer] : null;
    const alphaLock = !!(layerSet && layerSet.alphaLock);
    const { isShading, impasto, gloss, heightShield = 0.65 } = this.lastShadeParams;
    const doShade = (isShading && (impasto > 0.005 || gloss > 0.005)) ? 1 : 0;

    this._ensureCommitResources();

    const surfMgr = engine.surfaceManager;
    const surfU = surfMgr ? surfMgr.getShaderUniforms() : { active: false };
    const surfTex = surfU.active ? surfMgr.ensureGpuTextures(gl) : { mapTex: null };
    const hasSurf = !!(surfU.active && surfTex.mapTex);

    const tilesMap = new Map();
    const dirtyTiles = [];
    this.activeTiles.forEach((t, key) => {
      if (t.dirty && t.maxX > t.minX && t.maxY > t.minY) {
        dirtyTiles.push(t);
        tilesMap.set(key, t);
        this._commitBatchTileList.push(t);
      } else {
        // Check if needed as a 1px apron neighbor by any adjacent dirty tile
        let neededAsNeighbor = false;
        for (let dx = -1; dx <= 1 && !neededAsNeighbor; dx++) {
          for (let dy = -1; dy <= 1; dy++) {
            const nt = this.activeTiles.get(`${t.tx + dx},${t.ty + dy}`);
            if (nt && nt.dirty && nt.maxX > nt.minX && nt.maxY > nt.minY) {
              neededAsNeighbor = true;
              break;
            }
          }
        }
        if (neededAsNeighbor) {
          tilesMap.set(key, t);
          this._commitBatchTileList.push(t);
        } else if (this.tilePool.length < MAX_POOL_TILES) {
          this.tilePool.push(t);
        } else {
          this._destroyTileGpu(t);
        }
      }
    });
    this.activeTiles.clear();
    this._commitBatchTilesMap = tilesMap;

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

      const worldMinX = t.wx + rx0;
      const worldMinY = t.wy + ry0;
      engine.strokeMinX = Math.min(engine.strokeMinX ?? Infinity, worldMinX);
      engine.strokeMaxX = Math.max(engine.strokeMaxX ?? -Infinity, worldMinX + rw);
      engine.strokeMinY = Math.min(engine.strokeMinY ?? Infinity, worldMinY);
      engine.strokeMaxY = Math.max(engine.strokeMaxY ?? -Infinity, worldMinY + rh);

      this._pendingTileQueue.push({
        t, rw, rh, workX, workY, boxW, boxH,
        worldMinX, worldMinY,
        layer, projId, alphaLock,
        hasSelMask, selTex, selRect,
        hasSurf, surfU: { ...surfU }, surfTex,
        doShade, impasto, gloss, heightShield,
        tilesMap
      });
    }

    // Reconcile chunk dirty/revs immediately WITHOUT marking chunk.gpuDirty[layer] = true
    // (GPU textures already match the stroked pixels live via _storeTilesAndUpdateChunks!)
    this.touchedChunks.forEach((info, id) => {
      if (!info || !info.chunk) return;
      const chunk = info.chunk;
      const keepGpuClean = !!(chunk.gpuTextures && chunk.gpuTextures[layer]);
      if (chunk.isEmpty) chunk.isEmpty[layer] = false;
      engine._markDirty(id, layer, false, false, true, keepGpuClean);
    });

    if (this._pendingTileQueue.length === 0) {
      this._releaseBatchTiles();
      this._notifyAllCommitsDone();
      return;
    }

    const mustSync = syncImmediate || !this._pboSupported || engine.currentProjectId === '__prewarm__';
    if (mustSync) {
      this.flushPendingCommits(engine);
    } else {
      this._dispatchNextTilePBOs(4);
      this._scheduleCommitPump(engine);
    }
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

  endStroke(engine, syncImmediate = false) {
    if (!this.ready || !this.active) return;

    this.endMoveBatch(engine);
    this._commitTilesToChunks(engine, syncImmediate);
    this.touchedChunks.clear();

    this.active = false;
    this.gpuRenderer.requestRender();
  }

  cancel(engine = null, restoreDirty = true) {
    this._resetMoveBatch();
    this._discardPendingCommits();
    this._discardReservoirReads();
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

  onContextLost() {
    this._discardPendingCommits();
    this._discardReservoirReads();
    cleanupPendingProgs(null, this);
    this._tilePboRing = [];
    this._resPboRing = [];
    this.activeTiles.clear();
    this.tilePool = [];
    this.touchedChunks.clear();
    this.active = false;
    this.ready = false;
    this._resourcesReady = false;
    this.hasReservoir = false;
    this._pipelinesWarmed = false;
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
    this._latestResSummary = null;
    while (this.tilePool.length > 4) {
      this._destroyTileGpu(this.tilePool.pop());
    }
  }

  trimPooledResources({ aggressive = true } = {}) {
    if (this.active || this.hasPendingCommits()) return;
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
      this._litImgDataMap.clear();
      this._readBuf = null;
    }
  }

  dispose() {
    this._discardPendingCommits();
    this._discardReservoirReads();
    const gl = this.gl;
    if (!gl) return;
    cleanupPendingProgs(gl, this);
    this._releaseAllTiles();
    for (let i = 0; i < this.tilePool.length; i++) {
      this._destroyTileGpu(this.tilePool[i]);
    }
    this.tilePool = [];
    for (let i = 0; i < this._tilePboRing.length; i++) {
      if (this._tilePboRing[i].pbo) gl.deleteBuffer(this._tilePboRing[i].pbo);
    }
    this._tilePboRing = [];
    for (let i = 0; i < this._resPboRing.length; i++) {
      if (this._resPboRing[i].pbo) gl.deleteBuffer(this._resPboRing[i].pbo);
    }
    this._resPboRing = [];
    this.touchedChunks.clear();
    this.passiveTiles.clear();
    this._litImgDataMap.clear();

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
    if (this.noiseLutTex) gl.deleteTexture(this.noiseLutTex);
    [
      this.progRectMap, this.progCopyMrt, this.progSeedPaint, this.progSeedHeight, this.progPackState, this.progUnpackState,
      this.progPickup, this.progDeposit, this.progSpongePickup, this.progSpongeDeposit,
      this.progLight, this.progUnpremult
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
