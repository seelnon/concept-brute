/**
 * WebGL2 Sparse-Tile Dry Media Engine (Chalk, Charcoal, Graphite, Pastel, Wax Crayon)
 *
 * Purely solid/granular dry surface mechanics (NO Navier-Stokes, NO Darcy flow, NO Kubelka-Munk):
 *  - Zero-overlay sparse 256x256 tile pool + 1024x1024 pre-allocated work FBOs.
 *  - Instanced angular cross-section stamps (chamfered square & chiseled triangle SDFs, NO circles)
 *    with per-tuft wear flattening/widening and shattered micro-dust flecks.
 *  - Inverted heightfield peak-vs-valley frictional deposition (Majumder Charcoal / Rudolf Wax Crayon):
 *    light/hard strokes snag only paper peaks; heavy/soft/waxy strokes press pigment into slopes & valleys.
 *  - Physical knock-away displacement along ridges + velocity-aligned dry smudge + opaque sub-pixel fragment layering.
 *  - Atomic selection masking (u_hasSelMask, u_selMask.a >= 0.5) & alphaLock fidelity.
 */

import { backupChunkRect } from '../engine/backupPool.js';
import { collectChunkKeysForWorldRect } from '../engine/gpuCommitQueue.js';
import { GLSL_RYB_MIX } from '../colorUtils.js';
import { GLSL_SURFACE_BIOME_SAMPLER, getDummySurfaceArrayTex } from '../engine/canvasSurfaceGpu.js';
import { hasActivePaintMask, getActivePaintMaskBounds } from './selection.js';
import {
  ensureSpecsSync,
  compileSpecsAsync,
  yieldBrowserSlice,
  cleanupPendingProgs
} from '../engine/shaderCompiler.js';

const TILE_SIZE = 256;
const WORK_SIZE = 1024;
const STUMP_SIZE = 64;
const MAX_POOL_TILES = 48;
const FLOATS_PER_SEG = 12; // [x0, y0, x1, y1, halfW, halfH, angleRad, wearFlat, pressure, gain, shapeMode, seed]
const INITIAL_SEG_CAP = 512;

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

const DRY_HEIGHTFIELD_GLSL = `
${GLSL_SURFACE_BIOME_SAMPLER}

float dryHash(vec2 p) {
  p = fract(p * vec2(127.1, 311.7) + 19.37);
  p += dot(p, p + 43.21);
  return fract(p.x * p.y);
}

vec2 dryRot2(vec2 p, float ang) {
  float c = cos(ang);
  float s = sin(ang);
  return vec2(p.x * c - p.y * s, p.x * s + p.y * c);
}

float dryNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(dryHash(i), dryHash(i + vec2(1.0, 0.0)), f.x),
    mix(dryHash(i + vec2(0.0, 1.0)), dryHash(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

float sampleDryPaperHeight(
  vec2 worldPos,
  vec2 workUv,
  sampler2DArray surfaceMap,
  sampler2DArray poreMap,
  sampler2D origTex,
  int hasSurface,
  int useHeightmap,
  int heightSource,
  float invScale,
  float biomeMix,
  float allowRotate,
  float scaleSpread,
  float patchMix,
  float coarseness
) {
  // Organic aperiodic fibrous paper tooth (rotated irrational-ratio octaves: zero lattice alignment)
  vec2 gp = worldPos * (0.42 * (0.65 + coarseness * 0.90));
  float toothCoarse = dryNoise(dryRot2(gp * 0.43, 0.41) + vec2(1.7, -3.1));
  float toothRidge = dryNoise(dryRot2(gp * 1.19, 1.08) + vec2(7.3, -4.1));
  float toothFiber = dryNoise(dryRot2(gp * 2.65, -0.67) + vec2(-3.7, 9.2));
  float toothSpark = dryNoise(dryRot2(gp * 3.85, 2.09) + vec2(-5.4, 3.8));
  float grainH = toothCoarse * 0.24 + toothRidge * 0.34 + toothFiber * 0.28 + toothSpark * 0.14;
  grainH = clamp((grainH - 0.5) * 1.32 + 0.5, 0.0, 1.0);

  float h = grainH;
  bool querySurf = (hasSurface == 1) && (useHeightmap == 0 || heightSource != 1);
  if (querySurf) {
    // Domain-warped & dual-angle aperiodic sampling breaks any repeating procedural paper tile grid
    vec2 warpMacro = vec2(
      dryNoise(dryRot2(worldPos * 0.013, 0.37) + vec2(3.1, 8.7)) - 0.5,
      dryNoise(dryRot2(worldPos * 0.013, 1.19) + vec2(14.3, -5.2)) - 0.5
    ) * 54.0;
    vec2 warpMid = vec2(
      dryNoise(dryRot2(worldPos * 0.047, -0.52) + vec2(-9.1, 4.4)) - 0.5,
      dryNoise(dryRot2(worldPos * 0.047, 0.88) + vec2(6.5, 11.8)) - 0.5
    ) * 18.0;
    vec2 wpA = worldPos + warpMacro + warpMid;
    vec2 wpB = dryRot2(worldPos - warpMacro * 0.65, 0.651) * 1.317 + vec2(173.4, -91.8);

    float useSurfH = (useHeightmap == 1 && heightSource != 1) ? 1.0 : 0.0;
    vec4 sA = sampleSurfaceMapBiome(surfaceMap, wpA, invScale, biomeMix, allowRotate, scaleSpread, patchMix);
    vec4 pA = sampleSurfacePoreBiome(poreMap, wpA, invScale, biomeMix, allowRotate, scaleSpread, patchMix);
    float surfA = mix(pA.r, sA.r, mix(0.35, 0.65, useSurfH));

    vec4 sB = sampleSurfaceMapBiome(surfaceMap, wpB, invScale, biomeMix, allowRotate, scaleSpread, patchMix);
    vec4 pB = sampleSurfacePoreBiome(poreMap, wpB, invScale, biomeMix, allowRotate, scaleSpread, patchMix);
    float surfB = mix(pB.r, sB.r, mix(0.35, 0.65, useSurfH));

    float macroBlend = smoothstep(0.22, 0.78, dryNoise(dryRot2(worldPos * 0.011, 0.58) + vec2(4.7, -9.1)));
    float surfH = mix(surfA, surfB, macroBlend);
    // Preserve surface texture character while folding in rich aperiodic organic grain
    h = clamp(mix(grainH, surfH, mix(0.46, 0.64, useSurfH)), 0.0, 1.0);
  }
  if (useHeightmap == 1 && (heightSource == 1 || heightSource == 2)) {
    vec4 orig = texture(origTex, workUv);
    vec3 straightOrig = orig.a > 0.002 ? clamp(orig.rgb / orig.a, 0.0, 1.0) : vec3(0.0);
    float lumOrig = dot(straightOrig, vec3(0.299, 0.587, 0.114));
    float paintH = clamp(orig.a * (0.45 + 0.55 * lumOrig), 0.0, 1.0);
    float layerCov = smoothstep(0.02, 0.35, orig.a);
    if (heightSource == 2) {
      h = mix(h, paintH, layerCov);
    } else {
      h = mix(grainH, paintH, layerCov);
    }
  }
  return clamp(h, 0.0, 1.0);
}
`;

// Instanced Angular Tuft & Dust Particle Stamp Shader (Square & Triangle Cross-Sections + Peak/Valley Heightfield Rule)
const DRY_STAMP_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_quad;  // [-1..1, -1..1]
layout(location = 1) in vec4 a_inst0; // [x0, y0, x1, y1]
layout(location = 2) in vec4 a_inst1; // [halfW, halfH, angleRad, wearFlat]
layout(location = 3) in vec4 a_inst2; // [pressure, gain, shapeMode, seed]

uniform vec4 u_dstRect; // [workX, workY, WORK_SIZE, WORK_SIZE]

out vec2 v_worldPos;
out vec4 v_seg;       // [x0, y0, x1, y1]
out vec4 v_geom;      // [halfW, halfH, angleRad, wearFlat]
out vec4 v_props;     // [pressure, gain, shapeMode, seed]

void main() {
  vec2 p0 = a_inst0.xy;
  vec2 p1 = a_inst0.zw;
  vec2 d = p1 - p0;
  float len = length(d);
  vec2 dir = len > 0.001 ? (d / len) : vec2(cos(a_inst1.z), sin(a_inst1.z));
  vec2 perp = vec2(-dir.y, dir.x);

  float wearExpand = 1.0 + a_inst1.w * 0.45;
  float reach = max(a_inst1.x * wearExpand, a_inst1.y) * 1.45 + 2.0;
  float halfLen = len * 0.5;
  vec2 center = (p0 + p1) * 0.5;
  vec2 worldPos = center + dir * (a_quad.x * (halfLen + reach)) + perp * (a_quad.y * reach);

  v_worldPos = worldPos;
  v_seg = a_inst0;
  v_geom = a_inst1;
  v_props = a_inst2;

  vec2 norm = (worldPos - u_dstRect.xy) / u_dstRect.zw;
  gl_Position = vec4(norm * 2.0 - 1.0, 0.0, 1.0);
}
`;

const DRY_STAMP_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;

in vec2 v_worldPos;
in vec4 v_seg;
in vec4 v_geom;
in vec4 v_props;

uniform vec2 u_workOrigin;
uniform vec2 u_workSize;
uniform sampler2DArray u_surfaceMap;
uniform sampler2DArray u_poreMap;
uniform sampler2D u_orig;
uniform int u_hasSurface;
uniform int u_useHeightmap;
uniform int u_heightSource;
uniform float u_surfaceInvScale;
uniform float u_surfaceBiomeMix;
uniform float u_surfaceAllowRotate;
uniform float u_surfaceScaleSpread;
uniform float u_surfacePatchMix;
uniform float u_coarseness;

uniform float u_waxiness;       // 0 = chalk/charcoal, 0.5 = graphite/pastel, 1 = wax crayon
uniform float u_toothThresh;    // 0..1 peak snag threshold
uniform float u_softness;       // 0..1 hardness/softness (low=8H hard/liny, high=8B soft/rich)
uniform int u_drySubMode;       // 0 = draw, 1 = smudge stump, 2 = dry eraser

uniform int u_hasSelMask;
uniform sampler2D u_selMask;
uniform vec4 u_selMaskRect;

out vec4 outStamp; // [solidDeposit, contactStrength, dustDeposit, shapeCov]

${DRY_HEIGHTFIELD_GLSL}

// Chamfered Square / Chisel Rectangular Cross-Section SDF (NO circles)
float sdChamferBox(vec2 p, vec2 b, float bevel) {
  vec2 d = abs(p) - b + vec2(bevel);
  return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - bevel;
}

// Equilateral / Chiseled Triangular Cross-Section SDF (flat base + worn/flattened apex)
float sdTriangleWedge(vec2 p, float r, float wearFlat) {
  float k = 1.7320508; // sqrt(3)
  float rx = r * (1.0 + wearFlat * 0.52);
  vec2 q = vec2(abs(p.x) / max(0.5, rx), -p.y / max(0.5, r));
  q.x -= 1.0;
  q.y += 1.0 / k;
  if (q.x + k * q.y > 0.0) {
    q = vec2(q.x - k * q.y, -k * q.x - q.y) * 0.5;
  }
  q.x -= clamp(q.x, -2.0, 0.0);
  float triDist = -length(q) * sign(q.y) * r;
  // Worn tip flattening along top vertex
  float apexCut = (-p.y) - r * mix(0.95, 0.38, wearFlat);
  return max(triDist, apexCut);
}

// Crisp Faceted Diamond / Angular Shard SDF for chipping dust & broken chalk
float sdDiamondShard(vec2 p, vec2 b) {
  vec2 q = abs(p) / max(vec2(0.5), b);
  return (q.x + q.y - 1.0) * min(b.x, b.y) * 0.7071;
}

void main() {
  float selA = 1.0;
  if (u_hasSelMask == 1) {
    vec2 mUv = (v_worldPos - u_selMaskRect.xy) / max(u_selMaskRect.zw, vec2(1.0));
    if (mUv.x < 0.0 || mUv.y < 0.0 || mUv.x > 1.0 || mUv.y > 1.0) discard;
    selA = texture(u_selMask, mUv).a;
    if (selA <= 0.002) discard;
  }

  vec2 p0 = v_seg.xy;
  vec2 p1 = v_seg.zw;
  vec2 seg = p1 - p0;
  float segLen2 = dot(seg, seg);
  float t = segLen2 > 0.0001 ? clamp(dot(v_worldPos - p0, seg) / segLen2, 0.0, 1.0) : 0.0;
  vec2 closest = p0 + seg * t;
  vec2 delta = v_worldPos - closest;

  float halfW = max(0.22, v_geom.x);
  float halfH = max(0.22, v_geom.y);
  float angle = v_geom.z;
  float wearFlat = clamp(v_geom.w, 0.0, 1.0);

  float cA = cos(-angle);
  float sA = sin(-angle);
  vec2 localQ = vec2(
    delta.x * cA - delta.y * sA,
    delta.x * sA + delta.y * cA
  );

  int shapeMode = int(v_props.z + 0.5); // 0=square, 1=triangle, 2=diamond/mix, 3=dust shard
  float seed = v_props.w;

  // Rigid stick cross-section flattens slightly with wear
  vec2 effBox = vec2(
    halfW * (1.0 + wearFlat * 0.32),
    halfH * (1.0 - wearFlat * 0.10)
  );

  float sd = 0.0;
  if (shapeMode == 0) {
    float bevel = min(effBox.x, effBox.y) * mix(0.05, 0.20, wearFlat);
    sd = sdChamferBox(localQ, effBox, bevel);
  } else if (shapeMode == 1) {
    sd = sdTriangleWedge(localQ, max(halfW, halfH) * 1.08, wearFlat);
  } else {
    sd = sdDiamondShard(localQ, effBox * 1.12);
  }

  float softSlider = clamp(u_softness, 0.0, 1.0);
  // Doubled softness: 8H (0%) = previous HB (0.50), 8B (100%) = 16B (2.00)
  float softVal = 0.50 + 1.50 * softSlider;
  float wax = clamp(u_waxiness, 0.0, 1.0);
  float press = clamp(v_props.x, 0.02, 1.0);
  float gain = clamp(v_props.y, 0.0, 1.5);

  float crumbleScale = clamp(min(halfW, halfH) * mix(0.28, 0.62, softSlider), 0.08, 2.0);
  float edgeCrumble = (shapeMode == 3)
    ? (dryNoise(v_worldPos * 2.1 + vec2(seed * 13.7, -seed * 7.1)) - 0.5) * min(halfW, halfH) * 0.25
    : (dryNoise(v_worldPos * 1.05 + vec2(seed * 13.7, -seed * 7.1)) - 0.5) * mix(crumbleScale, crumbleScale * 0.25, wax);
  float sdGranular = sd + edgeCrumble;
  // Sub-pixel smooth AA floor prevents 1-bit pixel-art edges; worn tips soften gently as they deplete
  float wearSoft = mix(1.0, 1.38, wearFlat);
  float aaWidth = (shapeMode == 3)
    ? clamp(min(halfW, halfH) * 0.65, 0.34, 0.50)
    : clamp(min(halfW, halfH) * mix(0.60, 0.78, softSlider) * wearSoft, mix(0.72, 0.94, softSlider), mix(1.18, 1.52, softSlider) * wearSoft);
  float edgeCov = smoothstep(aaWidth * 0.65, -aaWidth * 0.65, sdGranular);
  if (edgeCov <= 0.002) discard;

  // Scratchy striation grooves inside contact face (cleaner when hard 8H, more granular when soft 8B)
  float grooveFreq = 1.65 / max(0.8, min(halfW, halfH) * 0.36);
  float groove = 0.88 + 0.12 * sin(localQ.x * grooveFreq + seed * 19.7 + dryNoise(v_worldPos * 0.35) * 2.4);
  float edgeGrain = dryNoise(dryRot2(v_worldPos * 1.25, 0.73) + seed * 11.3);
  float shapeMask = (shapeMode == 3)
    ? edgeCov
    : clamp(edgeCov * mix(mix(0.86, 0.76, softSlider), 1.0, edgeGrain) * groove, 0.0, 1.0);

  vec2 workUv = clamp((v_worldPos - u_workOrigin) / u_workSize, vec2(0.0005), vec2(0.9995));
  float paperH = sampleDryPaperHeight(
    v_worldPos, workUv,
    u_surfaceMap, u_poreMap, u_orig,
    u_hasSurface, u_useHeightmap, u_heightSource,
    u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix, u_coarseness
  );

  // Smooth continuous rotated paper grain & fine fiber tooth (zero integer-grid pixel hashing)
  float microGrain = dryNoise(dryRot2(v_worldPos * 1.55, 0.49) + vec2(seed * 7.1, -seed * 4.3));
  float fineTooth = dryNoise(dryRot2(v_worldPos * 2.45, -1.03) + vec2(seed * 3.1, -seed * 2.7));
  float effH = clamp(paperH * 0.56 + microGrain * 0.28 + fineTooth * 0.16, 0.0, 1.0);
  effH = clamp((effH - 0.5) * mix(1.44, 1.18, wax) + 0.5, 0.0, 1.0);

  if (u_drySubMode == 1) {
    // Blending Stump (Dry Smudge): organic paper-tooth contact + tooth catch / S-GRIP sensitivity
    float toothNorm = clamp(u_toothThresh, 0.0, 1.0);
    float smudgeFloor = mix(0.14, 0.56, toothNorm);
    float toothTex = mix(smudgeFloor, 1.0, effH);
    float gripMod = 0.58 + 0.42 * toothNorm;
    float stumpContact = clamp(shapeMask * (0.36 + 0.64 * press) * toothTex * gripMod * selA, 0.0, 1.0);
    if (stumpContact <= 0.002) discard;
    outStamp = vec4(0.0, stumpContact, 0.0, shapeMask * selA);
    return;
  }

  if (u_drySubMode == 2) {
    // Kneaded / Vinyl Dry Eraser: light touch lifts paper peaks first; heavy pressure lifts valleys cleanly
    float pressCurve = pow(press, 0.80);
    float toothNorm = clamp(u_toothThresh, 0.0, 1.0);
    float eraseReach = clamp(0.18 + 0.56 * pressCurve + 0.28 * toothNorm, 0.0, 1.0);
    float eraseDepth = mix(0.92, 0.04, eraseReach);
    float band = mix(0.10, 0.22, pressCurve);
    float toothLift = smoothstep(eraseDepth - band, eraseDepth + band, effH);
    float fullPressLift = smoothstep(0.55, 0.98, pressCurve);
    float eraseCov = clamp(max(toothLift, fullPressLift * 0.88), 0.0, 1.0);
    float eraseStrength = clamp(shapeMask * gain * (0.28 + 0.72 * pressCurve) * mix(0.32, 1.0, eraseCov) * selA, 0.0, 1.0);
    if (eraseStrength <= 0.002) discard;
    outStamp = vec4(eraseStrength, shapeMask * (0.35 + 0.65 * pressCurve) * selA, 0.0, shapeMask * selA);
    return;
  }

  if (shapeMode == 3) {
    // Shattered Micro-Dust Fleck: crisp fine powder grain resting along paper tooth & crevices
    float grainSpeck = dryNoise(dryRot2(v_worldPos * 2.60, 0.81) + vec2(seed * 23.1, -seed * 17.3));
    float valleyTrap = clamp(1.10 - effH * 0.56, 0.32, 1.0);
    float dustDep = clamp(shapeMask * gain * valleyTrap * (0.48 + 0.52 * grainSpeck) * (0.55 + 0.72 * softVal) * selA, 0.0, 1.0);
    if (dustDep <= 0.004) discard;
    outStamp = vec4(0.0, shapeMask * 0.14 * selA, dustDep, shapeMask * selA);
    return;
  }

  // Probabilistic Heightfield Catch ("height map = I might catch earlier or a bit later, not always on apex/limit")
  float pressCurve = pow(press, 0.82);
  float toothNorm = clamp(u_toothThresh, 0.0, 1.0);
  float effTooth = clamp(
    toothNorm * (0.46 + 0.54 * pressCurve) + max(0.0, pressCurve - 0.30) * 0.18 * toothNorm + min(0.08, softVal * 0.04) * pressCurve * toothNorm,
    0.0,
    1.0
  );

  float chalkDepth = mix(0.95, 0.28, effTooth);
  float waxCrushDepth = mix(0.86, 0.14, effTooth);
  float toolDepth = mix(chalkDepth, waxCrushDepth, wax);

  vec2 segDir = segLen2 > 0.0001 ? normalize(seg) : vec2(cos(angle), sin(angle));
  float clusterShift = dryNoise(dryRot2(v_worldPos * 0.075, 0.61) + vec2(seed * 9.3, -seed * 5.7)) - 0.5;
  float localShift = dryNoise(dryRot2(v_worldPos * 0.44, -1.14) + vec2(-seed * 17.1, seed * 11.9)) - 0.5;
  float bristlePhase = dryNoise(vec2(seed * 37.7, dot(v_worldPos, segDir) * 0.065)) - 0.5;
  float probShift = (clusterShift * 0.52 + localShift * 0.30 + bristlePhase * 0.36) * mix(0.32, 0.15, wax);
  float localDepth = clamp(toolDepth + probShift, 0.04, 0.98);

  float bandSoft = mix(mix(0.068, 0.11, 1.0 - toothNorm * 0.30), 0.15, wax);
  float baseCatch = smoothstep(localDepth - bandSoft, localDepth + bandSoft, effH);
  // Subtle probabilistic micro-chance near the catch threshold so individual ridges skip/catch organically
  float microRoll = dryNoise(dryRot2(v_worldPos * 1.85, 0.89) + vec2(seed * 29.3, 4.1));
  float edgeProb = smoothstep(0.0, 1.0, clamp(baseCatch * 1.18 + (microRoll - 0.5) * 0.36 * (1.0 - wax * 0.65), 0.0, 1.0));
  float peakCatch = mix(baseCatch, baseCatch * (0.42 + 0.58 * edgeProb), 0.72 * (1.0 - wax * 0.6));

  // Only waxy media crushes paste into paper valleys; pure dry charcoal/graphite keeps valleys clean white
  float waxValleyFill = smoothstep(0.32, 1.0, wax);
  float poreScale = waxValleyFill * effTooth * 0.68 * (0.55 + 0.45 * softVal * 0.55);
  float poreFill = pow(press, 1.15) * poreScale;
  float toothMask = clamp(max(peakCatch, poreFill * smoothstep(0.18, 0.86, effH + 0.06)), 0.0, 1.0);

  float pressLoad = mix(0.32, 1.0, pow(press, 0.76)) * clamp(0.24 + 1.21 * pow(softVal, 0.85), 0.65, 2.45);
  float deposit = clamp(shapeMask * toothMask * gain * pressLoad * mix(1.0, 1.15, wax) * selA, 0.0, 1.0);
  // Contact propagates where material catches/drags so longitudinal smudge can smear dark catch smoothly into wear
  float contact = clamp(shapeMask * (0.30 + 0.70 * press) * mix(clamp(toothMask * 1.40 + 0.14 * toothNorm * clamp(gain * 1.2, 0.0, 1.0), 0.0, 1.0), 1.0, waxValleyFill) * selA, 0.0, 1.0);

  if (deposit <= 0.002 && contact <= 0.002) discard;
  outStamp = vec4(deposit, contact, 0.0, shapeMask * selA);
}
`;

// Dry Smudge + Velocity Knock-Away + Opaque Micro-Fragment Sub-Pixel Masking & Layer Displacement
const DRY_APPLY_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;
in vec2 v_uv;

uniform sampler2D u_simPrev;
uniform sampler2D u_stamp;
uniform sampler2D u_joinCap;
uniform sampler2D u_orig;
uniform sampler2DArray u_surfaceMap;
uniform sampler2DArray u_poreMap;

uniform int u_hasJoinCap;
uniform vec2 u_workOrigin;
uniform vec2 u_workSize;
uniform vec4 u_uvClamp;

uniform int u_hasSurface;
uniform int u_useHeightmap;
uniform int u_heightSource;
uniform float u_surfaceInvScale;
uniform float u_surfaceBiomeMix;
uniform float u_surfaceAllowRotate;
uniform float u_surfaceScaleSpread;
uniform float u_surfacePatchMix;
uniform float u_coarseness;

uniform vec3 u_color;         // straight RGB pigment color [0..1]
uniform float u_waxiness;     // 0..1
uniform float u_knockAway;    // 0..1 physical ridge knock-away displacement
uniform float u_smudgeAmt;    // 0..1 velocity smudge / burnish into valleys
uniform float u_pigmentLoad;  // 0..1 softness (2H hard .. 2B soft)
uniform vec2 u_brushVel;      // world stroke velocity vector
uniform int u_alphaLock;
uniform int u_physicalMix;
uniform int u_drySubMode;       // 0 = draw, 1 = smudge stump, 2 = dry eraser

uniform sampler2D u_stumpTex;   // 64x64 carried dry pigment on finger/blending stump
uniform vec2 u_segP0;           // start center of batch in world px
uniform vec2 u_segP1;           // end center of batch in world px
uniform float u_brushRadius;    // half brush size in world px
uniform float u_brushRot;       // rotation angle rad
uniform float u_stepPress;      // current pressure [0..1]

uniform int u_hasSelMask;
uniform sampler2D u_selMask;
uniform vec4 u_selMaskRect;

${GLSL_RYB_MIX}
${DRY_HEIGHTFIELD_GLSL}

out vec4 outSim;

float selMaskAlpha(vec2 wp) {
  if (u_hasSelMask == 0) return 1.0;
  vec2 mUv = (wp - u_selMaskRect.xy) / max(u_selMaskRect.zw, vec2(1.0));
  if (mUv.x < 0.0 || mUv.y < 0.0 || mUv.x > 1.0 || mUv.y > 1.0) return 0.0;
  return texture(u_selMask, mUv).a;
}

void dryAccumTap(vec2 wp, float weight, vec2 invWork, inout vec4 accum, inout float totalW) {
  if (selMaskAlpha(wp) > 0.01) {
    vec2 uv = clamp((wp - u_workOrigin) * invWork, u_uvClamp.xy, u_uvClamp.zw);
    accum += texture(u_simPrev, uv) * weight;
    totalW += weight;
  }
}

vec4 dryBlendSmudgeToAlpha(vec4 sim, vec3 sCol, float srcA, float outA, float smW, int physicalMix) {
  vec3 dCol = sim.a > 0.002 ? clamp(sim.rgb / sim.a, 0.0, 1.0) : sCol;
  float colMix = sim.a > 0.002
    ? smW * clamp(srcA / max(sim.a * 1.15 + srcA, 0.001), 0.06, 0.80)
    : 1.0;
  vec3 mx = mixPaintCol(dCol, sCol, colMix, physicalMix);
  return vec4(clamp(mx, 0.0, 1.0) * outA, outA);
}

void main() {
  vec4 sim = texture(u_simPrev, v_uv);
  vec4 origSim = sim;
  vec4 st = texture(u_stamp, v_uv); // r=solidDeposit, g=contact, b=dustDeposit, a=shapeMask

  // Subtract previous batch's exact end-cap overlap so continuous strokes NEVER leave periodic join dots
  if (u_hasJoinCap == 1) {
    vec4 jc = texture(u_joinCap, v_uv);
    st.r = max(0.0, st.r - jc.r);
    st.g = max(0.0, st.g - jc.g);
    st.a = max(0.0, st.a - jc.a);
  }

  if (st.r <= 0.001 && st.g <= 0.001 && st.b <= 0.001) {
    outSim = sim;
    return;
  }

  vec2 worldPos = u_workOrigin + gl_FragCoord.xy;
  float selA = selMaskAlpha(worldPos);
  if (selA <= 0.004) {
    outSim = sim;
    return;
  }

  float velLen = length(u_brushVel);

  if (u_drySubMode == 2) {
    // Dry Eraser: lifts pigment cleanly off paper tooth while preserving hue ratios
    if (u_alphaLock == 0 && sim.a > 0.001 && st.r > 0.002) {
      float lift = clamp(st.r * (0.76 + 0.24 * clamp(velLen * 0.05, 0.0, 1.0)), 0.0, 0.96);
      float nextA = max(0.0, sim.a * (1.0 - lift * 0.72) - lift * 0.06);
      if (nextA <= 0.002) {
        sim = vec4(0.0);
      } else {
        sim = vec4(clamp(sim.rgb * (nextA / sim.a), 0.0, nextA), nextA);
      }
    }
    sim = clamp(mix(origSim, sim, selA), 0.0, 1.0);
    sim.rgb = min(sim.rgb, vec3(sim.a));
    outSim = sim;
    return;
  }

  float effSmudge = clamp(u_smudgeAmt, 0.0, 1.0);
  bool doSmudge = (effSmudge > 0.004 && (velLen > 0.01 || u_drySubMode == 1) && (st.g > 0.008 || st.b > 0.008 || st.r > 0.008));
  bool doKnock = (u_drySubMode == 0 && u_knockAway > 0.002 && sim.a > 0.002 && u_alphaLock == 0);

  float softSlider = clamp(u_pigmentLoad, 0.0, 1.0);
  float softVal = 0.50 + 1.50 * softSlider;
  float solidSoft = clamp(0.26 + 0.74 * pow(softVal, 0.78), 0.55, 1.75);
  float dustSoft = clamp(0.24 + 0.76 * softVal, 0.55, 1.75);
  float solidAmt = st.r * solidSoft;
  float dustAmt = st.b * dustSoft * 0.86;
  float totalDep = (u_drySubMode == 0)
    ? clamp(max(solidAmt, solidAmt + dustAmt * (1.0 - min(1.0, solidAmt))), 0.0, 1.0)
    : 0.0;

  if (!doSmudge && u_drySubMode == 1) {
    sim = clamp(sim, 0.0, 1.0);
    sim.rgb = min(sim.rgb, vec3(sim.a));
    outSim = sim;
    return;
  }

  if (!doSmudge && !doKnock && totalDep <= 0.002) {
    outSim = sim;
    return;
  }

  float paperH = sampleDryPaperHeight(
    worldPos, v_uv,
    u_surfaceMap, u_poreMap, u_orig,
    u_hasSurface, u_useHeightmap, u_heightSource,
    u_surfaceInvScale, u_surfaceBiomeMix, u_surfaceAllowRotate, u_surfaceScaleSpread, u_surfacePatchMix, u_coarseness
  );

  // 1. Continuous Longitudinal Velocity-Aligned Dry Smudge + Mass-Respecting Carry Reservoir
  if (doSmudge) {
    vec2 invWork = 1.0 / u_workSize;
    vec4 tapAccum = vec4(0.0);
    float tapW = 0.0;

    if (velLen > 0.01) {
      vec2 dir = u_brushVel / velLen;
      vec2 perp = vec2(-dir.y, dir.x);
      float reach = clamp(3.0 + min(velLen, 26.0) * 0.68, 3.0, 20.0) * (0.42 + 0.85 * effSmudge);
      float fanW = reach * (0.14 + 0.14 * effSmudge);

      dryAccumTap(worldPos - dir * (reach * 0.18), 0.28, invWork, tapAccum, tapW);
      dryAccumTap(worldPos - dir * (reach * 0.38), 0.22, invWork, tapAccum, tapW);
      dryAccumTap(worldPos - dir * (reach * 0.62), 0.14, invWork, tapAccum, tapW);
      dryAccumTap(worldPos - dir * (reach * 0.88), 0.09, invWork, tapAccum, tapW);
      dryAccumTap(worldPos - dir * reach, 0.05, invWork, tapAccum, tapW);
      dryAccumTap(worldPos - dir * (reach * 0.44) + perp * fanW, 0.11, invWork, tapAccum, tapW);
      dryAccumTap(worldPos - dir * (reach * 0.44) - perp * fanW, 0.11, invWork, tapAccum, tapW);
    } else {
      float radTap = 1.8 + effSmudge * 1.4;
      dryAccumTap(worldPos + vec2(radTap, 0.0), 0.25, invWork, tapAccum, tapW);
      dryAccumTap(worldPos - vec2(radTap, 0.0), 0.25, invWork, tapAccum, tapW);
      dryAccumTap(worldPos + vec2(0.0, radTap), 0.25, invWork, tapAccum, tapW);
      dryAccumTap(worldPos - vec2(0.0, radTap), 0.25, invWork, tapAccum, tapW);
    }

    vec4 smeared = tapW > 0.01 ? (tapAccum / tapW) : vec4(0.0);
    vec4 carry = vec4(0.0);
    if (u_drySubMode == 1) {
      vec2 segV = u_segP1 - u_segP0;
      float segL2 = dot(segV, segV);
      float segT = segL2 > 0.0001 ? clamp(dot(worldPos - u_segP0, segV) / segL2, 0.0, 1.0) : 1.0;
      vec2 brushCenter = u_segP0 + segV * segT;
      vec2 rel = (worldPos - brushCenter) / max(1.0, u_brushRadius);
      float cR = cos(-u_brushRot);
      float sR = sin(-u_brushRot);
      vec2 localNorm = vec2(rel.x * cR - rel.y * sR, rel.x * sR + rel.y * cR);
      vec2 stumpUv = localNorm * 0.46 + 0.5;
      if (stumpUv.x >= 0.0 && stumpUv.x <= 1.0 && stumpUv.y >= 0.0 && stumpUv.y <= 1.0) {
        carry = texture(u_stumpTex, stumpUv);
      }
    }

    vec4 dragSrc = smeared;
    if (u_drySubMode == 1) {
      if (carry.a > 0.004 && smeared.a > 0.004) {
        vec3 smCol = clamp(smeared.rgb / smeared.a, 0.0, 1.0);
        vec3 caCol = clamp(carry.rgb / carry.a, 0.0, 1.0);
        float blendT = clamp(0.32 + 0.42 * (carry.a / (carry.a + smeared.a)), 0.20, 0.72);
        vec3 mCol = mixPaintCol(smCol, caCol, blendT, u_physicalMix);
        float mA = max(smeared.a, mix(smeared.a, carry.a, blendT));
        dragSrc = vec4(clamp(mCol, 0.0, 1.0) * mA, mA);
      } else if (carry.a > 0.004) {
        dragSrc = carry;
      }
    }

    float valleyRecv = (u_drySubMode == 1)
      ? mix(smoothstep(0.08, 0.78, paperH), 1.0, 0.16 + 0.36 * clamp(u_stepPress, 0.05, 1.0))
      : mix(1.0, 0.54, paperH * (1.0 - u_waxiness * 0.55));
    float activeContact = max(st.g, max(st.r, st.b * 0.7));
    float pressScale = mix(0.68, 1.0, clamp(u_stepPress, 0.05, 1.0));

    if (u_drySubMode == 1) {
      float localR = mix(1.8, 5.2, effSmudge);
      vec4 localSum = sim * 0.36;
      float localW = 0.36;
      dryAccumTap(worldPos + vec2(localR, 0.0), 0.16, invWork, localSum, localW);
      dryAccumTap(worldPos - vec2(localR, 0.0), 0.16, invWork, localSum, localW);
      dryAccumTap(worldPos + vec2(0.0, localR), 0.16, invWork, localSum, localW);
      dryAccumTap(worldPos - vec2(0.0, localR), 0.16, invWork, localSum, localW);

      vec4 localAvg = localSum / max(localW, 0.001);
      vec4 effSrc = (dragSrc.a > 0.006) ? dragSrc : localAvg;
      float srcAvail = smoothstep(0.006, 0.10, max(dragSrc.a, localAvg.a));
      if (srcAvail > 0.002 && effSrc.a > 0.004) {
        float smW = clamp(pow(effSmudge, 0.72) * 0.84 * (0.35 + 0.65 * activeContact) * valleyRecv * srcAvail, 0.0, 0.86);
        vec3 sCol = clamp(effSrc.rgb / max(effSrc.a, 0.004), 0.0, 1.0);
        if (u_alphaLock == 1) {
          if (sim.a > 0.002) {
            sim = dryBlendSmudgeToAlpha(sim, sCol, effSrc.a, sim.a, smW, u_physicalMix);
          }
        } else {
          float targetDragA = dragSrc.a * pressScale;
          float depositTarget = max(targetDragA, localAvg.a * 0.92);
          float outA = sim.a;
          if (sim.a < depositTarget) {
            outA = mix(sim.a, depositTarget, smW * 0.80);
          } else {
            float eqA = max(localAvg.a, targetDragA);
            outA = (sim.a > eqA)
              ? mix(sim.a, eqA, clamp(smW * 0.50, 0.0, 0.52))
              : sim.a;
          }
          sim = dryBlendSmudgeToAlpha(sim, sCol, effSrc.a, outA, smW, u_physicalMix);
        }
      }
    } else {
      float srcAvail = smoothstep(0.006, 0.10, dragSrc.a);
      if (srcAvail > 0.002) {
        float smW = clamp(pow(effSmudge, 0.72) * 0.84 * (0.35 + 0.65 * activeContact) * valleyRecv * srcAvail, 0.0, 0.86);
        vec3 sCol = clamp(dragSrc.rgb / max(dragSrc.a, 0.004), 0.0, 1.0);
        if (u_alphaLock == 1) {
          if (sim.a > 0.002) {
            sim = dryBlendSmudgeToAlpha(sim, sCol, dragSrc.a, sim.a, smW, u_physicalMix);
          }
        } else {
          float outA = max(sim.a, mix(sim.a, dragSrc.a, smW * 0.92));
          sim = dryBlendSmudgeToAlpha(sim, sCol, dragSrc.a, outA, smW, u_physicalMix);
        }
      }
    }
  }

  if (u_drySubMode == 1) {
    sim = clamp(mix(origSim, sim, selA), 0.0, 1.0);
    sim.rgb = min(sim.rgb, vec3(sim.a));
    outSim = sim;
    return;
  }

  // 2. Velocity & Pressure Physical Layer Displacement (Knock-Away)
  float knockDisplace = 0.0;
  if (doKnock) {
    vec3 dstStraight = clamp(sim.rgb / sim.a, 0.0, 1.0);
    float colDiff = length(dstStraight - u_color);
    float diffGate = smoothstep(0.14, 0.72, colDiff);
    float ridgeExposure = smoothstep(0.24, 0.88, paperH);
    float velBoost = 0.16 + 1.30 * clamp(velLen * 0.055, 0.0, 1.0);
    knockDisplace = clamp(
      u_knockAway * st.g * velBoost * (0.38 + 0.62 * ridgeExposure) * (1.0 - u_waxiness * 0.50) * diffGate,
      0.0,
      0.85
    );
  }

  // 3. Opaque Micro-Fragment Sub-Pixel Masking & Physical Layer Displacement
  if (totalDep > 0.002) {
    float microOcc = mix(0.86, 1.02, paperH);
    vec3 pigCol = clamp(u_color * mix(microOcc, 1.0, u_waxiness * 0.65), 0.0, 1.0);

    if (u_waxiness > 0.12) {
      float pLum = dot(pigCol, vec3(0.299, 0.587, 0.114));
      vec3 satBoost = clamp(mix(vec3(pLum), pigCol, 1.0 + u_waxiness * 0.16 * totalDep), 0.0, 1.0);
      pigCol = mix(pigCol, satBoost, u_waxiness * 0.75);
    }

    float subGrain = dryNoise(dryRot2(worldPos * 2.40, 0.62) + vec2(paperH * 1.7, -paperH * 1.3));
    float fragDensity = clamp(0.20 + 0.94 * pow(softVal, 0.78), 0.60, 2.05) * mix(0.95, 1.22, u_waxiness);
    float fragCov = clamp(totalDep * fragDensity * mix(0.86, 1.18, subGrain), 0.0, 0.99);

    vec3 baseStraight = sim.a > 0.002 ? clamp(sim.rgb / sim.a, 0.0, 1.0) : pigCol;
    float velFactor = clamp(velLen * 0.06, 0.0, 1.0);
    float displaceBoost = clamp(st.g * (0.55 + 0.45 * velFactor) + knockDisplace * 0.55, 0.25, 1.0);
    float outA = clamp(sim.a + fragCov * (1.0 - sim.a), 0.0, 1.0);

    // Physical layer displacement: new opaque fragments + knock-away replace underlying color directly
    float replaceW = sim.a > 0.002
      ? clamp((fragCov / max(outA, 0.001)) * mix(0.92, 1.55, displaceBoost), 0.0, 1.0)
      : 1.0;

    vec3 placedCol = (u_physicalMix == 1 && sim.a > 0.002 && u_waxiness > 0.35)
      ? mixPaintCol(baseStraight, pigCol, replaceW, 1)
      : mix(baseStraight, pigCol, replaceW);

    if (u_alphaLock == 1) {
      if (sim.a > 0.002) {
        vec3 lockCol = mix(baseStraight, placedCol, clamp(fragCov * 1.15, 0.0, 1.0));
        sim = vec4(clamp(lockCol, 0.0, 1.0) * sim.a, sim.a);
      }
    } else {
      sim = vec4(clamp(placedCol, 0.0, 1.0) * outA, outA);
    }
  }

  sim = clamp(mix(origSim, sim, selA), 0.0, 1.0);
  sim.rgb = min(sim.rgb, vec3(sim.a));
  outSim = sim;
}
`;

// Live chunk composite honoring alphaLock
const DRY_COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_orig;
uniform sampler2D u_sim;
uniform int u_alphaLock;
out vec4 outColor;
void main() {
  vec4 orig = texture(u_orig, v_uv);
  vec4 sim = texture(u_sim, v_uv);
  if (u_alphaLock == 1) {
    if (orig.a <= 0.001) {
      outColor = vec4(0.0);
    } else {
      vec3 c = sim.a > 0.001 ? clamp(sim.rgb / sim.a, 0.0, 1.0) : vec3(0.0);
      outColor = vec4(c * orig.a, orig.a);
    }
  } else {
    outColor = clamp(sim, 0.0, 1.0);
  }
}
`;

// Unpremultiply to straight RGBA8 for Canvas2D chunk commit
const DRY_COMMIT_UNPREMULT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_sim;
out vec4 outColor;
void main() {
  vec4 s = texture(u_sim, v_uv);
  if (s.a <= 0.001) {
    outColor = vec4(0.0);
    return;
  }
  outColor = vec4(clamp(s.rgb / s.a, 0.0, 1.0), clamp(s.a, 0.0, 1.0));
}
`;

// 64x64 Finger / Blending-Stump Pickup & Long-Distance Carry Reservoir Update Shader
const DRY_STUMP_UPDATE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_stumpPrev;
uniform sampler2D u_simBefore;
uniform vec2 u_workOrigin;
uniform vec2 u_workSize;
uniform vec4 u_boxBounds;       // [workX, workY, workX + boxW, workY + boxH]
uniform vec2 u_segP0;
uniform vec2 u_segP1;
uniform float u_brushRadius;
uniform float u_brushRot;
uniform float u_stepDist;
uniform float u_stepPress;
uniform float u_waxiness;
uniform float u_smudgeAmt;
uniform int u_physicalMix;

uniform int u_hasSelMask;
uniform sampler2D u_selMask;
uniform vec4 u_selMaskRect;

${GLSL_RYB_MIX}

out vec4 outStump;

bool isWorldInSel(vec2 wp) {
  if (u_hasSelMask == 0) return true;
  vec2 mUv = (wp - u_selMaskRect.xy) / max(u_selMaskRect.zw, vec2(1.0));
  if (mUv.x < 0.0 || mUv.y < 0.0 || mUv.x > 1.0 || mUv.y > 1.0) return false;
  return texture(u_selMask, mUv).a >= 0.5;
}

vec4 sampleCanvasAtWorld(vec2 wp) {
  if (wp.x < u_boxBounds.x || wp.y < u_boxBounds.y || wp.x > u_boxBounds.z || wp.y > u_boxBounds.w) {
    return vec4(0.0);
  }
  if (!isWorldInSel(wp)) return vec4(0.0);
  vec2 uv = clamp((wp - u_workOrigin) / u_workSize, vec2(0.5) / u_workSize, (u_boxBounds.zw - u_boxBounds.xy - vec2(0.5)) / u_workSize);
  return texture(u_simBefore, uv);
}

void main() {
  vec2 localNorm = (v_uv - 0.5) / 0.46;
  float radDist = length(localNorm);
  if (radDist > 1.12) {
    outStump = vec4(0.0);
    return;
  }

  float smudgeStr = clamp(u_smudgeAmt, 0.0, 1.0);
  if (smudgeStr <= 0.004) {
    outStump = vec4(0.0);
    return;
  }

  // Gentle internal fingertip diffusion (keeps bristle streaks crisp without blurring into mush)
  vec4 center = texture(u_stumpPrev, v_uv);
  float texStep = 1.0 / 64.0;
  vec4 n0 = texture(u_stumpPrev, clamp(v_uv + vec2(texStep, 0.0), 0.0, 1.0));
  vec4 n1 = texture(u_stumpPrev, clamp(v_uv - vec2(texStep, 0.0), 0.0, 1.0));
  vec4 n2 = texture(u_stumpPrev, clamp(v_uv + vec2(0.0, texStep), 0.0, 1.0));
  vec4 n3 = texture(u_stumpPrev, clamp(v_uv - vec2(0.0, texStep), 0.0, 1.0));
  vec4 diffAcc = center * 0.82;
  float diffW = 0.82;
  if (n0.a > 0.004) { diffAcc += n0 * 0.045; diffW += 0.045; }
  if (n1.a > 0.004) { diffAcc += n1 * 0.045; diffW += 0.045; }
  if (n2.a > 0.004) { diffAcc += n2 * 0.045; diffW += 0.045; }
  if (n3.a > 0.004) { diffAcc += n3 * 0.045; diffW += 0.045; }
  vec4 prevStump = diffAcc / max(diffW, 0.001);

  float cR = cos(u_brushRot);
  float sR = sin(u_brushRot);
  vec2 worldOff = vec2(localNorm.x * cR - localNorm.y * sR, localNorm.x * sR + localNorm.y * cR) * max(1.0, u_brushRadius);

  // Sample leading edge of step + midpoint so fast strokes never skip thin lines
  vec4 cLead = sampleCanvasAtWorld(u_segP1 + worldOff);
  vec4 cSample = cLead;
  if (u_stepDist > 1.5) {
    vec4 cMid = sampleCanvasAtWorld(mix(u_segP0, u_segP1, 0.55) + worldOff);
    if (cMid.a > cLead.a) cSample = cMid;
  }

  float stepFrac = clamp(u_stepDist / max(10.0, u_brushRadius), 0.0, 2.0);
  float touchStep = max(stepFrac, 0.22);

  // DRY SMUDGE strength directly dictates how much material is picked up from the canvas
  float pressNorm = clamp(u_stepPress, 0.05, 1.0);
  float pickupScale = mix(0.08, 0.94, pow(smudgeStr, 0.85)) * (0.45 + 0.55 * pressNorm) * (1.0 - u_waxiness * 0.52);
  float canvasPoolA = cSample.a * pickupScale;

  vec3 prevCol = prevStump.a > 0.004 ? clamp(prevStump.rgb / prevStump.a, 0.0, 1.0) : vec3(0.0);
  vec3 srcCol = cSample.a > 0.004 ? clamp(cSample.rgb / cSample.a, 0.0, 1.0) : prevCol;

  float nextA = prevStump.a;
  if (canvasPoolA > prevStump.a + 0.002) {
    // Canvas has more available pigment than the stump: pick up proportional to DRY SMUDGE strength
    float pickupRate = clamp(touchStep * (0.36 + 0.54 * smudgeStr), 0.12, 0.84);
    nextA = mix(prevStump.a, canvasPoolA, pickupRate);
  } else {
    // Stump carries more than underlying paper (clean paper OR looping over lighter smudge):
    // transfer carried pigment onto paper and deplete cleanly so it runs out over distance
    float spendRate = clamp(stepFrac * (0.20 + 0.08 * pressNorm + 0.08 * u_waxiness), 0.0, 0.45);
    float frictionLoss = stepFrac * 0.013;
    nextA = max(0.0, mix(prevStump.a, canvasPoolA, spendRate) - frictionLoss);
  }

  if (nextA <= 0.003) {
    outStump = vec4(0.0);
    return;
  }

  vec3 nextCol = prevCol;
  if (cSample.a > 0.012) {
    float colW = prevStump.a > 0.004
      ? clamp(touchStep * (0.22 + 0.48 * smudgeStr) * (cSample.a / max(prevStump.a * 0.65 + cSample.a, 0.01)), 0.04, 0.90)
      : 1.0;
    nextCol = mixPaintCol(prevCol, srcCol, colW, u_physicalMix);
  }
  outStump = vec4(clamp(nextCol, 0.0, 1.0) * nextA, nextA);
}
`;

const _colorCache = new Map();
function parseRgb01(colorStr) {
  if (!colorStr || typeof colorStr !== 'string') return [0.08, 0.08, 0.08];
  const cached = _colorCache.get(colorStr);
  if (cached) return cached;
  const s = colorStr.trim();
  let r = 0.08, g = 0.08, b = 0.08;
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
  if (_colorCache.size > 512) _colorCache.clear();
  const res = [r, g, b];
  _colorCache.set(colorStr, res);
  return res;
}

export class GpuDryBrushSolver {
  constructor(gpuRenderer, opts = {}) {
    this.gpuRenderer = gpuRenderer;
    this.gl = gpuRenderer.gl;
    this.ready = false;
    this._resourcesReady = false;
    this._pipelinesWarmed = false;
    this._pendingProgs = new Map();
    this._initPromise = null;
    this.useFloat = false;
    this.active = false;

    this.activeTiles = new Map();
    this.tilePool = [];
    this.touchedChunks = new Map();
    this.prevEndCapData = new Float32Array(64 * FLOATS_PER_SEG);
    this.prevEndCapCount = 0;

    this.curSimIdx = 0;
    this.curStumpIdx = 0;
    this.instanceCap = INITIAL_SEG_CAP;
    this._activeSegData = new Float32Array(INITIAL_SEG_CAP * FLOATS_PER_SEG);
    this._subSegData = new Float32Array(INITIAL_SEG_CAP * FLOATS_PER_SEG);
    this._prewarmSeg = new Float32Array(FLOATS_PER_SEG);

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
        label: 'DryBrush:rectMap',
        tier: 'core',
        uniforms: ['u_srcRect', 'u_dstRect', 'u_uvSubRect', 'u_tex']
      },
      {
        prop: 'progStamp',
        locsProp: 'stampLocs',
        vs: DRY_STAMP_VS,
        fs: DRY_STAMP_FS,
        label: 'DryBrush:stamp',
        tier: 'core',
        uniforms: [
          'u_dstRect', 'u_workOrigin', 'u_workSize',
          'u_surfaceMap', 'u_poreMap', 'u_orig',
          'u_hasSurface', 'u_useHeightmap', 'u_heightSource',
          'u_surfaceInvScale', 'u_surfaceBiomeMix', 'u_surfaceAllowRotate', 'u_surfaceScaleSpread', 'u_surfacePatchMix',
          'u_surfaceSeed', 'u_surfaceDebrisOffMask',
          'u_coarseness', 'u_waxiness', 'u_toothThresh', 'u_softness', 'u_drySubMode',
          'u_hasSelMask', 'u_selMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progApply',
        locsProp: 'applyLocs',
        vs: QUAD_UNIT_VS,
        fs: DRY_APPLY_FS,
        label: 'DryBrush:apply',
        tier: 'core',
        uniforms: [
          'u_simPrev', 'u_stamp', 'u_joinCap', 'u_hasJoinCap', 'u_orig', 'u_surfaceMap', 'u_poreMap',
          'u_workOrigin', 'u_workSize', 'u_uvClamp',
          'u_hasSurface', 'u_useHeightmap', 'u_heightSource',
          'u_surfaceInvScale', 'u_surfaceBiomeMix', 'u_surfaceAllowRotate', 'u_surfaceScaleSpread', 'u_surfacePatchMix',
          'u_surfaceSeed', 'u_surfaceDebrisOffMask',
          'u_coarseness', 'u_color', 'u_waxiness', 'u_knockAway', 'u_smudgeAmt', 'u_pigmentLoad',
          'u_brushVel', 'u_alphaLock', 'u_physicalMix', 'u_drySubMode',
          'u_stumpTex', 'u_segP0', 'u_segP1', 'u_brushRadius', 'u_brushRot', 'u_stepPress',
          'u_hasSelMask', 'u_selMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progStumpUpdate',
        locsProp: 'stumpUpdateLocs',
        vs: QUAD_UNIT_VS,
        fs: DRY_STUMP_UPDATE_FS,
        label: 'DryBrush:stumpUpdate',
        tier: 'core',
        uniforms: [
          'u_stumpPrev', 'u_simBefore', 'u_workOrigin', 'u_workSize', 'u_boxBounds',
          'u_segP0', 'u_segP1', 'u_brushRadius', 'u_brushRot',
          'u_stepDist', 'u_stepPress', 'u_waxiness', 'u_smudgeAmt', 'u_physicalMix',
          'u_hasSelMask', 'u_selMask', 'u_selMaskRect'
        ]
      },
      {
        prop: 'progComposite',
        locsProp: 'compLocs',
        vs: QUAD_UNIT_VS,
        fs: DRY_COMPOSITE_FS,
        label: 'DryBrush:composite',
        tier: 'core',
        uniforms: ['u_orig', 'u_sim', 'u_alphaLock']
      },
      {
        prop: 'progCommitUnpremult',
        locsProp: 'commitLocs',
        vs: QUAD_UNIT_VS,
        fs: DRY_COMMIT_UNPREMULT_FS,
        label: 'DryBrush:commitUnpremult',
        tier: 'core',
        uniforms: ['u_sim']
      }
    ];
    return this._programSpecs;
  }

  _makeTexFBO(w, h, useFloat = false, linear = true) {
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

  _makeDummyTex() {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.RGBA, 2, 2, 0, gl.RGBA, gl.UNSIGNED_BYTE,
      new Uint8Array([128, 128, 128, 255, 128, 128, 128, 255, 128, 128, 128, 255, 128, 128, 128, 255])
    );
    return tex;
  }

  _initResources() {
    if (this._resourcesReady) return true;
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return false;

    const hasColorFloat = !!gl.getExtension('EXT_color_buffer_float');
    const hasHalfFloat = hasColorFloat || !!gl.getExtension('EXT_color_buffer_half_float');
    gl.getExtension('EXT_float_blend');
    let useFloat = false;
    if (hasHalfFloat) {
      const probe = this._makeTexFBO(4, 4, true, true);
      if (probe) {
        useFloat = true;
        gl.deleteFramebuffer(probe.fbo);
        gl.deleteTexture(probe.tex);
      }
    }
    this.useFloat = useFloat;

    this.workOrig = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workSimA = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workSimB = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workStamp = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workJoinCap = this._makeTexFBO(WORK_SIZE, WORK_SIZE, useFloat, true);
    this.workOut = this._makeTexFBO(WORK_SIZE, WORK_SIZE, false, true);
    this.stumpTexA = this._makeTexFBO(STUMP_SIZE, STUMP_SIZE, useFloat, true);
    this.stumpTexB = this._makeTexFBO(STUMP_SIZE, STUMP_SIZE, useFloat, true);
    this.tileCommitStraight = this._makeTexFBO(TILE_SIZE, TILE_SIZE, false, false);
    this.chunkBlitFbo = gl.createFramebuffer();
    this.dummyTex = this._makeDummyTex();

    if (
      !this.workOrig ||
      !this.workSimA ||
      !this.workSimB ||
      !this.workStamp ||
      !this.workJoinCap ||
      !this.workOut ||
      !this.stumpTexA ||
      !this.stumpTexB ||
      !this.tileCommitStraight ||
      !this.chunkBlitFbo ||
      !this.dummyTex
    ) {
      this.dispose();
      return false;
    }

    // Instanced VAO for angular tuft segments
    this.stampVao = gl.createVertexArray();
    gl.bindVertexArray(this.stampVao);

    this.stampQuadVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.stampQuadVbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);

    this.stampInstVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.instanceCap * FLOATS_PER_SEG * 4, gl.DYNAMIC_DRAW);

    const stride = FLOATS_PER_SEG * 4;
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

    // Pre-warm 4 pooled tiles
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

  _srcSim() { return this.curSimIdx === 0 ? this.workSimA : this.workSimB; }
  _dstSim() { return this.curSimIdx === 0 ? this.workSimB : this.workSimA; }
  _swapSim() { this.curSimIdx = 1 - this.curSimIdx; }
  _srcStump() { return this.curStumpIdx === 0 ? this.stumpTexA : this.stumpTexB; }
  _dstStump() { return this.curStumpIdx === 0 ? this.stumpTexB : this.stumpTexA; }
  _swapStump() { this.curStumpIdx = 1 - this.curStumpIdx; }

  _ensureInstanceCapacity(count) {
    if (count <= this.instanceCap) return;
    let nextCap = this.instanceCap;
    while (nextCap < count) nextCap *= 2;
    this.instanceCap = nextCap;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, nextCap * FLOATS_PER_SEG * 4, gl.DYNAMIC_DRAW);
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

  _allocTileGpu() {
    const orig = this._makeTexFBO(TILE_SIZE, TILE_SIZE, this.useFloat, true);
    const sim = this._makeTexFBO(TILE_SIZE, TILE_SIZE, this.useFloat, true);
    if (!orig || !sim) {
      const gl = this.gl;
      if (orig) { gl.deleteFramebuffer(orig.fbo); gl.deleteTexture(orig.tex); }
      if (sim) { gl.deleteFramebuffer(sim.fbo); gl.deleteTexture(sim.tex); }
      return null;
    }
    return {
      orig, sim,
      tx: 0, ty: 0, wx: 0, wy: 0,
      dirty: false, minX: TILE_SIZE, minY: TILE_SIZE, maxX: 0, maxY: 0
    };
  }

  _destroyTileGpu(t) {
    if (!t || !this.gl) return;
    const gl = this.gl;
    if (t.orig) {
      if (t.orig.fbo) gl.deleteFramebuffer(t.orig.fbo);
      if (t.orig.tex) gl.deleteTexture(t.orig.tex);
    }
    if (t.sim) {
      if (t.sim.fbo) gl.deleteFramebuffer(t.sim.fbo);
      if (t.sim.tex) gl.deleteTexture(t.sim.tex);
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

  _resolveSurfaceState(engine) {
    const gl = this.gl;
    const surfMgr = engine ? engine.surfaceManager : null;
    const sp = surfMgr ? surfMgr.getSumiPhysicsParams() : null;
    const hasSurface = !!(sp && sp.active);
    let mapTex = null;
    let poreTex = null;
    if (hasSurface) {
      const texes = surfMgr.ensureGpuTextures(gl);
      mapTex = texes.mapTex;
      poreTex = texes.poreTex;
    }
    return {
      sp,
      hasSurface,
      mapTex,
      poreTex,
      dummyArr: getDummySurfaceArrayTex(gl)
    };
  }

  _bindSurfaceUniforms(locs, surfState, params, surfaceUnit = 5, poreUnit = 6, bindTextures = true) {
    const gl = this.gl;
    const { sp, hasSurface, mapTex, poreTex, dummyArr } = surfState;
    if (locs.u_surfaceMap) {
      if (bindTextures) {
        gl.activeTexture(gl.TEXTURE0 + surfaceUnit);
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, mapTex || dummyArr);
      }
      gl.uniform1i(locs.u_surfaceMap, surfaceUnit);
    }
    if (locs.u_poreMap) {
      if (bindTextures) {
        gl.activeTexture(gl.TEXTURE0 + poreUnit);
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, poreTex || mapTex || dummyArr);
      }
      gl.uniform1i(locs.u_poreMap, poreUnit);
    }
    if (locs.u_hasSurface) gl.uniform1i(locs.u_hasSurface, (hasSurface && mapTex) ? 1 : 0);
    if (locs.u_useHeightmap) gl.uniform1i(locs.u_useHeightmap, params?.useHeightmap ? 1 : 0);
    if (locs.u_heightSource) gl.uniform1i(locs.u_heightSource, params?.heightSource === 'composite' ? 2 : (params?.heightSource === 'layer' ? 1 : 0));
    if (locs.u_surfaceInvScale) gl.uniform1f(locs.u_surfaceInvScale, sp ? sp.invScale : (1.0 / 340.0));
    if (locs.u_surfaceBiomeMix) gl.uniform1f(locs.u_surfaceBiomeMix, sp ? sp.biomeMix : 0.88);
    if (locs.u_surfaceAllowRotate) gl.uniform1f(locs.u_surfaceAllowRotate, sp ? sp.allowRotate : 1.0);
    if (locs.u_surfaceScaleSpread) gl.uniform1f(locs.u_surfaceScaleSpread, sp ? sp.scaleSpread : 1.0);
    if (locs.u_surfacePatchMix) gl.uniform1f(locs.u_surfacePatchMix, sp ? (sp.patchMix ?? 0.58) : 0.58);
    if (locs.u_surfaceSeed) gl.uniform1f(locs.u_surfaceSeed, sp ? (sp.seed ?? 1337) : 1337);
    if (locs.u_surfaceDebrisOffMask) gl.uniform1f(locs.u_surfaceDebrisOffMask, sp ? (sp.debrisOffMask ?? 0.0) : 0.0);
    if (locs.u_coarseness) gl.uniform1f(locs.u_coarseness, sp ? sp.coarseness : 0.42);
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

    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.orig.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tile.sim.fbo);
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

        gl.bindFramebuffer(gl.FRAMEBUFFER, tile.orig.fbo);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.bindFramebuffer(gl.FRAMEBUFFER, tile.sim.fbo);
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

    this.curSimIdx = 0;
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, boxW, boxH);
    gl.bindVertexArray(this.gpuRenderer.vao);
    gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

    gl.clearColor(0, 0, 0, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOrig.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workSimA.fbo);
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

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workSimA.fbo);
      gl.bindTexture(gl.TEXTURE_2D, t.sim.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    gl.disable(gl.SCISSOR_TEST);
    return tiles;
  }

  _storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH) {
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.gpuRenderer.vao);

    const srcSimTex = this._srcSim().tex;

    // 1. Persist updated sim buffer back into sparse tiles
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
    gl.useProgram(this.progRectMap);
    gl.uniform4f(this.rectLocs.u_srcRect, workX, workY, WORK_SIZE, WORK_SIZE);
    gl.uniform4f(this.rectLocs.u_uvSubRect, 0, 0, 1, 1);
    gl.uniform1i(this.rectLocs.u_tex, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcSimTex);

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

  _runBatch(engine, segData, count, minX, minY, maxX, maxY, brushVel, colorHex, params, surfState = null) {
    const workX = Math.floor(minX) - 6;
    const workY = Math.floor(minY) - 6;
    const boxW = Math.min(WORK_SIZE, Math.max(8, Math.ceil(maxX) + 6 - workX));
    const boxH = Math.min(WORK_SIZE, Math.max(8, Math.ceil(maxY) + 6 - workY));

    const selInfo = (hasActivePaintMask(engine) && this.gpuRenderer?.prepareWorkSelectionMask)
      ? this.gpuRenderer.prepareWorkSelectionMask(engine, workX, workY, boxW, boxH, WORK_SIZE)
      : { mode: 'none', tex: null, rect: null };
    if (selInfo.mode === 'allOutside') return;

    const tiles = this._assembleWorkBox(engine, workX, workY, boxW, boxH);
    if (!tiles) return;

    this._ensureInstanceCapacity(count);

    const gl = this.gl;
    const layerSet = engine.layerSettings ? engine.layerSettings[engine.activeLayer] : null;
    const alphaLock = (layerSet && layerSet.alphaLock) ? 1 : 0;
    const physicalMix = (engine.physicalColorMix !== false) ? 1 : 0;
    const rgb = parseRgb01(colorHex || engine.brush?.color || '#1c1c1c');
    const resolvedSurf = surfState || this._resolveSurfaceState(engine);

    const waxiness = Math.max(0, Math.min(1, (params?.waxiness ?? 6) / 100));
    const rawTooth = Math.max(0, Math.min(1, (params?.toothThreshold ?? 14) / 100));
    const toothThresh = Number.isFinite(params?.effToothThresh)
      ? Math.max(0.0, Math.min(1.0, params.effToothThresh))
      : (0.50 + 0.50 * rawTooth);
    const knockAway = Math.max(0, Math.min(1, (params?.knockAway ?? 32) / 100));
    const subModeInt = params?.subTool === 'smudge' ? 1 : (params?.subTool === 'eraser' ? 2 : 0);
    const smudgeSliderVal = subModeInt === 1 ? (params?.drySmudgeToolAmount ?? 65) : (params?.drySmudge ?? 38);
    const smudgeAmt = Math.max(0, Math.min(1, smudgeSliderVal / 100));
    const pigmentLoad = Math.max(0.0, Math.min(1, (params?.pigmentLoad ?? 82) / 100));

    try {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, boxW, boxH);
      gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);

      // 1. Stamp Pass (MAX blend into workStamp)
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStamp.fbo);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(this.progStamp);
      gl.uniform4f(this.stampLocs.u_dstRect, workX, workY, WORK_SIZE, WORK_SIZE);
      gl.uniform2f(this.stampLocs.u_workOrigin, workX, workY);
      gl.uniform2f(this.stampLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform1f(this.stampLocs.u_waxiness, waxiness);
      gl.uniform1f(this.stampLocs.u_toothThresh, toothThresh);
      gl.uniform1f(this.stampLocs.u_softness, pigmentLoad);
      gl.uniform1i(this.stampLocs.u_drySubMode, subModeInt);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.stampLocs.u_orig, 0);
      this._bindSurfaceUniforms(this.stampLocs, resolvedSurf, params, 5, 6, true);

      gl.activeTexture(gl.TEXTURE1);
      if (selInfo.mode === 'mask' && selInfo.tex) {
        gl.bindTexture(gl.TEXTURE_2D, selInfo.tex);
        gl.uniform1i(this.stampLocs.u_selMask, 1);
        gl.uniform1i(this.stampLocs.u_hasSelMask, 1);
        gl.uniform4f(this.stampLocs.u_selMaskRect, selInfo.rect[0], selInfo.rect[1], selInfo.rect[2], selInfo.rect[3]);
      } else {
        gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
        gl.uniform1i(this.stampLocs.u_selMask, 1);
        gl.uniform1i(this.stampLocs.u_hasSelMask, 0);
        gl.uniform4f(this.stampLocs.u_selMaskRect, 0, 0, 1, 1);
      }

      gl.bindVertexArray(this.stampVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, segData.subarray(0, count * FLOATS_PER_SEG));
      gl.bindBuffer(gl.ARRAY_BUFFER, null);

      gl.enable(gl.BLEND);
      gl.blendEquation(gl.MAX);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);

      // 1b. Optional Join-Cap Overlap Stamp into workJoinCap (same progStamp + gl.MAX)
      let hasJoinCap = 0;
      const jcCount = this.prevEndCapCount;
      if (jcCount > 0) {
        const jcData = this.prevEndCapData;
        let jcIntersects = false;
        const jMaxX = workX + boxW;
        const jMaxY = workY + boxH;
        for (let i = 0; i < jcCount; i++) {
          const jb = i * FLOATS_PER_SEG;
          const jx0 = jcData[jb];
          const jy0 = jcData[jb + 1];
          const jx1 = jcData[jb + 2];
          const jy1 = jcData[jb + 3];
          const jPad = Math.max(jcData[jb + 4] * (1 + jcData[jb + 7] * 0.7), jcData[jb + 5]) * 1.6 + 6;
          if (
            Math.max(jx0, jx1) + jPad >= workX &&
            Math.min(jx0, jx1) - jPad <= jMaxX &&
            Math.max(jy0, jy1) + jPad >= workY &&
            Math.min(jy0, jy1) - jPad <= jMaxY
          ) {
            jcIntersects = true;
            break;
          }
        }
        if (jcIntersects) {
          hasJoinCap = 1;
          this._ensureInstanceCapacity(jcCount);
          gl.disable(gl.BLEND);
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.workJoinCap.fbo);
          gl.clearColor(0, 0, 0, 0);
          gl.clear(gl.COLOR_BUFFER_BIT);
          gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
          gl.bufferSubData(gl.ARRAY_BUFFER, 0, jcData.subarray(0, jcCount * FLOATS_PER_SEG));
          gl.bindBuffer(gl.ARRAY_BUFFER, null);
          gl.enable(gl.BLEND);
          gl.blendEquation(gl.MAX);
          gl.blendFunc(gl.ONE, gl.ONE);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, jcCount);
        }
      }

      gl.disable(gl.BLEND);
      gl.blendEquation(gl.FUNC_ADD);

      // 2. Apply Pass: Join-Cap Subtract + Smudge + Contrast Knock-Away + Layering
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstSim().fbo);
      gl.useProgram(this.progApply);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._srcSim().tex);
      gl.uniform1i(this.applyLocs.u_simPrev, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workStamp.tex);
      gl.uniform1i(this.applyLocs.u_stamp, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.applyLocs.u_orig, 2);

      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, hasJoinCap ? this.workJoinCap.tex : this.dummyTex);
      gl.uniform1i(this.applyLocs.u_joinCap, 4);
      gl.uniform1i(this.applyLocs.u_hasJoinCap, hasJoinCap);

      // TEXTURE5 & TEXTURE6 already bound from stamp pass
      this._bindSurfaceUniforms(this.applyLocs, resolvedSurf, params, 5, 6, false);

      gl.activeTexture(gl.TEXTURE3);
      if (selInfo.mode === 'mask' && selInfo.tex) {
        gl.bindTexture(gl.TEXTURE_2D, selInfo.tex);
        gl.uniform1i(this.applyLocs.u_selMask, 3);
        gl.uniform1i(this.applyLocs.u_hasSelMask, 1);
        gl.uniform4f(this.applyLocs.u_selMaskRect, selInfo.rect[0], selInfo.rect[1], selInfo.rect[2], selInfo.rect[3]);
      } else {
        gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
        gl.uniform1i(this.applyLocs.u_selMask, 3);
        gl.uniform1i(this.applyLocs.u_hasSelMask, 0);
        gl.uniform4f(this.applyLocs.u_selMaskRect, 0, 0, 1, 1);
      }

      const segFromX = Number.isFinite(brushVel?.segFromX) ? brushVel.segFromX : (workX + boxW * 0.5);
      const segFromY = Number.isFinite(brushVel?.segFromY) ? brushVel.segFromY : (workY + boxH * 0.5);
      const segToX = Number.isFinite(brushVel?.segToX) ? brushVel.segToX : segFromX;
      const segToY = Number.isFinite(brushVel?.segToY) ? brushVel.segToY : segFromY;
      const brushRadius = Number.isFinite(brushVel?.brushRadius) ? brushVel.brushRadius : 16.0;
      const brushRot = Number.isFinite(brushVel?.rotAngle) ? brushVel.rotAngle : 0.0;
      const stepDist = Number.isFinite(brushVel?.stepDist) ? brushVel.stepDist : 0.0;
      const stepPress = Number.isFinite(brushVel?.pressure) ? brushVel.pressure : 1.0;

      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, subModeInt === 1 ? this._srcStump().tex : this.dummyTex);
      gl.uniform1i(this.applyLocs.u_stumpTex, 7);
      gl.uniform2f(this.applyLocs.u_segP0, segFromX, segFromY);
      gl.uniform2f(this.applyLocs.u_segP1, segToX, segToY);
      gl.uniform1f(this.applyLocs.u_brushRadius, brushRadius);
      gl.uniform1f(this.applyLocs.u_brushRot, brushRot);
      gl.uniform1f(this.applyLocs.u_stepPress, stepPress);

      gl.uniform2f(this.applyLocs.u_workOrigin, workX, workY);
      gl.uniform2f(this.applyLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(
        this.applyLocs.u_uvClamp,
        0.5 / WORK_SIZE,
        0.5 / WORK_SIZE,
        (boxW - 0.5) / WORK_SIZE,
        (boxH - 0.5) / WORK_SIZE
      );
      gl.uniform3f(this.applyLocs.u_color, rgb[0], rgb[1], rgb[2]);
      gl.uniform1f(this.applyLocs.u_waxiness, waxiness);
      gl.uniform1f(this.applyLocs.u_knockAway, knockAway);
      gl.uniform1f(this.applyLocs.u_smudgeAmt, smudgeAmt);
      gl.uniform1f(this.applyLocs.u_pigmentLoad, pigmentLoad);
      gl.uniform2f(this.applyLocs.u_brushVel, brushVel?.x || 0, brushVel?.y || 0);
      gl.uniform1i(this.applyLocs.u_alphaLock, alphaLock);
      gl.uniform1i(this.applyLocs.u_physicalMix, physicalMix);
      gl.uniform1i(this.applyLocs.u_drySubMode, subModeInt);

      gl.drawArrays(gl.TRIANGLES, 0, 6);

      // 2b. Update 64x64 Finger / Blending-Stump Pickup & Carry Reservoir from u_simBefore (before _swapSim!)
      if (subModeInt === 1) {
        gl.disable(gl.SCISSOR_TEST);
        gl.viewport(0, 0, STUMP_SIZE, STUMP_SIZE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._dstStump().fbo);
        gl.useProgram(this.progStumpUpdate);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._srcStump().tex);
        gl.uniform1i(this.stumpUpdateLocs.u_stumpPrev, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this._srcSim().tex);
        gl.uniform1i(this.stumpUpdateLocs.u_simBefore, 1);

        gl.activeTexture(gl.TEXTURE3);
        if (selInfo.mode === 'mask' && selInfo.tex) {
          gl.bindTexture(gl.TEXTURE_2D, selInfo.tex);
          gl.uniform1i(this.stumpUpdateLocs.u_selMask, 3);
          gl.uniform1i(this.stumpUpdateLocs.u_hasSelMask, 1);
          gl.uniform4f(this.stumpUpdateLocs.u_selMaskRect, selInfo.rect[0], selInfo.rect[1], selInfo.rect[2], selInfo.rect[3]);
        } else {
          gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
          gl.uniform1i(this.stumpUpdateLocs.u_selMask, 3);
          gl.uniform1i(this.stumpUpdateLocs.u_hasSelMask, 0);
          gl.uniform4f(this.stumpUpdateLocs.u_selMaskRect, 0, 0, 1, 1);
        }

        gl.uniform2f(this.stumpUpdateLocs.u_workOrigin, workX, workY);
        gl.uniform2f(this.stumpUpdateLocs.u_workSize, WORK_SIZE, WORK_SIZE);
        gl.uniform4f(this.stumpUpdateLocs.u_boxBounds, workX, workY, workX + boxW, workY + boxH);
        gl.uniform2f(this.stumpUpdateLocs.u_segP0, segFromX, segFromY);
        gl.uniform2f(this.stumpUpdateLocs.u_segP1, segToX, segToY);
        gl.uniform1f(this.stumpUpdateLocs.u_brushRadius, brushRadius);
        gl.uniform1f(this.stumpUpdateLocs.u_brushRot, brushRot);
        gl.uniform1f(this.stumpUpdateLocs.u_stepDist, stepDist);
        gl.uniform1f(this.stumpUpdateLocs.u_stepPress, stepPress);
        gl.uniform1f(this.stumpUpdateLocs.u_waxiness, waxiness);
        gl.uniform1f(this.stumpUpdateLocs.u_smudgeAmt, smudgeAmt);
        gl.uniform1i(this.stumpUpdateLocs.u_physicalMix, physicalMix);

        gl.drawArrays(gl.TRIANGLES, 0, 6);
        this._swapStump();

        gl.viewport(0, 0, WORK_SIZE, WORK_SIZE);
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(0, 0, boxW, boxH);
      }

      this._swapSim();

      // 3. Composite -> workOut
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOut.fbo);
      gl.useProgram(this.progComposite);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.compLocs.u_orig, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._srcSim().tex);
      gl.uniform1i(this.compLocs.u_sim, 1);
      gl.uniform1i(this.compLocs.u_alphaLock, alphaLock);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      // 4. Persist tiles + live blit to chunk.gpuTextures[layer]
      this._storeTilesAndUpdateChunks(engine, tiles, workX, workY, boxW, boxH);
    } finally {
      gl.blendEquation(gl.FUNC_ADD);
      gl.disable(gl.BLEND);
      this._restoreDefaultGlState();
    }
  }

  _preparePrewarmState() {
    if (!this._commitCanvas) {
      this._commitCanvas = document.createElement('canvas');
      this._commitCanvas.width = TILE_SIZE;
      this._commitCanvas.height = TILE_SIZE;
      this._commitCtx = this._commitCanvas.getContext('2d');
      this._commitImageData = this._commitCtx.createImageData(TILE_SIZE, TILE_SIZE);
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
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workSimA.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workSimB.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStamp.fbo);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.workJoinCap.fbo);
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
      this._prewarmSeg.set([2, 2, 4, 4, 3, 3, 0, 0.2, 0.8, 0.9, 0, 0.5]);
      const surfState = this._resolveSurfaceState(null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workStamp.fbo);
      gl.useProgram(this.progStamp);
      gl.uniform4f(this.stampLocs.u_dstRect, 0, 0, WORK_SIZE, WORK_SIZE);
      gl.uniform2f(this.stampLocs.u_workOrigin, 0, 0);
      gl.uniform2f(this.stampLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform1f(this.stampLocs.u_waxiness, 0.2);
      gl.uniform1f(this.stampLocs.u_toothThresh, 0.55);
      gl.uniform1f(this.stampLocs.u_softness, 0.72);
      gl.uniform1i(this.stampLocs.u_drySubMode, 0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.stampLocs.u_orig, 0);
      this._bindSurfaceUniforms(this.stampLocs, surfState, null, 5, 6, true);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
      gl.uniform1i(this.stampLocs.u_selMask, 1);
      gl.uniform1i(this.stampLocs.u_hasSelMask, 0);
      gl.uniform4f(this.stampLocs.u_selMaskRect, 0, 0, 1, 1);

      gl.bindVertexArray(this.stampVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.stampInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this._prewarmSeg);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, 1);
    } else if (stepIdx === 2) {
      const surfState = this._resolveSurfaceState(null);
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workSimB.fbo);
      gl.useProgram(this.progApply);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workSimA.tex);
      gl.uniform1i(this.applyLocs.u_simPrev, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workStamp.tex);
      gl.uniform1i(this.applyLocs.u_stamp, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.applyLocs.u_orig, 2);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.workJoinCap.tex);
      gl.uniform1i(this.applyLocs.u_joinCap, 4);
      gl.uniform1i(this.applyLocs.u_hasJoinCap, 0);
      this._bindSurfaceUniforms(this.applyLocs, surfState, null, 5, 6, true);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
      gl.uniform1i(this.applyLocs.u_selMask, 3);
      gl.uniform1i(this.applyLocs.u_hasSelMask, 0);
      gl.uniform4f(this.applyLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, this.stumpTexA.tex);
      gl.uniform1i(this.applyLocs.u_stumpTex, 7);
      gl.uniform2f(this.applyLocs.u_segP0, 0, 0);
      gl.uniform2f(this.applyLocs.u_segP1, 4, 4);
      gl.uniform1f(this.applyLocs.u_brushRadius, 12.0);
      gl.uniform1f(this.applyLocs.u_brushRot, 0.0);
      gl.uniform1f(this.applyLocs.u_stepPress, 1.0);
      gl.uniform2f(this.applyLocs.u_workOrigin, 0, 0);
      gl.uniform2f(this.applyLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.applyLocs.u_uvClamp, 0, 0, 1, 1);
      gl.uniform3f(this.applyLocs.u_color, 0.1, 0.1, 0.1);
      gl.uniform1f(this.applyLocs.u_waxiness, 0.2);
      gl.uniform1f(this.applyLocs.u_knockAway, 0.45);
      gl.uniform1f(this.applyLocs.u_smudgeAmt, 0.35);
      gl.uniform1f(this.applyLocs.u_pigmentLoad, 0.85);
      gl.uniform2f(this.applyLocs.u_brushVel, 1, 0);
      gl.uniform1i(this.applyLocs.u_alphaLock, 0);
      gl.uniform1i(this.applyLocs.u_physicalMix, 1);
      gl.uniform1i(this.applyLocs.u_drySubMode, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 3) {
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.viewport(0, 0, STUMP_SIZE, STUMP_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.stumpTexB.fbo);
      gl.useProgram(this.progStumpUpdate);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.stumpTexA.tex);
      gl.uniform1i(this.stumpUpdateLocs.u_stumpPrev, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workSimA.tex);
      gl.uniform1i(this.stumpUpdateLocs.u_simBefore, 1);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
      gl.uniform1i(this.stumpUpdateLocs.u_selMask, 3);
      gl.uniform1i(this.stumpUpdateLocs.u_hasSelMask, 0);
      gl.uniform4f(this.stumpUpdateLocs.u_selMaskRect, 0, 0, 1, 1);
      gl.uniform2f(this.stumpUpdateLocs.u_workOrigin, 0, 0);
      gl.uniform2f(this.stumpUpdateLocs.u_workSize, WORK_SIZE, WORK_SIZE);
      gl.uniform4f(this.stumpUpdateLocs.u_boxBounds, 0, 0, WORK_SIZE, WORK_SIZE);
      gl.uniform2f(this.stumpUpdateLocs.u_segP0, 0, 0);
      gl.uniform2f(this.stumpUpdateLocs.u_segP1, 4, 4);
      gl.uniform1f(this.stumpUpdateLocs.u_brushRadius, 12.0);
      gl.uniform1f(this.stumpUpdateLocs.u_brushRot, 0.0);
      gl.uniform1f(this.stumpUpdateLocs.u_stepDist, 4.0);
      gl.uniform1f(this.stumpUpdateLocs.u_stepPress, 1.0);
      gl.uniform1f(this.stumpUpdateLocs.u_waxiness, 0.2);
      gl.uniform1f(this.stumpUpdateLocs.u_smudgeAmt, 0.35);
      gl.uniform1i(this.stumpUpdateLocs.u_physicalMix, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 4) {
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.workOut.fbo);
      gl.useProgram(this.progComposite);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workOrig.tex);
      gl.uniform1i(this.compLocs.u_orig, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.workSimB.tex);
      gl.uniform1i(this.compLocs.u_sim, 1);
      gl.uniform1i(this.compLocs.u_alphaLock, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (stepIdx === 5) {
      gl.bindVertexArray(this.gpuRenderer.vao);
      gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.tileCommitStraight.fbo);
      gl.useProgram(this.progCommitUnpremult);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.workSimB.tex);
      gl.uniform1i(this.commitLocs.u_sim, 0);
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
    for (let s = 0; s < 6; s++) {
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

  beginStroke() {
    if (!this.ready || !this.gl || this.gl.isContextLost()) return false;
    this._releaseAllTiles();
    this.touchedChunks.clear();
    this.prevEndCapCount = 0;
    this.curSimIdx = 0;
    this.curStumpIdx = 0;
    const gl = this.gl;
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(0, 0, 0, 0);
    if (this.stumpTexA) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.stumpTexA.fbo);
      gl.viewport(0, 0, STUMP_SIZE, STUMP_SIZE);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    if (this.stumpTexB) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.stumpTexB.fbo);
      gl.viewport(0, 0, STUMP_SIZE, STUMP_SIZE);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.active = true;
    return true;
  }

  _savePrevEndCaps(endCapData, endCapCount) {
    if (!endCapData || endCapCount <= 0) {
      this.prevEndCapCount = 0;
      return;
    }
    const needed = endCapCount * FLOATS_PER_SEG;
    if (needed > this.prevEndCapData.length) {
      this.prevEndCapData = new Float32Array(needed);
    }
    this.prevEndCapData.set(endCapData.subarray(0, needed));
    this.prevEndCapCount = endCapCount;
  }

  stepSegments(engine, segData, segCount, brushVel, colorHex, params, endCapData = null, endCapCount = 0) {
    if (!this.ready || !this.active || !this.gl || this.gl.isContextLost() || !segData || segCount <= 0) return;

    const selBounds = hasActivePaintMask(engine) ? getActivePaintMaskBounds(engine) : null;
    if (selBounds && selBounds.empty) return;

    const staticHalfW = engine.isStatic ? engine.staticWidth * 0.5 : 0;
    const staticHalfH = engine.isStatic ? engine.staticHeight * 0.5 : 0;
    const needCull = !!(selBounds || engine.isStatic);

    if (needCull && segCount * FLOATS_PER_SEG > this._activeSegData.length) {
      this._activeSegData = new Float32Array(segCount * FLOATS_PER_SEG);
    }

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    let activeCount = 0;

    for (let i = 0; i < segCount; i++) {
      const b = i * FLOATS_PER_SEG;
      const x0 = segData[b];
      const y0 = segData[b + 1];
      const x1 = segData[b + 2];
      const y1 = segData[b + 3];
      const pad = Math.max(segData[b + 4] * (1 + segData[b + 7] * 0.7), segData[b + 5]) * 1.6 + 6;
      const sx0 = Math.min(x0, x1) - pad;
      const sy0 = Math.min(y0, y1) - pad;
      const sx1 = Math.max(x0, x1) + pad;
      const sy1 = Math.max(y0, y1) + pad;

      if (engine.isStatic) {
        if (sx1 < -staticHalfW || sx0 > staticHalfW || sy1 < -staticHalfH || sy0 > staticHalfH) continue;
      }
      if (selBounds) {
        if (sx1 <= selBounds.minX || sx0 >= selBounds.maxX || sy1 <= selBounds.minY || sy0 >= selBounds.maxY) continue;
      }
      if (needCull) {
        this._activeSegData.set(segData.subarray(b, b + FLOATS_PER_SEG), activeCount * FLOATS_PER_SEG);
        activeCount++;
      }

      if (sx0 < minX) minX = sx0;
      if (sy0 < minY) minY = sy0;
      if (sx1 > maxX) maxX = sx1;
      if (sy1 > maxY) maxY = sy1;
    }

    const activeData = needCull ? this._activeSegData : segData;
    if (!needCull) activeCount = segCount;

    if (activeCount === 0 || minX >= maxX || minY >= maxY) {
      this._savePrevEndCaps(endCapData, endCapCount);
      return;
    }

    if (selBounds) {
      minX = Math.max(minX, Math.floor(selBounds.minX) - 4);
      minY = Math.max(minY, Math.floor(selBounds.minY) - 4);
      maxX = Math.min(maxX, Math.ceil(selBounds.maxX) + 4);
      maxY = Math.min(maxY, Math.ceil(selBounds.maxY) + 4);
      if (minX >= maxX || minY >= maxY) {
        this._savePrevEndCaps(endCapData, endCapCount);
        return;
      }
    }

    const surfState = this._resolveSurfaceState(engine);
    const totalW = Math.ceil(maxX) - Math.floor(minX) + 12;
    const totalH = Math.ceil(maxY) - Math.floor(minY) + 12;

    if (totalW <= WORK_SIZE && totalH <= WORK_SIZE) {
      this._runBatch(engine, activeData, activeCount, minX, minY, maxX, maxY, brushVel, colorHex, params, surfState);
    } else {
      if (activeCount * FLOATS_PER_SEG > this._subSegData.length) {
        this._subSegData = new Float32Array(activeCount * FLOATS_PER_SEG);
      }
      const xStart = Math.floor(minX);
      const yStart = Math.floor(minY);
      const xEnd = Math.ceil(maxX);
      const yEnd = Math.ceil(maxY);
      const stepSpan = WORK_SIZE - 16;

      for (let wy = yStart; wy < yEnd; wy += stepSpan) {
        const wy2 = Math.min(yEnd, wy + stepSpan);
        for (let wx = xStart; wx < xEnd; wx += stepSpan) {
          const wx2 = Math.min(xEnd, wx + stepSpan);
          let subCount = 0;
          for (let i = 0; i < activeCount; i++) {
            const b = i * FLOATS_PER_SEG;
            const x0 = activeData[b];
            const y0 = activeData[b + 1];
            const x1 = activeData[b + 2];
            const y1 = activeData[b + 3];
            const pad = Math.max(activeData[b + 4] * (1 + activeData[b + 7] * 0.7), activeData[b + 5]) * 1.6 + 6;
            if (Math.max(x0, x1) + pad >= wx && Math.min(x0, x1) - pad <= wx2 &&
                Math.max(y0, y1) + pad >= wy && Math.min(y0, y1) - pad <= wy2) {
              this._subSegData.set(activeData.subarray(b, b + FLOATS_PER_SEG), subCount * FLOATS_PER_SEG);
              subCount++;
            }
          }
          if (subCount > 0) {
            this._runBatch(engine, this._subSegData, subCount, wx, wy, wx2, wy2, brushVel, colorHex, params, surfState);
          }
        }
      }
    }

    this._savePrevEndCaps(endCapData, endCapCount);
    this.gpuRenderer.requestRender();
  }

  _commitTilesToChunks(engine) {
    if (this.activeTiles.size === 0) return;

    const layer = engine.activeLayer;
    const projId = (engine && engine.currentProjectId) ? engine.currentProjectId : 'default';
    const layerSet = engine.layerSettings ? engine.layerSettings[layer] : null;
    const alphaLock = !!(layerSet && layerSet.alphaLock);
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
          gl.bindTexture(gl.TEXTURE_2D, t.sim.tex);
          gl.uniform1i(this.commitLocs.u_sim, 0);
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
    this.prevEndCapCount = 0;
    this.active = false;
    this.gpuRenderer.requestRender();
  }

  cancel(engine = null) {
    const targetEngine = engine || (this.gpuRenderer ? this.gpuRenderer.engine : null);
    const layer = targetEngine ? targetEngine.activeLayer : -1;
    if (layer >= 0 && this.touchedChunks.size > 0) {
      this.touchedChunks.forEach(({ chunk, wasEmpty }) => {
        if (chunk) {
          if (chunk.isEmpty && wasEmpty) chunk.isEmpty[layer] = true;
          if (chunk.gpuDirty) chunk.gpuDirty[layer] = true;
        }
      });
    }
    this._releaseAllTiles();
    this.touchedChunks.clear();
    this.prevEndCapCount = 0;
    this.active = false;
    this._restoreDefaultGlState();
    if (this.gpuRenderer) this.gpuRenderer.requestRender();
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
  }

  dispose() {
    const gl = this.gl;
    if (!gl) return;
    this.gpuRenderer?.commitQueue?.discardByOwner?.(this);
    cleanupPendingProgs(gl, this);
    this._releaseAllTiles();
    for (const t of this.tilePool) this._destroyTileGpu(t);
    this.tilePool = [];

    const delTexFbo = (o) => {
      if (!o) return;
      if (o.fbo) gl.deleteFramebuffer(o.fbo);
      if (o.tex) gl.deleteTexture(o.tex);
    };
    [
      this.workOrig,
      this.workSimA,
      this.workSimB,
      this.workStamp,
      this.workJoinCap,
      this.workOut,
      this.stumpTexA,
      this.stumpTexB,
      this.tileCommitStraight
    ].forEach(delTexFbo);

    if (this.chunkBlitFbo) gl.deleteFramebuffer(this.chunkBlitFbo);
    if (this.stampInstVbo) gl.deleteBuffer(this.stampInstVbo);
    if (this.stampQuadVbo) gl.deleteBuffer(this.stampQuadVbo);
    if (this.stampVao) gl.deleteVertexArray(this.stampVao);
    if (this.dummyTex) gl.deleteTexture(this.dummyTex);
    [
      this.progRectMap,
      this.progStamp,
      this.progApply,
      this.progStumpUpdate,
      this.progComposite,
      this.progCommitUnpremult
    ].forEach((p) => {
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
