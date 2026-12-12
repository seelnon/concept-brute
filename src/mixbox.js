/**
 * Mixbox-Style Spectral Kubelka-Munk Pigment Mixing Module (JS + WebGL2 GLSL)
 *
 * Uses a 4-pigment physical basis (Titanium White, Hansa/Cadmium Yellow,
 * Quinacridone Rose/Magenta, Phthalo/Cobalt Blue) integrated over 8 CIE D65
 * spectral bands via two-constant Kubelka-Munk reflectance K/S, paired with
 * a 7-float latent representation { w: (wW, wY, wM, wB), r: residual } so
 * any sRGB endpoint (t=0, t=1) is reconstructed identically while intermediate
 * mixes follow natural subtractive pigment physics without RYB cyan/rainbow halos.
 */

// Pre-multiplied CIE 1931 2-deg D65 -> linear sRGB tristimulus weights at
// [415, 450, 485, 520, 555, 590, 625, 665] nm (each channel sums to exactly 1.000000).
const MR0 = [ 0.002016,  0.072579, -0.095651, -0.371170];
const MR1 = [-0.214011,  0.715617,  0.750135,  0.140485];
const MG0 = [-0.011056, -0.088435,  0.082564,  0.415809];
const MG1 = [ 0.453349,  0.111260,  0.032993,  0.003516];
const MB0 = [ 0.147000,  0.708000,  0.251000, -0.023500];
const MB1 = [-0.043000, -0.029000, -0.009000, -0.001500];

// Calibrated neutral-balanced 8-band Kubelka-Munk Absorption (K) & Scattering (S).
// KY[i] + KM[i] + KB[i] == 5.5450 identically across all 8 bands so equal neutral
// mixtures evaluate to an exact spectrally flat neutral gray with zero chroma drift.
const KW0 = [0.0800, 0.0800, 0.0800, 0.0800], KW1 = [0.0800, 0.0800, 0.0800, 0.0800];
const KY0 = [5.5150, 5.4600, 5.2950, 0.1250], KY1 = [0.0150, 0.0150, 0.0150, 0.0150];
const KM0 = [0.0150, 0.0700, 0.2350, 5.2400], KM1 = [5.0750, 1.0050, 0.0700, 0.0150];
const KB0 = [0.0150, 0.0150, 0.0150, 0.1800], KB1 = [0.4550, 4.5250, 5.4600, 5.5150];

const _latA = new Float64Array(7);
const _latB = new Float64Array(7);
const _latMix = new Float64Array(7);
const _rgbTmp = new Float64Array(3);

function linToSrgb01(x) {
  const c = x < 0 ? 0 : (x > 1 ? 1 : x);
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1.0 / 2.4) - 0.055;
}

function srgbToLin01(x) {
  const c = x < 0 ? 0 : (x > 1 ? 1 : x);
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function kmRefl(K, S) {
  const r = K > 0 ? K / (S > 1e-5 ? S : 1e-5) : 0.0;
  return 1.0 + r - Math.sqrt(r * r + 2.0 * r);
}

/**
 * Smooth subtractive sRGB [0..1]^3 -> 4-pigment concentration simplex (wW, wY, wM, wB).
 * Uses rational Kubelka-Munk optical concentration mapping in linear light and exact
 * neutral symmetry (r == g == b -> (minC, (1-minC)/3, (1-minC)/3, (1-minC)/3)).
 */
export function srgb01ToPigmentWeights(r, g, b, out = _latMix, off = 0) {
  const lr = srgbToLin01(r);
  const lg = srgbToLin01(g);
  const lb = srgbToLin01(b);
  const cr = lr / (lr + 0.22 * (1.0 - lr));
  const cg = lg / (lg + 0.22 * (1.0 - lg));
  const cb = lb / (lb + 0.22 * (1.0 - lb));
  const minC = cr < cg ? (cr < cb ? cr : cb) : (cg < cb ? cg : cb);
  const maxC = cr > cg ? (cr > cb ? cr : cb) : (cg > cb ? cg : cb);
  const k3 = (1.0 - maxC) * (1.0 / 3.0);
  const maxRG = cr > cg ? cr : cg;
  const blueDom = cb > maxRG ? (cb - maxRG) : 0.0;
  const pY = (maxC - cb) + k3;
  const pM = (maxC - cg) * (1.0 - 0.90 * blueDom) + k3;
  const pB = (maxC - cr) * (1.0 + 0.90 * blueDom) + k3;
  const pSum = pY + pM + pB;
  if (pSum < 1e-6) {
    out[off] = 1.0;
    out[off + 1] = 0.0;
    out[off + 2] = 0.0;
    out[off + 3] = 0.0;
    return out;
  }
  const chr = (1.0 - minC) / pSum;
  out[off] = minC;
  out[off + 1] = pY * chr;
  out[off + 2] = pM * chr;
  out[off + 3] = pB * chr;
  return out;
}

function evalSpectralKMLin(wW, wY, wM, wB, out = _rgbTmp, off = 0) {
  let nW = wW > 0 ? wW : 0.0;
  let nY = wY > 0 ? wY : 0.0;
  let nM = wM > 0 ? wM : 0.0;
  let nB = wB > 0 ? wB : 0.0;
  const wSum = nW + nY + nM + nB;
  if (wSum > 1e-5) {
    const inv = 1.0 / wSum;
    nW *= inv;
    nY *= inv;
    nM *= inv;
    nB *= inv;
  } else {
    nW = 1.0;
    nY = 0.0;
    nM = 0.0;
    nB = 0.0;
  }

  const r0 = kmRefl(nW * KW0[0] + nY * KY0[0] + nM * KM0[0] + nB * KB0[0], 1.0);
  const r1 = kmRefl(nW * KW0[1] + nY * KY0[1] + nM * KM0[1] + nB * KB0[1], 1.0);
  const r2 = kmRefl(nW * KW0[2] + nY * KY0[2] + nM * KM0[2] + nB * KB0[2], 1.0);
  const r3 = kmRefl(nW * KW0[3] + nY * KY0[3] + nM * KM0[3] + nB * KB0[3], 1.0);
  const r4 = kmRefl(nW * KW1[0] + nY * KY1[0] + nM * KM1[0] + nB * KB1[0], 1.0);
  const r5 = kmRefl(nW * KW1[1] + nY * KY1[1] + nM * KM1[1] + nB * KB1[1], 1.0);
  const r6 = kmRefl(nW * KW1[2] + nY * KY1[2] + nM * KM1[2] + nB * KB1[2], 1.0);
  const r7 = kmRefl(nW * KW1[3] + nY * KY1[3] + nM * KM1[3] + nB * KB1[3], 1.0);

  out[off]     = MR0[0]*r0 + MR0[1]*r1 + MR0[2]*r2 + MR0[3]*r3 + MR1[0]*r4 + MR1[1]*r5 + MR1[2]*r6 + MR1[3]*r7;
  out[off + 1] = MG0[0]*r0 + MG0[1]*r1 + MG0[2]*r2 + MG0[3]*r3 + MG1[0]*r4 + MG1[1]*r5 + MG1[2]*r6 + MG1[3]*r7;
  out[off + 2] = MB0[0]*r0 + MB0[1]*r1 + MB0[2]*r2 + MB0[3]*r3 + MB1[0]*r4 + MB1[1]*r5 + MB1[2]*r6 + MB1[3]*r7;
  return out;
}

export function evalSpectralKM(wW, wY, wM, wB, out = _rgbTmp, off = 0) {
  evalSpectralKMLin(wW, wY, wM, wB, out, off);
  out[off] = linToSrgb01(out[off]);
  out[off + 1] = linToSrgb01(out[off + 1]);
  out[off + 2] = linToSrgb01(out[off + 2]);
  return out;
}

export function srgb01ToLatent(r, g, b, out = _latA, off = 0) {
  srgb01ToPigmentWeights(r, g, b, out, off);
  evalSpectralKMLin(out[off], out[off + 1], out[off + 2], out[off + 3], _rgbTmp, 0);
  out[off + 4] = srgbToLin01(r) - _rgbTmp[0];
  out[off + 5] = srgbToLin01(g) - _rgbTmp[1];
  out[off + 6] = srgbToLin01(b) - _rgbTmp[2];
  return out;
}

export function latentToSrgb01(lat, off = 0, out = _rgbTmp, outOff = 0) {
  evalSpectralKMLin(lat[off], lat[off + 1], lat[off + 2], lat[off + 3], out, outOff);
  out[outOff] = linToSrgb01(out[outOff] + lat[off + 4]);
  out[outOff + 1] = linToSrgb01(out[outOff + 1] + lat[off + 5]);
  out[outOff + 2] = linToSrgb01(out[outOff + 2] + lat[off + 6]);
  return out;
}

export function mixboxLerp01(r1, g1, b1, r2, g2, b2, t, out = _rgbTmp, off = 0) {
  if (t <= 0) {
    out[off] = r1 < 0 ? 0 : (r1 > 1 ? 1 : r1);
    out[off + 1] = g1 < 0 ? 0 : (g1 > 1 ? 1 : g1);
    out[off + 2] = b1 < 0 ? 0 : (b1 > 1 ? 1 : b1);
    return out;
  }
  if (t >= 1) {
    out[off] = r2 < 0 ? 0 : (r2 > 1 ? 1 : r2);
    out[off + 1] = g2 < 0 ? 0 : (g2 > 1 ? 1 : g2);
    out[off + 2] = b2 < 0 ? 0 : (b2 > 1 ? 1 : b2);
    return out;
  }
  srgb01ToLatent(r1, g1, b1, _latA, 0);
  srgb01ToLatent(r2, g2, b2, _latB, 0);
  const inv = 1.0 - t;
  for (let i = 0; i < 7; i++) {
    _latMix[i] = _latA[i] * inv + _latB[i] * t;
  }
  return latentToSrgb01(_latMix, 0, out, off);
}

export function mixboxLerp255(r1, g1, b1, r2, g2, b2, t, out = _rgbTmp, off = 0) {
  if (t <= 0) {
    out[off] = r1; out[off + 1] = g1; out[off + 2] = b1;
    return out;
  }
  if (t >= 1) {
    out[off] = r2; out[off + 1] = g2; out[off + 2] = b2;
    return out;
  }
  mixboxLerp01(r1 / 255, g1 / 255, b1 / 255, r2 / 255, g2 / 255, b2 / 255, t, _rgbTmp, 0);
  out[off] = _rgbTmp[0] * 255;
  out[off + 1] = _rgbTmp[1] * 255;
  out[off + 2] = _rgbTmp[2] * 255;
  return out;
}

export function mixboxLerpHex(hex1, hex2, t = 0.5) {
  const s1 = (hex1 || '#000000').replace('#', '');
  const s2 = (hex2 || '#000000').replace('#', '');
  const n1 = parseInt(s1.length === 3 ? s1.replace(/(.)/g, '$1$1') : s1, 16) || 0;
  const n2 = parseInt(s2.length === 3 ? s2.replace(/(.)/g, '$1$1') : s2, 16) || 0;
  mixboxLerp01(
    ((n1 >> 16) & 255) / 255,
    ((n1 >> 8) & 255) / 255,
    (n1 & 255) / 255,
    ((n2 >> 16) & 255) / 255,
    ((n2 >> 8) & 255) / 255,
    (n2 & 255) / 255,
    Math.max(0, Math.min(1, t)),
    _rgbTmp,
    0
  );
  const rh = Math.max(0, Math.min(255, Math.round(_rgbTmp[0] * 255))).toString(16).padStart(2, '0');
  const gh = Math.max(0, Math.min(255, Math.round(_rgbTmp[1] * 255))).toString(16).padStart(2, '0');
  const bh = Math.max(0, Math.min(255, Math.round(_rgbTmp[2] * 255))).toString(16).padStart(2, '0');
  return `#${rh}${gh}${bh}`;
}

/**
 * Self-contained WebGL2 GLSL Mixbox spectral pigment library.
 * Exports:
 * - struct MixboxLatent { vec4 w; vec3 r; };
 * - mixboxToLatent / mixboxFromLatent / mixboxFromAccum / mixboxLerp
 * - mixPaintCol / mixPremulPaint (drop-in replacements for all paint shaders)
 * - rgbToRyb01 / rybToRgb01 / rybToRgb01Match (clean Mixbox-backed fallbacks)
 */
export const GLSL_MIXBOX_MIX = `
struct MixboxLatent {
  vec4 w;
  vec3 r;
};

float rgbLuma(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

vec3 mixboxLinToSrgb(vec3 c) {
  vec3 x = clamp(c, 0.0, 1.0);
  vec3 hi = 1.055 * pow(max(x, vec3(0.0031308)), vec3(1.0 / 2.4)) - 0.055;
  vec3 lo = 12.92 * x;
  return mix(hi, lo, step(x, vec3(0.0031308)));
}

vec3 mixboxSrgbToLin(vec3 c) {
  vec3 x = clamp(c, 0.0, 1.0);
  vec3 hi = pow(max((x + 0.055) / 1.055, vec3(0.0031308)), vec3(2.4));
  vec3 lo = x / 12.92;
  return mix(hi, lo, step(x, vec3(0.04045)));
}

vec4 mixboxLinToWeights(vec3 l) {
  vec3 x = l / max(l + 0.22 * (1.0 - l), vec3(0.00001));
  float minC = min(x.r, min(x.g, x.b));
  float maxC = max(x.r, max(x.g, x.b));
  float k3 = (1.0 - maxC) * 0.33333333;
  float blueDom = max(0.0, x.b - max(x.r, x.g));
  float pY = (maxC - x.b) + k3;
  float pM = (maxC - x.g) * (1.0 - 0.90 * blueDom) + k3;
  float pB = (maxC - x.r) * (1.0 + 0.90 * blueDom) + k3;
  float pSum = pY + pM + pB;
  if (pSum < 0.000001) return vec4(1.0, 0.0, 0.0, 0.0);
  float chr = (1.0 - minC) / pSum;
  return vec4(minC, pY * chr, pM * chr, pB * chr);
}

vec4 mixboxSrgbToWeights(vec3 c) {
  return mixboxLinToWeights(mixboxSrgbToLin(c));
}

vec4 mixboxKmVec4(vec4 K) {
  vec4 r = max(K, vec4(0.0));
  return 1.0 + r - sqrt(r * r + 2.0 * r);
}

vec3 mixboxEvalKMLin(vec4 w) {
  vec4 wS = max(w, vec4(0.0));
  float wSum = wS.x + wS.y + wS.z + wS.w;
  if (wSum > 0.00001) wS /= wSum;
  else wS = vec4(1.0, 0.0, 0.0, 0.0);

  vec4 K0 = wS.x * vec4(0.0800, 0.0800, 0.0800, 0.0800)
          + wS.y * vec4(5.5150, 5.4600, 5.2950, 0.1250)
          + wS.z * vec4(0.0150, 0.0700, 0.2350, 5.2400)
          + wS.w * vec4(0.0150, 0.0150, 0.0150, 0.1800);

  vec4 K1 = wS.x * vec4(0.0800, 0.0800, 0.0800, 0.0800)
          + wS.y * vec4(0.0150, 0.0150, 0.0150, 0.0150)
          + wS.z * vec4(5.0750, 1.0050, 0.0700, 0.0150)
          + wS.w * vec4(0.4550, 4.5250, 5.4600, 5.5150);

  vec4 R0 = mixboxKmVec4(K0);
  vec4 R1 = mixboxKmVec4(K1);

  float lr = dot(R0, vec4( 0.002016,  0.072579, -0.095651, -0.371170))
           + dot(R1, vec4(-0.214011,  0.715617,  0.750135,  0.140485));
  float lg = dot(R0, vec4(-0.011056, -0.088435,  0.082564,  0.415809))
           + dot(R1, vec4( 0.453349,  0.111260,  0.032993,  0.003516));
  float lb = dot(R0, vec4( 0.147000,  0.708000,  0.251000, -0.023500))
           + dot(R1, vec4(-0.043000, -0.029000, -0.009000, -0.001500));

  return vec3(lr, lg, lb);
}

vec3 mixboxEvalKM(vec4 w) {
  return mixboxLinToSrgb(mixboxEvalKMLin(w));
}

MixboxLatent mixboxToLatent(vec3 col) {
  vec3 c = clamp(col, 0.0, 1.0);
  vec3 l = mixboxSrgbToLin(c);
  vec4 w = mixboxLinToWeights(l);
  vec3 km = mixboxEvalKMLin(w);
  return MixboxLatent(w, l - km);
}

vec3 mixboxFromLatent(MixboxLatent z) {
  return mixboxLinToSrgb(mixboxEvalKMLin(z.w) + z.r);
}

vec3 mixboxFromAccum(vec4 wSum, vec3 rSum, float invW) {
  return mixboxLinToSrgb(mixboxEvalKMLin(wSum * invW) + rSum * invW);
}

vec3 mixboxLerp(vec3 colA, vec3 colB, float t) {
  float tc = clamp(t, 0.0, 1.0);
  if (tc <= 0.0001) return clamp(colA, 0.0, 1.0);
  if (tc >= 0.9999) return clamp(colB, 0.0, 1.0);
  vec3 diffAB = colA - colB;
  if (dot(diffAB, diffAB) <= 0.000004) return clamp(mix(colA, colB, tc), 0.0, 1.0);
  MixboxLatent a = mixboxToLatent(colA);
  MixboxLatent b = mixboxToLatent(colB);
  return mixboxLinToSrgb(mixboxEvalKMLin(mix(a.w, b.w, tc)) + mix(a.r, b.r, tc));
}

// Legacy 3D fallback helpers (kept smooth & Mixbox-backed, zero 2.4x spikes)
vec3 rgbToRyb01(vec3 c) {
  vec4 w = mixboxSrgbToWeights(c);
  return clamp(vec3(w.y, w.z, w.w), 0.0, 1.0);
}

vec3 rybToRgb01(vec3 ryb) {
  vec3 c = clamp(ryb, 0.0, 1.0);
  float wW = max(0.0, 1.0 - (c.x + c.y + c.z));
  return mixboxEvalKM(vec4(wW, c.x, c.y, c.z));
}

vec3 rybToRgb01Match(vec3 ryb, float targetL) {
  return rybToRgb01(ryb);
}

vec3 mixPaintCol(vec3 colA, vec3 colB, float t, int phys) {
  if (phys == 0) return mix(colA, colB, t);
  return mixboxLerp(colA, colB, t);
}

vec4 mixPremulPaint(vec4 pA, vec4 pB, float t, int phys) {
  if (phys == 0) return mix(pA, pB, t);
  float outA = mix(pA.a, pB.a, t);
  if (outA <= 0.0035) return vec4(0.0);
  if (pA.a <= 0.0035) return pB * t;
  if (pB.a <= 0.0035) return pA * (1.0 - t);
  float wB = clamp((pB.a * t) / outA, 0.0, 1.0);
  vec3 rawA = clamp(pA.rgb / pA.a, 0.0, 1.0);
  vec3 rawB = clamp(pB.rgb / pB.a, 0.0, 1.0);
  vec3 cA = mix(rawB, rawA, smoothstep(0.008, 0.035, pA.a));
  vec3 cB = mix(rawA, rawB, smoothstep(0.008, 0.035, pB.a));
  vec3 cMix = mixboxLerp(cA, cB, wB);
  return vec4(clamp(cMix * outA, 0.0, outA), outA);
}
`;
