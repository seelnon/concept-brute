// Global Illumination (GI) Skybox Analyzer & Perceptual Lighting Engine
// Analyzes skybox panoramas into physical lighting fields (sun key, sky zenith, horizon fog haze,
// ground bounce, OKLCH gamut chroma ceiling) and transforms colors/palettes/3D-LUTs in real time.

import {
  clamp,
  hexToRgb,
  rgbToHex,
  rgbToOklab,
  oklabToRgb,
  rgbToOklch
} from './colorUtils.js';

export const GI_STORAGE_KEY = 'global_gi_engine_state_v1';

// 11 Built-in Elden Ring skybox presets in /src/env/
export const BUILTIN_SKYBOXES = [
  {
    id: 'limgrave_clear',
    num: '01',
    name: 'LIMGRAVE CLEAR',
    url: new URL('./env/Limgrave Clear.jpg', import.meta.url).href,
    fallback: {
      sunKey: [1.08, 1.02, 0.90],
      skyAmbient: [0.64, 0.77, 0.90],
      horizonHaze: [0.76, 0.79, 0.74],
      groundBounce: [0.28, 0.31, 0.22],
      maxChroma90: 0.145,
      avgL: 0.62,
      swatches: ['#EFEAD8', '#B8C4B6', '#798571', '#384031']
    }
  },
  {
    id: 'limgrave_fog',
    num: '02',
    name: 'LIMGRAVE FOG',
    url: new URL('./env/Limgrave Fog.jpg', import.meta.url).href,
    fallback: {
      sunKey: [0.82, 0.85, 0.83],
      skyAmbient: [0.66, 0.71, 0.70],
      horizonHaze: [0.70, 0.73, 0.70],
      groundBounce: [0.34, 0.37, 0.34],
      maxChroma90: 0.068,
      avgL: 0.63,
      swatches: ['#DCE2DF', '#A8B1AD', '#7B8480', '#4A514E']
    }
  },
  {
    id: 'liurnia_lakes',
    num: '03',
    name: 'LIURNIA LAKES',
    url: new URL('./env/Liurnia of the Lakes.jpg', import.meta.url).href,
    fallback: {
      sunKey: [0.88, 0.94, 0.98],
      skyAmbient: [0.58, 0.72, 0.80],
      horizonHaze: [0.68, 0.76, 0.78],
      groundBounce: [0.26, 0.34, 0.38],
      maxChroma90: 0.095,
      avgL: 0.58,
      swatches: ['#DCE9EE', '#8EABB8', '#5B7481', '#2B3A42']
    }
  },
  {
    id: 'liurnia_night',
    num: '04',
    name: 'LIURNIA NIGHT',
    url: new URL('./env/Liurnia Night.jpg', import.meta.url).href,
    fallback: {
      sunKey: [0.46, 0.60, 0.84],
      skyAmbient: [0.20, 0.30, 0.50],
      horizonHaze: [0.24, 0.34, 0.48],
      groundBounce: [0.08, 0.12, 0.20],
      maxChroma90: 0.088,
      avgL: 0.28,
      swatches: ['#7395C6', '#3B567D', '#22334D', '#101826']
    }
  },
  {
    id: 'raya_lucaria',
    num: '05',
    name: 'RAYA LUCARIA',
    url: new URL('./env/Academy of Raya Lucaria.jpg', import.meta.url).href,
    fallback: {
      sunKey: [0.64, 0.84, 0.94],
      skyAmbient: [0.22, 0.44, 0.56],
      horizonHaze: [0.28, 0.46, 0.54],
      groundBounce: [0.12, 0.20, 0.26],
      maxChroma90: 0.115,
      avgL: 0.36,
      swatches: ['#8BC8DC', '#396E82', '#234959', '#192630']
    }
  },
  {
    id: 'stormveil_castle',
    num: '06',
    name: 'STORMVEIL GALE',
    url: new URL('./env/Stormveil Castle.jpg', import.meta.url).href,
    fallback: {
      sunKey: [0.80, 0.88, 0.82],
      skyAmbient: [0.46, 0.58, 0.54],
      horizonHaze: [0.52, 0.60, 0.56],
      groundBounce: [0.22, 0.26, 0.23],
      maxChroma90: 0.072,
      avgL: 0.49,
      swatches: ['#CBDAD1', '#889B91', '#5D6E65', '#343D38']
    }
  },
  {
    id: 'scarlet_rot',
    num: '07',
    name: 'SCARLET ROT SKY',
    url: new URL('./env/Lake of Rot.jpg', import.meta.url).href,
    fallback: {
      sunKey: [0.96, 0.52, 0.34],
      skyAmbient: [0.68, 0.30, 0.22],
      horizonHaze: [0.66, 0.34, 0.26],
      groundBounce: [0.34, 0.16, 0.14],
      maxChroma90: 0.145,
      avgL: 0.46,
      swatches: ['#D78859', '#994836', '#7A3E32', '#4D231C']
    }
  },
  {
    id: 'mt_gelmir',
    num: '08',
    name: 'MT. GELMIR',
    url: new URL('./env/Mt. Gelmir.jpg', import.meta.url).href,
    fallback: {
      sunKey: [1.02, 0.68, 0.40],
      skyAmbient: [0.54, 0.38, 0.32],
      horizonHaze: [0.56, 0.42, 0.36],
      groundBounce: [0.22, 0.14, 0.12],
      maxChroma90: 0.120,
      avgL: 0.42,
      swatches: ['#E49E5A', '#966246', '#624136', '#2E1E19']
    }
  },
  {
    id: 'golden_erdtree',
    num: '09',
    name: 'GOLDEN ERDTREE',
    url: new URL('./env/Erd Tree.jpg', import.meta.url).href,
    fallback: {
      sunKey: [1.14, 1.06, 0.66],
      skyAmbient: [0.76, 0.74, 0.50],
      horizonHaze: [0.78, 0.76, 0.58],
      groundBounce: [0.36, 0.34, 0.22],
      maxChroma90: 0.125,
      avgL: 0.66,
      swatches: ['#E7DFB0', '#B0A976', '#7C7850', '#4A472F']
    }
  },
  {
    id: 'royal_capital',
    num: '10',
    name: 'ROYAL CAPITAL',
    url: new URL('./env/Royal Capital.jpg', import.meta.url).href,
    fallback: {
      sunKey: [1.08, 0.88, 0.56],
      skyAmbient: [0.70, 0.60, 0.46],
      horizonHaze: [0.72, 0.64, 0.52],
      groundBounce: [0.32, 0.26, 0.20],
      maxChroma90: 0.115,
      avgL: 0.56,
      swatches: ['#EAD09A', '#AD926A', '#756147', '#3D3224']
    }
  },
  {
    id: 'farum_azula',
    num: '11',
    name: 'FARUM AZULA',
    url: new URL('./env/Farum Azula.jpg', import.meta.url).href,
    fallback: {
      sunKey: [1.02, 0.90, 0.74],
      skyAmbient: [0.58, 0.56, 0.52],
      horizonHaze: [0.64, 0.60, 0.56],
      groundBounce: [0.28, 0.26, 0.23],
      maxChroma90: 0.088,
      avgL: 0.52,
      swatches: ['#E4D3BA', '#9C8F7C', '#6E665C', '#3B3630']
    }
  }
];

function srgb01ToLin(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function linToSrgb01(x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

function linRgbToOkLab(r, g, b) {
  const l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
  const m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
  const s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
  const l_ = Math.cbrt(Math.max(0, l));
  const m_ = Math.cbrt(Math.max(0, m));
  const s_ = Math.cbrt(Math.max(0, s));
  return {
    L: 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
    a: 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
    b: 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
  };
}

function okLabToLinRaw(L, a, b) {
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.2914855480 * b;
  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
  ];
}

function linTripletToHex(rgb01) {
  return rgbToHex(
    Math.round(clamp(linToSrgb01(rgb01[0]), 0, 1) * 255),
    Math.round(clamp(linToSrgb01(rgb01[1]), 0, 1) * 255),
    Math.round(clamp(linToSrgb01(rgb01[2]), 0, 1) * 255)
  );
}

// Compute physical GI stats + 4 representative palette chips from real skybox pixels
export function analyzeSkyboxImageElement(img) {
  const w = 64;
  const h = 32;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;

  let skyR = 0, skyG = 0, skyB = 0, skyW = 0;
  let horR = 0, horG = 0, horB = 0, horW = 0;
  let gndR = 0, gndG = 0, gndB = 0, gndW = 0;
  let totalL = 0;

  const samples = [];
  const chromas = [];

  for (let y = 0; y < h; y++) {
    const ny = y / (h - 1);
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const sr = data[idx] / 255;
      const sg = data[idx + 1] / 255;
      const sb = data[idx + 2] / 255;
      const lr = srgb01ToLin(sr);
      const lg = srgb01ToLin(sg);
      const lb = srgb01ToLin(sb);
      const lab = linRgbToOkLab(lr, lg, lb);
      const C = Math.hypot(lab.a, lab.b);
      const lum = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;

      totalL += lab.L;
      chromas.push(C);
      samples.push({ sr, sg, sb, lr, lg, lb, L: lab.L, C, lum, ny });

      if (ny < 0.42) {
        const weight = 0.6 + 0.4 * (1 - ny / 0.42);
        skyR += lr * weight;
        skyG += lg * weight;
        skyB += lb * weight;
        skyW += weight;
      }
      if (ny >= 0.34 && ny <= 0.66) {
        const midFocus = 1 - Math.abs(ny - 0.5) / 0.18;
        const wH = Math.max(0.15, midFocus);
        horR += lr * wH;
        horG += lg * wH;
        horB += lb * wH;
        horW += wH;
      }
      if (ny > 0.56) {
        const wG = 0.5 + 0.5 * ((ny - 0.56) / 0.44);
        gndR += lr * wG;
        gndG += lg * wG;
        gndB += lb * wG;
        gndW += wG;
      }
    }
  }

  const n = samples.length || 1;
  const avgL = totalL / n;
  chromas.sort((a, b) => a - b);
  const maxChroma90 = chromas[Math.min(chromas.length - 1, Math.floor(chromas.length * 0.90))] || 0.08;

  // Brightest top-14% weighted upper sky samples define sun key color & energy
  const upperSamples = samples.filter(s => s.ny < 0.68).sort((a, b) => (b.lum + b.C * 0.2) - (a.lum + a.C * 0.2));
  const peakCount = Math.max(8, Math.floor(upperSamples.length * 0.14));
  let sunR = 0, sunG = 0, sunB = 0;
  for (let i = 0; i < peakCount; i++) {
    const p = upperSamples[i];
    sunR += p.lr;
    sunG += p.lg;
    sunB += p.lb;
  }
  sunR /= peakCount;
  sunG /= peakCount;
  sunB /= peakCount;

  const skyAmb = [skyR / (skyW || 1), skyG / (skyW || 1), skyB / (skyW || 1)];
  const horHaze = [horR / (horW || 1), horG / (horW || 1), horB / (horW || 1)];
  const gndBounce = [gndR / (gndW || 1), gndG / (gndW || 1), gndB / (gndW || 1)];

  // 4 Representative swatch chips: [keyLight, upperMid, horizonHaze, deepShadow]
  const pickQuantileColor = (arr, q) => {
    if (!arr.length) return '#777777';
    const sorted = [...arr].sort((a, b) => a.L - b.L);
    const center = Math.floor(clamp(q, 0, 1) * (sorted.length - 1));
    const span = Math.max(3, Math.floor(sorted.length * 0.04));
    const lo = Math.max(0, center - span);
    const hi = Math.min(sorted.length - 1, center + span);
    let r = 0, g = 0, b = 0, cnt = 0;
    for (let i = lo; i <= hi; i++) {
      r += sorted[i].sr;
      g += sorted[i].sg;
      b += sorted[i].sb;
      cnt++;
    }
    return rgbToHex(Math.round((r / cnt) * 255), Math.round((g / cnt) * 255), Math.round((b / cnt) * 255));
  };

  const chip0 = linTripletToHex([clamp(sunR, 0, 1), clamp(sunG, 0, 1), clamp(sunB, 0, 1)]);
  const chip1 = pickQuantileColor(samples, 0.70);
  const chip2 = linTripletToHex(horHaze);
  const chip3 = pickQuantileColor(samples, 0.14);

  // Convert raw linear averages -> display-sRGB stabilized sky illumination channels
  const toIllum = (rgb, floorLift = 0) => [
    linToSrgb01(clamp(rgb[0] + floorLift, 0.02, 1.35)),
    linToSrgb01(clamp(rgb[1] + floorLift, 0.02, 1.35)),
    linToSrgb01(clamp(rgb[2] + floorLift, 0.02, 1.35))
  ];

  // Convert back via gamma-balanced incident light vector for crisp shading
  const sunSrgb = [
    clamp(linToSrgb01(clamp(sunR, 0.03, 1)) * 1.16, 0.10, 1.25),
    clamp(linToSrgb01(clamp(sunG, 0.03, 1)) * 1.16, 0.10, 1.25),
    clamp(linToSrgb01(clamp(sunB, 0.03, 1)) * 1.16, 0.10, 1.25)
  ];

  const stats = {
    sunKey: sunSrgb,
    skyAmbient: toIllum(skyAmb, 0.04),
    horizonHaze: toIllum(horHaze, 0.05),
    groundBounce: toIllum(gndBounce, 0.015),
    maxChroma90: clamp(maxChroma90, 0.03, 0.24),
    avgL: clamp(avgL, 0.18, 0.85),
    swatches: [chip0, chip1, chip2, chip3]
  };

  canvas.width = 1;
  canvas.height = 1;
  return stats;
}

function normalizeSrgbIllumToLin(triplet) {
  return [
    srgb01ToLin(clamp(triplet[0], 0, 1.25)),
    srgb01ToLin(clamp(triplet[1], 0, 1.25)),
    srgb01ToLin(clamp(triplet[2], 0, 1.25))
  ];
}

// Fast pure procedural GI evaluation in Linear sRGB + OKLab/OKLCH
// Produces natural sky fill in shadows, key sun tint on lit forms, aerial haze scatter,
// camera exposure multiplier hook, and weather chroma clamp.
export function applyGiToRgb01(r01, g01, b01, skyStats, params = {}) {
  const strength = clamp((params.strength ?? 80) / 100, 0, 1);
  if (strength <= 0.001 || !skyStats) {
    return [r01, g01, b01];
  }

  const hazeRatio = clamp((params.haze ?? 35) / 100, 0, 1);
  const sunRatio = clamp((params.sunInfluence ?? 65) / 100, 0, 1);
  const chromaClampRatio = clamp((params.chromaClamp ?? 60) / 100, 0, 1);
  const exposureEV = clamp(Number(params.cameraExposureEV) || 0, -4, 4);
  const exposureGain = exposureEV !== 0 ? Math.pow(2, exposureEV) : 1;

  const baseLr = srgb01ToLin(clamp(r01, 0, 1));
  const baseLg = srgb01ToLin(clamp(g01, 0, 1));
  const baseLb = srgb01ToLin(clamp(b01, 0, 1));

  const baseLab = linRgbToOkLab(baseLr, baseLg, baseLb);
  const L_ok = clamp(baseLab.L, 0, 1);

  const sunLin = normalizeSrgbIllumToLin(skyStats.sunKey || [1, 1, 1]);
  const skyLin = normalizeSrgbIllumToLin(skyStats.skyAmbient || [0.6, 0.65, 0.72]);
  const horLin = normalizeSrgbIllumToLin(skyStats.horizonHaze || [0.65, 0.65, 0.65]);
  const gndLin = normalizeSrgbIllumToLin(skyStats.groundBounce || [0.22, 0.22, 0.22]);

  // Shadow fill uses ground bounce -> sky hemisphere; direct light rises on mid/light values
  const hemiT = clamp(0.18 + 0.82 * L_ok, 0, 1);
  const ambR = gndLin[0] + (skyLin[0] - gndLin[0]) * hemiT;
  const ambG = gndLin[1] + (skyLin[1] - gndLin[1]) * hemiT;
  const ambB = gndLin[2] + (skyLin[2] - gndLin[2]) * hemiT;

  const sunLum = Math.max(0.08, 0.2126 * sunLin[0] + 0.7152 * sunLin[1] + 0.0722 * sunLin[2]);
  const ambLum = Math.max(0.06, 0.2126 * ambR + 0.7152 * ambG + 0.0722 * ambB);

  // Normalize overall brightness slightly so dark night scenes tint deeply without turning 100% illegible black
  // while still accurately lowering highlight ceiling according to sky luminance
  const sceneBrightnessRef = clamp(0.45 + 0.72 * clamp(skyStats.avgL || 0.5, 0.18, 0.85), 0.55, 1.18);
  const sunW = clamp((0.12 + 0.88 * Math.pow(L_ok, 0.85)) * sunRatio, 0, 1);

  // Combine ambient fill + directional sun key balanced for painterly albedo shading
  const lightNormAmb = sceneBrightnessRef / Math.max(0.28, ambLum * 0.55 + 0.45);
  const lightNormSun = sceneBrightnessRef / Math.max(0.32, sunLum * 0.50 + 0.50);

  const illAmbR = ambR * (0.45 + 0.55 * lightNormAmb);
  const illAmbG = ambG * (0.45 + 0.55 * lightNormAmb);
  const illAmbB = ambB * (0.45 + 0.55 * lightNormAmb);

  const illSunR = sunLin[0] * (0.55 + 0.45 * lightNormSun);
  const illSunG = sunLin[1] * (0.55 + 0.45 * lightNormSun);
  const illSunB = sunLin[2] * (0.55 + 0.45 * lightNormSun);

  const incR = (illAmbR * (1 - sunW) + illSunR * sunW) * exposureGain;
  const incG = (illAmbG * (1 - sunW) + illSunG * sunW) * exposureGain;
  const incB = (illAmbB * (1 - sunW) + illSunB * sunW) * exposureGain;

  // Reflected diffuse light + subtle shadowed environment bounce lift
  const bounceWeight = Math.pow(1 - L_ok, 1.7) * (0.045 + 0.08 * hazeRatio);
  let giLr = baseLr * incR + gndLin[0] * bounceWeight * exposureGain;
  let giLg = baseLg * incG + gndLin[1] * bounceWeight * exposureGain;
  let giLb = baseLb * incB + gndLin[2] * bounceWeight * exposureGain;

  // Atmospheric haze scatter: shifts darks/mids toward aerial horizon veil gently
  if (hazeRatio > 0.005) {
    const aerialWeight = hazeRatio * (0.10 + 0.24 * (1 - L_ok * 0.55));
    giLr = giLr * (1 - aerialWeight) + horLin[0] * exposureGain * aerialWeight;
    giLg = giLg * (1 - aerialWeight) + horLin[1] * exposureGain * aerialWeight;
    giLb = giLb * (1 - aerialWeight) + horLin[2] * exposureGain * aerialWeight;
  }

  // Soft highlight compression if exposure + sun push above 1.0
  const maxC = Math.max(giLr, giLg, giLb);
  if (maxC > 0.85) {
    const over = maxC - 0.85;
    const comp = 0.85 + over / (1 + over * 1.35);
    const sc = comp / maxC;
    giLr *= sc;
    giLg *= sc;
    giLb *= sc;
  }

  // Convert back to OKLab to apply atmospheric chroma gamut clamp cleanly
  let giLab = linRgbToOkLab(clamp(giLr, 0, 1), clamp(giLg, 0, 1), clamp(giLb, 0, 1));
  if (chromaClampRatio > 0.005) {
    const C = Math.hypot(giLab.a, giLab.b);
    if (C > 1e-4) {
      // Foggy / low-chroma skies clamp electric neons down smoothly while sunlit bright colors keep gentle glow
      const skyNaturalCap = clamp((skyStats.maxChroma90 || 0.11) * (1.28 - hazeRatio * 0.36) + sunRatio * 0.045, 0.055, 0.24);
      const maxAllowed = 0.33 * (1 - chromaClampRatio) + skyNaturalCap * chromaClampRatio;
      if (C > maxAllowed) {
        // Soft shoulder compression above 75% of maxAllowed so transitions stay smooth
        const knee = maxAllowed * 0.72;
        const clampedC = C <= knee ? C : (knee + (maxAllowed - knee) * Math.tanh((C - knee) / Math.max(0.04, maxAllowed - knee)));
        const k = clampedC / C;
        giLab.a *= k;
        giLab.b *= k;
      }
    }
  }

  // Blend in OKLab between unmodified base pigment and GI-lit color by strength
  const outL = clamp(baseLab.L + (giLab.L - baseLab.L) * strength, 0, 1);
  const outA = baseLab.a + (giLab.a - baseLab.a) * strength;
  const outB = baseLab.b + (giLab.b - baseLab.b) * strength;

  // Gamut-safe OKLab -> sRGB [0..255] via oklabToRgb (expects L 0..100)
  const safeRgb = oklabToRgb(outL * 100, outA, outB, true);
  return [
    clamp(safeRgb.r / 255, 0, 1),
    clamp(safeRgb.g / 255, 0, 1),
    clamp(safeRgb.b / 255, 0, 1)
  ];
}

export function applyGiToHex(hex, skyStats, params = {}) {
  const rgb = hexToRgb(hex);
  const out = applyGiToRgb01(rgb.r / 255, rgb.g / 255, rgb.b / 255, skyStats, params);
  return rgbToHex(
    Math.round(out[0] * 255),
    Math.round(out[1] * 255),
    Math.round(out[2] * 255)
  );
}

// Analytical Curve Transfer for Color Correction ("TRANSFER TO CURVES"):
// Evaluates representative tonal & chroma probes through the active skybox GI model
// and fits Painterly/OKLab/OKLCH curve control points & sliders accurately.
export function computeGiCurveTransfer(skyStats, params = {}) {
  const levels = [0.06, 0.25, 0.50, 0.75, 0.94];
  const lPts = [];
  const aPts = [];
  const bPts = [];

  for (let i = 0; i < levels.length; i++) {
    const v = levels[i];
    const s = linToSrgb01(v);
    const baseLab = rgbToOklab(Math.round(s * 255), Math.round(s * 255), Math.round(s * 255));
    const giOut = applyGiToRgb01(s, s, s, skyStats, params);
    const giLab = rgbToOklab(
      Math.round(giOut[0] * 255),
      Math.round(giOut[1] * 255),
      Math.round(giOut[2] * 255)
    );
    const x = clamp(baseLab.L / 100, 0, 1);
    const yL = clamp(giLab.L / 100, 0, 1);
    // OKLab curve scales: +/-0.22 * 0.5 => offset * (1 / 0.22) centered at 0.5
    const yA = clamp(0.5 + giLab.a / 0.22, 0.04, 0.96);
    const yB = clamp(0.5 + giLab.b / 0.22, 0.04, 0.96);
    lPts.push({ x: i === 0 ? 0 : (i === levels.length - 1 ? 1 : x), y: yL });
    aPts.push({ x: i === 0 ? 0 : (i === levels.length - 1 ? 1 : x), y: yA });
    bPts.push({ x: i === 0 ? 0 : (i === levels.length - 1 ? 1 : x), y: yB });
  }

  // Ensure endpoints span [0..1] monotonically
  lPts[0].x = 0;
  lPts[lPts.length - 1].x = 1;
  aPts[0].x = 0;
  aPts[aPts.length - 1].x = 1;
  bPts[0].x = 0;
  bPts[bPts.length - 1].x = 1;

  // Estimate chroma scale factor across canonical RGBYCM probes
  const probes = [
    [0.85, 0.18, 0.18],
    [0.85, 0.80, 0.15],
    [0.18, 0.78, 0.30],
    [0.18, 0.72, 0.84],
    [0.22, 0.36, 0.88],
    [0.78, 0.24, 0.76]
  ];
  let sumInC = 0;
  let sumOutC = 0;
  for (let i = 0; i < probes.length; i++) {
    const p = probes[i];
    const inLch = rgbToOklch(Math.round(p[0] * 255), Math.round(p[1] * 255), Math.round(p[2] * 255));
    const gi = applyGiToRgb01(p[0], p[1], p[2], skyStats, params);
    const outLch = rgbToOklch(Math.round(gi[0] * 255), Math.round(gi[1] * 255), Math.round(gi[2] * 255));
    sumInC += inLch.C;
    sumOutC += outLch.C;
  }
  const cRatio = sumInC > 1e-4 ? (sumOutC / sumInC) : 1;
  const chromaSlider = Math.round(clamp((cRatio - 1) * 100, -90, 60));

  // Estimate warm/cool split bias between shadows and highlights
  const WARM_COS = Math.cos(36 * Math.PI / 180);
  const WARM_SIN = Math.sin(36 * Math.PI / 180);
  const shA = (aPts[0].y - 0.5) * 0.22;
  const shB = (bPts[0].y - 0.5) * 0.22;
  const hiA = (aPts[aPts.length - 1].y - 0.5) * 0.22;
  const hiB = (bPts[bPts.length - 1].y - 0.5) * 0.22;

  const shWarm = shA * WARM_COS + shB * WARM_SIN;
  const hiWarm = hiA * WARM_COS + hiB * WARM_SIN;

  return {
    lPts,
    aPts,
    bPts,
    sliders: {
      chroma: chromaSlider,
      shadowTemp: Math.round(clamp((shWarm / 0.11) * 65, -80, 80)),
      highlightTemp: Math.round(clamp((hiWarm / 0.11) * 65, -80, 80)),
      exposure: Number(clamp(Math.log2(Math.max(0.25, (lPts[2].y || 0.5) / 0.5)), -1.5, 1.5).toFixed(2))
    }
  };
}

let _sharedGiInstance = null;
export function getSharedGiEngine() {
  return _sharedGiInstance;
}

export class GiEngine {
  constructor() {
    _sharedGiInstance = this;
    this.storage = null;
    this.onChange = null;
    this.enabled = false;
    this.showGiBar = true;
    this.drawerOpen = false;
    this.activeSkyboxId = 'scarlet_rot'; // 07. SCARLET ROT SKY by default
    this.strength = 80;
    this.haze = 35;
    this.sunInfluence = 65;
    this.chromaClamp = 60;
    this.cameraExposureEV = 0; // External light hook for upcoming Camera Exposure feature

    this.builtinSkyboxes = BUILTIN_SKYBOXES.map(b => ({
      ...b,
      custom: false,
      stats: { ...b.fallback, swatches: [...b.fallback.swatches] },
      analyzed: false
    }));
    this.customSkyboxes = []; // [{ id, num, name, dataUrl, custom: true, stats }]

    this._imageCache = new Map();
    this._hexCache = new Map();
    this._cacheSig = '';

    // Pre-analyze built-in skyboxes lazily in the background
    this._preanalyzeBuiltins();
  }

  setStorage(storage) {
    this.storage = storage || null;
  }

  getAllSkyboxes() {
    return [...this.builtinSkyboxes, ...this.customSkyboxes];
  }

  getSkyboxById(id) {
    const all = this.getAllSkyboxes();
    return all.find(s => s.id === id) || all.find(s => s.id === 'scarlet_rot') || all[0];
  }

  getActiveSkybox() {
    return this.getSkyboxById(this.activeSkyboxId);
  }

  isEnabled() {
    return !!this.enabled;
  }

  setCameraExposureEV(ev) {
    const next = clamp(Number(ev) || 0, -4, 4);
    if (Math.abs(next - this.cameraExposureEV) < 0.001) return;
    this.cameraExposureEV = next;
    this._invalidateCache();
    this._notifyChange();
  }

  _invalidateCache() {
    this._hexCache.clear();
    this._cacheSig = `${this.activeSkyboxId}:${this.strength}:${this.haze}:${this.sunInfluence}:${this.chromaClamp}:${this.cameraExposureEV}`;
  }

  _notifyChange({ persist = true, ...meta } = {}) {
    if (persist) this.saveGlobalState().catch(() => {});
    if (typeof this.onChange === 'function') {
      this.onChange(meta);
    }
  }

  getParamsSnapshot(override = null) {
    return {
      strength: override?.strength ?? this.strength,
      haze: override?.haze ?? this.haze,
      sunInfluence: override?.sunInfluence ?? this.sunInfluence,
      chromaClamp: override?.chromaClamp ?? this.chromaClamp,
      cameraExposureEV: override?.cameraExposureEV ?? this.cameraExposureEV
    };
  }

  transformHex(hex) {
    const key = String(hex || '#000000').toUpperCase();
    const sig = `${this._cacheSig}:${key}`;
    if (this._hexCache.has(sig)) return this._hexCache.get(sig);
    const sky = this.getActiveSkybox();
    const out = applyGiToHex(key, sky?.stats || sky?.fallback, this.getParamsSnapshot());
    if (this._hexCache.size > 4096) this._hexCache.clear();
    this._hexCache.set(sig, out);
    return out;
  }

  transformHexIfEnabled(hex) {
    if (!this.enabled) return hex;
    return this.transformHex(hex);
  }

  toggleEnabled() {
    this.enabled = !this.enabled;
    this._invalidateCache();
    this._notifyChange({ persist: true, toggled: true, activeAffected: true });
    return this.enabled;
  }

  setEnabled(flag) {
    const next = !!flag;
    if (this.enabled === next) return;
    this.enabled = next;
    this._invalidateCache();
    this._notifyChange({ persist: true, toggled: true, activeAffected: true });
  }

  setShowGiBar(flag) {
    const next = !!flag;
    if (this.showGiBar === next) return;
    this.showGiBar = next;
    this._notifyChange({ persist: true, showBarChanged: true, activeAffected: false });
  }

  setActiveSkybox(id) {
    const found = this.getSkyboxById(id);
    if (!found) return;
    if (this.activeSkyboxId === found.id) return;
    this.activeSkyboxId = found.id;
    this._invalidateCache();
    if (!found.analyzed) {
      this._analyzeSkyboxEntry(found).catch(() => {});
    }
    this._notifyChange({ persist: true, skyboxChanged: true, activeAffected: this.enabled });
  }

  setSliderValue(key, val, { persist = true } = {}) {
    const v = clamp(Math.round(Number(val) || 0), 0, 100);
    if (key === 'strength') this.strength = v;
    else if (key === 'haze') this.haze = v;
    else if (key === 'sunInfluence') this.sunInfluence = v;
    else if (key === 'chromaClamp') this.chromaClamp = v;
    this._invalidateCache();
    this._notifyChange({ persist, sliderChanged: true, activeAffected: this.enabled });
  }

  async _analyzeSkyboxEntry(entry) {
    if (!entry) return;
    const src = entry.dataUrl || entry.url;
    if (!src) return;
    if (this._imageCache.has(src)) {
      entry.analyzed = true;
      return;
    }
    const img = new Image();
    img.crossOrigin = 'anonymous';
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = src;
    });
    const stats = analyzeSkyboxImageElement(img);
    entry.stats = stats;
    entry.analyzed = true;
    this._imageCache.set(src, stats);
    const isActive = this.activeSkyboxId === entry.id;
    if (isActive) {
      this._invalidateCache();
    }
    if (isActive && this.enabled) {
      this._notifyChange({ persist: false, swatchesUpdated: true, entryId: entry.id, activeAffected: true });
    } else if (typeof this.onChange === 'function') {
      this.onChange({ swatchesUpdated: true, entryId: entry.id, activeAffected: false });
    }
  }

  _preanalyzeBuiltins() {
    // Load the active default skybox right away, stagger the rest smoothly
    const active = this.getActiveSkybox();
    if (active && !active.analyzed) {
      this._analyzeSkyboxEntry(active).catch(() => {});
    }
    let idx = 0;
    const step = () => {
      if (idx >= this.builtinSkyboxes.length) return;
      const item = this.builtinSkyboxes[idx++];
      if (!item.analyzed) {
        this._analyzeSkyboxEntry(item).catch(() => {});
      }
      if (idx < this.builtinSkyboxes.length) {
        setTimeout(step, 55);
      }
    };
    setTimeout(step, 120);
  }

  async addCustomSkyboxFromFile(file) {
    if (!file || !file.type?.startsWith('image/')) {
      throw new Error('Invalid image file');
    }
    const img = await new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const el = new Image();
      el.onload = () => {
        URL.revokeObjectURL(url);
        resolve(el);
      };
      el.onerror = (err) => {
        URL.revokeObjectURL(url);
        reject(err);
      };
      el.src = url;
    });

    // Normalize custom skybox to max 640x320 JPEG for fast storage across all projects
    const maxW = 640;
    const maxH = 320;
    const sc = Math.min(1, maxW / (img.naturalWidth || maxW), maxH / (img.naturalHeight || maxH));
    const tw = Math.max(16, Math.round((img.naturalWidth || 320) * sc));
    const th = Math.max(16, Math.round((img.naturalHeight || 160) * sc));
    const c = document.createElement('canvas');
    c.width = tw;
    c.height = th;
    c.getContext('2d').drawImage(img, 0, 0, tw, th);
    const dataUrl = c.toDataURL('image/jpeg', 0.86);
    c.width = 1;
    c.height = 1;

    const stats = analyzeSkyboxImageElement(img);
    const rawName = (file.name || 'CUSTOM SKY').replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim().toUpperCase();
    const numNum = this.builtinSkyboxes.length + this.customSkyboxes.length + 1;
    const num = String(numNum).padStart(2, '0');
    const id = `custom_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

    const entry = {
      id,
      num,
      name: (rawName || 'CUSTOM SKYBOX').slice(0, 22),
      dataUrl,
      custom: true,
      stats,
      analyzed: true
    };
    this.customSkyboxes.push(entry);
    this.activeSkyboxId = id;
    this.enabled = true;
    this._invalidateCache();
    this._notifyChange({ persist: true });
    return entry;
  }

  removeCustomSkybox(id) {
    const idx = this.customSkyboxes.findIndex(s => s.id === id);
    if (idx < 0) return false;
    this.customSkyboxes.splice(idx, 1);
    // Renumber remaining custom skyboxes sequentially
    this.customSkyboxes.forEach((s, i) => {
      s.num = String(this.builtinSkyboxes.length + i + 1).padStart(2, '0');
    });
    if (this.activeSkyboxId === id) {
      this.activeSkyboxId = 'scarlet_rot';
    }
    this._invalidateCache();
    this._notifyChange({ persist: true });
    return true;
  }

  async saveGlobalState() {
    if (!this.storage?.saveGlobalSetting) return;
    const payload = {
      enabled: !!this.enabled,
      showGiBar: this.showGiBar !== false,
      activeSkyboxId: this.activeSkyboxId || 'scarlet_rot',
      strength: this.strength,
      haze: this.haze,
      sunInfluence: this.sunInfluence,
      chromaClamp: this.chromaClamp,
      customSkyboxes: this.customSkyboxes.map(s => ({
        id: s.id,
        num: s.num,
        name: s.name,
        dataUrl: s.dataUrl,
        stats: s.stats
      }))
    };
    await this.storage.saveGlobalSetting(GI_STORAGE_KEY, payload);
  }

  async hydrateFromStorage() {
    if (!this.storage?.loadGlobalSetting) return;
    try {
      const saved = await this.storage.loadGlobalSetting(GI_STORAGE_KEY);
      if (!saved || typeof saved !== 'object') return;
      this.enabled = !!saved.enabled;
      this.showGiBar = saved.showGiBar !== false;
      if (Number.isFinite(Number(saved.strength))) this.strength = clamp(Math.round(Number(saved.strength)), 0, 100);
      if (Number.isFinite(Number(saved.haze))) this.haze = clamp(Math.round(Number(saved.haze)), 0, 100);
      if (Number.isFinite(Number(saved.sunInfluence))) this.sunInfluence = clamp(Math.round(Number(saved.sunInfluence)), 0, 100);
      if (Number.isFinite(Number(saved.chromaClamp))) this.chromaClamp = clamp(Math.round(Number(saved.chromaClamp)), 0, 100);
      if (Array.isArray(saved.customSkyboxes)) {
        this.customSkyboxes = saved.customSkyboxes
          .filter(s => s && s.id && s.dataUrl)
          .map((s, i) => ({
            id: String(s.id),
            num: String(this.builtinSkyboxes.length + i + 1).padStart(2, '0'),
            name: String(s.name || 'CUSTOM SKY').slice(0, 22),
            dataUrl: String(s.dataUrl),
            custom: true,
            stats: s.stats || { ...this.builtinSkyboxes[6].fallback },
            analyzed: !!s.stats
          }));
      }
      if (saved.activeSkyboxId && this.getSkyboxById(saved.activeSkyboxId)) {
        this.activeSkyboxId = saved.activeSkyboxId;
      }
      this._invalidateCache();
      this._notifyChange({ persist: false });
    } catch (e) {
      console.warn('Failed to hydrate GI state:', e);
    }
  }
}
