// Camera Perspective & Optical Scene Guide Engine (2D Mathematical Projection + Lens Optics)
// Projects 1-point, 2-point, 3-point rectilinear & curvilinear fisheye guidelines onto canvas overlay
// and computes physically accurate Depth of Field, Hyperfocal, FOV, and Exposure EV diagnostics.

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

export const SENSOR_FORMATS = {
  full_frame: { id: 'full_frame', label: 'FULL FRAME (36x24)', widthMm: 36, heightMm: 24, cocMm: 0.030 },
  apsc: { id: 'apsc', label: 'APS-C (23.6x15.7)', widthMm: 23.6, heightMm: 15.7, cocMm: 0.019 },
  medium_format: { id: 'medium_format', label: 'MEDIUM FORMAT (44x33)', widthMm: 43.8, heightMm: 32.9, cocMm: 0.036 }
};

export const SHUTTER_OPTIONS = [
  { denom: 4000, label: '1/4000s', seconds: 1 / 4000 },
  { denom: 2000, label: '1/2000s', seconds: 1 / 2000 },
  { denom: 1000, label: '1/1000s', seconds: 1 / 1000 },
  { denom: 500, label: '1/500s', seconds: 1 / 500 },
  { denom: 250, label: '1/250s', seconds: 1 / 250 },
  { denom: 125, label: '1/125s', seconds: 1 / 125 },
  { denom: 60, label: '1/60s', seconds: 1 / 60 },
  { denom: 30, label: '1/30s', seconds: 1 / 30 },
  { denom: 15, label: '1/15s', seconds: 1 / 15 },
  { denom: 4, label: '1/4s', seconds: 1 / 4 },
  { denom: 1, label: '1s', seconds: 1 },
  { denom: 0.5, label: '2s', seconds: 2 }
];

export const CAMERA_PRESETS = [
  {
    id: 'straight_1pt',
    label: 'STRAIGHT (1-PT)',
    shortTag: '1PT',
    focalLengthMm: 50,
    curvature: 0,
    yawDeg: 0,
    pitchDeg: 0,
    rollDeg: 0,
    aperture: 5.6,
    focusDistanceM: 3.5,
    shutterDenom: 125,
    iso: 100,
    showHorizon: true,
    showVanishingRays: true,
    showVerticals: true,
    showGroundGrid: true,
    note: 'Eye-level 1-point corridor. Verticals remain straight; all depth lines drive cleanly into one central vanishing point.'
  },
  {
    id: 'three_quarter_2pt',
    label: '3/4 VIEW (2-PT)',
    shortTag: '2PT',
    focalLengthMm: 35,
    curvature: 0,
    yawDeg: 32,
    pitchDeg: 0,
    rollDeg: 0,
    aperture: 5.6,
    focusDistanceM: 4.0,
    shutterDenom: 125,
    iso: 100,
    showHorizon: true,
    showVanishingRays: true,
    showVerticals: true,
    showGroundGrid: true,
    note: 'Classic 3/4 character and architecture angle. Verticals stay strictly upright while left/right faces recede toward two horizon VPs.'
  },
  {
    id: 'from_below',
    label: 'FROM BELOW',
    shortTag: 'LOW',
    focalLengthMm: 24,
    curvature: 0,
    yawDeg: 26,
    pitchDeg: 32,
    rollDeg: 0,
    aperture: 8.0,
    focusDistanceM: 4.5,
    shutterDenom: 250,
    iso: 100,
    showHorizon: true,
    showVanishingRays: true,
    showVerticals: true,
    showGroundGrid: true,
    note: 'Heroic worm\'s-eye upward tilt (+32°). Horizon sits near/below the bottom edge while verticals taper dramatically to an overhead VP3.'
  },
  {
    id: 'from_above',
    label: 'FROM ABOVE',
    shortTag: 'HIGH',
    focalLengthMm: 28,
    curvature: 0,
    yawDeg: 30,
    pitchDeg: -34,
    rollDeg: 0,
    aperture: 8.0,
    focusDistanceM: 5.0,
    shutterDenom: 250,
    iso: 100,
    showHorizon: true,
    showVanishingRays: true,
    showVerticals: true,
    showGroundGrid: true,
    note: 'Elevated bird\'s-eye overview (-34°). Horizon rises near/above the top border; verticals pinch downward toward a nadir VP3.'
  },
  {
    id: 'tilted_horizon',
    label: 'TILTED HORIZON',
    shortTag: 'DUTCH',
    focalLengthMm: 28,
    curvature: 0,
    yawDeg: 22,
    pitchDeg: -8,
    rollDeg: 20,
    aperture: 4.0,
    focusDistanceM: 3.0,
    shutterDenom: 500,
    iso: 200,
    showHorizon: true,
    showVanishingRays: true,
    showVerticals: true,
    showGroundGrid: true,
    note: 'Dutch roll tilt (20°). Slanted horizon breaks visual stability to create action, tension, or disorientation.'
  },
  {
    id: 'fisheye',
    label: 'FISHEYE (14MM)',
    shortTag: 'FISH',
    focalLengthMm: 14,
    curvature: 0.85,
    yawDeg: 18,
    pitchDeg: -4,
    rollDeg: 0,
    aperture: 5.6,
    focusDistanceM: 2.0,
    shutterDenom: 250,
    iso: 100,
    showHorizon: true,
    showVanishingRays: true,
    showVerticals: true,
    showGroundGrid: true,
    note: 'Ultra-wide 14mm curvilinear lens. Straight world lines bow outward into spherical 5-point arcs—ideal for sweeping panoramic scale.'
  },
  {
    id: 'wide_landscape',
    label: 'WIDE LANDSCAPE',
    shortTag: '21MM',
    focalLengthMm: 21,
    curvature: 0.08,
    yawDeg: 16,
    pitchDeg: -6,
    rollDeg: 0,
    aperture: 11,
    focusDistanceM: 8.0,
    shutterDenom: 125,
    iso: 100,
    showHorizon: true,
    showVanishingRays: true,
    showVerticals: true,
    showGroundGrid: true,
    note: '21mm environmental wide lens. Enlarges foreground elements while driving background depth fast, holding vast front-to-back sharpness at f/11.'
  },
  {
    id: 'selfie',
    label: 'SELFIE (24MM)',
    shortTag: 'SELFIE',
    focalLengthMm: 24,
    curvature: 0.14,
    yawDeg: -14,
    pitchDeg: -14,
    rollDeg: -8,
    aperture: 2.2,
    focusDistanceM: 0.65,
    shutterDenom: 250,
    iso: 200,
    showHorizon: true,
    showVanishingRays: true,
    showVerticals: true,
    showGroundGrid: false,
    note: 'Arm\'s-length 24mm high-angle view (~0.65m focus). Close hands/faces swell noticeably with rapid background drop-off and soft rear blur.'
  },
  {
    id: 'telephoto_200',
    label: '200MM TELEPHOTO',
    shortTag: '200MM',
    focalLengthMm: 200,
    curvature: 0,
    yawDeg: 24,
    pitchDeg: -4,
    rollDeg: 0,
    aperture: 2.8,
    focusDistanceM: 7.0,
    shutterDenom: 500,
    iso: 200,
    showHorizon: true,
    showVanishingRays: true,
    showVerticals: true,
    showGroundGrid: true,
    note: '200mm telephoto compression. Distant vanishing points flatten depth lines nearly parallel while isolating subjects in a razor-thin sharp plane.'
  }
];

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export class CameraPerspectiveEngine {
  constructor() {
    this.enabled = false;
    this.presetId = 'three_quarter_2pt';

    // Optical & Perspective orientation parameters
    this.focalLengthMm = 35;
    this.curvature = 0; // 0 = rectilinear, 1 = full spherical fisheye
    this.yawDeg = 32;
    this.pitchDeg = 0;
    this.rollDeg = 0;
    this.horizonOffset = 0; // -1.6 .. +1.6 vertical lens shift (moves horizon up/down independently)
    this.cameraHeightUnits = 1.65; // height above ground grid in reference meters

    // Guide display options
    this.rayDensity = 'med'; // 'low' | 'med' | 'high'
    this.showHorizon = true;
    this.showVanishingRays = true;
    this.showVerticals = true;
    this.showGroundGrid = true;
    this.showFrameBox = true;
    this.showRuleOfThirds = false;
    this.thirdsOrientation = 'horizontal'; // 'horizontal' | 'vertical' (infinite canvas only)
    this.showVPMarkers = true;

    // Color & stroke appearance
    this.colorMode = 'invert'; // 'invert' | 'custom'
    this.customColor = '#2563eb';
    this.opacity = 0.72;
    this.lineWidth = 1.25;

    // Anchor / Placement (infinite canvas only; static always centers at 0,0)
    this.anchorX = 0;
    this.anchorY = 0;
    this.infiniteScalePx = 1100;

    // Informational camera exposure & DoF settings
    this.sensorFormat = 'full_frame';
    this.aperture = 5.6;
    this.focusDistanceM = 4.0;
    this.shutterDenom = 125;
    this.iso = 100;
    this.syncGiExposure = false;

    this.onChange = null;
    this._cachedBasis = null;
    this._cachedBasisKey = '';
    this._bakedKey = '';
    this._bakedData = null;
    this._bakedVersion = 0;
    this._vpLabelEls = null;
  }

  getPresetById(id) {
    return CAMERA_PRESETS.find((p) => p.id === id) || CAMERA_PRESETS[0];
  }

  applyPreset(id, { silent = false } = {}) {
    const p = this.getPresetById(id);
    this.presetId = p.id;
    this.focalLengthMm = p.focalLengthMm;
    this.curvature = p.curvature;
    this.yawDeg = p.yawDeg;
    this.pitchDeg = p.pitchDeg;
    this.rollDeg = p.rollDeg;
    this.horizonOffset = p.horizonOffset ?? 0;
    this.aperture = p.aperture;
    this.focusDistanceM = p.focusDistanceM;
    this.shutterDenom = p.shutterDenom;
    this.iso = p.iso;
    if (p.showHorizon !== undefined) this.showHorizon = p.showHorizon;
    if (p.showVanishingRays !== undefined) this.showVanishingRays = p.showVanishingRays;
    if (p.showVerticals !== undefined) this.showVerticals = p.showVerticals;
    if (p.showGroundGrid !== undefined) this.showGroundGrid = p.showGroundGrid;
    this._cachedBasisKey = '';
    this._bakedKey = '';
    if (!silent) this._emitChange('preset');
  }

  setEnabled(flag, { silent = false } = {}) {
    const next = Boolean(flag);
    if (this.enabled === next) return;
    this.enabled = next;
    if (!silent) this._emitChange('toggle');
  }

  _emitChange(reason = 'update') {
    this._cachedBasisKey = '';
    this._bakedKey = '';
    if (typeof this.onChange === 'function') {
      this.onChange(reason, this);
    }
  }

  serialize() {
    return {
      enabled: this.enabled,
      presetId: this.presetId,
      focalLengthMm: this.focalLengthMm,
      curvature: this.curvature,
      yawDeg: this.yawDeg,
      pitchDeg: this.pitchDeg,
      rollDeg: this.rollDeg,
      horizonOffset: this.horizonOffset,
      cameraHeightUnits: this.cameraHeightUnits,
      rayDensity: this.rayDensity,
      showHorizon: this.showHorizon,
      showVanishingRays: this.showVanishingRays,
      showVerticals: this.showVerticals,
      showGroundGrid: this.showGroundGrid,
      showFrameBox: this.showFrameBox,
      showRuleOfThirds: this.showRuleOfThirds,
      thirdsOrientation: this.thirdsOrientation,
      showVPMarkers: this.showVPMarkers,
      colorMode: this.colorMode,
      customColor: this.customColor,
      opacity: this.opacity,
      lineWidth: this.lineWidth,
      anchorX: this.anchorX,
      anchorY: this.anchorY,
      infiniteScalePx: this.infiniteScalePx,
      sensorFormat: this.sensorFormat,
      aperture: this.aperture,
      focusDistanceM: this.focusDistanceM,
      shutterDenom: this.shutterDenom,
      iso: this.iso,
      syncGiExposure: this.syncGiExposure
    };
  }

  deserialize(raw, { silent = false } = {}) {
    if (!raw || typeof raw !== 'object') return;
    if (raw.enabled !== undefined) this.enabled = Boolean(raw.enabled);
    if (typeof raw.presetId === 'string') this.presetId = raw.presetId;
    if (Number.isFinite(Number(raw.focalLengthMm))) this.focalLengthMm = clamp(Number(raw.focalLengthMm), 8, 250);
    if (Number.isFinite(Number(raw.curvature))) this.curvature = clamp(Number(raw.curvature), 0, 1);
    if (Number.isFinite(Number(raw.yawDeg))) this.yawDeg = clamp(Number(raw.yawDeg), -180, 180);
    if (Number.isFinite(Number(raw.pitchDeg))) this.pitchDeg = clamp(Number(raw.pitchDeg), -85, 85);
    if (Number.isFinite(Number(raw.rollDeg))) this.rollDeg = clamp(Number(raw.rollDeg), -45, 45);
    if (Number.isFinite(Number(raw.horizonOffset))) this.horizonOffset = clamp(Number(raw.horizonOffset), -1.6, 1.6);
    if (Number.isFinite(Number(raw.cameraHeightUnits))) this.cameraHeightUnits = clamp(Number(raw.cameraHeightUnits), 0.4, 60.0);
    if (raw.rayDensity === 'low' || raw.rayDensity === 'med' || raw.rayDensity === 'high') this.rayDensity = raw.rayDensity;
    if (raw.showHorizon !== undefined) this.showHorizon = Boolean(raw.showHorizon);
    if (raw.showVanishingRays !== undefined) this.showVanishingRays = Boolean(raw.showVanishingRays);
    if (raw.showVerticals !== undefined) this.showVerticals = Boolean(raw.showVerticals);
    if (raw.showGroundGrid !== undefined) this.showGroundGrid = Boolean(raw.showGroundGrid);
    if (raw.showFrameBox !== undefined) this.showFrameBox = Boolean(raw.showFrameBox);
    if (raw.showRuleOfThirds !== undefined) this.showRuleOfThirds = Boolean(raw.showRuleOfThirds);
    if (raw.thirdsOrientation === 'horizontal' || raw.thirdsOrientation === 'vertical') this.thirdsOrientation = raw.thirdsOrientation;
    if (raw.showVPMarkers !== undefined) this.showVPMarkers = Boolean(raw.showVPMarkers);
    if (raw.colorMode === 'invert' || raw.colorMode === 'custom') this.colorMode = raw.colorMode;
    if (typeof raw.customColor === 'string' && /^#[0-9a-f]{6}$/i.test(raw.customColor)) this.customColor = raw.customColor;
    if (Number.isFinite(Number(raw.opacity))) this.opacity = clamp(Number(raw.opacity), 0.08, 1);
    if (Number.isFinite(Number(raw.lineWidth))) this.lineWidth = clamp(Number(raw.lineWidth), 0.75, 4);
    if (Number.isFinite(Number(raw.anchorX))) this.anchorX = Math.round(Number(raw.anchorX));
    if (Number.isFinite(Number(raw.anchorY))) this.anchorY = Math.round(Number(raw.anchorY));
    if (Number.isFinite(Number(raw.infiniteScalePx))) this.infiniteScalePx = clamp(Number(raw.infiniteScalePx), 300, 8000);
    if (raw.sensorFormat && SENSOR_FORMATS[raw.sensorFormat]) this.sensorFormat = raw.sensorFormat;
    if (Number.isFinite(Number(raw.aperture))) this.aperture = clamp(Number(raw.aperture), 1.2, 22);
    if (Number.isFinite(Number(raw.focusDistanceM))) this.focusDistanceM = clamp(Number(raw.focusDistanceM), 0.25, 60);
    if (Number.isFinite(Number(raw.shutterDenom))) this.shutterDenom = Number(raw.shutterDenom);
    if (Number.isFinite(Number(raw.iso))) this.iso = clamp(Number(raw.iso), 50, 12800);
    if (raw.syncGiExposure !== undefined) this.syncGiExposure = Boolean(raw.syncGiExposure);
    this._cachedBasisKey = '';
    this._bakedKey = '';
    if (!silent) this._emitChange('load');
  }

  // Build world-to-camera orthonormal rotation matrix (World: +X right, +Y up, +Z forward)
  _getCameraBasis() {
    const key = `${this.yawDeg}|${this.pitchDeg}|${this.rollDeg}|${this.focalLengthMm}|${this.sensorFormat}`;
    if (this._cachedBasisKey === key && this._cachedBasis) {
      return this._cachedBasis;
    }
    const yaw = this.yawDeg * DEG2RAD;
    const pitch = this.pitchDeg * DEG2RAD;
    const roll = this.rollDeg * DEG2RAD;

    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cr = Math.cos(roll), sr = Math.sin(roll);

    // Forward direction vector in world space (yaw around Y, then pitch up/down)
    const fx = sy * cp;
    const fy = sp;
    const fz = cy * cp;

    // Base right axis (horizontal perpendicular to forward, then rolled)
    const rx0 = cy;
    const ry0 = 0;
    const rz0 = -sy;

    // Up = forward x right? Wait: right = normalize(forward x worldUp)
    // Wait with (+X right, +Y up, +Z forward):
    // When yaw = 0, pitch = 0: forward = (0, 0, 1), right = (1, 0, 0), up = (0, 1, 0)
    // Verify: forward (0,0,1) x worldUp (0,1,0) = (-1,0,0), so worldUp x forward = (1,0,0) right!
    const ux0 = fy * rz0 - fz * ry0; // = -fz*0 + fy*(-sy) -> let's compute rx0*... wait:
    // Actually: right x forward = up? Cross((1,0,0), (0,0,1)) = (0,-1,0). Cross((0,0,1), (1,0,0)) = (0,1,0)!
    // So up0 = forward x right0:
    const up0x = fy * rz0 - fz * ry0;
    const up0y = fz * rx0 - fx * rz0;
    const up0z = fx * ry0 - fy * rx0;

    // Apply roll around forward axis
    const right = [
      rx0 * cr + up0x * sr,
      ry0 * cr + up0y * sr,
      rz0 * cr + up0z * sr
    ];
    const up = [
      up0x * cr - rx0 * sr,
      up0y * cr - ry0 * sr,
      up0z * cr - rz0 * sr
    ];
    const forward = [fx, fy, fz];

    const sensor = SENSOR_FORMATS[this.sensorFormat] || SENSOR_FORMATS.full_frame;
    const halfFovH = Math.atan(sensor.widthMm / (2 * this.focalLengthMm));
    const focalNorm = 1 / Math.tan(halfFovH); // maps half horizontal width -> [-1, 1] film coordinate

    this._cachedBasisKey = key;
    this._cachedBasis = { right, up, forward, focalNorm, sensor };
    return this._cachedBasis;
  }

  // Project a 3D world direction vector [wx, wy, wz] into film-plane normalized coords (nx, ny)
  // where (-1..+1) horizontally spans the sensor width! Screen Y is downward (-cameraUp).
  projectDirection(wx, wy, wz, { allowBehind = false } = {}) {
    const { right, up, forward, focalNorm } = this._getCameraBasis();
    const vx = wx * right[0] + wy * right[1] + wz * right[2];
    const vy = wx * up[0] + wy * up[1] + wz * up[2];
    const vz = wx * forward[0] + wy * forward[1] + wz * forward[2];

    const hShift = this.horizonOffset || 0;
    const curv = clamp(this.curvature, 0, 1);
    const len = Math.hypot(vx, vy, vz);
    if (len < 1e-7) return null;

    if (curv <= 0.001) {
      if (!allowBehind && vz <= 0.015) return null;
      const denom = Math.abs(vz) < 1e-5 ? 1e-5 : vz;
      const nx = (vx / denom) * focalNorm;
      const ny = -(vy / denom) * focalNorm - hShift;
      return { nx, ny, vz, behind: vz <= 0.015 };
    }

    // Curvilinear blend between rectilinear tan(theta) and spherical equidistant theta (true fisheye!)
    const xyLen = Math.hypot(vx, vy);
    const theta = Math.atan2(xyLen, vz); // 0 .. PI
    if (!allowBehind && theta > Math.PI * 0.62) return null; // ~224 deg max cone
    if (xyLen < 1e-7) {
      return { nx: 0, ny: -hShift, vz, behind: vz < 0 };
    }
    const dirX = vx / xyLen;
    const dirY = vy / xyLen;

    // At small curvatures keep rectilinear valid; clamp theta for tan term so denominator doesn't explode
    const rRect = Math.tan(Math.min(theta, 1.44)) * focalNorm;
    // Scale equidistant so 50mm / 14mm feels natural across the frame
    const rFish = theta * focalNorm * 1.12;
    const r = rRect * (1 - curv) + rFish * curv;
    return {
      nx: dirX * r,
      ny: -dirY * r - hShift,
      vz,
      behind: vz < 0
    };
  }

  // Project a 3D world point (relative to camera at [0, 0, 0]) -> normalized film coords
  projectPoint3D(px, py, pz, opts) {
    return this.projectDirection(px, py, pz, opts);
  }

  // Convert normalized film coords -> canvas World Coordinates (or preview canvas coords)
  _filmToSpace(nx, ny, centerX, centerY, halfSpanPx) {
    return {
      x: centerX + nx * halfSpanPx,
      y: centerY + ny * halfSpanPx
    };
  }

  // Clip 2D line segment against symmetric film rectangle [-lim, lim] via Liang-Barsky
  _clipFilmLine(x0, y0, x1, y1, lim = 9.0) {
    const dx = x1 - x0;
    const dy = y1 - y0;
    let t0 = 0;
    let t1 = 1;
    const clipTest = (p, q) => {
      if (Math.abs(p) < 1e-9) return q >= 0;
      const r = q / p;
      if (p < 0) {
        if (r > t1) return false;
        if (r > t0) t0 = r;
      } else {
        if (r < t0) return false;
        if (r < t1) t1 = r;
      }
      return true;
    };
    if (
      clipTest(-dx, x0 + lim) &&
      clipTest(dx, lim - x0) &&
      clipTest(-dy, y0 + lim) &&
      clipTest(dy, lim - y0)
    ) {
      return [x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy];
    }
    return null;
  }

  // Exact near-plane clipped straight segment for rectilinear mode (1 GPU segment per 3D line!)
  _projectRectilinearSegment(A, B, centerX, centerY, halfSpanPx) {
    const { right, up, forward, focalNorm } = this._getCameraBasis();
    let ax = A[0] * right[0] + A[1] * right[1] + A[2] * right[2];
    let ay = A[0] * up[0] + A[1] * up[1] + A[2] * up[2];
    let az = A[0] * forward[0] + A[1] * forward[1] + A[2] * forward[2];

    let bx = B[0] * right[0] + B[1] * right[1] + B[2] * right[2];
    let by = B[0] * up[0] + B[1] * up[1] + B[2] * up[2];
    let bz = B[0] * forward[0] + B[1] * forward[1] + B[2] * forward[2];

    const zNear = 0.025;
    if (az <= zNear && bz <= zNear) return null;
    if (az < zNear) {
      const t = (zNear - az) / (bz - az);
      ax = ax + (bx - ax) * t;
      ay = ay + (by - ay) * t;
      az = zNear;
    } else if (bz < zNear) {
      const t = (zNear - bz) / (az - bz);
      bx = bx + (ax - bx) * t;
      by = by + (ay - by) * t;
      bz = zNear;
    }

    const hShift = this.horizonOffset || 0;
    const clipped = this._clipFilmLine(
      (ax / az) * focalNorm,
      -(ay / az) * focalNorm - hShift,
      (bx / bz) * focalNorm,
      -(by / bz) * focalNorm - hShift,
      14.0
    );
    if (!clipped) return null;
    return [
      centerX + clipped[0] * halfSpanPx,
      centerY + clipped[1] * halfSpanPx,
      centerX + clipped[2] * halfSpanPx,
      centerY + clipped[3] * halfSpanPx
    ];
  }

  // Sample a 3D line segment P(t) = A*(1-t) + B*t or direction great circle arc into drawable 2D segments
  _traceWorldSegment(A, B, steps, centerX, centerY, halfSpanPx, mapper) {
    const segments = [];
    let current = [];
    const maxJumpSq = Math.pow(halfSpanPx * 2.2, 2);

    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const wx = A[0] + (B[0] - A[0]) * t;
      const wy = A[1] + (B[1] - A[1]) * t;
      const wz = A[2] + (B[2] - A[2]) * t;
      const proj = this.projectPoint3D(wx, wy, wz);
      if (!proj || Math.abs(proj.nx) > 14 || Math.abs(proj.ny) > 14) {
        if (current.length >= 2) segments.push(current);
        current = [];
        continue;
      }
      const sp = this._filmToSpace(proj.nx, proj.ny, centerX, centerY, halfSpanPx);
      const outPt = mapper ? mapper(sp.x, sp.y) : sp;
      if (current.length > 0) {
        const prev = current[current.length - 1];
        const dSq = (outPt.x - prev.x) * (outPt.x - prev.x) + (outPt.y - prev.y) * (outPt.y - prev.y);
        if (dSq > maxJumpSq) {
          if (current.length >= 2) segments.push(current);
          current = [];
        }
      }
      current.push(outPt);
    }
    if (current.length >= 2) segments.push(current);
    return segments;
  }

  // Sample an infinite family of parallel lines in direction dirVec passing through base point P0
  _traceInfiniteLine(P0, dirVec, range, steps, centerX, centerY, halfSpanPx, mapper) {
    const A = [P0[0] - dirVec[0] * range, P0[1] - dirVec[1] * range, P0[2] - dirVec[2] * range];
    const B = [P0[0] + dirVec[0] * range, P0[1] + dirVec[1] * range, P0[2] + dirVec[2] * range];
    return this._traceWorldSegment(A, B, steps, centerX, centerY, halfSpanPx, mapper);
  }

  // Compute primary Vanishing Points in film space
  computeVanishingPoints() {
    const vpZPos = this.projectDirection(0, 0, 1);
    const vpZNeg = this.projectDirection(0, 0, -1);
    const vpXPos = this.projectDirection(1, 0, 0);
    const vpXNeg = this.projectDirection(-1, 0, 0);
    const vpYPos = this.projectDirection(0, 1, 0);
    const vpYNeg = this.projectDirection(0, -1, 0);

    const vps = [];
    const pickNear = (pos, neg, label) => {
      if (pos && (!neg || Math.hypot(pos.nx, pos.ny) <= Math.hypot(neg.nx, neg.ny))) {
        vps.push({ label, nx: pos.nx, ny: pos.ny });
      } else if (neg) {
        vps.push({ label, nx: neg.nx, ny: neg.ny });
      }
    };
    pickNear(vpZPos, vpZNeg, 'VP1');
    pickNear(vpXPos, vpXNeg, 'VP2');
    // Only label VP3 when pitch or curvature bends verticals noticeably
    if (Math.abs(this.pitchDeg) > 2.5 || this.curvature > 0.15) {
      pickNear(vpYPos, vpYNeg, 'VP3');
    }
    return vps;
  }

  _drawPolylines(ctx, segments) {
    if (!segments || segments.length === 0) return;
    ctx.beginPath();
    for (let s = 0; s < segments.length; s++) {
      const pts = segments[s];
      if (!pts || pts.length < 2) continue;
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) {
        ctx.lineTo(pts[i].x, pts[i].y);
      }
    }
    ctx.stroke();
  }

  _getGuideLayout() {
    const sensor = SENSOR_FORMATS[this.sensorFormat] || SENSOR_FORMATS.full_frame;
    const aspectH = sensor.heightMm / sensor.widthMm;
    const focalScale = Math.max(1, this.focalLengthMm / 35);
    const heightScale = Math.max(1, this.cameraHeightUnits / 3.0);
    const pitchR = this.pitchDeg * DEG2RAD;
    const yawR = this.yawDeg * DEG2RAD;
    const cosY = Math.cos(yawR);
    const sinY = Math.sin(yawR);
    const halfSpanFov = sensor.widthMm / (2 * Math.max(8, this.focalLengthMm));
    return { sensor, aspectH, focalScale, heightScale, pitchR, cosY, sinY, halfSpanFov };
  }

  // Core shared vector drawing routine onto any 2D canvas context
  // `mapper(wx, wy)` converts projection world coordinates -> pixel coordinates on that canvas
  _renderSceneVectors(ctx, centerX, centerY, halfSpanPx, mapper, { lineWidthPx = 1.25, alpha = 0.75, strokeColor = '#ffffff', isPreview = false, engine = null } = {}) {
    const densityMult = this.rayDensity === 'high' ? 1.5 : (this.rayDensity === 'low' ? 0.65 : 1.0);
    const isRectilinear = this.curvature <= 0.001;
    const curvSteps = isRectilinear ? 1 : 48;
    const { aspectH, focalScale, heightScale, pitchR, cosY, sinY, halfSpanFov } = this._getGuideLayout();

    const drawWorldLine = (A, B) => {
      if (isRectilinear) {
        const s = this._projectRectilinearSegment(A, B, centerX, centerY, halfSpanPx);
        if (!s) return;
        const p0 = mapper ? mapper(s[0], s[1]) : { x: s[0], y: s[1] };
        const p1 = mapper ? mapper(s[2], s[3]) : { x: s[2], y: s[3] };
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.stroke();
        return;
      }
      this._drawPolylines(ctx, this._traceWorldSegment(A, B, curvSteps, centerX, centerY, halfSpanPx, mapper));
    };

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // 1. Optional Ground Plane Perspective Grid (Y = -cameraHeightUnits)
    if (this.showGroundGrid) {
      const gy = -this.cameraHeightUnits;
      const gridCount = Math.round(9 * densityMult);
      const stepM = 2.0 * focalScale * Math.max(1, heightScale * 0.75);
      const extent = gridCount * stepM;
      const downDist = this.pitchDeg < -2 ? Math.min(220, this.cameraHeightUnits / Math.max(0.16, Math.tan(-pitchR))) : 0;
      const gridCenterDist = Math.max(6.0 * focalScale * Math.max(1, heightScale * 0.45), downDist);
      const snapX = Math.round((sinY * gridCenterDist) / stepM) * stepM;
      const snapZ = Math.round((cosY * gridCenterDist) / stepM) * stepM;
      ctx.strokeStyle = strokeColor;
      ctx.globalAlpha = alpha * (isPreview ? 0.36 : 0.32);
      ctx.lineWidth = Math.max(0.75, lineWidthPx * 0.8);
      for (let i = -gridCount; i <= gridCount; i++) {
        const offX = snapX + i * stepM;
        const offZ = snapZ + i * stepM;
        drawWorldLine([offX, gy, snapZ - extent], [offX, gy, snapZ + extent]);
        drawWorldLine([snapX - extent, gy, offZ], [snapX + extent, gy, offZ]);
      }
    }

    // 2. Perspective Vanishing Ray Fans (Z depth + X cross rays)
    if (this.showVanishingRays) {
      const fanCount = this.rayDensity === 'high' ? 7 : (this.rayDensity === 'low' ? 3 : 5);
      ctx.strokeStyle = strokeColor;
      ctx.globalAlpha = alpha * (isPreview ? 0.52 : 0.48);
      ctx.lineWidth = Math.max(0.8, lineWidthPx * 0.85);

      const elevMultipliers = this.rayDensity === 'high'
        ? [-1.15, -0.7, -0.32, 0.32, 0.7, 1.15]
        : (this.rayDensity === 'low' ? [-0.65, 0.65] : [-0.95, -0.4, 0.4, 0.95]);
      const lateralRange = Math.max(2, Math.round(fanCount * 0.8));
      const rayDist = 9.0 * focalScale * Math.max(1, heightScale * 0.5);
      const rayCenterX = sinY * rayDist;
      const rayCenterZ = cosY * rayDist;
      const frustumHalfW = rayDist * halfSpanFov;
      const frustumHalfH = frustumHalfW * aspectH;
      const stepLat = Math.max(1.2, (frustumHalfW * 1.25) / lateralRange);
      const lookCenterY = clamp(rayDist * Math.tan(pitchR) * 0.75, -this.cameraHeightUnits * 0.78, 55 * heightScale);
      const rayRange = Math.max(70, rayDist * 6.5);

      for (let i = -lateralRange; i <= lateralRange; i++) {
        const offX = rayCenterX + i * stepLat;
        const offZ = rayCenterZ + i * stepLat;
        for (let e = 0; e < elevMultipliers.length; e++) {
          const elev = lookCenterY + elevMultipliers[e] * frustumHalfH;
          drawWorldLine([offX, elev, rayCenterZ - rayRange], [offX, elev, rayCenterZ + rayRange]);
          drawWorldLine([rayCenterX - rayRange, elev, offZ], [rayCenterX + rayRange, elev, offZ]);
        }
      }
    }

    // 3. Vertical / 3-Point Height Lines (World Y lines extending from ground floor up)
    if (this.showVerticals) {
      const vertCount = this.rayDensity === 'high' ? 5 : (this.rayDensity === 'low' ? 2 : 3);
      ctx.strokeStyle = strokeColor;
      ctx.globalAlpha = alpha * (isPreview ? 0.45 : 0.42);
      ctx.lineWidth = Math.max(0.8, lineWidthPx * 0.85);
      const yMin = -this.cameraHeightUnits;
      const yMax = Math.max(16 * focalScale, this.cameraHeightUnits * 1.25);
      for (let iz = 1; iz <= 2; iz++) {
        const pz = iz * 4.8 * focalScale * Math.max(1, heightScale * 0.42);
        const stepX = Math.max(1.0, (pz * halfSpanFov * 1.35) / vertCount);
        for (let ix = -vertCount; ix <= vertCount; ix++) {
          const px = ix * stepX;
          const rx = px * cosY + pz * sinY;
          const rz = -px * sinY + pz * cosY;
          drawWorldLine([rx, yMin, rz], [rx, yMax, rz]);
        }
      }
    }

    // 4. Horizon Line (eye-level Y = 0 infinite circle across 360° around camera)
    if (this.showHorizon) {
      ctx.strokeStyle = strokeColor;
      ctx.globalAlpha = alpha;
      ctx.lineWidth = Math.max(1.2, lineWidthPx * 1.45);
      const circleSegs = [];
      let cur = [];
      const hSteps = 144;
      const maxJumpSq = Math.pow(halfSpanPx * 2.0, 2);
      for (let i = 0; i <= hSteps; i++) {
        const a = (i / hSteps) * Math.PI * 2;
        const proj = this.projectDirection(Math.sin(a), 0, Math.cos(a));
        if (!proj || Math.abs(proj.nx) > 14 || Math.abs(proj.ny) > 14) {
          if (cur.length >= 2) circleSegs.push(cur);
          cur = [];
          continue;
        }
        const sp = this._filmToSpace(proj.nx, proj.ny, centerX, centerY, halfSpanPx);
        const pt = mapper ? mapper(sp.x, sp.y) : sp;
        if (cur.length > 0) {
          const prev = cur[cur.length - 1];
          const dSq = (pt.x - prev.x) * (pt.x - prev.x) + (pt.y - prev.y) * (pt.y - prev.y);
          if (dSq > maxJumpSq) {
            if (cur.length >= 2) circleSegs.push(cur);
            cur = [];
          }
        }
        cur.push(pt);
      }
      if (cur.length >= 2) circleSegs.push(cur);
      this._drawPolylines(ctx, circleSegs);
    }

    // 5. Lens Sensor Frame Box + Optional Rule of Thirds (synchronized to static canvas ratio)
    if (this.showFrameBox || this.showRuleOfThirds) {
      const isStatic = Boolean(engine?.isStatic);
      const isInfVert = !isStatic && this.thirdsOrientation === 'vertical';
      let fW = isInfVert ? (halfSpanPx * aspectH) : halfSpanPx;
      let fH = isInfVert ? halfSpanPx : (halfSpanPx * aspectH);
      if (isStatic) {
        const sW = Math.max(64, engine?.staticWidth || 2400);
        const sH = Math.max(64, engine?.staticHeight || 3600);
        const maxDim = Math.max(sW, sH);
        fW = halfSpanPx * (sW / maxDim);
        fH = halfSpanPx * (sH / maxDim);
      }
      const cTL = mapper ? mapper(centerX - fW, centerY - fH) : { x: centerX - fW, y: centerY - fH };
      const cTR = mapper ? mapper(centerX + fW, centerY - fH) : { x: centerX + fW, y: centerY - fH };
      const cBR = mapper ? mapper(centerX + fW, centerY + fH) : { x: centerX + fW, y: centerY + fH };
      const cBL = mapper ? mapper(centerX - fW, centerY + fH) : { x: centerX - fW, y: centerY + fH };

      if (this.showFrameBox) {
        ctx.strokeStyle = strokeColor;
        ctx.globalAlpha = alpha * 0.72;
        ctx.lineWidth = Math.max(1.0, lineWidthPx);
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(cTL.x, cTL.y);
        ctx.lineTo(cTR.x, cTR.y);
        ctx.lineTo(cBR.x, cBR.y);
        ctx.lineTo(cBL.x, cBL.y);
        ctx.closePath();
        ctx.stroke();
        ctx.setLineDash([]);
      }

      if (this.showRuleOfThirds) {
        ctx.strokeStyle = strokeColor;
        ctx.globalAlpha = alpha * 0.55;
        ctx.lineWidth = Math.max(0.8, lineWidthPx * 0.75);
        ctx.setLineDash([3, 4]);
        const lerpPt = (a, b, t) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
        [1 / 3, 2 / 3].forEach((t) => {
          const v1 = lerpPt(cTL, cTR, t), v2 = lerpPt(cBL, cBR, t);
          const h1 = lerpPt(cTL, cBL, t), h2 = lerpPt(cTR, cBR, t);
          ctx.beginPath();
          ctx.moveTo(v1.x, v1.y); ctx.lineTo(v2.x, v2.y);
          ctx.moveTo(h1.x, h1.y); ctx.lineTo(h2.x, h2.y);
          ctx.stroke();
        });
        if (!this.showFrameBox) {
          ctx.beginPath();
          ctx.moveTo(cTL.x, cTL.y);
          ctx.lineTo(cTR.x, cTR.y);
          ctx.lineTo(cBR.x, cBR.y);
          ctx.lineTo(cBL.x, cBL.y);
          ctx.closePath();
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }
    }

    // 6. Optical Axis Center Cross & Vanishing Point Markers
    const axisYOffset = -(this.horizonOffset || 0) * halfSpanPx;
    const axisPt = mapper ? mapper(centerX, centerY + axisYOffset) : { x: centerX, y: centerY + axisYOffset };
    ctx.strokeStyle = strokeColor;
    ctx.globalAlpha = Math.min(1, alpha * 0.95);
    ctx.lineWidth = Math.max(1.1, lineWidthPx);
    const arm = isPreview ? 6 : 8;
    ctx.beginPath();
    ctx.moveTo(axisPt.x - arm, axisPt.y); ctx.lineTo(axisPt.x + arm, axisPt.y);
    ctx.moveTo(axisPt.x, axisPt.y - arm); ctx.lineTo(axisPt.x, axisPt.y + arm);
    ctx.stroke();

    if (this.showVPMarkers) {
      const vps = this.computeVanishingPoints();
      ctx.font = `900 ${isPreview ? 9 : 10}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      for (let i = 0; i < vps.length; i++) {
        const vp = vps[i];
        if (Math.abs(vp.nx) > 4.5 || Math.abs(vp.ny) > 4.5) continue;
        const sp = this._filmToSpace(vp.nx, vp.ny, centerX, centerY, halfSpanPx);
        const pt = mapper ? mapper(sp.x, sp.y) : sp;
        ctx.fillStyle = strokeColor;
        ctx.strokeStyle = strokeColor;
        ctx.globalAlpha = Math.min(1, alpha);
        ctx.lineWidth = Math.max(1.2, lineWidthPx);
        const r = isPreview ? 4 : 5;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillText(vp.label, pt.x + r + 4, pt.y);
      }
    }

    ctx.restore();
  }

  // Bake all world-space camera perspective segments ONCE per camera parameter change into an
  // interleaved WebGL2 VBO Float32Array (8 floats/vertex, 6 verts/segment):
  // [ax, ay, bx, by, u, v, widthScale, signedAlpha] (negative alpha => dashed stroke)
  // Pan, zoom, rotation, mirror, color, opacity, and lineWidth execute 100% on GPU at 0ms CPU cost!
  getBakedWorldLines(engine) {
    const isStatic = Boolean(engine?.isStatic);
    const staticW = Math.max(64, engine?.staticWidth || 2400);
    const staticH = Math.max(64, engine?.staticHeight || 3600);
    const centerX = isStatic ? 0 : this.anchorX;
    const centerY = isStatic ? 0 : this.anchorY;
    const halfSpanPx = isStatic
      ? Math.max(300, Math.max(staticW, staticH) * 0.5)
      : (this.infiniteScalePx * 0.5);

    const key = [
      isStatic ? 1 : 0,
      isStatic ? staticW : 0,
      isStatic ? staticH : 0,
      centerX,
      centerY,
      halfSpanPx,
      this.focalLengthMm,
      this.curvature,
      this.yawDeg,
      this.pitchDeg,
      this.rollDeg,
      this.horizonOffset,
      this.cameraHeightUnits,
      this.rayDensity,
      this.sensorFormat,
      this.showHorizon ? 1 : 0,
      this.showVanishingRays ? 1 : 0,
      this.showVerticals ? 1 : 0,
      this.showGroundGrid ? 1 : 0,
      this.showFrameBox ? 1 : 0,
      this.showRuleOfThirds ? 1 : 0,
      this.thirdsOrientation
    ].join('|');

    if (this._bakedKey === key && this._bakedData) {
      return this._bakedData;
    }

    const segs = []; // flat [ax, ay, bx, by, widthScale, signedAlpha, ...]
    const pushSeg = (ax, ay, bx, by, widthScale, alphaScale, dashed = false) => {
      if (!Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(bx) || !Number.isFinite(by)) return;
      if (Math.abs(bx - ax) < 1e-4 && Math.abs(by - ay) < 1e-4) return;
      segs.push(ax, ay, bx, by, widthScale, dashed ? -alphaScale : alphaScale);
    };

    const isRectilinear = this.curvature <= 0.001;
    const curvSteps = isRectilinear ? 1 : 48;
    const pushWorldLine = (A, B, widthScale, alphaScale, dashed = false) => {
      if (isRectilinear) {
        const s = this._projectRectilinearSegment(A, B, centerX, centerY, halfSpanPx);
        if (s) pushSeg(s[0], s[1], s[2], s[3], widthScale, alphaScale, dashed);
        return;
      }
      const chains = this._traceWorldSegment(A, B, curvSteps, centerX, centerY, halfSpanPx, null);
      for (let c = 0; c < chains.length; c++) {
        const pts = chains[c];
        for (let i = 0; i < pts.length - 1; i++) {
          pushSeg(pts[i].x, pts[i].y, pts[i + 1].x, pts[i + 1].y, widthScale, alphaScale, dashed);
        }
      }
    };

    const densityMult = this.rayDensity === 'high' ? 1.5 : (this.rayDensity === 'low' ? 0.65 : 1.0);
    const { aspectH, focalScale, heightScale, pitchR, cosY, sinY, halfSpanFov } = this._getGuideLayout();

    // 1. Ground Grid
    if (this.showGroundGrid) {
      const gy = -this.cameraHeightUnits;
      const gridCount = Math.round(9 * densityMult);
      const stepM = 2.0 * focalScale * Math.max(1, heightScale * 0.75);
      const extent = gridCount * stepM;
      const downDist = this.pitchDeg < -2 ? Math.min(220, this.cameraHeightUnits / Math.max(0.16, Math.tan(-pitchR))) : 0;
      const gridCenterDist = Math.max(6.0 * focalScale * Math.max(1, heightScale * 0.45), downDist);
      const snapX = Math.round((sinY * gridCenterDist) / stepM) * stepM;
      const snapZ = Math.round((cosY * gridCenterDist) / stepM) * stepM;
      for (let i = -gridCount; i <= gridCount; i++) {
        const offX = snapX + i * stepM;
        const offZ = snapZ + i * stepM;
        pushWorldLine([offX, gy, snapZ - extent], [offX, gy, snapZ + extent], 0.8, 0.34, false);
        pushWorldLine([snapX - extent, gy, offZ], [snapX + extent, gy, offZ], 0.8, 0.34, false);
      }
    }

    // 2. Perspective Vanishing Rays
    if (this.showVanishingRays) {
      const fanCount = this.rayDensity === 'high' ? 7 : (this.rayDensity === 'low' ? 3 : 5);
      const elevMultipliers = this.rayDensity === 'high'
        ? [-1.15, -0.7, -0.32, 0.32, 0.7, 1.15]
        : (this.rayDensity === 'low' ? [-0.65, 0.65] : [-0.95, -0.4, 0.4, 0.95]);
      const lateralRange = Math.max(2, Math.round(fanCount * 0.8));
      const rayDist = 9.0 * focalScale * Math.max(1, heightScale * 0.5);
      const rayCenterX = sinY * rayDist;
      const rayCenterZ = cosY * rayDist;
      const frustumHalfW = rayDist * halfSpanFov;
      const frustumHalfH = frustumHalfW * aspectH;
      const stepLat = Math.max(1.2, (frustumHalfW * 1.25) / lateralRange);
      const lookCenterY = clamp(rayDist * Math.tan(pitchR) * 0.75, -this.cameraHeightUnits * 0.78, 55 * heightScale);
      const range = Math.max(70, rayDist * 6.5);

      for (let i = -lateralRange; i <= lateralRange; i++) {
        const offX = rayCenterX + i * stepLat;
        const offZ = rayCenterZ + i * stepLat;
        for (let e = 0; e < elevMultipliers.length; e++) {
          const elev = lookCenterY + elevMultipliers[e] * frustumHalfH;
          pushWorldLine([offX, elev, rayCenterZ - range], [offX, elev, rayCenterZ + range], 0.85, 0.50, false);
          pushWorldLine([rayCenterX - range, elev, offZ], [rayCenterX + range, elev, offZ], 0.85, 0.50, false);
        }
      }
    }

    // 3. Vertical / 3-Point Height Lines
    if (this.showVerticals) {
      const vertCount = this.rayDensity === 'high' ? 5 : (this.rayDensity === 'low' ? 2 : 3);
      const yMin = -this.cameraHeightUnits;
      const yMax = Math.max(16 * focalScale, this.cameraHeightUnits * 1.25);
      for (let iz = 1; iz <= 2; iz++) {
        const pz = iz * 4.8 * focalScale * Math.max(1, heightScale * 0.42);
        const stepX = Math.max(1.0, (pz * halfSpanFov * 1.35) / vertCount);
        for (let ix = -vertCount; ix <= vertCount; ix++) {
          const px = ix * stepX;
          const rx = px * cosY + pz * sinY;
          const rz = -px * sinY + pz * cosY;
          pushWorldLine([rx, yMin, rz], [rx, yMax, rz], 0.85, 0.44, false);
        }
      }
    }

    // 4. Horizon Line
    if (this.showHorizon) {
      const hSteps = 144;
      const maxJumpSq = Math.pow(halfSpanPx * 2.0, 2);
      let prevPt = null;
      for (let i = 0; i <= hSteps; i++) {
        const a = (i / hSteps) * Math.PI * 2;
        const proj = this.projectDirection(Math.sin(a), 0, Math.cos(a));
        if (!proj || Math.abs(proj.nx) > 14 || Math.abs(proj.ny) > 14) {
          prevPt = null;
          continue;
        }
        const sp = this._filmToSpace(proj.nx, proj.ny, centerX, centerY, halfSpanPx);
        if (prevPt) {
          const dSq = (sp.x - prevPt.x) * (sp.x - prevPt.x) + (sp.y - prevPt.y) * (sp.y - prevPt.y);
          if (dSq <= maxJumpSq) {
            pushSeg(prevPt.x, prevPt.y, sp.x, sp.y, 1.45, 1.0, false);
          }
        }
        prevPt = sp;
      }
    }

    // 5. Lens Sensor Frame Box & Rule of Thirds (synchronized to static canvas ratio)
    if (this.showFrameBox || this.showRuleOfThirds) {
      const isInfVert = !isStatic && this.thirdsOrientation === 'vertical';
      const fW = isStatic ? (staticW * 0.5) : (isInfVert ? (halfSpanPx * aspectH) : halfSpanPx);
      const fH = isStatic ? (staticH * 0.5) : (isInfVert ? halfSpanPx : (halfSpanPx * aspectH));
      const x0 = centerX - fW, x1 = centerX + fW;
      const y0 = centerY - fH, y1 = centerY + fH;
      if (this.showFrameBox) {
        pushSeg(x0, y0, x1, y0, 1.0, 0.72, true);
        pushSeg(x1, y0, x1, y1, 1.0, 0.72, true);
        pushSeg(x1, y1, x0, y1, 1.0, 0.72, true);
        pushSeg(x0, y1, x0, y0, 1.0, 0.72, true);
      }
      if (this.showRuleOfThirds) {
        if (!this.showFrameBox) {
          pushSeg(x0, y0, x1, y0, 0.8, 0.45, true);
          pushSeg(x1, y0, x1, y1, 0.8, 0.45, true);
          pushSeg(x1, y1, x0, y1, 0.8, 0.45, true);
          pushSeg(x0, y1, x0, y0, 0.8, 0.45, true);
        }
        for (const t of [1 / 3, 2 / 3]) {
          const vx = x0 + (x1 - x0) * t;
          const hy = y0 + (y1 - y0) * t;
          pushSeg(vx, y0, vx, y1, 0.8, 0.55, true);
          pushSeg(x0, hy, x1, hy, 0.8, 0.55, true);
        }
      }
    }

    // 6. Optical Axis Center Crosshair (constant small world anchor)
    const axisY = centerY - (this.horizonOffset || 0) * halfSpanPx;
    const armWorld = Math.max(10, halfSpanPx * 0.012);
    pushSeg(centerX - armWorld, axisY, centerX + armWorld, axisY, 1.15, 0.95, false);
    pushSeg(centerX, axisY - armWorld, centerX, axisY + armWorld, 1.15, 0.95, false);

    // Pack into Float32Array (6 vertices x 8 floats = 48 floats per segment)
    const segCount = (segs.length / 6) | 0;
    const verts = new Float32Array(segCount * 48);
    const cornerU = [0, 1, 0, 0, 1, 1];
    const cornerV = [-1, -1, 1, 1, -1, 1];
    let dst = 0;
    for (let s = 0; s < segCount; s++) {
      const b = s * 6;
      const ax = segs[b], ay = segs[b + 1], bx = segs[b + 2], by = segs[b + 3];
      const wSc = segs[b + 4], aSc = segs[b + 5];
      for (let k = 0; k < 6; k++) {
        verts[dst++] = ax;
        verts[dst++] = ay;
        verts[dst++] = bx;
        verts[dst++] = by;
        verts[dst++] = cornerU[k];
        verts[dst++] = cornerV[k];
        verts[dst++] = wSc;
        verts[dst++] = aSc;
      }
    }

    // Compute world coordinates for VP badges
    const rawVps = this.computeVanishingPoints();
    const vps = [];
    for (let i = 0; i < rawVps.length; i++) {
      const vp = rawVps[i];
      if (Math.abs(vp.nx) > 4.5 || Math.abs(vp.ny) > 4.5) continue;
      const sp = this._filmToSpace(vp.nx, vp.ny, centerX, centerY, halfSpanPx);
      vps.push({ label: vp.label, wx: sp.x, wy: sp.y });
    }

    this._bakedVersion++;
    this._bakedKey = key;
    this._bakedData = {
      version: this._bakedVersion,
      vertices: verts,
      vertexCount: segCount * 6,
      vps
    };
    return this._bakedData;
  }

  _syncVpDomLabels(engine, baked) {
    const layer = engine?.cameraVpContainer;
    if (!layer) return;
    if (!this.enabled || !this.showVPMarkers || !baked || !baked.vps || baked.vps.length === 0) {
      if (layer.style.display !== 'none') layer.style.display = 'none';
      return;
    }
    if (layer.style.display !== 'block') layer.style.display = 'block';

    if (!this._vpLabelEls) {
      this._vpLabelEls = [];
      for (let i = 0; i < 3; i++) {
        const pill = document.createElement('span');
        pill.className = 'cam-vp-pill';
        const dot = document.createElement('i');
        dot.className = 'cam-vp-dot';
        const txt = document.createElement('em');
        pill.append(dot, txt);
        layer.appendChild(pill);
        this._vpLabelEls.push({ pill, dot, txt });
      }
    }

    const vps = baked.vps;
    for (let i = 0; i < 3; i++) {
      const entry = this._vpLabelEls[i];
      if (i >= vps.length) {
        entry.pill.style.display = 'none';
        continue;
      }
      const vp = vps[i];
      const pt = engine._worldToScreen(vp.wx, vp.wy);
      entry.pill.style.display = 'inline-flex';
      entry.txt.textContent = vp.label;
      entry.pill.style.transform = `translate3d(${pt.x.toFixed(1)}px, ${pt.y.toFixed(1)}px, 0)`;
      if (this.colorMode === 'custom') {
        entry.dot.style.borderColor = this.customColor;
      } else {
        entry.dot.style.borderColor = '#ffffff';
      }
    }
  }

  // Render lightweight VP DOM pills (when GPU renderer handles geometry) OR fallback 2D canvas overlay
  renderCanvasOverlay(canvasEl, engine) {
    if (!engine) return;
    const gpuActive = !!(engine.gpuRenderer && engine.gpuRenderer.supported && !engine.gpuRenderer._contextLost);

    if (!this.enabled) {
      if (canvasEl) canvasEl.style.display = 'none';
      this._syncVpDomLabels(engine, null);
      return;
    }

    const baked = this.getBakedWorldLines(engine);
    this._syncVpDomLabels(engine, baked);

    if (gpuActive) {
      if (canvasEl && canvasEl.style.display !== 'none') {
        canvasEl.style.display = 'none';
      }
      return;
    }

    if (!canvasEl) return;
    canvasEl.style.display = 'block';
    canvasEl.style.mixBlendMode = this.colorMode === 'invert' ? 'difference' : 'normal';

    const rect = engine.getContainerRect ? engine.getContainerRect() : canvasEl.parentElement?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return;

    const targetW = Math.round(rect.width);
    const targetH = Math.round(rect.height);
    if (canvasEl.width !== targetW || canvasEl.height !== targetH) {
      canvasEl.width = targetW;
      canvasEl.height = targetH;
    }

    const ctx = canvasEl.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, targetW, targetH);

    const verts = baked.vertices;
    if (!verts || verts.length === 0) return;

    ctx.save();
    ctx.strokeStyle = this.colorMode === 'invert' ? '#ffffff' : this.customColor;
    ctx.globalAlpha = this.opacity;
    ctx.lineWidth = Math.max(0.8, this.lineWidth);
    ctx.beginPath();
    for (let i = 0; i < verts.length; i += 48) {
      const p0 = engine._worldToScreen(verts[i], verts[i + 1]);
      const p1 = engine._worldToScreen(verts[i + 2], verts[i + 3]);
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Render interactive 3D Scene Preview inside the Camera Editor Modal
  renderSceneEditorPreview(canvasEl, engine = null) {
    if (!canvasEl) return;
    const w = canvasEl.width;
    const h = canvasEl.height;
    const ctx = canvasEl.getContext('2d');
    if (!ctx || w <= 0 || h <= 0) return;

    ctx.clearRect(0, 0, w, h);

    // Brutalist dark stage background
    ctx.fillStyle = '#111214';
    ctx.fillRect(0, 0, w, h);

    const centerX = w * 0.5;
    const centerY = h * 0.5;
    const halfSpanPx = w * 0.34;
    const previewColor = this.colorMode === 'invert' ? '#e5e7eb' : this.customColor;

    // Render perspective guidelines
    this._renderSceneVectors(ctx, centerX, centerY, halfSpanPx, null, {
      lineWidthPx: 1.15,
      alpha: 0.78,
      strokeColor: previewColor,
      isPreview: true,
      engine
    });

    // Draw reference 3D calibration box centered at focus distance along yaw axis so artists immediately see foreshortening!
    const yawR = this.yawDeg * DEG2RAD;
    const boxScale = Math.max(1, this.cameraHeightUnits / 5.0);
    const dist = clamp(Math.max(this.focusDistanceM, this.cameraHeightUnits * 1.15), 1.8, 80.0);
    const bx = Math.sin(yawR) * dist;
    const bz = Math.cos(yawR) * dist;
    const gy = -this.cameraHeightUnits;
    const boxHalfW = 0.65 * boxScale;
    const boxH = 1.65 * boxScale;
    const corners = [
      [bx - boxHalfW, gy, bz - boxHalfW],
      [bx + boxHalfW, gy, bz - boxHalfW],
      [bx + boxHalfW, gy, bz + boxHalfW],
      [bx - boxHalfW, gy, bz + boxHalfW],
      [bx - boxHalfW, gy + boxH, bz - boxHalfW],
      [bx + boxHalfW, gy + boxH, bz - boxHalfW],
      [bx + boxHalfW, gy + boxH, bz + boxHalfW],
      [bx - boxHalfW, gy + boxH, bz + boxHalfW]
    ];
    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7]
    ];

    ctx.save();
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 1.6;
    ctx.globalAlpha = 0.92;
    const isRectilinear = this.curvature <= 0.001;
    for (let i = 0; i < edges.length; i++) {
      const [ia, ib] = edges[i];
      if (isRectilinear) {
        const s = this._projectRectilinearSegment(corners[ia], corners[ib], centerX, centerY, halfSpanPx);
        if (s) {
          ctx.beginPath();
          ctx.moveTo(s[0], s[1]);
          ctx.lineTo(s[2], s[3]);
          ctx.stroke();
        }
      } else {
        const segs = this._traceWorldSegment(corners[ia], corners[ib], 16, centerX, centerY, halfSpanPx, null);
        this._drawPolylines(ctx, segs);
      }
    }

    // Preview HUD telemetry stamp inside stage corner
    const hudReadout = this.computeOpticalReadout();
    ctx.fillStyle = 'rgba(0,0,0,0.75)';
    ctx.fillRect(8, 8, 224, 34);
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1;
    ctx.strokeRect(8, 8, 224, 34);

    ctx.fillStyle = '#ffffff';
    ctx.font = '900 9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText(`${Math.round(this.focalLengthMm)}MM · FOV ${hudReadout.hfovDeg.toFixed(0)}° · ${hudReadout.perspectiveType}`, 14, 21);
    ctx.fillStyle = '#a3a3a3';
    ctx.fillText(`YAW ${Math.round(this.yawDeg)}°  PITCH ${Math.round(this.pitchDeg)}°  ROLL ${Math.round(this.rollDeg)}°`, 14, 34);
    ctx.restore();
  }

  // Real Thin-Lens Depth of Field, FOV & Exposure EV diagnostic calculator (informational only)
  computeOpticalReadout() {
    const sensor = SENSOR_FORMATS[this.sensorFormat] || SENSOR_FORMATS.full_frame;
    const fMm = this.focalLengthMm;
    const fM = fMm / 1000;
    const N = this.aperture;
    const cM = sensor.cocMm / 1000;
    const s = Math.max(0.25, this.focusDistanceM);

    const hfovDeg = 2 * Math.atan(sensor.widthMm / (2 * fMm)) * RAD2DEG;
    const vfovDeg = 2 * Math.atan(sensor.heightMm / (2 * fMm)) * RAD2DEG;

    // Hyperfocal distance in meters
    const H = (fM * fM) / (N * cM) + fM;
    const nearM = (s * (H - fM)) / Math.max(0.01, (H + s - 2 * fM));
    const farM = s >= H ? Infinity : (s * (H - fM)) / Math.max(0.0001, (H - s));
    const totalDofM = Number.isFinite(farM) ? Math.max(0, farM - nearM) : Infinity;

    // Exposure EV100 & camera light sensitivity rating
    const shutterSec = this.shutterDenom >= 1 ? (1 / this.shutterDenom) : (1 / this.shutterDenom);
    const evCamera = Math.log2((N * N) / shutterSec) - Math.log2(this.iso / 100);
    // Relative stops vs sunny/neutral EV 12.0 baseline
    const evOffsetVsNeutral = 12.0 - evCamera;

    let lightLabel = 'BALANCED';
    let lightSummary = 'Standard daylight exposure balance.';
    if (evCamera >= 14.5) {
      lightLabel = 'VERY DARK SENSOR / SUNLIGHT ONLY';
      lightSummary = 'Very little light hits sensor—needs harsh direct sunlight or strobe.';
    } else if (evCamera >= 11.5) {
      lightLabel = 'OUTDOOR DAYLIGHT';
      lightSummary = 'Crisp sunlit outdoors level; shadows stay deep unless bounce fill exists.';
    } else if (evCamera >= 8.0) {
      lightLabel = 'OVERCAST / SHADE';
      lightSummary = 'Moderate light intake—fits overcast sky, open shade, or bright interiors.';
    } else if (evCamera >= 4.0) {
      lightLabel = 'INDOOR / DUSK';
      lightSummary = 'High light sensitivity—suitable for moody rooms, twilight, or dusk light.';
    } else {
      lightLabel = 'LOW-LIGHT / NIGHT';
      lightSummary = 'Massive light gathering—captures dim night ambience cleanly.';
    }

    let motionNote = 'Natural handheld crispness.';
    if (this.shutterDenom >= 500) motionNote = 'Freezes fast splashes, sparks, and airborne action razor-sharp.';
    else if (this.shutterDenom >= 125) motionNote = 'Clean motion clarity for walking subjects & portraits.';
    else if (this.shutterDenom >= 30) motionNote = 'Slight kinetic blur on brisk movement.';
    else motionNote = 'Long exposure: moving light trails, water, or crowds streak softly.';

    let blurNote = '';
    if (!Number.isFinite(farM)) {
      blurNote = `DEEP FOCUS: Sharp from ${nearM.toFixed(2)}m to infinity (∞). Minimal background blur.`;
    } else if (totalDofM < 0.35) {
      blurNote = `RAZOR-THIN FOCUS (${nearM.toFixed(2)}m → ${farM.toFixed(2)}m, ${(totalDofM * 100).toFixed(0)}cm wide). Foreground & background melt into strong bokeh.`;
    } else if (totalDofM < 2.2) {
      blurNote = `SELECTIVE BLUR (${nearM.toFixed(2)}m → ${farM.toFixed(2)}m, ${totalDofM.toFixed(2)}m band). Background separates softly from focal plane.`;
    } else {
      blurNote = `WIDE SHARPNESS (${nearM.toFixed(2)}m → ${farM.toFixed(2)}m, ${totalDofM.toFixed(1)}m band). Most mid-ground architecture remains clear.`;
    }

    let perspectiveType = '2-PT';
    if (this.curvature >= 0.35) perspectiveType = 'CURVILINEAR';
    else if (Math.abs(this.pitchDeg) > 10) perspectiveType = '3-PT';
    else if (Math.abs(this.yawDeg % 90) <= 3) perspectiveType = '1-PT';

    let lensExpectation = '';
    if (fMm <= 18) lensExpectation = 'Ultra-wide distortion pushes foreground huge & bends peripheral scale aggressively.';
    else if (fMm <= 28) lensExpectation = 'Wide dramatic depth; vanishing points pull close, strong foreshortening on limbs & buildings.';
    else if (fMm <= 60) lensExpectation = 'Natural human eye proportion; honest spacing without optical exaggeration.';
    else if (fMm <= 120) lensExpectation = 'Portrait flattening; background steps closer & facial proportions compress cleanly.';
    else lensExpectation = 'Heavy telephoto compression; overlapping planes stack like cutout theater flats.';

    if (Math.abs(this.pitchDeg) >= 18) {
      lensExpectation += this.pitchDeg > 0
        ? ' Looking upward drops the horizon low and converges verticals toward overhead zenith.'
        : ' Looking downward raises the horizon high and converges verticals toward the ground nadir.';
    }
    if (Math.abs(this.rollDeg) >= 6) {
      lensExpectation += ` Tilted horizon (${Math.round(this.rollDeg)}°) drives diagonal energy across verticals & horizon.`;
    }

    return {
      hfovDeg,
      vfovDeg,
      hyperfocalM: H,
      nearM,
      farM,
      totalDofM,
      evCamera,
      evOffsetVsNeutral,
      lightLabel,
      lightSummary,
      motionNote,
      blurNote,
      perspectiveType,
      lensExpectation,
      presetNote: this.getPresetById(this.presetId)?.note || ''
    };
  }
}
