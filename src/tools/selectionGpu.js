import {
    hasSelectionPerspective,
    computeUnitToNormQuadHomography,
    getSelectionOpList,
    computeFloatingSelectionWorldBounds,
    buildBinaryMaskCanvasForPath
} from './selection.js';
import { captureLayerSnapshot } from '../engine/backupPool.js';
import { LAYERS_COUNT } from '../constants.js';

const MAX_OPS = 12;
const MAX_GPU_PINS = 48;
const DEFAULT_GRID_SIZE = 48;

const SEL_MESH_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_unitUv; // [0..1, 0..1]

uniform vec2 u_viewport;
uniform vec2 u_viewCenter;
uniform vec2 u_pan;
uniform float u_zoom;
uniform float u_cosR;
uniform float u_sinR;
uniform float u_isMirrored;

uniform int u_opCount;
uniform vec2 u_initOrigin;   // [baseOx - margin0, baseOy - margin0]
uniform vec2 u_srcTexSize;   // [texW, texH]
uniform vec4 u_opRect[${MAX_OPS}];     // [refX, refY, origW, origH]
uniform vec4 u_opTarget[${MAX_OPS}];   // [x, y, scX * mirrorX, scY * mirrorY]
uniform vec4 u_opSkewRot[${MAX_OPS}];  // [skewX, skewY, cosRot, sinRot]
uniform mat3 u_opHomog[${MAX_OPS}];
uniform vec4 u_opMeta[${MAX_OPS}];     // [hasPersp, pinStart, pinCount, margin]
uniform vec4 u_pinData[${MAX_GPU_PINS}]; // [ox, oy, dx, dy]

// Bake mode: 0 = render directly to screen viewport; 1 = bake into world FBO [u_bakeRect]
uniform int u_bakeMode;
uniform vec4 u_bakeRect; // [worldX, worldY, worldW, worldH]

out vec2 v_uv;
out vec2 v_worldPos;

void main() {
    float texW = max(1.0, u_srcTexSize.x);
    float texH = max(1.0, u_srcTexSize.y);

    vec2 wxWorld = u_initOrigin + a_unitUv * vec2(texW, texH);
    float totalPerspW = 1.0;

    for (int k = 0; k < ${MAX_OPS}; k++) {
        if (k >= u_opCount) break;
        vec4 oRect = u_opRect[k];
        vec4 oTgt = u_opTarget[k];
        vec4 oSR = u_opSkewRot[k];
        vec4 oMeta = u_opMeta[k];

        float origW = max(1.0, oRect.z);
        float origH = max(1.0, oRect.w);
        float margin = oMeta.w;

        vec2 px = (wxWorld - oRect.xy) + vec2(margin);

        int pStart = int(oMeta.y + 0.5);
        int pCount = int(oMeta.z + 0.5);
        if (pCount > 0) {
            int pEnd = pStart + pCount;
            float sumW = 0.0;
            vec2 disp = vec2(0.0);
            bool exact = false;
            for (int i = 0; i < ${MAX_GPU_PINS}; i++) {
                if (i < pStart) continue;
                if (i >= pEnd) break;
                vec4 pin = u_pinData[i];
                vec2 d = px - pin.xy;
                float distSq = dot(d, d);
                if (distSq < 0.0001) {
                    disp = pin.zw;
                    exact = true;
                    break;
                }
                float w = 1.0 / distSq;
                sumW += w;
                disp += w * pin.zw;
            }
            if (exact) {
                px += disp;
            } else if (sumW > 0.0) {
                px += disp / sumW;
            }
        }

        vec2 c;
        if (oMeta.x > 0.5) {
            vec2 uvBox = (px - vec2(margin)) / vec2(origW, origH);
            vec3 h = u_opHomog[k] * vec3(uvBox, 1.0);
            float pw = max(0.001, h.z);
            totalPerspW = clamp(totalPerspW * pw, 0.01, 64.0);
            c = (h.xy / pw) * (vec2(origW, origH) * 0.5) * oTgt.zw;
        } else {
            vec2 centerOff = vec2(margin) + vec2(origW, origH) * 0.5;
            c = (px - centerOff) * oTgt.zw;
        }

        vec2 skewed = vec2(c.x + oSR.x * c.y, c.y + oSR.y * c.x);
        vec2 rotated = vec2(
            skewed.x * oSR.z - skewed.y * oSR.w,
            skewed.x * oSR.w + skewed.y * oSR.z
        );

        vec2 pivotWorld = oTgt.xy + vec2(origW, origH) * 0.5;
        wxWorld = pivotWorld + rotated;
    }

    v_uv = a_unitUv;
    v_worldPos = wxWorld;

    if (u_bakeMode == 1) {
        vec2 bUv = (wxWorld - u_bakeRect.xy) / max(u_bakeRect.zw, vec2(1.0));
        vec2 clipPos = vec2(bUv.x * 2.0 - 1.0, bUv.y * 2.0 - 1.0);
        gl_Position = vec4(clipPos * totalPerspW, 0.0, totalPerspW);
    } else {
        float mx = u_isMirrored > 0.5 ? -wxWorld.x : wxWorld.x;
        float my = wxWorld.y;
        float rx = mx * u_cosR - my * u_sinR;
        float ry = mx * u_sinR + my * u_cosR;
        vec2 screenPos = u_viewCenter + u_pan + vec2(rx, ry) * u_zoom;
        vec2 clipPos = vec2(
            (screenPos.x / u_viewport.x) * 2.0 - 1.0,
            1.0 - (screenPos.y / u_viewport.y) * 2.0
        );
        gl_Position = vec4(clipPos * totalPerspW, 0.0, totalPerspW);
    }
}
`;

const SEL_MESH_FS = `#version 300 es
precision highp float;

in vec2 v_uv;
in vec2 v_worldPos;

uniform sampler2D u_tex;
uniform vec2 u_texRes;
uniform float u_opacity;
uniform int u_clipToBoard;
uniform vec2 u_boardHalfSize;
uniform int u_unpremulOutput;

out vec4 outColor;

void main() {
    if (u_clipToBoard == 1) {
        if (abs(v_worldPos.x) > u_boardHalfSize.x || abs(v_worldPos.y) > u_boardHalfSize.y) {
            discard;
        }
    }
    vec2 cMin = 0.5 / max(u_texRes, vec2(1.0));
    vec4 baseSample = texture(u_tex, clamp(v_uv, cMin, 1.0 - cMin));
    if (baseSample.a <= 0.004) {
        discard;
    }
    vec4 texCol = baseSample * u_opacity;
    if (u_unpremulOutput == 1) {
        if (texCol.a <= 0.004) {
            discard;
        }
        gl_FragDepth = 1.0 - clamp(baseSample.a, 0.0, 1.0);
        outColor = vec4(clamp(texCol.rgb / texCol.a, 0.0, 1.0), clamp(texCol.a, 0.0, 1.0));
    } else {
        if (texCol.a <= 0.0005) {
            discard;
        }
        gl_FragDepth = 1.0 - clamp(baseSample.a, 0.0, 1.0);
        outColor = texCol;
    }
}
`;

const SEL_BLIT_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_unitPos;
out vec2 v_uv;
void main() {
    v_uv = vec2(a_unitPos.x, 1.0 - a_unitPos.y);
    gl_Position = vec4(a_unitPos.x * 2.0 - 1.0, 1.0 - a_unitPos.y * 2.0, 0.0, 1.0);
}
`;

const SEL_BLIT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_opacity;
uniform int u_bw;
out vec4 outColor;
void main() {
    vec4 col = texture(u_tex, v_uv);
    if (col.a <= 0.0005) discard;
    if (u_bw == 1) {
        float lum = dot(col.rgb, vec3(0.2126, 0.7152, 0.0722));
        col.rgb = vec3(lum);
    }
    outColor = col * u_opacity;
}
`;

const SEL_RECT_BLIT_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_unitPos;
uniform vec4 u_srcRect;
uniform vec4 u_dstRect;
uniform vec4 u_uvSubRect;
out vec2 v_uv;
void main() {
    v_uv = u_uvSubRect.xy + a_unitPos * u_uvSubRect.zw;
    vec2 worldPos = u_srcRect.xy + a_unitPos * u_srcRect.zw;
    vec2 normDst = (worldPos - u_dstRect.xy) / max(u_dstRect.zw, vec2(1.0));
    gl_Position = vec4(normDst * 2.0 - 1.0, 0.0, 1.0);
}
`;

const SEL_CLIP_MASK_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 outColor;
void main() {
    float a = texture(u_tex, v_uv).a;
    outColor = vec4(1.0, 1.0, 1.0, a >= 0.5 ? 1.0 : 0.0);
}
`;

export class SelectionGpuRenderer {
    constructor(gpuRenderer) {
        this.gpu = gpuRenderer;
        this.program = null;
        this.locs = null;
        this.gridVao = null;
        this.gridVbo = null;
        this.gridVertCount = 0;

        this.srcTex = null;
        this.cachedCanvasRef = null;
        this.cachedTexVer = -1;
        this.cachedTexW = 0;
        this.cachedTexH = 0;

        this.bakeFbo = null;
        this.bakeTex = null;
        this.bakeDepthRb = null;
        this.bakeTexW = 0;
        this.bakeTexH = 0;

        this.previewFbo = null;
        this.previewTex = null;
        this.previewDepthRb = null;
        this.previewTexW = 0;
        this.previewTexH = 0;
        this.blitProgram = null;
        this.blitLocs = null;
        this.rectBlitProgram = null;
        this.rectBlitLocs = null;
        this.clipMaskProgram = null;
        this.clipMaskLocs = null;
        this.chunkFbo = null;
        this._worldReadBuf = null;

        this.maxTexSize = 4096;

        this._opRectBuf = new Float32Array(MAX_OPS * 4);
        this._opTargetBuf = new Float32Array(MAX_OPS * 4);
        this._opSkewRotBuf = new Float32Array(MAX_OPS * 4);
        this._opHomogBuf = new Float32Array(MAX_OPS * 9);
        this._opMetaBuf = new Float32Array(MAX_OPS * 4);
        this._pinDataBuf = new Float32Array(MAX_GPU_PINS * 4);
    }

    _ensureInit() {
        const gl = this.gpu && this.gpu.gl;
        if (!gl || gl.isContextLost()) return false;
        if (this.program && this.blitProgram && this.rectBlitProgram && this.gridVao) return true;

        this.maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
        if (!this.program) {
            this.program = this.gpu._createProgram(SEL_MESH_VS, SEL_MESH_FS);
            if (!this.program) return false;
        }
        if (!this.blitProgram) {
            this.blitProgram = this.gpu._createProgram(SEL_BLIT_VS, SEL_BLIT_FS);
            if (!this.blitProgram) return false;
            this.blitLocs = {
                u_tex: gl.getUniformLocation(this.blitProgram, 'u_tex'),
                u_opacity: gl.getUniformLocation(this.blitProgram, 'u_opacity'),
                u_bw: gl.getUniformLocation(this.blitProgram, 'u_bw')
            };
        }
        if (!this.rectBlitProgram) {
            this.rectBlitProgram = this.gpu._createProgram(SEL_RECT_BLIT_VS, SEL_BLIT_FS);
            if (!this.rectBlitProgram) return false;
            this.rectBlitLocs = {
                u_srcRect: gl.getUniformLocation(this.rectBlitProgram, 'u_srcRect'),
                u_dstRect: gl.getUniformLocation(this.rectBlitProgram, 'u_dstRect'),
                u_uvSubRect: gl.getUniformLocation(this.rectBlitProgram, 'u_uvSubRect'),
                u_tex: gl.getUniformLocation(this.rectBlitProgram, 'u_tex'),
                u_opacity: gl.getUniformLocation(this.rectBlitProgram, 'u_opacity'),
                u_bw: gl.getUniformLocation(this.rectBlitProgram, 'u_bw')
            };
        }
        if (!this.clipMaskProgram) {
            this.clipMaskProgram = this.gpu._createProgram(SEL_RECT_BLIT_VS, SEL_CLIP_MASK_FS);
            if (!this.clipMaskProgram) return false;
            this.clipMaskLocs = {
                u_srcRect: gl.getUniformLocation(this.clipMaskProgram, 'u_srcRect'),
                u_dstRect: gl.getUniformLocation(this.clipMaskProgram, 'u_dstRect'),
                u_uvSubRect: gl.getUniformLocation(this.clipMaskProgram, 'u_uvSubRect'),
                u_tex: gl.getUniformLocation(this.clipMaskProgram, 'u_tex')
            };
        }

        this.locs = {
            u_viewport: gl.getUniformLocation(this.program, 'u_viewport'),
            u_viewCenter: gl.getUniformLocation(this.program, 'u_viewCenter'),
            u_pan: gl.getUniformLocation(this.program, 'u_pan'),
            u_zoom: gl.getUniformLocation(this.program, 'u_zoom'),
            u_cosR: gl.getUniformLocation(this.program, 'u_cosR'),
            u_sinR: gl.getUniformLocation(this.program, 'u_sinR'),
            u_isMirrored: gl.getUniformLocation(this.program, 'u_isMirrored'),
            u_opCount: gl.getUniformLocation(this.program, 'u_opCount'),
            u_initOrigin: gl.getUniformLocation(this.program, 'u_initOrigin'),
            u_srcTexSize: gl.getUniformLocation(this.program, 'u_srcTexSize'),
            u_opRect: gl.getUniformLocation(this.program, 'u_opRect'),
            u_opTarget: gl.getUniformLocation(this.program, 'u_opTarget'),
            u_opSkewRot: gl.getUniformLocation(this.program, 'u_opSkewRot'),
            u_opHomog: gl.getUniformLocation(this.program, 'u_opHomog'),
            u_opMeta: gl.getUniformLocation(this.program, 'u_opMeta'),
            u_pinData: gl.getUniformLocation(this.program, 'u_pinData'),
            u_bakeMode: gl.getUniformLocation(this.program, 'u_bakeMode'),
            u_bakeRect: gl.getUniformLocation(this.program, 'u_bakeRect'),
            u_tex: gl.getUniformLocation(this.program, 'u_tex'),
            u_texRes: gl.getUniformLocation(this.program, 'u_texRes'),
            u_opacity: gl.getUniformLocation(this.program, 'u_opacity'),
            u_clipToBoard: gl.getUniformLocation(this.program, 'u_clipToBoard'),
            u_boardHalfSize: gl.getUniformLocation(this.program, 'u_boardHalfSize'),
            u_unpremulOutput: gl.getUniformLocation(this.program, 'u_unpremulOutput')
        };

        const N = DEFAULT_GRID_SIZE;
        const vertCount = N * N * 6;
        const verts = new Float32Array(vertCount * 2);
        let p = 0;
        for (let i = 0; i < N; i++) {
            const u0 = i / N;
            const u1 = (i + 1) / N;
            for (let j = 0; j < N; j++) {
                const v0 = j / N;
                const v1 = (j + 1) / N;
                verts[p++] = u0; verts[p++] = v0;
                verts[p++] = u1; verts[p++] = v0;
                verts[p++] = u0; verts[p++] = v1;
                verts[p++] = u1; verts[p++] = v0;
                verts[p++] = u1; verts[p++] = v1;
                verts[p++] = u0; verts[p++] = v1;
            }
        }

        this.gridVao = gl.createVertexArray();
        this.gridVbo = gl.createBuffer();
        gl.bindVertexArray(this.gridVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.gridVbo);
        gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindVertexArray(null);
        this.gridVertCount = vertCount;

        return true;
    }

    _ensureSourceTexture(sel) {
        const gl = this.gpu.gl;
        const srcCanvas = sel.originalCanvas || sel.canvas;
        if (!srcCanvas || srcCanvas.width < 1 || srcCanvas.height < 1) return false;

        const ver = sel._gpuTexVersion || 0;
        if (
            this.srcTex &&
            this.cachedCanvasRef === srcCanvas &&
            this.cachedTexVer === ver
        ) {
            return true;
        }

        let uploadSource = srcCanvas;
        const maxAllowed = Math.min(4096, this.maxTexSize || 4096);
        if (srcCanvas.width > maxAllowed || srcCanvas.height > maxAllowed) {
            const ratio = Math.min(maxAllowed / srcCanvas.width, maxAllowed / srcCanvas.height);
            const tmp = document.createElement('canvas');
            tmp.width = Math.max(1, Math.round(srcCanvas.width * ratio));
            tmp.height = Math.max(1, Math.round(srcCanvas.height * ratio));
            const tCtx = tmp.getContext('2d');
            tCtx.imageSmoothingEnabled = true;
            tCtx.imageSmoothingQuality = 'high';
            tCtx.drawImage(srcCanvas, 0, 0, tmp.width, tmp.height);
            uploadSource = tmp;
        }

        this.srcTex = this.gpu._createOrUpdateTexture(this.srcTex, uploadSource, true);
        if (this.srcTex) {
            gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.generateMipmap(gl.TEXTURE_2D);
        }
        this.cachedCanvasRef = srcCanvas;
        this.cachedTexVer = ver;
        this.cachedTexW = uploadSource.width;
        this.cachedTexH = uploadSource.height;
        return true;
    }

    _isPixelExactSel(sel) {
        if (!sel) return false;
        const ops = getSelectionOpList(sel);
        for (let k = 0; k < ops.length; k++) {
            const op = ops[k];
            const scX = op.scaleX !== undefined ? op.scaleX : (op.scale || 1.0);
            const scY = op.scaleY !== undefined ? op.scaleY : (op.scale || 1.0);
            if (Math.abs(scX - 1.0) > 1e-4 || Math.abs(scY - 1.0) > 1e-4) return false;
            if (Math.abs(op.rotation || 0) > 1e-5) return false;
            if (Math.abs(op.skewX || 0) > 1e-5 || Math.abs(op.skewY || 0) > 1e-5) return false;
            if (hasSelectionPerspective(op)) return false;
            if (Array.isArray(op.pins) && op.pins.some(p => Math.hypot(p.x - p.ox, p.y - p.oy) > 0.01)) return false;
        }
        return true;
    }

    _bindSrcTexWithFilter(useNearest, useMipmapMin = false) {
        const gl = this.gpu.gl;
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
        const minFilter = useNearest ? gl.NEAREST : (useMipmapMin ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
        const magFilter = useNearest ? gl.NEAREST : gl.LINEAR;
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);
    }

    _bindTransformOpUniforms(sel) {
        const gl = this.gpu.gl;
        const srcCanvas = sel.originalCanvas || sel.canvas;
        const srcW = srcCanvas ? srcCanvas.width : (sel.width || 1);
        const srcH = srcCanvas ? srcCanvas.height : (sel.height || 1);
        const ops = getSelectionOpList(sel);
        const count = Math.min(MAX_OPS, ops.length);

        const baseOx = sel._origX !== undefined
            ? sel._origX
            : (sel.refX !== undefined ? sel.refX : sel.x);
        const baseOy = sel._origY !== undefined
            ? sel._origY
            : (sel.refY !== undefined ? sel.refY : sel.y);
        const initMargin = (ops[0] && ops[0].deformMargin) ? ops[0].deformMargin : 0;

        gl.uniform1i(this.locs.u_opCount, count);
        gl.uniform2f(this.locs.u_initOrigin, baseOx - initMargin, baseOy - initMargin);
        gl.uniform2f(this.locs.u_srcTexSize, srcW, srcH);

        let pinCursor = 0;
        for (let k = 0; k < count; k++) {
            const op = ops[k];
            const origW = op.width || srcW;
            const origH = op.height || srcH;
            const refX = op.refX !== undefined ? op.refX : baseOx;
            const refY = op.refY !== undefined ? op.refY : baseOy;
            const scX = (op.scaleX !== undefined ? op.scaleX : (op.scale || 1.0)) * (op.mirrorX ? -1.0 : 1.0);
            const scY = (op.scaleY !== undefined ? op.scaleY : (op.scale || 1.0)) * (op.mirrorY ? -1.0 : 1.0);
            const skewX = op.skewX || 0;
            const skewY = op.skewY || 0;
            const rot = op.rotation || 0;
            const margin = op.deformMargin || 0;

            this._opRectBuf[k * 4 + 0] = refX;
            this._opRectBuf[k * 4 + 1] = refY;
            this._opRectBuf[k * 4 + 2] = origW;
            this._opRectBuf[k * 4 + 3] = origH;

            this._opTargetBuf[k * 4 + 0] = op.x;
            this._opTargetBuf[k * 4 + 1] = op.y;
            this._opTargetBuf[k * 4 + 2] = scX;
            this._opTargetBuf[k * 4 + 3] = scY;

            this._opSkewRotBuf[k * 4 + 0] = skewX;
            this._opSkewRotBuf[k * 4 + 1] = skewY;
            this._opSkewRotBuf[k * 4 + 2] = Math.cos(rot);
            this._opSkewRotBuf[k * 4 + 3] = Math.sin(rot);

            const hasPersp = hasSelectionPerspective(op);
            if (hasPersp) {
                const h = computeUnitToNormQuadHomography(op);
                this._opHomogBuf.set(h, k * 9);
            } else {
                const b = k * 9;
                this._opHomogBuf[b + 0] = 2; this._opHomogBuf[b + 1] = 0; this._opHomogBuf[b + 2] = 0;
                this._opHomogBuf[b + 3] = 0; this._opHomogBuf[b + 4] = 2; this._opHomogBuf[b + 5] = 0;
                this._opHomogBuf[b + 6] = -1; this._opHomogBuf[b + 7] = -1; this._opHomogBuf[b + 8] = 1;
            }

            const pins = Array.isArray(op.pins) ? op.pins : null;
            const pStart = pinCursor;
            let pCount = 0;
            if (pins && pins.length > 0) {
                const avail = Math.min(pins.length, MAX_GPU_PINS - pinCursor);
                for (let i = 0; i < avail; i++) {
                    const idx = (pinCursor + i) * 4;
                    this._pinDataBuf[idx + 0] = pins[i].ox;
                    this._pinDataBuf[idx + 1] = pins[i].oy;
                    this._pinDataBuf[idx + 2] = pins[i].x - pins[i].ox;
                    this._pinDataBuf[idx + 3] = pins[i].y - pins[i].oy;
                }
                pCount = avail;
                pinCursor += avail;
            }

            this._opMetaBuf[k * 4 + 0] = hasPersp ? 1 : 0;
            this._opMetaBuf[k * 4 + 1] = pStart;
            this._opMetaBuf[k * 4 + 2] = pCount;
            this._opMetaBuf[k * 4 + 3] = margin;
        }

        gl.uniform4fv(this.locs.u_opRect, this._opRectBuf);
        gl.uniform4fv(this.locs.u_opTarget, this._opTargetBuf);
        gl.uniform4fv(this.locs.u_opSkewRot, this._opSkewRotBuf);
        gl.uniformMatrix3fv(this.locs.u_opHomog, false, this._opHomogBuf);
        gl.uniform4fv(this.locs.u_opMeta, this._opMetaBuf);
        if (pinCursor > 0) {
            gl.uniform4fv(this.locs.u_pinData, this._pinDataBuf);
        }
    }

    _ensureDepthTarget(kind, w, h) {
        const gl = this.gpu.gl;
        const isPreview = kind === 'preview';
        const fboKey = isPreview ? 'previewFbo' : 'bakeFbo';
        const texKey = isPreview ? 'previewTex' : 'bakeTex';
        const rbKey = isPreview ? 'previewDepthRb' : 'bakeDepthRb';
        const wKey = isPreview ? 'previewTexW' : 'bakeTexW';
        const hKey = isPreview ? 'previewTexH' : 'bakeTexH';

        if (!this[fboKey]) this[fboKey] = gl.createFramebuffer();
        if (!this[texKey] || !this[rbKey] || this[wKey] !== w || this[hKey] !== h) {
            if (this[texKey]) gl.deleteTexture(this[texKey]);
            if (this[rbKey]) gl.deleteRenderbuffer(this[rbKey]);

            const tex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, isPreview ? gl.NEAREST : gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, isPreview ? gl.NEAREST : gl.LINEAR);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

            const rb = gl.createRenderbuffer();
            gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
            gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
            gl.bindRenderbuffer(gl.RENDERBUFFER, null);

            this[texKey] = tex;
            this[rbKey] = rb;
            this[wKey] = w;
            this[hKey] = h;

            const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
            gl.bindFramebuffer(gl.FRAMEBUFFER, this[fboKey]);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
            gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rb);
            gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
        }
    }

    renderFloatingSelection(engine, viewParams) {
        const sel = engine && engine.floatingSelection;
        if (!sel || !(sel.originalCanvas || sel.canvas)) return;
        if (!this._ensureInit() || !this._ensureSourceTexture(sel)) return;

        const gl = this.gpu.gl;
        const srcCanvas = sel.originalCanvas || sel.canvas;
        const opacity = sel.opacity !== undefined ? sel.opacity : 1.0;
        const prevVp = gl.getParameter(gl.VIEWPORT);
        const targetW = Math.max(1, (prevVp && prevVp[2]) ? prevVp[2] : (gl.drawingBufferWidth || viewParams.viewW));
        const targetH = Math.max(1, (prevVp && prevVp[3]) ? prevVp[3] : (gl.drawingBufferHeight || viewParams.viewH));
        const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
        const prevBlend = gl.isEnabled(gl.BLEND);
        const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
        const prevDepth = gl.isEnabled(gl.DEPTH_TEST);

        this._ensureDepthTarget('preview', targetW, targetH);

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.previewFbo);
        gl.viewport(0, 0, targetW, targetH);
        gl.disable(gl.SCISSOR_TEST);
        gl.disable(gl.BLEND);
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);
        gl.depthFunc(gl.LEQUAL);
        gl.clearDepth(1.0);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

        gl.useProgram(this.program);
        gl.bindVertexArray(this.gridVao);

        gl.uniform2f(this.locs.u_viewport, viewParams.viewW, viewParams.viewH);
        gl.uniform2f(this.locs.u_viewCenter, viewParams.cx, viewParams.cy);
        gl.uniform2f(this.locs.u_pan, viewParams.px, viewParams.py);
        gl.uniform1f(this.locs.u_zoom, viewParams.zoom);
        gl.uniform1f(this.locs.u_cosR, viewParams.cosR);
        gl.uniform1f(this.locs.u_sinR, viewParams.sinR);
        gl.uniform1f(this.locs.u_isMirrored, viewParams.isMirrored);

        this._bindTransformOpUniforms(sel);

        gl.uniform1i(this.locs.u_bakeMode, 0);
        gl.uniform4f(this.locs.u_bakeRect, 0, 0, 1, 1);
        gl.uniform1i(this.locs.u_tex, 0);
        gl.uniform2f(this.locs.u_texRes, this.cachedTexW || srcCanvas.width, this.cachedTexH || srcCanvas.height);
        gl.uniform1f(this.locs.u_opacity, 1.0);
        gl.uniform1i(this.locs.u_clipToBoard, engine.isStatic ? 1 : 0);
        gl.uniform2f(this.locs.u_boardHalfSize, engine.staticWidth * 0.5, engine.staticHeight * 0.5);
        gl.uniform1i(this.locs.u_unpremulOutput, 0);

        const pixelExact = this._isPixelExactSel(sel);
        const isOneToOneView = pixelExact &&
            Math.abs((viewParams.zoom || 1) - 1.0) < 1e-4 &&
            Math.abs(viewParams.sinR || 0) < 1e-4;
        this._bindSrcTexWithFilter(isOneToOneView, (viewParams.zoom || 1) < 0.85);

        gl.drawArrays(gl.TRIANGLES, 0, this.gridVertCount);

        // Composite flattened depth-resolved selection once onto destination framebuffer
        gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
        if (prevVp) gl.viewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
        if (!prevDepth) gl.disable(gl.DEPTH_TEST);
        if (prevScissor) gl.enable(gl.SCISSOR_TEST);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

        gl.useProgram(this.blitProgram);
        gl.bindVertexArray(this.gpu.vao);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.previewTex);
        gl.uniform1i(this.blitLocs.u_tex, 0);
        const activeLs = engine.layerSettings?.[engine.activeLayer];
        const layerOp = activeLs && activeLs.opacity !== undefined ? activeLs.opacity : 1.0;
        const layerBw = !!(activeLs && activeLs.bw) || !!engine.valueCheck;
        gl.uniform1f(this.blitLocs.u_opacity, opacity * layerOp);
        gl.uniform1i(this.blitLocs.u_bw, layerBw ? 1 : 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);

        if (!prevBlend) gl.disable(gl.BLEND);
        // Restore quadProgram and shared unit quad VAO for subsequent layers
        gl.useProgram(this.gpu.quadProgram);
        gl.bindVertexArray(this.gpu.vao);
    }

    computeWorldBounds(sel) {
        return computeFloatingSelectionWorldBounds(sel);
    }

    bakeSelectionWorldCanvas(engine, sel) {
        if (!sel || !(sel.originalCanvas || sel.canvas)) return null;
        if (!this._ensureInit() || !this._ensureSourceTexture(sel)) return null;

        const gl = this.gpu.gl;
        const srcCanvas = sel.originalCanvas || sel.canvas;
        const opacity = sel.opacity !== undefined ? sel.opacity : 1.0;

        const bounds = this.computeWorldBounds(sel);
        const worldX = Math.floor(bounds.minX) - 2;
        const worldY = Math.floor(bounds.minY) - 2;
        const worldW = Math.max(1, Math.ceil(bounds.maxX) + 2 - worldX);
        const worldH = Math.max(1, Math.ceil(bounds.maxY) + 2 - worldY);

        const maxDim = Math.min(4096, this.maxTexSize || 4096);
        const scaleDown = Math.min(1.0, maxDim / Math.max(worldW, worldH));
        const pixW = Math.max(1, Math.round(worldW * scaleDown));
        const pixH = Math.max(1, Math.round(worldH * scaleDown));

        this._ensureDepthTarget('bake', pixW, pixH);

        const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
        const prevVp = gl.getParameter(gl.VIEWPORT);
        const prevBlend = gl.isEnabled(gl.BLEND);
        const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
        const prevDepth = gl.isEnabled(gl.DEPTH_TEST);

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bakeFbo);
        gl.viewport(0, 0, pixW, pixH);
        gl.disable(gl.SCISSOR_TEST);
        gl.disable(gl.BLEND);
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);
        gl.depthFunc(gl.LEQUAL);
        gl.clearDepth(1.0);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

        gl.useProgram(this.program);
        gl.bindVertexArray(this.gridVao);
        gl.uniform2f(this.locs.u_viewport, pixW, pixH);
        gl.uniform2f(this.locs.u_viewCenter, pixW * 0.5, pixH * 0.5);
        gl.uniform2f(this.locs.u_pan, 0, 0);
        gl.uniform1f(this.locs.u_zoom, 1.0);
        gl.uniform1f(this.locs.u_cosR, 1.0);
        gl.uniform1f(this.locs.u_sinR, 0.0);
        gl.uniform1f(this.locs.u_isMirrored, 0.0);

        this._bindTransformOpUniforms(sel);

        gl.uniform1i(this.locs.u_bakeMode, 1);
        gl.uniform4f(this.locs.u_bakeRect, worldX, worldY, worldW, worldH);
        gl.uniform1i(this.locs.u_tex, 0);
        gl.uniform2f(this.locs.u_texRes, this.cachedTexW || srcCanvas.width, this.cachedTexH || srcCanvas.height);
        gl.uniform1f(this.locs.u_opacity, opacity);
        gl.uniform1i(this.locs.u_clipToBoard, 0);
        gl.uniform2f(this.locs.u_boardHalfSize, engine.staticWidth * 0.5, engine.staticHeight * 0.5);
        gl.uniform1i(this.locs.u_unpremulOutput, 1);

        const pixelExact = this._isPixelExactSel(sel) && scaleDown === 1.0;
        this._bindSrcTexWithFilter(pixelExact, scaleDown < 0.85);
        gl.drawArrays(gl.TRIANGLES, 0, this.gridVertCount);

        const neededBytes = pixW * pixH * 4;
        if (!this._worldReadBuf || this._worldReadBuf.length < neededBytes) {
            this._worldReadBuf = new Uint8ClampedArray(neededBytes);
        }
        const pixels = this._worldReadBuf.subarray(0, neededBytes);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        gl.readPixels(0, 0, pixW, pixH, gl.RGBA, gl.UNSIGNED_BYTE, pixels);

        gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
        if (prevVp) gl.viewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
        if (!prevDepth) gl.disable(gl.DEPTH_TEST);
        if (prevBlend) gl.enable(gl.BLEND);
        if (prevScissor) gl.enable(gl.SCISSOR_TEST);
        gl.bindVertexArray(null);

        const outCanvas = document.createElement('canvas');
        outCanvas.width = pixW;
        outCanvas.height = pixH;
        const outCtx = outCanvas.getContext('2d');
        outCtx.putImageData(new ImageData(pixels, pixW, pixH), 0, 0);

        return {
            canvas: outCanvas,
            worldX,
            worldY,
            worldW,
            worldH
        };
    }

    bakeSelectionIntoChunks(engine, sel, applyHistory, clipPath = null) {
        if (!engine || !sel || !(sel.originalCanvas || sel.canvas)) return false;
        const layer = engine.activeLayer;
        const queue = this.gpu && this.gpu.commitQueue;
        if (layer < 0 || !queue || !this.gpu?.vao) return false;
        if (!this._ensureInit() || !this._ensureSourceTexture(sel)) return false;

        const gl = this.gpu.gl;
        const srcCanvas = sel.originalCanvas || sel.canvas;
        const opacity = sel.opacity !== undefined ? sel.opacity : 1.0;

        const bounds = this.computeWorldBounds(sel);
        const worldX = Math.floor(bounds.minX) - 2;
        const worldY = Math.floor(bounds.minY) - 2;
        const worldW = Math.max(1, Math.ceil(bounds.maxX) + 2 - worldX);
        const worldH = Math.max(1, Math.ceil(bounds.maxY) + 2 - worldY);

        const startCX = engine.isStatic ? 0 : Math.floor(worldX / engine.chunkSize);
        const startCY = engine.isStatic ? 0 : Math.floor(worldY / engine.chunkSize);
        const endCX = engine.isStatic ? 0 : Math.floor((worldX + worldW - 1) / engine.chunkSize);
        const endCY = engine.isStatic ? 0 : Math.floor((worldY + worldH - 1) / engine.chunkSize);

        const maxDim = Math.min(4096, this.maxTexSize || 4096);
        const scale = engine.isStatic ? (engine.dpiScale || 1) : 1;
        const targets = [];

        for (let cx = startCX; cx <= endCX; cx++) {
            for (let cy = startCY; cy <= endCY; cy++) {
                const chunk = engine._getChunk(cx, cy);
                if (!chunk || !chunk.canvases || !chunk.canvases[layer]) continue;
                const srcCv = chunk.canvases[layer];
                if (srcCv.width <= 0 || srcCv.height <= 0 || srcCv.width > this.maxTexSize || srcCv.height > this.maxTexSize) {
                    return false;
                }
                const lx = engine.isStatic ? -engine.staticWidth * 0.5 : cx * engine.chunkSize;
                const ly = engine.isStatic ? -engine.staticHeight * 0.5 : cy * engine.chunkSize;
                const ox = Math.max(worldX, lx);
                const oy = Math.max(worldY, ly);
                const ox2 = Math.min(worldX + worldW, lx + chunk.width);
                const oy2 = Math.min(worldY + worldH, ly + chunk.height);
                const ow = ox2 - ox;
                const oh = oy2 - oy;
                if (ow <= 0 || oh <= 0) continue;

                const pxMinX = Math.max(0, Math.floor((ox - lx) * scale));
                const pxMinY = Math.max(0, Math.floor((oy - ly) * scale));
                const pxMaxX = Math.min(srcCv.width, Math.ceil((ox2 - lx) * scale));
                const pxMaxY = Math.min(srcCv.height, Math.ceil((oy2 - ly) * scale));
                const pxW = pxMaxX - pxMinX;
                const pxH = pxMaxY - pxMinY;
                if (pxW <= 0 || pxH <= 0) continue;

                targets.push({
                    cx,
                    cy,
                    id: `${cx},${cy}`,
                    chunk,
                    srcCv,
                    lx,
                    ly,
                    ox,
                    oy,
                    ow,
                    oh,
                    dirtyRectPx: { x: pxMinX, y: pxMinY, w: pxW, h: pxH }
                });
            }
        }

        if (targets.length === 0) return true;

        if (!this.chunkFbo) {
            this.chunkFbo = gl.createFramebuffer();
            if (!this.chunkFbo) return false;
        }

        const singleSharedBake = !engine.isStatic && worldW <= maxDim && worldH <= maxDim;

        const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
        const prevVp = gl.getParameter(gl.VIEWPORT);
        const prevBlend = gl.isEnabled(gl.BLEND);
        const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
        const prevDepth = gl.isEnabled(gl.DEPTH_TEST);

        const renderMeshToBake = (pixW, pixH, rectX, rectY, rectW, rectH) => {
            this._ensureDepthTarget('bake', pixW, pixH);
            gl.bindFramebuffer(gl.FRAMEBUFFER, this.bakeFbo);
            gl.viewport(0, 0, pixW, pixH);
            gl.disable(gl.SCISSOR_TEST);
            gl.disable(gl.BLEND);
            gl.enable(gl.DEPTH_TEST);
            gl.depthMask(true);
            gl.depthFunc(gl.LEQUAL);
            gl.clearDepth(1.0);
            gl.clearColor(0, 0, 0, 0);
            gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

            gl.useProgram(this.program);
            gl.bindVertexArray(this.gridVao);
            gl.uniform2f(this.locs.u_viewport, pixW, pixH);
            gl.uniform2f(this.locs.u_viewCenter, pixW * 0.5, pixH * 0.5);
            gl.uniform2f(this.locs.u_pan, 0, 0);
            gl.uniform1f(this.locs.u_zoom, 1.0);
            gl.uniform1f(this.locs.u_cosR, 1.0);
            gl.uniform1f(this.locs.u_sinR, 0.0);
            gl.uniform1f(this.locs.u_isMirrored, 0.0);

            this._bindTransformOpUniforms(sel);

            gl.uniform1i(this.locs.u_bakeMode, 1);
            gl.uniform4f(this.locs.u_bakeRect, rectX, rectY, rectW, rectH);
            gl.uniform1i(this.locs.u_tex, 0);
            gl.uniform2f(this.locs.u_texRes, this.cachedTexW || srcCanvas.width, this.cachedTexH || srcCanvas.height);
            gl.uniform1f(this.locs.u_opacity, opacity);
            gl.uniform1i(this.locs.u_clipToBoard, 0);
            gl.uniform2f(this.locs.u_boardHalfSize, engine.staticWidth * 0.5, engine.staticHeight * 0.5);
            gl.uniform1i(this.locs.u_unpremulOutput, 0);

            const pixelExactBake = this._isPixelExactSel(sel) && (!engine.isStatic || Math.abs((engine.dpiScale || 1) - 1) < 1e-4);
            this._bindSrcTexWithFilter(pixelExactBake, false);
            gl.drawArrays(gl.TRIANGLES, 0, this.gridVertCount);

            if (clipPath && this.clipMaskProgram) {
                const clipScale = (rectW > 0) ? (pixW / rectW) : 1;
                const maskCv = buildBinaryMaskCanvasForPath(clipPath, rectX, rectY, rectW, rectH, clipScale);
                const maskTex = gl.createTexture();
                if (maskTex) {
                    gl.activeTexture(gl.TEXTURE0);
                    gl.bindTexture(gl.TEXTURE_2D, maskTex);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
                    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
                    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, maskCv);
                    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);

                    gl.disable(gl.DEPTH_TEST);
                    gl.enable(gl.BLEND);
                    gl.blendEquation(gl.FUNC_ADD);
                    gl.blendFunc(gl.ZERO, gl.SRC_ALPHA);
                    gl.useProgram(this.clipMaskProgram);
                    gl.bindVertexArray(this.gpu.vao);
                    gl.uniform4f(this.clipMaskLocs.u_srcRect, rectX, rectY, rectW, rectH);
                    gl.uniform4f(this.clipMaskLocs.u_dstRect, rectX, rectY, rectW, rectH);
                    gl.uniform4f(this.clipMaskLocs.u_uvSubRect, 0, 0, 1, 1);
                    gl.uniform1i(this.clipMaskLocs.u_tex, 0);
                    gl.drawArrays(gl.TRIANGLES, 0, 6);

                    gl.bindTexture(gl.TEXTURE_2D, null);
                    gl.deleteTexture(maskTex);
                    gl.disable(gl.BLEND);
                }
                maskCv.width = 1;
                maskCv.height = 1;
            }
        };

        if (singleSharedBake) {
            renderMeshToBake(worldW, worldH, worldX, worldY, worldW, worldH);
        }

        for (let i = 0; i < targets.length; i++) {
            const t = targets[i];
            const { cx, cy, id, chunk, srcCv, lx, ly, ox, oy, ow, oh, dirtyRectPx } = t;

            engine.flushPendingGpuCommitsForChunk?.(cx, cy, layer);

            if (applyHistory && !applyHistory.has(id)) {
                applyHistory.set(id, captureLayerSnapshot(engine, chunk, layer));
            }

            if (!chunk.gpuTextures) {
                chunk.gpuTextures = new Array(LAYERS_COUNT).fill(null);
            }
            if (!chunk.gpuDirty) {
                chunk.gpuDirty = new Array(LAYERS_COUNT).fill(true);
            }

            let tex = chunk.gpuTextures[layer];
            const isEmpty = !!(chunk.isEmpty && chunk.isEmpty[layer]);
            if (!tex) {
                if (isEmpty) {
                    tex = gl.createTexture();
                    gl.bindTexture(gl.TEXTURE_2D, tex);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, srcCv.width, srcCv.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
                    tex._texW = srcCv.width;
                    tex._texH = srcCv.height;
                    chunk.gpuTextures[layer] = tex;
                    gl.bindFramebuffer(gl.FRAMEBUFFER, this.chunkFbo);
                    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
                    gl.disable(gl.SCISSOR_TEST);
                    gl.clearColor(0, 0, 0, 0);
                    gl.clear(gl.COLOR_BUFFER_BIT);
                } else {
                    tex = this.gpu._createOrUpdateTexture(null, srcCv, true);
                    chunk.gpuTextures[layer] = tex;
                }
            } else if (chunk.gpuDirty[layer]) {
                if (isEmpty) {
                    gl.bindFramebuffer(gl.FRAMEBUFFER, this.chunkFbo);
                    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
                    gl.disable(gl.SCISSOR_TEST);
                    gl.clearColor(0, 0, 0, 0);
                    gl.clear(gl.COLOR_BUFFER_BIT);
                } else {
                    tex = this.gpu._createOrUpdateTexture(tex, srcCv, true);
                    chunk.gpuTextures[layer] = tex;
                }
            }

            if (!singleSharedBake) {
                renderMeshToBake(srcCv.width, srcCv.height, lx, ly, chunk.width, chunk.height);
            }

            gl.bindFramebuffer(gl.FRAMEBUFFER, this.chunkFbo);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
            gl.viewport(0, 0, srcCv.width, srcCv.height);
            gl.enable(gl.SCISSOR_TEST);
            gl.scissor(dirtyRectPx.x, dirtyRectPx.y, dirtyRectPx.w, dirtyRectPx.h);
            gl.disable(gl.DEPTH_TEST);
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

            gl.useProgram(this.rectBlitProgram);
            gl.bindVertexArray(this.gpu.vao);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, this.bakeTex);
            const useNearestBlit = singleSharedBake && this._isPixelExactSel(sel);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, useNearestBlit ? gl.NEAREST : gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, useNearestBlit ? gl.NEAREST : gl.LINEAR);
            gl.uniform1i(this.rectBlitLocs.u_tex, 0);
            gl.uniform1f(this.rectBlitLocs.u_opacity, 1.0);
            gl.uniform1i(this.rectBlitLocs.u_bw, 0);

            if (singleSharedBake) {
                gl.uniform4f(this.rectBlitLocs.u_srcRect, ox, oy, ow, oh);
                gl.uniform4f(this.rectBlitLocs.u_dstRect, lx, ly, chunk.width, chunk.height);
                gl.uniform4f(
                    this.rectBlitLocs.u_uvSubRect,
                    (ox - worldX) / worldW,
                    (oy - worldY) / worldH,
                    ow / worldW,
                    oh / worldH
                );
            } else {
                gl.uniform4f(this.rectBlitLocs.u_srcRect, ox, oy, ow, oh);
                gl.uniform4f(this.rectBlitLocs.u_dstRect, lx, ly, chunk.width, chunk.height);
                gl.uniform4f(
                    this.rectBlitLocs.u_uvSubRect,
                    (ox - lx) / chunk.width,
                    (oy - ly) / chunk.height,
                    ow / chunk.width,
                    oh / chunk.height
                );
            }

            gl.drawArrays(gl.TRIANGLES, 0, 6);

            chunk.gpuDirty[layer] = false;
            if (chunk.gpuDirtyRects) chunk.gpuDirtyRects[layer] = null;
            engine._markDirty(id, layer, false, false, false, true, dirtyRectPx);
            queue.enqueueChunkTexSync(engine, chunk, id, layer, dirtyRectPx, { owner: this });
        }

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.chunkFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
        gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
        if (prevVp) gl.viewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
        if (prevDepth) gl.enable(gl.DEPTH_TEST);
        else gl.disable(gl.DEPTH_TEST);
        if (prevBlend) gl.enable(gl.BLEND);
        else gl.disable(gl.BLEND);
        if (prevScissor) gl.enable(gl.SCISSOR_TEST);
        else gl.disable(gl.SCISSOR_TEST);
        gl.useProgram(this.gpu.quadProgram);
        gl.bindVertexArray(this.gpu.vao);
        this.gpu.requestRender();
        return true;
    }

    onContextLost() {
        this.gpu?.commitQueue?.discardByOwner?.(this);
        this.program = null;
        this.locs = null;
        this.blitProgram = null;
        this.blitLocs = null;
        this.rectBlitProgram = null;
        this.rectBlitLocs = null;
        this.clipMaskProgram = null;
        this.clipMaskLocs = null;
        this.chunkFbo = null;
        this.gridVao = null;
        this.gridVbo = null;
        this.srcTex = null;
        this.cachedCanvasRef = null;
        this.cachedTexVer = -1;
        this.bakeFbo = null;
        this.bakeTex = null;
        this.bakeDepthRb = null;
        this.bakeTexW = 0;
        this.bakeTexH = 0;
        this.previewFbo = null;
        this.previewTex = null;
        this.previewDepthRb = null;
        this.previewTexW = 0;
        this.previewTexH = 0;
        this._worldReadBuf = null;
    }

    dispose() {
        this.gpu?.commitQueue?.discardByOwner?.(this);
        const gl = this.gpu && this.gpu.gl;
        if (gl && !gl.isContextLost()) {
            if (this.program) gl.deleteProgram(this.program);
            if (this.blitProgram) gl.deleteProgram(this.blitProgram);
            if (this.rectBlitProgram) gl.deleteProgram(this.rectBlitProgram);
            if (this.clipMaskProgram) gl.deleteProgram(this.clipMaskProgram);
            if (this.chunkFbo) gl.deleteFramebuffer(this.chunkFbo);
            if (this.gridVao) gl.deleteVertexArray(this.gridVao);
            if (this.gridVbo) gl.deleteBuffer(this.gridVbo);
            if (this.srcTex) gl.deleteTexture(this.srcTex);
            if (this.bakeTex) gl.deleteTexture(this.bakeTex);
            if (this.bakeDepthRb) gl.deleteRenderbuffer(this.bakeDepthRb);
            if (this.bakeFbo) gl.deleteFramebuffer(this.bakeFbo);
            if (this.previewTex) gl.deleteTexture(this.previewTex);
            if (this.previewDepthRb) gl.deleteRenderbuffer(this.previewDepthRb);
            if (this.previewFbo) gl.deleteFramebuffer(this.previewFbo);
        }
        this.onContextLost();
    }
}
