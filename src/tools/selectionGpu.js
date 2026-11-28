import { hasSelectionPerspective, computeUnitToNormQuadHomography, evalNormQuadPoint } from './selection.js';

const MAX_GPU_PINS = 64;
const DEFAULT_GRID_SIZE = 28;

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

uniform vec2 u_selOrigin;     // [sel.x, sel.y]
uniform vec2 u_origSize;      // [origW, origH]
uniform vec2 u_srcTexSize;    // [texW, texH]
uniform float u_deformMargin; // 0 for GPU unpadded, >0 if padded CPU source
uniform vec2 u_scale;         // [scaleX * mirrorX, scaleY * mirrorY]
uniform vec2 u_skew;          // [skewX, skewY]
uniform float u_cosSel;
uniform float u_sinSel;
uniform int u_hasPersp;
uniform mat3 u_homog;

uniform int u_pinCount;
uniform vec2 u_pinOrig[${MAX_GPU_PINS}];
uniform vec2 u_pinDisp[${MAX_GPU_PINS}];

// Bake mode: 0 = render directly to screen viewport; 1 = bake into world FBO [u_bakeRect]
uniform int u_bakeMode;
uniform vec4 u_bakeRect; // [worldX, worldY, worldW, worldH]

out vec2 v_uv;
out vec2 v_worldPos;

void main() {
    float texW = max(1.0, u_srcTexSize.x);
    float texH = max(1.0, u_srcTexSize.y);
    float origW = max(1.0, u_origSize.x);
    float origH = max(1.0, u_origSize.y);

    // Local position inside padded/unpadded selection source
    vec2 ox = a_unitUv * vec2(texW, texH);
    vec2 wx = ox;

    if (u_pinCount > 0) {
        float sumW = 0.0;
        vec2 disp = vec2(0.0);
        bool exact = false;
        for (int i = 0; i < ${MAX_GPU_PINS}; i++) {
            if (i >= u_pinCount) break;
            vec2 d = ox - u_pinOrig[i];
            float distSq = dot(d, d);
            if (distSq < 0.0001) {
                disp = u_pinDisp[i];
                exact = true;
                break;
            }
            float w = 1.0 / distSq;
            sumW += w;
            disp += w * u_pinDisp[i];
        }
        if (exact) {
            wx += disp;
        } else if (sumW > 0.0) {
            wx += disp / sumW;
        }
    }

    // Center-relative coordinates before skew/rot
    vec2 c;
    float perspW = 1.0;
    if (u_hasPersp == 1) {
        vec2 uvBox = (wx - vec2(u_deformMargin)) / vec2(origW, origH);
        vec3 h = u_homog * vec3(uvBox, 1.0);
        perspW = max(0.001, h.z);
        vec2 normPt = h.xy / perspW;
        c = normPt * (vec2(origW, origH) * 0.5) * u_scale;
    } else {
        vec2 centerOff = vec2(u_deformMargin) + vec2(origW, origH) * 0.5;
        c = (wx - centerOff) * u_scale;
    }

    // Skew
    vec2 skewed = vec2(c.x + u_skew.x * c.y, c.y + u_skew.y * c.x);

    // Rotation around pivot
    vec2 rotated = vec2(
        skewed.x * u_cosSel - skewed.y * u_sinSel,
        skewed.x * u_sinSel + skewed.y * u_cosSel
    );

    vec2 pivotWorld = u_selOrigin + vec2(origW, origH) * 0.5;
    vec2 worldPos = pivotWorld + rotated;

    v_uv = a_unitUv;
    v_worldPos = worldPos;

    if (u_bakeMode == 1) {
        vec2 bUv = (worldPos - u_bakeRect.xy) / max(u_bakeRect.zw, vec2(1.0));
        vec2 clipPos = vec2(bUv.x * 2.0 - 1.0, bUv.y * 2.0 - 1.0);
        gl_Position = vec4(clipPos * perspW, 0.0, perspW);
    } else {
        float mx = u_isMirrored > 0.5 ? -worldPos.x : worldPos.x;
        float my = worldPos.y;
        float rx = mx * u_cosR - my * u_sinR;
        float ry = mx * u_sinR + my * u_cosR;
        vec2 screenPos = u_viewCenter + u_pan + vec2(rx, ry) * u_zoom;
        vec2 clipPos = vec2(
            (screenPos.x / u_viewport.x) * 2.0 - 1.0,
            1.0 - (screenPos.y / u_viewport.y) * 2.0
        );
        gl_Position = vec4(clipPos * perspW, 0.0, perspW);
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
    vec4 texCol = texture(u_tex, clamp(v_uv, cMin, 1.0 - cMin)) * u_opacity;
    if (u_unpremulOutput == 1) {
        if (texCol.a <= 0.001) {
            discard;
        }
        outColor = vec4(clamp(texCol.rgb / texCol.a, 0.0, 1.0), clamp(texCol.a, 0.0, 1.0));
    } else {
        if (texCol.a <= 0.0005) {
            discard;
        }
        outColor = texCol;
    }
}
`;

function _idwDisp(ox, oy, pins) {
    if (!pins || pins.length === 0) return { x: ox, y: oy };
    let sumW = 0;
    let dxSum = 0;
    let dySum = 0;
    for (let i = 0; i < pins.length; i++) {
        const p = pins[i];
        const dx = ox - p.ox;
        const dy = oy - p.oy;
        const distSq = dx * dx + dy * dy;
        if (distSq < 0.0001) {
            return { x: ox + (p.x - p.ox), y: oy + (p.y - p.oy) };
        }
        const w = 1.0 / distSq;
        sumW += w;
        dxSum += w * (p.x - p.ox);
        dySum += w * (p.y - p.oy);
    }
    if (sumW > 0) {
        return { x: ox + dxSum / sumW, y: oy + dySum / sumW };
    }
    return { x: ox, y: oy };
}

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
        this.bakeTexW = 0;
        this.bakeTexH = 0;
        this.maxTexSize = 4096;
    }

    _ensureInit() {
        const gl = this.gpu && this.gpu.gl;
        if (!gl || gl.isContextLost()) return false;
        if (this.program && this.gridVao) return true;

        this.maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
        this.program = this.gpu._createProgram(SEL_MESH_VS, SEL_MESH_FS);
        if (!this.program) return false;

        this.locs = {
            u_viewport: gl.getUniformLocation(this.program, 'u_viewport'),
            u_viewCenter: gl.getUniformLocation(this.program, 'u_viewCenter'),
            u_pan: gl.getUniformLocation(this.program, 'u_pan'),
            u_zoom: gl.getUniformLocation(this.program, 'u_zoom'),
            u_cosR: gl.getUniformLocation(this.program, 'u_cosR'),
            u_sinR: gl.getUniformLocation(this.program, 'u_sinR'),
            u_isMirrored: gl.getUniformLocation(this.program, 'u_isMirrored'),
            u_selOrigin: gl.getUniformLocation(this.program, 'u_selOrigin'),
            u_origSize: gl.getUniformLocation(this.program, 'u_origSize'),
            u_srcTexSize: gl.getUniformLocation(this.program, 'u_srcTexSize'),
            u_deformMargin: gl.getUniformLocation(this.program, 'u_deformMargin'),
            u_scale: gl.getUniformLocation(this.program, 'u_scale'),
            u_skew: gl.getUniformLocation(this.program, 'u_skew'),
            u_cosSel: gl.getUniformLocation(this.program, 'u_cosSel'),
            u_sinSel: gl.getUniformLocation(this.program, 'u_sinSel'),
            u_hasPersp: gl.getUniformLocation(this.program, 'u_hasPersp'),
            u_homog: gl.getUniformLocation(this.program, 'u_homog'),
            u_pinCount: gl.getUniformLocation(this.program, 'u_pinCount'),
            u_pinOrig: gl.getUniformLocation(this.program, 'u_pinOrig'),
            u_pinDisp: gl.getUniformLocation(this.program, 'u_pinDisp'),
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
        this.cachedCanvasRef = srcCanvas;
        this.cachedTexVer = ver;
        this.cachedTexW = uploadSource.width;
        this.cachedTexH = uploadSource.height;
        return true;
    }

    _bindPinUniforms(sel) {
        const gl = this.gpu.gl;
        const pins = Array.isArray(sel.pins) ? sel.pins : null;
        const count = pins ? Math.min(MAX_GPU_PINS, pins.length) : 0;
        gl.uniform1i(this.locs.u_pinCount, count);
        if (count > 0) {
            const origArr = new Float32Array(count * 2);
            const dispArr = new Float32Array(count * 2);
            for (let i = 0; i < count; i++) {
                origArr[i * 2] = pins[i].ox;
                origArr[i * 2 + 1] = pins[i].oy;
                dispArr[i * 2] = pins[i].x - pins[i].ox;
                dispArr[i * 2 + 1] = pins[i].y - pins[i].oy;
            }
            gl.uniform2fv(this.locs.u_pinOrig, origArr);
            gl.uniform2fv(this.locs.u_pinDisp, dispArr);
        }
    }

    renderFloatingSelection(engine, viewParams) {
        const sel = engine && engine.floatingSelection;
        if (!sel || !(sel.originalCanvas || sel.canvas)) return;
        if (!this._ensureInit() || !this._ensureSourceTexture(sel)) return;

        const gl = this.gpu.gl;
        const srcCanvas = sel.originalCanvas || sel.canvas;
        const origW = sel.width || srcCanvas.width;
        const origH = sel.height || srcCanvas.height;
        const margin = sel.deformMargin || 0;
        const scX = (sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1.0)) * (sel.mirrorX ? -1.0 : 1.0);
        const scY = (sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1.0)) * (sel.mirrorY ? -1.0 : 1.0);
        const skewX = sel.skewX || 0;
        const skewY = sel.skewY || 0;
        const rot = sel.rotation || 0;
        const opacity = sel.opacity !== undefined ? sel.opacity : 1.0;

        gl.useProgram(this.program);
        gl.bindVertexArray(this.gridVao);

        gl.uniform2f(this.locs.u_viewport, viewParams.viewW, viewParams.viewH);
        gl.uniform2f(this.locs.u_viewCenter, viewParams.cx, viewParams.cy);
        gl.uniform2f(this.locs.u_pan, viewParams.px, viewParams.py);
        gl.uniform1f(this.locs.u_zoom, viewParams.zoom);
        gl.uniform1f(this.locs.u_cosR, viewParams.cosR);
        gl.uniform1f(this.locs.u_sinR, viewParams.sinR);
        gl.uniform1f(this.locs.u_isMirrored, viewParams.isMirrored);

        gl.uniform2f(this.locs.u_selOrigin, sel.x, sel.y);
        gl.uniform2f(this.locs.u_origSize, origW, origH);
        gl.uniform2f(this.locs.u_srcTexSize, srcCanvas.width, srcCanvas.height);
        gl.uniform1f(this.locs.u_deformMargin, margin);
        gl.uniform2f(this.locs.u_scale, scX, scY);
        gl.uniform2f(this.locs.u_skew, skewX, skewY);
        gl.uniform1f(this.locs.u_cosSel, Math.cos(rot));
        gl.uniform1f(this.locs.u_sinSel, Math.sin(rot));

        const hasPersp = hasSelectionPerspective(sel);
        gl.uniform1i(this.locs.u_hasPersp, hasPersp ? 1 : 0);
        const homog = hasPersp
            ? computeUnitToNormQuadHomography(sel)
            : new Float32Array([2, 0, 0, 0, 2, 0, -1, -1, 1]);
        gl.uniformMatrix3fv(this.locs.u_homog, false, homog);

        this._bindPinUniforms(sel);

        gl.uniform1i(this.locs.u_bakeMode, 0);
        gl.uniform4f(this.locs.u_bakeRect, 0, 0, 1, 1);
        gl.uniform1i(this.locs.u_tex, 0);
        gl.uniform2f(this.locs.u_texRes, this.cachedTexW || srcCanvas.width, this.cachedTexH || srcCanvas.height);
        gl.uniform1f(this.locs.u_opacity, opacity);
        gl.uniform1i(this.locs.u_clipToBoard, engine.isStatic ? 1 : 0);
        gl.uniform2f(this.locs.u_boardHalfSize, engine.staticWidth * 0.5, engine.staticHeight * 0.5);
        gl.uniform1i(this.locs.u_unpremulOutput, 0);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.srcTex);

        // Draw subdivided mesh cleanly; draw 1 quad if no pins/skew for zero extra cost
        const hasWarp = !!(sel.pins && sel.pins.length > 0);
        if (hasWarp) {
            gl.drawArrays(gl.TRIANGLES, 0, this.gridVertCount);
        } else {
            // Simple quad using default VAO isn't matched to unit grid, but 28x28 GPU triangles is ~1.5k tris (<0.02ms)
            gl.drawArrays(gl.TRIANGLES, 0, this.gridVertCount);
        }

        // Restore quadProgram and shared unit quad VAO for subsequent layers
        gl.useProgram(this.gpu.quadProgram);
        gl.bindVertexArray(this.gpu.vao);
    }

    computeWorldBounds(sel) {
        const srcCanvas = sel.originalCanvas || sel.canvas;
        const origW = sel.width || (srcCanvas ? srcCanvas.width : 1);
        const origH = sel.height || (srcCanvas ? srcCanvas.height : 1);
        const texW = srcCanvas ? srcCanvas.width : origW;
        const texH = srcCanvas ? srcCanvas.height : origH;
        const margin = sel.deformMargin || 0;
        const scX = (sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1.0)) * (sel.mirrorX ? -1.0 : 1.0);
        const scY = (sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1.0)) * (sel.mirrorY ? -1.0 : 1.0);
        const skewX = sel.skewX || 0;
        const skewY = sel.skewY || 0;
        const rot = sel.rotation || 0;
        const cosS = Math.cos(rot);
        const sinS = Math.sin(rot);
        const pivotX = sel.x + origW * 0.5;
        const pivotY = sel.y + origH * 0.5;
        const centerOffX = margin + origW * 0.5;
        const centerOffY = margin + origH * 0.5;

        const pins = sel.pins && sel.pins.length > 0 ? sel.pins : null;
        const hasPersp = hasSelectionPerspective(sel);
        const homog = hasPersp ? computeUnitToNormQuadHomography(sel) : null;
        const sampleSteps = (pins || hasPersp) ? DEFAULT_GRID_SIZE : 2;
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;

        for (let i = 0; i <= sampleSteps; i++) {
            const ox = (i / sampleSteps) * texW;
            for (let j = 0; j <= sampleSteps; j++) {
                const oy = (j / sampleSteps) * texH;
                const wpt = pins ? _idwDisp(ox, oy, pins) : { x: ox, y: oy };
                let cx, cy;
                if (hasPersp) {
                    const u = (wpt.x - margin) / origW;
                    const v = (wpt.y - margin) / origH;
                    const np = evalNormQuadPoint(homog, u, v);
                    cx = np.x * (origW * 0.5) * scX;
                    cy = np.y * (origH * 0.5) * scY;
                } else {
                    cx = (wpt.x - centerOffX) * scX;
                    cy = (wpt.y - centerOffY) * scY;
                }
                const kx = cx + skewX * cy;
                const ky = cy + skewY * cx;
                const wx = pivotX + (kx * cosS - ky * sinS);
                const wy = pivotY + (kx * sinS + ky * cosS);
                if (wx < minX) minX = wx;
                if (wy < minY) minY = wy;
                if (wx > maxX) maxX = wx;
                if (wy > maxY) maxY = wy;
            }
        }
        return { minX, minY, maxX, maxY };
    }

    bakeSelectionWorldCanvas(engine, sel) {
        if (!sel || !(sel.originalCanvas || sel.canvas)) return null;
        if (!this._ensureInit() || !this._ensureSourceTexture(sel)) return null;

        const gl = this.gpu.gl;
        const srcCanvas = sel.originalCanvas || sel.canvas;
        const origW = sel.width || srcCanvas.width;
        const origH = sel.height || srcCanvas.height;
        const margin = sel.deformMargin || 0;
        const scX = (sel.scaleX !== undefined ? sel.scaleX : (sel.scale || 1.0)) * (sel.mirrorX ? -1.0 : 1.0);
        const scY = (sel.scaleY !== undefined ? sel.scaleY : (sel.scale || 1.0)) * (sel.mirrorY ? -1.0 : 1.0);
        const skewX = sel.skewX || 0;
        const skewY = sel.skewY || 0;
        const rot = sel.rotation || 0;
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

        if (!this.bakeFbo) this.bakeFbo = gl.createFramebuffer();
        if (!this.bakeTex || this.bakeTexW !== pixW || this.bakeTexH !== pixH) {
            if (this.bakeTex) gl.deleteTexture(this.bakeTex);
            this.bakeTex = gl.createTexture();
            this.bakeTexW = pixW;
            this.bakeTexH = pixH;
            gl.bindTexture(gl.TEXTURE_2D, this.bakeTex);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, pixW, pixH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        }

        const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
        const prevVp = gl.getParameter(gl.VIEWPORT);
        const prevBlend = gl.isEnabled(gl.BLEND);
        const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bakeFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.bakeTex, 0);
        gl.viewport(0, 0, pixW, pixH);
        gl.disable(gl.SCISSOR_TEST);
        gl.disable(gl.BLEND);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);

        gl.useProgram(this.program);
        gl.bindVertexArray(this.gridVao);
        gl.uniform2f(this.locs.u_viewport, pixW, pixH);
        gl.uniform2f(this.locs.u_viewCenter, pixW * 0.5, pixH * 0.5);
        gl.uniform2f(this.locs.u_pan, 0, 0);
        gl.uniform1f(this.locs.u_zoom, 1.0);
        gl.uniform1f(this.locs.u_cosR, 1.0);
        gl.uniform1f(this.locs.u_sinR, 0.0);
        gl.uniform1f(this.locs.u_isMirrored, 0.0);

        gl.uniform2f(this.locs.u_selOrigin, sel.x, sel.y);
        gl.uniform2f(this.locs.u_origSize, origW, origH);
        gl.uniform2f(this.locs.u_srcTexSize, srcCanvas.width, srcCanvas.height);
        gl.uniform1f(this.locs.u_deformMargin, margin);
        gl.uniform2f(this.locs.u_scale, scX, scY);
        gl.uniform2f(this.locs.u_skew, skewX, skewY);
        gl.uniform1f(this.locs.u_cosSel, Math.cos(rot));
        gl.uniform1f(this.locs.u_sinSel, Math.sin(rot));
        const hasPersp = hasSelectionPerspective(sel);
        gl.uniform1i(this.locs.u_hasPersp, hasPersp ? 1 : 0);
        const homog = hasPersp
            ? computeUnitToNormQuadHomography(sel)
            : new Float32Array([2, 0, 0, 0, 2, 0, -1, -1, 1]);
        gl.uniformMatrix3fv(this.locs.u_homog, false, homog);
        this._bindPinUniforms(sel);

        gl.uniform1i(this.locs.u_bakeMode, 1);
        gl.uniform4f(this.locs.u_bakeRect, worldX, worldY, worldW, worldH);
        gl.uniform1i(this.locs.u_tex, 0);
        gl.uniform2f(this.locs.u_texRes, this.cachedTexW || srcCanvas.width, this.cachedTexH || srcCanvas.height);
        gl.uniform1f(this.locs.u_opacity, opacity);
        gl.uniform1i(this.locs.u_clipToBoard, 0);
        gl.uniform2f(this.locs.u_boardHalfSize, engine.staticWidth * 0.5, engine.staticHeight * 0.5);
        gl.uniform1i(this.locs.u_unpremulOutput, 1);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
        gl.drawArrays(gl.TRIANGLES, 0, this.gridVertCount);

        const pixels = new Uint8ClampedArray(pixW * pixH * 4);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        gl.readPixels(0, 0, pixW, pixH, gl.RGBA, gl.UNSIGNED_BYTE, pixels);

        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
        gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
        if (prevVp) gl.viewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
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

    onContextLost() {
        this.program = null;
        this.locs = null;
        this.gridVao = null;
        this.gridVbo = null;
        this.srcTex = null;
        this.cachedCanvasRef = null;
        this.cachedTexVer = -1;
        this.bakeFbo = null;
        this.bakeTex = null;
        this.bakeTexW = 0;
        this.bakeTexH = 0;
    }

    dispose() {
        const gl = this.gpu && this.gpu.gl;
        if (gl && !gl.isContextLost()) {
            if (this.program) gl.deleteProgram(this.program);
            if (this.gridVao) gl.deleteVertexArray(this.gridVao);
            if (this.gridVbo) gl.deleteBuffer(this.gridVbo);
            if (this.srcTex) gl.deleteTexture(this.srcTex);
            if (this.bakeTex) gl.deleteTexture(this.bakeTex);
            if (this.bakeFbo) gl.deleteFramebuffer(this.bakeFbo);
        }
        this.onContextLost();
    }
}
