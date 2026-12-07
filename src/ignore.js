export function setupIgnoreSystem(engine) {
    const getTargetEl = (target) => {
        if (!target) return null;
        return target instanceof Element ? target : target.parentElement;
    };

    const isTextInputEl = (el) => {
        if (!el || !(el instanceof Element)) return false;
        if (el.isContentEditable) return true;
        const tag = el.tagName;
        if (tag === 'TEXTAREA') return true;
        if (tag === 'INPUT') {
            const type = (el.type || 'text').toLowerCase();
            return !['range', 'checkbox', 'radio', 'button', 'submit', 'reset', 'color', 'file', 'image'].includes(type);
        }
        return false;
    };

    const isInteractiveFormEl = (el) => {
        if (!el || !(el instanceof Element)) return false;
        const tag = el.tagName;
        if (tag === 'SELECT' || tag === 'OPTION' || tag === 'TEXTAREA') return true;
        if (tag === 'INPUT') {
            const type = (el.type || 'text').toLowerCase();
            return !['button', 'submit', 'reset', 'image'].includes(type);
        }
        return !!el.isContentEditable;
    };

    const isEditingText = () => {
        const active = document.activeElement;
        if (!isTextInputEl(active)) return false;
        if (active.closest('.hidden') || (active.offsetParent === null && getComputedStyle(active).position !== 'fixed')) {
            return false;
        }
        return true;
    };

    const clearRogueSelection = () => {
        const sel = window.getSelection?.();
        if (!sel || sel.rangeCount === 0) return;
        const active = document.activeElement;
        if (!isTextInputEl(active)) {
            sel.removeAllRanges();
            return;
        }
        if (sel.isCollapsed) return;
        if (active.isContentEditable) {
            if (!active.contains(sel.anchorNode) || !active.contains(sel.focusNode)) {
                sel.removeAllRanges();
            }
            return;
        }
        const insideParentOnly = (
            sel.anchorNode === active.parentNode &&
            sel.focusNode === active.parentNode &&
            Math.abs(sel.focusOffset - sel.anchorOffset) <= 1
        );
        const insideActive = active.contains(sel.anchorNode) && active.contains(sel.focusNode);
        if (!insideActive && !insideParentOnly) {
            sel.removeAllRanges();
        }
    };

    // 1. Keydown default action blocks
    window.addEventListener('keydown', (e) => {
        const key = e.key;
        const lowKey = key.toLowerCase();
        const code = e.code || '';
        
        // Block Alt on its own to prevent Windows/Linux/Firefox menu bar focus activation
        if (key === 'Alt') {
            e.preventDefault();
            return;
        }

        // Check if user is typing in standard text inputs
        if (isEditingText()) {
            return;
        }

        // Block bare Shift to avoid browser sticky/caret/focus/highlighter triggers
        if (key === 'Shift') {
            e.preventDefault();
            return;
        }

        // Tab & Shift+Tab focus shifting - highly annoying in drawing/canvas apps
        if (key === 'Tab') {
            e.preventDefault();
            return;
        }

        // F1 (Help), F3 (Find), F10 (Bar focus)
        if (key === 'F1' || key === 'F3' || key === 'F10') {
            e.preventDefault();
            return;
        }

        // Ctrl / Meta Combinations
        if (e.ctrlKey || e.metaKey) {
            // Ctrl+1..5 (Fluid / Oil subtools — prevent browser tab switching)
            if (/^Digit[1-5]$/.test(code) || /^[1-5]$/.test(key)) {
                e.preventDefault();
                return;
            }
            // Ctrl+A / Ctrl+Shift+A (Select All / Tab search)
            if (lowKey === 'a' || code === 'KeyA') {
                e.preventDefault();
                clearRogueSelection();
                return;
            }
            // Ctrl+Q/W/E/R/S/D/F/G/T & Ctrl+Z/Y/X/P (block browser defaults; allow Ctrl+C/V for OS image clipboard)
            if (
                ['q', 'w', 'e', 'r', 's', 'd', 'f', 'g', 't', 'z', 'y', 'x', 'p'].includes(lowKey) ||
                /^Key[QWERSDFGTZYXP]$/.test(code)
            ) {
                e.preventDefault();
                return;
            }
            // Most Ctrl/Meta+Shift combos (Unicode highlight Ctrl+Shift+U, Web Select, panels, word selection)
            // Keep Ctrl+Shift+I / J / N and F11 / F12 available for DevTools & window controls
            if (e.shiftKey) {
                const isDevOrWindow = (
                    lowKey === 'i' || lowKey === 'j' || lowKey === 'n' ||
                    code === 'KeyI' || code === 'KeyJ' || code === 'KeyN' ||
                    key === 'F11' || key === 'F12' || code === 'F11' || code === 'F12'
                );
                if (!isDevOrWindow) {
                    e.preventDefault();
                    clearRogueSelection();
                    return;
                }
            }
        }

        // Shift + key combos without Ctrl/Meta/Alt (Quick Find word highlighter, Caret Browsing Shift+F7,
        // Find Prev Shift+F3, Shift+Arrows/Space/Letters/Punctuation)
        if (e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey) {
            if (key !== 'F11' && key !== 'F12' && code !== 'F11' && code !== 'F12') {
                e.preventDefault();
                clearRogueSelection();
                return;
            }
        }

        // Alt & Alt+Shift Combinations (e.g. Alt+F, Alt+E, Alt+Shift+...) to prevent menus & OS/browser hooks
        if (e.altKey && key !== 'Alt') {
            if (key !== 'F11' && key !== 'F12' && code !== 'F11' && code !== 'F12') {
                e.preventDefault();
                return;
            }
        }

        // Backspace going back in history (older or customized browsers)
        if (key === 'Backspace') {
            e.preventDefault();
            return;
        }
    }, { capture: true });

    // 2. Prevent accidental text selection & non-draggable element drag-selection
    document.addEventListener('selectstart', (e) => {
        const el = getTargetEl(e.target);
        if (!isTextInputEl(el)) {
            e.preventDefault();
            clearRogueSelection();
        }
    }, { capture: true });

    document.addEventListener('dragstart', (e) => {
        const el = getTargetEl(e.target);
        if (isTextInputEl(el)) return;
        if (el && el.closest('[draggable="true"]')) return;
        e.preventDefault();
    }, { capture: true });

    document.addEventListener('selectionchange', clearRogueSelection);

    // 3. Prevent Shift/Alt+Click & double-click word highlighting/selection and clear any non-input selection
    window.addEventListener('pointerdown', (e) => {
        const el = getTargetEl(e.target);
        if (!isTextInputEl(el)) {
            clearRogueSelection();
            if ((e.altKey || e.shiftKey) && !isInteractiveFormEl(el) && !(el && el.closest('[draggable="true"]'))) {
                e.preventDefault();
            }
        }
    }, { capture: true });

    window.addEventListener('mousedown', (e) => {
        const el = getTargetEl(e.target);
        if (!isTextInputEl(el)) {
            clearRogueSelection();
            if ((e.altKey || e.shiftKey || e.detail >= 2) && !isInteractiveFormEl(el) && !(el && el.closest('[draggable="true"]'))) {
                e.preventDefault();
            }
        }
    }, { capture: true });

    window.addEventListener('dblclick', (e) => {
        const el = getTargetEl(e.target);
        if (!isTextInputEl(el)) {
            clearRogueSelection();
            if ((e.altKey || e.shiftKey || !isInteractiveFormEl(el)) && !(el && el.closest('[draggable="true"]'))) {
                e.preventDefault();
            }
        }
    }, { capture: true });

    // 4. Block Context Menu globally in the drawing workspace and show selection options
    window.addEventListener('contextmenu', (e) => {
        if (isEditingText()) {
            return;
        }
        e.preventDefault();
        if (engine && engine._lassoJustCancelled) {
            return;
        }
        if (engine && (engine.floatingSelection || engine.activeSelectionPath)) {
            showSelectionContextMenu(e, engine);
        }
    }, { capture: true });

    // 4. Overlap/Drag and Drop files -> import dropped image files into IMG REF layer
    window.addEventListener('dragover', (e) => {
        e.preventDefault();
        if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')) {
            e.dataTransfer.dropEffect = 'copy';
        }
    }, { capture: true });
    
    window.addEventListener('drop', (e) => {
        e.preventDefault();
        if (!engine || !e.dataTransfer || !e.dataTransfer.files || e.dataTransfer.files.length === 0) {
            return;
        }
        const targetEl = getTargetEl(e.target);
        if (targetEl && targetEl.closest('input[type="file"]')) return;

        // If dropped directly into stencil panel import zone, let stencil manager handle it
        if (targetEl && targetEl.closest('#stencil-section')) {
            const stencilFiles = Array.from(e.dataTransfer.files).filter(
                (f) => (f.type && f.type.startsWith('image/')) || /\.(png|jpe?g|webp|gif|bmp|svg)$/i.test(f.name || '')
            );
            if (stencilFiles.length > 0 && engine.stencilManager?.importImageFiles) {
                engine.stencilManager.importImageFiles(stencilFiles);
                return;
            }
        }

        const imageFiles = Array.from(e.dataTransfer.files).filter(
            (f) => (f.type && f.type.startsWith('image/')) || /\.(png|jpe?g|webp|gif|bmp|svg)$/i.test(f.name || '')
        );
        if (imageFiles.length === 0) return;

        const worldPos = typeof engine._getMousePos === 'function'
            ? engine._getMousePos({ clientX: e.clientX, clientY: e.clientY })
            : { wx: (-engine.pan.x) / engine.zoom, wy: (-engine.pan.y) / engine.zoom };
        const baseWx = Number.isFinite(worldPos?.wx) ? worldPos.wx : 0;
        const baseWy = Number.isFinite(worldPos?.wy) ? worldPos.wy : 0;

        imageFiles.forEach((file, idx) => {
            const reader = new FileReader();
            reader.onload = (ev) => {
                const img = new Image();
                img.onload = () => {
                    if (engine.layerSettings && engine.layerSettings[0] && !engine.layerSettings[0].visible) {
                        engine.setLayerVisibility(0, true);
                        engine.app?._renderLayerStack?.();
                    }
                    engine.addReferenceImage(
                        img,
                        file.name || 'Dropped Image',
                        baseWx + idx * 24,
                        baseWy + idx * 24
                    );
                    if (engine.app) {
                        engine.app._updateRefImageList?.();
                        engine.app.setLayer?.(0);
                        engine.app._triggerAutoSave?.();
                        engine.app._status?.(`DROPPED TO IMG REF: ${file.name || 'IMAGE'}`);
                    }
                };
                img.src = ev.target.result;
            };
            reader.readAsDataURL(file);
        });
    }, { capture: true });
}

function showSelectionContextMenu(e, engine) {
    const existingMenu = document.getElementById('selection-context-menu');
    if (existingMenu) existingMenu.remove();

    const menu = document.createElement('div');
    menu.id = 'selection-context-menu';
    menu.style.position = 'fixed';
    menu.style.left = `${e.clientX}px`;
    menu.style.top = `${e.clientY}px`;
    menu.style.backgroundColor = '#ebebeb';
    menu.style.border = '2px solid black';
    menu.style.padding = '4px';
    menu.style.display = 'flex';
    menu.style.flexDirection = 'column';
    menu.style.gap = '2px';
    menu.style.zIndex = '99999';
    menu.style.boxShadow = '2px 2px 0px 0px black';
    
    // Header
    const header = document.createElement('div');
    header.style.fontSize = '8px';
    header.style.fontFamily = 'monospace';
    header.style.fontWeight = 'bold';
    header.style.padding = '2px 4px';
    header.style.borderBottom = '1px solid black';
    header.style.marginBottom = '2px';
    header.style.color = '#555555';
    header.textContent = 'SELECTION OPTIONS';
    menu.appendChild(header);

    const createBtn = (label, onClick) => {
        const btn = document.createElement('button');
        btn.className = 'brutal-btn';
        btn.textContent = label;
        btn.style.fontSize = '9px';
        btn.style.fontFamily = 'monospace';
        btn.style.fontWeight = 'bold';
        btn.style.textAlign = 'left';
        btn.style.padding = '3px 6px';
        btn.style.cursor = 'pointer';
        btn.style.border = '1px solid black';
        btn.style.backgroundColor = '#ffffff';
        btn.style.color = '#000000';
        btn.style.boxShadow = '1px 1px 0px 0px black';
        btn.style.marginBottom = '1px';
        
        btn.onmouseenter = () => {
            btn.style.backgroundColor = '#ffff00';
        };
        btn.onmouseleave = () => {
            btn.style.backgroundColor = '#ffffff';
        };
        btn.onclick = (event) => {
            event.stopPropagation();
            event.preventDefault();
            onClick();
            menu.remove();
        };
        return btn;
    };

    if (!engine.floatingSelection && engine.activeSelectionPath) {
        menu.appendChild(createBtn('TRANSFORM (MOVE)', () => {
            engine.startTransform();
            engine.transformMode = 'move';
            if (engine._updateSelectionPreview) engine._updateSelectionPreview();
            if (engine.refresh) engine.refresh();
        }));
        menu.appendChild(createBtn('DEFORM (WARP)', () => {
            engine.startTransform();
            engine.transformMode = 'deform';
            if (engine._updateSelectionPreview) engine._updateSelectionPreview();
            if (engine.refresh) engine.refresh();
        }));
    } else if (engine.floatingSelection) {
        const modes = [
            { id: 'move', label: 'TRANSFORM (GIZMO)' },
            { id: 'opacity', label: 'OPACITY' },
            { id: 'deform', label: 'DEFORM' }
        ];
        const activeMode = (!engine.transformMode || engine.transformMode === 'scale' || engine.transformMode === 'rotate')
            ? 'move'
            : engine.transformMode;
        modes.forEach(m => {
            const isSel = m.id === activeMode;
            menu.appendChild(createBtn(isSel ? `[ ${m.label} ]` : m.label, () => {
                engine.transformMode = m.id;
                if (engine._updateSelectionPreview) engine._updateSelectionPreview();
                if (engine.refresh) engine.refresh();
            }));
        });
        
        menu.appendChild(createBtn('MIRROR HORIZON', () => {
            if (engine.toggleFloatingSelectionMirrorX) {
                engine.toggleFloatingSelectionMirrorX();
            }
        }));
        
        const divider = document.createElement('div');
        divider.style.borderTop = '1px solid black';
        divider.style.margin = '2px 0';
        menu.appendChild(divider);
        
        menu.appendChild(createBtn('APPLY & DESELECT', () => {
            if (engine._applySelection) {
                engine._applySelection();
            }
        }));
        
        menu.appendChild(createBtn('DISCARD / CANCEL', () => {
            engine.floatingSelection = null;
            engine.activeSelectionPath = null;
            if (engine._updateSelectionPreview) engine._updateSelectionPreview();
            if (engine.refresh) engine.refresh();
        }));
    }

    if (engine.stencilManager && (engine.floatingSelection || engine.activeSelectionPath)) {
        menu.appendChild(createBtn('SAVE AS STENCIL', () => {
            engine.stencilManager.saveFromActiveTransform();
        }));
    }

    document.body.appendChild(menu);

    const dismissMenu = (pe) => {
        if (!menu.contains(pe.target)) {
            menu.remove();
            document.removeEventListener('pointerdown', dismissMenu);
        }
    };
    // Defer adding the event listener so we do not trigger on the same click
    setTimeout(() => {
        document.addEventListener('pointerdown', dismissMenu);
    }, 10);
}
