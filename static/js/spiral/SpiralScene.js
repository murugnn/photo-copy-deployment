import * as THREE from '../../vendor/three/three.module.js';
import { getSpiralProfile } from '../config.js';
import { getWebGLSafeSources } from '../api.js';

const VERTEX_SHADER = `
uniform float uVelocity;
varying vec2 vUv;

void main() {
    vUv = uv;
    vec3 pos = position;
    float curve = sin(uv.y * 3.14159265) * clamp(uVelocity, -1.2, 1.2);
    pos.z -= curve * 0.11;
    pos.x += curve * 0.03 * (uv.y - 0.5);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
}
`;

const FRAGMENT_SHADER = `
uniform sampler2D uTexture;
uniform float uHasTexture;
uniform float uTexBlend;
uniform float uTextureAspect;
uniform float uPlaneAspect;
uniform float uRadius;
uniform float uOpacity;
uniform float uShade;
uniform float uHover;
uniform float uIsTopMatch;
varying vec2 vUv;

float roundedBoxSDF(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
    if (uHasTexture < 0.5 || uTexBlend <= 0.005) discard;
    vec2 halfExtents = vec2(0.5 * uPlaneAspect, 0.5);
    vec2 p = (vUv - 0.5) * vec2(uPlaneAspect, 1.0);
    float d = roundedBoxSDF(p, halfExtents, uRadius);
    float alphaEdge = 1.0 - smoothstep(-0.004, 0.004, d);
    if (alphaEdge <= 0.002) discard;

    vec3 bgMist = vec3(0.965, 0.961, 0.949);
    vec2 coverUv = vUv;
    float ratio = uTextureAspect / max(0.01, uPlaneAspect);
    if (ratio > 1.0) {
        coverUv.x = (vUv.x - 0.5) / ratio + 0.5;
    } else {
        coverUv.y = (vUv.y - 0.5) * ratio + 0.5;
        coverUv.y = clamp(coverUv.y + (1.0 - ratio) * 0.12, 0.0, 1.0);
    }
    vec4 texel = texture2D(uTexture, clamp(coverUv, 0.002, 0.998));
    vec3 color = texel.rgb;

    float clarity = clamp(uShade + uHover * 0.08, 0.25, 1.0);
    color = mix(bgMist, color, clarity);

    // Crisp #111111 obsidian hairline perimeter frame for Rank #1 Highest Match on light canvas
    if (uIsTopMatch > 0.5) {
        float ring = smoothstep(-0.016, -0.008, d) * (1.0 - smoothstep(-0.005, 0.002, d));
        color = mix(color, vec3(0.067, 0.067, 0.067), ring * 0.92);
    } else {
        float hairline = smoothstep(-0.008, -0.003, d) * (1.0 - smoothstep(-0.002, 0.002, d));
        color = mix(color, vec3(0.15, 0.15, 0.15), hairline * 0.16);
    }

    gl_FragColor = vec4(color, alphaEdge * uOpacity * uTexBlend);
}
`;

function wrapMod(n, m) {
    return ((n % m) + m) % m;
}

class SpiralTextureCache {
    constructor(maxItems = 42) {
        this.maxItems = maxItems;
        this.cache = new Map();
        this.inFlight = new Map();
    }

    get(key) {
        if (!key) return null;
        const entry = this.cache.get(key);
        if (!entry) return null;
        this.cache.delete(key);
        this.cache.set(key, entry);
        return entry;
    }

    load(item, onReady) {
        const sources = getWebGLSafeSources(item);
        if (!sources.length) return;
        const cacheKey = sources[0];
        const cached = this.get(cacheKey);
        if (cached) {
            onReady?.(cached);
            return;
        }
        const pending = this.inFlight.get(cacheKey);
        if (pending) {
            pending.push(onReady);
            return;
        }

        const callbacks = [onReady];
        this.inFlight.set(cacheKey, callbacks);
        let idx = 0;

        const tryNext = () => {
            if (idx >= sources.length) {
                this.inFlight.delete(cacheKey);
                return;
            }
            const img = new Image();
            img.crossOrigin = 'anonymous';
            img.decoding = 'async';
            img.onload = () => {
                const tex = new THREE.Texture(img);
                tex.colorSpace = THREE.SRGBColorSpace;
                tex.minFilter = THREE.LinearFilter;
                tex.magFilter = THREE.LinearFilter;
                tex.generateMipmaps = false;
                tex.needsUpdate = true;

                const record = {
                    texture: tex,
                    aspect: img.naturalWidth > 0 && img.naturalHeight > 0
                        ? img.naturalWidth / img.naturalHeight
                        : 0.8,
                };
                this.cache.set(cacheKey, record);
                while (this.cache.size > this.maxItems) {
                    const oldestKey = this.cache.keys().next().value;
                    const oldRec = this.cache.get(oldestKey);
                    oldRec?.texture?.dispose();
                    this.cache.delete(oldestKey);
                }

                const list = this.inFlight.get(cacheKey) || [];
                this.inFlight.delete(cacheKey);
                for (const cb of list) cb?.(record);
            };
            img.onerror = () => {
                idx += 1;
                tryNext();
            };
            img.src = sources[idx];
        };

        tryNext();
    }

    disposeAll() {
        for (const rec of this.cache.values()) {
            rec?.texture?.dispose();
        }
        this.cache.clear();
        this.inFlight.clear();
    }
}

export class SpiralScene {
    constructor({
        canvas,
        onActiveMatchChange,
        onSelectMatch,
        onFrameBounds,
        onWebGLUnavailable,
    }) {
        this.canvas = canvas;
        this.onActiveMatchChange = onActiveMatchChange;
        this.onSelectMatch = onSelectMatch;
        this.onFrameBounds = onFrameBounds;
        this.onWebGLUnavailable = onWebGLUnavailable;

        this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        this.profile = getSpiralProfile(window.innerWidth);
        this.textures = new SpiralTextureCache(44);

        this.phase = 'idle'; // 'idle' | 'searching' | 'results'
        this.items = [];
        this.slotBaseIndex = 0;

        this.scrollProgress = 0;
        this.targetProgress = 0;
        this.velocity = 0;
        this.isDragging = false;
        this.lastDragTime = 0;
        this.hoveredSlot = null;
        this.sceneOpacity = 0;
        this.resultsBlend = 1;

        this.lastReportedRank = -1;
        this.rafId = null;
        this.lastFrameTime = 0;
        this.isRunning = false;
        this.contextLost = false;

        this.pointer = new THREE.Vector2(-99, -99);
        this.raycaster = new THREE.Raycaster();
        this.slots = [];
        this.sharedGeometry = null;
        this.renderer = null;
        this.scene = null;
        this.camera = null;
        this.observer = null;
        this.snapTween = null;

        this.initThree();
    }

    initThree() {
        try {
            this.renderer = new THREE.WebGLRenderer({
                canvas: this.canvas,
                antialias: true,
                alpha: false,
                powerPreference: 'high-performance',
            });
        } catch {
            this.contextLost = true;
            this.onWebGLUnavailable?.();
            return;
        }

        const gl = this.renderer.getContext();
        if (!gl) {
            this.contextLost = true;
            this.onWebGLUnavailable?.();
            return;
        }

        this.renderer.setClearColor(0xf6f5f2, 1);
        this.viewportW = window.innerWidth;
        this.viewportH = window.innerHeight;
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.setSize(this.viewportW, this.viewportH, false);

        this.scene = new THREE.Scene();
        this.camera = new THREE.PerspectiveCamera(
            this.profile.fov,
            window.innerWidth / Math.max(1, window.innerHeight),
            0.1,
            40
        );
        this.camera.position.set(0, this.profile.cameraYOffset, this.profile.cameraZ);
        this.camera.lookAt(0, this.profile.cameraYOffset, 0);

        this.sharedGeometry = new THREE.PlaneGeometry(1, 1, 18, 18);
        this.buildSlotPool(19);

        this.canvas.addEventListener('webglcontextlost', (e) => {
            e.preventDefault();
            this.contextLost = true;
            this.pause();
            this.onWebGLUnavailable?.();
        });

        this.bindPointerAndGestures();
        this.bindResizeAndVisibility();
    }

    buildSlotPool(count) {
        for (const s of this.slots) {
            this.scene.remove(s.mesh);
            s.material.dispose();
        }
        this.slots = [];

        const planeAspect = this.profile.planeW / this.profile.planeH;
        for (let i = 0; i < count; i++) {
            const material = new THREE.ShaderMaterial({
                vertexShader: VERTEX_SHADER,
                fragmentShader: FRAGMENT_SHADER,
                side: THREE.DoubleSide,
                transparent: true,
                depthWrite: true,
                uniforms: {
                    uTexture: { value: null },
                    uHasTexture: { value: 0 },
                    uTexBlend: { value: 0 },
                    uTextureAspect: { value: 0.8 },
                    uPlaneAspect: { value: planeAspect },
                    uRadius: { value: this.profile.cornerRadius },
                    uOpacity: { value: 0 },
                    uShade: { value: 1 },
                    uHover: { value: 0 },
                    uIsTopMatch: { value: 0 },
                    uVelocity: { value: 0 },
                },
            });

            const mesh = new THREE.Mesh(this.sharedGeometry, material);
            mesh.scale.set(this.profile.planeW, this.profile.planeH, 1);
            mesh.visible = false;
            this.scene.add(mesh);
            this.slots.push({
                mesh,
                material,
                boundKey: null,
                itemIndex: 0,
                texBlend: 0,
            });
        }
    }

    bindPointerAndGestures() {
        this.canvas.addEventListener('pointermove', (e) => {
            const rect = this.canvas.getBoundingClientRect();
            this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
            this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        });

        this.canvas.addEventListener('pointerleave', () => {
            this.pointer.set(-99, -99);
            this.hoveredSlot = null;
            this.canvas.classList.remove('is-hovering-plane');
        });

        let dragMoved = false;
        let downPos = { x: 0, y: 0 };

        this.canvas.addEventListener('pointerdown', (e) => {
            downPos = { x: e.clientX, y: e.clientY };
            dragMoved = false;
        });

        this.canvas.addEventListener('pointerup', (e) => {
            const dist = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
            if (dist > 7 || this.phase !== 'results' || !this.items.length) return;

            const rect = this.canvas.getBoundingClientRect();
            this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
            this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
            this.raycaster.setFromCamera(this.pointer, this.camera);
            const activeMeshes = this.slots.filter((s) => s.mesh.visible).map((s) => s.mesh);
            const hits = this.raycaster.intersectObjects(activeMeshes, false);
            if (!hits.length) return;

            const hitMesh = hits[0].object;
            const slot = this.slots.find((s) => s.mesh === hitMesh);
            if (!slot) return;

            const activeRank = this.getActiveMatchIndex();
            if (Math.abs(slot.itemIndex - activeRank) < 0.35) {
                this.onSelectMatch?.(this.items[activeRank], activeRank);
            } else {
                this.goToRelativeStep(slot.itemIndex);
            }
        });

        const ObserverPlugin = window.Observer;
        if (ObserverPlugin && window.gsap) {
            window.gsap.registerPlugin(ObserverPlugin);
            this.observer = ObserverPlugin.create({
                target: this.canvas,
                type: 'wheel,touch,pointer',
                wheelSpeed: 1,
                tolerance: 4,
                preventDefault: true,
                onPress: () => {
                    if (this.phase !== 'results' || this.items.length <= 1) return;
                    this.snapTween?.kill();
                    this.isDragging = true;
                    this.velocity = 0;
                    this.lastDragTime = performance.now();
                    this.canvas.classList.add('is-dragging');
                },
                onDrag: (self) => {
                    if (this.phase !== 'results' || this.items.length <= 1) return;
                    const primaryDelta = Math.abs(self.deltaY) >= Math.abs(self.deltaX)
                        ? -self.deltaY
                        : -self.deltaX;
                    const sensitivity = window.innerWidth < 680 ? 0.0055 : 0.0042;
                    const stepDelta = primaryDelta * sensitivity;
                    const maxStep = Math.max(0, this.items.length - 1);
                    this.scrollProgress = THREE.MathUtils.clamp(this.scrollProgress + stepDelta, 0, maxStep);
                    this.targetProgress = this.scrollProgress;

                    const now = performance.now();
                    const dt = Math.max(8, now - this.lastDragTime) / 1000;
                    this.lastDragTime = now;
                    if ((this.scrollProgress <= 0 && stepDelta < 0) || (this.scrollProgress >= maxStep && stepDelta > 0)) {
                        this.velocity = 0;
                    } else {
                        this.velocity = THREE.MathUtils.clamp(stepDelta / dt, -14, 14);
                    }
                },
                onRelease: () => {
                    if (!this.isDragging) return;
                    this.isDragging = false;
                    this.canvas.classList.remove('is-dragging');
                },
                onWheel: (self) => {
                    if (this.phase !== 'results' || this.items.length <= 1) return;
                    this.snapTween?.kill();
                    const raw = Math.abs(self.deltaY) >= Math.abs(self.deltaX) ? self.deltaY : self.deltaX;
                    const wheelDelta = raw * 0.0045;
                    const maxStep = Math.max(0, this.items.length - 1);
                    if ((this.scrollProgress <= 0 && wheelDelta < 0) || (this.scrollProgress >= maxStep && wheelDelta > 0)) {
                        this.velocity = 0;
                        return;
                    }
                    if (Math.abs(this.velocity) < 0.35 && Math.abs(raw) >= 40) {
                        this.velocity = THREE.MathUtils.clamp(Math.sign(raw) * Math.max(4.0, Math.abs(wheelDelta)), -12, 12);
                    } else {
                        this.velocity = THREE.MathUtils.clamp(this.velocity + wheelDelta, -12, 12);
                    }
                },
            });
            this.observer.disable();
        }
    }

    bindResizeAndVisibility() {
        let resizeTimer = null;
        window.addEventListener('resize', () => {
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(() => this.handleResize(), 90);
        });

        document.addEventListener('visibilitychange', () => {
            if (document.hidden) {
                this.pause();
            } else if (this.phase !== 'idle') {
                this.resume();
            }
        });
    }

    handleResize() {
        if (this.contextLost || !this.renderer) return;
        this.viewportW = window.innerWidth;
        this.viewportH = window.innerHeight;
        this.profile = getSpiralProfile(this.viewportW);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.setSize(this.viewportW, this.viewportH, false);

        this.camera.fov = this.profile.fov;
        this.camera.aspect = this.viewportW / Math.max(1, this.viewportH);
        this.camera.position.set(0, this.profile.cameraYOffset, this.profile.cameraZ);
        this.camera.lookAt(0, this.profile.cameraYOffset, 0);
        this.camera.updateProjectionMatrix();

        const planeAspect = this.profile.planeW / this.profile.planeH;
        for (const s of this.slots) {
            s.mesh.scale.set(this.profile.planeW, this.profile.planeH, 1);
            s.material.uniforms.uPlaneAspect.value = planeAspect;
            s.material.uniforms.uRadius.value = this.profile.cornerRadius;
        }
        this.emitFrameBounds();
    }

    emitFrameBounds() {
        if (!this.camera || !this.onFrameBounds) return;
        const p = this.profile;
        const activeRank = this.phase === 'results' ? this.getActiveMatchIndex() : 0;
        const focusScale = this.phase === 'results' && activeRank === 0 ? 1.08 : 1.02;
        const halfH = (p.planeH * focusScale) * 0.5;
        const topWorld = new THREE.Vector3(0, p.cameraYOffset + halfH, p.radius).project(this.camera);
        const botWorld = new THREE.Vector3(0, p.cameraYOffset - halfH, p.radius).project(this.camera);
        const topPx = (1 - topWorld.y) * 0.5 * this.viewportH;
        const botPx = (1 - botWorld.y) * 0.5 * this.viewportH;
        this.onFrameBounds({ topPx, botPx, viewportH: this.viewportH });
    }

    getActiveMatchIndex() {
        if (!this.items.length) return 0;
        if (this.phase === 'results') {
            return Math.max(0, Math.min(this.items.length - 1, Math.round(this.scrollProgress)));
        }
        return wrapMod(Math.round(this.scrollProgress) - this.slotBaseIndex, this.items.length);
    }

    prewarmPool(items) {
        if (this.contextLost) return;
        const prioritized = [...(items || [])].sort((a, b) => Number(Boolean(b.bundled)) - Number(Boolean(a.bundled)));
        prioritized.slice(0, 16).forEach((item) => this.textures.load(item));
    }

    startSearching(archivePool, { reducedMotion } = {}) {
        this.reducedMotion = Boolean(reducedMotion ?? window.matchMedia('(prefers-reduced-motion: reduce)').matches);
        if (this.contextLost) return;

        this.snapTween?.kill();
        this.phase = 'searching';
        const prioritized = [...(archivePool || [])].sort((a, b) => Number(Boolean(b.bundled)) - Number(Boolean(a.bundled)));
        this.items = prioritized.slice(0, 22);
        this.slotBaseIndex = 0;
        this.scrollProgress = 0;
        this.targetProgress = 0;
        this.velocity = this.reducedMotion ? 0 : 1.3;
        this.lastReportedRank = -1;
        this.observer?.disable();

        this.items.slice(0, 16).forEach((item) => this.textures.load(item));

        this.sceneOpacity = this.reducedMotion ? 1 : 0;
        this.resume();
        if (!this.reducedMotion && window.gsap) {
            window.gsap.to(this, { sceneOpacity: 1, duration: 0.72, ease: 'power3.out' });
        } else {
            this.sceneOpacity = 1;
        }
    }

    transitionToResults(matches, { reducedMotion, preserveCurrentIndex = false } = {}) {
        this.reducedMotion = Boolean(reducedMotion ?? window.matchMedia('(prefers-reduced-motion: reduce)').matches);
        if (this.contextLost) return;

        this.snapTween?.kill();
        const prevPhase = this.phase;
        this.phase = 'results';
        // Strictly finite 10-card helix starting at #1 closest match (index 0)
        this.items = (matches || []).slice(0, 10);
        this.lastReportedRank = -1;

        // Prewarm in strict rank order starting at #1 (0, 1, 2, ... 9)
        for (let i = 0; i < this.items.length; i++) {
            this.textures.load(this.items[i]);
        }

        if (!preserveCurrentIndex) {
            this.slotBaseIndex = 0;
            this.scrollProgress = 0;
            this.targetProgress = 0;
            this.velocity = 0;
            if (prevPhase === 'searching' && !this.reducedMotion && window.gsap) {
                this.resultsBlend = 0.08;
                window.gsap.to(this, {
                    resultsBlend: 1,
                    duration: 0.62,
                    ease: 'power3.out',
                    onUpdate: () => this.reportRankIfChanged(),
                    onComplete: () => {
                        if (this.items.length > 1) this.observer?.enable();
                        this.reportRankIfChanged(true);
                    },
                });
            } else {
                this.resultsBlend = 1;
                if (this.items.length > 1) this.observer?.enable();
            }
        } else {
            this.scrollProgress = Math.max(0, Math.min(this.items.length - 1, this.scrollProgress));
            this.targetProgress = this.scrollProgress;
            this.resultsBlend = 1;
            if (this.items.length > 1) this.observer?.enable();
        }

        this.sceneOpacity = 1;
        this.resume();
        this.reportRankIfChanged(true);
        this.emitFrameBounds();
    }

    goToRelativeStep(targetStep) {
        if (this.phase !== 'results' || this.items.length <= 1) return;
        const clamped = Math.max(0, Math.min(this.items.length - 1, targetStep));
        this.velocity = 0;
        this.snapTween?.kill();
        if (this.reducedMotion || !window.gsap) {
            this.scrollProgress = clamped;
            this.targetProgress = clamped;
            this.reportRankIfChanged(true);
            return;
        }
        this.snapTween = window.gsap.to(this, {
            scrollProgress: clamped,
            duration: 0.42,
            ease: 'power3.out',
            onUpdate: () => this.reportRankIfChanged(),
            onComplete: () => this.reportRankIfChanged(true),
        });
    }

    stepBy(delta) {
        this.goToRelativeStep(Math.round(this.scrollProgress) + delta);
    }

    jumpToMatchIndex(matchIdx) {
        if (this.phase !== 'results' || !this.items.length) return;
        this.goToRelativeStep(Math.max(0, Math.min(this.items.length - 1, matchIdx)));
    }

    reportRankIfChanged(force = false) {
        if (this.phase !== 'results' || !this.items.length) return;
        const idx = this.getActiveMatchIndex();
        if (force || idx !== this.lastReportedRank) {
            this.lastReportedRank = idx;
            this.onActiveMatchChange?.(this.items[idx], idx);
            this.emitFrameBounds();
        }
    }

    resetAndStop() {
        this.snapTween?.kill();
        this.phase = 'idle';
        this.items = [];
        this.velocity = 0;
        this.observer?.disable();
        this.pause();
        for (const s of this.slots) {
            s.mesh.visible = false;
            s.boundKey = null;
        }
    }

    pause() {
        this.isRunning = false;
        this.observer?.disable();
        if (this.rafId !== null) {
            cancelAnimationFrame(this.rafId);
            this.rafId = null;
        }
    }

    resume() {
        if (this.contextLost || this.phase === 'idle') return;
        if (this.phase === 'results' && this.items.length > 1) this.observer?.enable();
        if (this.isRunning) return;
        this.isRunning = true;
        this.lastFrameTime = performance.now();
        const loop = (now) => {
            if (!this.isRunning) return;
            const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrameTime) / 1000));
            this.lastFrameTime = now;
            this.tick(dt);
            this.rafId = requestAnimationFrame(loop);
        };
        this.rafId = requestAnimationFrame(loop);
    }

    tick(dt) {
        if (this.viewportW !== window.innerWidth || this.viewportH !== window.innerHeight) {
            this.handleResize();
        }
        if (this.phase === 'searching') {
            if (!this.reducedMotion) {
                this.scrollProgress += this.velocity * dt;
            }
        } else if (this.phase === 'results' && this.items.length > 1 && !this.isDragging) {
            const maxStep = Math.max(0, this.items.length - 1);
            if (Math.abs(this.velocity) > 0.002) {
                this.scrollProgress = THREE.MathUtils.clamp(this.scrollProgress + this.velocity * dt, 0, maxStep);
                this.velocity *= Math.exp(-5.4 * dt);
                if (this.scrollProgress <= 0 || this.scrollProgress >= maxStep || Math.abs(this.velocity) <= 0.08) {
                    this.velocity = 0;
                    const nearest = Math.max(0, Math.min(maxStep, Math.round(this.scrollProgress)));
                    this.goToRelativeStep(nearest);
                }
            }
            this.reportRankIfChanged();
        }

        this.updateSpiralSlots(dt);
        this.updateHoverRaycaster();
        this.renderer.render(this.scene, this.camera);
    }

    updateSpiralSlots(dt = 0.016) {
        const count = this.items.length;
        if (!count) {
            for (const s of this.slots) s.mesh.visible = false;
            return;
        }

        const p = this.profile;
        const isResults = this.phase === 'results';
        const singleMode = isResults && count === 1;
        const centerStep = Math.round(this.scrollProgress);
        const halfWindow = singleMode ? 0 : Math.min(p.visibleRadiusSlots, Math.floor((this.slots.length - 1) / 2));

        let slotPtr = 0;
        const kStart = isResults ? 0 : -halfWindow;
        const kEnd = isResults ? count - 1 : halfWindow;

        for (let k = kStart; k <= kEnd && slotPtr < this.slots.length; k++) {
            const slot = this.slots[slotPtr++];
            const stepIndex = isResults ? k : (singleMode ? 0 : centerStep + k);
            const delta = singleMode ? 0 : stepIndex - this.scrollProgress;
            const theta = delta * p.angularSpacing;

            slot.logicalOffset = stepIndex - this.slotBaseIndex;
            slot.itemIndex = isResults ? stepIndex : wrapMod(stepIndex - this.slotBaseIndex, count);
            slot.mesh.visible = true;
            slot.mesh.position.set(
                p.radius * Math.sin(theta),
                -delta * p.verticalSpacing + p.cameraYOffset,
                p.radius * Math.cos(theta)
            );
            slot.mesh.rotation.y = theta;

            const itemIdx = slot.itemIndex;
            const isTopMatch = isResults && itemIdx === 0;
            const centerProximity = Math.max(0, 1.0 - Math.abs(delta));

            // Depth & hierarchy: #1 highest match stands prominently at top start with zero planes above it
            const frontFactor = (Math.cos(theta) + 1) * 0.5;
            const distanceFade = THREE.MathUtils.clamp(1.0 - Math.abs(delta) / (halfWindow + 1.5), 0.14, 1.0);
            const baseShade = THREE.MathUtils.lerp(0.28, 0.88, Math.pow(frontFactor, 1.25));
            const shade = isTopMatch
                ? THREE.MathUtils.lerp(baseShade, 1.05, Math.max(0.45, centerProximity))
                : isResults
                    ? baseShade * (0.82 + centerProximity * 0.16)
                    : THREE.MathUtils.lerp(0.36, 1.0, Math.pow(frontFactor, 1.2));

            const focusScale = singleMode
                ? 1.12
                : isTopMatch
                    ? THREE.MathUtils.lerp(1.0, 1.08, centerProximity)
                    : THREE.MathUtils.lerp(0.90, 1.02, centerProximity);

            slot.mesh.scale.set(p.planeW * focusScale, p.planeH * focusScale, 1);
            slot.material.uniforms.uShade.value = shade;
            slot.material.uniforms.uOpacity.value = this.sceneOpacity * this.resultsBlend * distanceFade;
            slot.material.uniforms.uVelocity.value = this.reducedMotion ? 0 : this.velocity * 0.25;
            slot.material.uniforms.uHover.value = slot === this.hoveredSlot ? 1.0 : 0.0;
            slot.material.uniforms.uIsTopMatch.value = isTopMatch ? 1.0 : 0.0;

            const item = this.items[itemIdx];
            const sources = getWebGLSafeSources(item);
            const itemKey = `${this.phase}:${sources[0] || itemIdx}`;

            if (slot.boundKey !== itemKey) {
                slot.boundKey = itemKey;
                slot.texBlend = 0;
                slot.material.uniforms.uHasTexture.value = 0;
                slot.material.uniforms.uTexBlend.value = 0;
                this.textures.load(item, (record) => {
                    if (slot.boundKey !== itemKey) return;
                    slot.material.uniforms.uTexture.value = record.texture;
                    slot.material.uniforms.uTextureAspect.value = record.aspect;
                    slot.material.uniforms.uHasTexture.value = 1;
                    if (this.reducedMotion) {
                        slot.texBlend = 1;
                        slot.material.uniforms.uTexBlend.value = 1;
                    }
                });
            }
            if (slot.material.uniforms.uHasTexture.value > 0.5 && slot.texBlend < 1) {
                slot.texBlend = this.reducedMotion ? 1 : Math.min(1, slot.texBlend + dt * 6.0);
                slot.material.uniforms.uTexBlend.value = slot.texBlend;
            }
        }

        while (slotPtr < this.slots.length) {
            this.slots[slotPtr++].mesh.visible = false;
        }
    }

    updateHoverRaycaster() {
        if (this.phase !== 'results' || this.isDragging || this.pointer.x < -2) {
            this.hoveredSlot = null;
            this.canvas.classList.remove('is-hovering-plane');
            return;
        }
        this.raycaster.setFromCamera(this.pointer, this.camera);
        const visibleMeshes = this.slots.filter((s) => s.mesh.visible).map((s) => s.mesh);
        const hits = this.raycaster.intersectObjects(visibleMeshes, false);
        const hitMesh = hits[0]?.object;
        this.hoveredSlot = hitMesh ? this.slots.find((s) => s.mesh === hitMesh) || null : null;
        this.canvas.classList.toggle('is-hovering-plane', Boolean(this.hoveredSlot));
    }
}
