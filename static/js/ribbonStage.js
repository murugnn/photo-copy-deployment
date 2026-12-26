export class RibbonStage {
    constructor() {
        this.curtain = document.getElementById('ribbonCurtain');
        this.orbitStage = document.getElementById('ribbonRowsStage');
        this.centerSlot = document.getElementById('uploadCenterSlot');
        this.miniLeft = document.getElementById('heroMiniLeft');
        this.miniRight = document.getElementById('heroMiniRight');

        this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

        const seedNode = document.getElementById('initialGalleryData');
        this.seedItems = [];
        try {
            this.seedItems = seedNode ? JSON.parse(seedNode.textContent || '[]') : [];
        } catch {
            this.seedItems = [];
        }

        // Preserve exact 3:1 (75% Indian artists : 25% global celebrities) unique mix from backend
        const seenNames = new Set();
        const indian = [];
        const globalList = [];
        for (const it of this.seedItems) {
            const key = (it.name || it.image_url || '').trim().toLowerCase();
            if (!key || seenNames.has(key)) continue;
            seenNames.add(key);
            if (it.indian) indian.push(it);
            else globalList.push(it);
        }

        const mixed = [];
        let ic = 0;
        let gc = 0;
        while ((ic < indian.length || gc < globalList.length) && mixed.length < 32) {
            for (let k = 0; k < 3 && ic < indian.length && mixed.length < 32; k++) {
                mixed.push(indian[ic++]);
            }
            if (gc < globalList.length && mixed.length < 32) {
                mixed.push(globalList[gc++]);
            }
        }
        this.items = mixed.length ? mixed : [...this.seedItems].slice(0, 32);

        this.layoutTier = this.getLayoutTier();
        this.entranceTimers = [];

        this.populateInlineHeroMiniCards();
        this.renderOrbitalConstellation();
        this.bindResize();
    }

    getLayoutTier() {
        const w = window.innerWidth;
        if (w >= 1120) return 'desktop';
        if (w >= 720) return 'tablet';
        return 'mobile';
    }

    bindResize() {
        let timer = null;
        window.addEventListener('resize', () => {
            clearTimeout(timer);
            timer = setTimeout(() => {
                const next = this.getLayoutTier();
                if (next !== this.layoutTier) {
                    this.layoutTier = next;
                    this.renderOrbitalConstellation();
                }
            }, 50);
        });
    }

    getArchiveSamplePool() {
        return this.items;
    }

    populateInlineHeroMiniCards() {
        const indianOnly = this.items.filter((x) => x.indian);
        const picks = indianOnly.length >= 2 ? [indianOnly[0], indianOnly[4] || indianOnly[1]] : this.items.slice(0, 2);
        const bind = (imgEl, item) => {
            if (!imgEl || !item) return;
            imgEl.referrerPolicy = 'no-referrer';
            let tried = false;
            imgEl.onerror = () => {
                if (!tried && item.share_url && imgEl.src !== item.share_url) {
                    tried = true;
                    imgEl.src = item.share_url;
                }
            };
            imgEl.src = item.image_url || item.share_url;
        };
        bind(this.miniLeft, picks[0]);
        bind(this.miniRight, picks[1]);
    }

    renderOrbitalConstellation() {
        if (!this.orbitStage) return;
        this.orbitStage.replaceChildren();
        const pool = this.items;
        if (!pool.length) return;

        // Defined elliptical orbital coordinates around a generous clear center square & bottom-center credit bar
        const slots = this.layoutTier === 'desktop'
            ? [
                // Outer crisp orbital ring (16 cards framing edges cleanly below header & outside bottom-center credits)
                { x: 6, y: 22, s: 106, r: -14, o: 0.92, d: 0 },
                { x: 14, y: 39, s: 98, r: 12, o: 0.90, d: 1.4 },
                { x: 5, y: 58, s: 104, r: -10, o: 0.92, d: 2.1 },
                { x: 9, y: 78, s: 104, r: 15, o: 0.94, d: 0.8 },
                { x: 20, y: 89, s: 92, r: -18, o: 0.86, d: 3.1 },
                { x: 25, y: 15, s: 92, r: 14, o: 0.88, d: 1.7 },
                { x: 40, y: 12, s: 72, r: -12, o: 0.72, d: 2.6 },
                { x: 60, y: 12, s: 74, r: 16, o: 0.76, d: 0.5 },
                { x: 75, y: 15, s: 92, r: -15, o: 0.88, d: 1.9 },
                { x: 93, y: 23, s: 104, r: 14, o: 0.92, d: 2.9 },
                { x: 93, y: 43, s: 100, r: -12, o: 0.92, d: 0.9 },
                { x: 85, y: 60, s: 94, r: 16, o: 0.88, d: 2.3 },
                { x: 92, y: 78, s: 104, r: -15, o: 0.92, d: 1.2 },
                { x: 79, y: 89, s: 92, r: 14, o: 0.86, d: 3.4 },
                { x: 66, y: 88, s: 72, r: -14, o: 0.70, d: 1.5 },
                { x: 35, y: 88, s: 72, r: 12, o: 0.68, d: 2.7 },
                // Softly misted inner halo cards (depth echo matching Cosmos orbital hero)
                { x: 22, y: 47, s: 64, r: -18, o: 0.30, d: 0.6 },
                { x: 24, y: 70, s: 62, r: 16, o: 0.34, d: 2.2 },
                { x: 29, y: 29, s: 56, r: 18, o: 0.24, d: 1.1 },
                { x: 71, y: 29, s: 58, r: -16, o: 0.26, d: 2.8 },
                { x: 77, y: 44, s: 66, r: 14, o: 0.32, d: 0.4 },
                { x: 74, y: 71, s: 60, r: -14, o: 0.30, d: 1.8 },
                { x: 50, y: 22, s: 48, r: 9, o: 0.14, d: 2.4 },
                { x: 50, y: 78, s: 48, r: -10, o: 0.14, d: 1.3 },
            ]
            : this.layoutTier === 'tablet'
                ? [
                    { x: 8, y: 21, s: 86, r: -12, o: 0.90, d: 0 },
                    { x: 25, y: 15, s: 74, r: 14, o: 0.80, d: 1.2 },
                    { x: 75, y: 15, s: 76, r: -14, o: 0.82, d: 0.6 },
                    { x: 91, y: 22, s: 86, r: 12, o: 0.90, d: 1.9 },
                    { x: 6, y: 50, s: 82, r: 10, o: 0.86, d: 2.3 },
                    { x: 94, y: 50, s: 82, r: -10, o: 0.86, d: 0.9 },
                    { x: 8, y: 82, s: 86, r: -14, o: 0.90, d: 1.7 },
                    { x: 27, y: 87, s: 72, r: 12, o: 0.72, d: 2.8 },
                    { x: 73, y: 87, s: 72, r: -12, o: 0.72, d: 0.4 },
                    { x: 91, y: 83, s: 86, r: 14, o: 0.90, d: 2.1 },
                    { x: 18, y: 34, s: 54, r: -15, o: 0.30, d: 1.5 },
                    { x: 82, y: 35, s: 54, r: 15, o: 0.30, d: 2.6 },
                    { x: 18, y: 70, s: 54, r: 14, o: 0.30, d: 0.8 },
                    { x: 82, y: 70, s: 54, r: -14, o: 0.30, d: 1.9 },
                    { x: 49, y: 12, s: 52, r: 8, o: 0.22, d: 1.1 },
                    { x: 49, y: 80, s: 50, r: -8, o: 0.16, d: 2.4 },
                ]
                : [
                    // Clean mobile halo framing upper sky & outer lower corners while leaving center square & bottom-center clear
                    { x: 11, y: 18, s: 60, r: -12, o: 0.88, d: 0 },
                    { x: 32, y: 16, s: 52, r: 10, o: 0.72, d: 1.1 },
                    { x: 68, y: 16, s: 52, r: -11, o: 0.72, d: 0.6 },
                    { x: 89, y: 18, s: 60, r: 13, o: 0.88, d: 1.8 },
                    { x: 5, y: 33, s: 42, r: 14, o: 0.26, d: 2.2 },
                    { x: 95, y: 33, s: 42, r: -14, o: 0.26, d: 1.0 },
                    { x: 10, y: 85, s: 58, r: 12, o: 0.84, d: 0.5 },
                    { x: 28, y: 87, s: 50, r: -10, o: 0.66, d: 1.9 },
                    { x: 72, y: 87, s: 50, r: 10, o: 0.66, d: 2.7 },
                    { x: 90, y: 85, s: 58, r: -12, o: 0.84, d: 1.3 },
                    { x: 5, y: 71, s: 40, r: -15, o: 0.24, d: 2.4 },
                    { x: 95, y: 71, s: 40, r: 15, o: 0.24, d: 0.9 },
                ];

        slots.forEach((slot, i) => {
            const item = pool[i % pool.length];
            const card = document.createElement('div');
            card.className = 'orbital-card';
            card.dataset.indian = String(Boolean(item.indian));
            card.style.setProperty('--x', `${slot.x}%`);
            card.style.setProperty('--y', `${slot.y}%`);
            card.style.setProperty('--size', `${slot.s}px`);
            card.style.setProperty('--rot', `${slot.r}deg`);
            card.style.setProperty('--card-opacity', String(slot.o));
            card.style.setProperty('--float-delay', `${-slot.d}s`);

            const img = document.createElement('img');
            img.decoding = 'async';
            img.loading = 'eager';
            img.referrerPolicy = 'no-referrer';
            img.alt = item.name || 'Archive portrait';

            let tried = false;
            img.onerror = () => {
                if (!tried && item.share_url && img.src !== item.share_url) {
                    tried = true;
                    img.src = item.share_url;
                } else {
                    card.classList.add('is-broken');
                }
            };
            img.src = item.image_url || item.share_url;

            card.appendChild(img);
            this.orbitStage.appendChild(card);
        });
    }

    clearTimers() {
        while (this.entranceTimers.length) {
            clearTimeout(this.entranceTimers.pop());
        }
    }

    playEntrance({ skipDelay = false } = {}) {
        this.clearTimers();
        this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        const gsap = window.gsap;

        if (this.curtain) {
            this.curtain.classList.remove('is-dismissed');
            this.curtain.style.opacity = '1';
            this.curtain.style.visibility = 'visible';
        }
        if (this.orbitStage) {
            gsap?.killTweensOf(this.orbitStage);
            this.orbitStage.style.opacity = '1';
        }

        if (this.reducedMotion || !gsap || skipDelay) {
            if (this.centerSlot) {
                this.centerSlot.style.opacity = '1';
                this.centerSlot.style.transform = 'translate3d(0, 0, 0) scale(1)';
                this.centerSlot.classList.add('is-revealed');
            }
            return;
        }

        gsap.killTweensOf(this.centerSlot);
        if (this.centerSlot) {
            this.centerSlot.classList.remove('is-revealed');
            gsap.fromTo(
                this.centerSlot,
                { opacity: 0, y: 12, scale: 0.975 },
                {
                    opacity: 1,
                    y: 0,
                    scale: 1,
                    duration: 0.56,
                    ease: 'power3.out',
                    overwrite: 'auto',
                    onStart: () => this.centerSlot.classList.add('is-revealed'),
                }
            );
        }
    }

    dismissForSpiral() {
        this.clearTimers();
        const gsap = window.gsap;
        if (!gsap || this.reducedMotion) {
            this.curtain?.classList.add('is-dismissed');
            return;
        }
        if (this.orbitStage) {
            gsap.to(this.orbitStage, { opacity: 0, scale: 1.03, duration: 0.36, ease: 'power2.in', overwrite: 'auto' });
        }
        if (this.centerSlot) {
            gsap.to(this.centerSlot, { opacity: 0, scale: 0.97, duration: 0.28, ease: 'power2.in', overwrite: 'auto' });
        }
    }
}
