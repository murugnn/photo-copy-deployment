const byId = (id) => document.getElementById(id);
const IMAGE_LIMIT = 800;
const IMAGE_QUALITY = 0.91;
const REQUEST_TIMEOUT = 35000;
const FILE_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

function similarity(match) {
    const score = match?.match_percent;
    return Number.isFinite(score) && score >= 0 && score <= 100 ? score : null;
}

function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return '';
    if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function formatImageLabel(photo) {
    if (!photo) return '';
    if (photo.type === 'image/png') return 'PNG';
    if (photo.type === 'image/webp') return 'WebP';
    if (photo.type === 'image/jpeg') return 'JPG';
    return 'IMG';
}

function fitText(ctx, text, maxWidth) {
    if (ctx.measureText(text).width <= maxWidth) return text;
    let trimmed = text;
    while (trimmed.length > 1 && ctx.measureText(`${trimmed}…`).width > maxWidth) {
        trimmed = trimmed.slice(0, -1);
    }
    return `${trimmed}…`;
}

class PhotoCopyStudio {
    constructor() {
        this.stage = byId('studioStage');
        this.fileInput = byId('fileInput');
        this.errorBanner = byId('errorBanner');
        this.standardButton = byId('modeStandardBtn');
        this.crossButton = byId('modeCrossBtn');
        this.modeInline = byId('modeControlGroup');
        this.heroModeDock = byId('heroModeDock');
        this.selectedModeSlot = byId('selectedModeSlot');
        this.matchedImage = byId('matchedImage');
        this.camera = byId('cameraModal');
        this.video = byId('webcamVideo');
        this.snapButton = byId('snapBtn');
        this.canvas = byId('collageCanvas');
        this.shareDialog = byId('shareModal');
        this.scoreDialog = byId('scoreInfoModal');

        this.crossGender = false;
        this.selection = 0;
        this.cameraRequest = 0;
        this.shareRequest = 0;
        this.dragDepth = 0;
        this.matches = [];
        this.matchIndex = 0;
        this.usedCrossGender = false;

        this.bindEvents();
        this.initMotion();
    }

    bindEvents() {
        for (const id of ['uploadBtn', 'replaceBtn', 'retryBtn']) {
            byId(id).addEventListener('click', () => this.fileInput.click());
        }
        byId('navMatch').addEventListener('click', () => {
            if (this.stage.dataset.stage === 'selected') this.runSearch();
            else if (this.stage.dataset.stage === 'loading') byId('cancelMatchBtn').focus();
            else this.fileInput.click();
        });
        this.fileInput.addEventListener('change', () => {
            const file = this.fileInput.files[0];
            this.fileInput.value = '';
            if (file) this.handleFile(file);
        });
        byId('sampleBtn').addEventListener('click', () => this.loadSample());
        byId('matchBtn').addEventListener('click', () => this.runSearch());
        byId('cancelMatchBtn').addEventListener('click', () => {
            this.activeSearch?.abort();
            this.setStage('selected', 'matchBtn');
        });
        byId('removeBtn').addEventListener('click', () => this.resetStudio());
        byId('clearBtn').addEventListener('click', () => this.resetStudio());
        byId('brandResetBtn').addEventListener('click', () => {
            this.resetStudio(false);
            window.scrollTo({ top: 0, behavior: reducedMotion.matches ? 'instant' : 'smooth' });
        });
        byId('errorBannerClose').addEventListener('click', () => {
            this.errorBanner.hidden = true;
            const focusTarget = { idle: 'uploadBtn', selected: 'matchBtn', result: 'matchName' };
            byId(focusTarget[this.stage.dataset.stage])?.focus();
        });

        this.standardButton.addEventListener('click', () => this.setMode(false));
        this.crossButton.addEventListener('click', () => this.setMode(true));
        byId('resultModeSwitchBtn').addEventListener('click', () => this.setMode(!this.crossGender));
        byId('modeBar').addEventListener('keydown', (event) => {
            if (!['ArrowLeft', 'ArrowUp', 'ArrowRight', 'ArrowDown', 'Home', 'End'].includes(event.key)) return;
            event.preventDefault();
            const cross = event.key === 'End' || (event.key !== 'Home' && !this.crossGender);
            this.setMode(cross);
            if (this.stage.dataset.stage !== 'loading') (cross ? this.crossButton : this.standardButton).focus();
        });

        byId('prevMatch').addEventListener('click', () => this.selectMatch(this.matchIndex - 1));
        byId('nextMatch').addEventListener('click', () => this.selectMatch(this.matchIndex + 1));
        byId('runnerUpsList').addEventListener('keydown', (event) => {
            if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
            event.preventDefault();
            const index = event.key === 'Home' ? 0
                : event.key === 'End' ? this.matches.length - 1
                    : this.matchIndex + (event.key === 'ArrowRight' ? 1 : -1);
            this.selectMatch(index, true);
        });

        for (const id of ['cameraBtn', 'replaceCameraBtn', 'resultCameraBtn']) {
            byId(id).addEventListener('click', () => this.startCamera());
        }
        byId('closeCameraX').addEventListener('click', () => this.camera.close());
        byId('cancelCameraBtn').addEventListener('click', () => this.camera.close());
        this.snapButton.addEventListener('click', () => this.capturePhoto());
        this.camera.addEventListener('close', () => this.stopCamera());

        byId('shareBtn').addEventListener('click', () => this.showSharePreview());
        byId('closeShareX').addEventListener('click', () => this.shareDialog.close());
        byId('downloadBtn').addEventListener('click', () => this.download());
        byId('shareNowBtn').addEventListener('click', () => this.share());
        this.shareDialog.addEventListener('close', () => {
            this.shareRequest += 1;
            this.shareFile = null;
            this.canvas.width = 0;
        });

        byId('scoreInfoBtn').addEventListener('click', () => this.showScore());
        byId('openScoreDetailsLink').addEventListener('click', () => this.showScore());
        byId('closeScoreInfoX').addEventListener('click', () => this.scoreDialog.close());
        for (const dialog of [this.camera, this.shareDialog, this.scoreDialog]) {
            dialog.addEventListener('click', (event) => {
                if (event.target === dialog) dialog.close();
            });
        }
        window.addEventListener('pagehide', () => {
            this.stopCamera();
            if (this.camera.open) this.camera.close();
        });

        this.stage.addEventListener('dragenter', (event) => {
            if (!event.dataTransfer?.types.includes('Files') || !this.canDrop()) return;
            event.preventDefault();
            this.dragDepth += 1;
            this.stage.classList.add('drag-over');
        });
        this.stage.addEventListener('dragover', (event) => {
            if (!event.dataTransfer?.types.includes('Files')) return;
            event.preventDefault();
            event.dataTransfer.dropEffect = this.canDrop() ? 'copy' : 'none';
        });
        this.stage.addEventListener('dragleave', () => {
            this.dragDepth = Math.max(0, this.dragDepth - 1);
            if (!this.dragDepth) this.stage.classList.remove('drag-over');
        });
        this.stage.addEventListener('drop', (event) => {
            event.preventDefault();
            this.dragDepth = 0;
            this.stage.classList.remove('drag-over');
            const [file] = event.dataTransfer.files;
            if (file && this.canDrop()) this.handleFile(file);
        });
        for (const type of ['dragover', 'drop']) {
            document.addEventListener(type, (event) => {
                if (event.dataTransfer?.types.includes('Files')) event.preventDefault();
            });
        }
    }

    canDrop() {
        return ['idle', 'selected', 'result'].includes(this.stage.dataset.stage);
    }

    initMotion() {
        this.playHeroEntrance();
        this.bindPortraitMotion();
    }

    playHeroEntrance() {
        if (reducedMotion.matches || !window.gsap) return;
        const lines = document.querySelectorAll('.hero-line > span');
        const lead = document.querySelector('.hero-lead');
        const controls = document.querySelector('.upload-controls');
        const prints = document.querySelectorAll('.hero-print');

        this.heroTl?.kill();
        const tl = window.gsap.timeline({ defaults: { ease: 'power3.out' } });
        this.heroTl = tl;
        tl.from(lines, { yPercent: 105, duration: 0.52, stagger: 0.07, clearProps: 'transform' })
            .from(lead, { y: 12, opacity: 0, duration: 0.42, clearProps: 'transform,opacity' }, '-=0.34')
            .from(controls, { y: 10, opacity: 0, duration: 0.42, clearProps: 'transform,opacity' }, '-=0.30')
            .from(prints, {
                clipPath: 'inset(0 0 18% 0)',
                scale: 1.03,
                opacity: 0.72,
                duration: 0.56,
                stagger: 0.08,
                clearProps: 'clipPath,scale,opacity'
            }, 0.04);
    }

    bindPortraitMotion() {
        const art = byId('heroArt');
        const backPrint = art?.querySelector('.hero-print-back');
        const frontPrint = art?.querySelector('.hero-print-front');
        if (!art || !backPrint || !frontPrint) return;

        const finePointer = matchMedia('(hover: hover) and (pointer: fine)');
        let xBack;
        let yBack;
        let xFront;
        let yFront;

        const ensureTrackers = () => {
            if (!window.gsap || xBack) return;
            xBack = window.gsap.quickTo(backPrint, 'x', { duration: 0.42, ease: 'power3.out' });
            yBack = window.gsap.quickTo(backPrint, 'y', { duration: 0.42, ease: 'power3.out' });
            xFront = window.gsap.quickTo(frontPrint, 'x', { duration: 0.42, ease: 'power3.out' });
            yFront = window.gsap.quickTo(frontPrint, 'y', { duration: 0.42, ease: 'power3.out' });
        };

        let bounds;
        art.addEventListener('pointerenter', () => {
            bounds = art.getBoundingClientRect();
            ensureTrackers();
        });
        art.addEventListener('pointermove', (event) => {
            if (reducedMotion.matches || !finePointer.matches || !bounds) return;
            const nx = (event.clientX - bounds.left) / bounds.width - 0.5;
            const ny = (event.clientY - bounds.top) / bounds.height - 0.5;
            if (xBack) {
                xBack(nx * -12);
                yBack(ny * -10);
                xFront(nx * 16);
                yFront(ny * 14);
            } else {
                backPrint.style.translate = `${nx * -10}px ${ny * -10}px`;
                frontPrint.style.translate = `${nx * 14}px ${ny * 14}px`;
            }
        });

        const restorePrints = () => {
            if (xBack) {
                xBack(0);
                yBack(0);
                xFront(0);
                yFront(0);
            }
            backPrint.style.removeProperty('translate');
            frontPrint.style.removeProperty('translate');
        };
        art.addEventListener('pointerleave', restorePrints);
        reducedMotion.addEventListener('change', restorePrints);
    }

    syncModeSlot(state) {
        if (!this.modeInline) return;
        if (state === 'selected' && this.selectedModeSlot) {
            this.selectedModeSlot.append(this.modeInline);
        } else if (state === 'idle' && this.heroModeDock) {
            this.heroModeDock.append(this.modeInline);
        }
    }

    setStage(state, focusId) {
        this.stage.dataset.stage = state;
        for (const [id, name] of [
            ['uploadStage', 'idle'], ['selectedStage', 'selected'],
            ['loadingStage', 'loading'], ['resultStage', 'result']
        ]) byId(id).hidden = state !== name;

        this.syncModeSlot(state);
        this.stage.setAttribute('aria-labelledby', {
            idle: 'studioTitle', selected: 'selectedTitle', loading: 'loadingTitle', result: 'matchName'
        }[state]);

        if (!reducedMotion.matches && window.gsap) {
            const activePanel = byId({
                idle: 'uploadStage', selected: 'selectedStage', loading: 'loadingStage', result: 'resultStage'
            }[state]);
            if (state === 'selected' || state === 'loading') {
                window.gsap.fromTo(activePanel,
                    { opacity: 0.76, y: 10 },
                    { opacity: 1, y: 0, duration: 0.28, ease: 'power3.out', clearProps: 'opacity,transform' });
            }
        }
        if (focusId) byId(focusId)?.focus();
    }

    setMode(cross) {
        const changed = cross !== this.crossGender;
        this.crossGender = cross;
        for (const [button, active] of [[this.standardButton, !cross], [this.crossButton, cross]]) {
            button.tabIndex = active ? 0 : -1;
            button.setAttribute('aria-checked', String(active));
        }
        byId('modeSelection').textContent = cross ? 'Cross-gender' : 'Standard';
        byId('modeHint').textContent = cross
            ? 'Search a different appearance group for structural lookalikes.'
            : 'Search the full gallery for your closest lookalikes.';
        if (changed && this.photo && this.stage.dataset.stage === 'result') this.runSearch();
    }

    handleFile(file) {
        if (!FILE_TYPES.has(file.type) && !(file.type === '' && /\.(?:jpe?g|png|webp)$/i.test(file.name))) {
            this.showError('Choose a JPG, PNG or WebP photo.');
            return;
        }
        const limit = Number(this.fileInput.dataset.maxBytes);
        if (file.size > limit) {
            this.showError(`Choose a photo under ${Math.floor(limit / 1048576)} MB.`);
            return;
        }
        this.selectPhoto(file, file.name);
    }

    async loadSample() {
        const { sample: url, sampleName } = byId('sampleBtn').dataset;
        const selection = ++this.selection;
        const button = byId('sampleBtn');
        button.disabled = true;
        try {
            const response = await fetch(url, { signal: AbortSignal.timeout(12000) });
            if (!response.ok) throw new Error('Sample unavailable');
            const blob = await response.blob();
            if (selection === this.selection) await this.selectPhoto(blob, sampleName, sampleName);
        } catch {
            if (selection === this.selection) this.showError('The sample photo couldn’t load. Try again or choose your own.');
        } finally {
            button.disabled = false;
        }
    }

    async selectPhoto(photo, name, sampleName = null) {
        const selection = ++this.selection;
        const url = URL.createObjectURL(photo);
        let decoded;
        try {
            decoded = await this.loadImage(url);
        } catch {
            URL.revokeObjectURL(url);
            if (selection === this.selection) this.showError('Could not read that photo. Try another JPG, PNG or WebP.');
            return;
        }
        if (selection !== this.selection) {
            URL.revokeObjectURL(url);
            return;
        }
        if (this.originalPreview) URL.revokeObjectURL(this.originalPreview);
        this.originalPreview = url;
        this.photo = photo;
        this.preparedPhoto = null;
        this.sampleName = sampleName;
        byId('selectedPreview').src = url;
        byId('loadingPreviewImage').src = url;
        byId('selectedFilename').textContent = name || 'Selected portrait';

        const metaParts = [
            decoded?.naturalWidth && decoded?.naturalHeight ? `${decoded.naturalWidth}×${decoded.naturalHeight}` : '',
            formatImageLabel(photo),
            formatBytes(photo.size)
        ].filter(Boolean);
        byId('selectedFileMeta').textContent = metaParts.join(' · ');

        this.errorBanner.hidden = true;
        this.setStage('selected', 'selectedTitle');
    }

    setLoadingStatus(stepTag, title, subtitle) {
        byId('loadingStepTag').textContent = stepTag;
        byId('loadingTitle').textContent = title;
        byId('loadingSubtitle').textContent = subtitle;
    }

    async runSearch() {
        if (!this.photo || this.stage.dataset.stage === 'loading') return;
        const controller = new AbortController();
        const { signal } = controller;
        this.activeSearch = controller;
        let timedOut = false;
        let rankingTimer = null;
        const timeoutTimer = setTimeout(() => {
            timedOut = true;
            controller.abort();
        }, REQUEST_TIMEOUT);

        this.errorBanner.hidden = true;
        this.setLoadingStatus(
            'STAGE 01 // FRAME PREP',
            'Examining your portrait…',
            'Preparing frame resolution before querying the archive.'
        );
        this.setStage('loading', 'cancelMatchBtn');

        try {
            const blob = this.preparedPhoto || await this.prepareImage();
            if (signal.aborted) return;
            this.preparedPhoto = blob;

            this.setLoadingStatus(
                'STAGE 02 // ARCHIVE SEARCH',
                'Searching the celebrity archive…',
                'Comparing facial embeddings across indexed public figures.'
            );
            rankingTimer = setTimeout(() => {
                if (!signal.aborted && this.stage.dataset.stage === 'loading') {
                    this.setLoadingStatus(
                        'STAGE 03 // RANKING MATCHES',
                        'Finding your familiar face…',
                        'Scoring distinct top lookalikes from the archive.'
                    );
                }
            }, 1400);

            const form = new FormData();
            form.append('file', blob, 'portrait.jpg');
            form.append('cross_gender', String(this.crossGender));
            const response = await fetch('/find-match', { method: 'POST', body: form, signal });
            const result = await response.json().catch(() => null);
            if (signal.aborted) return;
            if (!response.ok || !result?.success) {
                const message = response.status === 503 ? 'The portrait archive is unavailable. Try again shortly.'
                    : result?.error || 'Matching is unavailable. Please try again.';
                throw new Error(message);
            }

            const matches = result.top_matches?.length ? result.top_matches : result.matched_image_url ? [{
                ...result,
                display_name: result.matched_name || result.display_name,
                source: result.matched_source || result.source
            }] : [];
            if (!matches.length) throw new Error('No match came back. Try another clear portrait.');
            this.displayResults(result, matches);
        } catch (error) {
            if (signal.aborted && !timedOut) return;
            this.restorePhoto(timedOut ? 'The search timed out. Your photo is ready to try again.'
                : error instanceof TypeError ? 'Could not reach PhotoCOPY. Check your connection and try again.'
                    : error.message);
        } finally {
            clearTimeout(timeoutTimer);
            clearTimeout(rankingTimer);
            if (this.activeSearch === controller) {
                this.activeSearch = null;
                if (timedOut && this.stage.dataset.stage === 'loading') {
                    this.restorePhoto('The search timed out. Your photo is ready to try again.');
                }
            }
        }
    }

    restorePhoto(message) {
        this.setStage('selected', 'matchBtn');
        this.showError(message);
    }

    async prepareImage() {
        const image = await this.loadImage(this.originalPreview);
        const scale = Math.min(1, IMAGE_LIMIT / Math.max(image.naturalWidth, image.naturalHeight));
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
        canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = '#f3f1e9';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
        return this.encodeJpeg(canvas);
    }

    portraitSources(match) {
        return [...new Set([match.matched_image_url, match.share_image_url, match.original_image_url].filter(Boolean))];
    }

    applyPortrait(image, sources, { onLoad, onError } = {}) {
        let next = 0;
        image.onload = onLoad || null;
        const trySource = () => {
            if (next < sources.length) image.src = sources[next++];
            else {
                image.hidden = true;
                onError?.();
            }
        };
        image.onerror = trySource;
        image.hidden = false;
        trySource();
    }

    displayResults(data, matches) {
        this.matchPreview = data.preview_jpeg_base64
            ? `data:image/jpeg;base64,${data.preview_jpeg_base64}`
            : this.originalPreview;
        byId('previewImage').src = this.matchPreview;
        byId('previewImage').alt = this.sampleName ? `Sample portrait of ${this.sampleName}` : 'Your portrait';
        byId('referenceCaption').textContent = this.sampleName || 'Your photo';
        byId('sampleSource').hidden = !this.sampleName;
        byId('matchModeNote').hidden = !data.cross_gender || data.cross_gender_applied !== false;
        byId('matchModeNote').textContent = 'Cross-gender matching was unavailable for this photo. Showing matches from the full gallery.';
        byId('multipleFacesNote').hidden = data.multiple_faces !== true;
        this.usedCrossGender = Boolean(data.cross_gender_applied);
        this.matches = matches;
        this.legacyCommentary = data.roast_message || data.commentary;
        this.matchIndex = 0;

        this.renderRunners();
        this.setStage('result');
        this.selectMatch(0);
        this.playResultEntrance();
        byId('matchName').focus({ preventScroll: true });
    }

    playResultEntrance() {
        if (reducedMotion.matches || !window.gsap) return;
        const resultStage = byId('resultStage');
        const heading = resultStage.querySelector('.result-heading');
        const prints = resultStage.querySelectorAll('.result-print');
        const notes = resultStage.querySelector('.result-notes');

        this.resultTl?.kill();
        const tl = window.gsap.timeline({ defaults: { ease: 'power3.out' } });
        this.resultTl = tl;
        tl.from(heading, { y: 12, opacity: 0, duration: 0.36, clearProps: 'transform,opacity' })
            .from(prints, {
                clipPath: 'inset(0 0 12% 0)',
                opacity: 0.8,
                duration: 0.44,
                stagger: 0.08,
                clearProps: 'clipPath,opacity'
            }, '-=0.22')
            .from(notes, { y: 8, opacity: 0, duration: 0.3, clearProps: 'transform,opacity' }, '-=0.2');
    }

    selectMatch(index, focusCard = false) {
        if (!this.matches[index]) return;
        this.matchIndex = index;
        const match = this.matches[index];
        this.currentMatch = match;
        const name = match.display_name || 'Celebrity match';
        byId('matchName').textContent = name;
        byId('matchRank').textContent = index === 0 ? `Match 1 of ${this.matches.length}` : `Match ${index + 1} of ${this.matches.length}`;
        byId('twinLabel').textContent = name;
        byId('comparisonAnnouncement').textContent = `Showing ${name}.`;
        this.showSimilarity(match);
        this.showCommentary(match, index);

        const link = byId('matchSource');
        link.hidden = !match.source_url;
        if (match.source_url) link.href = match.source_url;
        else link.removeAttribute('href');

        const status = byId('portraitStatus');
        status.textContent = 'Loading portrait…';
        status.hidden = false;
        byId('shareBtn').disabled = true;
        this.matchedImage.alt = match.display_name ? `Portrait of ${name}` : 'Matched portrait';
        this.matchedImage.classList.remove('reveal-image');
        this.applyPortrait(this.matchedImage, this.portraitSources(match), {
            onLoad: () => {
                status.hidden = true;
                byId('shareBtn').disabled = false;
                void this.matchedImage.offsetWidth;
                this.matchedImage.classList.add('reveal-image');
            },
            onError: () => { status.textContent = 'Portrait unavailable. Try another match.'; }
        });

        const cards = byId('runnerUpsList').querySelectorAll('.archive-card');
        cards.forEach((card, position) => card.setAttribute('aria-pressed', String(position === index)));
        byId('prevMatch').disabled = index === 0;
        byId('nextMatch').disabled = index === this.matches.length - 1;
        if (index !== 0 || focusCard) {
            cards[index]?.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: reducedMotion.matches ? 'instant' : 'smooth' });
        }
        if (focusCard) cards[index]?.focus({ preventScroll: true });
    }

    showCommentary(match, index) {
        const supplied = match.roast_message || match.commentary || (index === 0 ? this.legacyCommentary : null);
        const commentary = typeof supplied === 'string' && supplied.trim();
        const summary = commentary || match.reason_summary;
        byId('matchCommentary').hidden = !summary;
        byId('commentaryHeading').textContent = commentary ? 'Commentary' : 'Why this match?';
        byId('commentaryText').textContent = summary || '';
    }

    showSimilarity(match) {
        const value = similarity(match);
        cancelAnimationFrame(this.scoreAnimation);
        byId('scoreBlock').hidden = value === null;
        if (value === null) return;
        const number = byId('verifiedPercent');
        const fill = byId('scoreFill');
        byId('scoreInfoBtn').setAttribute('aria-label', `Explain resemblance score of ${value}%`);

        if (reducedMotion.matches) {
            number.textContent = `${value}%`;
            fill.style.transform = `scaleX(${value / 100})`;
            return;
        }

        fill.style.transform = 'scaleX(0)';
        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                fill.style.transform = `scaleX(${value / 100})`;
            });
        });

        const start = performance.now();
        const duration = 520;
        const count = (now) => {
            if (reducedMotion.matches || now - start >= duration) {
                number.textContent = `${value}%`;
                return;
            }
            const fraction = Math.max(0, (now - start) / duration);
            number.textContent = `${Math.round(value * (1 - (1 - fraction) ** 3))}%`;
            this.scoreAnimation = requestAnimationFrame(count);
        };
        this.scoreAnimation = requestAnimationFrame(count);
    }

    renderRunners() {
        const list = byId('runnerUpsList');
        list.replaceChildren();
        byId('runnerUpsContainer').hidden = this.matches.length < 2;
        if (this.matches.length < 2) return;

        this.matches.forEach((match, index) => {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'archive-card';
            button.setAttribute('aria-pressed', String(index === this.matchIndex));

            const portrait = document.createElement('span');
            portrait.className = 'archive-photo';
            const image = new Image();
            image.alt = '';
            image.loading = 'lazy';
            image.decoding = 'async';
            image.referrerPolicy = 'no-referrer';
            this.applyPortrait(image, this.portraitSources(match));
            portrait.append(image);

            const info = document.createElement('span');
            info.className = 'archive-meta';
            const name = document.createElement('strong');
            name.textContent = match.display_name || `Match ${index + 1}`;
            const value = similarity(match);
            info.append(name);
            if (value !== null) {
                const score = document.createElement('span');
                score.textContent = `0${index + 1} · ${value}%`;
                info.append(score);
            }
            button.append(portrait, info);
            button.addEventListener('click', () => this.selectMatch(index));
            list.append(button);
        });
    }

    resetStudio(focus = true) {
        this.activeSearch?.abort();
        this.activeSearch = null;
        this.resultTl?.kill();
        cancelAnimationFrame(this.scoreAnimation);
        this.selection += 1;
        for (const dialog of [this.camera, this.shareDialog, this.scoreDialog]) {
            if (dialog.open) dialog.close();
        }
        if (this.originalPreview) URL.revokeObjectURL(this.originalPreview);
        this.originalPreview = null;
        this.photo = null;
        this.preparedPhoto = null;
        this.currentMatch = null;
        this.matchPreview = null;
        this.sampleName = null;
        this.legacyCommentary = null;
        this.matches = [];
        this.matchedImage.onload = null;
        this.matchedImage.onerror = null;
        for (const id of ['selectedPreview', 'loadingPreviewImage', 'matchedImage', 'previewImage']) byId(id).removeAttribute('src');
        byId('selectedFileMeta').textContent = '';
        byId('runnerUpsList').replaceChildren();
        byId('comparisonAnnouncement').textContent = '';
        this.errorBanner.hidden = true;
        this.setStage('idle', focus ? 'uploadBtn' : null);
    }

    showError(message) {
        byId('errorBannerText').textContent = message;
        this.errorBanner.hidden = false;
        this.errorBanner.scrollIntoView({ block: 'nearest' });
    }

    async startCamera() {
        if (!navigator.mediaDevices?.getUserMedia) {
            this.showError('Camera capture requires HTTPS or localhost. Choose a photo instead.');
            return;
        }

        const request = ++this.cameraRequest;
        this.snapButton.disabled = true;
        const status = byId('cameraStatus');
        status.hidden = false;
        status.textContent = 'Waiting for camera access…';
        this.camera.showModal();
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user', width: { ideal: 960 } },
                audio: false
            });
            if (!this.camera.open || request !== this.cameraRequest) {
                stream.getTracks().forEach((track) => track.stop());
                return;
            }
            this.video.srcObject = stream;
            await this.video.play();
            if (request === this.cameraRequest) {
                const ready = Boolean(this.video.videoWidth);
                this.snapButton.disabled = !ready;
                status.hidden = ready;
                if (!ready) status.textContent = 'No camera feed is available.';
            }
        } catch {
            if (request !== this.cameraRequest || !this.camera.open) return;
            this.camera.close();
            this.showError('Camera access is unavailable. Check browser permissions or upload a photo.');
        }
    }

    stopCamera() {
        this.cameraRequest += 1;
        this.video.srcObject?.getTracks().forEach((track) => track.stop());
        this.video.srcObject = null;
        this.snapButton.disabled = true;
    }

    async capturePhoto() {
        if (!this.video.videoWidth || !this.video.videoHeight) return;
        const capture = byId('snapshotCanvas');
        const scale = Math.min(1, IMAGE_LIMIT / Math.max(this.video.videoWidth, this.video.videoHeight));
        capture.width = Math.round(this.video.videoWidth * scale);
        capture.height = Math.round(this.video.videoHeight * scale);
        const ctx = capture.getContext('2d');
        // Match the mirrored live viewfinder framing
        ctx.translate(capture.width, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(this.video, 0, 0, capture.width, capture.height);
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        this.camera.close();

        try {
            const blob = await this.encodeJpeg(capture);
            capture.width = 0;
            await this.selectPhoto(blob, 'Camera portrait.jpg');
        } catch {
            capture.width = 0;
            this.showError('Could not capture a frame. Try again or upload a photo.');
        }
    }

    showScore() {
        const match = this.currentMatch;
        const score = match && similarity(match);
        if (score == null) return;
        byId('scoreInfoLiveNote').textContent = [`${score}% calibrated visual resemblance.`, match.reason_summary].filter(Boolean).join(' ');
        this.scoreDialog.querySelector('details').open = true;
        byId('scoreDiffNote').textContent = match.difference_note || '';
        byId('scorePhotoNote').textContent = match.photo_note || '';
        const list = byId('scoreReasonsList');
        list.replaceChildren();
        for (const reason of match.match_reasons || []) {
            const row = document.createElement('li');
            row.className = 'score-tier';
            const description = document.createElement('div');
            const title = document.createElement('strong');
            const detail = document.createElement('p');
            const scoreBadge = document.createElement('span');
            title.textContent = reason.trait;
            detail.textContent = reason.detail;
            scoreBadge.textContent = reason.score_label;
            description.append(title, detail);
            row.append(description, scoreBadge);
            list.append(row);
        }
        this.scoreDialog.showModal();
    }

    async showSharePreview() {
        const match = this.currentMatch;
        if (!match || !this.matchPreview) return;

        const request = ++this.shareRequest;
        const loader = byId('sharePreviewLoader');
        const content = byId('sharePreviewContent');
        loader.hidden = false;
        content.hidden = true;
        this.shareDialog.showModal();

        try {
            const [user, twin] = await Promise.all([
                this.loadImage(this.matchPreview),
                this.loadSharePortrait(match)
            ]);
            if (!this.shareDialog.open || request !== this.shareRequest) return;
            await Promise.all([
                document.fonts.load('700 36px "Bricolage Grotesque"'),
                document.fonts.load('800 88px "Bricolage Grotesque"'),
                document.fonts.load('600 22px "Manrope"'),
                document.fonts.load('400 18px "IBM Plex Mono"')
            ]);
            if (!this.shareDialog.open || request !== this.shareRequest) return;
            this.drawPoster(user, twin, match);
            const blob = await this.encodeJpeg(this.canvas);
            if (!this.shareDialog.open || request !== this.shareRequest) return;
            this.shareFile = new File([blob], 'photocopy-match.jpg', { type: 'image/jpeg' });
            byId('shareNowBtn').hidden = !navigator.share || !navigator.canShare?.({ files: [this.shareFile] });
            loader.hidden = true;
            content.hidden = false;
        } catch {
            if (!this.shareDialog.open || request !== this.shareRequest) return;
            this.shareDialog.close();
            this.showError('Could not load the portrait for poster export. Try another match.');
        }
    }

    loadImage(url, cors = false) {
        return new Promise((resolve, reject) => {
            const image = new Image();
            if (cors) image.crossOrigin = 'anonymous';
            image.onload = () => resolve(image);
            image.onerror = reject;
            image.src = url;
        });
    }

    async loadSharePortrait(match) {
        const sources = [...new Set([match.share_image_url, ...this.portraitSources(match)].filter(Boolean))];
        for (const source of sources) {
            try {
                return await this.loadImage(source, true);
            } catch {
                // Fall back to next source if this host rejects CORS canvas export.
            }
        }
        throw new Error('Portrait unavailable');
    }

    encodeJpeg(canvas) {
        return new Promise((resolve, reject) => {
            canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error('Image conversion failed.')), 'image/jpeg', IMAGE_QUALITY);
        });
    }

    drawPoster(user, twin, match) {
        const width = 960;
        const height = 1120;
        const margin = 48;
        const colGap = 24;
        const frameWidth = (width - margin * 2 - colGap) / 2;
        const frameHeight = 532;
        const topFrameY = 340;

        this.canvas.width = width;
        this.canvas.height = height;
        const ctx = this.canvas.getContext('2d');
        const palette = getComputedStyle(document.documentElement);
        const color = (name) => palette.getPropertyValue(name).trim();

        const black = color('--black') || '#0b0b0b';
        const plate = color('--plate') || '#141414';
        const surface = color('--surface') || '#1c1c1c';
        const paper = color('--paper') || '#f3f1e9';
        const lime = color('--lime') || '#d8fa42';
        const line = color('--line') || '#303030';
        const muted = color('--body-muted') || '#b0afa7';

        ctx.fillStyle = black;
        ctx.fillRect(0, 0, width, height);

        // Subtle Xerox halftone corner field
        ctx.fillStyle = 'rgba(243, 241, 233, 0.08)';
        for (let y = 20; y < 320; y += 12) {
            for (let x = width - 260; x < width - 20; x += 12) {
                if ((x - (width - 260)) + (320 - y) > 220) {
                    ctx.fillRect(x, y, 2, 2);
                }
            }
        }

        // Top editorial masthead
        ctx.fillStyle = paper;
        ctx.font = '800 32px "Bricolage Grotesque", sans-serif';
        ctx.textAlign = 'left';
        ctx.fillText('PhotoCOPY', margin, 66);

        ctx.fillStyle = lime;
        ctx.fillRect(width - margin - 14, 44, 14, 14);
        ctx.fillStyle = muted;
        ctx.font = '400 16px "IBM Plex Mono", monospace';
        ctx.textAlign = 'right';
        ctx.fillText('TEAM WITHOUTCHAYA', width - margin - 26, 57);

        ctx.fillStyle = line;
        ctx.fillRect(margin, 92, width - 2 * margin, 1);

        // Poster headline
        ctx.textAlign = 'left';
        ctx.fillStyle = paper;
        ctx.font = '800 84px "Bricolage Grotesque", sans-serif';
        ctx.fillText('MEET YOUR', margin, 186, width - margin * 2);
        ctx.fillText('OTHER SELF.', margin, 260, width - margin * 2);

        const matchDisplayName = match.display_name || 'Your lookalike';
        ctx.fillStyle = lime;
        ctx.font = '400 20px "IBM Plex Mono", monospace';
        ctx.fillText(
            fitText(ctx, `STARRING: YOU × ${matchDisplayName.toUpperCase()}`, width - margin * 2),
            margin,
            308
        );

        const drawPortrait = (image, left, caption) => {
            ctx.fillStyle = surface;
            ctx.fillRect(left, topFrameY, frameWidth, frameHeight);
            const innerPad = 10;
            const boxX = left + innerPad;
            const boxY = topFrameY + innerPad;
            const boxW = frameWidth - innerPad * 2;
            const boxH = frameHeight - innerPad * 2;

            ctx.fillStyle = plate;
            ctx.fillRect(boxX, boxY, boxW, boxH);

            const scale = Math.min(boxW / image.naturalWidth, boxH / image.naturalHeight);
            const drawW = image.naturalWidth * scale;
            const drawH = image.naturalHeight * scale;
            ctx.drawImage(image, boxX + (boxW - drawW) / 2, boxY + (boxH - drawH) / 2, drawW, drawH);

            ctx.strokeStyle = line;
            ctx.lineWidth = 1;
            ctx.strokeRect(left, topFrameY, frameWidth, frameHeight);

            // Corner ticks
            ctx.fillStyle = lime;
            ctx.fillRect(left, topFrameY, 12, 2);
            ctx.fillRect(left, topFrameY, 2, 12);
            ctx.fillRect(left + frameWidth - 12, topFrameY + frameHeight - 2, 12, 2);
            ctx.fillRect(left + frameWidth - 2, topFrameY + frameHeight - 12, 2, 12);

            ctx.fillStyle = paper;
            ctx.font = '600 22px "Manrope", sans-serif';
            ctx.textAlign = 'left';
            ctx.fillText(fitText(ctx, caption, frameWidth), left, topFrameY + frameHeight + 36);
        };

        drawPortrait(user, margin, this.sampleName || 'Your portrait');
        drawPortrait(twin, margin + frameWidth + colGap, matchDisplayName);

        // Footer divider & score block
        const footY = 954;
        ctx.fillStyle = line;
        ctx.fillRect(margin, footY, width - 2 * margin, 1);

        const captionLine = this.usedCrossGender ? 'Timeline unlocked. Somebody call casting.' : 'Somebody call casting.';
        ctx.fillStyle = paper;
        ctx.font = '600 24px "Manrope", sans-serif';
        ctx.textAlign = 'left';
        ctx.fillText(captionLine, margin, footY + 56, 560);

        ctx.fillStyle = muted;
        ctx.font = '400 18px "IBM Plex Mono", monospace';
        ctx.fillText(window.location.host || window.location.origin, margin, footY + 94, 560);

        const score = similarity(match);
        if (score !== null) {
            ctx.textAlign = 'right';
            ctx.fillStyle = lime;
            ctx.font = '800 58px "Bricolage Grotesque", sans-serif';
            ctx.fillText(`${score}%`, width - margin, footY + 68);
            ctx.fillStyle = muted;
            ctx.font = '400 14px "IBM Plex Mono", monospace';
            ctx.fillText('VISUAL RESEMBLANCE ESTIMATE', width - margin, footY + 94);
        }
    }

    download() {
        if (!this.shareFile) return;
        const url = URL.createObjectURL(this.shareFile);
        const link = document.createElement('a');
        link.href = url;
        link.download = this.shareFile.name;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    async share() {
        if (!this.shareFile) return;
        try {
            await navigator.share({ title: 'My PhotoCOPY lookalike', files: [this.shareFile] });
        } catch (error) {
            if (error.name !== 'AbortError') this.download();
        }
    }
}

new PhotoCopyStudio();
