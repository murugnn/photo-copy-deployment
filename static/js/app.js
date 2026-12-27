import { APP_CONFIG } from './config.js';
import {
    formatMatchScore,
    getMatchScore,
    getPortraitSources,
    preparePortraitBlob,
    requestCelebrityMatches,
} from './api.js?v=11';
import { RibbonStage } from './ribbonStage.js';
import { UploadController } from './uploadController.js?v=9';
import { SpiralScene } from './spiral/SpiralScene.js';
import { DetailView } from './detailView.js?v=10';

class PhotoCopyApp {
    constructor() {
        this.stage = document.getElementById('studioStage');
        this.homeSection = document.getElementById('homeRibbonStage');
        this.spiralSection = document.getElementById('spiralStage');
        this.detailSection = document.getElementById('detailStage');
        this.spiralFallback = document.getElementById('spiralFallback');
        this.fallbackGrid = document.getElementById('fallbackGrid');
        this.srAnnouncement = document.getElementById('srAnnouncement');

        this.reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
        this.view = 'home'; // 'home' | 'spiral' | 'detail'
        this.spiralMode = 'searching'; // 'searching' | 'results'
        this.activeRequest = null;
        this.matches = [];
        this.activeMatchIndex = 0;
        this.userLandmarkProfile = null;
        this.submittedPhoto = null;
        this.userPreviewDataUrl = null;
        this.sampleName = null;
        this.crossGender = false;
        this.webglBroken = false;

        this.initModules();
        this.spiral.prewarmPool(this.ribbons.getArchiveSamplePool());
        this.bindGlobalEvents();
        this.ribbons.playEntrance();
    }

    initModules() {
        this.ribbons = new RibbonStage();

        this.upload = new UploadController({
            onSubmitPhoto: (payload) => this.startSearchFlow(payload),
            onBackToGallery: () => this.resetToHome(),
        });

        this.spiral = new SpiralScene({
            canvas: document.getElementById('spiralCanvas'),
            onActiveMatchChange: (match, idx) => this.syncSpiralHudMatch(match, idx),
            onSelectMatch: (match, idx) => this.openMatchDetail(idx),
            onFrameBounds: (bounds) => this.syncSpiralPlaneBounds(bounds),
            onWebGLUnavailable: () => this.activate2DFallback(),
        });

        this.detail = new DetailView({
            onBackToSpiral: () => this.returnToSpiralFromDetail(),
            onNewSearch: () => this.openUploadFromResult(),
            onPrevMatch: () => this.stepDetailMatch(-1),
            onNextMatch: () => this.stepDetailMatch(1),
        });
    }

    bindGlobalEvents() {
        document.getElementById('brandResetBtn')?.addEventListener('click', () => this.resetToHome());
        document.getElementById('spiralBrandResetBtn')?.addEventListener('click', () => this.resetToHome());
        document.getElementById('spiralUserCard')?.addEventListener('click', () => {
            if (this.spiralMode === 'results') this.openUploadFromResult();
        });

        document.getElementById('spiralCancelBtn').addEventListener('click', () => {
            this.activeRequest?.abort();
            this.spiral.resetAndStop();
            this.setView('home');
            this.ribbons.playEntrance({ skipDelay: true });
        });
        document.getElementById('spiralNewSearchBtn').addEventListener('click', () => this.openUploadFromResult());
        document.getElementById('spiralPrevBtn').addEventListener('click', () => this.stepSpiral(-1));
        document.getElementById('spiralNextBtn').addEventListener('click', () => this.stepSpiral(1));
        document.getElementById('spiralInspectBtn').addEventListener('click', () => this.openMatchDetail(this.activeMatchIndex));
        document.getElementById('spiralShareBtn')?.addEventListener('click', () => {
            const match = this.matches[this.activeMatchIndex];
            if (!match) return;
            this.detail.openShareModal(match, {
                userPreviewUrl: this.userPreviewDataUrl,
                sampleName: this.sampleName,
            });
        });
        document.getElementById('spiralJumpTopBtn').addEventListener('click', () => {
            if (this.webglBroken) {
                this.syncSpiralHudMatch(this.matches[0], 0);
            } else {
                this.spiral.jumpToMatchIndex(0);
            }
        });
        document.getElementById('scoreInfoBtn').addEventListener('click', () => {
            const match = this.matches[this.activeMatchIndex];
            if (match) {
                this.detail.openScoreModal(match, {
                    rank: this.activeMatchIndex + 1,
                    userProfile: this.userLandmarkProfile,
                });
            }
        });
        document.getElementById('spiralModeToggleBtn').addEventListener('click', () => {
            if (!this.submittedPhoto || this.spiralMode !== 'results') return;
            const nextCross = !this.crossGender;
            this.upload.setCrossGender(nextCross);
            this.startSearchFlow({
                photo: this.submittedPhoto,
                previewUrl: this.upload.previewUrl,
                sampleName: this.sampleName,
                crossGender: nextCross,
                portraitGroup: this.portraitGroup,
            });
        });

        window.addEventListener('keydown', (e) => {
            if (this.view !== 'spiral' || this.spiralMode !== 'results') return;
            if (document.querySelector('dialog[open]')) return;
            if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
                e.preventDefault();
                this.stepSpiral(1);
            } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
                e.preventDefault();
                this.stepSpiral(-1);
            } else if (e.key === 'Home') {
                e.preventDefault();
                if (!this.webglBroken) this.spiral.jumpToMatchIndex(0);
                else this.syncSpiralHudMatch(this.matches[0], 0);
            } else if (e.key === 'Enter' && document.activeElement === document.body) {
                e.preventDefault();
                this.openMatchDetail(this.activeMatchIndex);
            }
        });
    }

    setView(nextView) {
        this.view = nextView;
        this.stage.dataset.view = nextView;

        this.homeSection.hidden = nextView !== 'home';
        this.spiralSection.hidden = nextView !== 'spiral';
        this.detailSection.hidden = nextView !== 'detail';

        document.body.classList.toggle('lock-scroll', nextView !== 'detail');
        if (nextView !== 'spiral') this.spiral.pause();
    }

    openUploadFromResult() {
        this.spiral.pause();
        this.setView('home');
        this.ribbons.playEntrance({ skipDelay: true });
        document.getElementById('uploadTitle')?.focus();
    }

    resetToHome() {
        this.activeRequest?.abort();
        this.activeRequest = null;
        this.spiral.resetAndStop();
        this.upload.clearPhoto();
        this.matches = [];
        this.activeMatchIndex = 0;
        this.userLandmarkProfile = null;
        this.setView('home');
        this.ribbons.playEntrance({ skipDelay: false });
    }

    async startSearchFlow({ photo, previewUrl, sampleName, crossGender, portraitGroup = 'auto' }) {
        this.upload.clearError();
        this.submittedPhoto = photo;
        this.userPreviewDataUrl = previewUrl;
        this.sampleName = sampleName;
        this.crossGender = Boolean(crossGender);
        this.portraitGroup = portraitGroup;

        document.getElementById('spiralUserThumb').src = previewUrl;
        document.getElementById('spiralUserCaption').textContent = sampleName || 'Your portrait';
        this.ribbons.dismissForSpiral();
        this.setSpiralHudPhase('searching');
        this.setView('spiral');

        if (!this.webglBroken) {
            this.spiral.startSearching(this.ribbons.getArchiveSamplePool(), {
                reducedMotion: this.reducedMotionQuery.matches,
            });
        }

        const controller = new AbortController();
        this.activeRequest = controller;
        let timedOut = false;
        const timer = setTimeout(() => {
            timedOut = true;
            controller.abort();
        }, APP_CONFIG.requestTimeoutMs);

        const swapStatusCopy = setTimeout(() => {
            if (!controller.signal.aborted && this.spiralMode === 'searching') {
                document.getElementById('spiralSearchTitle').textContent = 'Searching the archive.';
            }
        }, 1400);

        try {
            const preparedBlob = await preparePortraitBlob(previewUrl);
            if (controller.signal.aborted) return;

            const { data, matches } = await requestCelebrityMatches({
                blob: preparedBlob,
                crossGender: this.crossGender,
                portraitGroup,
                signal: controller.signal,
            });
            if (controller.signal.aborted) return;

            this.handleSearchSuccess(data, matches);
        } catch (err) {
            if (controller.signal.aborted && !timedOut) return;
            const msg = timedOut
                ? 'The request timed out. Please try again.'
                : err instanceof TypeError
                    ? 'Could not reach PhotoCopy. Check your connection and try again.'
                    : err.message;
            this.spiral.resetAndStop();
            this.setView('home');
            this.ribbons.playEntrance({ skipDelay: true });
            this.upload.showError(msg);
            if (err.code === 'portrait_group_required') this.upload.portraitGroup.focus();
        } finally {
            clearTimeout(timer);
            clearTimeout(swapStatusCopy);
            if (this.activeRequest === controller) this.activeRequest = null;
        }
    }

    handleSearchSuccess(data, matches) {
        this.matches = (matches || []).slice(0, APP_CONFIG.topMatchesCount);
        this.activeMatchIndex = 0;
        this.userLandmarkProfile = data.user_landmark_profile || null;
        this.matchGroup = data.match_group;

        if (data.preview_jpeg_base64) {
            this.userPreviewDataUrl = `data:image/jpeg;base64,${data.preview_jpeg_base64}`;
            document.getElementById('spiralUserThumb').src = this.userPreviewDataUrl;
        }

        const noticeBanner = document.getElementById('spiralNoticeBanner');
        const notices = [];
        if (data.multiple_faces) {
            notices.push('Multiple faces detected. The result uses the main face. Crop to one person to match someone else.');
        }
        noticeBanner.textContent = notices.join(' ');
        noticeBanner.hidden = notices.length === 0;

        this.setSpiralHudPhase('results');
        this.syncSpiralHudMatch(this.matches[0], 0);
        this.render2DFallbackCards();

        if (!this.webglBroken) {
            this.spiral.transitionToResults(this.matches, {
                reducedMotion: this.reducedMotionQuery.matches,
            });
        }
    }

    setSpiralHudPhase(mode) {
        this.spiralMode = mode;
        const searching = mode === 'searching';
        document.getElementById('spiralSearchingCopy').hidden = !searching;
        document.getElementById('spiralCancelBtn').hidden = !searching;
        document.getElementById('spiralNewSearchBtn').hidden = searching;
        document.getElementById('spiralModeToggleBtn').hidden = searching;
        document.getElementById('spiralResultMeta').hidden = searching;
        document.getElementById('spiralScoreSide').hidden = searching;
        document.getElementById('spiralJumpTopBtn').hidden = true;
        if (searching) {
            document.getElementById('spiralSearchTitle').textContent = 'Finding your resemblance.';
            document.getElementById('spiralNoticeBanner').hidden = true;
            if (this.webglBroken) this.spiralFallback.hidden = true;
        } else {
            const mode = this.crossGender ? 'Cross-gender' : 'Standard';
            const group = this.matchGroup === 'men' ? 'Men' : 'Women';
            document.getElementById('spiralModeText').textContent = `${mode} · ${group}`;
            const nextGroup = group === 'Men' ? 'women' : 'men';
            document.getElementById('spiralModeToggleBtn').setAttribute(
                'aria-label', `${mode} match for ${group.toLowerCase()}. Switch to ${nextGroup}.`,
            );
            if (this.webglBroken) this.spiralFallback.hidden = false;
        }
    }

    syncSpiralHudMatch(match, index) {
        if (!match) return;
        this.activeMatchIndex = index;
        const total = this.matches.length;
        const padRank = String(index + 1).padStart(2, '0');
        const padTotal = String(total).padStart(2, '0');
        const name = match.display_name || 'Celebrity Match';
        const score = getMatchScore(match);
        const isTop = index === 0;

        document.getElementById('spiralRankLine').textContent = `Match ${padRank} / ${padTotal}`;
        document.getElementById('spiralMatchName').textContent = name;
        document.getElementById('spiralMatchSub').textContent = match.source || 'Public figure archive';
        document.getElementById('spiralScoreNum').textContent = formatMatchScore(score);

        const topBadge = document.getElementById('spiralTopBadge');
        if (topBadge) topBadge.hidden = !isTop;

        const jumpTopBtn = document.getElementById('spiralJumpTopBtn');
        if (jumpTopBtn) jumpTopBtn.hidden = isTop || total <= 1 || this.spiralMode !== 'results';

        const scoreCard = document.getElementById('scoreInfoBtn');
        scoreCard?.classList.toggle('is-top-rank', isTop);

        const meterFill = document.getElementById('spiralScoreMeterFill');
        if (meterFill) {
            meterFill.style.width = score !== null ? `${Math.max(4, Math.min(100, score))}%` : '0%';
        }

        const single = total <= 1;
        document.getElementById('spiralPrevBtn').disabled = single || index <= 0;
        document.getElementById('spiralNextBtn').disabled = single || index >= total - 1;
        this.srAnnouncement.textContent = `${isTop ? 'Top match. ' : ''}Match ${index + 1} of ${total}: ${name}${score !== null ? `, ${formatMatchScore(score)} similarity` : ''}.`;

        if (this.webglBroken) {
            this.fallbackGrid.querySelectorAll('.fallback-card').forEach((card, i) => {
                card.setAttribute('aria-current', String(i === index));
            });
        }
    }

    syncSpiralPlaneBounds({ topPx, botPx, viewportH } = {}) {
        if (!this.spiralSection || !Number.isFinite(topPx) || !Number.isFinite(botPx)) return;
        const safeTop = Math.max(150, Math.min(viewportH * 0.42, topPx));
        const safeBot = Math.min(viewportH - 154, Math.max(viewportH * 0.56, botPx));
        this.spiralSection.style.setProperty('--spiral-plane-top', `${Math.round(safeTop)}px`);
        this.spiralSection.style.setProperty('--spiral-plane-bottom', `${Math.round(safeBot)}px`);
    }

    stepSpiral(delta) {
        if (!this.matches.length || this.matches.length <= 1) return;
        if (this.webglBroken) {
            const next = Math.max(0, Math.min(this.matches.length - 1, this.activeMatchIndex + delta));
            this.syncSpiralHudMatch(this.matches[next], next);
            return;
        }
        this.spiral.stepBy(delta);
    }

    openMatchDetail(matchIndex) {
        if (!this.matches.length) return;
        this.activeMatchIndex = matchIndex;
        this.detail.open(this.matches, matchIndex, {
            userPreviewUrl: this.userPreviewDataUrl,
            sampleName: this.sampleName,
            userProfile: this.userLandmarkProfile,
        });
        this.setView('detail');
    }

    stepDetailMatch(delta) {
        if (!this.matches.length || this.matches.length <= 1) return;
        const nextIdx = Math.max(0, Math.min(this.matches.length - 1, this.activeMatchIndex + delta));
        if (nextIdx === this.activeMatchIndex) return;
        this.activeMatchIndex = nextIdx;
        this.detail.updateActiveMatch(nextIdx);
        this.syncSpiralHudMatch(this.matches[nextIdx], nextIdx);
        if (!this.webglBroken) {
            this.spiral.jumpToMatchIndex(nextIdx);
        }
    }

    returnToSpiralFromDetail() {
        this.setView('spiral');
        if (!this.webglBroken) {
            this.spiral.resume();
            this.spiral.jumpToMatchIndex(this.activeMatchIndex);
        }
    }

    activate2DFallback() {
        this.webglBroken = true;
        document.getElementById('spiralCanvas').hidden = true;
        this.spiralFallback.hidden = this.spiralMode === 'searching';
        this.render2DFallbackCards();
    }

    render2DFallbackCards() {
        if (!this.webglBroken) return;
        this.fallbackGrid.replaceChildren();
        this.matches.forEach((match, idx) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = idx === 0 ? 'fallback-card is-top-rank' : 'fallback-card';
            btn.setAttribute('aria-current', String(idx === this.activeMatchIndex));

            const img = document.createElement('img');
            img.alt = `Portrait of ${match.display_name || 'Match'}`;
            img.referrerPolicy = 'no-referrer';
            const sources = getPortraitSources(match);
            let sIdx = 0;
            img.onerror = () => {
                if (sIdx < sources.length) img.src = sources[sIdx++];
            };
            if (sources.length) img.src = sources[sIdx++];

            const meta = document.createElement('span');
            meta.className = 'fallback-card-meta';
            const n = document.createElement('span');
            n.textContent = idx === 0 ? `#1 ${match.display_name || 'Top match'}` : (match.display_name || `Match ${idx + 1}`);
            const p = document.createElement('span');
            const val = getMatchScore(match);
            p.textContent = formatMatchScore(val);
            meta.append(n, p);

            btn.append(img, meta);
            btn.addEventListener('click', () => {
                this.syncSpiralHudMatch(match, idx);
                this.openMatchDetail(idx);
            });
            this.fallbackGrid.append(btn);
        });
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.__photocopyApp = new PhotoCopyApp();
});
