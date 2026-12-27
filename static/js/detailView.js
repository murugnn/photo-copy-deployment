import {
    canvasToJpegBlob,
    formatMatchScore,
    getMatchScore,
    getPortraitSources,
    getWebGLSafeSources,
    loadImageElement,
    requestMatchLandmarks,
} from './api.js?v=13';

function fitPosterText(ctx, text, maxW) {
    if (ctx.measureText(text).width <= maxW) return text;
    let out = text;
    while (out.length > 1 && ctx.measureText(`${out}…`).width > maxW) {
        out = out.slice(0, -1);
    }
    return `${out}…`;
}

export class DetailView {
    constructor({ onBackToSpiral, onNewSearch, onPrevMatch, onNextMatch }) {
        this.container = document.getElementById('detailStage');
        this.userImg = document.getElementById('detailUserImg');
        this.celebImg = document.getElementById('detailCelebImg');
        this.userLabel = document.getElementById('detailUserLabel');
        this.userSourceLink = document.getElementById('detailUserSourceLink');
        this.celebCaption = document.getElementById('detailCelebCaption');
        this.celebSourceLink = document.getElementById('detailCelebSourceLink');
        this.celebName = document.getElementById('detailCelebName');
        this.rankStatus = document.getElementById('detailRankStatus');
        this.topBadge = document.getElementById('detailTopBadge');
        this.scoreValue = document.getElementById('detailScoreValue');
        this.reasonSummary = document.getElementById('detailReasonSummary');

        this.scoreDialog = document.getElementById('scoreInfoModal');
        this.shareDialog = document.getElementById('shareModal');
        this.posterCanvas = document.getElementById('collageCanvas');
        this.shareLoader = document.getElementById('sharePreviewLoader');
        this.shareContent = document.getElementById('sharePreviewContent');
        this.shareNowBtn = document.getElementById('shareNowBtn');

        this.onBackToSpiral = onBackToSpiral;
        this.onNewSearch = onNewSearch;
        this.onPrevMatch = onPrevMatch;
        this.onNextMatch = onNextMatch;

        this.matches = [];
        this.activeIndex = 0;
        this.userPreviewUrl = null;
        this.sampleName = null;
        this.userProfile = null;
        this.shareReq = 0;
        this.landmarkReq = 0;
        this.shareFile = null;

        this.bindEvents();
    }

    bindEvents() {
        document.getElementById('detailBackBtn').addEventListener('click', () => this.onBackToSpiral?.());
        document.getElementById('detailNewSearchBtn').addEventListener('click', () => this.onNewSearch?.());
        document.getElementById('detailPrevBtn').addEventListener('click', () => this.onPrevMatch?.());
        document.getElementById('detailNextBtn').addEventListener('click', () => this.onNextMatch?.());
        document.getElementById('detailScoreBtn').addEventListener('click', () => this.openScoreModal());
        document.getElementById('detailShareBtn').addEventListener('click', () => this.openShareModal());

        document.getElementById('closeScoreInfoX').addEventListener('click', () => this.scoreDialog.close());
        document.getElementById('closeShareX').addEventListener('click', () => this.shareDialog.close());
        document.getElementById('downloadBtn').addEventListener('click', () => this.downloadPoster());
        this.shareNowBtn.addEventListener('click', () => this.shareNative());

        this.shareDialog.addEventListener('close', () => {
            this.shareReq += 1;
            this.shareFile = null;
            this.posterCanvas.width = 0;
        });

        for (const dialog of [this.scoreDialog, this.shareDialog]) {
            dialog.addEventListener('click', (e) => {
                if (e.target === dialog) dialog.close();
            });
        }
    }

    open(matches, activeIndex, { userPreviewUrl, sampleName, userProfile = null }) {
        this.matches = matches || [];
        this.activeIndex = Math.max(0, Math.min(activeIndex, this.matches.length - 1));
        this.userPreviewUrl = userPreviewUrl;
        this.sampleName = sampleName;
        this.userProfile = userProfile;
        this.renderCurrentMatch();
    }

    updateActiveMatch(matchIndex) {
        if (!this.matches.length) return;
        this.activeIndex = Math.max(0, Math.min(matchIndex, this.matches.length - 1));
        this.renderCurrentMatch();
    }

    renderCurrentMatch() {
        const match = this.matches[this.activeIndex];
        if (!match) return;

        const name = match.display_name || 'Celebrity match';
        const score = getMatchScore(match);
        const total = this.matches.length;
        const padRank = String(this.activeIndex + 1).padStart(2, '0');
        const padTotal = String(total).padStart(2, '0');
        const isHighest = this.activeIndex === 0;

        this.rankStatus.textContent = `Match ${padRank} / ${padTotal}`;
        if (this.topBadge) {
            this.topBadge.hidden = !isHighest;
        }
        this.celebName.textContent = name;
        this.celebCaption.textContent = name;
        this.userLabel.textContent = this.sampleName || 'Your portrait';
        this.userSourceLink.hidden = !this.sampleName;
        this.scoreValue.textContent = formatMatchScore(score);
        this.reasonSummary.textContent = match.reason_summary || match.source || '';

        if (this.userPreviewUrl) {
            this.userImg.src = this.userPreviewUrl;
            this.userImg.alt = this.sampleName ? `Sample portrait of ${this.sampleName}` : 'Your uploaded portrait';
        }

        const sourceUrl = match.portrait_credit?.url || match.source_url;
        this.celebSourceLink.hidden = !sourceUrl;
        if (sourceUrl) this.celebSourceLink.href = sourceUrl;
        else this.celebSourceLink.removeAttribute('href');

        this.applyImageWithFallback(this.celebImg, getPortraitSources(match), name);

        const prevBtn = document.getElementById('detailPrevBtn');
        const nextBtn = document.getElementById('detailNextBtn');
        prevBtn.disabled = total <= 1 || this.activeIndex <= 0;
        nextBtn.disabled = total <= 1 || this.activeIndex >= total - 1;
    }

    applyImageWithFallback(imgEl, sources, name) {
        let ptr = 0;
        imgEl.alt = `Portrait of ${name}`;
        const tryNext = () => {
            if (ptr < sources.length) {
                imgEl.src = sources[ptr++];
            }
        };
        imgEl.onerror = tryNext;
        tryNext();
    }

    renderScoreModalContent(match) {
        const score = getMatchScore(match);
        const pctLabel = formatMatchScore(score);
        const bd = match.score_breakdown;
        const calibrated = bd?.score_scale === 'gallery_reference';
        document.getElementById('scoreInfoLiveNote').textContent = score !== null
            ? `${pctLabel} facial resemblance score.`
            : (match.reason_summary || 'Resemblance breakdown.');

        const formulaEl = document.getElementById('scoreFormulaNote');
        if (formulaEl) {
            if (bd && Number.isFinite(bd.combined_cosine)) {
                const combined = bd.combined_cosine.toFixed(5);
                const inputs = [
                    Number.isFinite(bd.geometry_weight) && `Geometry ${bd.geometry_weight * 100}% × ${bd.geometry_cosine.toFixed(5)}`,
                    Number.isFinite(bd.appearance_weight) && `Appearance ${bd.appearance_weight * 100}% × ${bd.appearance_cosine.toFixed(5)}`,
                ].filter(Boolean);
                const scaleNote = calibrated
                    ? `Cosine ${combined} · Compared with shortlisted matches in this mode.`
                    : `Normalized score · (${combined} + 1) × 50`;
                formulaEl.textContent = `${inputs.join(' + ') || bd.formula}\n${scaleNote}`;
                formulaEl.hidden = false;
            } else {
                formulaEl.textContent = '';
                formulaEl.hidden = true;
            }
        }

        const regions = (match.match_reasons || []).filter(reason => reason.trait !== 'Overall facial resemblance');
        const regionNote = regions.length ? 'Feature percentages measure facial proportions on a separate scale. ' : '';
        document.getElementById('scoreDiffNote').textContent = regionNote + (match.difference_note || '');
        document.getElementById('scorePhotoNote').textContent = match.photo_note || '';

        const list = document.getElementById('scoreReasonsList');
        list.replaceChildren();
        list.hidden = regions.length === 0;
        for (const reason of regions) {
            const li = document.createElement('li');
            li.className = 'score-breakdown-row';
            const left = document.createElement('div');
            const title = document.createElement('strong');
            const detail = document.createElement('p');
            const val = document.createElement('span');
            title.textContent = reason.trait;
            detail.textContent = reason.detail;
            val.textContent = reason.score_label;
            left.append(title, detail);
            li.append(left, val);
            list.append(li);
        }
    }

    async openScoreModal(matchOverride = null, { rank = null, userProfile = null } = {}) {
        const match = matchOverride || this.matches[this.activeIndex];
        if (!match) return;
        const req = ++this.landmarkReq;
        const activeRank = rank ?? (this.activeIndex + 1);
        const profile = userProfile || this.userProfile;

        this.renderScoreModalContent(match);
        this.scoreDialog.showModal();

        const needsLandmarks = Number.isInteger(match.entry_id)
            && profile
            && (!match.match_reasons || match.match_reasons.length <= 1)
            && !match._landmarksResolved;
        if (!needsLandmarks) return;

        const resolved = await requestMatchLandmarks({
            entryId: match.entry_id,
            entryVersion: match.entry_version,
            matchPercent: getMatchScore(match),
            rank: activeRank,
            userProfile: profile,
        }).catch(() => null);

        if (!resolved || req !== this.landmarkReq || !this.scoreDialog.open) return;
        match._landmarksResolved = true;
        if (resolved.has_landmarks && resolved.match_reasons?.length) {
            match.reason_summary = resolved.reason_summary;
            match.match_reasons = resolved.match_reasons;
            match.difference_note = resolved.difference_note;
            this.renderScoreModalContent(match);
        }
    }

    async openShareModal(matchOverride = null, contextOverride = null) {
        const match = matchOverride || this.matches[this.activeIndex];
        const userUrl = contextOverride?.userPreviewUrl || this.userPreviewUrl;
        const labelName = contextOverride ? contextOverride.sampleName : this.sampleName;
        if (!match || !userUrl) return;
        const req = ++this.shareReq;
        this.shareLoader.hidden = false;
        this.shareContent.hidden = true;
        this.shareDialog.showModal();

        try {
            const user = await loadImageElement(userUrl);
            let twin = null;
            for (const src of getWebGLSafeSources(match)) {
                try {
                    twin = await loadImageElement(src, { cors: true });
                    break;
                } catch {
                    // Try next CORS-safe source
                }
            }
            if (!twin) throw new Error('Could not load celebrity portrait for export');
            if (!this.shareDialog.open || req !== this.shareReq) return;

            await document.fonts.ready;
            this.drawCosmosPoster(user, twin, match, labelName);
            const blob = await canvasToJpegBlob(this.posterCanvas);
            if (!this.shareDialog.open || req !== this.shareReq) return;

            this.shareFile = new File([blob], 'photocopy-match.jpg', { type: 'image/jpeg' });
            this.shareNowBtn.hidden = !navigator.share || !navigator.canShare?.({ files: [this.shareFile] });
            this.shareLoader.hidden = true;
            this.shareContent.hidden = false;
        } catch {
            if (!this.shareDialog.open || req !== this.shareReq) return;
            this.shareDialog.close();
        }
    }

    drawCosmosPoster(user, twin, match, sampleLabel = null) {
        const width = 960;
        const height = 1040;
        const margin = 48;
        const gap = 20;
        const frameW = (width - margin * 2 - gap) / 2;
        const frameH = 540;
        const topY = 230;

        this.posterCanvas.width = width;
        this.posterCanvas.height = height;
        const ctx = this.posterCanvas.getContext('2d');

        ctx.fillStyle = '#F6F5F2';
        ctx.fillRect(0, 0, width, height);

        ctx.fillStyle = '#111111';
        ctx.font = '600 24px "Hanken Grotesk", "Inter", sans-serif';
        ctx.textAlign = 'left';
        ctx.fillText('PhotoCopy', margin, 68);

        ctx.fillStyle = '#52514E';
        ctx.font = '400 16px "Hanken Grotesk", "Inter", sans-serif';
        ctx.textAlign = 'right';
        ctx.fillText('Visual Resemblance Archive', width - margin, 68);

        ctx.fillStyle = '#E0DDD6';
        ctx.fillRect(margin, 94, width - margin * 2, 1);

        ctx.textAlign = 'left';
        ctx.fillStyle = '#111111';
        ctx.font = '600 52px "Hanken Grotesk", "Inter", sans-serif';
        const celebName = match.display_name || 'Your match';
        ctx.fillText(fitPosterText(ctx, celebName, width - margin * 2), margin, 174);

        const drawFrame = (img, x, label) => {
            ctx.save();
            ctx.fillStyle = '#ECEAE4';
            ctx.beginPath();
            ctx.roundRect(x, topY, frameW, frameH, 12);
            ctx.fill();
            ctx.clip();

            const scale = Math.max(frameW / img.naturalWidth, frameH / img.naturalHeight);
            const dw = img.naturalWidth * scale;
            const dh = img.naturalHeight * scale;
            ctx.drawImage(img, x + (frameW - dw) / 2, topY + (frameH - dh) / 2, dw, dh);
            ctx.restore();

            ctx.fillStyle = '#52514E';
            ctx.font = '500 18px "Hanken Grotesk", "Inter", sans-serif';
            ctx.textAlign = 'left';
            ctx.fillText(fitPosterText(ctx, label, frameW), x, topY + frameH + 34);
        };

        drawFrame(user, margin, sampleLabel || this.sampleName || 'Your portrait');
        drawFrame(twin, margin + frameW + gap, celebName);

        ctx.fillStyle = '#E0DDD6';
        ctx.fillRect(margin, 880, width - margin * 2, 1);

        const score = getMatchScore(match);
        ctx.fillStyle = '#111111';
        ctx.font = '600 52px "Hanken Grotesk", "Inter", sans-serif';
        ctx.textAlign = 'left';
        ctx.fillText(formatMatchScore(score), margin, 958);

        ctx.fillStyle = '#52514E';
        ctx.font = '400 16px "Hanken Grotesk", "Inter", sans-serif';
        ctx.fillText('Estimated visual resemblance · For entertainment only', margin, 990);

        ctx.textAlign = 'right';
        ctx.fillStyle = '#6E6C68';
        ctx.font = '400 16px "IBM Plex Mono", monospace';
        ctx.fillText(window.location.host || 'photocopy', width - margin, 990);
    }

    downloadPoster() {
        if (!this.shareFile) return;
        const url = URL.createObjectURL(this.shareFile);
        const link = document.createElement('a');
        link.href = url;
        link.download = this.shareFile.name;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    async shareNative() {
        if (!this.shareFile) return;
        try {
            await navigator.share({ title: 'PhotoCopy Match', files: [this.shareFile] });
        } catch (err) {
            if (err.name !== 'AbortError') this.downloadPoster();
        }
    }
}
