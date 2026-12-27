import { APP_CONFIG } from './config.js';

export function getMatchScore(match) {
    const score = match?.match_percent;
    return Number.isFinite(score) && score >= 0 && score <= 100 ? score : null;
}

export function formatMatchScore(score) {
    if (!Number.isFinite(score)) return '--';
    if (score >= 99.95) return '100%';
    return Number.isInteger(score) ? `${score}%` : `${Number(score).toFixed(1)}%`;
}

export async function requestMatchLandmarks({ entryId, matchPercent, rank, userProfile, signal } = {}) {
    if (!Number.isInteger(entryId) || !userProfile) return null;
    const response = await fetch('/match-landmarks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            entry_id: entryId,
            match_percent: matchPercent,
            rank,
            user_profile: userProfile,
        }),
        signal,
    });
    if (!response.ok) return null;
    const data = await response.json().catch(() => null);
    return data?.success ? data : null;
}

export function getPortraitSources(match) {
    return [...new Set([
        match?.matched_image_url,
        match?.image_url,
        match?.share_image_url,
        match?.share_url,
        match?.original_image_url,
    ].filter(Boolean))];
}

export function getWebGLSafeSources(match) {
    // Prefer same-origin proxy (`share_image_url` / `share_url`) first so WebGL & canvas never taint across CORS
    return [...new Set([
        match?.share_image_url,
        match?.share_url,
        match?.matched_image_url,
        match?.image_url,
        match?.original_image_url,
    ].filter(Boolean))];
}

export function loadImageElement(url, { cors = false } = {}) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        if (cors) img.crossOrigin = 'anonymous';
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = url;
    });
}

export function canvasToJpegBlob(canvas, quality = APP_CONFIG.imageQuality) {
    return new Promise((resolve, reject) => {
        canvas.toBlob(
            (blob) => (blob ? resolve(blob) : reject(new Error('Image encoding failed.'))),
            'image/jpeg',
            quality
        );
    });
}

export async function preparePortraitBlob(previewUrl) {
    const img = await loadImageElement(previewUrl);
    const maxSide = Math.max(img.naturalWidth, img.naturalHeight);
    const scale = Math.min(1, APP_CONFIG.imageMaxDimension / maxSide);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#0a0a0a';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvasToJpegBlob(canvas);
}

export async function fetchGalleryPage({ offset = 0, limit = APP_CONFIG.galleryPageSize, query = '', signal } = {}) {
    const params = new URLSearchParams({ offset: String(offset), limit: String(limit) });
    if (query) params.set('q', query);
    const response = await fetch(`/gallery?${params.toString()}`, { signal });
    if (!response.ok) throw new Error('Gallery unavailable');
    return response.json();
}

export async function requestCelebrityMatches({ blob, crossGender, portraitGroup, signal }) {
    const form = new FormData();
    form.append('file', blob, 'portrait.jpg');
    form.append('cross_gender', String(Boolean(crossGender)));
    form.append('portrait_group', portraitGroup);
    form.append('top_k', String(APP_CONFIG.topMatchesCount));

    const response = await fetch('/find-match', {
        method: 'POST',
        body: form,
        signal,
    });

    const data = await response.json().catch(() => null);
    if (!response.ok || !data?.success) {
        const message = response.status === 503
            ? 'The portrait archive is unavailable right now. Please try again shortly.'
            : data?.error || 'Could not match that portrait. Please try again.';
        const error = new Error(message);
        error.code = data?.error_code;
        throw error;
    }

    const rawMatches = data.top_matches?.length
        ? data.top_matches
        : data.matched_image_url
            ? [{ ...data, display_name: data.matched_name || data.display_name, source: data.matched_source || data.source }]
            : [];

    if (!rawMatches.length) {
        throw new Error('No clear match was returned. Try another front-facing photo.');
    }

    return { data, matches: rawMatches };
}
